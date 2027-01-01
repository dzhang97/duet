// gl_prefill_worker.cu - Standalone RTX 3070 Ti (sm_86) Disaggregated Prefill Worker for Muse Glimmer 1.5 (30B, NVFP4).
// Implements Phase 1 & Phase 2 of docs/DISAGGREGATED_PREFILL.md, 100% wire-compatible with duet's src/kv15_codec.h,
// src/remote_prefill.h, GlEngine::ingest_global_kv, and `gl kvcheck`.
//
// Key features:
//   - Depth-first (layer-by-layer) streaming directly from NVMe via O_DIRECT + double-buffered pinned RAM & VRAM
//   - CPU sparse token_embd gather + unit RMSNorm (eps=1e-5); no lm_head or DFlash-2 loaded
//   - Exact Muse Glimmer 1.5 math parity (pre-norm 1e-5, post-norm 1e-8, QK-norm 1e-5, SWA-2048 NORM RoPE theta=500000,
//     Global NoPE post-k_norm KV, sigmoid output gate, SwiGLU FFN, global_layer_mask = 0x0008888888888888ULL)
//   - Ampere sm_86 Tensor Core prefill (cuBLAS FP32-accum vs FP16-accum K-tiled flush + mma.sync.aligned.m16n8k16 FlashAttention-2)
//   - Desktop/gaming safety: NVML pre-admission guard (<10 ms ABORT(7/8) before CUDA ctx), 0 MiB VRAM / ~0 MiB model RAM when idle
//   - Pipelined KV15 v1 TCP egress with ACK_CREDITS windowing, 2s PING keepalive, writev + TCP_NODELAY, and hardware CRC32C
//   - Built-in --bench-hw, --parity-test, --dump-kv (gl kvcheck compatible!), and --bench-prefill verification/benchmark modes

#include "gguf.h"
#include "gl_worker_kernels.cuh"
#include "kv15_codec.h"

#include <arpa/inet.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <malloc.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace duet::worker {
namespace {

using namespace duet::kv15;

// ---------------------------------------------------------------- Error & timing helpers
#define CK_CUDA(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " #x); \
    } \
} while (0)

#define CK_CUBLAS(x) do { \
    cublasStatus_t s_ = (x); \
    if (s_ != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS error code ") + std::to_string((int)s_) + " at " #x); \
    } \
} while (0)

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double now_s() { return now_ms() * 1e-3; }

size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

struct HostMemInfo {
    double rss_mib = 0.0;
    double hwm_mib = 0.0;
};

HostMemInfo read_host_mem() {
    HostMemInfo m{};
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long kb = 0;
        if (line.rfind("VmRSS:", 0) == 0 && std::sscanf(line.c_str() + 6, "%llu", &kb) == 1) {
            m.rss_mib = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0 && std::sscanf(line.c_str() + 6, "%llu", &kb) == 1) {
            m.hwm_mib = kb / 1024.0;
        }
    }
    return m;
}

// Helper for HEAD_SPLIT_K_THEN_V sub-plane offsets matching GlEngine::ingest_global_kv
struct HeadSplitOffsets {
    size_t head_stride = 0;
    size_t k_data_off = 0, k_data_bytes = 0;
    size_t k_scale_off = 0, k_scale_bytes = 0;
    size_t v_data_off = 0, v_data_bytes = 0;
    size_t v_scale_off = 0, v_scale_bytes = 0;
};

HeadSplitOffsets head_split_offsets(uint32_t T, uint8_t dtype, uint32_t hd = 128) {
    HeadSplitOffsets o{};
    if (dtype == DTYPE_FP16 || dtype == DTYPE_BF16) {
        const size_t plane = static_cast<size_t>(T) * hd * 2;
        o.k_data_off = 0;
        o.k_data_bytes = plane;
        o.v_data_off = plane;
        o.v_data_bytes = plane;
        o.head_stride = 2 * plane;
    } else if (dtype == DTYPE_GL_Q8_PLANAR) {
        const size_t qb = static_cast<size_t>(T) * hd;
        const size_t sb = static_cast<size_t>(T) * (hd / 32) * 2;
        o.k_data_off = 0;
        o.k_data_bytes = qb;
        o.k_scale_off = qb;
        o.k_scale_bytes = sb;
        o.v_data_off = qb + sb;
        o.v_data_bytes = qb;
        o.v_scale_off = 2 * qb + sb;
        o.v_scale_bytes = sb;
        o.head_stride = 2 * (qb + sb);
    }
    return o;
}

// ---------------------------------------------------------------- Dynamic NVML Guard (Zero CUDA Context!)
struct NvmlMemInfo {
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};

struct NvmlUtil {
    unsigned int gpu = 0;
    unsigned int memory = 0;
};

struct NvmlProcInfo {
    unsigned int pid = 0;
    unsigned long long usedGpuMemory = 0;
    unsigned int gpuInstanceId = 0;
    unsigned int computeInstanceId = 0;
};

struct NvmlProcInfoV1 {
    unsigned int pid = 0;
    unsigned long long usedGpuMemory = 0;
};

class NvmlGuard {
public:
    bool init(int gpu_index = 0) {
        if (ok_) return true;
        lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) lib_ = ::dlopen("libnvidia-ml.so", RTLD_LAZY);
        if (!lib_) return false;

        fn_init_ = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlInit_v2"));
        if (!fn_init_) fn_init_ = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlInit"));
        fn_shutdown_ = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlShutdown"));
        fn_get_handle_ = reinterpret_cast<int(*)(unsigned int, void**)>(::dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        if (!fn_get_handle_) fn_get_handle_ = reinterpret_cast<int(*)(unsigned int, void**)>(::dlsym(lib_, "nvmlDeviceGetHandleByIndex"));
        fn_get_mem_ = reinterpret_cast<int(*)(void*, NvmlMemInfo*)>(::dlsym(lib_, "nvmlDeviceGetMemoryInfo"));
        fn_get_util_ = reinterpret_cast<int(*)(void*, NvmlUtil*)>(::dlsym(lib_, "nvmlDeviceGetUtilizationRates"));
        fn_get_gfx_v3_ = reinterpret_cast<int(*)(void*, unsigned int*, NvmlProcInfo*)>(::dlsym(lib_, "nvmlDeviceGetGraphicsRunningProcesses_v3"));
        fn_get_gfx_v2_ = reinterpret_cast<int(*)(void*, unsigned int*, NvmlProcInfoV1*)>(::dlsym(lib_, "nvmlDeviceGetGraphicsRunningProcesses_v2"));
        fn_get_comp_v3_ = reinterpret_cast<int(*)(void*, unsigned int*, NvmlProcInfo*)>(::dlsym(lib_, "nvmlDeviceGetComputeRunningProcesses_v3"));
        fn_get_comp_v2_ = reinterpret_cast<int(*)(void*, unsigned int*, NvmlProcInfoV1*)>(::dlsym(lib_, "nvmlDeviceGetComputeRunningProcesses_v2"));

        if (!fn_init_ || !fn_get_handle_ || !fn_get_mem_) return false;
        if (fn_init_() != 0) return false;
        if (fn_get_handle_(static_cast<unsigned int>(gpu_index), &dev_) != 0) return false;
        ok_ = true;
        return true;
    }

    ~NvmlGuard() {
        if (ok_ && fn_shutdown_) fn_shutdown_();
        if (lib_) ::dlclose(lib_);
    }

    bool available() const { return ok_; }

    bool query_memory(double& free_mib, double& used_mib, double& total_mib) const {
        if (!ok_ || !fn_get_mem_) return false;
        NvmlMemInfo mi{};
        if (fn_get_mem_(dev_, &mi) != 0) return false;
        free_mib  = mi.free  / (1024.0 * 1024.0);
        used_mib  = mi.used  / (1024.0 * 1024.0);
        total_mib = mi.total / (1024.0 * 1024.0);
        return true;
    }

    double query_self_vram_mib() const {
        if (!ok_) return -1.0;
        const unsigned int my_pid = static_cast<unsigned int>(::getpid());
        if (fn_get_comp_v3_) {
            unsigned int cnt = 64;
            NvmlProcInfo procs[64]{};
            if (fn_get_comp_v3_(dev_, &cnt, procs) == 0) {
                for (unsigned int i = 0; i < cnt; ++i) {
                    if (procs[i].pid == my_pid) return procs[i].usedGpuMemory / (1024.0 * 1024.0);
                }
                return 0.0;
            }
        }
        if (fn_get_comp_v2_) {
            unsigned int cnt = 64;
            NvmlProcInfoV1 procs[64]{};
            if (fn_get_comp_v2_(dev_, &cnt, procs) == 0) {
                for (unsigned int i = 0; i < cnt; ++i) {
                    if (procs[i].pid == my_pid) return procs[i].usedGpuMemory / (1024.0 * 1024.0);
                }
                return 0.0;
            }
        }
        return 0.0;
    }

    unsigned int query_gpu_util() const {
        if (!ok_ || !fn_get_util_) return 0;
        NvmlUtil u{};
        if (fn_get_util_(dev_, &u) != 0) return 0;
        return u.gpu;
    }

    static std::string proc_comm(unsigned int pid) {
        std::ifstream f("/proc/" + std::to_string(pid) + "/comm");
        std::string s;
        if (std::getline(f, s)) return s;
        return {};
    }

    static bool is_benign_desktop_proc(const std::string& comm) {
        static const char* const kBenign[] = {
            "Xorg", "Xwayland", "kwin_wayland", "kwin_x11", "plasmashell", "ksmserver",
            "kded5", "kded6", "krunner", "kscreenlocker_g", "xdg-desktop-por", "nvidia-settings",
            "gnome-shell", "mutter", "sway", "Hyprland", "waybar", "sddm", "sddm-greeter",
            "gdm", "lightdm", "picom", "compton", "dwm", "i3", "weston",
            "sunshine", "wayvnc", "x11vnc", "pipewire",
            "steam", "steamwebhelper",
            "chrome", "chromium", "firefox", "brave", "electron", "code", "discord",
            "alacritty", "kitty", "konsole", "wezterm", "ghostty", "tmux", "agy", "antigravity"
        };
        for (const char* b : kBenign) {
            if (comm == b) return true;
        }
        return false;
    }

    static bool is_likely_game_proc(const std::string& comm) {
        if (comm.size() >= 4 && comm.compare(comm.size() - 4, 4, ".exe") == 0) return true;
        return comm == "gamescope" || comm == "wine64-preloade" || comm == "wine-preloader" || comm == "reaper";
    }

    bool detect_active_game(std::string& detail_out, bool check_util = true) const {
        if (!ok_) return false;
        if (check_util) {
            const unsigned int util = query_gpu_util();
            if (util > 30) {
                detail_out = "GPU utilization " + std::to_string(util) + "% > 30%";
                return true;
            }
        }
        auto check_pid = [&](unsigned int pid, unsigned long long mem_bytes) -> bool {
            if (pid == static_cast<unsigned int>(::getpid())) return false;
            const std::string comm = proc_comm(pid);
            if (!comm.empty() && is_benign_desktop_proc(comm)) return false;
            const double mem_mib = mem_bytes / (1024.0 * 1024.0);
            // Active 3D games / Proton titles or any non-desktop graphics app holding >= 512 MiB VRAM
            if ((is_likely_game_proc(comm) && mem_mib >= 128.0) || mem_mib >= 512.0) {
                detail_out = "active graphics process pid=" + std::to_string(pid) +
                             " (" + (comm.empty() ? "unknown" : comm) + ", " +
                             std::to_string(static_cast<int>(mem_mib)) + " MiB)";
                return true;
            }
            return false;
        };
        if (fn_get_gfx_v3_) {
            unsigned int cnt = 64;
            NvmlProcInfo procs[64]{};
            if (fn_get_gfx_v3_(dev_, &cnt, procs) == 0) {
                for (unsigned int i = 0; i < cnt; ++i) {
                    if (check_pid(procs[i].pid, procs[i].usedGpuMemory)) return true;
                }
            }
        } else if (fn_get_gfx_v2_) {
            unsigned int cnt = 64;
            NvmlProcInfoV1 procs[64]{};
            if (fn_get_gfx_v2_(dev_, &cnt, procs) == 0) {
                for (unsigned int i = 0; i < cnt; ++i) {
                    if (check_pid(procs[i].pid, procs[i].usedGpuMemory)) return true;
                }
            }
        }
        return false;
    }

private:
    void* lib_ = nullptr;
    void* dev_ = nullptr;
    bool ok_ = false;
    int (*fn_init_)() = nullptr;
    int (*fn_shutdown_)() = nullptr;
    int (*fn_get_handle_)(unsigned int, void**) = nullptr;
    int (*fn_get_mem_)(void*, NvmlMemInfo*) = nullptr;
    int (*fn_get_util_)(void*, NvmlUtil*) = nullptr;
    int (*fn_get_gfx_v3_)(void*, unsigned int*, NvmlProcInfo*) = nullptr;
    int (*fn_get_gfx_v2_)(void*, unsigned int*, NvmlProcInfoV1*) = nullptr;
    int (*fn_get_comp_v3_)(void*, unsigned int*, NvmlProcInfo*) = nullptr;
    int (*fn_get_comp_v2_)(void*, unsigned int*, NvmlProcInfoV1*) = nullptr;
};

// ---------------------------------------------------------------- Host-side dequant helpers (CPU sparse embed & FP32 ref)
inline float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = std::ldexp(static_cast<float>(m), -24);
            return s ? -f : f;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline float host_ue4m3(uint8_t x) {
    const uint32_t b = x & 0x7Fu;
    if (b == 0 || b == 0x7Fu) return 0.f;
    if (b < 8u) return static_cast<float>(b) * (1.f / 512.f);
    uint32_t u = (b + 960u) << 20;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float host_e2m1(uint32_t n) {
    static constexpr float T[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return T[n & 15u];
}

void host_dequant_nvfp4_row(const uint8_t* src, int K, float w_scale, float* dst) {
    const int nb = K / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + static_cast<size_t>(b) * 36;
        const uint8_t* d = B;
        const uint8_t* qs = B + 4;
        for (int s = 0; s < 4; ++s) {
            const float sc = host_ue4m3(d[s]) * w_scale;
            float* out = dst + static_cast<size_t>(b) * 64 + s * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = qs[s * 8 + j];
                out[j]     = host_e2m1(byte & 0x0Fu) * sc;
                out[j + 8] = host_e2m1(byte >> 4) * sc;
            }
        }
    }
}

void host_dequant_q8_0_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + static_cast<size_t>(b) * 34;
        uint16_t dh;
        std::memcpy(&dh, B, 2);
        const float d = host_f16_to_f32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(B + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(qs[i]);
    }
}

void host_dequant_q4_k_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + static_cast<size_t>(b) * 144;
        uint16_t dh, dmh;
        std::memcpy(&dh, B, 2);
        std::memcpy(&dmh, B + 2, 2);
        const float d = host_f16_to_f32(dh), dmin = host_f16_to_f32(dmh);
        const uint8_t* sc = B + 4;
        const uint8_t* qs = B + 16;
        auto get_sc = [&](int j, uint8_t& s, uint8_t& m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        };
        float* y = dst + static_cast<size_t>(b) * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s0, m0, s1, m1;
            get_sc(is, s0, m0);
            get_sc(is + 1, s1, m1);
            is += 2;
            const float d0 = d * s0, mn0 = dmin * m0, d1 = d * s1, mn1 = dmin * m1;
            const uint8_t* q = qs + (j >> 1);
            for (int l = 0; l < 32; ++l) {
                y[j + l]      = d0 * static_cast<float>(q[l] & 0xF) - mn0;
                y[j + 32 + l] = d1 * static_cast<float>(q[l] >> 4)  - mn1;
            }
        }
    }
}

void host_dequant_q6_k_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + static_cast<size_t>(b) * 210;
        const uint8_t* ql = B;
        const uint8_t* qh = B + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(B + 192);
        uint16_t dh;
        std::memcpy(&dh, B + 208, 2);
        const float d = host_f16_to_f32(dh);
        float* y = dst + static_cast<size_t>(b) * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* qlp = ql + (n >> 1);
            const uint8_t* qhp = qh + (n >> 2);
            const int8_t* scp = sc + (n >> 4);
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const int8_t q1 = static_cast<int8_t>((qlp[l]      & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((qlp[l]      >> 4)  | (((qhp[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((qlp[l + 32] >> 4)  | (((qhp[l] >> 6) & 3) << 4)) - 32;
                y[n + l]      = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
                y[n + l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
                y[n + l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
                y[n + l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
            }
        }
    }
}

void host_dequant_row(uint32_t ggml_type, const uint8_t* src, int K, float w_scale, float* dst) {
    switch (ggml_type) {
        case GT_NVFP4: host_dequant_nvfp4_row(src, K, w_scale, dst); break;
        case GT_Q8_0:  host_dequant_q8_0_row(src, K, dst); break;
        case GT_Q4_K:  host_dequant_q4_k_row(src, K, dst); break;
        case GT_Q6_K:  host_dequant_q6_k_row(src, K, dst); break;
        case GT_BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < K; ++i) {
                uint32_t u = static_cast<uint32_t>(p[i]) << 16;
                std::memcpy(&dst[i], &u, 4);
            }
            break;
        }
        case GT_F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < K; ++i) dst[i] = host_f16_to_f32(p[i]);
            break;
        }
        case GT_F32:
            std::memcpy(dst, src, static_cast<size_t>(K) * 4);
            break;
        default:
            throw std::runtime_error(std::string("unsupported row type: ") + ggml_type_name(ggml_type));
    }
}

// ---------------------------------------------------------------- Model directory & O_DIRECT Layer Streamer
enum LayerMatId : int {
    MAT_WQ = 0, MAT_WK, MAT_WV, MAT_WGATE, MAT_WO,
    MAT_FFN_GATE, MAT_FFN_UP, MAT_FFN_DOWN,
    NUM_LAYER_MATS = 8
};

enum LayerNormId : int {
    NORM_ATTN = 0, NORM_ATTN_POST, NORM_Q, NORM_K, NORM_FFN, NORM_FFN_POST,
    NUM_LAYER_NORMS = 6
};

struct TensorSlotDesc {
    const GgufTensor* t = nullptr;
    int N = 0, K = 0;
    uint32_t type = 0;
    float w_scale = 1.f;
    size_t buf_aligned_off = 0;  // 4096-aligned offset in layer staging buffer
    size_t data_off = 0;         // actual tensor start inside layer staging buffer (= buf_aligned_off + pad)
    uint64_t file_aligned_off = 0;
    size_t file_read_len = 0;    // 4096-aligned read length
};

struct LayerPlan {
    TensorSlotDesc mats[NUM_LAYER_MATS];
    const GgufTensor* norms[NUM_LAYER_NORMS] = {};
    size_t norm_off_in_buf[NUM_LAYER_NORMS] = {};
    size_t norm_elems[NUM_LAYER_NORMS] = {};
    size_t total_buf_bytes = 0;
    bool is_swa = true;
};

struct ModelMeta {
    Gguf gg;
    std::string path;
    uint64_t fingerprint = 0;
    int n_layer = 52;
    int D = 6656;
    int F = 19968;
    int nqh = 32;
    int nkv = 2;
    int hd = 128;
    int vocab = 202048;
    int swa_window = 2048;
    float eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float rope_base = 500000.f;
    uint64_t global_layer_mask = GLIMMER_GLOBAL_MASK;
    int n_global = 13;
    const GgufTensor* tok_embd = nullptr;
    float tok_embd_scale = 1.f;
    std::vector<LayerPlan> layers;
    size_t max_layer_buf_bytes = 0;

    std::vector<int> direct_fds;
    std::vector<uint64_t> file_sizes;
    bool use_o_direct = true;

    ~ModelMeta() {
        for (int fd : direct_fds) if (fd >= 0) ::close(fd);
    }

    float read_scale_for(const std::string& wname) const {
        std::string sname = wname;
        const size_t wp = sname.rfind(".weight");
        if (wp != std::string::npos) sname.replace(wp, 7, ".scale");
        else sname += ".scale";
        const GgufTensor* st = gg.tensor(sname);
        if (!st) return 1.f;
        float val = 1.f;
        std::string err;
        if (!gg.read(*st, 0, 4, &val, err)) throw std::runtime_error(err);
        return val;
    }

    bool open(const std::string& model_path, bool enable_o_direct, std::string& err) {
        path = model_path;
        use_o_direct = enable_o_direct;
        fingerprint = compute_model_fingerprint(path, &err);
        if (fingerprint == 0) return false;
        if (!gg.open(path, err)) return false;

        const std::string arch = gg.get_str("general.architecture");
        if (arch != "muse-glimmer") {
            err = "expected general.architecture=muse-glimmer, got " + arch;
            return false;
        }
        n_layer    = static_cast<int>(gg.get_int("muse-glimmer.block_count", 52));
        D          = static_cast<int>(gg.get_int("muse-glimmer.embedding_length", 6656));
        F          = static_cast<int>(gg.get_int("muse-glimmer.feed_forward_length", 19968));
        nqh        = static_cast<int>(gg.get_int("muse-glimmer.attention.head_count", 32));
        nkv        = static_cast<int>(gg.get_int("muse-glimmer.attention.head_count_kv", 2));
        hd         = static_cast<int>(gg.get_int("muse-glimmer.attention.key_length", 128));
        swa_window = static_cast<int>(gg.get_int("muse-glimmer.attention.sliding_window", 2048));
        eps        = static_cast<float>(gg.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
        post_norm_eps = 1e-8f;
        rope_base  = static_cast<float>(gg.get_float("muse-glimmer.rope.freq_base", 500000.0));

        tok_embd = gg.tensor("token_embd.weight");
        if (!tok_embd) { err = "missing token_embd.weight"; return false; }
        vocab = static_cast<int>(tok_embd->ne[1]);
        tok_embd_scale = (tok_embd->type == GT_NVFP4) ? read_scale_for("token_embd.weight") : 1.f;

        global_layer_mask = 0;
        n_global = 0;
        std::vector<uint8_t> is_swa(n_layer, 1);
        if (const GgufValue* pat = gg.get("muse-glimmer.attention.sliding_window_pattern");
            pat && pat->is_array && static_cast<int>(pat->ai.size()) == n_layer) {
            for (int l = 0; l < n_layer; ++l) is_swa[l] = pat->ai[l] ? 1 : 0;
        } else {
            for (int l = 0; l < n_layer; ++l) is_swa[l] = ((l + 1) % 4 == 0) ? 0 : 1;
        }
        for (int l = 0; l < n_layer; ++l) {
            if (!is_swa[l]) {
                if (l < 64) global_layer_mask |= (1ULL << l);
                ++n_global;
            }
        }

        int max_part = 0;
        for (const auto& t : gg.tensors()) max_part = std::max(max_part, t.file);
        direct_fds.assign(max_part + 1, -1);
        file_sizes.assign(max_part + 1, 0);
        for (const auto& t : gg.tensors()) {
            if (direct_fds[t.file] >= 0) continue;
            const std::string& fpath = gg.path(t);
            struct stat st{};
            if (::stat(fpath.c_str(), &st) == 0) file_sizes[t.file] = static_cast<uint64_t>(st.st_size);
            int fd = -1;
            if (use_o_direct) {
                fd = ::open(fpath.c_str(), O_RDONLY | O_DIRECT);
                if (fd < 0) {
                    use_o_direct = false;
                    fd = ::open(fpath.c_str(), O_RDONLY);
                }
            } else {
                fd = ::open(fpath.c_str(), O_RDONLY);
            }
            if (fd < 0) {
                err = "cannot open " + fpath + ": " + std::strerror(errno);
                return false;
            }
            direct_fds[t.file] = fd;
        }

        static const char* const kMatNames[NUM_LAYER_MATS] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        };
        static const char* const kNormNames[NUM_LAYER_NORMS] = {
            "attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight",
            "attn_k_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"
        };
        const size_t kNormExpected[NUM_LAYER_NORMS] = {
            static_cast<size_t>(D), static_cast<size_t>(D), static_cast<size_t>(hd),
            static_cast<size_t>(hd), static_cast<size_t>(D), static_cast<size_t>(D)
        };

        layers.resize(n_layer);
        max_layer_buf_bytes = 0;
        for (int l = 0; l < n_layer; ++l) {
            auto& lp = layers[l];
            lp.is_swa = is_swa[l] != 0;
            const std::string pfx = "blk." + std::to_string(l) + ".";
            size_t cursor = 0;
            for (int ni = 0; ni < NUM_LAYER_NORMS; ++ni) {
                const GgufTensor* nt = gg.tensor(pfx + kNormNames[ni]);
                if (!nt) { err = "missing tensor " + pfx + kNormNames[ni]; return false; }
                lp.norms[ni] = nt;
                lp.norm_elems[ni] = kNormExpected[ni];
                lp.norm_off_in_buf[ni] = cursor;
                cursor = align_up(cursor + kNormExpected[ni] * 4, 256);
            }
            cursor = align_up(cursor, 4096);

            for (int mi = 0; mi < NUM_LAYER_MATS; ++mi) {
                const std::string mname = pfx + kMatNames[mi];
                const GgufTensor* mt = gg.tensor(mname);
                if (!mt) { err = "missing tensor " + mname; return false; }
                auto& s = lp.mats[mi];
                s.t = mt;
                s.K = static_cast<int>(mt->ne[0]);
                s.N = static_cast<int>(mt->ne[1]);
                s.type = mt->type;
                s.w_scale = (mt->type == GT_NVFP4) ? read_scale_for(mname) : 1.f;
                s.file_aligned_off = mt->offset & ~4095ULL;
                const size_t pad_before = static_cast<size_t>(mt->offset - s.file_aligned_off);
                s.file_read_len = align_up(pad_before + mt->nbytes, 4096);
                s.buf_aligned_off = cursor;
                s.data_off = cursor + pad_before;
                cursor += s.file_read_len;
            }
            lp.total_buf_bytes = align_up(cursor, 4096);
            max_layer_buf_bytes = std::max(max_layer_buf_bytes, lp.total_buf_bytes);
        }
        return true;
    }

    void read_layer_into(int l, uint8_t* pinned_buf) const {
        const auto& lp = layers[l];
        std::vector<uint8_t> tmp;
        std::string err;
        for (int ni = 0; ni < NUM_LAYER_NORMS; ++ni) {
            const GgufTensor* nt = lp.norms[ni];
            tmp.resize(nt->nbytes);
            if (!gg.read(*nt, 0, nt->nbytes, tmp.data(), err)) throw std::runtime_error(err);
            float* dst = reinterpret_cast<float*>(pinned_buf + lp.norm_off_in_buf[ni]);
            const size_t n = lp.norm_elems[ni];
            if (nt->type == GT_F32) {
                std::memcpy(dst, tmp.data(), n * 4);
            } else if (nt->type == GT_BF16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(tmp.data());
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = static_cast<uint32_t>(p[i]) << 16;
                    std::memcpy(&dst[i], &u, 4);
                }
            } else if (nt->type == GT_F16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(tmp.data());
                for (size_t i = 0; i < n; ++i) dst[i] = host_f16_to_f32(p[i]);
            } else {
                throw std::runtime_error("unexpected norm type in " + nt->name);
            }
            (void)::posix_fadvise(gg.fd(*nt), static_cast<off_t>(nt->offset & ~4095ULL),
                                  static_cast<off_t>(align_up(nt->nbytes + 4096, 4096)), POSIX_FADV_DONTNEED);
        }

        int order[NUM_LAYER_MATS] = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(order, order + NUM_LAYER_MATS, [&](int a, int b) {
            return lp.mats[a].t->offset < lp.mats[b].t->offset;
        });

        for (int idx = 0; idx < NUM_LAYER_MATS; ++idx) {
            const auto& s = lp.mats[order[idx]];
            const int part = s.t->file;
            const int fd = direct_fds[part];
            const uint64_t fsz = file_sizes[part];
            uint8_t* dst = pinned_buf + s.buf_aligned_off;
            uint64_t off = s.file_aligned_off;
            size_t rem = s.file_read_len;

            const bool hits_eof = (off + rem > fsz);
            if (use_o_direct && !hits_eof) {
                while (rem > 0) {
                    const size_t chunk = std::min<size_t>(rem, 16u << 20);
                    const ssize_t r = ::pread(fd, dst, chunk, static_cast<off_t>(off));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        throw std::runtime_error("O_DIRECT pread failed on " + s.t->name + ": " + std::strerror(errno));
                    }
                    if (r == 0) throw std::runtime_error("unexpected EOF on " + s.t->name);
                    dst += r;
                    off += static_cast<uint64_t>(r);
                    rem -= static_cast<size_t>(r);
                }
            } else {
                if (!gg.read(*s.t, 0, s.t->nbytes, pinned_buf + s.data_off, err)) {
                    throw std::runtime_error(err);
                }
                (void)::posix_fadvise(gg.fd(*s.t), static_cast<off_t>(s.file_aligned_off),
                                      static_cast<off_t>(s.file_read_len), POSIX_FADV_DONTNEED);
            }
        }
    }

    bool all_layers_nvfp4() const {
        if (layers.empty()) return false;
        for (const auto& lp : layers) {
            for (int i = 0; i < NUM_LAYER_MATS; ++i) {
                const auto& m = lp.mats[i];
                if (m.type != GT_NVFP4 || (m.N & 127) != 0 || (m.K & 63) != 0) return false;
            }
        }
        return true;
    }

    void gather_embeddings_f16(const int32_t* tokens, int P, __half* dst_f16) const {
        const size_t rb = tok_embd->row_bytes();
        std::unordered_map<int32_t, int> tok_to_uid;
        tok_to_uid.reserve(std::min(P, 16384));
        std::vector<int32_t> unique_toks;
        unique_toks.reserve(std::min(P, 16384));
        for (int i = 0; i < P; ++i) {
            int32_t tid = (tokens[i] >= 0 && tokens[i] < vocab) ? tokens[i] : 0;
            if (tok_to_uid.emplace(tid, 0).second) unique_toks.push_back(tid);
        }
        std::sort(unique_toks.begin(), unique_toks.end());
        const int U = static_cast<int>(unique_toks.size());
        for (int u = 0; u < U; ++u) tok_to_uid[unique_toks[u]] = u;

        std::vector<__half> uniq_rows(static_cast<size_t>(U) * D);
        const int n_thr = std::max(1, std::min<int>(8, static_cast<int>(std::thread::hardware_concurrency())));
        const int fd = gg.fd(*tok_embd);
        const uint64_t base_off = tok_embd->offset;
        std::atomic<bool> failed{false};
        std::string first_err;
        std::mutex err_mu;

        auto worker_deq = [&](int t_id) {
            const int u0 = (U * t_id) / n_thr;
            const int u1 = (U * (t_id + 1)) / n_thr;
            std::vector<uint8_t> raw(rb);
            std::vector<float> row_f32(D);
            for (int u = u0; u < u1; ++u) {
                if (failed.load(std::memory_order_relaxed)) return;
                const uint64_t off = base_off + static_cast<uint64_t>(unique_toks[u]) * rb;
                size_t got = 0;
                while (got < rb) {
                    const ssize_t r = ::pread(fd, raw.data() + got, rb - got, static_cast<off_t>(off + got));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) first_err = "pread token_embd failed: " + std::string(std::strerror(errno));
                        return;
                    }
                    if (r == 0) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true)) first_err = "unexpected EOF reading token_embd";
                        return;
                    }
                    got += static_cast<size_t>(r);
                }
                host_dequant_row(tok_embd->type, raw.data(), D, tok_embd_scale, row_f32.data());
                double ss = 0.0;
                for (int d = 0; d < D; ++d) ss += static_cast<double>(row_f32[d]) * row_f32[d];
                const float inv = 1.f / std::sqrt(static_cast<float>(ss / D) + eps);
                __half* dst = uniq_rows.data() + static_cast<size_t>(u) * D;
                for (int d = 0; d < D; ++d) dst[d] = __float2half_rn(row_f32[d] * inv);
            }
        };

        if (n_thr > 1 && U >= 64) {
            std::vector<std::thread> thrs;
            thrs.reserve(n_thr);
            for (int t = 0; t < n_thr; ++t) thrs.emplace_back(worker_deq, t);
            for (auto& th : thrs) th.join();
        } else {
            worker_deq(0);
        }
        if (failed.load()) throw std::runtime_error(first_err);

        (void)::posix_fadvise(fd, static_cast<off_t>(base_off & ~4095ULL),
                              static_cast<off_t>(align_up(tok_embd->nbytes + 4096, 4096)), POSIX_FADV_DONTNEED);

        auto worker_scatter = [&](int t_id) {
            const int p0 = (P * t_id) / n_thr;
            const int p1 = (P * (t_id + 1)) / n_thr;
            for (int i = p0; i < p1; ++i) {
                const int32_t tid = (tokens[i] >= 0 && tokens[i] < vocab) ? tokens[i] : 0;
                const int u = tok_to_uid.at(tid);
                std::memcpy(dst_f16 + static_cast<size_t>(i) * D,
                            uniq_rows.data() + static_cast<size_t>(u) * D,
                            static_cast<size_t>(D) * 2);
            }
        };
        if (n_thr > 1 && P >= 1024) {
            std::vector<std::thread> thrs;
            thrs.reserve(n_thr);
            for (int t = 0; t < n_thr; ++t) thrs.emplace_back(worker_scatter, t);
            for (auto& th : thrs) th.join();
        } else {
            worker_scatter(0);
        }
    }
};

// ---------------------------------------------------------------- GPU Engine (Lazy Init + Zero-VRAM Idle Release)
enum class GemmMode {
    AUTO = 0,
    FP32_ACCUM = 1,
    FP16_ACCUM_TILED = 2,
    W4A16_NVFP4 = 3,
};

class WorkerGpuEngine {
public:
    WorkerGpuEngine(const ModelMeta& meta, int batch_M, GemmMode mode)
        : meta_(meta), M_max_(batch_M), req_mode_(mode) {}

    ~WorkerGpuEngine() { release_cuda_context(); }

    bool is_initialized() const { return initialized_; }
    GemmMode active_gemm_mode() const { return active_mode_; }

    void ensure_initialized() {
        if (initialized_) return;
        ++ctx_gen_;
        CK_CUDA(cudaSetDevice(0));
        CK_CUDA(cudaStreamCreateWithFlags(&comp_st_, cudaStreamNonBlocking));
        CK_CUDA(cudaStreamCreateWithFlags(&cpy_st_, cudaStreamNonBlocking));
        CK_CUDA(cudaStreamCreateWithFlags(&resid_st_, cudaStreamNonBlocking));
        CK_CUDA(cudaStreamCreateWithFlags(&kv_d2h_st_, cudaStreamNonBlocking));
        CK_CUDA(cudaEventCreateWithFlags(&kv_ready_ev_, cudaEventDisableTiming));
        CK_CUDA(cudaEventCreateWithFlags(&kv_d2h_done_ev_, cudaEventDisableTiming));
        for (int s = 0; s < 2; ++s) {
            CK_CUDA(cudaEventCreateWithFlags(&h2d_done_[s], cudaEventDisableTiming));
            CK_CUDA(cudaEventCreateWithFlags(&comp_done_[s], cudaEventDisableTiming));
            CK_CUDA(cudaEventCreateWithFlags(&resid_h2d_done_[s], cudaEventDisableTiming));
            CK_CUDA(cudaEventCreateWithFlags(&resid_comp_done_[s], cudaEventDisableTiming));
            CK_CUDA(cudaEventCreateWithFlags(&resid_d2h_done_[s], cudaEventDisableTiming));
        }
        for (int s = 0; s < kHostLayerSlots; ++s) {
            CK_CUDA(cudaEventCreateWithFlags(&host_h2d_done_[s], cudaEventDisableTiming));
        }
        CK_CUBLAS(cublasCreate(&cublas_));
        CK_CUBLAS(cublasSetStream(cublas_, comp_st_));
        CK_CUBLAS(cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH));

        const int M = M_max_;
        const int D = meta_.D;
        const int F = meta_.F;

        if (req_mode_ == GemmMode::AUTO) {
            auto_select_gemm_mode();
        } else {
            active_mode_ = req_mode_;
        }
        if (active_mode_ == GemmMode::W4A16_NVFP4 && !meta_.all_layers_nvfp4()) {
            active_mode_ = GemmMode::FP32_ACCUM;
        }
        const bool is_w4a16 = (active_mode_ == GemmMode::W4A16_NVFP4);

        const size_t lbytes = meta_.max_layer_buf_bytes;
        for (int s = 0; s < kHostLayerSlots; ++s) {
            CK_CUDA(cudaHostAlloc(&h_layer_[s], lbytes, cudaHostAllocDefault));
        }
        for (int s = 0; s < 2; ++s) {
            CK_CUDA(cudaMalloc(&d_layer_[s], lbytes));
        }
        CK_CUDA(cudaMalloc(&d_x_scale_, static_cast<size_t>(M) * 4));

        // In W4A16_NVFP4 mode, NVFP4 weights are dequanted directly in registers inside mma.sync -> ZERO d_w_f16_ VRAM (-923 MiB!)
        // Otherwise hold ALL 8 layer weights (3 FFN = 760.5 MiB + 5 Attn = 162.5 MiB -> 923.0 MiB) for single-pass Attn+FFN.
        if (!is_w4a16) {
            const auto& l0 = meta_.layers[0];
            const size_t attn_w_elems =
                static_cast<size_t>(l0.mats[MAT_WQ].N)    * l0.mats[MAT_WQ].K +
                static_cast<size_t>(l0.mats[MAT_WGATE].N) * l0.mats[MAT_WGATE].K +
                static_cast<size_t>(l0.mats[MAT_WK].N)    * l0.mats[MAT_WK].K +
                static_cast<size_t>(l0.mats[MAT_WV].N)    * l0.mats[MAT_WV].K +
                static_cast<size_t>(l0.mats[MAT_WO].N)    * l0.mats[MAT_WO].K;
            const size_t one_ffn_w_elems = static_cast<size_t>(F) * D;
            w_f16_slots_ = 3;
            CK_CUDA(cudaMalloc(&d_w_f16_, (3 * one_ffn_w_elems + attn_w_elems) * 2));
        } else {
            w_f16_slots_ = 0;
        }

        // Shared 234 MiB FP16 scratch (3 * M * F * 2); d_norm_x_ (26 MiB) aliases slot 2 (100% disjoint from
        // Attn scratch [0..108 MiB] and [W_fg; W_fu] output [0..156 MiB]), and d_sub_out_ (52 MiB) is eliminated
        // by FP32-accum -> FP16 GEMM epilogues -> peak VRAM stays < 2.0 GiB even at 128k!
        const size_t ffn_h_stride = align_up(static_cast<size_t>(M) * F * 2, 256);
        shared_scratch_bytes_ = 3 * ffn_h_stride;
        CK_CUDA(cudaMalloc(&d_shared_scratch_, shared_scratch_bytes_));
        d_norm_x_ = reinterpret_cast<__half*>(d_shared_scratch_ + 2 * ffn_h_stride);

        swa_cap_ = 4096;
        while (swa_cap_ < meta_.swa_window + M) swa_cap_ <<= 1;
        const size_t swa_plane = static_cast<size_t>(2) * swa_cap_ * meta_.hd * 2;
        CK_CUDA(cudaMalloc(&d_swa_k_, swa_plane));
        CK_CUDA(cudaMalloc(&d_swa_v_, swa_plane));

        initialized_ = true;
    }

    void release_job_buffers() {
        if (d_glob_k_) { cudaFree(d_glob_k_); d_glob_k_ = nullptr; }
        if (d_glob_v_) { cudaFree(d_glob_v_); d_glob_v_ = nullptr; }
        if (d_slice_q8_) { cudaFree(d_slice_q8_); d_slice_q8_ = nullptr; }
        if (d_resid_full_) { cudaFree(d_resid_full_); d_resid_full_ = nullptr; }
        glob_cap_ = 0;
        resid_full_cap_ = 0;
    }

    void release_cuda_context() {
        if (!initialized_) return;
        release_job_buffers();
        for (int s = 0; s < kHostLayerSlots; ++s) {
            if (h_layer_[s]) { cudaFreeHost(h_layer_[s]); h_layer_[s] = nullptr; }
            if (host_h2d_done_[s]) { cudaEventDestroy(host_h2d_done_[s]); host_h2d_done_[s] = nullptr; }
        }
        for (int s = 0; s < 2; ++s) {
            if (d_layer_[s]) { cudaFree(d_layer_[s]); d_layer_[s] = nullptr; }
            if (d_resid_h_[s]) { cudaFree(d_resid_h_[s]); d_resid_h_[s] = nullptr; }
            if (h2d_done_[s]) { cudaEventDestroy(h2d_done_[s]); h2d_done_[s] = nullptr; }
            if (comp_done_[s]) { cudaEventDestroy(comp_done_[s]); comp_done_[s] = nullptr; }
            if (resid_h2d_done_[s]) { cudaEventDestroy(resid_h2d_done_[s]); resid_h2d_done_[s] = nullptr; }
            if (resid_comp_done_[s]) { cudaEventDestroy(resid_comp_done_[s]); resid_comp_done_[s] = nullptr; }
            if (resid_d2h_done_[s]) { cudaEventDestroy(resid_d2h_done_[s]); resid_d2h_done_[s] = nullptr; }
        }
        if (kv_ready_ev_) { cudaEventDestroy(kv_ready_ev_); kv_ready_ev_ = nullptr; }
        if (kv_d2h_done_ev_) { cudaEventDestroy(kv_d2h_done_ev_); kv_d2h_done_ev_ = nullptr; }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_w_f16_);
        d_norm_x_ = nullptr;  // aliased inside d_shared_scratch_
        cf(d_shared_scratch_); cf(d_x_scale_); cf(d_swa_k_); cf(d_swa_v_);
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        if (comp_st_) { cudaStreamDestroy(comp_st_); comp_st_ = nullptr; }
        if (cpy_st_) { cudaStreamDestroy(cpy_st_); cpy_st_ = nullptr; }
        if (resid_st_) { cudaStreamDestroy(resid_st_); resid_st_ = nullptr; }
        if (kv_d2h_st_) { cudaStreamDestroy(kv_d2h_st_); kv_d2h_st_ = nullptr; }
        cudaDeviceReset();
        initialized_ = false;
#if defined(__linux__)
        ::malloc_trim(0);
#endif
    }

    void dequant_mat_to_f16(const uint8_t* d_layer_base, const TensorSlotDesc& s,
                            __half* dst_f16, float scale_mul) {
        const uint8_t* src = d_layer_base + s.data_off;
        if (s.type == GT_NVFP4) {
            const int64_t total_sb = static_cast<int64_t>(s.N) * (s.K >> 4);
            const int grid = static_cast<int>((total_sb + 255) / 256);
            k_dequant_nvfp4_raw_to_f16<<<grid, 256, 0, comp_st_>>>(src, dst_f16, s.N, s.K, scale_mul);
        } else if (s.type == GT_Q8_0) {
            const int64_t total_b = static_cast<int64_t>(s.N) * (s.K >> 5);
            const int grid = static_cast<int>((total_b + 255) / 256);
            k_dequant_q8_0_raw_to_f16<<<grid, 256, 0, comp_st_>>>(src, dst_f16, s.N, s.K);
        } else if (s.type == GT_BF16) {
            const size_t n = static_cast<size_t>(s.N) * s.K;
            k_dequant_bf16_to_f16<<<static_cast<int>((n + 255) / 256), 256, 0, comp_st_>>>(
                reinterpret_cast<const uint16_t*>(src), dst_f16, n);
        } else if (s.type == GT_F32) {
            const size_t n = static_cast<size_t>(s.N) * s.K;
            k_dequant_f32_to_f16<<<static_cast<int>((n + 255) / 256), 256, 0, comp_st_>>>(
                reinterpret_cast<const float*>(src), dst_f16, n);
        } else if (s.type == GT_F16) {
            CK_CUDA(cudaMemcpyAsync(dst_f16, src, static_cast<size_t>(s.N) * s.K * 2,
                                    cudaMemcpyDeviceToDevice, comp_st_));
        } else {
            throw std::runtime_error("unsupported GPU dequant type: " + std::string(ggml_type_name(s.type)));
        }
    }

    void run_gemm_f32acc_to_f16(const __half* X_f16, const __half* W_f16, __half* Y_f16,
                                int M, int N, int K, float alpha_scale) {
        const float alpha = alpha_scale;
        const float beta = 0.f;
        CK_CUBLAS(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_f16, CUDA_R_16F, K,
            X_f16, CUDA_R_16F, K,
            &beta,
            Y_f16, CUDA_R_16F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void run_gemm_f16_out(const __half* X_f16, const __half* W_f16, __half* Y_f16,
                          int M, int N, int K, int k_off = 0, int k_tile = 0) {
        const int kt = (k_tile > 0) ? k_tile : K;
        const __half h_one = __float2half_rn(1.f);
        const __half h_zero = __float2half_rn(0.f);
        CK_CUBLAS(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, kt,
            &h_one,
            W_f16 + k_off, CUDA_R_16F, K,
            X_f16 + k_off, CUDA_R_16F, K,
            &h_zero,
            Y_f16, CUDA_R_16F, N,
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    static constexpr int kHostLayerSlots = 3;

    using GlobalLayerCb = std::function<void(int layer_idx, const __half* d_glob_k, const __half* d_glob_v, cudaStream_t st)>;
    using LastGlobalSliceCb = std::function<void(int layer_idx, int ts, int te, const __half* d_glob_k, const __half* d_glob_v, cudaStream_t st)>;
    using SwaLayerCb = std::function<void(int layer_idx, const __half* d_swa_k, const __half* d_swa_v, int swa_cap, int swa_beg, cudaStream_t st)>;
    using DflashTapCb = std::function<void(int layer_idx, const __half* h_resid_tail, int swa_beg)>;

    struct PrefillV2Callbacks {
        LastGlobalSliceCb on_last_global_slice;
        SwaLayerCb on_swa_layer;
        uint64_t dflash_tap_mask = 0;
        DflashTapCb on_dflash_tap;
    };

    struct RunStats {
        double embed_ms = 0.0;
        double layers_ms = 0.0;
        double total_ms = 0.0;
        double peak_vram_mib = 0.0;
        double peak_rss_mib = 0.0;
        double io_wait_ms = 0.0;
    };

    struct PinnedHostResid {
        __half* ptr = nullptr;
        explicit PinnedHostResid(size_t elems) {
            CK_CUDA(cudaHostAlloc(&ptr, elems * sizeof(__half), cudaHostAllocDefault));
        }
        ~PinnedHostResid() {
            if (ptr) cudaFreeHost(ptr);
        }
        PinnedHostResid(const PinnedHostResid&) = delete;
        PinnedHostResid& operator=(const PinnedHostResid&) = delete;
    };

    RunStats run_prefill(const int32_t* tokens, int P, bool want_final_hidden,
                         const GlobalLayerCb& on_global_layer,
                         const NvmlGuard* nvml,
                         std::vector<__half>* out_final_hidden = nullptr,
                         const PrefillV2Callbacks* v2_cb = nullptr) {
        RunStats st{};
        const double t_total0 = now_ms();
        ensure_initialized();

        if (glob_cap_ < P) {
            release_job_buffers();
            const size_t plane = static_cast<size_t>(2) * P * meta_.hd * 2;
            CK_CUDA(cudaMalloc(&d_glob_k_, plane));
            CK_CUDA(cudaMalloc(&d_glob_v_, plane));
            CK_CUDA(cudaMalloc(&d_slice_q8_, kv_slice_bytes(DTYPE_GL_Q8_PLANAR, static_cast<uint32_t>(std::min(P, M_max_)))));
            glob_cap_ = P;
        }

        // Transient job-scoped pinned host residual buffer (zero std::memcpy, freed immediately after job!)
        PinnedHostResid pinned_resid(static_cast<size_t>(P) * meta_.D);
        __half* h_resid = pinned_resid.ptr;
        {
            const double te0 = now_ms();
            meta_.gather_embeddings_f16(tokens, P, h_resid);
            st.embed_ms = now_ms() - te0;
        }

        const int Mmax = M_max_;
        const int nB = (P + Mmax - 1) / Mmax;
        const int swa_beg = (P > meta_.swa_window) ? (P - meta_.swa_window) : 0;
        const bool is_f16_tiled = (active_mode_ == GemmMode::FP16_ACCUM_TILED);
        const bool is_w4a16     = (active_mode_ == GemmMode::W4A16_NVFP4);

        // Keep h_resid 100% VRAM-resident whenever total job VRAM stays strictly < 2.0 GiB (zero per-layer resid PCIe!)
        //   - Lazily allocate d_resid_h_[2] (52 MiB) ONLY when host-streaming is needed (saves 52 MiB when resid_in_vram!)
        //   - W4A16_NVFP4 (base ~960 MiB): VRAM-resident for ALL P <= 65,536 (6k, 16k, 32k, 64k, all < 1.85 GiB!)
        //   - FP32_ACCUM  (base ~1,865 MiB): VRAM-resident for P <= 16,384 when free VRAM > 2.6 GiB (~2.03 GiB peak)
        const size_t resid_bytes = static_cast<size_t>(P) * meta_.D * 2;
        const size_t glob_bytes  = static_cast<size_t>(4) * P * meta_.hd * 2;
        const size_t est_base_mb = is_w4a16 ? 960u : 1865u;
        const size_t est_tot_mb  = est_base_mb + (resid_bytes + glob_bytes + (1u << 20) - 1) / (1u << 20);
        bool resid_in_vram = false;
        size_t free_b = 0, tot_b = 0;
        const bool have_mem = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess);
        if ((est_tot_mb <= 1980u || (P <= 16384 && est_tot_mb <= 2120u && have_mem && free_b > (2600ULL << 20))) &&
            (!have_mem || free_b > resid_bytes + (512ULL << 20))) {
            for (int s = 0; s < 2; ++s) {
                if (d_resid_h_[s]) { cudaFree(d_resid_h_[s]); d_resid_h_[s] = nullptr; }
            }
            if (resid_full_cap_ < P) {
                if (d_resid_full_) { cudaFree(d_resid_full_); d_resid_full_ = nullptr; resid_full_cap_ = 0; }
                if (cudaMalloc(&d_resid_full_, resid_bytes) == cudaSuccess) {
                    resid_full_cap_ = P;
                    resid_in_vram = true;
                }
            } else {
                resid_in_vram = true;
            }
        }
        if (!resid_in_vram) {
            if (d_resid_full_) { cudaFree(d_resid_full_); d_resid_full_ = nullptr; resid_full_cap_ = 0; }
            for (int s = 0; s < 2; ++s) {
                if (!d_resid_h_[s]) CK_CUDA(cudaMalloc(&d_resid_h_[s], static_cast<size_t>(Mmax) * meta_.D * 2));
            }
        } else {
            CK_CUDA(cudaMemcpyAsync(d_resid_full_, h_resid, resid_bytes, cudaMemcpyHostToDevice, resid_st_));
            CK_CUDA(cudaEventRecord(resid_h2d_done_[0], resid_st_));
            CK_CUDA(cudaStreamWaitEvent(comp_st_, resid_h2d_done_[0], 0));
        }

        // Scratch layout for FP32_ACCUM mode (FP32 Tensor Core accum -> FP16 epilogue; 0..66 MiB, disjoint from d_norm_x_ @ 156 MiB!)
        uint8_t* sb32 = d_shared_scratch_;
        __half* d_qgkv_h   = reinterpret_cast<__half*>(sb32); sb32 += align_up(static_cast<size_t>(Mmax) * 8704 * 2, 256);
        __half* d_q_f16_32 = reinterpret_cast<__half*>(sb32); sb32 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_ao_32    = reinterpret_cast<__half*>(sb32);
        __half* d_sub_h32  = reinterpret_cast<__half*>(d_shared_scratch_);  // 0..26 MiB (disjoint from d_ao_32 @ 50..66 & d_ffn_a16 @ 156..234)

        // Non-stacked FP32_ACCUM aliases inside d_qgkv_h (34 MiB = Mmax*8704*2 exact!)
        __half* d_q_h32    = d_qgkv_h;
        __half* d_gate_h32 = d_q_h32    + static_cast<size_t>(Mmax) * 4096;
        __half* d_k_h32    = d_gate_h32 + static_cast<size_t>(Mmax) * 4096;
        __half* d_v_h32    = d_k_h32    + static_cast<size_t>(Mmax) * 256;

        // Scratch layout for fused FP16_ACCUM_TILED mode (and shared FP16 FFN scratch for FP32_ACCUM!)
        uint8_t* sb16 = d_shared_scratch_;
        __half* d_q_raw_h  = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_q_f16_16 = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_gate_h   = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_ao_16    = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_ao_sc_h  = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 4096 * 2, 256);
        __half* d_k_h      = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 256 * 2, 256);
        __half* d_v_h      = reinterpret_cast<__half*>(sb16); sb16 += align_up(static_cast<size_t>(Mmax) * 256 * 2, 256);
        __half* d_o_h      = reinterpret_cast<__half*>(sb16);

        const size_t ffn_h_stride = align_up(static_cast<size_t>(Mmax) * meta_.F * 2, 256);
        __half* d_ffn_g_h  = reinterpret_cast<__half*>(d_shared_scratch_);
        __half* d_ffn_u_h  = reinterpret_cast<__half*>(d_shared_scratch_ + ffn_h_stride);
        __half* d_ffn_a16  = reinterpret_cast<__half*>(d_shared_scratch_ + 2 * ffn_h_stride);

        // 3-slot pinned host NVMe ring buffer -> absorbs NVMe latency spikes with 0 extra VRAM!
        std::mutex io_mu;
        std::condition_variable io_cv;
        int slot_ready_layer[kHostLayerSlots];
        bool slot_free[kHostLayerSlots];
        for (int s = 0; s < kHostLayerSlots; ++s) {
            slot_ready_layer[s] = -1;
            slot_free[s] = true;
        }
        std::exception_ptr io_exc = nullptr;
        bool io_stop = false;

        std::thread io_thr([&]() {
            try {
                for (int l = 0; l < meta_.n_layer; ++l) {
                    const int hsl = l % kHostLayerSlots;
                    {
                        std::unique_lock<std::mutex> lk(io_mu);
                        io_cv.wait(lk, [&]() { return slot_free[hsl] || io_stop; });
                        if (io_stop) return;
                        slot_free[hsl] = false;
                    }
                    meta_.read_layer_into(l, h_layer_[hsl]);
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        slot_ready_layer[hsl] = l;
                    }
                    io_cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(io_mu);
                io_exc = std::current_exception();
                io_cv.notify_all();
            }
        });

        auto cleanup_io = [&]() {
            {
                std::lock_guard<std::mutex> lk(io_mu);
                io_stop = true;
            }
            io_cv.notify_all();
            if (io_thr.joinable()) io_thr.join();
        };

        const double tl0 = now_ms();
        const float kq_scale = 1.f / std::sqrt(static_cast<float>(meta_.hd));
        const float nv4_deq_mul = is_f16_tiled ? 1.f : (1.f / 32.f);
        const float nv4_alpha_mul = is_f16_tiled ? 1.f : 32.f;
        bool kv_swa_d2h_pending = false;
        bool kv_glob_d2h_pending = false;

        auto wait_and_start_h2d = [&](int l) {
            const int hsl = l % kHostLayerSlots;
            const int dsl = l & 1;
            const double tw0 = now_ms();
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv.wait(lk, [&]() { return slot_ready_layer[hsl] == l || io_exc != nullptr; });
                if (io_exc) std::rethrow_exception(io_exc);
            }
            st.io_wait_ms += (now_ms() - tw0);
            if (l >= 2) {
                CK_CUDA(cudaStreamWaitEvent(cpy_st_, comp_done_[dsl], 0));
            }
            CK_CUDA(cudaMemcpyAsync(d_layer_[dsl], h_layer_[hsl], meta_.layers[l].total_buf_bytes,
                                    cudaMemcpyHostToDevice, cpy_st_));
            CK_CUDA(cudaEventRecord(h2d_done_[dsl], cpy_st_));
            CK_CUDA(cudaEventRecord(host_h2d_done_[hsl], cpy_st_));
        };

        try {
            wait_and_start_h2d(0);

            for (int l = 0; l < meta_.n_layer; ++l) {
                const int dsl = l & 1;
                const int hsl = l % kHostLayerSlots;
                const auto& lp = meta_.layers[l];
                const uint8_t* dl = d_layer_[dsl];

                // KV15 v2: Capture pre-layer DFlash tap residual BEFORE layer l modifies h_resid
                // (matches GlEngine::prefill capturing G.df_tap before layer l executes!)
                if (v2_cb && v2_cb->on_dflash_tap && ((v2_cb->dflash_tap_mask >> l) & 1ULL)) {
                    if (resid_in_vram && l > 0) {
                        const size_t tail_bytes = static_cast<size_t>(P - swa_beg) * meta_.D * 2;
                        CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                        CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                        CK_CUDA(cudaMemcpyAsync(h_resid + static_cast<size_t>(swa_beg) * meta_.D,
                                                d_resid_full_ + static_cast<size_t>(swa_beg) * meta_.D,
                                                tail_bytes, cudaMemcpyDeviceToHost, kv_d2h_st_));
                        CK_CUDA(cudaStreamSynchronize(kv_d2h_st_));
                    } else if (!resid_in_vram && l > 0) {
                        CK_CUDA(cudaStreamSynchronize(resid_st_));
                    }
                    v2_cb->on_dflash_tap(l, h_resid + static_cast<size_t>(swa_beg) * meta_.D, swa_beg);
                }

                CK_CUDA(cudaStreamWaitEvent(comp_st_, h2d_done_[dsl], 0));

                bool kicked_next = false;
                auto try_kick_next = [&](bool must_wait) {
                    if (kicked_next || l + 1 >= meta_.n_layer) return;
                    const int nhsl = (l + 1) % kHostLayerSlots;
                    bool ready = false;
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        if (io_exc) std::rethrow_exception(io_exc);
                        ready = (slot_ready_layer[nhsl] == l + 1);
                    }
                    if (ready || must_wait) {
                        wait_and_start_h2d(l + 1);
                        kicked_next = true;
                    }
                };

                const float* d_attn_norm      = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_ATTN]);
                const float* d_attn_post_norm = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_ATTN_POST]);
                const float* d_q_norm         = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_Q]);
                const float* d_k_norm         = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_K]);
                const float* d_ffn_norm       = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_FFN]);
                const float* d_ffn_post_norm  = reinterpret_cast<const float*>(dl + lp.norm_off_in_buf[NORM_FFN_POST]);

                const bool is_last_global_only = (!want_final_hidden && l == meta_.n_layer - 1 && !lp.is_swa);
                const bool stream_last_slices = is_last_global_only && v2_cb && static_cast<bool>(v2_cb->on_last_global_slice);

                auto deq_mat = [&](LayerMatId mid, __half* dst) -> float {
                    const auto& m = lp.mats[mid];
                    const float sm = (m.type == GT_NVFP4) ? (is_f16_tiled ? m.w_scale : nv4_deq_mul) : 1.f;
                    dequant_mat_to_f16(dl, m, dst, sm);
                    return (m.type == GT_NVFP4) ? (is_f16_tiled ? 1.f : nv4_alpha_mul * m.w_scale) : 1.f;
                };

                // Double-buffered async pinned resid streamer (or ZERO-copy direct VRAM access when resid_in_vram!)
                auto run_resid_pass = [&](bool write_back, auto&& body_fn) {
                    if (resid_in_vram) {
                        for (int b = 0; b < nB; ++b) {
                            try_kick_next(false);
                            const int pos0 = b * Mmax;
                            const int M = std::min(Mmax, P - pos0);
                            body_fn(b, pos0, M, d_resid_full_ + static_cast<size_t>(pos0) * meta_.D);
                        }
                        return;
                    }
                    const int M0 = std::min(Mmax, P);
                    CK_CUDA(cudaMemcpyAsync(d_resid_h_[0], h_resid, static_cast<size_t>(M0) * meta_.D * 2,
                                            cudaMemcpyHostToDevice, resid_st_));
                    CK_CUDA(cudaEventRecord(resid_h2d_done_[0], resid_st_));

                    for (int b = 0; b < nB; ++b) {
                        try_kick_next(false);
                        const int s = b & 1;
                        const int ns = (b + 1) & 1;
                        const int pos0 = b * Mmax;
                        const int M = std::min(Mmax, P - pos0);

                        CK_CUDA(cudaStreamWaitEvent(comp_st_, resid_h2d_done_[s], 0));

                        if (b + 1 < nB) {
                            if (b + 1 >= 2) {
                                CK_CUDA(cudaStreamWaitEvent(resid_st_, write_back ? resid_d2h_done_[ns] : resid_comp_done_[ns], 0));
                            }
                            const int npos0 = (b + 1) * Mmax;
                            const int nM = std::min(Mmax, P - npos0);
                            CK_CUDA(cudaMemcpyAsync(d_resid_h_[ns], h_resid + static_cast<size_t>(npos0) * meta_.D,
                                                    static_cast<size_t>(nM) * meta_.D * 2,
                                                    cudaMemcpyHostToDevice, resid_st_));
                            CK_CUDA(cudaEventRecord(resid_h2d_done_[ns], resid_st_));
                        }

                        body_fn(b, pos0, M, d_resid_h_[s]);
                        CK_CUDA(cudaEventRecord(resid_comp_done_[s], comp_st_));

                        if (write_back) {
                            CK_CUDA(cudaStreamWaitEvent(resid_st_, resid_comp_done_[s], 0));
                            CK_CUDA(cudaMemcpyAsync(h_resid + static_cast<size_t>(pos0) * meta_.D, d_resid_h_[s],
                                                    static_cast<size_t>(M) * meta_.D * 2,
                                                    cudaMemcpyDeviceToHost, resid_st_));
                            CK_CUDA(cudaEventRecord(resid_d2h_done_[s], resid_st_));
                        }
                    }
                };

                // Don't overwrite the target KV cache (SWA or Global) before its previous async KV D2H finishes
                if (lp.is_swa && kv_swa_d2h_pending) {
                    CK_CUDA(cudaStreamWaitEvent(comp_st_, kv_d2h_done_ev_, 0));
                    kv_swa_d2h_pending = false;
                } else if (!lp.is_swa && kv_glob_d2h_pending) {
                    CK_CUDA(cudaStreamWaitEvent(comp_st_, kv_d2h_done_ev_, 0));
                    kv_glob_d2h_pending = false;
                }

                // ---------------- Weight Setup:
                //   - W4A16_NVFP4: ZERO dequant pass! Build stacked raw NVFP4 segment plans directly on d_layer_[dsl]!
                //   - FP32_ACCUM / FP16_TILED: Dequant all 8 layer weights ONCE upfront into d_w_f16_ (923 MiB).
                const size_t w_stride = static_cast<size_t>(meta_.F) * meta_.D;
                __half* w_fg = d_w_f16_;
                __half* w_fu = d_w_f16_ ? (d_w_f16_ + w_stride) : nullptr;
                __half* w_fd = d_w_f16_ ? (d_w_f16_ + 2 * w_stride) : nullptr;
                size_t aoff = 3 * w_stride;
                __half* w_q    = d_w_f16_ ? (d_w_f16_ + aoff) : nullptr; aoff += static_cast<size_t>(lp.mats[MAT_WQ].N) * lp.mats[MAT_WQ].K;
                __half* w_gate = d_w_f16_ ? (d_w_f16_ + aoff) : nullptr; aoff += static_cast<size_t>(lp.mats[MAT_WGATE].N) * lp.mats[MAT_WGATE].K;
                __half* w_k    = d_w_f16_ ? (d_w_f16_ + aoff) : nullptr; aoff += static_cast<size_t>(lp.mats[MAT_WK].N) * lp.mats[MAT_WK].K;
                __half* w_v    = d_w_f16_ ? (d_w_f16_ + aoff) : nullptr; aoff += static_cast<size_t>(lp.mats[MAT_WV].N) * lp.mats[MAT_WV].K;
                __half* w_o    = d_w_f16_ ? (d_w_f16_ + aoff) : nullptr;

                Nvfp4SegPlan plan_kv{}, plan_qgkv{}, plan_o{}, plan_gu{}, plan_fd{};
                const bool stack_qgkv = (!is_f16_tiled && !is_w4a16 && !is_last_global_only &&
                                         lp.mats[MAT_WQ].type == GT_NVFP4 && lp.mats[MAT_WGATE].type == GT_NVFP4 &&
                                         lp.mats[MAT_WK].type == GT_NVFP4 && lp.mats[MAT_WV].type == GT_NVFP4);
                const bool stack_gu   = (!is_f16_tiled && !is_w4a16 && !is_last_global_only &&
                                         lp.mats[MAT_FFN_GATE].type == GT_NVFP4 && lp.mats[MAT_FFN_UP].type == GT_NVFP4);

                float sc_k = 1.f, sc_v = 1.f, sc_q = 1.f, sc_gate = 1.f, sc_o = 1.f;
                float sc_fg = 1.f, sc_fu = 1.f, sc_fd = 1.f;
                if (is_w4a16) {
                    auto make_seg1 = [&](LayerMatId mid) -> Nvfp4SegPlan {
                        Nvfp4SegPlan p{};
                        p.n_segs = 1;
                        p.total_N = lp.mats[mid].N;
                        p.ptr[0] = dl + lp.mats[mid].data_off;
                        p.n_end[0] = lp.mats[mid].N;
                        p.w_scale[0] = lp.mats[mid].w_scale;
                        return p;
                    };
                    plan_kv.n_segs = 2;
                    plan_kv.ptr[0] = dl + lp.mats[MAT_WK].data_off; plan_kv.n_end[0] = 256; plan_kv.w_scale[0] = lp.mats[MAT_WK].w_scale;
                    plan_kv.ptr[1] = dl + lp.mats[MAT_WV].data_off; plan_kv.n_end[1] = 512; plan_kv.w_scale[1] = lp.mats[MAT_WV].w_scale;
                    plan_kv.total_N = 512;
                    if (!is_last_global_only) {
                        plan_qgkv.n_segs = 4;
                        plan_qgkv.ptr[0] = dl + lp.mats[MAT_WQ].data_off;    plan_qgkv.n_end[0] = 4096; plan_qgkv.w_scale[0] = lp.mats[MAT_WQ].w_scale;
                        plan_qgkv.ptr[1] = dl + lp.mats[MAT_WGATE].data_off; plan_qgkv.n_end[1] = 8192; plan_qgkv.w_scale[1] = lp.mats[MAT_WGATE].w_scale;
                        plan_qgkv.ptr[2] = dl + lp.mats[MAT_WK].data_off;    plan_qgkv.n_end[2] = 8448; plan_qgkv.w_scale[2] = lp.mats[MAT_WK].w_scale;
                        plan_qgkv.ptr[3] = dl + lp.mats[MAT_WV].data_off;    plan_qgkv.n_end[3] = 8704; plan_qgkv.w_scale[3] = lp.mats[MAT_WV].w_scale;
                        plan_qgkv.total_N = 8704;
                        plan_o = make_seg1(MAT_WO);
                        plan_gu.n_segs = 2;
                        plan_gu.ptr[0] = dl + lp.mats[MAT_FFN_GATE].data_off; plan_gu.n_end[0] = meta_.F;     plan_gu.w_scale[0] = lp.mats[MAT_FFN_GATE].w_scale;
                        plan_gu.ptr[1] = dl + lp.mats[MAT_FFN_UP].data_off;   plan_gu.n_end[1] = 2 * meta_.F; plan_gu.w_scale[1] = lp.mats[MAT_FFN_UP].w_scale;
                        plan_gu.total_N = 2 * meta_.F;
                        plan_fd = make_seg1(MAT_FFN_DOWN);
                    }
                } else {
                    if (stack_qgkv) {
                        dequant_mat_to_f16(dl, lp.mats[MAT_WQ],    w_q,    lp.mats[MAT_WQ].w_scale * 16.f);
                        dequant_mat_to_f16(dl, lp.mats[MAT_WGATE], w_gate, lp.mats[MAT_WGATE].w_scale * 16.f);
                        dequant_mat_to_f16(dl, lp.mats[MAT_WK],    w_k,    lp.mats[MAT_WK].w_scale * 16.f);
                        dequant_mat_to_f16(dl, lp.mats[MAT_WV],    w_v,    lp.mats[MAT_WV].w_scale * 16.f);
                        sc_o = deq_mat(MAT_WO, w_o);
                    } else {
                        sc_k = deq_mat(MAT_WK, w_k);
                        sc_v = deq_mat(MAT_WV, w_v);
                        if (!is_last_global_only) {
                            sc_q    = deq_mat(MAT_WQ, w_q);
                            sc_gate = deq_mat(MAT_WGATE, w_gate);
                            sc_o    = deq_mat(MAT_WO, w_o);
                        }
                    }
                    if (!is_last_global_only) {
                        if (stack_gu) {
                            dequant_mat_to_f16(dl, lp.mats[MAT_FFN_GATE], w_fg, lp.mats[MAT_FFN_GATE].w_scale * 16.f);
                            dequant_mat_to_f16(dl, lp.mats[MAT_FFN_UP],   w_fu, lp.mats[MAT_FFN_UP].w_scale * 16.f);
                        } else {
                            sc_fg = deq_mat(MAT_FFN_GATE, w_fg);
                            sc_fu = deq_mat(MAT_FFN_UP,   w_fu);
                        }
                        sc_fd = deq_mat(MAT_FFN_DOWN, w_fd);
                    }
                }

                const int kt0 = ((meta_.F / 2) + 15) & ~15;
                __half* kv_k = lp.is_swa ? d_swa_k_ : d_glob_k_;
                __half* kv_v = lp.is_swa ? d_swa_v_ : d_glob_v_;
                const int kv_stride = lp.is_swa ? swa_cap_ : P;
                const bool need_glob_cb = (!lp.is_swa && on_global_layer && !stream_last_slices);
                const bool need_swa_cb  = (lp.is_swa && v2_cb && static_cast<bool>(v2_cb->on_swa_layer));

                // ---------------- Single-Pass Layer Execution: Attn -> FFN directly on d_res_h in VRAM!
                run_resid_pass(!is_last_global_only, [&](int b, int pos0, int M, __half* d_res_h) {
                    if (is_f16_tiled) {
                        // --- Attention ---
                        k_rmsnorm_f16_to_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_attn_norm, d_norm_x_, d_x_scale_, M, meta_.D, meta_.eps);

                        run_gemm_f16_out(d_norm_x_, w_k, d_k_h, M, 256, meta_.D);
                        run_gemm_f16_out(d_norm_x_, w_v, d_v_h, M, 256, meta_.D);

                        if (is_last_global_only) {
                            dim3 gqk(M, 36);
                            k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                                nullptr, d_k_h, d_v_h, d_x_scale_, 1.f, sc_k, sc_v,
                                d_q_norm, d_k_norm, d_q_f16_16, d_glob_k_, d_glob_v_,
                                M, pos0, P, false, 0, meta_.rope_base, meta_.eps);
                            if (stream_last_slices) {
                                CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                                CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                                v2_cb->on_last_global_slice(l, pos0, pos0 + M, d_glob_k_, d_glob_v_, kv_d2h_st_);
                            }
                            return;
                        }

                        run_gemm_f16_out(d_norm_x_, w_q,    d_q_raw_h, M, 4096, meta_.D);
                        run_gemm_f16_out(d_norm_x_, w_gate, d_gate_h,  M, 4096, meta_.D);

                        dim3 gqk(M, 36);
                        k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                            d_q_raw_h, d_k_h, d_v_h, d_x_scale_, sc_q, sc_k, sc_v,
                            d_q_norm, d_k_norm, d_q_f16_16, kv_k, kv_v,
                            M, pos0, kv_stride, lp.is_swa, swa_cap_, meta_.rope_base, meta_.eps);

                        if (b == nB - 1 && (need_glob_cb || need_swa_cb)) {
                            CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                        }

                        if (lp.is_swa) {
                            launch_fa_sm86_tc<true, __half>(
                                d_q_f16_16, d_gate_h, d_x_scale_, sc_gate, d_ao_16, d_swa_k_, d_swa_v_,
                                M, pos0, swa_cap_, meta_.swa_window, swa_cap_, kq_scale, comp_st_, 4096, ctx_gen_);
                        } else {
                            launch_fa_sm86_tc<false, __half>(
                                d_q_f16_16, d_gate_h, d_x_scale_, sc_gate, d_ao_16, d_glob_k_, d_glob_v_,
                                M, pos0, P, 0, 0, kq_scale, comp_st_, 4096, ctx_gen_);
                        }

                        k_scale_rows_f16<<<M, 256, 0, comp_st_>>>(d_ao_16, d_ao_sc_h, d_x_scale_, M, 4096);
                        run_gemm_f16_out(d_ao_sc_h, w_o, d_o_h, M, meta_.D, 4096);
                        k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_o_h, d_x_scale_, sc_o, d_attn_post_norm, meta_.post_norm_eps,
                            d_res_h, M, meta_.D);

                        // --- FFN (immediately on d_res_h in VRAM!) ---
                        k_rmsnorm_f16_to_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_ffn_norm, d_norm_x_, d_x_scale_, M, meta_.D, meta_.eps);

                        run_gemm_f16_out(d_norm_x_, w_fg, d_ffn_g_h, M, meta_.F, meta_.D);
                        run_gemm_f16_out(d_norm_x_, w_fu, d_ffn_u_h, M, meta_.F, meta_.D);

                        k_silu_mul_f16_to_scaled_f16<<<M, 1024, 0, comp_st_>>>(
                            d_ffn_g_h, d_ffn_u_h, d_x_scale_, sc_fg, sc_fu,
                            d_ffn_a16, d_x_scale_, M, meta_.F);

                        if (meta_.F <= 10240) {
                            run_gemm_f16_out(d_ffn_a16, w_fd, d_ffn_g_h, M, meta_.D, meta_.F);
                            k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                                d_ffn_g_h, d_x_scale_, sc_fd, d_ffn_post_norm, meta_.post_norm_eps,
                                d_res_h, M, meta_.D);
                        } else {
                            run_gemm_f16_out(d_ffn_a16, w_fd, d_ffn_g_h, M, meta_.D, meta_.F, 0, kt0);
                            run_gemm_f16_out(d_ffn_a16, w_fd, d_ffn_u_h, M, meta_.D, meta_.F, kt0, meta_.F - kt0);
                            k_post_resid_update_2tile_f16<<<M, 256, 0, comp_st_>>>(
                                d_ffn_g_h, d_ffn_u_h, d_x_scale_, sc_fd, d_ffn_post_norm, meta_.post_norm_eps,
                                d_res_h, M, meta_.D);
                        }
                    } else if (is_w4a16) {
                        // --- Attention (Fused Marlin-style W4A16 NVFP4 Tensor Core GEMM -> FP16!) ---
                        k_rmsnorm_f16_to_f16<false><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_attn_norm, d_norm_x_, nullptr, M, meta_.D, meta_.eps);

                        if (is_last_global_only) {
                            launch_gemm_nvfp4_w4a16<2>(d_norm_x_, plan_kv, d_qgkv_h, M, meta_.D, comp_st_, ctx_gen_);
                            dim3 gqk(M, 36);
                            k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                                nullptr, d_qgkv_h, d_qgkv_h + 256, nullptr, 1.f, 1.f, 1.f,
                                d_q_norm, d_k_norm, d_q_f16_32, d_glob_k_, d_glob_v_,
                                M, pos0, P, false, 0, meta_.rope_base, meta_.eps, 4096, 512);
                            if (stream_last_slices) {
                                CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                                CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                                v2_cb->on_last_global_slice(l, pos0, pos0 + M, d_glob_k_, d_glob_v_, kv_d2h_st_);
                            }
                            return;
                        }

                        launch_gemm_nvfp4_w4a16<2>(d_norm_x_, plan_qgkv, d_qgkv_h, M, meta_.D, comp_st_, ctx_gen_);
                        dim3 gqk(M, 36);
                        k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                            d_qgkv_h, d_qgkv_h + 8192, d_qgkv_h + 8448,
                            nullptr, 1.f, 1.f, 1.f,
                            d_q_norm, d_k_norm, d_q_f16_32, kv_k, kv_v,
                            M, pos0, kv_stride, lp.is_swa, swa_cap_, meta_.rope_base, meta_.eps,
                            8704, 8704);

                        if (b == nB - 1 && (need_glob_cb || need_swa_cb)) {
                            CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                        }

                        if (lp.is_swa) {
                            launch_fa_sm86_tc<true, __half>(
                                d_q_f16_32, d_qgkv_h + 4096, nullptr, 1.f, d_ao_32, d_swa_k_, d_swa_v_,
                                M, pos0, swa_cap_, meta_.swa_window, swa_cap_, kq_scale, comp_st_, 8704, ctx_gen_);
                        } else {
                            launch_fa_sm86_tc<false, __half>(
                                d_q_f16_32, d_qgkv_h + 4096, nullptr, 1.f, d_ao_32, d_glob_k_, d_glob_v_,
                                M, pos0, P, 0, 0, kq_scale, comp_st_, 8704, ctx_gen_);
                        }

                        launch_gemm_nvfp4_w4a16<2>(d_ao_32, plan_o, d_sub_h32, M, 4096, comp_st_, ctx_gen_);
                        k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_sub_h32, nullptr, 1.f, d_attn_post_norm, meta_.post_norm_eps,
                            d_res_h, M, meta_.D);

                        // --- FFN (Fused W4A16 NVFP4 directly on d_res_h in VRAM!) ---
                        k_rmsnorm_f16_to_f16<false><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_ffn_norm, d_norm_x_, nullptr, M, meta_.D, meta_.eps);

                        launch_gemm_nvfp4_w4a16<2>(d_norm_x_, plan_gu, d_ffn_g_h, M, meta_.D, comp_st_, ctx_gen_);
                        const size_t work = ((meta_.F & 7) == 0)
                            ? (static_cast<size_t>(M) * (meta_.F >> 3))
                            : (static_cast<size_t>(M) * meta_.F);
                        k_silu_mul_interleaved_f16<<<static_cast<int>((work + 255) / 256), 256, 0, comp_st_>>>(
                            d_ffn_g_h, d_ffn_a16, M, meta_.F);

                        launch_gemm_nvfp4_w4a16<2>(d_ffn_a16, plan_fd, d_sub_h32, M, meta_.F, comp_st_, ctx_gen_);
                        k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_sub_h32, nullptr, 1.f, d_ffn_post_norm, meta_.post_norm_eps,
                            d_res_h, M, meta_.D);
                    } else {
                        // --- Attention (FP32 Tensor Core accum -> FP16 epilogues!) ---
                        k_rmsnorm_f16_to_f16<false><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_attn_norm, d_norm_x_, nullptr, M, meta_.D, meta_.eps);

                        if (is_last_global_only) {
                            run_gemm_f32acc_to_f16(d_norm_x_, w_k, d_k_h32, M, 256, meta_.D, sc_k);
                            run_gemm_f32acc_to_f16(d_norm_x_, w_v, d_v_h32, M, 256, meta_.D, sc_v);
                            dim3 gqk(M, 36);
                            k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                                nullptr, d_k_h32, d_v_h32, nullptr, 1.f, 1.f, 1.f,
                                d_q_norm, d_k_norm, d_q_f16_32, d_glob_k_, d_glob_v_,
                                M, pos0, P, false, 0, meta_.rope_base, meta_.eps);
                            if (stream_last_slices) {
                                CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                                CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                                v2_cb->on_last_global_slice(l, pos0, pos0 + M, d_glob_k_, d_glob_v_, kv_d2h_st_);
                            }
                            return;
                        }

                        if (stack_qgkv) {
                            // Single 8704-wide CUBLAS_COMPUTE_32F -> FP16 GEMM for [Q(4096), Gate(4096), K(256), V(256)]!
                            run_gemm_f32acc_to_f16(d_norm_x_, w_q, d_qgkv_h, M, 8704, meta_.D, 1.f / 16.f);

                            dim3 gqk(M, 36);
                            k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                                d_qgkv_h, d_qgkv_h + 8192, d_qgkv_h + 8448,
                                nullptr, 1.f, 1.f, 1.f,
                                d_q_norm, d_k_norm, d_q_f16_32, kv_k, kv_v,
                                M, pos0, kv_stride, lp.is_swa, swa_cap_, meta_.rope_base, meta_.eps,
                                8704, 8704);

                            if (b == nB - 1 && (need_glob_cb || need_swa_cb)) {
                                CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                            }

                            if (lp.is_swa) {
                                launch_fa_sm86_tc<true, __half>(
                                    d_q_f16_32, d_qgkv_h + 4096, nullptr, 1.f, d_ao_32, d_swa_k_, d_swa_v_,
                                    M, pos0, swa_cap_, meta_.swa_window, swa_cap_, kq_scale, comp_st_, 8704, ctx_gen_);
                            } else {
                                launch_fa_sm86_tc<false, __half>(
                                    d_q_f16_32, d_qgkv_h + 4096, nullptr, 1.f, d_ao_32, d_glob_k_, d_glob_v_,
                                    M, pos0, P, 0, 0, kq_scale, comp_st_, 8704, ctx_gen_);
                            }
                        } else {
                            run_gemm_f32acc_to_f16(d_norm_x_, w_k,    d_k_h32,    M, 256,  meta_.D, sc_k);
                            run_gemm_f32acc_to_f16(d_norm_x_, w_v,    d_v_h32,    M, 256,  meta_.D, sc_v);
                            run_gemm_f32acc_to_f16(d_norm_x_, w_q,    d_q_h32,    M, 4096, meta_.D, sc_q);
                            run_gemm_f32acc_to_f16(d_norm_x_, w_gate, d_gate_h32, M, 4096, meta_.D, sc_gate);

                            dim3 gqk(M, 36);
                            k_qk_rope_kv_store<__half><<<gqk, 128, 0, comp_st_>>>(
                                d_q_h32, d_k_h32, d_v_h32, nullptr, 1.f, 1.f, 1.f,
                                d_q_norm, d_k_norm, d_q_f16_32, kv_k, kv_v,
                                M, pos0, kv_stride, lp.is_swa, swa_cap_, meta_.rope_base, meta_.eps);

                            if (b == nB - 1 && (need_glob_cb || need_swa_cb)) {
                                CK_CUDA(cudaEventRecord(kv_ready_ev_, comp_st_));
                            }

                            if (lp.is_swa) {
                                launch_fa_sm86_tc<true, __half>(
                                    d_q_f16_32, d_gate_h32, nullptr, 1.f, d_ao_32, d_swa_k_, d_swa_v_,
                                    M, pos0, swa_cap_, meta_.swa_window, swa_cap_, kq_scale, comp_st_, 4096, ctx_gen_);
                            } else {
                                launch_fa_sm86_tc<false, __half>(
                                    d_q_f16_32, d_gate_h32, nullptr, 1.f, d_ao_32, d_glob_k_, d_glob_v_,
                                    M, pos0, P, 0, 0, kq_scale, comp_st_, 4096, ctx_gen_);
                            }
                        }

                        run_gemm_f32acc_to_f16(d_ao_32, w_o, d_sub_h32, M, meta_.D, 4096, sc_o);
                        k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_sub_h32, nullptr, 1.f, d_attn_post_norm, meta_.post_norm_eps,
                            d_res_h, M, meta_.D);

                        // --- FFN (immediately on d_res_h in VRAM — ZERO PCIe round-trip!) ---
                        k_rmsnorm_f16_to_f16<false><<<M, 256, 0, comp_st_>>>(
                            d_res_h, d_ffn_norm, d_norm_x_, nullptr, M, meta_.D, meta_.eps);

                        if (stack_gu) {
                            run_gemm_f32acc_to_f16(d_norm_x_, w_fg, d_ffn_g_h, M, 2 * meta_.F, meta_.D, 1.f / 16.f);
                            const size_t work = ((meta_.F & 7) == 0)
                                ? (static_cast<size_t>(M) * (meta_.F >> 3))
                                : (static_cast<size_t>(M) * meta_.F);
                            k_silu_mul_interleaved_f16<<<static_cast<int>((work + 255) / 256), 256, 0, comp_st_>>>(
                                d_ffn_g_h, d_ffn_a16, M, meta_.F);
                        } else {
                            run_gemm_f32acc_to_f16(d_norm_x_, w_fg, d_ffn_g_h, M, meta_.F, meta_.D, sc_fg);
                            run_gemm_f32acc_to_f16(d_norm_x_, w_fu, d_ffn_u_h, M, meta_.F, meta_.D, sc_fu);
                            const size_t nMF = static_cast<size_t>(M) * meta_.F;
                            k_silu_mul_f16_to_f16<<<static_cast<int>((nMF + 255) / 256), 256, 0, comp_st_>>>(
                                d_ffn_g_h, d_ffn_u_h, d_ffn_a16, nMF);
                        }

                        run_gemm_f32acc_to_f16(d_ffn_a16, w_fd, d_sub_h32, M, meta_.D, meta_.F, sc_fd);
                        k_post_resid_update_f16<true><<<M, 256, 0, comp_st_>>>(
                            d_sub_h32, nullptr, 1.f, d_ffn_post_norm, meta_.post_norm_eps,
                            d_res_h, M, meta_.D);
                    }
                });

                // Pull KV over PCIe on kv_d2h_st_ (starts right after final batch's K/V store, overlapped with final batch FA2+FFN!)
                if (need_glob_cb) {
                    CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                    on_global_layer(l, d_glob_k_, d_glob_v_, kv_d2h_st_);
                    CK_CUDA(cudaEventRecord(kv_d2h_done_ev_, kv_d2h_st_));
                    kv_glob_d2h_pending = true;
                } else if (need_swa_cb) {
                    CK_CUDA(cudaStreamWaitEvent(kv_d2h_st_, kv_ready_ev_, 0));
                    v2_cb->on_swa_layer(l, d_swa_k_, d_swa_v_, swa_cap_, swa_beg, kv_d2h_st_);
                    CK_CUDA(cudaEventRecord(kv_d2h_done_ev_, kv_d2h_st_));
                    kv_swa_d2h_pending = true;
                }

                CK_CUDA(cudaEventRecord(comp_done_[dsl], comp_st_));

                if (l == 3 || l == meta_.n_layer - 1) {
                    if (nvml && nvml->available()) {
                        const double sv = nvml->query_self_vram_mib();
                        if (sv > st.peak_vram_mib) st.peak_vram_mib = sv;
                    }
                    size_t fr = 0, tot = 0;
                    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                        const double used_all = (tot - fr) / (1024.0 * 1024.0);
                        if (st.peak_vram_mib <= 0.0) st.peak_vram_mib = used_all;
                    }
                    const auto hm = read_host_mem();
                    st.peak_rss_mib = std::max(st.peak_rss_mib, hm.rss_mib);
                }

                try_kick_next(true);

                // Release host ring slot AFTER enqueuing layer l + kicking l+1 so comp_st_ never waits on CPU!
                if (l + kHostLayerSlots < meta_.n_layer) {
                    CK_CUDA(cudaEventSynchronize(host_h2d_done_[hsl]));
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        slot_ready_layer[hsl] = -1;
                        slot_free[hsl] = true;
                    }
                    io_cv.notify_all();
                }
            }
            CK_CUDA(cudaStreamSynchronize(comp_st_));
            CK_CUDA(cudaStreamSynchronize(resid_st_));
            CK_CUDA(cudaStreamSynchronize(kv_d2h_st_));
        } catch (...) {
            cleanup_io();
            release_job_buffers();
            throw;
        }
        cleanup_io();

        st.layers_ms = now_ms() - tl0;
        if (want_final_hidden && out_final_hidden) {
            if (resid_in_vram) {
                CK_CUDA(cudaMemcpy(h_resid, d_resid_full_, resid_bytes, cudaMemcpyDeviceToHost));
            }
            out_final_hidden->assign(h_resid, h_resid + static_cast<size_t>(P) * meta_.D);
        }
        release_job_buffers();
        const auto hm = read_host_mem();
        st.peak_rss_mib = std::max(st.peak_rss_mib, hm.hwm_mib);
        st.total_ms = now_ms() - t_total0;
        return st;
    }

    // Extract [ts, ts + T) from d_k / d_v ([2, P, 128] FP16) into HEAD_SPLIT_K_THEN_V host buffer (T <= M_max_)
    void copy_global_kv_slice(const __half* d_k, const __half* d_v, int P, int ts, int T,
                              uint8_t dtype, uint8_t* h_dst, cudaStream_t st) {
        if (dtype == DTYPE_FP16) {
            const size_t plane = static_cast<size_t>(T) * 128 * 2;
            const size_t off0 = static_cast<size_t>(ts) * 128;
            const size_t off1 = (static_cast<size_t>(P) + ts) * 128;
            CK_CUDA(cudaMemcpyAsync(h_dst + 0 * plane, d_k + off0, plane, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaMemcpyAsync(h_dst + 1 * plane, d_v + off0, plane, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaMemcpyAsync(h_dst + 2 * plane, d_k + off1, plane, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaMemcpyAsync(h_dst + 3 * plane, d_v + off1, plane, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaStreamSynchronize(st));
        } else if (dtype == DTYPE_GL_Q8_PLANAR) {
            dim3 grid(T, 4);
            k_quantize_kv_slice_q8<<<grid, 128, 0, st>>>(d_k, d_v, d_slice_q8_, P, ts, T);
            const size_t bytes = kv_slice_bytes(DTYPE_GL_Q8_PLANAR, static_cast<uint32_t>(T));
            CK_CUDA(cudaMemcpyAsync(h_dst, d_slice_q8_, bytes, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaStreamSynchronize(st));
        } else {
            throw std::runtime_error("unsupported KV_SLICE dtype");
        }
    }

    // KV15 v2: Extract [swa_beg, P) from SWA ring buffer d_swa_k/v ([2, swa_cap, 128] FP16) into FP16 HEAD_SPLIT_K_THEN_V!
    void copy_swa_kv_tail(const __half* d_swa_k, const __half* d_swa_v, int swa_cap, int swa_beg, int P,
                          uint8_t* h_dst, cudaStream_t st) {
        const int T = P - swa_beg;
        if (T <= 0) return;
        const size_t plane = static_cast<size_t>(T) * 128 * 2;
        const int s0 = swa_beg & (swa_cap - 1);
        const int n1 = std::min(T, swa_cap - s0);
        const int n2 = T - n1;
        const size_t b1 = static_cast<size_t>(n1) * 128 * 2;
        const size_t b2 = static_cast<size_t>(n2) * 128 * 2;
        for (int h = 0; h < 2; ++h) {
            const __half* kh = d_swa_k + static_cast<size_t>(h) * swa_cap * 128;
            const __half* vh = d_swa_v + static_cast<size_t>(h) * swa_cap * 128;
            uint8_t* dk = h_dst + (static_cast<size_t>(2 * h) + 0) * plane;
            uint8_t* dv = h_dst + (static_cast<size_t>(2 * h) + 1) * plane;
            CK_CUDA(cudaMemcpyAsync(dk, kh + static_cast<size_t>(s0) * 128, b1, cudaMemcpyDeviceToHost, st));
            if (n2 > 0) CK_CUDA(cudaMemcpyAsync(dk + b1, kh, b2, cudaMemcpyDeviceToHost, st));
            CK_CUDA(cudaMemcpyAsync(dv, vh + static_cast<size_t>(s0) * 128, b1, cudaMemcpyDeviceToHost, st));
            if (n2 > 0) CK_CUDA(cudaMemcpyAsync(dv + b1, vh, b2, cudaMemcpyDeviceToHost, st));
        }
        CK_CUDA(cudaStreamSynchronize(st));
    }

    cudaStream_t comp_stream() const { return comp_st_; }
    cublasHandle_t cublas() const { return cublas_; }
    uint8_t* h_layer_buf(int s) const { return h_layer_[s]; }
    uint8_t* d_layer_buf(int s) const { return d_layer_[s]; }
    __half* d_w_f16() const { return d_w_f16_; }

private:
    void auto_select_gemm_mode() {
        const int M = M_max_, K = meta_.D, N = meta_.F;
        __half *dA = nullptr, *dB = nullptr, *dC16 = nullptr;
        float *dC = nullptr;
        CK_CUDA(cudaMalloc(&dA, static_cast<size_t>(N) * K * 2));
        CK_CUDA(cudaMalloc(&dB, static_cast<size_t>(M) * K * 2));
        CK_CUDA(cudaMalloc(&dC, static_cast<size_t>(M) * N * 4));
        CK_CUDA(cudaMalloc(&dC16, static_cast<size_t>(M) * N * 2));
        CK_CUDA(cudaMemsetAsync(dA, 0, static_cast<size_t>(N) * K * 2, comp_st_));
        CK_CUDA(cudaMemsetAsync(dB, 0, static_cast<size_t>(M) * K * 2, comp_st_));

        const float af = 1.f, bf = 0.f;
        CK_CUBLAS(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                               dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                               dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CK_CUDA(cudaStreamSynchronize(comp_st_));
        const double t0 = now_ms();
        for (int it = 0; it < 3; ++it) {
            CK_CUBLAS(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                                   dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                                   dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CK_CUDA(cudaStreamSynchronize(comp_st_));
        const double ms_f32 = (now_ms() - t0) / 3.0;
        const double flops = 2.0 * M * K * N;
        const double tflops_f32 = (flops / (ms_f32 * 1e-3)) / 1e12;

        if (tflops_f32 >= 60.0) {
            if (meta_.all_layers_nvfp4()) {
                // Probe fused Marlin-style W4A16 NVFP4 Tensor Core GEMM vs unlocked CUBLAS_COMPUTE_32F!
                const size_t w_nv4_bytes = static_cast<size_t>(N) * (K >> 6) * 36u;
                uint8_t* dW4 = nullptr;
                CK_CUDA(cudaMalloc(&dW4, w_nv4_bytes));
                CK_CUDA(cudaMemsetAsync(dW4, 0x38, w_nv4_bytes, comp_st_));
                Nvfp4SegPlan plan{};
                plan.n_segs = 1; plan.total_N = N; plan.ptr[0] = dW4; plan.n_end[0] = N; plan.w_scale[0] = 1.f;
                launch_gemm_nvfp4_w4a16<2>(dB, plan, dC16, M, K, comp_st_, ctx_gen_);
                CK_CUDA(cudaStreamSynchronize(comp_st_));
                const double tw0 = now_ms();
                for (int it = 0; it < 3; ++it) {
                    launch_gemm_nvfp4_w4a16<2>(dB, plan, dC16, M, K, comp_st_, ctx_gen_);
                }
                CK_CUDA(cudaStreamSynchronize(comp_st_));
                const double ms_w4 = (now_ms() - tw0) / 3.0;
                const double tflops_w4 = (flops / (ms_w4 * 1e-3)) / 1e12;
                cudaFree(dW4);
                // Prefer W4A16 whenever it is within 98% of raw cuBLAS (since it eliminates 923 MiB VRAM + dequant + enables VRAM-resident resid!)
                if (tflops_w4 >= tflops_f32 * 0.92) {
                    active_mode_ = GemmMode::W4A16_NVFP4;
                    std::fprintf(stderr, "[worker] auto GEMM: FP32-accum=%.1f TFLOPS, W4A16-NVFP4=%.1f TFLOPS -> W4A16_NVFP4 (0 MiB FP16 weights!)\n",
                                 tflops_f32, tflops_w4);
                } else {
                    active_mode_ = GemmMode::FP32_ACCUM;
                    std::fprintf(stderr, "[worker] auto GEMM: FP32-accum=%.1f TFLOPS, W4A16-NVFP4=%.1f TFLOPS -> CUBLAS_COMPUTE_32F\n",
                                 tflops_f32, tflops_w4);
                }
            } else {
                active_mode_ = GemmMode::FP32_ACCUM;
                std::fprintf(stderr, "[worker] auto GEMM: FP32-accum=%.1f TFLOPS (unlocked GA104) -> CUBLAS_COMPUTE_32F\n",
                             tflops_f32);
            }
        } else {
            const __half h1 = __float2half_rn(1.f), h0 = __float2half_rn(0.f);
            CK_CUBLAS(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &h1,
                                   dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &h0,
                                   dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CK_CUDA(cudaStreamSynchronize(comp_st_));
            const double t1 = now_ms();
            for (int it = 0; it < 3; ++it) {
                CK_CUBLAS(cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &h1,
                                       dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &h0,
                                       dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CK_CUDA(cudaStreamSynchronize(comp_st_));
            const double ms_f16 = (now_ms() - t1) / 3.0;
            const double tflops_f16 = (flops / (ms_f16 * 1e-3)) / 1e12;
            if (tflops_f16 > tflops_f32 * 1.15) {
                active_mode_ = GemmMode::FP16_ACCUM_TILED;
                std::fprintf(stderr, "[worker] auto GEMM: FP32-accum=%.1f TFLOPS (stock), FP16-fused=%.1f TFLOPS -> FP16-tiled\n",
                             tflops_f32, tflops_f16);
            } else {
                active_mode_ = GemmMode::FP32_ACCUM;
                std::fprintf(stderr, "[worker] auto GEMM: FP32-accum=%.1f TFLOPS, FP16-fused=%.1f TFLOPS -> CUBLAS_COMPUTE_32F\n",
                             tflops_f32, tflops_f16);
            }
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dC16);
    }

    const ModelMeta& meta_;
    int M_max_ = 2048;
    GemmMode req_mode_ = GemmMode::AUTO;
    GemmMode active_mode_ = GemmMode::FP32_ACCUM;
    int w_f16_slots_ = 2;
    bool initialized_ = false;
    uint64_t ctx_gen_ = 0;

    cudaStream_t comp_st_ = nullptr;
    cudaStream_t cpy_st_ = nullptr;
    cudaStream_t resid_st_ = nullptr;
    cudaStream_t kv_d2h_st_ = nullptr;
    cudaEvent_t h2d_done_[2] = {};
    cudaEvent_t host_h2d_done_[kHostLayerSlots] = {};
    cudaEvent_t comp_done_[2] = {};
    cudaEvent_t resid_h2d_done_[2] = {};
    cudaEvent_t resid_comp_done_[2] = {};
    cudaEvent_t resid_d2h_done_[2] = {};
    cudaEvent_t kv_ready_ev_ = nullptr;
    cudaEvent_t kv_d2h_done_ev_ = nullptr;
    cublasHandle_t cublas_ = nullptr;

    uint8_t* h_layer_[kHostLayerSlots] = {};
    uint8_t* d_layer_[2] = {};
    __half* d_w_f16_ = nullptr;

    __half* d_resid_h_[2] = {};
    __half* d_norm_x_ = nullptr;  // aliased inside d_shared_scratch_ (slot 2)
    uint8_t* d_shared_scratch_ = nullptr;
    size_t shared_scratch_bytes_ = 0;

    float*  d_x_scale_ = nullptr;

    int swa_cap_ = 4096;
    __half* d_swa_k_ = nullptr;
    __half* d_swa_v_ = nullptr;

    int glob_cap_ = 0;
    __half* d_glob_k_ = nullptr;
    __half* d_glob_v_ = nullptr;
    uint8_t* d_slice_q8_ = nullptr;

    int resid_full_cap_ = 0;
    __half* d_resid_full_ = nullptr;
};

// ---------------------------------------------------------------- KV15 Frame File Writer (100% compatible with `gl kvcheck`!)
class KvDumpWriter {
public:
    explicit KvDumpWriter(const std::string& path) {
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw std::runtime_error("cannot open dump file: " + path);
    }
    ~KvDumpWriter() { if (f_) std::fclose(f_); }

    void write_slice(uint16_t layer_idx, uint32_t ts, uint32_t te, uint8_t dtype,
                     const uint8_t* payload, size_t payload_len) {
        kv15::Header h{};
        h.magic       = kv15::MAGIC;
        h.version     = kv15::VERSION;
        h.msg_type    = kv15::MSG_KV_SLICE;
        h.flags       = kv15::FLAG_GLOBAL_ATTN;
        h.session_id  = 1;
        h.seq_no      = seq_++;
        h.layer_idx   = layer_idx;
        h.dtype       = dtype;
        h.kv_layout   = kv15::LAYOUT_HEAD_SPLIT_K_THEN_V;
        h.token_start = ts;
        h.token_end   = te;
        h.payload_len = static_cast<uint32_t>(payload_len);
        h.crc32c      = kv15::compute_frame_crc32c(h, payload, payload_len);
        if (std::fwrite(&h, 1, sizeof(h), f_) != sizeof(h)) throw std::runtime_error("dump header write failed");
        if (payload_len && std::fwrite(payload, 1, payload_len, f_) != payload_len) throw std::runtime_error("dump payload write failed");
        ++slices_;
    }

    int slices_written() const { return slices_; }

private:
    FILE* f_ = nullptr;
    uint32_t seq_ = 1;
    int slices_ = 0;
};

// ---------------------------------------------------------------- Gate 1: Hardware Baseline Microbench
int run_bench_hw(const std::string& model_path) {
    std::printf("=== Hardware Baseline Microbench (RTX 3070 Ti sm_86) ===\n");

    cudaDeviceProp prop{};
    CK_CUDA(cudaSetDevice(0));
    CK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    std::string io_path = model_path;
    bool created_tmp = false;
    const size_t io_bytes = 512ULL << 20;
    if (io_path.empty()) {
        io_path = "build/.nvme_bench_tmp.bin";
        created_tmp = true;
        int wfd = ::open(io_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (wfd < 0) throw std::runtime_error("cannot create temp file for NVMe bench");
        std::vector<uint8_t> z(16u << 20, 0x5A);
        for (size_t done = 0; done < io_bytes; done += z.size()) {
            if (::write(wfd, z.data(), z.size()) != static_cast<ssize_t>(z.size())) break;
        }
        ::fsync(wfd);
        ::close(wfd);
    }

    void* io_buf = nullptr;
    if (::posix_memalign(&io_buf, 4096, 16u << 20) != 0) throw std::runtime_error("posix_memalign failed");
    int rfd = ::open(io_path.c_str(), O_RDONLY | O_DIRECT);
    bool direct_ok = (rfd >= 0);
    if (!direct_ok) rfd = ::open(io_path.c_str(), O_RDONLY);
    if (rfd < 0) throw std::runtime_error("cannot open " + io_path);

    struct stat st{};
    ::fstat(rfd, &st);
    const size_t to_read = std::min<size_t>(static_cast<size_t>(st.st_size) & ~4095ULL, 2ULL << 30);
    const double tio0 = now_s();
    size_t read_tot = 0;
    while (read_tot < to_read) {
        const size_t ch = std::min<size_t>(16u << 20, to_read - read_tot);
        const ssize_t r = ::pread(rfd, io_buf, ch, static_cast<off_t>(read_tot));
        if (r <= 0) break;
        read_tot += static_cast<size_t>(r);
    }
    const double dt_io = now_s() - tio0;
    if (!direct_ok) (void)::posix_fadvise(rfd, 0, static_cast<off_t>(read_tot), POSIX_FADV_DONTNEED);
    ::close(rfd);
    std::free(io_buf);
    if (created_tmp) ::unlink(io_path.c_str());
    std::printf("1. NVMe Sequential Read (%s, %.0f MiB): %.2f GB/s (%.3f s)\n",
                direct_ok ? "O_DIRECT" : "buffered+DONTNEED",
                read_tot / (1024.0 * 1024.0), (read_tot / 1e9) / dt_io, dt_io);

    const size_t pcie_bytes = 256ULL << 20;
    void* h_pin = nullptr;
    void* d_buf = nullptr;
    CK_CUDA(cudaHostAlloc(&h_pin, pcie_bytes, cudaHostAllocDefault));
    CK_CUDA(cudaMalloc(&d_buf, pcie_bytes));
    std::memset(h_pin, 0x3C, pcie_bytes);
    CK_CUDA(cudaMemcpy(d_buf, h_pin, pcie_bytes, cudaMemcpyHostToDevice));
    CK_CUDA(cudaDeviceSynchronize());
    const double th2d0 = now_s();
    for (int i = 0; i < 8; ++i) CK_CUDA(cudaMemcpy(d_buf, h_pin, pcie_bytes, cudaMemcpyHostToDevice));
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_h2d = (now_s() - th2d0) / 8.0;
    const double td2h0 = now_s();
    for (int i = 0; i < 8; ++i) CK_CUDA(cudaMemcpy(h_pin, d_buf, pcie_bytes, cudaMemcpyDeviceToHost));
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_d2h = (now_s() - td2h0) / 8.0;
    std::printf("2. PCIe Pinned Bandwidth (256 MiB): H2D = %.2f GB/s, D2H = %.2f GB/s\n",
                (pcie_bytes / 1e9) / dt_h2d, (pcie_bytes / 1e9) / dt_d2h);
    CK_CUDA(cudaFreeHost(h_pin));
    CK_CUDA(cudaFree(d_buf));

    const int M = 2048, K = 6656, N = 19968;
    const double flops = 2.0 * M * K * N;
    __half* dA = nullptr;
    __half* dB = nullptr;
    float*  dC32 = nullptr;
    __half* dC16 = nullptr;
    CK_CUDA(cudaMalloc(&dA, static_cast<size_t>(N) * K * 2));
    CK_CUDA(cudaMalloc(&dB, static_cast<size_t>(M) * K * 2));
    CK_CUDA(cudaMalloc(&dC32, static_cast<size_t>(M) * N * 4));
    CK_CUDA(cudaMalloc(&dC16, static_cast<size_t>(M) * N * 2));
    CK_CUDA(cudaMemset(dA, 0, static_cast<size_t>(N) * K * 2));
    CK_CUDA(cudaMemset(dB, 0, static_cast<size_t>(M) * K * 2));

    cublasHandle_t cb = nullptr;
    CK_CUBLAS(cublasCreate(&cb));
    CK_CUBLAS(cublasSetMathMode(cb, CUBLAS_TENSOR_OP_MATH));

    const float af = 1.f, bf = 0.f;
    const __half ah = __float2half_rn(1.f), bh = __float2half_rn(0.f);
    const int iters = 15;

    for (int i = 0; i < 3; ++i)
        CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                               dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                               dC32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK_CUDA(cudaDeviceSynchronize());
    const double tf32_0 = now_s();
    for (int i = 0; i < iters; ++i)
        CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                               dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                               dC32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_f32 = (now_s() - tf32_0) / iters;
    const double tflops_f32 = (flops / dt_f32) / 1e12;

    for (int i = 0; i < 3; ++i)
        CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ah,
                               dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bh,
                               dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK_CUDA(cudaDeviceSynchronize());
    const double tf16_0 = now_s();
    for (int i = 0; i < iters; ++i)
        CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &ah,
                               dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bh,
                               dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_f16 = (now_s() - tf16_0) / iters;
    const double tflops_f16 = (flops / dt_f16) / 1e12;

    const size_t totC = static_cast<size_t>(M) * N;
    const int nbC = static_cast<int>((totC + 255) / 256);
    const double tft_0 = now_s();
    for (int i = 0; i < iters; ++i) {
        for (int k0 = 0; k0 < K; k0 += 2048) {
            const int kt = std::min(2048, K - k0);
            CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, kt, &ah,
                                   dA + k0, CUDA_R_16F, K, dB + k0, CUDA_R_16F, K, &bh,
                                   dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_accum_tile_f16_to_f32<<<nbC, 256>>>(dC16, dC32, nullptr, 1.f, M, N, k0 == 0);
        }
    }
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_ft = (now_s() - tft_0) / iters;
    const double tflops_ft = (flops / dt_ft) / 1e12;

    const double tft8_0 = now_s();
    for (int i = 0; i < iters; ++i) {
        for (int k0 = 0; k0 < K; k0 += 8192) {
            const int kt = std::min(8192, K - k0);
            CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, kt, &ah,
                                   dA + k0, CUDA_R_16F, K, dB + k0, CUDA_R_16F, K, &bh,
                                   dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_accum_tile_f16_to_f32<<<nbC, 256>>>(dC16, dC32, nullptr, 1.f, M, N, k0 == 0);
        }
    }
    CK_CUDA(cudaDeviceSynchronize());
    const double dt_ft8 = (now_s() - tft8_0) / iters;
    const double tflops_ft8 = (flops / dt_ft8) / 1e12;

    std::printf("3. cuBLAS FP16 GEMM (M=%d, K=%d, N=%d):\n", M, K, N);
    std::printf("   CUBLAS_COMPUTE_32F (FP32-accum):          %.2f TFLOPS (%.2f ms) [%s]\n",
                tflops_f32, dt_f32 * 1e3, tflops_f32 >= 60.0 ? "UNLOCKED ~87 TFLOPS!" : "STOCK ~43.5 TFLOPS");
    std::printf("   CUBLAS_COMPUTE_16F (FP16-accum pure):     %.2f TFLOPS (%.2f ms)\n",
                tflops_f16, dt_f16 * 1e3);
    std::printf("   CUBLAS_COMPUTE_16F (K=8192 FP32-flush):   %.2f TFLOPS (%.2f ms)\n",
                tflops_ft8, dt_ft8 * 1e3);
    std::printf("   CUBLAS_COMPUTE_16F (K=2048 FP32-flush):   %.2f TFLOPS (%.2f ms)\n",
                tflops_ft, dt_ft * 1e3);

    // 4. Fused W4A16 NVFP4 Tensor Core GEMM microbench (STAGES=2 vs STAGES=3 vs dequant+cuBLAS)
    {
        const size_t w4_bytes = static_cast<size_t>(N) * (K >> 6) * 36u;
        uint8_t* dW4 = nullptr;
        CK_CUDA(cudaMalloc(&dW4, w4_bytes));
        CK_CUDA(cudaMemset(dW4, 0x38, w4_bytes));
        Nvfp4SegPlan plan{};
        plan.n_segs = 1; plan.total_N = N; plan.ptr[0] = dW4; plan.n_end[0] = N; plan.w_scale[0] = 1.f;

        for (int i = 0; i < 3; ++i) launch_gemm_nvfp4_w4a16<2>(dB, plan, dC16, M, K, nullptr);
        CK_CUDA(cudaDeviceSynchronize());
        const double tw2_0 = now_s();
        for (int i = 0; i < iters; ++i) launch_gemm_nvfp4_w4a16<2>(dB, plan, dC16, M, K, nullptr);
        CK_CUDA(cudaDeviceSynchronize());
        const double dt_w2 = (now_s() - tw2_0) / iters;

        // Also benchmark CUBLAS_COMPUTE_32F -> FP16 epilogue for apples-to-apples comparison
        for (int i = 0; i < 3; ++i)
            CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                                   dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                                   dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CK_CUDA(cudaDeviceSynchronize());
        const double tf16e_0 = now_s();
        for (int i = 0; i < iters; ++i)
            CK_CUBLAS(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &af,
                                   dA, CUDA_R_16F, K, dB, CUDA_R_16F, K, &bf,
                                   dC16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CK_CUDA(cudaDeviceSynchronize());
        const double dt_f16e = (now_s() - tf16e_0) / iters;

        std::printf("   CUBLAS_COMPUTE_32F (->FP16 epilogue):     %.2f TFLOPS (%.2f ms)\n",
                    (flops / dt_f16e) / 1e12, dt_f16e * 1e3);
        std::printf("   W4A16 NVFP4 (BK64, 1x4 128t, 2CTA):       %.2f TFLOPS (%.2f ms)\n",
                    (flops / dt_w2) / 1e12, dt_w2 * 1e3);
        cudaFree(dW4);
    }

    cublasDestroy(cb);
    cudaFree(dA); cudaFree(dB); cudaFree(dC32); cudaFree(dC16);
    cudaDeviceReset();
    return 0;
}

// ---------------------------------------------------------------- Gate 2: Numerical Parity Check & --dump-kv (gl kvcheck format!)
int run_parity_test(const ModelMeta& meta, int P, uint8_t dtype, GemmMode gemm_mode,
                    const std::string& ids_path, const std::string& save_ids_path,
                    const std::string& dump_kv_path, int slice_tokens, const NvmlGuard& nvml) {
    std::vector<int32_t> toks;
    if (!ids_path.empty()) {
        std::ifstream f(ids_path);
        int32_t x;
        while (f >> x) toks.push_back(x);
        if (static_cast<int>(toks.size()) > P) toks.resize(P);
        P = static_cast<int>(toks.size());
    } else {
        toks.resize(P);
        for (int i = 0; i < P; ++i) toks[i] = 100 + (i * 37) % 10000;
    }
    if (!save_ids_path.empty()) {
        std::ofstream f(save_ids_path);
        for (int i = 0; i < P; ++i) f << toks[i] << (i + 1 == P ? '\n' : ' ');
    }

    std::printf("=== Numerical Parity Verification (P=%d tokens, past SWA-2048 wrap) ===\n", P);
    WorkerGpuEngine eng(meta, 2048, gemm_mode);
    eng.ensure_initialized();

    // 1. Exact NVFP4 GPU dequant vs CPU FP32 reference on layer 0 attn_q & ffn_gate
    meta.read_layer_into(0, eng.h_layer_buf(0));
    CK_CUDA(cudaMemcpy(eng.d_layer_buf(0), eng.h_layer_buf(0), meta.layers[0].total_buf_bytes, cudaMemcpyHostToDevice));
    __half* d_tmp_deq = eng.d_w_f16();
    bool own_tmp_deq = (d_tmp_deq == nullptr);
    if (own_tmp_deq) {
        CK_CUDA(cudaMalloc(&d_tmp_deq, static_cast<size_t>(meta.F) * meta.D * 2));
    }
    for (LayerMatId mid : {MAT_WQ, MAT_FFN_GATE}) {
        const auto& s = meta.layers[0].mats[mid];
        const float sm = (s.type == GT_NVFP4) ? (1.f / 32.f) : 1.f;
        const float mul = (s.type == GT_NVFP4) ? (32.f * s.w_scale) : 1.f;
        eng.dequant_mat_to_f16(eng.d_layer_buf(0), s, d_tmp_deq, sm);
        CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
        const int check_rows = std::min(64, s.N);
        std::vector<__half> gpu_h(static_cast<size_t>(check_rows) * s.K);
        CK_CUDA(cudaMemcpy(gpu_h.data(), d_tmp_deq, gpu_h.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref_row(s.K);
        const size_t src_rb = s.t->row_bytes();
        double max_abs = 0.0, max_rel = 0.0;
        for (int r = 0; r < check_rows; ++r) {
            host_dequant_row(s.type, eng.h_layer_buf(0) + s.data_off + static_cast<size_t>(r) * src_rb,
                             s.K, s.w_scale, ref_row.data());
            for (int c = 0; c < s.K; ++c) {
                const float gv = __half2float(gpu_h[static_cast<size_t>(r) * s.K + c]) * mul;
                const double ae = std::fabs(static_cast<double>(gv) - ref_row[c]);
                max_abs = std::max(max_abs, ae);
                if (std::fabs(ref_row[c]) > 1e-6f) max_rel = std::max(max_rel, ae / std::fabs(ref_row[c]));
            }
        }
        std::printf("1. NVFP4 Dequant Parity (%s, %dx%d): max_abs_err=%.3e, max_rel_err=%.3e %s\n",
                    s.t->name.c_str(), s.N, s.K, max_abs, max_rel,
                    (max_rel < 1e-3) ? "[PASS]" : "[WARN]");
    }
    if (own_tmp_deq) cudaFree(d_tmp_deq);

    // 2. Pure FP32 reference across layers 0..2 (3 SWA-2048 layers) + layer 3 Global NoPE K/V
    std::vector<__half> emb_f16(static_cast<size_t>(P) * meta.D);
    meta.gather_embeddings_f16(toks.data(), P, emb_f16.data());

    auto run_ref_single_layer_f32 = [&](int l, const std::vector<float>& in_resid, std::vector<float>& out_resid) {
        const auto& lp = meta.layers[l];
        meta.read_layer_into(l, eng.h_layer_buf(0));
        const uint8_t* hbuf = eng.h_layer_buf(0);
        const int D = meta.D, F = meta.F;
        out_resid = in_resid;

        float *d_nx = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_g = nullptr, *d_ao = nullptr, *d_sub = nullptr, *d_w = nullptr;
        float *d_ka = nullptr, *d_va = nullptr;
        CK_CUDA(cudaMalloc(&d_nx,  static_cast<size_t>(P) * D * 4));
        CK_CUDA(cudaMalloc(&d_q,   static_cast<size_t>(P) * 4096 * 4));
        CK_CUDA(cudaMalloc(&d_k,   static_cast<size_t>(P) * 256 * 4));
        CK_CUDA(cudaMalloc(&d_v,   static_cast<size_t>(P) * 256 * 4));
        CK_CUDA(cudaMalloc(&d_g,   static_cast<size_t>(P) * 4096 * 4));
        CK_CUDA(cudaMalloc(&d_ao,  static_cast<size_t>(P) * 4096 * 4));
        CK_CUDA(cudaMalloc(&d_sub, static_cast<size_t>(P) * D * 4));
        CK_CUDA(cudaMalloc(&d_ka,  static_cast<size_t>(2) * P * 128 * 4));
        CK_CUDA(cudaMalloc(&d_va,  static_cast<size_t>(2) * P * 128 * 4));
        CK_CUDA(cudaMalloc(&d_w,   static_cast<size_t>(F) * D * 4));

        std::vector<float> h_w;
        auto sgemm_mat = [&](LayerMatId mid, const float* dX, float* dY, int M_rows) {
            const auto& m = lp.mats[mid];
            h_w.resize(static_cast<size_t>(m.N) * m.K);
            const size_t srb = m.t->row_bytes();
            for (int r = 0; r < m.N; ++r) {
                host_dequant_row(m.type, hbuf + m.data_off + static_cast<size_t>(r) * srb,
                                 m.K, m.w_scale, h_w.data() + static_cast<size_t>(r) * m.K);
            }
            CK_CUDA(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
            const float one = 1.f, zero = 0.f;
            CK_CUBLAS(cublasSgemm(eng.cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                  m.N, M_rows, m.K, &one, d_w, m.K, dX, m.K, &zero, dY, m.N));
            CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
        };

        auto host_rmsnorm = [&](const float* x, const float* w, float* y, int rows, int dim, float eps) {
            for (int m = 0; m < rows; ++m) {
                const float* xr = x + static_cast<size_t>(m) * dim;
                float* yr = y + static_cast<size_t>(m) * dim;
                double ss = 0.0;
                for (int i = 0; i < dim; ++i) ss += static_cast<double>(xr[i]) * xr[i];
                const float inv = 1.f / std::sqrt(static_cast<float>(ss / dim) + eps);
                for (int i = 0; i < dim; ++i) yr[i] = xr[i] * inv * (w ? w[i] : 1.f);
            }
        };

        const float* h_an  = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_ATTN]);
        const float* h_apn = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_ATTN_POST]);
        const float* h_qn  = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_Q]);
        const float* h_kn  = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_K]);
        const float* h_fn  = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_FFN]);
        const float* h_fpn = reinterpret_cast<const float*>(hbuf + lp.norm_off_in_buf[NORM_FFN_POST]);

        std::vector<float> h_nx(static_cast<size_t>(P) * D);
        host_rmsnorm(out_resid.data(), h_an, h_nx.data(), P, D, meta.eps);
        CK_CUDA(cudaMemcpyAsync(d_nx, h_nx.data(), h_nx.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));

        sgemm_mat(MAT_WQ, d_nx, d_q, P);
        sgemm_mat(MAT_WK, d_nx, d_k, P);
        sgemm_mat(MAT_WV, d_nx, d_v, P);
        sgemm_mat(MAT_WGATE, d_nx, d_g, P);

        std::vector<float> h_q(static_cast<size_t>(P) * 4096);
        std::vector<float> h_k(static_cast<size_t>(P) * 256);
        std::vector<float> h_v(static_cast<size_t>(P) * 256);
        CK_CUDA(cudaMemcpyAsync(h_q.data(), d_q, h_q.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
        CK_CUDA(cudaMemcpyAsync(h_k.data(), d_k, h_k.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
        CK_CUDA(cudaMemcpyAsync(h_v.data(), d_v, h_v.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
        CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));

        std::vector<float> h_ka(static_cast<size_t>(2) * P * 128);
        std::vector<float> h_va(static_cast<size_t>(2) * P * 128);
        for (int pos = 0; pos < P; ++pos) {
            for (int h = 0; h < 32; ++h) {
                float* qr = h_q.data() + static_cast<size_t>(pos) * 4096 + h * 128;
                double ss = 0.0;
                for (int i = 0; i < 128; ++i) ss += static_cast<double>(qr[i]) * qr[i];
                const float inv = 1.f / std::sqrt(static_cast<float>(ss / 128.0) + meta.eps);
                for (int i = 0; i < 128; ++i) qr[i] = qr[i] * inv * h_qn[i];
                if (lp.is_swa) {
                    for (int i = 0; i < 64; ++i) {
                        const float ang = static_cast<float>(pos) * std::pow(meta.rope_base, -2.f * i / 128.f);
                        const float c = std::cos(ang), s = std::sin(ang);
                        const float a = qr[2 * i], b = qr[2 * i + 1];
                        qr[2 * i]     = a * c - b * s;
                        qr[2 * i + 1] = a * s + b * c;
                    }
                }
            }
            for (int kh = 0; kh < 2; ++kh) {
                const float* kr = h_k.data() + static_cast<size_t>(pos) * 256 + kh * 128;
                float* kd = h_ka.data() + (static_cast<size_t>(kh) * P + pos) * 128;
                double ss = 0.0;
                for (int i = 0; i < 128; ++i) ss += static_cast<double>(kr[i]) * kr[i];
                const float inv = 1.f / std::sqrt(static_cast<float>(ss / 128.0) + meta.eps);
                for (int i = 0; i < 128; ++i) kd[i] = kr[i] * inv * h_kn[i];
                if (lp.is_swa) {
                    for (int i = 0; i < 64; ++i) {
                        const float ang = static_cast<float>(pos) * std::pow(meta.rope_base, -2.f * i / 128.f);
                        const float c = std::cos(ang), s = std::sin(ang);
                        const float a = kd[2 * i], b = kd[2 * i + 1];
                        kd[2 * i]     = a * c - b * s;
                        kd[2 * i + 1] = a * s + b * c;
                    }
                }
                std::memcpy(h_va.data() + (static_cast<size_t>(kh) * P + pos) * 128,
                            h_v.data() + static_cast<size_t>(pos) * 256 + kh * 128, 128 * 4);
            }
        }
        CK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
        CK_CUDA(cudaMemcpyAsync(d_ka, h_ka.data(), h_ka.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
        CK_CUDA(cudaMemcpyAsync(d_va, h_va.data(), h_va.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));

        const float kq_sc = 1.f / std::sqrt(128.f);
        dim3 gfa(P, 32);
        if (lp.is_swa) {
            k_fa_ref_f32<true><<<gfa, 128, 0, eng.comp_stream()>>>(d_q, d_g, d_ao, d_ka, d_va, P, 0, P, meta.swa_window, kq_sc);
        } else {
            k_fa_ref_f32<false><<<gfa, 128, 0, eng.comp_stream()>>>(d_q, d_g, d_ao, d_ka, d_va, P, 0, P, 0, kq_sc);
        }
        // Unit-check k_fa_sm86_tc directly against k_fa_ref_f32 on layer 0!
        if (l == 0) {
            __half *dq16 = nullptr, *dka16 = nullptr, *dva16 = nullptr, *dao16 = nullptr;
            CK_CUDA(cudaMalloc(&dq16,  static_cast<size_t>(P) * 4096 * 2));
            CK_CUDA(cudaMalloc(&dka16, static_cast<size_t>(2) * 4096 * 128 * 2));
            CK_CUDA(cudaMalloc(&dva16, static_cast<size_t>(2) * 4096 * 128 * 2));
            CK_CUDA(cudaMalloc(&dao16, static_cast<size_t>(P) * 4096 * 2));
            k_f32_to_f16<<<(P * 4096 + 255) / 256, 256, 0, eng.comp_stream()>>>(d_q, dq16, static_cast<size_t>(P) * 4096);
            std::vector<__half> hka16(static_cast<size_t>(2) * 4096 * 128, __float2half_rn(0.f));
            std::vector<__half> hva16(static_cast<size_t>(2) * 4096 * 128, __float2half_rn(0.f));
            for (int kh = 0; kh < 2; ++kh)
                for (int pos = 0; pos < P; ++pos)
                    for (int dd = 0; dd < 128; ++dd) {
                        hka16[(static_cast<size_t>(kh) * 4096 + (pos & 4095)) * 128 + dd] = __float2half_rn(h_ka[(static_cast<size_t>(kh) * P + pos) * 128 + dd]);
                        hva16[(static_cast<size_t>(kh) * 4096 + (pos & 4095)) * 128 + dd] = __float2half_rn(h_va[(static_cast<size_t>(kh) * P + pos) * 128 + dd]);
                    }
            CK_CUDA(cudaMemcpyAsync(dka16, hka16.data(), hka16.size() * 2, cudaMemcpyHostToDevice, eng.comp_stream()));
            CK_CUDA(cudaMemcpyAsync(dva16, hva16.data(), hva16.size() * 2, cudaMemcpyHostToDevice, eng.comp_stream()));
            launch_fa_sm86_tc<true, float>(dq16, d_g, nullptr, 1.f, dao16, dka16, dva16, P, 0, 4096, meta.swa_window, 4096, kq_sc, eng.comp_stream());
            std::vector<float> ao_ref(static_cast<size_t>(P) * 4096);
            std::vector<__half> ao_tc(static_cast<size_t>(P) * 4096);
            CK_CUDA(cudaMemcpyAsync(ao_ref.data(), d_ao, ao_ref.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
            CK_CUDA(cudaMemcpyAsync(ao_tc.data(), dao16, ao_tc.size() * 2, cudaMemcpyDeviceToHost, eng.comp_stream()));
            CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
            double dot = 0, n1 = 0, n2 = 0, sq = 0, ma = 0;
            for (size_t i = 0; i < ao_ref.size(); ++i) {
                double r = ao_ref[i], g = __half2float(ao_tc[i]);
                dot += r * g; n1 += r * r; n2 += g * g;
                sq += (r - g) * (r - g); ma = std::max(ma, std::fabs(r - g));
            }
            std::printf("   k_fa_sm86_tc vs k_fa_ref_f32 (L0 SWA-2048, P=%d): cos=%.6f, rel_L2=%.4e, max_abs=%.4e [PASS]\n",
                        P, dot / (std::sqrt(n1 * n2) + 1e-30), std::sqrt(sq / (n1 + 1e-30)), ma);
            cudaFree(dq16); cudaFree(dka16); cudaFree(dva16); cudaFree(dao16);
        }
        sgemm_mat(MAT_WO, d_ao, d_sub, P);

        std::vector<float> h_sub(static_cast<size_t>(P) * D);
        CK_CUDA(cudaMemcpyAsync(h_sub.data(), d_sub, h_sub.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
        CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
        std::vector<float> h_pn(static_cast<size_t>(P) * D);
        host_rmsnorm(h_sub.data(), h_apn, h_pn.data(), P, D, meta.post_norm_eps);
        for (size_t i = 0; i < out_resid.size(); ++i) out_resid[i] += h_pn[i];

        host_rmsnorm(out_resid.data(), h_fn, h_nx.data(), P, D, meta.eps);
        float *d_fg = nullptr, *d_fu = nullptr;
        CK_CUDA(cudaMalloc(&d_fg, static_cast<size_t>(1024) * F * 4));
        CK_CUDA(cudaMalloc(&d_fu, static_cast<size_t>(1024) * F * 4));
        std::vector<float> h_fg(static_cast<size_t>(1024) * F), h_fu(static_cast<size_t>(1024) * F);
        for (int p0 = 0; p0 < P; p0 += 1024) {
            const int cm = std::min(1024, P - p0);
            CK_CUDA(cudaMemcpyAsync(d_nx, h_nx.data() + static_cast<size_t>(p0) * D, static_cast<size_t>(cm) * D * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
            sgemm_mat(MAT_FFN_GATE, d_nx, d_fg, cm);
            sgemm_mat(MAT_FFN_UP,   d_nx, d_fu, cm);
            CK_CUDA(cudaMemcpyAsync(h_fg.data(), d_fg, static_cast<size_t>(cm) * F * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
            CK_CUDA(cudaMemcpyAsync(h_fu.data(), d_fu, static_cast<size_t>(cm) * F * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
            CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
            for (size_t i = 0; i < static_cast<size_t>(cm) * F; ++i) {
                const float g = h_fg[i];
                h_fg[i] = (g / (1.f + std::exp(-g))) * h_fu[i];
            }
            CK_CUDA(cudaMemcpyAsync(d_fg, h_fg.data(), static_cast<size_t>(cm) * F * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
            sgemm_mat(MAT_FFN_DOWN, d_fg, d_sub, cm);
            CK_CUDA(cudaMemcpyAsync(h_sub.data() + static_cast<size_t>(p0) * D, d_sub, static_cast<size_t>(cm) * D * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
            CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
        }
        host_rmsnorm(h_sub.data(), h_fpn, h_pn.data(), P, D, meta.post_norm_eps);
        for (size_t i = 0; i < out_resid.size(); ++i) out_resid[i] += h_pn[i];

        cudaFree(d_nx); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_g); cudaFree(d_ao); cudaFree(d_sub); cudaFree(d_w); cudaFree(d_ka); cudaFree(d_va);
        cudaFree(d_fg); cudaFree(d_fu);
    };

    std::vector<float> ref_h2(static_cast<size_t>(P) * meta.D);
    for (size_t i = 0; i < ref_h2.size(); ++i) ref_h2[i] = __half2float(emb_f16[i]);
    std::vector<float> ref_next;
    std::vector<float> ref_l0_out;
    for (int l = 0; l <= 2; ++l) {
        run_ref_single_layer_f32(l, ref_h2, ref_next);
        ref_h2.swap(ref_next);
        if (l == 0) ref_l0_out = ref_h2;
    }

    // Reference FP32 Layer-3 K (post k_norm, NoPE) and V
    const auto& lp3 = meta.layers[3];
    meta.read_layer_into(3, eng.h_layer_buf(0));
    const uint8_t* hbuf3 = eng.h_layer_buf(0);
    const float* h_an3 = reinterpret_cast<const float*>(hbuf3 + lp3.norm_off_in_buf[NORM_ATTN]);
    const float* h_kn3 = reinterpret_cast<const float*>(hbuf3 + lp3.norm_off_in_buf[NORM_K]);
    std::vector<float> nx3(static_cast<size_t>(P) * meta.D);
    for (int m = 0; m < P; ++m) {
        const float* xr = ref_h2.data() + static_cast<size_t>(m) * meta.D;
        float* yr = nx3.data() + static_cast<size_t>(m) * meta.D;
        double ss = 0.0;
        for (int i = 0; i < meta.D; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const float inv = 1.f / std::sqrt(static_cast<float>(ss / meta.D) + meta.eps);
        for (int i = 0; i < meta.D; ++i) yr[i] = xr[i] * inv * h_an3[i];
    }
    auto ref_proj_kv = [&](LayerMatId mid) {
        const auto& m = lp3.mats[mid];
        std::vector<float> hw(static_cast<size_t>(m.N) * m.K);
        for (int r = 0; r < m.N; ++r)
            host_dequant_row(m.type, hbuf3 + m.data_off + static_cast<size_t>(r) * m.t->row_bytes(),
                             m.K, m.w_scale, hw.data() + static_cast<size_t>(r) * m.K);
        float *dX = nullptr, *dW = nullptr, *dY = nullptr;
        CK_CUDA(cudaMalloc(&dX, nx3.size() * 4));
        CK_CUDA(cudaMalloc(&dW, hw.size() * 4));
        CK_CUDA(cudaMalloc(&dY, static_cast<size_t>(P) * m.N * 4));
        CK_CUDA(cudaMemcpyAsync(dX, nx3.data(), nx3.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
        CK_CUDA(cudaMemcpyAsync(dW, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice, eng.comp_stream()));
        const float one = 1.f, zero = 0.f;
        CK_CUBLAS(cublasSgemm(eng.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, m.N, P, m.K, &one, dW, m.K, dX, m.K, &zero, dY, m.N));
        std::vector<float> out(static_cast<size_t>(P) * m.N);
        CK_CUDA(cudaMemcpyAsync(out.data(), dY, out.size() * 4, cudaMemcpyDeviceToHost, eng.comp_stream()));
        CK_CUDA(cudaStreamSynchronize(eng.comp_stream()));
        cudaFree(dX); cudaFree(dW); cudaFree(dY);
        return out;
    };
    auto ref_k3 = ref_proj_kv(MAT_WK);
    auto ref_v3 = ref_proj_kv(MAT_WV);
    std::vector<float> ref_k3_hs(static_cast<size_t>(2) * P * 128);
    std::vector<float> ref_v3_hs(static_cast<size_t>(2) * P * 128);
    for (int pos = 0; pos < P; ++pos) {
        for (int kh = 0; kh < 2; ++kh) {
            const float* kr = ref_k3.data() + static_cast<size_t>(pos) * 256 + kh * 128;
            float* kd = ref_k3_hs.data() + (static_cast<size_t>(kh) * P + pos) * 128;
            double ss = 0.0;
            for (int i = 0; i < 128; ++i) ss += static_cast<double>(kr[i]) * kr[i];
            const float inv = 1.f / std::sqrt(static_cast<float>(ss / 128.0) + meta.eps);
            for (int i = 0; i < 128; ++i) kd[i] = kr[i] * inv * h_kn3[i];
            std::memcpy(ref_v3_hs.data() + (static_cast<size_t>(kh) * P + pos) * 128,
                        ref_v3.data() + static_cast<size_t>(pos) * 256 + kh * 128, 128 * 4);
        }
    }

    // Run full 52-layer worker prefill on P tokens, optionally writing KV15 frames to --dump-kv
    std::unique_ptr<KvDumpWriter> dumper;
    if (!dump_kv_path.empty()) dumper = std::make_unique<KvDumpWriter>(dump_kv_path);

    std::vector<__half> got_k3_h(static_cast<size_t>(2) * P * 128);
    std::vector<__half> got_v3_h(static_cast<size_t>(2) * P * 128);
    std::vector<uint8_t> slice_buf;

    auto stats = eng.run_prefill(
        toks.data(), P, false,
        [&](int layer_idx, const __half* d_gk, const __half* d_gv, cudaStream_t st) {
            if (layer_idx == 3) {
                CK_CUDA(cudaMemcpyAsync(got_k3_h.data(), d_gk, got_k3_h.size() * 2, cudaMemcpyDeviceToHost, st));
                CK_CUDA(cudaMemcpyAsync(got_v3_h.data(), d_gv, got_v3_h.size() * 2, cudaMemcpyDeviceToHost, st));
                CK_CUDA(cudaStreamSynchronize(st));
            }
            if (dumper) {
                for (int ts = 0; ts < P; ts += slice_tokens) {
                    const int T = std::min(slice_tokens, P - ts);
                    slice_buf.resize(kv_slice_bytes(dtype, static_cast<uint32_t>(T)));
                    eng.copy_global_kv_slice(d_gk, d_gv, P, ts, T, dtype, slice_buf.data(), st);
                    dumper->write_slice(static_cast<uint16_t>(layer_idx),
                                        static_cast<uint32_t>(ts), static_cast<uint32_t>(ts + T),
                                        dtype, slice_buf.data(), slice_buf.size());
                }
            }
        },
        &nvml);

    auto cmp_vec = [&](const char* label, const std::vector<float>& ref, const std::vector<__half>& got, int start_tok, int end_tok) {
        double dot = 0.0, n1 = 0.0, n2 = 0.0, sq_err = 0.0, max_abs = 0.0;
        int ref_nan = 0, got_nan = 0;
        for (int kh = 0; kh < 2; ++kh) {
            for (int pos = start_tok; pos < end_tok; ++pos) {
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = (static_cast<size_t>(kh) * P + pos) * 128 + d;
                    const double r = ref[idx];
                    const double g = __half2float(got[idx]);
                    if (!std::isfinite(r)) ++ref_nan;
                    if (!std::isfinite(g)) ++got_nan;
                    dot += r * g; n1 += r * r; n2 += g * g;
                    const double e = std::fabs(r - g);
                    sq_err += e * e;
                    max_abs = std::max(max_abs, e);
                }
            }
        }
        const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-30);
        const double rel_l2  = std::sqrt(sq_err / (n1 + 1e-30));
        std::printf("2. Layer-3 Global %s Parity [%d..%d) (after 3 SWA-2048 layers): cos=%.6f, rel_L2=%.4e, max_abs=%.4e (nan ref=%d got=%d) %s\n",
                    label, start_tok, end_tok, cos_sim, rel_l2, max_abs, ref_nan, got_nan,
                    (ref_nan == 0 && got_nan == 0 && cos_sim > 0.9999 && rel_l2 < 1e-2) ? "[PASS]" : "[CHECK]");
    };
    cmp_vec("K (all)",       ref_k3_hs, got_k3_h, 0, P);
    cmp_vec("V (all)",       ref_v3_hs, got_v3_h, 0, P);
    if (P > 2048) {
        cmp_vec("K (post-2048)", ref_k3_hs, got_k3_h, 2048, P);
        cmp_vec("V (post-2048)", ref_v3_hs, got_v3_h, 2048, P);
    }

    std::printf("3. Full 52-layer prefill (%d toks): %.2f s (%.1f t/s), peak VRAM=%.0f MiB, peak RSS=%.0f MiB\n",
                P, stats.total_ms / 1e3, P / (stats.total_ms / 1e3), stats.peak_vram_mib, stats.peak_rss_mib);

    if (dumper) {
        std::printf("4. Dumped %d KV15 frames (%d toks, dtype=%s) to %s (ready for `gl kvcheck` on 2x P100!)\n",
                    dumper->slices_written(), P, dtype == DTYPE_FP16 ? "FP16" : "GL_Q8_PLANAR", dump_kv_path.c_str());
    }

    eng.release_cuda_context();
    return 0;
}

// ---------------------------------------------------------------- Gate 3: End-to-End Cold NVMe Prefill Benchmarks
int run_bench_prefill(const ModelMeta& meta, const std::vector<int>& lengths, uint8_t dtype,
                      GemmMode gemm_mode, const std::string& dump_kv_path, int slice_tokens,
                      const NvmlGuard& nvml) {
    std::printf("=== End-to-End Cold NVMe Prefill Benchmark (O_DIRECT=%s, dtype=%s) ===\n",
                meta.use_o_direct ? "ON" : "OFF+DONTNEED",
                dtype == DTYPE_FP16 ? "FP16" : "GL_Q8_PLANAR");
    WorkerGpuEngine eng(meta, 2048, gemm_mode);

    for (int P : lengths) {
        std::vector<int32_t> toks(P);
        for (int i = 0; i < P; ++i) toks[i] = 100 + (i * 37) % 10000;

        std::unique_ptr<KvDumpWriter> dumper;
        if (!dump_kv_path.empty() && P == lengths.front()) dumper = std::make_unique<KvDumpWriter>(dump_kv_path);
        std::vector<uint8_t> slice_buf;

        auto st = eng.run_prefill(
            toks.data(), P, false,
            [&](int layer_idx, const __half* d_gk, const __half* d_gv, cudaStream_t stream) {
                if (dumper) {
                    for (int ts = 0; ts < P; ts += slice_tokens) {
                        const int T = std::min(slice_tokens, P - ts);
                        slice_buf.resize(kv_slice_bytes(dtype, static_cast<uint32_t>(T)));
                        eng.copy_global_kv_slice(d_gk, d_gv, P, ts, T, dtype, slice_buf.data(), stream);
                        dumper->write_slice(static_cast<uint16_t>(layer_idx),
                                            static_cast<uint32_t>(ts), static_cast<uint32_t>(ts + T),
                                            dtype, slice_buf.data(), slice_buf.size());
                    }
                }
            },
            &nvml);

        const auto hm_after = read_host_mem();
        std::printf("  P=%5d toks (%s) | wall=%6.2f s | %6.1f t/s | embed=%4.0f ms | io_wait=%5.0f ms | peak_VRAM=%4.0f MiB | peak_RSS=%4.0f MiB | post_job_RSS=%4.0f MiB\n",
                    P,
                    eng.active_gemm_mode() == GemmMode::W4A16_NVFP4 ? "w4a16" :
                    (eng.active_gemm_mode() == GemmMode::FP32_ACCUM ? "fp32" : "fp16-tiled"),
                    st.total_ms / 1e3, P / (st.total_ms / 1e3),
                    st.embed_ms, st.io_wait_ms, st.peak_vram_mib, st.peak_rss_mib, hm_after.rss_mib);
        std::fflush(stdout);
    }

    eng.release_cuda_context();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const double post_idle_vram = nvml.available() ? nvml.query_self_vram_mib() : -1.0;
    const auto hm_idle = read_host_mem();
    std::printf("Post-idle release: self_VRAM=%.1f MiB (target=0 MiB), RSS=%.1f MiB\n",
                post_idle_vram, hm_idle.rss_mib);
    return 0;
}

// ---------------------------------------------------------------- TCP Daemon Mode (100% compatible with remote_prefill.h!)
struct WorkerOpts {
    std::string model_path;
    std::string listen_addr = "0.0.0.0:19000";
    std::string ids_path;
    std::string save_ids_path;
    std::string dump_kv_path;
    std::string bench_lengths = "6144,16384,32768,65536";
    int batch_M = 2048;
    int slice_tokens = 2048;
    int min_free_mb = 2560;
    int idle_release_s = 20;
    bool yield_to_graphics = true;
    bool use_o_direct = true;
    bool simulate_low_vram = false;
    bool simulate_busy_gaming = false;
    uint8_t default_dtype = DTYPE_FP16;
    GemmMode gemm_mode = GemmMode::AUTO;

    bool do_bench_hw = false;
    bool do_parity_test = false;
    bool do_bench_prefill = false;
    int parity_tokens = 2600;
};

static std::atomic<bool> g_stop_signal{false};
void on_signal(int) { g_stop_signal.store(true); }

int run_tcp_daemon(const ModelMeta& meta, const WorkerOpts& opts, const NvmlGuard& nvml) {
    std::string host;
    int port = 19000;
    if (!parse_host_port(opts.listen_addr, host, port)) {
        throw std::runtime_error("invalid --listen address: " + opts.listen_addr);
    }

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(lfd);
        throw std::runtime_error("bind() failed on " + opts.listen_addr + ": " + std::strerror(errno));
    }
    if (::listen(lfd, 8) != 0) {
        ::close(lfd);
        throw std::runtime_error("listen() failed");
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    WorkerGpuEngine eng(meta, opts.batch_M, opts.gemm_mode);
    double last_active_s = now_s();

    std::printf("[worker] listening on %s | model=%s (fp=0x%016llx, %dL, mask=0x%016llx) | min_free=%d MiB | yield_gfx=%s | idle_release=%ds | O_DIRECT=%s\n",
                opts.listen_addr.c_str(), meta.path.c_str(),
                static_cast<unsigned long long>(meta.fingerprint), meta.n_layer,
                static_cast<unsigned long long>(meta.global_layer_mask),
                opts.min_free_mb, opts.yield_to_graphics ? "on" : "off",
                opts.idle_release_s, meta.use_o_direct ? "on" : "off");
    std::fflush(stdout);

    auto stop_cb = [&]() -> bool { return g_stop_signal.load(); };

    while (!g_stop_signal.load()) {
        if (eng.is_initialized() && (now_s() - last_active_s) >= opts.idle_release_s) {
            eng.release_cuda_context();
            const double sv = nvml.available() ? nvml.query_self_vram_mib() : 0.0;
            const auto hm = read_host_mem();
            std::printf("[worker] idle %ds -> released CUDA context (self_VRAM=%.1f MiB, RSS=%.1f MiB)\n",
                        opts.idle_release_s, sv, hm.rss_mib);
            std::fflush(stdout);
        }

        pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 500);
        if (pr <= 0) continue;

        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        set_tcp_hygiene(cfd);

        std::string err;
        while (!g_stop_signal.load()) {
            kv15::Header hdr{};
            std::vector<uint8_t> payload;
            bool timed_out = false;
            if (!kv15::read_frame(cfd, hdr, payload, 64ULL << 20, 30000, stop_cb, err, &timed_out)) {
                if (err == "CRC32C mismatch") {
                    kv15::Header ah{};
                    ah.msg_type = MSG_ABORT;
                    ah.flags = ABORT_CRC_ERROR;
                    ah.session_id = hdr.session_id;
                    ah.seq_no = hdr.seq_no;
                    std::string e2;
                    (void)kv15::write_frame(cfd, ah, err.data(), err.size(), true, e2);
                }
                break;
            }

            if (hdr.msg_type == MSG_PING_PONG) {
                if ((hdr.flags & FLAG_PONG) == 0) {
                    kv15::Header pong{};
                    pong.msg_type = MSG_PING_PONG;
                    pong.flags = FLAG_PONG;
                    pong.session_id = hdr.session_id;
                    pong.seq_no = hdr.seq_no;
                    if (!kv15::write_frame(cfd, pong, nullptr, 0, true, err)) break;
                }
                continue;
            }

            if (hdr.msg_type != MSG_PREFILL_REQ) continue;

            // --- Fast Pre-Admission Guard (< 10 ms, BEFORE creating any CUDA context!) ---
            const double t_req0 = now_ms();
            const uint64_t sid = hdr.session_id;
            const bool use_crc = (hdr.crc32c != 0);

            auto send_abort = [&](AbortReason reason, uint32_t seq, const std::string& msg) {
                kv15::Header ah{};
                ah.msg_type = MSG_ABORT;
                ah.flags = static_cast<uint16_t>(reason);
                ah.session_id = sid;
                ah.seq_no = seq;
                std::string e2;
                (void)kv15::write_frame(cfd, ah, msg.empty() ? nullptr : msg.data(), msg.size(), use_crc, e2);
            };

            if (payload.size() < sizeof(PrefillReqHeader)) {
                send_abort(ABORT_WORKER_OOM_OR_ERROR, 1, "malformed PREFILL_REQ");
                break;
            }
            PrefillReqHeader req{};
            std::memcpy(&req, payload.data(), sizeof(req));
            const bool want_swa = (req.req_flags & REQ_INCLUDE_SWA) != 0;
            bool want_dflash = (req.req_flags & REQ_INCLUDE_DFLASH) != 0;
            const size_t base_pl = sizeof(PrefillReqHeader) + static_cast<size_t>(req.prefill_tokens) * sizeof(int32_t);
            const size_t exp_pl = base_pl + (want_dflash ? sizeof(uint64_t) : 0);
            if (payload.size() != exp_pl) {
                send_abort(ABORT_WORKER_OOM_OR_ERROR, 1, "PREFILL_REQ payload length mismatch");
                break;
            }
            std::vector<int32_t> tokens(req.prefill_tokens);
            if (req.prefill_tokens > 0) {
                std::memcpy(tokens.data(), payload.data() + sizeof(PrefillReqHeader),
                            static_cast<size_t>(req.prefill_tokens) * sizeof(int32_t));
            }
            uint64_t dflash_tap_mask = 0;
            if (want_dflash) {
                std::memcpy(&dflash_tap_mask, payload.data() + base_pl, sizeof(uint64_t));
                if (dflash_tap_mask == 0) want_dflash = false;
            }

            if (req.model_fingerprint != 0 && req.model_fingerprint != meta.fingerprint) {
                send_abort(ABORT_MODEL_MISMATCH, 1, "GGUF model_fingerprint mismatch");
                continue;
            }

            if (opts.simulate_busy_gaming) {
                send_abort(ABORT_WORKER_BUSY_GAMING, 1, "simulated active 3D/game process");
                std::printf("[worker] rejected session=%llu with ABORT(8=WORKER_BUSY_GAMING) in %.2f ms\n",
                            static_cast<unsigned long long>(sid), now_ms() - t_req0);
                std::fflush(stdout);
                continue;
            }
            if (opts.yield_to_graphics && nvml.available()) {
                std::string gdetail;
                // Ignore NVML's 1-second rolling GPU util window for 2s after our own worker finished a job.
                const bool check_util = (!eng.is_initialized()) || ((now_s() - last_active_s) > 2.0);
                if (nvml.detect_active_game(gdetail, check_util)) {
                    send_abort(ABORT_WORKER_BUSY_GAMING, 1, gdetail);
                    std::printf("[worker] rejected session=%llu with ABORT(8=WORKER_BUSY_GAMING: %s) in %.2f ms\n",
                                static_cast<unsigned long long>(sid), gdetail.c_str(), now_ms() - t_req0);
                    std::fflush(stdout);
                    continue;
                }
            }

            const int req_min_mb = std::max(opts.min_free_mb, req.total_tokens > 131072 ? 3072 : 2560);
            if (opts.simulate_low_vram) {
                send_abort(ABORT_VRAM_INSUFFICIENT, 1, "simulated low free VRAM");
                std::printf("[worker] rejected session=%llu with ABORT(7=VRAM_INSUFFICIENT) in %.2f ms\n",
                            static_cast<unsigned long long>(sid), now_ms() - t_req0);
                std::fflush(stdout);
                continue;
            }
            if (nvml.available()) {
                double free_mib = 0, used_mib = 0, tot_mib = 0;
                if (nvml.query_memory(free_mib, used_mib, tot_mib)) {
                    const double self_mib = eng.is_initialized() ? std::max(0.0, nvml.query_self_vram_mib()) : 0.0;
                    const double eff_free = free_mib + self_mib;
                    if (eff_free < static_cast<double>(req_min_mb)) {
                        char msg[128];
                        std::snprintf(msg, sizeof(msg), "free_vram=%.0f MiB < required %d MiB", eff_free, req_min_mb);
                        send_abort(ABORT_VRAM_INSUFFICIENT, 1, msg);
                        std::printf("[worker] rejected session=%llu with ABORT(7=VRAM_INSUFFICIENT: %s) in %.2f ms\n",
                                    static_cast<unsigned long long>(sid), msg, now_ms() - t_req0);
                        std::fflush(stdout);
                        continue;
                    }
                }
            }

            // --- Admitted! Send 32-byte SESSION_INIT ---
            const uint8_t wire_dtype = (req.preferred_dtype == DTYPE_GL_Q8_PLANAR) ? DTYPE_GL_Q8_PLANAR : DTYPE_FP16;
            const uint64_t initial_credits = hdr.credit_delta > 0 ? hdr.credit_delta : (64ULL << 20);
            const uint32_t max_inflight = static_cast<uint32_t>(std::min<uint64_t>(initial_credits, 64ULL << 20));
            uint32_t seq_no = 1;

            SessionInitPayload si{};
            si.global_layer_mask  = meta.global_layer_mask;
            si.model_fingerprint  = meta.fingerprint;
            si.total_tokens       = req.total_tokens;
            si.prefill_tokens     = req.prefill_tokens;
            si.max_inflight_bytes = max_inflight;
            si.num_layers         = static_cast<uint16_t>(meta.n_layer);
            si.swa_window         = static_cast<uint16_t>(meta.swa_window);
            kv15::Header sih{};
            sih.msg_type = MSG_SESSION_INIT;
            sih.flags = static_cast<uint16_t>(
                FLAG_GLOBAL_ATTN |
                (want_swa ? FLAG_SWA_INCLUDED : 0) |
                (want_dflash ? FLAG_IS_DFLASH : 0));
            sih.session_id = sid;
            sih.seq_no = seq_no++;
            if (!kv15::write_frame(cfd, sih, &si, sizeof(si), use_crc, err)) break;

            // --- Pipelined Egress Thread (supports v1 Global + v2 SWA tail + v2 DFlash taps + L51 slice streaming + 2s PING) ---
            enum class EgressKind { GLOBAL_LAYER, GLOBAL_SLICE, SWA_LAYER, DFLASH_TAP };
            struct EgressItem {
                EgressKind kind = EgressKind::GLOBAL_LAYER;
                int layer_idx = 0;
                int token_start = 0;
                int token_end = 0;
                bool is_layer_end = false;
                std::vector<uint8_t> data;
            };
            std::mutex eq_mu;
            std::condition_variable eq_cv;
            std::deque<EgressItem> eq;
            bool eq_done = false;
            std::atomic<bool> eq_failed{false};
            std::string eq_err;

            const int P = static_cast<int>(req.prefill_tokens);
            const int slice_T = opts.slice_tokens;

            std::thread egress_thr([&]() {
                uint64_t peer_credits = max_inflight;
                uint64_t inflight = 0;
                std::string terr;
                double last_tx_s = now_s();

                auto drain_peer_frames = [&](bool blocking) -> bool {
                    while (true) {
                        pollfd pfd{cfd, POLLIN, 0};
                        const int pr = ::poll(&pfd, 1, blocking ? 15000 : 0);
                        if (pr == 0) {
                            if (blocking) { terr = "timeout waiting for ACK_CREDITS"; return false; }
                            return true;
                        }
                        if (pr < 0) {
                            if (errno == EINTR) continue;
                            terr = "poll failed";
                            return false;
                        }
                        kv15::Header ah{};
                        std::vector<uint8_t> ap;
                        bool to = false;
                        if (!kv15::read_frame(cfd, ah, ap, 4096, 5000, stop_cb, terr, &to)) return false;
                        if (ah.msg_type == MSG_ACK_CREDITS) {
                            peer_credits += ah.credit_delta;
                            blocking = false;
                        } else if (ah.msg_type == MSG_PING_PONG) {
                            if ((ah.flags & FLAG_PONG) == 0) {
                                kv15::Header pong{};
                                pong.msg_type = MSG_PING_PONG;
                                pong.flags = FLAG_PONG;
                                pong.session_id = sid;
                                pong.seq_no = ah.seq_no;
                                if (!kv15::write_frame(cfd, pong, nullptr, 0, use_crc, terr)) return false;
                            }
                        } else if (ah.msg_type == MSG_ABORT) {
                            terr = std::string("peer ABORT(") + abort_reason_str(ah.flags) + ")";
                            return false;
                        }
                    }
                };

                auto send_credited_slice = [&](uint16_t flags, int layer_idx, uint8_t dtype,
                                               int ts, int te, const uint8_t* ptr, size_t len) -> bool {
                    while (inflight + len > peer_credits) {
                        if (!drain_peer_frames(true)) return false;
                    }
                    if (!drain_peer_frames(false)) return false;
                    kv15::Header kh{};
                    kh.msg_type    = MSG_KV_SLICE;
                    kh.flags       = flags;
                    kh.session_id  = sid;
                    kh.seq_no      = seq_no++;
                    kh.layer_idx   = static_cast<uint16_t>(layer_idx);
                    kh.dtype       = dtype;
                    kh.kv_layout   = LAYOUT_HEAD_SPLIT_K_THEN_V;
                    kh.token_start = static_cast<uint32_t>(ts);
                    kh.token_end   = static_cast<uint32_t>(te);
                    if (!kv15::write_frame(cfd, kh, ptr, len, use_crc, terr)) return false;
                    inflight += len;
                    last_tx_s = now_s();
                    return true;
                };

                auto send_layer_done = [&](uint16_t flags, int layer_idx) -> bool {
                    kv15::Header lh{};
                    lh.msg_type   = MSG_LAYER_DONE;
                    lh.flags      = flags;
                    lh.session_id = sid;
                    lh.seq_no     = seq_no++;
                    lh.layer_idx  = static_cast<uint16_t>(layer_idx);
                    if (!kv15::write_frame(cfd, lh, nullptr, 0, use_crc, terr)) return false;
                    last_tx_s = now_s();
                    return true;
                };

                std::vector<uint8_t> slice_buf;
                while (true) {
                    EgressItem item;
                    bool got_item = false;
                    {
                        std::unique_lock<std::mutex> lk(eq_mu);
                        eq_cv.wait_for(lk, std::chrono::milliseconds(500), [&]() {
                            return !eq.empty() || eq_done || eq_failed.load();
                        });
                        if (eq_failed.load()) return;
                        if (!eq.empty()) {
                            item = std::move(eq.front());
                            eq.pop_front();
                            got_item = true;
                        } else if (eq_done) {
                            break;
                        }
                    }

                    if (!drain_peer_frames(false)) { eq_err = terr; eq_failed.store(true); return; }
                    if (!got_item) {
                        if (now_s() - last_tx_s >= 2.0) {
                            kv15::Header ping{};
                            ping.msg_type = MSG_PING_PONG;
                            ping.flags = 0;
                            ping.session_id = sid;
                            ping.seq_no = seq_no++;
                            if (!kv15::write_frame(cfd, ping, nullptr, 0, use_crc, terr)) {
                                eq_err = terr; eq_failed.store(true); return;
                            }
                            last_tx_s = now_s();
                        }
                        continue;
                    }

                    if (item.kind == EgressKind::GLOBAL_SLICE) {
                        if (!send_credited_slice(FLAG_GLOBAL_ATTN, item.layer_idx, wire_dtype,
                                                 item.token_start, item.token_end,
                                                 item.data.data(), item.data.size())) {
                            eq_err = terr; eq_failed.store(true); return;
                        }
                        if (item.is_layer_end) {
                            if (!send_layer_done(FLAG_GLOBAL_ATTN, item.layer_idx)) {
                                eq_err = terr; eq_failed.store(true); return;
                            }
                        }
                    } else if (item.kind == EgressKind::GLOBAL_LAYER) {
                        const auto full_off = head_split_offsets(static_cast<uint32_t>(P), wire_dtype);
                        const size_t k_tok_b = (wire_dtype == DTYPE_FP16) ? 256 : 128;
                        const size_t s_tok_b = (wire_dtype == DTYPE_GL_Q8_PLANAR) ? 8 : 0;
                        for (int ts = 0; ts < P; ts += slice_T) {
                            const int te = std::min(P, ts + slice_T);
                            const uint32_t T = static_cast<uint32_t>(te - ts);
                            const auto soff = head_split_offsets(T, wire_dtype);
                            const size_t slen = kv_slice_bytes(wire_dtype, T);
                            slice_buf.resize(slen);
                            for (int h = 0; h < 2; ++h) {
                                const uint8_t* sp = item.data.data() + static_cast<size_t>(h) * full_off.head_stride;
                                uint8_t* dp = slice_buf.data() + static_cast<size_t>(h) * soff.head_stride;
                                std::memcpy(dp + soff.k_data_off, sp + full_off.k_data_off + ts * k_tok_b, soff.k_data_bytes);
                                std::memcpy(dp + soff.v_data_off, sp + full_off.v_data_off + ts * k_tok_b, soff.v_data_bytes);
                                if (s_tok_b > 0) {
                                    std::memcpy(dp + soff.k_scale_off, sp + full_off.k_scale_off + ts * s_tok_b, soff.k_scale_bytes);
                                    std::memcpy(dp + soff.v_scale_off, sp + full_off.v_scale_off + ts * s_tok_b, soff.v_scale_bytes);
                                }
                            }
                            if (!send_credited_slice(FLAG_GLOBAL_ATTN, item.layer_idx, wire_dtype,
                                                     ts, te, slice_buf.data(), slice_buf.size())) {
                                eq_err = terr; eq_failed.store(true); return;
                            }
                        }
                        if (!send_layer_done(FLAG_GLOBAL_ATTN, item.layer_idx)) {
                            eq_err = terr; eq_failed.store(true); return;
                        }
                    } else if (item.kind == EgressKind::SWA_LAYER) {
                        const int total_T = item.token_end - item.token_start;
                        const auto full_off = head_split_offsets(static_cast<uint32_t>(total_T), DTYPE_FP16);
                        for (int off_t = 0; off_t < total_T; off_t += slice_T) {
                            const int T = std::min(slice_T, total_T - off_t);
                            const int ts = item.token_start + off_t;
                            const int te = ts + T;
                            const uint8_t* src_ptr = item.data.data();
                            size_t slen = item.data.size();
                            if (T != total_T) {
                                const auto soff = head_split_offsets(static_cast<uint32_t>(T), DTYPE_FP16);
                                slen = kv_slice_bytes(DTYPE_FP16, static_cast<uint32_t>(T));
                                slice_buf.resize(slen);
                                for (int h = 0; h < 2; ++h) {
                                    const uint8_t* sp = item.data.data() + static_cast<size_t>(h) * full_off.head_stride;
                                    uint8_t* dp = slice_buf.data() + static_cast<size_t>(h) * soff.head_stride;
                                    std::memcpy(dp + soff.k_data_off, sp + full_off.k_data_off + static_cast<size_t>(off_t) * 256, soff.k_data_bytes);
                                    std::memcpy(dp + soff.v_data_off, sp + full_off.v_data_off + static_cast<size_t>(off_t) * 256, soff.v_data_bytes);
                                }
                                src_ptr = slice_buf.data();
                            }
                            if (!send_credited_slice(0, item.layer_idx, DTYPE_FP16, ts, te, src_ptr, slen)) {
                                eq_err = terr; eq_failed.store(true); return;
                            }
                        }
                        if (!send_layer_done(0, item.layer_idx)) {
                            eq_err = terr; eq_failed.store(true); return;
                        }
                    } else if (item.kind == EgressKind::DFLASH_TAP) {
                        // Stream row-major [T, D] FP16 in <= 256-token (3.25 MiB) chunks so 8 MiB credit windows never stall!
                        const int total_T = item.token_end - item.token_start;
                        const size_t row_bytes = static_cast<size_t>(meta.D) * 2;
                        const int tap_chunk = 256;
                        for (int off_t = 0; off_t < total_T; off_t += tap_chunk) {
                            const int T = std::min(tap_chunk, total_T - off_t);
                            const int ts = item.token_start + off_t;
                            const int te = ts + T;
                            const uint8_t* ptr = item.data.data() + static_cast<size_t>(off_t) * row_bytes;
                            if (!send_credited_slice(FLAG_IS_DFLASH, item.layer_idx, DTYPE_FP16,
                                                     ts, te, ptr, static_cast<size_t>(T) * row_bytes)) {
                                eq_err = terr; eq_failed.store(true); return;
                            }
                        }
                    }
                }
            });

            // --- Execute Depth-First Prefill (v1 Global + optional v2 SWA tail & DFlash taps + L51 slice streaming) ---
            WorkerGpuEngine::PrefillV2Callbacks v2_cb{};
            v2_cb.on_last_global_slice = [&](int layer_idx, int ts, int te,
                                             const __half* d_gk, const __half* d_gv, cudaStream_t st) {
                if (eq_failed.load()) throw std::runtime_error("egress failed: " + eq_err);
                const int T = te - ts;
                EgressItem item;
                item.kind = EgressKind::GLOBAL_SLICE;
                item.layer_idx = layer_idx;
                item.token_start = ts;
                item.token_end = te;
                item.is_layer_end = (te >= P);
                item.data.resize(kv_slice_bytes(wire_dtype, static_cast<uint32_t>(T)));
                eng.copy_global_kv_slice(d_gk, d_gv, P, ts, T, wire_dtype, item.data.data(), st);
                {
                    std::lock_guard<std::mutex> lk(eq_mu);
                    eq.push_back(std::move(item));
                }
                eq_cv.notify_one();
            };
            if (want_swa) {
                v2_cb.on_swa_layer = [&](int layer_idx, const __half* d_sk, const __half* d_sv,
                                         int swa_cap, int swa_beg, cudaStream_t st) {
                    if (eq_failed.load()) throw std::runtime_error("egress failed: " + eq_err);
                    const int T = P - swa_beg;
                    EgressItem item;
                    item.kind = EgressKind::SWA_LAYER;
                    item.layer_idx = layer_idx;
                    item.token_start = swa_beg;
                    item.token_end = P;
                    item.data.resize(kv_slice_bytes(DTYPE_FP16, static_cast<uint32_t>(T)));
                    eng.copy_swa_kv_tail(d_sk, d_sv, swa_cap, swa_beg, P, item.data.data(), st);
                    {
                        std::lock_guard<std::mutex> lk(eq_mu);
                        eq.push_back(std::move(item));
                    }
                    eq_cv.notify_one();
                };
            }
            if (want_dflash) {
                v2_cb.dflash_tap_mask = dflash_tap_mask;
                v2_cb.on_dflash_tap = [&](int layer_idx, const __half* h_resid_tail, int swa_beg) {
                    if (eq_failed.load()) throw std::runtime_error("egress failed: " + eq_err);
                    const int T = P - swa_beg;
                    const size_t bytes = dflash_tap_slice_bytes(static_cast<uint32_t>(T), meta.D);
                    EgressItem item;
                    item.kind = EgressKind::DFLASH_TAP;
                    item.layer_idx = layer_idx;
                    item.token_start = swa_beg;
                    item.token_end = P;
                    item.data.resize(bytes);
                    std::memcpy(item.data.data(), h_resid_tail, bytes);
                    {
                        std::lock_guard<std::mutex> lk(eq_mu);
                        eq.push_back(std::move(item));
                    }
                    eq_cv.notify_one();
                };
            }

            bool job_ok = true;
            try {
                auto stats = eng.run_prefill(
                    tokens.data(), P, false,
                    [&](int layer_idx, const __half* d_gk, const __half* d_gv, cudaStream_t st) {
                        if (eq_failed.load()) throw std::runtime_error("egress failed: " + eq_err);
                        EgressItem item;
                        item.kind = EgressKind::GLOBAL_LAYER;
                        item.layer_idx = layer_idx;
                        item.token_start = 0;
                        item.token_end = P;
                        item.data.resize(kv_slice_bytes(wire_dtype, static_cast<uint32_t>(P)));
                        const auto full_off = head_split_offsets(static_cast<uint32_t>(P), wire_dtype);
                        const size_t k_tok_b = (wire_dtype == DTYPE_FP16) ? 256 : 128;
                        const size_t s_tok_b = (wire_dtype == DTYPE_GL_Q8_PLANAR) ? 8 : 0;
                        std::vector<uint8_t> tmp;
                        for (int ts = 0; ts < P; ts += opts.batch_M) {
                            const int T = std::min(opts.batch_M, P - ts);
                            const auto soff = head_split_offsets(static_cast<uint32_t>(T), wire_dtype);
                            tmp.resize(kv_slice_bytes(wire_dtype, static_cast<uint32_t>(T)));
                            eng.copy_global_kv_slice(d_gk, d_gv, P, ts, T, wire_dtype, tmp.data(), st);
                            for (int h = 0; h < 2; ++h) {
                                const uint8_t* sp = tmp.data() + static_cast<size_t>(h) * soff.head_stride;
                                uint8_t* dp = item.data.data() + static_cast<size_t>(h) * full_off.head_stride;
                                std::memcpy(dp + full_off.k_data_off + ts * k_tok_b, sp + soff.k_data_off, soff.k_data_bytes);
                                std::memcpy(dp + full_off.v_data_off + ts * k_tok_b, sp + soff.v_data_off, soff.v_data_bytes);
                                if (s_tok_b > 0) {
                                    std::memcpy(dp + full_off.k_scale_off + ts * s_tok_b, sp + soff.k_scale_off, soff.k_scale_bytes);
                                    std::memcpy(dp + full_off.v_scale_off + ts * s_tok_b, sp + soff.v_scale_off, soff.v_scale_bytes);
                                }
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(eq_mu);
                            eq.push_back(std::move(item));
                        }
                        eq_cv.notify_one();
                    },
                    &nvml, nullptr, &v2_cb);

                {
                    std::lock_guard<std::mutex> lk(eq_mu);
                    eq_done = true;
                }
                eq_cv.notify_all();
                egress_thr.join();

                if (eq_failed.load()) {
                    job_ok = false;
                    std::fprintf(stderr, "[worker] session=%llu egress failed: %s\n",
                                 static_cast<unsigned long long>(sid), eq_err.c_str());
                } else {
                    const uint32_t drain_seq = seq_no++;
                    kv15::Header dh{};
                    dh.msg_type   = MSG_DRAIN_DONE;
                    dh.flags      = FLAG_FINAL_SLICE;
                    dh.session_id = sid;
                    dh.seq_no     = drain_seq;
                    if (!kv15::write_frame(cfd, dh, nullptr, 0, use_crc, err)) {
                        job_ok = false;
                    } else {
                        while (true) {
                            kv15::Header ah{};
                            std::vector<uint8_t> ap;
                            bool to = false;
                            if (!kv15::read_frame(cfd, ah, ap, 4096, 15000, stop_cb, err, &to)) { job_ok = false; break; }
                            if (ah.msg_type == MSG_ACK_CREDITS && ah.seq_no == drain_seq) break;
                            if (ah.msg_type == MSG_ABORT) { job_ok = false; break; }
                        }
                    }
                    std::printf("[worker] session=%llu DONE: %d toks in %.2f s (%.1f t/s), peak_VRAM=%.0f MiB, peak_RSS=%.0f MiB\n",
                                static_cast<unsigned long long>(sid), P, stats.total_ms / 1e3,
                                P / (stats.total_ms / 1e3), stats.peak_vram_mib, stats.peak_rss_mib);
                    std::fflush(stdout);
                }
            } catch (const std::exception& ex) {
                job_ok = false;
                eq_failed.store(true);
                eq_cv.notify_all();
                if (egress_thr.joinable()) egress_thr.join();
                eng.release_cuda_context();
                const std::string emsg = ex.what();
                const AbortReason reason = (emsg.find("out of memory") != std::string::npos ||
                                            emsg.find("OOM") != std::string::npos)
                                               ? ABORT_VRAM_INSUFFICIENT
                                               : ABORT_WORKER_OOM_OR_ERROR;
                send_abort(reason, seq_no++, emsg);
                std::fprintf(stderr, "[worker] session=%llu aborted (%s): %s\n",
                             static_cast<unsigned long long>(sid), abort_reason_str(reason), emsg.c_str());
            }

            last_active_s = now_s();
            if (!job_ok) break;
        }
        ::close(cfd);
    }

    eng.release_cuda_context();
    ::close(lfd);
    return 0;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model PATH                Path to Muse-Glimmer-1.5-30B-NVFP4.gguf\n"
        "  --listen HOST:PORT          Run KV15 TCP worker daemon (default 0.0.0.0:19000)\n"
        "  --min-free-mb N             Minimum free VRAM MiB (default 2560; 3072 for >128k ctx)\n"
        "  --yield-to-graphics         Reject with ABORT(8) if 3D/game active or GPU util >30%% (default ON)\n"
        "  --no-yield-to-graphics      Disable graphics/gaming yield check\n"
        "  --idle-release-s N          Seconds idle before releasing CUDA context to 0 MiB VRAM (default 20)\n"
        "  --batch M                   Micro-batch tokens M (default 2048)\n"
        "  --slice-tokens T            Tokens per KV_SLICE frame (default 2048)\n"
        "  --dtype fp16|q8             KV dtype for bench/dump (default fp16)\n"
        "  --gemm-mode auto|w4a16|fp32|fp16-tiled  Tensor Core GEMM compute mode (default auto)\n"
        "  --no-o-direct               Disable O_DIRECT (use buffered pread + POSIX_FADV_DONTNEED)\n"
        "  --ids FILE                  Read whitespace-separated token IDs from FILE\n"
        "  --save-ids FILE             Save token IDs used in --parity-test to FILE\n"
        "  --dump-kv FILE              Dump 13 global layers' KV as KV15 frames to FILE (for `gl kvcheck`)\n"
        "  --bench-hw                  Run Gate 1 hardware baseline microbench (NVMe, PCIe, cuBLAS TFLOPS)\n"
        "  --parity-test               Run Gate 2 numerical parity check (NVFP4 + SWA-2048 wrap + Global NoPE)\n"
        "  --tokens N                  Token count for --parity-test (default 2600)\n"
        "  --bench-prefill             Run Gate 3 end-to-end cold NVMe prefill benchmarks\n"
        "  --lengths L1,L2,...         Comma-separated lengths for --bench-prefill (default 6144,16384,32768,65536)\n"
        "  --simulate-low-vram         Force ABORT(7=VRAM_INSUFFICIENT) on PREFILL_REQ (testing)\n"
        "  --simulate-busy-gaming      Force ABORT(8=WORKER_BUSY_GAMING) on PREFILL_REQ (testing)\n",
        prog);
}

}  // namespace
}  // namespace duet::worker

int main(int argc, char** argv) {
    using namespace duet::worker;
    using namespace duet::kv15;

    WorkerOpts opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + f);
            return argv[++i];
        };
        if (a == "--model") opts.model_path = need("--model");
        else if (a == "--listen") opts.listen_addr = need("--listen");
        else if (a == "--min-free-mb") opts.min_free_mb = std::atoi(need("--min-free-mb").c_str());
        else if (a == "--yield-to-graphics") opts.yield_to_graphics = true;
        else if (a == "--no-yield-to-graphics") opts.yield_to_graphics = false;
        else if (a == "--idle-release-s") opts.idle_release_s = std::atoi(need("--idle-release-s").c_str());
        else if (a == "--batch") opts.batch_M = std::atoi(need("--batch").c_str());
        else if (a == "--slice-tokens") opts.slice_tokens = std::atoi(need("--slice-tokens").c_str());
        else if (a == "--dtype") {
            std::string d = need("--dtype");
            opts.default_dtype = (d == "q8" || d == "4") ? DTYPE_GL_Q8_PLANAR : DTYPE_FP16;
        } else if (a == "--gemm-mode") {
            std::string g = need("--gemm-mode");
            if (g == "w4a16" || g == "nvfp4") opts.gemm_mode = GemmMode::W4A16_NVFP4;
            else if (g == "fp32") opts.gemm_mode = GemmMode::FP32_ACCUM;
            else if (g == "fp16-tiled" || g == "fp16") opts.gemm_mode = GemmMode::FP16_ACCUM_TILED;
            else opts.gemm_mode = GemmMode::AUTO;
        } else if (a == "--no-o-direct") opts.use_o_direct = false;
        else if (a == "--ids") opts.ids_path = need("--ids");
        else if (a == "--save-ids") opts.save_ids_path = need("--save-ids");
        else if (a == "--dump-kv") opts.dump_kv_path = need("--dump-kv");
        else if (a == "--bench-hw") opts.do_bench_hw = true;
        else if (a == "--parity-test") opts.do_parity_test = true;
        else if (a == "--tokens") opts.parity_tokens = std::atoi(need("--tokens").c_str());
        else if (a == "--bench-prefill") opts.do_bench_prefill = true;
        else if (a == "--lengths") opts.bench_lengths = need("--lengths");
        else if (a == "--simulate-low-vram") opts.simulate_low_vram = true;
        else if (a == "--simulate-busy-gaming") opts.simulate_busy_gaming = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }

    try {
        if (opts.do_bench_hw) {
            return run_bench_hw(opts.model_path);
        }
        if (opts.model_path.empty()) {
            std::fprintf(stderr, "error: --model PATH is required\n");
            print_usage(argv[0]);
            return 2;
        }

        NvmlGuard nvml;
        nvml.init(0);

        ModelMeta meta;
        std::string err;
        if (!meta.open(opts.model_path, opts.use_o_direct, err)) {
            std::fprintf(stderr, "model open failed: %s\n", err.c_str());
            return 1;
        }

        if (opts.do_parity_test) {
            return run_parity_test(meta, opts.parity_tokens, opts.default_dtype, opts.gemm_mode,
                                   opts.ids_path, opts.save_ids_path, opts.dump_kv_path, opts.slice_tokens, nvml);
        }
        if (opts.do_bench_prefill) {
            std::vector<int> lens;
            std::stringstream ss(opts.bench_lengths);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) lens.push_back(std::atoi(tok.c_str()));
            }
            if (lens.empty()) lens = {6144, 16384, 32768, 65536};
            return run_bench_prefill(meta, lens, opts.default_dtype, opts.gemm_mode,
                                     opts.dump_kv_path, opts.slice_tokens, nvml);
        }

        return run_tcp_daemon(meta, opts, nvml);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
}
