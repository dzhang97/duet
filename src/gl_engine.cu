// gl_engine.cu - Muse Glimmer 1.5 + DFlash-2 tensor-parallel engine on 2x Tesla P100 (sm_60).
#include "gl_engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf.h"
#include "gl_kernels.cuh"
#include "gl_prefill.cuh"
#include "park_io.h"

namespace duet {
namespace {

using namespace glk;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("gl cuda: ") + cudaGetErrorString(e_) + " at " #x); } while (0)

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
void par_for(int n, int nth, F f) {
    if (nth <= 1 || n <= 1) { for (int i = 0; i < n; ++i) f(i); return; }
    nth = std::min(nth, n);
    std::atomic<int> next{0};
    auto w = [&]() { for (int i; (i = next.fetch_add(1)) < n;) f(i); };
    std::vector<std::thread> ts;
    for (int t = 1; t < nth; ++t) ts.emplace_back(w);
    w();
    for (auto& t : ts) t.join();
}

// Weight matrix on one GPU
struct WMat {
    uint8_t* ptr = nullptr;
    int fmt = GL_NV4R;
    int N = 0, K = 0;
    size_t rb = 0;
    float scale = 1.f;
};

struct LayerW {
    float* attn_norm = nullptr;
    float* attn_post_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* ffn_post_norm = nullptr;
    WMat wq, wk, wv, wgate, wo;
    WMat ffn_gate, ffn_up, ffn_down;
};

struct DfLayerW {
    float* attn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* attn_conv_base = nullptr;  // [2, K_conv, D] F32
    float* ffn_conv_base = nullptr;   // [2, K_conv, D] F32
    WMat attn_conv_proj, ffn_conv_proj;
    WMat wq, wk, wv, wo;
    WMat ffn_gate, ffn_up, ffn_down;
};

// Host-side FP16/BF16 + Q8_0/Q4_K/Q6_K helpers for DFlash-2 / Q4_K_M drafter loading
inline float gl_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = std::ldexp((float) m, -24);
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
inline uint16_t gl_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint16_t gl_f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
inline void gl_dequant_q8_0_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + (size_t) b * 34;
        uint16_t dh; std::memcpy(&dh, B, 2);
        const float d = gl_f16_to_f32(dh);
        const int8_t* qs = (const int8_t*) (B + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float) qs[i];
    }
}
inline void gl_dequant_q4_k_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + (size_t) b * 144;
        uint16_t dh, dmh;
        std::memcpy(&dh, B, 2); std::memcpy(&dmh, B + 2, 2);
        const float d = gl_f16_to_f32(dh), dmin = gl_f16_to_f32(dmh);
        const uint8_t* sc = B + 4;
        const uint8_t* qs = B + 16;
        auto get_sc = [&](int j, uint8_t& s, uint8_t& m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        };
        float* y = dst + (size_t) b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s0, m0, s1, m1;
            get_sc(is, s0, m0); get_sc(is + 1, s1, m1); is += 2;
            const float d0 = d * s0, mn0 = dmin * m0, d1 = d * s1, mn1 = dmin * m1;
            const uint8_t* q = qs + (j >> 1);
            for (int l = 0; l < 32; ++l) {
                y[j + l]      = d0 * (float) (q[l] & 0xF) - mn0;
                y[j + 32 + l] = d1 * (float) (q[l] >> 4)  - mn1;
            }
        }
    }
}
inline void gl_dequant_q6_k_row(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = src + (size_t) b * 210;
        const uint8_t* ql = B;
        const uint8_t* qh = B + 128;
        const int8_t*  sc = (const int8_t*) (B + 192);
        uint16_t dh; std::memcpy(&dh, B + 208, 2);
        const float d = gl_f16_to_f32(dh);
        float* y = dst + (size_t) b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* qlp = ql + (n >> 1);
            const uint8_t* qhp = qh + (n >> 2);
            const int8_t*  scp = sc + (n >> 4);
            for (int l = 0; l < 32; ++l) {
                const int is = l >> 4;
                const int8_t q1 = (int8_t) ((qlp[l]      & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((qlp[l]      >> 4)  | (((qhp[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((qlp[l + 32] >> 4)  | (((qhp[l] >> 6) & 3) << 4)) - 32;
                y[n + l]      = d * (float) scp[is + 0] * (float) q1;
                y[n + l + 32] = d * (float) scp[is + 2] * (float) q2;
                y[n + l + 64] = d * (float) scp[is + 4] * (float) q3;
                y[n + l + 96] = d * (float) scp[is + 6] * (float) q4;
            }
        }
    }
}

inline void gl_dequant_row_f32(uint32_t ggml_type, const uint8_t* src, int K, float* dst) {
    if (ggml_type == GT_Q8_0) gl_dequant_q8_0_row(src, K, dst);
    else if (ggml_type == GT_Q4_K) gl_dequant_q4_k_row(src, K, dst);
    else if (ggml_type == GT_Q6_K) gl_dequant_q6_k_row(src, K, dst);
    else if (ggml_type == GT_BF16) {
        const uint16_t* p = (const uint16_t*) src;
        for (int i = 0; i < K; ++i) { uint32_t u = (uint32_t) p[i] << 16; std::memcpy(&dst[i], &u, 4); }
    } else if (ggml_type == GT_F32) {
        std::memcpy(dst, src, (size_t) K * 4);
    } else {
        throw std::runtime_error(std::string("gl: cannot dequant row from ") + ggml_type_name(ggml_type));
    }
}
// Exact UE4M3 (0..126 -> [0, 448]) + E2M1 quantization into NV4P nibble-paired GL_NV4R layout!
inline uint8_t gl_f32_to_ue4m3(float v) {
    static const float* const tab = []() {
        static float t[127];
        for (uint32_t b = 0; b < 127; ++b) {
            if (b < 8u) t[b] = (float) b * (1.f / 512.f);
            else { uint32_t u = (b + 960u) << 20; std::memcpy(&t[b], &u, 4); }
        }
        return t;
    }();
    if (!(v > 0.f)) return 0;
    if (v >= tab[126]) return 126;
    int lo = 0, hi = 126;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tab[mid] < v) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && (v - tab[lo - 1]) < (tab[lo] - v)) return (uint8_t) (lo - 1);
    return (uint8_t) lo;
}
inline float gl_ue4m3_val(uint8_t b) {
    if (b >= 127) return 0.f;
    if (b < 8) return (float) b * (1.f / 512.f);
    uint32_t u = ((uint32_t) b + 960u) << 20;
    float f; std::memcpy(&f, &u, 4); return f;
}
inline uint8_t gl_f32_to_e2m1(float x) {
    const uint8_t sgn = (x < 0.f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t c;
    if      (a < 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a < 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a < 2.50f) c = 4;
    else if (a < 3.50f) c = 5;
    else if (a < 5.00f) c = 6;
    else                c = 7;
    return (uint8_t) (sgn | c);
}
inline void gl_quantize_row_nv4r(const float* src, int K, float w_scale, uint8_t* dst) {
    const int nb = K / 64;
    uint8_t* qdst = dst;
    uint8_t* sdst = dst + (size_t) K / 2;
    const float inv_6ws = 1.f / (6.f * w_scale);
    for (int b = 0; b < nb; ++b) {
        for (int s = 0; s < 4; ++s) {
            const float* x = src + (size_t) b * 64 + s * 16;
            float amax = 0.f;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint8_t sb = gl_f32_to_ue4m3(amax * inv_6ws);
            sdst[b * 4 + s] = sb;
            const float sc = gl_ue4m3_val(sb) * w_scale;
            const float inv = sc > 0.f ? (1.f / sc) : 0.f;
            uint8_t v[16];
            for (int i = 0; i < 16; ++i) v[i] = gl_f32_to_e2m1(x[i] * inv);
            uint32_t* qdst32 = (uint32_t*) (qdst + b * 32 + s * 8);
            qdst32[0] = (uint32_t) v[0]
                      | ((uint32_t) v[2] << 4)  | ((uint32_t) v[4] << 8)  | ((uint32_t) v[6] << 12)
                      | ((uint32_t) v[1] << 16) | ((uint32_t) v[3] << 20) | ((uint32_t) v[5] << 24) | ((uint32_t) v[7] << 28);
            qdst32[1] = (uint32_t) v[8]
                      | ((uint32_t) v[10] << 4) | ((uint32_t) v[12] << 8) | ((uint32_t) v[14] << 12)
                      | ((uint32_t) v[9] << 16) | ((uint32_t) v[11] << 20)| ((uint32_t) v[13] << 24)| ((uint32_t) v[15] << 28);
        }
    }
}

// Repack one row of raw ggml tensor into target GlFmt
void repack_row(uint32_t ggml_type, const uint8_t* src, int K, int dst_fmt, uint8_t* dst) {
    if (ggml_type == GT_NVFP4 && dst_fmt == GL_NV4R) {
        const int nb = K / 64;
        uint8_t* qdst = dst;
        uint8_t* sdst = dst + (size_t) K / 2;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* B = src + (size_t) b * 36;
            const uint8_t* d = B;
            const uint8_t* qs = B + 4;
            for (int s = 0; s < 4; ++s) {
                sdst[b * 4 + s] = d[s];
                uint8_t v[16];
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = qs[s * 8 + j];
                    v[j]     = byte & 0x0Fu;
                    v[j + 8] = byte >> 4;
                }
                // NV4P nibble-paired layout: pair (2i, 2i+1) in nibbles (i, i+4) of each uint32_t
                uint32_t* qdst32 = (uint32_t*) (qdst + b * 32 + s * 8);
                qdst32[0] = (uint32_t) v[0]
                          | ((uint32_t) v[2] << 4)  | ((uint32_t) v[4] << 8)  | ((uint32_t) v[6] << 12)
                          | ((uint32_t) v[1] << 16) | ((uint32_t) v[3] << 20) | ((uint32_t) v[5] << 24) | ((uint32_t) v[7] << 28);
                qdst32[1] = (uint32_t) v[8]
                          | ((uint32_t) v[10] << 4) | ((uint32_t) v[12] << 8) | ((uint32_t) v[14] << 12)
                          | ((uint32_t) v[9] << 16) | ((uint32_t) v[11] << 20)| ((uint32_t) v[13] << 24)| ((uint32_t) v[15] << 28);
            }
        }
    } else if (ggml_type == GT_Q4_K && dst_fmt == GL_Q4R) {
        const int nb = K / 256;
        uint8_t* qdst = dst;
        uint8_t* hdst = dst + (size_t) nb * 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* B = src + (size_t) b * 144;
            std::memcpy(hdst + (size_t) b * 16, B, 16);
            std::memcpy(qdst + (size_t) b * 128, B + 16, 128);
        }
    } else if (ggml_type == GT_Q8_0 && dst_fmt == GL_Q8R) {
        const int nb = K / 32;
        uint8_t* qdst = dst;
        uint8_t* sdst = dst + K;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* B = src + (size_t) b * 34;
            std::memcpy(sdst + (size_t) b * 2, B, 2);
            std::memcpy(qdst + (size_t) b * 32, B + 2, 32);
        }
    } else if (ggml_type == GT_Q6_K && dst_fmt == GL_Q8R) {
        std::vector<float> tmp(K);
        gl_dequant_q6_k_row(src, K, tmp.data());
        const int nb = K / 32;
        int8_t* qdst = (int8_t*) dst;
        uint16_t* sdst = (uint16_t*) (dst + K);
        for (int b = 0; b < nb; ++b) {
            float amax = 0.f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(tmp[b * 32 + i]));
            const float d = amax > 0.f ? amax / 127.f : 0.f;
            const float inv = d > 0.f ? 1.f / d : 0.f;
            sdst[b] = gl_f32_to_f16(d);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(tmp[b * 32 + i] * inv);
                qdst[b * 32 + i] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
    } else if ((ggml_type == GT_BF16 && dst_fmt == GL_BF16) || (ggml_type == GT_F32 && dst_fmt == GL_F32)) {
        std::memcpy(dst, src, gl_row_bytes(dst_fmt, K));
    } else {
        throw std::runtime_error(std::string("gl: unsupported repack from ") + ggml_type_name(ggml_type));
    }
}

int map_ggml_fmt(uint32_t t) {
    switch (t) {
        case GT_NVFP4: return GL_NV4R;
        case GT_Q4_K:  return GL_Q4R;
        case GT_Q6_K:  return GL_Q8R;
        case GT_Q8_0:  return GL_Q8R;
        case GT_BF16:  return GL_BF16;
        case GT_F32:   return GL_F32;
        default: throw std::runtime_error(std::string("gl: unsupported tensor type ") + ggml_type_name(t));
    }
}

// Dispatch helpers for templates over GlFmt
void launch_embed(const WMat& W, int vocab, const int32_t* toks, int M, const float* img_rows,
                  float* out, bool do_norm, float eps, cudaStream_t st) {
    switch (W.fmt) {
        case GL_NV4R: k_gl_embed<GL_NV4R><<<M, 256, 0, st>>>(W.ptr, W.rb, W.K, vocab, W.scale, toks, M, img_rows, out, do_norm, eps); break;
        case GL_Q4R:  k_gl_embed<GL_Q4R> <<<M, 256, 0, st>>>(W.ptr, W.rb, W.K, vocab, W.scale, toks, M, img_rows, out, do_norm, eps); break;
        case GL_Q8R:  k_gl_embed<GL_Q8R> <<<M, 256, 0, st>>>(W.ptr, W.rb, W.K, vocab, W.scale, toks, M, img_rows, out, do_norm, eps); break;
        case GL_BF16: k_gl_embed<GL_BF16><<<M, 256, 0, st>>>(W.ptr, W.rb, W.K, vocab, W.scale, toks, M, img_rows, out, do_norm, eps); break;
        case GL_F32:  k_gl_embed<GL_F32> <<<M, 256, 0, st>>>(W.ptr, W.rb, W.K, vocab, W.scale, toks, M, img_rows, out, do_norm, eps); break;
    }
}

void launch_gemv_nv4p(const WMat& W, const __half2* Xh2, const float* x_scale, float* y, cudaStream_t st) {
    if (W.K > 16384) {
        k_gl_gemv_nv4p_l1<<<(W.N + 15) / 16, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
        return;
    }
    if (W.N <= 1024) {
        const int n_tiles = (W.K + 1023) >> 10;
        const size_t smem = (size_t) n_tiles * 2048;
        k_gl_gemv_nv4p<1, 32, false><<<(W.N + 7) / 8, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
        return;
    }
    const int n_tiles = (W.K + 511) >> 9;
    const size_t smem = (size_t) n_tiles * 1024;
    if (W.K >= 8192) {
        const int nb = (W.N + 63) / 64;
        if (nb <= 112) k_gl_gemv_nv4p<4, 16, false><<<nb, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
        else           k_gl_gemv_nv4p<4, 16, true> <<<112, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
    } else if (W.K <= 4096) {
        const int nb = (W.N + 31) / 32;
        k_gl_gemv_nv4p<2, 16, false><<<nb, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
    } else {
        const int nb = std::min(168, (W.N + 31) / 32);
        k_gl_gemv_nv4p<2, 16, true><<<nb, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, y);
    }
}

void launch_gemv(const WMat& W, const float* x, float* y, cudaStream_t st) {
    const int nb = (W.N + 7) / 8;
    switch (W.fmt) {
        case GL_Q4R:  k_gl_gemv<GL_Q4R> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, y); break;
        case GL_Q8R:  k_gl_gemv<GL_Q8R> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, y); break;
        case GL_BF16: k_gl_gemv<GL_BF16><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, y); break;
        case GL_F32:  k_gl_gemv<GL_F32> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, y); break;
        default: throw std::runtime_error("gl: launch_gemv called on GL_NV4R (must use NV4P path)");
    }
}

void launch_qkvg_nv4p(const WMat& wq, const WMat& wk, const WMat& wv, const WMat& wg,
                      const __half2* Xh2, const float* x_scale,
                      float* yq, float* yk, float* yv, float* yg, cudaStream_t st) {
    QkvgArgs a{};
    a.W[0] = wq.ptr; a.rb[0] = wq.rb; a.N[0] = wq.N; a.scale[0] = wq.scale; a.Y[0] = yq;
    a.W[1] = wk.ptr; a.rb[1] = wk.rb; a.N[1] = wk.N; a.scale[1] = wk.scale; a.Y[1] = yk;
    a.W[2] = wv.ptr; a.rb[2] = wv.rb; a.N[2] = wv.N; a.scale[2] = wv.scale; a.Y[2] = yv;
    a.W[3] = wg.ptr; a.rb[3] = wg.rb; a.N[3] = wg.N; a.scale[3] = wg.scale; a.Y[3] = yg;
    a.K = wq.K;
    const int tot = wq.N + wk.N + wv.N + wg.N;
    const int n_tiles = (wq.K + 511) >> 9;
    const size_t smem = (size_t) n_tiles * 1024;
    const int nb = std::min(168, (tot + 31) / 32);
    k_gl_qkvg_nv4p<<<nb, 256, smem, st>>>(a, Xh2, x_scale);
}

void launch_qkvg(const WMat& wq, const WMat& wk, const WMat& wv, const WMat& wg,
                 const float* x, __half2* Xh2, float* x_scale,
                 float* yq, float* yk, float* yv, float* yg, cudaStream_t st, bool x_packed = false) {
    if (wq.fmt == GL_NV4R && wk.fmt == GL_NV4R && wv.fmt == GL_NV4R && wg.fmt == GL_NV4R && wq.K <= 16384) {
        if (!x_packed) k_gl_pack_x_h2_m1<<<1, 512, 0, st>>>(x, wq.K, 8192.f, Xh2, x_scale);
        launch_qkvg_nv4p(wq, wk, wv, wg, Xh2, x_scale, yq, yk, yv, yg, st);
        return;
    }
    if (wq.fmt != GL_NV4R && wq.fmt == wk.fmt && wq.fmt == wv.fmt && wq.fmt == wg.fmt) {
        QkvgArgs a{};
        a.W[0] = wq.ptr; a.rb[0] = wq.rb; a.N[0] = wq.N; a.scale[0] = wq.scale; a.Y[0] = yq;
        a.W[1] = wk.ptr; a.rb[1] = wk.rb; a.N[1] = wk.N; a.scale[1] = wk.scale; a.Y[1] = yk;
        a.W[2] = wv.ptr; a.rb[2] = wv.rb; a.N[2] = wv.N; a.scale[2] = wv.scale; a.Y[2] = yv;
        a.W[3] = wg.ptr; a.rb[3] = wg.rb; a.N[3] = wg.N; a.scale[3] = wg.scale; a.Y[3] = yg;
        a.K = wq.K;
        const int tot = wq.N + wk.N + wv.N + wg.N;
        const int nb = (tot + 7) / 8;
        switch (wq.fmt) {
            case GL_Q4R:  k_gl_qkvg<GL_Q4R> <<<nb, 256, 0, st>>>(a, x); return;
            case GL_Q8R:  k_gl_qkvg<GL_Q8R> <<<nb, 256, 0, st>>>(a, x); return;
            case GL_BF16: k_gl_qkvg<GL_BF16><<<nb, 256, 0, st>>>(a, x); return;
            case GL_F32:  k_gl_qkvg<GL_F32> <<<nb, 256, 0, st>>>(a, x); return;
        }
    }
    if (!x_packed && (wq.fmt == GL_NV4R || wk.fmt == GL_NV4R || wv.fmt == GL_NV4R || wg.fmt == GL_NV4R)) {
        k_gl_pack_x_h2_m1<<<1, 512, 0, st>>>(x, wq.K, 8192.f, Xh2, x_scale);
    }
    auto one = [&](const WMat& W, float* y) {
        if (W.fmt == GL_NV4R) launch_gemv_nv4p(W, Xh2, x_scale, y, st);
        else launch_gemv(W, x, y, st);
    };
    one(wq, yq); one(wk, yk); one(wv, yv); one(wg, yg);
}

void launch_gate_up_silu(const WMat& wg, const WMat& wu, const float* x, __half2* Xh2, float* x_scale,
                         float* y, cudaStream_t st, bool x_packed = false) {
    if (wg.fmt == GL_NV4R && wu.fmt == GL_NV4R && wg.K <= 16384) {
        if (!x_packed) k_gl_pack_x_h2_m1<<<1, 512, 0, st>>>(x, wg.K, 8192.f, Xh2, x_scale);
        const int n_tiles = (wg.K + 511) >> 9;
        const size_t smem = (size_t) n_tiles * 1024;
        const int nb = std::min(168, (wg.N + 15) / 16);
        k_gl_gate_up_silu_nv4p<<<nb, 256, smem, st>>>(wg.ptr, wg.scale, wu.ptr, wu.scale, wg.rb, wg.N, wg.K, Xh2, x_scale, y);
        return;
    }
    const int nb = (wg.N + 7) / 8;
    switch (wg.fmt) {
        case GL_Q4R:  k_gl_gate_up_silu<GL_Q4R> <<<nb, 256, 0, st>>>(wg.ptr, wg.scale, wu.ptr, wu.scale, wg.rb, wg.N, wg.K, x, y); break;
        case GL_Q8R:  k_gl_gate_up_silu<GL_Q8R> <<<nb, 256, 0, st>>>(wg.ptr, wg.scale, wu.ptr, wu.scale, wg.rb, wg.N, wg.K, x, y); break;
        case GL_BF16: k_gl_gate_up_silu<GL_BF16><<<nb, 256, 0, st>>>(wg.ptr, wg.scale, wu.ptr, wu.scale, wg.rb, wg.N, wg.K, x, y); break;
        case GL_F32:  k_gl_gate_up_silu<GL_F32> <<<nb, 256, 0, st>>>(wg.ptr, wg.scale, wu.ptr, wu.scale, wg.rb, wg.N, wg.K, x, y); break;
        default: throw std::runtime_error("gl: unsupported gate_up format");
    }
}

int lmhead_blocks(const WMat& W) { return (W.fmt == GL_NV4R) ? ((W.N + 15) / 16) : ((W.N + 7) / 8); }

void launch_lmhead(const WMat& W, const float* x, __half2* Xh2, float* x_scale, float* logits,
                   float lscale, float softcap, int row_off, float* bv, int32_t* bi, cudaStream_t st, bool x_packed = false) {
    const int nb = lmhead_blocks(W);
    if (W.fmt == GL_NV4R) {
        if (!x_packed) k_gl_pack_x_h2_m1<<<1, 512, 0, st>>>(x, W.K, 8192.f, Xh2, x_scale);
        const int n_tiles = (W.K + 1023) >> 10;
        const size_t smem = (size_t) n_tiles * 2048;
        k_gl_lmhead_nv4p<<<nb, 256, smem, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, logits, lscale, softcap, row_off, bv, bi);
        return;
    }
    switch (W.fmt) {
        case GL_Q4R:  k_gl_lmhead<GL_Q4R> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, logits, lscale, softcap, row_off, bv, bi); break;
        case GL_Q8R:  k_gl_lmhead<GL_Q8R> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, logits, lscale, softcap, row_off, bv, bi); break;
        case GL_BF16: k_gl_lmhead<GL_BF16><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, logits, lscale, softcap, row_off, bv, bi); break;
        case GL_F32:  k_gl_lmhead<GL_F32> <<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, x, logits, lscale, softcap, row_off, bv, bi); break;
    }
}

void launch_hgemm(const WMat& W, const __half2* Xh2, const float* x_scale, float* Y, int M, cudaStream_t st) {
    if (M <= 16 && W.fmt == GL_NV4R) {
        const int nb = (W.N + 31) / 32;
        if      (M <=  2) k_gl_gvm_nv4_prmt< 2><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else if (M <=  4) k_gl_gvm_nv4_prmt< 4><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else if (M <=  6) k_gl_gvm_nv4_prmt< 6><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else if (M <=  8) k_gl_gvm_nv4_prmt< 8><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else if (M <= 10) k_gl_gvm_nv4_prmt<10><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else if (M <= 12) k_gl_gvm_nv4_prmt<12><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        else              k_gl_gvm_nv4_prmt<16><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M);
        return;
    }
    if (M <= 4) {
        const int nb = (W.N + 7) / 8;
        switch (W.fmt) {
            case GL_NV4R: k_gl_gvm<GL_NV4R, 4, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q4R:  k_gl_gvm<GL_Q4R,  4, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q8R:  k_gl_gvm<GL_Q8R,  4, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_BF16: k_gl_gvm<GL_BF16, 4, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_F32:  k_gl_gvm<GL_F32,  4, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
        }
    } else if (M <= 8) {
        const int nb = (W.N + 7) / 8;
        switch (W.fmt) {
            case GL_NV4R: k_gl_gvm<GL_NV4R, 8, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q4R:  k_gl_gvm<GL_Q4R,  8, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q8R:  k_gl_gvm<GL_Q8R,  8, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_BF16: k_gl_gvm<GL_BF16, 8, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_F32:  k_gl_gvm<GL_F32,  8, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
        }
    } else if (M <= 16) {
        const int nb = (W.N + 7) / 8;
        switch (W.fmt) {
            case GL_NV4R: k_gl_gvm<GL_NV4R, 16, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q4R:  k_gl_gvm<GL_Q4R,  16, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q8R:  k_gl_gvm<GL_Q8R,  16, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_BF16: k_gl_gvm<GL_BF16, 16, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_F32:  k_gl_gvm<GL_F32,  16, 1><<<nb, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
        }
    } else {
        dim3 g((W.N + 127) / 128, (M + 63) / 64);
        switch (W.fmt) {
            case GL_NV4R: k_gl_hgemm<GL_NV4R, 64><<<g, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q4R:  k_gl_hgemm<GL_Q4R,  64><<<g, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_Q8R:  k_gl_hgemm<GL_Q8R,  64><<<g, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_BF16: k_gl_hgemm<GL_BF16, 64><<<g, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
            case GL_F32:  k_gl_hgemm<GL_F32,  64><<<g, 256, 0, st>>>(W.ptr, W.rb, W.N, W.K, W.scale, Xh2, x_scale, Y, M); break;
        }
    }
}

void launch_gvm_qkvg(const WMat& wq, const WMat& wk, const WMat& wv, const WMat* wg,
                     const __half2* Xh2, const float* x_scale,
                     float* yq, float* yk, float* yv, float* yg, int M, cudaStream_t st) {
    const bool all_nv4 = (M <= 16) && (wq.fmt == GL_NV4R) && (wk.fmt == GL_NV4R) && (wv.fmt == GL_NV4R) && (!wg || wg->fmt == GL_NV4R);
    if (all_nv4) {
        QkvgArgs a{};
        a.W[0] = wq.ptr; a.rb[0] = wq.rb; a.N[0] = wq.N; a.scale[0] = wq.scale; a.Y[0] = yq;
        a.W[1] = wk.ptr; a.rb[1] = wk.rb; a.N[1] = wk.N; a.scale[1] = wk.scale; a.Y[1] = yk;
        a.W[2] = wv.ptr; a.rb[2] = wv.rb; a.N[2] = wv.N; a.scale[2] = wv.scale; a.Y[2] = yv;
        if (wg) { a.W[3] = wg->ptr; a.rb[3] = wg->rb; a.N[3] = wg->N; a.scale[3] = wg->scale; a.Y[3] = yg; }
        else    { a.W[3] = wq.ptr;  a.rb[3] = wq.rb;  a.N[3] = 0;     a.scale[3] = 0.f;       a.Y[3] = nullptr; }
        a.K = wq.K;
        const int tot = a.N[0] + a.N[1] + a.N[2] + a.N[3];
        const int nb = (tot + 31) / 32;
        if      (M <=  2) k_gl_gvm_qkvg_nv4_prmt< 2><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else if (M <=  4) k_gl_gvm_qkvg_nv4_prmt< 4><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else if (M <=  6) k_gl_gvm_qkvg_nv4_prmt< 6><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else if (M <=  8) k_gl_gvm_qkvg_nv4_prmt< 8><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else if (M <= 10) k_gl_gvm_qkvg_nv4_prmt<10><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else if (M <= 12) k_gl_gvm_qkvg_nv4_prmt<12><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        else              k_gl_gvm_qkvg_nv4_prmt<16><<<nb, 256, 0, st>>>(a, Xh2, x_scale, M);
        return;
    }
    launch_hgemm(wq, Xh2, x_scale, yq, M, st);
    launch_hgemm(wk, Xh2, x_scale, yk, M, st);
    launch_hgemm(wv, Xh2, x_scale, yv, M, st);
    if (wg) launch_hgemm(*wg, Xh2, x_scale, yg, M, st);
}

void launch_mat(const WMat& W, const float* X, __half2* Xh2, float* x_scale, float* Y, int M, cudaStream_t st, bool x_packed = false) {
    if (M == 1) {
        if (W.fmt == GL_NV4R) {
            if (!x_packed) k_gl_pack_x_h2_m1<<<1, 512, 0, st>>>(X, W.K, 8192.f, Xh2, x_scale);
            launch_gemv_nv4p(W, Xh2, x_scale, Y, st);
        } else {
            launch_gemv(W, X, Y, st);
        }
        return;
    }
    const float mul = (M <= 16 && W.fmt == GL_NV4R) ? 8192.f : 1.f;
    if (!x_packed) k_gl_pack_x_h2<<<M, 256, 0, st>>>(X, M, W.K, Xh2, x_scale, mul);
    launch_hgemm(W, Xh2, x_scale, Y, M, st);
}

void launch_gvm_gu_silu(const WMat& Wg, const WMat& Wu, const __half2* Xh2, const float* x_scale, float* Y, float* tmp_u, int M, cudaStream_t st) {
    if (M <= 16 && Wg.fmt == GL_NV4R && Wu.fmt == GL_NV4R) {
        const int nb = (Wg.N + 15) / 16;
        if      (M <=  2) k_gl_gvm_gu_nv4< 2><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else if (M <=  4) k_gl_gvm_gu_nv4< 4><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else if (M <=  6) k_gl_gvm_gu_nv4< 6><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else if (M <=  8) k_gl_gvm_gu_nv4< 8><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else if (M <= 10) k_gl_gvm_gu_nv4<10><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else if (M <= 12) k_gl_gvm_gu_nv4<12><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        else              k_gl_gvm_gu_nv4<16><<<nb, 256, 0, st>>>(Wg.ptr, Wg.scale, Wu.ptr, Wu.scale, Wg.rb, Wg.N, Wg.K, Xh2, x_scale, Y, M);
        return;
    }
    launch_hgemm(Wg, Xh2, x_scale, Y, M, st);
    launch_hgemm(Wu, Xh2, x_scale, tmp_u, M, st);
    const size_t nf = (size_t) M * Wg.N;
    k_gl_silu_mul<<<(int) ((nf + 255) / 256), 256, 0, st>>>(Y, tmp_u, Y, nf);
}

// Per-GPU state
struct Gpu {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaStream_t cpy_st = nullptr;
    cudaEvent_t ar_ev = nullptr;
    cudaEvent_t ar_ev2 = nullptr;
    cudaEvent_t cpy_ev[2] = {};

    // Weights
    WMat tok_embd, lm_head;
    float* out_norm = nullptr;
    std::vector<LayerW> layers;
    std::vector<void*> allocs;

    // DFlash-2 weights
    WMat df_fc;
    float* df_enc_norm = nullptr;
    float* df_out_norm = nullptr;
    std::vector<DfLayerW> df_layers;
    // GPU 0 only: selector weights
    WMat df_sel_hidden;          // [D, rank] BF16
    uint16_t* df_sel_prev = nullptr; // [vocab, rank] BF16
    uint16_t* df_sel_next = nullptr; // [vocab, rank] BF16

    // KV caches
    // 39 SWA layers: [n_swa, swa_cap, 128] FP16
    __half* swa_k = nullptr;
    __half* swa_v = nullptr;
    // 13 Global layers: [n_global, max_ctx, 128] int8 + [n_global, max_ctx, 4] fp16 scales
    int8_t* glob_kq = nullptr;
    __half* glob_ks = nullptr;
    int8_t* glob_vq = nullptr;
    __half* glob_vs = nullptr;
    // DFlash-2 5 SWA layers: [df_layers, swa_cap, df_nkv_local * 128] FP16
    __half* df_swa_k = nullptr;
    __half* df_swa_v = nullptr;

    // GPU checkpoints (SWA state only: [max_ckpts] x state_per_gpu_bytes)
    std::vector<uint8_t*> ckpt_bufs;

    // Activations / scratch (sized for max_batch)
    int32_t* d_toks = nullptr;
    int* d_pos = nullptr;
    int* d_tree_depth = nullptr;
    uint16_t* d_tree_mask = nullptr;
    int* d_accept_slots = nullptr;
    float* resid = nullptr;      // [max_batch, D]
    float* norm_x = nullptr;     // [max_batch, D]
    float* q_buf = nullptr;      // [max_batch, lqd]
    float* k_buf = nullptr;      // [max_batch, lkd_max] (max of target 128 and dflash 512)
    float* v_buf = nullptr;      // [max_batch, lkd_max]
    float* gate_buf = nullptr;   // [max_batch, lqd]
    float* att_out = nullptr;    // [max_batch, lqd]
    float* sub_out = nullptr;    // [max_batch, D]
    float* ffn_g = nullptr;      // [max_batch, lf]
    float* ffn_u = nullptr;      // [max_batch, lf]
    __half2* x_h2 = nullptr;     // [max_batch, max(D, lf, df_enc_k) / 2]
    float* x_scale = nullptr;    // [max_batch]
    float* logits_buf = nullptr; // [16, vocab_local] (for decode / verify / dflash)
    float* blk_val = nullptr;
    int32_t* blk_idx = nullptr;
    float* top_val = nullptr;    // [16]
    int32_t* top_idx = nullptr;  // [16]
    float* topk_v = nullptr;     // [16 * 256]
    int32_t* topk_i = nullptr;   // [16 * 256]
    float* topk_max = nullptr;   // [16]
    float* topk_sum = nullptr;   // [16]

    // Split-K attention partials (for M <= 16, nsplit <= 168)
    float* part_o = nullptr;     // [16 * 16 * 168 * 128]
    float* part_m = nullptr;     // [16 * 16 * 168]
    float* part_l = nullptr;     // [16 * 16 * 168]

    // P2P all-reduce buffers
    float* ar_peer_f32[2] = {};  // [16, D] ping-pong for decode / verify
    __half* ar_send_f16 = nullptr; // [max_batch, D] for prefill
    __half* ar_recv_f16 = nullptr; // [max_batch, D]
    unsigned* ar_flag[2] = {};
    unsigned* ar_seq = nullptr;

    // DFlash-2 scratch
    float* df_tap = nullptr;     // [max_batch, n_taps * D] (captured target hidden states)
    float* df_enc_out = nullptr; // [max_batch, D]
    float* df_conv_dyn = nullptr;// [16, 2 * 2 * (D/16)]
    float* df_conv_tmp = nullptr;// [16, D]
    float* df_resid = nullptr;   // [16, D]
    float* df_norm = nullptr;    // [16, D]
    float* df_sub = nullptr;     // [16, D]
    float* df_t1_v = nullptr;    // [15 * 64 * 16]
    int32_t* df_t1_i = nullptr;
    float* df_t2_v = nullptr;    // [15 * 32] (on GPU 0: 16 local + 16 peer)
    int32_t* df_t2_i = nullptr;
    float* df_top_v = nullptr;   // [15 * 16]
    int32_t* df_top_i = nullptr;
    float* df_sel_gate = nullptr;// [15 * rank]
    float* df_sel_scores = nullptr; // [15 * 16 * 16]

    void* galloc(size_t bytes) {
        void* p = nullptr;
        CK(cudaSetDevice(dev));
        CK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
        allocs.push_back(p);
        return p;
    }
    void free_all() {
        cudaSetDevice(dev);
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        if (ar_ev) { cudaEventDestroy(ar_ev); ar_ev = nullptr; }
        if (ar_ev2) { cudaEventDestroy(ar_ev2); ar_ev2 = nullptr; }
        for (int i = 0; i < 2; ++i) if (cpy_ev[i]) { cudaEventDestroy(cpy_ev[i]); cpy_ev[i] = nullptr; }
        if (cpy_st) { cudaStreamDestroy(cpy_st); cpy_st = nullptr; }
        if (st) { cudaStreamDestroy(st); st = nullptr; }
    }
};

struct ParkRec {
    int id = 0;
    int pos = 0;
    size_t bytes = 0;
    uint8_t* ptr = nullptr;
    uint64_t used = 0;
};

}  // namespace

struct GlEngine::Impl {
    GlConfig cfg;
    GlOpts opts;
    Gpu g[2];
    int lqd = 0, lkd = 0, lf = 0, lvocab = 0;
    int df_lqd = 0, df_lkd = 0, df_lf = 0, df_n_taps = 0;
    int swa_cap = 4096;
    std::vector<int> swa_idx;    // [n_layer]: index in swa_k/v (0..38) or -1
    std::vector<int> glob_idx;   // [n_layer]: index in glob_k/v (0..12) or -1
    std::vector<int> df_tap_idx; // [n_layer]: index in df_target_layers (0..4) or -1

    // Host pinned staging
    float* h_top_val = nullptr;
    int32_t* h_top_idx = nullptr;
    float* h_topk_v = nullptr;   // [2 * 16 * 256]
    int32_t* h_topk_i = nullptr; // [2 * 16 * 256]
    float* h_topk_max = nullptr; // [2 * 16]
    float* h_topk_sum = nullptr; // [2 * 16]
    int32_t* h_cand = nullptr;   // [15 * 16]
    float* h_scores = nullptr;   // [15 * 16 * 16]
    int32_t last_am = 0;
    const float* img_rows = nullptr;

    // Checkpoints & parking
    std::vector<int> ckpt_pos;
    size_t per_gpu_state_bytes = 0;
    size_t park_budget = 0;
    size_t park_used = 0;
    bool park_evict = true;
    int next_park_id = 1;
    uint64_t park_tick = 0;
    std::vector<ParkRec> parked;
    ParkIO pio;

    // Speculative / verify state
    int verify_pos = 0, verify_m = 0;
    int lat_pos = -1;
    int32_t lat_anchor = -1;
    int32_t lat_cand[15][16] = {};
    float lat_scores[15][16][16] = {};

    // CUDA graphs for M=1 decode, M=2..16 verify (lazy per (M, bucket)), and DFlash-2 draft lattice
    static constexpr int VERIFY_MAX = 64;
    static constexpr int NBUCKETS = 4;
    static constexpr int BUCKET_SPLITS[NBUCKETS] = {32, 56, 112, 168};
    cudaGraphExec_t dec_graph[NBUCKETS][2] = {};
    cudaGraphExec_t ver_graph[17][NBUCKETS][2] = {};
    bool ver_graph_ok[17][NBUCKETS] = {};
    cudaGraphExec_t ver_tree_graph[17][NBUCKETS][2] = {};
    bool ver_tree_graph_ok[17][NBUCKETS] = {};
    cudaGraphExec_t df_graph[2] = {};
    bool df_graph_ready = false;
    bool graphs_ready = false;

    ~Impl() {
        destroy_graphs();
        for (auto& r : parked) if (r.ptr) cudaFreeHost(r.ptr);
        if (h_top_val) cudaFreeHost(h_top_val);
        if (h_top_idx) cudaFreeHost(h_top_idx);
        if (h_topk_v) cudaFreeHost(h_topk_v);
        if (h_topk_i) cudaFreeHost(h_topk_i);
        if (h_topk_max) cudaFreeHost(h_topk_max);
        if (h_topk_sum) cudaFreeHost(h_topk_sum);
        if (h_cand) cudaFreeHost(h_cand);
        if (h_scores) cudaFreeHost(h_scores);
        g[0].free_all();
        g[1].free_all();
    }

    void destroy_graphs() {
        for (int b = 0; b < NBUCKETS; ++b)
            for (int d = 0; d < 2; ++d)
                if (dec_graph[b][d]) { cudaGraphExecDestroy(dec_graph[b][d]); dec_graph[b][d] = nullptr; }
        for (int m = 0; m <= 16; ++m)
            for (int b = 0; b < NBUCKETS; ++b) {
                for (int d = 0; d < 2; ++d) {
                    if (ver_graph[m][b][d]) { cudaGraphExecDestroy(ver_graph[m][b][d]); ver_graph[m][b][d] = nullptr; }
                    if (ver_tree_graph[m][b][d]) { cudaGraphExecDestroy(ver_tree_graph[m][b][d]); ver_tree_graph[m][b][d] = nullptr; }
                }
                ver_graph_ok[m][b] = false;
                ver_tree_graph_ok[m][b] = false;
            }
        for (int d = 0; d < 2; ++d)
            if (df_graph[d]) { cudaGraphExecDestroy(df_graph[d]); df_graph[d] = nullptr; }
        df_graph_ready = false;
        graphs_ready = false;
    }

    int split_bucket(int pos) const {
        if (pos < 1024) return 0;
        if (pos < 16384) return 1;
        if (pos < 65536) return 2;
        return 3;
    }

    // ---- Tensor loading helpers
    float read_tensor_scale(const Gguf& gg, const std::string& weight_name) {
        std::string sname = weight_name;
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

    float* upload_f32(const Gguf& gg, const std::string& name, int dev, size_t expect = 0) {
        const GgufTensor* t = gg.tensor(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        size_t n = 1;
        for (int64_t d : t->ne) n *= (size_t) d;
        if (expect && n != expect) throw std::runtime_error("unexpected size for " + name);
        std::vector<uint8_t> raw(t->nbytes);
        std::string err;
        if (!gg.read(*t, 0, t->nbytes, raw.data(), err)) throw std::runtime_error(err);
        std::vector<float> f(n);
        if (t->type == GT_F32) std::memcpy(f.data(), raw.data(), n * 4);
        else if (t->type == GT_BF16) {
            const uint16_t* p = (const uint16_t*) raw.data();
            for (size_t i = 0; i < n; ++i) { uint32_t u = (uint32_t) p[i] << 16; std::memcpy(&f[i], &u, 4); }
        } else if (t->type == GT_F16) {
            const __half* p = (const __half*) raw.data();
            for (size_t i = 0; i < n; ++i) f[i] = __half2float(p[i]);
        } else throw std::runtime_error("unexpected type for f32 tensor " + name);
        float* dp = (float*) g[dev].galloc(n * 4);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(dp, f.data(), n * 4, cudaMemcpyHostToDevice));
        return dp;
    }

    // Upload matrix (split_mode: 0 = replicate on both GPUs, 1 = split rows across GPUs, 2 = split cols across GPUs, 3 = GPU 0 only)
    // to_nv4: if true and tensor is not already GT_NVFP4, quantizes on-the-fly to GL_NV4R so DFlash-2 Q8_0/Q4_K_M/BF16
    // drafters (e.g. DBlaze-P8) run on our fused NV4P HFMA2 kernels at full speed and NVFP4 VRAM footprint!
    void upload_mat(const Gguf& gg, const std::string& name, int split_mode, WMat& out0, WMat& out1, bool to_nv4 = false) {
        const GgufTensor* t = gg.tensor(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        const int K = (int) t->ne[0], N = (int) t->ne[1];
        const bool quant_nv4 = to_nv4 && t->type != GT_NVFP4 && (K % 64 == 0) && (split_mode != 2 || ((K / 2) % 64 == 0));
        const int dst_fmt = quant_nv4 ? GL_NV4R : map_ggml_fmt(t->type);
        const float wsc_orig = (t->type == GT_NVFP4) ? read_tensor_scale(gg, name) : 1.f;
        const size_t src_rb = t->row_bytes();
        const int be = ggml_block_elems(t->type);
        const size_t bb = ggml_block_bytes(t->type);
        std::string err;

        auto repack_slice_nv4 = [&](const uint8_t* raw_ptr, int nrows, int cols, size_t col_off, std::vector<uint8_t>& rep, float& out_scale) {
            const size_t dst_rb = gl_row_bytes(GL_NV4R, cols);
            rep.resize((size_t) nrows * dst_rb);
            std::vector<float> rmax(nrows, 0.f);
            par_for(nrows, 8, [&](int r) {
                std::vector<float> fl(cols);
                gl_dequant_row_f32(t->type, raw_ptr + (size_t) r * src_rb + col_off, cols, fl.data());
                float m = 0.f;
                for (int c = 0; c < cols; ++c) m = std::max(m, std::fabs(fl[c]));
                rmax[r] = m;
            });
            float amax = 0.f;
            for (float m : rmax) amax = std::max(amax, m);
            out_scale = std::max(1e-6f, amax / (6.0f * 448.0f));
            par_for(nrows, 8, [&](int r) {
                std::vector<float> fl(cols);
                gl_dequant_row_f32(t->type, raw_ptr + (size_t) r * src_rb + col_off, cols, fl.data());
                gl_quantize_row_nv4r(fl.data(), cols, out_scale, rep.data() + (size_t) r * dst_rb);
            });
        };

        if (split_mode == 0 || split_mode == 3) {
            const size_t dst_rb = gl_row_bytes(dst_fmt, K);
            std::vector<uint8_t> raw(t->nbytes);
            if (!gg.read(*t, 0, t->nbytes, raw.data(), err)) throw std::runtime_error(err);
            std::vector<uint8_t> rep;
            float wsc = wsc_orig;
            if (quant_nv4) {
                repack_slice_nv4(raw.data(), N, K, 0, rep, wsc);
            } else {
                rep.resize((size_t) N * dst_rb);
                par_for(N, 8, [&](int r) {
                    repack_row(t->type, raw.data() + (size_t) r * src_rb, K, dst_fmt, rep.data() + (size_t) r * dst_rb);
                });
            }
            for (int d = 0; d < (split_mode == 3 ? 1 : 2); ++d) {
                WMat& m = (d == 0) ? out0 : out1;
                m.fmt = dst_fmt; m.N = N; m.K = K; m.rb = dst_rb; m.scale = wsc;
                m.ptr = (uint8_t*) g[d].galloc(rep.size());
                CK(cudaSetDevice(d));
                CK(cudaMemcpy(m.ptr, rep.data(), rep.size(), cudaMemcpyHostToDevice));
            }
        } else if (split_mode == 1) {
            // Split rows [0..N/2) -> GPU 0, [N/2..N) -> GPU 1
            const int N2 = N / 2;
            const size_t dst_rb = gl_row_bytes(dst_fmt, K);
            const size_t half_src = (size_t) N2 * src_rb;
            std::vector<uint8_t> raw(half_src);
            std::vector<uint8_t> rep;
            for (int d = 0; d < 2; ++d) {
                if (!gg.read(*t, (size_t) d * half_src, half_src, raw.data(), err)) throw std::runtime_error(err);
                float wsc = wsc_orig;
                if (quant_nv4) {
                    repack_slice_nv4(raw.data(), N2, K, 0, rep, wsc);
                } else {
                    rep.resize((size_t) N2 * dst_rb);
                    par_for(N2, 8, [&](int r) {
                        repack_row(t->type, raw.data() + (size_t) r * src_rb, K, dst_fmt, rep.data() + (size_t) r * dst_rb);
                    });
                }
                WMat& m = (d == 0) ? out0 : out1;
                m.fmt = dst_fmt; m.N = N2; m.K = K; m.rb = dst_rb; m.scale = wsc;
                m.ptr = (uint8_t*) g[d].galloc(rep.size());
                CK(cudaSetDevice(d));
                CK(cudaMemcpy(m.ptr, rep.data(), rep.size(), cudaMemcpyHostToDevice));
            }
        } else {
            // Split cols: [0..K/2) -> GPU 0, [K/2..K) -> GPU 1
            const int K2 = K / 2;
            if (K2 % be != 0) throw std::runtime_error("gl: col split not aligned to block for " + name);
            const size_t dst_rb = gl_row_bytes(dst_fmt, K2);
            const size_t col_off_b = (size_t) (K2 / be) * bb;
            std::vector<uint8_t> raw(t->nbytes);
            if (!gg.read(*t, 0, t->nbytes, raw.data(), err)) throw std::runtime_error(err);
            std::vector<uint8_t> rep;
            for (int d = 0; d < 2; ++d) {
                float wsc = wsc_orig;
                if (quant_nv4) {
                    repack_slice_nv4(raw.data(), N, K2, (size_t) d * col_off_b, rep, wsc);
                } else {
                    rep.resize((size_t) N * dst_rb);
                    par_for(N, 8, [&](int r) {
                        repack_row(t->type, raw.data() + (size_t) r * src_rb + (size_t) d * col_off_b, K2, dst_fmt,
                                   rep.data() + (size_t) r * dst_rb);
                    });
                }
                WMat& m = (d == 0) ? out0 : out1;
                m.fmt = dst_fmt; m.N = N; m.K = K2; m.rb = dst_rb; m.scale = wsc;
                m.ptr = (uint8_t*) g[d].galloc(rep.size());
                CK(cudaSetDevice(d));
                CK(cudaMemcpy(m.ptr, rep.data(), rep.size(), cudaMemcpyHostToDevice));
            }
        }
    }

    // ---- Load main model + optional DFlash-2 drafter
    bool load(const std::string& path, const GlOpts& o, std::string& err) {
        opts = o;
        const double t0 = now_ms();
        Gguf gg;
        if (!gg.open(path, err)) return false;
        cfg.arch = gg.get_str("general.architecture");
        cfg.name = gg.get_str("general.name", "Muse-Glimmer-1.5");
        if (cfg.arch != "muse-glimmer") { err = "expected arch muse-glimmer, got " + cfg.arch; return false; }

        cfg.n_layer = (int) gg.get_int("muse-glimmer.block_count", 52);
        cfg.D = (int) gg.get_int("muse-glimmer.embedding_length", 6656);
        cfg.F = (int) gg.get_int("muse-glimmer.feed_forward_length", 19968);
        cfg.nqh = (int) gg.get_int("muse-glimmer.attention.head_count", 32);
        cfg.nkv = (int) gg.get_int("muse-glimmer.attention.head_count_kv", 2);
        cfg.hd = (int) gg.get_int("muse-glimmer.attention.key_length", 128);
        cfg.swa_window = (int) gg.get_int("muse-glimmer.attention.sliding_window", 2048);
        cfg.eps = (float) gg.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        cfg.post_norm_eps = 1e-8f;
        cfg.rope_base = (float) gg.get_float("muse-glimmer.rope.freq_base", 500000.0);
        cfg.logit_scale = (float) gg.get_float("muse-glimmer.logit_scale", 0.19611613513818404);
        cfg.softcap = (float) gg.get_float("muse-glimmer.final_logit_softcapping", 20.0);
        const GgufTensor* te = gg.tensor("token_embd.weight");
        if (!te) { err = "missing token_embd.weight"; return false; }
        cfg.vocab = (int) te->ne[1];

        cfg.is_swa.assign(cfg.n_layer, 1);
        if (const GgufValue* pat = gg.get("muse-glimmer.attention.sliding_window_pattern"); pat && pat->is_array && (int) pat->ai.size() == cfg.n_layer) {
            for (int l = 0; l < cfg.n_layer; ++l) cfg.is_swa[l] = pat->ai[l] ? 1 : 0;
        } else {
            for (int l = 0; l < cfg.n_layer; ++l) cfg.is_swa[l] = ((l + 1) % 4 == 0) ? 0 : 1;
        }
        swa_idx.assign(cfg.n_layer, -1);
        glob_idx.assign(cfg.n_layer, -1);
        cfg.n_swa = cfg.n_global = 0;
        for (int l = 0; l < cfg.n_layer; ++l) {
            if (cfg.is_swa[l]) swa_idx[l] = cfg.n_swa++;
            else glob_idx[l] = cfg.n_global++;
        }

        lqd = (cfg.nqh / 2) * cfg.hd;
        lkd = (cfg.nkv / 2) * cfg.hd;
        lf = cfg.F / 2;
        lvocab = cfg.vocab / 2;
        swa_cap = 1;
        while (swa_cap < cfg.swa_window + opts.max_batch) swa_cap <<= 1;
        if (swa_cap < 4096) swa_cap = 4096;

        // Init GPUs + P2P + constant LUTs
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (ndev < 2) { err = "gl_engine requires 2 CUDA GPUs"; return false; }
        for (int d = 0; d < 2; ++d) {
            g[d].dev = d;
            CK(cudaSetDevice(d));
            int can = 0;
            CK(cudaDeviceCanAccessPeer(&can, d, 1 - d));
            if (can) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(1 - d, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
                (void) cudaGetLastError();
            }
            init_gl_luts(d);
            CK(cudaStreamCreateWithFlags(&g[d].st, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&g[d].cpy_st, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&g[d].ar_ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&g[d].ar_ev2, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&g[d].cpy_ev[0], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&g[d].cpy_ev[1], cudaEventDisableTiming));
        }

        // Load main model weights
        upload_mat(gg, "token_embd.weight", 0, g[0].tok_embd, g[1].tok_embd);
        upload_mat(gg, "output.weight", 1, g[0].lm_head, g[1].lm_head);
        for (int d = 0; d < 2; ++d) {
            g[d].out_norm = upload_f32(gg, "output_norm.weight", d, cfg.D);
            g[d].layers.resize(cfg.n_layer);
        }
        for (int l = 0; l < cfg.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (int d = 0; d < 2; ++d) {
                auto& L = g[d].layers[l];
                L.attn_norm = upload_f32(gg, p + "attn_norm.weight", d, cfg.D);
                L.attn_post_norm = upload_f32(gg, p + "post_attention_norm.weight", d, cfg.D);
                L.q_norm = upload_f32(gg, p + "attn_q_norm.weight", d, cfg.hd);
                L.k_norm = upload_f32(gg, p + "attn_k_norm.weight", d, cfg.hd);
                L.ffn_norm = upload_f32(gg, p + "ffn_norm.weight", d, cfg.D);
                L.ffn_post_norm = upload_f32(gg, p + "post_ffw_norm.weight", d, cfg.D);
            }
            upload_mat(gg, p + "attn_q.weight",      1, g[0].layers[l].wq,       g[1].layers[l].wq);
            upload_mat(gg, p + "attn_k.weight",      1, g[0].layers[l].wk,       g[1].layers[l].wk);
            upload_mat(gg, p + "attn_v.weight",      1, g[0].layers[l].wv,       g[1].layers[l].wv);
            upload_mat(gg, p + "attn_gate.weight",   1, g[0].layers[l].wgate,    g[1].layers[l].wgate);
            upload_mat(gg, p + "attn_output.weight", 2, g[0].layers[l].wo,       g[1].layers[l].wo);
            upload_mat(gg, p + "ffn_gate.weight",    1, g[0].layers[l].ffn_gate, g[1].layers[l].ffn_gate);
            upload_mat(gg, p + "ffn_up.weight",      1, g[0].layers[l].ffn_up,   g[1].layers[l].ffn_up);
            upload_mat(gg, p + "ffn_down.weight",    2, g[0].layers[l].ffn_down, g[1].layers[l].ffn_down);
        }

        // Load optional DFlash-2 drafter
        df_tap_idx.assign(cfg.n_layer, -1);
        if (!opts.dflash_path.empty()) {
            Gguf df;
            if (!df.open(opts.dflash_path, err)) return false;
            if (df.get_str("general.architecture") != "dflash") { err = "expected dflash GGUF: " + opts.dflash_path; return false; }
            cfg.df_layers = (int) df.get_int("dflash.block_count", 5);
            cfg.df_nqh = (int) df.get_int("dflash.attention.head_count", 32);
            cfg.df_nkv = (int) df.get_int("dflash.attention.head_count_kv", 8);
            cfg.df_hd = (int) df.get_int("dflash.attention.key_length", 128);
            cfg.df_F = (int) df.get_int("dflash.feed_forward_length", cfg.F);
            cfg.df_swa = (int) df.get_int("dflash.attention.sliding_window", 2048);
            cfg.df_block_size = (int) df.get_int("dflash.block_size", 16);
            cfg.df_conv_k = (int) df.get_int("dflash.conv_kernel_size", 2);
            cfg.df_conv_g = (int) df.get_int("dflash.conv_group_size", 16);
            cfg.df_sel_rank = (int) df.get_int("dflash.selector_rank", 256);
            cfg.df_sel_topk = (int) df.get_int("dflash.selector_top_k", 16);
            cfg.df_mask_tok = (int32_t) df.get_int("tokenizer.ggml.mask_token_id", 201818);
            cfg.df_eps = (float) df.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
            cfg.df_rope_base = (float) df.get_float("dflash.rope.freq_base", 500000.0);
            cfg.df_logit_scale = (float) df.get_float("dflash.logit_scale", 0.0);
            cfg.df_softcap = (float) df.get_float("dflash.final_logit_softcapping", 0.0);
            cfg.df_softcap_post = df.get_int("dflash.selector_softcap_after_correction", 0) != 0;
            if (const GgufValue* tl = df.get("dflash.target_layers"); tl && tl->is_array) {
                cfg.df_target_layers.clear();
                for (int64_t x : tl->ai) cfg.df_target_layers.push_back((int) x);
            }
            df_n_taps = (int) cfg.df_target_layers.size();
            for (int i = 0; i < df_n_taps; ++i) {
                const int l = cfg.df_target_layers[i];
                if (l >= 0 && l < cfg.n_layer) df_tap_idx[l] = i;
            }
            df_lqd = (cfg.df_nqh / 2) * cfg.df_hd;
            df_lkd = (cfg.df_nkv / 2) * cfg.df_hd;
            df_lf = cfg.df_F / 2;

            const bool df_to_nv4 = std::getenv("DUET_DFLASH_NV4") && std::atoi(std::getenv("DUET_DFLASH_NV4")) != 0;
            upload_mat(df, "fc.weight", 0, g[0].df_fc, g[1].df_fc, df_to_nv4);
            for (int d = 0; d < 2; ++d) {
                g[d].df_enc_norm = upload_f32(df, "enc.output_norm.weight", d, cfg.D);
                g[d].df_out_norm = upload_f32(df, "output_norm.weight", d, cfg.D);
                g[d].df_layers.resize(cfg.df_layers);
            }
            for (int l = 0; l < cfg.df_layers; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                for (int d = 0; d < 2; ++d) {
                    auto& L = g[d].df_layers[l];
                    L.attn_norm = upload_f32(df, p + "attn_norm.weight", d, cfg.D);
                    L.q_norm = upload_f32(df, p + "attn_q_norm.weight", d, cfg.df_hd);
                    L.k_norm = upload_f32(df, p + "attn_k_norm.weight", d, cfg.df_hd);
                    L.ffn_norm = upload_f32(df, p + "ffn_norm.weight", d, cfg.D);
                    L.attn_conv_base = upload_f32(df, p + "attn_conv_base", d, (size_t) cfg.D * cfg.df_conv_k * 2);
                    L.ffn_conv_base  = upload_f32(df, p + "ffn_conv_base",  d, (size_t) cfg.D * cfg.df_conv_k * 2);
                }
                upload_mat(df, p + "attn_conv_proj.weight", 0, g[0].df_layers[l].attn_conv_proj, g[1].df_layers[l].attn_conv_proj);
                upload_mat(df, p + "ffn_conv_proj.weight",  0, g[0].df_layers[l].ffn_conv_proj,  g[1].df_layers[l].ffn_conv_proj);
                upload_mat(df, p + "attn_q.weight",         1, g[0].df_layers[l].wq,             g[1].df_layers[l].wq,       df_to_nv4);
                upload_mat(df, p + "attn_k.weight",         1, g[0].df_layers[l].wk,             g[1].df_layers[l].wk,       df_to_nv4);
                upload_mat(df, p + "attn_v.weight",         1, g[0].df_layers[l].wv,             g[1].df_layers[l].wv,       df_to_nv4);
                upload_mat(df, p + "attn_output.weight",    2, g[0].df_layers[l].wo,             g[1].df_layers[l].wo,       df_to_nv4);
                upload_mat(df, p + "ffn_gate.weight",       1, g[0].df_layers[l].ffn_gate,       g[1].df_layers[l].ffn_gate, df_to_nv4);
                upload_mat(df, p + "ffn_up.weight",         1, g[0].df_layers[l].ffn_up,         g[1].df_layers[l].ffn_up,   df_to_nv4);
                upload_mat(df, p + "ffn_down.weight",       2, g[0].df_layers[l].ffn_down,       g[1].df_layers[l].ffn_down, df_to_nv4);
            }
            // Selector weights on GPU 0 only (supports BF16, F32, Q8_0, Q4_K, Q6_K -> BF16)
            WMat dummy;
            upload_mat(df, "selector_hidden.weight", 3, g[0].df_sel_hidden, dummy);
            {
                auto upload_bf16_raw = [&](const std::string& nm) -> uint16_t* {
                    const GgufTensor* t = df.tensor(nm);
                    if (!t) throw std::runtime_error("missing " + nm);
                    const int rank = (int) t->ne[0];
                    const int nrows = (int) t->ne[1];
                    const size_t nelem = (size_t) nrows * (size_t) rank;
                    std::vector<uint8_t> raw(t->nbytes);
                    std::string e2;
                    if (!df.read(*t, 0, t->nbytes, raw.data(), e2)) throw std::runtime_error(e2);
                    uint16_t* dp = (uint16_t*) g[0].galloc(nelem * 2);
                    CK(cudaSetDevice(0));
                    if (t->type == GT_BF16) {
                        CK(cudaMemcpy(dp, raw.data(), nelem * 2, cudaMemcpyHostToDevice));
                    } else {
                        std::vector<uint16_t> bf(nelem);
                        const size_t src_rb = t->nbytes / (size_t) nrows;
                        par_for(nrows, 4, [&](int r) {
                            std::vector<float> fl(rank);
                            const uint8_t* sp = raw.data() + (size_t) r * src_rb;
                            if (t->type == GT_F32) std::memcpy(fl.data(), sp, (size_t) rank * 4);
                            else if (t->type == GT_Q8_0) gl_dequant_q8_0_row(sp, rank, fl.data());
                            else if (t->type == GT_Q4_K) gl_dequant_q4_k_row(sp, rank, fl.data());
                            else if (t->type == GT_Q6_K) gl_dequant_q6_k_row(sp, rank, fl.data());
                            else throw std::runtime_error("gl: unsupported selector table type " + std::string(ggml_type_name(t->type)));
                            uint16_t* dst = bf.data() + (size_t) r * rank;
                            for (int c = 0; c < rank; ++c) dst[c] = gl_f32_to_bf16(fl[c]);
                        });
                        CK(cudaMemcpy(dp, bf.data(), nelem * 2, cudaMemcpyHostToDevice));
                    }
                    return dp;
                };
                g[0].df_sel_prev = upload_bf16_raw("selector_predecessor.weight");
                g[0].df_sel_next = upload_bf16_raw("selector_successor.weight");
            }
        }

        // Allocate KV caches, checkpoints, and scratch buffers
        const int MB = opts.max_batch;
        const size_t swa_layer_elems = (size_t) swa_cap * cfg.hd;
        const size_t glob_q_layer = (size_t) opts.max_ctx * cfg.hd;
        const size_t glob_s_layer = (size_t) opts.max_ctx * (cfg.hd / 32);
        const size_t df_swa_layer_elems = cfg.df_layers > 0 ? (size_t) swa_cap * df_lkd : 0;

        // Per-GPU state blob size (SWA window = 2048 slots for 39 target layers + 5 dflash layers)
        const size_t tgt_swa_save_bytes = (size_t) cfg.n_swa * cfg.swa_window * cfg.hd * 2 * 2; // K + V, fp16
        const size_t df_swa_save_bytes = cfg.df_layers > 0 ? (size_t) cfg.df_layers * cfg.df_swa * df_lkd * 2 * 2 : 0;
        per_gpu_state_bytes = tgt_swa_save_bytes + df_swa_save_bytes;

        ckpt_pos.assign(std::max(0, opts.max_checkpoints), -1);
        park_budget = opts.park_bytes;

        const int lkd_max = std::max(lkd, df_lkd);
        const int max_k_h2 = std::max({cfg.D, lf, cfg.df_layers > 0 ? df_n_taps * cfg.D : 0});

        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            G.swa_k = (__half*) G.galloc((size_t) cfg.n_swa * swa_layer_elems * 2);
            G.swa_v = (__half*) G.galloc((size_t) cfg.n_swa * swa_layer_elems * 2);
            G.glob_kq = (int8_t*) G.galloc((size_t) cfg.n_global * glob_q_layer);
            G.glob_ks = (__half*) G.galloc((size_t) cfg.n_global * glob_s_layer * 2);
            G.glob_vq = (int8_t*) G.galloc((size_t) cfg.n_global * glob_q_layer);
            G.glob_vs = (__half*) G.galloc((size_t) cfg.n_global * glob_s_layer * 2);
            CK(cudaMemset(G.glob_ks, 0, (size_t) cfg.n_global * glob_s_layer * 2));
            CK(cudaMemset(G.glob_vs, 0, (size_t) cfg.n_global * glob_s_layer * 2));
            if (cfg.df_layers > 0) {
                G.df_swa_k = (__half*) G.galloc((size_t) cfg.df_layers * df_swa_layer_elems * 2);
                G.df_swa_v = (__half*) G.galloc((size_t) cfg.df_layers * df_swa_layer_elems * 2);
            }
            G.ckpt_bufs.resize(std::max(0, opts.max_checkpoints), nullptr);
            for (int c = 0; c < opts.max_checkpoints; ++c) G.ckpt_bufs[c] = (uint8_t*) G.galloc(per_gpu_state_bytes);

            G.d_toks = (int32_t*) G.galloc((size_t) std::max(MB, 16) * 4);
            G.d_pos  = (int*) G.galloc(16);
            G.d_tree_depth = (int*) G.galloc(16 * 4);
            G.d_tree_mask  = (uint16_t*) G.galloc(16 * 2);
            G.d_accept_slots = (int*) G.galloc(16 * 4);
            G.resid  = (float*) G.galloc((size_t) MB * cfg.D * 4);
            G.norm_x = (float*) G.galloc((size_t) MB * cfg.D * 4);
            G.q_buf  = (float*) G.galloc((size_t) MB * lqd * 4);
            G.k_buf  = (float*) G.galloc((size_t) MB * lkd_max * 4);
            G.v_buf  = (float*) G.galloc((size_t) MB * lkd_max * 4);
            G.gate_buf = (float*) G.galloc((size_t) MB * lqd * 4);
            G.att_out  = (float*) G.galloc((size_t) MB * lqd * 4);
            G.sub_out  = (float*) G.galloc((size_t) MB * cfg.D * 4);
            G.ffn_g    = (float*) G.galloc((size_t) MB * lf * 4);
            G.ffn_u    = (float*) G.galloc((size_t) MB * lf * 4);
            G.x_h2     = (__half2*) G.galloc((size_t) MB * (max_k_h2 / 2) * 4);
            G.x_scale  = (float*) G.galloc((size_t) MB * 4);
            G.logits_buf = (float*) G.galloc((size_t) VERIFY_MAX * lvocab * 4);
            const int nbl_lm = (lvocab + 7) / 8;
            G.blk_val = (float*) G.galloc((size_t) nbl_lm * 4);
            G.blk_idx = (int32_t*) G.galloc((size_t) nbl_lm * 4);
            G.top_val = (float*) G.galloc((size_t) VERIFY_MAX * 4);
            G.top_idx = (int32_t*) G.galloc((size_t) VERIFY_MAX * 4);
            G.topk_v  = (float*) G.galloc((size_t) VERIFY_MAX * 256 * 4);
            G.topk_i  = (int32_t*) G.galloc((size_t) VERIFY_MAX * 256 * 4);
            G.topk_max = (float*) G.galloc((size_t) VERIFY_MAX * 4);
            G.topk_sum = (float*) G.galloc((size_t) VERIFY_MAX * 4);

            G.part_o = (float*) G.galloc((size_t) 16 * 16 * 168 * 128 * 4);
            G.part_m = (float*) G.galloc((size_t) 16 * 16 * 168 * 4);
            G.part_l = (float*) G.galloc((size_t) 16 * 16 * 168 * 4);

            G.ar_peer_f32[0] = (float*) G.galloc((size_t) 16 * cfg.D * 4);
            G.ar_peer_f32[1] = (float*) G.galloc((size_t) 16 * cfg.D * 4);
            G.ar_send_f16 = (__half*) G.galloc((size_t) MB * cfg.D * 2);
            G.ar_recv_f16 = (__half*) G.galloc((size_t) MB * cfg.D * 2);
            G.ar_flag[0] = (unsigned*) G.galloc(16);
            G.ar_flag[1] = (unsigned*) G.galloc(16);
            G.ar_seq = (unsigned*) G.galloc(16);
            CK(cudaMemset(G.ar_flag[0], 0, 16));
            CK(cudaMemset(G.ar_flag[1], 0, 16));
            CK(cudaMemset(G.ar_seq, 0, 16));

            if (cfg.df_layers > 0) {
                G.df_tap      = (float*) G.galloc((size_t) MB * df_n_taps * cfg.D * 4);
                G.df_enc_out  = (float*) G.galloc((size_t) MB * cfg.D * 4);
                const int dyn_w = 2 * cfg.df_conv_k * (cfg.D / cfg.df_conv_g);
                G.df_conv_dyn = (float*) G.galloc((size_t) 16 * dyn_w * 4);
                G.df_conv_tmp = (float*) G.galloc((size_t) 16 * cfg.D * 4);
                G.df_resid    = (float*) G.galloc((size_t) 16 * cfg.D * 4);
                G.df_norm     = (float*) G.galloc((size_t) 16 * cfg.D * 4);
                G.df_sub      = (float*) G.galloc((size_t) 16 * cfg.D * 4);
                G.df_t1_v     = (float*) G.galloc((size_t) 15 * 64 * 16 * 4);
                G.df_t1_i     = (int32_t*) G.galloc((size_t) 15 * 64 * 16 * 4);
                G.df_t2_v     = (float*) G.galloc((size_t) 15 * 32 * 4);
                G.df_t2_i     = (int32_t*) G.galloc((size_t) 15 * 32 * 4);
                G.df_top_v    = (float*) G.galloc((size_t) 15 * 16 * 4);
                G.df_top_i    = (int32_t*) G.galloc((size_t) 15 * 16 * 4);
                if (d == 0) {
                    G.df_sel_gate   = (float*) G.galloc((size_t) 15 * cfg.df_sel_rank * 4);
                    G.df_sel_scores = (float*) G.galloc((size_t) 15 * 16 * 16 * 4);
                }
            }
        }

        CK(cudaHostAlloc(&h_top_val, 2 * VERIFY_MAX * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_top_idx, 2 * VERIFY_MAX * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_topk_v,  2 * VERIFY_MAX * 256 * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_topk_i,  2 * VERIFY_MAX * 256 * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_topk_max, 2 * VERIFY_MAX * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_topk_sum, 2 * VERIFY_MAX * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_cand, 15 * 16 * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_scores, 15 * 16 * 16 * 4, cudaHostAllocPortable));

        if (opts.verbose) {
            size_t fr0 = 0, tot0 = 0, fr1 = 0, tot1 = 0;
            cudaSetDevice(0); cudaMemGetInfo(&fr0, &tot0);
            cudaSetDevice(1); cudaMemGetInfo(&fr1, &tot1);
            std::fprintf(stderr, "[gl] loaded %s (%dL, D=%d, F=%d, SWA=%d+%dG, ctx=%d, batch=%d, dflash=%s) in %.1f s | GPU0 %.2f/%.2f GiB free, GPU1 %.2f/%.2f GiB free\n",
                         cfg.name.c_str(), cfg.n_layer, cfg.D, cfg.F, cfg.n_swa, cfg.n_global, opts.max_ctx, opts.max_batch,
                         cfg.df_layers > 0 ? "on" : "off", (now_ms() - t0) / 1e3,
                         fr0 / 1073741824.0, tot0 / 1073741824.0, fr1 / 1073741824.0, tot1 / 1073741824.0);
        }
        return true;
    }

    // ---- All-reduce helper for multi-row M > 1 (prefill: FP16 P2P copy; verify/DFlash M <= 16: vectorized FP16 P2P kernel)
    void ar_multi(int M, int& ar_slot, bool exact_f32) {
        if (M <= 16 && exact_f32) {
            const int sl = ar_slot & 1; ++ar_slot;
            const int tot = M * cfg.D;
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                k_gl_ar_small_f16<<<1, 512, 0, g[d].st>>>(
                    g[d].sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                    (const __half*) g[d].ar_peer_f32[sl], g[d].ar_flag[sl], g[d].ar_seq, g[d].sub_out, tot);
            }
            return;
        }
        // Prefill: FP16 P2P exchange via cudaMemcpyPeerAsync
        const size_t n = (size_t) M * cfg.D;
        const int nb = (int) ((n + 255) / 256);
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            k_gl_f32_to_f16<<<nb, 256, 0, g[d].st>>>(g[d].sub_out, g[d].ar_send_f16, n);
            CK(cudaEventRecord(g[d].ar_ev, g[d].st));
        }
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(g[d].st, g[1 - d].ar_ev, 0));
            CK(cudaMemcpyPeerAsync(g[d].ar_recv_f16, d, g[1 - d].ar_send_f16, 1 - d, n * 2, g[d].st));
        }
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            k_gl_ar_add_f16<<<nb, 256, 0, g[d].st>>>(g[d].ar_send_f16, g[d].ar_recv_f16, g[d].sub_out, n);
        }
    }

    // ---- Prefill projection (wo / ffn_down) + FP16 P2P all-reduce + fused post_norm + resid + next pre_norm
    // For M >= 128, pipelines two halves (M0, M1) so half 0's PCIe P2P transfer on cpy_st overlaps with half 1's
    // k_gl_hgemm on st, and half 1's P2P transfer overlaps with half 0's k_gl_ar_post_resid_norm_f16!
    void proj_ar_post_norm_prefill(const WMat& W0, const WMat& W1,
                                   const float* X0, const float* X1, int M,
                                   const float* post_w0, const float* post_w1, float post_eps,
                                   const float* next_nw0, const float* next_nw1, float next_eps) {
        const WMat* Wp[2] = {&W0, &W1};
        const float* Xp[2] = {X0, X1};
        const float* pw[2] = {post_w0, post_w1};
        const float* nw[2] = {next_nw0, next_nw1};
        const int K = W0.K;
        const int D = cfg.D;

        if (M >= 128) {
            int M0 = (M / 2) & ~63;
            if (M0 <= 0) M0 = M / 2;
            const int M1 = M - M0;
            const size_t n0 = (size_t) M0 * D;
            const size_t n1 = (size_t) M1 * D;
            const int nb0 = (int) ((n0 + 255) / 256);
            const int nb1 = (int) ((n1 + 255) / 256);

            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(Xp[d], M, K, G.x_h2, G.x_scale, 1.f);
                launch_hgemm(*Wp[d], G.x_h2, G.x_scale, G.sub_out, M0, G.st);
                k_gl_f32_to_f16<<<nb0, 256, 0, G.st>>>(G.sub_out, G.ar_send_f16, n0);
                CK(cudaEventRecord(G.ar_ev, G.st));
            }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaStreamWaitEvent(g[d].cpy_st, g[d].ar_ev, 0));
                CK(cudaStreamWaitEvent(g[d].cpy_st, g[1 - d].ar_ev, 0));
                CK(cudaMemcpyPeerAsync(g[d].ar_recv_f16, d, g[1 - d].ar_send_f16, 1 - d, n0 * 2, g[d].cpy_st));
                CK(cudaEventRecord(g[d].cpy_ev[0], g[d].cpy_st));
            }
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                launch_hgemm(*Wp[d], G.x_h2 + (size_t) M0 * (K >> 1), G.x_scale + M0, G.sub_out + n0, M1, G.st);
                k_gl_f32_to_f16<<<nb1, 256, 0, G.st>>>(G.sub_out + n0, G.ar_send_f16 + n0, n1);
                CK(cudaEventRecord(G.ar_ev2, G.st));
            }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaStreamWaitEvent(g[d].cpy_st, g[1 - d].ar_ev2, 0));
                CK(cudaMemcpyPeerAsync(g[d].ar_recv_f16 + n0, d, g[1 - d].ar_send_f16 + n0, 1 - d, n1 * 2, g[d].cpy_st));
                CK(cudaEventRecord(g[d].cpy_ev[1], g[d].cpy_st));
            }
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                CK(cudaStreamWaitEvent(G.st, G.cpy_ev[0], 0));
                k_gl_ar_post_resid_norm_f16<<<M0, 256, 0, G.st>>>(
                    G.ar_send_f16, G.ar_recv_f16, pw[d], post_eps, G.resid, nw[d], next_eps, G.norm_x, M0, D);
                CK(cudaStreamWaitEvent(G.st, G.cpy_ev[1], 0));
                k_gl_ar_post_resid_norm_f16<<<M1, 256, 0, G.st>>>(
                    G.ar_send_f16 + n0, G.ar_recv_f16 + n0, pw[d], post_eps, G.resid + n0, nw[d], next_eps, G.norm_x + n0, M1, D);
                CK(cudaStreamWaitEvent(G.st, g[1 - d].cpy_ev[1], 0));
            }
            return;
        }

        const size_t n = (size_t) M * D;
        const int nb = (int) ((n + 255) / 256);
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            launch_mat(*Wp[d], Xp[d], G.x_h2, G.x_scale, G.sub_out, M, G.st);
            k_gl_f32_to_f16<<<nb, 256, 0, G.st>>>(G.sub_out, G.ar_send_f16, n);
            CK(cudaEventRecord(G.ar_ev, G.st));
        }
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(g[d].st, g[1 - d].ar_ev, 0));
            CK(cudaMemcpyPeerAsync(g[d].ar_recv_f16, d, g[1 - d].ar_send_f16, 1 - d, n * 2, g[d].st));
            CK(cudaEventRecord(g[d].cpy_ev[0], g[d].st));
        }
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            k_gl_ar_post_resid_norm_f16<<<M, 256, 0, G.st>>>(
                G.ar_send_f16, G.ar_recv_f16, pw[d], post_eps, G.resid, nw[d], next_eps, G.norm_x, M, D);
            CK(cudaStreamWaitEvent(G.st, g[1 - d].cpy_ev[0], 0));
        }
    }

    // ---- DFlash-2 feature injection for M tokens at [pos0, pos0 + M) (or d_pos when M == 1)
    // Reads from g[d].df_tap + tap_row_off * (df_n_taps * D)
    void df_inject(int M, int pos0, const int* d_pos_dev0, const int* d_pos_dev1, int tap_row_off) {
        if (cfg.df_layers <= 0 || M <= 0) return;
        const int enc_k = df_n_taps * cfg.D;
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            const int* dp = (d == 0) ? d_pos_dev0 : d_pos_dev1;
            const float* src = G.df_tap + (size_t) tap_row_off * enc_k;
            launch_mat(G.df_fc, src, G.x_h2, G.x_scale, G.df_enc_out, M, G.st);
            const int kv_fmt = G.df_layers[0].wk.fmt;
            const bool packed = (M == 1 && kv_fmt == GL_NV4R) || (M > 1);
            if (M == 1 && kv_fmt == GL_NV4R) {
                k_gl_rmsnorm_pack_h2<<<1, 256, 0, G.st>>>(G.df_enc_out, G.df_enc_norm, G.df_enc_out, G.x_h2, G.x_scale, cfg.D, cfg.df_eps);
            } else {
                k_gl_rmsnorm<<<M, 256, 0, G.st>>>(G.df_enc_out, G.df_enc_norm, G.df_enc_out, M, cfg.D, cfg.df_eps);
                if (M > 1) {
                    const float mul = (M <= 16 && kv_fmt == GL_NV4R) ? 8192.f : 1.f;
                    k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(G.df_enc_out, M, cfg.D, G.x_h2, G.x_scale, mul);
                }
            }
            const size_t df_layer_elems = (size_t) swa_cap * df_lkd;
            const int nkv_loc = cfg.df_nkv / 2;
            for (int l = 0; l < cfg.df_layers; ++l) {
                auto& L = G.df_layers[l];
                launch_mat(L.wk, G.df_enc_out, G.x_h2, G.x_scale, G.k_buf, M, G.st, packed && L.wk.fmt == kv_fmt);
                launch_mat(L.wv, G.df_enc_out, G.x_h2, G.x_scale, G.v_buf, M, G.st, packed && L.wv.fmt == kv_fmt);
                dim3 gqk(M, nkv_loc);
                k_df_qk_rope<<<gqk, 128, 0, G.st>>>(
                    nullptr, G.k_buf, G.v_buf, nullptr, L.k_norm,
                    M, 0, nkv_loc, cfg.df_hd, pos0, dp, cfg.df_rope_base, cfg.df_eps,
                    G.df_swa_k + (size_t) l * df_layer_elems, G.df_swa_v + (size_t) l * df_layer_elems, swa_cap);
            }
        }
    }

    // ---- Target M = 1 decode step (launches into g[d].st; safe for CUDA graph capture!)
    void launch_decode_step(int nsplit, bool write_logits) {
        const float kq_scale = 1.f / std::sqrt((float) cfg.hd);
        const size_t swa_layer_elems = (size_t) swa_cap * cfg.hd;
        const size_t glob_q_layer = (size_t) opts.max_ctx * cfg.hd;
        const size_t glob_s_layer = (size_t) opts.max_ctx * (cfg.hd / 32);
        int ar_slot = 0;

        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            launch_embed(G.tok_embd, cfg.vocab, G.d_toks, 1, img_rows, G.resid, true, cfg.eps, G.st);
            k_gl_rmsnorm_pack_h2<<<1, 256, 0, G.st>>>(G.resid, G.layers[0].attn_norm, G.norm_x, G.x_h2, G.x_scale, cfg.D, cfg.eps);
        }

        for (int l = 0; l < cfg.n_layer; ++l) {
            const bool is_swa = cfg.is_swa[l] != 0;
            const int si = swa_idx[l], gi = glob_idx[l];
            const int tidx = df_tap_idx[l];

            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                if (tidx >= 0) {
                    CK(cudaMemcpyAsync(G.df_tap + (size_t) tidx * cfg.D, G.resid, (size_t) cfg.D * 4, cudaMemcpyDeviceToDevice, G.st));
                }
                launch_qkvg(L.wq, L.wk, L.wv, L.wgate, G.norm_x, G.x_h2, G.x_scale, G.q_buf, G.k_buf, G.v_buf, G.gate_buf, G.st, true);
                dim3 gqk(1, cfg.nqh / 2 + 2);
                k_gl_qk_rope_append<<<gqk, 128, 0, G.st>>>(
                    G.q_buf, G.k_buf, G.v_buf, L.q_norm, L.k_norm,
                    1, cfg.nqh / 2, cfg.hd, 0, G.d_pos, is_swa, swa_cap, cfg.rope_base, cfg.eps,
                    is_swa ? (G.swa_k + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? (G.swa_v + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? nullptr : (G.glob_kq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_ks + (size_t) gi * glob_s_layer),
                    is_swa ? nullptr : (G.glob_vq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_vs + (size_t) gi * glob_s_layer));
                const int sp = is_swa ? 32 : nsplit;
                if (is_swa) {
                    k_gl_att_fast_m1<true><<<sp, 128, 0, G.st>>>(
                        G.q_buf, G.swa_k + (size_t) si * swa_layer_elems, G.swa_v + (size_t) si * swa_layer_elems,
                        nullptr, nullptr, nullptr, nullptr,
                        0, G.d_pos, cfg.swa_window, swa_cap, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                } else {
                    k_gl_att_fast_m1<false><<<sp, 128, 0, G.st>>>(
                        G.q_buf, nullptr, nullptr,
                        G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                        G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer,
                        0, G.d_pos, 0, 0, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                }
                dim3 gm(cfg.nqh / 2, 1);
                k_gl_att_merge_gate<<<gm, 128, 0, G.st>>>(G.part_o, G.part_m, G.part_l, G.gate_buf, G.att_out, 1, cfg.nqh / 2, sp);
                launch_mat(L.wo, G.att_out, G.x_h2, G.x_scale, G.sub_out, 1, G.st, false);
            }
            // Fused FP16 P2P all-reduce + attn_post_norm + resid + ffn_norm + pack half2
            {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    k_gl_ar_post_norm<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, cfg.D,
                        L.attn_post_norm, cfg.post_norm_eps, G.resid, L.ffn_norm, cfg.eps,
                        G.norm_x, G.x_h2, G.x_scale);
                }
            }
            // Dense FFN (fused gate + up + SiLU -> down)
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                launch_gate_up_silu(L.ffn_gate, L.ffn_up, G.norm_x, G.x_h2, G.x_scale, G.ffn_g, G.st, true);
                launch_mat(L.ffn_down, G.ffn_g, G.x_h2, G.x_scale, G.sub_out, 1, G.st, false);
            }
            // Fused FP16 P2P all-reduce + ffn_post_norm + resid + next attn_norm (or output_norm) + pack half2
            {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    const float* next_nw = (l + 1 < cfg.n_layer) ? G.layers[l + 1].attn_norm : G.out_norm;
                    k_gl_ar_post_norm<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, cfg.D,
                        L.ffn_post_norm, cfg.post_norm_eps, G.resid, next_nw, cfg.eps,
                        G.norm_x, G.x_h2, G.x_scale);
                }
            }
        }

        // LM head + argmax
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            const int nbl_lm = lmhead_blocks(G.lm_head);
            launch_lmhead(G.lm_head, G.norm_x, G.x_h2, G.x_scale, write_logits ? G.logits_buf : nullptr,
                          cfg.logit_scale, cfg.softcap, d * lvocab, G.blk_val, G.blk_idx, G.st, true);
            k_gl_argmax_final<<<1, 256, 0, G.st>>>(G.blk_val, G.blk_idx, nbl_lm, G.top_val, G.top_idx);
        }

        // Inject this token's tapped features into DFlash-2 SWA KV cache!
        if (cfg.df_layers > 0) {
            df_inject(1, 0, g[0].d_pos, g[1].d_pos, 0);
        }
    }

    bool capture_decode_graphs(std::string& err) {
        if (!opts.graphs || graphs_ready) return true;
        try {
            for (int b = 0; b < NBUCKETS; ++b) {
                cudaGraph_t gr[2] = {};
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamBeginCapture(g[d].st, cudaStreamCaptureModeRelaxed));
                }
                // Always write logits_buf in graph so both greedy and sampled decode can use the same graph!
                launch_decode_step(BUCKET_SPLITS[b], true);
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamEndCapture(g[d].st, &gr[d]));
                    CK(cudaGraphInstantiate(&dec_graph[b][d], gr[d], nullptr, nullptr, 0));
                    cudaGraphDestroy(gr[d]);
                }
            }
            graphs_ready = true;
            return true;
        } catch (const std::exception& e) {
            for (int d = 0; d < 2; ++d) {
                cudaSetDevice(d);
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(g[d].st, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                    cudaGraph_t tmp = nullptr;
                    cudaStreamEndCapture(g[d].st, &tmp);
                    if (tmp) cudaGraphDestroy(tmp);
                }
            }
            (void) cudaGetLastError();
            destroy_graphs();
            err = e.what();
            return false;
        }
    }

    bool decode(int32_t token, int pos, float* logits, std::string& err) {
        try {
            if (pos < 0 || pos >= opts.max_ctx) { err = "pos out of range"; return false; }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(g[d].d_toks, &token, 4, cudaMemcpyHostToDevice, g[d].st));
                CK(cudaMemcpyAsync(g[d].d_pos,  &pos,   4, cudaMemcpyHostToDevice, g[d].st));
            }
            const int bk = split_bucket(pos);
            if (opts.graphs && !graphs_ready) {
                std::string ge;
                if (!capture_decode_graphs(ge) && opts.verbose)
                    std::fprintf(stderr, "[gl] decode graph capture failed (%s), using eager\n", ge.c_str());
            }
            if (graphs_ready) {
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaGraphLaunch(dec_graph[bk][d], g[d].st));
                }
            } else {
                launch_decode_step(BUCKET_SPLITS[bk], logits != nullptr);
            }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(h_top_val + d, g[d].top_val, 4, cudaMemcpyDeviceToHost, g[d].st));
                CK(cudaMemcpyAsync(h_top_idx + d, g[d].top_idx, 4, cudaMemcpyDeviceToHost, g[d].st));
                if (logits) {
                    CK(cudaMemcpyAsync(logits + (size_t) d * lvocab, g[d].logits_buf, (size_t) lvocab * 4, cudaMemcpyDeviceToHost, g[d].st));
                }
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            last_am = (h_top_val[0] >= h_top_val[1]) ? h_top_idx[0] : h_top_idx[1];
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    // ---- Forward of M tokens (prefill chunk or verify batch of M <= 16)
    // is_verify: if true, computes logits & argmax for ALL M rows, captures df_tap for all M rows (does NOT inject yet),
    //            uses exact FP32 all-reduce and split-K decode attention!
    // if false (prefill): computes logits only for the last row when want_last_logits is true, injects tail into DFlash-2!
    void forward_m(const int32_t* tokens, int M, int pos0, bool is_verify,
                   bool want_logits, float* logits_out, int32_t* argmax_out,
                   int df_inject_from_row) {
        const float kq_scale = 1.f / std::sqrt((float) cfg.hd);
        const size_t swa_layer_elems = (size_t) swa_cap * cfg.hd;
        const size_t glob_q_layer = (size_t) opts.max_ctx * cfg.hd;
        const size_t glob_s_layer = (size_t) opts.max_ctx * (cfg.hd / 32);
        const bool need_taps = (cfg.df_layers > 0) && (is_verify || df_inject_from_row < M);
        int ar_slot = 0;

        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(G.d_toks, tokens, (size_t) M * 4, cudaMemcpyHostToDevice, G.st));
            launch_embed(G.tok_embd, cfg.vocab, G.d_toks, M, img_rows, G.resid, true, cfg.eps, G.st);
            k_gl_rmsnorm<<<M, 256, 0, G.st>>>(G.resid, G.layers[0].attn_norm, G.norm_x, M, cfg.D, cfg.eps);
        }

        for (int l = 0; l < cfg.n_layer; ++l) {
            const bool is_swa = cfg.is_swa[l] != 0;
            const int si = swa_idx[l], gi = glob_idx[l];
            const int tidx = df_tap_idx[l];

            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                if (need_taps && tidx >= 0) {
                    dim3 gt((cfg.D + 255) / 256, M);
                    k_gl_copy_tap<<<gt, 256, 0, G.st>>>(G.resid, G.df_tap, M, cfg.D, df_n_taps, tidx);
                }
                if (M == 1) {
                    launch_qkvg(L.wq, L.wk, L.wv, L.wgate, G.norm_x, G.x_h2, G.x_scale, G.q_buf, G.k_buf, G.v_buf, G.gate_buf, G.st, false);
                } else {
                    const bool all_nv4 = (M <= 16) && L.wq.fmt == GL_NV4R && L.wk.fmt == GL_NV4R && L.wv.fmt == GL_NV4R && L.wgate.fmt == GL_NV4R;
                    if (all_nv4 || M > 16) {
                        k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(G.norm_x, M, cfg.D, G.x_h2, G.x_scale, all_nv4 ? 8192.f : 1.f);
                        launch_gvm_qkvg(L.wq, L.wk, L.wv, &L.wgate, G.x_h2, G.x_scale, G.q_buf, G.k_buf, G.v_buf, G.gate_buf, M, G.st);
                    } else {
                        launch_mat(L.wq, G.norm_x, G.x_h2, G.x_scale, G.q_buf, M, G.st);
                        launch_mat(L.wk, G.norm_x, G.x_h2, G.x_scale, G.k_buf, M, G.st);
                        launch_mat(L.wv, G.norm_x, G.x_h2, G.x_scale, G.v_buf, M, G.st);
                        launch_mat(L.wgate, G.norm_x, G.x_h2, G.x_scale, G.gate_buf, M, G.st);
                    }
                }
                dim3 gqk(M, cfg.nqh / 2 + 2);
                k_gl_qk_rope_append<<<gqk, 128, 0, G.st>>>(
                    G.q_buf, G.k_buf, G.v_buf, L.q_norm, L.k_norm,
                    M, cfg.nqh / 2, cfg.hd, pos0, nullptr, is_swa, swa_cap, cfg.rope_base, cfg.eps,
                    is_swa ? (G.swa_k + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? (G.swa_v + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? nullptr : (G.glob_kq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_ks + (size_t) gi * glob_s_layer),
                    is_swa ? nullptr : (G.glob_vq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_vs + (size_t) gi * glob_s_layer));

                if (M <= 16) {
                    const int sp = is_swa ? 32 : (M == 1 ? BUCKET_SPLITS[split_bucket(pos0 + 1)]
                                                         : std::min(BUCKET_SPLITS[split_bucket(pos0 + M)], 112));
                    if (M == 1) {
                        if (is_swa) {
                            k_gl_att_fast_m1<true><<<sp, 128, 0, G.st>>>(
                                G.q_buf, G.swa_k + (size_t) si * swa_layer_elems, G.swa_v + (size_t) si * swa_layer_elems,
                                nullptr, nullptr, nullptr, nullptr,
                                pos0, nullptr, cfg.swa_window, swa_cap, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                        } else {
                            k_gl_att_fast_m1<false><<<sp, 128, 0, G.st>>>(
                                G.q_buf, nullptr, nullptr,
                                G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                                G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer,
                                pos0, nullptr, 0, 0, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                        }
                    } else {
                        dim3 gatt(sp, (M + 1) / 2);
                        if (is_swa) {
                            k_gl_att_fast<true, 2><<<gatt, 256, 0, G.st>>>(
                                G.q_buf, G.swa_k + (size_t) si * swa_layer_elems, G.swa_v + (size_t) si * swa_layer_elems,
                                nullptr, nullptr, nullptr, nullptr,
                                M, pos0, nullptr, cfg.swa_window, swa_cap, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                        } else {
                            k_gl_att_fast<false, 2><<<gatt, 256, 0, G.st>>>(
                                G.q_buf, nullptr, nullptr,
                                G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                                G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer,
                                M, pos0, nullptr, 0, 0, sp, kq_scale, G.part_o, G.part_m, G.part_l);
                        }
                    }
                    dim3 gm(cfg.nqh / 2, M);
                    k_gl_att_merge_gate<<<gm, 128, 0, G.st>>>(G.part_o, G.part_m, G.part_l, G.gate_buf, G.att_out, M, cfg.nqh / 2, sp);
                } else {
                    const int nb_fa = (M + 1) / 2;
                    if (is_swa) {
                        k_gl_fa_prefill<true><<<nb_fa, 256, 0, G.st>>>(
                            G.q_buf, G.gate_buf, G.att_out,
                            G.swa_k + (size_t) si * swa_layer_elems, G.swa_v + (size_t) si * swa_layer_elems,
                            cfg.swa_window, swa_cap, nullptr, nullptr, nullptr, nullptr, M, pos0, kq_scale);
                    } else {
                        k_gl_fa_prefill<false><<<nb_fa, 256, 0, G.st>>>(
                            G.q_buf, G.gate_buf, G.att_out, nullptr, nullptr, 0, 0,
                            G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                            G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer,
                            M, pos0, kq_scale);
                    }
                }
                if (M <= 16) {
                    launch_mat(L.wo, G.att_out, G.x_h2, G.x_scale, G.sub_out, M, G.st);
                }
            }
            if (M > 16) {
                proj_ar_post_norm_prefill(g[0].layers[l].wo, g[1].layers[l].wo,
                                          g[0].att_out, g[1].att_out, M,
                                          g[0].layers[l].attn_post_norm, g[1].layers[l].attn_post_norm, cfg.post_norm_eps,
                                          g[0].layers[l].ffn_norm, g[1].layers[l].ffn_norm, cfg.eps);
            } else if (is_verify) {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    k_gl_ar_post_norm_m<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, M, cfg.D,
                        L.attn_post_norm, cfg.post_norm_eps, G.resid, L.ffn_norm, cfg.eps, G.norm_x);
                }
            } else {
                ar_multi(M, ar_slot, is_verify);
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    k_gl_post_resid_norm<<<M, 256, 0, G.st>>>(
                        G.sub_out, L.attn_post_norm, cfg.post_norm_eps, G.resid, L.ffn_norm, cfg.eps, G.norm_x, M, cfg.D);
                }
            }
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                if (M == 1) {
                    launch_gate_up_silu(L.ffn_gate, L.ffn_up, G.norm_x, G.x_h2, G.x_scale, G.ffn_g, G.st, false);
                } else {
                    const bool gu_nv4 = (M <= 16) && L.ffn_gate.fmt == GL_NV4R && L.ffn_up.fmt == GL_NV4R;
                    if (gu_nv4 || M > 16) {
                        k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(G.norm_x, M, cfg.D, G.x_h2, G.x_scale, gu_nv4 ? 8192.f : 1.f);
                        launch_gvm_gu_silu(L.ffn_gate, L.ffn_up, G.x_h2, G.x_scale, G.ffn_g, G.ffn_u, M, G.st);
                    } else {
                        launch_mat(L.ffn_gate, G.norm_x, G.x_h2, G.x_scale, G.ffn_g, M, G.st);
                        launch_mat(L.ffn_up,   G.norm_x, G.x_h2, G.x_scale, G.ffn_u, M, G.st);
                        const size_t nf = (size_t) M * L.ffn_gate.N;
                        k_gl_silu_mul<<<(int) ((nf + 255) / 256), 256, 0, G.st>>>(G.ffn_g, G.ffn_u, G.ffn_g, nf);
                    }
                }
                if (M <= 16) {
                    launch_mat(L.ffn_down, G.ffn_g, G.x_h2, G.x_scale, G.sub_out, M, G.st);
                }
            }
            if (M > 16) {
                const float* nw0 = (l + 1 < cfg.n_layer) ? g[0].layers[l + 1].attn_norm : g[0].out_norm;
                const float* nw1 = (l + 1 < cfg.n_layer) ? g[1].layers[l + 1].attn_norm : g[1].out_norm;
                proj_ar_post_norm_prefill(g[0].layers[l].ffn_down, g[1].layers[l].ffn_down,
                                          g[0].ffn_g, g[1].ffn_g, M,
                                          g[0].layers[l].ffn_post_norm, g[1].layers[l].ffn_post_norm, cfg.post_norm_eps,
                                          nw0, nw1, cfg.eps);
            } else if (is_verify) {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    const float* next_nw = (l + 1 < cfg.n_layer) ? G.layers[l + 1].attn_norm : G.out_norm;
                    k_gl_ar_post_norm_m<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, M, cfg.D,
                        L.ffn_post_norm, cfg.post_norm_eps, G.resid, next_nw, cfg.eps, G.norm_x);
                }
            } else {
                ar_multi(M, ar_slot, is_verify);
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    const float* next_nw = (l + 1 < cfg.n_layer) ? G.layers[l + 1].attn_norm : G.out_norm;
                    k_gl_post_resid_norm<<<M, 256, 0, G.st>>>(
                        G.sub_out, L.ffn_post_norm, cfg.post_norm_eps, G.resid, next_nw, cfg.eps, G.norm_x, M, cfg.D);
                }
            }
        }

        // Inject tail into DFlash-2 during prefill
        if (!is_verify && cfg.df_layers > 0 && df_inject_from_row < M) {
            const int n_inj = M - df_inject_from_row;
            df_inject(n_inj, pos0 + df_inject_from_row, nullptr, nullptr, df_inject_from_row);
        }

        // LM head
        if (is_verify) {
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                launch_mat(G.lm_head, G.norm_x, G.x_h2, G.x_scale, G.logits_buf, M, G.st);
                k_gl_logits_post<<<M, 256, 0, G.st>>>(G.logits_buf, M, lvocab, cfg.logit_scale, cfg.softcap,
                                                      d * lvocab, G.top_val, G.top_idx);
                if (want_logits || argmax_out) {
                    CK(cudaMemcpyAsync(h_top_val + d * VERIFY_MAX, G.top_val, (size_t) M * 4, cudaMemcpyDeviceToHost, G.st));
                    CK(cudaMemcpyAsync(h_top_idx + d * VERIFY_MAX, G.top_idx, (size_t) M * 4, cudaMemcpyDeviceToHost, G.st));
                }
                if (want_logits && logits_out) {
                    for (int m = 0; m < M; ++m) {
                        CK(cudaMemcpyAsync(logits_out + (size_t) m * cfg.vocab + (size_t) d * lvocab,
                                           G.logits_buf + (size_t) m * lvocab, (size_t) lvocab * 4, cudaMemcpyDeviceToHost, G.st));
                    }
                }
            }
            if (want_logits || argmax_out) {
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
                for (int m = 0; m < M; ++m) {
                    const int32_t am = (h_top_val[m] >= h_top_val[VERIFY_MAX + m]) ? h_top_idx[m] : h_top_idx[VERIFY_MAX + m];
                    if (argmax_out) argmax_out[m] = am;
                    last_am = am;
                }
            }
        } else if (want_logits) {
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                const int nbl_lm = lmhead_blocks(G.lm_head);
                const float* last_x = G.norm_x + (size_t) (M - 1) * cfg.D;
                launch_lmhead(G.lm_head, last_x, G.x_h2, G.x_scale, logits_out ? G.logits_buf : nullptr,
                              cfg.logit_scale, cfg.softcap, d * lvocab, G.blk_val, G.blk_idx, G.st, false);
                k_gl_argmax_final<<<1, 256, 0, G.st>>>(G.blk_val, G.blk_idx, nbl_lm, G.top_val, G.top_idx);
                CK(cudaMemcpyAsync(h_top_val + d, G.top_val, 4, cudaMemcpyDeviceToHost, G.st));
                CK(cudaMemcpyAsync(h_top_idx + d, G.top_idx, 4, cudaMemcpyDeviceToHost, G.st));
                if (logits_out) {
                    CK(cudaMemcpyAsync(logits_out + (size_t) d * lvocab, G.logits_buf, (size_t) lvocab * 4, cudaMemcpyDeviceToHost, G.st));
                }
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            last_am = (h_top_val[0] >= h_top_val[1]) ? h_top_idx[0] : h_top_idx[1];
        } else {
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
        }
    }

    bool prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err) {
        try {
            if (n <= 0) return true;
            if (pos < 0 || pos + n > opts.max_ctx) { err = "prefill exceeds max_ctx"; return false; }
            const int p_end = pos + n;
            const int df_start = std::max(pos, p_end - cfg.df_swa);
            for (int off = 0; off < n; off += opts.max_batch) {
                const int m = std::min(opts.max_batch, n - off);
                const int cpos = pos + off;
                const bool last = (off + m == n);
                int inj_from = m; // skip by default
                if (cfg.df_layers > 0 && cpos + m > df_start) {
                    inj_from = std::max(0, df_start - cpos);
                }
                forward_m(tokens + off, m, cpos, false, last, last ? logits : nullptr, nullptr, inj_from);
            }
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    // ---- DFlash-2 Block Forward + Selector Lattice (graph-capturable!)
    void launch_df_lattice_step() {
        const int B = cfg.df_block_size; // 16
        const int n_pos = B - 1;         // 15
        const int nqh_loc = cfg.df_nqh / 2;
        const int nkv_loc = cfg.df_nkv / 2;
        const float kq_scale = 1.f / std::sqrt((float) cfg.df_hd);
        const size_t df_layer_elems = (size_t) swa_cap * df_lkd;

        int ar_slot = 0;
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            // Raw token embedding (NO embd_norm for DFlash-2!)
            launch_embed(G.tok_embd, cfg.vocab, G.d_toks, B, nullptr, G.df_resid, false, cfg.df_eps, G.st);
        }

        for (int l = 0; l < cfg.df_layers; ++l) {
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.df_layers[l];
                CK(cudaSetDevice(d));
                // Pre-attn norm + conv_proj + conv_in (side=0)
                k_gl_rmsnorm<<<B, 256, 0, G.st>>>(G.df_resid, L.attn_norm, G.df_norm, B, cfg.D, cfg.df_eps);
                launch_mat(L.attn_conv_proj, G.df_norm, G.x_h2, G.x_scale, G.df_conv_dyn, B, G.st);
                dim3 gcv((cfg.D + 255) / 256, B);
                k_df_conv<<<gcv, 256, 0, G.st>>>(G.df_norm, G.df_conv_dyn, L.attn_conv_base, G.df_conv_tmp, B, cfg.D, cfg.df_conv_k, cfg.df_conv_g, 0);
                // Fused Q, K, V
                {
                    const bool all_nv4 = L.wq.fmt == GL_NV4R && L.wk.fmt == GL_NV4R && L.wv.fmt == GL_NV4R;
                    if (all_nv4) {
                        k_gl_pack_x_h2<<<B, 256, 0, G.st>>>(G.df_conv_tmp, B, cfg.D, G.x_h2, G.x_scale, 8192.f);
                        launch_gvm_qkvg(L.wq, L.wk, L.wv, nullptr, G.x_h2, G.x_scale, G.q_buf, G.k_buf, G.v_buf, nullptr, B, G.st);
                    } else {
                        launch_mat(L.wq, G.df_conv_tmp, G.x_h2, G.x_scale, G.q_buf, B, G.st);
                        launch_mat(L.wk, G.df_conv_tmp, G.x_h2, G.x_scale, G.k_buf, B, G.st);
                        launch_mat(L.wv, G.df_conv_tmp, G.x_h2, G.x_scale, G.v_buf, B, G.st);
                    }
                }
                // QK-norm + NEOX RoPE (in-place on block Q, K)
                dim3 gqk(B, nqh_loc + nkv_loc);
                k_df_qk_rope<<<gqk, 128, 0, G.st>>>(
                    G.q_buf, G.k_buf, G.v_buf, L.q_norm, L.k_norm,
                    B, nqh_loc, nkv_loc, cfg.df_hd, 0, G.d_pos, cfg.df_rope_base, cfg.df_eps,
                    nullptr, nullptr, 0);
                // Non-causal attention over [ctx SWA ring, block K/V]
                dim3 gatt(nkv_loc, B);
                k_df_att<<<gatt, 128, 0, G.st>>>(
                    G.q_buf, G.k_buf, G.v_buf,
                    G.df_swa_k + (size_t) l * df_layer_elems, G.df_swa_v + (size_t) l * df_layer_elems,
                    B, nqh_loc, nkv_loc, 0, G.d_pos, cfg.df_swa, swa_cap, kq_scale, G.att_out);
                // O-proj
                launch_mat(L.wo, G.att_out, G.x_h2, G.x_scale, G.sub_out, B, G.st);
            }
            ar_multi(B, ar_slot, true);
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.df_layers[l];
                CK(cudaSetDevice(d));
                // conv_out (side=1) + residual add
                dim3 gcv((cfg.D + 255) / 256, B);
                k_df_conv<<<gcv, 256, 0, G.st>>>(G.sub_out, G.df_conv_dyn, L.attn_conv_base, G.df_conv_tmp, B, cfg.D, cfg.df_conv_k, cfg.df_conv_g, 1);
                const size_t nBD = (size_t) B * cfg.D;
                k_gl_add_inplace<<<(int) ((nBD + 255) / 256), 256, 0, G.st>>>(G.df_resid, G.df_conv_tmp, nBD);
                // Pre-FFN norm + conv_proj + conv_in (side=0)
                k_gl_rmsnorm<<<B, 256, 0, G.st>>>(G.df_resid, L.ffn_norm, G.df_norm, B, cfg.D, cfg.df_eps);
                launch_mat(L.ffn_conv_proj, G.df_norm, G.x_h2, G.x_scale, G.df_conv_dyn, B, G.st);
                k_df_conv<<<gcv, 256, 0, G.st>>>(G.df_norm, G.df_conv_dyn, L.ffn_conv_base, G.df_conv_tmp, B, cfg.D, cfg.df_conv_k, cfg.df_conv_g, 0);
                // Dense SwiGLU FFN
                {
                    const bool gu_nv4 = L.ffn_gate.fmt == GL_NV4R && L.ffn_up.fmt == GL_NV4R;
                    if (gu_nv4) {
                        k_gl_pack_x_h2<<<B, 256, 0, G.st>>>(G.df_conv_tmp, B, cfg.D, G.x_h2, G.x_scale, 8192.f);
                        launch_gvm_gu_silu(L.ffn_gate, L.ffn_up, G.x_h2, G.x_scale, G.ffn_g, G.ffn_u, B, G.st);
                    } else {
                        launch_mat(L.ffn_gate, G.df_conv_tmp, G.x_h2, G.x_scale, G.ffn_g, B, G.st);
                        launch_mat(L.ffn_up,   G.df_conv_tmp, G.x_h2, G.x_scale, G.ffn_u, B, G.st);
                        const size_t nf = (size_t) B * L.ffn_gate.N;
                        k_gl_silu_mul<<<(int) ((nf + 255) / 256), 256, 0, G.st>>>(G.ffn_g, G.ffn_u, G.ffn_g, nf);
                    }
                }
                launch_mat(L.ffn_down, G.ffn_g, G.x_h2, G.x_scale, G.sub_out, B, G.st);
            }
            ar_multi(B, ar_slot, true);
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.df_layers[l];
                CK(cudaSetDevice(d));
                dim3 gcv((cfg.D + 255) / 256, B);
                k_df_conv<<<gcv, 256, 0, G.st>>>(G.sub_out, G.df_conv_dyn, L.ffn_conv_base, G.df_conv_tmp, B, cfg.D, cfg.df_conv_k, cfg.df_conv_g, 1);
                const size_t nBD = (size_t) B * cfg.D;
                k_gl_add_inplace<<<(int) ((nBD + 255) / 256), 256, 0, G.st>>>(G.df_resid, G.df_conv_tmp, nBD);
            }
        }

        // Final norm on positions 1..15 (n_pos = 15 rows), shared LM head + local top-16
        const float pre_sc = cfg.df_softcap_post ? 0.f : cfg.df_softcap;
        const float post_sc = cfg.df_softcap_post ? cfg.df_softcap : 0.f;
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            k_gl_rmsnorm<<<n_pos, 256, 0, G.st>>>(G.df_resid + cfg.D, G.df_out_norm, G.df_norm, n_pos, cfg.D, cfg.df_eps);
            launch_mat(G.lm_head, G.df_norm, G.x_h2, G.x_scale, G.logits_buf, n_pos, G.st);
            dim3 gt1(64, n_pos);
            k_df_topk16_p1<<<gt1, 256, 0, G.st>>>(G.logits_buf, n_pos, lvocab, d * lvocab, cfg.df_logit_scale, pre_sc, G.df_t1_v, G.df_t1_i);
            k_df_topk16_p2<<<n_pos, 256, 0, G.st>>>(G.df_t1_v, G.df_t1_i, n_pos, 64 * 16, G.df_top_v, G.df_top_i);
        }

        // GPU 1 -> GPU 0 P2P top-16 transfer via spin-flag (100% independent per-device CUDA graph capture!)
        const int sl = ar_slot & 1; ++ar_slot;
        CK(cudaSetDevice(1));
        k_df_p2p_send_top16<<<1, 256, 0, g[1].st>>>(
            g[1].df_top_v, g[1].df_top_i,
            g[0].ar_peer_f32[sl], (int32_t*) (g[0].ar_peer_f32[sl] + 256),
            g[0].ar_flag[sl], g[1].ar_seq, n_pos * 16);

        CK(cudaSetDevice(0));
        k_df_p2p_recv_top16<<<1, 256, 0, g[0].st>>>(
            g[0].df_top_v, g[0].df_top_i,
            g[0].ar_peer_f32[sl], (const int32_t*) (g[0].ar_peer_f32[sl] + 256),
            g[0].ar_flag[sl], g[0].ar_seq, g[0].df_t2_v, g[0].df_t2_i, n_pos);
        k_df_topk16_p2<<<n_pos, 256, 0, g[0].st>>>(g[0].df_t2_v, g[0].df_t2_i, n_pos, 32, g[0].df_top_v, g[0].df_top_i);
        // gate = selector_hidden @ df_norm [n_pos, rank]
        launch_mat(g[0].df_sel_hidden, g[0].df_norm, g[0].x_h2, g[0].x_scale, g[0].df_sel_gate, n_pos, g[0].st);
        dim3 gsel(n_pos, cfg.df_sel_topk);
        k_df_selector<<<gsel, 256, 0, g[0].st>>>(
            g[0].df_sel_gate, g[0].df_top_i, g[0].df_top_v, g[0].d_toks,
            g[0].df_sel_prev, g[0].df_sel_next, n_pos, cfg.df_sel_topk, cfg.df_sel_rank, post_sc, g[0].df_sel_scores);
    }

    void df_draft_lattice(int32_t anchor, int pos) {
        const int B = cfg.df_block_size; // 16
        const int n_pos = B - 1;         // 15

        int32_t btoks[16];
        btoks[0] = anchor;
        for (int i = 1; i < B; ++i) btoks[i] = cfg.df_mask_tok;

        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(g[d].d_toks, btoks, (size_t) B * 4, cudaMemcpyHostToDevice, g[d].st));
            CK(cudaMemcpyAsync(g[d].d_pos,  &pos,  4, cudaMemcpyHostToDevice, g[d].st));
        }

        if (opts.graphs && !df_graph_ready) {
            try {
                cudaGraph_t gr[2] = {};
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamBeginCapture(g[d].st, cudaStreamCaptureModeRelaxed));
                }
                launch_df_lattice_step();
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamEndCapture(g[d].st, &gr[d]));
                    CK(cudaGraphInstantiate(&df_graph[d], gr[d], nullptr, nullptr, 0));
                    cudaGraphDestroy(gr[d]);
                }
                df_graph_ready = true;
            } catch (const std::exception& e) {
                for (int d = 0; d < 2; ++d) {
                    cudaSetDevice(d);
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(g[d].st, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t tmp = nullptr;
                        cudaStreamEndCapture(g[d].st, &tmp);
                        if (tmp) cudaGraphDestroy(tmp);
                    }
                    if (df_graph[d]) { cudaGraphExecDestroy(df_graph[d]); df_graph[d] = nullptr; }
                }
                (void) cudaGetLastError();
                if (opts.verbose) std::fprintf(stderr, "[gl] dflash graph capture failed (%s), using eager\n", e.what());
            }
        }

        if (df_graph_ready) {
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaGraphLaunch(df_graph[d], g[d].st));
            }
        } else {
            launch_df_lattice_step();
        }

        CK(cudaSetDevice(0));
        CK(cudaMemcpyAsync(h_cand,   g[0].df_top_i,      (size_t) n_pos * 16 * 4, cudaMemcpyDeviceToHost, g[0].st));
        CK(cudaMemcpyAsync(h_scores, g[0].df_sel_scores, (size_t) n_pos * 16 * 16 * 4, cudaMemcpyDeviceToHost, g[0].st));
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }

        std::memcpy(lat_cand, h_cand, sizeof(lat_cand));
        std::memcpy(lat_scores, h_scores, sizeof(lat_scores));
        lat_pos = pos;
        lat_anchor = anchor;
    }

    // ---- Target M = 2..16 verify step (graph-capturable! Reads d_toks, d_pos, and optional d_tree_depth/mask on device!)
    void launch_verify_step(int M, int nsplit, bool is_tree = false) {
        const float kq_scale = 1.f / std::sqrt((float) cfg.hd);
        const size_t swa_layer_elems = (size_t) swa_cap * cfg.hd;
        const size_t glob_q_layer = (size_t) opts.max_ctx * cfg.hd;
        const size_t glob_s_layer = (size_t) opts.max_ctx * (cfg.hd / 32);
        const bool need_taps = (cfg.df_layers > 0);
        int ar_slot = 0;

        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            launch_embed(G.tok_embd, cfg.vocab, G.d_toks, M, nullptr, G.resid, true, cfg.eps, G.st);
            k_gl_rmsnorm<<<M, 256, 0, G.st>>>(G.resid, G.layers[0].attn_norm, G.norm_x, M, cfg.D, cfg.eps);
        }

        for (int l = 0; l < cfg.n_layer; ++l) {
            const bool is_swa = cfg.is_swa[l] != 0;
            const int si = swa_idx[l], gi = glob_idx[l];
            const int tidx = df_tap_idx[l];

            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                if (need_taps && tidx >= 0) {
                    dim3 gt((cfg.D + 255) / 256, M);
                    k_gl_copy_tap<<<gt, 256, 0, G.st>>>(G.resid, G.df_tap, M, cfg.D, df_n_taps, tidx);
                }
                {
                    const bool all_nv4 = L.wq.fmt == GL_NV4R && L.wk.fmt == GL_NV4R && L.wv.fmt == GL_NV4R && L.wgate.fmt == GL_NV4R;
                    if (all_nv4) {
                        k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(G.norm_x, M, cfg.D, G.x_h2, G.x_scale, 8192.f);
                        launch_gvm_qkvg(L.wq, L.wk, L.wv, &L.wgate, G.x_h2, G.x_scale, G.q_buf, G.k_buf, G.v_buf, G.gate_buf, M, G.st);
                    } else {
                        launch_mat(L.wq, G.norm_x, G.x_h2, G.x_scale, G.q_buf, M, G.st);
                        launch_mat(L.wk, G.norm_x, G.x_h2, G.x_scale, G.k_buf, M, G.st);
                        launch_mat(L.wv, G.norm_x, G.x_h2, G.x_scale, G.v_buf, M, G.st);
                        launch_mat(L.wgate, G.norm_x, G.x_h2, G.x_scale, G.gate_buf, M, G.st);
                    }
                }
                dim3 gqk(M, cfg.nqh / 2 + 2);
                k_gl_qk_rope_append<<<gqk, 128, 0, G.st>>>(
                    G.q_buf, G.k_buf, G.v_buf, L.q_norm, L.k_norm,
                    M, cfg.nqh / 2, cfg.hd, 0, G.d_pos, is_swa, swa_cap, cfg.rope_base, cfg.eps,
                    is_swa ? (G.swa_k + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? (G.swa_v + (size_t) si * swa_layer_elems) : nullptr,
                    is_swa ? nullptr : (G.glob_kq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_ks + (size_t) gi * glob_s_layer),
                    is_swa ? nullptr : (G.glob_vq + (size_t) gi * glob_q_layer),
                    is_swa ? nullptr : (G.glob_vs + (size_t) gi * glob_s_layer),
                    is_tree ? G.d_tree_depth : nullptr);
                const int sp = is_swa ? 32 : std::min(nsplit, 112);
                dim3 gatt(sp, (M + 1) / 2);
                if (is_swa) {
                    k_gl_att_fast<true, 2><<<gatt, 256, 0, G.st>>>(
                        G.q_buf, G.swa_k + (size_t) si * swa_layer_elems, G.swa_v + (size_t) si * swa_layer_elems,
                        nullptr, nullptr, nullptr, nullptr,
                        M, 0, G.d_pos, cfg.swa_window, swa_cap, sp, kq_scale, G.part_o, G.part_m, G.part_l,
                        is_tree ? G.d_tree_depth : nullptr, is_tree ? G.d_tree_mask : nullptr);
                } else {
                    k_gl_att_fast<false, 2><<<gatt, 256, 0, G.st>>>(
                        G.q_buf, nullptr, nullptr,
                        G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                        G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer,
                        M, 0, G.d_pos, 0, 0, sp, kq_scale, G.part_o, G.part_m, G.part_l,
                        is_tree ? G.d_tree_depth : nullptr, is_tree ? G.d_tree_mask : nullptr);
                }
                dim3 gm(cfg.nqh / 2, M);
                k_gl_att_merge_gate<<<gm, 128, 0, G.st>>>(G.part_o, G.part_m, G.part_l, G.gate_buf, G.att_out, M, cfg.nqh / 2, sp);
                launch_mat(L.wo, G.att_out, G.x_h2, G.x_scale, G.sub_out, M, G.st);
            }
            {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    k_gl_ar_post_norm_m<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, M, cfg.D,
                        L.attn_post_norm, cfg.post_norm_eps, G.resid, L.ffn_norm, cfg.eps, G.norm_x);
                }
            }
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d]; auto& L = G.layers[l];
                CK(cudaSetDevice(d));
                const bool gu_nv4 = L.ffn_gate.fmt == GL_NV4R && L.ffn_up.fmt == GL_NV4R;
                if (gu_nv4) {
                    k_gl_pack_x_h2<<<M, 256, 0, G.st>>>(G.norm_x, M, cfg.D, G.x_h2, G.x_scale, 8192.f);
                    launch_gvm_gu_silu(L.ffn_gate, L.ffn_up, G.x_h2, G.x_scale, G.ffn_g, G.ffn_u, M, G.st);
                } else {
                    launch_mat(L.ffn_gate, G.norm_x, G.x_h2, G.x_scale, G.ffn_g, M, G.st);
                    launch_mat(L.ffn_up,   G.norm_x, G.x_h2, G.x_scale, G.ffn_u, M, G.st);
                    const size_t nf = (size_t) M * L.ffn_gate.N;
                    k_gl_silu_mul<<<(int) ((nf + 255) / 256), 256, 0, G.st>>>(G.ffn_g, G.ffn_u, G.ffn_g, nf);
                }
                launch_mat(L.ffn_down, G.ffn_g, G.x_h2, G.x_scale, G.sub_out, M, G.st);
            }
            {
                const int sl = ar_slot & 1; ++ar_slot;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d]; auto& L = G.layers[l];
                    CK(cudaSetDevice(d));
                    const float* next_nw = (l + 1 < cfg.n_layer) ? G.layers[l + 1].attn_norm : G.out_norm;
                    k_gl_ar_post_norm_m<<<1, 512, 0, G.st>>>(
                        G.sub_out, (__half*) g[1 - d].ar_peer_f32[sl], g[1 - d].ar_flag[sl],
                        (const __half*) G.ar_peer_f32[sl], G.ar_flag[sl], G.ar_seq, M, cfg.D,
                        L.ffn_post_norm, cfg.post_norm_eps, G.resid, next_nw, cfg.eps, G.norm_x);
                }
            }
        }

        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            launch_mat(G.lm_head, G.norm_x, G.x_h2, G.x_scale, G.logits_buf, M, G.st);
            k_gl_logits_post<<<M, 256, 0, G.st>>>(G.logits_buf, M, lvocab, cfg.logit_scale, cfg.softcap,
                                                  d * lvocab, G.top_val, G.top_idx);
        }
    }

    // ---- Helper: run graph-captured (or eager) verify for M = 2..16 (linear or tree) into G.logits_buf / top_val / top_idx
    void run_verify_gpu(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos, bool is_tree) {
        for (int d = 0; d < 2; ++d) {
            CK(cudaSetDevice(d));
            CK(cudaMemcpyAsync(g[d].d_toks, tokens, (size_t) m * 4, cudaMemcpyHostToDevice, g[d].st));
            CK(cudaMemcpyAsync(g[d].d_pos,  &pos,   4, cudaMemcpyHostToDevice, g[d].st));
            if (is_tree) {
                CK(cudaMemcpyAsync(g[d].d_tree_depth, depth, (size_t) m * 4, cudaMemcpyHostToDevice, g[d].st));
                CK(cudaMemcpyAsync(g[d].d_tree_mask,  mask,  (size_t) m * 2, cudaMemcpyHostToDevice, g[d].st));
            }
        }
        const int bk = split_bucket(pos + m);
        auto& g_ok = is_tree ? ver_tree_graph_ok[m][bk] : ver_graph_ok[m][bk];
        auto& g_ex = is_tree ? ver_tree_graph[m][bk]    : ver_graph[m][bk];
        if (opts.graphs && !g_ok) {
            try {
                cudaGraph_t gr[2] = {};
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamBeginCapture(g[d].st, cudaStreamCaptureModeRelaxed));
                }
                launch_verify_step(m, BUCKET_SPLITS[bk], is_tree);
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaStreamEndCapture(g[d].st, &gr[d]));
                    CK(cudaGraphInstantiate(&g_ex[d], gr[d], nullptr, nullptr, 0));
                    cudaGraphDestroy(gr[d]);
                }
                g_ok = true;
            } catch (const std::exception& e) {
                for (int d = 0; d < 2; ++d) {
                    cudaSetDevice(d);
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(g[d].st, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                        cudaGraph_t tmp = nullptr;
                        cudaStreamEndCapture(g[d].st, &tmp);
                        if (tmp) cudaGraphDestroy(tmp);
                    }
                    if (g_ex[d]) { cudaGraphExecDestroy(g_ex[d]); g_ex[d] = nullptr; }
                }
                (void) cudaGetLastError();
                if (opts.verbose) std::fprintf(stderr, "[gl] %s(%d,%d) graph capture failed (%s), using eager\n",
                                               is_tree ? "verify_tree" : "verify", m, bk, e.what());
            }
        }
        if (g_ok) {
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaGraphLaunch(g_ex[d], g[d].st));
            }
        } else {
            launch_verify_step(m, BUCKET_SPLITS[bk], is_tree);
        }
    }

    bool verify_impl(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                     bool is_tree, float* logits, int32_t* argmax, std::string& err) {
        try {
            const int lim = is_tree ? 16 : VERIFY_MAX;
            if (m < 1 || m > lim) { err = "verify m out of range"; return false; }
            if (pos < 0 || pos + m > opts.max_ctx) { err = "verify exceeds max_ctx"; return false; }
            if (m == 1) {
                forward_m(tokens, 1, pos, true, logits != nullptr, logits, argmax, 1);
                verify_pos = pos;
                verify_m = 1;
                return true;
            }
            if (m > 16) {
                // Wide linear verify (17..64): uses fast 64x128 prefill HFMA2 GEMM + FlashAttention!
                forward_m(tokens, m, pos, true, logits != nullptr, logits, argmax, m);
                verify_pos = pos;
                verify_m = m;
                return true;
            }
            run_verify_gpu(tokens, depth, mask, m, pos, is_tree);
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(h_top_val + d * VERIFY_MAX, G.top_val, (size_t) m * 4, cudaMemcpyDeviceToHost, G.st));
                CK(cudaMemcpyAsync(h_top_idx + d * VERIFY_MAX, G.top_idx, (size_t) m * 4, cudaMemcpyDeviceToHost, G.st));
                if (logits) {
                    for (int mi = 0; mi < m; ++mi) {
                        CK(cudaMemcpyAsync(logits + (size_t) mi * cfg.vocab + (size_t) d * lvocab,
                                           G.logits_buf + (size_t) mi * lvocab, (size_t) lvocab * 4, cudaMemcpyDeviceToHost, G.st));
                    }
                }
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            for (int mi = 0; mi < m; ++mi) {
                const int32_t am = (h_top_val[mi] >= h_top_val[VERIFY_MAX + mi]) ? h_top_idx[mi] : h_top_idx[VERIFY_MAX + mi];
                if (argmax) argmax[mi] = am;
                last_am = am;
            }
            verify_pos = pos;
            verify_m = m;
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err) {
        return verify_impl(tokens, nullptr, nullptr, m, pos, false, logits, argmax, err);
    }

    bool verify_tree(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                     float* logits, int32_t* argmax, std::string& err) {
        return verify_impl(tokens, depth, mask, m, pos, true, logits, argmax, err);
    }

    // ---- Helper: run exact GPU top-K on already-populated G.logits_buf [M, lvocab] and merge both GPUs on host
    void extract_topk_rows(int M, int k, float temp,
                           std::vector<std::vector<std::pair<float, int32_t>>>& out,
                           std::vector<double>& sums_all) {
        const float inv_temp = (temp > 0.f) ? (1.f / temp) : 0.f;
        for (int d = 0; d < 2; ++d) {
            auto& G = g[d];
            CK(cudaSetDevice(d));
            k_gl_topk_rows<<<M, 512, 0, G.st>>>(G.logits_buf, M, lvocab, d * lvocab, k, inv_temp,
                                                G.topk_v, G.topk_i, G.topk_max, G.topk_sum);
            CK(cudaMemcpyAsync(h_topk_v + (size_t) d * (VERIFY_MAX * 256), G.topk_v, (size_t) M * k * 4, cudaMemcpyDeviceToHost, G.st));
            CK(cudaMemcpyAsync(h_topk_i + (size_t) d * (VERIFY_MAX * 256), G.topk_i, (size_t) M * k * 4, cudaMemcpyDeviceToHost, G.st));
            if (inv_temp > 0.f) {
                CK(cudaMemcpyAsync(h_topk_max + d * VERIFY_MAX, G.topk_max, (size_t) M * 4, cudaMemcpyDeviceToHost, G.st));
                CK(cudaMemcpyAsync(h_topk_sum + d * VERIFY_MAX, G.topk_sum, (size_t) M * 4, cudaMemcpyDeviceToHost, G.st));
            }
        }
        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
        out.resize(M);
        sums_all.resize(M, 0.0);
        for (int m = 0; m < M; ++m) {
            const float* v0 = h_topk_v + (size_t) m * k;
            const int32_t* i0 = h_topk_i + (size_t) m * k;
            const float* v1 = h_topk_v + (size_t) (VERIFY_MAX * 256) + (size_t) m * k;
            const int32_t* i1 = h_topk_i + (size_t) (VERIFY_MAX * 256) + (size_t) m * k;
            auto& dst = out[m];
            dst.clear();
            dst.reserve(k);
            int p0 = 0, p1 = 0;
            for (int r = 0; r < k; ++r) {
                if (p0 < k && (p1 >= k || v0[p0] >= v1[p1])) {
                    dst.emplace_back(v0[p0], i0[p0]); ++p0;
                } else {
                    dst.emplace_back(v1[p1], i1[p1]); ++p1;
                }
            }
            last_am = dst[0].second;
            if (inv_temp > 0.f) {
                const double mx = dst[0].first;
                const double s0 = (double) h_topk_sum[m]              * std::exp(((double) h_topk_max[m]              - mx) * (double) inv_temp);
                const double s1 = (double) h_topk_sum[VERIFY_MAX + m] * std::exp(((double) h_topk_max[VERIFY_MAX + m] - mx) * (double) inv_temp);
                sums_all[m] = s0 + s1;
            }
        }
    }

    bool decode_topk(int32_t token, int pos, int k, float temp,
                     std::vector<std::pair<float, int32_t>>& out, double& sum_all, std::string& err) {
        try {
            if (pos < 0 || pos >= opts.max_ctx) { err = "pos out of range"; return false; }
            if (k < 1 || k > 256) { err = "topk k out of range (1..256)"; return false; }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(g[d].d_toks, &token, 4, cudaMemcpyHostToDevice, g[d].st));
                CK(cudaMemcpyAsync(g[d].d_pos,  &pos,   4, cudaMemcpyHostToDevice, g[d].st));
            }
            const int bk = split_bucket(pos);
            if (opts.graphs && !graphs_ready) {
                std::string ge;
                if (!capture_decode_graphs(ge) && opts.verbose)
                    std::fprintf(stderr, "[gl] decode graph capture failed (%s), using eager\n", ge.c_str());
            }
            if (graphs_ready) {
                for (int d = 0; d < 2; ++d) {
                    CK(cudaSetDevice(d));
                    CK(cudaGraphLaunch(dec_graph[bk][d], g[d].st));
                }
            } else {
                launch_decode_step(BUCKET_SPLITS[bk], true);
            }
            std::vector<std::vector<std::pair<float, int32_t>>> rows;
            std::vector<double> sums;
            extract_topk_rows(1, k, temp, rows, sums);
            out = std::move(rows[0]);
            sum_all = sums[0];
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool verify_topk_impl(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                          bool is_tree, int k, float temp,
                          std::vector<std::vector<std::pair<float, int32_t>>>& out, std::vector<double>& sums_all,
                          std::string& err) {
        try {
            const int lim = is_tree ? 16 : VERIFY_MAX;
            if (m < 1 || m > lim) { err = "verify m out of range"; return false; }
            if (pos < 0 || pos + m > opts.max_ctx) { err = "verify exceeds max_ctx"; return false; }
            if (k < 1 || k > 256) { err = "topk k out of range (1..256)"; return false; }
            if (m == 1 || m > 16) {
                forward_m(tokens, m, pos, true, false, nullptr, nullptr, m);
            } else {
                run_verify_gpu(tokens, depth, mask, m, pos, is_tree);
            }
            extract_topk_rows(m, k, temp, out, sums_all);
            verify_pos = pos;
            verify_m = m;
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool verify_topk(const int32_t* tokens, int m, int pos, int k, float temp,
                     std::vector<std::vector<std::pair<float, int32_t>>>& out, std::vector<double>& sums_all,
                     std::string& err) {
        return verify_topk_impl(tokens, nullptr, nullptr, m, pos, false, k, temp, out, sums_all, err);
    }

    bool verify_tree_topk(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                          int k, float temp, std::vector<std::vector<std::pair<float, int32_t>>>& out,
                          std::vector<double>& sums_all, std::string& err) {
        return verify_topk_impl(tokens, depth, mask, m, pos, true, k, temp, out, sums_all, err);
    }

    bool read_logits_row(int row, float* dst, std::string& err) {
        try {
            if (row < 0 || row >= VERIFY_MAX) { err = "logits row out of range"; return false; }
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(dst + (size_t) d * lvocab, g[d].logits_buf + (size_t) row * lvocab,
                                   (size_t) lvocab * 4, cudaMemcpyDeviceToHost, g[d].st));
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool commit(int n, std::string& err) {
        try {
            if (n <= 0 || n > verify_m) { err = "invalid commit count"; return false; }
            if (cfg.df_layers > 0) {
                df_inject(n, verify_pos, nullptr, nullptr, 0);
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            }
            verify_m = 0;
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool commit_tree(const int* accept_slots, int n, std::string& err) {
        try {
            if (n <= 0 || n > verify_m) { err = "invalid commit_tree count"; return false; }
            if (accept_slots[0] != 0) { err = "commit_tree accept_slots[0] must be 0"; return false; }
            bool is_prefix = true;
            for (int j = 1; j < n; ++j) {
                if (accept_slots[j] <= accept_slots[j - 1] || accept_slots[j] >= verify_m) {
                    err = "commit_tree slots must be strictly increasing in [0, verify_m)";
                    return false;
                }
                if (accept_slots[j] != j) is_prefix = false;
            }
            if (!is_prefix) {
                const int enc_k = (cfg.df_layers > 0) ? (df_n_taps * cfg.D) : 0;
                const int tap_blks = (cfg.df_layers > 0) ? ((enc_k + 127) / 128) : 0;
                const int nblks = cfg.n_swa + cfg.n_global + tap_blks;
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d];
                    CK(cudaSetDevice(d));
                    CK(cudaMemcpyAsync(G.d_accept_slots, accept_slots, (size_t) n * 4, cudaMemcpyHostToDevice, G.st));
                    k_gl_tree_compact<<<nblks, 128, 0, G.st>>>(
                        G.swa_k, G.swa_v, cfg.n_swa, swa_cap,
                        G.glob_kq, G.glob_ks, G.glob_vq, G.glob_vs, cfg.n_global, opts.max_ctx,
                        cfg.df_layers > 0 ? G.df_tap : nullptr, enc_k,
                        verify_pos, G.d_accept_slots, n);
                }
            }
            if (cfg.df_layers > 0) {
                df_inject(n, verify_pos, nullptr, nullptr, 0);
            }
            if (!is_prefix || cfg.df_layers > 0) {
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            }
            verify_m = 0;
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool draft_lattice(int32_t anchor, int pos, int32_t cand_out[15][16], float scores_out[15][16][16], std::string& err) {
        try {
            if (cfg.df_layers <= 0) { err = "no DFlash-2 drafter loaded"; return false; }
            df_draft_lattice(anchor, pos);
            std::memcpy(cand_out, lat_cand, sizeof(lat_cand));
            std::memcpy(scores_out, lat_scores, sizeof(lat_scores));
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
        try {
            if (cfg.df_layers <= 0) { err = "no DFlash-2 drafter loaded"; return false; }
            if (nd < 1 || nd > cfg.df_block_size - 1) { err = "nd out of range"; return false; }
            df_draft_lattice(anchor, pos);
            int32_t toks[16];
            toks[0] = anchor;
            int pred_slot = 0;
            for (int i = 0; i < nd; ++i) {
                const float* sc = lat_scores[i][pred_slot];
                int best = 0;
                for (int c = 1; c < 16; ++c) if (sc[c] > sc[best]) best = c;
                drafts[i] = toks[1 + i] = lat_cand[i][best];
                pred_slot = best;
            }
            return verify(toks, nd + 1, pos, logits, argmax, err);
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool draft_topk(int32_t tok, int pos, int step, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) {
        try {
            if (cfg.df_layers <= 0) { err = "no DFlash-2 drafter loaded"; return false; }
            if (step < 0 || step >= cfg.df_block_size - 1) { err = "step out of range"; return false; }
            int pred_slot = 0;
            if (step == 0) {
                df_draft_lattice(tok, pos);
            } else {
                for (int c = 0; c < 16; ++c) if (lat_cand[step - 1][c] == tok) { pred_slot = c; break; }
            }
            out.clear();
            out.reserve(16);
            for (int c = 0; c < 16; ++c) out.emplace_back(lat_scores[step][pred_slot][c], lat_cand[step][c]);
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (k > 0 && (int) out.size() > k) out.resize(k);
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    // ---- Checkpoints / Parking / Restore points
    // Copy ring [max(0, pos - win), pos) <-> contiguous buffer of `win` slots (dst_slot = p % win? No: canonical slot i = p - (pos - win))
    void copy_swa_state(int d, int pos, uint8_t* buf, bool save) {
        auto& G = g[d];
        CK(cudaSetDevice(d));
        auto xfer_ring = [&](__half* ring_k, __half* ring_v, int n_layers, int win, int row_elems, uint8_t*& p) {
            const size_t row_b = (size_t) row_elems * 2;
            const size_t layer_cap_b = (size_t) swa_cap * row_b;
            const size_t layer_win_b = (size_t) win * row_b;
            const int beg = std::max(0, pos - win);
            const int cnt = pos - beg;
            for (int l = 0; l < n_layers; ++l) {
                __half* rk = (__half*) ((uint8_t*) ring_k + (size_t) l * layer_cap_b);
                __half* rv = (__half*) ((uint8_t*) ring_v + (size_t) l * layer_cap_b);
                uint8_t* bk = p;
                uint8_t* bv = p + layer_win_b;
                p += 2 * layer_win_b;
                if (cnt <= 0) continue;
                const int s0 = beg & (swa_cap - 1);
                const int n1 = std::min(cnt, swa_cap - s0);
                const int n2 = cnt - n1;
                if (save) {
                    CK(pio.copy(bk, (uint8_t*) rk + (size_t) s0 * row_b, (size_t) n1 * row_b, G.st));
                    if (n2 > 0) CK(pio.copy(bk + (size_t) n1 * row_b, (uint8_t*) rk, (size_t) n2 * row_b, G.st));
                    CK(pio.copy(bv, (uint8_t*) rv + (size_t) s0 * row_b, (size_t) n1 * row_b, G.st));
                    if (n2 > 0) CK(pio.copy(bv + (size_t) n1 * row_b, (uint8_t*) rv, (size_t) n2 * row_b, G.st));
                } else {
                    CK(pio.copy((uint8_t*) rk + (size_t) s0 * row_b, bk, (size_t) n1 * row_b, G.st));
                    if (n2 > 0) CK(pio.copy((uint8_t*) rk, bk + (size_t) n1 * row_b, (size_t) n2 * row_b, G.st));
                    CK(pio.copy((uint8_t*) rv + (size_t) s0 * row_b, bv, (size_t) n1 * row_b, G.st));
                    if (n2 > 0) CK(pio.copy((uint8_t*) rv, bv + (size_t) n1 * row_b, (size_t) n2 * row_b, G.st));
                }
            }
        };
        uint8_t* p = buf;
        xfer_ring(G.swa_k, G.swa_v, cfg.n_swa, cfg.swa_window, cfg.hd, p);
        if (cfg.df_layers > 0) xfer_ring(G.df_swa_k, G.df_swa_v, cfg.df_layers, cfg.df_swa, df_lkd, p);
    }

    size_t per_gpu_glob_bytes(int pos) const {
        const size_t q_b = (size_t) pos * cfg.hd;
        const size_t s_b = (size_t) pos * (cfg.hd / 32) * 2;
        return (size_t) cfg.n_global * 2 * (q_b + s_b);
    }

    size_t park_record_bytes(int pos) const {
        return 2 * (per_gpu_state_bytes + per_gpu_glob_bytes(pos));
    }

    void copy_glob_kv(int d, int pos, int rows, uint8_t* buf, bool save) {
        auto& G = g[d];
        CK(cudaSetDevice(d));
        const size_t full_q = (size_t) opts.max_ctx * cfg.hd;
        const size_t full_s = (size_t) opts.max_ctx * (cfg.hd / 32);
        const size_t rec_q = (size_t) pos * cfg.hd;
        const size_t rec_s = (size_t) pos * (cfg.hd / 32) * 2;
        const size_t cpy_q = (size_t) rows * cfg.hd;
        const size_t cpy_s = (size_t) rows * (cfg.hd / 32) * 2;
        uint8_t* p = buf;
        for (int l = 0; l < cfg.n_global; ++l) {
            int8_t* kq = G.glob_kq + (size_t) l * full_q;
            __half* ks = G.glob_ks + (size_t) l * full_s;
            int8_t* vq = G.glob_vq + (size_t) l * full_q;
            __half* vs = G.glob_vs + (size_t) l * full_s;
            if (cpy_q > 0) {
                if (save) {
                    CK(pio.copy(p, kq, cpy_q, G.st));
                    CK(pio.copy(p + rec_q, ks, cpy_s, G.st));
                    CK(pio.copy(p + rec_q + rec_s, vq, cpy_q, G.st));
                    CK(pio.copy(p + 2 * rec_q + rec_s, vs, cpy_s, G.st));
                } else {
                    CK(pio.copy(kq, p, cpy_q, G.st));
                    CK(pio.copy(ks, p + rec_q, cpy_s, G.st));
                    CK(pio.copy(vq, p + rec_q + rec_s, cpy_q, G.st));
                    CK(pio.copy(vs, p + 2 * rec_q + rec_s, cpy_s, G.st));
                }
            }
            p += 2 * (rec_q + rec_s);
        }
    }

    bool save_checkpoint(int slot, int pos, std::string& err) {
        try {
            if (slot < 0 || slot >= (int) ckpt_pos.size()) { err = "invalid checkpoint slot"; return false; }
            for (int d = 0; d < 2; ++d) copy_swa_state(d, pos, g[d].ckpt_bufs[slot], true);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            ckpt_pos[slot] = pos;
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool restore_checkpoint(int slot, int& pos, std::string& err) {
        try {
            if (slot < 0 || slot >= (int) ckpt_pos.size() || ckpt_pos[slot] < 0) { err = "empty checkpoint slot"; return false; }
            pos = ckpt_pos[slot];
            for (int d = 0; d < 2; ++d) copy_swa_state(d, pos, g[d].ckpt_bufs[slot], false);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool evict_for(size_t need) {
        if (park_budget == 0 || need > park_budget) return false;
        while (park_used + need > park_budget) {
            if (!park_evict || parked.empty()) return false;
            auto it = std::min_element(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.used < b.used; });
            park_used -= it->bytes;
            cudaFreeHost(it->ptr);
            parked.erase(it);
        }
        return true;
    }

    int park_checkpoint(int slot, std::string& err) {
        try {
            if (slot < 0 || slot >= (int) ckpt_pos.size() || ckpt_pos[slot] < 0) { err = "empty slot"; return 0; }
            const int pos = ckpt_pos[slot];
            const size_t bytes = park_record_bytes(pos);
            if (!evict_for(bytes)) { err = "parking pool full"; return 0; }
            uint8_t* ptr = nullptr;
            if (cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError(); err = "no pinned memory"; return 0;
            }
            const size_t half = bytes / 2;
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(ptr + d * half, g[d].ckpt_bufs[slot], per_gpu_state_bytes, cudaMemcpyDeviceToHost, g[d].st));
                copy_glob_kv(d, pos, pos, ptr + d * half + per_gpu_state_bytes, true);
            }
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            ParkRec r{next_park_id++, pos, bytes, ptr, ++park_tick};
            parked.push_back(r);
            park_used += bytes;
            return r.id;
        } catch (const std::exception& e) { err = e.what(); return 0; }
    }

    bool restore_parked(int id, int& pos, std::string& err) {
        try {
            for (auto& r : parked) {
                if (r.id != id) continue;
                r.used = ++park_tick;
                pos = r.pos;
                const size_t half = r.bytes / 2;
                for (int d = 0; d < 2; ++d) {
                    copy_swa_state(d, pos, r.ptr + d * half, false);
                    copy_glob_kv(d, pos, pos, r.ptr + d * half + per_gpu_state_bytes, false);
                }
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
                return true;
            }
            err = "parked record not found";
            return false;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
        try {
            if (slot < 0 || slot >= (int) ckpt_pos.size() || ckpt_pos[slot] < 0) { err = "empty slot"; return false; }
            pos = ckpt_pos[slot];
            bytes = park_record_bytes(pos);
            pio.open(path, bytes, true);
            const size_t half = bytes / 2;
            uint8_t* base = (uint8_t*) pio.base;
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(pio.copy(base + d * half, g[d].ckpt_bufs[slot], per_gpu_state_bytes, g[d].st));
                copy_glob_kv(d, pos, pos, base + d * half + per_gpu_state_bytes, true);
                CK(cudaStreamSynchronize(g[d].st));
            }
            pio.close();
            return true;
        } catch (const std::exception& e) { pio.close(); err = e.what(); return false; }
    }

    bool restore_file(const std::string& path, int pos, size_t bytes, std::string& err) {
        try {
            if (bytes != park_record_bytes(pos)) { err = "record size mismatch"; return false; }
            pio.open(path, bytes, false);
            const size_t half = bytes / 2;
            uint8_t* base = (uint8_t*) pio.base;
            for (int d = 0; d < 2; ++d) {
                copy_swa_state(d, pos, base + d * half, false);
                copy_glob_kv(d, pos, pos, base + d * half + per_gpu_state_bytes, false);
                CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st));
            }
            pio.close();
            return true;
        } catch (const std::exception& e) { pio.close(); err = e.what(); return false; }
    }

    bool checkpoint_state(int slot, std::vector<uint8_t>& out, std::string& err) {
        try {
            if (slot < 0 || slot >= (int) ckpt_pos.size() || ckpt_pos[slot] < 0) { err = "empty slot"; return false; }
            out.resize(2 * per_gpu_state_bytes);
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaMemcpy(out.data() + d * per_gpu_state_bytes, g[d].ckpt_bufs[slot], per_gpu_state_bytes, cudaMemcpyDeviceToHost));
            }
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool parked_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out, std::string& err) {
        try {
            out.resize(2 * per_gpu_state_bytes);
            if (id != 0) {
                for (const auto& r : parked) {
                    if (r.id == id) {
                        const size_t half = r.bytes / 2;
                        std::memcpy(out.data(), r.ptr, per_gpu_state_bytes);
                        std::memcpy(out.data() + per_gpu_state_bytes, r.ptr + half, per_gpu_state_bytes);
                        return true;
                    }
                }
                if (file.empty()) { err = "parked id not found"; return false; }
            }
            if (pos <= 0 || file.empty()) { err = "bad parked record"; return false; }
            const size_t bytes = park_record_bytes(pos);
            const size_t half = bytes / 2;
            const int fd = ::open(file.c_str(), O_RDONLY);
            if (fd < 0) { err = "cannot open " + file; return false; }
            for (int d = 0; d < 2; ++d) {
                size_t done = 0;
                while (done < per_gpu_state_bytes) {
                    const ssize_t r = ::pread(fd, out.data() + d * per_gpu_state_bytes + done, per_gpu_state_bytes - done, (off_t) (d * half + done));
                    if (r <= 0) { ::close(fd); err = "read failed: " + file; return false; }
                    done += (size_t) r;
                }
            }
            ::close(fd);
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    bool restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& st, std::string& err) {
        try {
            if (st.size() != 2 * per_gpu_state_bytes) { err = "bad state size"; return false; }
            if (rows <= 0) { err = "bad rows"; return false; }
            if (id != 0) {
                ParkRec* found = nullptr;
                for (auto& r : parked) if (r.id == id) { found = &r; break; }
                if (found) {
                    if (rows > found->pos) { err = "bad rows"; return false; }
                    const size_t half = found->bytes / 2;
                    found->used = ++park_tick;
                    for (int d = 0; d < 2; ++d) {
                        copy_swa_state(d, rows, const_cast<uint8_t*>(st.data()) + d * per_gpu_state_bytes, false);
                        copy_glob_kv(d, found->pos, rows, found->ptr + d * half + per_gpu_state_bytes, false);
                    }
                    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
                    return true;
                }
                if (file.empty()) { err = "parked id not found"; return false; }
            }
            if (rows > pos || bytes != park_record_bytes(pos)) { err = "bad rows"; return false; }
            const size_t half = bytes / 2;
            pio.open(file, bytes, false);
            uint8_t* base = (uint8_t*) pio.base;
            for (int d = 0; d < 2; ++d) {
                copy_glob_kv(d, pos, rows, base + d * half + per_gpu_state_bytes, false);
                CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st));
            }
            pio.close();
            // Now restore SWA state from host vector `st` (pio is closed so pio.copy uses cudaMemcpyAsync!)
            for (int d = 0; d < 2; ++d) copy_swa_state(d, rows, const_cast<uint8_t*>(st.data()) + d * per_gpu_state_bytes, false);
            for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            return true;
        } catch (const std::exception& e) { pio.close(); err = e.what(); return false; }
    }

    uint64_t global_layer_mask() const {
        uint64_t m = 0;
        for (int l = 0; l < cfg.n_layer && l < 64; ++l)
            if (!cfg.is_swa[l]) m |= (1ULL << l);
        return m;
    }

    uint64_t dflash_tap_mask() const {
        if (cfg.df_layers <= 0) return 0;
        uint64_t m = 0;
        for (int l : cfg.df_target_layers) {
            if (l >= 0 && l < cfg.n_layer && l < 64) m |= (1ULL << l);
        }
        return m;
    }

    int max_dflash_tap_rows() const {
        return cfg.df_layers > 0 ? opts.max_batch : 0;
    }

    bool ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                          const void* payload, size_t payload_len, std::string& err) {
        if (layer_idx < 0 || layer_idx >= cfg.n_layer || glob_idx[layer_idx] < 0) {
            err = "layer " + std::to_string(layer_idx) + " is not a global layer";
            return false;
        }
        if (count < 0 || token_start < 0 || token_start + count > opts.max_ctx) {
            err = "kv slice token range out of bounds";
            return false;
        }
        if (count == 0) return true;
        if (!payload) { err = "null kv payload"; return false; }
        const int gi = glob_idx[layer_idx];
        const size_t hd = (size_t) cfg.hd;
        const size_t ng = hd / 32;
        const size_t glob_q_layer = (size_t) opts.max_ctx * hd;
        const size_t glob_s_layer = (size_t) opts.max_ctx * ng;
        try {
            if (dtype == 4) {  // GL_Q8_PLANAR
                if (kv_layout != 0) { err = "GL_Q8_PLANAR requires kv_layout=0 (HEAD_SPLIT_K_THEN_V)"; return false; }
                const size_t q_bytes = (size_t) count * hd;
                const size_t s_bytes = (size_t) count * ng * 2;
                const size_t head_bytes = 2 * (q_bytes + s_bytes);
                if (payload_len != 2 * head_bytes) { err = "bad GL_Q8_PLANAR payload_len"; return false; }
                const uint8_t* base = static_cast<const uint8_t*>(payload);
                for (int d = 0; d < 2; ++d) {
                    auto& G = g[d];
                    CK(cudaSetDevice(d));
                    const uint8_t* hp = base + (size_t) d * head_bytes;
                    const uint8_t* kq = hp;
                    const uint8_t* ks = kq + q_bytes;
                    const uint8_t* vq = ks + s_bytes;
                    const uint8_t* vs = vq + q_bytes;
                    CK(cudaMemcpyAsync(G.glob_kq + (size_t) gi * glob_q_layer + (size_t) token_start * hd,
                                       kq, q_bytes, cudaMemcpyHostToDevice, G.st));
                    CK(cudaMemcpyAsync(G.glob_ks + (size_t) gi * glob_s_layer + (size_t) token_start * ng,
                                       ks, s_bytes, cudaMemcpyHostToDevice, G.st));
                    CK(cudaMemcpyAsync(G.glob_vq + (size_t) gi * glob_q_layer + (size_t) token_start * hd,
                                       vq, q_bytes, cudaMemcpyHostToDevice, G.st));
                    CK(cudaMemcpyAsync(G.glob_vs + (size_t) gi * glob_s_layer + (size_t) token_start * ng,
                                       vs, s_bytes, cudaMemcpyHostToDevice, G.st));
                }
                return true;
            }
            if (dtype == 0 || dtype == 1) {  // FP16 or BF16
                const size_t vec_bytes = (size_t) count * hd * 2;
                const size_t head_bytes = 2 * vec_bytes;
                if (payload_len != 2 * head_bytes) { err = "bad FP16/BF16 kv payload_len"; return false; }
                std::vector<uint8_t> repacked;
                const uint8_t* base = static_cast<const uint8_t*>(payload);
                if (kv_layout == 1) {
                    // TOKEN_MAJOR_K_THEN_V: [count, 2, hd] K then [count, 2, hd] V -> HEAD_SPLIT_K_THEN_V
                    repacked.resize(2 * head_bytes);
                    const size_t row_b = hd * 2;
                    const uint8_t* src_k = base;
                    const uint8_t* src_v = base + 2 * vec_bytes;
                    for (int t = 0; t < count; ++t) {
                        for (int d = 0; d < 2; ++d) {
                            uint8_t* dst_h = repacked.data() + (size_t) d * head_bytes;
                            std::memcpy(dst_h + (size_t) t * row_b, src_k + ((size_t) t * 2 + d) * row_b, row_b);
                            std::memcpy(dst_h + vec_bytes + (size_t) t * row_b, src_v + ((size_t) t * 2 + d) * row_b, row_b);
                        }
                    }
                    base = repacked.data();
                } else if (kv_layout != 0) {
                    err = "unsupported kv_layout " + std::to_string(kv_layout);
                    return false;
                }
                const bool is_bf16 = (dtype == 1);
                // Reuse existing ar_send_f16 buffer ([max_batch * D] halfs) with zero extra VRAM allocation.
                const int max_chunk = std::max(1, (int) (((size_t) opts.max_batch * (size_t) cfg.D) / (2 * hd)));
                for (int off = 0; off < count; off += max_chunk) {
                    const int ch = std::min(count - off, max_chunk);
                    const size_t ch_b = (size_t) ch * hd * 2;
                    for (int d = 0; d < 2; ++d) {
                        auto& G = g[d];
                        CK(cudaSetDevice(d));
                        const uint8_t* hp = base + (size_t) d * head_bytes;
                        uint16_t* d_k = reinterpret_cast<uint16_t*>(G.ar_send_f16);
                        uint16_t* d_v = d_k + (size_t) ch * hd;
                        CK(cudaMemcpyAsync(d_k, hp + (size_t) off * hd * 2, ch_b, cudaMemcpyHostToDevice, G.st));
                        CK(cudaMemcpyAsync(d_v, hp + vec_bytes + (size_t) off * hd * 2, ch_b, cudaMemcpyHostToDevice, G.st));
                        glk::k_gl_quant_kv16_to_glob<<<dim3(ch, 2), (int) hd, 0, G.st>>>(
                            d_k, d_v, ch, (int) hd, token_start + off, is_bf16,
                            G.glob_kq + (size_t) gi * glob_q_layer, G.glob_ks + (size_t) gi * glob_s_layer,
                            G.glob_vq + (size_t) gi * glob_q_layer, G.glob_vs + (size_t) gi * glob_s_layer);
                    }
                    if (off + ch < count) {
                        for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
                    }
                }
                if (!repacked.empty()) {
                    for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
                }
                return true;
            }
            err = "unsupported kv dtype " + std::to_string(dtype);
            return false;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool ingest_swa_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                       const void* payload, size_t payload_len, std::string& err) {
        if (layer_idx < 0 || layer_idx >= cfg.n_layer || swa_idx[layer_idx] < 0) {
            err = "layer " + std::to_string(layer_idx) + " is not an SWA layer";
            return false;
        }
        if (count < 0 || token_start < 0 || count > swa_cap || token_start + count > opts.max_ctx) {
            err = "swa kv slice token range out of bounds";
            return false;
        }
        if (count == 0) return true;
        if (!payload) { err = "null swa kv payload"; return false; }
        if (dtype != 0) { err = "SWA KV requires DTYPE_FP16 (0)"; return false; }
        const int si = swa_idx[layer_idx];
        const size_t hd = (size_t) cfg.hd;
        const size_t row_b = hd * 2;
        const size_t vec_bytes = (size_t) count * row_b;
        const size_t head_bytes = 2 * vec_bytes;
        if (payload_len != 2 * head_bytes) { err = "bad SWA FP16 kv payload_len"; return false; }
        const size_t swa_layer_b = (size_t) swa_cap * row_b;
        try {
            std::vector<uint8_t> repacked;
            const uint8_t* base = static_cast<const uint8_t*>(payload);
            if (kv_layout == 1) {
                repacked.resize(2 * head_bytes);
                const uint8_t* src_k = base;
                const uint8_t* src_v = base + 2 * vec_bytes;
                for (int t = 0; t < count; ++t) {
                    for (int d = 0; d < 2; ++d) {
                        uint8_t* dst_h = repacked.data() + (size_t) d * head_bytes;
                        std::memcpy(dst_h + (size_t) t * row_b, src_k + ((size_t) t * 2 + d) * row_b, row_b);
                        std::memcpy(dst_h + vec_bytes + (size_t) t * row_b, src_v + ((size_t) t * 2 + d) * row_b, row_b);
                    }
                }
                base = repacked.data();
            } else if (kv_layout != 0) {
                err = "unsupported SWA kv_layout " + std::to_string(kv_layout);
                return false;
            }
            const int s0 = token_start & (swa_cap - 1);
            const int n1 = std::min(count, swa_cap - s0);
            const int n2 = count - n1;
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                uint8_t* rk = reinterpret_cast<uint8_t*>(G.swa_k) + (size_t) si * swa_layer_b;
                uint8_t* rv = reinterpret_cast<uint8_t*>(G.swa_v) + (size_t) si * swa_layer_b;
                const uint8_t* hk = base + (size_t) d * head_bytes;
                const uint8_t* hv = hk + vec_bytes;
                CK(cudaMemcpyAsync(rk + (size_t) s0 * row_b, hk, (size_t) n1 * row_b, cudaMemcpyHostToDevice, G.st));
                if (n2 > 0) CK(cudaMemcpyAsync(rk, hk + (size_t) n1 * row_b, (size_t) n2 * row_b, cudaMemcpyHostToDevice, G.st));
                CK(cudaMemcpyAsync(rv + (size_t) s0 * row_b, hv, (size_t) n1 * row_b, cudaMemcpyHostToDevice, G.st));
                if (n2 > 0) CK(cudaMemcpyAsync(rv, hv + (size_t) n1 * row_b, (size_t) n2 * row_b, cudaMemcpyHostToDevice, G.st));
            }
            if (!repacked.empty()) {
                for (int d = 0; d < 2; ++d) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g[d].st)); }
            }
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool ingest_dflash_tap(int layer_idx, int row_off, int count, uint8_t dtype,
                           const void* payload, size_t payload_len, std::string& err) {
        if (cfg.df_layers <= 0) { err = "DFlash-2 not loaded"; return false; }
        if (layer_idx < 0 || layer_idx >= cfg.n_layer || df_tap_idx[layer_idx] < 0) {
            err = "layer " + std::to_string(layer_idx) + " is not a DFlash-2 tap layer";
            return false;
        }
        if (count < 0 || row_off < 0 || row_off + count > opts.max_batch) {
            err = "dflash tap row range out of bounds";
            return false;
        }
        if (count == 0) return true;
        if (!payload) { err = "null dflash tap payload"; return false; }
        if (dtype != 0) { err = "DFlash tap requires DTYPE_FP16 (0)"; return false; }
        const size_t exp_bytes = (size_t) count * (size_t) cfg.D * 2;
        if (payload_len != exp_bytes) { err = "bad DFlash tap payload_len"; return false; }
        const int tidx = df_tap_idx[layer_idx];
        try {
            // Reuse existing ar_send_f16 buffer ([max_batch, D] halfs) with zero extra VRAM allocation.
            const dim3 gt((cfg.D + 255) / 256, count);
            for (int d = 0; d < 2; ++d) {
                auto& G = g[d];
                CK(cudaSetDevice(d));
                CK(cudaMemcpyAsync(G.ar_send_f16, payload, exp_bytes, cudaMemcpyHostToDevice, G.st));
                glk::k_gl_unpack_tap_f16<<<gt, 256, 0, G.st>>>(
                    G.ar_send_f16, G.df_tap, count, cfg.D, df_n_taps, tidx, row_off);
            }
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool finalize_dflash_taps(int swa_beg, int count, std::string& err) {
        if (cfg.df_layers <= 0 || count <= 0) return true;
        if (swa_beg < 0 || count > opts.max_batch || swa_beg + count > opts.max_ctx) {
            err = "finalize_dflash_taps range out of bounds";
            return false;
        }
        try {
            df_inject(count, swa_beg, nullptr, nullptr, 0);
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaStreamSynchronize(g[d].st));
            }
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool sync_kv_ingest(std::string& err) {
        try {
            for (int d = 0; d < 2; ++d) {
                CK(cudaSetDevice(d));
                CK(cudaStreamSynchronize(g[d].st));
            }
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
};

// ---------------------------------------------------------------- GlEngine public wrapper
GlEngine::GlEngine() : p_(new Impl) {}
GlEngine::~GlEngine() = default;
bool GlEngine::load(const std::string& path, const GlOpts& opts, std::string& err) { return p_->load(path, opts, err); }
const GlConfig& GlEngine::config() const { return p_->cfg; }
bool GlEngine::decode(int32_t token, int pos, float* logits, std::string& err) { return p_->decode(token, pos, logits, err); }
bool GlEngine::prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err) { return p_->prefill(tokens, n, pos, logits, err); }
int32_t GlEngine::last_argmax() { return p_->last_am; }
void GlEngine::reset() { p_->lat_pos = -1; p_->verify_m = 0; }
void GlEngine::set_image_rows(const float* rows) { p_->img_rows = rows; }
bool GlEngine::save_checkpoint(int slot, int pos, std::string& err) { return p_->save_checkpoint(slot, pos, err); }
bool GlEngine::restore_checkpoint(int slot, int& pos, std::string& err) { return p_->restore_checkpoint(slot, pos, err); }
int GlEngine::park_checkpoint(int slot, std::string& err) { return p_->park_checkpoint(slot, err); }
bool GlEngine::restore_parked(int id, int& pos, std::string& err) { return p_->restore_parked(id, pos, err); }
bool GlEngine::parked_alive(int id) const { for (const auto& r : p_->parked) if (r.id == id) return true; return false; }
void GlEngine::drop_parked(int id) {
    for (auto it = p_->parked.begin(); it != p_->parked.end(); ++it)
        if (it->id == id) { p_->park_used -= it->bytes; cudaFreeHost(it->ptr); p_->parked.erase(it); return; }
}
bool GlEngine::parked_data(int id, const void*& data, size_t& bytes, int& pos) const {
    for (const auto& r : p_->parked) if (r.id == id) { data = r.ptr; bytes = r.bytes; pos = r.pos; return true; }
    return false;
}
int GlEngine::import_parked(const void* data, size_t bytes, int pos, std::string& err) {
    if (bytes != p_->park_record_bytes(pos)) { err = "bad parked size"; return 0; }
    if (!p_->evict_for(bytes)) { err = "parking pool full"; return 0; }
    uint8_t* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) != cudaSuccess) { (void) cudaGetLastError(); err = "no pinned memory"; return 0; }
    std::memcpy(ptr, data, bytes);
    ParkRec r{p_->next_park_id++, pos, bytes, ptr, ++p_->park_tick};
    p_->parked.push_back(r);
    p_->park_used += bytes;
    return r.id;
}
void GlEngine::set_park_evict(bool on) { p_->park_evict = on; }
size_t GlEngine::park_record_bytes(int pos) const { return p_->park_record_bytes(pos); }
bool GlEngine::park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
    return p_->park_checkpoint_file(slot, path, pos, bytes, err);
}
bool GlEngine::restore_file(const std::string& path, int pos, size_t bytes, std::string& err) {
    return p_->restore_file(path, pos, bytes, err);
}
size_t GlEngine::state_bytes() const { return 2 * p_->per_gpu_state_bytes; }
bool GlEngine::checkpoint_state(int slot, std::vector<uint8_t>& out, std::string& err) { return p_->checkpoint_state(slot, out, err); }
bool GlEngine::parked_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out, std::string& err) {
    return p_->parked_state(id, file, pos, out, err);
}
bool GlEngine::restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& state, std::string& err) {
    return p_->restore_prefix(id, file, pos, bytes, rows, state, err);
}
bool GlEngine::has_dflash() const { return p_->cfg.df_layers > 0; }
bool GlEngine::prepare_speculative(std::string& err) {
    if (!p_->capture_decode_graphs(err)) return false;
    if (p_->cfg.df_layers > 0 && p_->opts.graphs) {
        // Warm up DFlash-2 draft graph and common verify graphs (m = 4, 8, 12, 16) at bucket 0
        try {
            const int wpos = (p_->opts.max_ctx >= 64) ? 32 : 1;
            p_->df_draft_lattice(1, wpos);
            int32_t dummy[16];
            int depth[16];
            uint16_t mask[16];
            for (int i = 0; i < 16; ++i) { dummy[i] = 1; depth[i] = i; mask[i] = (uint16_t) ((1u << (i + 1)) - 1u); }
            int32_t am[16];
            for (int m : {4, 8, 12, 16}) {
                if (!p_->verify(dummy, m, wpos, nullptr, am, err)) return false;
                if (!p_->verify_tree(dummy, depth, mask, m, wpos, nullptr, am, err)) return false;
            }
            p_->verify_m = 0;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    return true;
}
int GlEngine::max_verify() const { return GlEngine::Impl::VERIFY_MAX; }
int GlEngine::max_draft() const { return p_->cfg.df_layers > 0 ? p_->cfg.df_block_size - 1 : 0; }
bool GlEngine::verify(const int32_t* tokens, int m, int pos, float* logits, int32_t* argmax, std::string& err) {
    return p_->verify(tokens, m, pos, logits, argmax, err);
}
bool GlEngine::commit(int n, std::string& err) { return p_->commit(n, err); }
bool GlEngine::spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
    return p_->spec_round(anchor, pos, nd, drafts, argmax, logits, err);
}
bool GlEngine::draft_topk(int32_t tok, int pos, int step, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) {
    return p_->draft_topk(tok, pos, step, k, out, err);
}
bool GlEngine::draft_lattice(int32_t anchor, int pos, int32_t cand_out[15][16], float scores_out[15][16][16], std::string& err) {
    return p_->draft_lattice(anchor, pos, cand_out, scores_out, err);
}
bool GlEngine::verify_tree(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                           float* logits, int32_t* argmax, std::string& err) {
    return p_->verify_tree(tokens, depth, mask, m, pos, logits, argmax, err);
}
bool GlEngine::verify_tree_topk(const int32_t* tokens, const int* depth, const uint16_t* mask, int m, int pos,
                                int k, float temp, std::vector<std::vector<std::pair<float, int32_t>>>& out,
                                std::vector<double>& sums_all, std::string& err) {
    return p_->verify_tree_topk(tokens, depth, mask, m, pos, k, temp, out, sums_all, err);
}
bool GlEngine::commit_tree(const int* accept_slots, int n, std::string& err) {
    return p_->commit_tree(accept_slots, n, err);
}
bool GlEngine::decode_topk(int32_t token, int pos, int k, float temp,
                           std::vector<std::pair<float, int32_t>>& out, double& sum_all, std::string& err) {
    return p_->decode_topk(token, pos, k, temp, out, sum_all, err);
}
bool GlEngine::verify_topk(const int32_t* tokens, int m, int pos, int k, float temp,
                           std::vector<std::vector<std::pair<float, int32_t>>>& out, std::vector<double>& sums_all,
                           std::string& err) {
    return p_->verify_topk(tokens, m, pos, k, temp, out, sums_all, err);
}
bool GlEngine::read_logits_row(int row, float* dst, std::string& err) {
    return p_->read_logits_row(row, dst, err);
}
uint64_t GlEngine::global_layer_mask() const { return p_->global_layer_mask(); }
uint64_t GlEngine::dflash_tap_mask() const { return p_->dflash_tap_mask(); }
int GlEngine::max_dflash_tap_rows() const { return p_->max_dflash_tap_rows(); }
bool GlEngine::ingest_global_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                                const void* payload, size_t payload_len, std::string& err) {
    return p_->ingest_global_kv(layer_idx, token_start, count, dtype, kv_layout, payload, payload_len, err);
}
bool GlEngine::ingest_swa_kv(int layer_idx, int token_start, int count, uint8_t dtype, uint8_t kv_layout,
                             const void* payload, size_t payload_len, std::string& err) {
    return p_->ingest_swa_kv(layer_idx, token_start, count, dtype, kv_layout, payload, payload_len, err);
}
bool GlEngine::ingest_dflash_tap(int layer_idx, int row_off, int count, uint8_t dtype,
                                 const void* payload, size_t payload_len, std::string& err) {
    return p_->ingest_dflash_tap(layer_idx, row_off, count, dtype, payload, payload_len, err);
}
bool GlEngine::finalize_dflash_taps(int swa_beg, int count, std::string& err) {
    return p_->finalize_dflash_taps(swa_beg, count, err);
}
bool GlEngine::sync_kv_ingest(std::string& err) { return p_->sync_kv_ingest(err); }

}  // namespace duet
