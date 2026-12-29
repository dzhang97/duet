// vision.cu - see vision.h
//
// Inkling-2-Mini (Inkling2VisionModel): 20 px patches, CLS token, learned 32x32 position table (bilinear, align corners
// off), pre-norm, 23 layers (LayerNorm, separate q / k / v with bias, axial 2D rotary on interleaved pairs, LayerScale,
// exact GELU MLP), then each 2x2 block of patches -> proj_in -> GELU -> proj_out (no biases), 2304 wide.
// Qwen3-VL tower (mmproj qwen3vl_merger): 16 px patches (two temporal taps summed), learned position table (bilinear,
// align corners on), 27 layers (LayerNorm, fused qkv, 2D rotary on NeoX halves, tanh GELU MLP), post norm, 2x2 merge ->
// mm.0 -> GELU -> mm.2, 5120 wide. Both orders patches in 2x2 blocks row by row, inside a block row-major.
#include "vision.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "gguf.h"
#include "pack.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "third_party/stb_image.h"

namespace duet {

namespace {

#define VCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string("vision: ") + cudaGetErrorString(e_) + " at " #x); } while (0)
#define BCK(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision: cublas error " + std::to_string((int) e_) + " at " #x); } while (0)

enum Kind { INKLING = 0, QWEN = 1, GLIMMER = 2 };

float bf16f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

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

// ---------------------------------------------------------------- GPU kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.f;
    if (w == 0) s = warp_sum(s);
    if (threadIdx.x == 0) red[0] = s;
    __syncthreads();
    return red[0];
}
__device__ float block_max(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : -INFINITY;
    if (w == 0) for (int o = 16; o; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (threadIdx.x == 0) red[0] = s;
    __syncthreads();
    return red[0];
}

// patch position (row, col) of patch t in merge order on a grid of nx merged tokens per row
__device__ __host__ __forceinline__ void patch_rc(int t, int nx, int& py, int& px) {
    const int b = t >> 2, r = t & 3;
    py = 2 * (b / nx) + (r >> 1);
    px = 2 * (b % nx) + (r & 1);
}

// x[row0 + t] += bias + bilinear(pos table) for patch t; grid (N), 256 threads
__global__ void k_patch_post(float* __restrict__ x, int row0, int D, const float* __restrict__ bias, const float* __restrict__ pos,
                             int G, int nx, int pw, int ph, int kind) {
    const int t = blockIdx.x;
    int py, px;
    patch_rc(t, nx, py, px);
    int y0, y1, x0, x1;
    float wy, wx;
    if (kind == INKLING) {   // align corners off (torch): source = (dst + 0.5) * G / n - 0.5, clamped
        const float y = ((float) py + 0.5f) * ((float) G / ph) - 0.5f, xx = ((float) px + 0.5f) * ((float) G / pw) - 0.5f;
        y0 = max(0, min(G - 1, (int) floorf(y))); y1 = min(G - 1, y0 + 1);
        x0 = max(0, min(G - 1, (int) floorf(xx))); x1 = min(G - 1, x0 + 1);
        wy = fmaxf(0.f, fminf(1.f, y - y0)); wx = fmaxf(0.f, fminf(1.f, xx - x0));
    } else {                 // align corners on (ggml upscale)
        float sfx = (float) pw / G, sfy = (float) ph / G;
        if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
        if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
        const float fy = (float) py / sfy, fx = (float) px / sfx;
        y0 = (int) floorf(fy); x0 = (int) floorf(fx);
        y1 = y0 + 1; x1 = x0 + 1;
        y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
        x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
        wy = fmaxf(0.f, fminf(fy - (float) y0, 1.f)); wx = fmaxf(0.f, fminf(fx - (float) x0, 1.f));
    }
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* b = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) (row0 + t) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v;
        if (kind == INKLING) v = (1.f - wy) * (1.f - wx) * a[i] + (1.f - wy) * wx * b[i] + wy * (1.f - wx) * c[i] + wy * wx * d[i];
        else v = a[i] * (1 - wx) * (1 - wy) + b[i] * wx * (1 - wy) + c[i] * (1 - wx) * wy + d[i] * wx * wy;
        xr[i] += (bias ? bias[i] : 0.f) + v;
    }
}

// y = LayerNorm(x) * w + b per row (fp32 or fp16 out); grid (rows), 256 threads
template <class T>
__global__ void k_layernorm(const float* __restrict__ x, int D, const float* __restrict__ w, const float* __restrict__ b, float eps,
                            T* __restrict__ y) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / D;
    float v = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float inv = rsqrtf(block_sum(v, red) / D + eps);
    T* yr = y + (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float o = (xr[i] - mean) * inv * w[i] + b[i];
        if constexpr (sizeof(T) == 2) yr[i] = __float2half_rn(o); else yr[i] = o;
    }
}

// qkv [S][3D] += bias; rotary on q and k. One thread per (row, head, pair). Inkling: pairs (2i, 2i + 1), i < HD/4 turn
// with the column, the rest with the row, positions 1-based (CLS row 0 at (0, 0)). Qwen: pairs (j, j + HD/2), j < HD/4
// turn with the row, the rest with the column, 0-based.
__global__ void k_qkv_post(float* __restrict__ qkv, int S, int D, int H, int HD, const float* __restrict__ bias, int nx, int kind,
                           float theta) {
    const int half = HD / 2, quarter = HD / 4;
    const long n = (long) S * H * half;
    const long id = (long) blockIdx.x * blockDim.x + threadIdx.x;
    // bias over the whole row (q, k, v): threads of a row stride it
    if (id >= n) return;
    const int j = (int) (id % half);
    const int h = (int) ((id / half) % H);
    const int t = (int) (id / ((long) half * H));
    float* row = qkv + (size_t) t * 3 * D;
    // this thread biases two elements of each of q, k, v (the pair it rotates), so every element is biased once
    int e0, e1;
    float ang;
    int py = 0, px = 0;
    if (kind == INKLING) {
        if (t > 0) { patch_rc(t - 1, nx, py, px); ++py; ++px; }
        e0 = h * HD + 2 * j; e1 = e0 + 1;
        const int fi = j < quarter ? j : j - quarter;
        const float inv = powf(theta, -2.f * (float) fi / (float) half);
        ang = (float) (j < quarter ? px : py) * inv;
    } else {
        patch_rc(t, nx, py, px);
        e0 = h * HD + j; e1 = e0 + half;
        const int fi = j % quarter;
        const float inv = powf(powf(theta, -2.f / (float) half), (float) fi);
        ang = (float) (j < quarter ? py : px) * inv;
    }
    float s, c;
    sincosf(ang, &s, &c);
    for (int part = 0; part < 3; ++part) {
        float* v = row + (size_t) part * D;
        const float a = v[e0] + bias[part * D + e0], b = v[e1] + bias[part * D + e1];
        if (part == 2) { v[e0] = a; v[e1] = b; }
        else { v[e0] = a * c - b * s; v[e1] = a * s + b * c; }
    }
}

// Glimmer patch post: x[t] += bilinear(pos table) at raster/permuted patch coordinate (pos_w[t]-1, pos_h[t]-1); align_corners=false
__global__ void k_patch_post_glimmer(float* __restrict__ x, int N, int D, const float* __restrict__ pos,
                                     int G, int pw, int ph, const int32_t* __restrict__ pos_w, const int32_t* __restrict__ pos_h) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int px = pos_w[t] - 1, py = pos_h[t] - 1;
    const float y = ((float) py + 0.5f) * ((float) G / ph) - 0.5f;
    const float xx = ((float) px + 0.5f) * ((float) G / pw) - 0.5f;
    const int y0 = max(0, min(G - 1, (int) floorf(y))), y1 = min(G - 1, y0 + 1);
    const int x0 = max(0, min(G - 1, (int) floorf(xx))), x1 = min(G - 1, x0 + 1);
    const float wy = fmaxf(0.f, fminf(1.f, y - y0)), wx = fmaxf(0.f, fminf(1.f, xx - x0));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* b = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        xr[i] += (1.f - wy) * (1.f - wx) * a[i] + (1.f - wy) * wx * b[i] + wy * (1.f - wx) * c[i] + wy * wx * d[i];
    }
}

// Glimmer qkv bias + 2D RoPE using explicit 1-based pos_w[t], pos_h[t] (interleaved pairs, first half width, second half height)
__global__ void k_qkv_post_glimmer(float* __restrict__ qkv, int S, int D, int H, int HD, const float* __restrict__ bias,
                                   const int32_t* __restrict__ pos_w, const int32_t* __restrict__ pos_h, float theta) {
    const int half = HD / 2, quarter = HD / 4;
    const long n = (long) S * H * half;
    const long id = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int j = (int) (id % half);
    const int h = (int) ((id / half) % H);
    const int t = (int) (id / ((long) half * H));
    float* row = qkv + (size_t) t * 3 * D;
    const int e0 = h * HD + 2 * j, e1 = e0 + 1;
    const int fi = j < quarter ? j : j - quarter;
    const float inv = powf(theta, -2.f * (float) fi / (float) half);
    const float ang = (float) (j < quarter ? pos_w[t] : pos_h[t]) * inv;
    float s, c;
    sincosf(ang, &s, &c);
    for (int part = 0; part < 3; ++part) {
        float* v = row + (size_t) part * D;
        const float a = v[e0] + bias[part * D + e0], b = v[e1] + bias[part * D + e1];
        if (part == 2) { v[e0] = a; v[e1] = b; }
        else { v[e0] = a * c - b * s; v[e1] = a * s + b * c; }
    }
}

// Glimmer un-permute + channel-outer 2x2 pixel-shuffle: out[o][c*4 + s] = x[gather[o*4 + s]][c] (as fp16)
__global__ void k_glimmer_pixel_shuffle(const float* __restrict__ x, const int32_t* __restrict__ gather,
                                        int ntok, int D, __half* __restrict__ out) {
    const int o = blockIdx.x;
    if (o >= ntok) return;
    const int32_t g0 = gather[o * 4 + 0], g1 = gather[o * 4 + 1], g2 = gather[o * 4 + 2], g3 = gather[o * 4 + 3];
    const float* x0 = x + (size_t) g0 * D;
    const float* x1 = x + (size_t) g1 * D;
    const float* x2 = x + (size_t) g2 * D;
    const float* x3 = x + (size_t) g3 * D;
    __half* dst = out + (size_t) o * (4 * D);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c * 4 + 0] = __float2half_rn(x0[c]);
        dst[c * 4 + 1] = __float2half_rn(x1[c]);
        dst[c * 4 + 2] = __float2half_rn(x2[c]);
        dst[c * 4 + 3] = __float2half_rn(x3[c]);
    }
}

// softmax of rows of length L in place; grid (rows), 256 threads
__global__ void k_softmax(float* __restrict__ sc, int L) {
    __shared__ float red[32];
    float* r = sc + (size_t) blockIdx.x * L;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < L; i += blockDim.x) m = fmaxf(m, r[i]);
    m = block_max(m, red);
    float s = 0.f;
    for (int i = threadIdx.x; i < L; i += blockDim.x) { const float e = __expf(r[i] - m); r[i] = e; s += e; }
    const float inv = 1.f / block_sum(s, red);
    for (int i = threadIdx.x; i < L; i += blockDim.x) r[i] *= inv;
}

__global__ void k_f2h(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = __float2half_rn(x[i]);
}
// x[r][d] += g[d] * (y[r][d] + b[d])
__global__ void k_resid(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ b, const float* __restrict__ g, size_t n, int D) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int d = (int) (i % D);
        const float v = y[i] + (b ? b[d] : 0.f);
        x[i] += g ? g[d] * v : v;
    }
}
// out16 = gelu(y + b)
__global__ void k_bias_gelu(const float* __restrict__ y, const float* __restrict__ b, __half* __restrict__ o, size_t n, int F, int erf_gelu) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float x = y[i] + (b ? b[i % F] : 0.f);
        const float g = erf_gelu ? 0.5f * x * (1.f + erff(x * 0.7071067811865475f))
                                 : 0.5f * x * (1.f + tanhf(0.79788456080286535588f * x * (1.f + 0.044715f * x * x)));
        o[i] = __float2half_rn(g);
    }
}
__global__ void k_bias(float* __restrict__ y, const float* __restrict__ b, size_t n, int O) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] += b[i % O];
}

int ew_grid(size_t n) { return (int) std::min<size_t>((n + 255) / 256, 4096); }

// ---------------------------------------------------------------- picture preparation (CPU)
struct Img { int w = 0, h = 0, c = 3; std::vector<uint8_t> px; };

// WebP through the system's libwebp (runtime library only: loaded on first use, C ABI WebPDecodeRGBA / WebPFree)
bool decode_webp(const uint8_t* data, size_t n, int ch, Img& out, std::string& err) {
    using DecFn = uint8_t* (*)(const uint8_t*, size_t, int*, int*);
    using FreeFn = void (*)(void*);
    static DecFn dec = nullptr;
    static FreeFn fre = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void* h = dlopen("libwebp.so.7", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libwebp.so", RTLD_NOW | RTLD_LOCAL);
        if (h) { dec = (DecFn) dlsym(h, "WebPDecodeRGBA"); fre = (FreeFn) dlsym(h, "WebPFree"); }
    }
    if (!dec || !fre) { err = "cannot decode a WebP picture: libwebp is not installed"; return false; }
    int w = 0, h = 0;
    uint8_t* p = dec(data, n, &w, &h);
    if (!p || w < 1 || h < 1) { if (p) fre(p); err = "cannot decode the WebP picture"; return false; }
    out.w = w; out.h = h; out.c = ch;
    out.px.resize((size_t) w * h * ch);
    for (size_t i = 0; i < (size_t) w * h; ++i)
        for (int c = 0; c < ch; ++c) out.px[i * ch + c] = p[i * 4 + c];
    fre(p);
    return true;
}

bool decode(const uint8_t* data, size_t n, int ch, Img& out, std::string& err) {
    if (n == 0 || n > 0x7fffffffu) { err = "the picture is empty or too large"; return false; }
    if (n > 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0) return decode_webp(data, n, ch, out, err);
    int w = 0, h = 0, c = 0;
    unsigned char* p = stbi_load_from_memory(data, (int) n, &w, &h, &c, ch);
    if (!p) {
        const bool heif = n > 12 && std::memcmp(data + 4, "ftyp", 4) == 0;
        err = heif ? std::string("HEIC / AVIF pictures are not supported (send PNG, JPEG, WebP, BMP or GIF)")
                   : std::string("cannot decode the picture (PNG, JPEG, WebP, BMP, GIF): ") + stbi_failure_reason();
        return false;
    }
    if (w < 1 || h < 1) { stbi_image_free(p); err = "the picture has no pixels"; return false; }
    out.w = w; out.h = h; out.c = ch;
    out.px.assign(p, p + (size_t) w * h * ch);
    stbi_image_free(p);
    return true;
}

// bilinear resize of an RGB picture (Inkling's processor: centres, edge clamp, rounded to bytes)
void resize_bilinear(const Img& s, Img& d, int nw, int nh) {
    d.w = nw; d.h = nh; d.c = 3;
    d.px.assign((size_t) nw * nh * 3, 0);
    for (int y = 0; y < nh; ++y) {
        const float fy = (y + 0.5f) * ((float) s.h / nh) - 0.5f;
        const int y0 = std::max(0, std::min(s.h - 1, (int) std::floor(fy)));
        const int y1 = std::min(s.h - 1, y0 + 1);
        const float wy = std::max(0.f, std::min(1.f, fy - y0));
        for (int x = 0; x < nw; ++x) {
            const float fx = (x + 0.5f) * ((float) s.w / nw) - 0.5f;
            const int x0 = std::max(0, std::min(s.w - 1, (int) std::floor(fx)));
            const int x1 = std::min(s.w - 1, x0 + 1);
            const float wx = std::max(0.f, std::min(1.f, fx - x0));
            for (int c = 0; c < 3; ++c) {
                const float v00 = s.px[((size_t) y0 * s.w + x0) * 3 + c], v01 = s.px[((size_t) y0 * s.w + x1) * 3 + c];
                const float v10 = s.px[((size_t) y1 * s.w + x0) * 3 + c], v11 = s.px[((size_t) y1 * s.w + x1) * 3 + c];
                const float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                d.px[((size_t) y * nw + x) * 3 + c] = (uint8_t) std::max(0.f, std::min(255.f, std::round(v)));
            }
        }
    }
}

// Qwen: Pillow-exact bicubic resize (port of llama.cpp's mtmd-image resize_pillow; Pillow: HPND, llama.cpp: MIT)
constexpr int PREC_BITS = 32 - 8 - 2;
double bicubic(double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}
double lanczos3(double x) {
    if (x < 0.0) x = -x;
    if (x == 0.0) return 1.0;
    if (x >= 3.0) return 0.0;
    constexpr double pi = 3.14159265358979323846;
    const double px = pi * x;
    return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
}
uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t) v; }
int precompute(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights, bool use_lanczos = false) {
    double filterscale, scale;
    filterscale = scale = (double) in_size / out_size;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = (use_lanczos ? 3.0 : 2.0) * filterscale;
    const int ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> pre((size_t) out_size * ksize);
    bounds.resize((size_t) out_size * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x = 0;
        for (; x < xmax; ++x) {
            const double arg = (x + xmin - center + 0.5) * ss;
            const double w = use_lanczos ? lanczos3(arg) : bicubic(arg);
            pre[(size_t) xx * ksize + x] = w; ww += w;
        }
        for (x = 0; x < xmax; ++x) if (ww != 0.0) pre[(size_t) xx * ksize + x] /= ww;
        for (; x < ksize; ++x) pre[(size_t) xx * ksize + x] = 0;
        bounds[(size_t) xx * 2] = xmin;
        bounds[(size_t) xx * 2 + 1] = xmax;
    }
    weights.resize((size_t) out_size * ksize);
    const double fxp = std::ldexp(1.0, PREC_BITS);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (int32_t) (pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
    return ksize;
}
void resize_pillow(const Img& img, Img& dst, int tw, int th, bool use_lanczos) {
    const bool nh = tw != img.w, nv = th != img.h;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = 0, kv = 0;
    if (nh) kh = precompute(img.w, tw, bh, wh, use_lanczos);
    if (nv) kv = precompute(img.h, th, bv, wv, use_lanczos);
    std::vector<uint8_t> cur = img.px;
    int cw = img.w;
    if (nh) {
        std::vector<uint8_t> out((size_t) tw * img.h * 3);
        for (int yy = 0; yy < img.h; ++yy) {
            const uint8_t* row = cur.data() + (size_t) yy * cw * 3;
            for (int xx = 0; xx < tw; ++xx) {
                const int xmin = bh[(size_t) xx * 2], xcnt = bh[(size_t) xx * 2 + 1];
                const int32_t* k = &wh[(size_t) xx * kh];
                const uint8_t* p = row + (size_t) xmin * 3;
                int32_t s0 = 1 << (PREC_BITS - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < xcnt; ++x) { s0 += p[0] * k[x]; s1 += p[1] * k[x]; s2 += p[2] * k[x]; p += 3; }
                uint8_t* o = &out[((size_t) yy * tw + xx) * 3];
                o[0] = clip8(s0 >> PREC_BITS); o[1] = clip8(s1 >> PREC_BITS); o[2] = clip8(s2 >> PREC_BITS);
            }
        }
        cur.swap(out);
        cw = tw;
    }
    if (nv) {
        const size_t re = (size_t) cw * 3;
        std::vector<uint8_t> out(re * th);
        std::vector<int32_t> acc(re);
        for (int yy = 0; yy < th; ++yy) {
            const int ymin = bv[(size_t) yy * 2], ycnt = bv[(size_t) yy * 2 + 1];
            const int32_t* k = &wv[(size_t) yy * kv];
            std::fill(acc.begin(), acc.end(), 1 << (PREC_BITS - 1));
            for (int y = 0; y < ycnt; ++y) {
                const uint8_t* r = cur.data() + (size_t) (ymin + y) * re;
                for (size_t i = 0; i < re; ++i) acc[i] += r[i] * k[y];
            }
            for (size_t i = 0; i < re; ++i) out[(size_t) yy * re + i] = clip8(acc[i] >> PREC_BITS);
        }
        cur.swap(out);
    }
    dst.w = tw; dst.h = th; dst.c = 3;
    dst.px.swap(cur);
}
void resize_bicubic(const Img& img, Img& dst, int tw, int th) { resize_pillow(img, dst, tw, th, false); }
void resize_lanczos(const Img& img, Img& dst, int tw, int th) { resize_pillow(img, dst, tw, th, true); }

}  // namespace

// ---------------------------------------------------------------- the tower
struct VisionTower::Impl {
    Kind kind = QWEN;
    int D = 0, H = 0, HD = 0, F = 0, L = 0, P = 0, K0 = 0, G = 0, O = 0, Hid = 0;
    float eps = 1e-6f, theta = 10000.f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    int min_tokens = 8, max_tokens = 1024;
    bool ok = false;
    // host weights: big matrices fp16 (pinned), small parameters fp32 (pinned)
    __half* hw = nullptr; size_t hw_n = 0;
    size_t lsz = 0;                       // halfs per layer: qkv [3D][D], o [D][D], up [F][D], down [D][F]
    size_t m0_off = 0, m2_off = 0;        // merger matrices [Hid][4D], [O][Hid]
    float* hs = nullptr; size_t hs_n = 0;
    size_t ssz = 0;                       // floats per layer: ln1 w b, ln2 w b, qkv_b [3D], o_b, up_b [F], down_b, ls1, ls2
    size_t g_patch = 0, g_patch_b = 0, g_pos = 0, g_cls = 0, g_pre_w = 0, g_pre_b = 0, g_post_w = 0, g_post_b = 0, g_m0b = 0, g_m2b = 0;
    bool has_patch_b = false, has_cls = false, has_ls = false, has_pre = false, has_post = false, has_mb = false;
    Gguf gl_gg;                           // GLIMMER: kept open for layer-by-layer streaming (zero permanent pinned RAM for big weights!)
    cublasHandle_t cub[8] = {};

    ~Impl() {
        for (int d = 0; d < 8; ++d) if (cub[d]) { cudaSetDevice(d); cublasDestroy(cub[d]); }
        if (hw) cudaFreeHost(hw);
        if (hs) cudaFreeHost(hs);
    }
    // layer offsets in hs
    size_t L_ln1w(int l) const { return (size_t) l * ssz; }
    size_t L_ln1b(int l) const { return L_ln1w(l) + D; }
    size_t L_ln2w(int l) const { return L_ln1w(l) + 2 * D; }
    size_t L_ln2b(int l) const { return L_ln1w(l) + 3 * D; }
    size_t L_qkvb(int l) const { return L_ln1w(l) + 4 * D; }
    size_t L_ob(int l) const { return L_ln1w(l) + 7 * D; }
    size_t L_upb(int l) const { return L_ln1w(l) + 8 * D; }
    size_t L_downb(int l) const { return L_ln1w(l) + 8 * D + F; }
    size_t L_ls1(int l) const { return L_ln1w(l) + 9 * D + F; }
    size_t L_ls2(int l) const { return L_ln1w(l) + 10 * D + F; }

    void layout(size_t extra_small) {
        lsz = (size_t) 3 * D * D + (size_t) D * D + (size_t) F * D + (size_t) D * F;
        m0_off = lsz * L;
        m2_off = m0_off + (size_t) Hid * 4 * D;
        hw_n = m2_off + (size_t) O * Hid;
        ssz = (size_t) 11 * D + F;
        size_t o = ssz * L;
        g_patch = o; o += (size_t) D * K0;
        g_patch_b = o; o += D;
        g_pos = o; o += (size_t) G * G * D;
        g_cls = o; o += D;
        g_pre_w = o; o += D; g_pre_b = o; o += D;
        g_post_w = o; o += D; g_post_b = o; o += D;
        g_m0b = o; o += Hid; g_m2b = o; o += O;
        hs_n = o + extra_small;
        if (cudaHostAlloc(&hw, hw_n * 2, cudaHostAllocPortable) != cudaSuccess) { hw = nullptr; throw std::runtime_error("vision: no pinned memory for the weights"); }
        if (cudaHostAlloc(&hs, hs_n * 4, cudaHostAllocPortable) != cudaSuccess) { hs = nullptr; throw std::runtime_error("vision: no pinned memory"); }
        std::memset(hs, 0, hs_n * 4);
    }
    // fp32 values -> fp16 at dst (overflow is an error)
    static void to_half(const float* src, size_t n, __half* dst) {
        for (size_t i = 0; i < n; ++i) {
            if (!(std::fabs(src[i]) < 65504.f)) throw std::runtime_error("vision: a weight does not fit fp16");
            dst[i] = __float2half_rn(src[i]);
        }
    }

    // ---- loaders: a tensor as fp32
    bool load_inkling(const std::string& path, std::string& err) {
        Pack pk;
        if (!pk.open(path, err)) return false;
        const Json& m = pk.manifest();
        if (!m.has("vision_config")) { err = path + " is not a vision shard (no vision_config)"; return false; }
        const Json& vc = m["vision_config"];
        auto gi = [&](const char* k, int d) { return vc.has(k) ? (int) vc[k].i64() : d; };
        kind = INKLING;
        D = gi("hidden_size", 1024); L = gi("num_hidden_layers", 23); H = gi("num_attention_heads", 16);
        P = gi("native_patch_size", 20); G = gi("posemb_grid_size", 32); Hid = gi("projection_hidden_dim", 4096);
        O = gi("text_hidden_size", 2304);
        F = (int) (D * (vc.has("mlp_ratio") ? vc["mlp_ratio"].num() : 4.0));
        eps = vc.has("layer_norm_eps") ? (float) vc["layer_norm_eps"].num() : 1e-5f;
        if (gi("adapter_merge_size", 2) != 2) { err = "vision: merge size other than 2"; return false; }
        HD = D / H; K0 = 3 * P * P; theta = 10000.f;
        for (int c = 0; c < 3; ++c) { mean[c] = 0.5f; stdv[c] = 0.5f; }
        min_tokens = 1;
        if (max_tokens <= 0) max_tokens = 1024;
        layout(0);
        auto rd = [&](const std::string& name, std::vector<float>& out, size_t expect) {
            const TensorInfo* t = pk.find(name);
            if (!t) throw std::runtime_error("vision shard lacks " + name);
            std::vector<uint8_t> raw;
            std::string e;
            if (!pk.read_tensor(*t, raw, e)) throw std::runtime_error(e);
            const size_t n = (size_t) t->numel();
            if (expect && n != expect) throw std::runtime_error("vision: unexpected size of " + name);
            out.resize(n);
            if (t->fmt == WFmt::BF16) for (size_t i = 0; i < n; ++i) out[i] = bf16f(((const uint16_t*) raw.data())[i]);
            else if (t->fmt == WFmt::F16) for (size_t i = 0; i < n; ++i) out[i] = __half2float(((const __half*) raw.data())[i]);
            else if (t->fmt == WFmt::F32) std::memcpy(out.data(), raw.data(), n * 4);
            else throw std::runtime_error("vision: unsupported dtype of " + name);
        };
        try {
            std::vector<float> a, b;
            const std::string E = "model.visual.backbone.embeddings.";
            rd(E + "patch_embedding.weight", a, (size_t) D * K0); std::memcpy(hs + g_patch, a.data(), a.size() * 4);
            rd(E + "position_embedding", a, (size_t) G * G * D); std::memcpy(hs + g_pos, a.data(), a.size() * 4);
            rd(E + "class_embedding", a, D); rd(E + "cls_position_embedding", b, D);
            for (int i = 0; i < D; ++i) hs[g_cls + i] = a[i] + b[i];
            rd("model.visual.backbone.ln_pre.weight", a, D); std::memcpy(hs + g_pre_w, a.data(), D * 4);
            rd("model.visual.backbone.ln_pre.bias", a, D); std::memcpy(hs + g_pre_b, a.data(), D * 4);
            has_cls = has_ls = has_pre = true;
            for (int l = 0; l < L; ++l) {
                const std::string p = "model.visual.backbone.layers." + std::to_string(l) + ".";
                __half* W = hw + (size_t) l * lsz;
                const char* qkv[3] = {"q_proj", "k_proj", "v_proj"};
                for (int k = 0; k < 3; ++k) {
                    rd(p + "self_attn." + qkv[k] + ".weight", a, (size_t) D * D); to_half(a.data(), a.size(), W + (size_t) k * D * D);
                    rd(p + "self_attn." + qkv[k] + ".bias", a, D); std::memcpy(hs + L_qkvb(l) + (size_t) k * D, a.data(), D * 4);
                }
                rd(p + "self_attn.out_proj.weight", a, (size_t) D * D); to_half(a.data(), a.size(), W + (size_t) 3 * D * D);
                rd(p + "self_attn.out_proj.bias", a, D); std::memcpy(hs + L_ob(l), a.data(), D * 4);
                rd(p + "mlp.c_fc.weight", a, (size_t) F * D); to_half(a.data(), a.size(), W + (size_t) 4 * D * D);
                rd(p + "mlp.c_fc.bias", a, F); std::memcpy(hs + L_upb(l), a.data(), F * 4);
                rd(p + "mlp.c_proj.weight", a, (size_t) D * F); to_half(a.data(), a.size(), W + (size_t) 4 * D * D + (size_t) F * D);
                rd(p + "mlp.c_proj.bias", a, D); std::memcpy(hs + L_downb(l), a.data(), D * 4);
                rd(p + "ln_1.weight", a, D); std::memcpy(hs + L_ln1w(l), a.data(), D * 4);
                rd(p + "ln_1.bias", a, D); std::memcpy(hs + L_ln1b(l), a.data(), D * 4);
                rd(p + "ln_2.weight", a, D); std::memcpy(hs + L_ln2w(l), a.data(), D * 4);
                rd(p + "ln_2.bias", a, D); std::memcpy(hs + L_ln2b(l), a.data(), D * 4);
                rd(p + "ls_1.gamma", a, D); std::memcpy(hs + L_ls1(l), a.data(), D * 4);
                rd(p + "ls_2.gamma", a, D); std::memcpy(hs + L_ls2(l), a.data(), D * 4);
            }
            rd("model.visual.proj_in.weight", a, (size_t) Hid * 4 * D); to_half(a.data(), a.size(), hw + m0_off);
            rd("model.visual.proj_out.weight", a, (size_t) O * Hid); to_half(a.data(), a.size(), hw + m2_off);
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    }

    // Dequantize a GGUF tensor (F32 / F16 / BF16 / Q8_0 / Q4_1) directly into fp16 or fp32
    static void deq_tensor_f32(const Gguf& gg, const std::string& name, std::vector<float>& out, size_t expect) {
        const GgufTensor* t = gg.tensor(name);
        if (!t) throw std::runtime_error("mmproj lacks " + name);
        size_t n = 1;
        for (int64_t d : t->ne) n *= (size_t) d;
        if (expect && n != expect) throw std::runtime_error("vision: unexpected size of " + name);
        std::vector<uint8_t> raw(t->nbytes);
        std::string e;
        if (!gg.read(*t, 0, t->nbytes, raw.data(), e)) throw std::runtime_error(e);
        out.resize(n);
        if (t->type == GT_F32) {
            std::memcpy(out.data(), raw.data(), n * 4);
        } else if (t->type == GT_BF16) {
            const uint16_t* p = (const uint16_t*) raw.data();
            for (size_t i = 0; i < n; ++i) out[i] = bf16f(p[i]);
        } else if (t->type == GT_F16) {
            const __half* p = (const __half*) raw.data();
            for (size_t i = 0; i < n; ++i) out[i] = __half2float(p[i]);
        } else if (t->type == GT_Q8_0) {
            const size_t nb = n / 32;
            par_for((int) nb, 4, [&](int b) {
                const uint8_t* B = raw.data() + (size_t) b * 34;
                const float d = __half2float(*(const __half*) B);
                const int8_t* q = (const int8_t*) (B + 2);
                float* dst = out.data() + (size_t) b * 32;
                for (int i = 0; i < 32; ++i) dst[i] = d * (float) q[i];
            });
        } else if (t->type == GT_Q4_1) {
            const size_t nb = n / 32;
            par_for((int) nb, 4, [&](int b) {
                const uint8_t* B = raw.data() + (size_t) b * 20;
                const float d = __half2float(*(const __half*) B);
                const float m = __half2float(*(const __half*) (B + 2));
                const uint8_t* q = B + 4;
                float* dst = out.data() + (size_t) b * 32;
                for (int i = 0; i < 16; ++i) {
                    dst[i]      = d * (float) (q[i] & 0x0F) + m;
                    dst[i + 16] = d * (float) (q[i] >> 4)   + m;
                }
            });
        } else {
            throw std::runtime_error("vision: unsupported tensor type " + std::string(ggml_type_name(t->type)) + " of " + name);
        }
    }
    static void deq_tensor_f16(const Gguf& gg, const std::string& name, __half* dst, size_t expect) {
        const GgufTensor* t = gg.tensor(name);
        if (!t) throw std::runtime_error("mmproj lacks " + name);
        size_t n = 1;
        for (int64_t d : t->ne) n *= (size_t) d;
        if (expect && n != expect) throw std::runtime_error("vision: unexpected size of " + name);
        std::vector<uint8_t> raw(t->nbytes);
        std::string e;
        if (!gg.read(*t, 0, t->nbytes, raw.data(), e)) throw std::runtime_error(e);
        if (t->type == GT_F16) {
            std::memcpy(dst, raw.data(), n * 2);
        } else if (t->type == GT_BF16) {
            const uint16_t* p = (const uint16_t*) raw.data();
            par_for((int) (n / 1024 + 1), 4, [&](int c) {
                const size_t lo = (size_t) c * 1024, hi = std::min(n, lo + 1024);
                for (size_t i = lo; i < hi; ++i) dst[i] = __float2half_rn(bf16f(p[i]));
            });
        } else if (t->type == GT_F32) {
            const float* p = (const float*) raw.data();
            for (size_t i = 0; i < n; ++i) dst[i] = __float2half_rn(p[i]);
        } else if (t->type == GT_Q8_0) {
            const size_t nb = n / 32;
            par_for((int) nb, 4, [&](int b) {
                const uint8_t* B = raw.data() + (size_t) b * 34;
                const float d = __half2float(*(const __half*) B);
                const int8_t* q = (const int8_t*) (B + 2);
                __half* o = dst + (size_t) b * 32;
                for (int i = 0; i < 32; ++i) o[i] = __float2half_rn(d * (float) q[i]);
            });
        } else if (t->type == GT_Q4_1) {
            const size_t nb = n / 32;
            par_for((int) nb, 4, [&](int b) {
                const uint8_t* B = raw.data() + (size_t) b * 20;
                const float d = __half2float(*(const __half*) B);
                const float m = __half2float(*(const __half*) (B + 2));
                const uint8_t* q = B + 4;
                __half* o = dst + (size_t) b * 32;
                for (int i = 0; i < 16; ++i) {
                    o[i]      = __float2half_rn(d * (float) (q[i] & 0x0F) + m);
                    o[i + 16] = __float2half_rn(d * (float) (q[i] >> 4)   + m);
                }
            });
        } else {
            throw std::runtime_error("vision: unsupported tensor type " + std::string(ggml_type_name(t->type)) + " of " + name);
        }
    }

    bool load_glimmer(const std::string& path, std::string& err) {
        if (!gl_gg.open(path, err)) return false;
        kind = GLIMMER;
        L = (int) gl_gg.get_int("clip.vision.block_count", 50);
        D = (int) gl_gg.get_int("clip.vision.embedding_length", 1536);
        H = (int) gl_gg.get_int("clip.vision.attention.head_count", 16);
        F = (int) gl_gg.get_int("clip.vision.feed_forward_length", 8960);
        P = (int) gl_gg.get_int("clip.vision.patch_size", 14);
        O = (int) gl_gg.get_int("clip.vision.projection_dim", 6656);
        eps = (float) gl_gg.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
        HD = D / H; K0 = 3 * P * P; theta = 10000.f;
        if (const GgufValue* v = gl_gg.get("clip.vision.image_mean"); v && v->af.size() == 3) for (int c = 0; c < 3; ++c) mean[c] = (float) v->af[c];
        if (const GgufValue* v = gl_gg.get("clip.vision.image_std"); v && v->af.size() == 3) for (int c = 0; c < 3; ++c) stdv[c] = (float) v->af[c];
        const GgufTensor* pt = gl_gg.tensor("v.position_embd.weight");
        const GgufTensor* m0t = gl_gg.tensor("mm.0.weight");
        if (!pt || !m0t) { err = "vision: glimmer mmproj lacks position table or mm.0"; return false; }
        G = (int) std::lround(std::sqrt((double) pt->ne[1]));
        Hid = (int) m0t->ne[1];
        min_tokens = 1;
        if (max_tokens <= 0) max_tokens = 1024;
        // Allocate ONLY small fp32 parameters in pinned RAM (~12 MB); big weights stream layer-by-layer during encode()!
        lsz = (size_t) 3 * D * D + (size_t) D * D + (size_t) F * D + (size_t) D * F;
        ssz = (size_t) 11 * D + F;
        size_t o = ssz * L;
        g_patch = o; o += (size_t) D * K0;
        g_patch_b = o; o += D;
        g_pos = o; o += (size_t) G * G * D;
        g_cls = o; o += D;
        g_pre_w = o; o += D; g_pre_b = o; o += D;
        g_post_w = o; o += D; g_post_b = o; o += D;
        g_m0b = o; o += Hid; g_m2b = o; o += O;
        hs_n = o;
        if (cudaHostAlloc(&hs, hs_n * 4, cudaHostAllocPortable) != cudaSuccess) { hs = nullptr; throw std::runtime_error("vision: no pinned memory"); }
        std::memset(hs, 0, hs_n * 4);
        has_pre = gl_gg.tensor("v.pre_ln.weight") != nullptr;
        has_post = gl_gg.tensor("v.post_ln.weight") != nullptr;
        has_patch_b = gl_gg.tensor("v.patch_embd.bias") != nullptr;
        try {
            std::vector<float> a, b;
            deq_tensor_f32(gl_gg, "v.patch_embd.weight", a, (size_t) D * K0);
            if (gl_gg.tensor("v.patch_embd.weight.1")) {
                deq_tensor_f32(gl_gg, "v.patch_embd.weight.1", b, (size_t) D * K0);
                for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
            }
            std::memcpy(hs + g_patch, a.data(), a.size() * 4);
            if (has_patch_b) { deq_tensor_f32(gl_gg, "v.patch_embd.bias", a, D); std::memcpy(hs + g_patch_b, a.data(), D * 4); }
            deq_tensor_f32(gl_gg, "v.position_embd.weight", a, (size_t) G * G * D); std::memcpy(hs + g_pos, a.data(), a.size() * 4);
            if (has_pre) {
                deq_tensor_f32(gl_gg, "v.pre_ln.weight", a, D); std::memcpy(hs + g_pre_w, a.data(), D * 4);
                deq_tensor_f32(gl_gg, "v.pre_ln.bias",   a, D); std::memcpy(hs + g_pre_b, a.data(), D * 4);
            }
            if (has_post) {
                deq_tensor_f32(gl_gg, "v.post_ln.weight", a, D); std::memcpy(hs + g_post_w, a.data(), D * 4);
                deq_tensor_f32(gl_gg, "v.post_ln.bias",   a, D); std::memcpy(hs + g_post_b, a.data(), D * 4);
            }
            for (int l = 0; l < L; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                deq_tensor_f32(gl_gg, p + "attn_q.bias",    a, D); std::memcpy(hs + L_qkvb(l) + 0 * D, a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "attn_k.bias",    a, D); std::memcpy(hs + L_qkvb(l) + 1 * D, a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "attn_v.bias",    a, D); std::memcpy(hs + L_qkvb(l) + 2 * D, a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "attn_out.bias",  a, D); std::memcpy(hs + L_ob(l), a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "ffn_up.bias",    a, F); std::memcpy(hs + L_upb(l), a.data(), F * 4);
                deq_tensor_f32(gl_gg, p + "ffn_down.bias",  a, D); std::memcpy(hs + L_downb(l), a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "ln1.weight",     a, D); std::memcpy(hs + L_ln1w(l), a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "ln1.bias",       a, D); std::memcpy(hs + L_ln1b(l), a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "ln2.weight",     a, D); std::memcpy(hs + L_ln2w(l), a.data(), D * 4);
                deq_tensor_f32(gl_gg, p + "ln2.bias",       a, D); std::memcpy(hs + L_ln2b(l), a.data(), D * 4);
            }
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    }

    bool load_qwen(const std::string& path, std::string& err) {
        Gguf gg;
        if (!gg.open(path, err)) return false;
        if (gg.get_str("general.architecture") != "clip") { err = path + " is not an mmproj file"; return false; }
        const std::string ptype = !gg.get_str("clip.vision.projector_type").empty() ? gg.get_str("clip.vision.projector_type") : gg.get_str("clip.projector_type");
        if (ptype == "muse-glimmer-1.5" || ptype == "muse-glimmer") return load_glimmer(path, err);
        if (ptype != "qwen3vl_merger") { err = "vision: projector " + ptype + " is not supported (qwen3vl_merger / muse-glimmer-1.5)"; return false; }
        kind = QWEN;
        L = (int) gg.get_int("clip.vision.block_count", 0); D = (int) gg.get_int("clip.vision.embedding_length", 0);
        H = (int) gg.get_int("clip.vision.attention.head_count", 0); F = (int) gg.get_int("clip.vision.feed_forward_length", 0);
        P = (int) gg.get_int("clip.vision.patch_size", 0); O = (int) gg.get_int("clip.vision.projection_dim", 0);
        eps = (float) gg.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
        if ((int) gg.get_int("clip.vision.spatial_merge_size", 2) != 2) { err = "vision: merge size other than 2"; return false; }
        if (!L || !D || !H || !F || !P || !O || D % H || (D / H) % 4) { err = "vision: unexpected mmproj geometry"; return false; }
        for (const char* k : {"v.pre_ln.weight", "v.blk.0.ffn_gate.weight", "v.deepstack.0.fc1.weight"}) {
            bool found = gg.tensor(k) != nullptr;
            if (std::string(k) == "v.deepstack.0.fc1.weight") for (int l = 0; l < L && !found; ++l) found = gg.tensor("v.deepstack." + std::to_string(l) + ".fc1.weight") != nullptr;
            if (found) { err = std::string("vision: this mmproj has ") + k + " (not supported)"; return false; }
        }
        if (const GgufValue* v = gg.get("clip.vision.image_mean"); v && v->af.size() == 3) for (int c = 0; c < 3; ++c) mean[c] = (float) v->af[c];
        if (const GgufValue* v = gg.get("clip.vision.image_std"); v && v->af.size() == 3) for (int c = 0; c < 3; ++c) stdv[c] = (float) v->af[c];
        HD = D / H; K0 = 3 * P * P; theta = 10000.f;
        const GgufTensor* pt = gg.tensor("v.position_embd.weight");
        const GgufTensor* m0t = gg.tensor("mm.0.weight");
        if (!pt || !m0t) { err = "vision: mmproj lacks its position table or merger"; return false; }
        G = (int) std::lround(std::sqrt((double) pt->ne[1]));
        Hid = (int) m0t->ne[1];
        min_tokens = 8;
        if (max_tokens <= 0) max_tokens = 1024;
        layout(0);
        auto rd = [&](const std::string& name, std::vector<float>& out, size_t expect) {
            const GgufTensor* t = gg.tensor(name);
            if (!t) throw std::runtime_error("mmproj lacks " + name);
            size_t n = 1;
            for (int64_t d : t->ne) n *= (size_t) d;
            if (expect && n != expect) throw std::runtime_error("vision: unexpected size of " + name);
            std::vector<uint8_t> raw(t->nbytes);
            std::string e;
            if (!gg.read(*t, 0, t->nbytes, raw.data(), e)) throw std::runtime_error(e);
            out.resize(n);
            if (t->type == GT_BF16) for (size_t i = 0; i < n; ++i) out[i] = bf16f(((const uint16_t*) raw.data())[i]);
            else if (t->type == GT_F16) for (size_t i = 0; i < n; ++i) out[i] = __half2float(((const __half*) raw.data())[i]);
            else if (t->type == GT_F32) std::memcpy(out.data(), raw.data(), n * 4);
            else throw std::runtime_error("vision: unsupported tensor type of " + name);
        };
        try {
            std::vector<float> a, b;
            rd("v.patch_embd.weight", a, (size_t) D * K0);
            if (gg.tensor("v.patch_embd.weight.1")) { rd("v.patch_embd.weight.1", b, (size_t) D * K0); for (size_t i = 0; i < a.size(); ++i) a[i] += b[i]; }
            std::memcpy(hs + g_patch, a.data(), a.size() * 4);
            rd("v.patch_embd.bias", a, D); std::memcpy(hs + g_patch_b, a.data(), D * 4);
            rd("v.position_embd.weight", a, (size_t) G * G * D); std::memcpy(hs + g_pos, a.data(), a.size() * 4);
            rd("v.post_ln.weight", a, D); std::memcpy(hs + g_post_w, a.data(), D * 4);
            rd("v.post_ln.bias", a, D); std::memcpy(hs + g_post_b, a.data(), D * 4);
            rd("mm.0.bias", a, Hid); std::memcpy(hs + g_m0b, a.data(), Hid * 4);
            rd("mm.2.bias", a, O); std::memcpy(hs + g_m2b, a.data(), O * 4);
            has_patch_b = has_post = has_mb = true;
            for (int l = 0; l < L; ++l) {
                const std::string p = "v.blk." + std::to_string(l) + ".";
                __half* W = hw + (size_t) l * lsz;
                rd(p + "attn_qkv.weight", a, (size_t) 3 * D * D); to_half(a.data(), a.size(), W);
                rd(p + "attn_qkv.bias", a, (size_t) 3 * D); std::memcpy(hs + L_qkvb(l), a.data(), (size_t) 3 * D * 4);
                rd(p + "attn_out.weight", a, (size_t) D * D); to_half(a.data(), a.size(), W + (size_t) 3 * D * D);
                rd(p + "attn_out.bias", a, D); std::memcpy(hs + L_ob(l), a.data(), D * 4);
                rd(p + "ffn_up.weight", a, (size_t) F * D); to_half(a.data(), a.size(), W + (size_t) 4 * D * D);
                rd(p + "ffn_up.bias", a, F); std::memcpy(hs + L_upb(l), a.data(), F * 4);
                rd(p + "ffn_down.weight", a, (size_t) D * F); to_half(a.data(), a.size(), W + (size_t) 4 * D * D + (size_t) F * D);
                rd(p + "ffn_down.bias", a, D); std::memcpy(hs + L_downb(l), a.data(), D * 4);
                rd(p + "ln1.weight", a, D); std::memcpy(hs + L_ln1w(l), a.data(), D * 4);
                rd(p + "ln1.bias", a, D); std::memcpy(hs + L_ln1b(l), a.data(), D * 4);
                rd(p + "ln2.weight", a, D); std::memcpy(hs + L_ln2w(l), a.data(), D * 4);
                rd(p + "ln2.bias", a, D); std::memcpy(hs + L_ln2b(l), a.data(), D * 4);
            }
            rd("mm.0.weight", a, (size_t) Hid * 4 * D); to_half(a.data(), a.size(), hw + m0_off);
            rd("mm.2.weight", a, (size_t) O * Hid); to_half(a.data(), a.size(), hw + m2_off);
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    }

    // ---- preparation
    bool prepare(const uint8_t* data, size_t n, VisionInput& in, std::string& err) const {
        Img img;
        if (kind == GLIMMER) {
            if (!decode(data, n, 3, img, err)) return false;
            in.src_w = img.w; in.src_h = img.h;
            const int patch_hw = 2 * P; // 28
            double i_nph = (double) img.h / patch_hw;
            double i_npw = (double) img.w / patch_hw;
            const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
            if (i_nph * i_npw > (double) max_tokens) {
                i_nph = std::sqrt((double) max_tokens / ratio);
                i_npw = i_nph * ratio;
            }
            const int hs2[2] = {(int) std::floor(i_nph), (int) std::ceil(i_nph)};
            const int ws2[2] = {(int) std::floor(i_npw), (int) std::ceil(i_npw)};
            const double target_ar = (double) img.h / (double) img.w;
            int best_h = -1, best_w = -1; double best_d = 0.0;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const int nph = hs2[a], npw = ws2[b];
                    if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
                    const double d = std::fabs((double) nph / (double) npw - target_ar);
                    if (best_h < 0 || d < best_d || (d == best_d && nph * npw > best_h * best_w)) {
                        best_h = nph; best_w = npw; best_d = d;
                    }
                }
            if (best_h < 0) { best_h = std::max(1, (int) std::lround(i_nph)); best_w = std::max(1, (int) std::lround(i_npw)); }
            const int tw = best_w * patch_hw, th = best_h * patch_hw;
            Img r;
            if (img.w == tw && img.h == th) r = img;
            else resize_lanczos(img, r, tw, th);
            in.nx = best_w; in.ny = best_h;
            const int pw = 2 * in.nx, ph = 2 * in.ny, N = pw * ph;
            // Store patches in sparse-window permuted order (sp_perm) directly!
            // Each patch row matches ggml_conv_2d weight layout [kw=14, kh=14, c=3] (c outer, ky middle, kx inner)
            const int win = G; // 32
            const int nwh = (ph + win - 1) / win, nww = (pw + win - 1) / win;
            in.px.assign((size_t) N * K0, 0.f);
            int dst_i = 0;
            for (int wy = 0; wy < nwh; ++wy)
                for (int wx = 0; wx < nww; ++wx)
                    for (int hh = 0; hh < win; ++hh)
                        for (int ww = 0; ww < win; ++ww) {
                            const int py = wy * win + hh, px = wx * win + ww;
                            if (py >= ph || px >= pw) continue;
                            float* row = &in.px[(size_t) dst_i++ * K0];
                            for (int c = 0; c < 3; ++c)
                                for (int ky = 0; ky < P; ++ky)
                                    for (int kx = 0; kx < P; ++kx) {
                                        const uint8_t v = r.px[((size_t) (py * P + ky) * tw + (px * P + kx)) * 3 + c];
                                        row[(size_t) c * P * P + ky * P + kx] = ((float) v / 255.f - mean[c]) / stdv[c];
                                    }
                        }
            return true;
        }
        if (kind == QWEN) {
            if (!decode(data, n, 3, img, err)) return false;
            in.src_w = img.w; in.src_h = img.h;
            const int align = 2 * P;
            const int area = align * align;
            const int min_px = min_tokens * area, max_px = max_tokens * area;
            auto rnd = [&](float x) { return (int) std::nearbyint(x / (float) align) * align; };   // Python round()
            auto cl = [&](float x) { return (int) std::ceil(x / (float) align) * align; };
            auto fl = [&](float x) { return (int) std::floor(x / (float) align) * align; };
            int wb = std::max(align, rnd((float) img.w)), hb = std::max(align, rnd((float) img.h));
            if (max_px > 0 && (long) hb * wb > max_px) {
                const float beta = std::sqrt((float) img.h * img.w / max_px);
                hb = std::max(align, fl(img.h / beta)); wb = std::max(align, fl(img.w / beta));
            } else if (min_px > 0 && (long) hb * wb < min_px) {
                const float beta = std::sqrt((float) min_px / ((float) img.h * img.w));
                hb = cl(img.h * beta); wb = cl(img.w * beta);
            }
            // resized to exactly that size, no padding (the HF processor, and llama.cpp's mtmd)
            Img r;
            if (img.w == wb && img.h == hb) r = img;
            else resize_bicubic(img, r, wb, hb);
            in.nx = wb / align; in.ny = hb / align;
            const int N = 4 * in.nx * in.ny;
            in.px.assign((size_t) N * K0, 0.f);
            for (int t = 0; t < N; ++t) {
                int py, px;
                patch_rc(t, in.nx, py, px);
                float* row = &in.px[(size_t) t * K0];
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < P; ++ky)
                        for (int kx = 0; kx < P; ++kx) {
                            const uint8_t v = r.px[((size_t) (py * P + ky) * wb + (px * P + kx)) * 3 + c];
                            row[(size_t) c * P * P + ky * P + kx] = ((float) v / 255.f - mean[c]) / stdv[c];
                        }
            }
            return true;
        }
        // Inkling: RGBA composited on the processor's 8x8 checkerboard (204 / 153)
        Img rgba;
        if (!decode(data, n, 4, rgba, err)) return false;
        in.src_w = rgba.w; in.src_h = rgba.h;
        img.w = rgba.w; img.h = rgba.h; img.c = 3;
        img.px.resize((size_t) img.w * img.h * 3);
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x) {
                const uint8_t* s = &rgba.px[((size_t) y * img.w + x) * 4];
                uint8_t* d = &img.px[((size_t) y * img.w + x) * 3];
                const int a = s[3];
                if (a == 255) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; }
                else {
                    const int bg = (((y / 8) + (x / 8)) % 2 == 0) ? 204 : 153;
                    for (int c = 0; c < 3; ++c) d[c] = (uint8_t) ((s[c] * a + bg * (255 - a) + 127) / 255);
                }
            }
        const int cell = 2 * P;
        // the processor's own limits (4096 a side, 4096^2 pixels), then our token budget
        {
            const int max_side = 4096;
            const long long max_pixels = 4096LL * 4096LL;
            double s = 1.0;
            if (img.w > max_side) s = std::min(s, (double) max_side / img.w);
            if (img.h > max_side) s = std::min(s, (double) max_side / img.h);
            if ((long long) img.w * img.h > max_pixels) s = std::min(s, std::sqrt((double) max_pixels / ((double) img.w * img.h)));
            auto toks = [&](int w, int h) { return (long) ((w + cell - 1) / cell) * ((h + cell - 1) / cell); };
            int nw = std::max(1, (int) std::floor(img.w * s)), nh = std::max(1, (int) std::floor(img.h * s));
            if (max_tokens > 0 && toks(nw, nh) > max_tokens) {
                s = std::min(s, std::sqrt((double) max_tokens * cell * cell / ((double) img.w * img.h)));
                for (;;) {
                    nw = std::max(1, (int) std::floor(img.w * s)); nh = std::max(1, (int) std::floor(img.h * s));
                    if (toks(nw, nh) <= max_tokens) break;
                    s *= 0.98;
                }
            }
            if (nw != img.w || nh != img.h) { Img r; resize_bilinear(img, r, nw, nh); img = std::move(r); }
        }
        in.nx = std::max(1, (img.w + cell - 1) / cell);
        in.ny = std::max(1, (img.h + cell - 1) / cell);
        const float pad = (-1.0f / 255.0f - 0.5f) / 0.5f;
        const int N = 4 * in.nx * in.ny;
        in.px.assign((size_t) N * K0, pad);
        for (int t = 0; t < N; ++t) {
            int py, px;
            patch_rc(t, in.nx, py, px);
            float* row = &in.px[(size_t) t * K0];
            for (int ky = 0; ky < P; ++ky) {
                const int y = py * P + ky;
                if (y >= img.h) continue;
                for (int kx = 0; kx < P; ++kx) {
                    const int x = px * P + kx;
                    if (x >= img.w) continue;
                    for (int c = 0; c < 3; ++c) row[(ky * P + kx) * 3 + c] = ((float) img.px[((size_t) y * img.w + x) * 3 + c] / 255.f - 0.5f) / 0.5f;
                }
            }
        }
        return true;
    }

    // ---- GPU encode
    void gemm16(cublasHandle_t h, const __half* W, int N, int K, const __half* X, int M, float* Y) const {
        const float one = 1.f, zero = 0.f;
        BCK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, K, X, CUDA_R_16F, K, &zero, Y, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    void encode_glimmer(const VisionInput& in, int dev, float* out) {
        const int nx = in.nx, ny = in.ny, ntok = nx * ny, pw = 2 * nx, ph = 2 * ny, N = pw * ph;
        if (in.px.size() != (size_t) N * K0) throw std::runtime_error("vision: picture not prepared for glimmer tower");
        // Build sp_perm, inv_perm, pos_w, pos_h, window slice lengths, and combined gather[ntok*4]
        const int win = G; // 32
        const int nwh = (ph + win - 1) / win, nww = (pw + win - 1) / win;
        std::vector<int32_t> sp_perm; sp_perm.reserve(N);
        std::vector<int> sp_slens;
        for (int wy = 0; wy < nwh; ++wy)
            for (int wx = 0; wx < nww; ++wx) {
                int cnt = 0;
                for (int hh = 0; hh < win; ++hh)
                    for (int ww = 0; ww < win; ++ww) {
                        const int gy = wy * win + hh, gx = wx * win + ww;
                        if (gy < ph && gx < pw) { sp_perm.push_back(gy * pw + gx); ++cnt; }
                    }
                if (cnt > 0) sp_slens.push_back(cnt);
            }
        std::vector<int32_t> pos_w(N), pos_h(N), inv_perm(N);
        for (int i = 0; i < N; ++i) {
            const int orig = sp_perm[i];
            pos_w[i] = (orig % pw) + 1;
            pos_h[i] = (orig / pw) + 1;
            inv_perm[orig] = i;
        }
        std::vector<int32_t> gather; gather.reserve(N);
        for (int oy = 0; oy < ny; ++oy)
            for (int ox = 0; ox < nx; ++ox)
                for (int ry = 0; ry < 2; ++ry)
                    for (int rx = 0; rx < 2; ++rx)
                        gather.push_back(inv_perm[(oy * 2 + ry) * pw + (ox * 2 + rx)]);

        VCK(cudaSetDevice(dev));
        if (!cub[dev]) BCK(cublasCreate(&cub[dev]));
        cublasHandle_t cb = cub[dev];
        cudaStream_t st = nullptr, cs = nullptr;
        cudaEvent_t ready[2] = {}, freed[2] = {};
        char* arena = nullptr;
        __half* hstage[2] = {};
        auto cleanup = [&]() {
            if (st) cudaStreamSynchronize(st);
            if (cs) cudaStreamSynchronize(cs);
            for (int i = 0; i < 2; ++i) {
                if (ready[i]) cudaEventDestroy(ready[i]);
                if (freed[i]) cudaEventDestroy(freed[i]);
                if (hstage[i]) cudaFreeHost(hstage[i]);
            }
            if (arena) cudaFree(arena);
            if (st) cudaStreamDestroy(st);
            if (cs) cudaStreamDestroy(cs);
        };
        try {
            VCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            VCK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            for (int i = 0; i < 2; ++i) {
                VCK(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
                VCK(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming));
            }
            BCK(cublasSetStream(cb, st));
            const int RB = std::min(N, 2048);
            const size_t slot = std::max({lsz, (size_t) Hid * 4 * D, (size_t) Hid * Hid, (size_t) O * Hid});
            for (int i = 0; i < 2; ++i) VCK(cudaHostAlloc(&hstage[i], slot * 2, cudaHostAllocPortable));
            size_t sc_budget = (size_t) 96 << 20;
            const size_t pass = std::max({(size_t) RB * F * 4, (size_t) ntok * Hid * 6, (size_t) N * K0 * 4});
            sc_budget = std::max(sc_budget, pass);
            auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
            const size_t b_x = al((size_t) N * D * 4), b_h16 = al((size_t) N * D * 2), b_qkv = al((size_t) N * 3 * D * 4);
            const size_t b_ctx = al((size_t) N * D * 4), b_c16 = al((size_t) N * D * 2), b_up16 = al((size_t) RB * F * 2);
            const size_t b_sc = al(sc_budget), b_w = al(slot * 2), b_s = al(hs_n * 4), b_out = al((size_t) ntok * O * 4);
            const size_t b_idx = al((size_t) N * 4);
            const size_t total = b_x + b_h16 + b_qkv + b_ctx + b_c16 + b_up16 + b_sc + 2 * b_w + b_s + b_out + 3 * b_idx;
            size_t fr = 0, tot = 0;
            VCK(cudaMemGetInfo(&fr, &tot));
            if (total + ((size_t) 64 << 20) > fr)
                throw std::runtime_error("vision: not enough GPU memory for a picture of " + std::to_string(ntok) + " tokens (needs " +
                                         std::to_string(total >> 20) + " MiB, " + std::to_string(fr >> 20) + " MiB free)");
            VCK(cudaMalloc(&arena, total));
            char* q = arena;
            auto take = [&](size_t b) { char* p = q; q += b; return p; };
            float* x = (float*) take(b_x);
            __half* h16 = (__half*) take(b_h16);
            float* qkv = (float*) take(b_qkv);
            float* ctx = (float*) take(b_ctx);
            __half* c16 = (__half*) take(b_c16);
            __half* up16 = (__half*) take(b_up16);
            float* sc = (float*) take(b_sc);
            __half* wslot[2] = {(__half*) take(b_w), (__half*) take(b_w)};
            float* ds = (float*) take(b_s);
            float* dout = (float*) take(b_out);
            int32_t* d_pw = (int32_t*) take(b_idx);
            int32_t* d_ph = (int32_t*) take(b_idx);
            int32_t* d_ga = (int32_t*) take(b_idx);
            VCK(cudaMemcpyAsync(ds, hs, hs_n * 4, cudaMemcpyHostToDevice, st));
            VCK(cudaMemcpyAsync(d_pw, pos_w.data(), (size_t) N * 4, cudaMemcpyHostToDevice, st));
            VCK(cudaMemcpyAsync(d_ph, pos_h.data(), (size_t) N * 4, cudaMemcpyHostToDevice, st));
            VCK(cudaMemcpyAsync(d_ga, gather.data(), (size_t) N * 4, cudaMemcpyHostToDevice, st));

            // Load stage k (0..L-1 = ViT layers, L = mm.0, L+1 = mm.1, L+2 = mm.2) from gl_gg into hstage[s] -> wslot[s]
            auto stage_load = [&](int k) {
                if (k >= L + 3) return;
                const int s = k & 1;
                if (k >= 2) {
                    // Wait until GPU finished consuming slot s before overwriting hstage[s]
                    VCK(cudaEventSynchronize(freed[s]));
                }
                __half* Hbuf = hstage[s];
                size_t elems = 0;
                if (k < L) {
                    const std::string p = "v.blk." + std::to_string(k) + ".";
                    deq_tensor_f16(gl_gg, p + "attn_q.weight",   Hbuf + (size_t) 0 * D * D, (size_t) D * D);
                    deq_tensor_f16(gl_gg, p + "attn_k.weight",   Hbuf + (size_t) 1 * D * D, (size_t) D * D);
                    deq_tensor_f16(gl_gg, p + "attn_v.weight",   Hbuf + (size_t) 2 * D * D, (size_t) D * D);
                    deq_tensor_f16(gl_gg, p + "attn_out.weight", Hbuf + (size_t) 3 * D * D, (size_t) D * D);
                    deq_tensor_f16(gl_gg, p + "ffn_up.weight",   Hbuf + (size_t) 4 * D * D, (size_t) F * D);
                    deq_tensor_f16(gl_gg, p + "ffn_down.weight", Hbuf + (size_t) 4 * D * D + (size_t) F * D, (size_t) D * F);
                    elems = lsz;
                } else if (k == L) {
                    deq_tensor_f16(gl_gg, "mm.0.weight", Hbuf, (size_t) Hid * 4 * D);
                    elems = (size_t) Hid * 4 * D;
                } else if (k == L + 1) {
                    deq_tensor_f16(gl_gg, "mm.1.weight", Hbuf, (size_t) Hid * Hid);
                    elems = (size_t) Hid * Hid;
                } else {
                    deq_tensor_f16(gl_gg, "mm.2.weight", Hbuf, (size_t) O * Hid);
                    elems = (size_t) O * Hid;
                }
                VCK(cudaMemcpyAsync(wslot[s], Hbuf, elems * 2, cudaMemcpyHostToDevice, cs));
                VCK(cudaEventRecord(ready[s], cs));
            };
            auto use = [&](int k) { VCK(cudaStreamWaitEvent(st, ready[k & 1], 0)); return wslot[k & 1]; };
            auto done = [&](int k) { VCK(cudaEventRecord(freed[k & 1], st)); stage_load(k + 2); };

            // Patch embedding + pos emb + pre_ln
            VCK(cudaMemcpyAsync(sc, in.px.data(), (size_t) N * K0 * 4, cudaMemcpyHostToDevice, st));
            {
                const float one = 1.f, zero = 0.f;
                BCK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, N, K0, &one, ds + g_patch, K0, sc, K0, &zero, x, D));
            }
            k_patch_post_glimmer<<<N, 256, 0, st>>>(x, N, D, ds + g_pos, G, pw, ph, d_pw, d_ph);
            if (has_pre) k_layernorm<float><<<N, 256, 0, st>>>(x, D, ds + g_pre_w, ds + g_pre_b, eps, x);

            stage_load(0);
            stage_load(1);

            const size_t nND = (size_t) N * D;
            const float scale = 1.f / std::sqrt((float) HD);
            const float one = 1.f, zero = 0.f;

            for (int l = 0; l < L; ++l) {
                const __half* W = use(l);
                const __half* Wqkv = W;
                const __half* Wo = W + (size_t) 3 * D * D;
                const __half* Wup = W + (size_t) 4 * D * D;
                const __half* Wdn = Wup + (size_t) F * D;
                k_layernorm<__half><<<N, 256, 0, st>>>(x, D, ds + L_ln1w(l), ds + L_ln1b(l), eps, h16);
                gemm16(cb, Wqkv, 3 * D, D, h16, N, qkv);
                {
                    const long nn = (long) N * H * (HD / 2);
                    k_qkv_post_glimmer<<<(unsigned) ((nn + 255) / 256), 256, 0, st>>>(qkv, N, D, H, HD, ds + L_qkvb(l), d_pw, d_ph, theta);
                }
                const bool is_global = (l == L - 1) || ((l + 1) % 4 == 0);
                if (is_global) {
                    const int bq = std::min(N, (int) std::max<size_t>(1, sc_budget / ((size_t) H * N * 4)));
                    for (int q0 = 0; q0 < N; q0 += bq) {
                        const int nq = std::min(bq, N - q0);
                        BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, HD, &scale,
                                                      qkv + D, 3 * D, HD, qkv + (size_t) q0 * 3 * D, 3 * D, HD,
                                                      &zero, sc, N, (long long) N * nq, H));
                        k_softmax<<<H * nq, 256, 0, st>>>(sc, N);
                        BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, nq, N, &one,
                                                      qkv + 2 * D, 3 * D, HD, sc, N, (long long) N * nq,
                                                      &zero, ctx + (size_t) q0 * D, D, HD, H));
                    }
                } else {
                    int off = 0;
                    for (int ws : sp_slens) {
                        const int bq = std::min(ws, (int) std::max<size_t>(1, sc_budget / ((size_t) H * ws * 4)));
                        for (int q0 = 0; q0 < ws; q0 += bq) {
                            const int nq = std::min(bq, ws - q0);
                            BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, ws, nq, HD, &scale,
                                                          qkv + (size_t) off * 3 * D + D, 3 * D, HD,
                                                          qkv + (size_t) (off + q0) * 3 * D, 3 * D, HD,
                                                          &zero, sc, ws, (long long) ws * nq, H));
                            k_softmax<<<H * nq, 256, 0, st>>>(sc, ws);
                            BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, nq, ws, &one,
                                                          qkv + (size_t) off * 3 * D + 2 * D, 3 * D, HD,
                                                          sc, ws, (long long) ws * nq,
                                                          &zero, ctx + (size_t) (off + q0) * D, D, HD, H));
                        }
                        off += ws;
                    }
                }
                k_f2h<<<ew_grid(nND), 256, 0, st>>>(ctx, c16, nND);
                gemm16(cb, Wo, D, D, c16, N, ctx);
                k_resid<<<ew_grid(nND), 256, 0, st>>>(x, ctx, ds + L_ob(l), nullptr, nND, D);
                k_layernorm<__half><<<N, 256, 0, st>>>(x, D, ds + L_ln2w(l), ds + L_ln2b(l), eps, h16);
                for (int rb = 0; rb < N; rb += RB) {
                    const int nr = std::min(RB, N - rb);
                    gemm16(cb, Wup, F, D, h16 + (size_t) rb * D, nr, sc);
                    k_bias_gelu<<<ew_grid((size_t) nr * F), 256, 0, st>>>(sc, ds + L_upb(l), up16, (size_t) nr * F, F, 1);
                    gemm16(cb, Wdn, D, F, up16, nr, ctx + (size_t) rb * D);
                }
                k_resid<<<ew_grid(nND), 256, 0, st>>>(x, ctx, ds + L_downb(l), nullptr, nND, D);
                done(l);
            }

            // post_ln -> un-permute & channel-outer 2x2 pixel-shuffle -> mm.0 -> erf-GELU -> mm.1 -> erf-GELU -> mm.2
            if (has_post) k_layernorm<float><<<N, 256, 0, st>>>(x, D, ds + g_post_w, ds + g_post_b, eps, x);
            k_glimmer_pixel_shuffle<<<ntok, 256, 0, st>>>(x, d_ga, ntok, D, h16);
            float* mid = sc;
            __half* mid16 = (__half*) (sc + (size_t) ntok * Hid);
            const __half* W0 = use(L);
            gemm16(cb, W0, Hid, 4 * D, h16, ntok, mid);
            k_bias_gelu<<<ew_grid((size_t) ntok * Hid), 256, 0, st>>>(mid, nullptr, mid16, (size_t) ntok * Hid, Hid, 1);
            done(L);
            const __half* W1 = use(L + 1);
            gemm16(cb, W1, Hid, Hid, mid16, ntok, mid);
            k_bias_gelu<<<ew_grid((size_t) ntok * Hid), 256, 0, st>>>(mid, nullptr, mid16, (size_t) ntok * Hid, Hid, 1);
            done(L + 1);
            const __half* W2 = use(L + 2);
            gemm16(cb, W2, O, Hid, mid16, ntok, dout);
            done(L + 2);

            VCK(cudaMemcpyAsync(out, dout, (size_t) ntok * O * 4, cudaMemcpyDeviceToHost, st));
            VCK(cudaStreamSynchronize(st));
            VCK(cudaGetLastError());
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }

    void encode(const VisionInput& in, int dev, float* out) {
        if (kind == GLIMMER) { encode_glimmer(in, dev, out); return; }
        const int nx = in.nx, ny = in.ny, ntok = nx * ny, N = 4 * ntok, pw = 2 * nx, ph = 2 * ny;
        const int S = N + (has_cls ? 1 : 0), r0 = has_cls ? 1 : 0;
        if (in.px.size() != (size_t) N * K0) throw std::runtime_error("vision: picture not prepared for this tower");
        VCK(cudaSetDevice(dev));
        if (!cub[dev]) BCK(cublasCreate(&cub[dev]));
        cublasHandle_t cb = cub[dev];
        cudaStream_t st = nullptr, cs = nullptr;
        cudaEvent_t ready[2] = {}, freed[2] = {};
        char* arena = nullptr;
        auto cleanup = [&]() {
            if (st) cudaStreamSynchronize(st);
            if (cs) cudaStreamSynchronize(cs);
            for (int i = 0; i < 2; ++i) { if (ready[i]) cudaEventDestroy(ready[i]); if (freed[i]) cudaEventDestroy(freed[i]); }
            if (arena) cudaFree(arena);
            if (st) cudaStreamDestroy(st);
            if (cs) cudaStreamDestroy(cs);
        };
        try {
            VCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            VCK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            for (int i = 0; i < 2; ++i) {
                VCK(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
                VCK(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming));
            }
            BCK(cublasSetStream(cb, st));
            // scratch: sizes in bytes
            const int RB = std::min(S, 2048);   // MLP row block
            const size_t slot = std::max({lsz, (size_t) Hid * 4 * D, (size_t) O * Hid});
            size_t sc_budget = (size_t) 96 << 20;
            const size_t pass = std::max({(size_t) RB * F * 4, (size_t) ntok * Hid * 6, (size_t) N * K0 * 4});
            sc_budget = std::max(sc_budget, pass);
            auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
            const size_t b_x = al((size_t) S * D * 4), b_h16 = al((size_t) S * D * 2), b_qkv = al((size_t) S * 3 * D * 4);
            const size_t b_ctx = al((size_t) S * D * 4), b_c16 = al((size_t) S * D * 2), b_up16 = al((size_t) RB * F * 2);
            const size_t b_sc = al(sc_budget), b_w = al(slot * 2), b_s = al(hs_n * 4), b_out = al((size_t) ntok * O * 4);
            const size_t total = b_x + b_h16 + b_qkv + b_ctx + b_c16 + b_up16 + b_sc + 2 * b_w + b_s + b_out;
            size_t fr = 0, tot = 0;
            VCK(cudaMemGetInfo(&fr, &tot));
            if (total + ((size_t) 64 << 20) > fr)
                throw std::runtime_error("vision: not enough GPU memory for a picture of " + std::to_string(ntok) + " tokens (needs " +
                                         std::to_string(total >> 20) + " MiB, " + std::to_string(fr >> 20) + " MiB free)");
            VCK(cudaMalloc(&arena, total));
            char* q = arena;
            auto take = [&](size_t b) { char* p = q; q += b; return p; };
            float* x = (float*) take(b_x);
            __half* h16 = (__half*) take(b_h16);
            float* qkv = (float*) take(b_qkv);
            float* ctx = (float*) take(b_ctx);     // attention output, then each projection's result
            __half* c16 = (__half*) take(b_c16);
            __half* up16 = (__half*) take(b_up16);
            float* sc = (float*) take(b_sc);       // scores; also the patch rows, the MLP's fp32 rows, the merger's rows
            __half* wslot[2] = {(__half*) take(b_w), (__half*) take(b_w)};
            float* ds = (float*) take(b_s);
            float* dout = (float*) take(b_out);
            VCK(cudaMemcpyAsync(ds, hs, hs_n * 4, cudaMemcpyHostToDevice, st));
            // weight stages: layers, then the two merger matrices
            std::vector<std::pair<const __half*, size_t>> stages;
            for (int l = 0; l < L; ++l) stages.push_back({hw + (size_t) l * lsz, lsz});
            stages.push_back({hw + m0_off, (size_t) Hid * 4 * D});
            stages.push_back({hw + m2_off, (size_t) O * Hid});
            auto issue = [&](size_t k) {
                if (k >= stages.size()) return;
                const int s = (int) (k & 1);
                if (k >= 2) VCK(cudaStreamWaitEvent(cs, freed[s], 0));
                VCK(cudaMemcpyAsync(wslot[s], stages[k].first, stages[k].second * 2, cudaMemcpyHostToDevice, cs));
                VCK(cudaEventRecord(ready[s], cs));
            };
            auto use = [&](size_t k) { VCK(cudaStreamWaitEvent(st, ready[k & 1], 0)); return wslot[k & 1]; };
            auto done = [&](size_t k) { VCK(cudaEventRecord(freed[k & 1], st)); issue(k + 2); };
            issue(0); issue(1);
            // patch embedding (fp32): x[r0 + t] = px[t] . patch_w^T, + bias + position; CLS row
            VCK(cudaMemcpyAsync(sc, in.px.data(), (size_t) N * K0 * 4, cudaMemcpyHostToDevice, st));
            {
                const float one = 1.f, zero = 0.f;
                BCK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, N, K0, &one, ds + g_patch, K0, sc, K0, &zero, x + (size_t) r0 * D, D));
            }
            k_patch_post<<<N, 256, 0, st>>>(x, r0, D, has_patch_b ? ds + g_patch_b : nullptr, ds + g_pos, G, nx, pw, ph, (int) kind);
            if (has_cls) VCK(cudaMemcpyAsync(x, ds + g_cls, (size_t) D * 4, cudaMemcpyDeviceToDevice, st));
            if (has_pre) k_layernorm<float><<<S, 256, 0, st>>>(x, D, ds + g_pre_w, ds + g_pre_b, eps, x);
            const size_t nSD = (size_t) S * D;
            const float scale = 1.f / std::sqrt((float) HD);
            // attention query blocks: all heads at once, bq rows each
            int bq = (int) std::max<size_t>(1, sc_budget / ((size_t) H * S * 4));
            bq = std::min(bq, S);
            for (int l = 0; l < L; ++l) {
                const __half* W = use(l);
                const __half* Wqkv = W;
                const __half* Wo = W + (size_t) 3 * D * D;
                const __half* Wup = W + (size_t) 4 * D * D;
                const __half* Wdn = Wup + (size_t) F * D;
                k_layernorm<__half><<<S, 256, 0, st>>>(x, D, ds + L_ln1w(l), ds + L_ln1b(l), eps, h16);
                gemm16(cb, Wqkv, 3 * D, D, h16, S, qkv);
                {
                    const long n = (long) S * H * (HD / 2);
                    k_qkv_post<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(qkv, S, D, H, HD, ds + L_qkvb(l), nx, (int) kind, theta);
                }
                const float one = 1.f, zero = 0.f;
                for (int q0 = 0; q0 < S; q0 += bq) {
                    const int nq = std::min(bq, S - q0);
                    BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, S, nq, HD, &scale, qkv + D, 3 * D, HD,
                                                  qkv + (size_t) q0 * 3 * D, 3 * D, HD, &zero, sc, S, (long long) S * nq, H));
                    k_softmax<<<H * nq, 256, 0, st>>>(sc, S);
                    BCK(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, nq, S, &one, qkv + 2 * D, 3 * D, HD, sc, S,
                                                  (long long) S * nq, &zero, ctx + (size_t) q0 * D, D, HD, H));
                }
                k_f2h<<<ew_grid(nSD), 256, 0, st>>>(ctx, c16, nSD);
                gemm16(cb, Wo, D, D, c16, S, ctx);
                k_resid<<<ew_grid(nSD), 256, 0, st>>>(x, ctx, ds + L_ob(l), has_ls ? ds + L_ls1(l) : nullptr, nSD, D);
                k_layernorm<__half><<<S, 256, 0, st>>>(x, D, ds + L_ln2w(l), ds + L_ln2b(l), eps, h16);
                for (int rb = 0; rb < S; rb += RB) {
                    const int nr = std::min(RB, S - rb);
                    gemm16(cb, Wup, F, D, h16 + (size_t) rb * D, nr, sc);
                    k_bias_gelu<<<ew_grid((size_t) nr * F), 256, 0, st>>>(sc, ds + L_upb(l), up16, (size_t) nr * F, F, kind == INKLING);
                    gemm16(cb, Wdn, D, F, up16, nr, ctx + (size_t) rb * D);
                }
                k_resid<<<ew_grid(nSD), 256, 0, st>>>(x, ctx, ds + L_downb(l), has_ls ? ds + L_ls2(l) : nullptr, nSD, D);
                done(l);
            }
            // merger: rows of 4 patches (merge order) -> Hid -> GELU -> O
            if (has_post) k_layernorm<__half><<<N, 256, 0, st>>>(x + (size_t) r0 * D, D, ds + g_post_w, ds + g_post_b, eps, h16);
            else k_f2h<<<ew_grid((size_t) N * D), 256, 0, st>>>(x + (size_t) r0 * D, h16, (size_t) N * D);
            float* mid = sc;
            __half* mid16 = (__half*) (sc + (size_t) ntok * Hid);
            const __half* W0 = use(L);
            gemm16(cb, W0, Hid, 4 * D, h16, ntok, mid);
            k_bias_gelu<<<ew_grid((size_t) ntok * Hid), 256, 0, st>>>(mid, has_mb ? ds + g_m0b : nullptr, mid16, (size_t) ntok * Hid, Hid, kind == INKLING);
            done(L);
            const __half* W2 = use(L + 1);
            gemm16(cb, W2, O, Hid, mid16, ntok, dout);
            if (has_mb) k_bias<<<ew_grid((size_t) ntok * O), 256, 0, st>>>(dout, ds + g_m2b, (size_t) ntok * O, O);
            done(L + 1);
            VCK(cudaMemcpyAsync(out, dout, (size_t) ntok * O * 4, cudaMemcpyDeviceToHost, st));
            VCK(cudaStreamSynchronize(st));
            VCK(cudaGetLastError());
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }

    // ---- CPU reference (fp32 activations; the fp16-rounded weights the GPU uses)
    void ref(const VisionInput& in, std::vector<float>& out, int nth) const {
        const int nx = in.nx, ntok = in.ntok(), N = 4 * ntok, pw = 2 * nx, ph = 2 * in.ny;
        const int S = N + (has_cls ? 1 : 0), r0 = has_cls ? 1 : 0;
        auto Wf = [&](const __half* w, size_t n) { std::vector<float> f(n); for (size_t i = 0; i < n; ++i) f[i] = __half2float(w[i]); return f; };
        auto gemm = [&](const float* A, int M, int K, const float* W, int Nn, const float* b, float* C) {
            par_for(M, nth, [&](int m) {
                const float* a = A + (size_t) m * K;
                for (int n = 0; n < Nn; ++n) {
                    const float* w = W + (size_t) n * K;
                    float s = 0.f;
                    for (int k = 0; k < K; ++k) s += a[k] * w[k];
                    C[(size_t) m * Nn + n] = s + (b ? b[n] : 0.f);
                }
            });
        };
        auto ln = [&](const float* X, float* Y, int rows, const float* w, const float* b) {
            par_for(rows, nth, [&](int r) {
                const float* xr = X + (size_t) r * D;
                double s = 0; for (int i = 0; i < D; ++i) s += xr[i];
                const float mean = (float) (s / D);
                double v = 0; for (int i = 0; i < D; ++i) { const double d = xr[i] - mean; v += d * d; }
                const float inv = 1.0f / std::sqrt((float) (v / D) + eps);
                float* yr = Y + (size_t) r * D;
                for (int i = 0; i < D; ++i) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
            });
        };
        auto gelu = [&](float v) {
            return kind == INKLING ? 0.5f * v * (1.f + std::erf(v * 0.7071067811865475f))
                                   : 0.5f * v * (1.f + std::tanh(0.79788456080286535588f * v * (1.f + 0.044715f * v * v)));
        };
        std::vector<float> x((size_t) S * D, 0.f);
        gemm(in.px.data(), N, K0, hs + g_patch, D, nullptr, x.data() + (size_t) r0 * D);
        for (int t = 0; t < N; ++t) {
            int py, px;
            patch_rc(t, nx, py, px);
            int y0, y1, x0, x1; float wy, wx;
            if (kind == INKLING) {
                const float y = ((float) py + 0.5f) * ((float) G / ph) - 0.5f, xx = ((float) px + 0.5f) * ((float) G / pw) - 0.5f;
                y0 = std::max(0, std::min(G - 1, (int) std::floor(y))); y1 = std::min(G - 1, y0 + 1);
                x0 = std::max(0, std::min(G - 1, (int) std::floor(xx))); x1 = std::min(G - 1, x0 + 1);
                wy = std::max(0.f, std::min(1.f, y - y0)); wx = std::max(0.f, std::min(1.f, xx - x0));
            } else {
                float sfx = (float) pw / G, sfy = (float) ph / G;
                if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
                if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
                const float fy = (float) py / sfy, fx = (float) px / sfx;
                y0 = (int) std::floor(fy); x0 = (int) std::floor(fx); y1 = y0 + 1; x1 = x0 + 1;
                y0 = std::max(0, std::min(y0, G - 1)); y1 = std::max(0, std::min(y1, G - 1));
                x0 = std::max(0, std::min(x0, G - 1)); x1 = std::max(0, std::min(x1, G - 1));
                wy = std::max(0.f, std::min(fy - (float) y0, 1.f)); wx = std::max(0.f, std::min(fx - (float) x0, 1.f));
            }
            const float* pa = hs + g_pos + ((size_t) y0 * G + x0) * D; const float* pb = hs + g_pos + ((size_t) y0 * G + x1) * D;
            const float* pc = hs + g_pos + ((size_t) y1 * G + x0) * D; const float* pd = hs + g_pos + ((size_t) y1 * G + x1) * D;
            float* xr = &x[(size_t) (r0 + t) * D];
            for (int i = 0; i < D; ++i)
                xr[i] += (has_patch_b ? hs[g_patch_b + i] : 0.f) + pa[i] * (1 - wx) * (1 - wy) + pb[i] * wx * (1 - wy) + pc[i] * (1 - wx) * wy + pd[i] * wx * wy;
        }
        if (has_cls) for (int i = 0; i < D; ++i) x[i] = hs[g_cls + i];
        if (has_pre) ln(x.data(), x.data(), S, hs + g_pre_w, hs + g_pre_b);
        // rotary tables
        const int half = HD / 2, quarter = HD / 4;
        std::vector<float> rc((size_t) S * half), rs((size_t) S * half);
        for (int t = 0; t < S; ++t) {
            int py = 0, px = 0;
            if (kind == INKLING) { if (t > 0) { patch_rc(t - 1, nx, py, px); ++py; ++px; } }
            else patch_rc(t, nx, py, px);
            for (int j = 0; j < half; ++j) {
                float ang;
                if (kind == INKLING) { const int fi = j < quarter ? j : j - quarter; ang = (float) (j < quarter ? px : py) * std::pow(theta, -2.f * fi / half); }
                else { ang = (float) (j < quarter ? py : px) * std::pow(std::pow(theta, -2.f / half), (float) (j % quarter)); }
                rc[(size_t) t * half + j] = std::cos(ang); rs[(size_t) t * half + j] = std::sin(ang);
            }
        }
        std::vector<float> h((size_t) S * D), qkv((size_t) S * 3 * D), ctx((size_t) S * D), tmp((size_t) S * D), up((size_t) S * F);
        const float kq = 1.f / std::sqrt((float) HD);
        for (int l = 0; l < L; ++l) {
            const __half* W = hw + (size_t) l * lsz;
            const std::vector<float> wqkv = Wf(W, (size_t) 3 * D * D), wo = Wf(W + (size_t) 3 * D * D, (size_t) D * D);
            const std::vector<float> wup = Wf(W + (size_t) 4 * D * D, (size_t) F * D), wdn = Wf(W + (size_t) 4 * D * D + (size_t) F * D, (size_t) D * F);
            ln(x.data(), h.data(), S, hs + L_ln1w(l), hs + L_ln1b(l));
            gemm(h.data(), S, D, wqkv.data(), 3 * D, hs + L_qkvb(l), qkv.data());
            par_for(S, nth, [&](int t) {
                float* row = &qkv[(size_t) t * 3 * D];
                for (int part = 0; part < 2; ++part)
                    for (int hh = 0; hh < H; ++hh) {
                        float* v = row + (size_t) part * D + (size_t) hh * HD;
                        for (int j = 0; j < half; ++j) {
                            const int e0 = kind == INKLING ? 2 * j : j, e1 = kind == INKLING ? 2 * j + 1 : j + half;
                            const float a = v[e0], b = v[e1], c = rc[(size_t) t * half + j], s = rs[(size_t) t * half + j];
                            v[e0] = a * c - b * s; v[e1] = a * s + b * c;
                        }
                    }
            });
            par_for(S * H, nth, [&](int task) {
                const int hh = task % H, qi = task / H;
                std::vector<float> s(S);
                const float* qv = &qkv[(size_t) qi * 3 * D + (size_t) hh * HD];
                float mx = -1e30f;
                for (int j = 0; j < S; ++j) {
                    const float* kv = &qkv[(size_t) j * 3 * D + D + (size_t) hh * HD];
                    float d = 0.f; for (int i = 0; i < HD; ++i) d += qv[i] * kv[i];
                    s[j] = d * kq; mx = std::max(mx, s[j]);
                }
                double den = 0; for (int j = 0; j < S; ++j) { s[j] = std::exp(s[j] - mx); den += s[j]; }
                float* o = &ctx[(size_t) qi * D + (size_t) hh * HD];
                for (int i = 0; i < HD; ++i) o[i] = 0.f;
                for (int j = 0; j < S; ++j) {
                    const float p = (float) (s[j] / den);
                    const float* vv = &qkv[(size_t) j * 3 * D + 2 * D + (size_t) hh * HD];
                    for (int i = 0; i < HD; ++i) o[i] += p * vv[i];
                }
            });
            gemm(ctx.data(), S, D, wo.data(), D, hs + L_ob(l), tmp.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += (has_ls ? hs[L_ls1(l) + i % D] : 1.f) * tmp[i];
            ln(x.data(), h.data(), S, hs + L_ln2w(l), hs + L_ln2b(l));
            gemm(h.data(), S, D, wup.data(), F, hs + L_upb(l), up.data());
            for (float& v : up) v = gelu(v);
            gemm(up.data(), S, F, wdn.data(), D, hs + L_downb(l), tmp.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += (has_ls ? hs[L_ls2(l) + i % D] : 1.f) * tmp[i];
        }
        std::vector<float> pr((size_t) N * D);
        if (has_post) ln(x.data() + (size_t) r0 * D, pr.data(), N, hs + g_post_w, hs + g_post_b);
        else std::memcpy(pr.data(), x.data() + (size_t) r0 * D, pr.size() * 4);
        const std::vector<float> m0 = Wf(hw + m0_off, (size_t) Hid * 4 * D), m2 = Wf(hw + m2_off, (size_t) O * Hid);
        std::vector<float> mid((size_t) ntok * Hid);
        gemm(pr.data(), ntok, 4 * D, m0.data(), Hid, has_mb ? hs + g_m0b : nullptr, mid.data());
        for (float& v : mid) v = gelu(v);
        out.assign((size_t) ntok * O, 0.f);
        gemm(mid.data(), ntok, Hid, m2.data(), O, has_mb ? hs + g_m2b : nullptr, out.data());
    }
};

VisionTower::VisionTower() : p_(new Impl) {}
VisionTower::~VisionTower() = default;

bool VisionTower::load(const std::string& path, int max_tokens, std::string& err) {
    p_.reset(new Impl);
    p_->max_tokens = max_tokens;
    const bool strata = path.size() > 7 && path.compare(path.size() - 7, 7, ".strata") == 0;
    bool ok = false;
    try { ok = strata ? p_->load_inkling(path, err) : p_->load_qwen(path, err); } catch (const std::exception& e) { err = e.what(); ok = false; }
    p_->ok = ok;
    return ok;
}
bool VisionTower::loaded() const { return p_->ok; }
int VisionTower::out_dim() const { return p_->O; }
const char* VisionTower::kind() const { return p_->kind == INKLING ? "inkling" : p_->kind == GLIMMER ? "muse-glimmer" : "qwen3vl"; }
int VisionTower::max_tokens() const { return p_->max_tokens; }
bool VisionTower::prepare(const uint8_t* data, size_t n, VisionInput& in, std::string& err) const {
    if (!p_->ok) { err = "no vision tower loaded"; return false; }
    try { return p_->prepare(data, n, in, err); } catch (const std::exception& e) { err = e.what(); return false; }
}
bool VisionTower::encode(const VisionInput& in, int dev, float* out, std::string& err) {
    if (!p_->ok) { err = "no vision tower loaded"; return false; }
    try { p_->encode(in, dev, out); } catch (const std::exception& e) { err = e.what(); (void) cudaGetLastError(); return false; }
    return true;
}
bool VisionTower::encode_ref(const VisionInput& in, std::vector<float>& out, int threads, std::string& err) const {
    if (!p_->ok) { err = "no vision tower loaded"; return false; }
    try { p_->ref(in, out, threads); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}

bool base64_decode(const std::string& s, std::vector<uint8_t>& out) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) T[i] = -1;
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        T[(uint8_t) '-'] = 62; T[(uint8_t) '_'] = 63;
        init = true;
    }
    out.clear();
    out.reserve(s.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : s) {
        if (c == '=') break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        const int v = T[c];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t) (acc >> bits)); }
    }
    return true;
}

}  // namespace duet
