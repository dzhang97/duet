// gl_kernels.cuh - Muse Glimmer 1.5 + DFlash-2 CUDA kernels for sm_60 (Tesla P100).
// Repacked NVFP4 (GL_NV4R) with warp-shuffle E2M1 decode & exact constant UE4M3 LUT, plus GL_Q4R / GL_Q8R / GL_BF16 / GL_F32.
#pragma once
#include <cstdint>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace duet {
namespace glk {

enum GlFmt : int { GL_NV4R = 0, GL_Q4R = 1, GL_Q8R = 2, GL_BF16 = 3, GL_F32 = 4 };

__host__ __device__ inline size_t gl_row_bytes(int fmt, int K) {
    switch (fmt) {
        case GL_NV4R: return (size_t) K / 2 + (size_t) K / 16;          // 9 * K / 16 (36 B per 64)
        case GL_Q4R:  return (size_t) K / 256 * 144;                    // 144 B per 256
        case GL_Q8R:  return (size_t) K + (size_t) K / 32 * 2;          // 34 B per 32
        case GL_BF16: return (size_t) K * 2;
        default:      return (size_t) K * 4;
    }
}

// Constant LUTs (initialized once per GPU via init_gl_luts)
// c_ue4m3[b]    = exact raw UE4M3 value (0x00 and 0x7F -> 0.f; range [0, 448])
// c_ue4m3_h32[b]= exact half(c_ue4m3[b] / 32.f) (range [0, 14], min non-zero 2^-14 = exact FP16 normal!)
// c_e2m1_h2[b]  = exact half2(e2m1(b & 15), e2m1(b >> 4)) for all 256 packed nibble pairs!
__constant__ float   c_ue4m3[256];
__constant__ __half  c_ue4m3_h32[256];
__constant__ __half2 c_e2m1_h2[256];

inline float host_ue4m3_raw(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    if (exp == 0) return std::ldexp((float) man, -9);
    return std::ldexp(1.f + (float) man / 8.f, exp - 7);
}
inline float host_e2m1(int n) {
    static constexpr float T[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return T[n & 15];
}
inline void init_gl_luts(int dev) {
    float h_ue[256];
    __half h_ue_h32[256];
    __half2 h_e2[256];
    for (int i = 0; i < 256; ++i) {
        h_ue[i] = host_ue4m3_raw((uint8_t) i);
        h_ue_h32[i] = __float2half_rn(h_ue[i] * (1.f / 32.f));
        h_e2[i] = __floats2half2_rn(host_e2m1(i & 15), host_e2m1(i >> 4));
    }
    cudaSetDevice(dev);
    cudaMemcpyToSymbol(c_ue4m3, h_ue, sizeof(h_ue));
    cudaMemcpyToSymbol(c_ue4m3_h32, h_ue_h32, sizeof(h_ue_h32));
    cudaMemcpyToSymbol(c_e2m1_h2, h_e2, sizeof(h_e2));
}

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf16f(uint32_t w16) { return __uint_as_float(w16 << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
    if (w == 0) s = warp_sum(s);
    if (threadIdx.x == 0) red[0] = s;
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
    if (w == 0) s = warp_max(s);
    if (threadIdx.x == 0) red[0] = s;
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float pow2_x_scale(float amax) {
    if (amax > 2.f) {
        int e = 0; frexpf(amax, &e);
        return ldexpf(1.f, e - 1);
    } else if (amax > 1e-20f && amax < 1e-2f) {
        int e = 0; frexpf(amax, &e);
        return ldexpf(1.f, e - 1);
    }
    return 1.f;
}
__device__ __forceinline__ __half2 gl_h2_u32(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
// Bit-exact branchless UE4M3 / 32 -> half2 (exact for all 256 byte values, zero constant memory!)
__device__ __forceinline__ __half2 ue4m3_to_h2_32(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    uint32_t h = (b >= 8u) ? ((b + 24u) << 7) : __byte_perm(0x0A080400u, 0x0F0E0D0Cu, b << 4);
    if (b == 0x7Fu) h = 0u;
    const uint32_t p = h | (h << 16);
    return *reinterpret_cast<const __half2*>(&p);
}
// Bit-exact NV4P nibble-paired E2M1 -> IEEE FP16 * 2^-14 (3 ALU ops per half2, zero smem/shfl/prmt!)
// Pair (2i, 2i+1) lives in nibbles (i, i+4) of each uint32_t (4 half2s = 8 weights per uint32_t).
__device__ __forceinline__ __half2 nv4p_h0(uint32_t q) { return gl_h2_u32(((q << 12) & 0x80008000u) | ((q << 9) & 0x0E000E00u)); }
__device__ __forceinline__ __half2 nv4p_h1(uint32_t q) { return gl_h2_u32(((q <<  8) & 0x80008000u) | ((q << 5) & 0x0E000E00u)); }
__device__ __forceinline__ __half2 nv4p_h2(uint32_t q) { return gl_h2_u32(((q <<  4) & 0x80008000u) | ((q << 1) & 0x0E000E00u)); }
__device__ __forceinline__ __half2 nv4p_h3(uint32_t q) { return gl_h2_u32(( q        & 0x80008000u) | ((q >> 3) & 0x0E000E00u)); }

__device__ __forceinline__ float ue4m3_to_f32(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    const float norm = __uint_as_float((b + 960u) << 20);
    const float sub  = (float) b * (1.f / 512.f);
    return (b < 8u) ? sub : ((b == 0x7Fu) ? 0.f : norm);
}
__device__ __forceinline__ __half ue4m3_to_h32(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    if (b >= 8u && b < 0x7Fu) {
        const uint16_t h = (uint16_t) ((b + 24u) << 7);
        return *reinterpret_cast<const __half*>(&h);
    }
    return (b == 0x7Fu) ? __float2half_rn(0.f) : __float2half_rn((float) b * (1.f / 16384.f));
}
__device__ __forceinline__ float e2m1_lane_val(int lane) {
    const int n = lane & 15;
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, n & 7u);
    const float f = (float) mag * 0.5f;
    return (n & 8) ? -f : f;
}
__device__ __forceinline__ void q4k_scale_min(const uint8_t* sc, int j, float& s, float& m) {
    if (j < 4) { s = (float) (sc[j] & 63); m = (float) (sc[j + 4] & 63); }
    else { s = (float) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (float) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
}

// ---------------------------------------------------------------- embedding lookup (+ optional unit RMSNorm)
template <int FMT>
__global__ void k_gl_embed(const uint8_t* __restrict__ W, size_t rb, int D, int vocab, float w_scale,
                           const int32_t* __restrict__ toks, int M, const float* __restrict__ img_rows,
                           float* __restrict__ out, bool do_norm, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int32_t tok = toks[m];
    float* dst = out + (size_t) m * D;
    float ss = 0.f;
    if (tok < 0 && img_rows) {
        const float* src = img_rows + (size_t) (-tok - 1) * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = src[i];
            dst[i] = v;
            ss += v * v;
        }
    } else {
        const int32_t tid = (tok >= 0 && tok < vocab) ? tok : 0;
        const uint8_t* row = W + (size_t) tid * rb;
        if constexpr (FMT == GL_Q8R) {
            const __half* sc = (const __half*) (row + D);
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                const float v = (float) ((const int8_t*) row)[i] * __half2float(sc[i >> 5]);
                dst[i] = v;
                ss += v * v;
            }
        } else if constexpr (FMT == GL_NV4R) {
            const uint8_t* sc = row + (D >> 1);
            const uint32_t* qw = (const uint32_t*) row;
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                const uint32_t w = qw[i >> 3];
                const int pair = (i >> 1) & 3;
                const int sh = ((i & 1) ? 16 : 0) + pair * 4;
                const int nib = (w >> sh) & 15;
                const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, nib & 7u);
                const float e2 = ((nib & 8) ? -(float) mag : (float) mag) * 0.5f;
                const float v = e2 * ue4m3_to_f32(sc[i >> 4]) * w_scale;
                dst[i] = v;
                ss += v * v;
            }
        } else if constexpr (FMT == GL_Q4R) {
            const uint8_t* hdrs = row + (size_t) (D / 256) * 128;
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                const int b = i >> 8, inb = i & 255, j = inb >> 5, p = j >> 1, l = inb & 31;
                const uint8_t* H = hdrs + (size_t) b * 16;
                const float d = __half2float(*(const __half*) H), dmin = __half2float(*(const __half*) (H + 2));
                float s, mn; q4k_scale_min(H + 4, j, s, mn);
                const uint8_t q = row[(size_t) b * 128 + 32 * p + l];
                const float v = d * s * (float) ((j & 1) ? (q >> 4) : (q & 15)) - dmin * mn;
                dst[i] = v;
                ss += v * v;
            }
        } else if constexpr (FMT == GL_BF16) {
            const uint16_t* r = (const uint16_t*) row;
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                const float v = bf16f(r[i]);
                dst[i] = v;
                ss += v * v;
            }
        } else {
            const float* r = (const float*) row;
            for (int i = threadIdx.x; i < D; i += blockDim.x) {
                const float v = r[i];
                dst[i] = v;
                ss += v * v;
            }
        }
    }
    if (do_norm) {
        const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
        for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] *= inv;
    }
}

// RMSNorm + pack to power-of-two scaled half2 * 8192 (for M=1 NV4P GEMVs, 1 block!)
__global__ void __launch_bounds__(256) k_gl_rmsnorm_pack_h2(
        const float* __restrict__ x, const float* __restrict__ w,
        float* __restrict__ y, __half2* __restrict__ yh2, float* __restrict__ y_scale,
        int D, float eps) {
    __shared__ float red[32];
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = x[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    float amax = 0.f;
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = x[i] * inv * w[i];
            y[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = x[i] * inv;
            y[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    const float mx = block_max(amax, red);
    const float sc = pow2_x_scale(mx);
    if (threadIdx.x == 0) *y_scale = sc;
    const float mult = 8192.f / sc;
    const int kh = D >> 1;
    for (int i = threadIdx.x; i < kh; i += blockDim.x) {
        yh2[i] = __floats2half2_rn(y[2 * i] * mult, y[2 * i + 1] * mult);
    }
}

// Fast 1-block M=1 float -> half2 * (mul / x_scale) packer (register-cached float4 for K <= 16384!)
__global__ void __launch_bounds__(512) k_gl_pack_x_h2_m1(
        const float* __restrict__ x, int K, float mul,
        __half2* __restrict__ xh2, float* __restrict__ x_scale) {
    __shared__ float red[32];
    const int t = threadIdx.x;
    const int K4 = K >> 2;
    const float4* x4 = (const float4*) x;
    uint2* dst2 = (uint2*) xh2;
    if (K <= 16384) {
        float4 xv[8];
        float amax = 0.f;
        int cnt = 0;
        for (int i = t; i < K4; i += 512) {
            const float4 f = __ldg(x4 + i);
            xv[cnt++] = f;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
        const float mx = block_max(amax, red);
        const float sc = pow2_x_scale(mx);
        if (t == 0) *x_scale = sc;
        const float inv = mul / sc;
        for (int j = 0, i = t; i < K4; ++j, i += 512) {
            const float4 f = xv[j];
            __half2 h[2] = { __floats2half2_rn(f.x * inv, f.y * inv), __floats2half2_rn(f.z * inv, f.w * inv) };
            dst2[i] = *(const uint2*) h;
        }
        return;
    }
    float amax = 0.f;
    for (int i = t; i < K4; i += 512) {
        const float4 f = __ldg(x4 + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    const float mx = block_max(amax, red);
    const float sc = pow2_x_scale(mx);
    if (t == 0) *x_scale = sc;
    const float inv = mul / sc;
    for (int i = t; i < K4; i += 512) {
        const float4 f = __ldg(x4 + i);
        __half2 h[2] = { __floats2half2_rn(f.x * inv, f.y * inv), __floats2half2_rn(f.z * inv, f.w * inv) };
        dst2[i] = *(const uint2*) h;
    }
}

// ---------------------------------------------------------------- RMSNorm (M rows, optional weight)
__global__ void k_gl_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                             int M, int D, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = x + (size_t) m * D;
    float* yr = y + (size_t) m * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv;
    }
}

// post_norm + residual add + next pre_norm (fused for M rows!)
// resid[m] += rmsnorm(sub[m], post_eps) * post_w; if (next_out) next_out[m] = rmsnorm(resid[m], pre_eps) * pre_w;
__global__ void k_gl_post_resid_norm(const float* __restrict__ sub, const float* __restrict__ post_w, float post_eps,
                                     float* __restrict__ resid, const float* __restrict__ pre_w, float pre_eps,
                                     float* __restrict__ next_out, int M, int D) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* sr = sub + (size_t) m * D;
    float* rr = resid + (size_t) m * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = sr[i]; ss += v * v; }
    const float inv1 = rsqrtf(block_sum(ss, red) / (float) D + post_eps);
    float ss2 = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = rr[i] + sr[i] * inv1 * post_w[i];
        rr[i] = v;
        ss2 += v * v;
    }
    if (next_out) {
        const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
        float* ny = next_out + (size_t) m * D;
        if (pre_w) {
            for (int i = threadIdx.x; i < D; i += blockDim.x) ny[i] = rr[i] * inv2 * pre_w[i];
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) ny[i] = rr[i] * inv2;
        }
    }
}

// ---------------------------------------------------------------- exact FP32 per-row dot product (1 warp = 32 lanes)
// GL_NV4R: row = [qs: K/2 bytes, packed (2i, 2i+1)][scales: K/16 bytes UE4M3].
// Uses warp-shuffle E2M1 LUT (zero bank conflicts, exact FP32) and 16-byte coalesced loads!
__device__ __forceinline__ float dot16_nv4_r(uint32_t w0, uint32_t w1,
                                             const float4& x0, const float4& x1, const float4& x2, const float4& x3,
                                             float lut) {
    float s = __shfl_sync(0xffffffffu, lut, w0 & 15u) * x0.x;
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 4) & 15u), x0.y, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 8) & 15u), x0.z, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 12) & 15u), x0.w, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 16) & 15u), x1.x, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 20) & 15u), x1.y, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 24) & 15u), x1.z, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 28) & 15u), x1.w, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, w1 & 15u), x2.x, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 4) & 15u), x2.y, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 8) & 15u), x2.z, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 12) & 15u), x2.w, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 16) & 15u), x3.x, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 20) & 15u), x3.y, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 24) & 15u), x3.z, s);
    s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 28) & 15u), x3.w, s);
    return s;
}

__device__ __forceinline__ float dot16_nv4(uint32_t w0, uint32_t w1, const float* __restrict__ x, float lut) {
    const float4 x0 = __ldg((const float4*) (x + 0));
    const float4 x1 = __ldg((const float4*) (x + 4));
    const float4 x2 = __ldg((const float4*) (x + 8));
    const float4 x3 = __ldg((const float4*) (x + 12));
    return dot16_nv4_r(w0, w1, x0, x1, x2, x3, lut);
}

__device__ __forceinline__ float row_nv4r(const uint8_t* __restrict__ row, int K, const float* __restrict__ x, int lane) {
    const float lut = e2m1_lane_val(lane);
    const uint8_t* sc_base = row + (K >> 1);
    const int k_end = (K + 1023) & ~1023;
    float acc = 0.f;
    for (int k0 = 0; k0 < k_end; k0 += 1024) {
        const int k = k0 + lane * 32;
        const bool ok = k < K;
        const uint4 qv = ok ? __ldg((const uint4*) (row + (k >> 1))) : make_uint4(0, 0, 0, 0);
        const uint16_t sc = ok ? __ldg((const uint16_t*) (sc_base + (k >> 4))) : 0;
        const float* xp = ok ? (x + k) : x;   // safe pointer for inactive lanes (multiplied by 0 scale)
        const float s0 = ok ? ue4m3_to_f32(sc & 0xFFu) : 0.f;
        const float s1 = ok ? ue4m3_to_f32(sc >> 8) : 0.f;
        acc = fmaf(s0, dot16_nv4(qv.x, qv.y, xp, lut), acc);
        acc = fmaf(s1, dot16_nv4(qv.z, qv.w, xp + 16, lut), acc);
    }
    return acc;
}

__device__ __forceinline__ void row_nv4r_dual(const uint8_t* __restrict__ row0, const uint8_t* __restrict__ row1,
                                              int K, const float* __restrict__ x, int lane, float& a0, float& a1) {
    const float lut = e2m1_lane_val(lane);
    const uint8_t* sc0_base = row0 + (K >> 1);
    const uint8_t* sc1_base = row1 + (K >> 1);
    const int k_end = (K + 1023) & ~1023;
    a0 = 0.f; a1 = 0.f;
    for (int k0 = 0; k0 < k_end; k0 += 1024) {
        const int k = k0 + lane * 32;
        const bool ok = k < K;
        const uint4 q0 = ok ? __ldg((const uint4*) (row0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
        const uint4 q1 = ok ? __ldg((const uint4*) (row1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
        const uint16_t sc0 = ok ? __ldg((const uint16_t*) (sc0_base + (k >> 4))) : 0;
        const uint16_t sc1 = ok ? __ldg((const uint16_t*) (sc1_base + (k >> 4))) : 0;
        const float* xp = ok ? (x + k) : x;
        // Load x[0..15] once for both rows
        {
            const float4 x0 = __ldg((const float4*) (xp + 0));
            const float4 x1 = __ldg((const float4*) (xp + 4));
            const float4 x2 = __ldg((const float4*) (xp + 8));
            const float4 x3 = __ldg((const float4*) (xp + 12));
            auto d16 = [&](uint32_t w0, uint32_t w1) {
                float s = __shfl_sync(0xffffffffu, lut, w0 & 15u) * x0.x;
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 4) & 15u), x0.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 8) & 15u), x0.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 12) & 15u), x0.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 16) & 15u), x1.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 20) & 15u), x1.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 24) & 15u), x1.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 28) & 15u), x1.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, w1 & 15u), x2.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 4) & 15u), x2.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 8) & 15u), x2.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 12) & 15u), x2.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 16) & 15u), x3.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 20) & 15u), x3.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 24) & 15u), x3.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 28) & 15u), x3.w, s);
                return s;
            };
            if (ok) {
                a0 = fmaf(ue4m3_to_f32(sc0 & 0xFFu), d16(q0.x, q0.y), a0);
                a1 = fmaf(ue4m3_to_f32(sc1 & 0xFFu), d16(q1.x, q1.y), a1);
            }
        }
        // Load x[16..31] once for both rows
        {
            const float4 x0 = __ldg((const float4*) (xp + 16));
            const float4 x1 = __ldg((const float4*) (xp + 20));
            const float4 x2 = __ldg((const float4*) (xp + 24));
            const float4 x3 = __ldg((const float4*) (xp + 28));
            auto d16 = [&](uint32_t w0, uint32_t w1) {
                float s = __shfl_sync(0xffffffffu, lut, w0 & 15u) * x0.x;
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 4) & 15u), x0.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 8) & 15u), x0.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 12) & 15u), x0.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 16) & 15u), x1.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 20) & 15u), x1.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 24) & 15u), x1.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w0 >> 28) & 15u), x1.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, w1 & 15u), x2.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 4) & 15u), x2.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 8) & 15u), x2.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 12) & 15u), x2.w, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 16) & 15u), x3.x, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 20) & 15u), x3.y, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 24) & 15u), x3.z, s);
                s = fmaf(__shfl_sync(0xffffffffu, lut, (w1 >> 28) & 15u), x3.w, s);
                return s;
            };
            if (ok) {
                a0 = fmaf(ue4m3_to_f32(sc0 >> 8), d16(q0.z, q0.w), a0);
                a1 = fmaf(ue4m3_to_f32(sc1 >> 8), d16(q1.z, q1.w), a1);
            }
        }
    }
}

__device__ __forceinline__ float row_q4r(const uint8_t* __restrict__ row, int K, const float* __restrict__ x, int lane) {
    const int nb = K >> 8;
    const uint8_t* hdrs = row + (size_t) nb * 128;
    const int hw = lane >> 4, i = lane & 15, p = i >> 2, o = (i & 3) * 8;
    float acc = 0.f;
    for (int b = hw; b < nb; b += 2) {
        const uint8_t* H = hdrs + (size_t) b * 16;
        const float d = __half2float(*(const __half*) H), dmin = __half2float(*(const __half*) (H + 2));
        float s0, m0, s1, m1;
        q4k_scale_min(H + 4, 2 * p, s0, m0);
        q4k_scale_min(H + 4, 2 * p + 1, s1, m1);
        const uint2 q = __ldg((const uint2*) (row + (size_t) b * 128 + 32 * p + o));
        const float* x0 = x + b * 256 + 64 * p + o;
        const float* x1 = x0 + 32;
        const float4 a0 = __ldg((const float4*) x0), a1 = __ldg((const float4*) (x0 + 4));
        const float4 b0 = __ldg((const float4*) x1), b1 = __ldg((const float4*) (x1 + 4));
        const uint32_t w0 = q.x, w1 = q.y;
        float lo = (float) (w0 & 15) * a0.x + (float) ((w0 >> 8) & 15) * a0.y + (float) ((w0 >> 16) & 15) * a0.z + (float) ((w0 >> 24) & 15) * a0.w
                 + (float) (w1 & 15) * a1.x + (float) ((w1 >> 8) & 15) * a1.y + (float) ((w1 >> 16) & 15) * a1.z + (float) ((w1 >> 24) & 15) * a1.w;
        float hi = (float) ((w0 >> 4) & 15) * b0.x + (float) ((w0 >> 12) & 15) * b0.y + (float) ((w0 >> 20) & 15) * b0.z + (float) (w0 >> 28) * b0.w
                 + (float) ((w1 >> 4) & 15) * b1.x + (float) ((w1 >> 12) & 15) * b1.y + (float) ((w1 >> 20) & 15) * b1.z + (float) (w1 >> 28) * b1.w;
        float sx0 = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        float sx1 = ((b0.x + b0.y) + (b0.z + b0.w)) + ((b1.x + b1.y) + (b1.z + b1.w));
        acc += d * (s0 * lo + s1 * hi) - dmin * (m0 * sx0 + m1 * sx1);
    }
    return acc;
}

__device__ __forceinline__ float row_q8r(const uint8_t* __restrict__ row, int K, const float* __restrict__ x, int lane) {
    const __half* sc = (const __half*) (row + K);
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w = __ldg((const uint4*) (row + k));
        const int8_t* q = (const int8_t*) &w;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 xv = __ldg((const float4*) (x + k + i));
            s = fmaf((float) q[i], xv.x, s); s = fmaf((float) q[i + 1], xv.y, s);
            s = fmaf((float) q[i + 2], xv.z, s); s = fmaf((float) q[i + 3], xv.w, s);
        }
        acc = fmaf(__half2float(sc[k >> 5]), s, acc);
    }
    return acc;
}

__device__ __forceinline__ float row_bf16(const uint8_t* __restrict__ row, int K, const float* __restrict__ x, int lane) {
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 w = __ldg((const uint4*) (row + (size_t) k * 2));
        const float4 x0 = __ldg((const float4*) (x + k)), x1 = __ldg((const float4*) (x + k + 4));
        acc = fmaf(bf16f(w.x & 0xFFFFu), x0.x, acc); acc = fmaf(bf16f(w.x >> 16), x0.y, acc);
        acc = fmaf(bf16f(w.y & 0xFFFFu), x0.z, acc); acc = fmaf(bf16f(w.y >> 16), x0.w, acc);
        acc = fmaf(bf16f(w.z & 0xFFFFu), x1.x, acc); acc = fmaf(bf16f(w.z >> 16), x1.y, acc);
        acc = fmaf(bf16f(w.w & 0xFFFFu), x1.z, acc); acc = fmaf(bf16f(w.w >> 16), x1.w, acc);
    }
    return acc;
}

__device__ __forceinline__ float row_f32(const uint8_t* __restrict__ row, int K, const float* __restrict__ x, int lane) {
    const float* r = (const float*) row;
    float acc = 0.f;
    for (int k = lane * 4; k < K; k += 128) {
        const float4 w = __ldg((const float4*) (r + k)), xv = __ldg((const float4*) (x + k));
        acc = fmaf(w.x, xv.x, acc); acc = fmaf(w.y, xv.y, acc); acc = fmaf(w.z, xv.z, acc); acc = fmaf(w.w, xv.w, acc);
    }
    return acc;
}

template <int FMT>
__device__ __forceinline__ float row_dot_gl(const uint8_t* row, int K, const float* x, int lane) {
    if constexpr (FMT == GL_NV4R) return row_nv4r(row, K, x, lane);
    else if constexpr (FMT == GL_Q4R) return row_q4r(row, K, x, lane);
    else if constexpr (FMT == GL_Q8R) return row_q8r(row, K, x, lane);
    else if constexpr (FMT == GL_BF16) return row_bf16(row, K, x, lane);
    else return row_f32(row, K, x, lane);
}

// Standard M = 1 GEMV: y[n] = (W[n] . x) * w_scale
// For GL_NV4R: stages x[k0..k0+1023] into bank-conflict-free shared xs[8][33] (4.1 KB) and processes 2 rows/warp = 16 rows/block!
template <int FMT>
__global__ void __launch_bounds__(256) k_gl_gemv(const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (FMT == GL_NV4R) {
        __shared__ float4 xs[8][33];
        const int n0 = blockIdx.x * 16 + w * 2;
        const int n1 = n0 + 1;
        const bool ok0 = n0 < N, ok1 = n1 < N;
        const uint8_t* r0 = ok0 ? (W + (size_t) n0 * rb) : W;
        const uint8_t* r1 = ok1 ? (W + (size_t) n1 * rb) : W;
        const uint8_t* s0_base = r0 + (K >> 1);
        const uint8_t* s1_base = r1 + (K >> 1);
        const float lut = e2m1_lane_val(lane);
        const int k_end = (K + 1023) & ~1023;
        const int t = threadIdx.x;
        const int xl = t >> 3, xj = t & 7;
        float a0 = 0.f, a1 = 0.f;
        for (int k0 = 0; k0 < k_end; k0 += 1024) {
            const int gk = k0 + t * 4;
            xs[xj][xl] = (gk < K) ? __ldg((const float4*) (x + gk)) : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            const int k = k0 + lane * 32;
            const bool ok = k < K;
            const uint4 q0 = (ok && ok0) ? __ldg((const uint4*) (r0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint4 q1 = (ok && ok1) ? __ldg((const uint4*) (r1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint16_t sc0 = (ok && ok0) ? __ldg((const uint16_t*) (s0_base + (k >> 4))) : 0;
            const uint16_t sc1 = (ok && ok1) ? __ldg((const uint16_t*) (s1_base + (k >> 4))) : 0;
            {
                const float4 x0 = xs[0][lane], x1 = xs[1][lane], x2 = xs[2][lane], x3 = xs[3][lane];
                if (ok && ok0) a0 = fmaf(ue4m3_to_f32(sc0 & 0xFFu), dot16_nv4_r(q0.x, q0.y, x0, x1, x2, x3, lut), a0);
                if (ok && ok1) a1 = fmaf(ue4m3_to_f32(sc1 & 0xFFu), dot16_nv4_r(q1.x, q1.y, x0, x1, x2, x3, lut), a1);
            }
            {
                const float4 x0 = xs[4][lane], x1 = xs[5][lane], x2 = xs[6][lane], x3 = xs[7][lane];
                if (ok && ok0) a0 = fmaf(ue4m3_to_f32(sc0 >> 8), dot16_nv4_r(q0.z, q0.w, x0, x1, x2, x3, lut), a0);
                if (ok && ok1) a1 = fmaf(ue4m3_to_f32(sc1 >> 8), dot16_nv4_r(q1.z, q1.w, x0, x1, x2, x3, lut), a1);
            }
            __syncthreads();
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0) {
            if (ok0) y[n0] = a0 * w_scale;
            if (ok1) y[n1] = a1 * w_scale;
        }
        return;
    }
    const int n = blockIdx.x * 8 + w;
    if (n >= N) return;
    const float v = warp_sum(row_dot_gl<FMT>(W + (size_t) n * rb, K, x, lane));
    if (lane == 0) y[n] = v * w_scale;
}

// Grouped Q + K + V + Gate M = 1 GEMV (4 matrices sharing x_norm, 1 kernel launch!)
struct QkvgArgs {
    const uint8_t* W[4];
    size_t rb[4];
    int N[4];
    float scale[4];
    float* Y[4];
    int K;
};
template <int FMT>
__global__ void __launch_bounds__(256) k_gl_qkvg(QkvgArgs a, const float* __restrict__ x) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (FMT == GL_NV4R) {
        __shared__ float4 xs[8][33];
        auto resolve = [&](int gid, int& which, int& idx) {
            which = 0; idx = gid;
            while (which < 4 && idx >= a.N[which]) { idx -= a.N[which]; ++which; }
        };
        int w0, i0, w1, i1;
        resolve(blockIdx.x * 16 + w * 2, w0, i0);
        resolve(blockIdx.x * 16 + w * 2 + 1, w1, i1);
        const bool ok0 = w0 < 4, ok1 = w1 < 4;
        const uint8_t* r0 = ok0 ? (a.W[w0] + (size_t) i0 * a.rb[w0]) : a.W[0];
        const uint8_t* r1 = ok1 ? (a.W[w1] + (size_t) i1 * a.rb[w1]) : a.W[0];
        float* out0 = ok0 ? (a.Y[w0] + i0) : nullptr;
        float* out1 = ok1 ? (a.Y[w1] + i1) : nullptr;
        const float ysc0 = ok0 ? a.scale[w0] : 0.f;
        const float ysc1 = ok1 ? a.scale[w1] : 0.f;
        const uint8_t* s0_base = r0 + (a.K >> 1);
        const uint8_t* s1_base = r1 + (a.K >> 1);
        const float lut = e2m1_lane_val(lane);
        const int k_end = (a.K + 1023) & ~1023;
        const int t = threadIdx.x;
        const int xl = t >> 3, xj = t & 7;
        float a0 = 0.f, a1 = 0.f;
        for (int k0 = 0; k0 < k_end; k0 += 1024) {
            const int gk = k0 + t * 4;
            xs[xj][xl] = (gk < a.K) ? __ldg((const float4*) (x + gk)) : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            const int k = k0 + lane * 32;
            const bool ok = k < a.K;
            const uint4 q0 = (ok && out0) ? __ldg((const uint4*) (r0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint4 q1 = (ok && out1) ? __ldg((const uint4*) (r1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint16_t sc0 = (ok && out0) ? __ldg((const uint16_t*) (s0_base + (k >> 4))) : 0;
            const uint16_t sc1 = (ok && out1) ? __ldg((const uint16_t*) (s1_base + (k >> 4))) : 0;
            {
                const float4 x0 = xs[0][lane], x1 = xs[1][lane], x2 = xs[2][lane], x3 = xs[3][lane];
                if (ok && out0) a0 = fmaf(ue4m3_to_f32(sc0 & 0xFFu), dot16_nv4_r(q0.x, q0.y, x0, x1, x2, x3, lut), a0);
                if (ok && out1) a1 = fmaf(ue4m3_to_f32(sc1 & 0xFFu), dot16_nv4_r(q1.x, q1.y, x0, x1, x2, x3, lut), a1);
            }
            {
                const float4 x0 = xs[4][lane], x1 = xs[5][lane], x2 = xs[6][lane], x3 = xs[7][lane];
                if (ok && out0) a0 = fmaf(ue4m3_to_f32(sc0 >> 8), dot16_nv4_r(q0.z, q0.w, x0, x1, x2, x3, lut), a0);
                if (ok && out1) a1 = fmaf(ue4m3_to_f32(sc1 >> 8), dot16_nv4_r(q1.z, q1.w, x0, x1, x2, x3, lut), a1);
            }
            __syncthreads();
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0) {
            if (out0) *out0 = a0 * ysc0;
            if (out1) *out1 = a1 * ysc1;
        }
        return;
    }
    int idx = blockIdx.x * 8 + w;
    int which = 0;
    while (which < 4 && idx >= a.N[which]) { idx -= a.N[which]; ++which; }
    if (which >= 4) return;
    const float v = warp_sum(row_dot_gl<FMT>(a.W[which] + (size_t) idx * a.rb[which], a.K, x, lane));
    if (lane == 0) a.Y[which][idx] = v * a.scale[which];
}

// Fused FFN gate + up + SiLU M = 1 GEMV: y[n] = silu((Wg[n].x)*sg) * ((Wu[n].x)*su)
template <int FMT>
__global__ void __launch_bounds__(256) k_gl_gate_up_silu(const uint8_t* __restrict__ Wg, float sg,
                                                         const uint8_t* __restrict__ Wu, float su,
                                                         size_t rb, int N, int K,
                                                         const float* __restrict__ x, float* __restrict__ y) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + w;
    if constexpr (FMT == GL_NV4R) {
        __shared__ float4 xs[8][33];
        const bool okn = n < N;
        const uint8_t* r0 = okn ? (Wg + (size_t) n * rb) : Wg;
        const uint8_t* r1 = okn ? (Wu + (size_t) n * rb) : Wu;
        const uint8_t* s0_base = r0 + (K >> 1);
        const uint8_t* s1_base = r1 + (K >> 1);
        const float lut = e2m1_lane_val(lane);
        const int k_end = (K + 1023) & ~1023;
        const int t = threadIdx.x;
        const int xl = t >> 3, xj = t & 7;
        float g = 0.f, u = 0.f;
        for (int k0 = 0; k0 < k_end; k0 += 1024) {
            const int gk = k0 + t * 4;
            xs[xj][xl] = (gk < K) ? __ldg((const float4*) (x + gk)) : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            const int k = k0 + lane * 32;
            const bool ok = k < K && okn;
            const uint4 q0 = ok ? __ldg((const uint4*) (r0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint4 q1 = ok ? __ldg((const uint4*) (r1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint16_t sc0 = ok ? __ldg((const uint16_t*) (s0_base + (k >> 4))) : 0;
            const uint16_t sc1 = ok ? __ldg((const uint16_t*) (s1_base + (k >> 4))) : 0;
            {
                const float4 x0 = xs[0][lane], x1 = xs[1][lane], x2 = xs[2][lane], x3 = xs[3][lane];
                if (ok) {
                    g = fmaf(ue4m3_to_f32(sc0 & 0xFFu), dot16_nv4_r(q0.x, q0.y, x0, x1, x2, x3, lut), g);
                    u = fmaf(ue4m3_to_f32(sc1 & 0xFFu), dot16_nv4_r(q1.x, q1.y, x0, x1, x2, x3, lut), u);
                }
            }
            {
                const float4 x0 = xs[4][lane], x1 = xs[5][lane], x2 = xs[6][lane], x3 = xs[7][lane];
                if (ok) {
                    g = fmaf(ue4m3_to_f32(sc0 >> 8), dot16_nv4_r(q0.z, q0.w, x0, x1, x2, x3, lut), g);
                    u = fmaf(ue4m3_to_f32(sc1 >> 8), dot16_nv4_r(q1.z, q1.w, x0, x1, x2, x3, lut), u);
                }
            }
            __syncthreads();
        }
        g = warp_sum(g) * sg;
        u = warp_sum(u) * su;
        if (lane == 0 && okn) {
            const float silu_g = g / (1.f + expf(-g));
            y[n] = silu_g * u;
        }
        return;
    }
    if (n >= N) return;
    const float g = warp_sum(row_dot_gl<FMT>(Wg + (size_t) n * rb, K, x, lane)) * sg;
    const float u = warp_sum(row_dot_gl<FMT>(Wu + (size_t) n * rb, K, x, lane)) * su;
    if (lane == 0) {
        const float silu_g = g / (1.f + expf(-g));
        y[n] = silu_g * u;
    }
}

// LM head M = 1 GEMV with logit_scale + softcap + per-block argmax
template <int FMT>
__global__ void __launch_bounds__(256) k_gl_lmhead(const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
                                                   const float* __restrict__ x, float* __restrict__ logits,
                                                   float logit_scale, float softcap, int row_off,
                                                   float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (FMT == GL_NV4R) {
        __shared__ float4 xs[8][33];
        const int n0 = blockIdx.x * 16 + w * 2;
        const int n1 = n0 + 1;
        const bool ok0 = n0 < N, ok1 = n1 < N;
        const uint8_t* r0 = ok0 ? (W + (size_t) n0 * rb) : W;
        const uint8_t* r1 = ok1 ? (W + (size_t) n1 * rb) : W;
        const uint8_t* s0_base = r0 + (K >> 1);
        const uint8_t* s1_base = r1 + (K >> 1);
        const float lut = e2m1_lane_val(lane);
        const int k_end = (K + 1023) & ~1023;
        const int t = threadIdx.x;
        const int xl = t >> 3, xj = t & 7;
        float a0 = 0.f, a1 = 0.f;
        for (int k0 = 0; k0 < k_end; k0 += 1024) {
            const int gk = k0 + t * 4;
            xs[xj][xl] = (gk < K) ? __ldg((const float4*) (x + gk)) : make_float4(0.f, 0.f, 0.f, 0.f);
            __syncthreads();
            const int k = k0 + lane * 32;
            const bool ok = k < K;
            const uint4 q0 = (ok && ok0) ? __ldg((const uint4*) (r0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint4 q1 = (ok && ok1) ? __ldg((const uint4*) (r1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint16_t sc0 = (ok && ok0) ? __ldg((const uint16_t*) (s0_base + (k >> 4))) : 0;
            const uint16_t sc1 = (ok && ok1) ? __ldg((const uint16_t*) (s1_base + (k >> 4))) : 0;
            {
                const float4 x0 = xs[0][lane], x1 = xs[1][lane], x2 = xs[2][lane], x3 = xs[3][lane];
                if (ok && ok0) a0 = fmaf(ue4m3_to_f32(sc0 & 0xFFu), dot16_nv4_r(q0.x, q0.y, x0, x1, x2, x3, lut), a0);
                if (ok && ok1) a1 = fmaf(ue4m3_to_f32(sc1 & 0xFFu), dot16_nv4_r(q1.x, q1.y, x0, x1, x2, x3, lut), a1);
            }
            {
                const float4 x0 = xs[4][lane], x1 = xs[5][lane], x2 = xs[6][lane], x3 = xs[7][lane];
                if (ok && ok0) a0 = fmaf(ue4m3_to_f32(sc0 >> 8), dot16_nv4_r(q0.z, q0.w, x0, x1, x2, x3, lut), a0);
                if (ok && ok1) a1 = fmaf(ue4m3_to_f32(sc1 >> 8), dot16_nv4_r(q1.z, q1.w, x0, x1, x2, x3, lut), a1);
            }
            __syncthreads();
        }
        float v0 = -1e30f, v1 = -1e30f;
        const float sc = w_scale * logit_scale;
        if (ok0) {
            v0 = warp_sum(a0) * sc;
            if (softcap > 0.f) v0 = softcap * tanhf(v0 / softcap);
            if (lane == 0 && logits) logits[n0] = v0;
        }
        if (ok1) {
            v1 = warp_sum(a1) * sc;
            if (softcap > 0.f) v1 = softcap * tanhf(v1 / softcap);
            if (lane == 0 && logits) logits[n1] = v1;
        }
        if (lane == 0) {
            if (v0 >= v1) { sv[w] = v0; si[w] = ok0 ? (row_off + n0) : -1; }
            else          { sv[w] = v1; si[w] = ok1 ? (row_off + n1) : -1; }
        }
        __syncthreads();
        if (threadIdx.x == 0 && blk_val) {
            float bv = sv[0]; int32_t bi = si[0];
            for (int i = 1; i < 8; ++i) if (sv[i] > bv) { bv = sv[i]; bi = si[i]; }
            blk_val[blockIdx.x] = bv;
            blk_idx[blockIdx.x] = bi;
        }
        return;
    }
    const int n = blockIdx.x * 8 + w;
    float v = -1e30f;
    if (n < N) {
        v = warp_sum(row_dot_gl<FMT>(W + (size_t) n * rb, K, x, lane)) * w_scale * logit_scale;
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        if (lane == 0 && logits) logits[n] = v;
    }
    if (lane == 0) { sv[w] = v; si[w] = n < N ? (row_off + n) : -1; }
    __syncthreads();
    if (threadIdx.x == 0 && blk_val) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int i = 1; i < 8; ++i) if (sv[i] > bv) { bv = sv[i]; bi = si[i]; }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

// =========================================================================
// High-bandwidth M = 1 NV4P GEMV kernels (438-506 GB/s on sm_60!)
// Uses nibble-paired E2M1 === IEEE_FP16 * 2^-14 (nv4p_h0..h3, 3 ALU ops/half2),
// branchless ue4m3_to_h2_32, bank-conflict-free full-sX (1 barrier per block!), and HFMA2!
// =========================================================================

// Persistent/Grid NV4P GEMV for K <= 16384 (sX fits in shared memory: K=6656 -> 14 KB, K=9984 -> 20 KB)
template <int NR, int LPR, bool PERSIST>
__global__ void __launch_bounds__(256) k_gl_gemv_nv4p(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ d_xscale, float* __restrict__ Y) {
    constexpr int NW = 8;
    constexpr int RPW = 32 / LPR;
    constexpr int TILE_K = LPR * 32;
    constexpr int TILE_U4 = TILE_K / 8;
    extern __shared__ uint4 sX[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane / LPR;
    const int t = lane % LPR;
    const int K8 = K >> 3;
    const int n_tiles = (K + TILE_K - 1) / TILE_K;
    const uint4* X4 = (const uint4*) Xh2;

    const int total_u4 = n_tiles * TILE_U4;
    for (int i = tid; i < total_u4; i += 256) {
        const int tile = i / TILE_U4;
        const int rem = i % TILE_U4;
        const int lx = rem >> 2;
        const int j = rem & 3;
        sX[(tile * 4 + j) * LPR + lx] = (i < K8) ? __ldg(X4 + i) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int kh = K >> 1;
    const float sc = 64.f * w_scale * (*d_xscale);
    const int start_row = (blockIdx.x * (NW * RPW) + warp * RPW + grp) * NR;
    const int step_rows = PERSIST ? (gridDim.x * NW * RPW * NR) : N;

    for (int r_base = start_row; r_base < N; r_base += step_rows) {
        const uint8_t* r_ptr[NR];
        const uint8_t* s_ptr[NR];
        bool ok[NR];
        __half2 acc[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            ok[r] = (r_base + r) < N;
            r_ptr[r] = ok[r] ? (W + (size_t) (r_base + r) * rb) : W;
            s_ptr[r] = r_ptr[r] + kh;
            acc[r] = __float2half2_rn(0.f);
        }
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k = tile * TILE_K + t * 32;
            const bool kok = k < K;
            uint4 qv[NR];
            uint16_t sv[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                if (kok && ok[r]) {
                    qv[r] = __ldg((const uint4*) (r_ptr[r] + (k >> 1)));
                    sv[r] = __ldg((const uint16_t*) (s_ptr[r] + (k >> 4)));
                } else { qv[r] = make_uint4(0, 0, 0, 0); sv[r] = 0; }
            }
            const uint4* st = sX + tile * TILE_U4 + t;
            {
                const uint4 xv0 = st[0], xv1 = st[LPR];
                const __half2 x0 = gl_h2_u32(xv0.x), x1 = gl_h2_u32(xv0.y), x2 = gl_h2_u32(xv0.z), x3 = gl_h2_u32(xv0.w);
                const __half2 x4 = gl_h2_u32(xv1.x), x5 = gl_h2_u32(xv1.y), x6 = gl_h2_u32(xv1.z), x7 = gl_h2_u32(xv1.w);
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const uint32_t q0 = qv[r].x, q1 = qv[r].y;
                    __half2 d0 = __hmul2(nv4p_h0(q0), x0);
                    d0 = __hfma2(nv4p_h1(q0), x1, d0);
                    d0 = __hfma2(nv4p_h2(q0), x2, d0);
                    d0 = __hfma2(nv4p_h3(q0), x3, d0);
                    d0 = __hfma2(nv4p_h0(q1), x4, d0);
                    d0 = __hfma2(nv4p_h1(q1), x5, d0);
                    d0 = __hfma2(nv4p_h2(q1), x6, d0);
                    d0 = __hfma2(nv4p_h3(q1), x7, d0);
                    acc[r] = __hfma2(d0, ue4m3_to_h2_32(sv[r] & 0xFFu), acc[r]);
                }
            }
            {
                const uint4 xv2 = st[2 * LPR], xv3 = st[3 * LPR];
                const __half2 x8 = gl_h2_u32(xv2.x), x9 = gl_h2_u32(xv2.y), xa = gl_h2_u32(xv2.z), xb = gl_h2_u32(xv2.w);
                const __half2 xc = gl_h2_u32(xv3.x), xd = gl_h2_u32(xv3.y), xe = gl_h2_u32(xv3.z), xf = gl_h2_u32(xv3.w);
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const uint32_t q2 = qv[r].z, q3 = qv[r].w;
                    __half2 d1 = __hmul2(nv4p_h0(q2), x8);
                    d1 = __hfma2(nv4p_h1(q2), x9, d1);
                    d1 = __hfma2(nv4p_h2(q2), xa, d1);
                    d1 = __hfma2(nv4p_h3(q2), xb, d1);
                    d1 = __hfma2(nv4p_h0(q3), xc, d1);
                    d1 = __hfma2(nv4p_h1(q3), xd, d1);
                    d1 = __hfma2(nv4p_h2(q3), xe, d1);
                    d1 = __hfma2(nv4p_h3(q3), xf, d1);
                    acc[r] = __hfma2(d1, ue4m3_to_h2_32(sv[r] >> 8), acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (!ok[r]) continue;
            const float2 f2 = __half22float2(acc[r]);
            float v = f2.x + f2.y;
            if constexpr (LPR >= 32) v += __shfl_xor_sync(0xffffffffu, v, 16);
            if constexpr (LPR >= 16) v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (t == 0) Y[r_base + r] = v * sc;
        }
        if constexpr (!PERSIST) break;
    }
}

// L1-cached NV4P GEMV for very large K > 16384 (e.g. DFlash-2 fc K = 33280), with periodic FP32 flush!
__global__ void __launch_bounds__(256) k_gl_gemv_nv4p_l1(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ d_xscale, float* __restrict__ Y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r_base = (blockIdx.x * 8 + warp) * 2;
    const int kh = K >> 1;
    const uint8_t* r_ptr[2];
    const uint8_t* s_ptr[2];
    bool ok[2];
    float facc[2] = {0.f, 0.f};
    __half2 hacc[2] = {__float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        ok[r] = (r_base + r) < N;
        r_ptr[r] = ok[r] ? (W + (size_t) (r_base + r) * rb) : W;
        s_ptr[r] = r_ptr[r] + kh;
    }
    const uint4* X4 = (const uint4*) Xh2;
    const int n_tiles = (K + 1023) >> 10;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k = (tile << 10) + lane * 32;
        if (k < K) {
            const int x4i = k >> 3;
            const uint4 xv0 = __ldg(X4 + x4i + 0), xv1 = __ldg(X4 + x4i + 1);
            const uint4 xv2 = __ldg(X4 + x4i + 2), xv3 = __ldg(X4 + x4i + 3);
            const __half2 x0 = gl_h2_u32(xv0.x), x1 = gl_h2_u32(xv0.y), x2 = gl_h2_u32(xv0.z), x3 = gl_h2_u32(xv0.w);
            const __half2 x4 = gl_h2_u32(xv1.x), x5 = gl_h2_u32(xv1.y), x6 = gl_h2_u32(xv1.z), x7 = gl_h2_u32(xv1.w);
            const __half2 x8 = gl_h2_u32(xv2.x), x9 = gl_h2_u32(xv2.y), xa = gl_h2_u32(xv2.z), xb = gl_h2_u32(xv2.w);
            const __half2 xc = gl_h2_u32(xv3.x), xd = gl_h2_u32(xv3.y), xe = gl_h2_u32(xv3.z), xf = gl_h2_u32(xv3.w);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (!ok[r]) continue;
                const uint4 qv = __ldg((const uint4*) (r_ptr[r] + (k >> 1)));
                const uint16_t sv = __ldg((const uint16_t*) (s_ptr[r] + (k >> 4)));
                __half2 d0 = __hmul2(nv4p_h0(qv.x), x0);
                d0 = __hfma2(nv4p_h1(qv.x), x1, d0); d0 = __hfma2(nv4p_h2(qv.x), x2, d0); d0 = __hfma2(nv4p_h3(qv.x), x3, d0);
                d0 = __hfma2(nv4p_h0(qv.y), x4, d0); d0 = __hfma2(nv4p_h1(qv.y), x5, d0); d0 = __hfma2(nv4p_h2(qv.y), x6, d0); d0 = __hfma2(nv4p_h3(qv.y), x7, d0);
                hacc[r] = __hfma2(d0, ue4m3_to_h2_32(sv & 0xFFu), hacc[r]);
                __half2 d1 = __hmul2(nv4p_h0(qv.z), x8);
                d1 = __hfma2(nv4p_h1(qv.z), x9, d1); d1 = __hfma2(nv4p_h2(qv.z), xa, d1); d1 = __hfma2(nv4p_h3(qv.z), xb, d1);
                d1 = __hfma2(nv4p_h0(qv.w), xc, d1); d1 = __hfma2(nv4p_h1(qv.w), xd, d1); d1 = __hfma2(nv4p_h2(qv.w), xe, d1); d1 = __hfma2(nv4p_h3(qv.w), xf, d1);
                hacc[r] = __hfma2(d1, ue4m3_to_h2_32(sv >> 8), hacc[r]);
            }
        }
        if ((tile & 7) == 7 || tile + 1 == n_tiles) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float2 f2 = __half22float2(hacc[r]);
                facc[r] += f2.x + f2.y;
                hacc[r] = __float2half2_rn(0.f);
            }
        }
    }
    const float sc = 64.f * w_scale * (*d_xscale);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!ok[r]) continue;
        const float v = warp_sum(facc[r]);
        if (lane == 0) Y[r_base + r] = v * sc;
    }
}

// Grouped Q + K + V + Gate M = 1 NV4P GEMV (persistent, bank-conflict-free full-sX, 16 lanes/row, 2 rows/half-warp!)
__global__ void __launch_bounds__(256) k_gl_qkvg_nv4p(
        QkvgArgs a, const __half2* __restrict__ Xh2, const float* __restrict__ d_xscale) {
    constexpr int TILE_K = 512, TILE_U4 = 64;
    extern __shared__ uint4 sX[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int hw = lane >> 4, t = lane & 15;
    const int K = a.K, K8 = K >> 3, kh = K >> 1;
    const int n_tiles = (K + TILE_K - 1) / TILE_K;
    const uint4* X4 = (const uint4*) Xh2;

    const int total_u4 = n_tiles * TILE_U4;
    for (int i = tid; i < total_u4; i += 256) {
        const int tile = i >> 6, rem = i & 63, lx = rem >> 2, j = rem & 3;
        sX[(tile * 4 + j) * 16 + lx] = (i < K8) ? __ldg(X4 + i) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int n0 = a.N[0], n01 = n0 + a.N[1], n012 = n01 + a.N[2], tot = n012 + a.N[3];
    const float xsc = 64.f * (*d_xscale);
    const int step_rows = gridDim.x * 32;

    for (int r_base = (blockIdx.x * 16 + warp * 2 + hw) * 2; r_base < tot; r_base += step_rows) {
        const uint8_t* r_ptr[2];
        const uint8_t* s_ptr[2];
        bool ok[2];
        __half2 acc[2] = {__float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int g = r_base + r;
            ok[r] = g < tot;
            if (ok[r]) {
                int w_id, idx;
                if (g < n0)        { w_id = 0; idx = g; }
                else if (g < n01)  { w_id = 1; idx = g - n0; }
                else if (g < n012) { w_id = 2; idx = g - n01; }
                else               { w_id = 3; idx = g - n012; }
                r_ptr[r] = a.W[w_id] + (size_t) idx * a.rb[w_id];
                s_ptr[r] = r_ptr[r] + kh;
            } else {
                r_ptr[r] = a.W[0]; s_ptr[r] = a.W[0] + kh;
            }
        }
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k = (tile << 9) + t * 32;
            const bool kok = k < K;
            uint4 qv[2]; uint16_t sv[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (kok && ok[r]) {
                    qv[r] = __ldg((const uint4*) (r_ptr[r] + (k >> 1)));
                    sv[r] = __ldg((const uint16_t*) (s_ptr[r] + (k >> 4)));
                } else { qv[r] = make_uint4(0, 0, 0, 0); sv[r] = 0; }
            }
            const uint4* st = sX + (tile << 6) + t;
            {
                const uint4 xv0 = st[0], xv1 = st[16];
                const __half2 x0 = gl_h2_u32(xv0.x), x1 = gl_h2_u32(xv0.y), x2 = gl_h2_u32(xv0.z), x3 = gl_h2_u32(xv0.w);
                const __half2 x4 = gl_h2_u32(xv1.x), x5 = gl_h2_u32(xv1.y), x6 = gl_h2_u32(xv1.z), x7 = gl_h2_u32(xv1.w);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint32_t q0 = qv[r].x, q1 = qv[r].y;
                    __half2 d0 = __hmul2(nv4p_h0(q0), x0);
                    d0 = __hfma2(nv4p_h1(q0), x1, d0); d0 = __hfma2(nv4p_h2(q0), x2, d0); d0 = __hfma2(nv4p_h3(q0), x3, d0);
                    d0 = __hfma2(nv4p_h0(q1), x4, d0); d0 = __hfma2(nv4p_h1(q1), x5, d0); d0 = __hfma2(nv4p_h2(q1), x6, d0); d0 = __hfma2(nv4p_h3(q1), x7, d0);
                    acc[r] = __hfma2(d0, ue4m3_to_h2_32(sv[r] & 0xFFu), acc[r]);
                }
            }
            {
                const uint4 xv2 = st[32], xv3 = st[48];
                const __half2 x8 = gl_h2_u32(xv2.x), x9 = gl_h2_u32(xv2.y), xa = gl_h2_u32(xv2.z), xb = gl_h2_u32(xv2.w);
                const __half2 xc = gl_h2_u32(xv3.x), xd = gl_h2_u32(xv3.y), xe = gl_h2_u32(xv3.z), xf = gl_h2_u32(xv3.w);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint32_t q2 = qv[r].z, q3 = qv[r].w;
                    __half2 d1 = __hmul2(nv4p_h0(q2), x8);
                    d1 = __hfma2(nv4p_h1(q2), x9, d1); d1 = __hfma2(nv4p_h2(q2), xa, d1); d1 = __hfma2(nv4p_h3(q2), xb, d1);
                    d1 = __hfma2(nv4p_h0(q3), xc, d1); d1 = __hfma2(nv4p_h1(q3), xd, d1); d1 = __hfma2(nv4p_h2(q3), xe, d1); d1 = __hfma2(nv4p_h3(q3), xf, d1);
                    acc[r] = __hfma2(d1, ue4m3_to_h2_32(sv[r] >> 8), acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!ok[r]) continue;
            const float2 f2 = __half22float2(acc[r]);
            float v = f2.x + f2.y;
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (t == 0) {
                const int g = r_base + r;
                int w_id, idx;
                if (g < n0)        { w_id = 0; idx = g; }
                else if (g < n01)  { w_id = 1; idx = g - n0; }
                else if (g < n012) { w_id = 2; idx = g - n01; }
                else               { w_id = 3; idx = g - n012; }
                a.Y[w_id][idx] = v * (a.scale[w_id] * xsc);
            }
        }
    }
}

// Fused FFN gate + up + SiLU M = 1 NV4P GEMV (persistent, bank-conflict-free full-sX, 16 lanes/row -> 465 GB/s!)
__global__ void __launch_bounds__(256) k_gl_gate_up_silu_nv4p(
        const uint8_t* __restrict__ Wg, float sg, const uint8_t* __restrict__ Wu, float su,
        size_t rb, int N, int K,
        const __half2* __restrict__ Xh2, const float* __restrict__ d_xscale, float* __restrict__ Y) {
    constexpr int TILE_K = 512, TILE_U4 = 64;
    extern __shared__ uint4 sX[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int hw = lane >> 4, t = lane & 15;
    const int K8 = K >> 3, kh = K >> 1;
    const int n_tiles = (K + TILE_K - 1) / TILE_K;
    const uint4* X4 = (const uint4*) Xh2;

    const int total_u4 = n_tiles * TILE_U4;
    for (int i = tid; i < total_u4; i += 256) {
        const int tile = i >> 6, rem = i & 63, lx = rem >> 2, j = rem & 3;
        sX[(tile * 4 + j) * 16 + lx] = (i < K8) ? __ldg(X4 + i) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const float xsc = 64.f * (*d_xscale);
    const float wsg = sg * xsc, wsu = su * xsc;
    const int step_ch = gridDim.x * 16;

    for (int ch = blockIdx.x * 16 + warp * 2 + hw; ch < N; ch += step_ch) {
        const uint8_t* rg = Wg + (size_t) ch * rb;
        const uint8_t* ru = Wu + (size_t) ch * rb;
        const uint8_t* sg_p = rg + kh;
        const uint8_t* su_p = ru + kh;
        __half2 ag = __float2half2_rn(0.f), au = __float2half2_rn(0.f);

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int k = (tile << 9) + t * 32;
            const bool kok = k < K;
            const uint4 qg = kok ? __ldg((const uint4*) (rg + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint4 qu = kok ? __ldg((const uint4*) (ru + (k >> 1))) : make_uint4(0, 0, 0, 0);
            const uint16_t scg = kok ? __ldg((const uint16_t*) (sg_p + (k >> 4))) : 0;
            const uint16_t scu = kok ? __ldg((const uint16_t*) (su_p + (k >> 4))) : 0;
            const uint4* st = sX + (tile << 6) + t;
            {
                const uint4 xv0 = st[0], xv1 = st[16];
                const __half2 x0 = gl_h2_u32(xv0.x), x1 = gl_h2_u32(xv0.y), x2 = gl_h2_u32(xv0.z), x3 = gl_h2_u32(xv0.w);
                const __half2 x4 = gl_h2_u32(xv1.x), x5 = gl_h2_u32(xv1.y), x6 = gl_h2_u32(xv1.z), x7 = gl_h2_u32(xv1.w);
                __half2 dg = __hmul2(nv4p_h0(qg.x), x0);
                dg = __hfma2(nv4p_h1(qg.x), x1, dg); dg = __hfma2(nv4p_h2(qg.x), x2, dg); dg = __hfma2(nv4p_h3(qg.x), x3, dg);
                dg = __hfma2(nv4p_h0(qg.y), x4, dg); dg = __hfma2(nv4p_h1(qg.y), x5, dg); dg = __hfma2(nv4p_h2(qg.y), x6, dg); dg = __hfma2(nv4p_h3(qg.y), x7, dg);
                ag = __hfma2(dg, ue4m3_to_h2_32(scg & 0xFFu), ag);

                __half2 du = __hmul2(nv4p_h0(qu.x), x0);
                du = __hfma2(nv4p_h1(qu.x), x1, du); du = __hfma2(nv4p_h2(qu.x), x2, du); du = __hfma2(nv4p_h3(qu.x), x3, du);
                du = __hfma2(nv4p_h0(qu.y), x4, du); du = __hfma2(nv4p_h1(qu.y), x5, du); du = __hfma2(nv4p_h2(qu.y), x6, du); du = __hfma2(nv4p_h3(qu.y), x7, du);
                au = __hfma2(du, ue4m3_to_h2_32(scu & 0xFFu), au);
            }
            {
                const uint4 xv2 = st[32], xv3 = st[48];
                const __half2 x8 = gl_h2_u32(xv2.x), x9 = gl_h2_u32(xv2.y), xa = gl_h2_u32(xv2.z), xb = gl_h2_u32(xv2.w);
                const __half2 xc = gl_h2_u32(xv3.x), xd = gl_h2_u32(xv3.y), xe = gl_h2_u32(xv3.z), xf = gl_h2_u32(xv3.w);
                __half2 dg = __hmul2(nv4p_h0(qg.z), x8);
                dg = __hfma2(nv4p_h1(qg.z), x9, dg); dg = __hfma2(nv4p_h2(qg.z), xa, dg); dg = __hfma2(nv4p_h3(qg.z), xb, dg);
                dg = __hfma2(nv4p_h0(qg.w), xc, dg); dg = __hfma2(nv4p_h1(qg.w), xd, dg); dg = __hfma2(nv4p_h2(qg.w), xe, dg); dg = __hfma2(nv4p_h3(qg.w), xf, dg);
                ag = __hfma2(dg, ue4m3_to_h2_32(scg >> 8), ag);

                __half2 du = __hmul2(nv4p_h0(qu.z), x8);
                du = __hfma2(nv4p_h1(qu.z), x9, du); du = __hfma2(nv4p_h2(qu.z), xa, du); du = __hfma2(nv4p_h3(qu.z), xb, du);
                du = __hfma2(nv4p_h0(qu.w), xc, du); du = __hfma2(nv4p_h1(qu.w), xd, du); du = __hfma2(nv4p_h2(qu.w), xe, du); du = __hfma2(nv4p_h3(qu.w), xf, du);
                au = __hfma2(du, ue4m3_to_h2_32(scu >> 8), au);
            }
        }
        const float2 fg = __half22float2(ag), fu = __half22float2(au);
        float vg = fg.x + fg.y, vu = fu.x + fu.y;
        vg += __shfl_xor_sync(0xffffffffu, vg, 8); vg += __shfl_xor_sync(0xffffffffu, vg, 4);
        vg += __shfl_xor_sync(0xffffffffu, vg, 2); vg += __shfl_xor_sync(0xffffffffu, vg, 1);
        vu += __shfl_xor_sync(0xffffffffu, vu, 8); vu += __shfl_xor_sync(0xffffffffu, vu, 4);
        vu += __shfl_xor_sync(0xffffffffu, vu, 2); vu += __shfl_xor_sync(0xffffffffu, vu, 1);
        if (t == 0) {
            const float g = vg * wsg, u = vu * wsu;
            Y[ch] = (g / (1.f + expf(-g))) * u;
        }
    }
}

// LM head M = 1 NV4P GEMV (lo<8,2,32> grid -> 506 GB/s!) with logit_scale + softcap + per-block argmax
__global__ void __launch_bounds__(256) k_gl_lmhead_nv4p(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ d_xscale,
        float* __restrict__ logits, float logit_scale, float softcap, int row_off,
        float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    extern __shared__ uint4 sX[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int K8 = K >> 3, kh = K >> 1;
    const int n_tiles = (K + 1023) >> 10;
    const uint4* X4 = (const uint4*) Xh2;

    const int total_u4 = n_tiles * 128;
    for (int i = tid; i < total_u4; i += 256) {
        const int tile = i >> 7, rem = i & 127, lx = rem >> 2, j = rem & 3;
        sX[(tile * 4 + j) * 32 + lx] = (i < K8) ? __ldg(X4 + i) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int n0 = blockIdx.x * 16 + warp * 2;
    const int n1 = n0 + 1;
    const bool ok0 = n0 < N, ok1 = n1 < N;
    const uint8_t* r0 = ok0 ? (W + (size_t) n0 * rb) : W;
    const uint8_t* r1 = ok1 ? (W + (size_t) n1 * rb) : W;
    const uint8_t* s0_p = r0 + kh;
    const uint8_t* s1_p = r1 + kh;
    __half2 a0 = __float2half2_rn(0.f), a1 = __float2half2_rn(0.f);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k = (tile << 10) + lane * 32;
        const bool kok = k < K;
        const uint4 q0 = (kok && ok0) ? __ldg((const uint4*) (r0 + (k >> 1))) : make_uint4(0, 0, 0, 0);
        const uint4 q1 = (kok && ok1) ? __ldg((const uint4*) (r1 + (k >> 1))) : make_uint4(0, 0, 0, 0);
        const uint16_t sc0 = (kok && ok0) ? __ldg((const uint16_t*) (s0_p + (k >> 4))) : 0;
        const uint16_t sc1 = (kok && ok1) ? __ldg((const uint16_t*) (s1_p + (k >> 4))) : 0;
        const uint4* st = sX + (tile << 7) + lane;
        {
            const uint4 xv0 = st[0], xv1 = st[32];
            const __half2 x0 = gl_h2_u32(xv0.x), x1 = gl_h2_u32(xv0.y), x2 = gl_h2_u32(xv0.z), x3 = gl_h2_u32(xv0.w);
            const __half2 x4 = gl_h2_u32(xv1.x), x5 = gl_h2_u32(xv1.y), x6 = gl_h2_u32(xv1.z), x7 = gl_h2_u32(xv1.w);
            __half2 d0 = __hmul2(nv4p_h0(q0.x), x0);
            d0 = __hfma2(nv4p_h1(q0.x), x1, d0); d0 = __hfma2(nv4p_h2(q0.x), x2, d0); d0 = __hfma2(nv4p_h3(q0.x), x3, d0);
            d0 = __hfma2(nv4p_h0(q0.y), x4, d0); d0 = __hfma2(nv4p_h1(q0.y), x5, d0); d0 = __hfma2(nv4p_h2(q0.y), x6, d0); d0 = __hfma2(nv4p_h3(q0.y), x7, d0);
            a0 = __hfma2(d0, ue4m3_to_h2_32(sc0 & 0xFFu), a0);

            __half2 d1 = __hmul2(nv4p_h0(q1.x), x0);
            d1 = __hfma2(nv4p_h1(q1.x), x1, d1); d1 = __hfma2(nv4p_h2(q1.x), x2, d1); d1 = __hfma2(nv4p_h3(q1.x), x3, d1);
            d1 = __hfma2(nv4p_h0(q1.y), x4, d1); d1 = __hfma2(nv4p_h1(q1.y), x5, d1); d1 = __hfma2(nv4p_h2(q1.y), x6, d1); d1 = __hfma2(nv4p_h3(q1.y), x7, d1);
            a1 = __hfma2(d1, ue4m3_to_h2_32(sc1 & 0xFFu), a1);
        }
        {
            const uint4 xv2 = st[64], xv3 = st[96];
            const __half2 x8 = gl_h2_u32(xv2.x), x9 = gl_h2_u32(xv2.y), xa = gl_h2_u32(xv2.z), xb = gl_h2_u32(xv2.w);
            const __half2 xc = gl_h2_u32(xv3.x), xd = gl_h2_u32(xv3.y), xe = gl_h2_u32(xv3.z), xf = gl_h2_u32(xv3.w);
            __half2 d0 = __hmul2(nv4p_h0(q0.z), x8);
            d0 = __hfma2(nv4p_h1(q0.z), x9, d0); d0 = __hfma2(nv4p_h2(q0.z), xa, d0); d0 = __hfma2(nv4p_h3(q0.z), xb, d0);
            d0 = __hfma2(nv4p_h0(q0.w), xc, d0); d0 = __hfma2(nv4p_h1(q0.w), xd, d0); d0 = __hfma2(nv4p_h2(q0.w), xe, d0); d0 = __hfma2(nv4p_h3(q0.w), xf, d0);
            a0 = __hfma2(d0, ue4m3_to_h2_32(sc0 >> 8), a0);

            __half2 d1 = __hmul2(nv4p_h0(q1.z), x8);
            d1 = __hfma2(nv4p_h1(q1.z), x9, d1); d1 = __hfma2(nv4p_h2(q1.z), xa, d1); d1 = __hfma2(nv4p_h3(q1.z), xb, d1);
            d1 = __hfma2(nv4p_h0(q1.w), xc, d1); d1 = __hfma2(nv4p_h1(q1.w), xd, d1); d1 = __hfma2(nv4p_h2(q1.w), xe, d1); d1 = __hfma2(nv4p_h3(q1.w), xf, d1);
            a1 = __hfma2(d1, ue4m3_to_h2_32(sc1 >> 8), a1);
        }
    }
    const float sc = 64.f * w_scale * (*d_xscale) * logit_scale;
    float v0 = -1e30f, v1 = -1e30f;
    if (ok0) {
        const float2 f0 = __half22float2(a0);
        v0 = warp_sum(f0.x + f0.y) * sc;
        if (softcap > 0.f) v0 = softcap * tanhf(v0 / softcap);
        if (lane == 0 && logits) logits[n0] = v0;
    }
    if (ok1) {
        const float2 f1 = __half22float2(a1);
        v1 = warp_sum(f1.x + f1.y) * sc;
        if (softcap > 0.f) v1 = softcap * tanhf(v1 / softcap);
        if (lane == 0 && logits) logits[n1] = v1;
    }
    if (lane == 0) {
        if (v0 >= v1) { sv[warp] = v0; si[warp] = ok0 ? (row_off + n0) : -1; }
        else          { sv[warp] = v1; si[warp] = ok1 ? (row_off + n1) : -1; }
    }
    __syncthreads();
    if (tid == 0 && blk_val) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int i = 1; i < 8; ++i) if (sv[i] > bv) { bv = sv[i]; bi = si[i]; }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

// Single-kernel exact GPU top-K per row (K <= 256) over N_local logits [M, N].
// Grid: (M), 512 threads/block (~50 us per row, transfers 1 KB over PCIe instead of 808 KB!).
// Uses a 2048-bin shared histogram over [row_max - 32, row_max] (or float_to_ord fallback if < K in range)
// to filter to <= 512 candidates, then selects exact top-K via parallel warp reductions.
__device__ __forceinline__ uint32_t float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__global__ void __launch_bounds__(512) k_gl_topk_rows(
        const float* __restrict__ logits, int M, int N, int row_off, int K,
        float inv_temp, float* __restrict__ out_v, int32_t* __restrict__ out_i,
        float* __restrict__ out_max, float* __restrict__ out_sum) {
    __shared__ uint32_t s_hist[2048];
    __shared__ float s_red[32];
    __shared__ float s_cv[1024];
    __shared__ int32_t s_ci[1024];
    __shared__ uint32_t s_cnt;
    __shared__ int s_thresh_bin;
    __shared__ float s_max;
    __shared__ int s_use_ord;

    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t) m * N;

    // 1. Find row max
    float lmax = -1e30f;
    for (int i = tid; i < N; i += 512) lmax = fmaxf(lmax, row[i]);
    const float rmax = block_max(lmax, s_red);
    if (tid == 0) { s_max = rmax; s_cnt = 0; s_use_ord = 0; }
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    __syncthreads();

    // 2. Build 2048-bin histogram over [rmax - 32.0f, rmax] + optional exact partition sum exp((v - rmax) / T)
    const float lo_cut = s_max - 31.984375f;
    float lsum = 0.f;
    for (int i = tid; i < N; i += 512) {
        const float v = row[i];
        if (inv_temp > 0.f) lsum += expf((v - s_max) * inv_temp);
        if (v >= lo_cut) {
            int bin = (int) ((v - lo_cut) * 64.f);
            bin = max(0, min(2047, bin));
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    if (inv_temp > 0.f && out_sum) {
        const float rsum = block_sum(lsum, s_red);
        if (tid == 0) { out_max[m] = s_max; out_sum[m] = rsum; }
    }
    __syncthreads();

    // 3. Find threshold bin from top down where cum >= K
    if (tid == 0) {
        uint32_t cum = 0;
        int tb = -1;
        for (int b = 2047; b >= 0; --b) {
            cum += s_hist[b];
            if ((int) cum >= K) { tb = b; break; }
        }
        if (tb < 0) {
            s_use_ord = 1; // fewer than K elements in [rmax-32, rmax]; use full sortable float_to_ord!
        } else {
            s_thresh_bin = tb;
        }
    }
    __syncthreads();

    if (s_use_ord) {
        for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < N; i += 512) {
            const uint32_t bin = float_to_ord(row[i]) >> 21;
            atomicAdd(&s_hist[bin], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0;
            int tb = 0;
            for (int b = 2047; b >= 0; --b) {
                cum += s_hist[b];
                if ((int) cum >= K) { tb = b; break; }
            }
            s_thresh_bin = tb;
        }
        __syncthreads();
    }

    // 4. Collect all elements strictly above s_thresh_bin first, then fill from == s_thresh_bin up to 1024
    const int tb = s_thresh_bin;
    const bool use_ord = (s_use_ord != 0);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = tid; i < N; i += 512) {
            const float v = row[i];
            int bin;
            if (use_ord) {
                bin = (int) (float_to_ord(v) >> 21);
            } else {
                if (v < lo_cut) continue;
                bin = max(0, min(2047, (int) ((v - lo_cut) * 64.f)));
            }
            const bool take = (pass == 0) ? (bin > tb) : (bin == tb);
            if (take) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < 1024u) {
                    s_cv[pos] = v;
                    s_ci[pos] = row_off + i;
                }
            }
        }
        __syncthreads();
    }

    // 5. Select exact top-K out of ncand = min(s_cnt, 1024) in shared memory!
    const int ncand = (int) min(s_cnt, 1024u);
    const int w = tid >> 5, l = tid & 31;
    __shared__ float sv_w[16];
    __shared__ int32_t si_w[16];
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f; int32_t bp = -1;
        for (int i = tid; i < ncand; i += 512) {
            if (s_cv[i] > bv) { bv = s_cv[i]; bp = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (ov > bv) { bv = ov; bp = op; }
        }
        if (l == 0) { sv_w[w] = bv; si_w[w] = bp; }
        __syncthreads();
        if (tid == 0) {
            float b = sv_w[0]; int32_t p = si_w[0];
            for (int i = 1; i < 16; ++i) if (sv_w[i] > b) { b = sv_w[i]; p = si_w[i]; }
            out_v[(size_t) m * K + k] = b;
            out_i[(size_t) m * K + k] = (p >= 0) ? s_ci[p] : 0;
            if (p >= 0) s_cv[p] = -1e30f;
        }
        __syncthreads();
    }
}

// Single-block argmax reduction over per-block winners
__global__ void k_gl_argmax_final(const float* __restrict__ bv, const int32_t* __restrict__ bi, int nb,
                                  float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    float best = -1e30f; int32_t idx = -1;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        if (bv[i] > best) { best = bv[i]; idx = bi[i]; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > best) { best = ov; idx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) { sv[w] = best; si[w] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = sv[0]; int32_t bi0 = si[0];
        for (int i = 1; i < nw; ++i) if (sv[i] > b) { b = sv[i]; bi0 = si[i]; }
        *out_val = b; *out_idx = bi0;
    }
}

// Apply logit_scale + softcap to M rows of [N] logits in-place, and compute per-row argmax
__global__ void k_gl_logits_post(float* __restrict__ logits, int M, int N, float logit_scale, float softcap,
                                 int row_off, float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    float* row = logits + (size_t) m * N;
    float best = -1e30f; int32_t bidx = -1;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = row[i] * logit_scale;
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        row[i] = v;
        if (v > best) { best = v; bidx = row_off + i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best) { best = ov; bidx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) { sv[w] = best; si[w] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0 && out_val) {
        float b = sv[0]; int32_t bi0 = si[0];
        for (int i = 1; i < nw; ++i) if (sv[i] > b) { b = sv[i]; bi0 = si[i]; }
        out_val[m] = b; out_idx[m] = bi0;
    }
}

// ---------------------------------------------------------------- QK-Norm + RoPE + KV Append
// Target model: 16 local Q heads, 1 local KV head, hd = 128.
// SWA layers: NORM RoPE (pairs 2i, 2i+1), writes FP16 K/V to ring slot (pos + m) & (swa_cap - 1).
// Global layers: NoPE, quantizes K/V to 8-bit (int8 + 4 fp16 scales per 128 dims) at slot pos + m.
// Grid: (M, nqh + 2) — blocks 0..nqh-1 do Q heads, block nqh does K, block nqh+1 does V. 128 threads/block.
__global__ void k_gl_qk_rope_append(float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                    const float* __restrict__ qnw, const float* __restrict__ knw,
                                    int M, int nqh, int hd, int pos0, const int* __restrict__ d_pos,
                                    bool is_swa, int swa_cap, float rope_base, float eps,
                                    __half* __restrict__ swa_k, __half* __restrict__ swa_v,
                                    int8_t* __restrict__ glob_kq, __half* __restrict__ glob_ks,
                                    int8_t* __restrict__ glob_vq, __half* __restrict__ glob_vs,
                                    const int* __restrict__ d_tree_depth = nullptr) {
    __shared__ float sh[128];
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (m >= M || tid >= hd) return;
    const int p0 = d_pos ? *d_pos : pos0;
    const int kv_pos = p0 + m;
    const int rope_pos = p0 + (d_tree_depth ? d_tree_depth[m] : m);

    if (bid < nqh) {
        float* qr = Q + (size_t) m * (nqh * hd) + (size_t) bid * hd;
        const float v = qr[tid];
        const float inv = rsqrtf(block_sum(v * v, red) / (float) hd + eps);
        sh[tid] = v * inv * qnw[tid];
        __syncthreads();
        if (is_swa) {
            if (tid < hd / 2) {
                const float freq = powf(rope_base, -2.f * (float) tid / (float) hd);
                const float ang = (float) rope_pos * freq;
                float s, c; __sincosf(ang, &s, &c);
                const float a = sh[2 * tid], b = sh[2 * tid + 1];
                qr[2 * tid]     = a * c - b * s;
                qr[2 * tid + 1] = a * s + b * c;
            }
        } else {
            qr[tid] = sh[tid];
        }
    } else if (bid == nqh) {
        // K head (1 local KV head)
        const float* kr = K + (size_t) m * hd;
        const float v = kr[tid];
        const float inv = rsqrtf(block_sum(v * v, red) / (float) hd + eps);
        sh[tid] = v * inv * knw[tid];
        __syncthreads();
        float val = sh[tid];
        if (is_swa) {
            const int pair = tid >> 1;
            const float freq = powf(rope_base, -2.f * (float) pair / (float) hd);
            const float ang = (float) rope_pos * freq;
            float s, c; __sincosf(ang, &s, &c);
            const float a = sh[2 * pair], b = sh[2 * pair + 1];
            val = (tid & 1) ? (a * s + b * c) : (a * c - b * s);
            const int slot = kv_pos & (swa_cap - 1);
            swa_k[(size_t) slot * hd + tid] = __float2half_rn(val);
        } else {
            // 8-bit quantization per 32-dim warp (4 sub-blocks of 32 for hd=128)
            const float amax = warp_max(fabsf(val));
            const float sc = amax > 0.f ? amax / 127.f : 0.f;
            const float isc = sc > 0.f ? 1.f / sc : 0.f;
            const int q = max(-127, min(127, __float2int_rn(val * isc)));
            glob_kq[(size_t) kv_pos * hd + tid] = (int8_t) q;
            if ((tid & 31) == 0) glob_ks[(size_t) kv_pos * (hd >> 5) + (tid >> 5)] = __float2half_rn(sc);
        }
    } else {
        // V head (1 local KV head)
        const float val = V[(size_t) m * hd + tid];
        if (is_swa) {
            const int slot = kv_pos & (swa_cap - 1);
            swa_v[(size_t) slot * hd + tid] = __float2half_rn(val);
        } else {
            const float amax = warp_max(fabsf(val));
            const float sc = amax > 0.f ? amax / 127.f : 0.f;
            const float isc = sc > 0.f ? 1.f / sc : 0.f;
            const int q = max(-127, min(127, __float2int_rn(val * isc)));
            glob_vq[(size_t) kv_pos * hd + tid] = (int8_t) q;
            if ((tid & 31) == 0) glob_vs[(size_t) kv_pos * (hd >> 5) + (tid >> 5)] = __float2half_rn(sc);
        }
    }
}

// Quantize ingested 16-bit (FP16 or BF16) K and V global-layer slices [T, hd] into GlEngine's exact
// planar int8[hd] + half[hd/32] global KV cache at [pos0, pos0 + T). Grid: dim3(T, 2), Block: 128.
__global__ void k_gl_quant_kv16_to_glob(const uint16_t* __restrict__ K_in, const uint16_t* __restrict__ V_in,
                                        int T, int hd, int pos0, bool is_bf16,
                                        int8_t* __restrict__ glob_kq, __half* __restrict__ glob_ks,
                                        int8_t* __restrict__ glob_vq, __half* __restrict__ glob_vs) {
    const int m = blockIdx.x;
    const int is_v = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= T || tid >= hd) return;
    const uint16_t raw = (is_v ? V_in : K_in)[(size_t) m * hd + tid];
    float val;
    if (is_bf16) {
        val = __uint_as_float((uint32_t) raw << 16);
    } else {
        __half h;
        *reinterpret_cast<uint16_t*>(&h) = raw;
        val = __half2float(h);
    }
    const float amax = warp_max(fabsf(val));
    const float sc = amax > 0.f ? amax / 127.f : 0.f;
    const float isc = sc > 0.f ? 1.f / sc : 0.f;
    const int q = max(-127, min(127, __float2int_rn(val * isc)));
    const int kv_pos = pos0 + m;
    int8_t* dst_q = is_v ? glob_vq : glob_kq;
    __half* dst_s = is_v ? glob_vs : glob_ks;
    dst_q[(size_t) kv_pos * hd + tid] = (int8_t) q;
    if ((tid & 31) == 0) dst_s[(size_t) kv_pos * (hd >> 5) + (tid >> 5)] = __float2half_rn(sc);
}

// ---------------------------------------------------------------- Fast 16-Head Shared-KV Tiled Flash-Decoding (M = 1..16)
// BK = 32 keys, PRMT zero-I2F int8->half2 unpack, transposed sk[64][33] for zero-shuffle Q@K^T (LDS.128 on sQ),
// tile-level 1-instruction ex2.approx.ftz.f32 softmax (32x fewer rescales & exp calls!), and HFMA2 P@V!
// Stores part_m in natural-log units (mx * ln(2)) so k_gl_att_merge_gate works unchanged.
__device__ __forceinline__ uint32_t gl_u32_h2(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ float gl_fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void gl_i8x4_to_h2(uint32_t w, __half2 sc2, __half2 c1152, __half2& h0, __half2& h1) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(u, 0x64u, 0x4140);
    const uint32_t hi = __byte_perm(u, 0x64u, 0x4342);
    h0 = __hmul2(__hsub2(gl_h2_u32(lo), c1152), sc2);
    h1 = __hmul2(__hsub2(gl_h2_u32(hi), c1152), sc2);
}

// M = 1 decode: 128 threads = 4 warps (4 Q heads/warp -> 2x KV reuse per smem load, 3 blocks/SM = 168 splits in 1 wave!)
// Grid: (nsplit), 128 threads/block.
template <bool IS_SWA>
__global__ void __launch_bounds__(128) k_gl_att_fast_m1(
        const float* __restrict__ Q,
        const __half* __restrict__ Kring, const __half* __restrict__ Vring,
        const int8_t* __restrict__ Kq, const __half* __restrict__ Ks,
        const int8_t* __restrict__ Vq, const __half* __restrict__ Vs,
        int pos0, const int* __restrict__ d_pos, int swa_win, int swa_cap,
        int nsplit, float kq_scale,
        float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l) {
    constexpr int BK = 32;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    __shared__ __align__(16) __half2 sQ[16][64];  // 4 KB
    __shared__ __align__(16) __half2 sk[64][33];  // 8.45 KB (transposed: lane j reads sk[k][j] -> 0 bank conflicts!)
    __shared__ __align__(16) __half2 sv[BK][64];  // 8.19 KB (total 20.7 KB -> 3 blocks/SM = 168 blocks!)

    const int sp = blockIdx.x;
    const int p0 = d_pos ? *d_pos : pos0;
    const int k_beg = IS_SWA ? max(0, p0 - swa_win + 1) : 0;
    const int k_end = p0 + 1;
    const int k_tot = k_end - k_beg;
    const int per = (k_tot + nsplit - 1) / nsplit;
    const int lo = k_beg + sp * per;
    const int hi = min(k_end, lo + per);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int hb = 4 * w;
    const float q_sc = kq_scale * LOG2E;

    const float4* q4 = (const float4*) Q;
    for (int idx = tid; idx < 512; idx += 128) {
        const float4 f = __ldg(q4 + idx);
        const int h = idx >> 5, p = (idx & 31) << 1;
        sQ[h][p]     = __floats2half2_rn(f.x * q_sc, f.y * q_sc);
        sQ[h][p + 1] = __floats2half2_rn(f.z * q_sc, f.w * q_sc);
    }
    __syncthreads();

    float4 o[4];
    float mx[4], l[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) { o[q] = make_float4(0.f, 0.f, 0.f, 0.f); mx[q] = -1e30f; l[q] = 0.f; }

    const __half2 c1152 = __float2half2_rn(1152.f);
    for (int kp0 = lo; kp0 < hi; kp0 += BK) {
        const int nk = min(BK, hi - kp0);
        if constexpr (IS_SWA) {
            for (int idx = tid; idx < 512; idx += 128) {
                const int j = idx >> 4, u = idx & 15;
                if (j < nk) {
                    const int slot = (kp0 + j) & (swa_cap - 1);
                    const uint4 kv = __ldg((const uint4*) (Kring + (size_t) slot * 128) + u);
                    const uint4 vv = __ldg((const uint4*) (Vring + (size_t) slot * 128) + u);
                    sk[u * 4 + 0][j] = gl_h2_u32(kv.x); sk[u * 4 + 1][j] = gl_h2_u32(kv.y);
                    sk[u * 4 + 2][j] = gl_h2_u32(kv.z); sk[u * 4 + 3][j] = gl_h2_u32(kv.w);
                    ((uint4*) sv[j])[u] = vv;
                }
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128;
                const int j = idx >> 3, u = idx & 7;
                if (j < nk) {
                    const int kp = kp0 + j;
                    const uint4 kq = __ldg((const uint4*) (Kq + (size_t) kp * 128) + u);
                    const uint4 vq = __ldg((const uint4*) (Vq + (size_t) kp * 128) + u);
                    const __half2 ksc2 = __half2half2(__ldg(Ks + (size_t) kp * 4 + (u >> 1)));
                    const __half2 vsc2 = __half2half2(__ldg(Vs + (size_t) kp * 4 + (u >> 1)));
                    __half2 kh[8], vh[8];
                    gl_i8x4_to_h2(kq.x, ksc2, c1152, kh[0], kh[1]); gl_i8x4_to_h2(kq.y, ksc2, c1152, kh[2], kh[3]);
                    gl_i8x4_to_h2(kq.z, ksc2, c1152, kh[4], kh[5]); gl_i8x4_to_h2(kq.w, ksc2, c1152, kh[6], kh[7]);
                    gl_i8x4_to_h2(vq.x, vsc2, c1152, vh[0], vh[1]); gl_i8x4_to_h2(vq.y, vsc2, c1152, vh[2], vh[3]);
                    gl_i8x4_to_h2(vq.z, vsc2, c1152, vh[4], vh[5]); gl_i8x4_to_h2(vq.w, vsc2, c1152, vh[6], vh[7]);
                    const int kbase = u * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sk[kbase + i][j] = kh[i];
                    uint4* vdst = (uint4*) (sv[j] + kbase);
                    vdst[0] = make_uint4(gl_u32_h2(vh[0]), gl_u32_h2(vh[1]), gl_u32_h2(vh[2]), gl_u32_h2(vh[3]));
                    vdst[1] = make_uint4(gl_u32_h2(vh[4]), gl_u32_h2(vh[5]), gl_u32_h2(vh[6]), gl_u32_h2(vh[7]));
                }
            }
        }
        __syncthreads();

        __half2 d[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
        if (lane < nk) {
            const uint4* q0u = (const uint4*) sQ[hb + 0];
            const uint4* q1u = (const uint4*) sQ[hb + 1];
            const uint4* q2u = (const uint4*) sQ[hb + 2];
            const uint4* q3u = (const uint4*) sQ[hb + 3];
#pragma unroll
            for (int k4 = 0; k4 < 16; ++k4) {
                const uint4 a0 = q0u[k4], a1 = q1u[k4], a2 = q2u[k4], a3 = q3u[k4];
                const int k = k4 << 2;
                const __half2 kv0 = sk[k + 0][lane], kv1 = sk[k + 1][lane];
                const __half2 kv2 = sk[k + 2][lane], kv3 = sk[k + 3][lane];
                d[0] = __hfma2(gl_h2_u32(a0.x), kv0, d[0]); d[1] = __hfma2(gl_h2_u32(a1.x), kv0, d[1]);
                d[2] = __hfma2(gl_h2_u32(a2.x), kv0, d[2]); d[3] = __hfma2(gl_h2_u32(a3.x), kv0, d[3]);
                d[0] = __hfma2(gl_h2_u32(a0.y), kv1, d[0]); d[1] = __hfma2(gl_h2_u32(a1.y), kv1, d[1]);
                d[2] = __hfma2(gl_h2_u32(a2.y), kv1, d[2]); d[3] = __hfma2(gl_h2_u32(a3.y), kv1, d[3]);
                d[0] = __hfma2(gl_h2_u32(a0.z), kv2, d[0]); d[1] = __hfma2(gl_h2_u32(a1.z), kv2, d[1]);
                d[2] = __hfma2(gl_h2_u32(a2.z), kv2, d[2]); d[3] = __hfma2(gl_h2_u32(a3.z), kv2, d[3]);
                d[0] = __hfma2(gl_h2_u32(a0.w), kv3, d[0]); d[1] = __hfma2(gl_h2_u32(a1.w), kv3, d[1]);
                d[2] = __hfma2(gl_h2_u32(a2.w), kv3, d[2]); d[3] = __hfma2(gl_h2_u32(a3.w), kv3, d[3]);
            }
        }
        uint32_t wu[4];
        const bool valid = (lane < nk);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(d[q]);
            const float s = valid ? (f.x + f.y) : -1e30f;
            const float tmx = warp_max(s);
            const float nmx = fmaxf(mx[q], tmx);
            const float a = (nmx > mx[q]) ? gl_fast_exp2f(mx[q] - nmx) : 1.f;
            const float wv = (valid && tmx > -1e29f) ? gl_fast_exp2f(s - nmx) : 0.f;
            l[q] = l[q] * a + warp_sum(wv); mx[q] = nmx;
            if (a != 1.f) { o[q].x *= a; o[q].y *= a; o[q].z *= a; o[q].w *= a; }
            wu[q] = gl_u32_h2(__half2half2(__float2half_rn(wv)));
        }
        __half2 pa[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
        __half2 pb[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f), __float2half2_rn(0.f)};
        if (nk == 32) {
#pragma unroll 8
            for (int j = 0; j < 32; ++j) {
                const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                const __half2 v0 = gl_h2_u32(vu.x), v1 = gl_h2_u32(vu.y);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __half2 pw = gl_h2_u32(__shfl_sync(0xffffffffu, wu[q], j));
                    pa[q] = __hfma2(pw, v0, pa[q]); pb[q] = __hfma2(pw, v1, pb[q]);
                }
            }
        } else {
            for (int j = 0; j < nk; ++j) {
                const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                const __half2 v0 = gl_h2_u32(vu.x), v1 = gl_h2_u32(vu.y);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __half2 pw = gl_h2_u32(__shfl_sync(0xffffffffu, wu[q], j));
                    pa[q] = __hfma2(pw, v0, pa[q]); pb[q] = __hfma2(pw, v1, pb[q]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 ra = __half22float2(pa[q]), rb = __half22float2(pb[q]);
            o[q].x += ra.x; o[q].y += ra.y; o[q].z += rb.x; o[q].w += rb.y;
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const size_t b = (size_t) (hb + q) * nsplit + sp;
        *(float4*) (part_o + b * 128 + lane * 4) = o[q];
        if (lane == 0) {
            part_m[b] = mx[q] > -1e29f ? (mx[q] * LN2) : -1e30f;
            part_l[b] = l[q];
        }
    }
}

// M = 2..16 verify: 256 threads = 8 warps (2 Q heads/warp x BM = 2 tokens -> 32x KV reuse!), BK = 32, zero spills!
// Grid: (nsplit, (M + 1) / 2), 256 threads/block.
template <bool IS_SWA, int BM>
__global__ void __launch_bounds__(256) k_gl_att_fast(
        const float* __restrict__ Q,
        const __half* __restrict__ Kring, const __half* __restrict__ Vring,
        const int8_t* __restrict__ Kq, const __half* __restrict__ Ks,
        const int8_t* __restrict__ Vq, const __half* __restrict__ Vs,
        int M, int pos0, const int* __restrict__ d_pos, int swa_win, int swa_cap,
        int nsplit, float kq_scale,
        float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
        const int* __restrict__ d_tree_depth = nullptr, const uint16_t* __restrict__ d_tree_mask = nullptr) {
    constexpr int BK = 32;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    __shared__ __align__(16) __half2 sQ[BM][16][64];
    __shared__ __align__(16) __half2 sk[64][33];
    __shared__ __align__(16) __half2 sv[BK][64];

    const int sp = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    const int nm = min(BM, M - m0);
    if (nm <= 0) return;

    const int p0 = d_pos ? *d_pos : pos0;
    const int qpos_min = p0 + m0;
    const int qpos_max = p0 + m0 + nm - 1;
    const int k_beg = IS_SWA ? max(0, (d_tree_depth ? p0 : qpos_min) - swa_win + 1) : 0;
    const int k_end = qpos_max + 1;
    const int k_tot = k_end - k_beg;
    const int per = (k_tot + nsplit - 1) / nsplit;
    const int lo = k_beg + sp * per;
    const int hi = min(k_end, lo + per);

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int h0 = 2 * w, h1 = 2 * w + 1;
    const float q_sc = kq_scale * LOG2E;

    for (int qi = 0; qi < nm; ++qi) {
        const float4* q4 = (const float4*) (Q + (size_t) (m0 + qi) * 2048);
        for (int idx = tid; idx < 512; idx += 256) {
            const float4 f = __ldg(q4 + idx);
            const int h = idx >> 5, p = (idx & 31) << 1;
            sQ[qi][h][p]     = __floats2half2_rn(f.x * q_sc, f.y * q_sc);
            sQ[qi][h][p + 1] = __floats2half2_rn(f.z * q_sc, f.w * q_sc);
        }
    }
    __syncthreads();

    float4 o0[BM], o1[BM];
    float mx0[BM], l0[BM], mx1[BM], l1[BM];
#pragma unroll
    for (int qi = 0; qi < BM; ++qi) {
        o0[qi] = o1[qi] = make_float4(0.f, 0.f, 0.f, 0.f);
        mx0[qi] = mx1[qi] = -1e30f;
        l0[qi] = l1[qi] = 0.f;
    }

    const __half2 c1152 = __float2half2_rn(1152.f);
    for (int kp0 = lo; kp0 < hi; kp0 += BK) {
        const int nk = min(BK, hi - kp0);
        if constexpr (IS_SWA) {
            for (int idx = tid; idx < 512; idx += 256) {
                const int j = idx >> 4, u = idx & 15;
                if (j < nk) {
                    const int slot = (kp0 + j) & (swa_cap - 1);
                    const uint4 kv = __ldg((const uint4*) (Kring + (size_t) slot * 128) + u);
                    const uint4 vv = __ldg((const uint4*) (Vring + (size_t) slot * 128) + u);
                    sk[u * 4 + 0][j] = gl_h2_u32(kv.x); sk[u * 4 + 1][j] = gl_h2_u32(kv.y);
                    sk[u * 4 + 2][j] = gl_h2_u32(kv.z); sk[u * 4 + 3][j] = gl_h2_u32(kv.w);
                    ((uint4*) sv[j])[u] = vv;
                }
            }
        } else {
            const int j = tid >> 3, u = tid & 7;
            if (j < nk) {
                const int kp = kp0 + j;
                const uint4 kq = __ldg((const uint4*) (Kq + (size_t) kp * 128) + u);
                const uint4 vq = __ldg((const uint4*) (Vq + (size_t) kp * 128) + u);
                const __half2 ksc2 = __half2half2(__ldg(Ks + (size_t) kp * 4 + (u >> 1)));
                const __half2 vsc2 = __half2half2(__ldg(Vs + (size_t) kp * 4 + (u >> 1)));
                __half2 kh[8], vh[8];
                gl_i8x4_to_h2(kq.x, ksc2, c1152, kh[0], kh[1]); gl_i8x4_to_h2(kq.y, ksc2, c1152, kh[2], kh[3]);
                gl_i8x4_to_h2(kq.z, ksc2, c1152, kh[4], kh[5]); gl_i8x4_to_h2(kq.w, ksc2, c1152, kh[6], kh[7]);
                gl_i8x4_to_h2(vq.x, vsc2, c1152, vh[0], vh[1]); gl_i8x4_to_h2(vq.y, vsc2, c1152, vh[2], vh[3]);
                gl_i8x4_to_h2(vq.z, vsc2, c1152, vh[4], vh[5]); gl_i8x4_to_h2(vq.w, vsc2, c1152, vh[6], vh[7]);
                const int kbase = u * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) sk[kbase + i][j] = kh[i];
                uint4* vdst = (uint4*) (sv[j] + kbase);
                vdst[0] = make_uint4(gl_u32_h2(vh[0]), gl_u32_h2(vh[1]), gl_u32_h2(vh[2]), gl_u32_h2(vh[3]));
                vdst[1] = make_uint4(gl_u32_h2(vh[4]), gl_u32_h2(vh[5]), gl_u32_h2(vh[6]), gl_u32_h2(vh[7]));
            }
        }
        __syncthreads();

#pragma unroll
        for (int qi = 0; qi < BM; ++qi) {
            if (qi >= nm) continue;
            __half2 d0 = __float2half2_rn(0.f), d1 = __float2half2_rn(0.f);
            if (lane < nk) {
                const uint4* q0u = (const uint4*) sQ[qi][h0];
                const uint4* q1u = (const uint4*) sQ[qi][h1];
#pragma unroll
                for (int k4 = 0; k4 < 16; ++k4) {
                    const uint4 a0 = q0u[k4], a1 = q1u[k4];
                    const int k = k4 << 2;
                    const __half2 kv0 = sk[k + 0][lane], kv1 = sk[k + 1][lane];
                    const __half2 kv2 = sk[k + 2][lane], kv3 = sk[k + 3][lane];
                    d0 = __hfma2(gl_h2_u32(a0.x), kv0, d0); d1 = __hfma2(gl_h2_u32(a1.x), kv0, d1);
                    d0 = __hfma2(gl_h2_u32(a0.y), kv1, d0); d1 = __hfma2(gl_h2_u32(a1.y), kv1, d1);
                    d0 = __hfma2(gl_h2_u32(a0.z), kv2, d0); d1 = __hfma2(gl_h2_u32(a1.z), kv2, d1);
                    d0 = __hfma2(gl_h2_u32(a0.w), kv3, d0); d1 = __hfma2(gl_h2_u32(a1.w), kv3, d1);
                }
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            bool valid = (lane < nk);
            if constexpr (BM > 1) {
                const int kp = kp0 + lane;
                if (d_tree_depth) {
                    const int gm = m0 + qi;
                    if (kp >= p0) {
                        const int j = kp - p0;
                        if (j >= M || (((d_tree_mask[gm] >> j) & 1u) == 0u)) valid = false;
                    } else if constexpr (IS_SWA) {
                        const int qp = p0 + d_tree_depth[gm];
                        if (qp - kp >= swa_win) valid = false;
                    }
                } else {
                    const int qp = p0 + m0 + qi;
                    if (kp > qp) valid = false;
                    if constexpr (IS_SWA) { if (qp - kp >= swa_win) valid = false; }
                }
            }
            const float s0 = valid ? (f0.x + f0.y) : -1e30f;
            const float s1 = valid ? (f1.x + f1.y) : -1e30f;

            const float tmx0 = warp_max(s0), tmx1 = warp_max(s1);
            const float nmx0 = fmaxf(mx0[qi], tmx0), nmx1 = fmaxf(mx1[qi], tmx1);
            const float a0 = (nmx0 > mx0[qi]) ? gl_fast_exp2f(mx0[qi] - nmx0) : 1.f;
            const float a1 = (nmx1 > mx1[qi]) ? gl_fast_exp2f(mx1[qi] - nmx1) : 1.f;
            const float w0 = (valid && tmx0 > -1e29f) ? gl_fast_exp2f(s0 - nmx0) : 0.f;
            const float w1 = (valid && tmx1 > -1e29f) ? gl_fast_exp2f(s1 - nmx1) : 0.f;
            l0[qi] = l0[qi] * a0 + warp_sum(w0); mx0[qi] = nmx0;
            l1[qi] = l1[qi] * a1 + warp_sum(w1); mx1[qi] = nmx1;
            if (a0 != 1.f) { o0[qi].x *= a0; o0[qi].y *= a0; o0[qi].z *= a0; o0[qi].w *= a0; }
            if (a1 != 1.f) { o1[qi].x *= a1; o1[qi].y *= a1; o1[qi].z *= a1; o1[qi].w *= a1; }

            const uint32_t w0_u = gl_u32_h2(__half2half2(__float2half_rn(w0)));
            const uint32_t w1_u = gl_u32_h2(__half2half2(__float2half_rn(w1)));
            __half2 p0a = __float2half2_rn(0.f), p0b = __float2half2_rn(0.f);
            __half2 p1a = __float2half2_rn(0.f), p1b = __float2half2_rn(0.f);
            if (nk == 32) {
#pragma unroll 8
                for (int j = 0; j < 32; ++j) {
                    const __half2 pw0 = gl_h2_u32(__shfl_sync(0xffffffffu, w0_u, j));
                    const __half2 pw1 = gl_h2_u32(__shfl_sync(0xffffffffu, w1_u, j));
                    const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                    const __half2 v0 = gl_h2_u32(vu.x), v1 = gl_h2_u32(vu.y);
                    p0a = __hfma2(pw0, v0, p0a); p0b = __hfma2(pw0, v1, p0b);
                    p1a = __hfma2(pw1, v0, p1a); p1b = __hfma2(pw1, v1, p1b);
                }
            } else {
                for (int j = 0; j < nk; ++j) {
                    const __half2 pw0 = gl_h2_u32(__shfl_sync(0xffffffffu, w0_u, j));
                    const __half2 pw1 = gl_h2_u32(__shfl_sync(0xffffffffu, w1_u, j));
                    const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                    const __half2 v0 = gl_h2_u32(vu.x), v1 = gl_h2_u32(vu.y);
                    p0a = __hfma2(pw0, v0, p0a); p0b = __hfma2(pw0, v1, p0b);
                    p1a = __hfma2(pw1, v0, p1a); p1b = __hfma2(pw1, v1, p1b);
                }
            }
            const float2 r0a = __half22float2(p0a), r0b = __half22float2(p0b);
            const float2 r1a = __half22float2(p1a), r1b = __half22float2(p1b);
            o0[qi].x += r0a.x; o0[qi].y += r0a.y; o0[qi].z += r0b.x; o0[qi].w += r0b.y;
            o1[qi].x += r1a.x; o1[qi].y += r1a.y; o1[qi].z += r1b.x; o1[qi].w += r1b.y;
        }
        __syncthreads();
    }

#pragma unroll
    for (int qi = 0; qi < BM; ++qi) {
        if (qi >= nm) continue;
        const int gm = m0 + qi;
        const size_t b0 = ((size_t) gm * 16 + h0) * nsplit + sp;
        const size_t b1 = ((size_t) gm * 16 + h1) * nsplit + sp;
        *(float4*) (part_o + b0 * 128 + lane * 4) = o0[qi];
        *(float4*) (part_o + b1 * 128 + lane * 4) = o1[qi];
        if (lane == 0) {
            part_m[b0] = mx0[qi] > -1e29f ? (mx0[qi] * LN2) : -1e30f; part_l[b0] = l0[qi];
            part_m[b1] = mx1[qi] > -1e29f ? (mx1[qi] * LN2) : -1e30f; part_l[b1] = l1[qi];
        }
    }
}

// Compact accepted tree path KV slots [p0 + accept_slots[j]] -> [p0 + j] for j = 1..n-1 (strictly increasing, in-place safe!)
// across all n_swa SWA layers, n_global Global layers, and optional DFlash-2 df_tap [16, enc_k].
// Grid: (n_swa + n_global + (df_tap ? (enc_k + 127) / 128 : 0)), 128 threads/block.
__global__ void __launch_bounds__(128) k_gl_tree_compact(
        __half* __restrict__ swa_k, __half* __restrict__ swa_v, int n_swa, int swa_cap,
        int8_t* __restrict__ glob_kq, __half* __restrict__ glob_ks,
        int8_t* __restrict__ glob_vq, __half* __restrict__ glob_vs, int n_global, int max_ctx,
        float* __restrict__ df_tap, int enc_k,
        int p0, const int* __restrict__ accept_slots, int n) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    if (bid < n_swa) {
        const size_t base = (size_t) bid * swa_cap * 128;
        __half* rk = swa_k + base;
        __half* rv = swa_v + base;
        for (int j = 1; j < n; ++j) {
            const int s = accept_slots[j];
            if (s == j) continue;
            const int dst = (p0 + j) & (swa_cap - 1);
            const int src = (p0 + s) & (swa_cap - 1);
            rk[(size_t) dst * 128 + tid] = rk[(size_t) src * 128 + tid];
            rv[(size_t) dst * 128 + tid] = rv[(size_t) src * 128 + tid];
        }
    } else if (bid < n_swa + n_global) {
        const int gi = bid - n_swa;
        const size_t qbase = (size_t) gi * max_ctx * 128;
        const size_t sbase = (size_t) gi * max_ctx * 4;
        int8_t* kq = glob_kq + qbase;
        int8_t* vq = glob_vq + qbase;
        __half* ks = glob_ks + sbase;
        __half* vs = glob_vs + sbase;
        for (int j = 1; j < n; ++j) {
            const int s = accept_slots[j];
            if (s == j) continue;
            const size_t dst = (size_t) (p0 + j);
            const size_t src = (size_t) (p0 + s);
            kq[dst * 128 + tid] = kq[src * 128 + tid];
            vq[dst * 128 + tid] = vq[src * 128 + tid];
            if (tid < 4) {
                ks[dst * 4 + tid] = ks[src * 4 + tid];
                vs[dst * 4 + tid] = vs[src * 4 + tid];
            }
        }
    } else if (df_tap) {
        const int d = (bid - n_swa - n_global) * 128 + tid;
        if (d < enc_k) {
            for (int j = 1; j < n; ++j) {
                const int s = accept_slots[j];
                if (s == j) continue;
                df_tap[(size_t) j * enc_k + d] = df_tap[(size_t) s * enc_k + d];
            }
        }
    }
}

// Merge attention splits + apply sigmoid(gate) in one kernel! Grid: (16, M), 128 threads/block.
__global__ void k_gl_att_merge_gate(const float* __restrict__ part_o, const float* __restrict__ part_m,
                                    const float* __restrict__ part_l, const float* __restrict__ gate,
                                    float* __restrict__ out, int M, int nqh, int nsplit) {
    const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    if (h >= nqh || m >= M || d >= 128) return;
    const size_t b0 = ((size_t) m * nqh + h) * nsplit;
    float mx = -1e30f;
    for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, part_m[b0 + s]);
    float l = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float ls = part_l[b0 + s];
        if (ls <= 0.f) continue;
        const float w = expf(part_m[b0 + s] - mx);
        l += ls * w;
        o += part_o[(b0 + s) * 128 + d] * w;
    }
    const size_t idx = (size_t) m * (nqh * 128) + h * 128 + d;
    const float g = gate ? (1.f / (1.f + expf(-gate[idx]))) : 1.f;
    out[idx] = (l > 0.f ? o / l : 0.f) * g;
}

// ---------------------------------------------------------------- P2P All-Reduce (FP16) + Post-Norm + Residual + Pre-Norm + Pack half2 (M = 1)
// Single 512-thread block! Sends FP16 (13.3 KB instead of 26.6 KB over PCIe), sums identical rounded halves on both GPUs,
// applies post_norm, updates resid, writes pre_norm(resid) -> next_out, AND packs next_out -> next_h2 * (8192/xscale)!
__global__ void __launch_bounds__(512) k_gl_ar_post_norm(
        const float* __restrict__ sub,
        __half* __restrict__ peer_h, unsigned* __restrict__ peer_flag,
        const __half* __restrict__ my_h, volatile unsigned* __restrict__ my_flag,
        unsigned* __restrict__ d_seq, int D,
        const float* __restrict__ post_w, float post_eps,
        float* __restrict__ resid,
        const float* __restrict__ pre_w, float pre_eps,
        float* __restrict__ next_out, __half2* __restrict__ next_h2, float* __restrict__ next_xscale) {
    __shared__ float red[32];
    const int t = threadIdx.x;
    const int n8 = D >> 3;
    const float4* s4 = (const float4*) sub;
    uint4* p16 = (uint4*) peer_h;
    for (int i = t; i < n8; i += blockDim.x) {
        const float4 a = s4[2 * i], b = s4[2 * i + 1];
        __half2 h[4] = {
            __floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
            __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)
        };
        p16[i] = *(const uint4*) h;
    }
    __syncthreads();
    if (t == 0) {
        const unsigned seq = ++(*d_seq);
        __threadfence_system();
        *peer_flag = seq;
        while (*my_flag != seq) { }
        __threadfence_system();
    }
    __syncthreads();
    if (D <= 8192) {
        const int kh = D >> 1;
        const float2* s2 = (const float2*) sub;
        const __half2* m2 = (const __half2*) my_h;
        const float2* pw2 = (const float2*) post_w;
        float2* r2 = (float2*) resid;
        float2 v[8];
        float ss1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = t + j * 512;
            if (p < kh) {
                const float2 sv = __ldg(s2 + p);
                const float2 lh = __half22float2(__floats2half2_rn(sv.x, sv.y));
                const float2 ph = __half22float2(__ldg(m2 + p));
                const float2 sm = make_float2(lh.x + ph.x, lh.y + ph.y);
                v[j] = sm;
                ss1 = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, ss1));
            }
        }
        const float inv1 = rsqrtf(block_sum(ss1, red) / (float) D + post_eps);
        float ss2 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = t + j * 512;
            if (p < kh) {
                const float2 rv = r2[p];
                const float2 pw = __ldg(pw2 + p);
                const float2 nr = make_float2(fmaf(v[j].x * inv1, pw.x, rv.x), fmaf(v[j].y * inv1, pw.y, rv.y));
                r2[p] = nr;
                v[j] = nr;
                ss2 = fmaf(nr.x, nr.x, fmaf(nr.y, nr.y, ss2));
            }
        }
        if (next_out) {
            const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
            const float2* nw2 = (const float2*) pre_w;
            float2* ny2 = (float2*) next_out;
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int p = t + j * 512;
                if (p < kh) {
                    const float2 nw = nw2 ? __ldg(nw2 + p) : make_float2(1.f, 1.f);
                    const float2 nv = make_float2(v[j].x * inv2 * nw.x, v[j].y * inv2 * nw.y);
                    ny2[p] = nv;
                    v[j] = nv;
                    amax = fmaxf(amax, fmaxf(fabsf(nv.x), fabsf(nv.y)));
                }
            }
            if (next_h2) {
                const float mx = block_max(amax, red);
                const float sc = pow2_x_scale(mx);
                if (t == 0) *next_xscale = sc;
                const float mult = 8192.f / sc;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int p = t + j * 512;
                    if (p < kh) next_h2[p] = __floats2half2_rn(v[j].x * mult, v[j].y * mult);
                }
            }
        }
        return;
    }
    float ss1 = 0.f;
    for (int i = t; i < D; i += blockDim.x) {
        const float v = __half2float(__float2half_rn(sub[i])) + __half2float(my_h[i]);
        ss1 += v * v;
    }
    const float inv1 = rsqrtf(block_sum(ss1, red) / (float) D + post_eps);
    float ss2 = 0.f;
    for (int i = t; i < D; i += blockDim.x) {
        const float v = __half2float(__float2half_rn(sub[i])) + __half2float(my_h[i]);
        const float r = resid[i] + v * inv1 * post_w[i];
        resid[i] = r;
        ss2 += r * r;
    }
    if (next_out) {
        const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
        float amax = 0.f;
        if (pre_w) {
            for (int i = t; i < D; i += blockDim.x) {
                const float v = resid[i] * inv2 * pre_w[i];
                next_out[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        } else {
            for (int i = t; i < D; i += blockDim.x) {
                const float v = resid[i] * inv2;
                next_out[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        if (next_h2) {
            const float mx = block_max(amax, red);
            const float sc = pow2_x_scale(mx);
            if (t == 0) *next_xscale = sc;
            const float mult = 8192.f / sc;
            const int kh = D >> 1;
            for (int i = t; i < kh; i += blockDim.x) {
                next_h2[i] = __floats2half2_rn(next_out[2 * i] * mult, next_out[2 * i + 1] * mult);
            }
        }
    }
}

// Multi-row P2P all-reduce for small M <= 16 (graph-replay safe! 1 block of 512 threads, ping-pong FP16 peer buffer).
// Packs `sub` [M, D] to peer's FP16 buffer `peer_h` and local FP16 buffer (so both GPUs get identical rounded sums!),
// waits on peer flag, and writes FP32 `out[i] = half(local) + half(peer)`!
__global__ void __launch_bounds__(512) k_gl_ar_small_f16(
        const float* __restrict__ sub, __half* __restrict__ peer_h, unsigned* __restrict__ peer_flag,
        const __half* __restrict__ my_h, volatile unsigned* __restrict__ my_flag,
        unsigned* __restrict__ d_seq, float* __restrict__ out, int total) {
    const int t = threadIdx.x;
    const int n8 = total >> 3;
    const float4* s4 = (const float4*) sub;
    uint4* p16 = (uint4*) peer_h;
    for (int i = t; i < n8; i += blockDim.x) {
        const float4 a = s4[2 * i], b = s4[2 * i + 1];
        __half2 h[4] = {
            __floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
            __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)
        };
        p16[i] = *(const uint4*) h;
    }
    __syncthreads();
    if (t == 0) {
        const unsigned seq = ++(*d_seq);
        __threadfence_system();
        *peer_flag = seq;
        while (*my_flag != seq) { }
        __threadfence_system();
    }
    __syncthreads();
    const uint4* m16 = (const uint4*) my_h;
    float4* o4 = (float4*) out;
    for (int i = t; i < n8; i += blockDim.x) {
        const float4 a = s4[2 * i], b = s4[2 * i + 1];
        const uint4 mv = m16[i];
        const __half2* mh = (const __half2*) &mv;
        const float2 p0 = __half22float2(mh[0]), p1 = __half22float2(mh[1]);
        const float2 p2 = __half22float2(mh[2]), p3 = __half22float2(mh[3]);
        const float2 l0 = __half22float2(__floats2half2_rn(a.x, a.y));
        const float2 l1 = __half22float2(__floats2half2_rn(a.z, a.w));
        const float2 l2 = __half22float2(__floats2half2_rn(b.x, b.y));
        const float2 l3 = __half22float2(__floats2half2_rn(b.z, b.w));
        o4[2 * i]     = make_float4(l0.x + p0.x, l0.y + p0.y, l1.x + p1.x, l1.y + p1.y);
        o4[2 * i + 1] = make_float4(l2.x + p2.x, l2.y + p2.y, l3.x + p3.x, l3.y + p3.y);
    }
}

// Fused multi-row FP16 P2P all-reduce + post_norm + residual + next pre_norm for verify M <= 16 (graph-replay safe!)
__global__ void __launch_bounds__(512) k_gl_ar_post_norm_m(
        const float* __restrict__ sub, __half* __restrict__ peer_h, unsigned* __restrict__ peer_flag,
        const __half* __restrict__ my_h, volatile unsigned* __restrict__ my_flag,
        unsigned* __restrict__ d_seq, int M, int D,
        const float* __restrict__ post_w, float post_eps,
        float* __restrict__ resid,
        const float* __restrict__ pre_w, float pre_eps,
        float* __restrict__ next_out) {
    __shared__ float red[32];
    const int t = threadIdx.x;
    const int total = M * D;
    const int n8 = total >> 3;
    const float4* s4 = (const float4*) sub;
    uint4* p16 = (uint4*) peer_h;
    for (int i = t; i < n8; i += blockDim.x) {
        const float4 a = s4[2 * i], b = s4[2 * i + 1];
        __half2 h[4] = {
            __floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
            __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)
        };
        p16[i] = *(const uint4*) h;
    }
    __syncthreads();
    if (t == 0) {
        const unsigned seq = ++(*d_seq);
        __threadfence_system();
        *peer_flag = seq;
        while (*my_flag != seq) { }
        __threadfence_system();
    }
    __syncthreads();
    for (int m = 0; m < M; ++m) {
        const float* sr = sub + (size_t) m * D;
        const __half* mr = my_h + (size_t) m * D;
        float* rr = resid + (size_t) m * D;
        float ss1 = 0.f;
        for (int i = t; i < D; i += blockDim.x) {
            const float v = __half2float(__float2half_rn(sr[i])) + __half2float(mr[i]);
            ss1 += v * v;
        }
        const float inv1 = rsqrtf(block_sum(ss1, red) / (float) D + post_eps);
        float ss2 = 0.f;
        for (int i = t; i < D; i += blockDim.x) {
            const float v = __half2float(__float2half_rn(sr[i])) + __half2float(mr[i]);
            const float r = rr[i] + v * inv1 * post_w[i];
            rr[i] = r;
            ss2 += r * r;
        }
        if (next_out) {
            const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
            float* ny = next_out + (size_t) m * D;
            if (pre_w) {
                for (int i = t; i < D; i += blockDim.x) ny[i] = rr[i] * inv2 * pre_w[i];
            } else {
                for (int i = t; i < D; i += blockDim.x) ny[i] = rr[i] * inv2;
            }
        }
    }
}

// Multi-row P2P all-reduce for small M <= 16 in exact FP32 (for verify/DFlash-2 graph capture!)
__global__ void __launch_bounds__(512) k_gl_ar_small_f32(
        const float* __restrict__ sub, float* __restrict__ peer_f, unsigned* __restrict__ peer_flag,
        const float* __restrict__ my_f, volatile unsigned* __restrict__ my_flag,
        unsigned* __restrict__ d_seq, float* __restrict__ out, int total) {
    const int t = threadIdx.x;
    const int n4 = total >> 2;
    const float4* s4 = (const float4*) sub;
    float4* p4 = (float4*) peer_f;
    for (int i = t; i < n4; i += blockDim.x) p4[i] = s4[i];
    __syncthreads();
    if (t == 0) {
        const unsigned seq = ++(*d_seq);
        __threadfence_system();
        *peer_flag = seq;
        while (*my_flag != seq) { }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = t; i < total; i += blockDim.x) out[i] = sub[i] + my_f[i];
}

// FP16 pack / unpack + add for multi-row P2P all-reduce (prefill & verify)
__global__ void k_gl_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}
__global__ void k_gl_ar_add_f16(const __half* __restrict__ a, const __half* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(a[i]) + __half2float(b[i]);
}
// Fused FP16 all-reduce add + post_norm + residual add + next pre_norm for prefill (M rows, 256 threads/block).
// Eliminates FP32 sub_out round-trip traffic (~5.6 GB/chunk saved) and register-caches D <= 8192 for 1-pass execution!
__global__ void __launch_bounds__(256) k_gl_ar_post_resid_norm_f16(
        const __half* __restrict__ a, const __half* __restrict__ b,
        const float* __restrict__ post_w, float post_eps,
        float* __restrict__ resid, const float* __restrict__ pre_w, float pre_eps,
        float* __restrict__ next_out, int M, int D) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int t = threadIdx.x;
    const __half* ar = a + (size_t) m * D;
    const __half* br = b + (size_t) m * D;
    float* rr = resid + (size_t) m * D;
    float* ny = next_out ? (next_out + (size_t) m * D) : nullptr;

    if (D <= 8192 && (D & 1) == 0) {
        const int kh = D >> 1;
        const __half2* a2 = (const __half2*) ar;
        const __half2* b2 = (const __half2*) br;
        const float2* pw2 = (const float2*) post_w;
        float2* r2 = (float2*) rr;
        float2 v[16];
        float ss1 = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int p = t + j * 256;
            if (p < kh) {
                const float2 fa = __half22float2(__ldg(a2 + p));
                const float2 fb = __half22float2(__ldg(b2 + p));
                const float2 sm = make_float2(fa.x + fb.x, fa.y + fb.y);
                v[j] = sm;
                ss1 = fmaf(sm.x, sm.x, fmaf(sm.y, sm.y, ss1));
            }
        }
        const float inv1 = rsqrtf(block_sum(ss1, red) / (float) D + post_eps);
        float ss2 = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int p = t + j * 256;
            if (p < kh) {
                const float2 rv = r2[p];
                const float2 pw = __ldg(pw2 + p);
                const float2 nr = make_float2(fmaf(v[j].x * inv1, pw.x, rv.x), fmaf(v[j].y * inv1, pw.y, rv.y));
                r2[p] = nr;
                v[j] = nr;
                ss2 = fmaf(nr.x, nr.x, fmaf(nr.y, nr.y, ss2));
            }
        }
        if (ny) {
            const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
            const float2* nw2 = (const float2*) pre_w;
            float2* ny2 = (float2*) ny;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int p = t + j * 256;
                if (p < kh) {
                    const float2 nw = nw2 ? __ldg(nw2 + p) : make_float2(1.f, 1.f);
                    ny2[p] = make_float2(v[j].x * inv2 * nw.x, v[j].y * inv2 * nw.y);
                }
            }
        }
        return;
    }
    float ss1 = 0.f;
    for (int i = t; i < D; i += 256) {
        const float v = __half2float(ar[i]) + __half2float(br[i]);
        ss1 += v * v;
    }
    const float inv1 = rsqrtf(block_sum(ss1, red) / (float) D + post_eps);
    float ss2 = 0.f;
    for (int i = t; i < D; i += 256) {
        const float v = __half2float(ar[i]) + __half2float(br[i]);
        const float r = rr[i] + v * inv1 * post_w[i];
        rr[i] = r;
        ss2 += r * r;
    }
    if (ny) {
        const float inv2 = rsqrtf(block_sum(ss2, red) / (float) D + pre_eps);
        if (pre_w) {
            for (int i = t; i < D; i += 256) ny[i] = rr[i] * inv2 * pre_w[i];
        } else {
            for (int i = t; i < D; i += 256) ny[i] = rr[i] * inv2;
        }
    }
}
// Exact FP32 peer sum for verify / debug
__global__ void k_gl_ar_add_f32(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Elementwise SiLU(gate) * up for M rows of F
__global__ void k_gl_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        y[i] = (gv / (1.f + expf(-gv))) * u[i];
    }
}

// Elementwise out = a * sigmoid(b) for M rows of D
__global__ void k_gl_mul_sigmoid(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= 1.f / (1.f + expf(-b[i]));
}

// Residual add: a[i] += b[i]
__global__ void k_gl_add_inplace(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Copy M rows of [D] into DFlash-2 tap buffer [M, n_taps, D] at tap index `tidx`
__global__ void k_gl_copy_tap(const float* __restrict__ resid, float* __restrict__ tap_buf,
                              int M, int D, int n_taps, int tidx) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d < D && m < M) tap_buf[((size_t) m * n_taps + tidx) * D + d] = resid[(size_t) m * D + d];
}

// Unpack row-major FP16 [T, D] remote DFlash-2 tap slice into FP32 tap_buf [row_off .. row_off + T, n_taps, D] at `tidx`
__global__ void k_gl_unpack_tap_f16(const __half* __restrict__ src_f16, float* __restrict__ tap_buf,
                                    int T, int D, int n_taps, int tidx, int row_off) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d < D && t < T) {
        tap_buf[((size_t) (row_off + t) * n_taps + tidx) * D + d] = __half2float(src_f16[(size_t) t * D + d]);
    }
}

// ---------------------------------------------------------------- DFlash-2 Kernels
// DFlash-2 dynamic group-16 kernel-2 causal convolution inside one block of B tokens (B = 16).
// hidden: [B, D], dynamic: [B, 2, K_conv, n_groups] (innermost n_groups = D/G = 416, then tap 0..K-1, then side 0..1)
// base:   [2, K_conv, D] (innermost D, then tap, then side)
// out[t, d] = sum_{tap=0}^{min(K-1, t)} (dynamic[t, side, tap, d/G] + base[side, tap, d]) * hidden[t - tap, d]
__global__ void k_df_conv(const float* __restrict__ hidden, const float* __restrict__ dynamic,
                          const float* __restrict__ base, float* __restrict__ out,
                          int B, int D, int K_conv, int G, int side) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= D || t >= B) return;
    const int ng = D / G;
    const int g = d / G;
    const int dyn_stride = 2 * K_conv * ng;
    float sum = 0.f;
    for (int tap = 0; tap < K_conv && tap <= t; ++tap) {
        const float dyn = dynamic[(size_t) t * dyn_stride + (size_t) (side * K_conv + tap) * ng + g];
        const float bs  = base[(size_t) (side * K_conv + tap) * D + d];
        sum = fmaf(dyn + bs, hidden[(size_t) (t - tap) * D + d], sum);
    }
    out[(size_t) t * D + d] = sum;
}

// DFlash-2 QK-Norm + NEOX RoPE + SWA ring append (for injection or block forward)
// DFlash-2 has 16 local Q heads, 4 local KV heads, hd = 128, NEOX RoPE (pairs d, d + 64)!
// Inject mode (Q == nullptr): K, V are [M, 4*128], K gets knw RMSNorm + NEOX RoPE, written to SWA ring at (pos0 + m) & (swa_cap - 1).
// Draft mode  (Q != nullptr): Q is [M, 16*128], K/V are [M, 4*128], Q/K get qnw/knw RMSNorm + NEOX RoPE in-place (not written to ring!).
__global__ void k_df_qk_rope(float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
                             const float* __restrict__ qnw, const float* __restrict__ knw,
                             int M, int nqh, int nkv, int hd, int pos0, const int* __restrict__ d_pos,
                             float rope_base, float eps,
                             __half* __restrict__ swa_k, __half* __restrict__ swa_v, int swa_cap) {
    __shared__ float sh[128];
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x;
    if (m >= M || tid >= hd) return;
    const int pos = (d_pos ? *d_pos : pos0) + m;
    const int half = hd >> 1;

    if (Q != nullptr && bid < nqh) {
        float* qr = Q + (size_t) m * (nqh * hd) + (size_t) bid * hd;
        const float v = qr[tid];
        const float inv = rsqrtf(block_sum(v * v, red) / (float) hd + eps);
        sh[tid] = v * inv * qnw[tid];
        __syncthreads();
        if (tid < half) {
            const float freq = powf(rope_base, -2.f * (float) tid / (float) hd);
            const float ang = (float) pos * freq;
            float s, c; __sincosf(ang, &s, &c);
            const float a = sh[tid], b = sh[tid + half];
            qr[tid]        = a * c - b * s;
            qr[tid + half] = a * s + b * c;
        }
    } else if (bid >= (Q ? nqh : 0) && bid < (Q ? nqh : 0) + nkv) {
        const int kh = bid - (Q ? nqh : 0);
        float* kr = K + (size_t) m * (nkv * hd) + (size_t) kh * hd;
        const float v = kr[tid];
        const float inv = rsqrtf(block_sum(v * v, red) / (float) hd + eps);
        sh[tid] = v * inv * knw[tid];
        __syncthreads();
        const int j = tid < half ? tid : (tid - half);
        const float freq = powf(rope_base, -2.f * (float) j / (float) hd);
        const float ang = (float) pos * freq;
        float s, c; __sincosf(ang, &s, &c);
        const float a = sh[j], b = sh[j + half];
        const float rot = (tid < half) ? (a * c - b * s) : (a * s + b * c);
        if (swa_k) {
            const int slot = pos & (swa_cap - 1);
            swa_k[((size_t) slot * nkv + kh) * hd + tid] = __float2half_rn(rot);
            swa_v[((size_t) slot * nkv + kh) * hd + tid] = __float2half_rn(V[(size_t) m * (nkv * hd) + (size_t) kh * hd + tid]);
        } else {
            kr[tid] = rot;
        }
    }
}

// DFlash-2 non-causal attention for B = 16 block tokens over [ctx SWA ring, block K/V].
// Local: 16 Q heads, 4 KV heads (GQA ratio = 4), hd = 128.
// Grid: (nkv = 4, B = 16), 128 threads = 4 warps (1 warp per Q head in the KV group!).
// Tiled BK = 32 HFMA2 + transposed sk[64][33] + ex2.approx.ftz.f32 (17.6 KB smem -> 3 blocks/SM, all 64 blocks in 1 wave!).
__global__ void __launch_bounds__(128) k_df_att(
        const float* __restrict__ Q, const float* __restrict__ Kb, const float* __restrict__ Vb,
        const __half* __restrict__ Kring, const __half* __restrict__ Vring,
        int B, int nqh, int nkv, int pos0, const int* __restrict__ d_pos, int swa_win, int swa_cap,
        float kq_scale, float* __restrict__ out) {
    constexpr int BK = 32;
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ __align__(16) __half2 sQ[4][64];   // 1.02 KB
    __shared__ __align__(16) __half2 sk[64][33];  // 8.45 KB
    __shared__ __align__(16) __half2 sv[BK][64];  // 8.19 KB (total 17.66 KB -> 3 blocks/SM)

    const int kh = blockIdx.x;
    const int qm = blockIdx.y;
    const int gqa = nqh / nkv; // 4
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int qh = kh * gqa + w;
    const int p0 = d_pos ? *d_pos : pos0;
    const int qpos = p0 + qm;
    const int ctx_beg = max(0, qpos - swa_win + 1);
    const int ctx_end = p0;

    const float q_sc = kq_scale * LOG2E;
    const float4 qf = *(const float4*) (Q + (size_t) qm * (nqh * 128) + qh * 128 + lane * 4);
    sQ[w][lane * 2]     = __floats2half2_rn(qf.x * q_sc, qf.y * q_sc);
    sQ[w][lane * 2 + 1] = __floats2half2_rn(qf.z * q_sc, qf.w * q_sc);
    __syncthreads();

    float4 ov = make_float4(0.f, 0.f, 0.f, 0.f);
    float mx = -1e30f, l = 0.f;

    auto attend_tile = [&](int nk) {
        __half2 d = __float2half2_rn(0.f);
        if (lane < nk) {
            const uint4* qu = (const uint4*) sQ[w];
#pragma unroll
            for (int k4 = 0; k4 < 16; ++k4) {
                const uint4 a = qu[k4];
                const int k = k4 << 2;
                d = __hfma2(gl_h2_u32(a.x), sk[k + 0][lane], d);
                d = __hfma2(gl_h2_u32(a.y), sk[k + 1][lane], d);
                d = __hfma2(gl_h2_u32(a.z), sk[k + 2][lane], d);
                d = __hfma2(gl_h2_u32(a.w), sk[k + 3][lane], d);
            }
        }
        const float2 f = __half22float2(d);
        const bool valid = (lane < nk);
        const float s = valid ? (f.x + f.y) : -1e30f;
        const float tmx = warp_max(s);
        const float nmx = fmaxf(mx, tmx);
        const float a = (nmx > mx) ? gl_fast_exp2f(mx - nmx) : 1.f;
        const float wv = (valid && tmx > -1e29f) ? gl_fast_exp2f(s - nmx) : 0.f;
        l = l * a + warp_sum(wv); mx = nmx;
        if (a != 1.f) { ov.x *= a; ov.y *= a; ov.z *= a; ov.w *= a; }
        const uint32_t wu = gl_u32_h2(__half2half2(__float2half_rn(wv)));
        __half2 pa = __float2half2_rn(0.f), pb = __float2half2_rn(0.f);
        if (nk == 32) {
#pragma unroll 8
            for (int j = 0; j < 32; ++j) {
                const __half2 pw = gl_h2_u32(__shfl_sync(0xffffffffu, wu, j));
                const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                pa = __hfma2(pw, gl_h2_u32(vu.x), pa);
                pb = __hfma2(pw, gl_h2_u32(vu.y), pb);
            }
        } else {
            for (int j = 0; j < nk; ++j) {
                const __half2 pw = gl_h2_u32(__shfl_sync(0xffffffffu, wu, j));
                const uint2 vu = *(const uint2*) (sv[j] + lane * 2);
                pa = __hfma2(pw, gl_h2_u32(vu.x), pa);
                pb = __hfma2(pw, gl_h2_u32(vu.y), pb);
            }
        }
        const float2 ra = __half22float2(pa), rb = __half22float2(pb);
        ov.x += ra.x; ov.y += ra.y; ov.z += rb.x; ov.w += rb.y;
    };

    // 1. Attend over injected context SWA KV in tiles of BK = 32
    for (int kp0 = ctx_beg; kp0 < ctx_end; kp0 += BK) {
        const int nk = min(BK, ctx_end - kp0);
        for (int idx = tid; idx < 512; idx += 128) {
            const int j = idx >> 4, u = idx & 15;
            if (j < nk) {
                const int slot = (kp0 + j) & (swa_cap - 1);
                const size_t base = ((size_t) slot * nkv + kh) * 128;
                const uint4 kv = __ldg((const uint4*) (Kring + base) + u);
                const uint4 vv = __ldg((const uint4*) (Vring + base) + u);
                sk[u * 4 + 0][j] = gl_h2_u32(kv.x); sk[u * 4 + 1][j] = gl_h2_u32(kv.y);
                sk[u * 4 + 2][j] = gl_h2_u32(kv.z); sk[u * 4 + 3][j] = gl_h2_u32(kv.w);
                ((uint4*) sv[j])[u] = vv;
            }
        }
        __syncthreads();
        attend_tile(nk);
        __syncthreads();
    }
    // 2. Attend over ALL B block tokens (non-causal!) in tiles of BK = 32
    for (int j0 = 0; j0 < B; j0 += BK) {
        const int nk = min(BK, B - j0);
        const int tot = nk * 32;
        for (int idx = tid; idx < tot; idx += 128) {
            const int j = idx >> 5, u = idx & 31;
            const size_t base = ((size_t) (j0 + j) * nkv + kh) * 128 + u * 4;
            const float4 kf = *(const float4*) (Kb + base);
            const float4 vf = *(const float4*) (Vb + base);
            sk[u * 2 + 0][j] = __floats2half2_rn(kf.x, kf.y);
            sk[u * 2 + 1][j] = __floats2half2_rn(kf.z, kf.w);
            sv[j][u * 2 + 0] = __floats2half2_rn(vf.x, vf.y);
            sv[j][u * 2 + 1] = __floats2half2_rn(vf.z, vf.w);
        }
        __syncthreads();
        attend_tile(nk);
        __syncthreads();
    }

    const float inv_l = l > 0.f ? 1.f / l : 0.f;
    ov.x *= inv_l; ov.y *= inv_l; ov.z *= inv_l; ov.w *= inv_l;
    *(float4*) (out + (size_t) qm * (nqh * 128) + qh * 128 + lane * 4) = ov;
}

// Per-row top-K (K = 16) over local vocab rows of logits [M, N_local].
// Two-stage: stage 1 (grid: (nb_chunks, M), 256 threads) finds top-16 per chunk; stage 2 (grid: (M), 256 threads) merges.
// Even simpler: 1 block per row (grid: M, 256 threads), each thread scans N_local/256 (~395) elements keeping its top-1,
// wait — top-16 across 256 threads might have 2 of top-16 in the same thread! So each thread keeps top-4 (or use iterative
// 16-pass warp argmax: 16 passes over 101k floats = 1.6M floats/row × 15 rows = 24 MB -> 48 us total!).
// Even better: 1 pass keeping top-2 per thread (512 candidates per block) -> 16-step argmax in shared memory (512 elems)!
// Wait: what if 3 of top-16 land in 1 thread? Keeping top-4 per thread (256 * 4 = 1024? Or 16 passes with block_max over
// 101k floats is 100% exact and takes only ~100 us for 15 rows!). Better: 1-pass chunked (64 blocks/row, each block finds
// exact top-16 in 16 passes over 1579 floats, then 1 merge block finds exact top-16 over 64*16 = 1024 candidates!).
__global__ void __launch_bounds__(256) k_df_topk16_p1(const float* __restrict__ logits, int M, int N, int row_off,
                                                      float logit_scale, float softcap,
                                                      float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    __shared__ float top_v[16];
    __shared__ int32_t top_i[16];
    const int chunk = blockIdx.x, nchunks = gridDim.x, m = blockIdx.y;
    const int per = (N + nchunks - 1) / nchunks;
    const int lo = chunk * per, hi = min(N, lo + per);
    const float* row = logits + (size_t) m * N;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int32_t bi = -1;
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const int32_t gid = row_off + i;
            bool skip = false;
            for (int j = 0; j < k; ++j) if (top_i[j] == gid) { skip = true; break; }
            if (skip) continue;
            float v = row[i];
            if (logit_scale != 0.f) v *= logit_scale;
            if (softcap > 0.f) v = softcap * tanhf(v / softcap);
            if (v > bv) { bv = v; bi = gid; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (l == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = sv[0]; int32_t bi0 = si[0];
            for (int i = 1; i < 8; ++i) if (sv[i] > b) { b = sv[i]; bi0 = si[i]; }
            top_v[k] = b; top_i[k] = bi0;
        }
        __syncthreads();
    }
    if (threadIdx.x < 16) {
        const size_t off = ((size_t) m * nchunks + chunk) * 16 + threadIdx.x;
        out_v[off] = top_v[threadIdx.x];
        out_i[off] = top_i[threadIdx.x];
    }
}

__global__ void __launch_bounds__(256) k_df_topk16_p2(const float* __restrict__ in_v, const int32_t* __restrict__ in_i,
                                                      int M, int ncand,
                                                      float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    __shared__ int32_t used[16];
    const int m = blockIdx.x;
    const float* rv = in_v + (size_t) m * ncand;
    const int32_t* ri = in_i + (size_t) m * ncand;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int32_t bpos = -1;
        for (int i = threadIdx.x; i < ncand; i += blockDim.x) {
            bool skip = false;
            for (int j = 0; j < k; ++j) if (used[j] == i) { skip = true; break; }
            if (skip) continue;
            if (rv[i] > bv) { bv = rv[i]; bpos = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t op = __shfl_xor_sync(0xffffffffu, bpos, o);
            if (ov > bv) { bv = ov; bpos = op; }
        }
        if (l == 0) { sv[w] = bv; si[w] = bpos; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = sv[0]; int32_t bp = si[0];
            for (int i = 1; i < 8; ++i) if (sv[i] > b) { b = sv[i]; bp = si[i]; }
            used[k] = bp;
            out_v[(size_t) m * 16 + k] = b;
            out_i[(size_t) m * 16 + k] = bp >= 0 ? ri[bp] : 0;
        }
        __syncthreads();
    }
}

// GPU 1 -> GPU 0 P2P transfer of DFlash-2 top-16 candidates (graph-replay safe, zero cross-GPU events!).
// Copies `n_pos * 16` floats + `n_pos * 16` int32s into GPU 0's peer buffer and signals `peer_flag`.
__global__ void __launch_bounds__(256) k_df_p2p_send_top16(
        const float* __restrict__ src_v, const int32_t* __restrict__ src_i,
        float* __restrict__ dst_v, int32_t* __restrict__ dst_i,
        unsigned* __restrict__ peer_flag, unsigned* __restrict__ d_seq, int n_elems) {
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) {
        dst_v[i] = src_v[i];
        dst_i[i] = src_i[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned seq = ++(*d_seq);
        __threadfence_system();
        *peer_flag = seq;
    }
}

// GPU 0 waits for GPU 1's P2P top-16 write and merges [n_pos, 16] (local) + [n_pos, 16] (peer) -> top-16 in-place!
// Single-block kernel (1 block of 256 threads: 16 threads per row or sequential? Only 15 rows x 32 elems -> 1 warp/row = 15 warps?
// Even simpler: 1 block of 256 threads waits on flag, copies to df_t2_v/i [n_pos, 32], then k_df_topk16_p2 merges in parallel!).
__global__ void __launch_bounds__(256) k_df_p2p_recv_top16(
        const float* __restrict__ g0_v, const int32_t* __restrict__ g0_i,
        const float* __restrict__ g1_v, const int32_t* __restrict__ g1_i,
        volatile unsigned* __restrict__ my_flag, unsigned* __restrict__ d_seq,
        float* __restrict__ dst_v, int32_t* __restrict__ dst_i, int n_pos) {
    if (threadIdx.x == 0) {
        const unsigned seq = ++(*d_seq);
        while (*my_flag != seq) { }
        __threadfence_system();
    }
    __syncthreads();
    const int tot = n_pos * 16;
    for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
        const int m = idx >> 4, c = idx & 15;
        dst_v[m * 32 + c]      = g0_v[idx];
        dst_i[m * 32 + c]      = g0_i[idx];
        dst_v[m * 32 + 16 + c] = g1_v[idx];
        dst_i[m * 32 + 16 + c] = g1_i[idx];
    }
}

// DFlash-2 Selector Lattice kernel (runs on GPU 0 after merging top-16 across both GPUs!)
// gate: [15, rank] (positions 1..15), cand: [15, 16], unary: [15, 16], d_toks[0]: anchor token id
// prev_w, next_w: [vocab, rank] BF16
// scores: [15, 16, 16] (pos 0..14 corresponding to block positions 1..15; for pos 0 all p=0..15 repeat anchor score)
__global__ void __launch_bounds__(256) k_df_selector(
        const float* __restrict__ gate, const int32_t* __restrict__ cand, const float* __restrict__ unary,
        const int32_t* __restrict__ d_toks, const uint16_t* __restrict__ prev_w, const uint16_t* __restrict__ next_w,
        int n_pos, int top_k, int rank, float softcap_post, float* __restrict__ scores) {
    __shared__ float cond[256];
    __shared__ float red[8];
    const int p_idx = blockIdx.x; // 0..n_pos-1 (block pos 1..15)
    const int pred_slot = blockIdx.y; // 0..top_k-1
    const int t = threadIdx.x;
    if (p_idx >= n_pos || pred_slot >= top_k) return;
    const int32_t pred_id = (p_idx == 0) ? d_toks[0] : cand[(p_idx - 1) * top_k + pred_slot];
    if (t < rank) {
        cond[t] = bf16f(prev_w[(size_t) pred_id * rank + t]) * gate[(size_t) p_idx * rank + t];
    }
    __syncthreads();
    for (int c = 0; c < top_k; ++c) {
        const int32_t cid = cand[p_idx * top_k + c];
        const float prod = (t < rank) ? (bf16f(next_w[(size_t) cid * rank + t]) * cond[t]) : 0.f;
        const float dot = block_sum(prod, red);
        if (t == 0) {
            float sc = dot + unary[p_idx * top_k + c];
            if (softcap_post > 0.f) sc = softcap_post * tanhf(sc / softcap_post);
            scores[((size_t) p_idx * top_k + pred_slot) * top_k + c] = sc;
        }
    }
}

}  // namespace glk
}  // namespace duet
