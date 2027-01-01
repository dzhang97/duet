// gl_worker_kernels.cuh - Ampere (sm_86) CUDA kernels for standalone RTX 3070 Ti Muse Glimmer 1.5 prefill worker.
// Includes:
//   - Direct raw-GGUF NVFP4 (and Q8_0/Q4_K/Q6_K/BF16/F16/F32) -> FP16 weight dequantization on GPU (zero CPU repack!)
//   - Exact Glimmer 1.5 RMSNorm (eps=1e-5 pre-norm, eps=1e-8 post-norm, QK-norm, NORM interleaved RoPE theta=500000)
//   - Head-split KV append (SWA FP16 ring + Global NoPE FP16 & exact GL_Q8_PLANAR per-32-dim quantize)
//   - Ampere sm_86 Tensor Core (mma.sync.aligned.m16n8k16) GQA-16 FlashAttention-2 with fused sigmoid output gate
//   - SwiGLU activation, FP32<->FP16 conversion, and tiled FP16-accum K-flush epilogue
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace duet::worker {

// ---------------------------------------------------------------- Device helpers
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
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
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
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
    if (w == 0) s = warp_max(s);
    if (threadIdx.x == 0) red[0] = s;
    __syncthreads();
    return red[0];
}

// Exact UE4M3 (0..126 -> [0, 448], 0x7F -> 0.f) matching duet/src/gl_kernels.cuh
__device__ __forceinline__ float ue4m3_to_f32(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    const float norm = __uint_as_float((b + 960u) << 20);
    const float sub  = static_cast<float>(b) * (1.f / 512.f);
    return (b < 8u) ? sub : ((b == 0x7Fu) ? 0.f : norm);
}

// Exact E2M1 nibble decode {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3
__device__ __forceinline__ float e2m1_to_f32(uint32_t n) {
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, n & 7u);
    const float f = static_cast<float>(mag) * 0.5f;
    return (n & 8u) ? -f : f;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ---------------------------------------------------------------- Raw GGUF NVFP4 -> FP16 dequantization
// Raw GGUF GT_NVFP4 block = 36 bytes per 64 elements:
//   B[0..3]  = 4 uint8_t UE4M3 micro-scales (one per 16 elements)
//   B[4..35] = 4 sub-blocks of 8 bytes; for j=0..7:
//              elem[s*16 + j]     = e2m1(qs[s*8 + j] & 0xF) * ue4m3(d[s]) * scale_mul
//              elem[s*16 + j + 8] = e2m1(qs[s*8 + j] >> 4)  * ue4m3(d[s]) * scale_mul
// Each thread decodes 1 sub-block (16 elements = 8 bytes of nibbles + 1 byte scale) -> 16 __half outputs (32B coalesced!).
__global__ void __launch_bounds__(256) k_dequant_nvfp4_raw_to_f16(
        const uint8_t* __restrict__ src,
        __half* __restrict__ dst,
        int N, int K, float scale_mul) {
    const int n_sb_row = K >> 4;  // K / 16
    const int64_t total_sb = static_cast<int64_t>(N) * n_sb_row;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_sb) return;

    const int row = static_cast<int>(idx / n_sb_row);
    const int sb  = static_cast<int>(idx - static_cast<int64_t>(row) * n_sb_row);
    const int blk = sb >> 2;  // 64-elem block index
    const int sub = sb & 3;   // 0..3 within block

    const int nb_row = K >> 6;  // K / 64
    const uint8_t* B = src + (static_cast<size_t>(row) * nb_row + blk) * 36u;
    const float sc = ue4m3_to_f32(B[sub]) * scale_mul;

    // Load 8 bytes of packed nibbles for this sub-block (aligned to 4 bytes since 36 is mult of 4 and 4 + sub*8 is mult of 4!)
    const uint8_t* qp = B + 4 + sub * 8;
    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp);
    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);

    __half2 lo[4], hi[4];
    // q0 covers j = 0..3 (lo: 0..3, hi: 8..11); q1 covers j = 4..7 (lo: 4..7, hi: 12..15)
    lo[0] = __floats2half2_rn(e2m1_to_f32(q0 & 0xFu) * sc,         e2m1_to_f32((q0 >> 8) & 0xFu) * sc);
    lo[1] = __floats2half2_rn(e2m1_to_f32((q0 >> 16) & 0xFu) * sc, e2m1_to_f32((q0 >> 24) & 0xFu) * sc);
    lo[2] = __floats2half2_rn(e2m1_to_f32(q1 & 0xFu) * sc,         e2m1_to_f32((q1 >> 8) & 0xFu) * sc);
    lo[3] = __floats2half2_rn(e2m1_to_f32((q1 >> 16) & 0xFu) * sc, e2m1_to_f32((q1 >> 24) & 0xFu) * sc);

    hi[0] = __floats2half2_rn(e2m1_to_f32((q0 >> 4) & 0xFu) * sc,  e2m1_to_f32((q0 >> 12) & 0xFu) * sc);
    hi[1] = __floats2half2_rn(e2m1_to_f32((q0 >> 20) & 0xFu) * sc, e2m1_to_f32((q0 >> 28) & 0xFu) * sc);
    hi[2] = __floats2half2_rn(e2m1_to_f32((q1 >> 4) & 0xFu) * sc,  e2m1_to_f32((q1 >> 12) & 0xFu) * sc);
    hi[3] = __floats2half2_rn(e2m1_to_f32((q1 >> 20) & 0xFu) * sc, e2m1_to_f32((q1 >> 28) & 0xFu) * sc);

    uint4* out4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * K + static_cast<size_t>(sb) * 16);
    out4[0] = *reinterpret_cast<const uint4*>(lo);
    out4[1] = *reinterpret_cast<const uint4*>(hi);
}

// Fallback dequant kernels for BF16 / F32 / Q8_0 / Q4_K / Q6_K tensors if encountered
__global__ void __launch_bounds__(256) k_dequant_q8_0_raw_to_f16(
        const uint8_t* __restrict__ src, __half* __restrict__ dst, int N, int K) {
    const int nb_row = K >> 5;
    const int64_t total = static_cast<int64_t>(N) * nb_row;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / nb_row);
    const int b   = static_cast<int>(idx - static_cast<int64_t>(row) * nb_row);
    const uint8_t* B = src + (static_cast<size_t>(row) * nb_row + b) * 34u;
    uint16_t dh = static_cast<uint16_t>(B[0]) | (static_cast<uint16_t>(B[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const int8_t* qs = reinterpret_cast<const int8_t*>(B + 2);
    __half* out = dst + static_cast<size_t>(row) * K + static_cast<size_t>(b) * 32;
    for (int i = 0; i < 32; ++i) out[i] = __float2half_rn(d * static_cast<float>(qs[i]));
}

__global__ void __launch_bounds__(256) k_dequant_bf16_to_f16(
        const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(bf16_to_f32(src[i]));
}

__global__ void __launch_bounds__(256) k_dequant_f32_to_f16(
        const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// ---------------------------------------------------------------- Conversion & Normalization kernels
__global__ void __launch_bounds__(256) k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256) k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

// RMSNorm: FP16 resid -> FP16 norm_x (with optional fused power-of-two row-max scaling for FP16-tiled GEMMs!)
// Keeps all D/256 <= 32 elements per thread in registers: 1 global read, 1 global write!
__device__ __forceinline__ float pow2_scale(float amax) {
    if (amax > 2.f || (amax > 1e-20f && amax < 1e-2f)) {
        int e = 0;
        frexpf(amax, &e);
        return ldexpf(1.f, e - 1);
    }
    return 1.f;
}

template <bool SCALE_ROWS>
__global__ void __launch_bounds__(256) k_rmsnorm_f16_to_f16(
        const __half* __restrict__ x, const float* __restrict__ w,
        __half* __restrict__ y, float* __restrict__ x_scale,
        int M, int D, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half* xr = x + static_cast<size_t>(m) * D;
    __half* yr = y + static_cast<size_t>(m) * D;

    if ((D & 7) == 0 && D <= 8192) {
        const int D8 = D >> 3;
        float vals[32];
        int n_el = 0;
        float ss = 0.f;
        for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
            const uint4 x4 = *reinterpret_cast<const uint4*>(xr + c8 * 8);
            const __half2* xh = reinterpret_cast<const __half2*>(&x4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fv = __half22float2(xh[j]);
                vals[n_el++] = fv.x;
                vals[n_el++] = fv.y;
                ss = fmaf(fv.x, fv.x, ss);
                ss = fmaf(fv.y, fv.y, ss);
            }
        }
        const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + eps);
        if constexpr (SCALE_ROWS) {
            float amax = 0.f;
            int k = 0;
            for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
                const float4 w0 = w ? *reinterpret_cast<const float4*>(w + c8 * 8)     : make_float4(1.f, 1.f, 1.f, 1.f);
                const float4 w1 = w ? *reinterpret_cast<const float4*>(w + c8 * 8 + 4) : make_float4(1.f, 1.f, 1.f, 1.f);
                const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j, ++k) {
                    const float nv = vals[k] * inv * ws[j];
                    vals[k] = nv;
                    amax = fmaxf(amax, fabsf(nv));
                }
            }
            const float sc = pow2_scale(block_max(amax, red));
            if (threadIdx.x == 0) x_scale[m] = sc;
            const float isc = 1.f / sc;
            k = 0;
            for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
                __half2 yh[4];
#pragma unroll
                for (int j = 0; j < 4; ++j, k += 2) {
                    yh[j] = __floats2half2_rn(vals[k] * isc, vals[k + 1] * isc);
                }
                *reinterpret_cast<uint4*>(yr + c8 * 8) = *reinterpret_cast<const uint4*>(yh);
            }
        } else {
            int k = 0;
            for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
                const float4 w0 = w ? *reinterpret_cast<const float4*>(w + c8 * 8)     : make_float4(1.f, 1.f, 1.f, 1.f);
                const float4 w1 = w ? *reinterpret_cast<const float4*>(w + c8 * 8 + 4) : make_float4(1.f, 1.f, 1.f, 1.f);
                const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                __half2 yh[4];
#pragma unroll
                for (int j = 0; j < 4; ++j, k += 2) {
                    yh[j] = __floats2half2_rn(vals[k] * inv * ws[2 * j], vals[k + 1] * inv * ws[2 * j + 1]);
                }
                *reinterpret_cast<uint4*>(yr + c8 * 8) = *reinterpret_cast<const uint4*>(yh);
            }
        }
        return;
    }

    float vals[32];
    int n_el = 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = __half2float(xr[i]);
        vals[n_el++] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + eps);
    if constexpr (SCALE_ROWS) {
        float amax = 0.f;
        int k = 0;
        for (int i = threadIdx.x; i < D; i += 256, ++k) {
            const float nv = vals[k] * inv * (w ? w[i] : 1.f);
            vals[k] = nv;
            amax = fmaxf(amax, fabsf(nv));
        }
        const float sc = pow2_scale(block_max(amax, red));
        if (threadIdx.x == 0) x_scale[m] = sc;
        const float isc = 1.f / sc;
        k = 0;
        for (int i = threadIdx.x; i < D; i += 256, ++k) yr[i] = __float2half_rn(vals[k] * isc);
    } else {
        int k = 0;
        for (int i = threadIdx.x; i < D; i += 256, ++k) yr[i] = __float2half_rn(vals[k] * inv * (w ? w[i] : 1.f));
    }
}

// Fused post-norm (eps=1e-8) + residual add directly into FP16 resid_h (128-bit uint4/float4 vectorized!)
template <bool SUB_IS_F16>
__global__ void __launch_bounds__(256) k_post_resid_update_f16(
        const void* __restrict__ sub_ptr,
        const float* __restrict__ row_scale, float alpha,
        const float* __restrict__ post_w, float post_eps,
        __half* __restrict__ resid_h,
        int M, int D) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    __half* rr = resid_h + static_cast<size_t>(m) * D;
    const float s_mul = SUB_IS_F16 ? (alpha * (row_scale ? row_scale[m] : 1.f)) : 1.f;

    if ((D & 7) == 0 && D <= 8192) {
        const int D8 = D >> 3;
        float vals[32];
        int n_el = 0;
        float ss = 0.f;
        if constexpr (SUB_IS_F16) {
            const __half* sr = static_cast<const __half*>(sub_ptr) + static_cast<size_t>(m) * D;
            for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
                const uint4 s4 = *reinterpret_cast<const uint4*>(sr + c8 * 8);
                const __half2* sh = reinterpret_cast<const __half2*>(&s4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fv = __half22float2(sh[j]);
                    const float v0 = fv.x * s_mul, v1 = fv.y * s_mul;
                    vals[n_el++] = v0; vals[n_el++] = v1;
                    ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss);
                }
            }
        } else {
            const float* sr = static_cast<const float*>(sub_ptr) + static_cast<size_t>(m) * D;
            for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
                const float4 f0 = *reinterpret_cast<const float4*>(sr + c8 * 8);
                const float4 f1 = *reinterpret_cast<const float4*>(sr + c8 * 8 + 4);
                vals[n_el++] = f0.x; vals[n_el++] = f0.y; vals[n_el++] = f0.z; vals[n_el++] = f0.w;
                vals[n_el++] = f1.x; vals[n_el++] = f1.y; vals[n_el++] = f1.z; vals[n_el++] = f1.w;
                ss = fmaf(f0.x, f0.x, ss); ss = fmaf(f0.y, f0.y, ss);
                ss = fmaf(f0.z, f0.z, ss); ss = fmaf(f0.w, f0.w, ss);
                ss = fmaf(f1.x, f1.x, ss); ss = fmaf(f1.y, f1.y, ss);
                ss = fmaf(f1.z, f1.z, ss); ss = fmaf(f1.w, f1.w, ss);
            }
        }
        const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + post_eps);
        int k = 0;
        for (int c8 = threadIdx.x; c8 < D8; c8 += 256) {
            const float4 w0 = *reinterpret_cast<const float4*>(post_w + c8 * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(post_w + c8 * 8 + 4);
            const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const uint4 r4 = *reinterpret_cast<const uint4*>(rr + c8 * 8);
            const __half2* rh = reinterpret_cast<const __half2*>(&r4);
            __half2 out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j, k += 2) {
                const float2 rv = __half22float2(rh[j]);
                const float o0 = fmaf(vals[k] * inv, ws[2 * j], rv.x);
                const float o1 = fmaf(vals[k + 1] * inv, ws[2 * j + 1], rv.y);
                out[j] = __floats2half2_rn(o0, o1);
            }
            *reinterpret_cast<uint4*>(rr + c8 * 8) = *reinterpret_cast<const uint4*>(out);
        }
        return;
    }

    float vals[32];
    int n_el = 0;
    float ss = 0.f;
    if constexpr (SUB_IS_F16) {
        const __half* sr = static_cast<const __half*>(sub_ptr) + static_cast<size_t>(m) * D;
        for (int i = threadIdx.x; i < D; i += 256) {
            const float v = __half2float(sr[i]) * s_mul;
            vals[n_el++] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        const float* sr = static_cast<const float*>(sub_ptr) + static_cast<size_t>(m) * D;
        for (int i = threadIdx.x; i < D; i += 256) {
            const float v = sr[i];
            vals[n_el++] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + post_eps);
    int k = 0;
    for (int i = threadIdx.x; i < D; i += 256, ++k) {
        const float r = fmaf(vals[k] * inv, post_w[i], __half2float(rr[i]));
        rr[i] = __float2half_rn(r);
    }
}

// Fused 2-tile FP16-accum sum + post-norm (eps=1e-8) + residual add into FP16 resid_h (for ffn_down K=19968 = 10240 + 9728!)
__global__ void __launch_bounds__(256) k_post_resid_update_2tile_f16(
        const __half* __restrict__ tile0,
        const __half* __restrict__ tile1,
        const float* __restrict__ row_scale, float alpha,
        const float* __restrict__ post_w, float post_eps,
        __half* __restrict__ resid_h,
        int M, int D) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const size_t roff = static_cast<size_t>(m) * D;
    const __half* t0 = tile0 + roff;
    const __half* t1 = tile1 + roff;
    __half* rr = resid_h + roff;
    const float s_mul = alpha * (row_scale ? row_scale[m] : 1.f);

    float vals[32];
    int n_el = 0;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = (__half2float(t0[i]) + __half2float(t1[i])) * s_mul;
        vals[n_el++] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + post_eps);
    int k = 0;
    for (int i = threadIdx.x; i < D; i += 256, ++k) {
        const float r = fmaf(vals[k] * inv, post_w[i], __half2float(rr[i]));
        rr[i] = __float2half_rn(r);
    }
}

// Vectorized SwiGLU for FP32-accum -> FP16-out stacked [M, 2*F] gate+up GEMM:
// Each row m holds [g[0..F), u[0..F)] FP16; writes y[m, 0..F) = half(silu(g) * u) using 128-bit uint4 loads/stores!
__global__ void __launch_bounds__(256) k_silu_mul_interleaved_f16(
        const __half* __restrict__ gu, __half* __restrict__ y, int M, int F) {
    if ((F & 7) == 0) {
        const int F8 = F >> 3;
        const size_t total8 = static_cast<size_t>(M) * F8;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total8) return;
        const int m = static_cast<int>(idx / F8);
        const int c8 = static_cast<int>(idx - static_cast<size_t>(m) * F8);
        const uint4 g4 = *reinterpret_cast<const uint4*>(gu + (static_cast<size_t>(m) * 2 * F) + c8 * 8);
        const uint4 u4 = *reinterpret_cast<const uint4*>(gu + (static_cast<size_t>(m) * 2 * F + F) + c8 * 8);
        const __half2* gh = reinterpret_cast<const __half2*>(&g4);
        const __half2* uh = reinterpret_cast<const __half2*>(&u4);
        __half2 out[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gv = __half22float2(gh[k]);
            const float2 uv = __half22float2(uh[k]);
            const float y0 = (gv.x / (1.f + expf(-gv.x))) * uv.x;
            const float y1 = (gv.y / (1.f + expf(-gv.y))) * uv.y;
            out[k] = __floats2half2_rn(y0, y1);
        }
        *reinterpret_cast<uint4*>(y + static_cast<size_t>(m) * F + c8 * 8) = *reinterpret_cast<const uint4*>(out);
    } else {
        const size_t total = static_cast<size_t>(M) * F;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        const int m = static_cast<int>(idx / F);
        const int c = static_cast<int>(idx - static_cast<size_t>(m) * F);
        const float gv = __half2float(gu[static_cast<size_t>(m) * 2 * F + c]);
        const float uv = __half2float(gu[static_cast<size_t>(m) * 2 * F + F + c]);
        y[idx] = __float2half_rn((gv / (1.f + expf(-gv))) * uv);
    }
}

__global__ void __launch_bounds__(256) k_silu_mul_f16_to_f16(
        const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = __half2float(g[i]);
        y[i] = __float2half_rn((gv / (1.f + expf(-gv))) * __half2float(u[i]));
    }
}

// Elementwise SwiGLU for FP32 path: out_f16[i] = half(silu(gate_f32[i]) * up_f32[i])
__global__ void __launch_bounds__(256) k_silu_mul_f32_to_f16(
        const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        y[i] = __float2half_rn((gv / (1.f + expf(-gv))) * u[i]);
    }
}

// Fused SwiGLU for FP16-tiled path:
// Reads raw FP16 ffn_gate & ffn_up directly from CUBLAS_COMPUTE_16F, unscales by in_scale[m] * alpha_{g,u},
// computes silu(g) * u in FP32 registers (<= 20 elems/thread at 1024 threads/block!), finds row-max power-of-two scale,
// and writes ALREADY-SCALED FP16 d_ffn_act + out_scale[m] in ONE pass!
__global__ void __launch_bounds__(1024, 1) k_silu_mul_f16_to_scaled_f16(
        const __half* __restrict__ g_h,
        const __half* __restrict__ u_h,
        const float* __restrict__ in_scale, float alpha_g, float alpha_u,
        __half* __restrict__ y_scaled, float* __restrict__ out_scale,
        int M, int F) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const size_t roff = static_cast<size_t>(m) * F;
    const __half* gr = g_h + roff;
    const __half* ur = u_h + roff;
    __half* yr = y_scaled + roff;

    const float rs = in_scale ? in_scale[m] : 1.f;
    const float sg = rs * alpha_g;
    const float su = rs * alpha_u;

    float vals[24];
    int n_el = 0;
    float amax = 0.f;
    for (int i = threadIdx.x; i < F; i += 1024) {
        const float gv = __half2float(gr[i]) * sg;
        const float uv = __half2float(ur[i]) * su;
        const float v = (gv / (1.f + expf(-gv))) * uv;
        vals[n_el++] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float sc = pow2_scale(block_max(amax, red));
    if (threadIdx.x == 0) out_scale[m] = sc;
    const float isc = 1.f / sc;
    int k = 0;
    for (int i = threadIdx.x; i < F; i += 1024, ++k) {
        yr[i] = __float2half_rn(vals[k] * isc);
    }
}

__global__ void __launch_bounds__(256) k_scale_rows_f16(
        const __half* __restrict__ x_in, __half* __restrict__ x_out, float* __restrict__ x_scale,
        int M, int K) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half* xr = x_in + static_cast<size_t>(m) * K;
    __half* yr = x_out + static_cast<size_t>(m) * K;
    float amax = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(__half2float(xr[i])));
    const float mx = block_max(amax, red);
    const float sc = pow2_scale(mx);
    if (threadIdx.x == 0) x_scale[m] = sc;
    const float inv = 1.f / sc;
    for (int i = threadIdx.x; i < K; i += blockDim.x) yr[i] = __float2half_rn(__half2float(xr[i]) * inv);
}

// Accumulate FP16 GEMM tile into FP32 output (kept for Gate 1 microbench)
__global__ void __launch_bounds__(256) k_accum_tile_f16_to_f32(
        const __half* __restrict__ tile, float* __restrict__ acc,
        const float* __restrict__ row_scale, float alpha, int M, int N, bool first_tile) {
    const size_t total = static_cast<size_t>(M) * N;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / N);
    const float v = __half2float(tile[idx]) * alpha * (row_scale ? row_scale[m] : 1.f);
    acc[idx] = first_tile ? v : (acc[idx] + v);
}

// ---------------------------------------------------------------- QK-Norm + NORM RoPE + Head-Split KV Store
// Supports both FP32 (T=float) and fused unscaled FP16 (T=__half with row_scale * alpha_{q,k,v})!
template <typename T>
__global__ void __launch_bounds__(128) k_qk_rope_kv_store(
        const T* __restrict__ Q_in,
        const T* __restrict__ K_in,
        const T* __restrict__ V_in,
        const float* __restrict__ row_scale,
        float alpha_q, float alpha_k, float alpha_v,
        const float* __restrict__ qnw,
        const float* __restrict__ knw,
        __half* __restrict__ Q_f16,
        __half* __restrict__ K_cache,
        __half* __restrict__ V_cache,
        int M, int pos0, int kv_stride,
        bool is_swa, int swa_cap, float rope_base, float eps,
        int q_in_stride = 4096, int kv_in_stride = 256) {
    __shared__ float sh[128];
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    if (m >= M) return;
    const int pos = pos0 + m;
    const float rs = row_scale ? row_scale[m] : 1.f;

    auto load_f32 = [](T x) -> float {
        if constexpr (sizeof(T) == 2) return __half2float(x);
        else return x;
    };

    if (bid < 32) {
        if (!Q_in) return;
        const size_t in_off  = static_cast<size_t>(m) * q_in_stride + static_cast<size_t>(bid) * 128;
        const size_t out_off = static_cast<size_t>(m) * 4096        + static_cast<size_t>(bid) * 128;
        const float v = load_f32(Q_in[in_off + tid]) * (rs * alpha_q);
        const float inv = rsqrtf(block_sum(v * v, red) * (1.f / 128.f) + eps);
        sh[tid] = v * inv * qnw[tid];
        __syncthreads();
        if (is_swa) {
            if (tid < 64) {
                const float freq = powf(rope_base, -2.f * static_cast<float>(tid) * (1.f / 128.f));
                const float ang = static_cast<float>(pos) * freq;
                float s, c;
                __sincosf(ang, &s, &c);
                const float a = sh[2 * tid], b = sh[2 * tid + 1];
                Q_f16[out_off + 2 * tid]     = __float2half_rn(a * c - b * s);
                Q_f16[out_off + 2 * tid + 1] = __float2half_rn(a * s + b * c);
            }
        } else {
            Q_f16[out_off + tid] = __float2half_rn(sh[tid]);
        }
    } else if (bid < 34) {
        const int kh = bid - 32;
        const float v = load_f32(K_in[static_cast<size_t>(m) * kv_in_stride + static_cast<size_t>(kh) * 128 + tid]) * (rs * alpha_k);
        const float inv = rsqrtf(block_sum(v * v, red) * (1.f / 128.f) + eps);
        sh[tid] = v * inv * knw[tid];
        __syncthreads();
        float val = sh[tid];
        if (is_swa) {
            const int pair = tid >> 1;
            const float freq = powf(rope_base, -2.f * static_cast<float>(pair) * (1.f / 128.f));
            const float ang = static_cast<float>(pos) * freq;
            float s, c;
            __sincosf(ang, &s, &c);
            const float a = sh[2 * pair], b = sh[2 * pair + 1];
            val = (tid & 1) ? (a * s + b * c) : (a * c - b * s);
        }
        const int slot = is_swa ? (pos & (swa_cap - 1)) : pos;
        K_cache[(static_cast<size_t>(kh) * kv_stride + slot) * 128 + tid] = __float2half_rn(val);
    } else {
        const int kh = bid - 34;
        const float val = load_f32(V_in[static_cast<size_t>(m) * kv_in_stride + static_cast<size_t>(kh) * 128 + tid]) * (rs * alpha_v);
        const int slot = is_swa ? (pos & (swa_cap - 1)) : pos;
        V_cache[(static_cast<size_t>(kh) * kv_stride + slot) * 128 + tid] = __float2half_rn(val);
    }
}

// Exact GL_Q8_PLANAR quantization for a slice of T tokens (2 heads, HEAD_SPLIT_K_THEN_V layout).
// Matches Section 4 of docs/DISAGGREGATED_PREFILL.md & gl_kernels.cuh:1554-1575 bit-for-bit!
// Input: K_cache, V_cache [2, max_P, 128] FP16 starting at token_start.
// Output: packed HEAD_SPLIT_K_THEN_V buffer:
//   head h (0..1) at offset h * T * 272:
//     [K_q: int8[T*128]] [K_s: half[T*4]] [V_q: int8[T*128]] [V_s: half[T*4]]
// Grid: (T, 4) -> blockIdx.y: 0=K_h0, 1=V_h0, 2=K_h1, 3=V_h1; 128 threads/block (4 warps = 4 groups of 32).
__global__ void __launch_bounds__(128) k_quantize_kv_slice_q8(
        const __half* __restrict__ K_cache,
        const __half* __restrict__ V_cache,
        uint8_t* __restrict__ dst_slice,
        int max_P, int token_start, int T) {
    const int t = blockIdx.x;
    const int which = blockIdx.y;  // 0=K0, 1=V0, 2=K1, 3=V1
    const int tid = threadIdx.x;   // 0..127
    if (t >= T) return;

    const int h = which >> 1;
    const int is_v = which & 1;
    const __half* src_plane = (is_v ? V_cache : K_cache) +
                              (static_cast<size_t>(h) * max_P + (token_start + t)) * 128;
    const float val = __half2float(src_plane[tid]);

    const float amax = warp_max(fabsf(val));
    const float sc = amax > 0.f ? amax / 127.f : 0.f;
    const float isc = sc > 0.f ? 1.f / sc : 0.f;
    const int q = max(-127, min(127, __float2int_rn(val * isc)));

    const size_t head_stride = static_cast<size_t>(T) * 272u;
    const size_t q_bytes = static_cast<size_t>(T) * 128u;
    const size_t s_bytes = static_cast<size_t>(T) * 8u;
    uint8_t* hp = dst_slice + static_cast<size_t>(h) * head_stride;
    int8_t* q_dst = reinterpret_cast<int8_t*>(hp + (is_v ? (q_bytes + s_bytes) : 0));
    __half* s_dst = reinterpret_cast<__half*>(hp + (is_v ? (2 * q_bytes + s_bytes) : q_bytes));

    q_dst[static_cast<size_t>(t) * 128 + tid] = static_cast<int8_t>(q);
    if ((tid & 31) == 0) {
        s_dst[static_cast<size_t>(t) * 4 + (tid >> 5)] = __float2half_rn(sc);
    }
}

// ---------------------------------------------------------------- Ampere sm_86 Tensor Core FlashAttention-2
// Specialized for Muse Glimmer 1.5: nqh=32, nkv=2 (GQA=16), hd=128.
// Uses PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` directly in registers:
//   - 1 block = BQ=4 tokens x 16 Q heads (1 KV head) = 64 query vectors, 4 warps (128 threads)
//   - Warp w (0..3) owns token (m0 + w) and ALL 16 Q heads of KV head kh!
//   - Every row 0..15 in a warp shares the exact same causal/SWA mask (zero masked-row waste!).
//   - BK = 32 keys staged in sK[32][136], sV[32][136] (total smem = 34.8 KB -> 2 blocks/SM, 0 dynamic smem).
//   - Pure in-register FP32 softmax + in-register O[16][128] accumulation + fused sigmoid(gate) epilogue!
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_h2(const __half& a, const __half& b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ uint32_t f2_to_h2_u32(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// 16-byte chunk XOR swizzle on 128-half rows (256 B/row = 16 chunks of 16 B -> zero smem bank conflicts!)
__device__ __forceinline__ int swz16(int row, int chunk) {
    return chunk ^ (row & 7);
}

// 16-byte chunk XOR swizzle on 64-half rows (128 B/row = 8 chunks of 16 B -> zero smem bank conflicts!)
__device__ __forceinline__ int swz8(int row, int chunk) {
    return chunk ^ (row & 7);
}

// Bit-exact UE4M3 (0..126 -> [0, 448], 0x7F -> 0.f) -> packed __half2 (zero FP conversion!)
__device__ __forceinline__ __half2 ue4m3_to_h2(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    const uint32_t sub  = __byte_perm(0x1E1C1800u, 0x23222120u, b) << 8;
    const uint32_t norm = (b + 64u) << 7;
    const uint32_t h16  = (b < 8u) ? sub : ((b == 0x7Fu) ? 0u : norm);
    const uint32_t h32  = h16 | (h16 << 16);
    return *reinterpret_cast<const __half2*>(&h32);
}

// Bit-exact in-register decode of 4 raw GGUF NVFP4 nibbles (uint16_t = 2 contiguous bytes) * UE4M3 scale -> (b0, b1)
// Matches mma.sync.aligned.m16n8k16.row.col B-fragment layout directly with ZERO weight repacking!
// Uses zero-extract bit masks: (w & 0x0707)<<4 selects both low nibbles, (w & 0x7070) selects both high nibbles!
__device__ __forceinline__ void decode_nvfp4_4(
        uint32_t w, __half2 sc_h2, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel0 = (w & 0x0707u) << 4;
    const uint32_t u0   = __byte_perm(0x3E3C3800u, 0x46444240u, sel0)
                        | ((w & 0x0008u) << 12) | ((w & 0x0800u) << 20);
    const __half2 h0    = __hmul2(*reinterpret_cast<const __half2*>(&u0), sc_h2);
    b0 = *reinterpret_cast<const uint32_t*>(&h0);

    const uint32_t sel1 = w & 0x7070u;
    const uint32_t u1   = __byte_perm(0x3E3C3800u, 0x46444240u, sel1)
                        | ((w & 0x0080u) << 8) | ((w & 0x8000u) << 16);
    const __half2 h1    = __hmul2(*reinterpret_cast<const __half2*>(&u1), sc_h2);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

__device__ __forceinline__ uint32_t ue4m3_to_h2_u32(uint32_t x) {
    const uint32_t b = x & 0x7Fu;
    const uint32_t sub  = __byte_perm(0x1E1C1800u, 0x23222120u, b) << 8;
    const uint32_t norm = (b + 64u) << 7;
    const uint32_t h16  = (b < 8u) ? sub : ((b == 0x7Fu) ? 0u : norm);
    return h16 | (h16 << 16);
}

// Multi-segment stacked NVFP4 weight plan (1..4 raw GGUF NVFP4 matrices stacked along N; each N_i must be mult of 128!)
struct Nvfp4SegPlan {
    int n_segs;
    int total_N;
    const uint8_t* ptr[4];
    int n_end[4];
    float w_scale[4];
};

// Marlin-style Fused W4A16 NVFP4 Tensor Core GEMM on Ampere sm_86:
//   Y[M, N] (FP16) = X[M, K] (FP16) @ W[N, K]^T (raw GGUF GT_NVFP4, zero repacking, zero d_w_f16_ VRAM!)
//   - Block tile: BM=128, BN=128, BK=64 (= exactly 1 raw 36-byte NVFP4 block per row!)
//   - 128 threads (1x4 warps: WM=128, WN=32, MT=8, NT=4 -> 8x B-dequant reuse, 128 FP32 acc regs, 0 spill!)
//   - Unified sB[2][128][9] (word 0 = 4x UE4M3 scales, words 1..8 = nibbles) -> 100% branchless cp.async!
//   - 42.0 KiB smem + MaxShared carveout -> 2 CTAs/SM (8 warps/SM) + double-buffered a_buf[2][4] (0 ldmatrix stalls)!
template <int STAGES = 2>
__global__ void __launch_bounds__(128, STAGES == 2 ? 2 : 1) k_gemm_nvfp4_w4a16_sm86(
        const __half* __restrict__ X,  // [M, K] row-major FP16
        Nvfp4SegPlan plan,
        __half* __restrict__ Y,        // [M, total_N] row-major FP16
        int M, int K) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int MT = 8;
    constexpr int NT = 4;
    constexpr int GROUP_M = 8;

    // L2-friendly CTA swizzling along M/N
    const int num_m = (M + BM - 1) / BM;
    const int num_n = plan.total_N / BN;
    const int pid = static_cast<int>(blockIdx.x);
    const int num_pid_in_group = GROUP_M * num_n;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid - group_id * num_pid_in_group;
    const int bm_idx = first_m + (in_group % group_size_m);
    const int bn_idx = in_group / group_size_m;

    const int m0 = bm_idx * BM;
    const int n0 = bn_idx * BN;

    // Resolve stacked segment once per CTA (all Glimmer N_i are exact multiples of 128!)
    const uint8_t* W_seg = plan.ptr[0];
    int seg_n0 = n0;
    float alpha = plan.w_scale[0];
    int prev_end = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < plan.n_segs && n0 >= prev_end && n0 < plan.n_end[s]) {
            W_seg  = plan.ptr[s];
            seg_n0 = n0 - prev_end;
            alpha  = plan.w_scale[s];
        }
        prev_end = plan.n_end[s];
    }

    // Shared memory: sA[STAGES][128][64] (16 KiB/st) + sB[STAGES][128][9] (4.5 KiB/st, unified scales+nibbles, 0 bank conflicts!)
    // + s_ue4m3[128] (512 B packed __half2 LUT) -> STAGES=2 = 41.5 KiB -> 2 CTAs/SM = 83 KiB <= 100 KiB!
    extern __shared__ uint8_t smem_raw[];
    constexpr size_t SA_STAGE_ELEMS = BM * BK;  // 8192 halves = 16384 B
    constexpr size_t SB_STAGE_WORDS = BN * 9;   // 1152 uint32 =  4608 B
    __half*   sA_base = reinterpret_cast<__half*>(smem_raw);
    uint32_t* sB_base = reinterpret_cast<uint32_t*>(smem_raw + STAGES * SA_STAGE_ELEMS * 2);
    uint32_t* s_ue4m3 = sB_base + STAGES * SB_STAGE_WORDS;

    const int tid  = threadIdx.x;  // 0..127
    s_ue4m3[tid] = ue4m3_to_h2_u32(static_cast<uint32_t>(tid));

    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int wn0  = warp * 32;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int nb_row = K >> 6;   // K / 64 (exact)
    const size_t w_row_stride = static_cast<size_t>(nb_row) * 36u;

    // Precompute branchless B-loader (128 * 9 = 1152 words / 128 thr = 9 exact iterations, 100% active threads!)
    int b_ld_r[9], b_ld_c[9];
#pragma unroll
    for (int it = 0; it < 9; ++it) {
        const int idx = it * 128 + tid;
        b_ld_r[it] = idx / 9;
        b_ld_c[it] = idx - b_ld_r[it] * 9;
    }

    auto issue_stage = [&](int st, int blk) {
        __half*   sA = sA_base + static_cast<size_t>(st) * SA_STAGE_ELEMS;
        uint32_t* sB = sB_base + static_cast<size_t>(st) * SB_STAGE_WORDS;

        // 1. Load A[m0..m0+127, blk*64..blk*64+63] FP16 -> XOR-swizzled sA (1024 16B chunks / 128 thr = 8 iters)
        const int k_base = blk * BK;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 128 + tid;
            const int r = idx >> 3;  // 0..127
            const int c = idx & 7;   // 0..7
            __half* dst = sA + r * BK + swz8(r, c) * 8;
            if (m0 + r < M) {
                cp_async_cg_16(dst, X + static_cast<size_t>(m0 + r) * K + k_base + c * 8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }

        // 2. Load raw NVFP4 B[seg_n0..seg_n0+127, blk] (9 uint32/row: word 0 = scales, words 1..8 = nibbles; 100% branchless!)
        const size_t blk_off = static_cast<size_t>(blk) * 36u;
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int r = b_ld_r[it];
            const int c = b_ld_c[it];
            const uint8_t* bp = W_seg + static_cast<size_t>(seg_n0 + r) * w_row_stride + blk_off;
            cp_async_ca_4(&sB[r * 9 + c], bp + c * 4);
        }
    };

    // Accumulators: 8x4 grid of m16n8 FP32 tiles = 128 floats
    float c[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c[mt][nt][0] = 0.f; c[mt][nt][1] = 0.f; c[mt][nt][2] = 0.f; c[mt][nt][3] = 0.f;
        }
    }

    // Prologue
    const int pre_stages = min(STAGES - 1, nb_row);
    for (int s = 0; s < pre_stages; ++s) {
        issue_stage(s, s);
        cp_async_commit();
    }
    if (pre_stages > 0) {
        if constexpr (STAGES == 2) {
            cp_async_wait_all();
        } else {
            if (pre_stages == STAGES - 1) cp_async_wait_group<STAGES - 2>();
            else cp_async_wait_all();
        }
        __syncthreads();
    }

    const int a_ld_row_off = lane & 15;
    const int a_ld_c0      = lane >> 4;  // 0 or 1

    for (int blk = 0; blk < nb_row; ++blk) {
        const int st = blk % STAGES;
        const int next_blk = blk + (STAGES - 1);
        if (next_blk < nb_row) {
            issue_stage(next_blk % STAGES, next_blk);
            cp_async_commit();
        }

        const __half*   sA = sA_base + static_cast<size_t>(st) * SA_STAGE_ELEMS;
        const uint32_t* sB = sB_base + static_cast<size_t>(st) * SB_STAGE_WORDS;

        // Load packed 4x UE4M3 micro-scales (word 0 of each row) ONCE per BK=64 block!
        uint32_t sc_pack[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            sc_pack[nt] = sB[(wn0 + nt * 8 + g) * 9];
        }

        // 4 k-substeps of K=16: single B decode per ksub (reused 8x across MT=8!) + double-buffered a_buf[2][4]!
#pragma unroll
        for (int ksub = 0; ksub < 4; ++ksub) {
            const int cbase = ksub * 2;
            uint32_t b0[NT], b1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int rb = wn0 + nt * 8 + g;
                const uint32_t q_word = sB[rb * 9 + 1 + ksub * 2 + (t >> 1)];
                const uint32_t w16 = (t & 1) ? (q_word >> 16) : (q_word & 0xFFFFu);
                const uint32_t sc_u32 = s_ue4m3[(sc_pack[nt] >> (ksub * 8)) & 0x7Fu];
                decode_nvfp4_4(w16, *reinterpret_cast<const __half2*>(&sc_u32), b0[nt], b1[nt]);
            }

            uint32_t a_buf[2][4];
            ldmatrix_x4(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                        sA + a_ld_row_off * BK + swz8(a_ld_row_off, cbase + a_ld_c0) * 8);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int acur = mt & 1;
                if (mt + 1 < MT) {
                    const int arn = (mt + 1) * 16 + a_ld_row_off;
                    ldmatrix_x4(a_buf[acur ^ 1][0], a_buf[acur ^ 1][1], a_buf[acur ^ 1][2], a_buf[acur ^ 1][3],
                                sA + arn * BK + swz8(arn, cbase + a_ld_c0) * 8);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mma_m16n8k16_f32_f16(
                        c[mt][nt][0], c[mt][nt][1], c[mt][nt][2], c[mt][nt][3],
                        a_buf[acur][0], a_buf[acur][1], a_buf[acur][2], a_buf[acur][3],
                        b0[nt], b1[nt],
                        c[mt][nt][0], c[mt][nt][1], c[mt][nt][2], c[mt][nt][3]);
                }
            }
        }

        if (blk + 1 < nb_row) {
            if (next_blk < nb_row) cp_async_wait_group<STAGES - 2>();
            else cp_async_wait_all();
            __syncthreads();
        }
    }

    // Epilogue: multiply by w_scale (alpha) in FP32 and store Y[M, total_N] as FP16 (__half2 coalesced writes!)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + mt * 16 + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
            __half* yr0 = Y + static_cast<size_t>(r0) * plan.total_N + n0 + wn0 + 2 * t;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                *reinterpret_cast<__half2*>(yr0 + nt * 8) =
                    __floats2half2_rn(c[mt][nt][0] * alpha, c[mt][nt][1] * alpha);
            }
        }
        if (r1 < M) {
            __half* yr1 = Y + static_cast<size_t>(r1) * plan.total_N + n0 + wn0 + 2 * t;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                *reinterpret_cast<__half2*>(yr1 + nt * 8) =
                    __floats2half2_rn(c[mt][nt][2] * alpha, c[mt][nt][3] * alpha);
            }
        }
    }
}

template <int STAGES = 2>
inline void launch_gemm_nvfp4_w4a16(
        const __half* X, const Nvfp4SegPlan& plan, __half* Y, int M, int K, cudaStream_t st,
        uint64_t ctx_gen = 0) {
    constexpr size_t smem_bytes = static_cast<size_t>(STAGES) * (128u * 64u * 2u + 128u * 9u * 4u) + 512u;
    static uint64_t set_gen = ~0ULL;
    if (ctx_gen == 0 || set_gen != ctx_gen) {
        cudaFuncSetAttribute(k_gemm_nvfp4_w4a16_sm86<STAGES>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_gemm_nvfp4_w4a16_sm86<STAGES>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes));
        set_gen = ctx_gen;
    }
    const int grid = ((M + 127) / 128) * (plan.total_N / 128);
    k_gemm_nvfp4_w4a16_sm86<STAGES><<<grid, 128, smem_bytes, st>>>(X, plan, Y, M, K);
}

// Upgraded Ampere sm_86 FlashAttention-2:
//   - BQ=16 tokens/CTA (512 threads = 16 warps/SM -> 4 warps/scheduler, 2x less global K/V traffic than BQ=8!)
//   - True 2-stage cp.async double-buffered sK[2][32][128] + sV[2][32][128] (96 KiB dynamic smem, 0 sync between Q@K^T and P@V!)
//   - Hardware ldmatrix.x4 / ldmatrix.x4.trans + XOR-swizzled smem + pure FP32 online softmax + fused sigmoid(gate)!
template <bool IS_SWA, typename GATE_T = float>
__global__ void __launch_bounds__(512, 1) k_fa_sm86_tc(
        const __half* __restrict__ Q,          // [M, 32, 128] FP16
        const GATE_T* __restrict__ gate,       // [M, gate_stride] FP32 or FP16 (optional)
        const float* __restrict__ gate_scale,  // [M] per-row scale when GATE_T=__half (optional)
        float gate_alpha,                      // scalar alpha when GATE_T=__half
        __half* __restrict__ out,              // [M, 32, 128] FP16
        const __half* __restrict__ K_cache,    // [2, kv_stride, 128] FP16 (head-split)
        const __half* __restrict__ V_cache,    // [2, kv_stride, 128] FP16 (head-split)
        int M, int pos0, int kv_stride, int swa_win, int swa_cap, float kq_scale,
        int gate_stride = 4096) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    // 96 KiB dynamic smem: sQ[16][16][128] (64 KiB) + sK[2][32][128] (16 KiB) + sV[2][32][128] (16 KiB)
    extern __shared__ __half smem_fa[];
    __half* sQ_base = smem_fa;
    __half* sK_base = sQ_base + BQ * 16 * HD;
    __half* sV_base = sK_base + 2 * BK * HD;

    const int m0 = blockIdx.x * BQ;
    const int kh = blockIdx.y;  // 0 or 1
    const int nm = min(BQ, M - m0);
    if (nm <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..15 -> token m0 + warp
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    // Load Q[m0 .. m0+nm-1, kh*16 .. kh*16+15, 0..127] into XOR-swizzled sQ via cp.async
    // 512 threads = 2 tokens per iteration -> max 8 cp.async per thread!
    for (int qi = (tid >> 8); qi < nm; qi += 2) {
        const __half* q_base = Q + static_cast<size_t>(m0 + qi) * 4096 + static_cast<size_t>(kh) * 2048;
        const int local_id = tid & 255;
        const int h = local_id >> 4;  // 0..15
        const int u = local_id & 15;  // 0..15 (16-byte chunk)
        cp_async_cg_16(sQ_base + (qi * 16 + h) * HD + swz16(h, u) * 8, q_base + h * 128 + u * 8);
    }

    // Per-warp accumulators: 16 tiles of 16x8 = [16 heads, 128 dims] in FP32
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        o[d][0] = 0.f; o[d][1] = 0.f; o[d][2] = 0.f; o[d][3] = 0.f;
    }
    float mx0 = -1e30f, mx1 = -1e30f;
    float l0 = 0.f, l1 = 0.f;

    const int qpos_min = pos0 + m0;
    const int qpos_max = pos0 + m0 + nm - 1;
    const int k_beg = IS_SWA ? max(0, qpos_min - swa_win + 1) : 0;
    const int k_end = qpos_max + 1;

    const __half* Kh = K_cache + static_cast<size_t>(kh) * kv_stride * 128;
    const __half* Vh = V_cache + static_cast<size_t>(kh) * kv_stride * 128;

    const bool warp_active = (warp < nm);
    const int my_qpos = pos0 + m0 + warp;
    const float sc_log2e = kq_scale * LOG2E;

    // 32 rows * 16 chunks = 512 chunks -> EXACTLY 1 cp.async per thread for K and 1 for V!
    const int kv_j = tid >> 4;  // 0..31
    const int kv_u = tid & 15;  // 0..15
    const int kv_off_swz = kv_j * HD + swz16(kv_j, kv_u) * 8;

    auto issue_kv_stage = [&](int st, int kp0_t) {
        const int nk_t = min(BK, k_end - kp0_t);
        __half* dstK = sK_base + st * (BK * HD) + kv_off_swz;
        __half* dstV = sV_base + st * (BK * HD) + kv_off_swz;
        if (kv_j < nk_t) {
            const int kp = kp0_t + kv_j;
            const int slot = IS_SWA ? (kp & (swa_cap - 1)) : kp;
            cp_async_cg_16(dstK, Kh + static_cast<size_t>(slot) * 128 + kv_u * 8);
            cp_async_cg_16(dstV, Vh + static_cast<size_t>(slot) * 128 + kv_u * 8);
        } else {
            *reinterpret_cast<uint4*>(dstK) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dstV) = make_uint4(0, 0, 0, 0);
        }
    };

    // Prologue: prefetch stage 0 (+ Q) and stage 1!
    if (k_beg < k_end) {
        issue_kv_stage(0, k_beg);
    }
    cp_async_commit();

    const bool has_stage1 = (k_beg + BK < k_end);
    if (has_stage1) {
        issue_kv_stage(1, k_beg + BK);
        cp_async_commit();
        cp_async_wait_group<1>();
    } else {
        cp_async_wait_all();
    }
    __syncthreads();

    const int q_ld_row = lane & 15;
    const int q_ld_c0  = lane >> 4;          // 0 or 1
    const int k_ld_row = ((lane >> 4) << 3) + (lane & 7);  // 0..15
    const int k_ld_c0  = (lane >> 3) & 1;    // 0 or 1
    const __half* sQ_w = sQ_base + warp * (16 * HD);

    int st = 0;
    for (int kp0 = k_beg; kp0 < k_end; kp0 += BK, st ^= 1) {
        const int nk = min(BK, k_end - kp0);
        const __half* sK = sK_base + st * (BK * HD);
        const __half* sV = sV_base + st * (BK * HD);

        if (warp_active) {
            const int w_kbeg = IS_SWA ? max(0, my_qpos - swa_win + 1) : 0;
            if ((kp0 <= my_qpos) && (kp0 + nk > w_kbeg)) {
                // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via ldmatrix.x4 + mma.m16n8k16
                float s[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
                }

#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    const int cbase = kk >> 3;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sQ_w + q_ld_row * HD + swz16(q_ld_row, cbase + q_ld_c0) * 8);

#pragma unroll
                    for (int nt2 = 0; nt2 < 2; ++nt2) {
                        const int kr = nt2 * 16 + k_ld_row;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, sK + kr * HD + swz16(kr, cbase + k_ld_c0) * 8);
                        const int nt0 = nt2 * 2;
                        const int nt1 = nt0 + 1;
                        mma_m16n8k16_f32_f16(
                            s[nt0][0], s[nt0][1], s[nt0][2], s[nt0][3],
                            a0, a1, a2, a3, b0_0, b1_0,
                            s[nt0][0], s[nt0][1], s[nt0][2], s[nt0][3]);
                        mma_m16n8k16_f32_f16(
                            s[nt1][0], s[nt1][1], s[nt1][2], s[nt1][3],
                            a0, a1, a2, a3, b0_1, b1_1,
                            s[nt1][0], s[nt1][1], s[nt1][2], s[nt1][3]);
                    }
                }

                // 2. Online softmax in registers
                float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + 2 * t;
                    const int c1 = c0 + 1;
                    const int kp_0 = kp0 + c0;
                    const int kp_1 = kp0 + c1;
                    bool v0 = (c0 < nk) && (kp_0 <= my_qpos);
                    bool v1 = (c1 < nk) && (kp_1 <= my_qpos);
                    if constexpr (IS_SWA) {
                        if (my_qpos - kp_0 >= swa_win) v0 = false;
                        if (my_qpos - kp_1 >= swa_win) v1 = false;
                    }
                    s[nt][0] = v0 ? (s[nt][0] * sc_log2e) : -1e30f;
                    s[nt][1] = v1 ? (s[nt][1] * sc_log2e) : -1e30f;
                    s[nt][2] = v0 ? (s[nt][2] * sc_log2e) : -1e30f;
                    s[nt][3] = v1 ? (s[nt][3] * sc_log2e) : -1e30f;
                    rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

                const float nmx0 = fmaxf(mx0, rmax0);
                const float nmx1 = fmaxf(mx1, rmax1);
                const float alpha0 = (nmx0 > mx0 && mx0 > -1e29f) ? fast_exp2f(mx0 - nmx0) : 1.f;
                const float alpha1 = (nmx1 > mx1 && mx1 > -1e29f) ? fast_exp2f(mx1 - nmx1) : 1.f;
                mx0 = nmx0;
                mx1 = nmx1;

                if (alpha0 != 1.f || alpha1 != 1.f) {
#pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o[d][0] *= alpha0; o[d][1] *= alpha0;
                        o[d][2] *= alpha1; o[d][3] *= alpha1;
                    }
                }

                float p[4][4];
                float rsum0 = 0.f, rsum1 = 0.f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    p[nt][0] = (s[nt][0] > -1e29f) ? fast_exp2f(s[nt][0] - mx0) : 0.f;
                    p[nt][1] = (s[nt][1] > -1e29f) ? fast_exp2f(s[nt][1] - mx0) : 0.f;
                    p[nt][2] = (s[nt][2] > -1e29f) ? fast_exp2f(s[nt][2] - mx1) : 0.f;
                    p[nt][3] = (s[nt][3] > -1e29f) ? fast_exp2f(s[nt][3] - mx1) : 0.f;
                    rsum0 += p[nt][0] + p[nt][1];
                    rsum1 += p[nt][2] + p[nt][3];
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                l0 = l0 * alpha0 + rsum0;
                l1 = l1 * alpha1 + rsum1;

                // 3. O[16, 128] += P[16, 32] @ V[32, 128] immediately (sV[st] is ALREADY in smem -> ZERO mid-tile sync!)
                {
                    const uint32_t a0 = f2_to_h2_u32(p[0][0], p[0][1]);
                    const uint32_t a1 = f2_to_h2_u32(p[0][2], p[0][3]);
                    const uint32_t a2 = f2_to_h2_u32(p[1][0], p[1][1]);
                    const uint32_t a3 = f2_to_h2_u32(p[1][2], p[1][3]);
                    const int vr = q_ld_row;  // 0..15
#pragma unroll
                    for (int dt2 = 0; dt2 < 8; ++dt2) {
                        const int vc = dt2 * 2 + q_ld_c0;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, sV + vr * HD + swz16(vr, vc) * 8);
                        const int d0 = dt2 * 2;
                        const int d1 = d0 + 1;
                        mma_m16n8k16_f32_f16(
                            o[d0][0], o[d0][1], o[d0][2], o[d0][3],
                            a0, a1, a2, a3, b0_0, b1_0,
                            o[d0][0], o[d0][1], o[d0][2], o[d0][3]);
                        mma_m16n8k16_f32_f16(
                            o[d1][0], o[d1][1], o[d1][2], o[d1][3],
                            a0, a1, a2, a3, b0_1, b1_1,
                            o[d1][0], o[d1][1], o[d1][2], o[d1][3]);
                    }
                }
                if (nk > 16) {
                    const uint32_t a0 = f2_to_h2_u32(p[2][0], p[2][1]);
                    const uint32_t a1 = f2_to_h2_u32(p[2][2], p[2][3]);
                    const uint32_t a2 = f2_to_h2_u32(p[3][0], p[3][1]);
                    const uint32_t a3 = f2_to_h2_u32(p[3][2], p[3][3]);
                    const int vr = 16 + q_ld_row;  // 16..31
#pragma unroll
                    for (int dt2 = 0; dt2 < 8; ++dt2) {
                        const int vc = dt2 * 2 + q_ld_c0;
                        uint32_t b0_0, b1_0, b0_1, b1_1;
                        ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, sV + vr * HD + swz16(vr, vc) * 8);
                        const int d0 = dt2 * 2;
                        const int d1 = d0 + 1;
                        mma_m16n8k16_f32_f16(
                            o[d0][0], o[d0][1], o[d0][2], o[d0][3],
                            a0, a1, a2, a3, b0_0, b1_0,
                            o[d0][0], o[d0][1], o[d0][2], o[d0][3]);
                        mma_m16n8k16_f32_f16(
                            o[d1][0], o[d1][1], o[d1][2], o[d1][3],
                            a0, a1, a2, a3, b0_1, b1_1,
                            o[d1][0], o[d1][1], o[d1][2], o[d1][3]);
                    }
                }
            }
        }

        // Wait for all warps to finish reading stage `st`, then refill stage `st` for kp0 + 2*BK and wait on stage `st^1`!
        if (kp0 + BK < k_end) {
            if (kp0 + 2 * BK < k_end) {
                __syncthreads();
                issue_kv_stage(st, kp0 + 2 * BK);
                cp_async_commit();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
        }
    }

    // Epilogue: normalize by 1/l, multiply by sigmoid(gate), write to out[m0+warp, kh*16+h, d] FP16
    if (warp_active) {
        const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
        const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
        const size_t obase0 = static_cast<size_t>(m0 + warp) * 4096        + static_cast<size_t>(kh * 16 + g) * 128;
        const size_t obase1 = static_cast<size_t>(m0 + warp) * 4096        + static_cast<size_t>(kh * 16 + g + 8) * 128;
        const size_t gbase0 = static_cast<size_t>(m0 + warp) * gate_stride + static_cast<size_t>(kh * 16 + g) * 128;
        const size_t gbase1 = static_cast<size_t>(m0 + warp) * gate_stride + static_cast<size_t>(kh * 16 + g + 8) * 128;
        const float gs = (sizeof(GATE_T) == 2) ? (gate_alpha * (gate_scale ? gate_scale[m0 + warp] : 1.f)) : 1.f;
        auto load_g = [&](size_t idx) -> float {
            if constexpr (sizeof(GATE_T) == 2) return __half2float(gate[idx]) * gs;
            else return gate[idx];
        };
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int c0 = dt * 8 + 2 * t;
            const int c1 = c0 + 1;
            float v00 = o[dt][0] * inv0, v01 = o[dt][1] * inv0;
            float v10 = o[dt][2] * inv1, v11 = o[dt][3] * inv1;
            if (gate) {
                v00 /= (1.f + expf(-load_g(gbase0 + c0)));
                v01 /= (1.f + expf(-load_g(gbase0 + c1)));
                v10 /= (1.f + expf(-load_g(gbase1 + c0)));
                v11 /= (1.f + expf(-load_g(gbase1 + c1)));
            }
            out[obase0 + c0] = __float2half_rn(v00);
            out[obase0 + c1] = __float2half_rn(v01);
            out[obase1 + c0] = __float2half_rn(v10);
            out[obase1 + c1] = __float2half_rn(v11);
        }
    }
}

template <bool IS_SWA, typename GATE_T = float>
inline void launch_fa_sm86_tc(
        const __half* Q, const GATE_T* gate, const float* gate_scale, float gate_alpha,
        __half* out, const __half* K_cache, const __half* V_cache,
        int M, int pos0, int kv_stride, int swa_win, int swa_cap, float kq_scale,
        cudaStream_t st, int gate_stride = 4096, uint64_t ctx_gen = 0) {
    constexpr int smem_bytes = (16 * 16 * 128 + 2 * 2 * 32 * 128) * 2;  // 98,304 B = 96 KiB
    static uint64_t set_gen = ~0ULL;
    if (ctx_gen == 0 || set_gen != ctx_gen) {
        cudaFuncSetAttribute(k_fa_sm86_tc<IS_SWA, GATE_T>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        set_gen = ctx_gen;
    }
    dim3 gfa((M + 15) / 16, 2);
    k_fa_sm86_tc<IS_SWA, GATE_T><<<gfa, 512, smem_bytes, st>>>(
        Q, gate, gate_scale, gate_alpha, out, K_cache, V_cache,
        M, pos0, kv_stride, swa_win, swa_cap, kq_scale, gate_stride);
}

// Reference pure-FP32 causal/SWA attention kernel (for numerical parity verification on 2,600 tokens)
template <bool IS_SWA>
__global__ void __launch_bounds__(128) k_fa_ref_f32(
        const float* __restrict__ Q,          // [M, 32, 128] FP32
        const float* __restrict__ gate,       // [M, 32, 128] FP32
        float* __restrict__ out,              // [M, 32, 128] FP32
        const float* __restrict__ K_all,      // [2, P, 128] FP32 (head-split)
        const float* __restrict__ V_all,      // [2, P, 128] FP32 (head-split)
        int M, int pos0, int P, int swa_win, float kq_scale) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int h = blockIdx.y;  // 0..31
    const int tid = threadIdx.x;  // 0..127
    if (m >= M) return;

    const int kh = h >> 4;
    const int qp = pos0 + m;
    const int k_beg = IS_SWA ? max(0, qp - swa_win + 1) : 0;
    const int k_end = qp + 1;

    const size_t qoff = static_cast<size_t>(m) * 4096 + static_cast<size_t>(h) * 128;
    const float qv = Q[qoff + tid];
    const float* Kh = K_all + static_cast<size_t>(kh) * P * 128;
    const float* Vh = V_all + static_cast<size_t>(kh) * P * 128;

    float mx = -1e30f;
    float l = 0.f;
    float acc = 0.f;
    for (int kp = k_beg; kp < k_end; ++kp) {
        const float dot = block_sum(qv * Kh[static_cast<size_t>(kp) * 128 + tid], red) * kq_scale;
        const float nmx = fmaxf(mx, dot);
        const float a = (mx > -1e29f) ? expf(mx - nmx) : 0.f;
        const float w = expf(dot - nmx);
        acc = acc * a + w * Vh[static_cast<size_t>(kp) * 128 + tid];
        l = l * a + w;
        mx = nmx;
    }
    float res = (l > 0.f) ? (acc / l) : 0.f;
    if (gate) res /= (1.f + expf(-gate[qoff + tid]));
    out[qoff + tid] = res;
}

}  // namespace duet::worker
