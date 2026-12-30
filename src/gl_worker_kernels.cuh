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

// RMSNorm: FP32 resid -> FP16 norm_x (used for pre-attn and pre-ffn norms, eps = 1e-5)
__global__ void __launch_bounds__(256) k_rmsnorm_f32_to_f16(
        const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y,
        int M, int D, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = x + static_cast<size_t>(m) * D;
    __half* yr = y + static_cast<size_t>(m) * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(D) + eps);
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv * w[i]);
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv);
    }
}

// Fused: resid[m] += rmsnorm(sub[m], post_w, post_eps=1e-8);
//        if (next_f16) next_f16[m] = half(rmsnorm(resid[m], pre_w, pre_eps=1e-5));
//        if (resid_out_f16) resid_out_f16[m] = half(resid[m]);
__global__ void __launch_bounds__(256) k_post_resid_norm_f16(
        const float* __restrict__ sub, const float* __restrict__ post_w, float post_eps,
        float* __restrict__ resid, const float* __restrict__ pre_w, float pre_eps,
        __half* __restrict__ next_f16, __half* __restrict__ resid_out_f16,
        int M, int D) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* sr = sub + static_cast<size_t>(m) * D;
    float* rr = resid + static_cast<size_t>(m) * D;
    float ss1 = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = sr[i];
        ss1 = fmaf(v, v, ss1);
    }
    const float inv1 = rsqrtf(block_sum(ss1, red) / static_cast<float>(D) + post_eps);
    float ss2 = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float r = fmaf(sr[i] * inv1, post_w[i], rr[i]);
        rr[i] = r;
        ss2 = fmaf(r, r, ss2);
        if (resid_out_f16) resid_out_f16[static_cast<size_t>(m) * D + i] = __float2half_rn(r);
    }
    if (next_f16) {
        const float inv2 = rsqrtf(block_sum(ss2, red) / static_cast<float>(D) + pre_eps);
        __half* ny = next_f16 + static_cast<size_t>(m) * D;
        if (pre_w) {
            for (int i = threadIdx.x; i < D; i += blockDim.x) ny[i] = __float2half_rn(rr[i] * inv2 * pre_w[i]);
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) ny[i] = __float2half_rn(rr[i] * inv2);
        }
    }
}

// Elementwise SwiGLU: out_f16[i] = half(silu(gate_f32[i]) * up_f32[i])
__global__ void __launch_bounds__(256) k_silu_mul_f32_to_f16(
        const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        y[i] = __float2half_rn((gv / (1.f + expf(-gv))) * u[i]);
    }
}

// Per-row power-of-two scale for tiled FP16-accum mode:
// Finds max |x| per row, sets x_scale[m] = pow2(max) so |x / x_scale[m]| <= 2.0, writes FP16 X_scaled
__device__ __forceinline__ float pow2_scale(float amax) {
    if (amax > 2.f || (amax > 1e-20f && amax < 1e-2f)) {
        int e = 0;
        frexpf(amax, &e);
        return ldexpf(1.f, e - 1);
    }
    return 1.f;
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

// Accumulate FP16 GEMM tile into FP32 output (with optional final row scaling)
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
// Q_f32: [M, 32, 128] -> Q_f16: [M, 32, 128] (post q_norm + optional SWA NORM RoPE)
// K_f32: [M, 2, 128]  -> K_cache: head-split [2, kv_stride, 128] FP16 (post k_norm + optional SWA NORM RoPE)
// V_f32: [M, 2, 128]  -> V_cache: head-split [2, kv_stride, 128] FP16
// SWA: slot = (pos0 + m) & (swa_cap - 1), kv_stride = swa_cap
// Global: slot = pos0 + m, kv_stride = max_P (NoPE: NO RoPE!)
// Grid: (M, 32 + 2 + 2 = 36), 128 threads/block.
__global__ void __launch_bounds__(128) k_qk_rope_kv_store(
        const float* __restrict__ Q_f32,
        const float* __restrict__ K_f32,
        const float* __restrict__ V_f32,
        const float* __restrict__ qnw,
        const float* __restrict__ knw,
        __half* __restrict__ Q_f16,
        __half* __restrict__ K_cache,
        __half* __restrict__ V_cache,
        int M, int pos0, int kv_stride,
        bool is_swa, int swa_cap, float rope_base, float eps) {
    __shared__ float sh[128];
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x;  // 0..127
    if (m >= M) return;
    const int pos = pos0 + m;

    if (bid < 32) {
        // Q head bid in 0..31
        const size_t off = static_cast<size_t>(m) * 4096 + static_cast<size_t>(bid) * 128;
        const float v = Q_f32[off + tid];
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
                Q_f16[off + 2 * tid]     = __float2half_rn(a * c - b * s);
                Q_f16[off + 2 * tid + 1] = __float2half_rn(a * s + b * c);
            }
        } else {
            Q_f16[off + tid] = __float2half_rn(sh[tid]);
        }
    } else if (bid < 34) {
        // K head kh in 0..1
        const int kh = bid - 32;
        const float v = K_f32[static_cast<size_t>(m) * 256 + static_cast<size_t>(kh) * 128 + tid];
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
        // V head kh in 0..1
        const int kh = bid - 34;
        const float val = V_f32[static_cast<size_t>(m) * 256 + static_cast<size_t>(kh) * 128 + tid];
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

template <bool IS_SWA>
__global__ void __launch_bounds__(128, 2) k_fa_sm86_tc(
        const __half* __restrict__ Q,          // [M, 32, 128] FP16
        const float* __restrict__ gate,        // [M, 32, 128] FP32 (optional; if nullptr, no gate)
        __half* __restrict__ out,              // [M, 32, 128] FP16
        const __half* __restrict__ K_cache,    // [2, kv_stride, 128] FP16 (head-split)
        const __half* __restrict__ V_cache,    // [2, kv_stride, 128] FP16 (head-split)
        int M, int pos0, int kv_stride, int swa_win, int swa_cap, float kq_scale) {
    constexpr int BQ = 4;
    constexpr int BK = 32;
    constexpr int HD_PAD = 136;  // 128 + 8 halves to avoid shared bank conflicts
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(16) __half sQ[BQ][16][HD_PAD];   // 17,408 B
    __shared__ __align__(16) __half sK[BK][HD_PAD];       //  8,704 B
    __shared__ __align__(16) __half sV[BK][HD_PAD];       //  8,704 B (total 34.8 KB)

    const int m0 = blockIdx.x * BQ;
    const int kh = blockIdx.y;  // 0 or 1
    const int nm = min(BQ, M - m0);
    if (nm <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> token m0 + warp
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    // Load Q[m0 .. m0+nm-1, kh*16 .. kh*16+15, 0..127] into sQ (vectorized uint4 = 8 halves)
    for (int qi = 0; qi < nm; ++qi) {
        const __half* q_base = Q + static_cast<size_t>(m0 + qi) * 4096 + static_cast<size_t>(kh) * 2048;
        for (int idx = tid; idx < 256; idx += 128) {  // 16 heads * 16 uint4s = 256 uint4s
            const int h = idx >> 4;
            const int u = idx & 15;
            *reinterpret_cast<uint4*>(&sQ[qi][h][u * 8]) =
                __ldg(reinterpret_cast<const uint4*>(q_base + h * 128) + u);
        }
    }
    __syncthreads();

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

    for (int kp0 = k_beg; kp0 < k_end; kp0 += BK) {
        const int nk = min(BK, k_end - kp0);

        // Cooperatively load K[kp0..kp0+nk-1] and V[kp0..kp0+nk-1] into sK, sV
        // 32 rows * 16 uint4s = 512 uint4s -> 4 iterations per thread
        for (int idx = tid; idx < 512; idx += 128) {
            const int j = idx >> 4;
            const int u = idx & 15;
            if (j < nk) {
                const int kp = kp0 + j;
                const int slot = IS_SWA ? (kp & (swa_cap - 1)) : kp;
                *reinterpret_cast<uint4*>(&sK[j][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(Kh + static_cast<size_t>(slot) * 128) + u);
                *reinterpret_cast<uint4*>(&sV[j][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(Vh + static_cast<size_t>(slot) * 128) + u);
            } else {
                *reinterpret_cast<uint4*>(&sK[j][u * 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sV[j][u * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (warp_active) {
            // Check if entire tile is outside this warp's window/causal range
            const int w_kbeg = IS_SWA ? max(0, my_qpos - swa_win + 1) : 0;
            const bool tile_useful = (kp0 <= my_qpos) && (kp0 + nk > w_kbeg);
            if (tile_useful) {
                // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T using 4 n-tiles (each 16x8) x 8 k-steps (16)
                float s[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
                }

#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    // Load A fragment from sQ[warp][16][kk..kk+15]
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[warp][g][kk + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[warp][g + 8][kk + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[warp][g][kk + 2 * t + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[warp][g + 8][kk + 2 * t + 8]);

#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kn = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kn][kk + 2 * t]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kn][kk + 2 * t + 8]);
                        mma_m16n8k16_f32_f16(
                            s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                            a0, a1, a2, a3, b0, b1,
                            s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
                    }
                }

                // 2. Apply scale + causal/SWA mask + online softmax in registers!
                // Thread (g, t) holds cols (nt*8 + 2*t) and (nt*8 + 2*t + 1) for row r0=g and row r1=g+8.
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
                // 4-lane sub-warp max reduction (lanes 4*g + 0..3)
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

                float rsum0 = 0.f, rsum1 = 0.f;
                float p[4][4];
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

                // 3. O[16, 128] += P[16, 32] @ V[32, 128] (2 k-steps of 16 x 16 d-tiles of 8!)
                // Step 0: keys 0..15 -> a0=(p0.0,p0.1), a1=(p0.2,p0.3), a2=(p1.0,p1.1), a3=(p1.2,p1.3)
                {
                    const uint32_t a0 = f2_to_h2_u32(p[0][0], p[0][1]);
                    const uint32_t a1 = f2_to_h2_u32(p[0][2], p[0][3]);
                    const uint32_t a2 = f2_to_h2_u32(p[1][0], p[1][1]);
                    const uint32_t a3 = f2_to_h2_u32(p[1][2], p[1][3]);
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const int dc = dt * 8 + g;
                        const uint32_t b0 = pack_h2(sV[2 * t][dc],     sV[2 * t + 1][dc]);
                        const uint32_t b1 = pack_h2(sV[2 * t + 8][dc], sV[2 * t + 9][dc]);
                        mma_m16n8k16_f32_f16(
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                            a0, a1, a2, a3, b0, b1,
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
                    }
                }
                // Step 1: keys 16..31 -> a0=(p2.0,p2.1), a1=(p2.2,p2.3), a2=(p3.0,p3.1), a3=(p3.2,p3.3)
                if (nk > 16) {
                    const uint32_t a0 = f2_to_h2_u32(p[2][0], p[2][1]);
                    const uint32_t a1 = f2_to_h2_u32(p[2][2], p[2][3]);
                    const uint32_t a2 = f2_to_h2_u32(p[3][0], p[3][1]);
                    const uint32_t a3 = f2_to_h2_u32(p[3][2], p[3][3]);
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const int dc = dt * 8 + g;
                        const uint32_t b0 = pack_h2(sV[16 + 2 * t][dc],     sV[16 + 2 * t + 1][dc]);
                        const uint32_t b1 = pack_h2(sV[16 + 2 * t + 8][dc], sV[16 + 2 * t + 9][dc]);
                        mma_m16n8k16_f32_f16(
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                            a0, a1, a2, a3, b0, b1,
                            o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by 1/l, multiply by sigmoid(gate), write to out[m0+warp, kh*16+h, d] FP16
    if (warp_active) {
        const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
        const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
        const size_t base0 = static_cast<size_t>(m0 + warp) * 4096 + static_cast<size_t>(kh * 16 + g) * 128;
        const size_t base1 = static_cast<size_t>(m0 + warp) * 4096 + static_cast<size_t>(kh * 16 + g + 8) * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int c0 = dt * 8 + 2 * t;
            const int c1 = c0 + 1;
            float v00 = o[dt][0] * inv0, v01 = o[dt][1] * inv0;
            float v10 = o[dt][2] * inv1, v11 = o[dt][3] * inv1;
            if (gate) {
                v00 /= (1.f + expf(-gate[base0 + c0]));
                v01 /= (1.f + expf(-gate[base0 + c1]));
                v10 /= (1.f + expf(-gate[base1 + c0]));
                v11 /= (1.f + expf(-gate[base1 + c1]));
            }
            out[base0 + c0] = __float2half_rn(v00);
            out[base0 + c1] = __float2half_rn(v01);
            out[base1 + c0] = __float2half_rn(v10);
            out[base1 + c1] = __float2half_rn(v11);
        }
    }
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
