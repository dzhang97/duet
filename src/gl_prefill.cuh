// gl_prefill.cuh - Muse Glimmer 1.5 + DFlash-2 batched GEMM (HFMA2 FP16 with per-token power-of-two scaling &
// FP32 accumulation) and shared-KV FlashAttention (39 SWA FP16 + 13 Global 8-bit) for sm_60 (Tesla P100).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include "gl_kernels.cuh"

namespace duet {
namespace glk {

// ---------------------------------------------------------------- Per-token power-of-two normalization X (fp32) -> X_h2 (half2)
// Finds max |x| per row m, picks exact power-of-two x_scale[m] so |x / x_scale| <= 2.0 (zero mantissa rounding!),
// and packs consecutive pairs (x[2i], x[2i+1]) into half2. Grid: (M), 256 threads.
__global__ void k_gl_pack_x_h2(const float* __restrict__ X, int M, int K,
                               __half2* __restrict__ Xh2, float* __restrict__ x_scale, float mul = 1.f) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = X + (size_t) m * K;
    float amax = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    // block max
    amax = warp_max(amax);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) red[w] = amax;
    __syncthreads();
    if (w == 0) {
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
        v = warp_max(v);
        if (threadIdx.x == 0) {
            const float sc = pow2_x_scale(v);
            red[0] = sc;
            x_scale[m] = sc;
        }
    }
    __syncthreads();
    const float inv = mul / red[0];
    __half2* dst = Xh2 + (size_t) m * (K >> 1);
    const int kh = K >> 1;
    for (int i = threadIdx.x; i < kh; i += blockDim.x) {
        dst[i] = __floats2half2_rn(xr[2 * i] * inv, xr[2 * i + 1] * inv);
    }
}

// ---------------------------------------------------------------- Dequantize 16 weights -> 8 half2 k-pairs
// For GL_NV4R: uses c_ue4m3_h32 (exact /32 scaling -> guaranteed FP16 normal, zero overflow/underflow!).
// Callers of GL_NV4R multiply final FP32 accumulator by (32.0f * w_scale * x_scale[m]).
// Other formats: multiply by (w_scale * x_scale[m]).
template <int FMT>
__device__ __forceinline__ void deq16_h2(const uint8_t* __restrict__ row, int K, int sb16,
                                         const __half2* __restrict__ s_e2m1, __half2* out) {
    if constexpr (FMT == GL_NV4R) {
        const uint2 qv = __ldg((const uint2*) (row + (size_t) sb16 * 8));
        const uint8_t scb = __ldg(row + (K >> 1) + sb16);
        const __half2 sc2 = ue4m3_to_h2_32(scb);
        const __half2 c16k = __float2half2_rn(16384.f);
        const uint32_t w0 = qv.x, w1 = qv.y;
        out[0] = __hmul2(__hmul2(nv4p_h0(w0), c16k), sc2);
        out[1] = __hmul2(__hmul2(nv4p_h1(w0), c16k), sc2);
        out[2] = __hmul2(__hmul2(nv4p_h2(w0), c16k), sc2);
        out[3] = __hmul2(__hmul2(nv4p_h3(w0), c16k), sc2);
        out[4] = __hmul2(__hmul2(nv4p_h0(w1), c16k), sc2);
        out[5] = __hmul2(__hmul2(nv4p_h1(w1), c16k), sc2);
        out[6] = __hmul2(__hmul2(nv4p_h2(w1), c16k), sc2);
        out[7] = __hmul2(__hmul2(nv4p_h3(w1), c16k), sc2);
    } else if constexpr (FMT == GL_Q4R) {
        const int sb32 = sb16 >> 1, h = sb16 & 1;
        const int b = sb32 >> 3, j = sb32 & 7, p = j >> 1;
        const uint4 hv = __ldg((const uint4*) (row + (size_t) (K / 256) * 128 + (size_t) b * 16));
        const uint4 qv = __ldg((const uint4*) (row + (size_t) b * 128 + 32 * p + 16 * h));
        const __half2 dd = *(const __half2*) &hv.x;
        const uint32_t s03 = hv.y, s47 = hv.z, s8b = hv.w;
        uint32_t sc, mn;
        if (j < 4) { sc = (s03 >> (8 * j)) & 63; mn = (s47 >> (8 * j)) & 63; }
        else {
            const int jj = j - 4;
            const uint32_t hi = (s8b >> (8 * jj)) & 0xFF;
            sc = (hi & 0xF) | (((s03 >> (8 * jj)) >> 6 & 3) << 4);
            mn = (hi >> 4) | (((s47 >> (8 * jj)) >> 6 & 3) << 4);
        }
        const float d = __low2float(dd), dmin = __high2float(dd);
        const __half2 ds2 = __float2half2_rn(d * (float) sc), dm2 = __float2half2_rn(dmin * (float) mn);
        const __half2 c1024 = __float2half2_rn(1024.f);
        const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = (j & 1) ? ((w[i] >> 4) & 0x0F0F0F0Fu) : (w[i] & 0x0F0F0F0Fu);
            const uint32_t lo = __byte_perm(x, 0x64u, 0x4140), hi = __byte_perm(x, 0x64u, 0x4342);
            out[2 * i]     = __hfma2(__hsub2(*(const __half2*) &lo, c1024), ds2, __hneg2(dm2));
            out[2 * i + 1] = __hfma2(__hsub2(*(const __half2*) &hi, c1024), ds2, __hneg2(dm2));
        }
    } else if constexpr (FMT == GL_Q8R) {
        const __half sc = __ldg((const __half*) (row + K) + (sb16 >> 1));
        const __half2 sc2 = __half2half2(sc);
        const uint4 wv = __ldg((const uint4*) (row + (size_t) sb16 * 16));
        const int8_t* q = (const int8_t*) &wv;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __hmul2(__floats2half2_rn((float) q[2 * i], (float) q[2 * i + 1]), sc2);
    } else if constexpr (FMT == GL_BF16) {
        const uint4* r = (const uint4*) ((const uint16_t*) row + (size_t) sb16 * 16);
        const uint4 v0 = __ldg(r), v1 = __ldg(r + 1);
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __floats2half2_rn(__uint_as_float(w[i] << 16), __uint_as_float(w[i] & 0xFFFF0000u));
    } else {
        const float* r = (const float*) row + (size_t) sb16 * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __floats2half2_rn(r[2 * i], r[2 * i + 1]);
    }
}

// Bit-exact zero-smem PRMT E2M1 -> half2 decoders (1 PRMT per half2, zero bank conflicts, zero smem!)
static __device__ __forceinline__ __half2 gl_h2_from_u32(uint32_t v) {
    return *reinterpret_cast<const __half2*>(&v);
}
static __device__ __forceinline__ __half2 e2m1_b0_h2(uint32_t q) {
    uint32_t sel = ((q << 4) & 0x0070u) | ((q << 8) & 0x7000u);
    uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t sgn = ((q << 12) & 0x8000u) | ((q << 24) & 0x80000000u);
    return gl_h2_from_u32(mag | sgn);
}
static __device__ __forceinline__ __half2 e2m1_b1_h2(uint32_t q) {
    uint32_t sel = ((q >> 4) & 0x0070u) | (q & 0x7000u);
    uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t sgn = ((q << 4) & 0x8000u) | ((q << 16) & 0x80000000u);
    return gl_h2_from_u32(mag | sgn);
}
static __device__ __forceinline__ __half2 e2m1_b2_h2(uint32_t q) {
    uint32_t sel = ((q >> 12) & 0x0070u) | ((q >> 8) & 0x7000u);
    uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t sgn = ((q >> 4) & 0x8000u) | ((q << 8) & 0x80000000u);
    return gl_h2_from_u32(mag | sgn);
}
static __device__ __forceinline__ __half2 e2m1_b3_h2(uint32_t q) {
    uint32_t sel = ((q >> 20) & 0x0070u) | ((q >> 16) & 0x7000u);
    uint32_t mag = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    uint32_t sgn = ((q >> 12) & 0x8000u) | (q & 0x80000000u);
    return gl_h2_from_u32(mag | sgn);
}

// ---------------------------------------------------------------- Shared-X PRMT NVFP4 Multi-M GEMM (M = 2..16)
// 8 warps = 256 threads = 16 half-warps (16 lanes/row, BK = 256 -> 128B qs + 16B sc coalesced!).
// 2 rows/half-warp = 32 output rows/block. Stages X tile [MM, 256] in shared memory (MM * 512B; M=16 -> 8 KB)
// with 2-way multicast broadcast across half-warps, zero smem LUT bank conflicts (PRMT E2M1), and software-pipelined W loads.
template <int MM>
__global__ void __launch_bounds__(256) k_gl_gvm_nv4_prmt(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ x_scale,
        float* __restrict__ Y, int M) {
    __shared__ uint4 sX[MM][2][16];
    __shared__ float s_acc[16][2][MM]; // only used when K > 16384 (e.g., DFlash-2 fc K = 33280)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int t = lane & 15;
    const int hw_id = warp * 2 + hw;
    const int r_base = (blockIdx.x * 16 + hw_id) * 2;
    const int n_sb = K >> 4;
    const int kh = K >> 1;
    const int K8 = K >> 3;
    const bool need_mid_flush = (K > 16384);

    if (need_mid_flush && t == 0) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int m = 0; m < MM; ++m) s_acc[hw_id][r][m] = 0.f;
    }

    __half2 acc[2][MM];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[r][m] = __float2half2_rn(0.f);

    const uint8_t* q_row[2];
    const uint8_t* s_row[2];
    bool rok[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = r_base + r;
        rok[r] = row < N;
        const uint8_t* rp = rok[r] ? (W + (size_t) row * rb) : W;
        q_row[r] = rp;
        s_row[r] = rp + kh;
    }

    const int n_tiles = (K + 255) >> 8;
    const uint4* X4 = (const uint4*) Xh2;

    uint2 q_cur[2];
    uint8_t s_cur[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rok[r] && t < n_sb) {
            q_cur[r] = __ldg((const uint2*) (q_row[r] + (size_t) t * 8));
            s_cur[r] = __ldg(s_row[r] + t);
        } else {
            q_cur[r] = make_uint2(0, 0);
            s_cur[r] = 0;
        }
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int x4_base = tile << 5;
        constexpr int total_u4 = MM * 32;
#pragma unroll
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int m = idx >> 5;
            const int off = idx & 31;
            const int k8 = x4_base + off;
            sX[m][off & 1][off >> 1] = (m < M && k8 < K8) ? __ldg(X4 + (size_t) m * K8 + k8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        uint2 q_nxt[2];
        uint8_t s_nxt[2];
        if (tile + 1 < n_tiles) {
            const int sb_nxt = ((tile + 1) << 4) + t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (rok[r] && sb_nxt < n_sb) {
                    q_nxt[r] = __ldg((const uint2*) (q_row[r] + (size_t) sb_nxt * 8));
                    s_nxt[r] = __ldg(s_row[r] + sb_nxt);
                } else {
                    q_nxt[r] = make_uint2(0, 0);
                    s_nxt[r] = 0;
                }
            }
        }

        __half2 sh[2];
        __half2 w0[2][4], w1[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sh[r] = ue4m3_to_h2_32(s_cur[r]);
            const uint32_t qx = q_cur[r].x, qy = q_cur[r].y;
            w0[r][0] = nv4p_h0(qx); w0[r][1] = nv4p_h1(qx);
            w0[r][2] = nv4p_h2(qx); w0[r][3] = nv4p_h3(qx);
            w1[r][0] = nv4p_h0(qy); w1[r][1] = nv4p_h1(qy);
            w1[r][2] = nv4p_h2(qy); w1[r][3] = nv4p_h3(qy);
        }

#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const uint4 u0 = sX[m][0][t];
            const uint4 u1 = sX[m][1][t];
            const __half2 x0 = gl_h2_from_u32(u0.x), x1 = gl_h2_from_u32(u0.y);
            const __half2 x2 = gl_h2_from_u32(u0.z), x3 = gl_h2_from_u32(u0.w);
            const __half2 x4 = gl_h2_from_u32(u1.x), x5 = gl_h2_from_u32(u1.y);
            const __half2 x6 = gl_h2_from_u32(u1.z), x7 = gl_h2_from_u32(u1.w);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                __half2 d = __hmul2(w0[r][0], x0);
                d = __hfma2(w0[r][1], x1, d);
                d = __hfma2(w0[r][2], x2, d);
                d = __hfma2(w0[r][3], x3, d);
                d = __hfma2(w1[r][0], x4, d);
                d = __hfma2(w1[r][1], x5, d);
                d = __hfma2(w1[r][2], x6, d);
                d = __hfma2(w1[r][3], x7, d);
                acc[r][m] = __hfma2(d, sh[r], acc[r][m]);
            }
        }

        if (need_mid_flush && ((tile & 31) == 31)) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    const float2 f2 = __half22float2(acc[r][m]);
                    float v = f2.x + f2.y;
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    if (t == 0) s_acc[hw_id][r][m] += v;
                    acc[r][m] = __float2half2_rn(0.f);
                }
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            q_cur[r] = q_nxt[r];
            s_cur[r] = s_nxt[r];
        }
        __syncthreads();
    }

    const float ws = 64.f * w_scale;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!rok[r]) continue;
        const int gn = r_base + r;
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float2 f2 = __half22float2(acc[r][m]);
            float v = f2.x + f2.y;
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (t == 0 && m < M) {
                const float tot = need_mid_flush ? (s_acc[hw_id][r][m] + v) : v;
                Y[(size_t) m * N + gn] = tot * ws * x_scale[m];
            }
        }
    }
}

// Fused Q+K+V(+Gate) Shared-X PRMT NVFP4 GEMM for M = 2..16!
// Launches all 3 or 4 projections in ONE grid so small wk/wv (N=128) saturate all 56 SMs and X is loaded once.
template <int MM>
__global__ void __launch_bounds__(256) k_gl_gvm_qkvg_nv4_prmt(
        QkvgArgs a, const __half2* __restrict__ Xh2, const float* __restrict__ x_scale, int M) {
    __shared__ uint4 sX[MM][2][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int t = lane & 15;
    const int hw_id = warp * 2 + hw;
    const int r_base = (blockIdx.x * 16 + hw_id) * 2;
    const int K = a.K;
    const int n_sb = K >> 4;
    const int kh = K >> 1;
    const int K8 = K >> 3;

    const int n0 = a.N[0], n01 = n0 + a.N[1], n012 = n01 + a.N[2], tot = n012 + a.N[3];

    const uint8_t* q_row[2];
    const uint8_t* s_row[2];
    float* y_base[2];
    int y_stride[2];
    int y_col[2];
    float y_sc[2];
    bool rok[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int g = r_base + r;
        rok[r] = g < tot;
        if (rok[r]) {
            int w_id, idx;
            if (g < n0)        { w_id = 0; idx = g; }
            else if (g < n01)  { w_id = 1; idx = g - n0; }
            else if (g < n012) { w_id = 2; idx = g - n01; }
            else               { w_id = 3; idx = g - n012; }
            const uint8_t* rp = a.W[w_id] + (size_t) idx * a.rb[w_id];
            q_row[r] = rp;
            s_row[r] = rp + kh;
            y_base[r] = a.Y[w_id];
            y_stride[r] = a.N[w_id];
            y_col[r] = idx;
            y_sc[r] = 64.f * a.scale[w_id];
        } else {
            q_row[r] = a.W[0];
            s_row[r] = a.W[0] + kh;
            y_base[r] = nullptr;
            y_stride[r] = 0;
            y_col[r] = 0;
            y_sc[r] = 0.f;
        }
    }

    __half2 acc[2][MM];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[r][m] = __float2half2_rn(0.f);

    const int n_tiles = (K + 255) >> 8;
    const uint4* X4 = (const uint4*) Xh2;

    uint2 q_cur[2];
    uint8_t s_cur[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rok[r] && t < n_sb) {
            q_cur[r] = __ldg((const uint2*) (q_row[r] + (size_t) t * 8));
            s_cur[r] = __ldg(s_row[r] + t);
        } else {
            q_cur[r] = make_uint2(0, 0);
            s_cur[r] = 0;
        }
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int x4_base = tile << 5;
        constexpr int total_u4 = MM * 32;
#pragma unroll
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int m = idx >> 5;
            const int off = idx & 31;
            const int k8 = x4_base + off;
            sX[m][off & 1][off >> 1] = (m < M && k8 < K8) ? __ldg(X4 + (size_t) m * K8 + k8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        uint2 q_nxt[2];
        uint8_t s_nxt[2];
        if (tile + 1 < n_tiles) {
            const int sb_nxt = ((tile + 1) << 4) + t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (rok[r] && sb_nxt < n_sb) {
                    q_nxt[r] = __ldg((const uint2*) (q_row[r] + (size_t) sb_nxt * 8));
                    s_nxt[r] = __ldg(s_row[r] + sb_nxt);
                } else {
                    q_nxt[r] = make_uint2(0, 0);
                    s_nxt[r] = 0;
                }
            }
        }

        __half2 sh[2];
        __half2 w0[2][4], w1[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sh[r] = ue4m3_to_h2_32(s_cur[r]);
            const uint32_t qx = q_cur[r].x, qy = q_cur[r].y;
            w0[r][0] = nv4p_h0(qx); w0[r][1] = nv4p_h1(qx);
            w0[r][2] = nv4p_h2(qx); w0[r][3] = nv4p_h3(qx);
            w1[r][0] = nv4p_h0(qy); w1[r][1] = nv4p_h1(qy);
            w1[r][2] = nv4p_h2(qy); w1[r][3] = nv4p_h3(qy);
        }

#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const uint4 u0 = sX[m][0][t];
            const uint4 u1 = sX[m][1][t];
            const __half2 x0 = gl_h2_from_u32(u0.x), x1 = gl_h2_from_u32(u0.y);
            const __half2 x2 = gl_h2_from_u32(u0.z), x3 = gl_h2_from_u32(u0.w);
            const __half2 x4 = gl_h2_from_u32(u1.x), x5 = gl_h2_from_u32(u1.y);
            const __half2 x6 = gl_h2_from_u32(u1.z), x7 = gl_h2_from_u32(u1.w);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                __half2 d = __hmul2(w0[r][0], x0);
                d = __hfma2(w0[r][1], x1, d);
                d = __hfma2(w0[r][2], x2, d);
                d = __hfma2(w0[r][3], x3, d);
                d = __hfma2(w1[r][0], x4, d);
                d = __hfma2(w1[r][1], x5, d);
                d = __hfma2(w1[r][2], x6, d);
                d = __hfma2(w1[r][3], x7, d);
                acc[r][m] = __hfma2(d, sh[r], acc[r][m]);
            }
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            q_cur[r] = q_nxt[r];
            s_cur[r] = s_nxt[r];
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!rok[r]) continue;
        float* yb = y_base[r];
        const int ys = y_stride[r], yc = y_col[r];
        const float ws = y_sc[r];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float2 f2 = __half22float2(acc[r][m]);
            float v = f2.x + f2.y;
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (t == 0 && m < M) yb[(size_t) m * ys + yc] = v * ws * x_scale[m];
        }
    }
}

// ---------------------------------------------------------------- Multi-Token Coalesced L1-Cached HFMA2 GEMV (non-NV4R fallback)
template <int FMT, int MM, int RW>
__global__ void __launch_bounds__(256) k_gl_gvm(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ x_scale,
        float* __restrict__ Y, int M) {
    constexpr int NW = 8;
    __shared__ __half2 s_e2m1[256];
    __shared__ float s_acc[NW][RW][MM];
    const int t = threadIdx.x;
    const int w = t >> 5, lane = t & 31;
    if constexpr (FMT == GL_NV4R) {
        s_e2m1[t] = c_e2m1_h2[t];
        __syncthreads();
    }
    const bool need_mid_flush = (K > 16384);
    if (need_mid_flush && lane == 0) {
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int m = 0; m < MM; ++m) s_acc[w][r][m] = 0.f;
    }

    const int n0 = blockIdx.x * (NW * RW) + w * RW;
    const int kh = K >> 1;

    __half2 hacc[RW][MM];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int m = 0; m < MM; ++m) hacc[r][m] = __float2half2_rn(0.f);

    const uint8_t* rows[RW];
    bool rok[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        rok[r] = (n0 + r) < N;
        rows[r] = rok[r] ? (W + (size_t) (n0 + r) * rb) : W;
    }

    int slab = 0;
    for (int k0 = 0; k0 < K; k0 += 512) {
        const int k = k0 + lane * 16;
        if (k < K) {
            const int sb16 = k >> 4;
            const int gk = k >> 1;
            __half2 w8[RW][8];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (rok[r]) deq16_h2<FMT>(rows[r], K, sb16, s_e2m1, w8[r]);
            }
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                if (m < M) {
                    const uint4 x0 = __ldg((const uint4*) (Xh2 + (size_t) m * kh + gk));
                    const uint4 x1 = __ldg((const uint4*) (Xh2 + (size_t) m * kh + gk + 4));
                    const __half2* a0 = (const __half2*) &x0;
                    const __half2* a1 = (const __half2*) &x1;
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        __half2 p = hacc[r][m];
                        p = __hfma2(w8[r][0], a0[0], p);
                        p = __hfma2(w8[r][1], a0[1], p);
                        p = __hfma2(w8[r][2], a0[2], p);
                        p = __hfma2(w8[r][3], a0[3], p);
                        p = __hfma2(w8[r][4], a1[0], p);
                        p = __hfma2(w8[r][5], a1[1], p);
                        p = __hfma2(w8[r][6], a1[2], p);
                        p = __hfma2(w8[r][7], a1[3], p);
                        hacc[r][m] = p;
                    }
                }
            }
        }
        ++slab;
        if (need_mid_flush && slab == 16) {
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int m = 0; m < MM; ++m) {
                    const float2 f2 = __half22float2(hacc[r][m]);
                    const float v = warp_sum(f2.x + f2.y);
                    if (lane == 0) s_acc[w][r][m] += v;
                    hacc[r][m] = __float2half2_rn(0.f);
                }
            slab = 0;
        }
    }

    const float ws = (FMT == GL_NV4R) ? (32.f * w_scale) : w_scale;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (!rok[r]) continue;
        const int gn = n0 + r;
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float2 f2 = __half22float2(hacc[r][m]);
            const float v = warp_sum(f2.x + f2.y);
            if (lane == 0 && m < M) {
                const float tot = need_mid_flush ? (s_acc[w][r][m] + v) : v;
                Y[(size_t) m * N + gn] = tot * ws * x_scale[m];
            }
        }
    }
}

// Fused FFN gate + up + SiLU Shared-X PRMT NVFP4 kernel for M = 2..16!
// 16 half-warps/block, each half-warp computes 1 output channel (r=0: gate, r=1: up -> 16 channels/block).
template <int MM>
__global__ void __launch_bounds__(256) k_gl_gvm_gu_nv4(
        const uint8_t* __restrict__ Wg, float sg, const uint8_t* __restrict__ Wu, float su,
        size_t rb, int N, int K, const __half2* __restrict__ Xh2, const float* __restrict__ x_scale,
        float* __restrict__ Y, int M) {
    __shared__ uint4 sX[MM][2][16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int t = lane & 15;
    const int ch = blockIdx.x * 16 + warp * 2 + hw;
    const bool ok = ch < N;
    const int n_sb = K >> 4;
    const int kh = K >> 1;
    const int K8 = K >> 3;

    __half2 acc[2][MM];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[r][m] = __float2half2_rn(0.f);

    const uint8_t* q_row[2] = { ok ? (Wg + (size_t) ch * rb) : Wg, ok ? (Wu + (size_t) ch * rb) : Wu };
    const uint8_t* s_row[2] = { q_row[0] + kh, q_row[1] + kh };

    const int n_tiles = (K + 255) >> 8;
    const uint4* X4 = (const uint4*) Xh2;

    uint2 q_cur[2];
    uint8_t s_cur[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (ok && t < n_sb) {
            q_cur[r] = __ldg((const uint2*) (q_row[r] + (size_t) t * 8));
            s_cur[r] = __ldg(s_row[r] + t);
        } else {
            q_cur[r] = make_uint2(0, 0);
            s_cur[r] = 0;
        }
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int x4_base = tile << 5;
        constexpr int total_u4 = MM * 32;
#pragma unroll
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int m = idx >> 5;
            const int off = idx & 31;
            const int k8 = x4_base + off;
            sX[m][off & 1][off >> 1] = (m < M && k8 < K8) ? __ldg(X4 + (size_t) m * K8 + k8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        uint2 q_nxt[2];
        uint8_t s_nxt[2];
        if (tile + 1 < n_tiles) {
            const int sb_nxt = ((tile + 1) << 4) + t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (ok && sb_nxt < n_sb) {
                    q_nxt[r] = __ldg((const uint2*) (q_row[r] + (size_t) sb_nxt * 8));
                    s_nxt[r] = __ldg(s_row[r] + sb_nxt);
                } else {
                    q_nxt[r] = make_uint2(0, 0);
                    s_nxt[r] = 0;
                }
            }
        }

        __half2 sh[2];
        __half2 w0[2][4], w1[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sh[r] = ue4m3_to_h2_32(s_cur[r]);
            const uint32_t qx = q_cur[r].x, qy = q_cur[r].y;
            w0[r][0] = nv4p_h0(qx); w0[r][1] = nv4p_h1(qx);
            w0[r][2] = nv4p_h2(qx); w0[r][3] = nv4p_h3(qx);
            w1[r][0] = nv4p_h0(qy); w1[r][1] = nv4p_h1(qy);
            w1[r][2] = nv4p_h2(qy); w1[r][3] = nv4p_h3(qy);
        }

#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const uint4 u0 = sX[m][0][t];
            const uint4 u1 = sX[m][1][t];
            const __half2 x0 = gl_h2_from_u32(u0.x), x1 = gl_h2_from_u32(u0.y);
            const __half2 x2 = gl_h2_from_u32(u0.z), x3 = gl_h2_from_u32(u0.w);
            const __half2 x4 = gl_h2_from_u32(u1.x), x5 = gl_h2_from_u32(u1.y);
            const __half2 x6 = gl_h2_from_u32(u1.z), x7 = gl_h2_from_u32(u1.w);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                __half2 d = __hmul2(w0[r][0], x0);
                d = __hfma2(w0[r][1], x1, d);
                d = __hfma2(w0[r][2], x2, d);
                d = __hfma2(w0[r][3], x3, d);
                d = __hfma2(w1[r][0], x4, d);
                d = __hfma2(w1[r][1], x5, d);
                d = __hfma2(w1[r][2], x6, d);
                d = __hfma2(w1[r][3], x7, d);
                acc[r][m] = __hfma2(d, sh[r], acc[r][m]);
            }
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            q_cur[r] = q_nxt[r];
            s_cur[r] = s_nxt[r];
        }
        __syncthreads();
    }

    if (!ok) return;
    const float wsg = 64.f * sg, wsu = 64.f * su;
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const float2 fg = __half22float2(acc[0][m]);
        const float2 fu = __half22float2(acc[1][m]);
        float vg = fg.x + fg.y;
        float vu = fu.x + fu.y;
        vg += __shfl_xor_sync(0xffffffffu, vg, 8);
        vg += __shfl_xor_sync(0xffffffffu, vg, 4);
        vg += __shfl_xor_sync(0xffffffffu, vg, 2);
        vg += __shfl_xor_sync(0xffffffffu, vg, 1);
        vu += __shfl_xor_sync(0xffffffffu, vu, 8);
        vu += __shfl_xor_sync(0xffffffffu, vu, 4);
        vu += __shfl_xor_sync(0xffffffffu, vu, 2);
        vu += __shfl_xor_sync(0xffffffffu, vu, 1);
        if (t == 0 && m < M) {
            const float xs = x_scale[m];
            const float g = vg * wsg * xs;
            const float u = vu * wsu * xs;
            Y[(size_t) m * N + ch] = (g / (1.f + expf(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------- Tiled Software-Pipelined HFMA2 GEMM (Double-Buffered)
// Tile BM x 128, BK = 32 (16 half2 k-pairs).
//   BM = 64: 256 threads (8 warps), warp wy owns 8 rows, lane lx owns 4 cols -> 8x4 = 32 HFMA2 per 3 LDS.128! (Prefill M > 16)
//   BM = 16: 128 threads (4 warps), warp wy owns 4 rows, lane lx owns 4 cols -> 4x4 = 16 HFMA2 per 2 LDS.128! (Verify/DFlash M = 9..16)
//   BM =  8: 128 threads (4 warps), warp wy owns 2 rows, lane lx owns 4 cols -> 2x4 =  8 HFMA2 per 2 LDS!     (Verify M = 2..8)
// Software-pipelined: next tile's X (uint4) and NVFP4 raw W (uint4/uint2 + scales) are prefetched into registers BEFORE the
// HFMA2 loop, hiding HBM2 latency behind compute! Flushes FP16 accumulators to FP32 every 256 K-elements.
template <int FMT, int BM>
__global__ void __launch_bounds__(BM == 64 ? 256 : 128) k_gl_hgemm(
        const uint8_t* __restrict__ W, size_t rb, int N, int K, float w_scale,
        const __half2* __restrict__ Xh2, const float* __restrict__ x_scale,
        float* __restrict__ Y, int M) {
    constexpr int NT = (BM == 64) ? 256 : 128;
    constexpr int BN = 128, BK = 32, BKH = 16;
    constexpr int TM = (BM == 64) ? 8 : (BM == 16 ? 4 : 2);
    constexpr int PA = BM + 4, PB = BN + 4;
    __shared__ __align__(16) __half2 As[2][BKH][PA];
    __shared__ __align__(16) __half2 Bs[2][BKH][PB];

    const int t = threadIdx.x;
    const int lx = t & 31, wy = t >> 5;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int kh = K >> 1;

    float acc[TM][4];
    __half2 p[TM][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.f; p[i][j] = __float2half2_rn(0.f); }

    // Weight row assignment: NT == 256 -> 1 sub-block/thread (nr=t>>1, sub=t&1); NT == 128 -> 1 full row (2 sub-blocks)/thread (nr=t)
    const int nr = (NT == 256) ? (t >> 1) : t;
    const int sub0 = (NT == 256) ? (t & 1) : 0;
    const int gn = n0 + nr;
    const bool wok = gn < N;
    const uint8_t* wrow = wok ? (W + (size_t) gn * rb) : W;
    const uint8_t* wsc = wrow + (K >> 1);

    // X load assignment: BM * 4 uint4s total (<= NT)
    const bool x_active = t < BM * 4;
    const int mr = t >> 2, qk = (t & 3) * 4;
    const int gm_ld = m0 + mr;
    const bool xok = x_active && (gm_ld < M);

    uint4 xv_reg = make_uint4(0, 0, 0, 0);
    uint4 wq4_reg = make_uint4(0, 0, 0, 0);
    uint2 wq2_reg = make_uint2(0, 0);
    uint16_t wsc2_reg = 0;
    uint8_t wsc1_reg = 0;

    auto prefetch_raw = [&](int k0) {
        if (xok) xv_reg = __ldg((const uint4*) (Xh2 + (size_t) gm_ld * kh + (k0 >> 1) + qk));
        else if (x_active) xv_reg = make_uint4(0, 0, 0, 0);
        if constexpr (FMT == GL_NV4R) {
            if (wok) {
                if constexpr (NT == 256) {
                    const int sb16 = (k0 >> 4) + sub0;
                    wq2_reg = __ldg((const uint2*) (wrow + (size_t) sb16 * 8));
                    wsc1_reg = __ldg(wsc + sb16);
                } else {
                    const int sb16 = k0 >> 4;
                    wq4_reg = __ldg((const uint4*) (wrow + (size_t) sb16 * 8));
                    wsc2_reg = __ldg((const uint16_t*) (wsc + sb16));
                }
            }
        }
    };

    auto decode_and_store = [&](int buf, int k0) {
        if (x_active) {
            const __half2* xh = (const __half2*) &xv_reg;
            As[buf][qk + 0][mr] = xh[0];
            As[buf][qk + 1][mr] = xh[1];
            As[buf][qk + 2][mr] = xh[2];
            As[buf][qk + 3][mr] = xh[3];
        }
        if constexpr (FMT == GL_NV4R) {
            const __half2 c16k = __float2half2_rn(16384.f);
            if constexpr (NT == 256) {
                if (wok) {
                    const __half2 sc2 = ue4m3_to_h2_32(wsc1_reg);
                    const uint32_t w0 = wq2_reg.x, w1 = wq2_reg.y;
                    const int base_k = sub0 * 8;
                    Bs[buf][base_k + 0][nr] = __hmul2(__hmul2(nv4p_h0(w0), c16k), sc2);
                    Bs[buf][base_k + 1][nr] = __hmul2(__hmul2(nv4p_h1(w0), c16k), sc2);
                    Bs[buf][base_k + 2][nr] = __hmul2(__hmul2(nv4p_h2(w0), c16k), sc2);
                    Bs[buf][base_k + 3][nr] = __hmul2(__hmul2(nv4p_h3(w0), c16k), sc2);
                    Bs[buf][base_k + 4][nr] = __hmul2(__hmul2(nv4p_h0(w1), c16k), sc2);
                    Bs[buf][base_k + 5][nr] = __hmul2(__hmul2(nv4p_h1(w1), c16k), sc2);
                    Bs[buf][base_k + 6][nr] = __hmul2(__hmul2(nv4p_h2(w1), c16k), sc2);
                    Bs[buf][base_k + 7][nr] = __hmul2(__hmul2(nv4p_h3(w1), c16k), sc2);
                } else {
                    const int base_k = sub0 * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Bs[buf][base_k + i][nr] = __float2half2_rn(0.f);
                }
            } else {
                if (wok) {
                    const __half2 sc0 = ue4m3_to_h2_32(wsc2_reg & 0xFFu);
                    const __half2 sc1 = ue4m3_to_h2_32(wsc2_reg >> 8);
                    const uint32_t w0 = wq4_reg.x, w1 = wq4_reg.y, w2 = wq4_reg.z, w3 = wq4_reg.w;
                    Bs[buf][ 0][nr] = __hmul2(__hmul2(nv4p_h0(w0), c16k), sc0);
                    Bs[buf][ 1][nr] = __hmul2(__hmul2(nv4p_h1(w0), c16k), sc0);
                    Bs[buf][ 2][nr] = __hmul2(__hmul2(nv4p_h2(w0), c16k), sc0);
                    Bs[buf][ 3][nr] = __hmul2(__hmul2(nv4p_h3(w0), c16k), sc0);
                    Bs[buf][ 4][nr] = __hmul2(__hmul2(nv4p_h0(w1), c16k), sc0);
                    Bs[buf][ 5][nr] = __hmul2(__hmul2(nv4p_h1(w1), c16k), sc0);
                    Bs[buf][ 6][nr] = __hmul2(__hmul2(nv4p_h2(w1), c16k), sc0);
                    Bs[buf][ 7][nr] = __hmul2(__hmul2(nv4p_h3(w1), c16k), sc0);
                    Bs[buf][ 8][nr] = __hmul2(__hmul2(nv4p_h0(w2), c16k), sc1);
                    Bs[buf][ 9][nr] = __hmul2(__hmul2(nv4p_h1(w2), c16k), sc1);
                    Bs[buf][10][nr] = __hmul2(__hmul2(nv4p_h2(w2), c16k), sc1);
                    Bs[buf][11][nr] = __hmul2(__hmul2(nv4p_h3(w2), c16k), sc1);
                    Bs[buf][12][nr] = __hmul2(__hmul2(nv4p_h0(w3), c16k), sc1);
                    Bs[buf][13][nr] = __hmul2(__hmul2(nv4p_h1(w3), c16k), sc1);
                    Bs[buf][14][nr] = __hmul2(__hmul2(nv4p_h2(w3), c16k), sc1);
                    Bs[buf][15][nr] = __hmul2(__hmul2(nv4p_h3(w3), c16k), sc1);
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) Bs[buf][i][nr] = __float2half2_rn(0.f);
                }
            }
        } else {
            if constexpr (NT == 256) {
                __half2 w8[8];
                if (wok) deq16_h2<FMT>(wrow, K, (k0 >> 4) + sub0, nullptr, w8);
                else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) w8[i] = __float2half2_rn(0.f);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) Bs[buf][sub0 * 8 + i][nr] = w8[i];
            } else {
                __half2 w8[8];
                for (int s = 0; s < 2; ++s) {
                    if (wok) deq16_h2<FMT>(wrow, K, (k0 >> 4) + s, nullptr, w8);
                    else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) w8[i] = __float2half2_rn(0.f);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) Bs[buf][s * 8 + i][nr] = w8[i];
                }
            }
        }
    };

    prefetch_raw(0);
    decode_and_store(0, 0);
    __syncthreads();

    int buf = 0, since = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) prefetch_raw(k0 + BK);

#pragma unroll
        for (int kk = 0; kk < BKH; ++kk) {
            __half2 av[TM];
            if constexpr (TM == 8) {
                const uint4 a0 = *(const uint4*) &As[buf][kk][wy * 8];
                const uint4 a1 = *(const uint4*) &As[buf][kk][wy * 8 + 4];
                av[0] = *(const __half2*) &a0.x; av[1] = *(const __half2*) &a0.y;
                av[2] = *(const __half2*) &a0.z; av[3] = *(const __half2*) &a0.w;
                av[4] = *(const __half2*) &a1.x; av[5] = *(const __half2*) &a1.y;
                av[6] = *(const __half2*) &a1.z; av[7] = *(const __half2*) &a1.w;
            } else if constexpr (TM == 4) {
                const uint4 a0 = *(const uint4*) &As[buf][kk][wy * 4];
                av[0] = *(const __half2*) &a0.x; av[1] = *(const __half2*) &a0.y;
                av[2] = *(const __half2*) &a0.z; av[3] = *(const __half2*) &a0.w;
            } else {
                const uint2 a0 = *(const uint2*) &As[buf][kk][wy * 2];
                av[0] = *(const __half2*) &a0.x; av[1] = *(const __half2*) &a0.y;
            }
            const uint4 b4 = *(const uint4*) &Bs[buf][kk][lx * 4];
            const __half2 bv[4] = {
                *(const __half2*) &b4.x, *(const __half2*) &b4.y, *(const __half2*) &b4.z, *(const __half2*) &b4.w
            };
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }

        since += BK;
        if (since >= 256 || !more) {
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(p[i][j]);
                    acc[i][j] += f2.x + f2.y;
                    p[i][j] = __float2half2_rn(0.f);
                }
            since = 0;
        }
        if (more) {
            decode_and_store(buf ^ 1, k0 + BK);
            __syncthreads();
            buf ^= 1;
        }
    }

    const float ws = (FMT == GL_NV4R) ? (32.f * w_scale) : w_scale;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int gm = m0 + wy * TM + i;
        if (gm >= M) continue;
        const float sc = ws * x_scale[gm];
        float* yr = Y + (size_t) gm * N;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cn = n0 + lx * 4 + j;
            if (cn < N) yr[cn] = acc[i][j] * sc;
        }
    }
}

// ---------------------------------------------------------------- Prefill Shared-KV FlashAttention (SWA FP16 & Global Q8)
// 1 block handles BQ = 2 query tokens x ALL 16 local query heads (32 query vectors).
// 256 threads = 8 warps. Each warp handles 4 query vectors: (q0, h0), (q0, h1), (q1, h0), (q1, h1)
// where h0 = 2*w, h1 = 2*w + 1, lane l owns 4 dims (4*l .. 4*l+3) of hd = 128!
// BK = 32 keys staged in half2 shared memory (sQ[2][16][64] + sk[64][33] + sv[32][64] = 24.8 KB -> 2 blocks/SM, 0 spills!):
// PRMT zero-I2F int8->half2 unpack, transposed sk for zero-shuffle HFMA2 Q@K^T (LDS.128 on sQ),
// tile-level 1-instruction ex2.approx.ftz.f32 softmax (32x fewer rescales & exp calls!), and HFMA2 P@V!
// Also fuses sigmoid(gate) right into the output!
template <bool IS_SWA>
__global__ void __launch_bounds__(256) k_gl_fa_prefill(
        const float* __restrict__ Q, const float* __restrict__ gate, float* __restrict__ out,
        const __half* __restrict__ swa_k, const __half* __restrict__ swa_v, int swa_win, int swa_cap,
        const int8_t* __restrict__ glob_kq, const __half* __restrict__ glob_ks,
        const int8_t* __restrict__ glob_vq, const __half* __restrict__ glob_vs,
        int M, int pos0, float kq_scale) {
    constexpr int BK = 32;
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ __align__(16) __half2 sQ[2][16][64];  // 8.19 KB
    __shared__ __align__(16) __half2 sk[64][33];     // 8.45 KB (transposed: 0 bank conflicts)
    __shared__ __align__(16) __half2 sv[BK][64];     // 8.19 KB (total 24.83 KB -> 2 blocks/SM)

    const int m0 = blockIdx.x * 2;
    const int nm = min(2, M - m0);
    if (nm <= 0) return;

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

    float4 o0[2], o1[2];
    float mx0[2], l0[2], mx1[2], l1[2];
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        o0[qi] = o1[qi] = make_float4(0.f, 0.f, 0.f, 0.f);
        mx0[qi] = mx1[qi] = -1e30f;
        l0[qi] = l1[qi] = 0.f;
    }

    const int qpos0 = pos0 + m0;
    const int qpos_max = pos0 + m0 + nm - 1;
    const int k_beg = IS_SWA ? max(0, qpos0 - swa_win + 1) : 0;
    const int k_end = qpos_max + 1;
    const __half2 c1152 = __float2half2_rn(1152.f);

    for (int kp0 = k_beg; kp0 < k_end; kp0 += BK) {
        const int nk = min(BK, k_end - kp0);
        if constexpr (IS_SWA) {
            for (int idx = tid; idx < 512; idx += 256) {
                const int j = idx >> 4, u = idx & 15;
                if (j < nk) {
                    const int slot = (kp0 + j) & (swa_cap - 1);
                    const uint4 kv = __ldg((const uint4*) (swa_k + (size_t) slot * 128) + u);
                    const uint4 vv = __ldg((const uint4*) (swa_v + (size_t) slot * 128) + u);
                    sk[u * 4 + 0][j] = gl_h2_u32(kv.x); sk[u * 4 + 1][j] = gl_h2_u32(kv.y);
                    sk[u * 4 + 2][j] = gl_h2_u32(kv.z); sk[u * 4 + 3][j] = gl_h2_u32(kv.w);
                    ((uint4*) sv[j])[u] = vv;
                }
            }
        } else {
            const int j = tid >> 3, u = tid & 7;
            if (j < nk) {
                const int kp = kp0 + j;
                const uint4 kq = __ldg((const uint4*) (glob_kq + (size_t) kp * 128) + u);
                const uint4 vq = __ldg((const uint4*) (glob_vq + (size_t) kp * 128) + u);
                const __half2 ksc2 = __half2half2(__ldg(glob_ks + (size_t) kp * 4 + (u >> 1)));
                const __half2 vsc2 = __half2half2(__ldg(glob_vs + (size_t) kp * 4 + (u >> 1)));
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
        for (int qi = 0; qi < 2; ++qi) {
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
            const int kp = kp0 + lane, qp = qpos0 + qi;
            bool valid = (lane < nk) && (kp <= qp);
            if constexpr (IS_SWA) { if (qp - kp >= swa_win) valid = false; }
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
    for (int qi = 0; qi < 2; ++qi) {
        if (qi >= nm) continue;
        const int gm = m0 + qi;
        const float inv0 = l0[qi] > 0.f ? (1.f / l0[qi]) : 0.f;
        const float inv1 = l1[qi] > 0.f ? (1.f / l1[qi]) : 0.f;
        const size_t off0 = (size_t) gm * 2048 + h0 * 128 + lane * 4;
        const size_t off1 = (size_t) gm * 2048 + h1 * 128 + lane * 4;
        float4 ov0 = make_float4(o0[qi].x * inv0, o0[qi].y * inv0, o0[qi].z * inv0, o0[qi].w * inv0);
        float4 ov1 = make_float4(o1[qi].x * inv1, o1[qi].y * inv1, o1[qi].z * inv1, o1[qi].w * inv1);
        if (gate) {
            const float4 g0 = *(const float4*) (gate + off0);
            const float4 g1 = *(const float4*) (gate + off1);
            ov0.x /= (1.f + expf(-g0.x)); ov0.y /= (1.f + expf(-g0.y));
            ov0.z /= (1.f + expf(-g0.z)); ov0.w /= (1.f + expf(-g0.w));
            ov1.x /= (1.f + expf(-g1.x)); ov1.y /= (1.f + expf(-g1.y));
            ov1.z /= (1.f + expf(-g1.z)); ov1.w /= (1.f + expf(-g1.w));
        }
        *(float4*) (out + off0) = ov0;
        *(float4*) (out + off1) = ov1;
    }
}

}  // namespace glk
}  // namespace duet
