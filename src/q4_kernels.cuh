// q4_kernels.cuh - Qwen4 MoE (GGUF arch "qwen4exp") kernels for sm_60: GEMV over raw ggml blocks (Q4_K, Q5_K, Q6_K,
// Q8_0, BF16, F32) with an expert indirection, the MoE router, hyper-connection mixers, and the n-gram (PLE) block.
// fp32 math throughout. The Gated DeltaNet and attention kernels are shared with the Qwen3.5 engine (qw_kernels.cuh).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

#include "qw_kernels.cuh"

namespace duet {
namespace q4k {

using qk::warp_sum;
using qk::block_sum;

// WF_Q8R: Q8_0 rearranged per row as [K int8][K / 32 fp16 scales] (same bytes; the values 16-byte aligned for wide loads)
enum WFmt : int { WF_Q4K = 0, WF_Q6K = 1, WF_Q8_0 = 2, WF_BF16 = 3, WF_F32 = 4, WF_Q5K = 5, WF_Q4R = 6, WF_P3 = 7, WF_Q8R = 8 };
// Repacked at load (within each row, so row pointers, expert strides and row views work unchanged):
//   WF_Q4R: a Q4_K row as [qs of every 256-block (128 B each)][the blocks' headers d, dmin, scales (16 B each)]
//   WF_P3:  a Q6_K row in the Qwen3.8 engine's p3 layout (qw_kernels.cuh): [A uint4 x nch][B uint2 x nch][S uint16 x nch]
//           [D float x nb], padded to 16 bytes (nch = K / 32 chunks, nb = K / 256)
__host__ __device__ inline size_t p3_row_bytes(int K) { const size_t b = (size_t) K / 32 * 26 + (size_t) K / 256 * 4; return (b + 15) & ~(size_t) 15; }

__device__ __forceinline__ float bf(uint32_t w16) { return __uint_as_float(w16 << 16); }

// ---------------------------------------------------------------- per-format row . x (one warp, x in shared memory)
// Q4_K block (144 B): d, dmin (fp16), scales[12] (6-bit scale / min of 8 sub-blocks of 32), qs[128] (sub-block pairs:
// 32 bytes, low nibbles = sub-block 2p, high nibbles = 2p + 1). A half-warp covers one block: lane i (0..15) reads 8
// bytes at pair p = i / 4, offset (i % 4) * 8 -> 8 weights of sub-block 2p and 8 of 2p + 1.
__device__ __forceinline__ void q4k_scale_min(const uint8_t* sc, int j, float& s, float& m) {
    if (j < 4) { s = (float) (sc[j] & 63); m = (float) (sc[j + 4] & 63); }
    else { s = (float) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (float) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
}
__device__ __forceinline__ float dot8(const float* x, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    const float4 x0 = *(const float4*) x, x1 = *(const float4*) (x + 4);
    float s = a0 * x0.x;
    s = fmaf(a1, x0.y, s); s = fmaf(a2, x0.z, s); s = fmaf(a3, x0.w, s);
    s = fmaf(a4, x1.x, s); s = fmaf(a5, x1.y, s); s = fmaf(a6, x1.z, s); s = fmaf(a7, x1.w, s);
    return s;
}
__device__ __forceinline__ float sum8(const float* x) {
    const float4 x0 = *(const float4*) x, x1 = *(const float4*) (x + 4);
    return ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
}
__device__ __forceinline__ float row_q4k(const uint8_t* __restrict__ row, int nb, const float* __restrict__ xs, int lane) {
    const int hw = lane >> 4, i = lane & 15, p = i >> 2, o = (i & 3) * 8;
    float acc = 0.f;
    for (int b = hw; b < nb; b += 2) {
        const uint8_t* B = row + (size_t) b * 144;
        const float d = __half2float(*(const __half*) B), dmin = __half2float(*(const __half*) (B + 2));
        float s0, m0, s1, m1;
        q4k_scale_min(B + 4, 2 * p, s0, m0);
        q4k_scale_min(B + 4, 2 * p + 1, s1, m1);
        const uint2 q = *(const uint2*) (B + 16 + 32 * p + o);
        const float* x0 = xs + b * 256 + 64 * p + o;
        const float* x1 = x0 + 32;
        const uint32_t w0 = q.x, w1 = q.y;
        const float lo = dot8(x0, (float) (w0 & 15), (float) ((w0 >> 8) & 15), (float) ((w0 >> 16) & 15), (float) ((w0 >> 24) & 15),
                              (float) (w1 & 15), (float) ((w1 >> 8) & 15), (float) ((w1 >> 16) & 15), (float) ((w1 >> 24) & 15));
        const float hi = dot8(x1, (float) ((w0 >> 4) & 15), (float) ((w0 >> 12) & 15), (float) ((w0 >> 20) & 15), (float) (w0 >> 28),
                              (float) ((w1 >> 4) & 15), (float) ((w1 >> 12) & 15), (float) ((w1 >> 20) & 15), (float) (w1 >> 28));
        acc += d * (s0 * lo + s1 * hi) - dmin * (m0 * sum8(x0) + m1 * sum8(x1));
    }
    return acc;
}
// Q5_K block (176 B): d, dmin, scales[12] (as Q4_K), qh[32] (bit j of byte l: 5th bit of weight l of sub-block j), qs[128]
__device__ __forceinline__ float row_q5k(const uint8_t* __restrict__ row, int nb, const float* __restrict__ xs, int lane) {
    const int hw = lane >> 4, i = lane & 15, p = i >> 2, o = (i & 3) * 8;
    float acc = 0.f;
    for (int b = hw; b < nb; b += 2) {
        const uint8_t* B = row + (size_t) b * 176;
        const float d = __half2float(*(const __half*) B), dmin = __half2float(*(const __half*) (B + 2));
        float s0, m0, s1, m1;
        q4k_scale_min(B + 4, 2 * p, s0, m0);
        q4k_scale_min(B + 4, 2 * p + 1, s1, m1);
        // qh / qs bytes o .. o + 7 as one 8-byte load each (8-byte aligned: 176-byte blocks, o a multiple of 8)
        const uint2 hv = *(const uint2*) (B + 16 + o), qv = *(const uint2*) (B + 48 + 32 * p + o);
        float lo[8], hi[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t h = ((k < 4 ? hv.x : hv.y) >> (8 * (k & 3))) & 0xFF, q = ((k < 4 ? qv.x : qv.y) >> (8 * (k & 3))) & 0xFF;
            lo[k] = (float) ((q & 15) | (((h >> (2 * p)) & 1) << 4));
            hi[k] = (float) ((q >> 4) | (((h >> (2 * p + 1)) & 1) << 4));
        }
        const float* x0 = xs + b * 256 + 64 * p + o;
        const float* x1 = x0 + 32;
        const float a = dot8(x0, lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]);
        const float c = dot8(x1, hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]);
        acc += d * (s0 * a + s1 * c) - dmin * (m0 * sum8(x0) + m1 * sum8(x1));
    }
    return acc;
}
// Q6_K block (210 B): ql[128], qh[64], scales[16] (int8), d. Half n (0, 1) of 128 weights: ql[64n + l] low / high nibble
// -> weights l / l + 64, ql[64n + 32 + l] -> l + 32 / l + 96, qh[32n + l] bit pairs 0, 2, 4, 6 -> l, l + 32, l + 64,
// l + 96 (l < 32); scale of weight 128n + 32 quad + l: scales[8n + l / 16 + 2 quad]. Lane i (0..15): n = i / 8,
// l = (i % 8) * 4 .. + 3, all four quads.
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    const uint16_t* h = (const uint16_t*) p;
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}
__device__ __forceinline__ float row_q6k(const uint8_t* __restrict__ row, int nb, const float* __restrict__ xs, int lane) {
    const int hw = lane >> 4, i = lane & 15, n = i >> 3, l0 = (i & 7) * 4;
    float acc = 0.f;
    for (int b = hw; b < nb; b += 2) {
        const uint8_t* B = row + (size_t) b * 210;
        const float d = __half2float(*(const __half*) (B + 208));
        // 210-byte blocks are only 2-byte aligned: read 16-bit halves
        const uint32_t qa = ld32u(B + 64 * n + l0), qb = ld32u(B + 64 * n + 32 + l0);
        const uint32_t qh = ld32u(B + 128 + 32 * n + l0);
        const int8_t* sc = (const int8_t*) (B + 192) + 8 * n + l0 / 16;
        const float* xb = xs + b * 256 + 128 * n + l0;
        float s = 0.f;
#pragma unroll
        for (int quad = 0; quad < 4; ++quad) {
            const uint32_t src = quad & 1 ? qb : qa;
            const int sh = quad < 2 ? 0 : 4;
            const float4 xv = *(const float4*) (xb + 32 * quad);
            float t = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = (int) (((src >> (8 * k + sh)) & 15) | (((qh >> (8 * k + 2 * quad)) & 3) << 4)) - 32;
                t = fmaf((float) q, k == 0 ? xv.x : k == 1 ? xv.y : k == 2 ? xv.z : xv.w, t);
            }
            s = fmaf((float) sc[2 * quad], t, s);
        }
        acc = fmaf(d, s, acc);
    }
    return acc;
}
// Q8_0 block (34 B): d, 32 int8. Lane: block b = lane / 4 (+8k), 8 weights at (lane % 4) * 8
__device__ __forceinline__ float row_q80(const uint8_t* __restrict__ row, int nblk, const float* __restrict__ xs, int lane) {
    const int o = (lane & 3) * 8;
    float acc = 0.f;
    for (int b = lane >> 2; b < nblk; b += 8) {
        const uint8_t* B = row + (size_t) b * 34;
        const float d = __half2float(*(const __half*) B);
        const int8_t* q = (const int8_t*) (B + 2 + o);
        float qf[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) qf[k] = (float) q[k];
        acc = fmaf(d, dot8(xs + b * 32 + o, qf[0], qf[1], qf[2], qf[3], qf[4], qf[5], qf[6], qf[7]), acc);
    }
    return acc;
}
// WF_Q8R: a lane takes 16 values (one 16-byte load) and their block's scale per 512-value stride
__device__ __forceinline__ float q8r_dot16(const uint4 w, const float* __restrict__ x) {
    const int8_t* q = (const int8_t*) &w;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const float4 xv = *(const float4*) (x + i);
        s = fmaf((float) q[i], xv.x, s); s = fmaf((float) q[i + 1], xv.y, s); s = fmaf((float) q[i + 2], xv.z, s); s = fmaf((float) q[i + 3], xv.w, s);
    }
    return s;
}
__device__ __forceinline__ float row_q8r(const uint8_t* __restrict__ row, int K, const float* __restrict__ xs, int lane) {
    const __half* sc = (const __half*) (row + K);
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) acc = fmaf(__half2float(sc[k >> 5]), q8r_dot16(__ldg((const uint4*) (row + k)), xs + k), acc);
    return acc;
}
__device__ __forceinline__ float row_bf16(const uint8_t* __restrict__ row, int K, const float* __restrict__ xs, int lane) {
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 w = *(const uint4*) (row + (size_t) k * 2);
        acc += dot8(xs + k, bf(w.x & 0xFFFF), bf(w.x >> 16), bf(w.y & 0xFFFF), bf(w.y >> 16), bf(w.z & 0xFFFF), bf(w.z >> 16),
                    bf(w.w & 0xFFFF), bf(w.w >> 16));
    }
    return acc;
}
__device__ __forceinline__ float row_f32(const uint8_t* __restrict__ row, int K, const float* __restrict__ xs, int lane) {
    const float* r = (const float*) row;
    float acc = 0.f;
    for (int k = lane * 4; k < K; k += 128) {
        const float4 w = *(const float4*) (r + k), x = *(const float4*) (xs + k);
        acc = fmaf(w.x, x.x, acc); acc = fmaf(w.y, x.y, acc); acc = fmaf(w.z, x.z, acc); acc = fmaf(w.w, x.w, acc);
    }
    return acc;
}
template <int FMT>
__device__ __forceinline__ float row_dot(const uint8_t* row, int K, const float* xs, int lane) {
    if (FMT == WF_Q4K) return row_q4k(row, K / 256, xs, lane);
    if (FMT == WF_Q5K) return row_q5k(row, K / 256, xs, lane);
    if (FMT == WF_Q6K) return row_q6k(row, K / 256, xs, lane);
    if (FMT == WF_Q8_0) return row_q80(row, K / 32, xs, lane);
    if (FMT == WF_Q8R) return row_q8r(row, K, xs, lane);
    if (FMT == WF_BF16) return row_bf16(row, K, xs, lane);
    return row_f32(row, K, xs, lane);
}
__host__ __device__ inline size_t wf_row_bytes(int fmt, int K) {
    switch (fmt) {
        case WF_Q4K: return (size_t) K / 256 * 144;
        case WF_Q5K: return (size_t) K / 256 * 176;
        case WF_Q6K: return (size_t) K / 256 * 210;
        case WF_Q4R: return (size_t) K / 256 * 144;
        case WF_P3: return p3_row_bytes(K);
        case WF_Q8_0: case WF_Q8R: return (size_t) K / 32 * 34;
        case WF_BF16: return (size_t) K * 2;
        default: return (size_t) K * 4;
    }
}

// ---------------------------------------------------------------- GEMV with slots
// y[m][slot][r] = W_slot[r] . x[m][slot] for M token rows (M <= 8, weights read once for all of them), slots
// 0 .. nslot - 1. Slot s < nsel uses matrix sel[m][s] of W (byte stride mstride); slot nsel (when Wx) uses Wx. Each
// matrix has `rows` rows; rows >= rows_a come from the second part (W + boff / Wx + xboff). x: K floats per (m, slot)
// with stride xs_slot between slots (0: shared) and xs_m between tokens; y stride ys_m between tokens.
// With M > 1 and sel, every token has its own experts: the slot loop runs per token (weights shared only when equal).
struct GV {
    const uint8_t* W; size_t mstride; size_t boff;
    const uint8_t* Wx; size_t xboff;
    const int* sel; int nsel; int nslot;
    int rows, rows_a, K;
    const float* x; int xs_slot; int xs_m;
    float* y; int ys_m;
    int M;
    int fmt_;   // host: weight format (selects the kernel)
    // x staging transform: 0 none; 1 hyper-connection low rank: silu(x * xscale); 2 MoE activation: x = gate / up pairs
    // [m][slot][2K] -> silu(g) * u * (slot < nsel ? xw[m][slot] : xsg[m])  (the k_moe_act expression)
    int xform; float xscale; const float* xw; const float* xsg;
    // a launch over slots slot0 .. slot0 + nsl - 1 of the nslot-slot layout (nsl 0: all from slot0): the routed experts
    // and the shared expert in separate launches when their formats differ
    int slot0; int nsl;
};
template <int FMT>
static __global__ void __launch_bounds__(256) k_gv(GV a) {
    extern __shared__ __align__(16) float xsh[];
    const int slot = blockIdx.y + a.slot0, m = blockIdx.z;
    const float* x = a.x + (size_t) m * a.xs_m + (size_t) slot * a.xs_slot;
    if (a.xform == 0) {
        for (int i = threadIdx.x * 4; i < a.K; i += blockDim.x * 4) *(float4*) (xsh + i) = *(const float4*) (x + i);
    } else if (a.xform == 1) {
        for (int i = threadIdx.x; i < a.K; i += blockDim.x) { const float v = x[i] * a.xscale; xsh[i] = v / (1.f + expf(-v)); }
    } else {
        const float* src = a.x + ((size_t) m * a.nslot + slot) * 2 * a.K;
        const float wt = slot < a.nsel ? a.xw[m * a.nsel + slot] : a.xsg[m];
        for (int i = threadIdx.x; i < a.K; i += blockDim.x) { const float g = src[i], u = src[a.K + i]; xsh[i] = (g / (1.f + expf(-g))) * u * wt; }
    }
    __syncthreads();
    const uint8_t* base;
    size_t boff;
    if (slot < a.nsel) { base = a.W + (size_t) a.sel[m * a.nsel + slot] * a.mstride; boff = a.boff; }
    else { base = a.Wx; boff = a.xboff; }
    const size_t rb = wf_row_bytes(FMT, a.K);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float* y = a.y + (size_t) m * a.ys_m + (size_t) slot * a.rows;
    for (int r = blockIdx.x * nw + warp; r < a.rows; r += gridDim.x * nw) {
        const uint8_t* row = r < a.rows_a ? base + (size_t) r * rb : base + boff + (size_t) (r - a.rows_a) * rb;
        const float v = warp_sum(row_dot<FMT>(row, a.K, xsh, lane));
        if (lane == 0) y[r] = v;
    }
}

// ---------------------------------------------------------------- GEMV over M rows sharing every weight load
// y[m][r] = W[r] . x[m] for m < M <= MM (verify / short prefill). Lane layout as k_gv (K-quants: a half-warp per
// 256-block, 8 weights a lane); each weight is dequantised once and used for all MM rows. The x rows are staged in
// dynamic shared memory xs[m][K / ksplit] (MM * K / ksplit * 4 <= 48 KB); with ksplit > 1, blockIdx.y takes K range y
// (a multiple of 256) and writes partial sums to y + y * zstride.
struct GVM { const uint8_t* W; size_t rb; int rows; int K; const float* x; int ldx; float* y; int ldy; int M;   // M <= MM real rows
             int ksplit; size_t zstride; };
template <int FMT, int MM>
__device__ __forceinline__ void rowx(const uint8_t* __restrict__ row, int K, const float* __restrict__ xs, int ldk, int lane, float* acc) {
    if (FMT == WF_Q4K || FMT == WF_Q5K) {
        constexpr int BB = FMT == WF_Q4K ? 144 : 176;
        const int hw = lane >> 4, i = lane & 15, p = i >> 2, o = (i & 3) * 8, nb = K / 256;
        for (int b = hw; b < nb; b += 2) {
            const uint8_t* B = row + (size_t) b * BB;
            const float d = __half2float(*(const __half*) B), dmin = __half2float(*(const __half*) (B + 2));
            float s0, m0, s1, m1;
            q4k_scale_min(B + 4, 2 * p, s0, m0);
            q4k_scale_min(B + 4, 2 * p + 1, s1, m1);
            float lo[8], hi[8];
            if (FMT == WF_Q4K) {
                const uint2 q = *(const uint2*) (B + 16 + 32 * p + o);
#pragma unroll
                for (int k = 0; k < 8; ++k) { const uint32_t w = k < 4 ? q.x : q.y; const int sh = 8 * (k & 3); lo[k] = (float) ((w >> sh) & 15); hi[k] = (float) ((w >> (sh + 4)) & 15); }
            } else {
                const uint8_t* qh = B + 16 + o; const uint8_t* qs = B + 48 + 32 * p + o;
#pragma unroll
                for (int k = 0; k < 8; ++k) { const int h = qh[k]; lo[k] = (float) ((qs[k] & 15) | (((h >> (2 * p)) & 1) << 4)); hi[k] = (float) ((qs[k] >> 4) | (((h >> (2 * p + 1)) & 1) << 4)); }
            }
            const float a0 = d * s0, c0 = dmin * m0, a1 = d * s1, c1 = dmin * m1;
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                const float* x0 = xs + m * ldk + b * 256 + 64 * p + o;
                const float* x1 = x0 + 32;
                const float l = dot8(x0, lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]);
                const float h = dot8(x1, hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]);
                acc[m] += a0 * l + a1 * h - (c0 * sum8(x0) + c1 * sum8(x1));
            }
        }
    } else if (FMT == WF_Q6K) {
        const int hw = lane >> 4, i = lane & 15, n = i >> 3, l0 = (i & 7) * 4, nb = K / 256;
        for (int b = hw; b < nb; b += 2) {
            const uint8_t* B = row + (size_t) b * 210;
            const float d = __half2float(*(const __half*) (B + 208));
            const uint32_t qa = ld32u(B + 64 * n + l0), qb = ld32u(B + 64 * n + 32 + l0);
            const uint32_t qh = ld32u(B + 128 + 32 * n + l0);
            const int8_t* sc = (const int8_t*) (B + 192) + 8 * n + l0 / 16;
            float w[4][4];
#pragma unroll
            for (int quad = 0; quad < 4; ++quad) {
                const uint32_t src = quad & 1 ? qb : qa; const int sh = quad < 2 ? 0 : 4;
                const float sq = d * (float) sc[2 * quad];
#pragma unroll
                for (int k = 0; k < 4; ++k) w[quad][k] = sq * (float) ((int) (((src >> (8 * k + sh)) & 15) | (((qh >> (8 * k + 2 * quad)) & 3) << 4)) - 32);
            }
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                const float* xb = xs + m * ldk + b * 256 + 128 * n + l0;
                float s = 0.f;
#pragma unroll
                for (int quad = 0; quad < 4; ++quad) {
                    const float4 xv = *(const float4*) (xb + 32 * quad);
                    s = fmaf(w[quad][0], xv.x, s); s = fmaf(w[quad][1], xv.y, s); s = fmaf(w[quad][2], xv.z, s); s = fmaf(w[quad][3], xv.w, s);
                }
                acc[m] += s;
            }
        }
    } else if (FMT == WF_Q8_0) {
        const int o = (lane & 3) * 8, nblk = K / 32;
        for (int b = lane >> 2; b < nblk; b += 8) {
            const uint8_t* B = row + (size_t) b * 34;
            const float d = __half2float(*(const __half*) B);
            const int8_t* q = (const int8_t*) (B + 2 + o);
            float qf[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) qf[k] = (float) q[k];
#pragma unroll
            for (int m = 0; m < MM; ++m) acc[m] = fmaf(d, dot8(xs + m * ldk + b * 32 + o, qf[0], qf[1], qf[2], qf[3], qf[4], qf[5], qf[6], qf[7]), acc[m]);
        }
    } else if (FMT == WF_BF16) {
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 w = *(const uint4*) (row + (size_t) k * 2);
            const float f[8] = {bf(w.x & 0xFFFF), bf(w.x >> 16), bf(w.y & 0xFFFF), bf(w.y >> 16), bf(w.z & 0xFFFF), bf(w.z >> 16), bf(w.w & 0xFFFF), bf(w.w >> 16)};
#pragma unroll
            for (int m = 0; m < MM; ++m) acc[m] += dot8(xs + m * ldk + k, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
        }
    } else {
        const float* r = (const float*) row;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 w = *(const float4*) (r + k);
#pragma unroll
            for (int m = 0; m < MM; ++m) { const float4 x = *(const float4*) (xs + m * ldk + k); acc[m] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w; }
        }
    }
}
// rowx for WF_Q8R: columns [kb, kb + kper) of a row of Kf columns (values at kb, scales after all Kf values)
template <int MM>
__device__ __forceinline__ void rowx_q8r(const uint8_t* __restrict__ row, int Kf, int kb, int kper, const float* __restrict__ xs, int ldk, int lane,
                                         float* acc) {
    const __half* sc = (const __half*) (row + Kf);
    for (int k = lane * 16; k < kper; k += 512) {
        const float d = __half2float(sc[(kb + k) >> 5]);
        const uint4 w = __ldg((const uint4*) (row + kb + k));
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[m] = fmaf(d, q8r_dot16(w, xs + m * ldk + k), acc[m]);
    }
}
// y[m][r] (+ blockIdx.y * zstride for K split) = W[r][kb, kb + K/ks) . x[m][same], M <= MM rows
template <int FMT, int MM, int NT = 256>
static __global__ void __launch_bounds__(NT) k_gvx(GVM a) {
    extern __shared__ __align__(16) float xs[];
    const int ks = a.ksplit > 1 ? a.ksplit : 1;
    const int kper = a.K / ks, kb = blockIdx.y * kper;
    for (int i = threadIdx.x * 4; i < MM * kper; i += NT * 4) {
        const int m = i / kper, k = i % kper;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < a.M) v = *(const float4*) (a.x + (size_t) m * a.ldx + kb + k);
        *(float4*) (xs + i) = v;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t koff = FMT == WF_Q8R ? 0 : wf_row_bytes(FMT, kb);
    float* y = a.y + (size_t) blockIdx.y * a.zstride;
    for (int r = blockIdx.x * (NT / 32) + warp; r < a.rows; r += gridDim.x * (NT / 32)) {
        float acc[MM];
#pragma unroll
        for (int m = 0; m < MM; ++m) acc[m] = 0.f;
        if (FMT == WF_Q8R) rowx_q8r<MM>(a.W + (size_t) r * a.rb, a.K, kb, kper, xs, kper, lane, acc);
        else rowx<FMT, MM>(a.W + (size_t) r * a.rb + koff, kper, xs, kper, lane, acc);
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const float v = warp_sum(acc[m]);
            if (lane == 0 && m < a.M) y[(size_t) m * a.ldy + r] = v;
        }
    }
}

// ---------------------------------------------------------------- GEMV over the repacked formats (decode and verify)
// y[m][slot][r] = W_slot[r] . x[m][slot] as k_gv (slots, sel, two parts, xform 0 / 2), but: lane = 32-weight chunk (LPR
// lanes per row, RW = 32 / LPR rows per warp, NCL chunks per lane), x staged per chunk in the format's consumption
// order, pre-scaled and rotated by (c & 7) * 4 (conflict-free float4 reads); quant fields read in place as mantissas
// of 2^23 (exact products); the next row's weights are loaded before the current row is reduced.
// MT == 1: one x row per block (blockIdx.z = token m; experts). MT > 1: MT rows (dense, a.M <= MT) sharing each
// weight; ks > 1 splits K (blockIdx.y = part, partial sums at y + part * zs).
// Q4R chunk c of a 256-block (cb = c & 7 = 2p + h) = qs bytes [32p + 16h, +16): 16 weights of sub-block 2p (low
// nibbles) and 16 of 2p + 1 (high). Word i's fields: bits 0, 4, 8, 12 and (w >> 16) 0, 4, 8, 12 = byte k = 2 (f >> 2) +
// ((f >> 1) & 1), high nibble f & 1 (f = field 0..7), x scaled 16^-(f & 3).
__device__ __forceinline__ float fl23(uint32_t w, uint32_t mask) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(mask), "r"(0x4B000000u));
    return __uint_as_float(r) - 8388608.f;
}
__device__ __forceinline__ void q4r_word(uint32_t w, const float4 xa, const float4 xb, float& lo, float& hi) {
    const uint32_t h = w >> 16;
    lo = fmaf(fl23(w, 0xFu), xa.x, lo); hi = fmaf(fl23(w, 0xF0u), xa.y, hi); lo = fmaf(fl23(w, 0xF00u), xa.z, lo); hi = fmaf(fl23(w, 0xF000u), xa.w, hi);
    lo = fmaf(fl23(h, 0xFu), xb.x, lo); hi = fmaf(fl23(h, 0xF0u), xb.y, hi); lo = fmaf(fl23(h, 0xF00u), xb.z, lo); hi = fmaf(fl23(h, 0xF000u), xb.w, hi);
}
// scale / min of sub-blocks 2p, 2p + 1 from a Q4_K header (branch-free)
__device__ __forceinline__ void q4r_sm(const uint4& hd, int p, float& s0, float& m0, float& s1, float& m1) {
    const uint32_t A = hd.y, B = hd.z, C = hd.w;
    const uint32_t S = p < 2 ? (A & 0x3F3F3F3Fu) : ((C & 0x0F0F0F0Fu) | ((A >> 2) & 0x30303030u));
    const uint32_t Mn = p < 2 ? (B & 0x3F3F3F3Fu) : (((C >> 4) & 0x0F0F0F0Fu) | ((B >> 2) & 0x30303030u));
    const int sh = 16 * (p & 1);
    s0 = (float) ((S >> sh) & 255); s1 = (float) ((S >> (sh + 8)) & 255);
    m0 = (float) ((Mn >> sh) & 255); m1 = (float) ((Mn >> (sh + 8)) & 255);
}
// source index (within K) and scale of consumption slot s of chunk c
template <int FMT>
__device__ __forceinline__ int gq_src(int c, int s, float& sc) {
    if (FMT == WF_Q4R) {
        const int wi = s >> 3, f = s & 7, k = 2 * (f >> 2) + ((f >> 1) & 1), hi = f & 1, cb = c & 7;
        sc = (f & 3) == 0 ? 1.f : (f & 3) == 1 ? 1.f / 16.f : (f & 3) == 2 ? 1.f / 256.f : 1.f / 4096.f;
        return (c >> 3) * 256 + 64 * (cb >> 1) + 16 * (cb & 1) + 4 * wi + k + 32 * hi;
    }
    const float4 v = qk::c_slot4[(s >> 2) & 3];
    sc = (&v.x)[s & 3];
    return c * 32 + s;
}
struct GQRaw { uint4 a; uint4 b; uint32_t s; float d; };   // Q4R: a = qs, b = header; P3: a = A, b.xy = B, s = S, d = D
template <int FMT>
__device__ __forceinline__ void gq_load(const uint8_t* row, int c, int nch, GQRaw& r) {
    if (FMT == WF_Q4R) {
        r.a = __ldg((const uint4*) row + c);
        r.b = __ldg((const uint4*) (row + (size_t) nch * 16) + (c >> 3));
    } else {
        r.a = __ldg((const uint4*) row + c);
        const uint2 b = __ldg((const uint2*) (row + (size_t) nch * 16) + c);
        r.b.x = b.x; r.b.y = b.y;
        r.s = __ldg((const unsigned short*) (row + (size_t) nch * 24) + c);
        r.d = __ldg((const float*) (row + (size_t) nch * 26) + (c >> 3));
    }
}
#ifndef GQ_HOIST
#define GQ_HOIST 1
#endif
template <int FMT, int MT, int LPR, int NCL, int NT = 256>
static __global__ void __launch_bounds__(NT) k_gq(GV a, int ks, size_t zs) {
    constexpr int RW = 32 / LPR;
    constexpr int MTP = MT <= 1 ? 1 : MT <= 2 ? 2 : MT <= 4 ? 4 : 8;
    extern __shared__ __align__(16) float xs[];
    const int K = a.K, nch_all = K >> 5;
    const int part = ks > 1 ? (int) blockIdx.y : 0, slot = ks > 1 ? 0 : (int) blockIdx.y + a.slot0, mz = blockIdx.z;
    const int kp = K / ks, nch = kp >> 5, c0 = part * nch;
    float* xsum = xs + MT * kp;   // Q4R: [MT][nch][2] (sub-block halves' sums of x, unscaled)
    // ---- stage x: coalesced float4 loads (all in flight first), scattered into the chunks' consumption order
    constexpr int SU = 2048 / NT;   // float4s per thread: MT * kp <= 8192 floats (MT 8 with kp 1024, MT 4 with 2048)
    constexpr int NW = NT / 32;
    float4 sv[SU];
    const int n4 = MT * kp / 4, kp4 = kp / 4;
#pragma unroll
    for (int j = 0; j < SU; ++j) {
        const int i4 = threadIdx.x + NT * j;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i4 < n4) {
            const int m = i4 / kp4, e = (i4 % kp4) * 4 + part * kp, mm = MT == 1 ? mz : m;
            if (MT == 1 || m < a.M) {
                if (a.xform == 2) {
                    const float* gu = a.x + ((size_t) mm * a.nslot + slot) * 2 * K;
                    const float wt = slot < a.nsel ? a.xw[mm * a.nsel + slot] : a.xsg[mm];
                    const float4 g = *(const float4*) (gu + e), u = *(const float4*) (gu + K + e);
                    v.x = (g.x / (1.f + expf(-g.x))) * u.x * wt; v.y = (g.y / (1.f + expf(-g.y))) * u.y * wt;
                    v.z = (g.z / (1.f + expf(-g.z))) * u.z * wt; v.w = (g.w / (1.f + expf(-g.w))) * u.w * wt;
                } else v = *(const float4*) (a.x + (size_t) mm * a.xs_m + (size_t) slot * a.xs_slot + e);
            }
        }
        sv[j] = v;
    }
#pragma unroll
    for (int j = 0; j < SU; ++j) {
        const int i4 = threadIdx.x + NT * j;
        if (i4 >= n4) break;
        const int m = i4 / kp4, e0 = (i4 % kp4) * 4 + part * kp;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = e0 + q;
            int c, sl; float sc;
            if (FMT == WF_Q4R) {   // inverse of gq_src: e = 256 blk + 64 p + 32 hi + 16 h + 4 wi + k
                const int r = e & 255, p = r >> 6, hi = (r >> 5) & 1, h = (r >> 4) & 1, wi = (r >> 2) & 3, k = r & 3;
                const int f = 4 * (k >> 1) + 2 * (k & 1) + hi;
                c = (e >> 8) * 8 + 2 * p + h; sl = 8 * wi + f;
                sc = (f & 3) == 0 ? 1.f : (f & 3) == 1 ? 1.f / 16.f : (f & 3) == 2 ? 1.f / 256.f : 1.f / 4096.f;
            } else { c = e >> 5; sl = e & 31; sc = (&qk::c_slot4[(sl >> 2) & 3].x)[sl & 3]; }
            xs[(size_t) m * kp + (c - c0) * 32 + ((sl + (c & 7) * 4) & 31)] = (&sv[j].x)[q] * sc;
        }
    }
    // ---- matrix and the first row's weights (in flight while x is staged)
    const uint8_t* base; size_t boff;
    if (slot < a.nsel) { base = a.W + (size_t) a.sel[mz * a.nsel + slot] * a.mstride; boff = a.boff; }
    else { base = a.Wx; boff = a.xboff; }
    const size_t rb = wf_row_bytes(FMT, K);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane / LPR, li = lane % LPR;
    const int rstride = gridDim.x * NW * RW;
    auto rowp = [&](int r) { return r < a.rows_a ? base + (size_t) r * rb : base + boff + (size_t) (r - a.rows_a) * rb; };
    GQRaw raw[NCL];
    int rb0 = (blockIdx.x * NW + warp) * RW;
    auto load = [&](int r0) {
        const int r = r0 + sub;
        if (r < a.rows) {
            const uint8_t* row = rowp(r);
#pragma unroll
            for (int q = 0; q < NCL; ++q) gq_load<FMT>(row, c0 + li + LPR * q, nch_all, raw[q]);
        }
    };
    if (rb0 < a.rows) load(rb0);
    __syncthreads();
    if (FMT == WF_Q4R) {   // the chunks' sub-block half sums (unscaled): [m][cl][lo, hi]
        for (int i = threadIdx.x; i < MT * nch * 2; i += blockDim.x) {
            const int m = i / (nch * 2), cl = (i >> 1) % nch, hi = i & 1, c = c0 + cl, rot = (c & 7) * 4;
            const float* xc = xs + (size_t) m * kp + cl * 32;
            float sum = 0.f;
#pragma unroll
            for (int sl = hi; sl < 32; sl += 2) {
                const int f = sl & 7;
                sum += xc[(sl + rot) & 31] * ((f & 3) == 0 ? 1.f : (f & 3) == 1 ? 16.f : (f & 3) == 2 ? 256.f : 4096.f);
            }
            xsum[i] = sum;
        }
        __syncthreads();
    }
    float* y = a.y + (MT == 1 ? (size_t) mz * a.ys_m : 0) + (size_t) slot * a.rows + (size_t) part * zs;
    for (; rb0 < a.rows; rb0 += rstride) {
        GQRaw cur[NCL];
#pragma unroll
        for (int q = 0; q < NCL; ++q) cur[q] = raw[q];
        if (rb0 + rstride < a.rows) load(rb0 + rstride);
        float acc[MTP];
#pragma unroll
        for (int m = 0; m < MTP; ++m) acc[m] = 0.f;
#pragma unroll
        for (int q = 0; q < NCL; ++q) {
            const int cl = li + LPR * q, c = c0 + cl, rot = (c & 7) * 4;
            if (FMT == WF_Q4R) {
                float s0, m0, s1, m1;
                q4r_sm(cur[q].b, (c & 7) >> 1, s0, m0, s1, m1);
                const float2 dm = __half22float2(*(const __half2*) &cur[q].b.x);
                const uint32_t w[4] = {cur[q].a.x, cur[q].a.y, cur[q].a.z, cur[q].a.w};
                if (MT == 1 || !GQ_HOIST || NCL > 2) {   // (NCL 4: the decoded words spill)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float* xc = xs + (size_t) m * kp + cl * 32;
                    float lo = 0.f, hi = 0.f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi)
                        q4r_word(w[wi], *(const float4*) (xc + ((8 * wi + rot) & 31)), *(const float4*) (xc + ((8 * wi + 4 + rot) & 31)), lo, hi);
                    const float* xsm = xsum + ((size_t) m * nch + cl) * 2;
                    acc[m] += dm.x * (s0 * lo + s1 * hi) - dm.y * (m0 * xsm[0] + m1 * xsm[1]);
                }
                } else {   // several rows of x: the 32 weights decoded once (q4r_word's values and fma order: bitwise the same)
                    float wf[4][8];
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t h = w[wi] >> 16;
                        wf[wi][0] = fl23(w[wi], 0xFu); wf[wi][1] = fl23(w[wi], 0xF0u); wf[wi][2] = fl23(w[wi], 0xF00u); wf[wi][3] = fl23(w[wi], 0xF000u);
                        wf[wi][4] = fl23(h, 0xFu); wf[wi][5] = fl23(h, 0xF0u); wf[wi][6] = fl23(h, 0xF00u); wf[wi][7] = fl23(h, 0xF000u);
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const float* xc = xs + (size_t) m * kp + cl * 32;
                        float lo = 0.f, hi = 0.f;
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const float4 xa = *(const float4*) (xc + ((8 * wi + rot) & 31)), xb = *(const float4*) (xc + ((8 * wi + 4 + rot) & 31));
                            lo = fmaf(wf[wi][0], xa.x, lo); hi = fmaf(wf[wi][1], xa.y, hi); lo = fmaf(wf[wi][2], xa.z, lo); hi = fmaf(wf[wi][3], xa.w, hi);
                            lo = fmaf(wf[wi][4], xb.x, lo); hi = fmaf(wf[wi][5], xb.y, hi); lo = fmaf(wf[wi][6], xb.z, lo); hi = fmaf(wf[wi][7], xb.w, hi);
                        }
                        const float* xsm = xsum + ((size_t) m * nch + cl) * 2;
                        acc[m] += dm.x * (s0 * lo + s1 * hi) - dm.y * (m0 * xsm[0] + m1 * xsm[1]);
                    }
                }
            } else {
                const float d0 = cur[q].d * (float) (int8_t) (cur[q].s & 0xFF), d1 = cur[q].d * (float) (int8_t) (cur[q].s >> 8);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float* xc = xs + (size_t) m * kp + cl * 32;
                    const float g0 = qk::grp_p3(cur[q].a.x, cur[q].a.y, cur[q].a.z, xc, rot);
                    const float g1 = qk::grp_p3(cur[q].a.w, cur[q].b.x, cur[q].b.y, xc, rot + 16);
                    acc[m] = fmaf(d0, g0, acc[m]);
                    acc[m] = fmaf(d1, g1, acc[m]);
                }
            }
        }
        // reduce over the row's LPR lanes; MT > 1: transposed (lane group j ends with value idx)
        int idx = 0, n = MTP;
#pragma unroll
        for (int o = LPR / 2; o >= 1; o >>= 1) {
            if (n > 1) {
                const bool hb = (lane & o) != 0;
#pragma unroll
                for (int i = 0; i < MTP / 2; ++i) {
                    if (i < n / 2) {
                        const float send = hb ? acc[i] : acc[i + n / 2], keep = hb ? acc[i + n / 2] : acc[i];
                        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                    }
                }
                if (hb) idx += n / 2;
                n >>= 1;
            } else acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], o);
        }
        const int r = rb0 + sub;
        if (r < a.rows) {
            if (MT == 1) { if (li == 0) y[r] = acc[0]; }
            else if ((li & (LPR / MTP - 1)) == 0 && idx < a.M) y[(size_t) idx * a.ys_m + r] = acc[0];
        }
    }
}

// ---------------------------------------------------------------- MoE router: softmax over E, top k, renormalised
// k_route_w: one warp per token (E <= 256, k <= 16): softmax by warp reductions, top k by k rounds of warp argmax
// (ties: lower index), weights renormalised over the k picks (sum clamped at 2^-14, as llama.cpp)
__global__ void __launch_bounds__(32) k_route_w(const float* __restrict__ logits, int E, int k, int* __restrict__ sel,
                                               float* __restrict__ w, const float* __restrict__ sgl, float* __restrict__ sg) {
    const int m = blockIdx.x, lane = threadIdx.x;
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const int e = lane + 32 * j; v[j] = e < E ? logits[(size_t) m * E + e] : -INFINITY; mx = fmaxf(mx, v[j]); }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = lane + 32 * j < E ? expf(v[j] - mx) : 0.f; sum += v[j]; }
    sum = warp_sum(sum);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = lane + 32 * j < E ? v[j] / sum : -INFINITY;
    float ws = 0.f, pw[16];
    int pi[16];
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY; int bi = 1 << 30;
#pragma unroll
        for (int j = 0; j < 8; ++j) { const int e = lane + 32 * j; if (v[j] > bv || (v[j] == bv && e < bi)) { bv = v[j]; bi = e; } }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        pw[r] = bv; pi[r] = bi; ws += bv;
        if ((bi & 31) == lane) v[bi >> 5] = -INFINITY;
    }
    if (lane == 0) {
        ws = fmaxf(ws, 6.103515625e-5f);
        for (int r = 0; r < k; ++r) { sel[(size_t) m * k + r] = pi[r]; w[(size_t) m * k + r] = pw[r] / ws; }
        if (sg) sg[m] = 1.f / (1.f + expf(-sgl[m]));
    }
}
// k_route_r: as k_route_w (same softmax by warp 0, bitwise), the top k by ranks: 256 threads, thread e counts the
// experts ahead of it (larger, or equal with a lower index); rank < k is picked at that position. grid M; logits row
// stride ld (E + 1 when the shared gate logit follows: sgl may point into it).
static __global__ void __launch_bounds__(256) k_route_r(const float* __restrict__ logits, int E, int k, int* __restrict__ sel,
                                                     float* __restrict__ w, const float* __restrict__ sgl, float* __restrict__ sg, int ld) {
    __shared__ __align__(16) float p[256];
    __shared__ float pv[16];
    __shared__ int pi[16];
    const int m = blockIdx.x, t = threadIdx.x, lane = t & 31;
    if (t < 32) {
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) { const int e = lane + 32 * j; v[j] = e < E ? logits[(size_t) m * ld + e] : -INFINITY; mx = fmaxf(mx, v[j]); }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = lane + 32 * j < E ? expf(v[j] - mx) : 0.f; sum += v[j]; }
        sum = warp_sum(sum);
#pragma unroll
        for (int j = 0; j < 8; ++j) p[lane + 32 * j] = lane + 32 * j < E ? v[j] / sum : -INFINITY;
    }
    __syncthreads();
    const float me = p[t];
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;   // four independent counts (the add chain, not the reads, was the cost)
#pragma unroll
    for (int j4 = 0; j4 < 64; ++j4) {
        const float4 o = *(const float4*) (p + 4 * j4);
        const int j = 4 * j4;
        r0 += (o.x > me) | ((o.x == me) & (j < t));
        r1 += (o.y > me) | ((o.y == me) & (j + 1 < t));
        r2 += (o.z > me) | ((o.z == me) & (j + 2 < t));
        r3 += (o.w > me) | ((o.w == me) & (j + 3 < t));
    }
    const int rank = (r0 + r1) + (r2 + r3);
    if (rank < k) { pv[rank] = me; pi[rank] = t; }
    __syncthreads();
    if (t < 32) {   // warp 0: the sum of the picks in pick order (as the serial loop: k <= 16 adds from r = 0), then lanes write
        float ws = 0.f;
        for (int r = 0; r < k; ++r) ws += pv[r];
        ws = fmaxf(ws, 6.103515625e-5f);
        if (lane < k) { sel[(size_t) m * k + lane] = pi[lane]; w[(size_t) m * k + lane] = pv[lane] / ws; }
        if (sg && lane == 0) sg[m] = 1.f / (1.f + expf(-sgl[(size_t) m * ld]));
    }
}
// k_route_t: as k_route_r (same softmax, bitwise; same picks, order and weights) in one warp. Lane l holds experts
// l + 32 j. T = the smallest of 8 group maxima (groups of 4 lanes = 32 experts): 8 distinct experts are >= T, so the
// k-th largest (k <= 8) is >= T and every pick is a candidate (p >= T). Candidates are listed in shared memory and
// ranked among themselves (larger, or equal with a lower index). grid M, 32 threads.
static __global__ void __launch_bounds__(32) k_route_t(const float* __restrict__ logits, int E, int k, int* __restrict__ sel,
                                                    float* __restrict__ w, const float* __restrict__ sgl, float* __restrict__ sg, int ld) {
    __shared__ float cv[256];
    __shared__ int ci[256];
    __shared__ float pv[16];
    __shared__ int pi[16];
    const int m = blockIdx.x, lane = threadIdx.x;
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const int e = lane + 32 * j; v[j] = e < E ? logits[(size_t) m * ld + e] : -INFINITY; mx = fmaxf(mx, v[j]); }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = lane + 32 * j < E ? expf(v[j] - mx) : 0.f; sum += v[j]; }
    sum = warp_sum(sum);
    float lm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = lane + 32 * j < E ? v[j] / sum : -INFINITY; lm = fmaxf(lm, v[j]); }
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));   // group (4 lanes) maximum
    float T = lm;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) T = fminf(T, __shfl_xor_sync(0xffffffffu, T, o));
    if (k > 8) T = -INFINITY;   // the bound holds for k <= 8 only
    int nc = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bool c = v[j] >= T && lane + 32 * j < E;
        const unsigned b = __ballot_sync(0xffffffffu, c);
        if (c) { const int at = nc + __popc(b & ((1u << lane) - 1)); cv[at] = v[j]; ci[at] = lane + 32 * j; }
        nc += __popc(b);
    }
    __syncwarp();
    for (int c = lane; c < nc; c += 32) {
        const float me = cv[c]; const int id = ci[c];
        int rank = 0;
        for (int q = 0; q < nc; ++q) { const float o = cv[q]; rank += (o > me) | ((o == me) & (ci[q] < id)); }
        if (rank < k) { pv[rank] = me; pi[rank] = id; }
    }
    __syncwarp();
    float ws = 0.f;
    for (int r = 0; r < k; ++r) ws += pv[r];
    ws = fmaxf(ws, 6.103515625e-5f);
    if (lane < k) { sel[(size_t) m * k + lane] = pi[lane]; w[(size_t) m * k + lane] = pv[lane] / ws; }
    if (sg && lane == 0) sg[m] = 1.f / (1.f + expf(-sgl[(size_t) m * ld]));
}
// one block of 256 threads per token (E == 256). logits [M][E] -> sel [M][k], w [M][k]; shared-expert gate:
// sg[m] = sigmoid(sgl[m]).
static __global__ void __launch_bounds__(256) k_route(const float* __restrict__ logits, int E, int k, int* __restrict__ sel,
                                              float* __restrict__ w, const float* __restrict__ sgl, float* __restrict__ sg) {
    __shared__ float red[32], pv[256];
    __shared__ int pick[16];
    const int m = blockIdx.x, t = threadIdx.x;
    const float v = t < E ? logits[(size_t) m * E + t] : -INFINITY;
    // max
    float mx = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < (int) (blockDim.x >> 5); ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float e = t < E ? expf(v - mx) : 0.f;
    const float sum = block_sum(e, red);
    float p = e / sum;
    pv[t] = p;
    __syncthreads();
    // top k by repeated argmax (ties: lower index)
    for (int j = 0; j < k; ++j) {
        float bv = pv[t]; int bi = t;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float wv[8]; __shared__ int wi[8];
        if ((t & 31) == 0) { wv[t >> 5] = bv; wi[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = wv[0]; int bidx = wi[0];
            for (int i = 1; i < (int) (blockDim.x >> 5); ++i) if (wv[i] > b || (wv[i] == b && wi[i] < bidx)) { b = wv[i]; bidx = wi[i]; }
            pick[j] = bidx;
            red[j] = b;
            pv[bidx] = -INFINITY;
        }
        __syncthreads();
    }
    if (t == 0) {
        float s = 0.f;
        for (int j = 0; j < k; ++j) s += red[j];
        s = fmaxf(s, 6.103515625e-5f);
        for (int j = 0; j < k; ++j) { sel[(size_t) m * k + j] = pick[j]; w[(size_t) m * k + j] = red[j] / s; }
        if (sg) sg[m] = 1.f / (1.f + expf(-sgl[m]));
    }
}
// expert activations: gu [M][nslot][2F] (gate rows then up rows) -> h [M][nslot][F] = silu(g) * u * weight
// (weight: w[m][slot] for slot < k, sg[m] for the shared slot k)
static __global__ void k_moe_act(const float* __restrict__ gu, float* __restrict__ h, int F, int k, int nslot, const float* __restrict__ w,
                          const float* __restrict__ sg, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per = nslot * F;
    if (i >= M * per) return;
    const int m = i / per, r = i % per, slot = r / F, f = r % F;
    const float* src = gu + ((size_t) m * nslot + slot) * 2 * F;
    const float g = src[f], u = src[F + f];
    const float wt = slot < k ? w[m * k + slot] : sg[m];
    h[i] = (g / (1.f + expf(-g))) * u * wt;
}
// sum of the slot outputs: y [M][nslot][D] -> out [M][D]
static __global__ void k_slot_sum(const float* __restrict__ y, float* __restrict__ out, int D, int nslot, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * D) return;
    const int m = i / D, d = i % D;
    const float* s = y + (size_t) m * nslot * D + d;
    float acc = 0.f;
    for (int j = 0; j < nslot; ++j) acc += s[(size_t) j * D];
    out[i] = acc;
}

// ---------------------------------------------------------------- hyper-connections
// The residual is NS streams of D: R [M][NS][D]. Pre-mix: xn = rmsnorm per stream * gamma [NS][D] (gamma folded to 1 + w).
// grid M, 1024 threads (one warp-group per stream)
static // grid (M, NS) (one block per stream; blockDim 256) or the legacy M x 1024 launch (blockIdx.y == 0, all streams)
__global__ void __launch_bounds__(1024) k_hc_norm(const float* __restrict__ R, const float* __restrict__ gamma, float* __restrict__ xn,
                                                 int D, int NS, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const float* r = R + (size_t) m * NS * D;
    float* o = xn + (size_t) m * NS * D;
    const int s0 = gridDim.y > 1 ? blockIdx.y : 0, s1 = gridDim.y > 1 ? blockIdx.y + 1 : NS;
    for (int s = s0; s < s1; ++s) {
        float4 v[2];
        float ss = 0.f;
        const int nv = D / 4 / blockDim.x;   // float4s per thread (D = 2048, 256 threads: 2)
        if (nv <= 2 && D % (4 * blockDim.x) == 0) {
            for (int j = 0; j < nv; ++j) {
                v[j] = *(const float4*) (r + s * D + 4 * (threadIdx.x + j * blockDim.x));
                ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
            }
            ss = block_sum(ss, red);
            const float sc = 1.f / sqrtf(ss / (float) D + eps);
            for (int j = 0; j < nv; ++j) {
                const int i = 4 * (threadIdx.x + j * blockDim.x);
                const float4 g = *(const float4*) (gamma + s * D + i);
                *(float4*) (o + s * D + i) = make_float4((v[j].x * sc) * g.x, (v[j].y * sc) * g.y, (v[j].z * sc) * g.z, (v[j].w * sc) * g.w);
            }
        } else {
            for (int i = threadIdx.x; i < D; i += blockDim.x) { const float x = r[s * D + i]; ss += x * x; }
            ss = block_sum(ss, red);
            const float sc = 1.f / sqrtf(ss / (float) D + eps);
            for (int i = threadIdx.x; i < D; i += blockDim.x) o[s * D + i] = (r[s * D + i] * sc) * gamma[s * D + i];
        }
        __syncthreads();
    }
}
// lo = silu(li[0..LR) / NS) (in place); inject logits li[LR .. LR + NS) / NS stay in li. li [M][LR + NS] (or LR when no injection)
static __global__ void k_hc_lo(float* __restrict__ li, int LR, int stride, int NS, int M, bool inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per = LR + (inject ? NS : 0);
    if (i >= M * per) return;
    const int m = i / per, j = i % per;
    float* p = li + (size_t) m * stride + j;
    const float v = *p * (1.f / (float) NS);
    *p = j < LR ? v / (1.f + expf(-v)) : v;
}
// mixed[m][d] = mean_s xn[m][s][d] * sigmoid(gate[m][s][d])
static __global__ void k_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out, int D, int NS, int M,
                         int perm = 0) {   // perm: gate rows in [d][stream] order (the reordered up projection)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * D) return;
    const int m = i / D, d = i % D;
    float acc = 0.f;
    for (int s = 0; s < NS; ++s) {
        const size_t e = ((size_t) m * NS + s) * D + d;
        acc += xn[e] * (1.f / (1.f + expf(-gate[perm ? ((size_t) m * D + d) * NS + s : e])));
    }
    out[i] = acc * (1.f / (float) NS);
}
// R[m][s][d] += 2 sigmoid(inj[m][s]) * out[m][d] (inj at li + m * stride + LR)
static __global__ void k_hc_combine(float* __restrict__ R, const float* __restrict__ out, const float* __restrict__ li, int LR, int stride,
                             int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * NS * D) return;
    const int m = i / (NS * D), s = (i / D) % NS, d = i % D;
    const float w = 2.f / (1.f + expf(-li[(size_t) m * stride + LR + s]));
    R[i] += w * out[(size_t) m * D + d];
}
// R[m][s][:] = x[m][:] for all streams (the token embedding)
static __global__ void k_hc_init(const float* __restrict__ x, float* __restrict__ R, int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * NS * D) return;
    const int m = i / (NS * D), d = i % D;
    R[i] = x[(size_t) m * D + d];
}
// y = a + b (n floats)
static __global__ void k_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// ---------------------------------------------------------------- fused hyper-connection steps (D = 2048, NS = 4)
// Up-projection + mix: mixed[m][d] = mean_s xn[m][s][d] sigmoid(up[s D + d] . silu(li[m][0..LR) * xscale)), M <= MM rows,
// li = the sum of nsp split-K partials (stride spstride),
// NS = 4. A warp takes column d: the 4 up rows (BF16, K = LR = 256: one uint4 per lane) for all rows. The 4 MM per-lane
// partial dots are reduced by a transposed butterfly (each step halves the values a lane holds), so lane j ends with
// the sum of value j (= 4 m + s): ~4 MM shuffles instead of 20 MM, one sigmoid per lane. Grid D / 8, 256 threads.
// the 8 up weights a lane takes of row (d, st) (K = 256): BF16 (lane 16 bytes) or Q8_0 (block lane / 4, quarter lane % 4;
// the int8 values are 2-byte aligned only); sc: the Q8_0 block scale the dot products are multiplied by (BF16: 1)
template <bool Q8>
__device__ __forceinline__ void hc_up_w(const uint8_t* __restrict__ up, int d, int st, int lane, float f[8], float& sc) {
    if (!Q8) {
        const uint4 w = *(const uint4*) (up + ((size_t) d * 4 + st) * 512 + lane * 16);   // rows [d][stream]
        f[0] = bf(w.x & 0xFFFF); f[1] = bf(w.x >> 16); f[2] = bf(w.y & 0xFFFF); f[3] = bf(w.y >> 16);
        f[4] = bf(w.z & 0xFFFF); f[5] = bf(w.z >> 16); f[6] = bf(w.w & 0xFFFF); f[7] = bf(w.w >> 16);
        sc = 1.f;
    } else {
        const uint8_t* B = up + ((size_t) d * 4 + st) * 272 + (lane >> 2) * 34;
        sc = __half2float(*(const __half*) B);
        const unsigned short* q = (const unsigned short*) (B + 2 + (lane & 3) * 8);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned short u = q[k];
            f[2 * k] = (float) (int8_t) (u & 0xFF); f[2 * k + 1] = (float) (int8_t) (u >> 8);
        }
    }
}
template <int MM, bool Q8 = false>
static __global__ void __launch_bounds__(256) k_hc_upmix(const uint8_t* __restrict__ up, const float* __restrict__ li, int lstride, int nsp, int spstride,
                                                       float xscale, const float* __restrict__ xn, float* __restrict__ mixed, int D, int NS, int M) {
    constexpr int LR = 256;
    constexpr int P = 4 * MM <= 4 ? 4 : 4 * MM <= 8 ? 8 : 4 * MM <= 16 ? 16 : 32;   // values per lane, a power of 2
    __shared__ __align__(16) float xs[MM * LR];
    __shared__ float tw[8][32];
    for (int i = threadIdx.x; i < MM * LR; i += blockDim.x) {
        const int m = i / LR, k = i % LR;
        float v = 0.f;
        if (m < M) {
            for (int j = 0; j < nsp; ++j) v += li[(size_t) j * spstride + (size_t) m * lstride + k];   // split-K partials of the down GEMV
            v *= xscale; v = v / (1.f + expf(-v));
        }
        xs[i] = v;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = blockIdx.x * 8 + warp; d < D; d += gridDim.x * 8) {
        float fw[4][8], sw[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) hc_up_w<Q8>(up, d, st, lane, fw[st], sw[st]);
        // the normed stream this lane will weight (value index j = 4 m + s, see below)
        float v[P];
#pragma unroll
        for (int j = 0; j < P; ++j) v[j] = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float* f = fw[st];
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                v[4 * m + st] = dot8(xs + m * LR + lane * 8, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                if (Q8) v[4 * m + st] *= sw[st];
            }
        }
        // transposed butterfly: at offset o (16, 8, ...), lanes with bit o keep the upper half of their values
        int idx = 0;
#pragma unroll
        for (int n = P, o = 16; n > 1; n >>= 1, o >>= 1) {
            const bool hi = lane & o;
#pragma unroll
            for (int i = 0; i < n / 2; ++i) {
                const float send = hi ? v[i] : v[i + n / 2], keep = hi ? v[i + n / 2] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
            if (hi) idx += n / 2;
        }
#pragma unroll
        for (int o = 32 / P / 2; o >= 1; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        // lanes with distinct idx (the first 32 / P lanes of each group share it): idx = 4 m + s
        const int m = idx >> 2, st = idx & 3;
        if ((lane & (32 / P - 1)) == 0 && m < M) tw[warp][idx] = xn[((size_t) m * NS + st) * D + d] * (1.f / (1.f + expf(-v[0])));
        __syncwarp();
        if (lane < M) {
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) acc += tw[warp][4 * lane + q];
            mixed[(size_t) lane * D + d] = acc * (1.f / (float) NS);
        }
        __syncwarp();
    }
}
// the low-rank activation of M rows once: act[m][k] = silu(xscale * sum_j li partials) (k_hc_upmix's staging, the same
// order of adds), grid M, 256 threads (LR = 256)
static __global__ void __launch_bounds__(256) k_hc_act(const float* __restrict__ li, int lstride, int nsp, int spstride, float xscale,
                                                     float* __restrict__ act) {
    const int m = blockIdx.x, k = threadIdx.x;
    float v = 0.f;
    for (int j = 0; j < nsp; ++j) v += li[(size_t) j * spstride + (size_t) m * lstride + k];
    v *= xscale; v = v / (1.f + expf(-v));
    act[(size_t) m * 256 + k] = v;
}
// k_hc_upmix for M <= 4 NG4 rows from the activated rows (k_hc_act): a warp takes column d, decodes its 4 up rows (BF16,
// one uint4 per lane and stream) once and walks the rows in groups of 4 (k_hc_upmix<4>'s 16-value butterfly per group),
// so the per-lane values stay at 16 for any M. Grid D / 8, 256 threads.
template <int NG4, bool Q8 = false>
static __global__ void __launch_bounds__(256) k_hc_upmix_g(const uint8_t* __restrict__ up, const float* __restrict__ act,
                                                         const float* __restrict__ xn, float* __restrict__ mixed, int D, int NS, int M) {
    constexpr int LR = 256, P = 16;
    __shared__ __align__(16) float xs[4 * NG4 * LR];
    __shared__ float tw[8][16];
    for (int i = threadIdx.x * 4; i < 4 * NG4 * LR; i += blockDim.x * 4)
        *(float4*) (xs + i) = i < M * LR ? *(const float4*) (act + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = blockIdx.x * 8 + warp; d < D; d += gridDim.x * 8) {
        float f[4][8], sw[4];
#pragma unroll
        for (int st = 0; st < 4; ++st) hc_up_w<Q8>(up, d, st, lane, f[st], sw[st]);
#pragma unroll 1
        for (int g = 0; g < NG4 && 4 * g < M; ++g) {
            float v[P];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    v[4 * m + st] = dot8(xs + (4 * g + m) * LR + lane * 8, f[st][0], f[st][1], f[st][2], f[st][3], f[st][4], f[st][5], f[st][6], f[st][7]);
                    if (Q8) v[4 * m + st] *= sw[st];
                }
            int idx = 0;
#pragma unroll
            for (int n = P, o = 16; n > 1; n >>= 1, o >>= 1) {
                const bool hi = lane & o;
#pragma unroll
                for (int i = 0; i < n / 2; ++i) {
                    const float send = hi ? v[i] : v[i + n / 2], keep = hi ? v[i + n / 2] : v[i];
                    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
                }
                if (hi) idx += n / 2;
            }
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
            const int m = 4 * g + (idx >> 2), st = idx & 3;
            if ((lane & 1) == 0 && m < M) tw[warp][idx] = xn[((size_t) m * NS + st) * D + d] * (1.f / (1.f + expf(-v[0])));
            __syncwarp();
            if (lane < 4 && 4 * g + lane < M) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) acc += tw[warp][4 * lane + q];
                mixed[(size_t) (4 * g + lane) * D + d] = acc * (1.f / (float) NS);
            }
            __syncwarp();
        }
    }
}
// Combine + next norm for M rows (verify): R[m][s] += 2 sigmoid(li[m][LR + s] * xscale) out[m]; xn = rmsnorm(R[m][s]) gamma[s]
// (gamma null: combine only). Grid M, 1024 threads = NS (4) x 256: thread (s, t) owns float4s t and t + 256 of stream
// s (k_hc_norm's per-thread split, so the sums are bitwise the same).
static __global__ void __launch_bounds__(1024) k_hc_combine_norm(float* __restrict__ R, const float* __restrict__ out, const float* __restrict__ li,
                                                                int LR, int lstride, int nsp, int spstride, float xscale,
                                                                const float* __restrict__ gamma, float* __restrict__ xn, int D, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x, st = threadIdx.x >> 8, t = threadIdx.x & 255, NS = 4;
    float* r = R + ((size_t) m * NS + st) * D;
    float inj = 0.f;
    for (int j = 0; j < nsp; ++j) inj += li[(size_t) j * spstride + (size_t) m * lstride + LR + st];
    const float w = 2.f / (1.f + expf(-(inj * xscale)));
    float4 v[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = 4 * (t + 256 * j);
        const float4 o = *(const float4*) (out + (size_t) m * D + i);
        float4 x = *(const float4*) (r + i);
        x.x += w * o.x; x.y += w * o.y; x.z += w * o.z; x.w += w * o.w;
        *(float4*) (r + i) = x;
        v[j] = x;
        ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    if (!gamma) return;
    // per-stream block_sum over 256 threads (8 warps), as k_hc_norm with 256 threads
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    float tt = lane < 8 ? red[st * 8 + lane] : 0.f;
    tt = warp_sum(tt);
    const float sc = 1.f / sqrtf(tt / (float) D + eps);
    float* o = xn + ((size_t) m * NS + st) * D;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = 4 * (t + 256 * j);
        const float4 g = *(const float4*) (gamma + (size_t) st * D + i);
        *(float4*) (o + i) = make_float4((v[j].x * sc) * g.x, (v[j].y * sc) * g.y, (v[j].z * sc) * g.z, (v[j].w * sc) * g.w);
    }
}
// argmax in one launch: blocks reduce chunks, the last block to finish reduces the block results (ties: lower index)
__device__ __forceinline__ void amax_merge(float& v, int& id, float ov, int oi) { if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; } }
__device__ __forceinline__ void amax_block(float& v, int& id, float* bv, int* bi) {
    for (int o = 16; o; o >>= 1) amax_merge(v, id, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, id, o));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) { bv[w] = v; bi[w] = id; }
    __syncthreads();
    v = lane < nw ? bv[lane] : -INFINITY; id = lane < nw ? bi[lane] : 0x7fffffff;
    for (int o = 16; o; o >>= 1) amax_merge(v, id, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, id, o));
}
// grid AMAX_BLOCKS x 256; part: 2 * AMAX_BLOCKS scratch floats; cnt: one zeroed unsigned (returns to 0)
constexpr int AMAX_BLOCKS = 64;
static __global__ void __launch_bounds__(256) k_argmax2(const float* __restrict__ x, int n, int idx_off, float* out_val, int* out_idx,
                                                     float* part, unsigned* cnt) {
    __shared__ float bv[32]; __shared__ int bi[32]; __shared__ bool last;
    float v = -INFINITY; int id = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { const float xv = x[i]; if (xv > v) { v = xv; id = i; } }
    amax_block(v, id, bv, bi);
    if (threadIdx.x == 0) {
        part[2 * blockIdx.x] = v; ((int*) part)[2 * blockIdx.x + 1] = id;
        __threadfence();
        last = atomicInc(cnt, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    v = -INFINITY; id = 0x7fffffff;
    for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) amax_merge(v, id, *(volatile float*) &part[2 * b], *(volatile int*) &((int*) part)[2 * b + 1]);
    amax_block(v, id, bv, bi);
    if (threadIdx.x == 0) { *out_val = v; *out_idx = id + idx_off; }
}

// ---------------------------------------------------------------- n-gram block (PLE)
// Per token (grid M, 1024 threads): key [NS][D] and value [D] (projections of the gathered rows), hidden R [NS][D].
// gate_s = sigmoid(sgn(c) sqrt(max(|c|, 1e-6))), c = <rms(key_s) kn_s, rms(R_s) qn_s> / sqrt(D); gated_s = value * gate_s;
// G [m][NS][D] = gated, N [m][NS][D] = rms(gated_s) * cn_s (the conv input).
static __global__ void __launch_bounds__(1024) k_ple_gate(const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ R,
                                                  const float* __restrict__ kn, const float* __restrict__ qn, const float* __restrict__ cn,
                                                  float* __restrict__ G, float* __restrict__ N, int D, int NS, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const float* kk = key + (size_t) m * NS * D;
    const float* rr = R + (size_t) m * NS * D;
    const float* vv = value + (size_t) m * D;
    float* g = G + (size_t) m * NS * D;
    float* nn = N + (size_t) m * NS * D;
    for (int s = 0; s < NS; ++s) {
        float sk = 0.f, sr = 0.f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) { const float a = kk[s * D + i], b = rr[s * D + i]; sk += a * a; sr += b * b; }
        sk = block_sum(sk, red);
        sr = block_sum(sr, red);
        const float ck = 1.f / sqrtf(sk / (float) D + eps), cr = 1.f / sqrtf(sr / (float) D + eps);
        float dot = 0.f;
        for (int i = threadIdx.x; i < D; i += blockDim.x)
            dot += ((kk[s * D + i] * ck) * kn[s * D + i]) * ((rr[s * D + i] * cr) * qn[s * D + i]);
        dot = block_sum(dot, red) * (1.f / sqrtf((float) D));
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float sgn = dot > 0.f ? 1.f : dot < 0.f ? -1.f : 0.f;
        const float gate = 1.f / (1.f + expf(-(sgn * mag)));
        float sg = 0.f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = vv[i] * gate; g[s * D + i] = v; sg += v * v; }
        sg = block_sum(sg, red);
        const float cg = 1.f / sqrtf(sg / (float) D + eps);
        for (int i = threadIdx.x; i < D; i += blockDim.x) nn[s * D + i] = (g[s * D + i] * cg) * cn[s * D + i];
        __syncthreads();
    }
}
// depthwise causal conv, kernel KW, dilation DIL over C = NS * D channels, then R += G + silu(conv). Tokens m in order;
// hist [(KW - 1) * DIL][C] holds the inputs of the previous (KW - 1) * DIL positions (oldest first) and is shifted.
// w [C][KW] (ggml [KW, C]). One thread per channel, M tokens sequentially.
static __global__ void k_ple_conv(const float* __restrict__ N, const float* __restrict__ G, float* __restrict__ hist, const float* __restrict__ w,
                           float* __restrict__ R, int C, int KW, int DIL, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int H = (KW - 1) * DIL;
    float h[16];
    for (int j = 0; j < H; ++j) h[j] = hist[(size_t) j * C + c];
    float wk[8];
    for (int k = 0; k < KW; ++k) wk[k] = w[(size_t) c * KW + k];
    for (int m = 0; m < M; ++m) {
        const float xv = N[(size_t) m * C + c];
        // tap k reads (KW - 1 - k) * DIL positions back; position "now" is xv
        float s = wk[KW - 1] * xv;
        for (int k = 0; k < KW - 1; ++k) s = fmaf(wk[k], h[H - (KW - 1 - k) * DIL], s);
        const float o = s / (1.f + expf(-s));
        R[(size_t) m * C + c] += G[(size_t) m * C + c] + o;
        for (int j = 0; j + 1 < H; ++j) h[j] = h[j + 1];
        h[H - 1] = xv;
    }
    for (int j = 0; j < H; ++j) hist[(size_t) j * C + c] = h[j];
}

// ---------------------------------------------------------------- sparse attention indexer (QSA), decode
// Blocks ("pools") of KP = 4 consecutive positions. A pool's key: mean of its members' raw indexer keys, rmsnorm * k_norm,
// rotated (NeoX, first n_rot dims) to the rope position of its first member. A token at p sees the complete pools ending
// at or before p (nvis = (p + 1) / KP); score_b = sum_h relu(q_h . k_b) / sqrt(dim); it attends to the keys of the
// TOPP best pools plus its incomplete block (positions KP nvis .. p). With nvis <= TOPP that is every key (dense).
// prep (one block of 512 threads): q heads normed + rotated -> qn [NH][128]; raw key -> ring[p % KP]; on the last member
// of a pool the pooled key -> pooled[p / KP] (fp16).
struct IdxPrepArgs { const float* iq; const float* ik; const float* qnw; const float* knw; float* qn; float* ring; __half* pooled;
                     const int* pos; const int* rdelta; int nh; int n_rot; float theta_scale; float eps; };
__device__ __forceinline__ float rope_dim(const float* v, int t, int n_rot, float theta_scale, int pr) {
    // NeoX rotation of dim t (< 128) of a 128-dim vector v (smem), position pr
    const int half = n_rot / 2;
    if (t >= n_rot) return v[t];
    const int i = t < half ? t : t - half;
    const float theta = (float) pr * powf(theta_scale, (float) i);
    const float c = cosf(theta), sn = sinf(theta);
    return t < half ? v[i] * c - v[i + half] * sn : v[i] * sn + v[i + half] * c;
}
// the same with M-RoPE positions: rp = (temporal, row, column) of the vector's position, sec = packed rope sections
__device__ __forceinline__ float rope_dim_m(const float* v, int t, int n_rot, float theta_scale, const int* rp, int sec) {
    const int half = n_rot / 2;
    if (t >= n_rot) return v[t];
    const int i = t < half ? t : t - half;
    const float theta = (float) qk::mrope_pos(i, rp[0], rp[1], rp[2], sec) * powf(theta_scale, (float) i);
    const float c = cosf(theta), sn = sinf(theta);
    return t < half ? v[i] * c - v[i + half] * sn : v[i] * sn + v[i + half] * c;
}
static __global__ void __launch_bounds__(512) k_idx_prep(IdxPrepArgs a) {
    __shared__ float qb[4][128], kb[128], red[4][4];
    const int t = threadIdx.x, h = t >> 7, d = t & 127, w = (t & 127) >> 5, lane = t & 31;
    const int p = *a.pos, pr = p + (a.rdelta ? *a.rdelta : 0);
    // q: per head rmsnorm over 128 (4 warps per head)
    float v = h < a.nh ? a.iq[h * 128 + d] : 0.f;
    float ss = warp_sum(v * v);
    if (lane == 0) red[h][w] = ss;
    __syncthreads();
    ss = (red[h][0] + red[h][1]) + (red[h][2] + red[h][3]);
    if (h < a.nh) qb[h][d] = (v * (1.f / sqrtf(ss / 128.f + a.eps))) * a.qnw[d];
    // raw key into the ring
    if (t < 128) a.ring[(p & 3) * 128 + t] = a.ik[t];
    __syncthreads();
    if (h < a.nh) a.qn[h * 128 + d] = rope_dim(qb[h], d, a.n_rot, a.theta_scale, pr);
    if ((p & 3) != 3) return;
    // pool complete: mean, rmsnorm * k_norm, rotate to the first member's position
    float m = 0.f;
    if (t < 128) m = 0.25f * ((a.ring[t] + a.ring[128 + t]) + (a.ring[256 + t] + a.ring[384 + t]));
    float s2 = t < 128 ? warp_sum(m * m) : 0.f;
    __syncthreads();
    if (t < 128 && lane == 0) red[0][w] = s2;
    __syncthreads();
    if (t < 128) {
        s2 = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
        kb[t] = (m * (1.f / sqrtf(s2 / 128.f + a.eps))) * a.knw[t];
    }
    __syncthreads();
    if (t < 128) a.pooled[(size_t) (p >> 2) * 128 + t] = __float2half(rope_dim(kb, t, a.n_rot, a.theta_scale, pr - 3));
}
// scores of the visible pools (only when nvis > topp): one warp per pool, qn in shared memory
// grid (blocks, tokens): token m (blockIdx.y) at *pos + m, its q at qn + m qstride, scores at score + m sstride
static __global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ qn, const __half* __restrict__ pooled, const int* __restrict__ pos,
                                                  float* __restrict__ score, int nh, int topp, int qstride, int sstride, int pos_add = 0) {
    __shared__ float q[4 * 128];
    const int m = blockIdx.y;
    qn += (size_t) m * qstride; score += (size_t) m * sstride;
    const int nvis = ((pos ? *pos : 0) + pos_add + m + 1) >> 2;
    if (nvis <= topp) return;
    for (int i = threadIdx.x; i < nh * 128; i += blockDim.x) q[i] = qn[i];
    __syncthreads();
    // 8 lanes per pool (4 pools a warp): lane j holds the 4-dim partials of "virtual lanes" j + 8 i (i < 4) of the
    // one-warp-per-pool formulation and reduces them in the same xor-tree order (16, 8 in registers; 4, 2, 1 by
    // shuffles inside the 8-lane group): the scores are bitwise those of a warp_sum over 32 lanes.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5, j = lane & 7, grp = lane >> 3;
    const float sc = 1.f / sqrtf(128.f);
    for (int b0 = (blockIdx.x * nw + warp) * 4; b0 < nvis; b0 += gridDim.x * nw * 4) {
        const int b = b0 + grp;
        const bool ok = b < nvis;
        float k[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint2 kr = make_uint2(0u, 0u);
            if (ok) kr = *(const uint2*) (pooled + (size_t) b * 128 + 4 * (j + 8 * i));
            const __half2 k01 = *(const __half2*) &kr.x, k23 = *(const __half2*) &kr.y;
            k[i][0] = __low2float(k01); k[i][1] = __high2float(k01); k[i][2] = __low2float(k23); k[i][3] = __high2float(k23);
        }
        float tot = 0.f;
        for (int h = 0; h < nh; ++h) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* qq = q + h * 128 + 4 * (j + 8 * i);
                float dd = qq[0] * k[i][0];
                dd = fmaf(qq[1], k[i][1], dd); dd = fmaf(qq[2], k[i][2], dd); dd = fmaf(qq[3], k[i][3], dd);
                v[i] = dd;
            }
            // xor 16 (i ^ 2), xor 8 (i ^ 1): lane L and L ^ o both form own + other, a + b == b + a
            float dd = (v[0] + v[2]) + (v[1] + v[3]);
            dd += __shfl_xor_sync(0xffffffffu, dd, 4);
            dd += __shfl_xor_sync(0xffffffffu, dd, 2);
            dd += __shfl_xor_sync(0xffffffffu, dd, 1);
            tot += fmaxf(dd, 0.f);
        }
        if (j == 0 && ok) score[b] = tot * sc;
    }
}
// prefill scores: a block takes 16 tokens (queries staged once, fp32, read as broadcasts) and 256 pools, one per thread:
// the thread streams its pool's 128 key halves from global (L2) and keeps 16 tokens x NH heads of dot products, so each
// key value is converted once for 64 FMAs. score = sum_h relu(q_h . k) / sqrt(128) as k_idx_score (not bitwise: other
// summation order). Tokens m < mg at pos_add + m; pools < nvis(m) only. Grid (pool tiles of 256, token tiles of 16).
template <int NH>
static __global__ void __launch_bounds__(256) k_idx_score_t(const float* __restrict__ qn, const __half* __restrict__ pooled, float* __restrict__ score,
                                                          int topp, int qstride, int sstride, int pos_add, int mg) {
    constexpr int TT = 16;
    __shared__ __align__(16) float qs[TT][NH * 128];
    const int m0 = blockIdx.y * TT, t = threadIdx.x;
    const int mlast = min(mg, m0 + TT) - 1;
    const int nvis_max = (pos_add + mlast + 1) >> 2;
    const int b = blockIdx.x * 256 + t;
    if (nvis_max <= topp || (int) blockIdx.x * 256 >= nvis_max) return;
    for (int i = t * 4; i < TT * NH * 128; i += 256 * 4) {
        const int m = i / (NH * 128), e = i % (NH * 128);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + m < mg) v = *(const float4*) (qn + (size_t) (m0 + m) * qstride + e);
        *(float4*) &qs[m][e] = v;
    }
    __syncthreads();
    if (b >= nvis_max) return;
    float acc[TT][NH];
#pragma unroll
    for (int m = 0; m < TT; ++m)
#pragma unroll
        for (int h = 0; h < NH; ++h) acc[m][h] = 0.f;
    const uint4* kr = (const uint4*) (pooled + (size_t) b * 128);
#pragma unroll 1
    for (int c = 0; c < 16; ++c) {
        const uint4 u = __ldg(kr + c);
        float k[8];
        { const float2 f0 = __half22float2(*(const __half2*) &u.x), f1 = __half22float2(*(const __half2*) &u.y);
          const float2 f2 = __half22float2(*(const __half2*) &u.z), f3 = __half22float2(*(const __half2*) &u.w);
          k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y; k[4] = f2.x; k[5] = f2.y; k[6] = f3.x; k[7] = f3.y; }
#pragma unroll
        for (int m = 0; m < TT; ++m)
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float4 qa = *(const float4*) &qs[m][h * 128 + c * 8], qb = *(const float4*) &qs[m][h * 128 + c * 8 + 4];
                float d = acc[m][h];
                d = fmaf(qa.x, k[0], d); d = fmaf(qa.y, k[1], d); d = fmaf(qa.z, k[2], d); d = fmaf(qa.w, k[3], d);
                d = fmaf(qb.x, k[4], d); d = fmaf(qb.y, k[5], d); d = fmaf(qb.z, k[6], d); d = fmaf(qb.w, k[7], d);
                acc[m][h] = d;
            }
    }
    const float sc = 1.f / sqrtf(128.f);
#pragma unroll
    for (int m = 0; m < TT; ++m) {
        const int mm = m0 + m;
        if (mm >= mg) break;
        const int nv = (pos_add + mm + 1) >> 2;
        if (nv <= topp || b >= nv) continue;
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < NH; ++h) tot += fmaxf(acc[m][h], 0.f);
        score[(size_t) mm * sstride + b] = tot * sc;
    }
}
// key list (one block of 1024): dense (all positions <= p) when nvis <= topp, else the topp best pools (ties: lower
// index first) and the incomplete block. keys [<= topp * 4 + 3], *nkeys.
// grid = tokens: token m (blockIdx.x) at *pos + m, scores at score + m sstride, keys at keys + m kstride, count nkeys[m]
static __global__ void __launch_bounds__(1024) k_idx_select(const float* __restrict__ score, const int* __restrict__ pos, int topp,
                                                    int* __restrict__ keys, int* __restrict__ nkeys, int sstride, int kstride, int pos_add = 0) {
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    __shared__ int warp_cnt[32], s_base, s_eq_base;
    const int t = threadIdx.x;
    score += (size_t) blockIdx.x * sstride; keys += (size_t) blockIdx.x * kstride; nkeys += blockIdx.x;
    const int p = (pos ? *pos : 0) + pos_add + (int) blockIdx.x, nvis = (p + 1) >> 2;
    if (nvis <= topp) {
        for (int i = t; i <= p; i += blockDim.x) keys[i] = i;
        if (t == 0) *nkeys = p + 1;
        return;
    }
    // radix select of the topp-th largest score (scores >= 0: their bits order like unsigned ints)
    unsigned prefix = 0, need = (unsigned) topp;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const unsigned hmask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int b = t; b < nvis; b += blockDim.x) {
            const unsigned u = __float_as_uint(score[b]);
            if ((u & hmask) == (prefix & hmask)) atomicAdd(&hist[(u >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned acc = 0; int dig = 255;
            for (; dig > 0; --dig) { if (acc + hist[dig] >= need) break; acc += hist[dig]; }
            s_prefix = prefix | ((unsigned) dig << shift);
            s_need = need - acc;
        }
        __syncthreads();
        prefix = s_prefix; need = s_need;
        __syncthreads();
    }
    // prefix = threshold bits; take all > thr, and the first `need` == thr in index order
    const unsigned thr = prefix;
    if (t == 0) { s_base = 0; s_eq_base = 0; }
    __syncthreads();
    const int lane = t & 31, w = t >> 5;
    for (int b0 = 0; b0 < nvis; b0 += blockDim.x) {
        const int b = b0 + t;
        const unsigned u = b < nvis ? __float_as_uint(score[b]) : 0u;
        const bool gt = b < nvis && u > thr, eq = b < nvis && u == thr;
        // ranks among equals (block prefix of eq)
        const unsigned eqm = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) warp_cnt[w] = __popc(eqm);
        __syncthreads();
        int eq_before = s_eq_base;
        for (int i = 0; i < w; ++i) eq_before += warp_cnt[i];
        eq_before += __popc(eqm & ((1u << lane) - 1));
        const bool take = gt || (eq && eq_before < (int) need);
        __syncthreads();
        if (t == 0) { int tot = 0; for (int i = 0; i < (int) (blockDim.x >> 5); ++i) tot += warp_cnt[i]; s_eq_base += tot; }
        // compaction of take
        const unsigned tm = __ballot_sync(0xffffffffu, take);
        __syncthreads();
        if (lane == 0) warp_cnt[w] = __popc(tm);
        __syncthreads();
        int before = s_base;
        for (int i = 0; i < w; ++i) before += warp_cnt[i];
        before += __popc(tm & ((1u << lane) - 1));
        if (take) { keys[4 * before] = 4 * b; keys[4 * before + 1] = 4 * b + 1; keys[4 * before + 2] = 4 * b + 2; keys[4 * before + 3] = 4 * b + 3; }
        __syncthreads();
        if (t == 0) { int tot = 0; for (int i = 0; i < (int) (blockDim.x >> 5); ++i) tot += warp_cnt[i]; s_base += tot; }
        __syncthreads();
    }
    // the incomplete block
    const int nsel = s_base;
    const int tail0 = 4 * nvis;
    for (int i = t; tail0 + i <= p; i += blockDim.x) keys[4 * nsel + i] = tail0 + i;
    if (t == 0) *nkeys = 4 * nsel + (p + 1 - tail0);
}

// ---------------------------------------------------------------- indexer top-k, multi-block (decode / verify)
// The same key list as k_idx_select (topp best pools, ties: lower index first, in index order, then the incomplete
// block), over grid (SEL_NB, M) blocks of 256 in five launches: three radix histogram passes (score bits 20-31, 8-19,
// 0-7; the last block of each pass scans the histogram and stores the digit for the next), per-block counts of the
// pools above / at the threshold, and the in-order write (which also clears the histograms for the next use).
constexpr int SEL_NB = 112;
struct SelArgs {
    const float* score; const int* pos; int topp; int* keys; int* nkeys; int sstride; int kstride; int pos_add;
    unsigned* h1; unsigned* h2; unsigned* h3;   // [M][4096], [M][4096], [M][256], zero between uses
    int* cnt;                                   // [M][SEL_NB][2]: pools above / at the threshold per block
    unsigned* thr;                              // [M][4]: digits so far (bits), number still to take, pass counter
};
__device__ __forceinline__ int sel_nvis(const SelArgs& a, int m, int& p) { p = (a.pos ? *a.pos : 0) + a.pos_add + m; return (p + 1) >> 2; }
// digit of a histogram (nbins: 256 or 4096, descending) holding the need-th largest; need -= the counts above it.
// 256 threads, a prefix sum over 256 groups (from the top); sm: 258 unsigned.
__device__ void sel_scan(const unsigned* h, int nbins, unsigned& need, unsigned& dig, unsigned* sm) {
    const int t = threadIdx.x, per = nbins / 256, g0 = (255 - t) * per;
    unsigned own = 0;
    for (int i = 0; i < per; ++i) own += *(volatile const unsigned*) &h[g0 + i];
    sm[t] = own;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const unsigned v = t >= o ? sm[t - o] : 0u;
        __syncthreads();
        sm[t] += v;
        __syncthreads();
    }
    const unsigned incl = sm[t], excl = incl - own;
    if (excl < need && incl >= need) {
        unsigned acc = excl; int bb = g0 + per - 1;
        for (; bb > g0; --bb) { const unsigned hv = *(volatile const unsigned*) &h[bb]; if (acc + hv >= need) break; acc += hv; }
        sm[256] = (unsigned) bb; sm[257] = need - acc;
    }
    __syncthreads();
    dig = sm[256]; need = sm[257];
    __syncthreads();
}
template <int PASS>   // 1, 2, 3: histogram passes
static __global__ void __launch_bounds__(256) k_sel_hist(SelArgs a) {
    __shared__ unsigned sh[4096 + 260];
    __shared__ bool last;
    const int m = blockIdx.y, t = threadIdx.x;
    int p; const int nvis = sel_nvis(a, m, p);
    if (nvis <= a.topp) return;
    const float* sc = a.score + (size_t) m * a.sstride;
    unsigned* st = a.thr + 4 * m;
    const unsigned pre = PASS == 1 ? 0u : st[0];   // digits so far: d1 (pass 2), d1 << 12 | d2 (pass 3)
    const int nb = PASS == 3 ? 256 : 4096;
    for (int i = t; i < nb; i += 256) sh[i] = 0;
    __syncthreads();
    for (int b = blockIdx.x * 256 + t; b < nvis; b += gridDim.x * 256) {
        const unsigned u = __float_as_uint(sc[b]);
        if (PASS == 1) atomicAdd(&sh[u >> 20], 1u);
        else if (PASS == 2) { if ((u >> 20) == pre) atomicAdd(&sh[(u >> 8) & 4095], 1u); }
        else if ((u >> 8) == pre) atomicAdd(&sh[u & 255], 1u);
    }
    __syncthreads();
    unsigned* g = PASS == 1 ? a.h1 + (size_t) m * 4096 : PASS == 2 ? a.h2 + (size_t) m * 4096 : a.h3 + (size_t) m * 256;
    for (int i = t; i < nb; i += 256) if (sh[i]) atomicAdd(&g[i], sh[i]);
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicInc(&st[3], gridDim.x - 1) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    unsigned need = PASS == 1 ? (unsigned) a.topp : st[1], dig;
    sel_scan(g, nb, need, dig, sh + 4096);
    if (t == 0) { st[0] = PASS == 1 ? dig : PASS == 2 ? (pre << 12) | dig : (pre << 8) | dig; st[1] = need; }
}
// block range of pools: contiguous, a multiple of 256
__device__ __forceinline__ void sel_range(int nvis, int& b0, int& b1) {
    const int chunk = ((nvis + gridDim.x - 1) / gridDim.x + 255) & ~255;
    b0 = min(nvis, (int) blockIdx.x * chunk); b1 = min(nvis, b0 + chunk);
}
static __global__ void __launch_bounds__(256) k_sel_count(SelArgs a) {
    __shared__ int wc[2][8];
    const int m = blockIdx.y, t = threadIdx.x;
    int p; const int nvis = sel_nvis(a, m, p);
    if (nvis <= a.topp) return;
    const unsigned thr = a.thr[4 * m];
    const float* sc = a.score + (size_t) m * a.sstride;
    int b0, b1; sel_range(nvis, b0, b1);
    int gt = 0, eq = 0;
    for (int b = b0 + t; b < b1; b += 256) { const unsigned u = __float_as_uint(sc[b]); gt += u > thr; eq += u == thr; }
    for (int o = 16; o; o >>= 1) { gt += __shfl_xor_sync(0xffffffffu, gt, o); eq += __shfl_xor_sync(0xffffffffu, eq, o); }
    if ((t & 31) == 0) { wc[0][t >> 5] = gt; wc[1][t >> 5] = eq; }
    __syncthreads();
    if (t == 0) {
        int G = 0, E = 0;
        for (int i = 0; i < 8; ++i) { G += wc[0][i]; E += wc[1][i]; }
        a.cnt[((size_t) m * gridDim.x + blockIdx.x) * 2] = G; a.cnt[((size_t) m * gridDim.x + blockIdx.x) * 2 + 1] = E;
    }
}
static __global__ void __launch_bounds__(256) k_sel_write(SelArgs a) {
    __shared__ int wc[8], s_sel, s_eq;
    const int m = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    int p; const int nvis = sel_nvis(a, m, p);
    int* keys = a.keys + (size_t) m * a.kstride;
    // clear the histograms for the next use
    for (int i = blockIdx.x * 256 + t; i < 4096; i += gridDim.x * 256) { a.h1[(size_t) m * 4096 + i] = 0; a.h2[(size_t) m * 4096 + i] = 0; }
    if (blockIdx.x == 0) for (int i = t; i < 256; i += 256) a.h3[(size_t) m * 256 + i] = 0;
    if (nvis <= a.topp) {   // dense: every position
        for (int i = blockIdx.x * 256 + t; i <= p; i += gridDim.x * 256) keys[i] = i;
        if (blockIdx.x == 0 && t == 0) a.nkeys[m] = p + 1;
        return;
    }
    const unsigned thr = a.thr[4 * m], need = a.thr[4 * m + 1];
    if (t == 0) {
        int gb = 0, eb = 0;
        for (int j = 0; j < (int) blockIdx.x; ++j) { gb += a.cnt[((size_t) m * gridDim.x + j) * 2]; eb += a.cnt[((size_t) m * gridDim.x + j) * 2 + 1]; }
        s_sel = gb + min(eb, (int) need); s_eq = eb;
    }
    __syncthreads();
    const float* sc = a.score + (size_t) m * a.sstride;
    int b0, b1; sel_range(nvis, b0, b1);
    for (int base = b0; base < b1; base += 256) {
        const int b = base + t;
        const unsigned u = b < b1 ? __float_as_uint(sc[b]) : 0u;
        const bool gt = b < b1 && u > thr, eq = b < b1 && u == thr;
        const unsigned em = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wc[w] = __popc(em);
        __syncthreads();
        int eqr = s_eq;
        for (int i = 0; i < w; ++i) eqr += wc[i];
        eqr += __popc(em & ((1u << lane) - 1));
        const bool take = gt || (eq && eqr < (int) need);
        __syncthreads();
        if (t == 0) { int tot = 0; for (int i = 0; i < 8; ++i) tot += wc[i]; s_eq += tot; }
        const unsigned tm = __ballot_sync(0xffffffffu, take);
        __syncthreads();
        if (lane == 0) wc[w] = __popc(tm);
        __syncthreads();
        int before = s_sel;
        for (int i = 0; i < w; ++i) before += wc[i];
        before += __popc(tm & ((1u << lane) - 1));
        if (take) { keys[4 * before] = 4 * b; keys[4 * before + 1] = 4 * b + 1; keys[4 * before + 2] = 4 * b + 2; keys[4 * before + 3] = 4 * b + 3; }
        __syncthreads();
        if (t == 0) { int tot = 0; for (int i = 0; i < 8; ++i) tot += wc[i]; s_sel += tot; }
        __syncthreads();
    }
    if (blockIdx.x == 0) {   // the incomplete block after the topp pools
        const int tail0 = 4 * nvis;
        for (int i = t; tail0 + i <= p; i += 256) keys[4 * a.topp + i] = tail0 + i;
        if (t == 0) a.nkeys[m] = 4 * a.topp + (p + 1 - tail0);
    }
}

// ---------------------------------------------------------------- MTP input
// Hn[m][s] = rmsnorm(h_m stream s) * hnorm[s], h_m = (m == 0 ? h0 : Hrows + (m - 1) NS D). grid (M, NS), 256 threads
static __global__ void __launch_bounds__(256) k_mtp_hn(const float* __restrict__ h0, const float* __restrict__ Hrows, const float* __restrict__ hnw,
                                                     float* __restrict__ out, int D, int NS, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x, st = blockIdx.y;
    const float* h = (m == 0 ? h0 : Hrows + (size_t) (m - 1) * NS * D) + (size_t) st * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += h[i] * h[i];
    ss = block_sum(ss, red);
    const float sc = 1.f / sqrtf(ss / (float) D + eps);
    float* o = out + ((size_t) m * NS + st) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = (h[i] * sc) * hnw[(size_t) st * D + i];
}
// out[m] = rmsnorm(x[m]) * w, grid M, 256 threads
static __global__ void __launch_bounds__(256) k_rows_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int D, float eps) {
    __shared__ float red[32];
    const float* r = x + (size_t) blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += r[i] * r[i];
    ss = block_sum(ss, red);
    const float sc = 1.f / sqrtf(ss / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[(size_t) blockIdx.x * D + i] = (r[i] * sc) * w[i];
}
// R[m][s][d] = EP[m][d] + HP[m][s][d]
static __global__ void k_mtp_res(const float* __restrict__ ep, const float* __restrict__ hp, float* __restrict__ R, int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * NS * D) return;
    R[i] = ep[(size_t) (i / (NS * D)) * D + i % D] + hp[i];
}
// indexer ring after a commit: the raw keys of positions pos0 .. pos0 + n - 1 in order (one block, 128 threads)
static __global__ void k_idx_ring_rows(const float* __restrict__ rows, float* __restrict__ ring, int pos0, int n) {
    for (int p = pos0; p < pos0 + n; ++p) ring[(p & 3) * 128 + threadIdx.x] = rows[(size_t) (p - pos0) * 128 + threadIdx.x];
}

// ---------------------------------------------------------------- embedding (a raw ggml row) -> x [D]
// ET: the ggml type of the table: 12 Q4_K (256 per block), 20 IQ4_NL / 8 Q8_0 (32 per block). Token t < 0: image row -t - 1.
__constant__ int8_t c_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
template <int ET>
static __global__ void __launch_bounds__(256) k_embed(const uint8_t* __restrict__ emb, const int32_t* __restrict__ tok, int D, float* __restrict__ x,
                                                  const float* __restrict__ img, int M) {
    const int m = blockIdx.x;
    const int t = tok[m];
    float* xo = x + (size_t) m * D;
    if (t < 0) { const float* r = img + (size_t) (-t - 1) * D; for (int i = threadIdx.x; i < D; i += blockDim.x) xo[i] = r[i]; return; }
    if (ET == 12) {
        const int nb = D / 256;
        const uint8_t* row = emb + (size_t) t * nb * 144;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* B = row + (size_t) b * 144;
            const float d = __half2float(*(const __half*) B), dmin = __half2float(*(const __half*) (B + 2));
            const int y = threadIdx.x, j = y / 32, l = y % 32, p = j / 2;
            float s, mn;
            q4k_scale_min(B + 4, j, s, mn);
            const uint8_t q = B[16 + 32 * p + l];
            const int v = j & 1 ? q >> 4 : q & 15;
            xo[b * 256 + y] = d * s * (float) v - dmin * mn;
        }
    } else {
        constexpr int BB = ET == 20 ? 18 : 34;
        const uint8_t* row = emb + (size_t) t * (D / 32) * BB;
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const uint8_t* B = row + (size_t) (i / 32) * BB;
            const float d = __half2float(*(const __half*) B);
            const int j = i % 32;
            if (ET == 20) { const uint8_t q = B[2 + (j & 15)]; xo[i] = d * (float) c_iq4nl[j < 16 ? q & 15 : q >> 4]; }
            else xo[i] = d * (float) (int8_t) B[2 + j];
        }
    }
}

}  // namespace q4k
}  // namespace duet
