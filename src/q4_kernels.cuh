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

enum WFmt : int { WF_Q4K = 0, WF_Q6K = 1, WF_Q8_0 = 2, WF_BF16 = 3, WF_F32 = 4, WF_Q5K = 5 };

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
        const uint8_t* qh = B + 16 + o;
        const uint8_t* qs = B + 48 + 32 * p + o;
        float lo[8], hi[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int h = qh[k];
            lo[k] = (float) ((qs[k] & 15) | (((h >> (2 * p)) & 1) << 4));
            hi[k] = (float) ((qs[k] >> 4) | (((h >> (2 * p + 1)) & 1) << 4));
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
    if (FMT == WF_BF16) return row_bf16(row, K, xs, lane);
    return row_f32(row, K, xs, lane);
}
__host__ __device__ inline size_t wf_row_bytes(int fmt, int K) {
    switch (fmt) {
        case WF_Q4K: return (size_t) K / 256 * 144;
        case WF_Q5K: return (size_t) K / 256 * 176;
        case WF_Q6K: return (size_t) K / 256 * 210;
        case WF_Q8_0: return (size_t) K / 32 * 34;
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
};
template <int FMT>
__global__ void __launch_bounds__(256) k_gv(GV a) {
    extern __shared__ __align__(16) float xsh[];
    const int slot = blockIdx.y, m = blockIdx.z;
    const float* x = a.x + (size_t) m * a.xs_m + (size_t) slot * a.xs_slot;
    for (int i = threadIdx.x * 4; i < a.K; i += blockDim.x * 4) *(float4*) (xsh + i) = *(const float4*) (x + i);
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

// ---------------------------------------------------------------- MoE router: softmax over E, top k, renormalised
// one block of 256 threads per token (E == 256). logits [M][E] -> sel [M][k], w [M][k]; shared-expert gate:
// sg[m] = sigmoid(sgl[m]).
__global__ void __launch_bounds__(256) k_route(const float* __restrict__ logits, int E, int k, int* __restrict__ sel,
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
__global__ void k_moe_act(const float* __restrict__ gu, float* __restrict__ h, int F, int k, int nslot, const float* __restrict__ w,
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
__global__ void k_slot_sum(const float* __restrict__ y, float* __restrict__ out, int D, int nslot, int M) {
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
__global__ void __launch_bounds__(1024) k_hc_norm(const float* __restrict__ R, const float* __restrict__ gamma, float* __restrict__ xn,
                                                 int D, int NS, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const float* r = R + (size_t) m * NS * D;
    float* o = xn + (size_t) m * NS * D;
    for (int s = 0; s < NS; ++s) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = r[s * D + i]; ss += v * v; }
        ss = block_sum(ss, red);
        const float sc = 1.f / sqrtf(ss / (float) D + eps);
        for (int i = threadIdx.x; i < D; i += blockDim.x) o[s * D + i] = (r[s * D + i] * sc) * gamma[s * D + i];
        __syncthreads();
    }
}
// lo = silu(li[0..LR) / NS) (in place); inject logits li[LR .. LR + NS) / NS stay in li. li [M][LR + NS] (or LR when no injection)
__global__ void k_hc_lo(float* __restrict__ li, int LR, int stride, int NS, int M, bool inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per = LR + (inject ? NS : 0);
    if (i >= M * per) return;
    const int m = i / per, j = i % per;
    float* p = li + (size_t) m * stride + j;
    const float v = *p * (1.f / (float) NS);
    *p = j < LR ? v / (1.f + expf(-v)) : v;
}
// mixed[m][d] = mean_s xn[m][s][d] * sigmoid(gate[m][s][d])
__global__ void k_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out, int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * D) return;
    const int m = i / D, d = i % D;
    float acc = 0.f;
    for (int s = 0; s < NS; ++s) {
        const size_t e = ((size_t) m * NS + s) * D + d;
        acc += xn[e] * (1.f / (1.f + expf(-gate[e])));
    }
    out[i] = acc * (1.f / (float) NS);
}
// R[m][s][d] += 2 sigmoid(inj[m][s]) * out[m][d] (inj at li + m * stride + LR)
__global__ void k_hc_combine(float* __restrict__ R, const float* __restrict__ out, const float* __restrict__ li, int LR, int stride,
                             int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * NS * D) return;
    const int m = i / (NS * D), s = (i / D) % NS, d = i % D;
    const float w = 2.f / (1.f + expf(-li[(size_t) m * stride + LR + s]));
    R[i] += w * out[(size_t) m * D + d];
}
// R[m][s][:] = x[m][:] for all streams (the token embedding)
__global__ void k_hc_init(const float* __restrict__ x, float* __restrict__ R, int D, int NS, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * NS * D) return;
    const int m = i / (NS * D), d = i % D;
    R[i] = x[(size_t) m * D + d];
}
// y = a + b (n floats)
__global__ void k_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// ---------------------------------------------------------------- n-gram block (PLE)
// Per token (grid M, 1024 threads): key [NS][D] and value [D] (projections of the gathered rows), hidden R [NS][D].
// gate_s = sigmoid(sgn(c) sqrt(max(|c|, 1e-6))), c = <rms(key_s) kn_s, rms(R_s) qn_s> / sqrt(D); gated_s = value * gate_s;
// G [m][NS][D] = gated, N [m][NS][D] = rms(gated_s) * cn_s (the conv input).
__global__ void __launch_bounds__(1024) k_ple_gate(const float* __restrict__ key, const float* __restrict__ value, const float* __restrict__ R,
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
__global__ void k_ple_conv(const float* __restrict__ N, const float* __restrict__ G, float* __restrict__ hist, const float* __restrict__ w,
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

// ---------------------------------------------------------------- embedding (raw Q4_K row) -> x [D]
__global__ void __launch_bounds__(256) k_embed_q4k(const uint8_t* __restrict__ emb, const int32_t* __restrict__ tok, int D, float* __restrict__ x,
                                                  const float* __restrict__ img, int M) {
    const int m = blockIdx.x;
    const int t = tok[m];
    float* xo = x + (size_t) m * D;
    if (t < 0) { const float* r = img + (size_t) (-t - 1) * D; for (int i = threadIdx.x; i < D; i += blockDim.x) xo[i] = r[i]; return; }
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
}

}  // namespace q4k
}  // namespace duet
