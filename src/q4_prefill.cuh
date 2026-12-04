// q4_prefill.cuh - Qwen4 MoE prefill kernels (sm_60, fp32 math): tiled GEMM over raw ggml rows (dequantised per
// 32-column sub-block into shared memory), optionally grouped by expert, and the MoE token grouping.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

#include "q4_kernels.cuh"

namespace duet {
namespace q4k {

// 16 consecutive weights [16 h, 16 h + 16) of the 32-column sub-block `sb` (global column 32 sb) of a row -> out
template <int FMT>
__device__ __forceinline__ void deq16(const uint8_t* __restrict__ row, int sb, int h, float* out, int K) {
    if (FMT == WF_Q4R) {   // qs of block b at b * 128, its header at (K / 256) * 128 + b * 16
        const int b = sb >> 3, j = sb & 7, p = j >> 1;
        const uint8_t* H = row + (size_t) (K / 256) * 128 + (size_t) b * 16;
        const float d = __half2float(*(const __half*) H), dmin = __half2float(*(const __half*) (H + 2));
        float sc, m;
        q4k_scale_min(H + 4, j, sc, m);
        const float ds = d * sc, dm = dmin * m;
        const uint8_t* q = row + (size_t) b * 128 + 32 * p + 16 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = ds * (float) ((j & 1) ? q[i] >> 4 : q[i] & 15) - dm;
    } else if (FMT == WF_P3) {   // chunk sb: half h = words (A.x, A.y, A.z) or (A.w, B.x, B.y), sub-scale S byte h
        const int nch = K / 32;
        const uint32_t* A = (const uint32_t*) (row + (size_t) sb * 16);
        const uint32_t* B = (const uint32_t*) (row + (size_t) nch * 16 + (size_t) sb * 8);
        const uint32_t wa = h ? A[3] : A[0], wb = h ? B[0] : A[1], wc = h ? B[1] : A[2];
        const unsigned short S = *(const unsigned short*) (row + (size_t) nch * 24 + (size_t) sb * 2);
        const float d = *(const float*) (row + (size_t) nch * 26 + (size_t) (sb >> 3) * 4) * (float) (int8_t) (h ? S >> 8 : S & 0xFF);
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            out[k] = d * (float) ((int) ((wa >> (6 * k)) & 63) - 32);
            out[5 + k] = d * (float) ((int) ((wb >> (6 * k)) & 63) - 32);
            out[10 + k] = d * (float) ((int) ((wc >> (6 * k)) & 63) - 32);
        }
        out[15] = d * (float) ((int) ((wa >> 30) | ((wb >> 30) << 2) | ((wc >> 30) << 4)) - 32);
    } else if (FMT == WF_Q4K || FMT == WF_Q5K) {
        const int b = sb >> 3, j = sb & 7, p = j >> 1;
        const uint8_t* B = row + (size_t) b * (FMT == WF_Q4K ? 144 : 176);
        const float d = __half2float(*(const __half*) B), dmin = __half2float(*(const __half*) (B + 2));
        float s, m;
        q4k_scale_min(B + 4, j, s, m);
        const float ds = d * s, dm = dmin * m;
        if (FMT == WF_Q4K) {
            const uint8_t* q = B + 16 + 32 * p + 16 * h;
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i] = ds * (float) ((j & 1) ? q[i] >> 4 : q[i] & 15) - dm;
        } else {
            const uint8_t* qh = B + 16 + 16 * h;
            const uint8_t* q = B + 48 + 32 * p + 16 * h;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int v = ((j & 1) ? q[i] >> 4 : q[i] & 15) | (((qh[i] >> j) & 1) << 4);
                out[i] = ds * (float) v - dm;
            }
        }
    } else if (FMT == WF_Q6K) {
        const int b = sb >> 3, j = sb & 7;
        const uint8_t* B = row + (size_t) b * 210;
        const float d = __half2float(*(const __half*) (B + 208));
        const int n = j >> 2, quad = j & 3;
        const uint8_t* ql = B + 64 * n + 32 * (quad & 1);
        const uint8_t* qh = B + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (B + 192);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int l = 16 * h + i;
            const int q = ((ql[l] >> (4 * (quad >> 1))) & 15) | (((qh[l] >> (2 * quad)) & 3) << 4);
            out[i] = d * (float) sc[8 * n + l / 16 + 2 * quad] * (float) (q - 32);
        }
    } else if (FMT == WF_Q8_0) {
        const uint8_t* B = row + (size_t) sb * 34;
        const float d = __half2float(*(const __half*) B);
        const int8_t* q = (const int8_t*) (B + 2 + 16 * h);
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = d * (float) q[i];
    } else if (FMT == WF_BF16) {
        const uint16_t* r = (const uint16_t*) row + 32 * sb + 16 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = bf(r[i]);
    } else {
        const float* r = (const float*) row + 32 * sb + 16 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = r[i];
    }
}

// Y[out(i)][n] = sum_k X[in(i)][k] W[n][k], rows i of a tile of BM, columns n of a tile of BN (256 threads: 16 x 16,
// TM = BM / 16 rows x TN = BN / 16 columns each). Grouped (tiles != null): blockIdx.y indexes tiles[] = (expert,
// first entry); entries list[off[e] + i] (pair ids) give out(i) = pair and in(i) = pair / in_div; W of expert e at
// W + e mstride. Dense: in(i) = out(i) = blockIdx.y BM + i < M. accumulate: Y += instead of Y =.
struct GA {
    const uint8_t* W; size_t mstride; size_t rb; int N; int K;
    const float* X; int ldx; float* Y; int ldy; int M;
    const int2* tiles; const int* ntiles; const int* off; const int* list; int in_div;
    int accumulate;
    int ksplit; size_t zstride;   // split K (ksplit > 1): blockIdx.z covers K / ksplit columns, output at Y + z zstride
};
template <int FMT, int BM, int BN>
static __global__ void __launch_bounds__(256) k_gemm(GA a) {
    constexpr int TM = BM / 16, TN = BN / 16, BK = 32;
    __shared__ __align__(16) float Xs[BK][BM + 4];
    __shared__ __align__(16) float Ws[BK][BN + 4];
    __shared__ int in_r[BM], out_r[BM];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int n0 = blockIdx.x * BN;
    const uint8_t* W = a.W;
    int nrow;
    if (a.tiles) {
        if ((int) blockIdx.y >= *a.ntiles) return;
        const int2 tl = a.tiles[blockIdx.y];
        const int e = tl.x, st = tl.y;
        const int cnt = a.off[e + 1] - a.off[e];
        nrow = min(BM, cnt - st);
        W += (size_t) e * a.mstride;
        if (t < BM) {
            const int pr = t < nrow ? a.list[a.off[e] + st + t] : -1;
            out_r[t] = pr; in_r[t] = pr >= 0 ? pr / a.in_div : -1;
        }
    } else {
        const int m0 = blockIdx.y * BM;
        nrow = min(BM, a.M - m0);
        if (t < BM) { in_r[t] = t < nrow ? m0 + t : -1; out_r[t] = in_r[t]; }
    }
    __syncthreads();
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
    const int ks = a.ksplit > 1 ? a.ksplit : 1;
    const int nsb_all = a.K / 32, per = nsb_all / ks;
    const int sb0 = blockIdx.z * per, nsb = sb0 + per;
    float* Yz = a.Y + (size_t) blockIdx.z * a.zstride;
    for (int sb = sb0; sb < nsb; ++sb) {
        // X tile: BM rows x 32 columns (transposed into Xs[k][m])
        for (int i = t; i < BM * 8; i += 256) {
            const int r = i >> 3, c4 = (i & 7) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (in_r[r] >= 0) v = *(const float4*) (a.X + (size_t) in_r[r] * a.ldx + sb * 32 + c4);
            Xs[c4][r] = v.x; Xs[c4 + 1][r] = v.y; Xs[c4 + 2][r] = v.z; Xs[c4 + 3][r] = v.w;
        }
        // W tile: BN rows x 32 columns, 16 weights per (row, half)
        for (int i = t; i < BN * 2; i += 256) {
            const int r = i >> 1, h = i & 1;
            float w16[16];
            if (n0 + r < a.N) deq16<FMT>(W + (size_t) (n0 + r) * a.rb, sb, h, w16, a.K);
            else {
#pragma unroll
                for (int k = 0; k < 16; ++k) w16[k] = 0.f;
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) Ws[16 * h + k][r] = w16[k];
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            float xv[TM], wv[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = Xs[k][ty * TM + i];
#pragma unroll
            for (int j = 0; j < TN; j += 4) { const float4 w4 = *(const float4*) &Ws[k][tx * TN + j]; wv[j] = w4.x; wv[j + 1] = w4.y; wv[j + 2] = w4.z; wv[j + 3] = w4.w; }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty * TM + i;
        if (r >= nrow) continue;
        float* y = Yz + (size_t) out_r[r] * a.ldy + n0 + tx * TN;
#pragma unroll
        for (int j = 0; j < TN; ++j)
            if (n0 + tx * TN + j < a.N) { if (a.accumulate) y[j] += acc[i][j]; else y[j] = acc[i][j]; }
    }
}

// v2: same contract, BM = 64 rows (TM = 4), BN = 128 columns (TN = 8, as two float4 groups 64 apart), K steps of 16
// (half sub-blocks), two shared-memory stages: the next step's X and dequantised W are produced while the current one
// is multiplied.
template <int FMT, int BM>
static __global__ void __launch_bounds__(256, 2) k_gemm2(GA a) {
    constexpr int BN = 128, TM = BM / 16, BK = 16;
    __shared__ __align__(16) float Xs[2][BM][BK + 1];
    __shared__ __align__(16) float Ws[2][BK][BN + 4];
    __shared__ int in_r[BM], out_r[BM];
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int n0 = blockIdx.x * BN;
    const uint8_t* W = a.W;
    int nrow;
    if (a.tiles) {
        if ((int) blockIdx.y >= *a.ntiles) return;
        const int2 tl = a.tiles[blockIdx.y];
        const int e = tl.x, st = tl.y;
        const int cnt = a.off[e + 1] - a.off[e];
        nrow = min(BM, cnt - st);
        W += (size_t) e * a.mstride;
        if (t < BM) {
            const int pr = t < nrow ? a.list[a.off[e] + st + t] : -1;
            out_r[t] = pr; in_r[t] = pr >= 0 ? pr / a.in_div : -1;
        }
    } else {
        const int m0 = blockIdx.y * BM;
        nrow = min(BM, a.M - m0);
        if (t < BM) { in_r[t] = t < nrow ? m0 + t : -1; out_r[t] = in_r[t]; }
    }
    __syncthreads();
    // loader roles: threads 0..127 dequantise W row t (16 weights of the step), threads 128..255 load X (BM x 16)
    const int wr = t & 127;
    const bool wok = n0 + wr < a.N;
    const uint8_t* wrow = W + (size_t) (wok ? n0 + wr : 0) * a.rb;
    auto load = [&](int st, int buf) {   // step st: columns [16 st, 16 st + 16) = half (st & 1) of sub-block st / 2
        if (t < 128) {
            float w16[16];
            if (wok) deq16<FMT>(wrow, st >> 1, st & 1, w16, a.K);
            else {
#pragma unroll
                for (int k = 0; k < 16; ++k) w16[k] = 0.f;
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) Ws[buf][k][wr] = w16[k];
        } else {
            for (int i = t - 128; i < BM * 4; i += 128) {
                const int r = i >> 2, c4 = (i & 3) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (in_r[r] >= 0) v = *(const float4*) (a.X + (size_t) in_r[r] * a.ldx + st * 16 + c4);
                float* d = &Xs[buf][r][c4];
                d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
            }
        }
    };
    float acc[TM][8];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    const int nst = a.K / 16;
    load(0, 0);
    __syncthreads();
    for (int st = 0; st < nst; ++st) {
        const int buf = st & 1;
        if (st + 1 < nst) load(st + 1, buf ^ 1);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float xv[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) xv[i] = Xs[buf][ty * TM + i][k];
            const float4 w0 = *(const float4*) &Ws[buf][k][tx * 4], w1 = *(const float4*) &Ws[buf][k][64 + tx * 4];
            const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = ty * TM + i;
        if (r >= nrow) continue;
        float* y = a.Y + (size_t) out_r[r] * a.ldy;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < a.N) { if (a.accumulate) y[n] += acc[i][j]; else y[n] = acc[i][j]; }
        }
    }
}

// sum of split-K partials: y[i] = sum_z part[z zs + i] over the M x N output (ld ldy)
static __global__ void k_sum_splits(const float* __restrict__ part, float* __restrict__ y, int M, int N, int ldy, int ks, size_t zs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    const size_t o = (size_t) (i / N) * ldy + i % N;
    float acc = 0.f;
    for (int z = 0; z < ks; ++z) acc += part[z * zs + o];
    y[o] = acc;
}

// ---------------------------------------------------------------- MoE grouping
// counts per expert of the (token, slot) pairs sel[M][k]
static __global__ void k_moe_count(const int* __restrict__ sel, int n, int* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&cnt[sel[i]], 1);
}
// offsets, cursors, and the tile table (one block of 256 threads, E <= 256)
static __global__ void k_moe_scan(const int* __restrict__ cnt, int E, int BM, int* __restrict__ off, int* __restrict__ cur, int2* __restrict__ tiles,
                           int* __restrict__ ntiles) {
    __shared__ int c[256], tl[256];
    const int t = threadIdx.x;
    c[t] = t < E ? cnt[t] : 0;
    tl[t] = (c[t] + BM - 1) / BM;
    __syncthreads();
    if (t == 0) {
        int o = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = o; cur[e] = o;
            for (int s = 0; s < c[e]; s += BM) tiles[nt++] = make_int2(e, s);
            o += c[e];
        }
        off[E] = o; *ntiles = nt;
    }
}
static __global__ void k_moe_scatter(const int* __restrict__ sel, int n, int* __restrict__ cur, int* __restrict__ list) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) list[atomicAdd(&cur[sel[i]], 1)] = i;
}
// pair activations: GU[pair][2F] -> H[pair][F] = silu(g) u w[pair]; n pairs. w null: weight wtok[pair] (shared expert)
static __global__ void k_pair_act(const float* __restrict__ gu, float* __restrict__ h, int F, int n, const float* __restrict__ w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * F) return;
    const int p = i / F, f = i % F;
    const float g = gu[(size_t) p * 2 * F + f], u = gu[(size_t) p * 2 * F + F + f];
    h[i] = (g / (1.f + expf(-g))) * u * w[p];
}
// P[m][d] = sum_j YE[m k + j][d] + YS[m][d]
static __global__ void k_moe_sum(const float* __restrict__ ye, const float* __restrict__ ys, float* __restrict__ out, int D, int k, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * D) return;
    const int m = i / D, d = i % D;
    float acc = 0.f;
    for (int j = 0; j < k; ++j) acc += ye[((size_t) m * k + j) * D + d];
    out[i] = acc + ys[i];
}
// out = a + b
static __global__ void k_add_m(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ---------------------------------------------------------------- indexer over a chunk
// q heads (normed, rotated) per token: grid M, 512 threads. IQ [M][nh][128] -> QN
// rpos (optional): M-RoPE positions of the chunk's rows [M][3] (sections rsec) instead of pos0 + m + *rdelta
static __global__ void __launch_bounds__(512) k_idx_q_m(const float* __restrict__ iq, const float* __restrict__ qnw, float* __restrict__ qn, int nh, int pos0,
                                                const int* __restrict__ rdelta, int n_rot, float theta_scale, float eps, const int* pos_dev = nullptr,
                                                const int* __restrict__ rpos = nullptr, int rsec = 0) {
    __shared__ float qb[4][128], red[4][4];
    const int m = blockIdx.x, t = threadIdx.x, h = t >> 7, d = t & 127, w = d >> 5, lane = t & 31;
    const int pr = pos0 + (pos_dev ? *pos_dev : 0) + m + (rdelta ? *rdelta : 0);
    const float v = h < nh ? iq[((size_t) m * nh + h) * 128 + d] : 0.f;
    float ss = warp_sum(v * v);
    if (lane == 0) red[h][w] = ss;
    __syncthreads();
    ss = (red[h][0] + red[h][1]) + (red[h][2] + red[h][3]);
    if (h < nh) qb[h][d] = (v * (1.f / sqrtf(ss / 128.f + eps))) * qnw[d];
    __syncthreads();
    if (h < nh) qn[((size_t) m * nh + h) * 128 + d] = rpos ? rope_dim_m(qb[h], d, n_rot, theta_scale, rpos + 3 * m, rsec)
                                                          : rope_dim(qb[h], d, n_rot, theta_scale, pr);
}
// pools completed by the chunk (positions pos0 .. pos0 + M - 1): grid = number of such pools, 128 threads. Members before
// pos0 come from the ring (raw keys of the previous incomplete block, slot p % 4), the others from IK [M][128].
static __global__ void __launch_bounds__(128) k_idx_pool_m(const float* __restrict__ ik, const float* __restrict__ ring, const float* __restrict__ knw,
                                                   __half* __restrict__ pooled, int pos0, int M, const int* __restrict__ rdelta, int n_rot,
                                                   float theta_scale, float eps, const int* pos_dev = nullptr,
                                                   const int* __restrict__ rpos_all = nullptr, int rsec = 0) {   // rpos_all: [ctx][3]
    __shared__ float kb[128], red[4];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    if (pos_dev) pos0 += *pos_dev;
    const int b = (pos0 >> 2) + blockIdx.x;   // pools with 4 b + 3 >= pos0
    if (4 * b + 3 >= pos0 + M) return;        // (a grid sized for the largest count)
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = 4 * b + j;
        m += p < pos0 ? ring[(p & 3) * 128 + t] : ik[(size_t) (p - pos0) * 128 + t];
    }
    m *= 0.25f;
    const float s2 = warp_sum(m * m);
    if (lane == 0) red[w] = s2;
    __syncthreads();
    const float ss = (red[0] + red[1]) + (red[2] + red[3]);
    kb[t] = (m * (1.f / sqrtf(ss / 128.f + eps))) * knw[t];
    __syncthreads();
    // rotated at the position of the pool's first member (M-RoPE: its table row)
    const int pr = 4 * b + (rdelta ? *rdelta : 0);
    pooled[(size_t) b * 128 + t] = __float2half(rpos_all ? rope_dim_m(kb, t, n_rot, theta_scale, rpos_all + (size_t) 3 * 4 * b, rsec)
                                                         : rope_dim(kb, t, n_rot, theta_scale, pr));
}
// ring <- raw keys of the chunk's trailing incomplete block (one block, 128 threads)
static __global__ void k_idx_ring_m(const float* __restrict__ ik, float* __restrict__ ring, int pos0, int M, const int* pos_dev = nullptr) {
    if (pos_dev) pos0 += *pos_dev;
    const int end = pos0 + M, t = threadIdx.x;
    for (int p = (end >> 2) << 2; p < end; ++p) if (p >= pos0) ring[(p & 3) * 128 + t] = ik[(size_t) (p - pos0) * 128 + t];
}

}  // namespace q4k
}  // namespace duet
