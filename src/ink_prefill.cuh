// ink_prefill.cuh - batched (M tokens) kernels for Inkling-2-Mini prefill on sm_60. fp32 math throughout; weights are
// decoded on the fly (bf16 trunk, SF4/MX8 experts) exactly as in the decode path.
#pragma once
#include <cuda_fp16.h>
#include "ink_kernels.cuh"

namespace duet {
namespace k {

// ---------------------------------------------------------------- SGEMM  C[M][N] = A[M][K] . B[N][K]^T
// A fp32 (lda), B bf16 (BT=0) or fp32 (BT=1) row-major with ldb; K % 16 == 0. Tile 64x128x16, 256 threads, 4x8 per
// thread (columns tx*4.. and 64+tx*4..), register prefetch + double-buffered shared tiles.
constexpr int GM_BM = 64, GM_BN = 128, GM_BK = 16;
template <int BT>
__device__ __forceinline__ void sgemm_tile(const float* __restrict__ A, int lda, const void* __restrict__ Bv, int ldb,
                                           float* __restrict__ C, int ldc, int M, int N, int K, int mt, int nt, int kz, int nz,
                                           float (*As)[GM_BK][GM_BM + 4], float (*Bs)[GM_BK][GM_BN + 4]) {
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int m0 = mt * GM_BM, n0 = nt * GM_BN;
    const int ar = t >> 2, ak = (t & 3) * 4;
    const int br = t >> 1, bk = (t & 1) * 8;
    const bool aok = m0 + ar < M, bok = n0 + br < N;
    // split-K: z-th slice of K, partial results to C + z * M * ldc
    const int kspan = K / nz, kofs = kz * kspan;
    K = kspan;
    C += (size_t) kz * M * ldc;
    const float* Ap = A + (size_t) (m0 + ar) * lda + ak + kofs;
    float4 ra; float rb[8];
    auto load = [&](int k0) {
        ra = aok ? *(const float4*) (Ap + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (BT == 0) {
            const uint16_t* Bp = (const uint16_t*) Bv + (size_t) (n0 + br) * ldb + bk + kofs + k0;
            uint4 u = bok ? __ldg((const uint4*) Bp) : make_uint4(0, 0, 0, 0);
            rb[0] = bf16f(u.x & 0xffff); rb[1] = bf16f(u.x >> 16); rb[2] = bf16f(u.y & 0xffff); rb[3] = bf16f(u.y >> 16);
            rb[4] = bf16f(u.z & 0xffff); rb[5] = bf16f(u.z >> 16); rb[6] = bf16f(u.w & 0xffff); rb[7] = bf16f(u.w >> 16);
        } else {
            const float* Bp = (const float*) Bv + (size_t) (n0 + br) * ldb + bk + kofs + k0;
            float4 u0 = bok ? __ldg((const float4*) Bp) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 u1 = bok ? __ldg((const float4*) Bp + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
            rb[0] = u0.x; rb[1] = u0.y; rb[2] = u0.z; rb[3] = u0.w; rb[4] = u1.x; rb[5] = u1.y; rb[6] = u1.z; rb[7] = u1.w;
        }
    };
    auto store = [&](int b) {
        As[b][ak + 0][ar] = ra.x; As[b][ak + 1][ar] = ra.y; As[b][ak + 2][ar] = ra.z; As[b][ak + 3][ar] = ra.w;
#pragma unroll
        for (int i = 0; i < 8; ++i) Bs[b][bk + i][br] = rb[i];
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        const bool more = k0 + GM_BK < K;
        if (more) load(k0 + GM_BK);
#pragma unroll
        for (int kk = 0; kk < GM_BK; ++kk) {
            const float4 a = *(const float4*) &As[buf][kk][ty * 4];
            const float4 b0 = *(const float4*) &Bs[buf][kk][tx * 4];
            const float4 b1 = *(const float4*) &Bs[buf][kk][64 + tx * 4];
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += av[i] * bv[j];
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < N) C[(size_t) m * ldc + n] = acc[i][j];
        }
    }
}

template <int BT>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ A, int lda, const void* __restrict__ Bv, int ldb,
                                                  float* __restrict__ C, int ldc, int M, int N, int K) {
    __shared__ __align__(16) float As[2][GM_BK][GM_BM + 4];
    __shared__ __align__(16) float Bs[2][GM_BK][GM_BN + 4];
    sgemm_tile<BT>(A, lda, Bv, ldb, C, ldc, M, N, K, blockIdx.y, blockIdx.x, blockIdx.z, gridDim.z, As, Bs);
}
// fp16 tile for bf16 weights: As = activations as duplicated half2, Bs = weights converted to half; HFMA2 partial
// sums over each 16-k step, accumulated in fp32. Same thread mapping / split-K as sgemm_tile.
__device__ __forceinline__ void sgemm_tile_h(const float* __restrict__ A, int lda, const void* __restrict__ Bv, int ldb,
                                             float* __restrict__ C, int ldc, int M, int N, int K, int mt, int nt, int kz, int nz,
                                             __half2 (*As)[GM_BK][GM_BM], __half (*Bs)[GM_BK][GM_BN]) {
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int m0 = mt * GM_BM, n0 = nt * GM_BN;
    const int ar = t >> 2, ak = (t & 3) * 4;
    const int br = t >> 1, bk = (t & 1) * 8;
    const bool aok = m0 + ar < M, bok = n0 + br < N;
    const int kspan = K / nz, kofs = kz * kspan;
    K = kspan;
    C += (size_t) kz * M * ldc;
    const float* Ap = A + (size_t) (m0 + ar) * lda + ak + kofs;
    const uint16_t* Bp = (const uint16_t*) Bv + (size_t) (n0 + br) * ldb + bk + kofs;
    float4 ra; uint4 rb;
    auto load = [&](int k0) {
        ra = aok ? *(const float4*) (Ap + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        rb = bok ? __ldg((const uint4*) (Bp + k0)) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](int b) {
        As[b][ak + 0][ar] = __float2half2_rn(ra.x); As[b][ak + 1][ar] = __float2half2_rn(ra.y);
        As[b][ak + 2][ar] = __float2half2_rn(ra.z); As[b][ak + 3][ar] = __float2half2_rn(ra.w);
        const uint32_t u[4] = {rb.x, rb.y, rb.z, rb.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Bs[b][bk + 2 * i][br] = __float2half_rn(bf16f(u[i] & 0xffffu));
            Bs[b][bk + 2 * i + 1][br] = __float2half_rn(bf16f(u[i] >> 16));
        }
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        const bool more = k0 + GM_BK < K;
        if (more) load(k0 + GM_BK);
        __half2 p[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
#pragma unroll
        for (int kk = 0; kk < GM_BK; ++kk) {
            const uint4 av4 = *(const uint4*) &As[buf][kk][ty * 4];
            const uint2 b0 = *(const uint2*) &Bs[buf][kk][tx * 4];
            const uint2 b1 = *(const uint2*) &Bs[buf][kk][64 + tx * 4];
            const __half2 av[4] = {*(const __half2*) &av4.x, *(const __half2*) &av4.y, *(const __half2*) &av4.z, *(const __half2*) &av4.w};
            const __half2 bv[4] = {*(const __half2*) &b0.x, *(const __half2*) &b0.y, *(const __half2*) &b1.x, *(const __half2*) &b1.y};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[i][j]); acc[i][2 * j] += f.x; acc[i][2 * j + 1] += f.y; }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < N) C[(size_t) m * ldc + n] = acc[i][j];
        }
    }
}
// BT 2 = bf16 weights with the fp16 tile
template <int BT>
__global__ void __launch_bounds__(256) k_sgemm_nt_x(const float* __restrict__ A, int lda, const void* __restrict__ Bv, int ldb,
                                                    float* __restrict__ C, int ldc, int M, int N, int K) {
    __shared__ __align__(16) unsigned char sm[sizeof(float) * 2 * GM_BK * (GM_BM + 4 + GM_BN + 4)];
    if (BT == 2) sgemm_tile_h(A, lda, Bv, ldb, C, ldc, M, N, K, blockIdx.y, blockIdx.x, blockIdx.z, gridDim.z,
                              (__half2 (*)[GM_BK][GM_BM]) sm, (__half (*)[GM_BK][GM_BN]) (sm + sizeof(__half2) * 2 * GM_BK * GM_BM));
    else sgemm_tile<BT>(A, lda, Bv, ldb, C, ldc, M, N, K, blockIdx.y, blockIdx.x, blockIdx.z, gridDim.z,
                        (float (*)[GM_BK][GM_BM + 4]) sm, (float (*)[GM_BK][GM_BN + 4]) (sm + sizeof(float) * 2 * GM_BK * (GM_BM + 4)));
}
// several independent GEMMs (same M) in one launch: blockIdx.x walks the concatenated n-tiles of the segments
constexpr int GG_MAXSEG = 8;
struct GSeg { const float* A; const void* B; float* C; int lda, ldb, ldc, N, K, bt, tile0; };
struct GGArgs { GSeg s[GG_MAXSEG]; int nseg, M; };
__global__ void __launch_bounds__(256) k_sgemm_grouped(GGArgs a) {
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].tile0) si = i;
    const GSeg& g = a.s[si];
    const int nt = blockIdx.x - g.tile0;
    __shared__ __align__(16) unsigned char sm[sizeof(float) * 2 * GM_BK * (GM_BM + 4 + GM_BN + 4)];
    float (*As)[GM_BK][GM_BM + 4] = (float (*)[GM_BK][GM_BM + 4]) sm;
    float (*Bs)[GM_BK][GM_BN + 4] = (float (*)[GM_BK][GM_BN + 4]) (sm + sizeof(float) * 2 * GM_BK * (GM_BM + 4));
    if (g.bt == 0) sgemm_tile<0>(g.A, g.lda, g.B, g.ldb, g.C, g.ldc, a.M, g.N, g.K, blockIdx.y, nt, 0, 1, As, Bs);
    else if (g.bt == 2) sgemm_tile_h(g.A, g.lda, g.B, g.ldb, g.C, g.ldc, a.M, g.N, g.K, blockIdx.y, nt, 0, 1,
                                     (__half2 (*)[GM_BK][GM_BM]) sm, (__half (*)[GM_BK][GM_BN]) (sm + sizeof(__half2) * 2 * GM_BK * GM_BM));
    else sgemm_tile<1>(g.A, g.lda, g.B, g.ldb, g.C, g.ldc, a.M, g.N, g.K, blockIdx.y, nt, 0, 1, As, Bs);
}
// C[i] = sum_z P[z][i] (fixed order), n = M*N
__global__ void k_splitk_reduce(const float* __restrict__ P, float* __restrict__ C, int n, int splits, int M, int N, int ldc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int m = i / N, c = i - m * N;
    float s = 0.f;
    for (int z = 0; z < splits; ++z) s += P[(size_t) z * M * N + i];
    C[(size_t) m * ldc + c] = s;
}

// ---------------------------------------------------------------- MoE grouped GEMMs (sorted assignments)
// Assignments (token t, slot k) are grouped by expert: list[off[e] .. off[e]+cnt[e]) holds token ids, posof[t*8+k] the
// row of that assignment. gate/up: act[row][576] = situ(x_t . gate_p, x_t . up_p); down: ybuf[row][2304].
struct MoeArgs {
    const uint8_t* base; size_t stride; int fmt; const float2* outer;
    const int* cnt; const int* off; const int* list; const int* tiles; int ntile0;   // ntile0: first n-tile of this launch
    const float* x;      // [M][D]
    float* act;          // [M*8][576]
    float* ybuf;         // [M*8][D]
    float situ_beta, situ_lb;
};
// decode 8 consecutive weights of row `row`, columns [k0, k0+8) into w[8] (SF4: 4 bytes + E4M3 scale per 16; MX8: 8 bytes
// + UE8M0 scale per 32). rowbytes/scale layout as in the decode kernels.
__device__ __forceinline__ void moe_decode8(int fmt, const uint8_t* W, const uint8_t* S, int row, int rowbytes, int srow,
                                            int k0, float* w) {
    if (fmt == 0) {
        const uint32_t v = __ldg((const uint32_t*) (W + (size_t) row * rowbytes + (k0 >> 1)));
        const float sc = e4m3f(__ldg(S + (size_t) row * srow + (k0 >> 4)));
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = e2m1_val((v >> (4 * i)) & 15u) * sc;
    } else {
        const uint2 v = __ldg((const uint2*) (W + (size_t) row * rowbytes + k0));
        const float sc = ue8m0f(__ldg(S + (size_t) row * srow + (k0 >> 5)));
#pragma unroll
        for (int i = 0; i < 4; ++i) { w[i] = e4m3f((v.x >> (8 * i)) & 0xffu) * sc; w[4 + i] = e4m3f((v.y >> (8 * i)) & 0xffu) * sc; }
    }
}
// decode 16 consecutive weights (one SF4 scale block / half an MX8 block) of row `row`, columns [k0, k0+16)
__device__ __forceinline__ void moe_decode16(int fmt, const uint8_t* W, const uint8_t* S, int row, int rowbytes, int srow,
                                             int k0, float* w) {
    if (fmt == 0) {
        const uint2 v = __ldg((const uint2*) (W + (size_t) row * rowbytes + (k0 >> 1)));
        const float sc = e4m3f(__ldg(S + (size_t) row * srow + (k0 >> 4)));
#pragma unroll
        for (int i = 0; i < 8; ++i) { w[i] = e2m1_val((v.x >> (4 * i)) & 15u) * sc; w[8 + i] = e2m1_val((v.y >> (4 * i)) & 15u) * sc; }
    } else {
        const uint4 v = __ldg((const uint4*) (W + (size_t) row * rowbytes + k0));
        const float sc = ue8m0f(__ldg(S + (size_t) row * srow + (k0 >> 5)));
        const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) w[4 * j + i] = e4m3f((vv[j] >> (8 * i)) & 0xffu) * sc;
    }
}
// DOWN=false: rows = 1152 local gate/up rows, K = 2304, A = x[token]; DOWN=true: rows = 2304, K = 576, A = act[row].
// BM token rows per tile (32 or 64; experts average M*8/128 tokens), BM*4 threads, 4x8 outputs per thread.
template <bool DOWN, int BM>
__global__ void __launch_bounds__(BM * 4) k_moe_gemm(MoeArgs a) {
    constexpr int NT = BM * 4;
    __shared__ __align__(16) float As[2][GM_BK][BM + 4];
    __shared__ __align__(16) float Bs[2][GM_BK][GM_BN + 4];   // unscaled weights
    __shared__ __align__(16) float Ss[2][GM_BN];              // per-row scale of the k-step (one SF4 block / half MX8 block)
    __shared__ float2 lut2[256];                               // SF4: byte -> (lo, hi) E2M1 values
    __shared__ float lut8[256];                                // MX8: byte -> E4M3 value
    __shared__ int rows_tok[BM];
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    const int e = tile & 255, cnt = a.cnt[e];
    const int m0 = tile >> 8, n0 = (blockIdx.x + a.ntile0) * GM_BN;
    const int base_row = a.off[e] + m0;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    if (t < BM) rows_tok[t] = (m0 + t < cnt) ? (DOWN ? base_row + t : a.list[base_row + t]) : -1;
    for (int i = t; i < 256; i += NT) {
        if (a.fmt == 0) lut2[i] = make_float2(e2m1_val(i & 15u), e2m1_val(i >> 4));
        else lut8[i] = e4m3f((uint32_t) i);
    }
    __syncthreads();
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const int K = DOWN ? LINTER : D;
    const uint8_t *W, *S;
    int rowbytes, srow;
    if (!DOWN) {
        W = E; rowbytes = a.fmt == 0 ? 1152 : 2304;
        S = E + (size_t) 1152 * rowbytes; srow = a.fmt == 0 ? 144 : 72;
    } else {
        const size_t gu = a.fmt == 0 ? (size_t) 1152 * 1152 + 1152 * 144 : (size_t) 1152 * 2304 + 1152 * 72;
        W = E + gu; rowbytes = a.fmt == 0 ? 288 : 576;
        S = W + (size_t) 2304 * rowbytes; srow = a.fmt == 0 ? 36 : 18;
    }
    // A: thread loads 4 consecutive k of row t>>2. B: BM=64 -> row t>>1, 8 k; BM=32 -> row t, 16 k (raw bytes)
    constexpr int BKW = GM_BN * GM_BK / NT;   // weights per thread per k-step (8 or 16)
    const int ar = t >> 2, ak = (t & 3) * 4;
    const int br = BKW == 8 ? t >> 1 : t, bk = BKW == 8 ? (t & 1) * 8 : 0;
    const int arow = rows_tok[ar];
    const float* Ap = arow < 0 ? nullptr : (DOWN ? a.act + (size_t) arow * LINTER : a.x + (size_t) arow * D) + ak;
    const uint8_t* Wr = W + (size_t) (n0 + br) * rowbytes;
    const uint8_t* Sr = S + (size_t) (n0 + br) * srow;
    float4 ra; uint4 rw; uint32_t rs;
    auto load = [&](int k0) {
        ra = Ap ? *(const float4*) (Ap + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        const int kb = k0 + bk;
        if (a.fmt == 0) {
            if (BKW == 8) rw.x = __ldg((const uint32_t*) (Wr + (kb >> 1)));
            else { const uint2 v = __ldg((const uint2*) (Wr + (kb >> 1))); rw.x = v.x; rw.y = v.y; }
            rs = __ldg(Sr + (k0 >> 4));
        } else {
            if (BKW == 8) { const uint2 v = __ldg((const uint2*) (Wr + kb)); rw.x = v.x; rw.y = v.y; }
            else rw = __ldg((const uint4*) (Wr + kb));
            rs = __ldg(Sr + (k0 >> 5));
        }
    };
    auto store = [&](int b) {
        As[b][ak + 0][ar] = ra.x; As[b][ak + 1][ar] = ra.y; As[b][ak + 2][ar] = ra.z; As[b][ak + 3][ar] = ra.w;
        if (a.fmt == 0) {
#pragma unroll
            for (int i = 0; i < BKW / 2; ++i) {
                const uint32_t wv = i < 4 ? rw.x : rw.y;
                const float2 v = lut2[(wv >> (8 * (i & 3))) & 0xffu];
                Bs[b][bk + 2 * i][br] = v.x; Bs[b][bk + 2 * i + 1][br] = v.y;
            }
            if (bk == 0) Ss[b][br] = e4m3f(rs);
        } else {
#pragma unroll
            for (int i = 0; i < BKW; ++i) {
                const uint32_t wv = (i >> 2) == 0 ? rw.x : (i >> 2) == 1 ? rw.y : (i >> 2) == 2 ? rw.z : rw.w;
                Bs[b][bk + i][br] = lut8[(wv >> (8 * (i & 3))) & 0xffu];
            }
            if (bk == 0) Ss[b][br] = ue8m0f(rs);
        }
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    const bool wact = m0 + (t >> 5) * 8 < cnt;   // warp w owns rows 8w..8w+7: skip the math past the expert's tokens
    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        const bool more = k0 + GM_BK < K;
        if (more) load(k0 + GM_BK);
        if (wact) {
            float p[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) p[i][j] = 0.f;
#pragma unroll
            for (int kk = 0; kk < GM_BK; ++kk) {
                const float4 av4 = *(const float4*) &As[buf][kk][ty * 4];
                const float4 b0 = *(const float4*) &Bs[buf][kk][tx * 4];
                const float4 b1 = *(const float4*) &Bs[buf][kk][64 + tx * 4];
                const float av[4] = {av4.x, av4.y, av4.z, av4.w};
                const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) p[i][j] += av[i] * bv[j];
            }
            const float4 s0 = *(const float4*) &Ss[buf][tx * 4];
            const float4 s1 = *(const float4*) &Ss[buf][64 + tx * 4];
            const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += p[i][j] * sv[j];
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
    const float2 ou = a.fmt == 0 ? a.outer[e] : make_float2(1.f, 1.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m0 + ty * 4 + i >= cnt) continue;
        const int row = base_row + ty * 4 + i;
        if (!DOWN) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);   // even = gate, odd = up
                a.act[(size_t) row * LINTER + (n >> 1)] = situ(acc[i][j] * ou.x, acc[i][j + 1] * ou.x, a.situ_beta, a.situ_lb);
            }
        } else {
            float* y = a.ybuf + (size_t) row * D + n0;
            *(float4*) (y + tx * 4) = make_float4(acc[i][0] * ou.y, acc[i][1] * ou.y, acc[i][2] * ou.y, acc[i][3] * ou.y);
            *(float4*) (y + 64 + tx * 4) = make_float4(acc[i][4] * ou.y, acc[i][5] * ou.y, acc[i][6] * ou.y, acc[i][7] * ou.y);
        }
    }
}
// fp16 MoE GEMM (SF4 experts): tiles BM x 128 x 16 in half (A duplicated as half2, B = raw E2M1 values as row pairs),
// HFMA2 partial over each 16-k step (one E4M3 scale block), then fp32 accumulation with the block scale.
template <bool DOWN, int BM>
__global__ void __launch_bounds__(BM * 4) k_moe_gemm_h(MoeArgs a) {
    constexpr int NT = BM * 4;
    __shared__ __align__(16) __half2 As[2][GM_BK][BM];
    __shared__ __align__(16) __half Bs[2][GM_BK][GM_BN];
    __shared__ __align__(16) float Ss[2][GM_BN];
    __shared__ __half2 lut[256];
    __shared__ int rows_tok[BM];
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    const int e = tile & 255, cnt = a.cnt[e];
    const int m0 = tile >> 8, n0 = (blockIdx.x + a.ntile0) * GM_BN;
    const int base_row = a.off[e] + m0;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    if (t < BM) rows_tok[t] = (m0 + t < cnt) ? (DOWN ? base_row + t : a.list[base_row + t]) : -1;
    for (int i = t; i < 256; i += NT) lut[i] = __floats2half2_rn(e2m1_val(i & 15u), e2m1_val(i >> 4));
    __syncthreads();
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const int K = DOWN ? LINTER : D;
    const uint8_t *W, *S; int rowbytes, srow;
    if (!DOWN) { W = E; rowbytes = 1152; S = E + (size_t) 1152 * 1152; srow = 144; }
    else { W = E + (size_t) 1152 * 1152 + 1152 * 144; rowbytes = 288; S = W + (size_t) 2304 * 288; srow = 36; }
    constexpr int BKW = GM_BN * GM_BK / NT;
    const int ar = t >> 2, ak = (t & 3) * 4;
    const int br = BKW == 8 ? t >> 1 : t, bk = BKW == 8 ? (t & 1) * 8 : 0;
    const int arow = rows_tok[ar];
    const float* Ap = arow < 0 ? nullptr : (DOWN ? a.act + (size_t) arow * LINTER : a.x + (size_t) arow * D) + ak;
    const uint8_t* Wr = W + (size_t) (n0 + br) * rowbytes;
    const uint8_t* Sr = S + (size_t) (n0 + br) * srow;
    float4 ra; uint2 rw; uint32_t rs;
    auto load = [&](int k0) {
        ra = Ap ? *(const float4*) (Ap + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
        const int kb = k0 + bk;
        if (BKW == 8) rw.x = __ldg((const uint32_t*) (Wr + (kb >> 1)));
        else rw = __ldg((const uint2*) (Wr + (kb >> 1)));
        rs = __ldg(Sr + (k0 >> 4));
    };
    auto store = [&](int b) {
        As[b][ak + 0][ar] = __float2half2_rn(ra.x); As[b][ak + 1][ar] = __float2half2_rn(ra.y);
        As[b][ak + 2][ar] = __float2half2_rn(ra.z); As[b][ak + 3][ar] = __float2half2_rn(ra.w);
#pragma unroll
        for (int i = 0; i < BKW / 2; ++i) {
            const uint32_t wv = i < 4 ? rw.x : rw.y;
            const __half2 v = lut[(wv >> (8 * (i & 3))) & 0xffu];
            Bs[b][bk + 2 * i][br] = __low2half(v);
            Bs[b][bk + 2 * i + 1][br] = __high2half(v);
        }
        if (bk == 0) Ss[b][br] = e4m3f(rs);
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    const bool wact = m0 + (t >> 5) * 8 < cnt;
    for (int k0 = 0; k0 < K; k0 += GM_BK) {
        const bool more = k0 + GM_BK < K;
        if (more) load(k0 + GM_BK);
        if (wact) {
            __half2 p[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
#pragma unroll
            for (int kk = 0; kk < GM_BK; ++kk) {
                const uint4 av4 = *(const uint4*) &As[buf][kk][ty * 4];
                const uint2 b0 = *(const uint2*) &Bs[buf][kk][tx * 4];
                const uint2 b1 = *(const uint2*) &Bs[buf][kk][64 + tx * 4];
                const __half2 av[4] = {*(const __half2*) &av4.x, *(const __half2*) &av4.y, *(const __half2*) &av4.z, *(const __half2*) &av4.w};
                const __half2 bv[4] = {*(const __half2*) &b0.x, *(const __half2*) &b0.y, *(const __half2*) &b1.x, *(const __half2*) &b1.y};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
            }
            const float4 s0 = *(const float4*) &Ss[buf][tx * 4];
            const float4 s1 = *(const float4*) &Ss[buf][64 + tx * 4];
            const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[i][j]); acc[i][2 * j] += f.x * sv[2 * j]; acc[i][2 * j + 1] += f.y * sv[2 * j + 1]; }
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
    const float2 ou = a.outer[e];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m0 + ty * 4 + i >= cnt) continue;
        const int row = base_row + ty * 4 + i;
        if (!DOWN) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
                a.act[(size_t) row * LINTER + (n >> 1)] = situ(acc[i][j] * ou.x, acc[i][j + 1] * ou.x, a.situ_beta, a.situ_lb);
            }
        } else {
            float* y = a.ybuf + (size_t) row * D + n0;
            *(float4*) (y + tx * 4) = make_float4(acc[i][0] * ou.y, acc[i][1] * ou.y, acc[i][2] * ou.y, acc[i][3] * ou.y);
            *(float4*) (y + 64 + tx * 4) = make_float4(acc[i][4] * ou.y, acc[i][5] * ou.y, acc[i][6] * ou.y, acc[i][7] * ou.y);
        }
    }
}
// fp16 MoE GEMM v2 (used for 64-row tiles): k-step 32 (two scale blocks per shared-memory stage, half the syncs and
// load/store work per HFMA2), A staged once as half and broadcast with HFMA2 .H0_H0/.H1_H1 operands. The fp16 partials
// are flushed per 16-k scale block in the same order as k_moe_gemm_h, so the results are bit-identical to it.
template <bool DOWN, int BM>
__global__ void __launch_bounds__(BM * 4) k_moe_gemm_h2(MoeArgs a) {
    constexpr int NT = BM * 4, BK = 32;
    __shared__ __align__(16) __half As[2][BK][BM];
    __shared__ __align__(16) __half Bs[2][BK][GM_BN];
    __shared__ __align__(16) float Ss[2][2][GM_BN];
    __shared__ __half2 lut[256];
    __shared__ int rows_tok[BM];
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    const int e = tile & 255, cnt = a.cnt[e];
    const int m0 = tile >> 8, n0 = (blockIdx.x + a.ntile0) * GM_BN;
    const int base_row = a.off[e] + m0;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    if (t < BM) rows_tok[t] = (m0 + t < cnt) ? (DOWN ? base_row + t : a.list[base_row + t]) : -1;
    for (int i = t; i < 256; i += NT) lut[i] = __floats2half2_rn(e2m1_val(i & 15u), e2m1_val(i >> 4));
    __syncthreads();
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const int K = DOWN ? LINTER : D;
    const uint8_t *W, *S; int rowbytes, srow;
    if (!DOWN) { W = E; rowbytes = 1152; S = E + (size_t) 1152 * 1152; srow = 144; }
    else { W = E + (size_t) 1152 * 1152 + 1152 * 144; rowbytes = 288; S = W + (size_t) 2304 * 288; srow = 36; }
    // A: thread -> row ar, 8 consecutive k at ak; B: BM == 64: row t >> 1, 16 k at (t & 1) * 16; BM == 32: row t, 32 k
    constexpr int BKW = GM_BN * BK / NT;            // weights per thread per k-step: 16 or 32
    const int ar = t >> 2, ak = (t & 3) * 8;
    const int br = BKW == 16 ? t >> 1 : t, bk = BKW == 16 ? (t & 1) * 16 : 0;
    const int arow = rows_tok[ar];
    const float* Ap = arow < 0 ? nullptr : (DOWN ? a.act + (size_t) arow * LINTER : a.x + (size_t) arow * D) + ak;
    const uint8_t* Wr = W + (size_t) (n0 + br) * rowbytes;
    const uint8_t* Sr = S + (size_t) (n0 + br) * srow;
    float4 ra0, ra1; uint4 rw; uint32_t rs0, rs1;
    auto load = [&](int k0) {
        if (Ap) { ra0 = *(const float4*) (Ap + k0); ra1 = *(const float4*) (Ap + k0 + 4); }
        else ra0 = ra1 = make_float4(0.f, 0.f, 0.f, 0.f);
        const int kb = k0 + bk;
        if (BKW == 16) { const uint2 v = __ldg((const uint2*) (Wr + (kb >> 1))); rw.x = v.x; rw.y = v.y; }
        else rw = __ldg((const uint4*) (Wr + (kb >> 1)));
        rs0 = __ldg(Sr + (kb >> 4));
        if (BKW == 32) rs1 = __ldg(Sr + (kb >> 4) + 1);
    };
    auto store = [&](int b) {
        const float av[8] = {ra0.x, ra0.y, ra0.z, ra0.w, ra1.x, ra1.y, ra1.z, ra1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) As[b][ak + i][ar] = __float2half_rn(av[i]);
        const uint32_t ww[4] = {rw.x, rw.y, rw.z, rw.w};
#pragma unroll
        for (int i = 0; i < BKW / 2; ++i) {
            const __half2 v = lut[(ww[i >> 2] >> (8 * (i & 3))) & 0xffu];
            Bs[b][bk + 2 * i][br] = __low2half(v);
            Bs[b][bk + 2 * i + 1][br] = __high2half(v);
        }
        if (BKW == 16) Ss[b][bk >> 4][br] = e4m3f(rs0);
        else { Ss[b][0][br] = e4m3f(rs0); Ss[b][1][br] = e4m3f(rs1); }
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    const bool wact = m0 + (t >> 5) * 8 < cnt;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) load(k0 + BK);
        if (wact) {
#pragma unroll
            for (int hb = 0; hb < 2; ++hb) {
                __half2 p[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
#pragma unroll
                for (int k2 = 0; k2 < 16; ++k2) {
                    const int kk = hb * 16 + k2;
                    const uint2 a4 = *(const uint2*) &As[buf][kk][ty * 4];
                    const uint2 b0 = *(const uint2*) &Bs[buf][kk][tx * 4];
                    const uint2 b1 = *(const uint2*) &Bs[buf][kk][64 + tx * 4];
                    const __half2 a01 = *(const __half2*) &a4.x, a23 = *(const __half2*) &a4.y;
                    const __half2 av[4] = {__low2half2(a01), __high2half2(a01), __low2half2(a23), __high2half2(a23)};
                    const __half2 bv[4] = {*(const __half2*) &b0.x, *(const __half2*) &b0.y, *(const __half2*) &b1.x, *(const __half2*) &b1.y};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
                }
                const float4 s0 = *(const float4*) &Ss[buf][hb][tx * 4];
                const float4 s1 = *(const float4*) &Ss[buf][hb][64 + tx * 4];
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[i][j]); acc[i][2 * j] += f.x * sv[2 * j]; acc[i][2 * j + 1] += f.y * sv[2 * j + 1]; }
            }
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
    const float2 ou = a.outer[e];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (m0 + ty * 4 + i >= cnt) continue;
        const int row = base_row + ty * 4 + i;
        if (!DOWN) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
                a.act[(size_t) row * LINTER + (n >> 1)] = situ(acc[i][j] * ou.x, acc[i][j + 1] * ou.x, a.situ_beta, a.situ_lb);
            }
        } else {
            float* y = a.ybuf + (size_t) row * D + n0;
            *(float4*) (y + tx * 4) = make_float4(acc[i][0] * ou.y, acc[i][1] * ou.y, acc[i][2] * ou.y, acc[i][3] * ou.y);
            *(float4*) (y + 64 + tx * 4) = make_float4(acc[i][4] * ou.y, acc[i][5] * ou.y, acc[i][6] * ou.y, acc[i][7] * ou.y);
        }
    }
}
// router top-8 per token (warp per token)
__global__ void k_topk_m(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
                         float* __restrict__ wts, int M, float route_scale) {
    const int tkn = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (tkn >= M) return;
    topk_warp(logits + (size_t) tkn * 128, bias, ids + tkn * TOPK, wts + tkn * TOPK, 128, route_scale);
}
// group assignments by expert (one block of 1024 threads; M*8 <= 8192); also the list of (expert, row tile) pairs for
// tiles of `bm` rows: tiles[i] = e | (m0 << 8), tiles[cap] = count (unused slots -> -1)
__global__ void __launch_bounds__(1024) k_moe_group(const int* __restrict__ ids, int M, int* cnt, int* off, int* list, int* posof,
                                                    int* tiles, int bm, int cap) {
    __shared__ int h[128], o[128], f[128], to[129];
    const int t = threadIdx.x, n = M * TOPK;
    if (t < 128) { h[t] = 0; f[t] = 0; }
    __syncthreads();
    for (int i = t; i < n; i += 1024) atomicAdd(&h[ids[i]], 1);
    __syncthreads();
    if (t == 0) {
        int s = 0, ts = 0;
        for (int e = 0; e < 128; ++e) { o[e] = s; s += h[e]; to[e] = ts; ts += (h[e] + bm - 1) / bm; }
        to[128] = ts;
    }
    __syncthreads();
    if (t < 128) {
        cnt[t] = h[t]; off[t] = o[t];
        for (int j = 0; j < (h[t] + bm - 1) / bm; ++j) tiles[to[t] + j] = t | ((j * bm) << 8);
    }
    for (int i = to[128] + t; i < cap; i += 1024) tiles[i] = -1;
    for (int i = t; i < n; i += 1024) {
        const int e = ids[i];
        const int r = o[e] + atomicAdd(&f[e], 1);
        list[r] = i / TOPK;
        posof[i] = r;
    }
}
// y[t] = sum_k w[t][k] * ybuf[posof[t*8+k]]   (fixed order -> deterministic)
__global__ void k_moe_reduce(const float* __restrict__ ybuf, const int* __restrict__ posof, const float* __restrict__ wts,
                             float* __restrict__ y) {
    const int tkn = blockIdx.x;
    __shared__ int pr[TOPK];
    __shared__ float pw[TOPK];
    if (threadIdx.x < TOPK) { pr[threadIdx.x] = posof[tkn * TOPK + threadIdx.x]; pw[threadIdx.x] = wts[tkn * TOPK + threadIdx.x]; }
    __syncthreads();
    for (int c = threadIdx.x; c < D / 4; c += blockDim.x) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const float4 v = ((const float4*) (ybuf + (size_t) pr[k] * D))[c];
            s.x += pw[k] * v.x; s.y += pw[k] * v.y; s.z += pw[k] * v.z; s.w += pw[k] * v.w;
        }
        ((float4*) (y + (size_t) tkn * D))[c] = s;
    }
}

// column group [col0, col0+cg) of y: out[t][c] (ld cg) = sum_k w[t][k] * ybuf[posof[t*8+k]][col0 + c]
__global__ void k_moe_reduce_cols(const float* __restrict__ ybuf, const int* __restrict__ posof, const float* __restrict__ wts,
                                  float* __restrict__ out, int col0, int cg) {
    const int tkn = blockIdx.x;
    __shared__ int pr[TOPK];
    __shared__ float pw[TOPK];
    if (threadIdx.x < TOPK) { pr[threadIdx.x] = posof[tkn * TOPK + threadIdx.x]; pw[threadIdx.x] = wts[tkn * TOPK + threadIdx.x]; }
    __syncthreads();
    for (int c = threadIdx.x; c < cg / 4; c += blockDim.x) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const float4 v = ((const float4*) (ybuf + (size_t) pr[k] * D + col0))[c];
            s.x += pw[k] * v.x; s.y += pw[k] * v.y; s.z += pw[k] * v.z; s.w += pw[k] * v.w;
        }
        ((float4*) (out + (size_t) tkn * cg))[c] = s;
    }
}
// all-reduce epilogue for a column group: x = part + recv (both [M][cg]); red[t][col0+c] = x;
// a = (x + conv4(x)) / sqrt(5) (rows t-1..t-3 recomputed from part + recv, or hist); boundary: block_dst = cur, cur = a;
// else cur += a
__global__ void k_ar_sum_conv(const float* __restrict__ part, const float* __restrict__ recv, int cg, int col0, int M,
                              const float* __restrict__ hist, const float* __restrict__ w, float* __restrict__ cur,
                              float* __restrict__ block_dst, int boundary, float* __restrict__ red) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * cg) return;
    const int t = i / cg, cl = i - t * cg, c = col0 + cl;
    auto X = [&](int r) -> float { return r >= 0 ? part[(size_t) r * cg + cl] + __ldcv(recv + (size_t) r * cg + cl) : hist[(size_t) (3 + r) * D + c]; };
    const float xv = X(t);
    const float4 sw = ((const float4*) w)[c];
    const float av = (xv + X(t - 3) * sw.x + X(t - 2) * sw.y + X(t - 1) * sw.z + xv * sw.w) * 0.4472135954999579f;
    red[(size_t) t * D + c] = xv;
    const size_t o = (size_t) t * D + c;
    const float r = cur[o];
    if (boundary) { block_dst[o] = r; cur[o] = av; }
    else cur[o] = r + av;
}

// ---------------------------------------------------------------- per-token depth mix (block per token, 576 threads)
struct MixMArgs { const float* s[MIX_MAXS]; int ns; const float* q; int nq; float* out[MIX_MAXQ]; const float* nw[MIX_MAXQ]; float eps; };
__global__ void __launch_bounds__(MIX_T * MIX_NB) k_mix_m(MixMArgs a) {
    constexpr int T = D / 4, NW = T / 32;
    __shared__ float red[NW][MIX_NV];
    __shared__ float wsm[MIX_MAXQ][MIX_MAXS];
    __shared__ float nred[NW][MIX_MAXQ];
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const size_t ro = (size_t) blockIdx.x * D;
    const int ns = a.ns, nq = a.nq;
    float4 v[MIX_MAXS], qv[MIX_MAXQ];
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) v[s] = s < ns ? ((const float4*) (a.s[s] + ro))[t] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) qv[q] = q < nq ? ((const float4*) (a.q + (size_t) q * D))[t] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) {
        if (s >= ns) break;
        const float ss = warp_sum(v[s].x * v[s].x + v[s].y * v[s].y + v[s].z * v[s].z + v[s].w * v[s].w);
        if (l == 0) red[w][s * (MIX_MAXQ + 1)] = ss;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q) {
            if (q >= nq) break;
            const float dq = warp_sum(v[s].x * qv[q].x + v[s].y * qv[q].y + v[s].z * qv[q].z + v[s].w * qv[q].w);
            if (l == 0) red[w][s * (MIX_MAXQ + 1) + 1 + q] = dq;
        }
    }
    __syncthreads();
    if (w < nq) {
        const int q = w;
        float ss = 0.f, dq = 0.f;
        if (l < ns)
            for (int i = 0; i < NW; ++i) { ss += red[i][l * (MIX_MAXQ + 1)]; dq += red[i][l * (MIX_MAXQ + 1) + 1 + q]; }
        const float inv = rsqrtf(ss / D + a.eps);
        const float sc = l < ns ? dq * inv * rsqrtf((float) D) : -1e30f;
        float mx = sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float ex = l < ns ? __expf(sc - mx) : 0.f;
        const float sum = warp_sum(ex);
        if (l < MIX_MAXS) wsm[q][l] = ex / sum * inv;
    }
    __syncthreads();
    float4 o[MIX_MAXQ];
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) {
        o[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q < nq) {
#pragma unroll
            for (int s = 0; s < MIX_MAXS; ++s) {
                const float ws = s < ns ? wsm[q][s] : 0.f;
                o[q].x += ws * v[s].x; o[q].y += ws * v[s].y; o[q].z += ws * v[s].z; o[q].w += ws * v[s].w;
            }
            if (a.nw[q]) {
                const float ss = warp_sum(o[q].x * o[q].x + o[q].y * o[q].y + o[q].z * o[q].z + o[q].w * o[q].w);
                if (l == 0) nred[w][q] = ss;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) {
        if (q >= nq) break;
        float4 r = o[q];
        if (a.nw[q]) {
            float tot = 0.f;
            for (int i = 0; i < NW; ++i) tot += nred[i][q];
            const float inv = rsqrtf(tot / D + a.eps);
            const float4 nw = ((const float4*) a.nw[q])[t];
            r.x *= inv * nw.x; r.y *= inv * nw.y; r.z *= inv * nw.z; r.w *= inv * nw.w;
        }
        ((float4*) (a.out[q] + ro))[t] = r;
    }
}
// row-wise rms norm: Y[t] (ldy) = X[t] * inv * w (w may be null)
__global__ void k_rmsnorm_m(const float* __restrict__ X, const float* __restrict__ w, float* __restrict__ Y, int ldy, float eps) {
    __shared__ float red[32];
    const float* x = X + (size_t) blockIdx.x * D;
    float v[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { v[i] = x[threadIdx.x + i * 256]; ss += v[i] * v[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + eps);
    float* y = Y + (size_t) blockIdx.x * ldy;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { const int d = threadIdx.x + i * 256; y[d] = v[i] * inv * (w ? w[d] : 1.f); }
}
// controller output: out = (1 - tanh(F)) * cur + tanh(G) * msg     (elementwise over M*D)
__global__ void k_ctrl_out_m(const float* __restrict__ G, const float* __restrict__ F, const float* __restrict__ cur,
                             const float* __restrict__ msg, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (1.f - tanhf(F[i])) * cur[i] + tanhf(G[i]) * msg[i];
}
// tok < 0: row (-tok - 1) of img (a picture's embedding row, [D] fp32 in mapped host memory), which replaces the normed
// embedding (the vision tower's output is not normed again)
__global__ void k_embed_norm_m(const uint16_t* __restrict__ emb, const int32_t* __restrict__ tok, const float* __restrict__ w,
                               float* __restrict__ out, float eps, const float* __restrict__ img = nullptr) {
    __shared__ float red[32];
    const int t = tok[blockIdx.x];
    if (t < 0) {
        const float* r = img + (size_t) (-t - 1) * D;
        float* o = out + (size_t) blockIdx.x * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = r[i];
        return;
    }
    const uint16_t* row = emb + (size_t) t * D;
    float x[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { x[i] = bf16f(row[threadIdx.x + i * 256]); ss += x[i] * x[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + eps);
    float* o = out + (size_t) blockIdx.x * D;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) o[threadIdx.x + i * 256] = x[i] * inv * w[threadIdx.x + i * 256];
}

// ---------------------------------------------------------------- causal short convs over the chunk
// row t of a 4-tap conv needs raw rows t-1..t-3: from the chunk, or from hist ([3][C], hist[2] = newest) for t < 3
__device__ __forceinline__ float conv_row(const float* raw, const float* hist, int t, int c, int C, int back) {
    const int r = t - back;
    return r >= 0 ? raw[(size_t) r * C + c] : hist[(size_t) (3 + r) * C + c];
}
// hist <- last 3 raw rows (rows before the chunk shift in from the old hist when M < 3)
__global__ void k_hist_update(float* __restrict__ hist, const float* __restrict__ raw, int M, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) { const int r = M - 3 + j; h[j] = r >= 0 ? raw[(size_t) r * C + c] : hist[(size_t) (3 + r) * C + c]; }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[(size_t) j * C + c] = h[j];
}
// post-attention / post-MLP: a = (x + conv4(x)) / sqrt(5); boundary: block_dst[t] = cur[t], cur[t] = a; else cur[t] += a
__global__ void k_sconv_res_m(const float* __restrict__ X, const float* __restrict__ hist, const float* __restrict__ w,
                              float* __restrict__ cur, float* __restrict__ block_dst, int boundary, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * D) return;
    const int t = i / D, c = i - t * D;
    const float xv = X[i];
    const float4 sw = ((const float4*) w)[c];
    const float av = (xv + conv_row(X, hist, t, c, D, 3) * sw.x + conv_row(X, hist, t, c, D, 2) * sw.y +
                      conv_row(X, hist, t, c, D, 1) * sw.z + xv * sw.w) * 0.4472135954999579f;
    const float r = cur[i];
    if (boundary) { block_dst[i] = r; cur[i] = av; }
    else cur[i] = r + av;
}

// ---------------------------------------------------------------- attention prep
// q/r clip + tau (+ 1/sqrt(128) folded into q), in place. grid (M, 12), 128 threads
__global__ void k_qr_prep_m(float* __restrict__ q, float* __restrict__ r, const float* __restrict__ qclip,
                            const float* __restrict__ rclip, int pos0, int global, float qk_clip, float rel_clip,
                            float alpha, int log_floor, const int* __restrict__ ppos = nullptr) {
    __shared__ float red[32];
    const int tkn = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int pos = (ppos ? *ppos : pos0) + tkn;
    const float tau = global ? 1.f + alpha * logf(fmaxf(1.f, (float) (pos + 1) / (float) log_floor)) : 1.f;
    float* qp = q + (size_t) tkn * LQD + h * HD;
    float v = qp[t] * qclip[h * HD + t];
    const float n = sqrtf(block_sum(v * v, red)) + 1e-6f;
    qp[t] = v * fminf(1.f, qk_clip / n) * tau * 0.08838834764831845f;
    float* rp = r + (size_t) tkn * LQH * DREL + h * DREL;
    float rv = t < DREL ? rp[t] * rclip[h * DREL + t] : 0.f;
    const float rn = sqrtf(block_sum(rv * rv, red)) + 1e-6f;
    if (t < DREL) rp[t] = rv * fminf(1.f, rel_clip / rn) * tau;
}
// K/V short conv (+ dynamic taps on global layers) + clip/norm + fp16 cache append. grid (M, 4), 128 threads
__global__ void k_kv_m(const float* __restrict__ kraw, const float* __restrict__ vraw, const float* __restrict__ kdyn,
                       const float* __restrict__ vdyn, const float* __restrict__ kw, const float* __restrict__ vw,
                       const float* __restrict__ khist, const float* __restrict__ vhist, __half* kc, __half* vc,
                       int pos0, int ring, int global, float qk_clip, float eps, const int* __restrict__ ppos = nullptr) {
    __shared__ float red[32];
    const int tkn = blockIdx.x, h = blockIdx.y, t = threadIdx.x, c = h * HD + t;
    const int pos = (ppos ? *ppos : pos0) + tkn;
    const size_t slot = (size_t) (pos % ring) * LKD + c;
    const float scale = global ? (1.f / 3.f) : rsqrtf(5.f);
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* raw = which ? vraw : kraw;
        const float* hist = which ? vhist : khist;
        const float* sw = (which ? vw : kw) + (size_t) c * 4;
        const float x = raw[(size_t) tkn * LKD + c];
        const float h0 = conv_row(raw, hist, tkn, c, LKD, 3), h1 = conv_row(raw, hist, tkn, c, LKD, 2),
                    h2 = conv_row(raw, hist, tkn, c, LKD, 1);
        float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + x * sw[3];
        if (global) {
            const float* dt = (which ? vdyn : kdyn) + (size_t) tkn * 16 + h * 4;
            acc += x * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
        }
        float y = (x + acc) * scale;
        const float ss = block_sum(y * y, red);
        if (which == 0) { y *= fminf(1.f, qk_clip / (sqrtf(ss) + 1e-6f)); kc[slot] = __float2half(y); }
        else { y *= rsqrtf(ss / HD + eps); vc[slot] = __float2half(y); }
    }
}

// ---------------------------------------------------------------- flash attention (prefill)
// grid (ceil(M/32), 12 heads), 32 / QW warps x QW queries (QW = 4: 256 threads, twice the resident warps of QW = 8 at the
// same shared memory; 12-14% faster). Key tiles of 32 (lane = key). Scores: q (pre-scaled) . k + <r_q, relpT[dist]> for
// dist < 1024 (relative rows are only loaded for tiles that reach that close); window/causal masking; online softmax;
// sink (zero value) + sigmoid gate.
constexpr int FA_BQ = 32, FA_BK = 32;
struct FlashArgs {
    const float* q; const float* r;           // [M][12][128] (scaled), [M][12][16]
    const __half* kc; const __half* vc;       // cache [ring][4][128]
    const float* relpT;                       // [1024][16]
    const float* sink; const float* gate;     // [M][12], [M][1536]
    float* out;                               // [M][1536]
    int M, pos0, ring, win;                   // win: keys [pos - win + 1, pos]
};
template <int QW>
__global__ void __launch_bounds__(32 * (32 / QW)) k_flash_x(FlashArgs a) {
    constexpr int NT = 32 * (32 / QW), NW = 32 / QW;
    __shared__ __align__(16) float qs[FA_BQ][HD];
    __shared__ float rq[FA_BQ][DREL];
    __shared__ __align__(16) __half ks[HD][FA_BK + 2];
    __shared__ __align__(16) __half vs[FA_BK][HD];
    __shared__ float rel[FA_BQ + FA_BK][DREL];
    __shared__ float ps[NW][QW][FA_BK];
    const int h = blockIdx.y, kvh = h / GQA, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int qt0 = blockIdx.x * FA_BQ;
    const int nq = min(FA_BQ, a.M - qt0);
    for (int i = t; i < FA_BQ * HD; i += NT) {
        const int qi = i / HD, d = i % HD;
        qs[qi][d] = qi < nq ? a.q[((size_t) (qt0 + qi) * LQH + h) * HD + d] : 0.f;
    }
    for (int i = t; i < FA_BQ * DREL; i += NT) {
        const int qi = i / DREL, cc = i % DREL;
        rq[qi][cc] = qi < nq ? a.r[((size_t) (qt0 + qi) * LQH + h) * DREL + cc] : 0.f;
    }
    const int pfirst = a.pos0 + qt0, plast = a.pos0 + qt0 + nq - 1;
    const int kbeg = max(0, pfirst - a.win + 1), kend = plast;   // inclusive
    float m[QW], ls[QW], o[QW][4];
#pragma unroll
    for (int i = 0; i < QW; ++i) { m[i] = -1e30f; ls[i] = 0.f; o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    for (int kt = kbeg; kt <= kend; kt += FA_BK) {
        __syncthreads();
        // K (transposed) and V tiles
        for (int i = t; i < FA_BK * (HD / 8); i += NT) {
            const int kk = i / (HD / 8), d8 = (i % (HD / 8)) * 8, kp = kt + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp <= kend) {
                const size_t row = ((size_t) (kp % a.ring) * LKV + kvh) * HD + d8;
                kv = *(const uint4*) (a.kc + row); vv = *(const uint4*) (a.vc + row);
            }
            const __half* kh = (const __half*) &kv;
#pragma unroll
            for (int j = 0; j < 8; ++j) ks[d8 + j][kk] = kh[j];
            *(uint4*) &vs[kk][d8] = vv;
        }
        // relative rows for dist in [pfirst - (kt + 31), plast - kt]: index dist - dmin
        const int dmin = pfirst - (kt + FA_BK - 1);
        const bool near = dmin < REL_EXT;
        if (near) for (int i = t; i < (FA_BQ + FA_BK) * DREL; i += NT) {
            const int di = i / DREL, cc = i % DREL, dist = dmin + di;
            rel[di][cc] = (dist >= 0 && dist < REL_EXT) ? a.relpT[(size_t) dist * DREL + cc] : 0.f;
        }
        __syncthreads();
        // scores: warp w -> queries w*8..w*8+7, lane -> key kt + l
        const int kp = kt + l;
        float s[QW];
#pragma unroll
        for (int i = 0; i < QW; ++i) s[i] = 0.f;
#pragma unroll 4
        for (int d = 0; d < HD; d += 4) {
            const float k0 = __half2float(ks[d][l]), k1 = __half2float(ks[d + 1][l]), k2 = __half2float(ks[d + 2][l]), k3 = __half2float(ks[d + 3][l]);
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                const float4 qv = *(const float4*) &qs[w * QW + i][d];
                s[i] += qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
            }
        }
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            const int qi = w * QW + i, pos = a.pos0 + qt0 + qi;
            const int dist = pos - kp;
            const bool ok = qi < nq && kp <= pos && dist < a.win && kp >= 0;
            float b = 0.f;
            if (near && ok && dist < REL_EXT) {
                const float* rr = rel[dist - dmin];
#pragma unroll
                for (int cc = 0; cc < DREL; ++cc) b += rq[qi][cc] * rr[cc];
            }
            s[i] = ok ? s[i] + b : -1e30f;
        }
        // online softmax per query row (across lanes)
#pragma unroll
        for (int i = 0; i < QW; ++i) {
            float mx = s[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            const float p = s[i] > -1e29f ? __expf(s[i] - mn) : 0.f;
            const float cc = __expf(m[i] - mn);
            ls[i] = ls[i] * cc + warp_sum(p);
            m[i] = mn;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i][j] *= cc;
            ps[w][i][l] = p;
        }
        __syncwarp();
        // o[i][dims 4l..4l+3] += sum_k p[i][k] v[k]
#pragma unroll 4
        for (int kk = 0; kk < FA_BK; ++kk) {
            const uint2 vv = *(const uint2*) &vs[kk][4 * l];
            const float2 v01 = __half22float2(*(const __half2*) &vv.x), v23 = __half22float2(*(const __half2*) &vv.y);
#pragma unroll
            for (int i = 0; i < QW; ++i) {
                const float p = ps[w][i][kk];
                o[i][0] += p * v01.x; o[i][1] += p * v01.y; o[i][2] += p * v23.x; o[i][3] += p * v23.y;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < QW; ++i) {
        const int qi = w * QW + i;
        if (qi >= nq) continue;
        const size_t tk = (size_t) (qt0 + qi);
        const float sk = a.sink[tk * LQH + h];
        const float M = fmaxf(m[i], sk);
        const float c = __expf(m[i] - M);
        const float L = ls[i] * c + __expf(sk - M);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 4 * l + j;
            const float g = a.gate[tk * LQD + h * HD + d];
            a.out[tk * LQD + h * HD + d] = (o[i][j] * c / L) * (1.f / (1.f + __expf(-g)));
        }
    }
}


// fp16 (HFMA2) flash attention for prefill: same contract as k_flash. QK in half2 partial sums flushed to fp32 every
// FH_QF dims; P.V in half2 partials per 32-key tile flushed to fp32; online softmax in fp32. 32 KB smem -> 2 blocks/SM.
// Microbenchmark (2048 queries at 16k keys): 2.0x the fp32 kernel; relative output error 1.2e-3 (2.2e-3 with 64-dim flushes).
constexpr int FH_BQ = 32, FH_BK = 32, FH_QF = 16;
__global__ void __launch_bounds__(128, 2) k_flash_h(FlashArgs a) {
    __shared__ __align__(16) __half2 q2[FH_BQ][HD / 2];
    __shared__ __align__(16) __half2 ks2[FH_BK][HD / 2];   // 16-byte chunks swizzled: chunk c of key k at c ^ (k & 7)
    __shared__ __align__(16) __half vs[FH_BK][HD];
    __shared__ float rel[FH_BQ + FH_BK - 1][DREL];
    __shared__ __align__(16) __half2 ps2[4][FH_BK][8];
    const int h = blockIdx.y, kvh = h / GQA, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int qt0 = blockIdx.x * FH_BQ;
    const int nq = min(FH_BQ, a.M - qt0);
    for (int i = t; i < FH_BQ * (HD / 2); i += 128) {
        const int qi = i / (HD / 2), d2 = i % (HD / 2);
        float2 v = make_float2(0.f, 0.f);
        if (qi < nq) v = *(const float2*) (a.q + ((size_t) (qt0 + qi) * LQH + h) * HD + 2 * d2);
        q2[qi][d2] = __floats2half2_rn(v.x, v.y);
    }
    const int pfirst = a.pos0 + qt0, plast = a.pos0 + qt0 + nq - 1;
    const int kbeg = max(0, pfirst - a.win + 1), kend = plast;
    float m[8], ls[8], o[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { m[i] = -1e30f; ls[i] = 0.f; o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    for (int kt = kbeg; kt <= kend; kt += FH_BK) {
        __syncthreads();
        for (int i = t; i < FH_BK * (HD / 8); i += 128) {
            const int kk = i / (HD / 8), c = i % (HD / 8), kp = kt + kk;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp <= kend) {
                const size_t row = ((size_t) (kp % a.ring) * LKV + kvh) * HD + 8 * c;
                kv = *(const uint4*) (a.kc + row); vv = *(const uint4*) (a.vc + row);
            }
            ((uint4*) ks2[kk])[c ^ (kk & 7)] = kv;
            ((uint4*) vs[kk])[c] = vv;
        }
        const int dmin = pfirst - (kt + FH_BK - 1);
        const bool near = dmin < REL_EXT;
        if (near)
            for (int i = t; i < (FH_BQ + FH_BK - 1) * DREL; i += 128) {
                const int di = i / DREL, cc = i % DREL, dist = dmin + di;
                rel[di][cc] = (dist >= 0 && dist < REL_EXT) ? a.relpT[(size_t) dist * DREL + cc] : 0.f;
            }
        __syncthreads();
        const int kp = kt + l;
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = 0.f;
#pragma unroll
        for (int hf = 0; hf < HD / FH_QF; ++hf) {
            __half2 acc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = __float2half2_rn(0.f);
#pragma unroll
            for (int c = (FH_QF / 8) * hf; c < (FH_QF / 8) * (hf + 1); ++c) {
                const uint4 kc4 = ((const uint4*) ks2[l])[c ^ (l & 7)];
                const __half2 k0 = *(const __half2*) &kc4.x, k1 = *(const __half2*) &kc4.y, k2 = *(const __half2*) &kc4.z, k3 = *(const __half2*) &kc4.w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 qc = ((const uint4*) q2[w * 8 + i])[c];
                    acc[i] = __hfma2(*(const __half2*) &qc.x, k0, acc[i]);
                    acc[i] = __hfma2(*(const __half2*) &qc.y, k1, acc[i]);
                    acc[i] = __hfma2(*(const __half2*) &qc.z, k2, acc[i]);
                    acc[i] = __hfma2(*(const __half2*) &qc.w, k3, acc[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float2 f = __half22float2(acc[i]); s[i] += f.x + f.y; }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = w * 8 + i, pos = a.pos0 + qt0 + qi;
            const int dist = pos - kp;
            const bool ok = qi < nq && kp <= pos && dist < a.win && kp >= 0;
            float b = 0.f;
            if (near && ok && dist < REL_EXT) {
                const float* rr = rel[dist - dmin];
                const float4* rq = (const float4*) (a.r + ((size_t) (qt0 + qi) * LQH + h) * DREL);
#pragma unroll
                for (int c4 = 0; c4 < DREL / 4; ++c4) {
                    const float4 r4 = __ldg(rq + c4);
                    b += r4.x * rr[4 * c4] + r4.y * rr[4 * c4 + 1] + r4.z * rr[4 * c4 + 2] + r4.w * rr[4 * c4 + 3];
                }
            }
            s[i] = ok ? s[i] + b : -1e30f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float mx = s[i];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float mn = fmaxf(m[i], mx);
            const float p = s[i] > -1e29f ? __expf(s[i] - mn) : 0.f;
            const float cc = __expf(m[i] - mn);
            ls[i] = ls[i] * cc + warp_sum(p);
            m[i] = mn;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[i][j] *= cc;
            ps2[w][l][i] = __float2half2_rn(p);
        }
        __syncwarp();
        __half2 oa[8][2];
#pragma unroll
        for (int i = 0; i < 8; ++i) oa[i][0] = oa[i][1] = __float2half2_rn(0.f);
#pragma unroll 4
        for (int kk = 0; kk < FH_BK; ++kk) {
            const uint2 vv = *(const uint2*) &vs[kk][4 * l];
            const __half2 v01 = *(const __half2*) &vv.x, v23 = *(const __half2*) &vv.y;
            const uint4 pa = ((const uint4*) ps2[w][kk])[0], pb = ((const uint4*) ps2[w][kk])[1];
            const uint32_t pp[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 p2 = *(const __half2*) &pp[i];
                oa[i][0] = __hfma2(p2, v01, oa[i][0]);
                oa[i][1] = __hfma2(p2, v23, oa[i][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 a0 = __half22float2(oa[i][0]), a1 = __half22float2(oa[i][1]);
            o[i][0] += a0.x; o[i][1] += a0.y; o[i][2] += a1.x; o[i][3] += a1.y;
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = w * 8 + i;
        if (qi >= nq) continue;
        const size_t tk = (size_t) (qt0 + qi);
        const float sk = a.sink[tk * LQH + h];
        const float M = fmaxf(m[i], sk);
        const float c = __expf(m[i] - M);
        const float L = ls[i] * c + __expf(sk - M);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 4 * l + j;
            const float g = a.gate[tk * LQD + h * HD + d];
            a.out[tk * LQD + h * HD + d] = (o[i][j] * c / L) * (1.f / (1.f + __expf(-g)));
        }
    }
}

// ---------------------------------------------------------------- multi-block P2P all-reduce of M*D floats
// Block b owns a contiguous slice: writes it to the peer, raises its own flag on the peer, waits for the peer's flag,
// then sums. Remote atomics are not needed (one flag per block and parity buffer).
constexpr int ARM_NB = 64;
struct ArMArgs { const float* local; float* out; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                 unsigned seq; int n; };
__global__ void __launch_bounds__(512) k_allreduce_m(ArMArgs a) {
    const int b = blockIdx.x;
    const int per = ((a.n + ARM_NB - 1) / ARM_NB + 3) & ~3;
    const int i0 = b * per, i1 = min(a.n, i0 + per);
    const int buf = a.seq & 1;
    float* pr = a.peer_recv + (size_t) buf * a.n;
    const float* orc = a.own_recv + (size_t) buf * a.n;
    for (int i = i0 + threadIdx.x * 4; i < i1; i += blockDim.x * 4) *(float4*) (pr + i) = *(const float4*) (a.local + i);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + buf * ARM_NB + b) = a.seq;
        while (*(volatile const unsigned*) (a.own_flag + buf * ARM_NB + b) < a.seq) { }
        __threadfence();
    }
    __syncthreads();
    for (int i = i0 + threadIdx.x * 4; i < i1; i += blockDim.x * 4) {
        const float4 x = *(const float4*) (a.local + i);
        const float4 y = __ldcv((const float4*) (orc + i));
        *(float4*) (a.out + i) = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
}

}  // namespace k
}  // namespace duet
