// qw_prefill.cuh - batched (prefill) kernels for the Qwen3.5/3.8 engine: fp16 GEMM over p3 Q6_K weights (HFMA2 partial
// sums per 16-k scale block, fp32 accumulation), Gated DeltaNet conv + scan over a chunk, attention prep and causal
// flash attention (fp32 math, fp16 K/V), residual + rmsnorm.
#pragma once
#include "qw_kernels.cuh"

namespace duet {
namespace qk {

// ---------------------------------------------------------------- GEMM: Y[m][r] = sum_k X[m][k] * W[r][k]
// Block: 64 tokens x 128 rows, 256 threads, thread tile 4 tokens x 8 rows. W chunks (32 k) decode to (q - 32) / 32 in fp16
// (exact); the 16-k partials (fp16) are multiplied by d * sc * 32 in fp32.
constexpr int PG_BM = 64, PG_BN = 128, PG_BK = 32;
struct PSeg { const uint4* A; const uint2* B; const uint16_t* S; const float* D; float* y; int rows; int tile0; const uint4* Q; float tsc; };
// Q8_0 / Q4_0 rows (FMT 2 / 3): the 16 weights of half hb of chunk c as fp16 w * tsc, from the chunk's words
__device__ __forceinline__ void qx_load(const PSeg& S, size_t wb, int c, int hb, int FMT, uint4& wv, float& rd) {
    wv = (FMT == 2 && hb) ? __ldg(S.Q + wb + c) : __ldg(S.A + wb + c);
    rd = __ldg(S.D + wb + c);
}
__device__ __forceinline__ float qx_val(const uint4& wv, int hb, int FMT, int i) {   // integer value of weight i of the half
    const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
    if (FMT == 2) return (float) ((int) ((w[i >> 2] >> (8 * (i & 3))) & 0xFF) - 128);
    const uint32_t byte = (w[i >> 2] >> (8 * (i & 3))) & 0xFF;
    return (float) ((int) (hb ? (byte >> 4) : (byte & 15)) - 8);
}

struct PGemm { PSeg s[QG_MAXSEG]; int nseg; const float* x; int ldx; int K; int M; };

__device__ __forceinline__ void p3_group_q(uint32_t a, uint32_t b, uint32_t c, int* q) {
    q[0] = a & 63; q[1] = (a >> 6) & 63; q[2] = (a >> 12) & 63; q[3] = (a >> 18) & 63; q[4] = (a >> 24) & 63;
    q[5] = b & 63; q[6] = (b >> 6) & 63; q[7] = (b >> 12) & 63; q[8] = (b >> 18) & 63; q[9] = (b >> 24) & 63;
    q[10] = c & 63; q[11] = (c >> 6) & 63; q[12] = (c >> 12) & 63; q[13] = (c >> 18) & 63; q[14] = (c >> 24) & 63;
    q[15] = (a >> 30) | ((b >> 28) & 0xC) | ((c >> 26) & 0x30);
}

static __global__ void __launch_bounds__(256) k_pgemm(PGemm a) {
    __shared__ __align__(16) __half As[2][PG_BK][PG_BM];
    __shared__ __align__(16) __half Bs[2][PG_BK][PG_BN];
    __shared__ __align__(16) float Ss[2][2][PG_BN];
    int seg = 0;
    while (seg + 1 < a.nseg && (int) blockIdx.x >= a.s[seg + 1].tile0) ++seg;
    const PSeg& S = a.s[seg];
    const int n0 = ((int) blockIdx.x - S.tile0) * PG_BN, m0 = blockIdx.y * PG_BM;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int K = a.K, nch = K >> 5;
    // A loader: token ar = t >> 2, k [ak, ak + 8); B loader: row br = t >> 1, group hb = t & 1 (16 k)
    const int ar = t >> 2, ak = (t & 3) * 8, br = t >> 1, hb = t & 1;
    const bool arow_ok = m0 + ar < a.M;
    const float* Ap = a.x + (size_t) (m0 + ar) * a.ldx + ak;
    const bool brow_ok = n0 + br < S.rows;
    const size_t wbase = (size_t) (brow_ok ? n0 + br : 0) * nch;
    float4 ra0, ra1; uint32_t w0, w1, w2; uint32_t rs; float rd;
    auto load = [&](int c) {   // chunk c (k0 = 32 c)
        if (arow_ok) { ra0 = __ldg((const float4*) (Ap + c * 32)); ra1 = __ldg((const float4*) (Ap + c * 32 + 4)); }
        else ra0 = ra1 = make_float4(0.f, 0.f, 0.f, 0.f);
        const uint4 A4 = __ldg(S.A + wbase + c);
        if (hb == 0) { w0 = A4.x; w1 = A4.y; w2 = A4.z; }
        else { const uint2 B2 = __ldg(S.B + wbase + c); w0 = A4.w; w1 = B2.x; w2 = B2.y; }
        rs = __ldg(S.S + wbase + c);
        rd = __ldg(S.D + (wbase + c) / 8);
    };
    auto store = [&](int b) {
        const float av[8] = {ra0.x, ra0.y, ra0.z, ra0.w, ra1.x, ra1.y, ra1.z, ra1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) As[b][ak + i][ar] = __float2half_rn(av[i]);
        int q[16];
        p3_group_q(w0, w1, w2, q);
#pragma unroll
        for (int i = 0; i < 16; ++i) Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn((float) (q[i] - 32) * 0.03125f) : __float2half_rn(0.f);
        const int sc = (int) (int8_t) (hb ? (rs >> 8) : (rs & 0xFF));
        Ss[b][hb][br] = brow_ok ? rd * (float) sc * 32.f : 0.f;
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    for (int c = 0; c < nch; ++c) {
        const bool more = c + 1 < nch;
        if (more) load(c + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 p[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
#pragma unroll
            for (int k2 = 0; k2 < 16; ++k2) {
                const int kk = h * 16 + k2;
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
            const float4 s0 = *(const float4*) &Ss[buf][h][tx * 4];
            const float4 s1 = *(const float4*) &Ss[buf][h][64 + tx * 4];
            const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[i][j]); acc[i][2 * j] += f.x * sv[2 * j]; acc[i][2 * j + 1] += f.y * sv[2 * j + 1]; }
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= a.M) continue;
        float* y = S.y + (size_t) m * S.rows;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < S.rows) y[n] = acc[i][j];
        }
    }
}

// v2: X in fp16 (Xh[m][ldx]); weights decode two at a time to fp16 with the 0x6400 magic, the int8 sub-block scale folded
// in: w' = (q - 32) * sc / 4096 (one fp16 rounding), partials flushed per FL k (FL = 32: one flush per chunk) with d * 4096.
template <int FL, int FMT = 0>
static __global__ void __launch_bounds__(256) k_pgemm2(PGemm a, const __half* __restrict__ Xh) {
    __shared__ __align__(16) __half As[2][PG_BK][PG_BM];
    __shared__ __align__(16) __half Bs[2][PG_BK][PG_BN];
    __shared__ __align__(16) float Ds[2][PG_BN];
    int seg = 0;
    while (seg + 1 < a.nseg && (int) blockIdx.x >= a.s[seg + 1].tile0) ++seg;
    const PSeg& S = a.s[seg];
    const int n0 = ((int) blockIdx.x - S.tile0) * PG_BN, m0 = blockIdx.y * PG_BM;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int K = a.K, nch = K >> 5;
    const int ar = t >> 2, ak = (t & 3) * 8, br = t >> 1, hb = t & 1;
    const bool arow_ok = m0 + ar < a.M;
    const __half* Ap = Xh + (size_t) (m0 + ar) * a.ldx + ak;
    const bool brow_ok = n0 + br < S.rows;
    const size_t wbase = (size_t) (brow_ok ? n0 + br : 0) * nch;
    uint4 ra; uint32_t w0, w1, w2; uint32_t rs; float rd; uint4 qw;
    auto load = [&](int c) {
        ra = arow_ok ? __ldg((const uint4*) (Ap + c * 32)) : make_uint4(0, 0, 0, 0);
        if (FMT != 0) { qx_load(S, wbase, c, hb, FMT, qw, rd); return; }
        const uint4 A4 = __ldg(S.A + wbase + c);
        if (hb == 0) { w0 = A4.x; w1 = A4.y; w2 = A4.z; }
        else { const uint2 B2 = __ldg(S.B + wbase + c); w0 = A4.w; w1 = B2.x; w2 = B2.y; }
        rs = __ldg(S.S + wbase + c);
        rd = __ldg(S.D + (wbase + c) / 8);
    };
    auto store = [&](int b) {
        const __half* ah = (const __half*) &ra;
#pragma unroll
        for (int i = 0; i < 8; ++i) As[b][ak + i][ar] = ah[i];
        if (FMT != 0) {
            const float f = rd * S.tsc;
#pragma unroll
            for (int i = 0; i < 16; ++i) Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn(qx_val(qw, hb, FMT, i) * f) : __float2half_rn(0.f);
            if (hb == 0) Ds[b][br] = brow_ok ? 1.f / S.tsc : 0.f;
            return;
        }
        int q[16];
        p3_group_q(w0, w1, w2, q);
        const float sc = (float) (int) (int8_t) (hb ? (rs >> 8) : (rs & 0xFF)) * (1.f / 4096.f);
        // (q - 32) * sc / 4096 in fp16: pairs via magic 1024 + q (exact), then one fma in fp32 -> fp16 rounding
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const uint32_t w = (uint32_t) q[i] | ((uint32_t) q[i + 1] << 16) | 0x64006400u;
            const __half2 h = *(const __half2*) &w;
            const float2 f = __half22float2(h);
            const float v0 = (f.x - 1056.f) * sc, v1 = (f.y - 1056.f) * sc;
            Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn(v0) : __float2half_rn(0.f);
            Bs[b][hb * 16 + i + 1][br] = brow_ok ? __float2half_rn(v1) : __float2half_rn(0.f);
        }
        if (hb == 0) Ds[b][br] = brow_ok ? rd * 4096.f : 0.f;
    };
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    for (int c = 0; c < nch; ++c) {
        const bool more = c + 1 < nch;
        if (more) load(c + 1);
#pragma unroll
        for (int h = 0; h < 32 / FL; ++h) {
            __half2 p[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
#pragma unroll
            for (int k2 = 0; k2 < FL; ++k2) {
                const int kk = h * FL + k2;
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
            const float4 s0 = *(const float4*) &Ds[buf][tx * 4];
            const float4 s1 = *(const float4*) &Ds[buf][64 + tx * 4];
            const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[i][j]); acc[i][2 * j] = fmaf(f.x, sv[2 * j], acc[i][2 * j]); acc[i][2 * j + 1] = fmaf(f.y, sv[2 * j + 1], acc[i][2 * j + 1]); }
        }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= a.M) continue;
        float* y = S.y + (size_t) m * S.rows;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < S.rows) y[n] = acc[i][j];
        }
    }
}
// v4: block 128 tokens x 128 rows, 256 threads, thread tile 8 tokens x 8 rows; FL-k fp16 partials; native half decode.
template <int FL, int FMT = 0>
static __global__ void __launch_bounds__(256) k_pgemm4(PGemm a, const __half* __restrict__ Xh) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ __align__(16) __half As[2][BK][BM];
    __shared__ __align__(16) __half Bs[2][BK][BN];
    __shared__ __align__(16) float Ds[2][BN];
    int seg = 0;
    while (seg + 1 < a.nseg && (int) blockIdx.x >= a.s[seg + 1].tile0) ++seg;
    const PSeg& S = a.s[seg];
    const int n0 = ((int) blockIdx.x - S.tile0) * BN, m0 = blockIdx.y * BM;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int K = a.K, nch = K >> 5;
    // A loader: 128 tokens x 32 k halves = 512 uint4 -> 2 per thread: token ar = t >> 1, k [16 (t&1), +16)
    const int ar = t >> 1, ak = (t & 1) * 16, br = t >> 1, hb = t & 1;
    const bool arow_ok = m0 + ar < a.M;
    const __half* Ap = Xh + (size_t) (m0 + ar) * a.ldx + ak;
    const bool brow_ok = n0 + br < S.rows;
    const size_t wbase = (size_t) (brow_ok ? n0 + br : 0) * nch;
    uint4 ra0, ra1; uint32_t w0, w1, w2; uint32_t rs; float rd; uint4 qw;
    auto load = [&](int c) {
        if (arow_ok) { ra0 = __ldg((const uint4*) (Ap + c * 32)); ra1 = __ldg((const uint4*) (Ap + c * 32 + 8)); }
        else ra0 = ra1 = make_uint4(0, 0, 0, 0);
        if (FMT != 0) { qx_load(S, wbase, c, hb, FMT, qw, rd); return; }
        const uint4 A4 = __ldg(S.A + wbase + c);
        if (hb == 0) { w0 = A4.x; w1 = A4.y; w2 = A4.z; }
        else { const uint2 B2 = __ldg(S.B + wbase + c); w0 = A4.w; w1 = B2.x; w2 = B2.y; }
        rs = __ldg(S.S + wbase + c);
        rd = __ldg(S.D + (wbase + c) / 8);
    };
    auto store = [&](int b) {
        const __half* ah0 = (const __half*) &ra0; const __half* ah1 = (const __half*) &ra1;
#pragma unroll
        for (int i = 0; i < 8; ++i) { As[b][ak + i][ar] = ah0[i]; As[b][ak + 8 + i][ar] = ah1[i]; }
        if (FMT != 0) {
            const float f = rd * S.tsc;
#pragma unroll
            for (int i = 0; i < 16; ++i) Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn(qx_val(qw, hb, FMT, i) * f) : __float2half_rn(0.f);
            if (hb == 0) Ds[b][br] = brow_ok ? 1.f / S.tsc : 0.f;
            return;
        }
        // pairs (q_k, q_k+1) -> half2 (1024 + q) via magic, then (h - 1056) * sc/4096 in fp16 (exact sub, one rounding)
        const int sci = (int) (int8_t) (hb ? (rs >> 8) : (rs & 0xFF));
        const __half2 sc2 = __float2half2_rn((float) sci * (1.f / 4096.f));
        const __half2 off = __float2half2_rn(1056.f);
        const uint32_t ah = w0 >> 16, bh = w1 >> 16, ch = w2 >> 16;
        uint32_t pr[8];
        pr[0] = (w0 & 63u) | ((w0 << 10) & 0x3F0000u);            // q0, q1
        pr[1] = ((w0 >> 12) & 63u) | ((ah << 14) & 0x3F0000u);     // q2, q3 (q3 = bits 18..23 = ah bits 2..7)
        pr[2] = ((ah >> 8) & 63u) | ((w1 << 16) & 0x3F0000u);      // q4, q5
        pr[3] = ((w1 >> 6) & 63u) | ((w1 << 4) & 0x3F0000u);       // q6, q7  (q7 = bits 12..17 -> 16..21)
        pr[4] = ((bh >> 2) & 63u) | ((bh << 8) & 0x3F0000u);       // q8 (18..23), q9 (24..29 -> bh 8..13 -> 16..21)
        pr[5] = (w2 & 63u) | ((w2 << 10) & 0x3F0000u);             // q10, q11
        pr[6] = ((w2 >> 12) & 63u) | ((ch << 14) & 0x3F0000u);     // q12, q13
        const uint32_t q15 = (w0 >> 30) | ((w1 >> 28) & 0xCu) | ((w2 >> 26) & 0x30u);
        pr[7] = ((ch >> 8) & 63u) | (q15 << 16);                   // q14, q15
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = pr[i] | 0x64006400u;
            __half2 h = __hmul2(__hsub2(*(const __half2*) &w, off), sc2);
            if (!brow_ok) h = __float2half2_rn(0.f);
            Bs[b][hb * 16 + 2 * i][br] = __low2half(h);
            Bs[b][hb * 16 + 2 * i + 1][br] = __high2half(h);
        }
        if (hb == 0) Ds[b][br] = brow_ok ? rd * 4096.f : 0.f;
    };
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    const int nfl = FL / 32;   // chunks per flush (FL multiple of 32), FL = 16: two flushes per chunk
    int cnt = 0;
    __half2 p[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = __float2half2_rn(0.f);
    auto flush = [&](int b) {
        const float4 s0 = *(const float4*) &Ds[b][tx * 4];
        const float4 s1 = *(const float4*) &Ds[b][64 + tx * 4];
        const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(p[i][j]);
                acc[i][2 * j] = fmaf(f.x, sv[2 * j], acc[i][2 * j]); acc[i][2 * j + 1] = fmaf(f.y, sv[2 * j + 1], acc[i][2 * j + 1]);
                p[i][j] = __float2half2_rn(0.f);
            }
    };
    for (int c = 0; c < nch; ++c) {
        const bool more = c + 1 < nch;
        if (more) load(c + 1);
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const uint4 a8 = *(const uint4*) &As[buf][kk][ty * 8];
            const uint2 b0 = *(const uint2*) &Bs[buf][kk][tx * 4];
            const uint2 b1 = *(const uint2*) &Bs[buf][kk][64 + tx * 4];
            const __half2* a2 = (const __half2*) &a8;
            const __half2 av[8] = {__low2half2(a2[0]), __high2half2(a2[0]), __low2half2(a2[1]), __high2half2(a2[1]),
                                   __low2half2(a2[2]), __high2half2(a2[2]), __low2half2(a2[3]), __high2half2(a2[3])};
            const __half2 bv[4] = {*(const __half2*) &b0.x, *(const __half2*) &b0.y, *(const __half2*) &b1.x, *(const __half2*) &b1.y};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
            if (FL == 16 && kk == 15) flush(buf);
        }
        if (FL <= 32 || ++cnt == nfl || !more || ((c + 1) & 7) == 0) { flush(buf); cnt = 0; }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + ty * 8 + i;
        if (m >= a.M) continue;
        float* y = S.y + (size_t) m * S.rows;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < S.rows) y[n] = acc[i][j];
        }
    }
}

// small chunks (M <= 16): 16 tokens x 128 rows per block, thread tile 1 token x 8 rows; same weight decode / flush per
// 32 k as k_pgemm2 (identical numerics), streaming-bound.
template <int FMT = 0>
static __global__ void __launch_bounds__(256) k_pgemm_s(PGemm a, const __half* __restrict__ Xh) {
    constexpr int BM = 16, BN = 128;
    __shared__ __align__(16) __half As[2][32][BM];
    __shared__ __align__(16) __half Bs[2][32][BN];
    __shared__ __align__(16) float Ds[2][BN];
    int seg = 0;
    while (seg + 1 < a.nseg && (int) blockIdx.x >= a.s[seg + 1].tile0) ++seg;
    const PSeg& S = a.s[seg];
    const int n0 = ((int) blockIdx.x - S.tile0) * BN, m0 = blockIdx.y * BM;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int K = a.K, nch = K >> 5;
    const int ar = (t & 63) >> 2, ak = (t & 3) * 8, br = t >> 1, hb = t & 1;
    const bool aload = t < 64;
    const bool arow_ok = aload && m0 + ar < a.M;
    const __half* Ap = Xh + (size_t) (m0 + ar) * a.ldx + ak;
    const bool brow_ok = n0 + br < S.rows;
    const size_t wbase = (size_t) (brow_ok ? n0 + br : 0) * nch;
    uint4 ra; uint32_t w0, w1, w2; uint32_t rs; float rd; uint4 qw;
    auto load = [&](int c) {
        ra = arow_ok ? __ldg((const uint4*) (Ap + c * 32)) : make_uint4(0, 0, 0, 0);
        if (FMT != 0) { qx_load(S, wbase, c, hb, FMT, qw, rd); return; }
        const uint4 A4 = __ldg(S.A + wbase + c);
        if (hb == 0) { w0 = A4.x; w1 = A4.y; w2 = A4.z; }
        else { const uint2 B2 = __ldg(S.B + wbase + c); w0 = A4.w; w1 = B2.x; w2 = B2.y; }
        rs = __ldg(S.S + wbase + c);
        rd = __ldg(S.D + (wbase + c) / 8);
    };
    auto store = [&](int b) {
        if (aload) {
            const __half* ah = (const __half*) &ra;
#pragma unroll
            for (int i = 0; i < 8; ++i) As[b][ak + i][ar] = ah[i];
        }
        if (FMT != 0) {
            const float f = rd * S.tsc;
#pragma unroll
            for (int i = 0; i < 16; ++i) Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn(qx_val(qw, hb, FMT, i) * f) : __float2half_rn(0.f);
            if (hb == 0) Ds[b][br] = brow_ok ? 1.f / S.tsc : 0.f;
            return;
        }
        int q[16];
        p3_group_q(w0, w1, w2, q);
        const float sc = (float) (int) (int8_t) (hb ? (rs >> 8) : (rs & 0xFF)) * (1.f / 4096.f);
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const uint32_t w = (uint32_t) q[i] | ((uint32_t) q[i + 1] << 16) | 0x64006400u;
            const __half2 h = *(const __half2*) &w;
            const float2 f = __half22float2(h);
            const float v0 = (f.x - 1056.f) * sc, v1 = (f.y - 1056.f) * sc;
            Bs[b][hb * 16 + i][br] = brow_ok ? __float2half_rn(v0) : __float2half_rn(0.f);
            Bs[b][hb * 16 + i + 1][br] = brow_ok ? __float2half_rn(v1) : __float2half_rn(0.f);
        }
        if (hb == 0) Ds[b][br] = brow_ok ? rd * 4096.f : 0.f;
    };
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    load(0); store(0);
    __syncthreads();
    int buf = 0;
    for (int c = 0; c < nch; ++c) {
        const bool more = c + 1 < nch;
        if (more) load(c + 1);
        __half2 p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) p[j] = __float2half2_rn(0.f);
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const __half av = As[buf][kk][ty];
            const __half2 a2 = __halves2half2(av, av);
            const uint2 b0 = *(const uint2*) &Bs[buf][kk][tx * 4];
            const uint2 b1 = *(const uint2*) &Bs[buf][kk][64 + tx * 4];
            p[0] = __hfma2(a2, *(const __half2*) &b0.x, p[0]); p[1] = __hfma2(a2, *(const __half2*) &b0.y, p[1]);
            p[2] = __hfma2(a2, *(const __half2*) &b1.x, p[2]); p[3] = __hfma2(a2, *(const __half2*) &b1.y, p[3]);
        }
        const float4 s0 = *(const float4*) &Ds[buf][tx * 4];
        const float4 s1 = *(const float4*) &Ds[buf][64 + tx * 4];
        const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(p[j]); acc[2 * j] = fmaf(f.x, sv[2 * j], acc[2 * j]); acc[2 * j + 1] = fmaf(f.y, sv[2 * j + 1], acc[2 * j + 1]); }
        if (more) { store(buf ^ 1); __syncthreads(); buf ^= 1; }
    }
    const int m = m0 + ty;
    if (m < a.M) {
        float* y = S.y + (size_t) m * S.rows;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < S.rows) y[n] = acc[j];
        }
    }
}
static __global__ void k_to_half(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *(const float4*) (x + i);
        *(__half2*) (y + i) = __floats2half2_rn(v.x, v.y);
        *(__half2*) (y + i + 2) = __floats2half2_rn(v.z, v.w);
    } else for (size_t k = i; k < n; ++k) y[k] = __float2half_rn(x[k]);
}

// f32 weights (small matrices): block (256 threads) per (row, token): Y[m][r] = <X[m], W[r]>
static __global__ void __launch_bounds__(256) k_gemm_f32(const float* __restrict__ W, int rows, const float* __restrict__ X, int ldx, int K, int M, float* __restrict__ Y) {
    __shared__ float red[32];
    const int r = blockIdx.x, m = blockIdx.y;
    float s = 0.f;
    for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
        const float4 w = __ldg((const float4*) (W + (size_t) r * K + k)), x = __ldg((const float4*) (X + (size_t) m * ldx + k));
        s = fmaf(w.x, x.x, s); s = fmaf(w.y, x.y, s); s = fmaf(w.z, x.z, s); s = fmaf(w.w, x.w, s);
    }
    s = block_sum(s, red);
    if (threadIdx.x == 0) Y[(size_t) m * rows + r] = s;
}

// ---------------------------------------------------------------- embedding of M tokens (grid M) + rmsnorm
// tok < 0: row (-tok - 1) of img (a picture's embedding row, [D] fp32 in mapped host memory) instead of the table
static __global__ void __launch_bounds__(256) k_embed_q6k_m(const uint8_t* __restrict__ emb, const int32_t* __restrict__ tok, int D,
                                                    float* __restrict__ X, float* __restrict__ XN, const float* __restrict__ w, float eps,
                                                    const float* __restrict__ img = nullptr) {
    __shared__ float red[32];
    __shared__ uint32_t srow[QE_ROW_WORDS];
    const int m = blockIdx.x;
    const int t = tok[m];
    const int nb = D / 256;
    float* x = X + (size_t) m * D;
    float ss = 0.f;
    if (t < 0) {
        const float* r = img + (size_t) (-t - 1) * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = r[i]; x[i] = v; ss += v * v; }
        ss = block_sum(ss, red);
        const float scale = 1.f / sqrtf(ss / (float) D + eps);
        float* xn = XN + (size_t) m * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) xn[i] = (x[i] * scale) * w[i];
        return;
    }
    const uint8_t* row = emb_row(emb, t, nb, srow);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = row + b * 210;
        const uint8_t* ql = B; const uint8_t* qh = B + 128; const int8_t* sc = (const int8_t*) (B + 192);
        const float d = __half2float(*(const __half*) (B + 208));
        const int y = threadIdx.x;
        const int n = y / 128, r = y % 128, l = r % 32, quad = r / 32;
        const uint8_t* qln = ql + 64 * n; const uint8_t* qhn = qh + 32 * n;
        int q;
        switch (quad) {
            case 0: q = (qln[l] & 0xF) | (((qhn[l] >> 0) & 3) << 4); break;
            case 1: q = (qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4); break;
            case 2: q = (qln[l] >> 4) | (((qhn[l] >> 4) & 3) << 4); break;
            default: q = (qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3) << 4); break;
        }
        const int is = 8 * n + l / 16 + 2 * quad;
        const float v = (d * (float) sc[is]) * (float) (q - 32);
        x[b * 256 + y] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float scale = 1.f / sqrtf(ss / (float) D + eps);
    float* xn = XN + (size_t) m * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xn[i] = (x[i] * scale) * w[i];
}

// X[m] += (P[m] (+ P2[m]) + R[m]); XN[m] = rmsnorm(X[m]) * w. grid M, 256 threads. The own partial is summed first so
// that both GPUs add the same two values (in either order).
static __global__ void __launch_bounds__(256) k_res_norm_m(float* __restrict__ X, const float* __restrict__ P, const float* __restrict__ P2,
                                                   const float* __restrict__ R, float* __restrict__ XN, const float* __restrict__ w, int D, float eps) {
    __shared__ float red[32];
    const size_t o = (size_t) blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float own = P2 ? P[o + i] + P2[o + i] : P[o + i];
        const float xv = X[o + i] + (own + R[o + i]);
        X[o + i] = xv;
        ss += xv * xv;
    }
    ss = block_sum(ss, red);
    const float scale = 1.f / sqrtf(ss / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) XN[o + i] = (X[o + i] * scale) * w[i];
}
// small chunks: kernel all-reduce through P2P stores, one block per row with its own flag (flags [2][rows]):
// X[m] += P[m] + peer P[m]; XN[m] = rmsnorm(X[m]) * w. seq is a host counter (strictly increasing per call).
struct ArMArgs { const float* P; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                 unsigned seq; int buf; int D; int maxM; float* X; float* XN; const float* w; float eps; };
static __global__ void __launch_bounds__(256) k_ar_res_norm_m(ArMArgs a) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const size_t o = (size_t) m * a.D;
    float* pr = a.peer_recv + (size_t) a.buf * a.maxM * a.D + o;
    const float* orc = a.own_recv + (size_t) a.buf * a.maxM * a.D + o;
    for (int i = threadIdx.x * 4; i < a.D; i += blockDim.x * 4) {
        const float4 v = *(const float4*) (a.P + o + i);
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(pr + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + a.buf * a.maxM + m) = a.seq;
        unsigned v;
        do { v = *(volatile unsigned*) (a.own_flag + a.buf * a.maxM + m); } while (v < a.seq);
        __threadfence();
    }
    __syncthreads();
    float ss = 0.f;
    for (int i = threadIdx.x; i < a.D; i += blockDim.x) {
        const float xv = a.X[o + i] + (a.P[o + i] + *(volatile const float*) (orc + i));
        a.X[o + i] = xv;
        ss += xv * xv;
    }
    ss = block_sum(ss, red);
    const float scale = 1.f / sqrtf(ss / (float) a.D + a.eps);
    for (int i = threadIdx.x; i < a.D; i += blockDim.x) a.XN[o + i] = (a.X[o + i] * scale) * a.w[i];
}
// MTP inputs: Y[m] = rmsnorm(m == 0 ? first : rows[m - 1]) * w   (grid M, 256 threads)
static __global__ void __launch_bounds__(256) k_rows_norm(const float* __restrict__ first, const float* __restrict__ rows, int M, int D,
                                                  float* __restrict__ Y, const float* __restrict__ w, float eps) {
    __shared__ float red[32];
    const int m = blockIdx.x;
    const float* x = m == 0 ? first : rows + (size_t) (m - 1) * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    const float scale = 1.f / sqrtf(ss / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) Y[(size_t) m * D + i] = (x[i] * scale) * w[i];
}
// own partial sum (when two K halves were used) before the exchange
static __global__ void k_add2(float* __restrict__ P, const float* __restrict__ P2, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) P[i] += P2[i];
}

// ---------------------------------------------------------------- Gated DeltaNet over a chunk
// conv: one thread per channel, sequential over the M tokens; QKV[m][C] -> OUT[m][C]; history (3 x C) advances.
// snap (0 < snap <= M): the history after `snap` tokens is also written to snap_hist
static __global__ void k_gdn_conv_m(const float* __restrict__ QKV, float* __restrict__ hist, const float* __restrict__ w, float* __restrict__ OUT, int C, int M,
                             int snap = 0, float* __restrict__ snap_hist = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float4 wc = ((const float4*) w)[c];
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    for (int m = 0; m < M; ++m) {
        if (m == snap && snap_hist) { snap_hist[c] = h0; snap_hist[C + c] = h1; snap_hist[2 * C + c] = h2; }
        const float xv = QKV[(size_t) m * C + c];
        float s = 0.f;
        s += h0 * wc.x; s += h1 * wc.y; s += h2 * wc.z; s += xv * wc.w;
        OUT[(size_t) m * C + c] = s / (1.f + expf(-s));
        h0 = h1; h1 = h2; h2 = xv;
    }
    if (snap == M && snap_hist) { snap_hist[c] = h0; snap_hist[C + c] = h1; snap_hist[2 * C + c] = h2; }
    hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
}
// scan: one block per local value head (512 threads, same layout as k_gdn_step), state in registers across the tokens.
// QKVc[m][C] conv outputs, Z[m][nvh*128], AL/BE[m][nvh]; Y[m][nvh*128].
struct GdnScanArgs { const float* qkv; const float* z; const float* alpha; const float* beta; const float* dt; const float* A;
                     const float* norm_w; float* S; float* y; int nkh; int nvh; int C; int M; float eps; };
static __global__ void __launch_bounds__(512) k_gdn_scan(GdnScanArgs a) {
    __shared__ float q[128], k[128], part[4][128], red[32];
    const int h = blockIdx.x, t = threadIdx.x, j = t & 127, qq = t >> 7;
    const int kh = h % a.nkh;
    float* S = a.S + (size_t) h * 128 * 128;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = S[(qq * 32 + r) * 128 + j];
    const float dtv = a.dt[h], Av = a.A[h];
    const int nz = a.nvh * 128;
    for (int m = 0; m < a.M; ++m) {
        const float* row = a.qkv + (size_t) m * a.C;
        float vq = 0.f, vk = 0.f;
        if (t < 128) { vq = row[kh * 128 + t]; vk = row[a.nkh * 128 + kh * 128 + t]; }
        const float sq = block_sum(t < 128 ? vq * vq : 0.f, red);
        const float sk = block_sum(t < 128 ? vk * vk : 0.f, red);
        if (t < 128) {
            const float n = 128.f;
            q[t] = (vq * (1.f / sqrtf(sq / n + a.eps / n))) * (1.f / sqrtf(n));
            k[t] = (vk * (1.f / sqrtf(sk / n + a.eps / n))) * (1.f / sqrtf(n));
        }
        __syncthreads();
        const float al = a.alpha[(size_t) m * a.nvh + h] + dtv;
        const float sp = al > 20.f ? al : logf(1.f + expf(al));
        const float decay = expf(sp * Av);
        const float beta = 1.f / (1.f + expf(-a.beta[(size_t) m * a.nvh + h]));
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) { s[r] = s[r] * decay; kv = fmaf(s[r], k[qq * 32 + r], kv); }
        part[qq][j] = kv;
        __syncthreads();
        const float kvm = ((part[0][j] + part[1][j]) + part[2][j]) + part[3][j];
        const float delta = (row[2 * a.nkh * 128 + h * 128 + j] - kvm) * beta;
        float o = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) { s[r] = fmaf(k[qq * 32 + r], delta, s[r]); o = fmaf(s[r], q[qq * 32 + r], o); }
        __syncthreads();
        part[qq][j] = o;
        __syncthreads();
        float ov = 0.f;
        if (t < 128) ov = (((part[0][j] + part[1][j]) + part[2][j]) + part[3][j]) * (1.f / sqrtf(128.f));
        const float ss = block_sum(t < 128 ? ov * ov : 0.f, red);
        if (t < 128) {
            const float scale = 1.f / sqrtf(ss / 128.f + a.eps);
            const float zv = a.z[(size_t) m * nz + h * 128 + j];
            a.y[(size_t) m * nz + h * 128 + j] = ((ov * scale) * a.norm_w[j]) * (zv / (1.f + expf(-zv)));
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) S[(qq * 32 + r) * 128 + j] = s[r];
}

// v2 scan in three passes: (1) parallel: l2-normalized q, k per (token, key head) and decay, beta per (token, value head);
// (2) sequential state update with only the state math (3 barriers per token); (3) parallel gated rmsnorm of the outputs.
struct GdnPrepArgs { const float* qkv; const float* alpha; const float* beta; const float* dt; const float* A;
                     float* qn; float* kn; float2* db; int nkh; int nvh; int C; float eps; };
// grid (M, nkh), 128 threads
static __global__ void __launch_bounds__(128) k_gdn_prep_m(GdnPrepArgs a) {
    __shared__ float red[32];
    const int m = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const float* row = a.qkv + (size_t) m * a.C;
    const float vq = row[kh * 128 + t], vk = row[a.nkh * 128 + kh * 128 + t];
    const float sq = block_sum(vq * vq, red);
    const float sk = block_sum(vk * vk, red);
    const float n = 128.f;
    a.qn[((size_t) m * a.nkh + kh) * 128 + t] = (vq * (1.f / sqrtf(sq / n + a.eps / n))) * (1.f / sqrtf(n));
    a.kn[((size_t) m * a.nkh + kh) * 128 + t] = (vk * (1.f / sqrtf(sk / n + a.eps / n))) * (1.f / sqrtf(n));
    // value heads using this key head: h = kh + nkh * r
    if (t < a.nvh / a.nkh) {
        const int h = kh + a.nkh * t;
        const float al = a.alpha[(size_t) m * a.nvh + h] + a.dt[h];
        const float sp = al > 20.f ? al : logf(1.f + expf(al));
        a.db[(size_t) m * a.nvh + h] = make_float2(expf(sp * a.A[h]), 1.f / (1.f + expf(-a.beta[(size_t) m * a.nvh + h])));
    }
}
struct GdnScan2Args { const float* qn; const float* kn; const float2* db; const float* qkv; float* S; float* o; int nkh; int nvh; int C; int M;
                      int snap; float* snap_S; };   // snap (0 < snap <= M): state after `snap` tokens also to snap_S
static __global__ void __launch_bounds__(512) k_gdn_scan2(GdnScan2Args a) {
    __shared__ float q[2][128], k[2][128], part[2][4][128];
    const int h = blockIdx.x, t = threadIdx.x, j = t & 127, qq = t >> 7;
    const int kh = h % a.nkh;
    float* S = a.S + (size_t) h * 128 * 128;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = S[(qq * 32 + r) * 128 + j];
    const int vo = 2 * a.nkh * 128 + h * 128 + j;
    if (t < 128) q[0][t] = a.qn[(size_t) kh * 128 + t];
    else if (t < 256) k[0][t - 128] = a.kn[(size_t) kh * 128 + t - 128];
    float2 dbv = a.db[h];
    float vv = a.qkv[vo];
    __syncthreads();
    for (int m = 0; m < a.M; ++m) {
        if (m == a.snap && a.snap_S) {
#pragma unroll
            for (int r = 0; r < 32; ++r) a.snap_S[(size_t) h * 128 * 128 + (qq * 32 + r) * 128 + j] = s[r];
        }
        const int b = m & 1;
        // prefetch token m + 1 into the other buffers
        float vn = 0.f; float2 dbn = dbv;
        if (m + 1 < a.M) {
            if (t < 128) q[b ^ 1][t] = a.qn[((size_t) (m + 1) * a.nkh + kh) * 128 + t];
            else if (t < 256) k[b ^ 1][t - 128] = a.kn[((size_t) (m + 1) * a.nkh + kh) * 128 + t - 128];
            dbn = a.db[(size_t) (m + 1) * a.nvh + h];
            vn = a.qkv[(size_t) (m + 1) * a.C + vo];
        }
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) { s[r] = s[r] * dbv.x; kv = fmaf(s[r], k[b][qq * 32 + r], kv); }
        part[0][qq][j] = kv;
        __syncthreads();
        const float kvm = ((part[0][0][j] + part[0][1][j]) + part[0][2][j]) + part[0][3][j];
        const float delta = (vv - kvm) * dbv.y;
        float o = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) { s[r] = fmaf(k[b][qq * 32 + r], delta, s[r]); o = fmaf(s[r], q[b][qq * 32 + r], o); }
        part[1][qq][j] = o;
        __syncthreads();
        if (t < 128) a.o[(size_t) m * a.nvh * 128 + h * 128 + j] = (((part[1][0][j] + part[1][1][j]) + part[1][2][j]) + part[1][3][j]) * (1.f / sqrtf(128.f));
        dbv = dbn; vv = vn;
    }
    if (a.snap == a.M && a.snap_S) {
#pragma unroll
        for (int r = 0; r < 32; ++r) a.snap_S[(size_t) h * 128 * 128 + (qq * 32 + r) * 128 + j] = s[r];
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) S[(qq * 32 + r) * 128 + j] = s[r];
}
// y = rmsnorm(o) * w * silu(z), grid (M, nvh), 128 threads; in place on o -> y allowed
static __global__ void __launch_bounds__(128) k_gdn_out_m(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ w,
                                                  float* __restrict__ y, int nvh, float eps, int sig_gate = 0) {
    __shared__ float red[32];
    const int m = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
    const size_t i = ((size_t) m * nvh + h) * 128 + j;
    const float ov = o[i];
    const float ss = block_sum(ov * ov, red);
    const float scale = 1.f / sqrtf(ss / 128.f + eps);
    const float zv = z[i];
    y[i] = ((ov * scale) * w[j]) * (sig_gate ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv)));
}

// ---------------------------------------------------------------- attention over a chunk
// prep: grid (M, nqh + nkv), 256 threads. QG[m][nqh][2][hd], Kin/Vin[m][nkv][hd] -> Q[m][nqh][hd] (normed, roped),
// cache rows pos0 + m.
struct AttPrepMArgs { const float* qg; const float* kk; const float* vv; const float* qnw; const float* knw; float* q; uint8_t* kc; uint8_t* vc;
                      __half* ksc; __half* vsc;
                      int pos0; int nqh; int nkv; int hd; int n_rot; float theta_scale; float eps; int ctx;
                      const int* rdelta;   // rope position = pos0 + m + *rdelta (null: 0) ...
                      const int* rpos;     // ... or, when set, the M-RoPE positions rpos[3 m ..] (cache rows stay pos0 + m)
                      int rsec;
                      const int* pos_dev; };   // optional: rows at pos0 + *pos_dev + m (graph-captured verify)
static __global__ void __launch_bounds__(256) k_att_prep_m(AttPrepMArgs a) {
    __shared__ float red[32], buf[256];
    const int m = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const bool isq = h < a.nqh;
    const int hh = isq ? h : h - a.nqh;
    const float* src = isq ? a.qg + ((size_t) m * a.nqh + hh) * 2 * a.hd : a.kk + ((size_t) m * a.nkv + hh) * a.hd;
    const float* w = isq ? a.qnw : a.knw;
    const float v = src[t];
    const float ss = block_sum(v * v, red);
    const float scale = 1.f / sqrtf(ss / (float) a.hd + a.eps);
    buf[t] = (v * scale) * w[t];
    __syncthreads();
    const int p = a.pos0 + (a.pos_dev ? *a.pos_dev : 0) + m;
    float out = buf[t];
    const int half = a.n_rot / 2;
    if (t < a.n_rot) {
        const int i = t < half ? t : t - half;
        const int pr = a.rpos ? mrope_pos(i, a.rpos[3 * m], a.rpos[3 * m + 1], a.rpos[3 * m + 2], a.rsec)
                              : (a.rdelta ? p + *a.rdelta : p);
        const float theta = (float) pr * powf(a.theta_scale, (float) i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        out = t < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (isq) a.q[((size_t) m * a.nqh + hh) * a.hd + t] = out;
    else {
        const size_t e = ((size_t) hh * a.ctx + p) * a.hd + t;
        kv8_store(a.kc, a.ksc, e, out);
        kv8_store(a.vc, a.vsc, e, a.vv[((size_t) m * a.nkv + hh) * a.hd + t]);
    }
}
// causal flash attention: grid (ceil(M / 16), nqh), 128 threads. Query m (position pos0 + m) attends keys [0, pos0 + m].
// fp32 math; Q in shared memory as fp32, K/V tiles of 16 keys dequantised to fp16. Output O[m][h][hd] * sigmoid(gate).
// 8 cache bytes + their block scale -> 8 halves (q exact as 1024 + b - 1152, then * scale)
__device__ __forceinline__ uint4 kv8_half8(uint2 b, __half scale) {
    const __half2 s2 = __half2half2(scale);
    const uint32_t off = 0x64806480u;   // 1152, 1152
    auto cv = [&](uint32_t w, uint32_t sel) {
        const uint32_t r = __byte_perm(w, 0x64646464u, sel);
        const __half2 h = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&r), *reinterpret_cast<const __half2*>(&off)), s2);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    return make_uint4(cv(b.x, 0x5140), cv(b.x, 0x7362), cv(b.y, 0x5140), cv(b.y, 0x7362));
}
constexpr int FA_BQ = 16, FA_BK = 16;
struct FAttnArgs { const float* q; const uint8_t* kc; const uint8_t* vc; const __half* ksc; const __half* vsc; const float* qg; float* out; int pos0; int M; int nqh; int nkv; int ctx; float scale; };
static __global__ void __launch_bounds__(128) k_fattn(FAttnArgs a) {
    __shared__ __align__(16) float Qs[FA_BQ][256];
    __shared__ __align__(16) __half Ks[FA_BK][256 + 8];
    __shared__ __align__(16) __half Vs[FA_BK][256 + 8];
    __shared__ float Ps[FA_BQ][FA_BK];
    __shared__ float rowm[FA_BQ], rowl[FA_BQ], rowc[FA_BQ];
    const int qt = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int kvh = h / (a.nqh / a.nkv);
    const int m0 = qt * FA_BQ;
    const int nq = min(FA_BQ, a.M - m0);
    for (int i = t; i < FA_BQ * 256; i += 128) {
        const int r = i / 256, d = i % 256;
        Qs[r][d] = r < nq ? a.q[((size_t) (m0 + r) * a.nqh + h) * 256 + d] : 0.f;
    }
    if (t < FA_BQ) { rowm[t] = -INFINITY; rowl[t] = 0.f; }
    // thread t: output dims d = t and t + 128 for every query row
    float o[FA_BQ][2];
#pragma unroll
    for (int r = 0; r < FA_BQ; ++r) { o[r][0] = 0.f; o[r][1] = 0.f; }
    const int kend = a.pos0 + m0 + nq;   // keys [0, kend)
    const uint8_t* Kh = a.kc + (size_t) kvh * a.ctx * 256;
    const uint8_t* Vh = a.vc + (size_t) kvh * a.ctx * 256;
    const __half* KSh = a.ksc + (size_t) kvh * a.ctx * 8;
    const __half* VSh = a.vsc + (size_t) kvh * a.ctx * 8;
    __syncthreads();
    for (int k0 = 0; k0 < kend; k0 += FA_BK) {
        // load K/V tile: 16 keys x 256 = 4096 halves each; 128 threads x 4 uint4 (8 halves)
        for (int i = t; i < FA_BK * 32; i += 128) {
            const int r = i / 32, c8 = (i % 32) * 8;
            uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
            if (k0 + r < kend) {
                const size_t key = (size_t) (k0 + r);
                kv4 = kv8_half8(*(const uint2*) (Kh + key * 256 + c8), KSh[key * 8 + c8 / 32]);
                vv4 = kv8_half8(*(const uint2*) (Vh + key * 256 + c8), VSh[key * 8 + c8 / 32]);
            }
            *(uint4*) &Ks[r][c8] = kv4; *(uint4*) &Vs[r][c8] = vv4;
        }
        __syncthreads();
        // scores: 16 x 16 = 256 dots, 2 per thread; dot over 256 dims
        for (int e = t; e < FA_BQ * FA_BK; e += 128) {
            const int r = e / FA_BK, kk = e % FA_BK;
            const int key = k0 + kk, qpos = a.pos0 + m0 + r;
            float s = -INFINITY;
            if (r < nq && key <= qpos) {
                float acc = 0.f;
                const __half2* k2 = (const __half2*) &Ks[kk][0];
#pragma unroll 8
                for (int d2 = 0; d2 < 128; ++d2) {
                    const float2 kf = __half22float2(k2[d2]);
                    acc = fmaf(Qs[r][2 * d2], kf.x, acc);
                    acc = fmaf(Qs[r][2 * d2 + 1], kf.y, acc);
                }
                s = acc * a.scale;
            }
            Ps[r][kk] = s;
        }
        __syncthreads();
        // online softmax per row (16 threads, one per row)
        if (t < FA_BQ) {
            float mx = rowm[t];
            for (int kk = 0; kk < FA_BK; ++kk) mx = fmaxf(mx, Ps[t][kk]);
            const float c = mx == -INFINITY ? 1.f : expf(rowm[t] - mx);
            float l = rowl[t] * c;
            for (int kk = 0; kk < FA_BK; ++kk) {
                const float p = Ps[t][kk] == -INFINITY ? 0.f : expf(Ps[t][kk] - mx);
                Ps[t][kk] = p; l += p;
            }
            rowm[t] = mx; rowl[t] = l; rowc[t] = c;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < FA_BQ; ++r) {
            const float c = rowc[r];
            float a0 = o[r][0] * c, a1 = o[r][1] * c;
            for (int kk = 0; kk < FA_BK; ++kk) {
                const float p = Ps[r][kk];
                a0 = fmaf(p, __half2float(Vs[kk][t]), a0);
                a1 = fmaf(p, __half2float(Vs[kk][t + 128]), a1);
            }
            o[r][0] = a0; o[r][1] = a1;
        }
        __syncthreads();
    }
    for (int r = 0; r < nq; ++r) {
        const int m = m0 + r;
        const float inv = 1.f / rowl[r];
        const float* g = a.qg + ((size_t) m * a.nqh + h) * 512 + 256;
        float* out = a.out + ((size_t) m * a.nqh + h) * 256;
        const float g0 = g[t], g1 = g[t + 128];
        out[t] = (o[r][0] * inv) * (1.f / (1.f + expf(-g0)));
        out[t + 128] = (o[r][1] * inv) * (1.f / (1.f + expf(-g1)));
    }
}

static __global__ void k_swiglu_m(const float* __restrict__ G, const float* __restrict__ U, float* __restrict__ H, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = G[i], u = U[i];
    H[i] = (g / (1.f + expf(-g))) * u;
}

}  // namespace qk
}  // namespace duet
