// qw_vgemvh.cuh - verify GEMV (M <= 8 tokens) in fp16: weights decoded to exact half2 integers, x in fp16 (per-token
// power-of-two normalised, per-slot 2^-p pre-scaled), 16-term HFMA2 dot products flushed to fp32 with the group scale.
//
// Lane layout: K parts of 512; in every part, lane l owns 16 weights (half l & 1 of 32-weight chunk l >> 1) of each row.
// A block handles a range of `ppb` consecutive parts (split sp = blockIdx.x % nsplit) whose x (MT tokens) is staged in
// shared memory as half2 in the lane's pair order. Each warp walks RR rows at a time across all parts of its range,
// accumulating per (row, token) in fp32 registers; one transposed butterfly per RR rows reduces across the warp.
// nsplit == 1: results go straight to the segment outputs, else to Yp[split][m][row] (summed by k_vsum).
//
// Numerics: x' = x * 2^-e (max |x'| < 1 over the block's K range), products (q - zero) * x' in fp16, sums of 16 terms
// (|sum| < 16 * 128) in fp16, then fp32. Q6_K / Q4_0 / Q8_0 integers are exact in fp16 (magic 1024 + q * 2^p).
#pragma once
#include "qw_kernels.cuh"

namespace duet {
namespace qk {


__device__ __forceinline__ uint32_t lop_andor(uint32_t a, uint32_t m, uint32_t c) {   // (a & m) | c
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(m), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t lop_sel(uint32_t a, uint32_t b, uint32_t m) {     // (a & m) | (b & ~m)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(m));
    return r;
}
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ __half2 hsub_c(uint32_t raw, uint32_t off) { return __hsub2(u2h(raw), u2h(off)); }

// pair j of the lane's 16 weights: weight indices (k_lo, k_hi) within the lane's 16 and slot exponents (p_lo, p_hi)
template <int FMT>
__device__ __forceinline__ void vh_pair(int j, int g, int& klo, int& khi, int& plo, int& phi) {
    if (FMT == 0) {
        const int lo[8] = {0, 1, 5, 6, 10, 11, 2, 12}, hi[8] = {3, 4, 8, 9, 13, 14, 7, 15};
        klo = lo[j]; khi = hi[j]; plo = 0; phi = j < 6 ? 2 : 0;
    } else if (FMT == 2) {
        klo = 2 * j; khi = 2 * j + 1; plo = phi = 0;
    } else {
        const int w = j >> 1;
        klo = 4 * w + (j & 1); khi = klo + 2; plo = phi = 4 * g;
    }
}
// decode the lane's 16 weights into 8 exact half2 (value * 2^p)
template <int FMT>
__device__ __forceinline__ void vh_deq(const uint32_t (&w)[4], int g, __half2 (&h)[8]) {
    constexpr uint32_t C = 0x64006400u;
    if (FMT == 0) {
        const uint32_t W0 = w[0], W1 = w[1], W2 = w[2];
        const uint32_t O02 = 0x64806420u, O00 = 0x64206420u;   // (1024 + 32 * 4, 1024 + 32), (1024 + 32, 1024 + 32)
        h[0] = hsub_c(lop_andor(W0, 0x00FC003Fu, C), O02);
        h[1] = hsub_c(lop_andor(W0 >> 6, 0x00FC003Fu, C), O02);
        h[2] = hsub_c(lop_andor(W1, 0x00FC003Fu, C), O02);
        h[3] = hsub_c(lop_andor(W1 >> 6, 0x00FC003Fu, C), O02);
        h[4] = hsub_c(lop_andor(W2, 0x00FC003Fu, C), O02);
        h[5] = hsub_c(lop_andor(W2 >> 6, 0x00FC003Fu, C), O02);
        h[6] = hsub_c(lop_andor(lop_sel(W0 >> 12, W1 << 4, 0x0000FFFFu), 0x003F003Fu, C), O00);
        // w12 (bits 12..17 of W2) low; w15 = W0[30:31] | W1[30:31] << 2 | W2[30:31] << 4 high
        uint32_t t = lop_sel(W0 >> 14, W1 >> 12, 0x00030000u);
        t = lop_sel(t, W2 >> 10, 0x000F0000u);
        t = lop_sel(t, W2 >> 12, 0x003F0000u);
        h[7] = hsub_c(lop_andor(t, 0x003F003Fu, C), O00);
    } else if (FMT == 2) {
        const uint32_t O = 0x64806480u;   // 1024 + 128
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = hsub_c(__byte_perm(w[i], 0x64646464u, 0x5140), O);
            h[2 * i + 1] = hsub_c(__byte_perm(w[i], 0x64646464u, 0x7362), O);
        }
    } else {
        const uint32_t m = 0x000F000Fu << (4 * g);
        const uint32_t O = g ? 0x64806480u : 0x64086408u;   // 1024 + 8 * 2^p
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[2 * i] = hsub_c(lop_andor(w[i], m, C), O);
            h[2 * i + 1] = hsub_c(lop_andor(w[i] >> 8, m, C), O);
        }
    }
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// ---------------------------------------------------------------- staging: x (M rows of K fp32) -> per-split half2 image
// Split sp covers chunks [c0, c0 + nchs) (nchs <= VH_NCH). img[((sp * 8 + m) * 4 + u) * VH_NCH + cc] holds, for chunk cc
// and token m, pairs 4u..4u+3 (u 0,1: weights 0..15 of the chunk, u 2,3: 16..31) of x * 2^-e(sp, m) * 2^-p in the
// format's pair order; tsc[sp * 8 + m] = 2^e(sp, m) with max |x * 2^-e| < 1/4 (FMT 0 keeps |sum of 32 sc * w * x| < 2^15).
constexpr int VH_NCH = 32, VH_MAXSPLIT = 12;
__host__ __device__ inline int vh_c0(int ldc, int sp, int ns) { return (int) ((long) ldc * sp / ns); }
template <int FMT>
static __global__ void __launch_bounds__(32) k_vstage(const float* __restrict__ x, int ldx, int K, int M, int ns, uint4* __restrict__ img,
                                               float* __restrict__ tsc) {
    const int sp = blockIdx.x, m = blockIdx.y, cc = threadIdx.x;
    const int ldc = K >> 5, c0 = vh_c0(ldc, sp, ns), nchs = vh_c0(ldc, sp + 1, ns) - c0;
    float xv[32];
    float mx = 0.f;
    const bool on = cc < nchs && m < M;
    if (on) {
        const float4* xp = (const float4*) (x + (size_t) m * ldx + (c0 + cc) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = __ldg(xp + i);
            xv[4 * i] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) xv[i] = 0.f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    int e = 0;
    if (mx > 0.f) frexpf(mx, &e);   // mx = f * 2^e, f in [0.5, 1)
    e += 2;
    if (cc == 0) tsc[sp * 8 + m] = ldexpf(1.f, e);
    if (cc >= VH_NCH) return;
    const float inv = ldexpf(1.f, -e);
    uint32_t hw[16];
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int klo, khi, plo, phi;
            vh_pair<FMT>(j, g, klo, khi, plo, phi);
            hw[8 * g + j] = h2u(__floats2half2_rn(xv[16 * g + klo] * inv * __int_as_float((127 - plo) << 23),
                                                  xv[16 * g + khi] * inv * __int_as_float((127 - phi) << 23)));
        }
#pragma unroll
    for (int u = 0; u < 4; ++u) img[((size_t) (sp * 8 + m) * 4 + u) * VH_NCH + cc] = make_uint4(hw[4 * u], hw[4 * u + 1], hw[4 * u + 2], hw[4 * u + 3]);
}

// transposed butterfly over N values (power of 2 <= 32), fully unrolled at compile time: afterwards lane l holds the
// warp sum of value l / (32 / N)
template <int W, int O, int N>
__device__ __forceinline__ void tstage(float (&v)[N], int lane) {
    const bool hi = (lane & O) != 0;
#pragma unroll
    for (int i = 0; i < W; ++i) {
        const float send = hi ? v[i] : v[i + W];
        const float keep = hi ? v[i + W] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}
template <int N, int W, int O>
__device__ __forceinline__ void tred_rec(float (&v)[N], int lane) {
    if constexpr (W >= 1) { tstage<W, O, N>(v, lane); tred_rec<N, W / 2, O / 2>(v, lane); }
    else if constexpr (O >= 1) { v[0] += __shfl_xor_sync(0xffffffffu, v[0], O); tred_rec<N, 0, O / 2>(v, lane); }
}
template <int N>
__device__ __forceinline__ void tredc(float (&v)[N], int lane) { tred_rec<N, N / 2, 16>(v, lane); }

// ---------------------------------------------------------------- GEMV: warp per row pair, lane per 32-weight chunk
// Block = split sp (blockIdx.x % nsplit) x row group; lane owns chunk `lane` of the split (nchs <= 32). A warp handles
// two rows at a time, so every x load from shared memory (4 cycles per LDS.128 on sm_60) feeds both. Per (row, chunk):
// 32 weights -> 16 half2 (FMT 0: sub-scales folded in, x 1/4-normalised keeps the fp16 sums finite), one 16-HFMA2 chain
// per token, flushed to fp32 with the chunk scale. Per row pair one butterfly; nsplit 1 writes y directly.
struct VGemvH {
    QSeg s[QG_MAXSEG]; int nseg; int start[QG_MAXSEG + 1]; float* y[QG_MAXSEG];
    const uint4* img; const float* tsc; int K; int nsplit; int M; float* Yp;
};
template <int FMT>
__device__ __forceinline__ void vh_chunk(const uint4& A, const uint4& Q, uint32_t sc, __half2 (&h)[16]) {
    __half2 h0[8], h1[8];
    if (FMT == 0) {
        const uint32_t g0[4] = {A.x, A.y, A.z, 0u}, g1[4] = {A.w, Q.x, Q.y, 0u};
        vh_deq<0>(g0, 0, h0); vh_deq<0>(g1, 1, h1);
        const __half2 s0 = __half2half2(__short2half_rn((short) (int8_t) (sc & 0xFF)));
        const __half2 s1 = __half2half2(__short2half_rn((short) (int8_t) (sc >> 8)));
#pragma unroll
        for (int k = 0; k < 8; ++k) { h[k] = __hmul2(h0[k], s0); h[8 + k] = __hmul2(h1[k], s1); }
    } else {
        const uint32_t g0[4] = {A.x, A.y, A.z, A.w};
        if (FMT == 3) { vh_deq<3>(g0, 0, h0); vh_deq<3>(g0, 1, h1); }
        else { const uint32_t g1[4] = {Q.x, Q.y, Q.z, Q.w}; vh_deq<2>(g0, 0, h0); vh_deq<2>(g1, 1, h1); }
#pragma unroll
        for (int k = 0; k < 8; ++k) { h[k] = h0[k]; h[8 + k] = h1[k]; }
    }
}
__device__ __forceinline__ __half2 vh_dot(const __half2 (&h)[16], const uint4& xa, const uint4& xb, const uint4& xc, const uint4& xd) {
    __half2 s = __hmul2(h[0], u2h(xa.x));
    s = __hfma2(h[1], u2h(xa.y), s); s = __hfma2(h[2], u2h(xa.z), s); s = __hfma2(h[3], u2h(xa.w), s);
    s = __hfma2(h[4], u2h(xb.x), s); s = __hfma2(h[5], u2h(xb.y), s); s = __hfma2(h[6], u2h(xb.z), s); s = __hfma2(h[7], u2h(xb.w), s);
    __half2 t = __hmul2(h[8], u2h(xc.x));
    t = __hfma2(h[9], u2h(xc.y), t); t = __hfma2(h[10], u2h(xc.z), t); t = __hfma2(h[11], u2h(xc.w), t);
    t = __hfma2(h[12], u2h(xd.x), t); t = __hfma2(h[13], u2h(xd.y), t); t = __hfma2(h[14], u2h(xd.z), t); t = __hfma2(h[15], u2h(xd.w), t);
    return __hadd2(s, t);
}
template <int FMT, int MT, int MODE = 0>   // MODE (benchmarks): 1 synthesised weights, 3 prologue only
static __global__ void __launch_bounds__(256, 2) k_vgemvh(VGemvH a) {
    constexpr int TR = MT <= 1 ? 2 : MT <= 2 ? 4 : MT <= 4 ? 8 : 16;   // 2 rows x tokens, padded to a power of 2
    extern __shared__ uint4 vxs[];   // [MT][4][VH_NCH]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = a.nsplit, sp = blockIdx.x % ns, bid = blockIdx.x / ns, nblk = gridDim.x / ns;
    const int ldc = a.K >> 5, c0 = vh_c0(ldc, sp, ns), nchs = vh_c0(ldc, sp + 1, ns) - c0;
    const int M = a.M;
    const int total = a.start[a.nseg];
    {
        const uint4* src = a.img + (size_t) sp * 8 * 4 * VH_NCH;
        for (int i = tid; i < MT * 4 * VH_NCH; i += 256) vxs[i] = __ldg(src + i);
    }
    __syncthreads();
    if (MODE == 3) return;
    struct Wc { uint4 A, Q; float d; uint32_t sc; };   // FMT 0: B in Q.x, Q.y
    const bool on = lane < nchs;
    auto ld = [&](int row, Wc& w) {
        w.d = 0.f; w.sc = 0u; w.A = w.Q = make_uint4(0, 0, 0, 0);
        if (row >= total || !on) return;
        const QSeg* S = &a.s[0]; int st = 0;
#pragma unroll
        for (int k = 1; k < QG_MAXSEG; ++k)
            if (k < a.nseg && row >= a.start[k]) { S = &a.s[k]; st = a.start[k]; }
        const size_t ci = (size_t) (row - st) * ldc + c0 + lane;
        if (MODE == 1) { const uint32_t z = (uint32_t) ci * 2654435761u; w.A = make_uint4(z, z * 3u, z ^ 0x55u, z + 7u); w.Q = make_uint4(z * 5u, z ^ 0xAAu, z * 9u, z ^ 0x1234u); w.d = 1e-3f; w.sc = 0x0305u; return; }
        if (FMT == 0) {
            w.A = __ldg(S->A + ci);
            const uint2 B2 = __ldg(S->B + ci); w.Q.x = B2.x; w.Q.y = B2.y;
            w.sc = __ldg(S->S + ci);
            w.d = __ldg(S->D + ci / 8);
        } else if (FMT == 2) {
            w.A = __ldg(S->A + ci); w.Q = __ldg(S->Q + ci); w.d = __ldg(S->D + ci);
        } else {
            w.A = __ldg(S->A + ci); w.d = __ldg(S->D + ci);
        }
    };
    int r = (bid * 8 + warp) * 2;
    if (r >= total) return;
    const int rstep = nblk * 16;
    Wc w0, w1;
    ld(r, w0); ld(r + 1, w1);
    for (;;) {
        Wc n0, n1;
        ld(r + rstep, n0); ld(r + rstep + 1, n1);
        float acc[TR];
#pragma unroll
        for (int i = 0; i < TR; ++i) acc[i] = 0.f;
        if (on) {
            __half2 h0[16], h1[16];
            vh_chunk<FMT>(w0.A, w0.Q, w0.sc, h0);
            vh_chunk<FMT>(w1.A, w1.Q, w1.sc, h1);
            const uint4* xp = vxs + lane;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 xa = xp[(m * 4 + 0) * VH_NCH], xb = xp[(m * 4 + 1) * VH_NCH], xc = xp[(m * 4 + 2) * VH_NCH], xd = xp[(m * 4 + 3) * VH_NCH];
                const __half2 s0 = vh_dot(h0, xa, xb, xc, xd), s1 = vh_dot(h1, xa, xb, xc, xd);
                acc[m] = w0.d * (__low2float(s0) + __high2float(s0));
                acc[TR / 2 + m] = w1.d * (__low2float(s1) + __high2float(s1));
            }
        }
        tredc<TR>(acc, lane);
        const int i = lane / (32 / TR), q = i / (TR / 2), m = i % (TR / 2), row = r + q;
        if ((lane & (32 / TR - 1)) == 0 && m < M && row < total) {
            const float v = acc[0] * a.tsc[sp * 8 + m];
            if (ns == 1) {
                float* y = a.y[0]; int st = 0, en = a.start[1];
#pragma unroll
                for (int k = 1; k < QG_MAXSEG; ++k)
                    if (k < a.nseg && row >= a.start[k]) { y = a.y[k]; st = a.start[k]; en = a.start[k + 1]; }
                y[(size_t) m * (en - st) + row - st] = v;
            } else a.Yp[((size_t) sp * M + m) * total + row] = v;
        }
        r += rstep;
        if (r >= total) break;
        w0 = n0; w1 = n1;
    }
}
// y_seg[m][row] = sum over splits of Yp[split][m][row]; grid (ceil(total / 256), M)
struct VSumH { float* y[QG_MAXSEG]; int start[QG_MAXSEG + 1]; int nseg; int total; int M; int nsplit; const float* Yp; };
static __global__ void __launch_bounds__(256) k_vsumh(VSumH a) {
    const int row = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
    if (row >= a.total) return;
    float s = 0.f;
    for (int p = 0; p < a.nsplit; ++p) s += a.Yp[((size_t) p * a.M + m) * a.total + row];
    // segment by compile-time-indexed compares (a runtime index into the parameter arrays spills them to local memory)
    float* y = a.y[0]; int st = 0, en = a.start[1];
#pragma unroll
    for (int k = 1; k < QG_MAXSEG; ++k)
        if (k < a.nseg && row >= a.start[k]) { y = a.y[k]; st = a.start[k]; en = a.start[k + 1]; }
    y[(size_t) m * (en - st) + row - st] = s;
}

}  // namespace qk
}  // namespace duet
