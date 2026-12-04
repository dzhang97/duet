// qw_kernels.cuh - Qwen3.5/3.8 dense hybrid (Gated DeltaNet + gated attention) decode kernels for sm_60, fp32 math.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace duet {
namespace qk {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// sum over the block (any blockDim multiple of 32 up to 1024); red: 32 floats
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.f;
    return warp_sum(t);
}

// ---------------------------------------------------------------- Q6_K "p3" layout (see qw_engine.cu: repack_q6k)
// A 16-weight group is 3 words a, b, c:  a = w0 | w1<<6 | w2<<12 | w3<<18 | w4<<24 | (w15&3)<<30,  b = w5..w9 | ((w15>>2)&3)<<30,
// c = w10..w14 | (w15>>4)<<30  (w = q + 32 in [0, 63]). Fields at bits 0, 6, 12 are read in place as the mantissa of 2^23
// (LOP3 and|or + FADD of a constant gives (q - 32) * 2^p exactly); fields at 18 and 24 after a 16-bit shift (bits 2, 8).
// x is pre-scaled by 2^-p per slot, so every product equals (q - 32) * x exactly as an fp32 product.
// Per 32-weight chunk: A uint4 {a0, b0, c0, a1}, B uint2 {b1, c1}, S uint16 {sc0, sc1} (int8 sub-block scales), D float per 256.
__device__ __forceinline__ float fld(uint32_t w, uint32_t mask, float off) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(mask), "r"(0x4B000000u));
    return __uint_as_float(r) - off;
}
// one 16-weight group . x (x chunk rotated by `rot` floats, a multiple of 4: logical j at (j + rot) & 31)
__device__ __forceinline__ float grp_p3(uint32_t a, uint32_t b, uint32_t c, const float* __restrict__ xc, int rot) {
    const float o0 = 8388608.f + 32.f, o6 = 8388608.f + 32.f * 64.f, o12 = 8388608.f + 32.f * 4096.f;
    const float o2 = 8388608.f + 32.f * 4.f, o8 = 8388608.f + 32.f * 256.f;
    const uint32_t ah = a >> 16, bh = b >> 16, ch = c >> 16;
    const float4 x0 = *(const float4*) (xc + (rot & 31)), x1 = *(const float4*) (xc + ((rot + 4) & 31));
    const float4 x2 = *(const float4*) (xc + ((rot + 8) & 31)), x3 = *(const float4*) (xc + ((rot + 12) & 31));
    float s0 = fld(a, 63u, o0) * x0.x, s1 = fld(a, 63u << 6, o6) * x0.y, s2 = fld(a, 63u << 12, o12) * x0.z, s3 = fld(ah, 63u << 2, o2) * x0.w;
    s0 = fmaf(fld(ah, 63u << 8, o8), x1.x, s0);
    s1 = fmaf(fld(b, 63u, o0), x1.y, s1);
    s2 = fmaf(fld(b, 63u << 6, o6), x1.z, s2);
    s3 = fmaf(fld(b, 63u << 12, o12), x1.w, s3);
    s0 = fmaf(fld(bh, 63u << 2, o2), x2.x, s0);
    s1 = fmaf(fld(bh, 63u << 8, o8), x2.y, s1);
    s2 = fmaf(fld(c, 63u, o0), x2.z, s2);
    s3 = fmaf(fld(c, 63u << 6, o6), x2.w, s3);
    s0 = fmaf(fld(c, 63u << 12, o12), x3.x, s0);
    s1 = fmaf(fld(ch, 63u << 2, o2), x3.y, s1);
    s2 = fmaf(fld(ch, 63u << 8, o8), x3.z, s2);
    const uint32_t q15 = (a >> 30) | ((b >> 28) & 0xCu) | ((c >> 26) & 0x30u);
    s3 = fmaf(__uint_as_float(q15 | 0x4B000000u) - o0, x3.w, s3);
    return (s0 + s1) + (s2 + s3);
}
// slot scales 2^-p for the 16 positions of a group, as 4 float4 (positions 4k .. 4k+3)
__constant__ float4 c_slot4[4] = {
    {1.f, 1.f / 64.f, 1.f / 4096.f, 1.f / 4.f}, {1.f / 256.f, 1.f, 1.f / 64.f, 1.f / 4096.f},
    {1.f / 4.f, 1.f / 256.f, 1.f, 1.f / 64.f}, {1.f / 4096.f, 1.f / 4.f, 1.f / 256.f, 1.f}};

// ---------------------------------------------------------------- GEMV (M = 1), persistent, several matrices sharing x
// Segment: rows of one weight matrix (fmt 0: p3 Q6_K, fmt 1: f32 rows) writing y[0 .. rows). Warps loop over rows of all
// segments; the weights of a warp's next row are loaded before the current row is reduced.
constexpr int QG_MAXSEG = 8;
// ksplit 2: blocks with odd blockIdx.x handle columns [K/2, K) and write y2 (p3 segments only); the caller sums y + y2.
// Formats: 0 p3 (Q6_K, above), 1 f32 rows (only with 0), 2 Q8_0 (chunk: A = bytes 0..15, Q = bytes 16..31 as q + 128;
// D float per chunk), 3 Q4_0 (chunk: A = ggml's 16 nibble bytes, D float per chunk).
// Q8_0: byte k of word i is weight 4i+k; value = float(prmt(w, 0x4B000000)) - (2^23 + 128), x unscaled.
// Q4_0: field f (bits 4f) of word i is weight 4i + (f>>1) + 16 (f&1); fields 0..3 read in place, 4..7 after w >> 16:
// value * 2^p = fld(...) - (2^23 + 8 * 2^p) with p = 4 (f & 3), x pre-scaled by 2^-p.
struct QSeg { const uint4* A; const uint2* B; const uint16_t* S; const float* D; const float* F; float* y; int rows; int fmt; float* y2;
              const uint4* Q; };
struct QGemv { QSeg s[QG_MAXSEG]; int nseg; int start[QG_MAXSEG + 1]; const float* x; int K; int ksplit; };

__device__ __forceinline__ float q8b(uint32_t w, uint32_t sel) {
    return __uint_as_float(__byte_perm(w, 0x4B000000u, sel)) - (8388608.f + 128.f);
}
__device__ __forceinline__ float dot_q8w(uint32_t w, const float4 x) {
    float s = q8b(w, 0x7650) * x.x;
    s = fmaf(q8b(w, 0x7651), x.y, s);
    s = fmaf(q8b(w, 0x7652), x.z, s);
    return fmaf(q8b(w, 0x7653), x.w, s);
}
// one Q8_0 chunk (8 words) . x chunk (rotated)
__device__ __forceinline__ float chunk_q8(uint4 a, uint4 b, const float* __restrict__ xc, int rot) {
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        s0 += dot_q8w(w[i], *(const float4*) (xc + ((4 * i + rot) & 31)));
        s1 += dot_q8w(w[i + 1], *(const float4*) (xc + ((4 * i + 4 + rot) & 31)));
    }
    return s0 + s1;
}
// one Q4_0 chunk (4 words, fields in staged order: word i -> logical 8i .. 8i+7) . x chunk (rotated, slot-scaled)
__device__ __forceinline__ float chunk_q4(uint4 a, const float* __restrict__ xc, int rot) {
    const float o0 = 8388608.f + 8.f, o4 = 8388608.f + 128.f, o8 = 8388608.f + 2048.f, o12 = 8388608.f + 32768.f;
    const uint32_t w[4] = {a.x, a.y, a.z, a.w};
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t h = w[i] >> 16;
        const float4 xa = *(const float4*) (xc + ((8 * i + rot) & 31)), xb = *(const float4*) (xc + ((8 * i + 4 + rot) & 31));
        float t0 = fld(w[i], 15u, o0) * xa.x, t1 = fld(w[i], 15u << 4, o4) * xa.y;
        t0 = fmaf(fld(w[i], 15u << 8, o8), xa.z, t0); t1 = fmaf(fld(w[i], 15u << 12, o12), xa.w, t1);
        t0 = fmaf(fld(h, 15u, o0), xb.x, t0); t1 = fmaf(fld(h, 15u << 4, o4), xb.y, t1);
        t0 = fmaf(fld(h, 15u << 8, o8), xb.z, t0); t1 = fmaf(fld(h, 15u << 12, o12), xb.w, t1);
        if (i & 1) s1 += t0 + t1; else s0 += t0 + t1;
    }
    return s0 + s1;
}

template <int NCL, int FMT>   // chunks (32 weights) per lane: K / ksplit <= 1024 * NCL; FMT 0 (p3 + f32), 2 (Q8_0), 3 (Q4_0)
static __global__ void __launch_bounds__(256) k_qgemv(QGemv a) {
    extern __shared__ __align__(16) float xs[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int part = a.ksplit == 2 ? (blockIdx.x & 1) : 0;
    const int nblk = a.ksplit == 2 ? (gridDim.x >> 1) : gridDim.x;
    const int bid = a.ksplit == 2 ? (blockIdx.x >> 1) : blockIdx.x;
    const int K = a.K / a.ksplit, nch = K >> 5, ldc = a.K >> 5, c0 = part * nch;
    const float* xg = a.x + part * K;
    const int nwarps = nblk * (blockDim.x >> 5);
    const int total = a.start[a.nseg];
    int r = bid * (blockDim.x >> 5) + warp;
    uint4 av[NCL]; uint2 bv[NCL]; uint4 qv[NCL]; uint32_t sv[NCL]; float dv[NCL];
    int seg = 0;
    auto locate = [&](int row) { while (row >= a.start[seg + 1]) ++seg; };
    auto load = [&](int row) {
        locate(row);
        const QSeg& S = a.s[seg];
        if (FMT == 0 && S.fmt != 0) return;
        const size_t base = (size_t) (row - a.start[seg]) * ldc + c0;
#pragma unroll
        for (int i = 0; i < NCL; ++i) {
            const int c = lane + 32 * i;
            if (c < nch) {
                av[i] = __ldg(S.A + base + c);
                if (FMT == 0) { bv[i] = __ldg(S.B + base + c); sv[i] = __ldg(S.S + base + c); dv[i] = __ldg(S.D + (base + c) / 8); }
                else { dv[i] = __ldg(S.D + base + c); if (FMT == 2) qv[i] = __ldg(S.Q + base + c); }
            }
        }
    };
    if (r < total) load(r);
    // stage x (chunk c rotated by (c & 7) * 4): p3 slot-scaled, Q8_0 plain, Q4_0 permuted to field order and slot-scaled
    if (FMT == 3) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            const int c = i >> 5, L = i & 31, wi = L >> 3, f = L & 7;
            // field f of word wi: byte b = f >> 1 (of the word's 4 bytes), high nibble = f & 1; slot order: f 0..3 in place
            // (bits 0,4,8,12 = byte0 lo, byte0 hi, byte1 lo, byte1 hi), f 4..7 from w >> 16 (byte2 lo, byte2 hi, byte3 lo, byte3 hi)
            const int byte = f >> 1, hi = f & 1;
            const int w_index = 4 * wi + byte + 16 * hi;
            const float scale = (f & 3) == 0 ? 1.f : (f & 3) == 1 ? 1.f / 16.f : (f & 3) == 2 ? 1.f / 256.f : 1.f / 4096.f;
            xs[c * 32 + ((L + (c & 7) * 4) & 31)] = __ldg(xg + c * 32 + w_index) * scale;
        }
    } else {
        for (int i4 = threadIdx.x; i4 < (K >> 2); i4 += blockDim.x) {
            const int i = i4 << 2, c = i >> 5, j = i & 31;
            float4 v = __ldg((const float4*) xg + i4);
            if (FMT == 0) { const float4 sc = c_slot4[i4 & 3]; v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w; }
            *(float4*) (xs + c * 32 + ((j + (c & 7) * 4) & 31)) = v;
        }
    }
    __syncthreads();
    seg = 0;
    for (; r < total; r += nwarps) {
        locate(r);
        const QSeg& S = a.s[seg];
        const int lr = r - a.start[seg];
        float acc = 0.f;
        if (FMT != 0 || S.fmt == 0) {
#pragma unroll
            for (int i = 0; i < NCL; ++i) {
                const int c = lane + 32 * i;
                if (c < nch) {
                    const float* xc = xs + c * 32;
                    const int rot = (c & 7) * 4;
                    if (FMT == 0) {
                        const float g0 = grp_p3(av[i].x, av[i].y, av[i].z, xc, rot);
                        const float g1 = grp_p3(av[i].w, bv[i].x, bv[i].y, xc, rot + 16);
                        acc = fmaf(dv[i] * (float) (int8_t) (sv[i] & 0xFF), g0, acc);
                        acc = fmaf(dv[i] * (float) (int8_t) (sv[i] >> 8), g1, acc);
                    } else if (FMT == 2) {
                        acc = fmaf(dv[i], chunk_q8(av[i], qv[i], xc, rot), acc);
                    } else {
                        acc = fmaf(dv[i], chunk_q4(av[i], xc, rot), acc);
                    }
                }
            }
        } else {
            // f32 rows (ksplit 1 only): x read back from the staged copy (undo the slot scale)
            const float* w = S.F + (size_t) lr * K;
            for (int k = lane; k < K; k += 32) {
                const int c = k >> 5, j = k & 31;
                const float4 sc = c_slot4[(k >> 2) & 3];
                const float s = (&sc.x)[k & 3];
                acc = fmaf(__ldg(w + k), xs[c * 32 + ((j + (c & 7) * 4) & 31)] / s, acc);
            }
        }
        float* y = part ? S.y2 : S.y;
        if (r + nwarps < total) load(r + nwarps);
        acc = warp_sum(acc);
        if (lane == 0) y[lr] = acc;
    }
}

// ---------------------------------------------------------------- verify GEMV: M <= MT tokens, fp32 (each weight decoded once)
// Blocks are split over K parts (part = blockIdx.x % ksplit) so that the M activation vectors of a part fit in shared
// memory; partial sums go to Yp[part][m][global row] and k_vsum adds them in part order into the segment outputs
// (Y[m][rows]). Same weight formats / x staging as k_qgemv (no f32 rows).
struct VGemv { QSeg s[QG_MAXSEG]; int nseg; int start[QG_MAXSEG + 1]; const float* x; int ldx; int K; int ksplit; int M; float* Yp; };

template <int FMT>
__device__ __forceinline__ void stage_x(float* xs, const float* __restrict__ xg, int K) {
    if (FMT == 3) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            const int c = i >> 5, L = i & 31, wi = L >> 3, f = L & 7;
            const int w_index = 4 * wi + (f >> 1) + 16 * (f & 1);
            const float scale = (f & 3) == 0 ? 1.f : (f & 3) == 1 ? 1.f / 16.f : (f & 3) == 2 ? 1.f / 256.f : 1.f / 4096.f;
            xs[c * 32 + ((L + (c & 7) * 4) & 31)] = __ldg(xg + c * 32 + w_index) * scale;
        }
    } else {
        for (int i4 = threadIdx.x; i4 < (K >> 2); i4 += blockDim.x) {
            const int i = i4 << 2, c = i >> 5, j = i & 31;
            float4 v = __ldg((const float4*) xg + i4);
            if (FMT == 0) { const float4 sc = c_slot4[i4 & 3]; v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w; }
            *(float4*) (xs + c * 32 + ((j + (c & 7) * 4) & 31)) = v;
        }
    }
}
// Lane layout: K parts of 512 (ksplit = K / 512); lane l owns half (l & 1) of chunk (l >> 1) of the part: 16 weights,
// whose x values (M tokens, pre-scaled per format) stay in registers. A warp walks RR rows at a time; per row the lane
// decodes its 16 weights once, forms M dot products and the M sums are reduced across the warp by a transposed butterfly
// (after it, lane l holds token (l / (32 / MT))'s sum).
template <int MT>
__device__ __forceinline__ void tred(float (&v)[MT], int lane) {
#pragma unroll
    for (int w = MT / 2, o = 16; w >= 1; w >>= 1, o >>= 1) {
        const bool hi = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < w; ++i) {
            const float send = hi ? v[i] : v[i + w];
            const float keep = hi ? v[i + w] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
#pragma unroll
    for (int o = 16 / MT; o >= 1; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
}
// x position scale of the lane's 16 weights (Q4_0: even lane = low nibbles of bytes 0..15, odd = high nibbles)
template <int FMT>
__device__ __forceinline__ float xscale(int k, int odd) {
    if (FMT == 0) { const float4 sc = c_slot4[k >> 2]; return (&sc.x)[k & 3]; }
    if (FMT == 2) return 1.f;
    const int j = k & 3;                     // byte within the word
    const int p = 8 * (j & 1) + 4 * odd;     // bit position after the optional 16-bit shift
    return p == 0 ? 1.f : p == 4 ? 1.f / 16.f : p == 8 ? 1.f / 256.f : 1.f / 4096.f;
}
template <int FMT, int MT, int RR>
static __global__ void __launch_bounds__(256) k_vgemv(VGemv a) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ks = a.ksplit, part = blockIdx.x % ks, bid = blockIdx.x / ks, nblk = gridDim.x / ks;
    const int ldc = a.K >> 5, c0 = part * 16;
    const int M = a.M;
    const int total = a.start[a.nseg];
    const int ch = lane >> 1, g = lane & 1;
    float xr[MT][16];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float* xp = a.x + (size_t) (m < M ? m : 0) * a.ldx + part * 512 + ch * 32;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            // weight index within the chunk of the lane's k-th value
            const int wi = FMT == 3 ? (k + 16 * g) : (16 * g + k);
            xr[m][k] = m < M ? __ldg(xp + wi) * xscale<FMT>(k, g) : 0.f;
        }
    }
    uint32_t wv[RR][4]; float sc[RR];
    auto ld = [&](int row, uint32_t (&w)[4], float& scale) {
        int seg = 0; while (row >= a.start[seg + 1]) ++seg;
        const QSeg& S = a.s[seg];
        const size_t ci = (size_t) (row - a.start[seg]) * ldc + c0 + ch;
        if (FMT == 0) {
            const uint4 A4 = __ldg(S.A + ci);
            if (g == 0) { w[0] = A4.x; w[1] = A4.y; w[2] = A4.z; }
            else { const uint2 B2 = __ldg(S.B + ci); w[0] = A4.w; w[1] = B2.x; w[2] = B2.y; }
            const uint32_t s_ = __ldg(S.S + ci);
            scale = __ldg(S.D + ci / 8) * (float) (int8_t) (g ? (s_ >> 8) : (s_ & 0xFF));
        } else {
            const uint4 A4 = (FMT == 2 && g) ? __ldg(S.Q + ci) : __ldg(S.A + ci);
            w[0] = A4.x; w[1] = A4.y; w[2] = A4.z; w[3] = A4.w;
            scale = __ldg(S.D + ci);
        }
    };
    int r = (bid * 8 + warp) * RR;
    const int rstep = nblk * 8 * RR;
#pragma unroll
    for (int q = 0; q < RR; ++q) if (r + q < total) ld(r + q, wv[q], sc[q]);
    for (; r < total; r += rstep) {
        uint32_t nw[RR][4]; float nsc[RR];
#pragma unroll
        for (int q = 0; q < RR; ++q) { nsc[q] = 0.f; if (r + rstep + q < total) ld(r + rstep + q, nw[q], nsc[q]); }
#pragma unroll
        for (int q = 0; q < RR; ++q) {
            float v[16];
            if (FMT == 0) {
                const float o0 = 8388608.f + 32.f, o6 = 8388608.f + 32.f * 64.f, o12 = 8388608.f + 32.f * 4096.f;
                const float o2 = 8388608.f + 32.f * 4.f, o8 = 8388608.f + 32.f * 256.f;
                const uint32_t W0 = wv[q][0], W1 = wv[q][1], W2 = wv[q][2];
                const uint32_t ah = W0 >> 16, bh = W1 >> 16, chh = W2 >> 16;
                v[0] = fld(W0, 63u, o0); v[1] = fld(W0, 63u << 6, o6); v[2] = fld(W0, 63u << 12, o12); v[3] = fld(ah, 63u << 2, o2);
                v[4] = fld(ah, 63u << 8, o8); v[5] = fld(W1, 63u, o0); v[6] = fld(W1, 63u << 6, o6); v[7] = fld(W1, 63u << 12, o12);
                v[8] = fld(bh, 63u << 2, o2); v[9] = fld(bh, 63u << 8, o8); v[10] = fld(W2, 63u, o0); v[11] = fld(W2, 63u << 6, o6);
                v[12] = fld(W2, 63u << 12, o12); v[13] = fld(chh, 63u << 2, o2); v[14] = fld(chh, 63u << 8, o8);
                v[15] = __uint_as_float(((W0 >> 30) | ((W1 >> 28) & 0xCu) | ((W2 >> 26) & 0x30u)) | 0x4B000000u) - o0;
            } else if (FMT == 2) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    v[4 * w] = q8b(wv[q][w], 0x7650); v[4 * w + 1] = q8b(wv[q][w], 0x7651);
                    v[4 * w + 2] = q8b(wv[q][w], 0x7652); v[4 * w + 3] = q8b(wv[q][w], 0x7653);
                }
            } else {
                // byte j of word w: low nibble at bits 8j (even lane) / high at 8j + 4 (odd lane); j >= 2 after >> 16
                const float oA = g ? 8388608.f + 128.f : 8388608.f + 8.f;          // p = 4g
                const float oB = g ? 8388608.f + 32768.f : 8388608.f + 2048.f;     // p = 8 + 4g
                const uint32_t mA = 15u << (4 * g), mB = 15u << (8 + 4 * g);
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t h = wv[q][w] >> 16;
                    v[4 * w] = fld(wv[q][w], mA, oA); v[4 * w + 1] = fld(wv[q][w], mB, oB);
                    v[4 * w + 2] = fld(h, mA, oA); v[4 * w + 3] = fld(h, mB, oB);
                }
            }
            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                float s0 = v[0] * xr[m][0], s1 = v[1] * xr[m][1];
#pragma unroll
                for (int k = 2; k < 16; k += 2) { s0 = fmaf(v[k], xr[m][k], s0); s1 = fmaf(v[k + 1], xr[m][k + 1], s1); }
                acc[m] = (s0 + s1) * sc[q];
            }
            tred<MT>(acc, lane);
            const int m = lane / (32 / MT);
            if ((lane & (32 / MT - 1)) == 0 && m < M && r + q < total) a.Yp[((size_t) part * M + m) * total + r + q] = acc[0];
        }
#pragma unroll
        for (int q = 0; q < RR; ++q) { sc[q] = nsc[q];
#pragma unroll
            for (int i = 0; i < 4; ++i) wv[q][i] = nw[q][i]; }
    }
}
// Y_seg[m][lr] = sum over parts of Yp[part][m][row]
struct VSum { float* y[QG_MAXSEG]; int start[QG_MAXSEG + 1]; int nseg; int total; int M; int ksplit; const float* Yp; };
static __global__ void k_vsum(VSum a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.total * a.M) return;
    const int m = i / a.total, row = i % a.total;
    float s = 0.f;
    for (int p = 0; p < a.ksplit; ++p) s += a.Yp[((size_t) p * a.M + m) * a.total + row];
    int seg = 0;
    while (row >= a.start[seg + 1]) ++seg;
    const int rows = a.start[seg + 1] - a.start[seg];
    a.y[seg][(size_t) m * rows + (row - a.start[seg])] = s;
}

// embedding rows live in pinned host memory: copy the token's row (nb * 210 bytes) into shared memory with one coalesced
// pass over PCIe before decoding it
constexpr int QE_ROW_WORDS = 2048;   // D <= 9984
__device__ __forceinline__ const uint8_t* emb_row(const uint8_t* emb, int tok, int nb, uint32_t* srow) {
    const size_t nbytes = (size_t) nb * 210;
    const uint8_t* src = emb + (size_t) tok * nbytes;
    if ((nbytes & 3) == 0) {
        const uint32_t* s4 = (const uint32_t*) src;
        for (int i = threadIdx.x; i < (int) (nbytes >> 2); i += blockDim.x) srow[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < (int) nbytes; i += blockDim.x) ((uint8_t*) srow)[i] = src[i];
    }
    __syncthreads();
    return (const uint8_t*) srow;
}
// ---------------------------------------------------------------- embedding (raw ggml Q6_K row) + rmsnorm
// x = dequant(row tok), xn = rmsnorm(x) * w. One block of 256 threads; D % 256 == 0.
static __global__ void __launch_bounds__(256) k_embed_q6k(const uint8_t* __restrict__ emb, const int32_t* __restrict__ tok, int D,
                                                  float* __restrict__ x, float* __restrict__ xn, const float* __restrict__ w, float eps) {
    __shared__ float red[32];
    __shared__ uint32_t srow[QE_ROW_WORDS];
    const int t = *tok;
    const int nb = D / 256;
    const uint8_t* row = emb_row(emb, t, nb, srow);
    float ss = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* B = row + b * 210;
        const uint8_t* ql = B; const uint8_t* qh = B + 128; const int8_t* sc = (const int8_t*) (B + 192);
        const float d = __half2float(*(const __half*) (B + 208));
        const int y = threadIdx.x;              // weight index within the block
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
    for (int i = threadIdx.x; i < D; i += blockDim.x) xn[i] = (x[i] * scale) * w[i];
}

// ---------------------------------------------------------------- P2P all-reduce + residual + rmsnorm (one block, 1024)
// part: this GPU's partial; x += part + peer_part (same order-independent sum on both GPUs); xn = rmsnorm(x) * w.
struct QArArgs { const float* part; const float* part2; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                 const unsigned* base; int idx; int n; float* x; float* xn; const float* w; float eps; };
static __global__ void __launch_bounds__(1024) k_ar_res_norm(QArArgs a) {
    __shared__ float red[32];
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1;
    float* pr = a.peer_recv + (size_t) buf * a.n;
    const float* orc = a.own_recv + (size_t) buf * a.n;
    for (int i = threadIdx.x * 4; i < a.n; i += blockDim.x * 4) {
        float4 v = *(const float4*) (a.part + i);
        if (a.part2) { const float4 v2 = *(const float4*) (a.part2 + i); v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w; }
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(pr + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + buf) = seq;
        unsigned v;
        do { v = *(volatile unsigned*) (a.own_flag + buf); } while (v < seq);
        __threadfence();
    }
    __syncthreads();
    float ss = 0.f;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) {
        const float own = a.part2 ? a.part[i] + a.part2[i] : a.part[i];
        const float s = own + *(volatile const float*) (orc + i);
        const float xv = a.x[i] + s;
        a.x[i] = xv;
        ss += xv * xv;
    }
    ss = block_sum(ss, red);
    const float scale = 1.f / sqrtf(ss / (float) a.n + a.eps);
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) a.xn[i] = (a.x[i] * scale) * a.w[i];
}
static __global__ void k_step_begin(unsigned* base) { if (threadIdx.x == 0) *base += 1u; }

// ---------------------------------------------------------------- Gated DeltaNet (decode)
// conv: channels [0, C): out = silu(sum_k w[c][k] * s[k]), s = [hist0, hist1, hist2, x] (oldest first); history shifts.
static __global__ void k_gdn_conv(const float* __restrict__ x, float* __restrict__ hist, const float* __restrict__ w, float* __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float4 wc = ((const float4*) w)[c];
    const float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c], xv = x[c];
    float s = 0.f;
    s += h0 * wc.x; s += h1 * wc.y; s += h2 * wc.z; s += xv * wc.w;
    out[c] = s / (1.f + expf(-s));
    hist[c] = h1; hist[C + c] = h2; hist[2 * C + c] = xv;
}
// One block per local value head (512 threads: column j = t % 128, rows [32 q, 32 q + 32) for quarter q = t / 128).
// qkv: conv outputs [q (nkh x 128) | k (nkh x 128) | v (nvh x 128)]; value head h uses key head h % nkh.
// State S[i][j] (i: key dim, j: value dim) row-major per head. Then y = rmsnorm(o) * norm_w * silu(z).
struct GdnArgs { const float* qkv; const float* z; const float* alpha; const float* beta; const float* dt; const float* A;
                 const float* norm_w; float* S; float* y; int nkh; int nvh; float eps;
                 int sig_gate; };   // output gate: silu(z) (Qwen3.5) or sigmoid(z) (sig_gate, Qwen4)
static __global__ void __launch_bounds__(512) k_gdn_step(GdnArgs a) {
    __shared__ float q[128], k[128], part[4][128], red[32];
    const int h = blockIdx.x, t = threadIdx.x, j = t & 127, qq = t >> 7;
    const int kh = h % a.nkh;
    const float* qs = a.qkv + kh * 128;
    const float* ks = a.qkv + a.nkh * 128 + kh * 128;
    const float* vs = a.qkv + 2 * a.nkh * 128 + h * 128;
    // l2 norms of q and k: x * rsqrt(sum x^2 + eps)
    float vq = 0.f, vk = 0.f;
    if (t < 128) { vq = qs[t]; vk = ks[t]; }
    const float sq = block_sum(t < 128 ? vq * vq : 0.f, red);
    const float sk = block_sum(t < 128 ? vk * vk : 0.f, red);
    if (t < 128) {
        // ggml: rms_norm(x, eps/n) * (1/sqrt(n))
        const float n = 128.f;
        q[t] = (vq * (1.f / sqrtf(sq / n + a.eps / n))) * (1.f / sqrtf(n));
        k[t] = (vk * (1.f / sqrtf(sk / n + a.eps / n))) * (1.f / sqrtf(n));
    }
    __syncthreads();
    const float al = a.alpha[h] + a.dt[h];
    const float sp = al > 20.f ? al : logf(1.f + expf(al));
    const float decay = expf(sp * a.A[h]);
    const float beta = 1.f / (1.f + expf(-a.beta[h]));
    float* S = a.S + (size_t) h * 128 * 128;
    float s[32];
    float kv = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = qq * 32 + r;
        s[r] = S[i * 128 + j] * decay;
        kv = fmaf(s[r], k[i], kv);
    }
    part[qq][j] = kv;
    __syncthreads();
    const float kvm = ((part[0][j] + part[1][j]) + part[2][j]) + part[3][j];
    const float delta = (vs[j] - kvm) * beta;
    float o = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int i = qq * 32 + r;
        s[r] = fmaf(k[i], delta, s[r]);
        S[i * 128 + j] = s[r];
        o = fmaf(s[r], q[i], o);
    }
    __syncthreads();
    part[qq][j] = o;
    __syncthreads();
    float ov = 0.f;
    if (t < 128) {
        ov = (((part[0][j] + part[1][j]) + part[2][j]) + part[3][j]) * (1.f / sqrtf(128.f));
    }
    const float ss = block_sum(t < 128 ? ov * ov : 0.f, red);
    if (t < 128) {
        const float scale = 1.f / sqrtf(ss / 128.f + a.eps);
        const float zv = a.z[h * 128 + j];
        a.y[h * 128 + j] = ((ov * scale) * a.norm_w[j]) * (a.sig_gate ? 1.f / (1.f + expf(-zv)) : zv / (1.f + expf(-zv)));
    }
}

// ---------------------------------------------------------------- 8-bit KV cache
// K / V rows are stored as bytes q + 128 (q in [-127, 127]) with one fp16 scale per 32 dims: value = q * scale.
// Writers: a warp owns one 32-dim block (thread t = dim t).
__device__ __forceinline__ void kv8_store(uint8_t* __restrict__ q, __half* __restrict__ sc, size_t e, float x) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh = __float2half(amax / 127.f);
    const float s = __half2float(sh);
    const int qi = s > 0.f ? max(-127, min(127, __float2int_rn(x / s))) : 0;
    q[e] = (uint8_t) (qi + 128);
    if ((threadIdx.x & 31) == 0) sc[e >> 5] = sh;
}
// 4 cache bytes (one word) -> 4 floats q (unscaled)
__device__ __forceinline__ void kv8_unpack(uint32_t w, float* f) {
    f[0] = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7650)) - (8388608.f + 128.f);
    f[1] = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7651)) - (8388608.f + 128.f);
    f[2] = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7652)) - (8388608.f + 128.f);
    f[3] = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7653)) - (8388608.f + 128.f);
}

// interleaved M-RoPE: rotary pair i turns with component (i % 3) of (temporal, row, column) while i < 3 * section
// (sections packed s0 | s1 << 8 | s2 << 16); text tokens have all three equal
__device__ __forceinline__ int mrope_pos(int i, int pt, int ph, int pw, int sec) {
    const int c = i % 3;
    if (c == 1 && i < 3 * ((sec >> 8) & 255)) return ph;
    if (c == 2 && i < 3 * ((sec >> 16) & 255)) return pw;
    return pt;
}

// ---------------------------------------------------------------- gated attention (decode)
// prep: qg = [nqh][2][hd] (query | gate per head), kk/vv = [nkv][hd]. q/k rmsnorm (weights [hd]), NeoX rope on the first
// n_rot dims (theta = pos * theta_scale^i), K/V appended to the 8-bit cache [nkv][ctx][hd]. grid nqh + nkv, 256 threads.
struct AttPrepArgs { const float* qg; const float* kk; const float* vv; const float* qnw; const float* knw; float* q; uint8_t* kc; uint8_t* vc;
                     __half* ksc; __half* vsc;
                     const int* pos; int nqh; int nkv; int hd; int n_rot; float theta_scale; float eps; int ctx;
                     const int* rdelta; };   // rope position = *pos + *rdelta (null: 0); the cache row stays *pos
static __global__ void __launch_bounds__(256) k_att_prep(AttPrepArgs a) {
    __shared__ float red[32], buf[256];
    const int h = blockIdx.x, t = threadIdx.x;
    const bool isq = h < a.nqh;
    const int hh = isq ? h : h - a.nqh;
    const float* src = isq ? a.qg + (size_t) hh * 2 * a.hd : a.kk + (size_t) hh * a.hd;
    const float* w = isq ? a.qnw : a.knw;
    const float v = src[t];
    const float ss = block_sum(v * v, red);
    const float scale = 1.f / sqrtf(ss / (float) a.hd + a.eps);
    buf[t] = (v * scale) * w[t];
    __syncthreads();
    const int p = *a.pos;
    const int pr = a.rdelta ? p + *a.rdelta : p;
    float out = buf[t];
    const int half = a.n_rot / 2;
    if (t < a.n_rot) {
        const int i = t < half ? t : t - half;
        const float theta = (float) pr * powf(a.theta_scale, (float) i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        out = t < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (isq) a.q[(size_t) hh * a.hd + t] = out;
    else {
        const size_t e = ((size_t) hh * a.ctx + p) * a.hd + t;
        kv8_store(a.kc, a.ksc, e, out);
        kv8_store(a.vc, a.vsc, e, a.vv[(size_t) hh * a.hd + t]);
    }
}
// split-K attention: grid (nkv, NSPLIT), 128 threads = 4 warps. Each block: the G = nqh/nkv query heads of kv head kh over
// its key range; warp w handles keys w, w+4, ...; lanes split hd=256 (8 dims each). Partials (m, l, o) per (head, split).
constexpr int ATT_NSPLIT = 32;
// blockIdx.z = token m of a verify (M tokens at *pos ...): query rows q + m * nqh * 256, keys [0, *pos + m], partials at
// (m * nqh + head) * ATT_NSPLIT + split. Decode: gridDim.z = 1.
struct AttArgs { const float* q; const uint8_t* kc; const uint8_t* vc; const __half* ksc; const __half* vsc; float* pm; float* pl; float* po; const int* pos; int nqh; int nkv; int ctx; float scale;
                 const int* keys; const int* nkeys; int kstride; };   // keys (optional): token mz attends to keys[mz kstride + i], i < nkeys[mz] (sparse attention)
template <int G>
static __global__ void __launch_bounds__(128) k_att(AttArgs a) {
    __shared__ __align__(16) float qs[G][256];
    __shared__ float wm[4][G], wl[4][G];
    __shared__ __align__(16) float wo[4][G][256];
    const int kh = blockIdx.x, sp = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int mz = blockIdx.z;
    a.q += (size_t) mz * a.nqh * 256; a.pm += (size_t) mz * a.nqh * ATT_NSPLIT; a.pl += (size_t) mz * a.nqh * ATT_NSPLIT;
    a.po += (size_t) mz * a.nqh * ATT_NSPLIT * 256;
    const int* keys = a.keys ? a.keys + (size_t) mz * a.kstride : nullptr;
    const int n = keys ? a.nkeys[mz] : *a.pos + 1 + mz;
    const int per = (n + ATT_NSPLIT - 1) / ATT_NSPLIT;
    const int k0 = sp * per, k1 = min(n, k0 + per);
    for (int i = t; i < G * 256; i += 128) qs[i / 256][i % 256] = a.q[(size_t) (kh * G + i / 256) * 256 + i % 256];
    __syncthreads();
    float m[G], l[G], o[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) { m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[g][d] = 0.f; }
    const uint8_t* K = a.kc + (size_t) kh * a.ctx * 256;
    const uint8_t* V = a.vc + (size_t) kh * a.ctx * 256;
    const __half* KS = a.ksc + (size_t) kh * a.ctx * 8;
    const __half* VS = a.vsc + (size_t) kh * a.ctx * 8;
    for (int ki = k0 + w; ki < k1; ki += 4) {
        const int key = keys ? keys[ki] : ki;
        const uint2 kr = *(const uint2*) (K + (size_t) key * 256 + lane * 8);
        const uint2 vr = *(const uint2*) (V + (size_t) key * 256 + lane * 8);
        const float ks = __half2float(KS[(size_t) key * 8 + (lane >> 2)]), vs = __half2float(VS[(size_t) key * 8 + (lane >> 2)]);
        float kf[8], vf[8];
        kv8_unpack(kr.x, kf); kv8_unpack(kr.y, kf + 4);
        kv8_unpack(vr.x, vf); kv8_unpack(vr.y, vf + 4);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 qa = *(const float4*) &qs[g][lane * 8], qb = *(const float4*) &qs[g][lane * 8 + 4];
            float s = qa.x * kf[0];
            s = fmaf(qa.y, kf[1], s); s = fmaf(qa.z, kf[2], s); s = fmaf(qa.w, kf[3], s);
            s = fmaf(qb.x, kf[4], s); s = fmaf(qb.y, kf[5], s); s = fmaf(qb.z, kf[6], s); s = fmaf(qb.w, kf[7], s);
            s = warp_sum(s * ks) * a.scale;
            const float mn = fmaxf(m[g], s);
            const float c = expf(m[g] - mn), e = expf(s - mn);
            l[g] = l[g] * c + e;
            const float ev = e * vs;
#pragma unroll
            for (int d = 0; d < 8; ++d) o[g][d] = o[g][d] * c + ev * vf[d];
            m[g] = mn;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) { wm[w][g] = m[g]; wl[w][g] = l[g]; }
#pragma unroll
        for (int d = 0; d < 8; ++d) wo[w][g][lane * 8 + d] = o[g][d];
    }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        float M = -INFINITY;
        for (int ww = 0; ww < 4; ++ww) M = fmaxf(M, wm[ww][g]);
        float L = 0.f, O0 = 0.f, O1 = 0.f;
        for (int ww = 0; ww < 4; ++ww) {
            if (wm[ww][g] == -INFINITY) continue;
            const float c = expf(wm[ww][g] - M);
            L += wl[ww][g] * c; O0 += wo[ww][g][t] * c; O1 += wo[ww][g][t + 128] * c;
        }
        const int hq = kh * G + g;
        const size_t pi = (size_t) hq * ATT_NSPLIT + sp;
        if (t == 0) { a.pm[pi] = M; a.pl[pi] = L; }
        a.po[pi * 256 + t] = O0; a.po[pi * 256 + t + 128] = O1;
    }
}
// merge splits, divide, * sigmoid(gate). grid nqh, 256 threads. out [nqh][256]
static __global__ void __launch_bounds__(256) k_att_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                                                  const float* __restrict__ qg, float* __restrict__ out) {
    const int t = threadIdx.x, nh = gridDim.x, mz = blockIdx.y;
    pm += (size_t) mz * nh * ATT_NSPLIT; pl += (size_t) mz * nh * ATT_NSPLIT; po += (size_t) mz * nh * ATT_NSPLIT * 256;
    qg += (size_t) mz * nh * 512; out += (size_t) mz * nh * 256;
    const int h = blockIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ATT_NSPLIT; ++s) M = fmaxf(M, pm[h * ATT_NSPLIT + s]);
    float L = 0.f, O = 0.f;
    for (int s = 0; s < ATT_NSPLIT; ++s) {
        const float m = pm[h * ATT_NSPLIT + s];
        if (m == -INFINITY) continue;
        const float c = expf(m - M);
        L += pl[h * ATT_NSPLIT + s] * c; O += po[((size_t) h * ATT_NSPLIT + s) * 256 + t] * c;
    }
    const float g = qg[(size_t) h * 512 + 256 + t];
    out[h * 256 + t] = (O / L) * (1.f / (1.f + expf(-g)));
}

// ---------------------------------------------------------------- FFN
static __global__ void k_swiglu(const float* __restrict__ gu, float* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gu[i], u = gu[n + i];
    h[i] = (g / (1.f + expf(-g))) * u;
}

// ---------------------------------------------------------------- argmax over n floats: one block of 1024, writes {val, idx}
static __global__ void __launch_bounds__(1024) k_argmax(const float* __restrict__ x, int n, int idx_off, float* out_val, int* out_idx) {
    __shared__ float bv[32]; __shared__ int bi[32];
    float v = -INFINITY; int id = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float xv = x[i]; if (xv > v) { v = xv; id = i; } }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { bv[w] = v; bi[w] = id; }
    __syncthreads();
    if (w == 0) {
        v = bv[lane]; id = bi[lane];
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) { *out_val = v; *out_idx = id + idx_off; }
    }
}


// ---------------------------------------------------------------- draft candidates: top TKQ_K per TKQ_CH-chunk
// grid ceil(n / TKQ_CH), 256 threads; ov / oi[chunk * TKQ_K + r] = r-th largest of the chunk (ids + idx_off)
constexpr int TKQ_CH = 1024, TKQ_K = 16;
static __global__ void __launch_bounds__(256) k_topk_chunk(const float* __restrict__ x, int n, int idx_off, float* __restrict__ ov,
                                                    int* __restrict__ oi) {
    __shared__ float wv[8]; __shared__ int wi[8]; __shared__ int win;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, base = blockIdx.x * TKQ_CH;
    float v[4]; int id[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { id[j] = base + t + 256 * j; v[j] = id[j] < n ? x[id[j]] : -3e38f; }
    for (int r = 0; r < TKQ_K; ++r) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) if (v[j] > bv) { bv = v[j]; bi = id[j]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ovv = __shfl_xor_sync(0xffffffffu, bv, o); const int oii = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ovv > bv || (ovv == bv && oii < bi)) { bv = ovv; bi = oii; }
        }
        if (l == 0) { wv[w] = bv; wi[w] = bi; }
        __syncthreads();
        if (w == 0) {
            bv = l < 8 ? wv[l] : -3e38f; bi = l < 8 ? wi[l] : 0x7fffffff;
#pragma unroll
            for (int o = 4; o; o >>= 1) {
                const float ovv = __shfl_xor_sync(0xffffffffu, bv, o); const int oii = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ovv > bv || (ovv == bv && oii < bi)) { bv = ovv; bi = oii; }
            }
            if (l == 0) { ov[blockIdx.x * TKQ_K + r] = bv; oi[blockIdx.x * TKQ_K + r] = bi + idx_off; win = bi; }
        }
        __syncthreads();
        const int wn = win;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (id[j] == wn) v[j] = -3e38f;
    }
}

}  // namespace qk
}  // namespace duet
