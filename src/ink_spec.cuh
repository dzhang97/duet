// ink_spec.cuh - small-batch (M <= 16 tokens) kernels for speculative verification, and the DSpark drafter kernels.
// fp32 math throughout. Every kernel here is graph-capturable: positions and token ids come from device memory.
#pragma once
#include "ink_prefill.cuh"

namespace duet {
namespace k {

constexpr int VMT = 16;   // max tokens per verify forward

// ---------------------------------------------------------------- multi-row GEMV
// y[m][row] (+)= scale(row) * <W[row], x[m]> for m < M <= MT. Weights: fmt 0 bf16, 1 f32, 2 int8 + per-row f32 scale.
// A block stages x for a K-range (MT * krange floats, dynamic shared memory) once, then its warps stream pairs of rows
// (8 columns per lane per 256-column step, full-width coalesced loads) with [2][MT] accumulators per lane and one
// butterfly reduction per row pair. Segments whose K is split over several blocks write partials to scratch; the last
// block of each row group (ticket counter, reset by it) sums them in a fixed order (deterministic).
struct GvSeg { const void* W; const float* sc; const float* x; float* y; int rows, cols, ldw, ldx, ldy, fmt, accum;
               int krange, nks, nrb, rpb, blk0; float* part; unsigned* ctr; };
constexpr int GV_MAXSEG = 10, GV_SMEM_F = 4096;   // floats of staged x per block
struct GvArgs { GvSeg s[GV_MAXSEG]; int nseg, M; float softcap; };
__device__ __forceinline__ float i8f(uint32_t word, int i) {   // signed byte i of word -> float (no I2F)
    return __uint_as_float(__byte_perm(word ^ 0x80808080u, 0x4Bu, 0x4550 | i)) - 8388736.f;
}
// reduce-scatter N (power of two <= 32) per-lane values over the warp: lane l ends with the total of value
// l >> (5 - log2 N) in v[0]
template <int N>
__device__ __forceinline__ void butterfly(float (&v)[N]) {
    const int l = threadIdx.x & 31;
    int half = N / 2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (half >= 1) {
            const bool up = (l & o) != 0;
#pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                if (i >= half) break;
                const float send = up ? v[i] : v[i + half];
                const float keep = up ? v[i + half] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
            half >>= 1;
        } else {
            v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
        }
    }
}
template <int MT, int RP>   // RP rows per warp step (RP * MT <= 32 accumulators per lane)
__global__ void __launch_bounds__(256) k_gemv_m(GvArgs a) {
    extern __shared__ __align__(16) float xs[];   // [MT][krange]
    __shared__ bool last;
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].blk0) si = i;
    const GvSeg& s = a.s[si];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, M = a.M;
    const int bi = (int) blockIdx.x - s.blk0, rb = bi % s.nrb, ks = bi / s.nrb;
    const int kr = s.krange, k0 = ks * kr, k1 = min(s.cols, k0 + kr), kn = k1 - k0;
    const int fmt = s.fmt, ldw = s.ldw, rows = s.rows;
    for (int i = threadIdx.x; i < MT * (kr / 4); i += 256) {
        const int mm = i / (kr / 4), c4 = i % (kr / 4), c = k0 + 4 * c4;
        ((float4*) xs)[i] = (mm < M && c < k1) ? *(const float4*) (s.x + (size_t) mm * s.ldx + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const int r_lo = rb * s.rpb, r_hi = min(rows, r_lo + s.rpb);
    constexpr int NV = RP * MT;
    constexpr int SH = NV == 32 ? 0 : NV == 16 ? 1 : NV == 8 ? 2 : 3;
    for (int r0 = r_lo + RP * w; r0 < r_hi; r0 += 8 * RP) {
        float acc[NV];
#pragma unroll
        for (int i = 0; i < NV; ++i) acc[i] = 0.f;
#pragma unroll 2
        for (int c = 8 * l; c < kn; c += 256) {
            float wv[RP][8];
#pragma unroll
            for (int q = 0; q < RP; ++q) {
                const int row = min(r0 + q, r_hi - 1);
                const size_t o = (size_t) row * ldw + k0 + c;
                if (fmt == 0) {
                    const uint4 u = __ldg((const uint4*) ((const uint16_t*) s.W + o));
                    const uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) { wv[q][2 * j] = bf16f(uu[j] & 0xffffu); wv[q][2 * j + 1] = bf16f(uu[j] >> 16); }
                } else if (fmt == 1) {
                    const float4 u0 = __ldg((const float4*) ((const float*) s.W + o)), u1 = __ldg((const float4*) ((const float*) s.W + o) + 1);
                    wv[q][0] = u0.x; wv[q][1] = u0.y; wv[q][2] = u0.z; wv[q][3] = u0.w; wv[q][4] = u1.x; wv[q][5] = u1.y; wv[q][6] = u1.z; wv[q][7] = u1.w;
                } else {
                    const uint2 u = __ldg((const uint2*) ((const int8_t*) s.W + o));
#pragma unroll
                    for (int j = 0; j < 4; ++j) { wv[q][j] = i8f(u.x, j); wv[q][4 + j] = i8f(u.y, j); }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m >= M) break;
                const float4 xa = *(const float4*) (xs + m * kr + c), xb = *(const float4*) (xs + m * kr + c + 4);
#pragma unroll
                for (int q = 0; q < RP; ++q)
                    acc[q * MT + m] += wv[q][0] * xa.x + wv[q][1] * xa.y + wv[q][2] * xa.z + wv[q][3] * xa.w
                                     + wv[q][4] * xb.x + wv[q][5] * xb.y + wv[q][6] * xb.z + wv[q][7] * xb.w;
            }
        }
        butterfly<NV>(acc);          // lane l holds value (q, m) = l >> SH
        const int idx = l >> SH, q = idx / MT, m = idx % MT, row = r0 + q;
        if ((l & ((1 << SH) - 1)) == 0 && m < M && row < r_hi) {
            if (s.nks == 1) {
                float v = acc[0];
                if (fmt == 2) v *= s.sc[row];
                if (a.softcap > 0.f) v = a.softcap * tanhf(v / a.softcap);
                float* y = s.y + (size_t) m * s.ldy + row;
                *y = s.accum ? *y + v : v;
            } else {
                s.part[(((size_t) ks * s.nrb + rb) * s.rpb + (row - r_lo)) * MT + m] = acc[0];
            }
        }
    }
    if (s.nks == 1) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) { const unsigned tk = atomicAdd(s.ctr + rb, 1u); last = tk == (unsigned) s.nks - 1; if (last) s.ctr[rb] = 0; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = threadIdx.x; i < s.rpb * MT; i += 256) {
        const int rr = i / MT, mm = i % MT, row = r_lo + rr;
        if (mm >= M || row >= r_hi) continue;
        float v = 0.f;
        for (int k2 = 0; k2 < s.nks; ++k2) v += __ldcg(s.part + (((size_t) k2 * s.nrb + rb) * s.rpb + rr) * MT + mm);
        if (fmt == 2) v *= s.sc[row];
        if (a.softcap > 0.f) v = a.softcap * tanhf(v / a.softcap);
        float* y = s.y + (size_t) mm * s.ldy + row;
        *y = s.accum ? *y + v : v;
    }
}

// ---------------------------------------------------------------- row-per-lane small-batch GEMM (M = 5..16)
// Each lane owns RPL rows (row = r_lo + q * 128 + tid) and accumulates all MT tokens of them over the block's K range:
// weights stream straight from global (16 columns = one or more full 32 B sectors per row per step, next step prefetched
// into registers), x tiles of GR_XK columns are staged in shared memory as [k/4][token] float4 and read as warp-wide
// broadcasts. No cross-lane reduction; split-K partials are summed by the last block in a fixed order.
constexpr int GR_XK = 256;
template <int FMT>
struct GrLd {   // raw 16-column chunk of one row
    static constexpr int NU = FMT == 1 ? 4 : FMT == 0 ? 2 : 1;
    uint4 u[NU];
    __device__ __forceinline__ void load(const void* W, size_t o, int avail) {   // avail = valid columns (>= 8 multiple)
        if (FMT == 0) {
            const uint4* p = (const uint4*) ((const uint16_t*) W + o);
            u[0] = __ldg(p);
            u[NU - 1] = avail >= 16 ? __ldg(p + 1) : make_uint4(0, 0, 0, 0);
        } else if (FMT == 1) {
            const uint4* p = (const uint4*) ((const float*) W + o);
            u[0] = __ldg(p); u[1] = __ldg(p + 1);
            if (avail >= 16) { u[2] = __ldg(p + 2); u[3] = __ldg(p + 3); } else { u[2] = u[3] = make_uint4(0, 0, 0, 0); }
        } else {
            const uint2* p = (const uint2*) ((const int8_t*) W + o);
            const uint2 a = __ldg(p), b = avail >= 16 ? __ldg(p + 1) : make_uint2(0x80808080u ^ 0x80808080u, 0);
            u[0] = make_uint4(a.x, a.y, b.x, b.y);
        }
    }
    __device__ __forceinline__ void cvt(float (&w)[16]) const {
        if (FMT == 0) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t v[4] = {u[j].x, u[j].y, u[j].z, u[j].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) { w[8 * j + 2 * e] = bf16f(v[e] & 0xffffu); w[8 * j + 2 * e + 1] = bf16f(v[e] >> 16); }
            }
        } else if (FMT == 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { w[4 * j] = __uint_as_float(u[j].x); w[4 * j + 1] = __uint_as_float(u[j].y); w[4 * j + 2] = __uint_as_float(u[j].z); w[4 * j + 3] = __uint_as_float(u[j].w); }
        } else {
            const uint32_t v[4] = {u[0].x, u[0].y, u[0].z, u[0].w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) w[4 * j + e] = i8f(v[j], e);
        }
    }
};
template <int MT, int RPL, int FMT>
__device__ __forceinline__ void gr_body(const GvSeg& s, int M, float softcap, float4* xs, bool& last) {
    const int tid = threadIdx.x;
    const int bi = (int) blockIdx.x - s.blk0, rb = bi % s.nrb, ks = bi / s.nrb;
    const int k0 = ks * s.krange, k1 = min(s.cols, k0 + s.krange);
    const int r_lo = rb * s.rpb, r_hi = min(s.rows, r_lo + s.rpb);
    size_t ro[RPL];
#pragma unroll
    for (int q = 0; q < RPL; ++q) ro[q] = (size_t) min(r_lo + q * 128 + tid, r_hi - 1) * s.ldw;
    float acc[RPL][MT];
#pragma unroll
    for (int q = 0; q < RPL; ++q)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[q][t] = 0.f;
#pragma unroll 1
    for (int x0 = k0; x0 < k1; x0 += GR_XK) {
        const int xn = min(GR_XK, k1 - x0);
        __syncthreads();
        for (int i = tid; i < MT * (GR_XK / 4); i += 128) {
            const int t = i / (GR_XK / 4), c4 = i % (GR_XK / 4), c = x0 + 4 * c4;
            xs[c4 * MT + t] = (t < M && c < k1) ? *(const float4*) (s.x + (size_t) t * s.ldx + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        GrLd<FMT> nx[RPL];
#pragma unroll
        for (int q = 0; q < RPL; ++q) nx[q].load(s.W, ro[q] + x0, xn);
#pragma unroll 1
        for (int c = 0; c < xn; c += 16) {
            float w[RPL][16];
#pragma unroll
            for (int q = 0; q < RPL; ++q) nx[q].cvt(w[q]);
            if (c + 16 < xn) {
#pragma unroll
                for (int q = 0; q < RPL; ++q) nx[q].load(s.W, ro[q] + x0 + c + 16, xn - c - 16);
            }
            const float4* xp = xs + (c / 4) * MT;
#pragma unroll
            for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const float4 xv = xp[k4 * MT + t];
#pragma unroll
                    for (int q = 0; q < RPL; ++q)
                        acc[q][t] += w[q][4 * k4] * xv.x + w[q][4 * k4 + 1] * xv.y + w[q][4 * k4 + 2] * xv.z + w[q][4 * k4 + 3] * xv.w;
                }
        }
    }
#pragma unroll
    for (int q = 0; q < RPL; ++q) {
        const int row = r_lo + q * 128 + tid;
        if (row >= r_hi) continue;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            if (s.nks == 1) {
                float v = acc[q][t];
                if (FMT == 2) v *= s.sc[row];
                if (softcap > 0.f) v = softcap * tanhf(v / softcap);
                float* y = s.y + (size_t) t * s.ldy + row;
                *y = s.accum ? *y + v : v;
            } else {
                s.part[(((size_t) ks * s.nrb + rb) * s.rpb + (row - r_lo)) * MT + t] = acc[q][t];
            }
        }
    }
    if (s.nks == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) { const unsigned tk = atomicAdd(s.ctr + rb, 1u); last = tk == (unsigned) s.nks - 1; if (last) s.ctr[rb] = 0; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = tid; i < s.rpb * MT; i += 128) {
        const int rr = i / MT, mm = i % MT, row = r_lo + rr;
        if (mm >= M || row >= r_hi) continue;
        float v = 0.f;
        for (int k2 = 0; k2 < s.nks; ++k2) v += __ldcg(s.part + (((size_t) k2 * s.nrb + rb) * s.rpb + rr) * MT + mm);
        if (FMT == 2) v *= s.sc[row];
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        float* y = s.y + (size_t) mm * s.ldy + row;
        *y = s.accum ? *y + v : v;
    }
}
// ---------------------------------------------------------------- warp-per-row GEMV for a few tokens (M <= MT <= 8)
// The decode GEMV with a token loop: lanes split K (8 columns per lane per step, 512 B per warp per row), every weight
// chunk is applied to the MT token rows of x read through L1, MT warp reductions per row. Memory-bound for small MT.
// Segment fields used: W, sc, x, y, rows, cols, ldw, ldx, ldy, fmt (0 bf16, 1 f32, 2 int8 + row scale), accum, blk0.
template <int MT>
__global__ void __launch_bounds__(256) k_gemv_w(GvArgs a) {
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].blk0) si = i;
    const GvSeg& s = a.s[si];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, M = a.M;
    const int row = ((int) blockIdx.x - s.blk0) * 8 + w;
    if (row >= s.rows) return;
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    const int fmt = s.fmt;
    for (int i = l; i < s.cols / 8; i += 32) {
        float wv[8];
        if (fmt == 0) {
            const uint4 u = __ldg((const uint4*) ((const uint16_t*) s.W + (size_t) row * s.ldw) + i);
            const uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) { wv[2 * j] = bf16f(uu[j] & 0xffffu); wv[2 * j + 1] = bf16f(uu[j] >> 16); }
        } else if (fmt == 1) {
            const float4* p = (const float4*) ((const float*) s.W + (size_t) row * s.ldw) + 2 * i;
            const float4 u0 = __ldg(p), u1 = __ldg(p + 1);
            wv[0] = u0.x; wv[1] = u0.y; wv[2] = u0.z; wv[3] = u0.w; wv[4] = u1.x; wv[5] = u1.y; wv[6] = u1.z; wv[7] = u1.w;
        } else {
            const uint2 u = __ldg((const uint2*) ((const int8_t*) s.W + (size_t) row * s.ldw) + i);
#pragma unroll
            for (int j = 0; j < 4; ++j) { wv[j] = i8f(u.x, j); wv[4 + j] = i8f(u.y, j); }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            const float4* x4 = (const float4*) (s.x + (size_t) t * s.ldx) + 2 * i;
            const float4 xa = __ldg(x4), xb = __ldg(x4 + 1);
            acc[t] += wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w + wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w;
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= M) break;
        float v = warp_sum(acc[t]);
        if (l == 0) {
            if (fmt == 2) v *= s.sc[row];
            if (a.softcap > 0.f) v = a.softcap * tanhf(v / a.softcap);
            float* y = s.y + (size_t) t * s.ldy + row;
            *y = s.accum ? *y + v : v;
        }
    }
}

// k_gemv_w with RP rows per warp (8 * RP rows per block): each x chunk read through L1 serves RP weight chunks
template <int MT, int RP>
__global__ void __launch_bounds__(256) k_gemv_wr(GvArgs a) {
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].blk0) si = i;
    const GvSeg& s = a.s[si];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, M = a.M;
    const int r0 = ((int) blockIdx.x - s.blk0) * 8 * RP + w * RP;
    if (r0 >= s.rows) return;
    float acc[RP][MT];
#pragma unroll
    for (int q = 0; q < RP; ++q)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[q][t] = 0.f;
    const int fmt = s.fmt;
    if (fmt == 1) {   // f32 rows: float4 per lane per step, exactly k_gemv's split (M = 1 results are bit-identical)
        for (int i = l; i < s.cols / 4; i += 32) {
            float4 u[RP];
#pragma unroll
            for (int q = 0; q < RP; ++q) u[q] = __ldg((const float4*) ((const float*) s.W + (size_t) min(r0 + q, s.rows - 1) * s.ldw) + i);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= M) break;
                const float4 xa = __ldg((const float4*) (s.x + (size_t) t * s.ldx) + i);
#pragma unroll
                for (int q = 0; q < RP; ++q) acc[q][t] += u[q].x * xa.x + u[q].y * xa.y + u[q].z * xa.z + u[q].w * xa.w;
            }
        }
    } else
    for (int i = l; i < s.cols / 8; i += 32) {
        float wv[RP][8];
#pragma unroll
        for (int q = 0; q < RP; ++q) {
            const int row = min(r0 + q, s.rows - 1);
            if (fmt == 0) {
                const uint4 u = __ldg((const uint4*) ((const uint16_t*) s.W + (size_t) row * s.ldw) + i);
                const uint32_t uu[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) { wv[q][2 * j] = bf16f(uu[j] & 0xffffu); wv[q][2 * j + 1] = bf16f(uu[j] >> 16); }
            } else {
                const float4* p = (const float4*) ((const float*) s.W + (size_t) row * s.ldw) + 2 * i;
                const float4 u0 = __ldg(p), u1 = __ldg(p + 1);
                wv[q][0] = u0.x; wv[q][1] = u0.y; wv[q][2] = u0.z; wv[q][3] = u0.w; wv[q][4] = u1.x; wv[q][5] = u1.y; wv[q][6] = u1.z; wv[q][7] = u1.w;
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            const float4* x4 = (const float4*) (s.x + (size_t) t * s.ldx) + 2 * i;
            const float4 xa = __ldg(x4), xb = __ldg(x4 + 1);
#pragma unroll
            for (int q = 0; q < RP; ++q)
                acc[q][t] += wv[q][0] * xa.x + wv[q][1] * xa.y + wv[q][2] * xa.z + wv[q][3] * xa.w + wv[q][4] * xb.x + wv[q][5] * xb.y + wv[q][6] * xb.z + wv[q][7] * xb.w;
        }
    }
#pragma unroll
    for (int q = 0; q < RP; ++q) {
        const int row = r0 + q;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            float v = warp_sum(acc[q][t]);
            if (l == 0 && row < s.rows) {
                if (a.softcap > 0.f) v = a.softcap * tanhf(v / a.softcap);
                float* y = s.y + (size_t) t * s.ldy + row;
                *y = s.accum ? *y + v : v;
            }
        }
    }
}

// bf16 variant streaming 64 columns (one 128 B line) per row per step: better DRAM locality than 32 B sectors
template <int MT>
__device__ __forceinline__ void gr_body64(const GvSeg& s, int M, float softcap, float4* xs, bool& last) {
    const int tid = threadIdx.x;
    const int bi = (int) blockIdx.x - s.blk0, rb = bi % s.nrb, ks = bi / s.nrb;
    const int k0 = ks * s.krange, k1 = min(s.cols, k0 + s.krange);
    const int r_lo = rb * s.rpb, r_hi = min(s.rows, r_lo + s.rpb);
    const uint16_t* wrow = (const uint16_t*) s.W + (size_t) min(r_lo + tid, r_hi - 1) * s.ldw;
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.f;
    auto ld = [&](uint4 (&u)[8], int c, int avail) {
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = 8 * j < avail ? __ldg((const uint4*) (wrow + c) + j) : make_uint4(0, 0, 0, 0);
    };
#pragma unroll 1
    for (int x0 = k0; x0 < k1; x0 += GR_XK) {
        const int xn = min(GR_XK, k1 - x0);
        __syncthreads();
        for (int i = tid; i < MT * (GR_XK / 4); i += 128) {
            const int t = i / (GR_XK / 4), c4 = i % (GR_XK / 4), c = x0 + 4 * c4;
            xs[c4 * MT + t] = (t < M && c < k1) ? *(const float4*) (s.x + (size_t) t * s.ldx + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        uint4 cur[8], nxt[8];
        ld(cur, x0, xn);
#pragma unroll 1
        for (int c = 0; c < xn; c += 64) {
            if (c + 64 < xn) ld(nxt, x0 + c + 64, xn - c - 64);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v[4] = {cur[j].x, cur[j].y, cur[j].z, cur[j].w};
                float w[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) { w[2 * e] = bf16f(v[e] & 0xffffu); w[2 * e + 1] = bf16f(v[e] >> 16); }
                const float4* xp = xs + ((c + 8 * j) / 4) * MT;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const float4 xa = xp[t], xb = xp[MT + t];
                    acc[t] += w[0] * xa.x + w[1] * xa.y + w[2] * xa.z + w[3] * xa.w + w[4] * xb.x + w[5] * xb.y + w[6] * xb.z + w[7] * xb.w;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) cur[j] = nxt[j];
        }
    }
    const int row = r_lo + tid;
    if (row < r_hi) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= M) break;
            if (s.nks == 1) {
                float v = acc[t];
                if (softcap > 0.f) v = softcap * tanhf(v / softcap);
                float* y = s.y + (size_t) t * s.ldy + row;
                *y = s.accum ? *y + v : v;
            } else {
                s.part[(((size_t) ks * s.nrb + rb) * s.rpb + (row - r_lo)) * MT + t] = acc[t];
            }
        }
    }
    if (s.nks == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) { const unsigned tk = atomicAdd(s.ctr + rb, 1u); last = tk == (unsigned) s.nks - 1; if (last) s.ctr[rb] = 0; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = tid; i < s.rpb * MT; i += 128) {
        const int rr = i / MT, mm = i % MT, rw = r_lo + rr;
        if (mm >= M || rw >= r_hi) continue;
        float v = 0.f;
        for (int k2 = 0; k2 < s.nks; ++k2) v += __ldcg(s.part + (((size_t) k2 * s.nrb + rb) * s.rpb + rr) * MT + mm);
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        float* y = s.y + (size_t) mm * s.ldy + rw;
        *y = s.accum ? *y + v : v;
    }
}
template <int MT>
__global__ void __launch_bounds__(128) k_gemv_r64(GvArgs a) {   // rpb must be 128
    __shared__ float4 xs[MT * GR_XK / 4];
    __shared__ bool last;
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].blk0) si = i;
    const GvSeg& s = a.s[si];
    if (s.fmt == 0) gr_body64<MT>(s, a.M, a.softcap, xs, last);
    else if (s.fmt == 1) gr_body<MT, 1, 1>(s, a.M, a.softcap, xs, last);
    else gr_body<MT, 1, 2>(s, a.M, a.softcap, xs, last);
}
// ---------------------------------------------------------------- depth mix for a few tokens (decode-style)
// grid (MIX_NB, M): the 9 blocks of a token exchange partial sums through global memory with an in-kernel barrier on
// that token's counter (monotonic, always MIX_NB arrivals per launch). Optional per-output inverse RMS (inv[q][m]).
struct MixVArgs { const float* s[MIX_MAXS]; int ns; const float* q; int nq; float* out[MIX_MAXQ]; const float* nw[MIX_MAXQ];
                  float* inv[MIX_MAXQ]; float eps; float* part; unsigned* ctr; };
constexpr int MIX_PART = MIX_NB * (MIX_NV + MIX_MAXQ);
__device__ __forceinline__ void mix_v_dev(const MixVArgs& a, const int m) {
    __shared__ float red[MIX_NV][MIX_T + 1];
    __shared__ float tot[MIX_NV];
    __shared__ float wsm[MIX_MAXQ][MIX_MAXS];
    __shared__ float ninv[MIX_MAXQ];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, col4 = blockIdx.x * MIX_T + t;
    const size_t ro = (size_t) m * D;
    float* part = a.part + (size_t) m * MIX_PART;
    unsigned* ctr = a.ctr + m;
    const int ns = a.ns, nq = a.nq;
    float4 v[MIX_MAXS], qv[MIX_MAXQ];
#pragma unroll
    for (int s2 = 0; s2 < MIX_MAXS; ++s2) v[s2] = s2 < ns ? ((const float4*) (a.s[s2] + ro))[col4] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) qv[q] = q < nq ? ((const float4*) (a.q + (size_t) q * D))[col4] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s2 = 0; s2 < MIX_MAXS; ++s2) {
        red[s2 * (MIX_MAXQ + 1)][t] = v[s2].x * v[s2].x + v[s2].y * v[s2].y + v[s2].z * v[s2].z + v[s2].w * v[s2].w;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q)
            red[s2 * (MIX_MAXQ + 1) + 1 + q][t] = v[s2].x * qv[q].x + v[s2].y * qv[q].y + v[s2].z * qv[q].z + v[s2].w * qv[q].w;
    }
    __syncthreads();
    if (t < MIX_NV) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < MIX_T; j += 4) { acc[0] += red[t][j]; acc[1] += red[t][j + 1]; acc[2] += red[t][j + 2]; acc[3] += red[t][j + 3]; }
        part[blockIdx.x * MIX_NV + t] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    grid_barrier(ctr, MIX_NB);
    if (t < MIX_NV) {
        float x[MIX_NB];
#pragma unroll
        for (int b = 0; b < MIX_NB; ++b) x[b] = __ldcg(part + b * MIX_NV + t);
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < MIX_NB; ++b) sum += x[b];
        tot[t] = sum;
    }
    __syncthreads();
    for (int q = w; q < nq; q += 2) {
        const float ss = l < ns ? tot[l * (MIX_MAXQ + 1)] : 0.f, dq = l < ns ? tot[l * (MIX_MAXQ + 1) + 1 + q] : 0.f;
        const float inv = rsqrtf(ss / D + a.eps);
        const float sc = l < ns ? dq * inv * rsqrtf((float) D) : -1e30f;
        float mx = sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float e = l < ns ? __expf(sc - mx) : 0.f;
        const float sum = warp_sum(e);
        if (l < MIX_MAXS) wsm[q][l] = e / sum * inv;
    }
    __syncthreads();
    float4 o[MIX_MAXQ];
    bool need_norm = false;
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) {
        o[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q < nq) {
#pragma unroll
            for (int s2 = 0; s2 < MIX_MAXS; ++s2) {
                const float ws = s2 < ns ? wsm[q][s2] : 0.f;
                o[q].x += ws * v[s2].x; o[q].y += ws * v[s2].y; o[q].z += ws * v[s2].z; o[q].w += ws * v[s2].w;
            }
            need_norm |= a.nw[q] != nullptr || a.inv[q] != nullptr;
        }
    }
    if (need_norm) {
        float* p2 = part + MIX_NB * MIX_NV;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q) red[q][t] = o[q].x * o[q].x + o[q].y * o[q].y + o[q].z * o[q].z + o[q].w * o[q].w;
        __syncthreads();
        if (t < MIX_MAXQ) {
            float acc = 0.f;
#pragma unroll 16
            for (int j = 0; j < MIX_T; ++j) acc += red[t][j];
            p2[blockIdx.x * MIX_MAXQ + t] = acc;
        }
        grid_barrier(ctr, MIX_NB);
        if (t < MIX_MAXQ) {
            float x[MIX_NB];
#pragma unroll
            for (int b = 0; b < MIX_NB; ++b) x[b] = __ldcg(p2 + b * MIX_MAXQ + t);
            float sum = 0.f;
#pragma unroll
            for (int b = 0; b < MIX_NB; ++b) sum += x[b];
            ninv[t] = rsqrtf(sum / D + a.eps);
            if (blockIdx.x == 0 && t < nq && a.inv[t]) a.inv[t][m] = ninv[t];
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) {
        if (q >= nq) break;
        float4 r = o[q];
        if (a.nw[q]) {
            const float4 nw = ((const float4*) a.nw[q])[col4];
            const float inv = ninv[q];
            r.x *= inv * nw.x; r.y *= inv * nw.y; r.z *= inv * nw.z; r.w *= inv * nw.w;
        }
        ((float4*) (a.out[q] + ro))[col4] = r;
    }
}
__global__ void __launch_bounds__(MIX_T) k_mix_v(MixVArgs a) { mix_v_dev(a, blockIdx.y); }

// ---------------------------------------------------------------- loop controllers for a few tokens
// g_m = gc[m] * ic[m] + gm[m] * im[m]  (gc/gm = Wd halves . cur / msg from a GEMV, ic/im = inverse RMS of cur / msg)
// out[j][m][d] = (1 - tanh(<Wf[d], g_m>)) cur[m][d] + tanh(<Wg[d], g_m>) msg[m][d]; warp per d, grid (D/8, nctrl)
struct CtrlMArgs { const float* cur[4]; const float* msg[4]; const float* wg[4]; const float* wf[4];
                   const float* gc[4]; const float* gm[4]; const float* ic[4]; const float* im[4]; float* out[4]; int M; };
__global__ void __launch_bounds__(256) k_ctrl_out_mv(CtrlMArgs a) {
    __shared__ float gs[VMT][64];
    const int j = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31, M = a.M;
    for (int i = t; i < M * 64; i += 256) { const int m = i / 64; gs[m][i % 64] = a.gc[j][i] * a.ic[j][m] + a.gm[j][i] * a.im[j][m]; }
    __syncthreads();
    const int d = blockIdx.x * 8 + w;
    const float g0 = a.wg[j][(size_t) d * 64 + l], g1 = a.wg[j][(size_t) d * 64 + 32 + l];
    const float f0 = a.wf[j][(size_t) d * 64 + l], f1 = a.wf[j][(size_t) d * 64 + 32 + l];
    float v[2 * VMT];
#pragma unroll
    for (int m = 0; m < VMT; ++m) {
        const float x0 = gs[m][l], x1 = gs[m][32 + l];
        v[2 * m] = g0 * x0 + g1 * x1;
        v[2 * m + 1] = f0 * x0 + f1 * x1;
    }
    butterfly<2 * VMT>(v);          // lane l: value l = (m = l/2, g|f = l&1)
    const float other = __shfl_xor_sync(0xffffffffu, v[0], 1);
    const int m = l >> 1;
    if ((l & 1) == 0 && m < M) {
        const float G = v[0], F = other;
        const size_t o = (size_t) m * D + d;
        a.out[j][o] = (1.f - tanhf(F)) * a.cur[j][o] + tanhf(G) * a.msg[j][o];
    }
}
// ---------------------------------------------------------------- loop controllers for M rows, messages once per pass
// The messages of a pass depend only on the bank, so the messages of every core layer (k_mix_multi_v) and the message
// halves of their controller gates (k_ctrl_msg_v: mt[c][m][r] = <Wd_c[r][D:], msg_c[m]>, mt[c][m][64] = |msg_c[m]|^2,
// grid (64, nctrl)) run once at the start of the pass. Per visit: k_ctrl_down2_v = cur halves -> gate[c][m][r]
// (grid (64, nc)); k_ctrl_out2_v = out rows for 4 tokens per block (grid (D/8, nc, ceil(M/4))), the last block of each
// (controller, token group) writes y = rmsnorm(out) * nw for its rows. Same reductions as the decode kernels.
struct MixVMultiArgs { MixVArgs m[12]; };
__global__ void __launch_bounds__(MIX_T) k_mix_multi_v(MixVMultiArgs a) { mix_v_dev(a.m[blockIdx.z], blockIdx.y); }
constexpr int CMT = 65 * VMT;   // mt floats per controller
struct CtrlMsgVArgs { const float* msg[48]; const float* wd[48]; float* mt; int M; };
__global__ void __launch_bounds__(256) k_ctrl_msg_v(CtrlMsgVArgs a) {
    __shared__ float r2[8][2][4];
    const int c = blockIdx.y, r = blockIdx.x, wi = threadIdx.x >> 5, l = threadIdx.x & 31, M = a.M;
    const float* w = a.wd[c] + (size_t) r * 2 * D + D;
    const float* ms = a.msg[c];
    for (int m0 = 0; m0 < M; m0 += 4) {
        float s2[4] = {0.f, 0.f, 0.f, 0.f}, d2[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = threadIdx.x; i < D; i += 256) {
            const float wv = w[i];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (m0 + j < M) { const float x = ms[(size_t) (m0 + j) * D + i]; s2[j] += x * x; d2[j] += wv * x; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { s2[j] = warp_sum(s2[j]); d2[j] = warp_sum(d2[j]); }
        if (l == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { r2[wi][0][j] = s2[j]; r2[wi][1][j] = d2[j]; }
        }
        __syncthreads();
        if (threadIdx.x < 4 && m0 + (int) threadIdx.x < M) {
            const int j = threadIdx.x;
            float t1 = 0.f, t3 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { t1 += r2[i][0][j]; t3 += r2[i][1][j]; }
            float* mt = a.mt + (size_t) c * CMT + (m0 + j) * 65;
            mt[r] = t3;
            if (r == 0) mt[64] = t1;
        }
        __syncthreads();
    }
}
struct CtrlXVArgs { const float* cur[4]; const float* msg[4]; const float* mt[4]; const float* im[4]; const float* wd[4]; const float* wg[4];
                    const float* wf[4]; const float* nw[4]; float* y[4]; float* gate; float* out[4]; float eps; unsigned* ctr; int M; };
__global__ void __launch_bounds__(256) k_ctrl_down2_v(CtrlXVArgs a) {
    __shared__ float r4[8][2][4];
    const int c = blockIdx.y, r = blockIdx.x, wi = threadIdx.x >> 5, l = threadIdx.x & 31, M = a.M;
    const float* cu = a.cur[c];
    const float* w = a.wd[c] + (size_t) r * 2 * D;
    for (int m0 = 0; m0 < M; m0 += 4) {
        float s1[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = threadIdx.x; i < D; i += 256) {
            const float wv = w[i];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (m0 + j < M) { const float x = cu[(size_t) (m0 + j) * D + i]; s1[j] += x * x; d1[j] += wv * x; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { s1[j] = warp_sum(s1[j]); d1[j] = warp_sum(d1[j]); }
        if (l == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { r4[wi][0][j] = s1[j]; r4[wi][1][j] = d1[j]; }
        }
        __syncthreads();
        if (threadIdx.x < 4 && m0 + (int) threadIdx.x < M) {
            const int j = threadIdx.x, m = m0 + j;
            float t0 = 0.f, t2 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { t0 += r4[i][0][j]; t2 += r4[i][1][j]; }
            a.gate[((size_t) c * VMT + m) * 64 + r] = t2 * rsqrtf(t0 / D + a.eps) + a.mt[c][m * 65 + r] * a.im[c][m];
        }
        __syncthreads();
    }
}
// Controllers for M rows with the message halves precomputed per pass (GEMV segments into mt[c][m][r], ldy 65) and the
// message inverse RMS from the message mix (im). gate[m][r] = gc[m][r] * ic[m] + mt[m][r] * im[m]; out rows as
// k_ctrl_out_mv; the last block of each controller writes y[m] = rmsnorm(out[m]) * nw (warp per row). grid (D/8, nc)
struct CtrlM3Args { const float* cur[4]; const float* msg[4]; const float* wg[4]; const float* wf[4]; const float* gc[4];
                    const float* mt[4]; const float* ic[4]; const float* im[4]; float* out[4]; float* y[4]; const float* nw[4];
                    float eps; unsigned* ctr; int M; const float* gate; };   // gate: [4][VMT][64] precomputed (k_ctrl_down2_v)
template <int MT>
__global__ void __launch_bounds__(256) k_ctrl_out3_v(CtrlM3Args a) {
    __shared__ float gs[MT][64];
    __shared__ bool last;
    const int j = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31, M = a.M;
    for (int i = t; i < M * 64; i += 256) {
        const int m = i / 64, r = i % 64;
        gs[m][r] = a.gate ? a.gate[((size_t) j * VMT + m) * 64 + r] : a.gc[j][i] * a.ic[j][m] + a.mt[j][m * 65 + r] * a.im[j][m];
    }
    __syncthreads();
    {
        const int d = blockIdx.x * 8 + w;
        const float g0 = a.wg[j][(size_t) d * 64 + l], g1 = a.wg[j][(size_t) d * 64 + 32 + l];
        const float f0 = a.wf[j][(size_t) d * 64 + l], f1 = a.wf[j][(size_t) d * 64 + 32 + l];
        float v[2 * MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float x0 = m < M ? gs[m][l] : 0.f, x1 = m < M ? gs[m][32 + l] : 0.f;
            v[2 * m] = g0 * x0 + g1 * x1;
            v[2 * m + 1] = f0 * x0 + f1 * x1;
        }
        butterfly<2 * MT>(v);          // lane l: value (l >> SH) = (m, g|f)
        constexpr int SH = MT == 16 ? 0 : MT == 8 ? 1 : MT == 4 ? 2 : MT == 2 ? 3 : 4;
        const float other = __shfl_xor_sync(0xffffffffu, v[0], 1 << SH);
        const int idx = l >> SH, m = idx >> 1;
        if ((l & ((2 << SH) - 1)) == 0 && m < M) {
            const size_t o = (size_t) m * D + d;
            a.out[j][o] = (1.f - tanhf(other)) * a.cur[j][o] + tanhf(v[0]) * a.msg[j][o];
        }
    }
    __syncthreads();
    if (t == 0) {
        __threadfence();
        last = atomicAdd(a.ctr + j, 1u) == gridDim.x - 1u;
        if (last) a.ctr[j] = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (MT <= 2) {   // block-wide norm per row (lower latency for one or two rows)
        __shared__ float red[32];
        for (int m = 0; m < M; ++m) {
            const float* x = a.out[j] + (size_t) m * D;
            float v[D / 256], ss = 0.f;
#pragma unroll
            for (int i = 0; i < D / 256; ++i) v[i] = __ldcg(x + t + i * 256);
#pragma unroll
            for (int i = 0; i < D / 256; ++i) ss += v[i] * v[i];
            ss = block_sum(ss, red);
            const float inv = rsqrtf(ss / D + a.eps);
#pragma unroll
            for (int i = 0; i < D / 256; ++i) a.y[j][(size_t) m * D + t + i * 256] = v[i] * inv * a.nw[j][t + i * 256];
        }
        return;
    }
    for (int m = w; m < M; m += 8) {
        const float* x = a.out[j] + (size_t) m * D;
        float v[D / 32], ss = 0.f;
#pragma unroll
        for (int i = 0; i < D / 128; ++i) { const float4 q = __ldcg((const float4*) x + l + 32 * i); v[4*i] = q.x; v[4*i+1] = q.y; v[4*i+2] = q.z; v[4*i+3] = q.w; }
#pragma unroll
        for (int i = 0; i < D / 32; ++i) ss += v[i] * v[i];
        ss = warp_sum(ss);
        const float inv = rsqrtf(ss / D + a.eps);
        float* y = a.y[j] + (size_t) m * D;
#pragma unroll
        for (int i = 0; i < D / 128; ++i) {
            const float4 nw = ((const float4*) a.nw[j])[l + 32 * i];
            ((float4*) y)[l + 32 * i] = make_float4(v[4*i] * inv * nw.x, v[4*i+1] * inv * nw.y, v[4*i+2] * inv * nw.z, v[4*i+3] * inv * nw.w);
        }
    }
}

// batched row rms norms: y[j][m] = x[j][m] * inv * w[j]; grid (M, n)
__global__ void k_rmsnorm_mv(NormArgs a) {
    __shared__ float red[32];
    const int j = blockIdx.y;
    const size_t ro = (size_t) blockIdx.x * D;
    const float* x = a.x[j] + ro;
    float v[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { v[i] = x[threadIdx.x + i * 256]; ss += v[i] * v[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + a.eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { const int d = threadIdx.x + i * 256; a.y[j][ro + d] = v[i] * inv * (a.w[j] ? a.w[j][d] : 1.f); }
}
// q/r clip + tau (blockIdx.y < 12) and K/V conv + clip/norm + cache store (blockIdx.y >= 12) in one launch
__global__ void k_qrkv_m(float* __restrict__ q, float* __restrict__ r, const float* __restrict__ qclip, const float* __restrict__ rclip,
                         const float* __restrict__ kraw, const float* __restrict__ vraw, const float* __restrict__ kdyn,
                         const float* __restrict__ vdyn, const float* __restrict__ kw, const float* __restrict__ vw,
                         const float* __restrict__ khist, const float* __restrict__ vhist, __half* kc, __half* vc,
                         int ring, int global, float qk_clip, float rel_clip, float alpha, int log_floor, float eps,
                         const int* __restrict__ ppos) {
    __shared__ float red[32];
    const int tkn = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int pos = *ppos + tkn;
    if (h < LQH) {
        const float tau = global ? 1.f + alpha * logf(fmaxf(1.f, (float) (pos + 1) / (float) log_floor)) : 1.f;
        float* qp = q + (size_t) tkn * LQD + h * HD;
        float v = qp[t] * qclip[h * HD + t];
        const float n = sqrtf(block_sum(v * v, red)) + 1e-6f;
        qp[t] = v * fminf(1.f, qk_clip / n) * tau * 0.08838834764831845f;
        float* rp = r + (size_t) tkn * LQH * DREL + h * DREL;
        float rv = t < DREL ? rp[t] * rclip[h * DREL + t] : 0.f;
        const float rn = sqrtf(block_sum(rv * rv, red)) + 1e-6f;
        if (t < DREL) rp[t] = rv * fminf(1.f, rel_clip / rn) * tau;
        return;
    }
    const int kh = h - LQH, c = kh * HD + t;
    const size_t slot = (size_t) (pos % ring) * LKD + c;
    const float scale = global ? (1.f / 3.f) : rsqrtf(5.f);
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* raw = which ? vraw : kraw;
        const float* hist = which ? vhist : khist;
        const float* sw = (which ? vw : kw) + (size_t) c * 4;
        const float x = raw[(size_t) tkn * LKD + c];
        const float h0 = conv_row(raw, hist, tkn, c, LKD, 3), h1 = conv_row(raw, hist, tkn, c, LKD, 2), h2 = conv_row(raw, hist, tkn, c, LKD, 1);
        float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + x * sw[3];
        if (global) {
            const float* dt = (which ? vdyn : kdyn) + (size_t) tkn * 16 + kh * 4;
            acc += x * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
        }
        float y = (x + acc) * scale;
        const float ss = block_sum(y * y, red);
        if (which == 0) { y *= fminf(1.f, qk_clip / (sqrtf(ss) + 1e-6f)); kc[slot] = __float2half(y); }
        else { y *= rsqrtf(ss / HD + eps); vc[slot] = __float2half(y); }
    }
}

// ---------------------------------------------------------------- multi-query split-K attention (GQA 3)
// Grid (kv head, split), 128 threads. Rows = (token m, local head h) pairs, 3*MT of them, all streamed against each key
// tile of 16 keys once. Visible keys per row: target mode (blk_hi < 0): [qpos - win + 1, qpos] (win = 0: from 0),
// qpos = *pos + m; block mode (drafter): every row sees [max(0, *pos - win + 1), *pos + blk_hi].
// Score = q (pre-scaled) . k + <r, relpT[qpos - kpos]> (when relpT and dist < 1024).
constexpr int AM_KT = 16;
struct AttnMArgs {
    const float* q; int q_ld;           // row m, head hq: q + m*q_ld + hq*128
    const float* r; int r_ld;           // relative queries (or null): r + m*r_ld + hq*16
    const float* relpT;                 // [1024][16] or null
    const __half* kc; const __half* vc; int kv_ld; int ring;   // cache rows [ring][kv_ld]; head kvh at kvh*128
    const int* pos; int M; int win; int blk_hi; int nsplit; int nqh;
    float* pm; float* pl; float* po;    // [(m*nqh + hq)*nsplit + sp] (po: x128)
    const float* sink; int sink_ld;     // merge: sink logit per (m, hq) or null
    const float* gate; int gate_ld;     // merge: sigmoid gate per (m, hq*128+d) or null
    float* out; int out_ld;
};
__device__ __forceinline__ void am_range(const AttnMArgs& a, int P, int m, int& lo, int& hi) {
    if (a.blk_hi >= 0) { lo = a.win > 0 ? max(0, P - a.win + 1) : 0; hi = P + a.blk_hi; }
    else { const int qp = P + m; lo = a.win > 0 ? max(0, qp - a.win + 1) : 0; hi = qp; }
}
__device__ __forceinline__ void am_span(const AttnMArgs& a, int P, int& k_lo, int& k_hi, int& per, int& nact) {
    int lo1, hi0;
    am_range(a, P, 0, k_lo, hi0);
    am_range(a, P, a.M - 1, lo1, k_hi);
    const int n = k_hi - k_lo + 1;
    per = max(32, ((n + a.nsplit - 1) / a.nsplit + AM_KT - 1) / AM_KT * AM_KT);
    nact = (n + per - 1) / per;
}
template <int MT>
__global__ void __launch_bounds__(128) k_attn_m(AttnMArgs a) {
    constexpr int NR = 3 * MT, RPT = (NR + 7) / 8;   // score rows per thread (g + 8i, the last group partial for MT < 8)
    __shared__ __align__(16) float qs[NR][HD + 4];
    __shared__ __align__(16) float ks[AM_KT][HD + 4];
    __shared__ __align__(16) float vs[AM_KT][HD];
    __shared__ __align__(16) float ss[NR][AM_KT];
    __shared__ __align__(16) float rq[NR][DREL];
    __shared__ float s_m[NR], s_l[NR], s_c[NR];
    __shared__ int s_lo[NR], s_hi[NR];
    const int kvh = blockIdx.x, sp = blockIdx.y, t = threadIdx.x;
    const int P = *a.pos, m0 = blockIdx.z * MT, M = min(MT, a.M - m0);   // this block: token rows m0..m0+M-1
    int k_lo, k_hi, per, nact;
    am_span(a, P, k_lo, k_hi, per, nact);
    if (sp >= nact) return;
    const int k0 = k_lo + sp * per, k1 = min(k_hi + 1, k0 + per);
    for (int i = t; i < NR * (HD / 4); i += 128) {
        const int row = i / (HD / 4), d4 = i % (HD / 4), m = row / 3, hq = kvh * 3 + row % 3;
        ((float4*) qs[row])[d4] = m < M ? *(const float4*) (a.q + (size_t) (m0 + m) * a.q_ld + hq * HD + 4 * d4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int i = t; i < NR * DREL; i += 128) {
        const int row = i / DREL, cc = i % DREL, m = row / 3, hq = kvh * 3 + row % 3;
        rq[row][cc] = (a.r && m < M) ? a.r[(size_t) (m0 + m) * a.r_ld + hq * DREL + cc] : 0.f;
    }
    if (t < NR) {
        const int m = t / 3;
        int lo = 1, hi = 0;
        if (m < M) am_range(a, P, m0 + m, lo, hi);
        s_lo[t] = lo; s_hi[t] = hi; s_m[t] = -1e30f; s_l[t] = 0.f;
    }
    float o[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) o[i] = 0.f;
    for (int kt = k0; kt < k1; kt += AM_KT) {
        __syncthreads();
        for (int i = t; i < AM_KT * (HD / 8); i += 128) {
            const int kk = i / (HD / 8), c8 = (i % (HD / 8)) * 8, kp = kt + kk;
            float kf[8], vf[8];
            if (kp < k1) {
                const size_t row = (size_t) (kp % a.ring) * a.kv_ld + kvh * HD + c8;
                const uint4 ku = *(const uint4*) (a.kc + row), vu = *(const uint4*) (a.vc + row);
                const __half2* k2 = (const __half2*) &ku; const __half2* v2 = (const __half2*) &vu;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf2 = __half22float2(k2[j]), vf2 = __half22float2(v2[j]);
                    kf[2 * j] = kf2.x; kf[2 * j + 1] = kf2.y; vf[2 * j] = vf2.x; vf[2 * j + 1] = vf2.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) kf[j] = vf[j] = 0.f;
            }
            *(float4*) &ks[kk][c8] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            *(float4*) &ks[kk][c8 + 4] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            *(float4*) &vs[kk][c8] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            *(float4*) &vs[kk][c8 + 4] = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();
        {   // scores: key kk = t & 15, rows g + 8i
            const int kk = t & 15, g = t >> 4, kp = kt + kk;
            float sc[RPT];
#pragma unroll
            for (int i = 0; i < RPT; ++i) sc[i] = 0.f;
#pragma unroll 4
            for (int d4 = 0; d4 < HD / 4; ++d4) {
                const float4 kv = ((const float4*) ks[kk])[d4];
#pragma unroll
                for (int i = 0; i < RPT; ++i) {
                    if (g + 8 * i >= NR) break;
                    const float4 qv = ((const float4*) qs[g + 8 * i])[d4];
                    sc[i] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const int row = g + 8 * i;
                if (row >= NR) break;
                const bool ok = kp < k1 && kp >= s_lo[row] && kp <= s_hi[row];
                float b = 0.f;
                if (ok && a.relpT) {
                    const int dist = P + m0 + row / 3 - kp;
                    if (dist >= 0 && dist < REL_EXT) {
                        const float4* rp = (const float4*) (a.relpT + (size_t) dist * DREL);
                        const float4* qq = (const float4*) rq[row];
#pragma unroll
                        for (int j = 0; j < 4; ++j) { const float4 x = __ldg(rp + j), y = qq[j]; b += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w; }
                    }
                }
                ss[row][kk] = ok ? sc[i] + b : -1e30f;
            }
        }
        __syncthreads();
        {   // online softmax, half-warp per row
            const int hw = t >> 4, kk = t & 15;
            for (int row = hw; row < NR; row += 8) {
                const float s = ss[row][kk];
                float mx = s;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                const float mo = s_m[row], mn = fmaxf(mo, mx);
                const float p = s > -1e29f ? __expf(s - mn) : 0.f;
                float sum = p;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
                __syncwarp();
                if (kk == 0) { const float c = __expf(mo - mn); s_c[row] = c; s_l[row] = s_l[row] * c + sum; s_m[row] = mn; }
                ss[row][kk] = p;
            }
        }
        __syncthreads();
        {   // o[row][t] = o*c + sum_k p[row][k] v[k][t]
            float vcol[AM_KT];
#pragma unroll
            for (int kk = 0; kk < AM_KT; ++kk) vcol[kk] = vs[kk][t];
#pragma unroll
            for (int row = 0; row < NR; ++row) {
                float acc = o[row] * s_c[row];
#pragma unroll
                for (int k4 = 0; k4 < AM_KT / 4; ++k4) {
                    const float4 p = ((const float4*) ss[row])[k4];
                    acc += p.x * vcol[4 * k4] + p.y * vcol[4 * k4 + 1] + p.z * vcol[4 * k4 + 2] + p.w * vcol[4 * k4 + 3];
                }
                o[row] = acc;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int row = 0; row < NR; ++row) {
        const int m = row / 3;
        if (m >= M) break;
        const size_t idx = ((size_t) (m0 + m) * a.nqh + kvh * 3 + row % 3) * a.nsplit + sp;
        a.po[idx * HD + t] = o[row];
        if (t == 0) { a.pm[idx] = s_m[row]; a.pl[idx] = s_l[row]; }
    }
}
// merge splits (+ zero-value sink, + sigmoid gate): grid (M, nqh), 128 threads
__global__ void k_attn_merge_m(AttnMArgs a) {
    const int m = blockIdx.x, hq = blockIdx.y, d = threadIdx.x;
    int k_lo, k_hi, per, nact;
    am_span(a, *a.pos, k_lo, k_hi, per, nact);
    const size_t b = ((size_t) m * a.nqh + hq) * a.nsplit;
    float Mx = a.sink ? a.sink[(size_t) m * a.sink_ld + hq] : -1e30f;
    for (int s = 0; s < nact; ++s) Mx = fmaxf(Mx, a.pm[b + s]);
    float L = a.sink ? __expf(a.sink[(size_t) m * a.sink_ld + hq] - Mx) : 0.f, O = 0.f;
    for (int s = 0; s < nact; ++s) {
        const float cc = __expf(a.pm[b + s] - Mx);
        L += cc * a.pl[b + s];
        O += cc * a.po[(b + s) * HD + d];
    }
    float v = O / L;
    if (a.gate) { const float g = a.gate[(size_t) m * a.gate_ld + hq * HD + d]; v *= 1.f / (1.f + __expf(-g)); }
    a.out[(size_t) m * a.out_ld + hq * HD + d] = v;
}

// ---------------------------------------------------------------- P2P all-reduce of M rows x D (column-sliced blocks)
// Block b owns columns [128b, 128b+128) of every row: stores its slice into the peer's buffer, flags it, waits for the
// peer's flag on the same slice, then runs the fused epilogue (short conv over the rows with the committed history,
// residual / block rule). The conv history is NOT advanced: the summed rows go to `stage` and are committed after
// acceptance (k_commit_hist).
constexpr int ARV_COLS = 256, ARV_NB = D / ARV_COLS, ARV_T = ARV_COLS / 4;   // block: 256 columns, float4 per thread
struct ArVArgs { const float* local; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                 const unsigned* base; int idx; int M;
                 const float* hist; const float* cw; float* cur; float* block_dst; int boundary; float* stage; float* out;
                 const float* ybuf; const int* posof; const float* wts; };   // ybuf: local = weighted sum of expert rows
__global__ void __launch_bounds__(ARV_T) k_ar_v(ArVArgs a) {
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1, b = blockIdx.x, c = b * ARV_COLS + 4 * threadIdx.x;
    float* pr = a.peer_recv + (size_t) buf * VMT * D;
    const float* orc = a.own_recv + (size_t) buf * VMT * D;
    float4 loc[VMT];
#pragma unroll
    for (int m = 0; m < VMT; ++m) {
        if (m >= a.M) break;
        float4 v;
        if (a.ybuf) {   // MoE output: sum_k w[m][k] * ybuf[posof[m*8+k]] in a fixed order
            v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float wk = a.wts[m * TOPK + k];
                const float4 y = *(const float4*) (a.ybuf + (size_t) a.posof[m * TOPK + k] * D + c);
                v.x += wk * y.x; v.y += wk * y.y; v.z += wk * y.z; v.w += wk * y.w;
            }
        } else v = *(const float4*) (a.local + (size_t) m * D + c);
        loc[m] = v;
        *(float4*) (pr + (size_t) m * D + c) = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + buf * ARV_NB + b) = seq;
        while (*(volatile const unsigned*) (a.own_flag + buf * ARV_NB + b) < seq) { }
        __threadfence();
    }
    __syncthreads();
    if (!a.hist) {
#pragma unroll
        for (int m = 0; m < VMT; ++m) {
            if (m >= a.M) break;
            const float4 r = __ldcv((const float4*) (orc + (size_t) m * D + c));
            *(float4*) (a.out + (size_t) m * D + c) = make_float4(loc[m].x + r.x, loc[m].y + r.y, loc[m].z + r.z, loc[m].w + r.w);
        }
        return;
    }
    float4 h0 = *(const float4*) (a.hist + c), h1 = *(const float4*) (a.hist + D + c), h2 = *(const float4*) (a.hist + 2 * D + c);
    const float4 w0 = ((const float4*) a.cw)[c], w1 = ((const float4*) a.cw)[c + 1], w2 = ((const float4*) a.cw)[c + 2], w3 = ((const float4*) a.cw)[c + 3];
    const float s5 = 0.4472135954999579f;
#pragma unroll
    for (int m = 0; m < VMT; ++m) {
        if (m >= a.M) break;
        const size_t o = (size_t) m * D + c;
        const float4 r = __ldcv((const float4*) (orc + o));
        const float4 x = make_float4(loc[m].x + r.x, loc[m].y + r.y, loc[m].z + r.z, loc[m].w + r.w);
        float4 av;
        av.x = (x.x + h0.x * w0.x + h1.x * w0.y + h2.x * w0.z + x.x * w0.w) * s5;
        av.y = (x.y + h0.y * w1.x + h1.y * w1.y + h2.y * w1.z + x.y * w1.w) * s5;
        av.z = (x.z + h0.z * w2.x + h1.z * w2.y + h2.z * w2.z + x.z * w2.w) * s5;
        av.w = (x.w + h0.w * w3.x + h1.w * w3.y + h2.w * w3.z + x.w * w3.w) * s5;
        *(float4*) (a.stage + o) = x;
        h0 = h1; h1 = h2; h2 = x;
        const float4 cu = *(const float4*) (a.cur + o);
        if (a.boundary) { *(float4*) (a.block_dst + o) = cu; *(float4*) (a.cur + o) = av; }
        else *(float4*) (a.cur + o) = make_float4(cu.x + av.x, cu.y + av.y, cu.z + av.z, cu.w + av.w);
    }
}

// ---------------------------------------------------------------- fused P2P all-reduce + depth mix of M rows
// grid (MIX_NB, M): block (b, m) sends column slice b of row m to the peer and waits for the peer's slices b of rows
// m-3..m (the short conv is causal over the rows), recomputes those rows' sums (bit-identical in every block), applies
// the conv epilogue to row m (staged history, residual / block rule, optional tap copy), then runs the depth mix of row m
// (k_mix_v), which only reads this block's columns before its barrier. ns == 0: all-reduce only.
struct ArMixVArgs { const float* local; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                    const unsigned* base; int idx;
                    const float* hist; const float* cw; float* cur; float* block_dst; int boundary; float* stage; float* tap;
                    const float* ybuf; const int* posof; const float* wts; MixVArgs m; };
__global__ void __launch_bounds__(MIX_T) k_armix_v(ArMixVArgs a) {
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1, b = blockIdx.x, m = blockIdx.y, c = 4 * (b * MIX_T + threadIdx.x);
    float* pr = a.peer_recv + (size_t) buf * VMT * D;
    const float* orc = a.own_recv + (size_t) buf * VMT * D;
    auto local_row = [&](int r) -> float4 {
        if (a.ybuf) {   // MoE output: sum_k w[r][k] * ybuf[posof[r*8+k]] in a fixed order
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < TOPK; ++k) {
                const float wk = a.wts[r * TOPK + k];
                const float4 y = *(const float4*) (a.ybuf + (size_t) a.posof[r * TOPK + k] * D + c);
                v.x += wk * y.x; v.y += wk * y.y; v.z += wk * y.z; v.w += wk * y.w;
            }
            return v;
        }
        return *(const float4*) (a.local + (size_t) r * D + c);
    };
    const float4 loc = local_row(m);
    // one 16-byte store per thread (the compiler otherwise splits this peer store into four 4-byte PCIe writes)
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(pr + (size_t) m * D + c), "f"(loc.x), "f"(loc.y), "f"(loc.z), "f"(loc.w) : "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + (buf * VMT + m) * 16 + b) = seq;
        for (int r = max(0, m - 3); r <= m; ++r)
            while (*(volatile const unsigned*) (a.own_flag + (buf * VMT + r) * 16 + b) < seq) { }
        __threadfence();
    }
    __syncthreads();
    float4 h[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int r = m - 3 + j;
        if (r < 0) h[j] = *(const float4*) (a.hist + (size_t) (3 + r) * D + c);
        else {
            const float4 lr = local_row(r), rr = __ldcv((const float4*) (orc + (size_t) r * D + c));
            h[j] = make_float4(lr.x + rr.x, lr.y + rr.y, lr.z + rr.z, lr.w + rr.w);
        }
    }
    const size_t o = (size_t) m * D + c;
    const float4 r = __ldcv((const float4*) (orc + o));
    const float4 x = make_float4(loc.x + r.x, loc.y + r.y, loc.z + r.z, loc.w + r.w);
    const float4 w0 = ((const float4*) a.cw)[c], w1 = ((const float4*) a.cw)[c + 1], w2 = ((const float4*) a.cw)[c + 2], w3 = ((const float4*) a.cw)[c + 3];
    const float s5 = 0.4472135954999579f;
    float4 t;
    t.x = x.x + h[0].x * w0.x + h[1].x * w0.y + h[2].x * w0.z + x.x * w0.w;
    t.y = x.y + h[0].y * w1.x + h[1].y * w1.y + h[2].y * w1.z + x.y * w1.w;
    t.z = x.z + h[0].z * w2.x + h[1].z * w2.y + h[2].z * w2.z + x.z * w2.w;
    t.w = x.w + h[0].w * w3.x + h[1].w * w3.y + h[2].w * w3.z + x.w * w3.w;
    *(float4*) (a.stage + o) = x;
    const float4 cu = *(const float4*) (a.cur + o);
    float4 nc;
    if (a.boundary) {
        *(float4*) (a.block_dst + o) = cu;
        nc = make_float4(__fmul_rn(t.x, s5), __fmul_rn(t.y, s5), __fmul_rn(t.z, s5), __fmul_rn(t.w, s5));
    } else nc = make_float4(__fmaf_rn(t.x, s5, cu.x), __fmaf_rn(t.y, s5, cu.y), __fmaf_rn(t.z, s5, cu.z), __fmaf_rn(t.w, s5, cu.w));
    *(float4*) (a.cur + o) = nc;
    if (a.tap) *(float4*) (a.tap + o) = nc;
    if (a.m.ns) mix_v_dev(a.m, m);
}

// conv histories <- last 3 of (history, first n staged rows), for every visit and the 4 kinds. grid (n_visits, 4)
struct CommitArgs { float* hist[4]; const float* stage[4]; int C[4]; const int* n; };
__global__ void k_commit_hist(CommitArgs a) {
    const int v = blockIdx.x, kind = blockIdx.y, C = a.C[kind], n = *a.n;
    float* hist = a.hist[kind] + (size_t) v * 3 * C;
    const float* raw = a.stage[kind] + (size_t) v * VMT * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float h[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) { const int r = n - 3 + j; h[j] = r >= 0 ? raw[(size_t) r * C + c] : hist[(size_t) (3 + r) * C + c]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) hist[(size_t) j * C + c] = h[j];
    }
}

// ---------------------------------------------------------------- experts for a few tokens
// Tokens are grouped by expert (k_moe_group with bm = VMT: tiles = the distinct experts, then -1). Each expert's weights
// are decoded once per token group and applied to all of its tokens.
struct ExpMArgs {
    const uint8_t* base; size_t stride; int fmt; const float2* outer;
    const int* cnt; const int* off; const int* list; const int* tiles; int ntiles;
    const float* x;      // [M][D]
    float* act;          // [M*8][576] in grouped order
    float* ybuf;         // [M*8][D]
    float situ_beta, situ_lb;
    int skip1;           // k_exp_gu_m: leave the single-token tiles (to k_exp_gu_m1)
};
// Experts for a few tokens. Grids (row blocks, distinct experts): every weight word is decoded once (shared-memory
// byte tables) and applied to all of the expert's tokens, whose activations are read through L1 (the block's warps
// share them). One kernel per codec (FMT 0 SF4, 1 MX8) keeps register pressure low.
// gate/up: warp = PW interleaved row pairs, tokens in groups of TG (2, or 4 from 7 tokens); grid (576 / (8 * GU_PW), tiles)
constexpr int GU_PW = 2, GU_TG = 2, DN_RB = 32;
template <int FMT, int TG = GU_TG, int PW = GU_PW>
__global__ void __launch_bounds__(256) k_exp_gu_m(ExpMArgs a) {
    constexpr int NW = FMT == 0 ? 9 : 18;           // words per lane per row (SF4: 288 words of 8, MX8: 576 words of 4)
    __shared__ ExpLuts L;
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    exp_luts_init(L);
    __syncthreads();
    const int e = tile & 255, n = a.cnt[e], o = a.off[e];
    if (a.skip1 && n == 1) return;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, p0 = (blockIdx.x * 8 + w) * PW;
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const float og = FMT == 0 ? a.outer[e].x : 1.f;
    constexpr size_t ROWB = FMT == 0 ? 1152 : 2304, SCB = FMT == 0 ? 144 : 72;
    const uint8_t* S0 = E + 1152 * ROWB;
    for (int j0 = 0; j0 < n; j0 += TG) {
        const int nt = min(TG, n - j0);
        const float4* xr[TG];
#pragma unroll
        for (int jj = 0; jj < TG; ++jj) xr[jj] = (const float4*) (a.x + (size_t) a.list[o + j0 + min(jj, nt - 1)] * D);
        float g[PW][TG], u[PW][TG];
#pragma unroll
        for (int q = 0; q < PW; ++q)
#pragma unroll
            for (int jj = 0; jj < TG; ++jj) g[q][jj] = u[q][jj] = 0.f;
#pragma unroll 3
        for (int it = 0; it < NW; ++it) {
            const int wd = it * 32 + l;
            float4 xa[TG], xb[TG];
#pragma unroll
            for (int jj = 0; jj < TG; ++jj) {
                if (FMT == 0) { xa[jj] = __ldg(xr[jj] + 2 * wd); xb[jj] = __ldg(xr[jj] + 2 * wd + 1); }
                else xa[jj] = __ldg(xr[jj] + wd);
            }
#pragma unroll
            for (int q = 0; q < PW; ++q) {
                const int p = p0 + q;
                const uint32_t G = __ldg((const uint32_t*) (E + (size_t) (2 * p) * ROWB) + wd);
                const uint32_t U = __ldg((const uint32_t*) (E + (size_t) (2 * p + 1) * ROWB) + wd);
                const uint8_t* gs = S0 + (size_t) (2 * p) * SCB;
                if (FMT == 0) {
                    const float sg = L.e4m3[__ldg(gs + (wd >> 1))], su = L.e4m3[__ldg(gs + SCB + (wd >> 1))];
                    const float2 g0 = L.e2m1[G & 0xffu], g1 = L.e2m1[(G >> 8) & 0xffu], g2 = L.e2m1[(G >> 16) & 0xffu], g3 = L.e2m1[G >> 24];
                    const float2 u0 = L.e2m1[U & 0xffu], u1 = L.e2m1[(U >> 8) & 0xffu], u2 = L.e2m1[(U >> 16) & 0xffu], u3 = L.e2m1[U >> 24];
#pragma unroll
                    for (int jj = 0; jj < TG; ++jj) {
                        if (jj >= nt) break;
                        const float4 x0 = xa[jj], x1 = xb[jj];
                        g[q][jj] += sg * (g0.x * x0.x + g0.y * x0.y + g1.x * x0.z + g1.y * x0.w + g2.x * x1.x + g2.y * x1.y + g3.x * x1.z + g3.y * x1.w);
                        u[q][jj] += su * (u0.x * x0.x + u0.y * x0.y + u1.x * x0.z + u1.y * x0.w + u2.x * x1.x + u2.y * x1.y + u3.x * x1.z + u3.y * x1.w);
                    }
                } else {
                    const float sg = ue8m0f(__ldg(gs + (wd >> 3))), su = ue8m0f(__ldg(gs + SCB + (wd >> 3)));
                    const float ga = L.e4m3[G & 0xffu], gb = L.e4m3[(G >> 8) & 0xffu], gc = L.e4m3[(G >> 16) & 0xffu], gd = L.e4m3[G >> 24];
                    const float ua = L.e4m3[U & 0xffu], ub = L.e4m3[(U >> 8) & 0xffu], uc = L.e4m3[(U >> 16) & 0xffu], ud = L.e4m3[U >> 24];
#pragma unroll
                    for (int jj = 0; jj < TG; ++jj) {
                        if (jj >= nt) break;
                        const float4 x = xa[jj];
                        g[q][jj] += sg * (ga * x.x + gb * x.y + gc * x.z + gd * x.w);
                        u[q][jj] += su * (ua * x.x + ub * x.y + uc * x.z + ud * x.w);
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < PW; ++q)
#pragma unroll
            for (int jj = 0; jj < TG; ++jj) {
                if (jj >= nt) break;
                const float gg = warp_sum(g[q][jj]) * og, uu = warp_sum(u[q][jj]) * og;
                if (l == 0) a.act[(size_t) (o + j0 + jj) * LINTER + p0 + q] = situ(gg, uu, a.situ_beta, a.situ_lb);
            }
    }
}
// Routing of M <= 16 tokens in one kernel: router logits (warp per expert row, the weights loaded once, each token's dot
// in k_router3's order, so verification routes exactly like decode), then in the last block: rank-based top-8 per token
// and the expert grouping of k_moe_group (tiles of up to 16 rows; deterministic list order). grid 32, 128 threads.
struct RouteVArgs { const float* W; const float* x; float* logits; const float* bias; int* ids; float* wts; unsigned* ctr;
                    float route_scale; int M; int* cnt; int* off; int* list; int* posof; int* tiles; };
__global__ void __launch_bounds__(128) k_route_v(RouteVArgs a) {
    __shared__ bool last;
    __shared__ int sid[VMT * TOPK], h[128], o[128];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, row = blockIdx.x * 4 + w, M = a.M;
    {
        const float4* wr = (const float4*) (a.W + (size_t) row * D);
        float4 u[18];
#pragma unroll
        for (int k = 0; k < 18; ++k) u[k] = __ldg(wr + l + 32 * k);
        for (int m = 0; m < M; ++m) {
            const float4* x4 = (const float4*) (a.x + (size_t) m * D);
            float4 xv[18];
#pragma unroll
            for (int k = 0; k < 18; ++k) xv[k] = x4[l + 32 * k];
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 18; ++k) acc += u[k].x * xv[k].x + u[k].y * xv[k].y + u[k].z * xv[k].z + u[k].w * xv[k].w;
            acc = warp_sum(acc);
            if (l == 0) a.logits[m * 128 + row] = acc;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); last = (atomicAdd(a.ctr, 1u) % 32u) == 31u; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int m = 0; m < M; ++m) {
        topk_block128(a.logits + m * 128, a.bias, a.ids + m * TOPK, a.wts + m * TOPK, a.route_scale);
        __syncthreads();
    }
    const int t = threadIdx.x, n = M * TOPK;
    h[t] = 0;
    __syncthreads();
    if (t < n) { sid[t] = __ldcg(a.ids + t); atomicAdd(&h[sid[t]], 1); }
    __syncthreads();
    if (t == 0) { int s2 = 0; for (int e = 0; e < 128; ++e) { o[e] = s2; s2 += h[e]; } }
    __syncthreads();
    a.cnt[t] = h[t]; a.off[t] = o[t];
    // tiles: one per expert present (<= 16 tokens each), in expert order; the rest -1
    {
        int ti = 0;
        for (int e = 0; e < t; ++e) ti += h[e] > 0;
        if (h[t] > 0) a.tiles[ti] = t;
        int nt = 0;
        for (int e = 0; e < 128; ++e) nt += h[e] > 0;
        if (t >= nt && t < n) a.tiles[t] = -1;
    }
    if (t < n) {
        const int e = sid[t];
        int r = o[e];
        for (int j = 0; j < t; ++j) r += sid[j] == e;
        a.list[r] = t / TOPK;
        a.posof[t] = r;
    }
}
// k_route_v for M <= 16 with 512-thread blocks: logits (warp per expert row, 8 blocks), then the last block runs the
// rank top-8 of all tokens in parallel (thread = (token, expert); same selection and weights as topk_block128) and the
// grouping with warp scans (same cnt / off / list / posof / tiles as k_route_v).
__global__ void __launch_bounds__(512) k_route_v4(RouteVArgs a) {
    __shared__ bool last;
    __shared__ float ssel[VMT][128], sp[VMT][TOPK];
    __shared__ int sid[VMT * TOPK], h[128], o[128], pres[128], wtot[2][4];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, row = blockIdx.x * 16 + w, M = a.M;
    {
        const float4* wr = (const float4*) (a.W + (size_t) row * D);
        float4 u[18];
#pragma unroll
        for (int k = 0; k < 18; ++k) u[k] = __ldg(wr + l + 32 * k);
        for (int m = 0; m < M; ++m) {
            const float4* x4 = (const float4*) (a.x + (size_t) m * D);
            float4 xv[18];
#pragma unroll
            for (int k = 0; k < 18; ++k) xv[k] = __ldg(x4 + l + 32 * k);
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 18; ++k) acc += u[k].x * xv[k].x + u[k].y * xv[k].y + u[k].z * xv[k].z + u[k].w * xv[k].w;
            acc = warp_sum(acc);
            if (l == 0) a.logits[m * 128 + row] = acc;
        }
    }
    __syncthreads();
    if (t == 0) { __threadfence(); last = (atomicAdd(a.ctr, 1u) % 8u) == 7u; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int i = t & 127;
    if (t < 128) h[t] = 0;
    for (int m0 = 0; m0 < M; m0 += 4) {   // top-8 of 4 tokens per round (thread = (token, expert))
        const int m = m0 + (t >> 7);
        float p = 0.f, sel = 0.f;
        if (m < M) {
            p = 1.f / (1.f + __expf(-__ldcg(a.logits + m * 128 + i)));
            sel = p + a.bias[i];
            ssel[m][i] = sel;
        }
        __syncthreads();
        if (m < M) {
            int rank = 0;
#pragma unroll 16
            for (int j = 0; j < 128; ++j) { const float q = ssel[m][j]; rank += (q > sel) | ((q == sel) & (j < i)); }
            if (rank < TOPK) { sid[m * TOPK + rank] = i; sp[m][rank] = p; atomicAdd(&h[i], 1); }
        }
    }
    __syncthreads();
    const int n = M * TOPK;
    if (t < n) {
        const int mm = t / TOPK, k = t % TOPK;
        float wsum = 0.f;
#pragma unroll
        for (int q = 0; q < TOPK; ++q) wsum += sp[mm][q];
        a.ids[t] = sid[t]; a.wts[t] = sp[mm][k] * a.route_scale / (wsum + 1e-20f);
    }
    // exclusive scans of h (offsets) and of presence (tile index) over 128 experts: 4 warps
    if (t < 128) {
        int c = h[t], pr = c > 0, ic = c, ip = pr;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int c2 = __shfl_up_sync(0xffffffffu, ic, d), p2 = __shfl_up_sync(0xffffffffu, ip, d);
            if (l >= d) { ic += c2; ip += p2; }
        }
        if (l == 31) { wtot[0][w] = ic; wtot[1][w] = ip; }
        o[t] = ic - c; pres[t] = ip - pr;
    }
    __syncthreads();
    if (t < 128) {
        int bc = 0, bp = 0;
        for (int q = 0; q < w; ++q) { bc += wtot[0][q]; bp += wtot[1][q]; }
        o[t] += bc; pres[t] += bp;
        a.cnt[t] = h[t]; a.off[t] = o[t];
        if (h[t] > 0) a.tiles[pres[t]] = t;
    }
    __syncthreads();
    const int nt = wtot[1][0] + wtot[1][1] + wtot[1][2] + wtot[1][3];
    if (t >= nt && t < n) a.tiles[t] = -1;
    for (int t2 = t + 512; t2 < n; t2 += 512) if (t2 >= nt) a.tiles[t2] = -1;
    if (t < n) {
        const int e = sid[t];
        int r = o[e];
        for (int j = 0; j < t; ++j) r += sid[j] == e;
        a.list[r] = t / TOPK;
        a.posof[t] = r;
    }
}
// gate/up for the tiles with a single token: k_exp_gu2's body verbatim (bit-identical to decode). grid (576 / 16, tiles)
__global__ void __launch_bounds__(256) k_exp_gu_m1(ExpMArgs a) {
    __shared__ Sf4Lut L;
    __shared__ __align__(16) float xs[D + D / 8];
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    const int e = tile & 255;
    if (a.cnt[e] != 1) return;
    const int o = a.off[e];
    sf4_lut_init(L);
    const float* xr = a.x + (size_t) a.list[o] * D;
    for (int i = threadIdx.x; i < D / 4; i += 256) *(float4*) (xs + xpad(4 * i)) = ((const float4*) xr)[i];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int p0 = blockIdx.x * 16 + 2 * w;
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* wp = (const uint4*) (E + (size_t) (2 * p0) * 1152);
    const uint16_t* sp = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p0) * 144);
    uint4 u[9]; uint32_t sc[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, rho = q / 72, c = q - rho * 72;
        u[j] = __ldg(wp + q);
        sc[j] = __ldg(sp + rho * 72 + c);
    }
    __syncthreads();
    const float lv = e2m1_val((uint32_t) l & 15u);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, rho = q / 72, c = q - rho * 72;
        const float v = sf4_chunk(L, lv, u[j], xs + 36 * c, sc[j]);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += rho == r ? v : 0.f;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (l < 2) {
        const float og = a.outer[e].x;
        a.act[(size_t) o * LINTER + p0 + l] = situ(acc[2 * l] * og, acc[2 * l + 1] * og, a.situ_beta, a.situ_lb);
    }
}
// down: grid (D/32, tiles); 8 lanes per output row, warp = 4 rows; tokens in groups of 8
template <int FMT>
__global__ void __launch_bounds__(256) k_exp_dn_m(ExpMArgs a) {
    constexpr int NW = FMT == 0 ? 9 : 18;
    __shared__ ExpLuts L;
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    exp_luts_init(L);
    __syncthreads();
    const int e = tile & 255, n = a.cnt[e], o = a.off[e];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, j = l & 7;
    const int r = blockIdx.x * DN_RB + w * 4 + (l >> 3);
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const float od = FMT == 0 ? a.outer[e].y : 1.f;
    const uint8_t* DB = FMT == 0 ? E + 1152 * 1152 + 1152 * 144 : E + 1152 * 2304 + 1152 * 72;
    const uint32_t* dp = (const uint32_t*) (DB + (size_t) r * (FMT == 0 ? 288 : 576));
    const uint8_t* ds = FMT == 0 ? DB + 2304 * 288 + (size_t) r * 36 : DB + 2304 * 576 + (size_t) r * 18;
    uint32_t Wd[NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) Wd[i] = __ldg(dp + j + 8 * i);
    for (int j0 = 0; j0 < n; j0 += 8) {
        const int nt = min(8, n - j0);
        const float4* act = (const float4*) (a.act + (size_t) (o + j0) * LINTER);
        float acc[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) acc[jj] = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int wd = j + 8 * i;
            const uint32_t W = Wd[i];
            if (FMT == 0) {
                const float sc = L.e4m3[__ldg(ds + (wd >> 1))];
                const float2 w0 = L.e2m1[W & 0xffu], w1 = L.e2m1[(W >> 8) & 0xffu], w2 = L.e2m1[(W >> 16) & 0xffu], w3 = L.e2m1[W >> 24];
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    if (jj >= nt) break;
                    const float4 x0 = __ldg(act + jj * (LINTER / 4) + 2 * wd), x1 = __ldg(act + jj * (LINTER / 4) + 2 * wd + 1);
                    acc[jj] += sc * (w0.x * x0.x + w0.y * x0.y + w1.x * x0.z + w1.y * x0.w + w2.x * x1.x + w2.y * x1.y + w3.x * x1.z + w3.y * x1.w);
                }
            } else {
                const float sc = ue8m0f(__ldg(ds + (wd >> 3)));
                const float wa = L.e4m3[W & 0xffu], wb = L.e4m3[(W >> 8) & 0xffu], wc = L.e4m3[(W >> 16) & 0xffu], wdd = L.e4m3[W >> 24];
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    if (jj >= nt) break;
                    const float4 x = __ldg(act + jj * (LINTER / 4) + wd);
                    acc[jj] += sc * (wa * x.x + wb * x.y + wc * x.z + wdd * x.w);
                }
            }
        }
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            if (jj >= nt) break;
            float v = acc[jj];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (j == 0) a.ybuf[(size_t) (o + j0 + jj) * D + r] = v * od;
        }
    }
}

// SF4 down projection for a few tokens (v2): grid (D / 256, tiles); one lane per output row (18 16-byte chunks of its
// 288-byte row, two batches of 9), shuffle decode, each decoded chunk applied to up to EM_DTG of the expert's tokens,
// whose activations are shared-memory broadcasts; no cross-lane reduction.
constexpr int EM_DTG = 4;
__global__ void __launch_bounds__(256) k_exp_dn_m2(ExpMArgs a) {
    __shared__ Sf4Lut L;
    __shared__ __align__(16) float sa[EM_DTG][LINTER];
    const int tile = a.tiles[blockIdx.y];
    if (tile < 0) return;
    const int e = tile & 255, n = a.cnt[e], o = a.off[e];
    const int l = threadIdx.x & 31, r = blockIdx.x * 256 + threadIdx.x;
    const uint8_t* DB = a.base + (size_t) e * a.stride + 1152 * 1152 + 1152 * 144;
    const uint4* wp = (const uint4*) (DB + (size_t) r * 288);
    const uint32_t* sp = (const uint32_t*) (DB + 2304 * 288 + (size_t) r * 36);
    sf4_lut_init(L);
    const float lv = e2m1_val((uint32_t) l & 15u), od = a.outer[e].y;
    for (int j0 = 0; j0 < n; j0 += EM_DTG) {
        const int nt = min(EM_DTG, n - j0);
        __syncthreads();
        for (int i = threadIdx.x; i < EM_DTG * (LINTER / 4); i += 256) {
            const int t = i / (LINTER / 4), c4 = i - t * (LINTER / 4);
            ((float4*) sa[t])[c4] = t < nt ? ((const float4*) (a.act + (size_t) (o + j0 + t) * LINTER))[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncthreads();
        float acc[EM_DTG];
#pragma unroll
        for (int t = 0; t < EM_DTG; ++t) acc[t] = 0.f;
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            uint4 u[9]; uint32_t sc[5];
#pragma unroll
            for (int j = 0; j < 9; ++j) u[j] = __ldg(wp + 9 * hb + j);
#pragma unroll
            for (int j = 0; j < 5; ++j) sc[j] = __ldg(sp + (9 * hb) / 2 + j);   // scale bytes of chunks 9hb..9hb+8
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                const int c = 9 * hb + j, sb = 2 * c - 4 * ((9 * hb) / 2);          // byte offset in sc[]
                const uint32_t s2 = (sc[sb >> 2] >> (8 * (sb & 3))) & 0xffffu;
                const uint32_t ww[4] = {u[j].x, u[j].y, u[j].z, u[j].w};
                float wv[32];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int b = 0; b < 8; ++b) wv[8 * i + b] = __shfl_sync(0xffffffffu, lv, (int) (ww[i] >> (4 * b)));
                const float s0 = L.e4m3[s2 & 0xffu], s1 = L.e4m3[s2 >> 8];
#pragma unroll
                for (int t = 0; t < EM_DTG; ++t) {
                    if (t >= nt) break;
                    const float* x = sa[t] + 32 * c;
                    float h[2];
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        float z = 0.f;
#pragma unroll
                        for (int i4 = 0; i4 < 4; ++i4) {
                            const float4 xv = *(const float4*) (x + 16 * g + 4 * i4);
                            z += wv[16 * g + 4 * i4] * xv.x + wv[16 * g + 4 * i4 + 1] * xv.y + wv[16 * g + 4 * i4 + 2] * xv.z + wv[16 * g + 4 * i4 + 3] * xv.w;
                        }
                        h[g] = z;
                    }
                    acc[t] += h[0] * s0 + h[1] * s1;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < EM_DTG; ++t) {
            if (t >= nt) break;
            a.ybuf[(size_t) (o + j0 + t) * D + r] = acc[t] * od;
        }
    }
}

// ---------------------------------------------------------------- per-row argmax over local logits: grid M, 1024 thr
__global__ void k_argmax_m(const float* __restrict__ x, int ld, int n, int offset, float* __restrict__ best_v, int* __restrict__ best_i) {
    __shared__ float sv[32]; __shared__ int si[32];
    const float* row = x + (size_t) blockIdx.x * ld;
    float bv = -1e30f; int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (row[i] > bv) { bv = row[i]; bi = i; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i) if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        best_v[blockIdx.x] = bv; best_i[blockIdx.x] = bi + offset;
    }
}

// ================================================================ DSpark drafter
constexpr int DS_H = 24, DS_KV = 8, DS_Q = DS_H * HD, DS_KVD = DS_KV * HD, DS_INTER = 9216, DS_B = 8, DS_RANK = 256;
constexpr int DS_JOINT = 2 * DS_RANK + 2 * D;   // rnn_proj input [state | mw1[prev] | h_s | context]

// fused target taps -> per-layer context inputs: out[j][m] = rmsnorm(sum_i softmax(fw[j])_i tap_i[m]) * nw[j]
// grid (M, 4), 256 threads. taps rows are ld D.
struct DsFuseArgs { const float* tap[4]; const float* fw; const float* nw[4]; float* out[4]; int out_ld[4]; float eps; };
__global__ void k_ds_fuse(DsFuseArgs a) {
    __shared__ float red[32];
    const int m = blockIdx.x, j = blockIdx.y;
    float wts[4], mx = -1e30f, sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) mx = fmaxf(mx, a.fw[j * 4 + i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) { wts[i] = expf(a.fw[j * 4 + i] - mx); sum += wts[i]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) wts[i] /= sum;
    float v[D / 256], ss = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < D / 256; ++k2) {
        const int d = threadIdx.x + k2 * 256;
        float x = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) x += wts[i] * a.tap[i][(size_t) m * D + d];
        v[k2] = x; ss += x * x;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + a.eps);
#pragma unroll
    for (int k2 = 0; k2 < D / 256; ++k2) {
        const int d = threadIdx.x + k2 * 256;
        a.out[j][(size_t) m * a.out_ld[j] + d] = v[k2] * inv * a.nw[j][d];
    }
}

// per-head rmsnorm (+ rope on the 2 halves) of q and k, fp16 store of k and v into the drafter cache.
// grid (M, nq + 2*DS_KV), 128 threads. Head h < nq: q head (in place, scaled by 1/sqrt(128)); then k heads (norm +
// rope -> cache), then v heads (-> cache). pos(m) = *ppos + pos_add + m.
struct DsPrepArgs {
    float* buf; int ld; int q_off; int k_off; int v_off; int nq;
    const float* qn; const float* kn;
    __half* kc; __half* vc; int ring;
    const int* ppos; int pos_add; float theta, eps;
};
__global__ void k_ds_prep(DsPrepArgs a) {
    __shared__ float red[32];
    __shared__ float x[HD];
    const int m = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int pos = (a.ppos ? *a.ppos : 0) + a.pos_add + m;
    float* row = a.buf + (size_t) m * a.ld;
    const size_t slot = (size_t) (pos % a.ring) * DS_KVD;
    if (h >= a.nq + DS_KV) {   // v head
        const int vh = h - a.nq - DS_KV;
        a.vc[slot + vh * HD + t] = __float2half(row[a.v_off + vh * HD + t]);
        return;
    }
    const bool isq = h < a.nq;
    float* src = row + (isq ? a.q_off + h * HD : a.k_off + (h - a.nq) * HD);
    const float v = src[t];
    const float ss = block_sum(v * v, red);
    x[t] = v * rsqrtf(ss / HD + a.eps) * (isq ? a.qn[t] : a.kn[t]);
    __syncthreads();
    const int jj = t & 63;
    const float freq = 1.0f / powf(a.theta, (float) (2 * jj) / (float) HD);
    const float ang = (float) pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float lo = x[jj], hi = x[jj + 64];
    const float y = t < 64 ? lo * cs - hi * sn : lo * sn + hi * cs;
    if (isq) src[t] = y * 0.08838834764831845f;
    else a.kc[slot + (h - a.nq) * HD + t] = __float2half(y);
}

// block init: cur[0] = rmsnorm(embed[anchor]) * w, cur[1..7] = mask_embed. grid 8, 256 threads
__global__ void k_ds_init(const uint16_t* __restrict__ emb, const int* __restrict__ anchor, const float* __restrict__ w,
                          const float* __restrict__ mask, float* __restrict__ cur, float eps) {
    __shared__ float red[32];
    float* o = cur + (size_t) blockIdx.x * D;
    if (blockIdx.x > 0) { for (int d = threadIdx.x; d < D; d += 256) o[d] = mask[d]; return; }
    const uint16_t* row = emb + (size_t) (*anchor) * D;
    float x[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { x[i] = bf16f(row[threadIdx.x + i * 256]); ss += x[i] * x[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) o[threadIdx.x + i * 256] = x[i] * inv * w[threadIdx.x + i * 256];
}
// act[m][i] = silu(gu[m][i]) * gu[m][DS_INTER + i]
__global__ void k_ds_swiglu(const float* __restrict__ gu, float* __restrict__ act, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * DS_INTER) return;
    const int m = i / DS_INTER, c = i - m * DS_INTER;
    const float g = gu[(size_t) m * 2 * DS_INTER + c], u = gu[(size_t) m * 2 * DS_INTER + DS_INTER + c];
    act[i] = g / (1.f + expf(-g)) * u;
}
// xf[s][D..2D) = frnn[*frow] for s < 8
__global__ void k_ds_ctx_bcast(const float* __restrict__ frnn, const int* __restrict__ frow, float* __restrict__ xf) {
    const float* src = frnn + (size_t) (*frow) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xf[(size_t) blockIdx.x * 2 * D + D + d] = src[d];
}

// ---- top-K candidates per draft slot (screen logits of the local vocabulary half)
// stage 1: grid (ceil(n/2048), 7 slots), 256 threads: warp top-8 of 256 values, then block top-8 of the 64 winners
constexpr int TK_S1 = 8, TK_KC = 32, TK_CH = 2048;
__device__ __forceinline__ void warp_top(float (&v)[8], int (&id)[8], float* ov, int* oi, int k) {
    const int l = threadIdx.x & 31;
    for (int r = 0; r < k; ++r) {
        float bv = v[0]; int bj = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (v[j] > bv) { bv = v[j]; bj = j; }
        int bi = id[bj], bl = l;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ovv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oii = __shfl_xor_sync(0xffffffffu, bi, o), oll = __shfl_xor_sync(0xffffffffu, bl, o);
            if (ovv > bv || (ovv == bv && oii < bi)) { bv = ovv; bi = oii; bl = oll; }
        }
        if (l == bl) {
#pragma unroll
            for (int j = 0; j < 8; ++j) if (id[j] == bi) v[j] = -3e38f;
        }
        if (l == 0) { ov[r] = bv; oi[r] = bi; }
    }
}
__global__ void __launch_bounds__(256) k_topk_s1(const float* __restrict__ logits, int ld, int n, float* __restrict__ cv, int* __restrict__ ci) {
    __shared__ float sv[64]; __shared__ int si[64];
    const int s = blockIdx.y + 1, ch = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* row = logits + (size_t) s * ld;
    float v[8]; int id[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { const int i = ch * TK_CH + w * 256 + l + 32 * j; id[j] = i; v[j] = i < n ? row[i] : -3e38f; }
    warp_top(v, id, sv + w * 8, si + w * 8, 8);
    __syncthreads();
    if (w == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = j < 2 ? sv[l + 32 * j] : -3e38f; id[j] = j < 2 ? si[l + 32 * j] : 0x7fffffff; }
        __shared__ float ov[TK_S1]; __shared__ int oi[TK_S1];
        warp_top(v, id, ov, oi, TK_S1);
        __syncwarp();
        if (l < TK_S1) { const size_t o = ((size_t) s * gridDim.x + ch) * TK_S1 + l; cv[o] = ov[l]; ci[o] = oi[l]; }
    }
}
__device__ __forceinline__ void bitonic_desc(float* v, int* id, int n) {   // n = blockDim.x (power of two)
    const int t = threadIdx.x;
    for (int k2 = 2; k2 <= n; k2 <<= 1)
        for (int j = k2 >> 1; j > 0; j >>= 1) {
            __syncthreads();
            const int p = t ^ j;
            if (p > t) {
                const bool desc = (t & k2) == 0;
                const float a = v[t], b = v[p];
                const int ia = id[t], ib = id[p];
                const bool a_first = a > b || (a == b && ia < ib);
                if (desc != a_first) { v[t] = b; v[p] = a; id[t] = ib; id[p] = ia; }
            }
        }
    __syncthreads();
}
// stage 2: grid 7, 512 threads: merge the chunk winners (<= 512) -> top TK_KC global ids (local id + offset)
__global__ void __launch_bounds__(512) k_topk_s2(const float* __restrict__ cv, const int* __restrict__ ci, int nchunk, int offset,
                                                 int* __restrict__ cand) {
    __shared__ float v[512]; __shared__ int id[512];
    const int s = blockIdx.x + 1, n = nchunk * TK_S1;
    const int i = threadIdx.x;
    v[i] = i < n ? cv[(size_t) s * n + i] : -3e38f;
    id[i] = i < n ? ci[(size_t) s * n + i] : 0x7fffffff;
    bitonic_desc(v, id, 512);
    if (i < TK_KC) cand[s * TK_KC + i] = id[i] + offset;
}

// ---- the 7-step recurrent Markov head (persistent kernel, grid barriers; the per-step winner is exchanged with the peer)
constexpr int MK_NB = 24;
struct MarkovArgs {
    const float* pf;          // [8][768] rnn_proj . [h_s, ctx]
    const float* pb;          // [768] rnn_proj bias
    const uint16_t* wr;       // rnn_proj [768][DS_JOINT] bf16 (columns 0..511 used here)
    const uint16_t* mw1;      // [Vpad][256] bf16
    const uint16_t* who; const float* bho;   // [D][256] bf16, [D]
    const float* xf;          // [8][2D] (h_s in columns 0..D)
    const int* cand;          // [8][TK_KC] global ids
    const uint16_t* unemb; int voff;          // local unembedding rows [VLOC][D]
    float* proj; float* comb; float* cs; int* prev; unsigned* ctr; unsigned* done;
    const int* anchor; int* vtok; int nsteps;
    float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag; const unsigned* base;
};
__global__ void __launch_bounds__(256) k_markov(MarkovArgs a) {
    __shared__ float state[DS_RANK], lat[DS_RANK], mrow[DS_RANK];
    __shared__ __align__(16) float pj[3 * DS_RANK];
    __shared__ bool last;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, b = blockIdx.x;
    state[t] = 0.f;
    if (b == 0 && t == 0) *a.prev = *a.anchor, a.vtok[0] = *a.anchor;
    grid_barrier(a.ctr, MK_NB);
    for (int s = 1; s <= a.nsteps; ++s) {
        const int prev = __ldcg(a.prev);
        mrow[t] = bf16f(a.mw1[(size_t) prev * DS_RANK + t]);
        __syncthreads();
        // A: proj rows [32b, 32b+32): warp w -> rows 4w..4w+3
        for (int rr = 0; rr < 4; ++rr) {
            const int row = b * 32 + w * 4 + rr;
            const uint16_t* wrow = a.wr + (size_t) row * DS_JOINT;
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int c = l + 32 * i;
                acc += bf16f(wrow[c]) * (c < DS_RANK ? state[c] : mrow[c - DS_RANK]);
            }
            acc = warp_sum(acc);
            if (l == 0) a.proj[row] = acc + a.pf[(size_t) s * 3 * DS_RANK + row] + a.pb[row];
        }
        grid_barrier(a.ctr, MK_NB);
        // B: every block: GRU state update + latent; then corr rows [96b, 96b+96)
        for (int i = t; i < 3 * DS_RANK; i += 256) pj[i] = __ldcg(a.proj + i);
        __syncthreads();
        {
            const float g = 1.f / (1.f + expf(-pj[t])), cnd = tanhf(pj[DS_RANK + t]);
            state[t] = cnd + g * (state[t] - cnd);
            lat[t] = tanhf(pj[2 * DS_RANK + t]);
        }
        __syncthreads();
        for (int rr = 0; rr < 12; ++rr) {
            const int d = b * 96 + w * 12 + rr;
            const uint4 u = *(const uint4*) (a.who + (size_t) d * DS_RANK + 8 * l);
            const float* lt = lat + 8 * l;
            float acc = bf16f(u.x & 0xffffu) * lt[0] + bf16f(u.x >> 16) * lt[1] + bf16f(u.y & 0xffffu) * lt[2] + bf16f(u.y >> 16) * lt[3]
                      + bf16f(u.z & 0xffffu) * lt[4] + bf16f(u.z >> 16) * lt[5] + bf16f(u.w & 0xffffu) * lt[6] + bf16f(u.w >> 16) * lt[7];
            acc = warp_sum(acc);
            if (l == 0) a.comb[d] = a.xf[(size_t) s * 2 * D + d] + acc + a.bho[d];
        }
        grid_barrier(a.ctr, MK_NB);
        // C: candidate scores (warp per candidate, blocks 0..3), the last of them picks the local best + exchanges
        if (b < TK_KC / 8) {
            const int k = b * 8 + w;
            const int id = a.cand[s * TK_KC + k];
            const uint4* ur = (const uint4*) (a.unemb + (size_t) (id - a.voff) * D);
            float acc = 0.f;
            for (int i = l; i < D / 8; i += 32) {
                const uint4 u = __ldg(ur + i);
                const float4 c0 = __ldcg((const float4*) (a.comb + 8 * i)), c1 = __ldcg((const float4*) (a.comb + 8 * i + 4));
                acc += bf16f(u.x & 0xffffu) * c0.x + bf16f(u.x >> 16) * c0.y + bf16f(u.y & 0xffffu) * c0.z + bf16f(u.y >> 16) * c0.w
                     + bf16f(u.z & 0xffffu) * c1.x + bf16f(u.z >> 16) * c1.y + bf16f(u.w & 0xffffu) * c1.z + bf16f(u.w >> 16) * c1.w;
            }
            acc = warp_sum(acc);
            if (l == 0) a.cs[k] = acc;
            __threadfence();
            __syncthreads();
            if (t == 0) last = (atomicAdd(a.done, 1u) % (TK_KC / 8)) == (TK_KC / 8) - 1;
            __syncthreads();
            if (last && w == 0) {
                __threadfence();
                float bv = __ldcg(a.cs + l);
                int bi = a.cand[s * TK_KC + l];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (l == 0) {
                    const unsigned seq = (*a.base) * 8u + (unsigned) s;
                    a.peer_recv[2 * s] = bv; a.peer_recv[2 * s + 1] = __int_as_float(bi);
                    __threadfence_system();
                    *(volatile unsigned*) a.peer_flag = seq;
                    while (*(volatile const unsigned*) a.own_flag < seq) { }
                    __threadfence();
                    const float pv = *(volatile const float*) (a.own_recv + 2 * s);
                    const int pi = __float_as_int(*(volatile const float*) (a.own_recv + 2 * s + 1));
                    if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
                    *a.prev = bi;
                    a.vtok[s] = bi;
                }
            }
        }
        grid_barrier(a.ctr, MK_NB);
    }
}

}  // namespace k
}  // namespace duet
