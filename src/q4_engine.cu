// q4_engine.cu - see q4_engine.h
#include "q4_engine.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "gguf.h"
#include "jsonv.h"
#include "park_io.h"
#include "q4_kernels.cuh"
#include "q4_prefill.cuh"
#include "qw_prefill.cuh"

namespace duet {

namespace {

#define QCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e_) + " at " __FILE__ ":" + std::to_string(__LINE__)); } } while (0)

constexpr int NG = 2;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { int ee = -1; uint32_t mm = m; do { ++ee; mm <<= 1; } while (!(mm & 0x400)); f = (s << 31) | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3FF) << 13); }
    } else if (e == 31) f = (s << 31) | 0x7F800000u | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
float bf2f(uint16_t b) { uint32_t f = (uint32_t) b << 16; float r; std::memcpy(&r, &f, 4); return r; }
uint16_t f2bf(float x) {   // round to nearest even
    uint32_t u; std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t) (u >> 16);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// ggml's K-quant scale / min of sub-block j (Q4_K, Q5_K)
void kq_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// all values of a ggml tensor as floats (host; ggml's dequantize_row_* layouts)
void dequant_rows(const GgufTensor& t, const std::vector<uint8_t>& raw, std::vector<float>& out) {
    int64_t n = 1; for (int64_t d : t.ne) n *= d;
    out.resize((size_t) n);
    float* y = out.data();
    const uint8_t* b = raw.data();
    auto hf = [](const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return h2f(h); };
    switch (t.type) {
        case GT_F32: std::memcpy(y, b, (size_t) n * 4); return;
        case GT_F16: case GT_BF16:
            for (int64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, b + 2 * i, 2); y[i] = t.type == GT_F16 ? h2f(h) : bf2f(h); }
            return;
        case GT_Q8_0:
            for (int64_t i = 0; i < n / 32; ++i, b += 34, y += 32) { const float d = hf(b); for (int j = 0; j < 32; ++j) y[j] = d * (float) (int8_t) b[2 + j]; }
            return;
        case GT_Q4_K: case GT_Q5_K:
            for (int64_t i = 0; i < n / 256; ++i) {
                const bool q5 = t.type == GT_Q5_K;
                const float d = hf(b), dmin = hf(b + 2);
                const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* ql = b + (q5 ? 48 : 16);
                int u1 = 1, u2 = 2;
                for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
                    int s1, m1, s2, m2;
                    kq_scale_min(is, sc, s1, m1); kq_scale_min(is + 1, sc, s2, m2);
                    const float d1 = d * s1, mn1 = dmin * m1, d2 = d * s2, mn2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + (q5 && (qh[l] & u1) ? 16 : 0)) - mn1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + (q5 && (qh[l] & u2) ? 16 : 0)) - mn2;
                }
                b += q5 ? 176 : 144;
            }
            return;
        case GT_Q6_K:
            for (int64_t i = 0; i < n / 256; ++i, b += 210) {
                const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*) (b + 192);
                const float d = hf(b + 208);
                for (int k = 0; k < 2; ++k, ql += 64, qh += 32, sc += 8, y += 128)
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        y[l] = d * sc[is] * (float) ((int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        y[l + 32] = d * sc[is + 2] * (float) ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        y[l + 64] = d * sc[is + 4] * (float) ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        y[l + 96] = d * sc[is + 6] * (float) ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
            }
            return;
        default: throw std::runtime_error(std::string("no host dequantisation for ") + ggml_type_name(t.type) + " (" + t.name + ")");
    }
}

struct Run { int64_t start, len; };

template <class T> T* dalloc(size_t n, size_t& total) {
    T* p; QCK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); QCK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    total += n * sizeof(T); return p;
}
template <class T> T* upload(const T* h, size_t n, size_t& total) {
    T* p = dalloc<T>(n, total);
    if (n) QCK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> T* upload(const std::vector<T>& h, size_t& total) { return upload(h.data(), h.size(), total); }

int wfmt(uint32_t t) {
    switch (t) {
        case GT_Q4_K: return q4k::WF_Q4K; case GT_Q5_K: return q4k::WF_Q5K; case GT_Q6_K: return q4k::WF_Q6K;
        case GT_Q8_0: return q4k::WF_Q8_0; case GT_BF16: return q4k::WF_BF16; case GT_F32: return q4k::WF_F32;
        default: return -1;
    }
}
int fmt_block(int f) { return f == q4k::WF_Q8_0 || f == q4k::WF_Q8R ? 32 : (f == q4k::WF_BF16 || f == q4k::WF_F32) ? 1 : 256; }

// all-reduce of n floats between the two GPUs: out = own part + peer part (same sum on both)
struct ArArgs { const float* part; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                const unsigned* base; int idx; int n; float* out; };
__global__ void __launch_bounds__(1024) k_ar(ArArgs a) {
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1;
    float* pr = a.peer_recv + (size_t) buf * a.n;
    const float* orc = a.own_recv + (size_t) buf * a.n;
    for (int i = threadIdx.x * 4; i < a.n; i += blockDim.x * 4) {
        const float4 v = *(const float4*) (a.part + i);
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
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) a.out[i] = a.part[i] + *(volatile const float*) (orc + i);
}

// Q6_K rows -> the Qwen3.8 engine's "p3" layout (qw_kernels.cuh): per 32-weight chunk A uint4 + B uint2 (16 weights in
// 3 words, 6-bit fields read in place as float mantissas), S uint16 (the two int8 sub-scales), D float per 256. Same
// size as Q6_K; the persistent GEMV reads it at ~450 GB/s against ~280 for the raw blocks.
struct P3Host { std::vector<uint4> A; std::vector<uint2> B; std::vector<uint16_t> S; std::vector<float> D; };
float h2f_(uint16_t h) { __half x; std::memcpy(&x, &h, 2); return __half2float(x); }
void q6k_to_p3(const uint8_t* rows, size_t rb, int nrows, int K, P3Host& o) {
    const int nch = K / 32, nb = K / 256;
    o.A.resize((size_t) nrows * nch); o.B.resize((size_t) nrows * nch); o.S.resize((size_t) nrows * nch); o.D.resize((size_t) nrows * nb);
    int q[256];
    for (int r = 0; r < nrows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* B = rows + (size_t) r * rb + (size_t) b * 210;
            const uint8_t* ql = B; const uint8_t* qh = B + 128;
            const int8_t* sc = (const int8_t*) (B + 192);
            uint16_t dh; std::memcpy(&dh, B + 208, 2);
            o.D[(size_t) r * nb + b] = h2f_(dh);
            for (int n = 0; n < 2; ++n)
                for (int l = 0; l < 32; ++l) {
                    const uint8_t* qln = ql + 64 * n; const uint8_t* qhn = qh + 32 * n; const int base = 128 * n;
                    q[base + l] = (qln[l] & 0xF) | (((qhn[l] >> 0) & 3) << 4);
                    q[base + l + 32] = (qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4);
                    q[base + l + 64] = (qln[l] >> 4) | (((qhn[l] >> 4) & 3) << 4);
                    q[base + l + 96] = (qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3) << 4);
                }
            for (int cc = 0; cc < 8; ++cc) {
                uint32_t wd[6];
                for (int g2 = 0; g2 < 2; ++g2) {
                    const int* w = q + cc * 32 + g2 * 16;
                    uint32_t a = 0, bb = 0, c3 = 0;
                    for (int k = 0; k < 5; ++k) { a |= (uint32_t) w[k] << (6 * k); bb |= (uint32_t) w[5 + k] << (6 * k); c3 |= (uint32_t) w[10 + k] << (6 * k); }
                    a |= (uint32_t) (w[15] & 3) << 30; bb |= (uint32_t) ((w[15] >> 2) & 3) << 30; c3 |= (uint32_t) (w[15] >> 4) << 30;
                    wd[3 * g2] = a; wd[3 * g2 + 1] = bb; wd[3 * g2 + 2] = c3;
                }
                const size_t ci = (size_t) r * nch + b * 8 + cc;
                o.A[ci] = make_uint4(wd[0], wd[1], wd[2], wd[3]); o.B[ci] = make_uint2(wd[4], wd[5]);
                o.S[ci] = (uint16_t) ((uint8_t) sc[cc * 2] | ((uint16_t) (uint8_t) sc[cc * 2 + 1] << 8));
            }
        }
}

// one Q6_K row (nb blocks) -> one WF_P3 row at dst (zero padded)
void q6k_row_to_p3(const uint8_t* src, int K, uint8_t* dst) {
    const int nb = K / 256, nch = K / 32;
    uint4* A = (uint4*) dst; uint2* B = (uint2*) (dst + (size_t) nch * 16);
    uint16_t* S = (uint16_t*) (dst + (size_t) nch * 24); float* D = (float*) (dst + (size_t) nch * 26);
    int q[256];
    for (int b = 0; b < nb; ++b) {
        const uint8_t* Bk = src + (size_t) b * 210;
        const uint8_t* ql = Bk; const uint8_t* qh = Bk + 128;
        const int8_t* sc = (const int8_t*) (Bk + 192);
        uint16_t dh; std::memcpy(&dh, Bk + 208, 2);
        const float d = h2f_(dh);
        std::memcpy(D + b, &d, 4);
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l) {
                const uint8_t* qln = ql + 64 * n; const uint8_t* qhn = qh + 32 * n; const int base = 128 * n;
                q[base + l] = (qln[l] & 0xF) | (((qhn[l] >> 0) & 3) << 4);
                q[base + l + 32] = (qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4);
                q[base + l + 64] = (qln[l] >> 4) | (((qhn[l] >> 4) & 3) << 4);
                q[base + l + 96] = (qln[l + 32] >> 4) | (((qhn[l] >> 6) & 3) << 4);
            }
        for (int cc = 0; cc < 8; ++cc) {
            uint32_t wd[6];
            for (int g2 = 0; g2 < 2; ++g2) {
                const int* w = q + cc * 32 + g2 * 16;
                uint32_t a = 0, bb = 0, c3 = 0;
                for (int k = 0; k < 5; ++k) { a |= (uint32_t) w[k] << (6 * k); bb |= (uint32_t) w[5 + k] << (6 * k); c3 |= (uint32_t) w[10 + k] << (6 * k); }
                a |= (uint32_t) (w[15] & 3) << 30; bb |= (uint32_t) ((w[15] >> 2) & 3) << 30; c3 |= (uint32_t) (w[15] >> 4) << 30;
                wd[3 * g2] = a; wd[3 * g2 + 1] = bb; wd[3 * g2 + 2] = c3;
            }
            const int ci = b * 8 + cc;
            const uint4 av = make_uint4(wd[0], wd[1], wd[2], wd[3]); const uint2 bv = make_uint2(wd[4], wd[5]);
            const uint16_t sv = (uint16_t) ((uint8_t) sc[cc * 2] | ((uint16_t) (uint8_t) sc[cc * 2 + 1] << 8));
            std::memcpy(A + ci, &av, 16); std::memcpy(B + ci, &bv, 8); std::memcpy(S + ci, &sv, 2);
        }
    }
}
// rows of Q4_K / Q6_K (raw ggml, K columns) -> WF_Q4R / WF_P3 rows (q4_kernels.cuh), rows split over the host's cores
void repack_rows(int fmt, const std::vector<uint8_t>& in, int nrows, int K, std::vector<uint8_t>& out) {
    const int nb = K / 256;
    const size_t ib = (size_t) nb * (fmt == q4k::WF_Q4K ? 144 : 210), ob = fmt == q4k::WF_Q4K ? ib : q4k::p3_row_bytes(K);
    out.assign((size_t) nrows * ob, 0);
    auto work = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* src = in.data() + (size_t) r * ib;
            uint8_t* dst = out.data() + (size_t) r * ob;
            if (fmt == q4k::WF_Q4K) {
                for (int b = 0; b < nb; ++b) {
                    std::memcpy(dst + (size_t) b * 128, src + (size_t) b * 144 + 16, 128);
                    std::memcpy(dst + (size_t) nb * 128 + (size_t) b * 16, src + (size_t) b * 144, 16);
                }
            } else q6k_row_to_p3(src, K, dst);
        }
    };
    const int nt = nrows < 4096 ? 1 : std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
    if (nt == 1) { work(0, nrows); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back(work, (int) ((int64_t) nrows * t / nt), (int) ((int64_t) nrows * (t + 1) / nt));
    for (auto& t : th) t.join();
}

// decode (one token, D = 2048, NS = 4): all-reduce of the sublayer output (the sum of nslot partial rows of n, the MoE
// slots) fused with the hyper-connection combine R[s] += 2 sigmoid(inj_s) out and the next mixer's norm (gamma; null:
// none). Thread (s, t) of the 1024 owns float4s t and t + 256 of stream s: the arithmetic of k_slot_sum + k_ar +
// k_hc_combine + k_hc_norm, bitwise.
// steering (projection mode): out -= sum_k (a (b_k . out)) b_k on a sublayer output of 2048 before the combine; b_k the
// sublayer's basis rows (sb, sk <= STEER_KMAX of them), a = *coef (per-request scale x the file's strength; 0: no change).
// A row is held by 256 threads as float4s t and t + 256: per-thread fmaf chains, warp sums, the 8 warp sums in order,
// the same in k_ar_post (decode) and k_steer (verify, prefill), so the projection is the same arithmetic in all three.
constexpr int STEER_KMAX = 4;
__device__ __forceinline__ float steer_part(const float4 (&ov)[2], const float* b, int t) {
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 w = *(const float4*) (b + 4 * (t + 256 * j));
        p = fmaf(ov[j].x, w.x, p); p = fmaf(ov[j].y, w.y, p); p = fmaf(ov[j].z, w.z, p); p = fmaf(ov[j].w, w.w, p);
    }
    return qk::warp_sum(p);
}
__device__ __forceinline__ void steer_apply(float4 (&ov)[2], const float* sb, int sk, const float* cf, int t) {
    for (int k = 0; k < sk; ++k) {
        const float c = -cf[k];
        const float* b = sb + (size_t) k * 2048;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 w = *(const float4*) (b + 4 * (t + 256 * j));
            ov[j].x = fmaf(c, w.x, ov[j].x); ov[j].y = fmaf(c, w.y, ov[j].y); ov[j].z = fmaf(c, w.z, ov[j].z); ov[j].w = fmaf(c, w.w, ov[j].w);
        }
    }
}
// rows [M][2048] in place (one block of 256 per row)
__global__ void __launch_bounds__(256) k_steer(float* __restrict__ X, const float* __restrict__ sb, int sk, const float* __restrict__ coef) {
    const float a = *coef;
    if (a == 0.f) return;
    __shared__ float red[STEER_KMAX][8];
    __shared__ float cf[STEER_KMAX];
    float* x = X + (size_t) blockIdx.x * 2048;
    const int t = threadIdx.x;
    float4 ov[2] = {*(const float4*) (x + 4 * t), *(const float4*) (x + 4 * (t + 256))};
    for (int k = 0; k < sk; ++k) {
        const float p = steer_part(ov, sb + (size_t) k * 2048, t);
        if ((t & 31) == 0) red[k][t >> 5] = p;
    }
    __syncthreads();
    if (t < sk) { float s = 0.f; for (int w = 0; w < 8; ++w) s += red[t][w]; cf[t] = s * a; }
    __syncthreads();
    steer_apply(ov, sb, sk, cf, t);
    *(float4*) (x + 4 * t) = ov[0];
    *(float4*) (x + 4 * (t + 256)) = ov[1];
}

struct ArPostArgs { const float* part; int nslot; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                    const unsigned* base; int idx; int n; float* out; float* R; const float* li; int LR; int nsp; int spstride; float xscale;
                    const float* gamma; float* xn; float eps;
                    const float* sb = nullptr; int sk = 0; const float* coef = nullptr; };   // steering (null: none)
template <bool STEER> __global__ void __launch_bounds__(1024) k_ar_post(ArPostArgs a) {
    __shared__ __align__(16) float loc[2048];
    __shared__ float red[32];
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1, n = a.n;
    float* pr = a.peer_recv + (size_t) buf * n;
    const float* orc = a.own_recv + (size_t) buf * n;
    for (int i = threadIdx.x * 4; i < n; i += blockDim.x * 4) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < a.nslot; ++j) {
            const float4 p = *(const float4*) (a.part + (size_t) j * n + i);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        *(float4*) (loc + i) = v;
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
    const int st = threadIdx.x >> 8, t = threadIdx.x & 255;
    float* r = a.R + (size_t) st * n;
    float inj = 0.f;
    for (int j = 0; j < a.nsp; ++j) inj += a.li[(size_t) j * a.spstride + a.LR + st];
    const float w = 2.f / (1.f + expf(-(inj * a.xscale)));
    float4 ov[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = 4 * (t + 256 * j);
        float4 o;
        asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(o.x), "=f"(o.y), "=f"(o.z), "=f"(o.w) : "l"(orc + i));
        const float4 l = *(const float4*) (loc + i);
        o.x = l.x + o.x; o.y = l.y + o.y; o.z = l.z + o.z; o.w = l.w + o.w;
        ov[j] = o;
    }
    if (STEER) {   // every stream group holds the whole output; group 0's warps give the dot products
        const float sa = *a.coef;
        if (sa != 0.f) {
            __shared__ float sred[STEER_KMAX][8];
            __shared__ float scf[STEER_KMAX];
            for (int k = 0; k < a.sk; ++k) {
                const float p = steer_part(ov, a.sb + (size_t) k * 2048, t);
                if (st == 0 && (t & 31) == 0) sred[k][t >> 5] = p;
            }
            __syncthreads();
            if (threadIdx.x < (unsigned) a.sk) { float s = 0.f; for (int q = 0; q < 8; ++q) s += sred[threadIdx.x][q]; scf[threadIdx.x] = s * sa; }
            __syncthreads();
            steer_apply(ov, a.sb, a.sk, scf, t);
        }
    }
    float4 xv[2];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = 4 * (t + 256 * j);
        const float4 o = ov[j];
        if (st == 0) *(float4*) (a.out + i) = o;
        float4 x = *(const float4*) (r + i);
        x.x += w * o.x; x.y += w * o.y; x.z += w * o.z; x.w += w * o.w;
        *(float4*) (r + i) = x;
        xv[j] = x;
        ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    if (!a.gamma) return;
    ss = qk::warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    float tt = lane < 8 ? red[st * 8 + lane] : 0.f;
    tt = qk::warp_sum(tt);
    const float sc = 1.f / sqrtf(tt / (float) n + a.eps);
    float* o = a.xn + (size_t) st * n;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = 4 * (t + 256 * j);
        const float4 g = *(const float4*) (a.gamma + (size_t) st * n + i);
        *(float4*) (o + i) = make_float4((xv[j].x * sc) * g.x, (xv[j].y * sc) * g.y, (xv[j].z * sc) * g.z, (xv[j].w * sc) * g.w);
    }
}

}  // namespace

// device matrix: rows of raw ggml blocks (row_bytes each)
struct WMat {
    const uint8_t* p = nullptr;
    int fmt = -1, rows = 0, K = 0;
    size_t rb = 0;
};

struct Q4Engine::Impl {
    Q4Config c;
    Q4Opts o;
    Gguf gg;

    struct Mixer {
        WMat down, up; float* norm = nullptr; bool inject = false;
        // steering of the sublayer output this mixer's injection combines (null: none): basis rows [sk][D], coefficient
        const float* sb = nullptr; int sk = 0; const float* sa = nullptr;
    };
    struct Layer {
        Mixer ma, mf;
        // attention: in[0] q|gate (local heads), in[1] k, in[2] v; GDN: in[0] q|k|v (local), in[1] z, in[2] beta, in[3] alpha
        WMat in[4]; int nin = 0;
        WMat out;
        float *q_norm = nullptr, *k_norm = nullptr;
        int attn_idx = -1;
        WMat iq, ik; float *iqn = nullptr, *ikn = nullptr;   // indexer
        float *conv_w = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr;
        int rec_idx = -1;
        // MoE
        WMat router, shgate;                 // replicated f32
        WMat rsg;                            // router rows + the shared-expert gate row in one matrix (views above into it)
        const uint8_t* gu = nullptr;         // [n_expert][2 F_l rows] (gate local rows, then up local rows)
        int gu_fmt = -1; size_t gu_rb = 0;
        const uint8_t* dn = nullptr;         // [n_expert][D rows] of the local F_l columns
        int dn_fmt = -1; size_t dn_rb = 0;
        const uint8_t* sgu = nullptr; const uint8_t* sdn = nullptr;   // shared expert, same layouts
        int sgu_fmt = -1, sdn_fmt = -1;
    };
    struct Shard {
        int dev = 0;
        cudaStream_t st = nullptr;
        size_t bytes = 0;
        std::vector<Layer> L;
        Mixer mh;                            // final mixer (before the LM head)
        const uint8_t* embed = nullptr;      // raw rows of the token embedding (emb_type)
        WMat head;
        // n-gram block (replicated)
        WMat ple_key, ple_val;
        float *ple_kn = nullptr, *ple_qn = nullptr, *ple_cn = nullptr, *ple_cw = nullptr;
        float *ple_emb = nullptr, *ple_k = nullptr, *ple_v = nullptr, *ple_g = nullptr, *ple_n = nullptr, *ple_hist = nullptr;
        // caches / state
        uint8_t *kc = nullptr, *vc = nullptr; __half *ksc = nullptr, *vsc = nullptr;
        float *conv_hist = nullptr, *ssm = nullptr;
        // activations
        float *R = nullptr, *xn = nullptr, *li = nullptr, *gate = nullptr, *mixed = nullptr, *part = nullptr, *out = nullptr, *x0 = nullptr;
        float *qg = nullptr, *kk = nullptr, *vv = nullptr, *q = nullptr, *att_out = nullptr, *pm = nullptr, *pl = nullptr, *po = nullptr;
        float *qkv = nullptr, *conv_out = nullptr, *z = nullptr, *ba = nullptr, *gdn_out = nullptr;
        float *rlog = nullptr, *sgl = nullptr, *ew = nullptr, *sg = nullptr; int* sel = nullptr;
        float *egu = nullptr, *eh = nullptr, *ey = nullptr;
        float* logits = nullptr; float* am_val = nullptr; int* am_idx = nullptr;
        float* recv = nullptr; unsigned* flag = nullptr; unsigned* step_base = nullptr;
        float* steer_coef = nullptr;         // [n_layer][2] steering coefficients (with a steering file)
        float *iqv = nullptr, *ikv = nullptr, *iqn = nullptr, *ring = nullptr, *score = nullptr; __half* pooled = nullptr;
        int *keys = nullptr, *nkeys = nullptr;
        // prefill (M = max_batch rows)
        int32_t* tok_m = nullptr;
        float *X = nullptr, *R4 = nullptr, *XN4 = nullptr, *LI = nullptr, *G4 = nullptr, *MIX = nullptr, *P = nullptr, *OUT = nullptr, *RB[2] = {nullptr, nullptr};
        float *QG = nullptr, *KK = nullptr, *VV = nullptr, *Q = nullptr, *Y = nullptr;
        float *QKV = nullptr, *CONV = nullptr, *Z = nullptr, *AL = nullptr, *BE = nullptr, *QN = nullptr, *KN = nullptr, *DB = nullptr;
        float *IQ = nullptr, *IK = nullptr, *IQN = nullptr, *SCM = nullptr, *VPM = nullptr, *VPL = nullptr, *VPO = nullptr; int *KEYS = nullptr, *NK = nullptr;
        float *RL = nullptr, *SGL = nullptr, *EW = nullptr, *SGM = nullptr; int *SEL = nullptr;
        int *cnt = nullptr, *off = nullptr, *cur = nullptr, *list = nullptr, *ntiles = nullptr; int2* tiles = nullptr;
        int* ntiles32 = nullptr; int2* tiles32 = nullptr;
        float *GU = nullptr, *H = nullptr, *YE = nullptr, *GUS = nullptr, *HS = nullptr, *YS = nullptr;
        float *PE = nullptr, *PK = nullptr, *PV = nullptr, *PG = nullptr, *PN = nullptr;
        float* SPL = nullptr;   // split-K partials
        float* amx_part = nullptr; unsigned* amx_cnt = nullptr;   // k_argmax2 scratch
        float* LIP = nullptr;   // split-K partials of the hyper-connection down projection (fused path)
        float* HACT = nullptr;  // activated low-rank rows of a verify (k_hc_act, M > 4)
        int* rposA = nullptr;   // [ctx][3] M-RoPE positions (written by prefill chunks that carry them)
        unsigned *selh1 = nullptr, *selh2 = nullptr, *selh3 = nullptr, *selthr = nullptr; int* selcnt = nullptr;   // multi-block top-k
        // LM head in the p3 layout (Q6_K heads): decode / draft / prefill via k_qgemv, verify via k_vgemv + k_vsum (Yp)
        uint4* h3A = nullptr; uint2* h3B = nullptr; uint16_t* h3S = nullptr; float* h3D = nullptr; float* Yp = nullptr;
        float* stbuf = nullptr; std::vector<float*> ck; int32_t* tail_dev = nullptr;
        // MTP
        Layer ML; Mixer mhh; WMat meh_e, meh_h; float *men = nullptr, *mhn = nullptr;
        float* hlast4 = nullptr;                        // target residual (all streams) after the last committed token (in stbuf)
        float* mh_in = nullptr; int32_t* mtok = nullptr; // draft step input: h (streams) and token
        float* st0 = nullptr;                           // recurrent state before a draft / verify round
        float *RQKV = nullptr, *RCONV = nullptr, *RQN = nullptr, *RKN = nullptr, *RDB = nullptr, *RIK = nullptr;   // verify rows per layer
        float* VL = nullptr; float* vam_val = nullptr; int* vam_idx = nullptr;
        float* tkv = nullptr; int* tki = nullptr;
        cudaStream_t cst = nullptr; cudaEvent_t ev_comp = nullptr, ev_copy = nullptr;
        cudaStream_t sx = nullptr; cudaEvent_t ev_fork = nullptr, ev_join = nullptr;   // the shared expert beside the routed ones
        cudaEvent_t ev_hc[2] = {nullptr, nullptr}, ev_hy[2] = {nullptr, nullptr};   // pipelined prefill: per half
        int32_t* tok = nullptr; int* pos = nullptr; int* rdelta = nullptr;
    } sh[NG];
    int nqh_l = 0, nkv_l = 0, nkh_l = 0, nvh_l = 0, F_l = 0, Fs_l = 0, V_l = 0, C_l = 0, Z_l = 0;
    float* h_logits = nullptr; float* h_am = nullptr; float* h_ple = nullptr; float* h_ple_m = nullptr;
    static constexpr int IG = 64;    // prefill: tokens per sparse-attention group
    static constexpr int GBM = 32;   // grouped expert GEMM: rows per tile (allocation; gbm may be larger)
    const int gbm = std::getenv("Q4_F32GEMM") ? 32 : 64;   // k_hgemm_db tiles are 64 rows, k_gemm's 32
    int ar_k = 0;                    // prefill all-reduce counter (receive buffer parity)
    int32_t last_am = -1;
    // speculative decoding
    bool mtp = false;
    static constexpr int VMAX = 16;    // verify: anchor + up to 15 drafts
    int n_attn_all() const { return c.n_attn + (mtp ? 1 : 0); }
    bool snap_valid = false;           // st0 holds the state before the current draft / verify round
    bool vmode = false;                // the forward running is a verify (keeps per-layer rows for the commit replay)
    int v_pos = -1, v_M = 0;
    cudaGraphExec_t mexec_[2][2][NG] = {};   // draft step graphs [deep][argmax, top-k candidates]
    float* h_tk = nullptr;
    int tk_nch() const { return (V_l + qk::TKQ_CH - 1) / qk::TKQ_CH; }
    cudaGraphExec_t gexec_[2][NG] = {};      // decode graphs [deep]
    // deep: positions past DEEP_POS use the multi-block indexer top-k (fewer launches pay off below that); graphs are
    // captured per variant
    const int DEEP_POS = std::getenv("Q4_DEEP_POS") ? std::atoi(std::getenv("Q4_DEEP_POS")) : 8192;
    bool deep = false;
    bool graph_ready = false;
    int ar_idx = 0;
    // n-gram table: mmap of the GGUF file
    int map_fd = -1; const uint8_t* map = nullptr; size_t map_len = 0; const uint8_t* ple_tab = nullptr; uint32_t ple_type = 0;
    size_t ple_rb = 0;
    std::vector<int32_t> toks;   // tokens by position (for the n-gram hash)
    size_t st_elems() const {
        size_t n = (size_t) c.n_rec * 3 * C_l + (size_t) c.n_rec * nvh_l * c.dk * c.dk;
        if (c.ple_layer >= 0) n += (size_t) (c.ple_kernel - 1) * c.ple_ngram * c.hc * c.D;
        n += (size_t) c.hc * c.D;   // hlast4
        if (c.idx_nh > 0) n += (size_t) n_attn_all() * 4 * 128;
        return n;
    }
    // checkpoints: recurrent state copies + the two tokens before the position (n-gram hash); parked records in a pinned pool
    std::vector<int> ck_pos;
    std::vector<std::array<int32_t, 2>> ck_tail;
    struct ParkRec { int id; int pos; size_t off, size; uint64_t used; };
    uint8_t* park_mem = nullptr; size_t park_cap = 0;
    std::vector<ParkRec> parked;
    bool park_evict = true;
    ParkIO pio;
    int park_next = 1; uint64_t park_tick = 0;
    static constexpr int32_t kNoTok = INT32_MIN;
    // Q4_DUMP (no graphs): sums of named intermediate vectors (GPU0), accumulated over tokens, printed by dump_print()
    bool dump = std::getenv("Q4_DUMP") != nullptr;
    std::vector<std::pair<std::string, double>> dsum;
    void dbg(const std::string& name, const float* d, int n) {
        if (!dump || graph_capturing) return;
        std::vector<float> h(n);
        QCK(cudaStreamSynchronize(sh[0].st));
        QCK(cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost));
        double sm = 0; for (float v : h) sm += v;
        if (const char* dd = std::getenv("Q4_DUMP_DIR")) {   // the whole vectors too (appended per token): DIR/<name>.f32
            if (FILE* f = std::fopen((std::string(dd) + "/" + name + ".f32").c_str(), "ab")) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
        }
        for (auto& e : dsum) if (e.first == name) { e.second += sm; return; }
        dsum.push_back({name, sm});
    }
    void dbg_i(const std::string& name, const int* d, int n) {
        if (!dump || graph_capturing) return;
        std::vector<int> h(n);
        QCK(cudaStreamSynchronize(sh[0].st));
        QCK(cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost));
        std::string v; for (int x : h) v += std::to_string(x) + " ";
        std::fprintf(stderr, "[dump] %s: %s\n", name.c_str(), v.c_str());
    }
    bool graph_capturing = false;
    bool dense_only = std::getenv("Q4_DENSE") != nullptr;   // test: attend to every key (no indexer)
    void dbg_v(const std::string& name, const float* d, int n, int off = 0) {   // first values (and the last 3)
        if (!dump || graph_capturing) return;
        std::vector<float> h(n);
        QCK(cudaStreamSynchronize(sh[0].st));
        QCK(cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "[dump] %s: %.4f %.4f %.4f ... %.4f %.4f %.4f\n", name.c_str(), h[off], h[off + 1], h[off + 2], h[n - 3], h[n - 2], h[n - 1]);
    }

    ~Impl() {
        if (map) munmap((void*) map, map_len);
        if (map_fd >= 0) ::close(map_fd);
    }

    // ---------------------------------------------------------------- loading
    Gguf gm;                 // the MTP file (separate GGUF: blk.<n_layer>.*)
    Gguf* cur = &gg;         // the file the loading helpers read
    const GgufTensor& T(const std::string& name) {
        const GgufTensor* t = cur->tensor(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        return *t;
    }
    std::string bn(int l, const char* what) { return "blk." + std::to_string(l) + "." + what; }
    std::vector<uint8_t> read_all(const GgufTensor& t) {
        std::vector<uint8_t> b(t.nbytes);
        std::string err;
        if (!cur->read(t, 0, t.nbytes, b.data(), err)) throw std::runtime_error(err);
        // the weights live in VRAM: drop them from the page cache so it keeps the n-gram table rows instead
        if (map_fd >= 0) posix_fadvise(cur->fd(t), (off_t) t.offset, (off_t) t.nbytes, POSIX_FADV_DONTNEED);
        return b;
    }
    std::vector<float> read_f32(const GgufTensor& t) {
        int64_t n = 1; for (int64_t d : t.ne) n *= d;
        std::vector<uint8_t> b = read_all(t);
        std::vector<float> out((size_t) n);
        if (t.type == GT_F32) std::memcpy(out.data(), b.data(), (size_t) n * 4);
        else if (t.type == GT_F16 || t.type == GT_BF16)
            for (int64_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, b.data() + 2 * i, 2); out[i] = t.type == GT_F16 ? h2f(h) : bf2f(h); }
        else throw std::runtime_error("expected a float tensor: " + t.name);
        return out;
    }
    float* f32_dev(Shard& s, const std::vector<float>& v) { return upload(v, s.bytes); }
    static std::vector<float> select(const std::vector<float>& v, const std::vector<Run>& runs, int64_t stride) {
        std::vector<float> out;
        for (const Run& r : runs) out.insert(out.end(), v.begin() + r.start * stride, v.begin() + (r.start + r.len) * stride);
        return out;
    }
    // host bytes of the selected rows / column runs of a 2-D slice (row bytes rb of K columns, format f) -> appended to out
    static void slice(const uint8_t* src, size_t rb, int f, const std::vector<Run>& rows, const std::vector<Run>& cols,
                      std::vector<uint8_t>& out) {
        const int bk = fmt_block(f);
        const size_t bb = f == q4k::WF_F32 ? 4 : f == q4k::WF_BF16 ? 2 : q4k::wf_row_bytes(f, bk);
        for (const Run& rr : rows)
            for (int64_t r = rr.start; r < rr.start + rr.len; ++r) {
                const uint8_t* row = src + (size_t) r * rb;
                for (const Run& cr : cols) {
                    if (cr.start % bk || cr.len % bk) throw std::runtime_error("column slice not block aligned");
                    out.insert(out.end(), row + cr.start / bk * bb, row + (cr.start + cr.len) / bk * bb);
                }
            }
    }
    // rp: repack (Q4R / P3) - everything but the tiny attn_v (256 rows: k_gq's fixed cost per launch exceeds its gain)
    WMat load_mat(Shard& s, const GgufTensor& t, const std::vector<Run>& rows, const std::vector<Run>& cols, const std::vector<uint8_t>* raw = nullptr,
                  bool rp = false) {
        WMat m;
        m.fmt = wfmt(t.type);
        if (m.fmt < 0) throw std::runtime_error(std::string("unsupported weight type ") + ggml_type_name(t.type) + " for " + t.name);
        std::vector<uint8_t> tmp;
        if (!raw) { tmp = read_all(t); raw = &tmp; }
        for (const Run& r : rows) m.rows += (int) r.len;
        for (const Run& r : cols) m.K += (int) r.len;
        m.rb = q4k::wf_row_bytes(m.fmt, m.K);
        std::vector<uint8_t> out;
        out.reserve((size_t) m.rows * m.rb);
        slice(raw->data(), t.row_bytes(), m.fmt, rows, cols, out);
        if (rp) repack(m.fmt, out, m.rows, m.K);
        m.rb = q4k::wf_row_bytes(m.fmt, m.K);
        m.p = upload(out, s.bytes);
        return m;
    }
    // Q4_K -> WF_Q4R, Q6_K -> WF_P3, Q8_0 -> WF_Q8R in place (K a multiple of 256; Q4_NO_REPACK=1 keeps the ggml blocks)
    bool repack_on = std::getenv("Q4_NO_REPACK") == nullptr;
    void repack(int& fmt, std::vector<uint8_t>& rows, int nrows, int K) {
        if (!repack_on || K % 256) return;
        if (fmt == q4k::WF_Q8_0) {   // per row: the 32 values of each block, then the blocks' scales (exact)
            const size_t rb = (size_t) K / 32 * 34;
            std::vector<uint8_t> tmp(rb);
            for (int r = 0; r < nrows; ++r) {
                uint8_t* row = rows.data() + (size_t) r * rb;
                for (int b = 0; b < K / 32; ++b) {
                    std::memcpy(tmp.data() + (size_t) b * 32, row + (size_t) b * 34 + 2, 32);
                    std::memcpy(tmp.data() + (size_t) K + (size_t) b * 2, row + (size_t) b * 34, 2);
                }
                std::memcpy(row, tmp.data(), rb);
            }
            fmt = q4k::WF_Q8R;
            return;
        }
        if (fmt != q4k::WF_Q4K && fmt != q4k::WF_Q6K) return;
        std::vector<uint8_t> o;
        repack_rows(fmt, rows, nrows, K, o);
        rows.swap(o);
        fmt = fmt == q4k::WF_Q4K ? q4k::WF_Q4R : q4k::WF_P3;
    }
    WMat load_full(Shard& s, const GgufTensor& t) { return load_mat(s, t, {{0, t.rows()}}, {{0, t.ne[0]}}); }
    // the fused one-token kernels take BF16 or Q8_0 mixer matrices. The MTP layer's in other formats (unsloth: Q5_K) are
    // widened to BF16 so the fused path stays on: they only draft (the target model checks every draft), so the rounding
    // can cost acceptance, never output.
    static bool fusable(uint32_t t) { return t == GT_BF16 || t == GT_Q8_0; }
    std::vector<uint8_t> mixer_raw(const GgufTensor& t, GgufTensor& tw) {
        tw = t;
        std::vector<uint8_t> raw = read_all(t);
        if (cur != &gm || fusable(t.type)) return raw;
        std::vector<float> f;
        dequant_rows(t, raw, f);
        std::vector<uint8_t> out(f.size() * 2);
        for (size_t i = 0; i < f.size(); ++i) { const uint16_t b = f2bf(f[i]); std::memcpy(out.data() + 2 * i, &b, 2); }
        tw.type = GT_BF16; tw.nbytes = out.size();
        return out;
    }
    Mixer load_mixer(Shard& s, const std::string& pre, bool inject) {
        Mixer m;
        m.inject = inject;
        {
            GgufTensor td;
            const std::vector<uint8_t> raw = mixer_raw(T(pre + (inject ? "_down_inject.weight" : "_down.weight")), td);
            m.down = load_mat(s, td, {{0, td.rows()}}, {{0, td.ne[0]}}, &raw);
        }
        {   // rows [stream][d] -> [d][stream] on the host: the 4 gates of an output are adjacent rows (decode kernels,
            // the prefill GEMM epilogue)
            GgufTensor tu;
            const std::vector<uint8_t> raw = mixer_raw(T(pre + "_up.weight"), tu);
            if (tu.rows() != (int64_t) c.hc * c.D || c.hc != 4) throw std::runtime_error("hyper-connection up: 4 streams expected");
            const size_t rb = tu.row_bytes();
            std::vector<uint8_t> pr(raw.size());
            for (int st = 0; st < c.hc; ++st)
                for (int d = 0; d < c.D; ++d) std::memcpy(pr.data() + ((size_t) d * c.hc + st) * rb, raw.data() + ((size_t) st * c.D + d) * rb, rb);
            m.up = load_mat(s, tu, {{0, tu.rows()}}, {{0, tu.ne[0]}}, &pr);
        }
        m.norm = f32_dev(s, read_f32(T(pre + "_norm.weight")));
        if ((m.up.fmt != q4k::WF_BF16 && m.up.fmt != q4k::WF_Q8_0) || (m.down.fmt != q4k::WF_BF16 && m.down.fmt != q4k::WF_Q8_0) ||
            m.up.K != 256 || m.up.rows != c.hc * c.D) fuse_ok = false;
        return m;
    }
    bool fuse_ok = true;

    bool load(const std::string& path, const Q4Opts& opts, std::string& err) {
        o = opts;
        if (!gg.open(path, err)) return false;
        c.arch = gg.get_str("general.architecture");
        if (c.arch != "qwen4exp") { err = "unsupported architecture '" + c.arch + "' (need qwen4exp)"; return false; }
        c.name = gg.get_str("general.name");
        const std::string A = c.arch + ".";
        const int blocks = (int) gg.get_int(A + "block_count", 0);
        c.nextn = (int) gg.get_int(A + "nextn_predict_layers", 0);
        c.n_layer = blocks - c.nextn;
        c.D = (int) gg.get_int(A + "embedding_length", 0);
        c.nqh = (int) gg.get_int(A + "attention.head_count", 0);
        c.nkv = (int) gg.get_int(A + "attention.head_count_kv", 0);
        c.hd = (int) gg.get_int(A + "attention.key_length", 0);
        c.n_rot = (int) gg.get_int(A + "rope.dimension_count", c.hd);
        c.rope_base = (float) gg.get_float(A + "rope.freq_base", 1e7);
        if (const GgufValue* rs = gg.get(A + "rope.dimension_sections"); rs && rs->ai.size() >= 3)
            for (int k = 0; k < 3; ++k) c.rope_sec[k] = (int) rs->ai[k];
        c.eps = (float) gg.get_float(A + "attention.layer_norm_rms_epsilon", 1e-6);
        c.conv = (int) gg.get_int(A + "ssm.conv_kernel", 4);
        c.dk = (int) gg.get_int(A + "ssm.state_size", 128);
        c.nkh = (int) gg.get_int(A + "ssm.group_count", 0);
        c.nvh = (int) gg.get_int(A + "ssm.time_step_rank", 0);
        c.d_inner = (int) gg.get_int(A + "ssm.inner_size", 0);
        c.n_expert = (int) gg.get_int(A + "expert_count", 0);
        c.n_used = (int) gg.get_int(A + "expert_used_count", 0);
        c.F_exp = (int) gg.get_int(A + "expert_feed_forward_length", 0);
        c.F_sh = (int) gg.get_int(A + "expert_shared_feed_forward_length", 0);
        c.hc = (int) gg.get_int(A + "hyper_connection.count", 0);
        c.hc_lr = (int) gg.get_int(A + "hyper_connection.low_rank", 0);
        c.idx_nh = (int) gg.get_int(A + "attention.indexer.head_count", 0);
        c.idx_dim = (int) gg.get_int(A + "attention.indexer.key_length", 0);
        c.idx_topk = (int) gg.get_int(A + "attention.indexer.top_k", 0);
        if (const GgufValue* cr = gg.get(A + "attention.compress_ratios"); cr && cr->is_array)
            for (int64_t r : cr->ai) if (r > 0) c.idx_kp = (int) r;
        if (c.idx_nh > 0 && (c.idx_nh > 4 || c.idx_dim != 128 || c.idx_kp != 4 || c.idx_topk % 4)) { err = "unsupported indexer shape"; return false; }
        const GgufTensor& emb = T("token_embd.weight");
        c.vocab = (int) emb.ne[1];
        c.recurrent.assign(c.n_layer, 0);
        if (const GgufValue* rl = gg.get(A + "attention.recurrent_layers"); rl && rl->is_array && (int) rl->ai.size() >= c.n_layer) {
            for (int l = 0; l < c.n_layer; ++l) c.recurrent[l] = rl->ai[l] != 0;
        } else {
            const int iv = (int) gg.get_int(A + "full_attention_interval", 4);
            for (int l = 0; l < c.n_layer; ++l) c.recurrent[l] = (l + 1) % iv != 0;
        }
        for (int l = 0; l < c.n_layer; ++l) (c.recurrent[l] ? c.n_rec : c.n_attn)++;
        // n-gram embeddings
        if (const GgufValue* pl = gg.get(A + "ple.layers"); pl && pl->is_array) {
            if (pl->ai.size() != 1) { err = "only one n-gram layer supported"; return false; }
            c.ple_layer = (int) pl->ai[0];
            c.ple_ngram = (int) gg.get_int(A + "ple.ngram_size", 0);
            c.ple_per = (int) gg.get_int(A + "ple.heads_per_ngram", 0);
            c.ple_kernel = (int) gg.get_int(A + "ple.conv_kernel", 0);
            c.ple_eos = (int32_t) gg.get_int(A + "ple.eos_token_id", 0);
            c.ple_img = (int32_t) gg.get_int(A + "ple.image_token_id", c.ple_eos);
            c.ple_dim = (int) gg.get_int(A + "embedding_length_per_layer_input", 0);
            auto arr = [&](const char* k, std::vector<uint64_t>& v) {
                const GgufValue* x = gg.get(A + k);
                if (!x || !x->is_array) throw std::runtime_error(std::string("missing ") + k);
                v.clear(); for (int64_t e : x->ai) v.push_back((uint64_t) e);
            };
            try { arr("ple.layer_multipliers", c.ple_mult); arr("ple.head_vocab_sizes", c.ple_vocab); arr("ple.head_offsets", c.ple_off); }
            catch (const std::exception& e) { err = e.what(); return false; }
            c.ple_heads = (int) c.ple_vocab.size();
            if (c.ple_heads != (c.ple_ngram - 1) * c.ple_per || (int) c.ple_mult.size() < c.ple_ngram || c.ple_heads * c.ple_dim != c.D ||
                (c.ple_kernel - 1) * c.ple_ngram > 16 || c.ple_kernel > 8) {
                err = "unsupported n-gram configuration"; return false;
            }
        }
        if (c.conv != 4 || c.dk != 128 || c.hd != 256 || c.d_inner != c.nvh * c.dk || c.nqh % (2 * c.nkv) || c.nkv % 2 || c.nkh % 2 ||
            c.nvh % c.nkh || c.F_exp % 512 || c.F_sh != c.F_exp || c.vocab % 2 || c.D % 1024 || c.hc != 4 || c.n_expert > 256 ||
            c.n_used > 16 || (emb.type != GT_Q4_K && emb.type != GT_IQ4_NL && emb.type != GT_Q8_0)) {
            err = "unsupported shape for the 2-GPU split"; return false;
        }
        emb_type = (int) emb.type;
        nqh_l = c.nqh / 2; nkv_l = c.nkv / 2; nkh_l = c.nkh / 2; nvh_l = c.nvh / 2; F_l = c.F_exp / 2; Fs_l = c.F_sh / 2; V_l = c.vocab / 2;
        C_l = 2 * nkh_l * c.dk + nvh_l * c.dk; Z_l = nvh_l * c.dk;
        if (o.verbose)
            std::fprintf(stderr, "[q4] %s: %d layers (%d GDN, %d attention), D %d, heads %d/%d x %d, GDN %d/%d, experts %d (top %d) x %d + "
                         "shared %d, hc %d x %d, n-gram layer %d (%d heads x %d), vocab %d, mtp %d\n",
                         c.name.c_str(), c.n_layer, c.n_rec, c.n_attn, c.D, c.nqh, c.nkv, c.hd, c.nkh, c.nvh, c.n_expert, c.n_used, c.F_exp,
                         c.F_sh, c.hc, c.hc_lr, c.ple_layer, c.ple_heads, c.ple_dim, c.vocab, c.nextn);
        try {
            int ndev = 0; QCK(cudaGetDeviceCount(&ndev));
            if (ndev < 2) { err = "need 2 GPUs"; return false; }
            for (int g = 0; g < NG; ++g) {
                sh[g].dev = g;
                QCK(cudaSetDevice(g));
                const cudaError_t pe = cudaDeviceEnablePeerAccess(1 - g, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { err = "peer access failed"; return false; }
                cudaGetLastError();
                QCK(cudaStreamCreateWithFlags(&sh[g].st, cudaStreamNonBlocking));
            }
            const double t0 = now_s();
            // n-gram table: mapped from the file
            if (c.ple_layer >= 0) {
                const GgufTensor& pt = T("per_layer_token_embd.weight");
                if (pt.type != GT_Q5_0 && pt.type != GT_Q8_0 && pt.type != GT_IQ4_NL && pt.type != GT_F16) {
                    err = std::string("n-gram table type ") + ggml_type_name(pt.type) + " not supported"; return false;
                }
                const std::string& tp = gg.path(pt);   // a split model: the part holding the table
                map_fd = ::open(tp.c_str(), O_RDONLY);
                if (map_fd < 0) { err = "cannot open " + tp; return false; }
                map_len = (size_t) lseek(map_fd, 0, SEEK_END);
                void* mp = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, map_fd, 0);
                if (mp == MAP_FAILED) { err = "mmap failed"; return false; }
                map = (const uint8_t*) mp;
                ple_tab = map + pt.offset;
                madvise((void*) (map + (pt.offset & ~(size_t) 4095)), pt.nbytes + 4096, MADV_RANDOM);
                ple_type = pt.type; ple_rb = pt.row_bytes();
            }
            {
                std::vector<uint8_t> e = read_all(emb);
                for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(g)); sh[g].embed = upload(e, sh[g].bytes); }
            }
            for (int g = 0; g < NG; ++g) sh[g].L.resize(c.n_layer);
            const std::vector<Run> all_d = {{0, c.D}};
            int ia = 0, ir = 0;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer* Ls[NG] = {&sh[0].L[l], &sh[1].L[l]};
                load_layer(l, Ls, c.recurrent[l], ia, ir);
                if (c.recurrent[l]) ++ir; else ++ia;
                if (o.verbose) std::fprintf(stderr, "\r[q4] layer %d/%d (%.1f s)   ", l + 1, c.n_layer, now_s() - t0);
            }
            if (o.verbose) std::fprintf(stderr, "\n");
            {
                const GgufTensor& ow = T("output.weight");
                const std::vector<uint8_t> raw = read_all(ow);
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    if (ow.type == GT_Q6_K && c.D % 512 == 0 && !std::getenv("Q4_NO_P3HEAD")) {
                        P3Host h;
                        q6k_to_p3(raw.data() + (size_t) g * V_l * ow.row_bytes(), ow.row_bytes(), V_l, c.D, h);
                        s.h3A = upload(h.A, s.bytes); s.h3B = upload(h.B, s.bytes); s.h3S = upload(h.S, s.bytes); s.h3D = upload(h.D, s.bytes);
                        s.Yp = dalloc<float>((size_t) (c.D / 512) * VMAX * V_l, s.bytes);
                        s.head.rows = V_l; s.head.K = c.D; s.head.fmt = q4k::WF_Q6K;   // shape only: no raw copy
                    } else s.head = load_mat(s, ow, {{(int64_t) g * V_l, V_l}}, all_d, &raw);
                    s.mh = load_mixer(s, "output_hc", false);
                }
            }
            // MTP block (blk.<n_layer> of the separate MTP file): an attention + MoE layer with its own hyper-connection
            // mixers, eh_proj [e ; h] -> D per stream (column halves kept apart: e part, h part), and a head mixer
            if (!o.mtp_path.empty()) {
                if (!gm.open(o.mtp_path, err)) return false;
                if (gm.get_str("general.architecture") != c.arch || gm.get_int(A + "nextn_predict_layers", 0) < 1 ||
                    gm.get_int(A + "block_count", 0) != c.n_layer + 1 || !gm.tensor(bn(c.n_layer, "nextn.eh_proj.weight"))) {
                    err = "the MTP file does not belong to this model: " + o.mtp_path; return false;
                }
                cur = &gm;
                const int l = c.n_layer;
                Layer* Ls[NG] = {&sh[0].ML, &sh[1].ML};
                load_layer(l, Ls, false, c.n_attn, -1);
                const std::vector<float> en = read_f32(T(bn(l, "nextn.enorm.weight"))), hn = read_f32(T(bn(l, "nextn.hnorm.weight")));
                const GgufTensor& te = T(bn(l, "nextn.eh_proj.weight"));
                const std::vector<uint8_t> re = read_all(te);
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    s.meh_e = load_mat(s, te, all_d, {{0, c.D}}, &re);
                    s.meh_h = load_mat(s, te, all_d, {{c.D, c.D}}, &re);
                    s.men = f32_dev(s, en); s.mhn = f32_dev(s, hn);
                    s.mhh = load_mixer(s, bn(l, "nextn.hc_head"), false);
                }
                cur = &gg;
                mtp = true;
                if (o.verbose) std::fprintf(stderr, "[q4] MTP layer from %s\n", o.mtp_path.c_str());
            }
            fuse = fuse_ok && c.D == 2048 && c.hc == 4 && c.hc_lr == 256 && !std::getenv("Q4_NO_FUSE");
            alloc_state();
            if (!o.steer_path.empty()) load_steer(o.steer_path);
            if (o.verbose) {
                for (int g = 0; g < NG; ++g) {
                    size_t fr, tot; QCK(cudaSetDevice(g)); QCK(cudaMemGetInfo(&fr, &tot));
                    std::fprintf(stderr, "[q4] GPU%d: %.2f GiB allocated, %.2f GiB free\n", g, sh[g].bytes / 1073741824.0, fr / 1073741824.0);
                }
                std::fprintf(stderr, "[q4] loaded in %.1f s\n", now_s() - t0);
            }
        } catch (const std::exception& e) { err = e.what(); return false; }
        return true;
    }

    // ---------------------------------------------------------------- steering
    // A safetensors file of per-writer output edits W' = W - s B B^T W (OpenUncensored's edit.safetensors): tensors
    // "<writer>.B" (F32 [D, k], k <= STEER_KMAX) and "<writer>.s" (F32 [1]). The writers of one sublayer (attention /
    // DeltaNet output; shared + routed expert down projections) must share B and s: the edit is then exactly a
    // projection of the sublayer output, applied before the hyper-connection combine with strength s x the scale.
    // Writer names: HF ("...layers.N.self_attn.o_proj", "linear_attn.out_proj", "mlp.*") or GGUF ("blk.N.attn_output",
    // "ssm_out", "ffn_down_*"). The scale starts at 0 (output identical to the unsteered model).
    struct SteerSub { std::vector<float> B; int k = 0; float s = 0.f; bool set = false; };
    std::vector<SteerSub> steer_tab;   // [n_layer][2]: attention side, FFN side
    std::vector<float> steer_h;        // host copy of the coefficients
    float steer_scale = 0.f;
    uint64_t steer_hash = 0;           // of the file bytes
    std::string steer_file;
    void load_steer(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open steering file " + path);
        std::vector<uint8_t> raw;
        uint8_t buf[1 << 16]; size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n);
        std::fclose(f);
        const std::string bad = "steering file " + path + ": ";
        if (raw.size() < 8) throw std::runtime_error(bad + "too short");
        uint64_t hl = 0; std::memcpy(&hl, raw.data(), 8);
        if (hl > raw.size() - 8) throw std::runtime_error(bad + "not a safetensors file");
        JV h;
        try { h = JV::parse(std::string((const char*) raw.data() + 8, (size_t) hl)); }
        catch (const std::exception& e) { throw std::runtime_error(bad + "header: " + e.what()); }
        if (!h.is_obj()) throw std::runtime_error(bad + "header is not an object");
        const size_t base = 8 + (size_t) hl;
        uint64_t hs = 1469598103934665603ull;
        for (uint8_t b : raw) { hs ^= b; hs *= 1099511628211ull; }
        // tensor bytes (F32 only)
        auto data = [&](const JV& t, size_t want, const std::string& nm) {
            if (t["dtype"].str_or("") != "F32") throw std::runtime_error(bad + nm + " is not F32");
            const JV& off = t["data_offsets"];
            if (!off.is_arr() || off.a.size() != 2) throw std::runtime_error(bad + nm + ": no data_offsets");
            const size_t o0 = (size_t) off.a[0].as_int(-1), o1 = (size_t) off.a[1].as_int(-1);
            if (o1 < o0 || base + o1 > raw.size() || o1 - o0 != want * 4) throw std::runtime_error(bad + nm + ": bad size or offsets");
            std::vector<float> v(want);
            std::memcpy(v.data(), raw.data() + base + o0, want * 4);
            return v;
        };
        steer_tab.assign((size_t) c.n_layer * 2, SteerSub{});
        int nw = 0;
        for (const auto& kv : h.o) {
            const std::string& nm = kv.first;
            if (nm == "__metadata__" || nm.size() < 3 || nm.compare(nm.size() - 2, 2, ".B") != 0) continue;
            const std::string w = nm.substr(0, nm.size() - 2);
            size_t lp = w.find("layers.");
            size_t ln = lp != std::string::npos ? lp + 7 : (w.compare(0, 4, "blk.") == 0 ? 4 : std::string::npos);
            if (ln == std::string::npos) throw std::runtime_error(bad + "no layer number in " + nm);
            const int l = std::atoi(w.c_str() + ln);
            if (l < 0 || l >= c.n_layer) throw std::runtime_error(bad + "layer out of range in " + nm);
            const std::string rest = w.substr(ln);
            const int sub = (rest.find("mlp") != std::string::npos || rest.find("ffn") != std::string::npos) ? 1 : 0;
            if (sub == 0 && rest.find("attn") == std::string::npos && rest.find("ssm_out") == std::string::npos)
                throw std::runtime_error(bad + "unknown writer " + nm);
            const JV& shp = kv.second["shape"];
            if (!shp.is_arr() || shp.a.size() != 2 || shp.a[0].as_int() != c.D) throw std::runtime_error(bad + nm + " must be [" + std::to_string(c.D) + ", k]");
            const int k = (int) shp.a[1].as_int();
            if (k < 1 || k > STEER_KMAX) throw std::runtime_error(bad + nm + ": rank " + std::to_string(k) + " (1.." + std::to_string(STEER_KMAX) + ")");
            const std::vector<float> B = data(kv.second, (size_t) c.D * k, nm);
            const JV* sj = h.get(w + ".s");
            if (!sj) throw std::runtime_error(bad + "no strength " + w + ".s");
            const float str = data(*sj, 1, w + ".s")[0];
            std::vector<float> rows((size_t) k * c.D);   // [D][k] -> [k][D]
            for (int i = 0; i < c.D; ++i) for (int j = 0; j < k; ++j) rows[(size_t) j * c.D + i] = B[(size_t) i * k + j];
            SteerSub& e = steer_tab[(size_t) l * 2 + sub];
            if (e.set && (e.k != k || e.s != str || e.B != rows))
                throw std::runtime_error(bad + "the writers of layer " + std::to_string(l) + (sub ? " (FFN)" : " (attention)") +
                                         " have different edits: not a projection of the sublayer output");
            e.B = std::move(rows); e.k = k; e.s = str; e.set = true;
            ++nw;
        }
        if (!nw) throw std::runtime_error(bad + "no edits (<writer>.B tensors)");
        if (c.D != 2048) throw std::runtime_error("steering needs D 2048");
        steer_h.assign((size_t) c.n_layer * 2, 0.f);
        int nsub = 0, l0 = c.n_layer, l1 = -1;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            s.steer_coef = dalloc<float>((size_t) c.n_layer * 2, s.bytes);
            for (int l = 0; l < c.n_layer; ++l)
                for (int sub = 0; sub < 2; ++sub) {
                    const SteerSub& e = steer_tab[(size_t) l * 2 + sub];
                    if (!e.set) continue;
                    Mixer& m = sub ? s.L[l].mf : s.L[l].ma;
                    m.sb = upload(e.B, s.bytes); m.sk = e.k; m.sa = s.steer_coef + (size_t) l * 2 + sub;
                    if (g == 0) { ++nsub; l0 = std::min(l0, l); l1 = std::max(l1, l); }
                }
        }
        steer_hash = hs; steer_file = path;
        if (o.verbose) std::fprintf(stderr, "[q4] steering: %d writers, %d sublayers in layers %d-%d from %s (scale 0 until set)\n", nw, nsub, l0, l1, path.c_str());
    }
    bool set_steer(float scale, std::string& err) {
        if (!std::isfinite(scale)) { err = "steer must be a finite number"; return false; }
        if (steer_tab.empty()) {
            if (scale == 0.f) return true;
            err = "this model has no steering file (--steer)"; return false;
        }
        if (scale == steer_scale) return true;
        for (size_t i = 0; i < steer_tab.size(); ++i) steer_h[i] = steer_tab[i].set ? steer_tab[i].s * scale : 0.f;
        for (int g = 0; g < NG; ++g) {   // stream-ordered: kernels already queued keep the old coefficients
            QCK(cudaSetDevice(sh[g].dev));
            QCK(cudaMemcpyAsync(sh[g].steer_coef, steer_h.data(), steer_h.size() * 4, cudaMemcpyHostToDevice, sh[g].st));
            QCK(cudaStreamSynchronize(sh[g].st));
        }
        steer_scale = scale;
        return true;
    }

    // one block (layer l of the current file) into Ls[g]: attention (attn slot ia) or Gated DeltaNet (state slot ir), MoE
    void load_layer(int l, Layer* const* Ls, bool recurrent, int ia, int ir) {
                const std::vector<Run> all_d = {{0, c.D}};
                std::vector<float> qn, kn, convw, dt, Aw, sn;
                if (!recurrent) { qn = read_f32(T(bn(l, "attn_q_norm.weight"))); kn = read_f32(T(bn(l, "attn_k_norm.weight"))); }
                else {
                    convw = read_f32(T(bn(l, "ssm_conv1d.weight")));
                    dt = read_f32(T(bn(l, "ssm_dt.bias")));
                    Aw = read_f32(T(bn(l, "ssm_a")));
                    sn = read_f32(T(bn(l, "ssm_norm.weight")));
                }
                // experts: whole tensors once, sliced per GPU
                const GgufTensor& tg = T(bn(l, "ffn_gate_exps.weight"));
                const GgufTensor& tu = T(bn(l, "ffn_up_exps.weight"));
                const GgufTensor& td = T(bn(l, "ffn_down_exps.weight"));
                if (tg.type != tu.type) throw std::runtime_error("gate / up expert types differ");
                const std::vector<uint8_t> rg = read_all(tg), ru = read_all(tu), rd = read_all(td);
                const GgufTensor& tsg = T(bn(l, "ffn_gate_shexp.weight"));
                const GgufTensor& tsu = T(bn(l, "ffn_up_shexp.weight"));
                const GgufTensor& tsd = T(bn(l, "ffn_down_shexp.weight"));
                if (tsg.type != tsu.type) throw std::runtime_error("shared gate / up types differ");
                const std::vector<uint8_t> rsg = read_all(tsg), rsu = read_all(tsu), rsd = read_all(tsd);
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    Layer& L = *Ls[g];
                    L.ma = load_mixer(s, bn(l, "hc_attn"), true);
                    L.mf = load_mixer(s, bn(l, "hc_ffn"), true);
                    if (!recurrent) {
                        L.attn_idx = ia;
                        L.q_norm = f32_dev(s, qn); L.k_norm = f32_dev(s, kn);
                        L.in[0] = load_mat(s, T(bn(l, "attn_q.weight")), {{(int64_t) g * nqh_l * 2 * c.hd, (int64_t) nqh_l * 2 * c.hd}}, all_d, nullptr, true);
                        L.in[1] = load_mat(s, T(bn(l, "attn_k.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d, nullptr, true);
                        L.in[2] = load_mat(s, T(bn(l, "attn_v.weight")), {{(int64_t) g * nkv_l * c.hd, (int64_t) nkv_l * c.hd}}, all_d);
                        L.nin = 3;
                        L.out = load_mat(s, T(bn(l, "attn_output.weight")), {{0, c.D}}, {{(int64_t) g * nqh_l * c.hd, (int64_t) nqh_l * c.hd}}, nullptr, true);
                        if (c.idx_nh > 0) {
                            L.iq = load_full(s, T(bn(l, "indexer.q_proj.weight")));
                            L.ik = load_full(s, T(bn(l, "indexer.k_proj.weight")));
                            L.iqn = f32_dev(s, read_f32(T(bn(l, "indexer.q_norm.weight"))));
                            L.ikn = f32_dev(s, read_f32(T(bn(l, "indexer.k_norm.weight"))));
                        }
                    } else {
                        L.rec_idx = ir;
                        const int rep = c.nvh / c.nkh;
                        std::vector<Run> vh_runs;
                        for (int t2 = 0; t2 < rep; ++t2) vh_runs.push_back({(int64_t) t2 * c.nkh + (int64_t) g * nkh_l, nkh_l});
                        // attn_qkv_gate rows: [q nkh x dk | k nkh x dk | v nvh x dk | z nvh x dk]
                        const int64_t KD = (int64_t) c.nkh * c.dk, VD = (int64_t) c.nvh * c.dk;
                        std::vector<Run> qkv_rows = {{(int64_t) g * nkh_l * c.dk, (int64_t) nkh_l * c.dk},
                                                     {KD + (int64_t) g * nkh_l * c.dk, (int64_t) nkh_l * c.dk}};
                        std::vector<Run> z_rows, v_cols, conv_rows = qkv_rows, ba_rows;
                        for (const Run& r : vh_runs) {
                            qkv_rows.push_back({2 * KD + r.start * c.dk, r.len * c.dk});
                            conv_rows.push_back({2 * KD + r.start * c.dk, r.len * c.dk});
                            z_rows.push_back({2 * KD + VD + r.start * c.dk, r.len * c.dk});
                            v_cols.push_back({r.start * c.dk, r.len * c.dk});
                        }
                        for (const Run& r : vh_runs) ba_rows.push_back(r);                         // beta
                        for (const Run& r : vh_runs) ba_rows.push_back({c.nvh + r.start, r.len});  // alpha
                        const GgufTensor& tq = T(bn(l, "attn_qkv_gate.weight"));
                        const std::vector<uint8_t> rq = read_all(tq);
                        L.in[0] = load_mat(s, tq, qkv_rows, all_d, &rq, true);
                        L.in[1] = load_mat(s, tq, z_rows, all_d, &rq, true);
                        L.in[2] = load_mat(s, T(bn(l, "ssm_beta_alpha.weight")), ba_rows, all_d);
                        L.nin = 3;
                        L.out = load_mat(s, T(bn(l, "ssm_out.weight")), {{0, c.D}}, v_cols, nullptr, true);
                        L.conv_w = f32_dev(s, select(convw, conv_rows, c.conv));
                        L.dt = f32_dev(s, select(dt, vh_runs, 1));
                        L.A = f32_dev(s, select(Aw, vh_runs, 1));
                        L.ssm_norm = f32_dev(s, sn);
                    }
                    // MoE
                    {   // router (E rows) and shared-expert gate (1 row) as one matrix: one GEMV launch per token
                        const GgufTensor& tr = T(bn(l, "ffn_gate_inp.weight"));
                        const GgufTensor& ts = T(bn(l, "ffn_gate_inp_shexp.weight"));
                        if (tr.type == ts.type && tr.ne[0] == ts.ne[0] && wfmt(tr.type) == q4k::WF_F32) {
                            std::vector<uint8_t> raw = read_all(tr);
                            const std::vector<uint8_t> rs = read_all(ts);
                            raw.insert(raw.end(), rs.begin(), rs.begin() + tr.row_bytes());
                            L.rsg.fmt = q4k::WF_F32; L.rsg.K = (int) tr.ne[0]; L.rsg.rows = (int) tr.rows() + 1; L.rsg.rb = tr.row_bytes();
                            L.rsg.p = upload(raw, s.bytes);
                            L.router = L.rsg; L.router.rows = (int) tr.rows();
                            L.shgate = L.rsg; L.shgate.p = L.rsg.p + tr.rows() * L.rsg.rb; L.shgate.rows = 1;
                        } else {
                            L.router = load_full(s, tr);
                            L.shgate = load_mat(s, ts, {{0, 1}}, all_d);
                        }
                    }
                    {
                        const int fg = wfmt(tg.type), fd = wfmt(td.type);
                        if (fg < 0 || fd < 0) throw std::runtime_error("unsupported expert type");
                        if (tg.type != tu.type || tsg.type != tsu.type) throw std::runtime_error("gate and up of " + tg.name + ": different formats");
                        const size_t erg = (size_t) c.F_exp * tg.row_bytes(), erd = (size_t) c.D * td.row_bytes();
                        std::vector<uint8_t> gu, dn;
                        for (int e = 0; e < c.n_expert; ++e) {
                            slice(rg.data() + e * erg, tg.row_bytes(), fg, {{(int64_t) g * F_l, F_l}}, all_d, gu);
                            slice(ru.data() + e * erg, tu.row_bytes(), fg, {{(int64_t) g * F_l, F_l}}, all_d, gu);
                            slice(rd.data() + e * erd, td.row_bytes(), fd, {{0, c.D}}, {{(int64_t) g * F_l, F_l}}, dn);
                        }
                        int fg2 = fg, fd2 = fd;
                        repack(fg2, gu, c.n_expert * 2 * F_l, c.D);
                        repack(fd2, dn, c.n_expert * c.D, F_l);
                        L.gu = upload(gu, s.bytes); L.gu_fmt = fg2; L.gu_rb = q4k::wf_row_bytes(fg2, c.D);
                        L.dn = upload(dn, s.bytes); L.dn_fmt = fd2; L.dn_rb = q4k::wf_row_bytes(fd2, F_l);
                        const int sfg = wfmt(tsg.type), sfd = wfmt(tsd.type);
                        if (sfg < 0 || sfd < 0) throw std::runtime_error("unsupported shared expert type");
                        std::vector<uint8_t> sgu, sdn;
                        slice(rsg.data(), tsg.row_bytes(), sfg, {{(int64_t) g * Fs_l, Fs_l}}, all_d, sgu);
                        slice(rsu.data(), tsu.row_bytes(), sfg, {{(int64_t) g * Fs_l, Fs_l}}, all_d, sgu);
                        slice(rsd.data(), tsd.row_bytes(), sfd, {{0, c.D}}, {{(int64_t) g * Fs_l, Fs_l}}, sdn);
                        int sfg2 = sfg, sfd2 = sfd;
                        repack(sfg2, sgu, 2 * Fs_l, c.D);
                        repack(sfd2, sdn, c.D, Fs_l);
                        L.sgu = upload(sgu, s.bytes); L.sgu_fmt = sfg2;
                        L.sdn = upload(sdn, s.bytes); L.sdn_fmt = sfd2;
                    }
                    if (l == c.ple_layer) {
                        s.ple_key = load_full(s, T(bn(l, "ple_key.weight")));
                        s.ple_val = load_full(s, T(bn(l, "ple_value.weight")));
                        s.ple_kn = f32_dev(s, read_f32(T(bn(l, "ple_norm_key.weight"))));
                        s.ple_qn = f32_dev(s, read_f32(T(bn(l, "ple_norm_query.weight"))));
                        s.ple_cn = f32_dev(s, read_f32(T(bn(l, "ple_norm_conv.weight"))));
                        s.ple_cw = f32_dev(s, read_f32(T(bn(l, "ple_conv1d.weight"))));   // [C][KW]
                    }
                }
    }

    void alloc_state() {
        const int NS = c.hc, D = c.D, HD = NS * D;
        const int nslot = c.n_used + 1;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            const size_t ctx = (size_t) o.max_ctx;
            s.kc = dalloc<uint8_t>((size_t) n_attn_all() * nkv_l * ctx * c.hd, s.bytes);
            s.vc = dalloc<uint8_t>((size_t) n_attn_all() * nkv_l * ctx * c.hd, s.bytes);
            s.ksc = dalloc<__half>((size_t) n_attn_all() * nkv_l * ctx * c.hd / 32, s.bytes);
            s.vsc = dalloc<__half>((size_t) n_attn_all() * nkv_l * ctx * c.hd / 32, s.bytes);
            // recurrent state in one buffer (a checkpoint is one copy): GDN conv history | GDN state | n-gram conv history |
            // indexer ring (raw keys of the incomplete block)
            s.stbuf = dalloc<float>(st_elems(), s.bytes);
            s.conv_hist = s.stbuf;
            s.ssm = s.conv_hist + (size_t) c.n_rec * 3 * C_l;
            if (c.ple_layer >= 0) s.ple_hist = s.ssm + (size_t) c.n_rec * nvh_l * c.dk * c.dk;
            s.hlast4 = s.ssm + (size_t) c.n_rec * nvh_l * c.dk * c.dk + (c.ple_layer >= 0 ? (size_t) (c.ple_kernel - 1) * c.ple_ngram * HD : 0);
            if (c.idx_nh > 0) s.ring = s.hlast4 + HD;
            for (int i = 0; i < o.max_checkpoints; ++i) s.ck.push_back(dalloc<float>(st_elems(), s.bytes));
            s.tail_dev = dalloc<int32_t>(2, s.bytes);
            s.R = dalloc<float>(HD, s.bytes); s.xn = dalloc<float>(HD, s.bytes); s.gate = dalloc<float>(HD, s.bytes);
            s.li = dalloc<float>(c.hc_lr + NS, s.bytes);
            s.LIP = dalloc<float>((size_t) 16 * VMAX * (c.hc_lr + NS), s.bytes);   // hc_down partials
            s.HACT = dalloc<float>((size_t) VMAX * c.hc_lr, s.bytes);            // activated low-rank rows (M > 4)
            s.amx_part = dalloc<float>(2 * q4k::AMAX_BLOCKS, s.bytes); s.amx_cnt = (unsigned*) dalloc<float>(1, s.bytes);
            QCK(cudaMemset(s.amx_cnt, 0, 4));
            s.mixed = dalloc<float>(D, s.bytes); s.part = dalloc<float>(D, s.bytes); s.out = dalloc<float>(D, s.bytes); s.x0 = dalloc<float>(D, s.bytes);
            s.qg = dalloc<float>((size_t) nqh_l * 2 * c.hd + nkv_l * c.hd, s.bytes); s.kk = s.qg + (size_t) nqh_l * 2 * c.hd;   // one GEMV writes both
            s.vv = dalloc<float>(nkv_l * c.hd, s.bytes); s.q = dalloc<float>(nqh_l * c.hd, s.bytes);
            s.att_out = dalloc<float>(nqh_l * c.hd, s.bytes);
            s.pm = dalloc<float>(nqh_l * qk::ATT_NSPLIT, s.bytes); s.pl = dalloc<float>(nqh_l * qk::ATT_NSPLIT, s.bytes);
            s.po = dalloc<float>((size_t) nqh_l * qk::ATT_NSPLIT * c.hd, s.bytes);
            s.qkv = dalloc<float>(C_l + Z_l, s.bytes); s.conv_out = dalloc<float>(C_l, s.bytes); s.z = s.qkv + C_l;   // one GEMV writes both
            s.ba = dalloc<float>(2 * nvh_l, s.bytes); s.gdn_out = dalloc<float>(Z_l, s.bytes);
            s.rlog = dalloc<float>(c.n_expert + 1, s.bytes); s.sgl = dalloc<float>(1, s.bytes); s.ew = dalloc<float>(c.n_used, s.bytes);
            s.sg = dalloc<float>(1, s.bytes); s.sel = dalloc<int>(c.n_used, s.bytes);
            s.egu = dalloc<float>((size_t) nslot * 2 * std::max(F_l, Fs_l), s.bytes);
            s.eh = dalloc<float>((size_t) nslot * std::max(F_l, Fs_l), s.bytes);
            s.ey = dalloc<float>((size_t) nslot * D, s.bytes);
            s.logits = dalloc<float>(V_l, s.bytes);
            s.am_val = dalloc<float>(1, s.bytes); s.am_idx = dalloc<int>(1, s.bytes);
            s.recv = dalloc<float>(2 * D, s.bytes); s.flag = dalloc<unsigned>(2, s.bytes); s.step_base = dalloc<unsigned>(1, s.bytes);
            s.tok = dalloc<int32_t>(1, s.bytes); s.pos = dalloc<int>(1, s.bytes); s.rdelta = dalloc<int>(1, s.bytes);
            if (c.rope_sec[0] > 0) s.rposA = dalloc<int>((size_t) 3 * ctx, s.bytes);   // M-RoPE positions of picture prompts
            if (c.idx_nh > 0) {
                s.iqv = dalloc<float>(c.idx_nh * 128 + 128, s.bytes); s.ikv = s.iqv + c.idx_nh * 128; s.iqn = dalloc<float>(c.idx_nh * 128, s.bytes);
                s.pooled = dalloc<__half>((size_t) n_attn_all() * (ctx / 4) * 128, s.bytes);
                s.score = dalloc<float>(ctx / 4 + 1, s.bytes);
                s.selh1 = dalloc<unsigned>((size_t) VMAX * 4096, s.bytes); s.selh2 = dalloc<unsigned>((size_t) VMAX * 4096, s.bytes);
                s.selh3 = dalloc<unsigned>((size_t) VMAX * 256, s.bytes); s.selcnt = dalloc<int>((size_t) VMAX * q4k::SEL_NB * 2, s.bytes);
                s.selthr = dalloc<unsigned>((size_t) VMAX * 4, s.bytes);
                s.keys = dalloc<int>((size_t) std::max<size_t>(c.idx_topk + 4, ctx), s.bytes); s.nkeys = dalloc<int>(1, s.bytes);
            }
            if (mtp) {
                s.mh_in = dalloc<float>(HD, s.bytes); s.mtok = dalloc<int32_t>(VMAX, s.bytes); s.st0 = dalloc<float>(st_elems(), s.bytes);
                s.RQKV = dalloc<float>((size_t) c.n_rec * VMAX * C_l, s.bytes); s.RCONV = dalloc<float>((size_t) c.n_rec * VMAX * C_l, s.bytes);
                s.RQN = dalloc<float>((size_t) c.n_rec * VMAX * nkh_l * c.dk, s.bytes); s.RKN = dalloc<float>((size_t) c.n_rec * VMAX * nkh_l * c.dk, s.bytes);
                s.RDB = dalloc<float>((size_t) c.n_rec * VMAX * nvh_l * 2, s.bytes);
                if (c.idx_nh > 0) s.RIK = dalloc<float>((size_t) c.n_attn * VMAX * 128, s.bytes);
                s.VL = dalloc<float>((size_t) VMAX * V_l, s.bytes); s.vam_val = dalloc<float>(VMAX, s.bytes); s.vam_idx = dalloc<int>(VMAX, s.bytes);
                s.tkv = dalloc<float>((size_t) tk_nch() * qk::TKQ_K, s.bytes); s.tki = dalloc<int>((size_t) tk_nch() * qk::TKQ_K, s.bytes);
            }
            if (c.ple_layer >= 0) {
                s.ple_emb = dalloc<float>(D, s.bytes);
                s.ple_k = dalloc<float>(HD, s.bytes); s.ple_v = dalloc<float>(D, s.bytes);
                s.ple_g = dalloc<float>(HD, s.bytes); s.ple_n = dalloc<float>(HD, s.bytes);
            }
        }
        // prefill buffers
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            const size_t M = (size_t) o.max_batch, k = (size_t) c.n_used;
            s.tok_m = dalloc<int32_t>(M, s.bytes);
            s.X = dalloc<float>(M * D, s.bytes); s.R4 = dalloc<float>(M * HD, s.bytes); s.XN4 = dalloc<float>(M * HD, s.bytes);
            s.LI = dalloc<float>(M * (c.hc_lr + NS), s.bytes); s.G4 = dalloc<float>(M * HD, s.bytes); s.MIX = dalloc<float>(M * D, s.bytes);
            s.P = dalloc<float>(M * D, s.bytes); s.OUT = dalloc<float>(M * D, s.bytes);
            s.RB[0] = dalloc<float>(M * D, s.bytes); s.RB[1] = dalloc<float>(M * D, s.bytes);
            s.QG = dalloc<float>(M * nqh_l * 2 * c.hd, s.bytes); s.KK = dalloc<float>(M * nkv_l * c.hd, s.bytes); s.VV = dalloc<float>(M * nkv_l * c.hd, s.bytes);
            s.Q = dalloc<float>(M * nqh_l * c.hd, s.bytes); s.Y = dalloc<float>(M * std::max(Z_l, nqh_l * c.hd), s.bytes);
            s.QKV = dalloc<float>(M * C_l, s.bytes); s.CONV = dalloc<float>(M * C_l, s.bytes); s.Z = dalloc<float>(M * Z_l, s.bytes);
            s.AL = dalloc<float>(M * nvh_l, s.bytes); s.BE = dalloc<float>(M * nvh_l, s.bytes);
            s.QN = dalloc<float>(M * nkh_l * c.dk, s.bytes); s.KN = dalloc<float>(M * nkh_l * c.dk, s.bytes); s.DB = dalloc<float>(M * nvh_l * 2, s.bytes);
            if (c.idx_nh > 0) {
                s.IQ = dalloc<float>(M * c.idx_nh * 128, s.bytes); s.IK = dalloc<float>(M * 128, s.bytes); s.IQN = dalloc<float>(M * c.idx_nh * 128, s.bytes);
                s.SCM = dalloc<float>((size_t) IG * (o.max_ctx / 4 + 1), s.bytes);
                s.KEYS = dalloc<int>((size_t) IG * (c.idx_topk + 4), s.bytes); s.NK = dalloc<int>(IG, s.bytes);
                s.VPM = dalloc<float>((size_t) IG * nqh_l * qk::ATT_NSPLIT, s.bytes); s.VPL = dalloc<float>((size_t) IG * nqh_l * qk::ATT_NSPLIT, s.bytes);
                s.VPO = dalloc<float>((size_t) IG * nqh_l * qk::ATT_NSPLIT * c.hd, s.bytes);
            }
            s.RL = dalloc<float>(M * c.n_expert, s.bytes); s.SGL = dalloc<float>(M, s.bytes); s.EW = dalloc<float>(M * k, s.bytes);
            s.SGM = dalloc<float>(M, s.bytes); s.SEL = dalloc<int>(M * k, s.bytes);
            s.cnt = dalloc<int>(c.n_expert, s.bytes); s.off = dalloc<int>(c.n_expert + 1, s.bytes); s.cur = dalloc<int>(c.n_expert, s.bytes);
            s.list = dalloc<int>(M * k, s.bytes); s.ntiles = dalloc<int>(1, s.bytes); s.tiles = dalloc<int2>(M * k / GBM + c.n_expert + 1, s.bytes);
            s.ntiles32 = dalloc<int>(1, s.bytes); s.tiles32 = dalloc<int2>(c.n_expert + 1, s.bytes);
            s.GU = dalloc<float>(M * k * 2 * F_l, s.bytes); s.H = dalloc<float>(M * k * F_l, s.bytes); s.YE = dalloc<float>(M * k * D, s.bytes);
            s.GUS = dalloc<float>(M * 2 * Fs_l, s.bytes); s.HS = dalloc<float>(M * Fs_l, s.bytes); s.YS = dalloc<float>(M * D, s.bytes);
            if (c.ple_layer >= 0) {
                s.PE = dalloc<float>(M * D, s.bytes); s.PK = dalloc<float>(M * HD, s.bytes); s.PV = dalloc<float>(M * D, s.bytes);
                s.PG = dalloc<float>(M * HD, s.bytes); s.PN = dalloc<float>(M * HD, s.bytes);
            }
            split_cap = (size_t) 8 * M * 512;
            s.SPL = dalloc<float>(split_cap, s.bytes);
            QCK(cudaStreamCreateWithFlags(&s.cst, cudaStreamNonBlocking));
            QCK(cudaStreamCreateWithFlags(&s.sx, cudaStreamNonBlocking));
            QCK(cudaEventCreateWithFlags(&s.ev_fork, cudaEventDisableTiming)); QCK(cudaEventCreateWithFlags(&s.ev_join, cudaEventDisableTiming));
            QCK(cudaEventCreateWithFlags(&s.ev_comp, cudaEventDisableTiming)); QCK(cudaEventCreateWithFlags(&s.ev_copy, cudaEventDisableTiming));
            for (int h = 0; h < 2; ++h) { QCK(cudaEventCreateWithFlags(&s.ev_hc[h], cudaEventDisableTiming)); QCK(cudaEventCreateWithFlags(&s.ev_hy[h], cudaEventDisableTiming)); }
        }
        QCK(cudaMallocHost(&h_ple_m, (size_t) o.max_batch * c.D * 4));
        ck_pos.assign(o.max_checkpoints, -1);
        ck_tail.assign(o.max_checkpoints, {kNoTok, kNoTok});
        if (o.park_bytes) { QCK(cudaHostAlloc((void**) &park_mem, o.park_bytes, cudaHostAllocPortable)); park_cap = o.park_bytes; }
        QCK(cudaMallocHost(&h_logits, (size_t) c.vocab * 4));
        QCK(cudaMallocHost(&h_am, 16));
        if (mtp) QCK(cudaMallocHost(&h_tk, (size_t) NG * tk_nch() * qk::TKQ_K * 8));
        QCK(cudaMallocHost(&h_ple, (size_t) c.D * 4));
        toks.assign(o.max_ctx, kNoTok);
    }

    // ---------------------------------------------------------------- forward pieces
    // routed experts (slots 0 .. nsel - 1, W by sel) + the shared expert (slot nsel, Wx): one launch when the formats
    // match, else one per format over the same slot layout
    // (the shared launch runs on the side stream sx, concurrently: the two write different slots)
    void gv_moe(Shard& s, q4k::GV a, int fmt_routed, int fmt_shared) {
        if (fmt_routed == fmt_shared) { a.fmt_ = fmt_routed; gv(s, a); return; }
        q4k::GV r = a; r.fmt_ = fmt_routed; r.slot0 = 0; r.nsl = a.nsel;
        q4k::GV x = a; x.fmt_ = fmt_shared; x.slot0 = a.nsel; x.nsl = a.nslot - a.nsel;
        QCK(cudaEventRecord(s.ev_fork, s.st));
        QCK(cudaStreamWaitEvent(s.sx, s.ev_fork, 0));
        std::swap(s.st, s.sx);   // the launch helpers use s.st
        try { gv(s, x); } catch (...) { std::swap(s.st, s.sx); throw; }
        std::swap(s.st, s.sx);
        gv(s, r);
        QCK(cudaEventRecord(s.ev_join, s.sx));
        QCK(cudaStreamWaitEvent(s.st, s.ev_join, 0));
    }
    static int gv_slots(const q4k::GV& a) { return a.nsl ? a.nsl : a.nslot - a.slot0; }   // slots a launch covers
    template <int F> void gv_launch(Shard& s, const q4k::GV& a, int bx) {
        q4k::k_gv<F><<<dim3(bx, gv_slots(a), a.M), 256, (size_t) a.K * 4, s.st>>>(a);
    }
    // repacked formats: k_gq with MT rows of x (MT > 1: dense, a.M <= MT; ks K parts with partials at a.y + part zs)
    template <int F, int MT, int LPR, int NCL> void gq_go(Shard& s, const q4k::GV& a, int ks, size_t zs) {
        constexpr int RW = 32 / LPR;
        const int kp = a.K / ks;
        const size_t smem = (size_t) MT * kp * 4 + (F == q4k::WF_Q4R ? (size_t) MT * (kp / 32) * 2 * 4 : 0);
        // Q4R rows of K >= 1024: 512-thread blocks (the staged x serves 16 warps; ~12 % faster), else 256
        constexpr bool big = F == q4k::WF_Q4R && LPR == 32;
        constexpr int NT = big ? 512 : 256;
        const int per = (a.rows + (NT / 32) * RW - 1) / ((NT / 32) * RW);
        // blocks per (slot, part): fill the GPU once; MT == 1 launches a.M tokens in z (fewer, longer blocks amortise the staging)
        const int bx = std::max(1, std::min(per, gq_cap * 256 / NT / std::max(1, a.nslot * ks * (MT == 1 ? gq_mdiv(a.M) : 1))));
        if (ks > 1 && (a.slot0 || a.nsl)) throw std::runtime_error("k_gq: a slot range with a K split");
        q4k::k_gq<F, MT, LPR, NCL, NT><<<dim3(bx, ks > 1 ? ks : gv_slots(a), MT == 1 ? a.M : 1), NT, smem, s.st>>>(a, ks, zs);
    }
    int gq_cap = std::getenv("Q4_GQ_CAP") ? std::atoi(std::getenv("Q4_GQ_CAP")) : 112;
    const int gq_mdivx = std::getenv("Q4_GQ_MDIV") ? std::atoi(std::getenv("Q4_GQ_MDIV")) : 2;   // 0: blocks per slot ignore M
    int gq_mdiv(int M) const { return gq_mdivx ? std::max(1, M / gq_mdivx) : 1; }
    template <int F, int MT> void gq_mt(Shard& s, const q4k::GV& a, int ks, size_t zs) {
        const int nch = a.K / ks / 32;
        if (nch == 8) gq_go<F, MT, 8, 1>(s, a, ks, zs);
        else if (nch == 16) gq_go<F, MT, 16, 1>(s, a, ks, zs);
        else if (nch == 32) gq_go<F, MT, 32, 1>(s, a, ks, zs);
        else if (nch == 64) gq_go<F, MT, 32, 2>(s, a, ks, zs);
        else if (nch == 128) gq_go<F, MT, 32, 4>(s, a, ks, zs);
        else throw std::runtime_error("k_gq: unsupported K " + std::to_string(a.K));
    }
    template <int F> void gq_f(Shard& s, const q4k::GV& a, int MT, int ks, size_t zs) {
        switch (MT) {
            case 1: gq_mt<F, 1>(s, a, ks, zs); break;
            case 2: gq_mt<F, 2>(s, a, ks, zs); break;
            case 3: gq_mt<F, 3>(s, a, ks, zs); break;
            case 4: gq_mt<F, 4>(s, a, ks, zs); break;
            default: gq_mt<F, 8>(s, a, ks, zs); break;
        }
    }
    void gq(Shard& s, const q4k::GV& a, int MT = 1, int ks = 1, size_t zs = 0) {
        if (a.xform == 1) throw std::runtime_error("k_gq: no hyper-connection staging");
        if (a.fmt_ == q4k::WF_Q4R) gq_f<q4k::WF_Q4R>(s, a, MT, ks, zs); else gq_f<q4k::WF_P3>(s, a, MT, ks, zs);
    }
    int emb_type = GT_Q4_K;   // token embedding format: Q4_K, IQ4_NL or Q8_0
    void embed(Shard& s, const int32_t* tok, float* x, const float* img, int M) {
        if (emb_type == GT_IQ4_NL) q4k::k_embed<20><<<M, 256, 0, s.st>>>(s.embed, tok, c.D, x, img, M);
        else if (emb_type == GT_Q8_0) q4k::k_embed<8><<<M, 256, 0, s.st>>>(s.embed, tok, c.D, x, img, M);
        else q4k::k_embed<12><<<M, 256, 0, s.st>>>(s.embed, tok, c.D, x, img, M);
    }
    void gv(Shard& s, const q4k::GV& a) {
        if (a.fmt_ == q4k::WF_Q4R || a.fmt_ == q4k::WF_P3) { gq(s, a); return; }
        const int bx = std::max(1, std::min((a.rows + 7) / 8, 448 / std::max(1, a.nslot)));
        switch (a.fmt_) {
            case q4k::WF_Q4K: gv_launch<q4k::WF_Q4K>(s, a, bx); break;
            case q4k::WF_Q5K: gv_launch<q4k::WF_Q5K>(s, a, bx); break;
            case q4k::WF_Q6K: gv_launch<q4k::WF_Q6K>(s, a, bx); break;
            case q4k::WF_Q8_0: gv_launch<q4k::WF_Q8_0>(s, a, bx); break;
            case q4k::WF_Q8R: gv_launch<q4k::WF_Q8R>(s, a, bx); break;
            case q4k::WF_BF16: gv_launch<q4k::WF_BF16>(s, a, bx); break;
            default: gv_launch<q4k::WF_F32>(s, a, bx); break;
        }
    }
    // y = [A; B] x in one launch (same format and K; y holds A's rows then B's): two matrices sharing an input
    void mv2(Shard& s, const WMat& A, const WMat& B, const float* x, float* y) {
        if (A.fmt != B.fmt || A.K != B.K) { mv(s, A, x, y); mv(s, B, x, y + A.rows); return; }
        q4k::GV a{};
        a.W = nullptr; a.Wx = A.p; a.xboff = (size_t) (B.p - A.p); a.nsel = 0; a.nslot = 1;   // xboff wraps when B precedes A
        a.rows = A.rows + B.rows; a.rows_a = A.rows; a.K = A.K; a.x = x; a.y = y; a.M = 1; a.fmt_ = A.fmt;
        gv(s, a);
    }
    // y = W x (one matrix)
    void mv(Shard& s, const WMat& W, const float* x, float* y) {
        q4k::GV a{};
        a.W = nullptr; a.Wx = W.p; a.nsel = 0; a.nslot = 1;
        a.rows = W.rows; a.rows_a = W.rows; a.K = W.K; a.x = x; a.y = y; a.M = 1; a.fmt_ = W.fmt;
        gv(s, a);
    }
    // logits = head . x (one row), and Y[m] = head . X[m] (M <= VMAX rows, row stride ldx)
    void head_mv(Shard& s, const float* x, float* y) {
        if (!s.h3A) { mv(s, s.head, x, y); return; }
        qk::QGemv a{};
        a.x = x; a.K = c.D; a.ksplit = 1; a.nseg = 1; a.start[0] = 0; a.start[1] = V_l;
        a.s[0] = qk::QSeg{s.h3A, s.h3B, s.h3S, s.h3D, nullptr, y, V_l, 0, nullptr, nullptr};
        const int ncl = (c.D / 32 + 31) / 32;
        if (ncl == 2) qk::k_qgemv<2, 0><<<112, 256, (size_t) c.D * 4, s.st>>>(a);
        else if (ncl == 4) qk::k_qgemv<4, 0><<<112, 256, (size_t) c.D * 4, s.st>>>(a);
        else throw std::runtime_error("head_mv: unsupported D");
    }
    void head_mm(Shard& s, const float* X, int ldx, float* Y, int M) {
        if (!s.h3A) { mm(s, s.head, X, ldx, Y, V_l, M); return; }
        if (M > 8) { head_mm(s, X, ldx, Y, 8); head_mm(s, X + (size_t) 8 * ldx, ldx, Y + (size_t) 8 * V_l, M - 8); return; }
        const int ks = c.D / 512, nb = std::max(ks, (220 / ks) * ks);
        qk::VGemv a{};
        a.x = X; a.ldx = ldx; a.K = c.D; a.ksplit = ks; a.M = M; a.Yp = s.Yp; a.nseg = 1; a.start[0] = 0; a.start[1] = V_l;
        a.s[0] = qk::QSeg{s.h3A, s.h3B, s.h3S, s.h3D, nullptr, nullptr, V_l, 0, nullptr, nullptr};
        if (M <= 1) qk::k_vgemv<0, 1, 2><<<nb, 256, 0, s.st>>>(a);
        else if (M <= 2) qk::k_vgemv<0, 2, 2><<<nb, 256, 0, s.st>>>(a);
        else if (M <= 4) qk::k_vgemv<0, 4, 2><<<nb, 256, 0, s.st>>>(a);
        else qk::k_vgemv<0, 8, 1><<<nb, 256, 0, s.st>>>(a);
        qk::VSum vs{};
        vs.y[0] = Y; vs.start[0] = 0; vs.start[1] = V_l; vs.nseg = 1; vs.total = V_l; vs.M = M; vs.ksplit = ks; vs.Yp = s.Yp;
        qk::k_vsum<<<(V_l * M + 255) / 256, 256, 0, s.st>>>(vs);
    }
    // indexer key lists of M tokens at *pos + m (scores at score + m sstride): multi-block top-k when deep (Q4_SEL1: always
    // the one-block kernel)
    bool sel1 = std::getenv("Q4_SEL1") != nullptr;
    void idx_select(Shard& s, const float* score, int sstride, int* keys, int kstride, int* nkeys, int M, int topp) {
        if (sel1 || !deep) { q4k::k_idx_select<<<M, 1024, 0, s.st>>>(score, s.pos, topp, keys, nkeys, sstride, kstride, 0); return; }
        q4k::SelArgs a{score, s.pos, topp, keys, nkeys, sstride, kstride, 0, s.selh1, s.selh2, s.selh3, s.selcnt, s.selthr};
        const dim3 g(q4k::SEL_NB, M);
        q4k::k_sel_hist<1><<<g, 256, 0, s.st>>>(a);
        q4k::k_sel_hist<2><<<g, 256, 0, s.st>>>(a);
        q4k::k_sel_hist<3><<<g, 256, 0, s.st>>>(a);
        q4k::k_sel_count<<<g, 256, 0, s.st>>>(a);
        q4k::k_sel_write<<<g, 256, 0, s.st>>>(a);
    }
    // argmax of the local vocab slice (one launch, AMAX_BLOCKS blocks)
    void argmax(Shard& s, const float* x, int idx_off, float* val, int* idx) {
        q4k::k_argmax2<<<q4k::AMAX_BLOCKS, 256, 0, s.st>>>(x, V_l, idx_off, val, idx, s.amx_part, s.amx_cnt);
    }
    void allreduce(int g, int n, float* out) {
        Shard& s = sh[g];
        Shard& p = sh[1 - g];
        ArArgs a{s.part, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, n, out};
        k_ar<<<1, 1024, 0, s.st>>>(a);
    }
    // fused one-token steps (k_ar_post, k_hc_upmix, the MoE activation in the down GEMV's staging): D 2048, 4 streams,
    // low rank 256, BF16 up matrices. Bitwise the same results as the separate kernels.
    bool fuse = false;
    // fused path: the mixer's down projection (N1 = 260 rows over K = 8192: 33 row blocks underfill the GPU) with K split
    // in lip_nsp parts; the partials LIP [nsp][M][N1] are summed by their consumers (k_hc_upmix, the combines)
    int lip_nsp = 0, lip_sp = 0;
    void hc_down(Shard& s, const Mixer& m, const float* xn, int M) {
        const int N1 = m.down.rows, K = m.down.K;
        lip_nsp = M <= 6 ? 4 : M <= 8 ? 8 : 16; lip_sp = M * N1;   // staged rows <= 32 KB
        q4k::GVM g{m.down.p, m.down.rb, N1, K, xn, K, s.LIP, N1, M, lip_nsp, (size_t) lip_sp};
        if (m.down.fmt == q4k::WF_Q8_0) { if (M == 1) gvx_launch<q4k::WF_Q8_0, 1>(s, g); else gvx_m<q4k::WF_Q8_0>(s, g); }
        else if (M == 1) gvx_launch<q4k::WF_BF16, 1>(s, g); else gvx_m<q4k::WF_BF16>(s, g);
    }
    // all-reduce of the sublayer output (nslot partial rows of D at part) + combine with mixer m's injection; with
    // gamma also the next mixer's norm into s.xn
    // m: the mixer whose injection combines this output (its steering applies; null: none)
    void post(int g, const float* part, int nslot, const float* gamma, const Mixer* m = nullptr) {
        Shard& s = sh[g];
        Shard& p = sh[1 - g];
        const bool st = m && m->sb;
        if (fuse) {
            ArPostArgs a{part, nslot, p.recv, s.recv, p.flag, s.flag, s.step_base, ar_idx, c.D, s.out, s.R, s.LIP, c.hc_lr, lip_nsp, lip_sp,
                         1.f / (float) c.hc, gamma, s.xn, c.eps};
            if (st) { a.sb = m->sb; a.sk = m->sk; a.coef = m->sa; k_ar_post<true><<<1, 1024, 0, s.st>>>(a); }
            else k_ar_post<false><<<1, 1024, 0, s.st>>>(a);
            return;
        }
        if (nslot > 1) q4k::k_slot_sum<<<(c.D + 255) / 256, 256, 0, s.st>>>(part, s.part, c.D, nslot, 1);
        allreduce(g, c.D, s.out);
        if (st) k_steer<<<1, 256, 0, s.st>>>(s.out, m->sb, m->sk, m->sa);
        hc_post(s);
    }
    // hyper-connection pre-mix: s.xn (normed streams; already there when normed), s.li (lo | inject), s.mixed
    void hc_pre(Shard& s, const Mixer& m, bool normed = false) {
        const int NS = c.hc, D = c.D;
        if (!normed) q4k::k_hc_norm<<<dim3(1, c.hc), 256, 0, s.st>>>(s.R, m.norm, s.xn, D, NS, c.eps);
        hc_pre_rest(s, m);
    }
    void hc_pre_rest(Shard& s, const Mixer& m) {
        const int NS = c.hc, D = c.D;
        if (fuse) {
            hc_down(s, m, s.xn, 1);
            if (m.up.fmt == q4k::WF_Q8_0) q4k::k_hc_upmix<1, true><<<256, 256, 0, s.st>>>(m.up.p, s.LIP, 0, lip_nsp, lip_sp, 1.f / (float) NS, s.xn, s.mixed, D, NS, 1);
            else q4k::k_hc_upmix<1><<<256, 256, 0, s.st>>>(m.up.p, s.LIP, 0, lip_nsp, lip_sp, 1.f / (float) NS, s.xn, s.mixed, D, NS, 1);
            return;
        }
        mv(s, m.down, s.xn, s.li);
        const int per = c.hc_lr + (m.inject ? NS : 0);
        q4k::k_hc_lo<<<(per + 255) / 256, 256, 0, s.st>>>(s.li, c.hc_lr, per, NS, 1, m.inject);
        mv(s, m.up, s.li, s.gate);
        q4k::k_hc_mix<<<(D + 255) / 256, 256, 0, s.st>>>(s.xn, s.gate, s.mixed, D, NS, 1, 1);
    }
    void hc_post(Shard& s) {
        const int NS = c.hc, D = c.D;
        q4k::k_hc_combine<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.R, s.out, s.li, c.hc_lr, c.hc_lr + NS, D, NS, 1);
    }
    void mixer_layer(Shard& s, Layer& L, float theta_scale) {
        if (L.attn_idx >= 0) {
            mv2(s, L.in[0], L.in[1], s.mixed, s.qg); mv(s, L.in[2], s.mixed, s.vv);
            if (&s == &sh[0]) { dbg_v("Qcur_full", s.qg, 512); dbg_v("Kcur", s.kk, 256); dbg_v("Vcur", s.vv, 256); }
            const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
            qk::AttPrepArgs pa{s.qg, s.kk, s.vv, L.q_norm, L.k_norm, s.q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.pos,
                               nqh_l, nkv_l, c.hd, c.n_rot, theta_scale, c.eps, o.max_ctx};
            pa.rdelta = s.rdelta;
            qk::k_att_prep<<<nqh_l + nkv_l, 256, 0, s.st>>>(pa);
            qk::AttArgs aa{s.q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.pm, s.pl, s.po, s.pos, nqh_l, nkv_l, o.max_ctx,
                           1.f / sqrtf((float) c.hd)};
            if (c.idx_nh > 0 && !dense_only) {
                // indexer (replicated on both GPUs): which keys this token attends to
                mv2(s, L.iq, L.ik, s.mixed, s.iqv);
                q4k::IdxPrepArgs ia{s.iqv, s.ikv, L.iqn, L.ikn, s.iqn, s.ring + (size_t) L.attn_idx * 4 * 128,
                                    s.pooled + (size_t) L.attn_idx * (o.max_ctx / 4) * 128, s.pos, s.rdelta, c.idx_nh, c.n_rot, theta_scale, c.eps};
                q4k::k_idx_prep<<<1, 512, 0, s.st>>>(ia);
                const int topp = c.idx_topk / c.idx_kp;
                q4k::k_idx_score<<<112, 256, 0, s.st>>>(s.iqn, s.pooled + (size_t) L.attn_idx * (o.max_ctx / 4) * 128, s.pos, s.score, c.idx_nh, topp, 0, 0);
                idx_select(s, s.score, 0, s.keys, 0, s.nkeys, 1, topp);
                aa.keys = s.keys; aa.nkeys = s.nkeys;
            }
            const int G = nqh_l / nkv_l;
            if (G == 8) qk::k_att<8><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            else if (G == 4) qk::k_att<4><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            else if (G == 6) qk::k_att<6><<<dim3(nkv_l, qk::ATT_NSPLIT), 128, 0, s.st>>>(aa);
            else throw std::runtime_error("unsupported GQA group");
            if (&s == &sh[0]) dbg_v("Qcur", s.q, 256);
            qk::k_att_merge<<<nqh_l, 256, 0, s.st>>>(s.pm, s.pl, s.po, s.qg, s.att_out);
            if (&s == &sh[0]) dbg_v("attn_gated", s.att_out, 256);
            mv(s, L.out, s.att_out, s.part);
        } else {
            mv2(s, L.in[0], L.in[1], s.mixed, s.qkv); mv(s, L.in[2], s.mixed, s.ba);
            float* hist = s.conv_hist + (size_t) L.rec_idx * 3 * C_l;
            qk::k_gdn_conv<<<(C_l + 255) / 256, 256, 0, s.st>>>(s.qkv, hist, L.conv_w, s.conv_out, C_l);
            qk::GdnArgs ga{s.conv_out, s.z, s.ba + nvh_l, s.ba, L.dt, L.A, L.ssm_norm, s.ssm + (size_t) L.rec_idx * nvh_l * c.dk * c.dk,
                           s.gdn_out, nkh_l, nvh_l, c.eps};
            ga.sig_gate = 1;
            qk::k_gdn_step<<<nvh_l, 512, 0, s.st>>>(ga);
            mv(s, L.out, s.gdn_out, s.part);
        }
    }
    bool route_w_only = std::getenv("Q4_ROUTE_W") != nullptr;
    void moe(Shard& s, Layer& L) {
        const int D = c.D, k = c.n_used, nslot = k + 1;
        const float* sgl = s.sgl;
        if (L.rsg.p) { mv(s, L.rsg, s.mixed, s.rlog); sgl = s.rlog + c.n_expert; }   // router logits | shared gate logit
        else { mv(s, L.router, s.mixed, s.rlog); mv(s, L.shgate, s.mixed, s.sgl); }
        if (c.n_expert == 256 && k <= 16 && !route_w_only) q4k::k_route_t<<<1, 32, 0, s.st>>>(s.rlog, c.n_expert, k, s.sel, s.ew, sgl, s.sg, c.n_expert + 1);
        else q4k::k_route_w<<<1, 32, 0, s.st>>>(s.rlog, c.n_expert, k, s.sel, s.ew, sgl, s.sg);
        q4k::GV a{};
        a.W = L.gu; a.mstride = (size_t) 2 * F_l * L.gu_rb; a.Wx = L.sgu; a.sel = s.sel; a.nsel = k; a.nslot = nslot;
        a.rows = 2 * F_l; a.rows_a = 2 * F_l; a.K = D; a.x = s.mixed; a.xs_slot = 0; a.y = s.egu; a.M = 1;
        gv_moe(s, a, L.gu_fmt, L.sgu_fmt);
        q4k::GV d{};
        d.W = L.dn; d.mstride = (size_t) D * L.dn_rb; d.Wx = L.sdn; d.sel = s.sel; d.nsel = k; d.nslot = nslot;
        d.rows = D; d.rows_a = D; d.K = F_l; d.x = s.eh; d.xs_slot = F_l; d.y = s.ey; d.M = 1;
        if (fuse) { d.xform = 2; d.x = s.egu; d.xw = s.ew; d.xsg = s.sg; }   // activation in the staging
        else q4k::k_moe_act<<<(nslot * F_l + 255) / 256, 256, 0, s.st>>>(s.egu, s.eh, F_l, k, nslot, s.ew, s.sg, 1);
        gv_moe(s, d, L.dn_fmt, L.sdn_fmt);
        // the slot sum (into s.part) happens in post(..., s.ey, nslot, ...)
    }
    void ple_block(Shard& s) {
        const int NS = c.hc, D = c.D;
        mv(s, s.ple_key, s.ple_emb, s.ple_k);
        mv(s, s.ple_val, s.ple_emb, s.ple_v);
        q4k::k_ple_gate<<<1, 1024, 0, s.st>>>(s.ple_k, s.ple_v, s.R, s.ple_kn, s.ple_qn, s.ple_cn, s.ple_g, s.ple_n, D, NS, c.eps);
        q4k::k_ple_conv<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.ple_n, s.ple_g, s.ple_hist, s.ple_cw, s.R, NS * D, c.ple_kernel, c.ple_ngram, 1);
    }
    void enqueue_token() {
        const int NS = c.hc, D = c.D;
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            qk::k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            embed(s, s.tok, s.x0, nullptr, 1);
            q4k::k_hc_init<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.x0, s.R, D, NS, 1);
        }
        dbg("model.input_embed", sh[0].x0, D);
        if (c.ple_layer >= 0) dbg("ple_embd", sh[0].ple_emb, D);
        ar_idx = 0;
        bool normed = false;   // s.xn already holds the next mixer's normed streams (fused post)
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                if (l == c.ple_layer) { ple_block(s); if (g == 0) dbg("ple_out", s.R, NS * D); }
                hc_pre(s, s.L[l].ma, normed);
                if (g == 0) dbg("hc_mixed_a-" + std::to_string(l), s.mixed, D);
                mixer_layer(s, s.L[l], theta_scale);
            }
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); post(g, sh[g].part, 1, fuse ? sh[g].L[l].mf.norm : nullptr, &sh[g].L[l].ma); }
            normed = fuse;
            dbg("mixer_out-" + std::to_string(l), sh[0].out, D);
            dbg("hc_combine_a-" + std::to_string(l), sh[0].R, NS * D);
            ++ar_idx;
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                hc_pre(s, s.L[l].mf, normed);
                if (g == 0) dbg("hc_mixed_f-" + std::to_string(l), s.mixed, D);
                moe(s, s.L[l]);
                if (g == 0 && l < 2) { dbg_i("topk-" + std::to_string(l), s.sel, c.n_used); dbg("moe_w-" + std::to_string(l), s.ew, c.n_used); dbg("router-" + std::to_string(l), s.rlog, c.n_expert); }
            }
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                const float* gn = !fuse ? nullptr : l + 1 == c.n_layer ? s.mh.norm : l + 1 == c.ple_layer ? nullptr : s.L[l + 1].ma.norm;
                post(g, s.ey, c.n_used + 1, gn, &s.L[l].mf);
                normed = gn != nullptr;
            }
            dbg("ffn_out-" + std::to_string(l), sh[0].out, D);
            dbg("l_last-" + std::to_string(l), sh[0].R, NS * D);
            ++ar_idx;
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            hc_pre(s, s.mh, normed);
            if (g == 0) dbg("result_norm", s.mixed, D);
            head_mv(s, s.mixed, s.logits);
            argmax(s, s.logits, g * V_l, s.am_val, s.am_idx);
            if (mtp) mtp_catch_dec(s);
        }
    }
    bool gvm_off = std::getenv("Q4_NO_GVM") != nullptr;
    // k_gvx for M = MM rows: 256 threads for 2 rows; 512 above (the staged rows limit blocks per SM, more warps share them)
    template <int F, int MM> void gvx_launch(Shard& s, const q4k::GVM& g) {
        const int z = g.ksplit > 1 ? g.ksplit : 1;
        const size_t smem = (size_t) MM * (g.K / z) * 4;
        if (MM <= 2) q4k::k_gvx<F, MM, 256><<<dim3(std::min((g.rows + 7) / 8, 168), z), 256, smem, s.st>>>(g);
        else q4k::k_gvx<F, MM, 512><<<dim3(std::min((g.rows + 15) / 16, 112), z), 512, smem, s.st>>>(g);
    }
    template <int F> void gvx_m(Shard& s, const q4k::GVM& g) {
        switch (g.M) {
            case 2: gvx_launch<F, 2>(s, g); break;
            case 3: gvx_launch<F, 3>(s, g); break;
            case 4: gvx_launch<F, 4>(s, g); break;
            case 5: gvx_launch<F, 5>(s, g); break;
            case 6: gvx_launch<F, 6>(s, g); break;
            case 7: gvx_launch<F, 7>(s, g); break;
            case 8: gvx_launch<F, 8>(s, g); break;
            case 9: case 10: case 11: case 12: gvx_launch<F, 12>(s, g); break;
            default: gvx_launch<F, 16>(s, g); break;
        }
    }
    // ---------------------------------------------------------------- MTP
    // y rows (ldy) = W rows [r0, r0 + N) . x rows (ldx), M rows: GEMV kernel for a few rows, tiled GEMM otherwise
    void mm(Shard& s, const WMat& W, const float* X, int ldx, float* Y, int ldy, int M, int r0 = 0, int N = -1) {
        if (N < 0) N = W.rows - r0;
        if (M > VMAX) { gemm(s, W, X, ldx, Y, ldy, M, r0, N); return; }
        if (M > 8 && (W.fmt == q4k::WF_Q4R || W.fmt == q4k::WF_P3)) {   // verify rows past 8: two passes of k_gq
            mm(s, W, X, ldx, Y, ldy, 8, r0, N);
            mm(s, W, X + (size_t) 8 * ldx, ldx, Y + (size_t) 8 * ldy, ldy, M - 8, r0, N);
            return;
        }
        if (M > 1 && (W.fmt == q4k::WF_Q4R || W.fmt == q4k::WF_P3)) {
            q4k::GV a{};
            a.Wx = W.p + (size_t) r0 * W.rb; a.nsel = 0; a.nslot = 1; a.rows = N; a.rows_a = N; a.K = W.K;
            a.x = X; a.xs_m = ldx; a.y = Y; a.ys_m = ldy; a.M = M; a.fmt_ = W.fmt;
            const int MT = M <= 4 ? M : 8;
            int ks = 1;
            while ((size_t) MT * (W.K / ks) * 4 > 40 * 1024 && (W.K / ks) % 512 == 0) ks *= 2;
            if (ks > 1) {
                if ((size_t) ks * M * ldy > split_cap) throw std::runtime_error("mm: split buffer too small");
                a.y = s.SPL; gq(s, a, MT, ks, (size_t) M * ldy);
                q4k::k_sum_splits<<<(M * N + 255) / 256, 256, 0, s.st>>>(s.SPL, Y, M, N, ldy, ks, (size_t) M * ldy);
            } else gq(s, a, MT);
            return;
        }
        if (M > 1 && !gvm_off) {
            q4k::GVM g{W.p + (size_t) r0 * W.rb, W.rb, N, W.K, X, ldx, Y, ldy, M, 1, 0};
            // split K: staged rows <= 48 KB; long K over few rows (hyper-connection down: 260 x 8192). Not for short K: the
            // partial-sum kernel costs more than it saves
            int ks = 1;
            auto can = [&](int k2) { return W.K % (k2 * 256) == 0 && (size_t) k2 * M * ldy <= split_cap; };
            while ((size_t) M * (W.K / ks) * 4 > 48 * 1024 && can(ks * 2)) ks *= 2;
            while (ks < 8 && can(ks * 2) && (N + 7) / 8 * ks < 168 && W.K / (ks * 2) >= 2048) ks *= 2;
            if ((size_t) M * (W.K / ks) * 4 > 48 * 1024) throw std::runtime_error("mm: K too long for the staged rows");
            if (ks > 1) { g.ksplit = ks; g.zstride = (size_t) M * ldy; g.y = s.SPL; }
            switch (W.fmt) {
                case q4k::WF_Q4K: gvx_m<q4k::WF_Q4K>(s, g); break;
                case q4k::WF_Q5K: gvx_m<q4k::WF_Q5K>(s, g); break;
                case q4k::WF_Q6K: gvx_m<q4k::WF_Q6K>(s, g); break;
                case q4k::WF_Q8_0: gvx_m<q4k::WF_Q8_0>(s, g); break;
                case q4k::WF_Q8R: gvx_m<q4k::WF_Q8R>(s, g); break;
                case q4k::WF_BF16: gvx_m<q4k::WF_BF16>(s, g); break;
                default: gvx_m<q4k::WF_F32>(s, g); break;
            }
            if (ks > 1) q4k::k_sum_splits<<<(M * N + 255) / 256, 256, 0, s.st>>>(s.SPL, Y, M, N, ldy, ks, g.zstride);
            return;
        }
        q4k::GV a{};
        a.Wx = W.p + (size_t) r0 * W.rb; a.nsel = 0; a.nslot = 1;
        a.rows = N; a.rows_a = N; a.K = W.K; a.x = X; a.xs_m = ldx; a.y = Y; a.ys_m = ldy; a.M = M; a.fmt_ = W.fmt;
        gv(s, a);
    }
    // MTP KV of the decoded token: pair (h_{pos-1} = hlast4, token x0) at *pos; then hlast4 = R (inside the decode graph)
    void mtp_catch_dec(Shard& s) {
        const int NS = c.hc, D = c.D;
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        q4k::k_mtp_hn<<<dim3(1, NS), 256, 0, s.st>>>(s.hlast4, nullptr, s.mhn, s.XN4, D, NS, c.eps);
        q4k::k_rows_rms<<<1, 256, 0, s.st>>>(s.x0, s.men, s.MIX, D, c.eps);
        QCK(cudaMemcpyAsync(s.hlast4, s.R, (size_t) NS * D * 4, cudaMemcpyDeviceToDevice, s.st));
        mm(s, s.meh_e, s.MIX, D, s.P, D, 1);
        mm(s, s.meh_h, s.XN4, D, s.G4, D, NS);
        q4k::k_mtp_res<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.P, s.G4, s.R4, D, NS, 1);
        q4k::k_hc_norm<<<dim3(1, c.hc), 256, 0, s.st>>>(s.R4, s.ML.ma.norm, s.xn, D, NS, c.eps);
        hc_pre_rest(s, s.ML.ma);
        Layer& L = s.ML;
        mv(s, L.in[1], s.mixed, s.kk); mv(s, L.in[2], s.mixed, s.vv);
        const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
        qk::AttPrepArgs pa{nullptr, s.kk, s.vv, nullptr, L.k_norm, nullptr, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.pos,
                           0, nkv_l, c.hd, c.n_rot, theta_scale, c.eps, o.max_ctx};
        pa.rdelta = s.rdelta;
        qk::k_att_prep<<<nkv_l, 256, 0, s.st>>>(pa);
        if (c.idx_nh > 0) {
            mv(s, L.ik, s.mixed, s.ikv);
            q4k::IdxPrepArgs ia{nullptr, s.ikv, nullptr, L.ikn, nullptr, s.ring + (size_t) L.attn_idx * 4 * 128,
                                s.pooled + (size_t) L.attn_idx * (o.max_ctx / 4) * 128, s.pos, s.rdelta, 0, c.n_rot, theta_scale, c.eps};
            q4k::k_idx_prep<<<1, 512, 0, s.st>>>(ia);
        }
    }
    // MTP KV of n rows at pos0 + m: pairs (h_{q-1}, x_q), h from hlast4 then the forward's residual rows R4, x_q embeddings
    // in X; hlast4 = R4 row n - 1 (R4 is overwritten)
    void mtp_catch_m(Shard& s, int n, int pos0) {
        const int NS = c.hc, D = c.D;
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        q4k::k_mtp_hn<<<dim3(n, NS), 256, 0, s.st>>>(s.hlast4, s.R4, s.mhn, s.XN4, D, NS, c.eps);
        QCK(cudaMemcpyAsync(s.hlast4, s.R4 + (size_t) (n - 1) * NS * D, (size_t) NS * D * 4, cudaMemcpyDeviceToDevice, s.st));
        q4k::k_rows_rms<<<n, 256, 0, s.st>>>(s.X, s.men, s.MIX, D, c.eps);
        mm(s, s.meh_e, s.MIX, D, s.P, D, n);
        mm(s, s.meh_h, s.XN4, D, s.G4, D, n * NS);
        q4k::k_mtp_res<<<(n * NS * D + 255) / 256, 256, 0, s.st>>>(s.P, s.G4, s.R4, D, NS, n);
        hc_pre_m(s, s.ML.ma, n, false, true);
        Layer& L = s.ML;
        mm(s, L.in[1], s.MIX, D, s.KK, nkv_l * c.hd, n);
        mm(s, L.in[2], s.MIX, D, s.VV, nkv_l * c.hd, n);
        const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
        qk::AttPrepMArgs pa{nullptr, s.KK, s.VV, nullptr, L.k_norm, nullptr, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, pos0, 0, nkv_l,
                            c.hd, c.n_rot, theta_scale, c.eps, o.max_ctx};
        pa.rdelta = s.rdelta;
        if (chunk_rpos) { pa.rpos = s.rposA + (size_t) 3 * pos0; pa.rsec = rsec_packed(); }
        qk::k_att_prep_m<<<dim3(n, nkv_l), 256, 0, s.st>>>(pa);
        if (c.idx_nh > 0) {
            mm(s, L.ik, s.MIX, D, s.IK, 128, n);
            const int npool = (pos0 + n) / 4 - pos0 / 4;
            float* ring = s.ring + (size_t) L.attn_idx * 4 * 128;
            if (npool > 0)
                q4k::k_idx_pool_m<<<npool, 128, 0, s.st>>>(s.IK, ring, L.ikn, s.pooled + (size_t) L.attn_idx * (o.max_ctx / 4) * 128, pos0, n, s.rdelta,
                                                           c.n_rot, theta_scale, c.eps, nullptr, chunk_rpos ? s.rposA : nullptr, rsec_packed());
            q4k::k_idx_ring_m<<<1, 128, 0, s.st>>>(s.IK, ring, pos0, n);
        }
    }
    // one draft step (graph body): token *mtok at *pos after h = mh_in; mh_in = the step's residual; argmax / candidates
    void enqueue_draft(bool topk) {
        const int NS = c.hc, D = c.D;
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            qk::k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            embed(s, s.mtok, s.x0, nullptr, 1);
            q4k::k_mtp_hn<<<dim3(1, NS), 256, 0, s.st>>>(s.mh_in, nullptr, s.mhn, s.xn, D, NS, c.eps);
            q4k::k_rows_rms<<<1, 256, 0, s.st>>>(s.x0, s.men, s.mixed, D, c.eps);
            mm(s, s.meh_e, s.mixed, D, s.out, D, 1);
            mm(s, s.meh_h, s.xn, D, s.gate, D, NS);
            q4k::k_mtp_res<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.out, s.gate, s.R, D, NS, 1);
            hc_pre(s, s.ML.ma);
            mixer_layer(s, s.ML, theta_scale);
        }
        ar_idx = 0;
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); post(g, sh[g].part, 1, fuse ? sh[g].ML.mf.norm : nullptr); }
        ++ar_idx;
        for (int g = 0; g < NG; ++g) { Shard& s = sh[g]; QCK(cudaSetDevice(s.dev)); hc_pre(s, s.ML.mf, fuse); moe(s, s.ML); }
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); post(g, sh[g].ey, c.n_used + 1, fuse ? sh[g].mhh.norm : nullptr); }
        ++ar_idx;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.mh_in, s.R, (size_t) NS * D * 4, cudaMemcpyDeviceToDevice, s.st));
            hc_pre(s, s.mhh, fuse);
            head_mv(s, s.mixed, s.logits);
            if (topk) qk::k_topk_chunk<<<tk_nch(), 256, 0, s.st>>>(s.logits, V_l, g * V_l, s.tkv, s.tki);
            else argmax(s, s.logits, g * V_l, s.am_val, s.am_idx);
        }
    }
    // graph-captured verify of M <= VMAX rows at *pos (decode kernels with M rows): tok_m, pos, PE uploaded before launch
    void mixer_v(Shard& s, Layer& L, int M) {
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        const int D = c.D;
        if (L.attn_idx >= 0) {
            mm(s, L.in[0], s.MIX, D, s.QG, nqh_l * 2 * c.hd, M);
            mm(s, L.in[1], s.MIX, D, s.KK, nkv_l * c.hd, M);
            mm(s, L.in[2], s.MIX, D, s.VV, nkv_l * c.hd, M);
            const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
            qk::AttPrepMArgs pa{s.QG, s.KK, s.VV, L.q_norm, L.k_norm, s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, 0, nqh_l, nkv_l,
                                c.hd, c.n_rot, theta_scale, c.eps, o.max_ctx};
            pa.rdelta = s.rdelta; pa.pos_dev = s.pos;
            qk::k_att_prep_m<<<dim3(M, nqh_l + nkv_l), 256, 0, s.st>>>(pa);
            qk::AttArgs aa{s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.VPM, s.VPL, s.VPO, s.pos, nqh_l, nkv_l, o.max_ctx,
                           1.f / sqrtf((float) c.hd)};
            if (c.idx_nh > 0) {
                const size_t pl_off = (size_t) L.attn_idx * (o.max_ctx / 4) * 128;
                float* ring = s.ring + (size_t) L.attn_idx * 4 * 128;
                mm(s, L.iq, s.MIX, D, s.IQ, c.idx_nh * 128, M);
                mm(s, L.ik, s.MIX, D, s.IK, 128, M);
                QCK(cudaMemcpyAsync(s.RIK + (size_t) L.attn_idx * VMAX * 128, s.IK, (size_t) M * 128 * 4, cudaMemcpyDeviceToDevice, s.st));
                q4k::k_idx_q_m<<<M, 512, 0, s.st>>>(s.IQ, L.iqn, s.IQN, c.idx_nh, 0, s.rdelta, c.n_rot, theta_scale, c.eps, s.pos);
                q4k::k_idx_pool_m<<<M / 4 + 1, 128, 0, s.st>>>(s.IK, ring, L.ikn, s.pooled + pl_off, 0, M, s.rdelta, c.n_rot, theta_scale, c.eps, s.pos);
                q4k::k_idx_ring_m<<<1, 128, 0, s.st>>>(s.IK, ring, 0, M, s.pos);
                const int topp = c.idx_topk / c.idx_kp, sstride = o.max_ctx / 4 + 1, kstride = c.idx_topk + 4;
                q4k::k_idx_score<<<dim3(112, M), 256, 0, s.st>>>(s.IQN, s.pooled + pl_off, s.pos, s.SCM, c.idx_nh, topp, c.idx_nh * 128, sstride, 0);
                idx_select(s, s.SCM, sstride, s.KEYS, kstride, s.NK, M, topp);
                aa.keys = s.KEYS; aa.nkeys = s.NK; aa.kstride = kstride;
            }
            const int G = nqh_l / nkv_l;
            const dim3 ag(nkv_l, qk::ATT_NSPLIT, M);
            if (G == 8) qk::k_att<8><<<ag, 128, 0, s.st>>>(aa);
            else if (G == 4) qk::k_att<4><<<ag, 128, 0, s.st>>>(aa);
            else qk::k_att<6><<<ag, 128, 0, s.st>>>(aa);
            qk::k_att_merge<<<dim3(nqh_l, M), 256, 0, s.st>>>(s.VPM, s.VPL, s.VPO, s.QG, s.Y);
            mm(s, L.out, s.Y, nqh_l * c.hd, s.P, D, M);
        } else {
            const int ri = L.rec_idx;
            float* QKV = s.RQKV + (size_t) ri * VMAX * C_l; float* CONV = s.RCONV + (size_t) ri * VMAX * C_l;
            float* QN = s.RQN + (size_t) ri * VMAX * nkh_l * c.dk; float* KN = s.RKN + (size_t) ri * VMAX * nkh_l * c.dk;
            float* DB = s.RDB + (size_t) ri * VMAX * nvh_l * 2;
            mm(s, L.in[0], s.MIX, D, QKV, C_l, M);
            mm(s, L.in[1], s.MIX, D, s.Z, Z_l, M);
            mm(s, L.in[2], s.MIX, D, s.BE, nvh_l, M, 0, nvh_l);
            mm(s, L.in[2], s.MIX, D, s.AL, nvh_l, M, nvh_l, nvh_l);
            float* hist = s.conv_hist + (size_t) ri * 3 * C_l;
            qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(QKV, hist, L.conv_w, CONV, C_l, M);
            qk::GdnPrepArgs gp{CONV, s.AL, s.BE, L.dt, L.A, QN, KN, (float2*) DB, nkh_l, nvh_l, C_l, c.eps};
            qk::k_gdn_prep_m<<<dim3(M, nkh_l), 128, 0, s.st>>>(gp);
            qk::GdnScan2Args g2{QN, KN, (const float2*) DB, CONV, s.ssm + (size_t) ri * nvh_l * c.dk * c.dk, s.Y, nkh_l, nvh_l, C_l, M, 0, nullptr};
            qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
            qk::k_gdn_out_m<<<dim3(M, nvh_l), 128, 0, s.st>>>(s.Y, s.Z, L.ssm_norm, s.Y, nvh_l, c.eps, 1);
            mm(s, L.out, s.Y, Z_l, s.P, D, M);
        }
    }
    void moe_v(Shard& s, Layer& L, int M) {
        const int D = c.D, k = c.n_used, nslot = k + 1;
        if (L.rsg.p && c.n_expert == 256 && k <= 16) {   // router | shared gate in one GEMV (row stride E + 1)
            mm(s, L.rsg, s.MIX, D, s.RL, c.n_expert + 1, M);
            q4k::k_route_t<<<M, 32, 0, s.st>>>(s.RL, c.n_expert, k, s.SEL, s.EW, s.RL + c.n_expert, s.SGM, c.n_expert + 1);
        } else {
            mm(s, L.router, s.MIX, D, s.RL, c.n_expert, M);
            mm(s, L.shgate, s.MIX, D, s.SGL, 1, M);
            q4k::k_route_w<<<M, 32, 0, s.st>>>(s.RL, c.n_expert, k, s.SEL, s.EW, s.SGL, s.SGM);
        }
        q4k::GV a{};
        a.W = L.gu; a.mstride = (size_t) 2 * F_l * L.gu_rb; a.Wx = L.sgu; a.sel = s.SEL; a.nsel = k; a.nslot = nslot;
        a.rows = 2 * F_l; a.rows_a = 2 * F_l; a.K = D; a.x = s.MIX; a.xs_slot = 0; a.xs_m = D; a.y = s.GU; a.ys_m = nslot * 2 * F_l; a.M = M;
        gv_moe(s, a, L.gu_fmt, L.sgu_fmt);
        if (!fuse) q4k::k_moe_act<<<(M * nslot * F_l + 255) / 256, 256, 0, s.st>>>(s.GU, s.H, F_l, k, nslot, s.EW, s.SGM, M);
        q4k::GV d{};
        d.W = L.dn; d.mstride = (size_t) D * L.dn_rb; d.Wx = L.sdn; d.sel = s.SEL; d.nsel = k; d.nslot = nslot;
        d.rows = D; d.rows_a = D; d.K = F_l; d.x = s.H; d.xs_slot = F_l; d.xs_m = nslot * F_l; d.y = s.YE; d.ys_m = nslot * D; d.M = M;
        if (fuse) { d.xform = 2; d.x = s.GU; d.xw = s.EW; d.xsg = s.SGM; }
        gv_moe(s, d, L.dn_fmt, L.sdn_fmt);
        q4k::k_slot_sum<<<(M * D + 255) / 256, 256, 0, s.st>>>(s.YE, s.P, D, nslot, M);
    }
    void ar_v(int M) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            ArArgs a{s.P, p.RB[0], s.RB[0], p.flag, s.flag, s.step_base, ar_idx, M * c.D, s.OUT};
            k_ar<<<1, 1024, 0, s.st>>>(a);
        }
        ++ar_idx;
    }
    void enqueue_verify(int M) {
        const int NS = c.hc, D = c.D;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            qk::k_step_begin<<<1, 32, 0, s.st>>>(s.step_base);
            embed(s, s.tok_m, s.X, img_rows, M);
            q4k::k_hc_init<<<(M * NS * D + 255) / 256, 256, 0, s.st>>>(s.X, s.R4, D, NS, M);
        }
        ar_idx = 0;
        bool normed = false;
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                if (l == c.ple_layer) {
                    normed = false;
                    mm(s, s.ple_key, s.PE, D, s.PK, NS * D, M);
                    mm(s, s.ple_val, s.PE, D, s.PV, D, M);
                    q4k::k_ple_gate<<<M, 1024, 0, s.st>>>(s.PK, s.PV, s.R4, s.ple_kn, s.ple_qn, s.ple_cn, s.PG, s.PN, D, NS, c.eps);
                    q4k::k_ple_conv<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.PN, s.PG, s.ple_hist, s.ple_cw, s.R4, NS * D, c.ple_kernel, c.ple_ngram, M);
                }
                hc_pre_m(s, s.L[l].ma, M, normed, true);
                mixer_v(s, s.L[l], M);
            }
            ar_v(M);
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                if (fuse) hc_combine_norm(s, s.L[l].ma, M, s.L[l].mf.norm);
                else hc_post_m(s, s.L[l].ma, M);
                hc_pre_m(s, s.L[l].mf, M, fuse, true);
                moe_v(s, s.L[l], M);
            }
            ar_v(M);
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                const float* gn = l + 1 == c.n_layer ? s.mh.norm : l + 1 == c.ple_layer ? nullptr : s.L[l + 1].ma.norm;
                if (fuse) hc_combine_norm(s, s.L[l].mf, M, gn);
                else hc_post_m(s, s.L[l].mf, M);
                normed = fuse && gn;
            }
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            hc_pre_m(s, s.mh, M, normed, true);
            head_mm(s, s.MIX, c.D, s.VL, M);
            for (int m = 0; m < M; ++m) argmax(s, s.VL + (size_t) m * V_l, g * V_l, s.vam_val + m, s.vam_idx + m);
        }
    }
    cudaGraphExec_t vexec_[2][VMAX + 1][NG] = {};
    void verify_launch(const int32_t* tk, int M, int pos) {
        for (int i = 0; i < M; ++i) toks[pos + i] = tk[i];
        if (c.ple_layer >= 0) {
            std::vector<int32_t> rows((size_t) M * c.ple_heads);
            for (int i = 0; i < M; ++i) ple_rows(tk[i], pos + i, rows.data() + (size_t) i * c.ple_heads);
            ple_prefetch(rows.data(), (int) rows.size());
            for (int i = 0; i < M; ++i) ple_gather(tk[i], pos + i, h_ple_m + (size_t) i * c.D, true);
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.tok_m, tk, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.pos, &pos, 4, cudaMemcpyHostToDevice, s.st));
            if (c.ple_layer >= 0) QCK(cudaMemcpyAsync(s.PE, h_ple_m, (size_t) M * c.D * 4, cudaMemcpyHostToDevice, s.st));
        }
        if (!o.graphs) { deep = pos + M > DEEP_POS; enqueue_verify(M); return; }
        deep = pos + M > DEEP_POS;
        cudaGraphExec_t* ge = vexec_[deep][M];
        if (!ge[0]) capture(ge, [&] { enqueue_verify(M); });
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaGraphLaunch(ge[g], sh[g].st)); }
    }
    // capture body's launches on both GPUs into ge[0..NG). On failure (out of memory, typically) nothing is left behind:
    // every stream leaves capture mode, ge is all null and the error state is cleared, so the eager path still works
    // (a stream stuck in capture made the next all-reduce wait forever).
    template <class F> void capture(cudaGraphExec_t* ge, F body) {
        sync_all();
        try {
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamBeginCapture(sh[g].st, cudaStreamCaptureModeRelaxed)); }
            graph_capturing = true;
            body();
            graph_capturing = false;
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev));
                cudaGraph_t gr;
                QCK(cudaStreamEndCapture(sh[g].st, &gr));
                const cudaError_t e = cudaGraphInstantiate(&ge[g], gr, 0);
                cudaGraphDestroy(gr);
                QCK(e);
            }
        } catch (...) {
            graph_capturing = false;
            for (int g = 0; g < NG; ++g) {
                cudaSetDevice(sh[g].dev);
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(sh[g].st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                    cudaGraph_t gr = nullptr;
                    cudaStreamEndCapture(sh[g].st, &gr);
                    if (gr) cudaGraphDestroy(gr);
                }
                if (ge[g]) { cudaGraphExecDestroy(ge[g]); ge[g] = nullptr; }
                cudaGetLastError();
            }
            throw;
        }
    }
    // after a failed warm-up: the draft / verify graphs go (their memory is what the eager decode needs)
    void drop_spec_graphs() {
        for (int g = 0; g < NG; ++g) {
            cudaSetDevice(sh[g].dev);
            for (auto& d : mexec_) for (auto& t : d) if (t[g]) { cudaGraphExecDestroy(t[g]); t[g] = nullptr; }
            for (auto& d : vexec_) for (auto& m : d) if (m[g]) { cudaGraphExecDestroy(m[g]); m[g] = nullptr; }
        }
    }
    // all draft / verify graphs up front (the first rounds then cost what later ones do)
    void prepare_spec() {
        if (!mtp || !o.graphs) return;
        const bool d0 = deep;
        for (int dp = 0; dp < 2; ++dp) {
            deep = dp;
            for (int t = 0; t < 2; ++t) if (!mexec_[dp][t][0]) capture(mexec_[dp][t], [&] { enqueue_draft(t == 1); });
            for (int m = 2; m <= VMAX; ++m) if (!vexec_[dp][m][0]) capture(vexec_[dp][m], [&] { enqueue_verify(m); });
        }
        deep = d0;
    }
    void snapshot() {
        if (snap_valid) return;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.st0, s.stbuf, st_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        snap_valid = true;
    }
    void draft_launch(int32_t t, int q, bool topk) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.mtok, &t, 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.pos, &q, 4, cudaMemcpyHostToDevice, s.st));
        }
        deep = q >= DEEP_POS;
        cudaGraphExec_t* ge = mexec_[deep][topk ? 1 : 0];
        if (!ge[0]) capture(ge, [&] { enqueue_draft(topk); });
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaGraphLaunch(ge[g], sh[g].st)); }
    }
    void draft_begin() {   // step 0 of a round: state saved, h = the target's last residual
        snapshot();
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.mh_in, s.hlast4, (size_t) c.hc * c.D * 4, cudaMemcpyDeviceToDevice, s.st));
        }
    }
    int32_t read_argmax() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_am + 2 * g, s.am_val, 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_am + 2 * g + 1, s.am_idx, 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        float v0, v1; int i0, i1;
        std::memcpy(&v0, h_am, 4); std::memcpy(&i0, h_am + 1, 4); std::memcpy(&v1, h_am + 2, 4); std::memcpy(&i1, h_am + 3, 4);
        return v1 > v0 ? i1 : i0;
    }
    void draft(int32_t anchor, int pos, int nd, int32_t* drafts) {
        draft_begin();
        int32_t t = anchor;
        for (int i = 0; i < nd; ++i) { draft_launch(t, pos + i, false); t = drafts[i] = read_argmax(); }
    }
    void draft_topk(int32_t t, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out) {
        if (i == 0) draft_begin();
        draft_launch(t, pos + i, true);
        const size_t nc = (size_t) tk_nch() * qk::TKQ_K;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_tk + 2 * nc * g, s.tkv, nc * 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_tk + 2 * nc * g + nc, s.tki, nc * 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        out.clear();
        for (int g = 0; g < NG; ++g) {
            const float* v = h_tk + 2 * nc * g; const int32_t* id = (const int32_t*) (h_tk + 2 * nc * g + nc);
            for (size_t j = 0; j < nc; ++j) if (v[j] > -1e38f) out.emplace_back(v[j], id[j]);
        }
        k = std::min<int>(k, (int) out.size());
        std::partial_sort(out.begin(), out.begin() + k, out.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        out.resize(k);
    }
    // verify: M tokens at [pos, pos + M) through the model (prefill path, per-layer rows kept); argmax / logits of every row
    std::vector<float> vlog_host;
    void verify_fwd(const int32_t* tk, int M, int pos, float* logits, int32_t* argmax) {
        snapshot();
        verify_launch(tk, M, pos);
        std::vector<float> vv(NG * VMAX); std::vector<int> vi(NG * VMAX);
        if (logits) vlog_host.resize((size_t) NG * M * V_l);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(vv.data() + g * VMAX, s.vam_val, M * 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(vi.data() + g * VMAX, s.vam_idx, M * 4, cudaMemcpyDeviceToHost, s.st));
            if (logits) QCK(cudaMemcpyAsync(vlog_host.data() + (size_t) g * M * V_l, s.VL, (size_t) M * V_l * 4, cudaMemcpyDeviceToHost, s.st));
        }
        sync_all();
        for (int m = 0; m < M; ++m) argmax[m] = vv[VMAX + m] > vv[m] ? vi[VMAX + m] : vi[m];
        if (logits)
            for (int m = 0; m < M; ++m)
                for (int g = 0; g < NG; ++g)
                    std::memcpy(logits + (size_t) m * c.vocab + (size_t) g * V_l, vlog_host.data() + ((size_t) g * M + m) * V_l, (size_t) V_l * 4);
        v_pos = pos; v_M = M;
        last_am = argmax[M - 1];
    }
    // keep the first n verified tokens: recurrent state = state before the round + replay of n rows; MTP caught up
    void commit_n(int n) {
        const int NS = c.hc, D = c.D;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            if (n < v_M) {
                QCK(cudaMemcpyAsync(s.stbuf, s.st0, st_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
                for (int l = 0; l < c.n_layer; ++l) {
                    const Layer& L = s.L[l];
                    if (L.rec_idx >= 0) {
                        const int ri = L.rec_idx;
                        float* hist = s.conv_hist + (size_t) ri * 3 * C_l;
                        qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(s.RQKV + (size_t) ri * VMAX * C_l, hist, L.conv_w, s.CONV, C_l, n);
                        qk::GdnScan2Args g2{s.RQN + (size_t) ri * VMAX * nkh_l * c.dk, s.RKN + (size_t) ri * VMAX * nkh_l * c.dk,
                                            (const float2*) (s.RDB + (size_t) ri * VMAX * nvh_l * 2), s.RCONV + (size_t) ri * VMAX * C_l,
                                            s.ssm + (size_t) ri * nvh_l * c.dk * c.dk, s.Y, nkh_l, nvh_l, C_l, n, 0, nullptr};
                        qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
                    } else if (c.idx_nh > 0) {
                        q4k::k_idx_ring_rows<<<1, 128, 0, s.st>>>(s.RIK + (size_t) L.attn_idx * VMAX * 128, s.ring + (size_t) L.attn_idx * 4 * 128, v_pos, n);
                    }
                }
                if (c.ple_layer >= 0)
                    q4k::k_ple_conv<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.PN, s.PG, s.ple_hist, s.ple_cw, s.G4, NS * D, c.ple_kernel, c.ple_ngram, n);
            } else if (c.idx_nh > 0) {
                // all kept: only the MTP ring (written by the draft steps) goes back
                float* r = s.ring + (size_t) c.n_attn * 4 * 128;
                QCK(cudaMemcpyAsync(r, s.st0 + (r - s.stbuf), 4 * 128 * 4, cudaMemcpyDeviceToDevice, s.st));
            }
            mtp_catch_m(s, n, v_pos);
        }
        snap_valid = false; v_M = 0;
    }


    // ---------------------------------------------------------------- n-gram rows (host)
    void ple_rows(int32_t tok, int pos, int32_t* rows) const {
        const int n_gram = c.ple_ngram;
        int64_t ctx[8];
        ctx[0] = tok < 0 ? c.ple_img : tok;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const int p = pos - s;
            int64_t t = -1;
            if (!cut && p >= 0 && toks[p] != kNoTok) { t = toks[p]; if (t < 0) t = c.ple_img; }
            cut = cut || t < 0 || t == c.ple_eos;
            ctx[s] = cut ? c.ple_eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
            for (int gq = 0; gq < c.ple_per; ++gq) {
                const int h = (n - 2) * c.ple_per + gq;
                rows[h] = (int32_t) (mixed % c.ple_vocab[h] + c.ple_off[h]);
            }
        }
    }
    // start the reads of the rows (asynchronous readahead), so a gather waits for the slowest read, not their sum
    void ple_prefetch(const int32_t* rows, int n) {
        for (int i = 0; i < n; ++i) {
            const size_t off = (size_t) (ple_tab - map) + (size_t) rows[i] * ple_rb;
            const size_t a0 = off & ~(size_t) 4095, a1 = (off + ple_rb + 4095) & ~(size_t) 4095;
            madvise((void*) (map + a0), a1 - a0, MADV_WILLNEED);
        }
    }
    // n-gram rows of M prompt tokens into out [M][D] on several host threads (the table is a page-cache mapping: the
    // readahead and the faults of one thread left ~55 ms per 2048 tokens, exposed when the caller syncs every chunk)
    const int ple_threads = std::getenv("Q4_PLE_THREADS") ? std::max(1, std::atoi(std::getenv("Q4_PLE_THREADS"))) : 8;
    void ple_fill(const int32_t* tokens, int M, int pos0, float* out) {
        const int T = std::max(1, std::min(ple_threads, M / 32));
        auto work = [&](int t) {
            const int i0 = (int) ((long) M * t / T), i1 = (int) ((long) M * (t + 1) / T);
            std::vector<int32_t> rows((size_t) (i1 - i0) * c.ple_heads);
            for (int i = i0; i < i1; ++i) ple_rows(tokens[i], pos0 + i, rows.data() + (size_t) (i - i0) * c.ple_heads);
            ple_prefetch(rows.data(), (int) rows.size());
            for (int i = i0; i < i1; ++i) ple_gather(tokens[i], pos0 + i, out + (size_t) i * c.D, true);
        };
        if (T == 1) { work(0); return; }
        std::vector<std::thread> th;
        for (int t = 1; t < T; ++t) th.emplace_back(work, t);
        work(0);
        for (auto& x : th) x.join();
    }
    void ple_gather(int32_t tok, int pos, float* out, bool prefetched = false) {
        int32_t rows[64];
        ple_rows(tok, pos, rows);
        if (!prefetched) ple_prefetch(rows, c.ple_heads);
        const int W = c.ple_dim;
        for (int h = 0; h < c.ple_heads; ++h) {
            const uint8_t* r = ple_tab + (size_t) rows[h] * ple_rb;
            float* o = out + (size_t) h * W;
            if (ple_type == GT_Q5_0) {
                for (int b = 0; b < W / 32; ++b) {
                    const uint8_t* B = r + b * 22;
                    uint16_t dh; std::memcpy(&dh, B, 2);
                    uint32_t qh; std::memcpy(&qh, B + 2, 4);
                    const float d = h2f(dh);
                    for (int j = 0; j < 16; ++j) {
                        const int lo = (B[6 + j] & 15) | (((qh >> j) & 1) << 4);
                        const int hi = (B[6 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
                        o[b * 32 + j] = d * (float) (lo - 16);
                        o[b * 32 + j + 16] = d * (float) (hi - 16);
                    }
                }
            } else if (ple_type == GT_IQ4_NL) {
                static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
                for (int b = 0; b < W / 32; ++b) {
                    const uint8_t* B = r + b * 18;
                    uint16_t dh; std::memcpy(&dh, B, 2);
                    const float d = h2f(dh);
                    for (int j = 0; j < 16; ++j) { o[b * 32 + j] = d * (float) kv[B[2 + j] & 15]; o[b * 32 + j + 16] = d * (float) kv[B[2 + j] >> 4]; }
                }
            } else if (ple_type == GT_Q8_0) {
                for (int b = 0; b < W / 32; ++b) {
                    const uint8_t* B = r + b * 34;
                    uint16_t dh; std::memcpy(&dh, B, 2);
                    const float d = h2f(dh);
                    for (int j = 0; j < 32; ++j) o[b * 32 + j] = d * (float) (int8_t) B[2 + j];
                }
            } else {
                for (int j = 0; j < W; ++j) { uint16_t hv; std::memcpy(&hv, r + 2 * j, 2); o[j] = h2f(hv); }
            }
        }
    }

    void run_token(int32_t token, int pos) {
        snap_valid = false;
        toks[pos] = token;
        if (c.ple_layer >= 0) ple_gather(token, pos, h_ple);
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.tok, &token, 4, cudaMemcpyHostToDevice, s.st));
            QCK(cudaMemcpyAsync(s.pos, &pos, 4, cudaMemcpyHostToDevice, s.st));
            if (c.ple_layer >= 0) QCK(cudaMemcpyAsync(s.ple_emb, h_ple, (size_t) c.D * 4, cudaMemcpyHostToDevice, s.st));
        }
        deep = pos >= DEEP_POS;
        if (o.graphs) {
            cudaGraphExec_t* gexec = gexec_[deep];
            if (!gexec[0]) {
                capture(gexec, [&] { enqueue_token(); });
                graph_ready = true;
            }
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaGraphLaunch(gexec[g], sh[g].st)); }
        } else {
            enqueue_token();
        }
    }
    void fetch(float* logits) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(h_am + 2 * g, s.am_val, 4, cudaMemcpyDeviceToHost, s.st));
            QCK(cudaMemcpyAsync(h_am + 2 * g + 1, s.am_idx, 4, cudaMemcpyDeviceToHost, s.st));
            if (logits) QCK(cudaMemcpyAsync(h_logits + (size_t) g * V_l, s.logits, (size_t) V_l * 4, cudaMemcpyDeviceToHost, s.st));
        }
        for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamSynchronize(sh[g].st)); }
        float v0, v1; int i0, i1;
        std::memcpy(&v0, h_am, 4); std::memcpy(&i0, h_am + 1, 4); std::memcpy(&v1, h_am + 2, 4); std::memcpy(&i1, h_am + 3, 4);
        last_am = v1 > v0 ? i1 : i0;
        if (logits) std::memcpy(logits, h_logits, (size_t) c.vocab * 4);
    }
    // ---------------------------------------------------------------- prefill
    bool gemm_v1 = std::getenv("Q4_GEMM2") == nullptr;
    // prefill GEMMs: fp16 k-paired tiles (k_hgemm_db, FL = 32); Q4_F32GEMM=1 restores the fp32 k_gemm
    const bool f32gemm = std::getenv("Q4_F32GEMM") != nullptr;
    // prefill sparse attention: k_att_pf with this many key splits per token (0: the decode kernel per token)
    // prefill GDN scan split by value column (k_gdn_scan_w); Q4_SCAN2=1: one block per head (qk::k_gdn_scan2)
    const bool scan_w = std::getenv("Q4_SCAN2") == nullptr;
    const bool tiles_mixed = !f32gemm && std::getenv("Q4_TILES64") == nullptr;   // experts' remainders of <= 32 rows in 32-row tiles
    const bool conv_p = std::getenv("Q4_CONVSEQ") == nullptr;   // prefill GDN conv parallel over tokens
    const int att_pf = std::getenv("Q4_ATTPF") ? std::atoi(std::getenv("Q4_ATTPF")) : 4;
    template <int F> void gemm_fmt(Shard& s, const q4k::GA& a, int grid_y, bool grouped) {
        const int z = a.ksplit > 1 ? a.ksplit : 1;
        if (!f32gemm) {
            const dim3 g((a.N + 127) / 128, grouped ? grid_y : (a.M + 63) / 64, z);
            q4k::k_hgemm_db<F, 32><<<g, 256, 0, s.st>>>(a);
            if (grouped && tiles_mixed) {   // the experts' short remainders, 32-row tiles
                q4k::GA b = a; b.tiles = s.tiles32; b.ntiles = s.ntiles32;
                q4k::k_hgemm_db<F, 32, 32><<<dim3(g.x, c.n_expert, z), 128, 0, s.st>>>(b);
            }
            return;
        }
        if (gemm_v1) {
            if (grouped) q4k::k_gemm<F, 32, 128><<<dim3((a.N + 127) / 128, grid_y, z), 256, 0, s.st>>>(a);
            else q4k::k_gemm<F, 64, 128><<<dim3((a.N + 127) / 128, grid_y, z), 256, 0, s.st>>>(a);
            return;
        }
        if (grouped) q4k::k_gemm2<F, 32><<<dim3((a.N + 127) / 128, grid_y), 256, 0, s.st>>>(a);
        else q4k::k_gemm2<F, 64><<<dim3((a.N + 127) / 128, grid_y), 256, 0, s.st>>>(a);
    }
    void gemm_launch(Shard& s, int fmt, const q4k::GA& a0, int grid_y, bool grouped) {
        q4k::GA a = a0;
        // narrow outputs over long rows: split K so the grid fills the GPU, then sum the partials
        int ks = 1;
        if (!grouped && gemm_v1) {
            const int blocks = ((a.N + 127) / 128) * grid_y;
            while (ks < 16 && blocks * ks < 224 && (a.K / 32) % (ks * 2) == 0 && (size_t) (ks * 2) * a.M * a.ldy <= split_cap) ks *= 2;
        }
        if (ks > 1) { a.ksplit = ks; a.zstride = (size_t) a.M * a.ldy; a.Y = s.SPL; }
        launch_fmt(s, fmt, a, grid_y, grouped, ks);
        if (ks > 1) q4k::k_sum_splits<<<(a.M * a.N + 255) / 256, 256, 0, s.st>>>(s.SPL, a0.Y, a.M, a.N, a.ldy, ks, a.zstride);
    }
    size_t split_cap = 0;
    void launch_fmt(Shard& s, int fmt, const q4k::GA& a, int grid_y, bool grouped, int ks) {
        (void) ks;
        switch (fmt) {
            case q4k::WF_Q4K: gemm_fmt<q4k::WF_Q4K>(s, a, grid_y, grouped); break;
            case q4k::WF_Q4R: gemm_fmt<q4k::WF_Q4R>(s, a, grid_y, grouped); break;
            case q4k::WF_P3: gemm_fmt<q4k::WF_P3>(s, a, grid_y, grouped); break;
            case q4k::WF_Q5K: gemm_fmt<q4k::WF_Q5K>(s, a, grid_y, grouped); break;
            case q4k::WF_Q6K: gemm_fmt<q4k::WF_Q6K>(s, a, grid_y, grouped); break;
            case q4k::WF_Q8_0: gemm_fmt<q4k::WF_Q8_0>(s, a, grid_y, grouped); break;
            case q4k::WF_Q8R: gemm_fmt<q4k::WF_Q8R>(s, a, grid_y, grouped); break;
            case q4k::WF_BF16: gemm_fmt<q4k::WF_BF16>(s, a, grid_y, grouped); break;
            default: gemm_fmt<q4k::WF_F32>(s, a, grid_y, grouped); break;
        }
    }
    // Y[M][N] (ldy) = X[M][K] (ldx) . W rows [r0, r0 + N)^T
    void gemm(Shard& s, const WMat& W, const float* X, int ldx, float* Y, int ldy, int M, int r0 = 0, int N = -1) {
        q4k::GA a{};
        a.W = W.p + (size_t) r0 * W.rb; a.rb = W.rb; a.N = N < 0 ? W.rows : N; a.K = W.K;
        a.X = X; a.ldx = ldx; a.Y = Y; a.ldy = ldy; a.M = M;
        gemm_launch(s, W.fmt, a, (M + 63) / 64, false);
    }
    // prefill all-reduce in fp16 (both GPUs add the same two rounded halves: replicas stay identical); Q4_AR32=1: fp32
    const bool ar16 = std::getenv("Q4_AR32") == nullptr;
    void ar_m(int M) {
        // push this GPU's partial P into the peer's receive buffer (copy stream), then OUT = P + received
        const int b = ar_k & 1;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaEventRecord(s.ev_comp, s.st));
            QCK(cudaStreamWaitEvent(s.cst, s.ev_comp, 0));
            if (ar16) {   // own half copy in the upper half of RB[b], the peer's arrives in the lower half
                const size_t n2 = (size_t) M * c.D / 2;
                __half2* own = (__half2*) s.RB[b] + (size_t) o.max_batch * c.D / 2;
                q4k::k_to_h2<<<(unsigned) ((n2 + 255) / 256), 256, 0, s.st>>>(s.P, own, n2);
                QCK(cudaEventRecord(s.ev_comp, s.st));
                QCK(cudaStreamWaitEvent(s.cst, s.ev_comp, 0));
                QCK(cudaMemcpyPeerAsync(p.RB[b], p.dev, own, s.dev, n2 * 4, s.cst));
            } else
            QCK(cudaMemcpyPeerAsync(p.RB[b], p.dev, s.P, s.dev, (size_t) M * c.D * 4, s.cst));
            QCK(cudaEventRecord(s.ev_copy, s.cst));
        }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaStreamWaitEvent(s.st, p.ev_copy, 0));
            QCK(cudaStreamWaitEvent(s.st, s.ev_copy, 0));
            const size_t n = (size_t) M * c.D;
            if (ar16) q4k::k_add_h2<<<(unsigned) ((n / 2 + 255) / 256), 256, 0, s.st>>>((const __half2*) s.RB[b] + (size_t) o.max_batch * c.D / 2,
                                                                              (const __half2*) s.RB[b], s.OUT, n / 2);
            else q4k::k_add_m<<<(unsigned) ((n + 255) / 256), 256, 0, s.st>>>(s.P, s.RB[b], s.OUT, n);
        }
        ++ar_k;
    }
    // pipelined prefill (two halves of a chunk): the all-reduce split in start (fp16 copy on the copy stream) and finish
    // (wait + add), so one half's copy runs under the other half's kernels. Half h of parity b: own rows in quarter 2 + h of
    // RB[b], the peer's arrive in quarter h (max_batch / 2 rows each); a buffer is reused every second all-reduce of its
    // half, after this GPU's add of the previous one (the peer's copy waits for its own compute, which waited for ours).
    int ar_kh[2] = {0, 0};
    void ar_start(int h, int M) {
        const int b = ar_kh[h] & 1;
        const size_t q4 = (size_t) o.max_batch * c.D / 4, n2 = (size_t) M * c.D / 2;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            __half2* own = (__half2*) s.RB[b] + (2 + h) * q4;
            q4k::k_to_h2<<<(unsigned) ((n2 + 255) / 256), 256, 0, s.st>>>(s.P, own, n2);
            QCK(cudaEventRecord(s.ev_hc[h], s.st));
            QCK(cudaStreamWaitEvent(s.cst, s.ev_hc[h], 0));
            QCK(cudaMemcpyPeerAsync((__half2*) p.RB[b] + h * q4, p.dev, own, s.dev, n2 * 4, s.cst));
            QCK(cudaEventRecord(s.ev_hy[h], s.cst));
        }
        if (std::getenv("Q4_PIPE_SYNC")) sync_all_cst();
    }
    void sync_all_cst() { for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamSynchronize(sh[g].st)); QCK(cudaStreamSynchronize(sh[g].cst)); } }
    void ar_finish(int h, int M) {
        const int b = ar_kh[h] & 1;
        const size_t q4 = (size_t) o.max_batch * c.D / 4, n2 = (size_t) M * c.D / 2;
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g]; Shard& p = sh[1 - g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaStreamWaitEvent(s.st, p.ev_hy[h], 0));
            QCK(cudaStreamWaitEvent(s.st, s.ev_hy[h], 0));
            q4k::k_add_h2<<<(unsigned) ((n2 + 255) / 256), 256, 0, s.st>>>((const __half2*) s.RB[b] + (2 + h) * q4, (const __half2*) s.RB[b] + h * q4,
                                                                          s.OUT, n2);
        }
        ++ar_kh[h];
    }
    // the prefill row buffers of s moved by r rows (r < 0: back): a half of the chunk runs the unchanged kernels
    void shift_rows(Shard& s, long r) {
        const long D = c.D, HD = (long) c.hc * c.D, k = c.n_used;
        s.tok_m += r; s.X += r * D; s.R4 += r * HD; s.XN4 += r * HD; s.LI += r * (c.hc_lr + c.hc); s.G4 += r * HD; s.MIX += r * D;
        s.P += r * D; s.OUT += r * D;
        s.QG += r * nqh_l * 2 * c.hd; s.KK += r * nkv_l * c.hd; s.VV += r * nkv_l * c.hd; s.Q += r * nqh_l * c.hd;
        s.Y += r * std::max(Z_l, nqh_l * c.hd);
        s.QKV += r * C_l; s.CONV += r * C_l; s.Z += r * Z_l; s.AL += r * nvh_l; s.BE += r * nvh_l;
        s.QN += r * nkh_l * c.dk; s.KN += r * nkh_l * c.dk; s.DB += r * nvh_l * 2;
        if (c.idx_nh > 0) { s.IQ += r * c.idx_nh * 128; s.IK += r * 128; s.IQN += r * c.idx_nh * 128; }
        s.RL += r * c.n_expert; s.SGL += r; s.EW += r * k; s.SGM += r; s.SEL += r * k;
        s.GU += r * k * 2 * F_l; s.H += r * k * F_l; s.YE += r * k * D; s.GUS += r * 2 * Fs_l; s.HS += r * Fs_l; s.YS += r * D;
        if (c.ple_layer >= 0) { s.PE += r * D; s.PK += r * HD; s.PV += r * D; s.PG += r * HD; s.PN += r * HD; }
    }
    const bool pipe_on = !std::getenv("Q4_PIPE") || std::atoi(std::getenv("Q4_PIPE")) != 0;
    // fused path (fuse, M <= 8): the low-rank activation and mix in k_hc_upmix, LI keeps the raw injection logits (combine
    // with hc_combine_norm, not hc_post_m)
    void upmix_m(Shard& s, const Mixer& m, int M) {
        if (m.up.fmt == q4k::WF_Q8_0) upmix_mf<true>(s, m, M); else upmix_mf<false>(s, m, M);
    }
    template <bool Q8> void upmix_mf(Shard& s, const Mixer& m, int M) {
        const int NS = c.hc, D = c.D, N1 = m.down.rows;
        const float xs = 1.f / (float) NS;
        switch (M) {
#define UPM(K) case K: q4k::k_hc_upmix<K, Q8><<<256, 256, 0, s.st>>>(m.up.p, s.LIP, N1, lip_nsp, lip_sp, xs, s.XN4, s.MIX, D, NS, M); break;
            UPM(1) UPM(2) UPM(3) UPM(4)
#undef UPM
            default:   // more rows: the activation once, then groups of 4 rows per decoded column
                if (c.hc_lr != 256) throw std::runtime_error("upmix: low rank 256 only");
                q4k::k_hc_act<<<M, 256, 0, s.st>>>(s.LIP, N1, lip_nsp, lip_sp, xs, s.HACT);
                if (M <= 8) q4k::k_hc_upmix_g<2, Q8><<<256, 256, 0, s.st>>>(m.up.p, s.HACT, s.XN4, s.MIX, D, NS, M);
                else if (M <= 12) q4k::k_hc_upmix_g<3, Q8><<<256, 256, 0, s.st>>>(m.up.p, s.HACT, s.XN4, s.MIX, D, NS, M);
                else q4k::k_hc_upmix_g<4, Q8><<<256, 256, 0, s.st>>>(m.up.p, s.HACT, s.XN4, s.MIX, D, NS, M);
                break;
        }
    }
    // steering of M output rows at s.OUT before mixer m's combine
    void steer_m(Shard& s, const Mixer& m, int M) {
        if (m.sb) k_steer<<<M, 256, 0, s.st>>>(s.OUT, m.sb, m.sk, m.sa);
    }
    void hc_combine_norm(Shard& s, const Mixer& m, int M, const float* gamma) {
        steer_m(s, m, M);
        q4k::k_hc_combine_norm<<<M, 1024, 0, s.st>>>(s.R4, s.OUT, s.LIP, c.hc_lr, m.down.rows, lip_nsp, lip_sp, 1.f / (float) c.hc, gamma, s.XN4,
                                                     c.D, c.eps);
    }
    // lip: the caller combines from the split-K partials (hc_combine_norm) or needs no combine, so the fused small-row
    // path may leave its coefficients in LIP; the prefill combines (hc_post_m / hc_post_norm_m) read LI
    void hc_pre_m(Shard& s, const Mixer& m, int M, bool normed = false, bool lip = false) {
        const int NS = c.hc, D = c.D;
        const int N1 = m.down.rows;
        if (!normed) q4k::k_hc_norm<<<dim3(M, c.hc), 256, 0, s.st>>>(s.R4, m.norm, s.XN4, D, NS, c.eps);
        if (fuse && lip && M <= VMAX) { hc_down(s, m, s.XN4, M); upmix_m(s, m, M); return; }
        if (M > VMAX && hc_inj && m.down.fmt == q4k::WF_BF16 && N1 == c.hc_lr + NS && c.hc_lr % 128 == 0) {
            // the low-rank rows as a GEMM of whole 128-column tiles, the NS injection rows by k_hc_inj
            gemm(s, m.down, s.XN4, NS * D, s.LI, N1, M, 0, c.hc_lr);
            if (NS != 4) throw std::runtime_error("k_hc_inj: 4 streams only");
            q4k::k_hc_inj<<<(M + 7) / 8, 256, 0, s.st>>>(m.down.p, m.down.rb, s.XN4, NS * D, s.LI, N1, c.hc_lr, M);
        } else mm(s, m.down, s.XN4, NS * D, s.LI, N1, M);
        q4k::k_hc_lo<<<(M * N1 + 255) / 256, 256, 0, s.st>>>(s.LI, c.hc_lr, N1, NS, M, m.inject);
        if (M > VMAX && hc_epi && m.up.K % 32 == 0) {   // up projection with the mix in its epilogue (no gate rows)
            q4k::GA a{};
            a.W = m.up.p; a.rb = m.up.rb; a.N = NS * D; a.K = m.up.K; a.X = s.LI; a.ldx = N1; a.Y = s.MIX; a.ldy = D; a.M = M;
            a.epi = 1; a.xn = s.XN4;
            launch_fmt(s, m.up.fmt, a, (M + 63) / 64, false, 1);
        } else {
            mm(s, m.up, s.LI, N1, s.G4, NS * D, M);
            q4k::k_hc_mix<<<(M * D + 255) / 256, 256, 0, s.st>>>(s.XN4, s.G4, s.MIX, D, NS, M, 1);
        }
    }
    const bool hc_fuse_m = std::getenv("Q4_HCSPLIT") == nullptr;   // prefill: combine + next norm in one kernel
    const bool idx_tiled = std::getenv("Q4_IDXT") == nullptr || std::atoi(std::getenv("Q4_IDXT")) != 0;   // prefill indexer scores: k_idx_score_t
    const bool hc_epi = std::getenv("Q4_HCEPI") == nullptr || std::atoi(std::getenv("Q4_HCEPI")) != 0;   // prefill hc up: mix in the GEMM epilogue
    const bool hc_inj = std::getenv("Q4_HCINJ") == nullptr || std::atoi(std::getenv("Q4_HCINJ")) != 0;   // prefill hc down: injection rows apart
    void hc_post_norm_m(Shard& s, const Mixer& m, const float* gamma, int M) {
        steer_m(s, m, M);
        q4k::k_hc_combine_norm_m<<<dim3(M, c.hc), 256, 0, s.st>>>(s.R4, s.OUT, s.LI, c.hc_lr, m.down.rows, gamma, s.XN4, c.D, c.hc, c.eps);
    }
    void hc_post_m(Shard& s, const Mixer& m, int M) {
        const int NS = c.hc, D = c.D;
        steer_m(s, m, M);
        q4k::k_hc_combine<<<(M * NS * D + 255) / 256, 256, 0, s.st>>>(s.R4, s.OUT, s.LI, c.hc_lr, m.down.rows, D, NS, M);
    }
    void mixer_m(Shard& s, Layer& L, int M, int pos0) {
        const float theta_scale = powf(c.rope_base, -2.0f / (float) c.n_rot);
        const int D = c.D;
        if (L.attn_idx >= 0) {
            gemm(s, L.in[0], s.MIX, D, s.QG, nqh_l * 2 * c.hd, M);
            gemm(s, L.in[1], s.MIX, D, s.KK, nkv_l * c.hd, M);
            gemm(s, L.in[2], s.MIX, D, s.VV, nkv_l * c.hd, M);
            const size_t lay = (size_t) L.attn_idx * nkv_l * o.max_ctx * c.hd;
            qk::AttPrepMArgs pa{s.QG, s.KK, s.VV, L.q_norm, L.k_norm, s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, pos0, nqh_l, nkv_l,
                                c.hd, c.n_rot, theta_scale, c.eps, o.max_ctx};
            pa.rdelta = s.rdelta;
            if (chunk_rpos) { pa.rpos = s.rposA + (size_t) 3 * pos0; pa.rsec = rsec_packed(); }
            qk::k_att_prep_m<<<dim3(M, nqh_l + nkv_l), 256, 0, s.st>>>(pa);
            const int topp = c.idx_nh > 0 ? c.idx_topk / c.idx_kp : 1 << 30;
            if (c.idx_nh > 0) {
                const size_t pl_off = (size_t) L.attn_idx * (o.max_ctx / 4) * 128;
                gemm(s, L.iq, s.MIX, D, s.IQ, c.idx_nh * 128, M);
                gemm(s, L.ik, s.MIX, D, s.IK, 128, M);
                if (vmode) QCK(cudaMemcpyAsync(s.RIK + (size_t) L.attn_idx * VMAX * 128, s.IK, (size_t) M * 128 * 4, cudaMemcpyDeviceToDevice, s.st));
                q4k::k_idx_q_m<<<M, 512, 0, s.st>>>(s.IQ, L.iqn, s.IQN, c.idx_nh, pos0, s.rdelta, c.n_rot, theta_scale, c.eps, nullptr,
                                                    chunk_rpos ? s.rposA + (size_t) 3 * pos0 : nullptr, rsec_packed());
                const int npool = (pos0 + M) / 4 - pos0 / 4;
                float* ring = s.ring + (size_t) L.attn_idx * 4 * 128;
                if (npool > 0)
                    q4k::k_idx_pool_m<<<npool, 128, 0, s.st>>>(s.IK, ring, L.ikn, s.pooled + pl_off, pos0, M, s.rdelta, c.n_rot, theta_scale, c.eps,
                                                               nullptr, chunk_rpos ? s.rposA : nullptr, rsec_packed());
                q4k::k_idx_ring_m<<<1, 128, 0, s.st>>>(s.IK, ring, pos0, M);
            }
            if ((pos0 + M) / 4 <= topp || dense_only) {
                qk::FAttnArgs fa{s.Q, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.QG, s.Y, pos0, M, nqh_l, nkv_l, o.max_ctx,
                                 1.f / sqrtf((float) c.hd)};
                qk::k_fattn<<<dim3((M + qk::FA_BQ - 1) / qk::FA_BQ, nqh_l), 128, 0, s.st>>>(fa);
            } else {
                const size_t pl_off = (size_t) L.attn_idx * (o.max_ctx / 4) * 128;
                const int sstride = o.max_ctx / 4 + 1, kstride = c.idx_topk + 4;
                for (int g0 = 0; g0 < M; g0 += IG) {
                    const int mg = std::min(IG, M - g0);
                    if (idx_tiled && c.idx_nh == 4)
                        q4k::k_idx_score_t<4><<<dim3(((pos0 + g0 + mg) / 4 + 255) / 256, (mg + 15) / 16), 256, 0, s.st>>>(
                            s.IQN + (size_t) g0 * c.idx_nh * 128, s.pooled + pl_off, s.SCM, topp, c.idx_nh * 128, sstride, pos0 + g0, mg);
                    else
                    q4k::k_idx_score<<<dim3(112, mg), 256, 0, s.st>>>(s.IQN + (size_t) g0 * c.idx_nh * 128, s.pooled + pl_off, nullptr, s.SCM, c.idx_nh, topp,
                                                                      c.idx_nh * 128, sstride, pos0 + g0);
                    q4k::k_idx_select<<<mg, 256, 0, s.st>>>(s.SCM, nullptr, topp, s.KEYS, s.NK, sstride, kstride, pos0 + g0);   // 256: 22 % faster than 1024 for many rows
                    if (att_pf && nqh_l / nkv_l == 8 && c.hd == 256) {
                        q4k::AttPfArgs pa2{s.Q + (size_t) g0 * nqh_l * c.hd, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.VPM, s.VPL,
                                           s.VPO, s.KEYS, s.NK, kstride, nqh_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
                        q4k::k_att_pf<8><<<dim3(mg, att_pf, nkv_l), 256, 0, s.st>>>(pa2);
                        q4k::k_att_pf_merge<<<dim3(mg, nqh_l), 256, 0, s.st>>>(s.VPM, s.VPL, s.VPO, s.QG + (size_t) g0 * nqh_l * 2 * c.hd,
                                                                             s.Y + (size_t) g0 * nqh_l * c.hd, att_pf);
                        continue;
                    }
                    qk::AttArgs aa{s.Q + (size_t) g0 * nqh_l * c.hd, s.kc + lay, s.vc + lay, s.ksc + lay / 32, s.vsc + lay / 32, s.VPM, s.VPL, s.VPO,
                                   s.pos, nqh_l, nkv_l, o.max_ctx, 1.f / sqrtf((float) c.hd)};
                    aa.keys = s.KEYS; aa.nkeys = s.NK; aa.kstride = kstride;
                    const int G = nqh_l / nkv_l;
                    if (G == 8) qk::k_att<8><<<dim3(nkv_l, qk::ATT_NSPLIT, mg), 128, 0, s.st>>>(aa);
                    else if (G == 4) qk::k_att<4><<<dim3(nkv_l, qk::ATT_NSPLIT, mg), 128, 0, s.st>>>(aa);
                    else qk::k_att<6><<<dim3(nkv_l, qk::ATT_NSPLIT, mg), 128, 0, s.st>>>(aa);
                    qk::k_att_merge<<<dim3(nqh_l, mg), 256, 0, s.st>>>(s.VPM, s.VPL, s.VPO, s.QG + (size_t) g0 * nqh_l * 2 * c.hd,
                                                                      s.Y + (size_t) g0 * nqh_l * c.hd);
                }
            }
            gemm(s, L.out, s.Y, nqh_l * c.hd, s.P, D, M);
        } else {
            const int ri = L.rec_idx;
            float* QKV = vmode ? s.RQKV + (size_t) ri * VMAX * C_l : s.QKV;
            float* CONV = vmode ? s.RCONV + (size_t) ri * VMAX * C_l : s.CONV;
            float* QN = vmode ? s.RQN + (size_t) ri * VMAX * nkh_l * c.dk : s.QN;
            float* KN = vmode ? s.RKN + (size_t) ri * VMAX * nkh_l * c.dk : s.KN;
            float* DB = vmode ? s.RDB + (size_t) ri * VMAX * nvh_l * 2 : s.DB;
            gemm(s, L.in[0], s.MIX, D, QKV, C_l, M);
            gemm(s, L.in[1], s.MIX, D, s.Z, Z_l, M);
            gemm(s, L.in[2], s.MIX, D, s.BE, nvh_l, M, 0, nvh_l);
            gemm(s, L.in[2], s.MIX, D, s.AL, nvh_l, M, nvh_l, nvh_l);
            float* hist = s.conv_hist + (size_t) L.rec_idx * 3 * C_l;
            if (conv_p) {
                q4k::k_gdn_conv_p<<<dim3((C_l + 127) / 128, (M + 15) / 16), 128, 0, s.st>>>(QKV, hist, L.conv_w, CONV, C_l, M);
                q4k::k_gdn_conv_hist<<<(C_l + 127) / 128, 128, 0, s.st>>>(QKV, hist, C_l, M);
            } else qk::k_gdn_conv_m<<<(C_l + 127) / 128, 128, 0, s.st>>>(QKV, hist, L.conv_w, CONV, C_l, M);
            float* S = s.ssm + (size_t) L.rec_idx * nvh_l * c.dk * c.dk;
            qk::GdnPrepArgs gp{CONV, s.AL, s.BE, L.dt, L.A, QN, KN, (float2*) DB, nkh_l, nvh_l, C_l, c.eps};
            qk::k_gdn_prep_m<<<dim3(M, nkh_l), 128, 0, s.st>>>(gp);
            qk::GdnScan2Args g2{QN, KN, (const float2*) DB, CONV, S, s.Y, nkh_l, nvh_l, C_l, M, 0, nullptr};
            if (scan_w && c.dk == 128) q4k::k_gdn_scan_w<<<dim3(nvh_l, 8), 128, 0, s.st>>>(g2);
            else qk::k_gdn_scan2<<<nvh_l, 512, 0, s.st>>>(g2);
            qk::k_gdn_out_m<<<dim3(M, nvh_l), 128, 0, s.st>>>(s.Y, s.Z, L.ssm_norm, s.Y, nvh_l, c.eps, 1);
            gemm(s, L.out, s.Y, Z_l, s.P, D, M);
        }
    }
    void moe_m(Shard& s, Layer& L, int M) { moe_routed(s, L, M); moe_shared(s, L, M); }
    // routed experts of M rows -> YE (pairs t k + j); moe_shared: the shared expert and the sum into P (per row: a half of
    // the chunk can run it on shifted rows)
    void moe_routed(Shard& s, Layer& L, int M) {
        const int D = c.D, k = c.n_used, E = c.n_expert;
        gemm(s, L.router, s.MIX, D, s.RL, E, M);
        gemm(s, L.shgate, s.MIX, D, s.SGL, 1, M);
        q4k::k_route_w<<<M, 32, 0, s.st>>>(s.RL, E, k, s.SEL, s.EW, s.SGL, s.SGM);
        const int np = M * k;
        QCK(cudaMemsetAsync(s.cnt, 0, (size_t) E * 4, s.st));
        q4k::k_moe_count<<<(np + 255) / 256, 256, 0, s.st>>>(s.SEL, np, s.cnt);
        if (tiles_mixed) q4k::k_moe_scan2<<<1, 256, 0, s.st>>>(s.cnt, E, s.off, s.cur, s.tiles, s.ntiles, s.tiles32, s.ntiles32);
        else q4k::k_moe_scan<<<1, 256, 0, s.st>>>(s.cnt, E, gbm, s.off, s.cur, s.tiles, s.ntiles);
        q4k::k_moe_scatter<<<(np + 255) / 256, 256, 0, s.st>>>(s.SEL, np, s.cur, s.list);
        const int max_tiles = np / gbm + E;
        {
            q4k::GA a{};
            a.W = L.gu; a.mstride = (size_t) 2 * F_l * L.gu_rb; a.rb = L.gu_rb; a.N = 2 * F_l; a.K = D;
            a.X = s.MIX; a.ldx = D; a.Y = s.GU; a.ldy = 2 * F_l; a.M = M;
            a.tiles = s.tiles; a.ntiles = s.ntiles; a.off = s.off; a.list = s.list; a.in_div = k;
            gemm_launch(s, L.gu_fmt, a, max_tiles, true);
        }
        q4k::k_pair_act<<<(np * F_l + 255) / 256, 256, 0, s.st>>>(s.GU, s.H, F_l, np, s.EW);
        {
            q4k::GA a{};
            a.W = L.dn; a.mstride = (size_t) D * L.dn_rb; a.rb = L.dn_rb; a.N = D; a.K = F_l;
            a.X = s.H; a.ldx = F_l; a.Y = s.YE; a.ldy = D; a.M = M;
            a.tiles = s.tiles; a.ntiles = s.ntiles; a.off = s.off; a.list = s.list; a.in_div = 1;
            gemm_launch(s, L.dn_fmt, a, max_tiles, true);
        }
    }
    void moe_shared(Shard& s, Layer& L, int M) {
        const int D = c.D, k = c.n_used;
        {
            q4k::GA a{};
            a.W = L.sgu; a.rb = q4k::wf_row_bytes(L.sgu_fmt, D); a.N = 2 * Fs_l; a.K = D;
            a.X = s.MIX; a.ldx = D; a.Y = s.GUS; a.ldy = 2 * Fs_l; a.M = M;
            gemm_launch(s, L.sgu_fmt, a, (M + 63) / 64, false);
        }
        q4k::k_pair_act<<<(M * Fs_l + 255) / 256, 256, 0, s.st>>>(s.GUS, s.HS, Fs_l, M, s.SGM);
        {
            q4k::GA a{};
            a.W = L.sdn; a.rb = q4k::wf_row_bytes(L.sdn_fmt, Fs_l); a.N = D; a.K = Fs_l;
            a.X = s.HS; a.ldx = Fs_l; a.Y = s.YS; a.ldy = D; a.M = M;
            gemm_launch(s, L.sdn_fmt, a, (M + 63) / 64, false);
        }
        q4k::k_moe_sum<<<(M * D + 255) / 256, 256, 0, s.st>>>(s.YE, s.YS, s.P, D, k, M);
    }
    void prefill_chunk(const int32_t* tokens, int M, int pos0) {
        const int NS = c.hc, D = c.D;
        snap_valid = false;
        prefill_core(tokens, M, pos0);
        // logits of the last row: the decode tail on its residual
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.R, s.R4 + (size_t) (M - 1) * NS * D, (size_t) NS * D * 4, cudaMemcpyDeviceToDevice, s.st));
            hc_pre(s, s.mh);
            head_mv(s, s.mixed, s.logits);
            argmax(s, s.logits, g * V_l, s.am_val, s.am_idx);
            if (mtp) mtp_catch_m(s, M, pos0);
        }
    }
    // prefill_core's layer loop over two halves A, B of the chunk: mixer A, [A's all-reduce | mixer B], MoE A, [A's | MoE B],
    // ... (B's state and keys follow A's, as for consecutive chunks); the kernels are prefill_core's on shifted rows
    void prefill_layers_pipe(int M, int pos0) {
        int hm[2], ho[2];
        hm[0] = std::min(M - 64, ((M / 2 + 63) / 64) * 64);
        if (std::getenv("Q4_PIPE_A")) hm[0] = std::atoi(std::getenv("Q4_PIPE_A"));
        hm[1] = M - hm[0]; ho[0] = 0; ho[1] = hm[0];
        auto shift = [&](int h, int dir) { if (ho[h]) for (int g = 0; g < NG; ++g) shift_rows(sh[g], (long) dir * ho[h]); };
        auto post_mf = [&](int l, int Mh) {   // combine of layer l's MoE output (+ the next layer's attention-side norm)
            const bool nrm = l + 1 < c.n_layer && l + 1 != c.ple_layer;
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev));
                if (nrm) hc_post_norm_m(sh[g], sh[g].L[l].mf, sh[g].L[l + 1].ma.norm, Mh);
                else hc_post_m(sh[g], sh[g].L[l].mf, Mh);
            }
        };
        const int NS = c.hc, D = c.D;
        for (int l = 0; l < c.n_layer; ++l) {
            const bool normed = l > 0 && l != c.ple_layer;
            for (int h = 0; h < 2; ++h) {   // mixer per half: A's all-reduce runs under B's mixer, B's under A's combine
                shift(h, 1);
                if (l > 0) { ar_finish(h, hm[h]); post_mf(l - 1, hm[h]); }
                for (int g = 0; g < NG; ++g) {
                    Shard& s = sh[g];
                    QCK(cudaSetDevice(s.dev));
                    if (l == c.ple_layer) {
                        gemm(s, s.ple_key, s.PE, D, s.PK, NS * D, hm[h]);
                        gemm(s, s.ple_val, s.PE, D, s.PV, D, hm[h]);
                        q4k::k_ple_gate<<<hm[h], 1024, 0, s.st>>>(s.PK, s.PV, s.R4, s.ple_kn, s.ple_qn, s.ple_cn, s.PG, s.PN, D, NS, c.eps);
                        q4k::k_ple_conv<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.PN, s.PG, s.ple_hist, s.ple_cw, s.R4, NS * D, c.ple_kernel, c.ple_ngram, hm[h]);
                    }
                    hc_pre_m(s, s.L[l].ma, hm[h], normed);
                    mixer_m(s, s.L[l], hm[h], pos0 + ho[h]);
                }
                ar_start(h, hm[h]);
                shift(h, -1);
            }
            for (int h = 0; h < 2; ++h) {
                shift(h, 1);
                ar_finish(h, hm[h]);
                for (int g = 0; g < NG; ++g) {
                    QCK(cudaSetDevice(sh[g].dev));
                    hc_post_norm_m(sh[g], sh[g].L[l].ma, sh[g].L[l].mf.norm, hm[h]);
                    hc_pre_m(sh[g], sh[g].L[l].mf, hm[h], true);
                }
                shift(h, -1);
            }
            // routed experts over the whole chunk (full expert tiles), then shared expert + sum per half: A's all-reduce
            // starts under B's shared expert and runs under the next layer's mixer A
            for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); moe_routed(sh[g], sh[g].L[l], M); }
            for (int h = 0; h < 2; ++h) {
                shift(h, 1);
                for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); moe_shared(sh[g], sh[g].L[l], hm[h]); }
                ar_start(h, hm[h]);
                shift(h, -1);
            }
        }
        for (int h = 0; h < 2; ++h) { shift(h, 1); ar_finish(h, hm[h]); post_mf(c.n_layer - 1, hm[h]); shift(h, -1); }
    }
    void prefill_core(const int32_t* tokens, int M, int pos0) {
        const int NS = c.hc, D = c.D;
        for (int i = 0; i < M; ++i) toks[pos0 + i] = tokens[i];
        const double tg0 = now_s();
        if (c.ple_layer >= 0) ple_fill(tokens, M, pos0, h_ple_m);
        if (std::getenv("Q4_TIME")) std::fprintf(stderr, "[q4] chunk %d @%d: n-gram gather %.1f ms\n", M, pos0, 1e3 * (now_s() - tg0));
        if (chunk_rpos)
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev));
                QCK(cudaMemcpyAsync(sh[g].rposA + (size_t) 3 * pos0, chunk_rpos, (size_t) M * 3 * 4, cudaMemcpyHostToDevice, sh[g].st));
            }
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.tok_m, tokens, (size_t) M * 4, cudaMemcpyHostToDevice, s.st));
            if (c.ple_layer >= 0) QCK(cudaMemcpyAsync(s.PE, h_ple_m, (size_t) M * D * 4, cudaMemcpyHostToDevice, s.st));
            embed(s, s.tok_m, s.X, img_rows, M);
            q4k::k_hc_init<<<(M * NS * D + 255) / 256, 256, 0, s.st>>>(s.X, s.R4, D, NS, M);
        }
        const bool pipe = pipe_on && ar16 && hc_fuse_m && c.D == 2048 && M >= 512;
        if (pipe) { prefill_layers_pipe(M, pos0); return; }
        bool ma_normed = false;
        for (int l = 0; l < c.n_layer; ++l) {
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                if (l == c.ple_layer) {
                    gemm(s, s.ple_key, s.PE, D, s.PK, NS * D, M);
                    gemm(s, s.ple_val, s.PE, D, s.PV, D, M);
                    q4k::k_ple_gate<<<M, 1024, 0, s.st>>>(s.PK, s.PV, s.R4, s.ple_kn, s.ple_qn, s.ple_cn, s.PG, s.PN, D, NS, c.eps);
                    q4k::k_ple_conv<<<(NS * D + 255) / 256, 256, 0, s.st>>>(s.PN, s.PG, s.ple_hist, s.ple_cw, s.R4, NS * D, c.ple_kernel, c.ple_ngram, M);
                }
                hc_pre_m(s, s.L[l].ma, M, ma_normed && l != c.ple_layer);
                mixer_m(s, s.L[l], M, pos0);
            }
            ar_m(M);
            for (int g = 0; g < NG; ++g) {
                Shard& s = sh[g];
                QCK(cudaSetDevice(s.dev));
                if (hc_fuse_m && c.D == 2048) { hc_post_norm_m(s, s.L[l].ma, s.L[l].mf.norm, M); hc_pre_m(s, s.L[l].mf, M, true); }
                else { hc_post_m(s, s.L[l].ma, M); hc_pre_m(s, s.L[l].mf, M); }
                moe_m(s, s.L[l], M);
            }
            ar_m(M);
            // the next layer's attention-side norm fused into the combine (not across the PLE layer, which changes R4 first)
            ma_normed = hc_fuse_m && c.D == 2048 && l + 1 < c.n_layer && l + 1 != c.ple_layer;
            for (int g = 0; g < NG; ++g) {
                QCK(cudaSetDevice(sh[g].dev));
                if (ma_normed) hc_post_norm_m(sh[g], sh[g].L[l].mf, sh[g].L[l + 1].ma.norm, M);
                else hc_post_m(sh[g], sh[g].L[l].mf, M);
            }
        }
    }
    const float* img_rows = nullptr;
    // picture prompts: the current prefill chunk's M-RoPE positions (host, [M][3]) or null
    const int32_t* chunk_rpos = nullptr;
    int rsec_packed() const { return c.rope_sec[0] | (c.rope_sec[1] << 8) | (c.rope_sec[2] << 16); }

    void dump_print() {
        for (const auto& e : dsum) std::fprintf(stderr, "[dump] %-24s sum = %.6f\n", e.first.c_str(), e.second);
    }
    void reset() {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemsetAsync(s.stbuf, 0, st_elems() * 4, s.st));
            QCK(cudaStreamSynchronize(s.st));
        }
    }
    void sync_all() { for (int g = 0; g < NG; ++g) { QCK(cudaSetDevice(sh[g].dev)); QCK(cudaStreamSynchronize(sh[g].st)); } }
    void save_ckpt(int slot, int pos) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.ck[slot], s.stbuf, st_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        ck_pos[slot] = pos;
        ck_tail[slot] = {pos >= 2 ? toks[pos - 2] : kNoTok, pos >= 1 ? toks[pos - 1] : kNoTok};
    }
    void set_tail(int pos, const std::array<int32_t, 2>& t) {
        if (pos >= 2) toks[pos - 2] = t[0];
        if (pos >= 1) toks[pos - 1] = t[1];
    }
    void restore_ckpt(int slot) {
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            QCK(cudaMemcpyAsync(s.stbuf, s.ck[slot], st_elems() * 4, cudaMemcpyDeviceToDevice, s.st));
        }
        set_tail(ck_pos[slot], ck_tail[slot]);
    }
    size_t pooled_row_elems() const { return c.idx_nh > 0 ? 128 : 0; }
    // per GPU: state + 2 tail tokens + K / V rows (8-bit + scales) of [0, pos) of every attention layer + pooled indexer keys
    size_t park_gpu_bytes(int pos) const {
        return st_elems() * 4 + 8 + (size_t) n_attn_all() * nkv_l * 2 * pos * (c.hd + c.hd / 32 * 2) +
               (size_t) n_attn_all() * (pos / 4) * pooled_row_elems() * 2;
    }
    // record <-> GPUs. Restores may stop at `rows` <= pos (KV / pooled keys of [0, rows) only) and take the per-GPU
    // header (state + tail) from `hdr` (a state blob, see state_bytes) instead of the record: the state at `rows`
    size_t hdr_gpu_bytes() const { return st_elems() * 4 + 8; }
    void park_copy(int slot, int pos, uint8_t* host, bool to_host, int rows = -1, const uint8_t* hdr = nullptr) {
        if (rows < 0 || to_host) rows = pos;
        std::array<int32_t, 2> tail = to_host ? ck_tail[slot] : std::array<int32_t, 2>{kNoTok, kNoTok};
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            if (to_host) QCK(cudaMemcpy(s.tail_dev, tail.data(), 8, cudaMemcpyHostToDevice));
            uint8_t* h = host + (size_t) g * park_gpu_bytes(pos);
            // n bytes of a record field of `total` bytes (a prefix of it when restoring fewer rows)
            auto cp = [&](void* dev, size_t n, size_t total) {
                if (to_host) QCK(pio.copy(h, dev, n, s.st));
                else if (n) QCK(pio.copy(dev, h, n, s.st));
                h += total;
            };
            if (hdr && !to_host) {
                const uint8_t* b = hdr + (size_t) g * hdr_gpu_bytes();
                QCK(cudaMemcpyAsync(s.stbuf, b, st_elems() * 4, cudaMemcpyHostToDevice, s.st));
                QCK(cudaMemcpyAsync(s.tail_dev, b + st_elems() * 4, 8, cudaMemcpyHostToDevice, s.st));
                QCK(cudaStreamSynchronize(s.st));   // pageable source
                h += hdr_gpu_bytes();
            } else {
                cp(to_host ? s.ck[slot] : s.stbuf, st_elems() * 4, st_elems() * 4);
                cp(s.tail_dev, 8, 8);
            }
            for (int la = 0; la < n_attn_all(); ++la)
                for (int hh = 0; hh < nkv_l; ++hh) {
                    const size_t base = ((size_t) la * nkv_l + hh) * o.max_ctx * c.hd;
                    cp(s.kc + base, (size_t) rows * c.hd, (size_t) pos * c.hd);
                    cp(s.vc + base, (size_t) rows * c.hd, (size_t) pos * c.hd);
                    cp(s.ksc + base / 32, (size_t) rows * c.hd / 32 * 2, (size_t) pos * c.hd / 32 * 2);
                    cp(s.vsc + base / 32, (size_t) rows * c.hd / 32 * 2, (size_t) pos * c.hd / 32 * 2);
                }
            if (c.idx_nh > 0)
                for (int la = 0; la < n_attn_all(); ++la)
                    cp(s.pooled + (size_t) la * (o.max_ctx / 4) * 128, (size_t) (rows / 4) * 128 * 2, (size_t) (pos / 4) * 128 * 2);
        }
        sync_all();
        if (!to_host) {
            QCK(cudaSetDevice(sh[0].dev));
            QCK(cudaMemcpy(tail.data(), sh[0].tail_dev, 8, cudaMemcpyDeviceToHost));
            set_tail(rows, tail);
        }
    }
    // state blob of checkpoint `slot`
    void ckpt_state(int slot, std::vector<uint8_t>& out) {
        out.resize((size_t) NG * hdr_gpu_bytes());
        for (int g = 0; g < NG; ++g) {
            Shard& s = sh[g];
            QCK(cudaSetDevice(s.dev));
            uint8_t* b = out.data() + (size_t) g * hdr_gpu_bytes();
            QCK(cudaMemcpy(b, s.ck[slot], st_elems() * 4, cudaMemcpyDeviceToHost));
            std::memcpy(b + st_elems() * 4, ck_tail[slot].data(), 8);
        }
    }
    // state blob of a parked record (its per-GPU headers): pool record id, or the file when id == 0
    void rec_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out) {
        out.resize((size_t) NG * hdr_gpu_bytes());
        if (id) {
            for (const ParkRec& r : parked)
                if (r.id == id) {
                    for (int g = 0; g < NG; ++g)
                        std::memcpy(out.data() + (size_t) g * hdr_gpu_bytes(), park_mem + r.off + (size_t) g * park_gpu_bytes(r.pos), hdr_gpu_bytes());
                    return;
                }
            throw std::runtime_error("parked sequence no longer available");
        }
        const int fd = ::open(file.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + file);
        for (int g = 0; g < NG; ++g) {
            uint8_t* b = out.data() + (size_t) g * hdr_gpu_bytes();
            size_t got = 0;
            while (got < hdr_gpu_bytes()) {
                const ssize_t n = ::pread(fd, b + got, hdr_gpu_bytes() - got, (off_t) ((size_t) g * park_gpu_bytes(pos) + got));
                if (n <= 0) { ::close(fd); throw std::runtime_error("cannot read " + file); }
                got += (size_t) n;
            }
        }
        ::close(fd);
    }
    // [0, rows) of a record with the state of blob `st`
    void restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& st) {
        if (rows <= 0 || st.size() != (size_t) NG * hdr_gpu_bytes()) throw std::runtime_error("bad restore point");
        if (id) {
            for (ParkRec& r : parked)
                if (r.id == id) {
                    if (rows > r.pos) throw std::runtime_error("bad restore point");
                    park_copy(0, r.pos, park_mem + r.off, false, rows, st.data());
                    r.used = ++park_tick;
                    return;
                }
            if (file.empty()) throw std::runtime_error("parked sequence no longer available");
        }
        if (rows > pos || bytes != NG * park_gpu_bytes(pos)) throw std::runtime_error("bad restore point");
        pio.open(file, bytes, false);
        try { park_copy(0, pos, (uint8_t*) pio.base, false, rows, st.data()); } catch (...) { pio.close(); throw; }
        pio.close();
    }
    bool park_alloc(size_t size, size_t& off) {
        if (size > park_cap) return false;
        for (;;) {
            std::sort(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.off < b.off; });
            size_t cur = 0;
            for (const ParkRec& r : parked) { if (r.off - cur >= size) { off = cur; return true; } cur = r.off + r.size; }
            if (park_cap - cur >= size) { off = cur; return true; }
            if (!park_evict || parked.empty()) return false;
            auto lru = std::min_element(parked.begin(), parked.end(), [](const ParkRec& a, const ParkRec& b) { return a.used < b.used; });
            parked.erase(lru);
        }
    }
    int park(int slot) {
        if (!park_mem || slot < 0 || slot >= (int) ck_pos.size() || ck_pos[slot] < 0) return 0;
        const int pos = ck_pos[slot];
        const size_t size = NG * park_gpu_bytes(pos);
        size_t off;
        if (!park_alloc(size, off)) return 0;
        park_copy(slot, pos, park_mem + off, true);
        const int id = park_next++;
        parked.push_back(ParkRec{id, pos, off, size, ++park_tick});
        return id;
    }
    void park_file(int slot, const std::string& path, int& pos, size_t& bytes) {
        if (slot < 0 || slot >= (int) ck_pos.size() || ck_pos[slot] < 0) throw std::runtime_error("no such checkpoint");
        pos = ck_pos[slot];
        bytes = NG * park_gpu_bytes(pos);
        pio.open(path, bytes, true);
        try { park_copy(slot, pos, (uint8_t*) pio.base, true); } catch (...) { pio.close(); throw; }
        pio.close();
    }
    void unpark_file(const std::string& path, int pos, size_t bytes) {
        if (bytes != NG * park_gpu_bytes(pos)) throw std::runtime_error("record does not match this model");
        pio.open(path, bytes, false);
        try { park_copy(0, pos, (uint8_t*) pio.base, false); } catch (...) { pio.close(); throw; }
        pio.close();
    }
    bool unpark(int id, int& pos) {
        for (ParkRec& r : parked)
            if (r.id == id) {
                park_copy(0, r.pos, park_mem + r.off, false);
                r.used = ++park_tick;
                pos = r.pos;
                return true;
            }
        return false;
    }
    void set_rope_delta(int d) {
        for (int g = 0; g < NG; ++g) {
            QCK(cudaSetDevice(sh[g].dev));
            QCK(cudaMemcpyAsync(sh[g].rdelta, &d, 4, cudaMemcpyHostToDevice, sh[g].st));
            QCK(cudaStreamSynchronize(sh[g].st));
        }
    }
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() = default;
bool Q4Engine::load(const std::string& path, const Q4Opts& opts, std::string& err) { return p_->load(path, opts, err); }
bool Q4Engine::has_steer() const { return !p_->steer_tab.empty(); }
bool Q4Engine::set_steer(float scale, std::string& err) { return p_->set_steer(scale, err); }
float Q4Engine::steer() const { return p_->steer_scale; }
uint64_t Q4Engine::steer_key() const {
    if (p_->steer_scale == 0.f) return 0;
    uint32_t b; std::memcpy(&b, &p_->steer_scale, 4);
    uint64_t k = p_->steer_hash ^ ((uint64_t) b * 0x9E3779B97F4A7C15ull);
    return k ? k : 1;
}
const Q4Config& Q4Engine::config() const { return p_->c; }
bool Q4Engine::decode(int32_t token, int pos, float* logits, std::string& err) {
    if (token < 0 || token >= p_->c.vocab) { err = "decode: token " + std::to_string(token) + " outside the vocabulary"; return false; }

    if (pos < 0 || pos >= p_->o.max_ctx) { err = "position out of range"; return false; }
    try { p_->run_token(token, pos); p_->fetch(logits); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::prefill(const int32_t* tokens, int n, int pos, float* logits, std::string& err, const int32_t* rpos) {
    if (n <= 0) { err = "empty prefill"; return false; }
    if (pos < 0 || pos + n > p_->o.max_ctx) { err = "context full"; return false; }
    bool pict = false;
    for (int i = 0; i < n && !pict; ++i) pict = tokens[i] < 0;
    if (pict && !p_->img_rows) { err = "picture tokens without picture rows"; return false; }
    if (rpos && !p_->c.rope_sec[0]) { err = "this model has no M-RoPE sections"; return false; }
    try {
        // positions carried (picture prompts): every chunk through the batched path, which applies them
        if (n == 1 && !rpos) { p_->run_token(tokens[0], pos); p_->fetch(logits); return true; }
        for (int i = 0; i < n; i += p_->o.max_batch) {
            const int m = std::min(p_->o.max_batch, n - i);
            p_->chunk_rpos = rpos ? rpos + (size_t) 3 * i : nullptr;
            if (m == 1 && !rpos) p_->run_token(tokens[i], pos + i);
            else p_->prefill_chunk(tokens + i, m, pos + i);
            if (std::getenv("Q4_CHUNK_SYNC")) p_->sync_all();
        }
        p_->chunk_rpos = nullptr;
        p_->fetch(logits);
    } catch (const std::exception& e) { p_->chunk_rpos = nullptr; err = e.what(); return false; }
    return true;
}
int32_t Q4Engine::last_argmax() { return p_->last_am; }
void Q4Engine::reset() { p_->reset(); }
void Q4Engine::dump_print() { p_->dump_print(); }
bool Q4Engine::save_checkpoint(int slot, int pos, std::string& err) {
    if (slot < 0 || slot >= (int) p_->ck_pos.size()) { err = "bad checkpoint slot"; return false; }
    try { p_->save_ckpt(slot, pos); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::restore_checkpoint(int slot, int& pos, std::string& err) {
    if (slot < 0 || slot >= (int) p_->ck_pos.size() || p_->ck_pos[slot] < 0) { err = "bad checkpoint slot"; return false; }
    try { p_->restore_ckpt(slot); } catch (const std::exception& e) { err = e.what(); return false; }
    pos = p_->ck_pos[slot];
    return true;
}
int Q4Engine::park_checkpoint(int slot, std::string& err) {
    try { return p_->park(slot); } catch (const std::exception& e) { err = e.what(); return 0; }
}
bool Q4Engine::restore_parked(int id, int& pos, std::string& err) {
    try { if (p_->unpark(id, pos)) return true; } catch (const std::exception& e) { err = e.what(); return false; }
    err = "parked sequence no longer available";
    return false;
}
bool Q4Engine::parked_alive(int id) const { for (const auto& r : p_->parked) if (r.id == id) return true; return false; }
void Q4Engine::drop_parked(int id) {
    auto& v = p_->parked;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Impl::ParkRec& r) { return r.id == id; }), v.end());
}
bool Q4Engine::parked_data(int id, const void*& data, size_t& bytes, int& pos) const {
    for (const auto& r : p_->parked)
        if (r.id == id) { data = p_->park_mem + r.off; bytes = r.size; pos = r.pos; return true; }
    return false;
}
int Q4Engine::import_parked(const void* data, size_t bytes, int pos, std::string& err) {
    if (!p_->park_mem) { err = "no parking pool"; return 0; }
    if (pos <= 0 || pos > p_->o.max_ctx || bytes != (size_t) NG * p_->park_gpu_bytes(pos)) { err = "parked record does not match this model / context"; return 0; }
    size_t off = 0;
    if (!p_->park_alloc(bytes, off)) { err = "parking pool full"; return 0; }
    std::memcpy(p_->park_mem + off, data, bytes);
    Impl::ParkRec r; r.id = p_->park_next++; r.pos = pos; r.off = off; r.size = bytes; r.used = ++p_->park_tick;
    p_->parked.push_back(r);
    return r.id;
}
void Q4Engine::set_park_evict(bool on) { p_->park_evict = on; }
size_t Q4Engine::park_record_bytes(int pos) const { return NG * p_->park_gpu_bytes(pos); }
bool Q4Engine::park_checkpoint_file(int slot, const std::string& path, int& pos, size_t& bytes, std::string& err) {
    try { p_->park_file(slot, path, pos, bytes); return true; } catch (const std::exception& e) { err = e.what(); return false; }
}
bool Q4Engine::restore_file(const std::string& path, int pos, size_t bytes, std::string& err) {
    try { p_->unpark_file(path, pos, bytes); return true; } catch (const std::exception& e) { err = e.what(); return false; }
}
size_t Q4Engine::state_bytes() const { return NG * p_->hdr_gpu_bytes(); }
bool Q4Engine::checkpoint_state(int slot, std::vector<uint8_t>& out, std::string& err) {
    if (slot < 0 || slot >= (int) p_->ck_pos.size() || p_->ck_pos[slot] < 0) { err = "bad checkpoint slot"; return false; }
    try { p_->ckpt_state(slot, out); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::parked_state(int id, const std::string& file, int pos, std::vector<uint8_t>& out, std::string& err) {
    try { p_->rec_state(id, file, pos, out); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::restore_prefix(int id, const std::string& file, int pos, size_t bytes, int rows, const std::vector<uint8_t>& state,
                              std::string& err) {
    try { p_->restore_prefix(id, file, pos, bytes, rows, state); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
void Q4Engine::set_image_rows(const float* rows) { p_->img_rows = rows; }
bool Q4Engine::has_mtp() const { return p_->mtp; }
bool Q4Engine::prepare_speculative(std::string& err) {
    try { p_->prepare_spec(); } catch (const std::exception& e) { err = e.what(); p_->drop_spec_graphs(); return false; }
    return true;
}
int Q4Engine::max_verify() const { return Impl::VMAX; }
bool Q4Engine::verify(const int32_t* toks, int m, int pos, float* logits, int32_t* argmax, std::string& err) {
    for (int i = 0; i < m; ++i) if (toks[i] < 0 || toks[i] >= p_->c.vocab) { err = "verify: token " + std::to_string(toks[i]) + " outside the vocabulary"; return false; }

    if (m < 1 || m > Impl::VMAX) { err = "verify: bad token count"; return false; }
    if (pos + m > p_->o.max_ctx) { err = "context full"; return false; }
    if (!p_->mtp) { err = "verify needs the MTP buffers"; return false; }
    try { p_->verify_fwd(toks, m, pos, logits, argmax); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::commit(int n, std::string& err) {
    if (n < 1 || n > p_->v_M) { err = "commit: no matching verify"; return false; }
    try { p_->commit_n(n); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::spec_round(int32_t anchor, int pos, int nd, int32_t* drafts, int32_t* argmax, float* logits, std::string& err) {
    if (anchor < 0 || anchor >= p_->c.vocab) { err = "spec: token " + std::to_string(anchor) + " outside the vocabulary"; return false; }

    if (!p_->mtp) { err = "no MTP layer"; return false; }
    if (nd < 1 || nd + 1 > Impl::VMAX) { err = "spec_round: bad draft count"; return false; }
    if (pos + nd + 1 > p_->o.max_ctx) { err = "context full"; return false; }
    try {
        const double t0 = now_s();
        p_->draft(anchor, pos, nd, drafts);
        const double t1 = now_s();
        int32_t t[Impl::VMAX];
        t[0] = anchor;
        for (int i = 0; i < nd; ++i) t[1 + i] = drafts[i];
        p_->verify_fwd(t, nd + 1, pos, logits, argmax);
        if (std::getenv("Q4_TRACE")) std::fprintf(stderr, "[q4] draft %d: %.1f ms, verify %d: %.1f ms\n", nd, 1e3 * (t1 - t0), nd + 1, 1e3 * (now_s() - t1));
    } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
bool Q4Engine::draft_topk(int32_t tok, int pos, int i, int k, std::vector<std::pair<float, int32_t>>& out, std::string& err) {
    if (!p_->mtp) { err = "no MTP layer"; return false; }
    if (i < 0 || i + 1 >= Impl::VMAX) { err = "draft_topk: bad step"; return false; }
    if (pos + i >= p_->o.max_ctx) { err = "context full"; return false; }
    try { p_->draft_topk(tok, pos, i, k, out); } catch (const std::exception& e) { err = e.what(); return false; }
    return true;
}
void Q4Engine::set_rope_delta(int d) {
    try { p_->set_rope_delta(d); } catch (...) {}
}
void Q4Engine::ple_rows(int32_t tok, int pos, int32_t* rows) const { p_->ple_rows(tok, pos, rows); }

}  // namespace duet
