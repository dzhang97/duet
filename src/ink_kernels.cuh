// ink_kernels.cuh - Inkling-2-Mini decode kernels for sm_60 (fp32 math, BF16/SF4/MX8 weights, fp16 KV).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace duet {
namespace k {

constexpr int D = 2304;
constexpr int HD = 128;
constexpr int LQH = 12;           // local query heads
constexpr int LKV = 4;            // local KV heads
constexpr int GQA = LQH / LKV;    // 3
constexpr int LQD = LQH * HD;     // 1536
constexpr int LKD = LKV * HD;     // 512
constexpr int DREL = 16;
constexpr int LINTER = 576;       // local n_ff per expert
constexpr int TOPK = 8;
constexpr int REL_EXT = 1024;

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf16f(uint32_t u16) { return __uint_as_float(u16 << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum over the block; `red` holds blockDim.x/32 floats
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

// F8 E4M3FN -> float (no NaN handling: the packs carry none)
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0) return __uint_as_float(s) + (s ? -1.f : 1.f) * (float) m * (1.f / 512.f);
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
// UE8M0 -> float
__device__ __forceinline__ float ue8m0f(uint32_t e) { return e == 0 ? 5.877471754e-39f : __uint_as_float(e << 23); }
// E2M1 nibble -> 2x value via byte permute: |v| table {0,1,2,3,4,6,8,12} (x0.5 folded into the scale)
__device__ __forceinline__ float e2m1x2(uint32_t n) {
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, n & 7u);
    const float f = (float) mag;
    return (n & 8u) ? -f : f;
}

// ---------------------------------------------------------------- norms / embeddings
__global__ void k_embed_norm(const uint16_t* __restrict__ emb, const int32_t* __restrict__ tok,
                             const float* __restrict__ w, float* __restrict__ out, float eps) {
    __shared__ float red[32];
    const uint16_t* row = emb + (size_t) (*tok) * D;
    float x[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { x[i] = bf16f(row[threadIdx.x + i * 256]); ss += x[i] * x[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) out[threadIdx.x + i * 256] = x[i] * inv * w[threadIdx.x + i * 256];
}

// up to 3 independent rms norms (weights may be null -> plain normalize); in-place allowed
struct NormArgs { const float* x[3]; const float* w[3]; float* y[3]; int n; float eps; };
__global__ void k_rmsnorm3(NormArgs a) {
    __shared__ float red[32];
    const int j = blockIdx.x;
    if (j >= a.n) return;
    const float* x = a.x[j];
    float v[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) { v[i] = x[threadIdx.x + i * 256]; ss += v[i] * v[i]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + a.eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        const int d = threadIdx.x + i * 256;
        a.y[j][d] = v[i] * inv * (a.w[j] ? a.w[j][d] : 1.f);
    }
}

// Attention-Residual depth mix: out_q = sum_s softmax_s(<rms(state_s), query_q>/sqrt(D)) * rms(state_s),
// optionally followed by out_q = rmsnorm(out_q) * nw_q.
// One kernel, MIX_NB co-resident blocks (thread owns 4 columns), partial sums exchanged through global memory with an
// in-kernel grid barrier on a monotonically increasing counter (no reset needed; graph-replay safe).
constexpr int MIX_MAXS = 12, MIX_MAXQ = 4, MIX_NB = 9, MIX_T = D / 4 / MIX_NB, MIX_NV = MIX_MAXS * (MIX_MAXQ + 1);
static_assert(MIX_T == 64, "mix block size");
struct MixArgs { const float* s[MIX_MAXS]; int ns; const float* q; int nq; float* out[MIX_MAXQ]; const float* nw[MIX_MAXQ];
                 float eps; float* part; unsigned* ctr; };
__device__ __forceinline__ void grid_barrier(unsigned* ctr, unsigned nb) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned old = atomicAdd(ctr, 1u);
        const unsigned target = (old / nb + 1u) * nb;
        while ((int) (*(volatile unsigned*) ctr - target) < 0) { }
        __threadfence();
    }
    __syncthreads();
}
__device__ __forceinline__ void mix_dev(const MixArgs& a) {
    __shared__ float red[MIX_NV][MIX_T + 1];
    __shared__ float tot[MIX_NV];
    __shared__ float wsm[MIX_MAXQ][MIX_MAXS];
    __shared__ float ninv[MIX_MAXQ];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, col4 = blockIdx.x * MIX_T + t;
    const int ns = a.ns, nq = a.nq;
    float4 v[MIX_MAXS], qv[MIX_MAXQ];
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) v[s] = s < ns ? ((const float4*) a.s[s])[col4] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) qv[q] = q < nq ? ((const float4*) (a.q + (size_t) q * D))[col4] : make_float4(0.f, 0.f, 0.f, 0.f);
    // per-thread partials -> smem transpose -> thread i sums value i over the block: [s][0] = |s|^2, [s][1+q] = <s, q>
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) {
        red[s * (MIX_MAXQ + 1)][t] = v[s].x * v[s].x + v[s].y * v[s].y + v[s].z * v[s].z + v[s].w * v[s].w;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q)
            red[s * (MIX_MAXQ + 1) + 1 + q][t] = v[s].x * qv[q].x + v[s].y * qv[q].y + v[s].z * qv[q].z + v[s].w * qv[q].w;
    }
    __syncthreads();
    if (t < MIX_NV) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < MIX_T; j += 4) { acc[0] += red[t][j]; acc[1] += red[t][j + 1]; acc[2] += red[t][j + 2]; acc[3] += red[t][j + 3]; }
        a.part[blockIdx.x * MIX_NV + t] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    grid_barrier(a.ctr, MIX_NB);
    if (t < MIX_NV) {
        float x[MIX_NB];
#pragma unroll
        for (int b = 0; b < MIX_NB; ++b) x[b] = __ldcg(a.part + b * MIX_NV + t);
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < MIX_NB; ++b) sum += x[b];
        tot[t] = sum;
    }
    __syncthreads();
    // softmax weights: warp w handles queries w, w+2; lane = state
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
            for (int s = 0; s < MIX_MAXS; ++s) {
                const float ws = s < ns ? wsm[q][s] : 0.f;
                o[q].x += ws * v[s].x; o[q].y += ws * v[s].y; o[q].z += ws * v[s].z; o[q].w += ws * v[s].w;
            }
            need_norm |= a.nw[q] != nullptr;
        }
    }
    if (need_norm) {
        float* p2 = a.part + MIX_NB * MIX_NV;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q) red[q][t] = o[q].x * o[q].x + o[q].y * o[q].y + o[q].z * o[q].z + o[q].w * o[q].w;
        __syncthreads();
        if (t < MIX_MAXQ) {
            float acc = 0.f;
#pragma unroll 16
            for (int j = 0; j < MIX_T; ++j) acc += red[t][j];
            p2[blockIdx.x * MIX_MAXQ + t] = acc;
        }
        grid_barrier(a.ctr, MIX_NB);
        if (t < MIX_MAXQ) {
            float x[MIX_NB];
#pragma unroll
            for (int b = 0; b < MIX_NB; ++b) x[b] = __ldcg(p2 + b * MIX_MAXQ + t);
            float sum = 0.f;
#pragma unroll
            for (int b = 0; b < MIX_NB; ++b) sum += x[b];
            ninv[t] = rsqrtf(sum / D + a.eps);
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
        ((float4*) a.out[q])[col4] = r;
    }
}

__global__ void __launch_bounds__(MIX_T) k_mix(MixArgs a) { mix_dev(a); }
// up to 12 independent mixes, grid (MIX_NB, n): each needs its own part / ctr
struct MixMultiArgs { MixArgs m[12]; };
__global__ void __launch_bounds__(MIX_T) k_mix_multi(MixMultiArgs a) { mix_dev(a.m[blockIdx.y]); }

// All-reduce of the previous partial (P2P, per-slice flags) + short conv + residual, then the depth mix (k_mix) in the
// same 9 blocks: block b owns columns [256b, 256b + 256) for both, so the mix reads only values its own threads wrote.
struct ArMixArgs { const float* local; float* peer_recv; const float* own_recv; unsigned* peer_flag; const unsigned* own_flag;
                   const unsigned* base; int idx;
                   float* hist; const float* cw; float* cur; float* block_dst; int boundary; float* tap; MixArgs m; };
__global__ void __launch_bounds__(MIX_T) k_armix(ArMixArgs a) {
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1, b = blockIdx.x, c = 4 * (b * MIX_T + threadIdx.x);
    const float4 loc = *(const float4*) (a.local + c);
    *(float4*) (a.peer_recv + (size_t) buf * D + c) = loc;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + buf * 16 + b) = seq;
        while (*(volatile const unsigned*) (a.own_flag + buf * 16 + b) < seq) { }
        __threadfence();
    }
    __syncthreads();
    const float4 r = __ldcv((const float4*) (a.own_recv + (size_t) buf * D + c));
    const float4 x = make_float4(loc.x + r.x, loc.y + r.y, loc.z + r.z, loc.w + r.w);
    float4 h0 = *(const float4*) (a.hist + c), h1 = *(const float4*) (a.hist + D + c), h2 = *(const float4*) (a.hist + 2 * D + c);
    const float4 w0 = ((const float4*) a.cw)[c], w1 = ((const float4*) a.cw)[c + 1], w2 = ((const float4*) a.cw)[c + 2], w3 = ((const float4*) a.cw)[c + 3];
    const float s5 = 0.4472135954999579f;
    // conv sum t; the residual update rounds exactly like k_allreduce: cur + t * s5 as one FMA, block start t * s5
    float4 t;
    t.x = x.x + h0.x * w0.x + h1.x * w0.y + h2.x * w0.z + x.x * w0.w;
    t.y = x.y + h0.y * w1.x + h1.y * w1.y + h2.y * w1.z + x.y * w1.w;
    t.z = x.z + h0.z * w2.x + h1.z * w2.y + h2.z * w2.z + x.z * w2.w;
    t.w = x.w + h0.w * w3.x + h1.w * w3.y + h2.w * w3.z + x.w * w3.w;
    *(float4*) (a.hist + c) = h1; *(float4*) (a.hist + D + c) = h2; *(float4*) (a.hist + 2 * D + c) = x;
    const float4 cu = *(const float4*) (a.cur + c);
    float4 nc;
    if (a.boundary) {
        *(float4*) (a.block_dst + c) = cu;
        nc = make_float4(__fmul_rn(t.x, s5), __fmul_rn(t.y, s5), __fmul_rn(t.z, s5), __fmul_rn(t.w, s5));
    } else nc = make_float4(__fmaf_rn(t.x, s5, cu.x), __fmaf_rn(t.y, s5, cu.y), __fmaf_rn(t.z, s5, cu.z), __fmaf_rn(t.w, s5, cu.w));
    *(float4*) (a.cur + c) = nc;
    if (a.tap) *(float4*) (a.tap + c) = nc;
    if (a.m.ns) mix_dev(a.m);
}

// ---------------------------------------------------------------- loop controllers (rank 64)
// gate[c][r] = <Wd_c[r], [rms(cur_c), rms(msg_c)]>   grid (64, nctrl), 256 threads
struct CtrlArgs { const float* cur[4]; const float* msg[4]; const float* wd[4]; const float* wg[4]; const float* wf[4];
                  float* gate[4]; float* out[4]; float eps; };
__global__ void __launch_bounds__(256) k_ctrl_down(CtrlArgs a) {
    const int c = blockIdx.y, r = blockIdx.x;
    const float* cu = a.cur[c];
    const float* ms = a.msg[c];
    const float* w = a.wd[c] + (size_t) r * 2 * D;
    float s1 = 0.f, s2 = 0.f, d1 = 0.f, d2 = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float x = cu[i], m = ms[i];
        s1 += x * x; s2 += m * m;
        d1 += w[i] * x; d2 += w[D + i] * m;
    }
    s1 = warp_sum(s1); s2 = warp_sum(s2); d1 = warp_sum(d1); d2 = warp_sum(d2);
    __shared__ float r4[8][4];
    const int wi = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { r4[wi][0] = s1; r4[wi][1] = s2; r4[wi][2] = d1; r4[wi][3] = d2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { t0 += r4[i][0]; t1 += r4[i][1]; t2 += r4[i][2]; t3 += r4[i][3]; }
        a.gate[c][r] = t2 * rsqrtf(t0 / D + a.eps) + t3 * rsqrtf(t1 / D + a.eps);
    }
}
// Message half of the controller gates, once per pass for every core layer (the messages depend only on the bank):
// mt[c][r] = <Wd_c[r][D:], msg_c> and mt[c][64] = |msg_c|^2, reduced exactly as in k_ctrl_down. grid (64, nctrl)
struct CtrlMsgArgs { const float* msg[48]; const float* wd[48]; float* mt; };
__global__ void __launch_bounds__(256) k_ctrl_msg(CtrlMsgArgs a) {
    const int c = blockIdx.y, r = blockIdx.x;
    const float* ms = a.msg[c];
    const float* w = a.wd[c] + (size_t) r * 2 * D;
    float s2 = 0.f, d2 = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) { const float m = ms[i]; s2 += m * m; d2 += w[D + i] * m; }
    s2 = warp_sum(s2); d2 = warp_sum(d2);
    __shared__ float r2[8][2];
    const int wi = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { r2[wi][0] = s2; r2[wi][1] = d2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t1 = 0.f, t3 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { t1 += r2[i][0]; t3 += r2[i][1]; }
        a.mt[c * 65 + r] = t3;
        if (r == 0) a.mt[c * 65 + 64] = t1;
    }
}
// Controllers with the message halves precomputed (k_ctrl_msg): k_ctrl_down2 = cur half of the gate (grid (64, nc)),
// k_ctrl_out2 = out rows (warp per d, grid (D/8, nc)) and, in the last block of each controller, y_c = rmsnorm(out_c) * nw_c.
// Every reduction runs in the same order as k_ctrl_down / k_ctrl_out / k_rmsnorm3 (bit-identical results).
struct CtrlXArgs { const float* cur[4]; const float* msg[4]; const float* mt[4]; const float* wd[4]; const float* wg[4];
                   const float* wf[4]; const float* nw[4]; float* y[4]; float* gate; float* out[4]; float eps; unsigned* ctr; };
__global__ void __launch_bounds__(256) k_ctrl_down2(CtrlXArgs a) {
    __shared__ float r4[8][2];
    const int c = blockIdx.y, r = blockIdx.x, wi = threadIdx.x >> 5, l = threadIdx.x & 31;
    const float* cu = a.cur[c];
    const float* w = a.wd[c] + (size_t) r * 2 * D;
    float s1 = 0.f, d1 = 0.f;
    for (int i = threadIdx.x; i < D; i += 256) { const float x = cu[i]; s1 += x * x; d1 += w[i] * x; }
    s1 = warp_sum(s1); d1 = warp_sum(d1);
    if (l == 0) { r4[wi][0] = s1; r4[wi][1] = d1; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.f, t2 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { t0 += r4[i][0]; t2 += r4[i][1]; }
        const float t3 = a.mt[c][r], t1 = a.mt[c][64];
        a.gate[c * 64 + r] = t2 * rsqrtf(t0 / D + a.eps) + t3 * rsqrtf(t1 / D + a.eps);
    }
}
__global__ void __launch_bounds__(256) k_ctrl_out2(CtrlXArgs a) {
    __shared__ bool last;
    __shared__ float red[32];
    const int c = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    {
        const int d = blockIdx.x * 8 + w;
        const float* g = a.gate + c * 64;
        const float g0 = g[l], g1 = g[l + 32];
        const float* wg = a.wg[c] + (size_t) d * 64;
        const float* wf = a.wf[c] + (size_t) d * 64;
        const float sg = warp_sum(wg[l] * g0 + wg[l + 32] * g1);
        const float sf = warp_sum(wf[l] * g0 + wf[l + 32] * g1);
        if (l == 0) a.out[c][d] = (1.f - tanhf(sf)) * a.cur[c][d] + tanhf(sg) * a.msg[c][d];
    }
    // the last block of each controller normalizes it (y must not alias any cur / msg)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(a.ctr + c, 1u) == gridDim.x - 1u;
        if (last) a.ctr[c] = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    float v[D / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < D / 256; ++i) v[i] = __ldcg(a.out[c] + threadIdx.x + i * 256);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) ss += v[i] * v[i];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / D + a.eps);
#pragma unroll
    for (int i = 0; i < D / 256; ++i) {
        const int d = threadIdx.x + i * 256;
        a.y[c][d] = v[i] * inv * a.nw[c][d];
    }
}
// out[c][d] = (1 - tanh(<Wf[d], g>)) * cur[d] + tanh(<Wg[d], g>) * msg[d]   (warp per d), grid (D/8, nctrl)
__global__ void k_ctrl_out(CtrlArgs a) {
    const int c = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + w;
    const float* g = a.gate[c];
    const float g0 = g[l], g1 = g[l + 32];
    const float* wg = a.wg[c] + (size_t) d * 64;
    const float* wf = a.wf[c] + (size_t) d * 64;
    const float sg = warp_sum(wg[l] * g0 + wg[l + 32] * g1);
    const float sf = warp_sum(wf[l] * g0 + wf[l + 32] * g1);
    if (l == 0) a.out[c][d] = (1.f - tanhf(sf)) * a.cur[c][d] + tanhf(sg) * a.msg[c][d];
}

// ---------------------------------------------------------------- GEMV (M = 1), warp per row, fp32 accumulate
// fmt 0: bf16 rows, fmt 1: f32 rows. cols % 8 == 0. Optional softcap epilogue.
struct GemvSeg { const void* W; const float* x; float* y; int rows, cols, fmt, blk0; };
constexpr int GEMV_MAXSEG = 10, GEMV_WARPS = 8;
struct GemvArgs { GemvSeg s[GEMV_MAXSEG]; int nseg; float softcap; };
__global__ void __launch_bounds__(GEMV_WARPS * 32) k_gemv(GemvArgs a) {
    int si = 0;
#pragma unroll 1
    for (int i = 1; i < a.nseg; ++i) if ((int) blockIdx.x >= a.s[i].blk0) si = i;
    const GemvSeg& s = a.s[si];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int row = ((int) blockIdx.x - s.blk0) * GEMV_WARPS + w;
    if (row >= s.rows) return;
    const float4* x4 = (const float4*) s.x;
    float acc = 0.f;
    if (s.fmt == 0) {
        const uint4* wr = (const uint4*) ((const uint16_t*) s.W + (size_t) row * s.cols);
        for (int i = l; i < s.cols / 8; i += 32) {
            const uint4 u = __ldg(wr + i);
            const float4 xa = __ldg(x4 + 2 * i), xb = __ldg(x4 + 2 * i + 1);
            acc += bf16f(u.x & 0xffff) * xa.x + bf16f(u.x >> 16) * xa.y + bf16f(u.y & 0xffff) * xa.z + bf16f(u.y >> 16) * xa.w
                 + bf16f(u.z & 0xffff) * xb.x + bf16f(u.z >> 16) * xb.y + bf16f(u.w & 0xffff) * xb.z + bf16f(u.w >> 16) * xb.w;
        }
    } else {
        const float4* wr = (const float4*) ((const float*) s.W + (size_t) row * s.cols);
        for (int i = l; i < s.cols / 4; i += 32) {
            const float4 u = __ldg(wr + i), xa = __ldg(x4 + i);
            acc += u.x * xa.x + u.y * xa.y + u.z * xa.z + u.w * xa.w;
        }
    }
    acc = warp_sum(acc);
    if (l == 0) s.y[row] = a.softcap > 0.f ? a.softcap * tanhf(acc / a.softcap) : acc;
}

// ---------------------------------------------------------------- attention: fused prep + split-K decode
// Grid (kv head, split) with a fixed split count; split size = max(ATT_CHUNK, ceil(nkeys / nsplit)) so short contexts
// spread over many blocks and long ones stay within the grid. Every block clips/scales its 3 query heads and the
// relative query; the block that owns the newest key also runs the K/V short conv + clip/norm, appends the key to the
// cache and shifts the conv history. Bias for distance < 1024 = <r_h, relpT[dist]> (relpT: [1024][16]), folded into
// the score reduction (lane j of a key group adds components 2j, 2j+1).
constexpr int ATT_CHUNK = 64, ATT_T = 128;
struct Attn2Args {
    const float* q; const float* r;               // raw projections [12*128], [12*16]
    const float* qclip; const float* rclip;
    const float* relpT;                           // [1024][16]
    const float* kraw; const float* vraw;         // [512]
    const float* kdyn; const float* vdyn;         // [4*4] or null (SWA)
    const float* kw; const float* vw;             // static conv [512][4] (index 0 = lag 3)
    float* khist; float* vhist;                   // [3][512]
    __half* kc; __half* vc;                       // cache of this visit: [cap][4][128]
    const int* pos; int cap; int ring; int global; int nsplit;   // cap: window (SWA) or max_ctx; ring: cache slots
    float qk_clip, rel_clip, alpha, eps; int log_floor;
    float* pm; float* pl; float* po;              // [12][nsplit], [12][nsplit], [12][nsplit][128]
};
__device__ __forceinline__ void attn_span(int pos, int cap, int global, int nsplit, int& k_start, int& per, int& nact) {
    k_start = global ? 0 : max(0, pos - cap + 1);
    const int nkeys = pos - k_start + 1;
    per = max(ATT_CHUNK, (nkeys + nsplit - 1) / nsplit);
    nact = (nkeys + per - 1) / per;
}
__global__ void __launch_bounds__(ATT_T) k_attn(Attn2Args a) {
    __shared__ float qs[GQA][HD];
    __shared__ float rr[GQA][DREL];
    __shared__ float red[4][8];
    __shared__ __align__(16) float knew[HD], vnew[HD];
    __shared__ float sm[ATT_T / 8][GQA], sl[ATT_T / 8][GQA];
    __shared__ float so[ATT_T / 8][GQA][HD];
    const int kvh = blockIdx.x, sp = blockIdx.y, t = threadIdx.x, w = t >> 5, l = t & 31;
    const int pos = *a.pos;
    int k_start, per, nact;
    attn_span(pos, a.cap, a.global, a.nsplit, k_start, per, nact);
    if (sp >= nact) return;
    const int k0 = k_start + sp * per, k1 = min(pos + 1, k0 + per);
    const bool owns_new = k1 == pos + 1;
    const int qh0 = kvh * GQA;
    const float tau = a.global ? 1.f + a.alpha * logf(fmaxf(1.f, (float) (pos + 1) / (float) a.log_floor)) : 1.f;
    // --- query / relative-query clip (thread t = dim t of each of the 3 heads)
    float qv[GQA], rv[GQA];
    float part[8];
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        qv[h] = a.q[(qh0 + h) * HD + t] * a.qclip[(qh0 + h) * HD + t];
        rv[h] = t < DREL ? a.r[(qh0 + h) * DREL + t] * a.rclip[(qh0 + h) * DREL + t] : 0.f;
        part[h] = qv[h] * qv[h]; part[3 + h] = rv[h] * rv[h];
    }
    // --- new K/V (owner block only): conv over raw history
    float kx = 0.f, vx = 0.f;
    const int c = kvh * HD + t;
    if (owns_new) {
        const float scale = a.global ? (1.f / 3.f) : rsqrtf(5.f);
#pragma unroll
        for (int which = 0; which < 2; ++which) {
            const float* raw = which ? a.vraw : a.kraw;
            const float* sw = (which ? a.vw : a.kw) + (size_t) c * 4;
            float* hist = which ? a.vhist : a.khist;
            const float x = raw[c], h0 = hist[c], h1 = hist[LKD + c], h2 = hist[2 * LKD + c];
            float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + x * sw[3];
            if (a.global) {
                const float* dt = (which ? a.vdyn : a.kdyn) + kvh * 4;
                acc += x * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
            }
            hist[c] = h1; hist[LKD + c] = h2; hist[2 * LKD + c] = x;
            (which ? vx : kx) = (x + acc) * scale;
        }
    }
    part[6] = kx * kx; part[7] = vx * vx;
#pragma unroll
    for (int i = 0; i < 8; ++i) part[i] = warp_sum(part[i]);
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) red[w][i] = part[i];
    }
    __syncthreads();
    float tot[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    const float isd = 0.08838834764831845f;  // 1/sqrt(128)
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        qs[h][t] = qv[h] * fminf(1.f, a.qk_clip / (sqrtf(tot[h]) + 1e-6f)) * tau * isd;
        if (t < DREL) rr[h][t] = rv[h] * fminf(1.f, a.rel_clip / (sqrtf(tot[3 + h]) + 1e-6f)) * tau;
    }
    if (owns_new) {
        const float ky = kx * fminf(1.f, a.qk_clip / (sqrtf(tot[6]) + 1e-6f));
        const float vy = vx * rsqrtf(tot[7] / HD + a.eps);
        const __half kh = __float2half(ky), vh = __float2half(vy);
        const size_t slot = (size_t) (pos % a.ring) * LKD + c;
        a.kc[slot] = kh; a.vc[slot] = vh;
        knew[t] = __half2float(kh); vnew[t] = __half2float(vh);   // the cached (rounded) values
    }
    __syncthreads();
    // --- keys: 16 groups of 8 lanes; lane j owns dims [16j, 16j+16) and bias components 2j, 2j+1
    const int grp = t >> 3, j = t & 7;
    float q[GQA][16], o[GQA][16], m[GQA], lsum[GQA], r0[GQA], r1[GQA];
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        m[h] = -1e30f; lsum[h] = 0.f; r0[h] = rr[h][2 * j]; r1[h] = rr[h][2 * j + 1];
#pragma unroll
        for (int d = 0; d < 16; ++d) { q[h][d] = qs[h][j * 16 + d]; o[h][d] = 0.f; }
    }
    for (int kp = k0 + grp; kp < k1; kp += ATT_T / 8) {
        float kf[16], vf[16];
        if (kp == pos) {
#pragma unroll
            for (int d = 0; d < 16; ++d) { kf[d] = knew[j * 16 + d]; vf[d] = vnew[j * 16 + d]; }
        } else {
            const size_t row = ((size_t) (kp % a.ring) * LKV + kvh) * HD + j * 16;
            const uint4* kr = (const uint4*) (a.kc + row);
            const uint4* vr = (const uint4*) (a.vc + row);
            const uint4 ka = kr[0], kb = kr[1], va = vr[0], vb = vr[1];
            const __half2* k2a = (const __half2*) &ka; const __half2* k2b = (const __half2*) &kb;
            const __half2* v2a = (const __half2*) &va; const __half2* v2b = (const __half2*) &vb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __half22float2(k2a[i]); kf[2 * i] = f.x; kf[2 * i + 1] = f.y;
                f = __half22float2(k2b[i]); kf[8 + 2 * i] = f.x; kf[8 + 2 * i + 1] = f.y;
                f = __half22float2(v2a[i]); vf[2 * i] = f.x; vf[2 * i + 1] = f.y;
                f = __half22float2(v2b[i]); vf[8 + 2 * i] = f.x; vf[8 + 2 * i + 1] = f.y;
            }
        }
        const int dist = pos - kp;
        float2 rp = make_float2(0.f, 0.f);
        if (dist < REL_EXT) rp = *(const float2*) (a.relpT + (size_t) dist * DREL + 2 * j);
        float s[GQA];
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            float d0 = r0[h] * rp.x + r1[h] * rp.y;
#pragma unroll
            for (int d = 0; d < 16; ++d) d0 += q[h][d] * kf[d];
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 4);
            s[h] = d0;
        }
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            const float mn = fmaxf(m[h], s[h]);
            const float cc = __expf(m[h] - mn), p = __expf(s[h] - mn);
            lsum[h] = lsum[h] * cc + p;
#pragma unroll
            for (int d = 0; d < 16; ++d) o[h][d] = o[h][d] * cc + p * vf[d];
            m[h] = mn;
        }
    }
    // --- merge the 16 groups
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        if (j == 0) { sm[grp][h] = m[h]; sl[grp][h] = lsum[h]; }
#pragma unroll
        for (int d = 0; d < 16; ++d) so[grp][h][j * 16 + d] = o[h][d];
    }
    __syncthreads();
    for (int i = t; i < GQA * HD; i += ATT_T) {
        const int h = i / HD, d = i % HD;
        float M = -1e30f;
        for (int g = 0; g < ATT_T / 8; ++g) M = fmaxf(M, sm[g][h]);
        float L = 0.f, O = 0.f;
        for (int g = 0; g < ATT_T / 8; ++g) {
            const float cc = sm[g][h] > -1e29f ? __expf(sm[g][h] - M) : 0.f;
            L += cc * sl[g][h]; O += cc * so[g][h][d];
        }
        const int qh = qh0 + h;
        a.po[((size_t) qh * a.nsplit + sp) * HD + d] = O;
        if (d == 0) { a.pm[qh * a.nsplit + sp] = M; a.pl[qh * a.nsplit + sp] = L; }
    }
}
// merge the active splits + sink (zero value) + normalize + sigmoid(gate)   grid 12, 128 threads
__global__ void k_attn_merge2(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                              const float* __restrict__ sink, const float* __restrict__ gate, float* __restrict__ out,
                              const int* __restrict__ ppos, int cap, int global, int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    int k_start, per, nact;
    attn_span(*ppos, cap, global, nsplit, k_start, per, nact);
    float M = sink[h];
    for (int s = 0; s < nact; ++s) M = fmaxf(M, pm[h * nsplit + s]);
    float L = __expf(sink[h] - M), O = 0.f;
    for (int s = 0; s < nact; ++s) {
        const float cc = __expf(pm[h * nsplit + s] - M);
        L += cc * pl[h * nsplit + s];
        O += cc * po[((size_t) h * nsplit + s) * HD + d];
    }
    const float g = gate[h * HD + d];
    out[h * HD + d] = (O / L) * (1.f / (1.f + __expf(-g)));
}

// ---------------------------------------------------------------- P2P all-reduce of n floats between the two GPUs
// Ping-pong buffers; seq comes from a device counter so captured graphs stay valid across tokens.
// Fused epilogue (hist != null): a = (sum + conv4(sum)) / sqrt(5); boundary: block_dst = cur, cur = a; else cur += a.
struct ArArgs { const float* local; float* out; float* peer_recv; float* own_recv; unsigned* peer_flag; unsigned* own_flag;
                const unsigned* base; int idx; int n;
                float* hist; const float* cw; float* cur; float* block_dst; int boundary; };
__global__ void __launch_bounds__(1024) k_allreduce(ArArgs a) {
    const unsigned seq = (*a.base) * 1024u + (unsigned) a.idx + 1u;
    const int buf = a.idx & 1;
    float* pr = a.peer_recv + (size_t) buf * a.n;
    const float* orc = a.own_recv + (size_t) buf * a.n;
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) pr[i] = a.local[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) (a.peer_flag + buf) = seq;
        unsigned v;
        do { v = *(volatile unsigned*) (a.own_flag + buf); } while (v < seq);
        __threadfence();
    }
    __syncthreads();
    for (int c = threadIdx.x; c < a.n; c += blockDim.x) {
        const float xv = a.local[c] + *(volatile const float*) (orc + c);
        if (!a.hist) { a.out[c] = xv; continue; }
        float* hist = a.hist;
        const float h0 = hist[c], h1 = hist[D + c], h2 = hist[2 * D + c];
        const float4 sw = ((const float4*) a.cw)[c];
        const float av = (xv + h0 * sw.x + h1 * sw.y + h2 * sw.z + xv * sw.w) * 0.4472135954999579f;
        hist[c] = h1; hist[D + c] = h2; hist[2 * D + c] = xv;
        const float r = a.cur[c];
        if (a.boundary) { a.block_dst[c] = r; a.cur[c] = av; }
        else a.cur[c] = r + av;
    }
}
__global__ void k_step_begin(unsigned* base) { if (threadIdx.x == 0) *base += 1u; }

// ---------------------------------------------------------------- post-attention / post-MLP short conv + residual
// a = (x + conv4(x)) / sqrt(5); boundary: block_dst = cur, cur = a; else cur = cur + a
__global__ void k_sconv_res(const float* __restrict__ x, float* __restrict__ hist, const float* __restrict__ w,
                            float* __restrict__ cur, float* __restrict__ block_dst, int boundary) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const float xv = x[c], h0 = hist[c], h1 = hist[D + c], h2 = hist[2 * D + c];
    const float* sw = w + (size_t) c * 4;
    const float av = (xv + h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + xv * sw[3]) * 0.4472135954999579f;
    hist[c] = h1; hist[D + c] = h2; hist[2 * D + c] = xv;
    const float r = cur[c];
    if (boundary) { block_dst[c] = r; cur[c] = av; }
    else cur[c] = r + av;
}

// ---------------------------------------------------------------- router: sigmoid + bias top-8 (one warp)
__device__ __forceinline__ void topk_warp(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
                       float* __restrict__ wts, int n_exp, float route_scale) {
    const int l = threadIdx.x & 31;
    float pr[4], sel[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = l + 32 * i;
        pr[i] = e < n_exp ? 1.f / (1.f + __expf(-__ldcg(logits + e))) : 0.f;
        sel[i] = e < n_exp ? pr[i] + bias[e] : -1e30f;
    }
    float wsum = 0.f, my_p = 0.f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = sel[0]; int bi = l;
#pragma unroll
        for (int i = 1; i < 4; ++i) if (sel[i] > bv) { bv = sel[i]; bi = l + 32 * i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        // owner lane of bi: (bi & 31), slot bi >> 5
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (l + 32 * i == bi) { p = pr[i]; sel[i] = -1e30f; }
        p = __shfl_sync(0xffffffffu, p, bi & 31);
        wsum += p;
        if (l == k) { my_id = bi; my_p = p; }
    }
    if (l < TOPK) { ids[l] = my_id; wts[l] = my_p * route_scale / (wsum + 1e-20f); }
}
// rank-based top-8 over 128 experts (thread i < 128 = expert i; all threads of the block call it): the same selection
// order (descending sigmoid + bias, lower index first on ties) and the same weights as topk_warp
__device__ __forceinline__ void topk_block128(const float* logits, const float* __restrict__ bias, int* ids, float* wts, float route_scale) {
    __shared__ float ssel[128], sp[TOPK]; __shared__ int sid[TOPK];
    const int i = threadIdx.x;
    float p = 0.f, sel = 0.f;
    if (i < 128) {
        p = 1.f / (1.f + __expf(-__ldcg(logits + i)));
        sel = p + bias[i];
        ssel[i] = sel;
    }
    __syncthreads();
    if (i < 128) {
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < 128; ++j) { const float o = ssel[j]; rank += (o > sel) | ((o == sel) & (j < i)); }
        if (rank < TOPK) { sid[rank] = i; sp[rank] = p; }
    }
    __syncthreads();
    if (i < TOPK) {
        float wsum = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) wsum += sp[k];
        ids[i] = sid[i]; wts[i] = sp[i] * route_scale / (wsum + 1e-20f);
    }
}
__global__ void k_topk(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
                       float* __restrict__ wts, int n_exp, float route_scale) {
    const int l = threadIdx.x;
    float pr[4], sel[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = l + 32 * i;
        pr[i] = e < n_exp ? 1.f / (1.f + __expf(-logits[e])) : 0.f;
        sel[i] = e < n_exp ? pr[i] + bias[e] : -1e30f;
    }
    float wsum = 0.f, my_p = 0.f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = sel[0]; int bi = l;
#pragma unroll
        for (int i = 1; i < 4; ++i) if (sel[i] > bv) { bv = sel[i]; bi = l + 32 * i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        // owner lane of bi: (bi & 31), slot bi >> 5
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (l + 32 * i == bi) { p = pr[i]; sel[i] = -1e30f; }
        p = __shfl_sync(0xffffffffu, p, bi & 31);
        wsum += p;
        if (l == k) { my_id = bi; my_p = p; }
    }
    if (l < TOPK) { ids[l] = my_id; wts[l] = my_p * route_scale / (wsum + 1e-20f); }
}

// router logits (f32 weights, warp per expert row) + top-8 by the last block to finish (monotonic counter)
constexpr int ROUTER_NB = 16;
// v3: 32 blocks of 4 warps, every load issued up front, x through the read-only path, rank-based top-8 (same results)
__global__ void __launch_bounds__(128) k_router3(const float* __restrict__ W, const float* __restrict__ x, float* logits,
                                                 const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
                                                 unsigned* ctr, float route_scale) {
    __shared__ bool last;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, row = blockIdx.x * 4 + w;
    const float4* wr = (const float4*) (W + (size_t) row * D);
    const float4* x4 = (const float4*) x;
    float4 u[18], xv[18];
#pragma unroll
    for (int k = 0; k < 18; ++k) { u[k] = __ldg(wr + l + 32 * k); xv[k] = __ldg(x4 + l + 32 * k); }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 18; ++k) acc += u[k].x * xv[k].x + u[k].y * xv[k].y + u[k].z * xv[k].z + u[k].w * xv[k].w;
    acc = warp_sum(acc);
    if (l == 0) logits[row] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); last = (atomicAdd(ctr, 1u) % 32u) == 31u; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    topk_block128(logits, bias, ids, wts, route_scale);
}
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ W, const float* __restrict__ x, float* logits,
                                                 const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
                                                 unsigned* ctr, float route_scale) {
    __shared__ __align__(16) float4 xs[D / 4];
    __shared__ bool last;
    for (int i = threadIdx.x; i < D / 4; i += 256) xs[i] = ((const float4*) x)[i];
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, row = blockIdx.x * 8 + w;
    const float4* wr = (const float4*) (W + (size_t) row * D);
    float acc = 0.f;
#pragma unroll 6
    for (int i = l; i < D / 4; i += 32) {
        const float4 u = __ldg(wr + i), xv = xs[i];
        acc += u.x * xv.x + u.y * xv.y + u.z * xv.z + u.w * xv.w;
    }
    acc = warp_sum(acc);
    if (l == 0) logits[row] = acc;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = (atomicAdd(ctr, 1u) % ROUTER_NB) == ROUTER_NB - 1;
    __syncthreads();
    if (last && w == 0) {
        __threadfence();
        topk_warp(logits, bias, ids, wts, ROUTER_NB * 8, route_scale);
    }
}

// ---------------------------------------------------------------- experts (local half of n_ff per GPU)
// Expert layout per GPU (bytes): SF4: gu_p[1152][1152] gu_s[1152][144] dn_p[2304][288] dn_s[2304][36]
//                                MX8: gu_w[1152][2304] gu_s[1152][72]  dn_w[2304][576] dn_s[2304][18]
struct ExpArgs {
    const uint8_t* base; size_t stride; int fmt;   // fmt 0 SF4, 1 MX8
    const float2* outer;                           // [128] (gate/up outer, down outer) for SF4
    const int* ids; const float* wts;
    const float* x; float* act;                    // act [8][576]
    float* y;                                      // [2304] partial
    float situ_beta, situ_lb;
};
__device__ __forceinline__ float situ(float g, float u, float beta, float lb) {
    const float sig = 1.f / (1.f + __expf(-g));
    return beta * tanhf(g / beta) * sig * (lb * tanhf(u / lb));
}
// E2M1 nibble -> float with integer ops only (Pascal's I2F is quarter rate)
__device__ __forceinline__ float e2m1f(uint32_t n) {
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    const uint32_t mag = e ? (((e + 126u) << 23) | (m << 22)) : (m ? (126u << 23) : 0u);
    return __uint_as_float(mag | ((n & 8u) << 28));
}
// 32 E2M1 weights in a uint4 (byte b = cols 2b, 2b+1) dotted with x[0..32)
__device__ __forceinline__ float dot32_e2m1(const uint4 w, const float* x, float s_lo, float s_hi) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float lo = 0.f, hi = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) acc += e2m1f(ww[i] >> (4 * nb)) * x[8 * i + nb];
        if (i < 2) lo += acc; else hi += acc;
    }
    return lo * s_lo + hi * s_hi;
}
// 16 E4M3 weights in a uint4 dotted with x[0..16)
__device__ __forceinline__ float dot16_e4m3(const uint4 w, const float* x) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc += e4m3f((ww[i] >> (8 * b)) & 0xffu) * x[4 * i + b];
    return acc;
}

// Lane-contiguous 4-byte words: consecutive lanes read consecutive words of a row (coalesced) and the matching
// activations are contiguous across lanes (no shared-memory bank conflicts). Weights decode through byte tables in
// shared memory (SF4: one byte -> both E2M1 values; MX8: one byte -> E4M3 value), fp32 math (exact).
__device__ __forceinline__ float e2m1_val(uint32_t n) {
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    const uint32_t mag = e ? (((e + 126u) << 23) | (m << 22)) : (m ? (126u << 23) : 0u);
    return __uint_as_float(mag | ((n & 8u) << 28));
}
struct ExpLuts { float2 e2m1[256]; float e4m3[256]; };
__device__ __forceinline__ void exp_luts_init(ExpLuts& L) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        L.e2m1[i] = make_float2(e2m1_val(i & 15u), e2m1_val(i >> 4));
        L.e4m3[i] = e4m3f((uint32_t) i);
    }
}
// 8 SF4 weights (one word) . x[0..8)
__device__ __forceinline__ float sf4_word(const ExpLuts& L, uint32_t W, const float4 x0, const float4 x1) {
    const float2 a = L.e2m1[W & 0xffu], b = L.e2m1[(W >> 8) & 0xffu], c = L.e2m1[(W >> 16) & 0xffu], d = L.e2m1[W >> 24];
    return a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w + c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
}
// 4 MX8 weights (one word) . x[0..4)
__device__ __forceinline__ float mx8_word(const ExpLuts& L, uint32_t W, const float4 x) {
    return L.e4m3[W & 0xffu] * x.x + L.e4m3[(W >> 8) & 0xffu] * x.y + L.e4m3[(W >> 16) & 0xffu] * x.z + L.e4m3[W >> 24] * x.w;
}

// warp per (expert slot, pair p): rows 2p (gate) and 2p+1 (up) of the local interleaved gate/up block
__global__ void __launch_bounds__(256) k_exp_gu(ExpArgs a) {
    __shared__ ExpLuts L;
    __shared__ __align__(16) float4 xs[D / 4];
    exp_luts_init(L);
    for (int i = threadIdx.x; i < D / 4; i += 256) xs[i] = ((const float4*) a.x)[i];
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    float g = 0.f, u = 0.f;
    if (a.fmt == 0) {          // SF4: 288 words per row, E4M3 scale per 2 words
        const uint32_t* gp = (const uint32_t*) (E + (size_t) (2 * p) * 1152);
        const uint32_t* up = gp + 288;
        const uint8_t* gs = E + 1152 * 1152 + (size_t) (2 * p) * 144;
#pragma unroll 3
        for (int it = 0; it < 9; ++it) {
            const int w = it * 32 + l;
            const uint32_t G = __ldg(gp + w), U = __ldg(up + w);
            const float4 x0 = xs[2 * w], x1 = xs[2 * w + 1];
            g += sf4_word(L, G, x0, x1) * L.e4m3[gs[w >> 1]];
            u += sf4_word(L, U, x0, x1) * L.e4m3[gs[144 + (w >> 1)]];
        }
        g = warp_sum(g) * a.outer[e].x;
        u = warp_sum(u) * a.outer[e].x;
    } else {                   // MX8: 576 words per row, UE8M0 scale per 8 words
        const uint32_t* gp = (const uint32_t*) (E + (size_t) (2 * p) * 2304);
        const uint32_t* up = gp + 576;
        const uint8_t* gs = E + 1152 * 2304 + (size_t) (2 * p) * 72;
#pragma unroll 3
        for (int it = 0; it < 18; ++it) {
            const int w = it * 32 + l;
            const float4 x = xs[w];
            g += mx8_word(L, __ldg(gp + w), x) * ue8m0f(gs[w >> 3]);
            u += mx8_word(L, __ldg(up + w), x) * ue8m0f(gs[72 + (w >> 3)]);
        }
        g = warp_sum(g); u = warp_sum(u);
    }
    if (l == 0) a.act[k * LINTER + p] = situ(g, u, a.situ_beta, a.situ_lb);
}
// warp per output row r: y[r] = sum_k w_k * <down_k[r, local 576], act_k>; 16 rows per 512-thread block
constexpr int DN_T = 512;
__global__ void __launch_bounds__(DN_T) k_exp_dn(ExpArgs a) {
    __shared__ ExpLuts L;
    __shared__ __align__(16) float4 sact[TOPK * LINTER / 4];
    __shared__ const uint8_t* sbase[TOPK];
    __shared__ float sw[TOPK];
    exp_luts_init(L);
    for (int i = threadIdx.x; i < TOPK * LINTER / 4; i += DN_T) sact[i] = ((const float4*) a.act)[i];
    if (threadIdx.x < TOPK) {
        const int e = a.ids[threadIdx.x];
        sbase[threadIdx.x] = a.base + (size_t) e * a.stride;
        sw[threadIdx.x] = a.wts[threadIdx.x] * (a.fmt == 0 ? a.outer[e].y : 1.f);
    }
    __syncthreads();
    const int r = blockIdx.x * (DN_T / 32) + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (r >= D) return;
    float acc = 0.f;
    if (a.fmt == 0) {          // 72 words (8 weights) per expert row, scale per 2 words
        for (int c = l; c < TOPK * 72; c += 32) {
            const int k = c / 72, w = c - k * 72;
            const uint8_t* E = sbase[k];
            const uint32_t W = __ldg((const uint32_t*) (E + 1152 * 1152 + 1152 * 144 + (size_t) r * 288) + w);
            const float sc = L.e4m3[E[1152 * 1152 + 1152 * 144 + 2304 * 288 + (size_t) r * 36 + (w >> 1)]];
            const int xi = (k * LINTER + w * 8) / 4;
            acc += sf4_word(L, W, sact[xi], sact[xi + 1]) * sc * sw[k];
        }
    } else {                   // 144 words (4 weights) per expert row, scale per 8 words
        for (int c = l; c < TOPK * 144; c += 32) {
            const int k = c / 144, w = c - k * 144;
            const uint8_t* E = sbase[k];
            const uint32_t W = __ldg((const uint32_t*) (E + 1152 * 2304 + 1152 * 72 + (size_t) r * 576) + w);
            const float sc = ue8m0f(E[1152 * 2304 + 1152 * 72 + 2304 * 576 + (size_t) r * 18 + (w >> 3)]);
            acc += mx8_word(L, W, sact[(k * LINTER) / 4 + w]) * sc * sw[k];
        }
    }
    acc = warp_sum(acc);
    if (l == 0) a.y[r] = acc;
}

// ---------------------------------------------------------------- SF4 experts, decode (v2)
// Bandwidth-oriented SF4 expert GEMVs. Every lane reads whole 16-byte chunks (32 weights, two E4M3 scale groups), all
// of its chunks issued up front. Nibbles decode by warp shuffle (sf4_chunk); activations sit in shared memory padded by
// 4 floats per 32 (float4 reads of different chunks by neighbouring lanes are conflict-free). fp32 math; per-chunk partial sums are combined per scale
// group exactly as before (sum of 16 products, times scale).
struct Sf4Lut { float e4m3[256]; };
__device__ __forceinline__ void sf4_lut_init(Sf4Lut& L) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) L.e4m3[i] = e4m3f((uint32_t) i);
}
__device__ __forceinline__ int xpad(int k) { return k + ((k >> 5) << 2); }   // padded index of activation k
// 32 weights (one uint4) . x[0..32) (x padded, 16-byte aligned, 32 consecutive floats), two scale groups.
// E2M1 decode by warp shuffle: lane j holds e2m1(j & 15) in `lv`; shfl.idx only uses the low 5 bits of the source lane,
// so W >> 4n selects nibble n's value without masking (all 32 lanes must be active).
__device__ __forceinline__ float sf4_chunk(const Sf4Lut& L, float lv, uint4 u, const float* x, uint32_t sc2) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float s[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint32_t W = w[2 * h + q];
            const float4 x0 = *(const float4*) (x + 16 * h + 8 * q), x1 = *(const float4*) (x + 16 * h + 8 * q + 4);
#define NV(n) __shfl_sync(0xffffffffu, lv, (int) (W >> (4 * n)))
            a += NV(0) * x0.x + NV(1) * x0.y + NV(2) * x0.z + NV(3) * x0.w + NV(4) * x1.x + NV(5) * x1.y + NV(6) * x1.z + NV(7) * x1.w;
#undef NV
        }
        s[h] = a;
    }
    return s[0] * L.e4m3[sc2 & 0xffu] + s[1] * L.e4m3[sc2 >> 8];
}
// gate/up: warp = 2 pairs (4 rows, 288 chunks, 9 per lane); block = 16 pairs of one expert; grid TOPK * 576 / 16.
// EXP_MODE (benchmarking only): 1 = loads without math, 2 = math without loads
#ifndef EXP_MODE
#define EXP_MODE 0
#endif
__global__ void __launch_bounds__(256) k_exp_gu2(ExpArgs a) {
    __shared__ Sf4Lut L;
    __shared__ __align__(16) float xs[D + D / 8];
    sf4_lut_init(L);
    for (int i = threadIdx.x; i < D / 4; i += 256) *(float4*) (xs + xpad(4 * i)) = ((const float4*) a.x)[i];
    const int k = blockIdx.x / (LINTER / 16), w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int p0 = (blockIdx.x % (LINTER / 16)) * 16 + 2 * w;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* wp = (const uint4*) (E + (size_t) (2 * p0) * 1152);
    const uint16_t* sp = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p0) * 144);
    uint4 u[9]; uint32_t sc[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, rho = q / 72, c = q - rho * 72;
        if (EXP_MODE == 2) { u[j] = make_uint4(q * 0x9e3779b9u, q * 0x85ebca6bu, q, ~q); sc[j] = 0x3838; continue; }
        u[j] = __ldg(wp + q);
        sc[j] = __ldg(sp + rho * 72 + c);
    }
    __syncthreads();
    const float lv = e2m1_val((uint32_t) l & 15u);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, rho = q / 72, c = q - rho * 72;
        const float v = EXP_MODE == 1 ? __uint_as_float((u[j].x ^ u[j].y ^ u[j].z ^ u[j].w ^ sc[j]) & 0x3fffffffu)
                                      : sf4_chunk(L, lv, u[j], xs + 36 * c, sc[j]);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += rho == r ? v : 0.f;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = warp_sum(acc[r]);
    if (l < 2) {
        const float og = a.outer[e].x;
        a.act[k * LINTER + p0 + l] = situ(acc[2 * l] * og, acc[2 * l + 1] * og, a.situ_beta, a.situ_lb);
    }
}
// down: warp = 2 output rows over the 8 experts (each expert: 2 rows x 18 chunks; 288 chunks, 9 per lane);
// block = 16 rows; grid D / 16
__global__ void __launch_bounds__(256) k_exp_dn2(ExpArgs a) {
    __shared__ Sf4Lut L;
    __shared__ __align__(16) float sa[TOPK * LINTER + TOPK * LINTER / 8];
    __shared__ float sw[TOPK];
    __shared__ const uint8_t* sb[TOPK];
    sf4_lut_init(L);
    for (int i = threadIdx.x; i < TOPK * LINTER / 4; i += 256) *(float4*) (sa + xpad(4 * i)) = ((const float4*) a.act)[i];
    if (threadIdx.x < TOPK) {
        const int e = a.ids[threadIdx.x];
        sb[threadIdx.x] = a.base + (size_t) e * a.stride + 1152 * 1152 + 1152 * 144;
        sw[threadIdx.x] = a.wts[threadIdx.x] * a.outer[e].y;
    }
    __syncthreads();
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, r0 = blockIdx.x * 16 + 2 * w;
    uint4 u[9]; uint32_t sc[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, k = q / 36, rem = q - 36 * k, rho = rem / 18, c = rem - 18 * rho;
        const uint8_t* DB = sb[k];
        if (EXP_MODE == 2) { u[j] = make_uint4(q * 0x9e3779b9u, q * 0x85ebca6bu, q, ~q); sc[j] = 0x3838; continue; }
        u[j] = __ldg((const uint4*) (DB + (size_t) (r0 + rho) * 288) + c);
        sc[j] = __ldg((const uint16_t*) (DB + 2304 * 288 + (size_t) (r0 + rho) * 36) + c);
    }
    const float lv = e2m1_val((uint32_t) l & 15u);
    float acc[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int q = l + 32 * j, k = q / 36, rem = q - 36 * k, rho = rem / 18, c = rem - 18 * rho;
        const float v = EXP_MODE == 1 ? __uint_as_float((u[j].x ^ u[j].y ^ u[j].z ^ u[j].w ^ sc[j]) & 0x3fffffffu)
                                      : sf4_chunk(L, lv, u[j], sa + 36 * (k * 18 + c), sc[j]) * sw[k];
        acc[0] += rho == 0 ? v : 0.f;
        acc[1] += rho == 1 ? v : 0.f;
    }
    acc[0] = warp_sum(acc[0]); acc[1] = warp_sum(acc[1]);
    if (l < 2) a.y[r0 + l] = acc[l];
}

// ---------------------------------------------------------------- argmax over local logits (one block)
__global__ void k_argmax(const float* __restrict__ x, int n, int offset, float* __restrict__ best_v, int* __restrict__ best_i) {
    __shared__ float sv[32]; __shared__ int si[32];
    float bv = -1e30f; int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (x[i] > bv) { bv = x[i]; bi = i; }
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
        *best_v = bv; *best_i = bi + offset;
    }
}

}  // namespace k
}  // namespace duet
