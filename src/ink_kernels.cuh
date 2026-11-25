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

// Attention-Residual depth mix: out_q = sum_s softmax_s(<rms(state_s), query_q>/sqrt(D)) * rms(state_s)
// Two kernels over D/256 blocks: (A) per-block partial sums of |s|^2 and <s, q>, (B) combine + weighted sum.
constexpr int MIX_MAXS = 12, MIX_MAXQ = 4, MIX_NV = MIX_MAXS * (MIX_MAXQ + 1), MIX_NB = D / 256;
struct MixArgs { const float* s[MIX_MAXS]; int ns; const float* q; int nq; float* out[MIX_MAXQ]; float eps; float* part; };
__global__ void __launch_bounds__(256) k_mix_a(MixArgs a) {
    __shared__ float red[8][MIX_NV];
    const int d = blockIdx.x * 256 + threadIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float qv[MIX_MAXQ];
#pragma unroll
    for (int q = 0; q < MIX_MAXQ; ++q) qv[q] = q < a.nq ? a.q[q * D + d] : 0.f;
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) {
        float v = s < a.ns ? a.s[s][d] : 0.f;
        float x = warp_sum(v * v);
        if (l == 0) red[w][s * (MIX_MAXQ + 1)] = x;
#pragma unroll
        for (int q = 0; q < MIX_MAXQ; ++q) {
            x = warp_sum(v * qv[q]);
            if (l == 0) red[w][s * (MIX_MAXQ + 1) + 1 + q] = x;
        }
    }
    __syncthreads();
    if (threadIdx.x < MIX_NV) {
        float t = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i][threadIdx.x];
        a.part[blockIdx.x * MIX_NV + threadIdx.x] = t;
    }
}
__global__ void __launch_bounds__(256) k_mix_b(MixArgs a) {
    __shared__ float tot[MIX_NV];
    __shared__ float wq[MIX_MAXQ][MIX_MAXS];
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (threadIdx.x < MIX_NV) {
        float t = 0.f;
#pragma unroll
        for (int b = 0; b < MIX_NB; ++b) t += a.part[b * MIX_NV + threadIdx.x];
        tot[threadIdx.x] = t;
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        const int q = threadIdx.x;
        const float isd = rsqrtf((float) D);
        float sc[MIX_MAXS], mx = -1e30f;
#pragma unroll
        for (int s = 0; s < MIX_MAXS; ++s) {
            const float inv = rsqrtf(tot[s * (MIX_MAXQ + 1)] / D + a.eps);
            sc[s] = s < a.ns ? tot[s * (MIX_MAXQ + 1) + 1 + q] * inv * isd : -1e30f;
            mx = fmaxf(mx, sc[s]);
        }
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < MIX_MAXS; ++s) { sc[s] = s < a.ns ? __expf(sc[s] - mx) : 0.f; sum += sc[s]; }
#pragma unroll
        for (int s = 0; s < MIX_MAXS; ++s) wq[q][s] = s < a.ns ? sc[s] / sum * rsqrtf(tot[s * (MIX_MAXQ + 1)] / D + a.eps) : 0.f;
    }
    __syncthreads();
    float v[MIX_MAXS];
#pragma unroll
    for (int s = 0; s < MIX_MAXS; ++s) v[s] = s < a.ns ? a.s[s][d] : 0.f;
    for (int q = 0; q < a.nq; ++q) {
        float o = 0.f;
#pragma unroll
        for (int s = 0; s < MIX_MAXS; ++s) o += wq[q][s] * v[s];
        a.out[q][d] = o;
    }
}

// ---------------------------------------------------------------- loop controllers (rank 64)
// gate[c][r] = <Wd_c[r], [rms(cur_c), rms(msg_c)]>   grid (64, nctrl), 256 threads
struct CtrlArgs { const float* cur[4]; const float* msg[4]; const float* wd[4]; const float* wg[4]; const float* wf[4];
                  float* gate[4]; float* out[4]; float eps; };
__global__ void k_ctrl_down(CtrlArgs a) {
    __shared__ float red[32];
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
    s1 = block_sum(s1, red); s2 = block_sum(s2, red); d1 = block_sum(d1, red); d2 = block_sum(d2, red);
    if (threadIdx.x == 0) a.gate[c][r] = d1 * rsqrtf(s1 / D + a.eps) + d2 * rsqrtf(s2 / D + a.eps);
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

// ---------------------------------------------------------------- attention: prep (conv, clip, norm, KV store)
struct PrepArgs {
    float* q; float* r;                         // [12*128], [12*16] in place
    const float* kraw; const float* vraw;       // [512]
    const float* kdyn; const float* vdyn;       // [4*4] or null (SWA)
    const float* qclip; const float* rclip;     // [12*128], [12*16]
    const float* kw; const float* vw;           // static conv [512][4] (index 0 = lag 3)
    float* khist; float* vhist;                 // [3][512]
    __half* kc; __half* vc;                     // cache base of this visit: [cap][4][128]
    const int* pos; int cap; int global;        // ring of `cap` (SWA) or linear
    float qk_clip, rel_clip, alpha, eps; int log_floor;
};
__global__ void k_attn_prep(PrepArgs a) {
    __shared__ float red[32];
    const int b = blockIdx.x, t = threadIdx.x;  // 128 threads
    const int pos = *a.pos;
    const float tau = 1.f + a.alpha * logf(fmaxf(1.f, (float) (pos + 1) / (float) a.log_floor));
    if (b < LQH) {
        float v = a.q[b * HD + t] * a.qclip[b * HD + t];
        const float n = sqrtf(block_sum(v * v, red)) + 1e-6f;
        v *= fminf(1.f, a.qk_clip / n);
        if (a.global) v *= tau;
        a.q[b * HD + t] = v;
        float rv = t < DREL ? a.r[b * DREL + t] * a.rclip[b * DREL + t] : 0.f;
        const float rn = sqrtf(block_sum(rv * rv, red)) + 1e-6f;
        rv *= fminf(1.f, a.rel_clip / rn);
        if (a.global) rv *= tau;
        if (t < DREL) a.r[b * DREL + t] = rv;
        return;
    }
    const int h = b - LQH, c = h * HD + t;
    const size_t slot = (size_t) (a.global ? pos : pos % a.cap) * LKD + c;
    const float scale = a.global ? (1.f / 3.f) : rsqrtf(5.f);
    for (int which = 0; which < 2; ++which) {
        const float* raw = which ? a.vraw : a.kraw;
        const float* sw = (which ? a.vw : a.kw) + (size_t) c * 4;
        float* hist = which ? a.vhist : a.khist;
        const float x = raw[c], h0 = hist[c], h1 = hist[LKD + c], h2 = hist[2 * LKD + c];
        float acc = h0 * sw[0] + h1 * sw[1] + h2 * sw[2] + x * sw[3];
        if (a.global) {
            const float* dt = (which ? a.vdyn : a.kdyn) + h * 4;
            acc += x * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
        }
        hist[c] = h1; hist[LKD + c] = h2; hist[2 * LKD + c] = x;
        float y = (x + acc) * scale;
        const float ss = block_sum(y * y, red);
        if (which == 0) {
            y *= fminf(1.f, a.qk_clip / (sqrtf(ss) + 1e-6f));
            a.kc[slot] = __float2half(y);
        } else {
            y *= rsqrtf(ss / HD + a.eps);
            a.vc[slot] = __float2half(y);
        }
    }
}

// ---------------------------------------------------------------- attention: split-K decode
// Block (kv head, split): 128 threads = 16 groups of 8 lanes; a group takes one key at a time, lane j owns dims
// [16j, 16j+16) of the 3 query heads sharing the KV head. Bias = table lookup for distances < 1024 (0 beyond).
constexpr int ATT_T = 128, ATT_MAXKEYS = 1024;  // keys per block (split size bound)
struct AttnArgs {
    const float* q; const float* r; const float* relp;  // relp: [16][1024]
    const __half* kc; const __half* vc;
    const int* pos; int cap; int global; int nsplit;
    float* pm; float* pl; float* po;                     // [12][nsplit], [12][nsplit], [12][nsplit][128]
};
__global__ void __launch_bounds__(ATT_T) k_attn_decode(AttnArgs a) {
    __shared__ float bias[GQA][ATT_MAXKEYS];
    __shared__ float rr[GQA][DREL];
    __shared__ float sm[ATT_T / 8][GQA], sl[ATT_T / 8][GQA];
    __shared__ float so[ATT_T / 8][GQA][HD];
    const int kvh = blockIdx.x, sp = blockIdx.y, t = threadIdx.x;
    const int grp = t >> 3, j = t & 7;
    const int pos = *a.pos;
    const int k_start = a.global ? 0 : max(0, pos - a.cap + 1);
    const int nkeys = pos - k_start + 1;
    const int per = (nkeys + a.nsplit - 1) / a.nsplit;
    const int k0 = k_start + sp * per, k1 = min(pos + 1, k0 + per);
    const int qh0 = kvh * GQA;
    if (t < GQA * DREL) rr[t / DREL][t % DREL] = a.r[(qh0 + t / DREL) * DREL + t % DREL];
    __syncthreads();
    // bias for this block's keys
    for (int i = t; i < (k1 - k0) * GQA; i += ATT_T) {
        const int h = i / (k1 - k0 > 0 ? (k1 - k0) : 1), kk = i % (k1 - k0 > 0 ? (k1 - k0) : 1);
        const int dist = pos - (k0 + kk);
        float b = 0.f;
        if (dist < REL_EXT) {
#pragma unroll
            for (int c = 0; c < DREL; ++c) b += rr[h][c] * a.relp[c * REL_EXT + dist];
        }
        bias[h][kk] = b;
    }
    __syncthreads();
    float q[GQA][16], o[GQA][16], m[GQA], lsum[GQA];
#pragma unroll
    for (int h = 0; h < GQA; ++h) {
        m[h] = -1e30f; lsum[h] = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) { q[h][d] = a.q[(qh0 + h) * HD + j * 16 + d] * 0.08838834764831845f; o[h][d] = 0.f; }
    }
    for (int kp = k0 + grp; kp < k1; kp += ATT_T / 8) {
        const size_t row = ((size_t) (a.global ? kp : kp % a.cap) * LKV + kvh) * HD + j * 16;
        const uint4* kr = (const uint4*) (a.kc + row);
        const uint4 ka = kr[0], kb = kr[1];
        const __half2* kh = (const __half2*) &ka;
        const __half2* kh2 = (const __half2*) &kb;
        float kf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(kh[i]); kf[2 * i] = f.x; kf[2 * i + 1] = f.y;
            const float2 g = __half22float2(kh2[i]); kf[8 + 2 * i] = g.x; kf[8 + 2 * i + 1] = g.y;
        }
        float s[GQA];
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            float d0 = 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) d0 += q[h][d] * kf[d];
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 4);
            s[h] = d0 + bias[h][kp - k0];
        }
        const uint4* vr = (const uint4*) (a.vc + row);
        const uint4 va = vr[0], vb = vr[1];
        const __half2* vh = (const __half2*) &va;
        const __half2* vh2 = (const __half2*) &vb;
        float vf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(vh[i]); vf[2 * i] = f.x; vf[2 * i + 1] = f.y;
            const float2 g = __half22float2(vh2[i]); vf[8 + 2 * i] = g.x; vf[8 + 2 * i + 1] = g.y;
        }
#pragma unroll
        for (int h = 0; h < GQA; ++h) {
            const float mn = fmaxf(m[h], s[h]);
            const float c = __expf(m[h] - mn), p = __expf(s[h] - mn);
            lsum[h] = lsum[h] * c + p;
#pragma unroll
            for (int d = 0; d < 16; ++d) o[h][d] = o[h][d] * c + p * vf[d];
            m[h] = mn;
        }
    }
    // merge the 16 groups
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
            const float c = sm[g][h] > -1e29f ? __expf(sm[g][h] - M) : 0.f;
            L += c * sl[g][h]; O += c * so[g][h][d];
        }
        const int qh = qh0 + h;
        a.po[((size_t) qh * a.nsplit + sp) * HD + d] = O;
        if (d == 0) { a.pm[qh * a.nsplit + sp] = M; a.pl[qh * a.nsplit + sp] = L; }
    }
}

// merge splits + sink (zero value) + normalize + sigmoid(gate)  grid 12, 128 threads
__global__ void k_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                             const float* __restrict__ sink, const float* __restrict__ gate, float* __restrict__ out,
                             int nsplit) {
    const int h = blockIdx.x, d = threadIdx.x;
    float M = sink[h];
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pm[h * nsplit + s]);
    float L = __expf(sink[h] - M), O = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float mm = pm[h * nsplit + s];
        if (mm < -1e29f) continue;
        const float c = __expf(mm - M);
        L += c * pl[h * nsplit + s];
        O += c * po[((size_t) h * nsplit + s) * HD + d];
    }
    const float g = gate[h * HD + d];
    out[h * HD + d] = (O / L) * (1.f / (1.f + __expf(-g)));
}

// ---------------------------------------------------------------- P2P all-reduce of n floats between the two GPUs
// Ping-pong buffers; seq comes from a device counter so captured graphs stay valid across tokens.
struct ArArgs { const float* local; float* out; float* peer_recv; float* own_recv; unsigned* peer_flag; unsigned* own_flag;
                const unsigned* base; int idx; int n; };
__global__ void k_allreduce(ArArgs a) {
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
    for (int i = threadIdx.x; i < a.n; i += blockDim.x) a.out[i] = a.local[i] + *(volatile const float*) (orc + i);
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
// warp per output row r: y[r] = sum_k w_k * <down_k[r, local 576], act_k>
__global__ void __launch_bounds__(256) k_exp_dn(ExpArgs a) {
    __shared__ ExpLuts L;
    __shared__ __align__(16) float4 sact[TOPK * LINTER / 4];
    __shared__ const uint8_t* sbase[TOPK];
    __shared__ float sw[TOPK];
    exp_luts_init(L);
    for (int i = threadIdx.x; i < TOPK * LINTER / 4; i += 256) sact[i] = ((const float4*) a.act)[i];
    if (threadIdx.x < TOPK) {
        const int e = a.ids[threadIdx.x];
        sbase[threadIdx.x] = a.base + (size_t) e * a.stride;
        sw[threadIdx.x] = a.wts[threadIdx.x] * (a.fmt == 0 ? a.outer[e].y : 1.f);
    }
    __syncthreads();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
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
