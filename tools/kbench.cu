// kbench: microbenchmarks for duet's expert / mix kernels on one P100, synthetic data in the real layouts.
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../src/ink_kernels.cuh"

using namespace duet::k;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
constexpr size_t SF4_STRIDE = ((size_t) 1152 * 1152 + 1152 * 144 + 2304 * 288 + 2304 * 36 + 255) & ~(size_t) 255;

// ---------------- V0: original (uint2, PRMT + I2F)
__global__ void __launch_bounds__(256) gu_v0(ExpArgs a) {
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const float4* x4 = (const float4*) a.x;
    float g = 0.f, u = 0.f;
    const uint8_t* gp = E + (size_t) (2 * p) * 1152;
    const uint8_t* gs = E + 1152 * 1152 + (size_t) (2 * p) * 144;
    for (int c = l; c < 144; c += 32) {
        const uint2 wg = *(const uint2*) (gp + c * 8), wu = *(const uint2*) (gp + 1152 + c * 8);
        const float sg = e4m3f(gs[c]), su = e4m3f(gs[144 + c]);
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 xv = __ldg(x4 + c * 4 + q);
            const uint32_t bg = (q < 2 ? wg.x : wg.y) >> (16 * (q & 1));
            const uint32_t bu = (q < 2 ? wu.x : wu.y) >> (16 * (q & 1));
            ag += e2m1x2(bg) * xv.x + e2m1x2(bg >> 4) * xv.y + e2m1x2(bg >> 8) * xv.z + e2m1x2(bg >> 12) * xv.w;
            au += e2m1x2(bu) * xv.x + e2m1x2(bu >> 4) * xv.y + e2m1x2(bu >> 8) * xv.z + e2m1x2(bu >> 12) * xv.w;
        }
        g += ag * sg; u += au * su;
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}

// ---------------- V2: PRMT -> half2 magnitudes, HFMA2 over each 16-weight scale block, fp32 across blocks
// fp16 bits of E2M1 magnitudes {0,.5,1,1.5,2,3,4,6}: high bytes 00 38 3C 3E 40 42 44 46, low byte 0
__device__ __forceinline__ __half2 e2m1_pair_h2(uint32_t byte) {   // byte: lo nibble -> .x, hi nibble -> .y
    const uint32_t m0 = byte & 7u, m1 = (byte >> 4) & 7u;
    // selector: byte1 = T[m0], byte3 = T[m1], bytes 0,2 = T[0] = 0
    const uint32_t sel = (m0 << 4) | (m1 << 12);
    uint32_t h = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    h |= ((byte & 8u) << 12) | ((byte & 0x80u) << 24);   // signs -> bit 15, bit 31
    return *reinterpret_cast<__half2*>(&h);
}
__global__ void __launch_bounds__(256) gu_v2(ExpArgs a) {
    __shared__ __align__(16) __half2 xh[D / 2];
    for (int i = threadIdx.x; i < D / 2; i += 256) xh[i] = __floats2half2_rn(a.x[2 * i], a.x[2 * i + 1]);
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
        const __half2* xv = xh + i * 16;
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {           // 16 weights per scale
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t gw = wgv[2 * half_ + w], uw = wuv[2 * half_ + w];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const __half2 x2 = xv[half_ * 8 + w * 4 + b];
                    ag = __hfma2(e2m1_pair_h2(gw >> (8 * b)), x2, ag);
                    au = __hfma2(e2m1_pair_h2(uw >> (8 * b)), x2, au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(half_ ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(half_ ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}

// ---------------- V3: fp32 via PRMT on signed int8 table + magic-number float conversion (no I2F)
__device__ __forceinline__ float e2m1_magic(uint32_t n) {  // returns 2x value
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, n & 7u);
    const float f = __uint_as_float(0x4B000000u | mag) - 8388608.0f;
    return __uint_as_float(__float_as_uint(f) | ((n & 8u) << 28));
}
__global__ void __launch_bounds__(256) gu_v3(ExpArgs a) {
    __shared__ __align__(16) float xs[D];
    for (int i = threadIdx.x; i < D; i += 256) xs[i] = a.x[i];
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
        const float* xv = xs + i * 32;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int w = 0; w < 2; ++w)
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    const float x = xv[h * 16 + w * 8 + nb];
                    ag += e2m1_magic(wgv[2 * h + w] >> (4 * nb)) * x;
                    au += e2m1_magic(wuv[2 * h + w] >> (4 * nb)) * x;
                }
            g += ag * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += au * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}


// ---------------- swizzled x: float4 index i4 = 8*seg + j stored at seg*8 + (j ^ (seg & 7)) -> conflict-free per quarter warp
__device__ __forceinline__ int swz8(int i4) { const int seg = i4 >> 3, j = i4 & 7; return (seg << 3) | (j ^ (seg & 7)); }
__global__ void __launch_bounds__(256) gu_v4(ExpArgs a) {   // fp32 magic, swizzled
    __shared__ __align__(16) float4 xs[D / 4];
    for (int i = threadIdx.x; i < D / 4; i += 256) xs[swz8(i)] = ((const float4*) a.x)[i];
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int w = 0; w < 2; ++w)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 x = xs[swz8(8 * i + h * 4 + w * 2 + q)];
                    const uint32_t G = wgv[2 * h + w] >> (16 * q), U = wuv[2 * h + w] >> (16 * q);
                    ag += e2m1_magic(G) * x.x + e2m1_magic(G >> 4) * x.y + e2m1_magic(G >> 8) * x.z + e2m1_magic(G >> 12) * x.w;
                    au += e2m1_magic(U) * x.x + e2m1_magic(U >> 4) * x.y + e2m1_magic(U >> 8) * x.z + e2m1_magic(U >> 12) * x.w;
                }
            g += ag * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += au * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}
__global__ void __launch_bounds__(256) gu_v5(ExpArgs a) {   // HFMA2, swizzled half2 x (uint4 = 4 half2 = 8 x)
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < D / 8; i += 256) {
        const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
        __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
        const int seg = i >> 2, j = i & 3;
        xh[(seg << 2) | (j ^ (seg & 3))] = *(uint4*) hh;
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 xq = xh[(i << 2) | ((h * 2 + w) ^ (i & 3))];
                const __half2* x2 = (const __half2*) &xq;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ag = __hfma2(e2m1_pair_h2(wgv[2 * h + w] >> (8 * b)), x2[b], ag);
                    au = __hfma2(e2m1_pair_h2(wuv[2 * h + w] >> (8 * b)), x2[b], au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}
__global__ void __launch_bounds__(256) gu_a1_noxsmem(ExpArgs a) {   // HFMA2, swizzled half2 x (uint4 = 4 half2 = 8 x)
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < D / 8; i += 256) {
        const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
        __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
        const int seg = i >> 2, j = i & 3;
        xh[(seg << 2) | (j ^ (seg & 3))] = *(uint4*) hh;
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 xq = make_uint4(0x3c003c00u,0x3c003c00u,0x3c003c00u,0x3c003c00u);
                const __half2* x2 = (const __half2*) &xq;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ag = __hfma2(e2m1_pair_h2(wgv[2 * h + w] >> (8 * b)), x2[b], ag);
                    au = __hfma2(e2m1_pair_h2(wuv[2 * h + w] >> (8 * b)), x2[b], au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}
__global__ void __launch_bounds__(256) gu_a2_nostage(ExpArgs a) {   // HFMA2, swizzled half2 x (uint4 = 4 half2 = 8 x)
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < 0; i += 256) {
        const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
        __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
        const int seg = i >> 2, j = i & 3;
        xh[(seg << 2) | (j ^ (seg & 3))] = *(uint4*) hh;
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 xq = xh[(i << 2) | ((h * 2 + w) ^ (i & 3))];
                const __half2* x2 = (const __half2*) &xq;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ag = __hfma2(e2m1_pair_h2(wgv[2 * h + w] >> (8 * b)), x2[b], ag);
                    au = __hfma2(e2m1_pair_h2(wuv[2 * h + w] >> (8 * b)), x2[b], au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}
__global__ void __launch_bounds__(256) gu_a3_xorcompute(ExpArgs a) {   // HFMA2, swizzled half2 x (uint4 = 4 half2 = 8 x)
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < D / 8; i += 256) {
        const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
        __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
        const int seg = i >> 2, j = i & 3;
        xh[(seg << 2) | (j ^ (seg & 3))] = *(uint4*) hh;
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 xq = xh[(i << 2) | ((h * 2 + w) ^ (i & 3))];
                const __half2* x2 = (const __half2*) &xq;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ag = __hadd2(e2m1_pair_h2(wgv[2 * h + w] >> (8 * b)), ag);
                    au = __hadd2(e2m1_pair_h2(wuv[2 * h + w] >> (8 * b)), au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = g + u;
}


// pure read with the same pattern: warp per pair, 2 rows of 1152 B + scales
__global__ void __launch_bounds__(256) read_pattern(ExpArgs a) {
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const uint8_t* E = a.base + (size_t) a.ids[k] * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    uint32_t acc = 0;
    for (int i = l; i < 144; i += 32) { const uint4 w = __ldg(gp + i); acc ^= w.x ^ w.y ^ w.z ^ w.w; }
    if (acc == 0x12345678u) a.act[0] = 1.f;
}
// pure read, one block streams a contiguous 32 KB chunk (best-case pattern)
__global__ void __launch_bounds__(256) read_stream(const uint4* __restrict__ p, size_t n4, float* out) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n4; i += (size_t) gridDim.x * 256) { const uint4 w = __ldg(p + i); acc ^= w.x ^ w.y ^ w.z ^ w.w; }
    if (acc == 0x12345678u) out[0] = 1.f;
}


// ---------------- byte-indexed LUT decode: one shared load gives both weights of a byte (signs included)
__device__ __forceinline__ float e2m1_true(uint32_t n) {
    const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (n & 8u) ? -t[n & 7u] : t[n & 7u];
}
__global__ void __launch_bounds__(256) gu_v7(ExpArgs a) {   // float2 LUT, fp32 FMA (exact)
    __shared__ float2 lut[256];
    __shared__ __align__(16) float4 xs[D / 4];
    for (int i = threadIdx.x; i < 256; i += 256) lut[i] = make_float2(e2m1_true(i & 15u), e2m1_true(i >> 4));
    for (int i = threadIdx.x; i < D / 4; i += 256) xs[i] = ((const float4*) a.x)[i];
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int w = 0; w < 2; ++w)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float4 x = xs[8 * i + h * 4 + w * 2 + q];
                    const uint32_t G = wgv[2 * h + w] >> (16 * q), U = wuv[2 * h + w] >> (16 * q);
                    const float2 g0 = lut[G & 0xffu], g1 = lut[(G >> 8) & 0xffu], u0 = lut[U & 0xffu], u1 = lut[(U >> 8) & 0xffu];
                    ag += g0.x * x.x + g0.y * x.y + g1.x * x.z + g1.y * x.w;
                    au += u0.x * x.x + u0.y * x.y + u1.x * x.z + u1.y * x.w;
                }
            g += ag * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += au * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = 2.f * (g + u);   // report 2x like V0
}
__global__ void __launch_bounds__(256) gu_v6(ExpArgs a) {   // half2 LUT, HFMA2 per 16 weights
    __shared__ __half2 lut[256];
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < 256; i += 256) lut[i] = __floats2half2_rn(e2m1_true(i & 15u), e2m1_true(i >> 4));
    for (int i = threadIdx.x; i < D / 8; i += 256) {
        const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
        __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
        xh[i] = *(uint4*) hh;
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint4* gp = (const uint4*) (E + (size_t) (2 * p) * 1152);
    const uint4* up = (const uint4*) (E + (size_t) (2 * p + 1) * 1152);
    const uint16_t* gs = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p) * 144);
    const uint16_t* us = (const uint16_t*) (E + 1152 * 1152 + (size_t) (2 * p + 1) * 144);
    float g = 0.f, u = 0.f;
    for (int i = l; i < 72; i += 32) {
        const uint4 wg = __ldg(gp + i), wu = __ldg(up + i);
        const uint32_t sg = gs[i], su = us[i];
        const uint32_t wgv[4] = {wg.x, wg.y, wg.z, wg.w}, wuv[4] = {wu.x, wu.y, wu.z, wu.w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __half2 ag = __float2half2_rn(0.f), au = ag;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint4 xq = xh[4 * i + h * 2 + w];
                const __half2* x2 = (const __half2*) &xq;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    ag = __hfma2(lut[(wgv[2 * h + w] >> (8 * b)) & 0xffu], x2[b], ag);
                    au = __hfma2(lut[(wuv[2 * h + w] >> (8 * b)) & 0xffu], x2[b], au);
                }
            }
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * e4m3f(h ? (sg >> 8) : (sg & 0xff));
            u += (fu.x + fu.y) * e4m3f(h ? (su >> 8) : (su & 0xff));
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = 2.f * (g + u);
}


// ---------------- lane-contiguous 4-byte words: lane l takes word w = it*32 + l (8 weights), x[8w..8w+8) contiguous
template <bool HALF>
__global__ void __launch_bounds__(256) gu_v8(ExpArgs a) {
    __shared__ __half2 lut_h[256];
    __shared__ float2 lut_f[256];
    __shared__ __align__(16) float4 xs[D / 4];
    __shared__ __align__(16) uint4 xh[D / 8];
    for (int i = threadIdx.x; i < 256; i += 256) {
        lut_f[i] = make_float2(e2m1_true(i & 15u), e2m1_true(i >> 4));
        lut_h[i] = __floats2half2_rn(e2m1_true(i & 15u), e2m1_true(i >> 4));
    }
    if (HALF) {
        for (int i = threadIdx.x; i < D / 8; i += 256) {
            const float4 p0 = ((const float4*) a.x)[2 * i], p1 = ((const float4*) a.x)[2 * i + 1];
            __half2 hh[4] = {__floats2half2_rn(p0.x, p0.y), __floats2half2_rn(p0.z, p0.w), __floats2half2_rn(p1.x, p1.y), __floats2half2_rn(p1.z, p1.w)};
            xh[i] = *(uint4*) hh;
        }
    } else {
        for (int i = threadIdx.x; i < D / 4; i += 256) xs[i] = ((const float4*) a.x)[i];
    }
    __syncthreads();
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const int k = wid / LINTER, p = wid % LINTER;
    if (k >= TOPK) return;
    const int e = a.ids[k];
    const uint8_t* E = a.base + (size_t) e * a.stride;
    const uint32_t* gp = (const uint32_t*) (E + (size_t) (2 * p) * 1152);
    const uint32_t* up = (const uint32_t*) (E + (size_t) (2 * p + 1) * 1152);
    const uint8_t* gs = E + 1152 * 1152 + (size_t) (2 * p) * 144;
    const uint8_t* us = gs + 144;
    float g = 0.f, u = 0.f;
#pragma unroll 3
    for (int it = 0; it < 9; ++it) {
        const int w = it * 32 + l;
        const uint32_t G = __ldg(gp + w), U = __ldg(up + w);
        const float sg = e4m3f(gs[w >> 1]), su = e4m3f(us[w >> 1]);
        if (HALF) {
            const uint4 xq = xh[w];
            const __half2* x2 = (const __half2*) &xq;
            __half2 ag = __hmul2(lut_h[G & 0xffu], x2[0]), au = __hmul2(lut_h[U & 0xffu], x2[0]);
            ag = __hfma2(lut_h[(G >> 8) & 0xffu], x2[1], ag);  au = __hfma2(lut_h[(U >> 8) & 0xffu], x2[1], au);
            ag = __hfma2(lut_h[(G >> 16) & 0xffu], x2[2], ag); au = __hfma2(lut_h[(U >> 16) & 0xffu], x2[2], au);
            ag = __hfma2(lut_h[G >> 24], x2[3], ag);           au = __hfma2(lut_h[U >> 24], x2[3], au);
            const float2 fg = __half22float2(ag), fu = __half22float2(au);
            g += (fg.x + fg.y) * sg; u += (fu.x + fu.y) * su;
        } else {
            const float4 x0 = xs[2 * w], x1 = xs[2 * w + 1];
            const float2 g0 = lut_f[G & 0xffu], g1 = lut_f[(G >> 8) & 0xffu], g2 = lut_f[(G >> 16) & 0xffu], g3 = lut_f[G >> 24];
            const float2 u0 = lut_f[U & 0xffu], u1 = lut_f[(U >> 8) & 0xffu], u2 = lut_f[(U >> 16) & 0xffu], u3 = lut_f[U >> 24];
            g += (g0.x * x0.x + g0.y * x0.y + g1.x * x0.z + g1.y * x0.w + g2.x * x1.x + g2.y * x1.y + g3.x * x1.z + g3.y * x1.w) * sg;
            u += (u0.x * x0.x + u0.y * x0.y + u1.x * x0.z + u1.y * x0.w + u2.x * x1.x + u2.y * x1.y + u3.x * x1.z + u3.y * x1.w) * su;
        }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (l == 0) a.act[k * LINTER + p] = 2.f * (g + u);
}

// current engine kernel (V1) needs g/u raw too: wrap by calling with situ params that make situ ~ identity? Just time it.

template <class F> float time_it(F f, int iters = 200) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 10; ++i) f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms * 1000.f / iters;
}

int main() {
    CK(cudaSetDevice(0));
    const int NEXP = 128;
    std::vector<uint8_t> h(SF4_STRIDE * NEXP);
    srand(1);
    for (auto& b : h) b = (uint8_t) rand();
    // sane scales: E4M3 in [~0.01, ~8] -> bytes 0x08..0x50 ; keep weights random
    for (int e = 0; e < NEXP; ++e) {
        uint8_t* E = h.data() + SF4_STRIDE * e;
        for (int i = 0; i < 1152 * 144; ++i) E[1152 * 1152 + i] = 0x20 + (rand() % 0x20);
        for (int i = 0; i < 2304 * 36; ++i) E[1152 * 1152 + 1152 * 144 + 2304 * 288 + i] = 0x20 + (rand() % 0x20);
    }
    uint8_t* d_base; CK(cudaMalloc(&d_base, h.size())); CK(cudaMemcpy(d_base, h.data(), h.size(), cudaMemcpyHostToDevice));
    std::vector<float> x(D); for (auto& v : x) v = (rand() / (float) RAND_MAX - 0.5f) * 2.f;
    float* d_x; CK(cudaMalloc(&d_x, D * 4)); CK(cudaMemcpy(d_x, x.data(), D * 4, cudaMemcpyHostToDevice));
    int hid[TOPK] = {3, 17, 29, 44, 58, 71, 90, 120}; int* d_ids; CK(cudaMalloc(&d_ids, 32)); CK(cudaMemcpy(d_ids, hid, 32, cudaMemcpyHostToDevice));
    float hw[TOPK]; for (auto& w : hw) w = 0.125f; float* d_w; CK(cudaMalloc(&d_w, 32)); CK(cudaMemcpy(d_w, hw, 32, cudaMemcpyHostToDevice));
    std::vector<float2> ho(NEXP, make_float2(0.01f, 0.01f)); float2* d_o; CK(cudaMalloc(&d_o, NEXP * 8)); CK(cudaMemcpy(d_o, ho.data(), NEXP * 8, cudaMemcpyHostToDevice));
    float *d_act, *d_y; CK(cudaMalloc(&d_act, TOPK * LINTER * 4)); CK(cudaMalloc(&d_y, D * 4));
    ExpArgs ea{d_base, SF4_STRIDE, 0, d_o, d_ids, d_w, d_x, d_act, d_y, 4.f, 25.f};
    const double bytes_gu = 8.0 * 1152 * (1152 + 144), bytes_dn = 8.0 * 2304 * (288 + 36);
    auto rep = [&](const char* n, float us, double bytes) { printf("%-28s %8.1f us  %6.0f GB/s\n", n, us, bytes / us / 1e3); };
    rep("gu V0 uint2 PRMT+I2F", time_it([&] { gu_v0<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V1 engine int-decode", time_it([&] { k_exp_gu<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V2 PRMT->half2 HFMA2", time_it([&] { gu_v2<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V3 PRMT+magic fp32", time_it([&] { gu_v3<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V4 fp32 magic swizzled", time_it([&] { gu_v4<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V5 HFMA2 swizzled", time_it([&] { gu_v5<<<576, 256>>>(ea); }), bytes_gu);
    rep("read same pattern (gu)", time_it([&] { read_pattern<<<576, 256>>>(ea); }), bytes_gu * 1152.0 / 1296.0);
    rep("read 11.9MB stream 1792 blk", time_it([&] { read_stream<<<1792, 256>>>((const uint4*) d_base, (size_t) (bytes_gu / 16), d_act); }), bytes_gu);
    rep("read 128MB stream 1792 blk", time_it([&] { read_stream<<<1792, 256>>>((const uint4*) d_base, (size_t) 128 * 1024 * 1024 / 16, d_act); }), 128.0 * 1024 * 1024);
    {
        int nb0, nb2, nb4, nb5, nbr; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb0, gu_v0, 256, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb2, gu_v2, 256, 0); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb4, gu_v4, 256, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb5, gu_v5, 256, 0); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbr, read_pattern, 256, 0);
        printf("blocks/SM (256 thr): v0 %d v2 %d v4 %d v5 %d read %d\n", nb0, nb2, nb4, nb5, nbr);
    }
    rep("A1 V5 no x smem reads", time_it([&] { gu_a1_noxsmem<<<576, 256>>>(ea); }), bytes_gu);
    rep("A2 V5 no x staging", time_it([&] { gu_a2_nostage<<<576, 256>>>(ea); }), bytes_gu);
    rep("A3 V5 hadd instead of hfma", time_it([&] { gu_a3_xorcompute<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V6 half2 LUT HFMA2", time_it([&] { gu_v6<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V7 float2 LUT fp32 (exact)", time_it([&] { gu_v7<<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V8 words half2 LUT", time_it([&] { gu_v8<true><<<576, 256>>>(ea); }), bytes_gu);
    rep("gu V8 words float2 LUT exact", time_it([&] { gu_v8<false><<<576, 256>>>(ea); }), bytes_gu);
    rep("dn engine", time_it([&] { k_exp_dn<<<288, 256>>>(ea); }), bytes_dn);
    // accuracy vs V0 (V0, V3, V4 return 2x values; V2, V5 return true values)
    auto run = [&](auto kern) { std::vector<float> r(TOPK * LINTER); kern<<<576, 256>>>(ea); CK(cudaMemcpy(r.data(), d_act, r.size() * 4, cudaMemcpyDeviceToHost)); return r; };
    auto r0 = run(gu_v0), r2 = run(gu_v2), r4 = run(gu_v4), r5 = run(gu_v5), r6 = run(gu_v6), r7 = run(gu_v7);
    { auto r8h = run(gu_v8<true>), r8f = run(gu_v8<false>); double a = 0, b = 0, nn = 0;
      for (size_t i = 0; i < r0.size(); ++i) { nn += r0[i] * r0[i]; a += (r8h[i] - r0[i]) * (r8h[i] - r0[i]); b += (r8f[i] - r0[i]) * (r8f[i] - r0[i]); }
      printf("rel err vs fp32 V0: V8 half %.2e  V8 float %.2e\n", sqrt(a / nn), sqrt(b / nn)); }
    { double a6 = 0, a7 = 0, nn = 0; for (size_t i = 0; i < r0.size(); ++i) { nn += r0[i] * r0[i]; a6 += (r6[i] - r0[i]) * (r6[i] - r0[i]); a7 += (r7[i] - r0[i]) * (r7[i] - r0[i]); }
      printf("rel err vs fp32 V0: V6 %.2e  V7 %.2e\n", sqrt(a6 / nn), sqrt(a7 / nn)); }
    double n0 = 0, e2 = 0, e4 = 0, e5 = 0;
    for (size_t i = 0; i < r0.size(); ++i) {
        n0 += r0[i] * r0[i];
        e2 += (2 * r2[i] - r0[i]) * (2 * r2[i] - r0[i]); e4 += (r4[i] - r0[i]) * (r4[i] - r0[i]); e5 += (2 * r5[i] - r0[i]) * (2 * r5[i] - r0[i]);
    }
    printf("rel err vs fp32 V0: V2 %.2e  V4 %.2e  V5 %.2e\n", sqrt(e2 / n0), sqrt(e4 / n0), sqrt(e5 / n0));
    // mix latency
    float* d_states; CK(cudaMalloc(&d_states, 6 * D * 4)); CK(cudaMemcpy(d_states, x.data(), D * 4, cudaMemcpyHostToDevice));
    float *d_q, *d_part, *d_out; CK(cudaMalloc(&d_q, 4 * D * 4)); CK(cudaMalloc(&d_part, MIX_NB * MIX_NV * 4)); CK(cudaMalloc(&d_out, 4 * D * 4));
    CK(cudaMemset(d_q, 0, 4 * D * 4));
    MixArgs ma{}; for (int s = 0; s < 5; ++s) ma.s[s] = d_states + s * D; ma.ns = 5; ma.q = d_q; ma.nq = 3; for (int q = 0; q < 3; ++q) ma.out[q] = d_out + q * D; ma.eps = 1e-6f; ma.part = d_part;
    printf("%-28s %8.1f us\n", "mix a+b (5 states, 3 q)", time_it([&] { k_mix_a<<<MIX_NB, 256>>>(ma); k_mix_b<<<MIX_NB, 256>>>(ma); }));
    printf("%-28s %8.1f us\n", "empty kernel", time_it([&] { k_step_begin<<<1, 32>>>((unsigned*) d_ids); }));
    return 0;
}
