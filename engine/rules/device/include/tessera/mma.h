// Element loads, conversions, and warp MMA for matmul kernels.

#ifndef TESSERA_CAP_MMA
#error "import <tessera/1/mma>"
#endif

#ifndef TESSERA_MMA_H
#define TESSERA_MMA_H

namespace tessera {
namespace mma {

// Reads four floats from 16-byte aligned `p`.
TESSERA_FN void load4(const float* p, float v[4]) {
    float4 f = *reinterpret_cast<const float4*>(p);
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}

#if defined(TESSERA_CUDA)

template <bool EVICT = false>
TESSERA_FN void ld_nc_v4(const u8* p, u32 dst[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (EVICT) {
        u64 pol;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                     : "l"(p), "l"(pol));
        return;
    }
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(p));
#else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(p));
#endif
}

TESSERA_FN u32 ld_nc_u32(const u8* p) {
    u32 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out) : "l"(p));
#else
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(out) : "l"(p));
#endif
    return out;
}

TESSERA_FN float f16_to_f32(u32 h) {
    float out;
    u16 bits = static_cast<u16>(h);
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.f32.f16 %0, tmp;}" : "=f"(out) : "h"(bits));
    return out;
}

TESSERA_FN u32 f32x2_to_f16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 packed;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
#else
    u16 h0, h1;
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h0) : "f"(lo));
    asm("{.reg .b16 tmp; cvt.rn.f16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(h1) : "f"(hi));
    return u32(h0) | (u32(h1) << 16u);
#endif
}

TESSERA_FN u32 e4m3x2_to_f16x2(u16 q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    u32 h;
    asm("{.reg .b16 tmp; mov.b16 tmp, %1; cvt.rn.f16x2.e4m3x2 %0, tmp;}" : "=r"(h) : "h"(q));
    return h;
#else
    u32 p, h, out;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(p) : "r"(u32(q)));
    h = ((p << 8u) & 0x80008000u) | ((p << 7u) & 0x3F803F80u);
    u32 nan = ((p & 0x007F007Fu) + 0x00010001u) & 0x00800080u;
    h |= ((nan << 7u) - nan) << 1u;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(h), "r"(0x5C005C00u));
    return out;
#endif
}

TESSERA_FN float2 e4m3x2_to_f32x2(u32 packed) {
    u32 h = e4m3x2_to_f16x2(static_cast<u16>(packed));
    return make_float2(f16_to_f32(h & 0xFFFFu), f16_to_f32(h >> 16u));
}

TESSERA_FN float e4m3_to_f32(u32 byte) {
    return e4m3x2_to_f32x2(byte & 0xFFu).x;
}

// Decodes 8 packed E2M1 nibbles into two float4 vectors.
TESSERA_FN void e2m1x8_to_f32(u32 q, float4& lo, float4& hi) {
#if defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH__ >= 1200)
    u32 h0, h1, h2, h3;
    asm("{.reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4; "
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; "
        "cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3;}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(q));
    lo = make_float4(f16_to_f32(h0 & 0xFFFFu), f16_to_f32(h0 >> 16u),
                     f16_to_f32(h1 & 0xFFFFu), f16_to_f32(h1 >> 16u));
    hi = make_float4(f16_to_f32(h2 & 0xFFFFu), f16_to_f32(h2 >> 16u),
                     f16_to_f32(h3 & 0xFFFFu), f16_to_f32(h3 >> 16u));
#else
    u32 h04 = ((q & 0x00080008u) << 12u) | ((q & 0x00070007u) << 9u);
    u32 q1 = q >> 4u, q2 = q >> 8u, q3 = q >> 12u;
    u32 h15 = ((q1 & 0x00080008u) << 12u) | ((q1 & 0x00070007u) << 9u);
    u32 h26 = ((q2 & 0x00080008u) << 12u) | ((q2 & 0x00070007u) << 9u);
    u32 h37 = ((q3 & 0x00080008u) << 12u) | ((q3 & 0x00070007u) << 9u);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h04) : "r"(h04), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h15) : "r"(h15), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h26) : "r"(h26), "r"(0x74007400u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h37) : "r"(h37), "r"(0x74007400u));
    lo = make_float4(f16_to_f32(h04 & 0xFFFFu), f16_to_f32(h15 & 0xFFFFu),
                     f16_to_f32(h26 & 0xFFFFu), f16_to_f32(h37 & 0xFFFFu));
    hi = make_float4(f16_to_f32(h04 >> 16u), f16_to_f32(h15 >> 16u),
                     f16_to_f32(h26 >> 16u), f16_to_f32(h37 >> 16u));
#endif
}

TESSERA_FN u16 f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u16 out;
    asm("{.reg .b16 tmp; cvt.rn.bf16.f32 tmp, %1; mov.b16 %0, tmp;}" : "=h"(out) : "f"(v));
    return out;
#else
    return prim::to_bf16(v);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// Volta m8n8k4 tensor-core implementation of m16n8k16 f16 MMA.
static __device__ __noinline__ float4 mma_m16n8k16_sm70(
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    constexpr u32 FULL = 0xFFFFFFFFu;
    u32 lane = threadIdx.x & 31u;
    u32 r = (lane & 3u) | ((lane & 16u) >> 2u);
    u32 qp = (lane >> 2u) & 3u;
    u32 src0 = (r << 2u) | ((qp & 1u) << 1u);
    u32 src1 = src0 | 1u;
    bool hi_k = qp >= 2u;
    u32 b0_s0 = __shfl_sync(FULL, b0, src0), b1_s0 = __shfl_sync(FULL, b1, src0);
    u32 b0_s1 = __shfl_sync(FULL, b0, src1), b1_s1 = __shfl_sync(FULL, b1, src1);
    u32 qb0 = hi_k ? b1_s0 : b0_s0, qb1 = hi_k ? b1_s1 : b0_s1;
    u32 a0_s0 = __shfl_sync(FULL, a0, src0), a2_s0 = __shfl_sync(FULL, a2, src0);
    u32 a0_s1 = __shfl_sync(FULL, a0, src1), a2_s1 = __shfl_sync(FULL, a2, src1);
    u32 qa00 = hi_k ? a2_s0 : a0_s0, qa01 = hi_k ? a2_s1 : a0_s1;
    u32 a1_s0 = __shfl_sync(FULL, a1, src0), a3_s0 = __shfl_sync(FULL, a3, src0);
    u32 a1_s1 = __shfl_sync(FULL, a1, src1), a3_s1 = __shfl_sync(FULL, a3, src1);
    u32 qa10 = hi_k ? a3_s0 : a1_s0, qa11 = hi_k ? a3_s1 : a1_s1;
    float d0[8] = {}, d1[8] = {};
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
          "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7])
        : "r"(qa00), "r"(qa01), "r"(qb0), "r"(qb1));
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
          "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7])
        : "r"(qa10), "r"(qa11), "r"(qb0), "r"(qb1));
    u32 hi4 = qp & 1u, hi8 = qp >> 1u;
    u32 rg = lane >> 2u, cg = lane & 3u;
    u32 src_d = ((rg & 4u) << 2u) | ((rg & 2u) << 2u) | ((cg & 2u) << 1u) | ((cg & 1u) << 1u) | (rg & 1u);
    auto red = [&](const float v[8], float& o0, float& o1) {
        float p0 = (hi4 ? v[4] : v[0]) + __shfl_xor_sync(FULL, hi4 ? v[0] : v[4], 4);
        float p1 = (hi4 ? v[5] : v[1]) + __shfl_xor_sync(FULL, hi4 ? v[1] : v[5], 4);
        float p2 = (hi4 ? v[6] : v[2]) + __shfl_xor_sync(FULL, hi4 ? v[2] : v[6], 4);
        float p3 = (hi4 ? v[7] : v[3]) + __shfl_xor_sync(FULL, hi4 ? v[3] : v[7], 4);
        float q0 = (hi8 ? p2 : p0) + __shfl_xor_sync(FULL, hi8 ? p0 : p2, 8);
        float q1 = (hi8 ? p3 : p1) + __shfl_xor_sync(FULL, hi8 ? p1 : p3, 8);
        o0 = __shfl_sync(FULL, q0, src_d);
        o1 = __shfl_sync(FULL, q1, src_d);
    };
    float4 out;
    red(d0, out.x, out.y);
    red(d1, out.z, out.w);
    return out;
}
#endif

TESSERA_FN void mma_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    float4 r = mma_m16n8k16_sm70(a[0], a[1], a[2], a[3], b[0], b[1]);
    d[0] += r.x; d[1] += r.y; d[2] += r.z; d[3] += r.w;
#else
    (void)d; (void)a; (void)b;
#endif
}

// Clamped bf16x2 to f16x2 conversion for pre-Ampere MMA.
TESSERA_FN u32 bf16x2_to_f16x2(u32 b2) {
    return prim::to_fp16x2(__uint_as_float(b2 << 16u), __uint_as_float(b2 & 0xFFFF0000u));
}

TESSERA_FN void mma_bf16_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    u32 fa[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]),
                 bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    u32 fb[2] = {bf16x2_to_f16x2(b[0]), bf16x2_to_f16x2(b[1])};
    mma_m16n8k16(d, fa, fb);
#endif
}

// Staged m16n8k16 MMA: BF16 on sm_80+, FP16 on sm_70/sm_75.
TESSERA_FN void mma_staged_m16n8k16(float d[4], const u32 a[4], const u32 b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    mma_m16n8k16(d, a, b);
#endif
}

TESSERA_FN void ldmatrix_x2(u32 d[2], const void* smem) {
    u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(s));
#else
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, off = (lane & 3u) << 2u;
    u32 a0 = __shfl_sync(0xFFFFFFFFu, s, g) + off;
    u32 a1 = __shfl_sync(0xFFFFFFFFu, s, g + 8u) + off;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[0]) : "r"(a0));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[1]) : "r"(a1));
#endif
}

TESSERA_FN void ldmatrix_x4(u32 d[4], const void* smem) {
    u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(s));
#else
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, off = (lane & 3u) << 2u;
    u32 a0 = __shfl_sync(0xFFFFFFFFu, s, g) + off;
    u32 a1 = __shfl_sync(0xFFFFFFFFu, s, g + 8u) + off;
    u32 a2 = __shfl_sync(0xFFFFFFFFu, s, g + 16u) + off;
    u32 a3 = __shfl_sync(0xFFFFFFFFu, s, g + 24u) + off;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[0]) : "r"(a0));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[1]) : "r"(a1));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[2]) : "r"(a2));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(d[3]) : "r"(a3));
#endif
}

TESSERA_FN void ldmatrix_x2_trans(u32 d[2], const void* smem) {
    u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(s));
#else
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, c2 = (lane & 3u) << 1u, off = g << 1u;
    auto rd = [&](u32 base) -> u32 {
        u32 p0 = __shfl_sync(0xFFFFFFFFu, s, base + c2) + off;
        u32 p1 = __shfl_sync(0xFFFFFFFFu, s, base + c2 + 1u) + off;
        u16 lo, hi;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(p0));
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(p1));
        return u32(lo) | (u32(hi) << 16u);
    };
    d[0] = rd(0u);
    d[1] = rd(8u);
#endif
}

TESSERA_FN void ldmatrix_x4_trans(u32 d[4], const void* smem) {
    u32 s = static_cast<u32>(__cvta_generic_to_shared(smem));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(s));
#else
    u32 lane = threadIdx.x & 31u, g = lane >> 2u, c2 = (lane & 3u) << 1u, off = g << 1u;
    auto rd = [&](u32 base) -> u32 {
        u32 p0 = __shfl_sync(0xFFFFFFFFu, s, base + c2) + off;
        u32 p1 = __shfl_sync(0xFFFFFFFFu, s, base + c2 + 1u) + off;
        u16 lo, hi;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(p0));
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(p1));
        return u32(lo) | (u32(hi) << 16u);
    };
    d[0] = rd(0u);
    d[1] = rd(8u);
    d[2] = rd(16u);
    d[3] = rd(24u);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TESSERA_FN u32 mx_scale(float amax, float& inv) {
    u32 u = __float_as_uint(__fmul_rn(amax, 0.002232142857f));
    int e = int(u >> 23u) - 127 + ((u & 0x7FFFFFu) != 0u ? 1 : 0);
    if (amax == 0.0f) e = 0;
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    inv = __uint_as_float(u32(127 - e) << 23u);
    return u32(e + 127);
}

TESSERA_FN u16 f2_e4m3x2(float a, float b) {
    u16 r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t;}"
        : "=h"(r)
        : "f"(a), "f"(b));
    return r;
}

TESSERA_FN void mma_mx8(float d[4], const u32 a[4], const u32 b[2], u32 sa, u32 sb) {
    const u16 z = 0u;
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}
#endif

#if defined(X_BF16)
using x_t = u16;
#else
using x_t = float;
#endif
#if defined(Y_BF16)
using y_t = u16;
#else
using y_t = float;
#endif
#if defined(O_BF16)
using o_t = u16;
#else
using o_t = float;
#endif

// Reads one element as float.
TESSERA_FN float load_e(const float* p, u64 idx) { return p[idx]; }
TESSERA_FN float load_e(const u16* p, u64 idx) { return __uint_as_float(u32(p[idx]) << 16u); }

// Reads two elements as float2.
TESSERA_FN float2 load_e2(const float* p) { return *reinterpret_cast<const float2*>(p); }
TESSERA_FN float2 load_e2(const u16* p) {
    u32 h = *reinterpret_cast<const u32*>(p);
    return make_float2(__uint_as_float(h << 16u), __uint_as_float(h & 0xFFFF0000u));
}

// Reads four elements as float4.
TESSERA_FN float4 load_e4(const float* p) { return *reinterpret_cast<const float4*>(p); }
TESSERA_FN float4 load_e4(const u16* p) {
    uint2 h = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(h.x << 16u), __uint_as_float(h.x & 0xFFFF0000u),
                       __uint_as_float(h.y << 16u), __uint_as_float(h.y & 0xFFFF0000u));
}

template <typename E>
TESSERA_FN void load_e4(const E* p, float v[4]) {
    float4 f = load_e4(p);
    v[0] = f.x;
    v[1] = f.y;
    v[2] = f.z;
    v[3] = f.w;
}

TESSERA_FN u32 f32x2_to_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return prim::to_bf16x2(lo, hi);
#endif
}

// Stores one, two, or four output elements.
TESSERA_FN void store_e(float* p, u64 idx, float v) { p[idx] = v; }
TESSERA_FN void store_e(u16* p, u64 idx, float v) { p[idx] = f32_to_bf16(v); }
TESSERA_FN void store_e2(float* p, float v0, float v1) {
    *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
}
TESSERA_FN void store_e2(u16* p, float v0, float v1) {
    *reinterpret_cast<u32*>(p) = f32x2_to_bf16x2(v0, v1);
}
TESSERA_FN void store_e4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
TESSERA_FN void store_e4(u16* p, float4 v) {
    *reinterpret_cast<uint2*>(p) =
        make_uint2(f32x2_to_bf16x2(v.x, v.y), f32x2_to_bf16x2(v.z, v.w));
}

TESSERA_FN float2 load_x2(const x_t* p) { return load_e2(p); }
TESSERA_FN float4 load_x4(const x_t* p) { return load_e4(p); }
TESSERA_FN void load_x4(const x_t* p, float v[4]) { load_e4(p, v); }
TESSERA_FN float load_o(const o_t* p, u64 idx) { return load_e(p, idx); }
TESSERA_FN float2 load_o2(const o_t* p) { return load_e2(p); }
TESSERA_FN void load_o4(const o_t* p, float v[4]) { load_e4(p, v); }
TESSERA_FN void store_y(y_t* p, u64 idx, float v) { store_e(p, idx, v); }
TESSERA_FN void store_y2(y_t* p, float v0, float v1) { store_e2(p, v0, v1); }
TESSERA_FN void store_y4(y_t* p, float4 v) { store_e4(p, v); }

#elif defined(TESSERA_HIP)

template <bool EVICT = false>
TESSERA_FN void ld_nc_v4(const u8* p, u32 dst[4]) {
    uint4 v = *reinterpret_cast<const uint4*>(p);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

TESSERA_FN float f16_to_f32(u32 h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<u16>(h)));
}

TESSERA_FN u16 f32_to_f16(float v) {
    return __builtin_bit_cast(u16, static_cast<_Float16>(v));
}

TESSERA_FN u32 f32x2_to_f16x2(float lo, float hi) {
    return u32(f32_to_f16(lo)) | (u32(f32_to_f16(hi)) << 16u);
}

#endif

}  // namespace mma
}  // namespace tessera

#endif  // TESSERA_MMA_H
