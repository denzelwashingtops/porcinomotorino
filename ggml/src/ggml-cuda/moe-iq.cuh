#pragma once

#include "common.cuh"
#include "vecdotq.cuh"

// i-quant expert rows at decode, one item of 32 values at a time: used by moe_coal_iq (moe-vec.cu) and the routed-expert stage of hc-persist.cu.

static __device__ __forceinline__ uint32_t moe_iq_u16x2(const char * p) { // 4 bytes at a 2-byte aligned address
    return (uint32_t) *(const uint16_t *) p | ((uint32_t) *(const uint16_t *) (p + 2) << 16);
}

// q2_0: the 4 values of one byte (2-bit codes 0..3 = -1, 0, 1, 2) as bytes, as vec_dot_q2_0_q8_1
static __device__ __forceinline__ int moe_q20_x4(const uint32_t q) {
    const uint32_t idx = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
    return (int) __builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, idx);
}

// types without LDS tables and without a GLU variant (expert down only)
static constexpr bool moe_iq_plain(const ggml_type t) {
    return t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q2_0;
}

// one item's weight bytes (loaded ahead of their use): iq2_xs: d, qs of the sub-block (4 x 16 bits), its scale byte;
// iq3_xxs: d, the 8 grid indices, the signs | scale word; iq4_xs: d, the sub-block's 16 qs bytes (a, b, c, e), its
// 6-bit scale - 32 (s); iq3_s: d, the 8 qs bytes (a, b), the 4 sign bytes (c), qh | scale << 8 (e)
struct moe_iq_raw {
    uint32_t a, b, c, e;
    uint16_t d;
    int      s;
};

template <ggml_type type>
static __device__ __forceinline__ moe_iq_raw moe_iq_load(const char * __restrict__ row, const int it) {
    const int sb = it / 8, ib = it % 8;
    moe_iq_raw r;
    if constexpr (type == GGML_TYPE_IQ2_XS) {
        // 74 bytes: d, qs[32] (9-bit grid index | 7-bit sign index << 9), scales[8] (4 bits per 16 values)
        const char * b = row + sb*sizeof(block_iq2_xs);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 8*ib);
        r.b = moe_iq_u16x2(b + 6 + 8*ib);
        r.c = (uint8_t) b[2 + QK_K/4 + ib];
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        // 136 bytes: d, scales_h (2 bits per sub-block), scales_l[4] (4 bits per sub-block), qs[128] (16 bytes per
        // sub-block: value j in the low nibble of byte j, value 16 + j in its high nibble); rows are 8-byte aligned
        const char * b = row + sb*sizeof(block_iq4_xs);
        const uint32_t h = *(const uint32_t *) b;
        const uint2 q0 = *(const uint2 *) (b + 8 + 16*ib);
        const uint2 q1 = *(const uint2 *) (b + 16 + 16*ib);
        r.d = h & 0xFFFF;
        r.s = (int) ((((uint8_t) b[4 + ib/2] >> (4*(ib & 1))) & 0xF) | (((h >> (16 + 2*ib)) & 3) << 4)) - 32;
        r.a = q0.x; r.b = q0.y; r.c = q1.x; r.e = q1.y;
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        // 18 bytes per 32 values: d, qs[16] laid out as an iq4_xs sub-block; blocks are 2-byte aligned
        const char * b = row + it*sizeof(block_iq4_nl);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2);  r.b = moe_iq_u16x2(b + 6);
        r.c = moe_iq_u16x2(b + 10); r.e = moe_iq_u16x2(b + 14);
    } else if constexpr (type == GGML_TYPE_Q2_0) {
        // 18 bytes per 64 values: d, qs[16] (2 bits per value); the item is half it % 2 of block it / 2
        const char * b = row + (it/2)*sizeof(block_q2_0);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 8*(it & 1));
        r.b = moe_iq_u16x2(b + 6 + 8*(it & 1));
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        // 66 bytes: d, qs[32] (per sub-block: 4 grid indices (8 bits), then 4 x 7-bit sign sets | 4-bit scale << 28)
        const char * b = row + sb*sizeof(block_iq2_xxs);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 8*ib);
        r.b = moe_iq_u16x2(b + 6 + 8*ib);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        // 82 bytes: d, qs[32] (grid index low bytes, 8 values each), signs[32], qh[8] (index bits 8, 9), scales[8]
        const char * b = row + sb*sizeof(block_iq2_s);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 4*ib);
        r.b = moe_iq_u16x2(b + 2 + QK_K/8 + 4*ib);
        r.c = (uint8_t) b[2 + QK_K/4 + QK_K/32 + ib];
        r.e = (uint8_t) b[2 + QK_K/4 + ib];
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        // 110 bytes: d, qs[64] (grid index low bytes, 4 values each), qh[8] (their 9th bits), signs[32], scales[4]
        const char * b = row + sb*sizeof(block_iq3_s);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 8*ib);
        r.b = moe_iq_u16x2(b + 6 + 8*ib);
        r.c = moe_iq_u16x2(b + 2 + QK_K/4 + QK_K/32 + 4*ib);
        r.e = (uint8_t) b[2 + QK_K/4 + ib] | ((((uint8_t) b[2 + QK_K/4 + QK_K/32 + QK_K/8 + ib/2] >> (4*(ib & 1))) & 0xFu) << 8);
    } else {
        static_assert(type == GGML_TYPE_IQ3_XXS, "unsupported type");
        // 98 bytes: d, qs[64] (grid indices, 4 values each), then per sub-block 4 x 7-bit sign sets | scale << 28
        const char * b = row + sb*sizeof(block_iq3_xxs);
        r.d = *(const uint16_t *) b;
        r.a = moe_iq_u16x2(b + 2 + 8*ib);
        r.b = moe_iq_u16x2(b + 6 + 8*ib);
        r.c = moe_iq_u16x2(b + 2 + QK_K/4 + 4*ib);
    }
    return r;
}

// The kernels are bound by LDS and VALU work per item (gfx906 counters, gate at 1 token: ~76 VALU, ~14 LDS and ~3.4
// VMEM instructions per 32 values), not by memory; computing the sign masks in registers instead of the LDS table
// measured no gain (tg 61.3 -> 60.9 t/s).
template <ggml_type type>
static __device__ __forceinline__ float moe_iq_dot(const moe_iq_raw & r, const block_q8_1 * __restrict__ ys, const int it,
        const uint2 * __restrict__ g2, const uint32_t * __restrict__ g3, const uint2 * __restrict__ sg) {
    const block_q8_1 * yb = ys + it;
    const int * yq = (const int *) yb->qs;
    const float d = __half2float(__ushort_as_half(r.d));
    if constexpr (type == GGML_TYPE_IQ2_XS) {
        int s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = ((k < 2 ? r.a : r.b) >> (16*(k & 1))) & 0xFFFF;
            const uint2 g = g2[q & 0x1FF];
            const uint2 m = sg[q >> 9];
            const int v0 = (int) ((g.x ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((g.y ^ m.y) + (m.y & 0x01010101u));
            s[k] = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], 0));
        }
        const int si = (2*(int) (r.c & 0xF) + 1)*(s[0] + s[1]) + (2*(int) (r.c >> 4) + 1)*(s[2] + s[3]);
        return d*0.125f*__low2float(yb->ds)*(float) si;
    } else if constexpr (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL) {
        // non-linear 4-bit values from kvalues_iq4nl by byte permutes (no tables in LDS); iq4_nl has no sub-block scale
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16((int) (k == 0 ? r.a : k == 1 ? r.b : k == 2 ? r.c : r.e), kvalues_iq4nl);
            s = ggml_cuda_dp4a(v.y, yq[k + 4], ggml_cuda_dp4a(v.x, yq[k], s));
        }
        return d*__low2float(yb->ds)*(float) (type == GGML_TYPE_IQ4_NL ? s : r.s*s);
    } else if constexpr (type == GGML_TYPE_Q2_0) {
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = (k < 2 ? r.a : r.b) >> (16*(k & 1));
            s = ggml_cuda_dp4a(moe_q20_x4((q >> 8) & 0xFF), yq[2*k + 1], ggml_cuda_dp4a(moe_q20_x4(q & 0xFF), yq[2*k], s));
        }
        return d*__low2float(yb->ds)*(float) s;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        // 8 values per grid entry (iq2xxs_grid in g2), signs as for iq2_xs; d*(0.5 + ls)/4 = d*(2*ls + 1)/8
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 g = g2[(r.a >> (8*k)) & 0xFF];
            const uint2 m = sg[(r.b >> (7*k)) & 0x7F];
            const int v0 = (int) ((g.x ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((g.y ^ m.y) + (m.y & 0x01010101u));
            s = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], s));
        }
        return d*0.125f*__low2float(yb->ds)*(float) ((2*(int) (r.b >> 28) + 1)*s);
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        // 8 values per grid entry (iq2s_grid in g2; index: qs byte | 2 qh bits << 8), sg indexed by the sign byte
        int s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 g = g2[((r.a >> (8*k)) & 0xFF) | ((r.e << (8 - 2*k)) & 0x300)];
            const uint2 m = sg[(r.b >> (8*k)) & 0xFF];
            const int v0 = (int) ((g.x ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((g.y ^ m.y) + (m.y & 0x01010101u));
            s[k] = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], 0));
        }
        const int si = (2*(int) (r.c & 0xF) + 1)*(s[0] + s[1]) + (2*(int) (r.c >> 4) + 1)*(s[2] + s[3]);
        return d*0.125f*__low2float(yb->ds)*(float) si;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        // 4 values per grid entry (iq3s_grid in g3; index: qs byte | qh bit << 8), sg indexed by the sign byte
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ii = (k < 2 ? r.a : r.b) >> (16*(k & 1));
            const uint32_t gl = g3[(ii & 0xFF)        | ((r.e << (8 - 2*k)) & 0x100)];
            const uint32_t gh = g3[((ii >> 8) & 0xFF) | ((r.e << (7 - 2*k)) & 0x100)];
            const uint2 m = sg[(r.c >> (8*k)) & 0xFF];
            const int v0 = (int) ((gl ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((gh ^ m.y) + (m.y & 0x01010101u));
            s = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], s));
        }
        return d*__low2float(yb->ds)*(float) ((2*(int) (r.e >> 8) + 1)*s);
    } else {
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ii = k < 2 ? r.a : r.b;
            const uint32_t gl = g3[(ii >> (16*(k & 1)))     & 0xFF];
            const uint32_t gh = g3[(ii >> (16*(k & 1) + 8)) & 0xFF];
            const uint2 m = sg[(r.c >> (7*k)) & 0x7F];
            const int v0 = (int) ((gl ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((gh ^ m.y) + (m.y & 0x01010101u));
            s = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], s));
        }
        return d*0.25f*__low2float(yb->ds)*(float) ((2*(int) (r.c >> 28) + 1)*s);
    }
}

// decode one gate/up weight item once and dot against nq tokens sharing the expert (xqk[tok[q]][it])
template <ggml_type type, int T>
static __device__ __forceinline__ void moe_iq_dot_multi(const moe_iq_raw & r, const block_q8_1 (*xqk)[80], const int it,
        const uint2 * __restrict__ g2, const uint32_t * __restrict__ g3, const uint2 * __restrict__ sg,
        const int nq, const int tok[T], float acc[T]) {
    if constexpr (T == 1) {
        (void) nq; (void) tok;
        acc[0] += moe_iq_dot<type>(r, xqk[0], it, g2, g3, sg);
        return;
    }
    const float d = __half2float(__ushort_as_half(r.d));
    if constexpr (type == GGML_TYPE_IQ2_S) {
        int slo[T], shi[T];
#pragma unroll
        for (int q = 0; q < T; ++q) { slo[q] = 0; shi[q] = 0; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 g = g2[((r.a >> (8*k)) & 0xFF) | ((r.e << (8 - 2*k)) & 0x300)];
            const uint2 m = sg[(r.b >> (8*k)) & 0xFF];
            const int v0 = (int) ((g.x ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((g.y ^ m.y) + (m.y & 0x01010101u));
#pragma unroll
            for (int q = 0; q < T; ++q) {
                if (q < nq) {
                    const int * yq = (const int *) xqk[tok[q]][it].qs;
                    const int dp = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], 0));
                    if (k < 2) { slo[q] += dp; } else { shi[q] += dp; }
                }
            }
        }
        const int sc0 = 2*(int) (r.c & 0xF) + 1, sc1 = 2*(int) (r.c >> 4) + 1;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            if (q < nq) {
                acc[q] += d*0.125f*__low2float(xqk[tok[q]][it].ds)*(float) (sc0*slo[q] + sc1*shi[q]);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        int s[T];
#pragma unroll
        for (int q = 0; q < T; ++q) { s[q] = 0; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ii = (k < 2 ? r.a : r.b) >> (16*(k & 1));
            const uint32_t gl = g3[(ii & 0xFF)        | ((r.e << (8 - 2*k)) & 0x100)];
            const uint32_t gh = g3[((ii >> 8) & 0xFF) | ((r.e << (7 - 2*k)) & 0x100)];
            const uint2 m = sg[(r.c >> (8*k)) & 0xFF];
            const int v0 = (int) ((gl ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((gh ^ m.y) + (m.y & 0x01010101u));
#pragma unroll
            for (int q = 0; q < T; ++q) {
                if (q < nq) {
                    const int * yq = (const int *) xqk[tok[q]][it].qs;
                    s[q] = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], s[q]));
                }
            }
        }
        const int sc = 2*(int) (r.e >> 8) + 1;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            if (q < nq) {
                acc[q] += d*__low2float(xqk[tok[q]][it].ds)*(float) (sc*s[q]);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        int s[T];
#pragma unroll
        for (int q = 0; q < T; ++q) { s[q] = 0; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ii = k < 2 ? r.a : r.b;
            const uint32_t gl = g3[(ii >> (16*(k & 1)))     & 0xFF];
            const uint32_t gh = g3[(ii >> (16*(k & 1) + 8)) & 0xFF];
            const uint2 m = sg[(r.c >> (7*k)) & 0x7F];
            const int v0 = (int) ((gl ^ m.x) + (m.x & 0x01010101u));
            const int v1 = (int) ((gh ^ m.y) + (m.y & 0x01010101u));
#pragma unroll
            for (int q = 0; q < T; ++q) {
                if (q < nq) {
                    const int * yq = (const int *) xqk[tok[q]][it].qs;
                    s[q] = ggml_cuda_dp4a(v1, yq[2*k + 1], ggml_cuda_dp4a(v0, yq[2*k], s[q]));
                }
            }
        }
        const int sc = 2*(int) (r.c >> 28) + 1;
#pragma unroll
        for (int q = 0; q < T; ++q) {
            if (q < nq) {
                acc[q] += d*0.25f*__low2float(xqk[tok[q]][it].ds)*(float) (sc*s[q]);
            }
        }
    } else {
        static_assert(type == GGML_TYPE_IQ4_XS, "unsupported gate/up type");
        int s[T];
#pragma unroll
        for (int q = 0; q < T; ++q) { s[q] = 0; }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16((int) (k == 0 ? r.a : k == 1 ? r.b : k == 2 ? r.c : r.e), kvalues_iq4nl);
#pragma unroll
            for (int q = 0; q < T; ++q) {
                if (q < nq) {
                    const int * yq = (const int *) xqk[tok[q]][it].qs;
                    s[q] = ggml_cuda_dp4a(v.y, yq[k + 4], ggml_cuda_dp4a(v.x, yq[k], s[q]));
                }
            }
        }
#pragma unroll
        for (int q = 0; q < T; ++q) {
            if (q < nq) {
                acc[q] += d*__low2float(xqk[tok[q]][it].ds)*(float) (r.s*s[q]);
            }
        }
    }
}
