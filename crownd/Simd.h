#pragma once

#include "Definitions.h"

namespace simd {
#if defined(CROWN_ARM64)
    // The engine's portable NEON backend uses one 128-bit vector. W16/W32 in
    // Nnue.h are derived from sizeof(vec), so its accumulator and dense-layer
    // loops naturally adapt to 8 int16 or 4 int32 lanes.
    using vec = int32x4_t;
    using vec_h = int8x8_t;
    using vec_q = int8x8_t;
    using vec_f = float32x4_t;

    ForceInline vec setzero() { return vdupq_n_s32(0); }
    ForceInline vec set1_epi8(int x) { return vreinterpretq_s32_s8(vdupq_n_s8((int8_t)x)); }
    ForceInline vec set1_epi16(int16_t x) { return vreinterpretq_s32_s16(vdupq_n_s16(x)); }
    ForceInline vec set1_epi32(int32_t x) { return vdupq_n_s32(x); }
    ForceInline vec_f set1_ps(float x) { return vdupq_n_f32(x); }

    ForceInline vec load(const void* p) { return vld1q_s32(reinterpret_cast<const int32_t*>(p)); }
    ForceInline void store(void* p, vec v) { vst1q_s32(reinterpret_cast<int32_t*>(p), v); }
    ForceInline vec_h load_h(const void* p) { return vld1_s8(reinterpret_cast<const int8_t*>(p)); }
    ForceInline void store_h(void* p, vec_h v) { vst1_s8(reinterpret_cast<int8_t*>(p), v); }
    ForceInline void store_q(void* p, vec_q v) {
        vst1_lane_u32(reinterpret_cast<uint32_t*>(p), vreinterpret_u32_s8(v), 0);
    }

    ForceInline vec add_epi16(vec a, vec b) {
        return vreinterpretq_s32_s16(vaddq_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
    }
    ForceInline vec sub_epi16(vec a, vec b) {
        return vreinterpretq_s32_s16(vsubq_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
    }
    ForceInline vec min_epi16(vec a, vec b) {
        return vreinterpretq_s32_s16(vminq_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
    }
    ForceInline vec max_epi16(vec a, vec b) {
        return vreinterpretq_s32_s16(vmaxq_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
    }
    ForceInline vec mulhrs_epi16(vec a, vec b) {
        return vreinterpretq_s32_s16(vqrdmulhq_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
    }
    ForceInline vec slli_epi16(vec a, int n) {
        return vreinterpretq_s32_s16(vshlq_s16(vreinterpretq_s16_s32(a), vdupq_n_s16((int16_t)n)));
    }

    ForceInline vec add_epi32(vec a, vec b) { return vaddq_s32(a, b); }
    ForceInline vec min_epi32(vec a, vec b) { return vminq_s32(a, b); }
    ForceInline vec max_epi32(vec a, vec b) { return vmaxq_s32(a, b); }
    ForceInline vec srli_epi32(vec a, int n) {
        return vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(a), vdupq_n_s32(-n)));
    }
    ForceInline int reduce_add_epi32(vec v) { return vaddvq_s32(v); }

    ForceInline vec_f cvtepi32_ps(vec v) { return vcvtq_f32_s32(v); }
    ForceInline vec cvtps_epi32(vec_f v) { return vcvtnq_s32_f32(v); }
    ForceInline vec_f mul_ps(vec_f a, vec_f b) { return vmulq_f32(a, b); }

    ForceInline vec cvtepi8_epi16(vec_h v) {
        return vreinterpretq_s32_s16(vmovl_s8(v));
    }
    // The first NNUE layer uses unsigned activations (0..254) multiplied by
    // signed int8 weights. Keep the full unsigned range when narrowing: signed
    // saturation here would corrupt values above 127.
    ForceInline vec_h cvtepi16_epi8(vec v) {
        return vreinterpret_s8_u8(vqmovun_s16(vreinterpretq_s16_s32(v)));
    }
    ForceInline vec_q cvtepi32_epi8(vec v) {
        const int16x4_t narrow16 = vqmovn_s32(v);
        const uint8x8_t narrow8 = vqmovun_s16(vcombine_s16(narrow16, vdup_n_s16(0)));
        return vreinterpret_s8_u8(narrow8);
    }

    // Exact unsigned-byte x signed-byte dot product, matching dpbusd/VNNI.
    // One 128-bit input contains four independent groups of four products.
    ForceInline vec dpbusd(vec acc, vec a, vec b) {
        const uint8x16_t ua = vreinterpretq_u8_s32(a);
        const int8x16_t sb = vreinterpretq_s8_s32(b);
#if defined(__ARM_FEATURE_DOTPROD)
        // SDOT is signed x signed. Center each unsigned activation around 128,
        // then add 128 * sum(weights) for each group of four to recover u8*s8.
        const int8x16_t centered = vreinterpretq_s8_u8(vsubq_u8(ua, vdupq_n_u8(128)));
        const int32x4_t dot = vdotq_s32(acc, centered, sb);
        const int16x8_t weightPairs = vpaddlq_s8(sb);
        const int16x4_t weightGroups = vpadd_s16(vget_low_s16(weightPairs), vget_high_s16(weightPairs));
        const int32x4_t correction = vshlq_n_s32(vmovl_s16(weightGroups), 7);
        return vaddq_s32(dot, correction);
#else
        const int16x8_t productsLo = vmulq_s16(
            vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ua))),
            vmovl_s8(vget_low_s8(sb)));
        const int16x8_t productsHi = vmulq_s16(
            vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ua))),
            vmovl_s8(vget_high_s8(sb)));
        const int32x4_t pairsLo = vpaddlq_s16(productsLo);
        const int32x4_t pairsHi = vpaddlq_s16(productsHi);
        const int32x2_t sumsLo = vpadd_s32(vget_low_s32(pairsLo), vget_high_s32(pairsLo));
        const int32x2_t sumsHi = vpadd_s32(vget_low_s32(pairsHi), vget_high_s32(pairsHi));
        return vaddq_s32(acc, vcombine_s32(sumsLo, sumsHi));
#endif
    }
#elif HAS_AVX512
    using vec = __m512i;
    using vec_h = __m256i;
    using vec_q = __m128i;
    using vec_f = __m512;

    ForceInline vec setzero() { return _mm512_setzero_si512(); }
    ForceInline vec set1_epi8(int x) { return _mm512_set1_epi8(x); }
    ForceInline vec set1_epi16(int16_t x) { return _mm512_set1_epi16(x); }
    ForceInline vec set1_epi32(int32_t x) { return _mm512_set1_epi32(x); }
    ForceInline vec_f set1_ps(float x) { return _mm512_set1_ps(x); }

    ForceInline vec  load(const void* p) { return _mm512_load_si512(p); }
    ForceInline void store(void* p, vec v) { _mm512_store_si512(p, v); }
    ForceInline vec_h load_h(const void* p) { return _mm256_load_si256((const __m256i*)p); }
    ForceInline void store_h(void* p, vec_h v) { _mm256_store_si256((__m256i*)p, v); }
    ForceInline void store_q(void* p, vec_q v) { _mm_store_si128((__m128i*)p, v); }

    ForceInline vec add_epi16(vec a, vec b) { return _mm512_add_epi16(a, b); }
    ForceInline vec sub_epi16(vec a, vec b) { return _mm512_sub_epi16(a, b); }
    ForceInline vec min_epi16(vec a, vec b) { return _mm512_min_epi16(a, b); }
    ForceInline vec max_epi16(vec a, vec b) { return _mm512_max_epi16(a, b); }
    ForceInline vec mulhrs_epi16(vec a, vec b) { return _mm512_mulhrs_epi16(a, b); }
    ForceInline vec slli_epi16(vec a, int n) { return _mm512_slli_epi16(a, n); }

    ForceInline vec add_epi32(vec a, vec b) { return _mm512_add_epi32(a, b); }
    ForceInline vec min_epi32(vec a, vec b) { return _mm512_min_epi32(a, b); }
    ForceInline vec max_epi32(vec a, vec b) { return _mm512_max_epi32(a, b); }
    ForceInline vec srli_epi32(vec a, int n) { return _mm512_srli_epi32(a, n); }
    ForceInline int reduce_add_epi32(vec v) { return _mm512_reduce_add_epi32(v); }

    ForceInline vec_f cvtepi32_ps(vec v) { return _mm512_cvtepi32_ps(v); }
    ForceInline vec   cvtps_epi32(vec_f v) { return _mm512_cvtps_epi32(v); }
    ForceInline vec_f mul_ps(vec_f a, vec_f b) { return _mm512_mul_ps(a, b); }

    ForceInline vec   cvtepi8_epi16(vec_h v) { return _mm512_cvtepi8_epi16(v); }
    ForceInline vec_h cvtepi16_epi8(vec v) { return _mm512_cvtepi16_epi8(v); }
    ForceInline vec_q cvtepi32_epi8(vec v) { return _mm512_cvtepi32_epi8(v); }
    ForceInline vec   zext(vec_h v) { return _mm512_zextsi256_si512(v); }

    ForceInline vec mask_permutexvar_epi8(vec src, U64 m, vec idx, vec v) { return _mm512_mask_permutexvar_epi8(src, m, idx, v); }
    ForceInline vec shuffle_epi8(vec a, vec b) { return _mm512_shuffle_epi8(a, b); }
    ForceInline U64 test_epi8_mask(vec a, vec b) { return _mm512_test_epi8_mask(a, b); }
    ForceInline vec mask_mov_epi8(vec src, U64 m, vec a) { return _mm512_mask_mov_epi8(src, m, a); }

    ForceInline vec dpbusd(vec acc, vec a, vec b) {
#if defined(__AVX512VNNI__)
        return _mm512_dpbusd_epi32(acc, a, b);
#else
        vec i16 = _mm512_maddubs_epi16(a, b);
        vec one = _mm512_set1_epi16(1);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(i16, one));
#endif
    }
#else
    using vec = __m256i;
    using vec_h = __m128i;
    using vec_q = __m128i;
    using vec_f = __m256;

    ForceInline vec setzero() { return _mm256_setzero_si256(); }
    ForceInline vec set1_epi8(int x) { return _mm256_set1_epi8(x); }
    ForceInline vec set1_epi16(int16_t x) { return _mm256_set1_epi16(x); }
    ForceInline vec set1_epi32(int32_t x) { return _mm256_set1_epi32(x); }
    ForceInline vec_f set1_ps(float x) { return _mm256_set1_ps(x); }

    ForceInline vec load(const void* p) { return _mm256_load_si256((const __m256i*)p); }
    ForceInline void store(void* p, vec v) { _mm256_store_si256((__m256i*)p, v); }
    ForceInline vec_h load_h(const void* p) { return _mm_load_si128((const __m128i*)p); }
    ForceInline void store_h(void* p, vec_h v) { _mm_store_si128((__m128i*)p, v); }
    ForceInline void store_q(void* p, vec_q v) { _mm_storel_epi64((__m128i*)p, v); }

    ForceInline vec add_epi16(vec a, vec b) { return _mm256_add_epi16(a, b); }
    ForceInline vec sub_epi16(vec a, vec b) { return _mm256_sub_epi16(a, b); }
    ForceInline vec min_epi16(vec a, vec b) { return _mm256_min_epi16(a, b); }
    ForceInline vec max_epi16(vec a, vec b) { return _mm256_max_epi16(a, b); }
    ForceInline vec mulhrs_epi16(vec a, vec b) { return _mm256_mulhrs_epi16(a, b); }
    ForceInline vec slli_epi16(vec a, int n) { return _mm256_slli_epi16(a, n); }

    ForceInline vec add_epi32(vec a, vec b) { return _mm256_add_epi32(a, b); }
    ForceInline vec min_epi32(vec a, vec b) { return _mm256_min_epi32(a, b); }
    ForceInline vec max_epi32(vec a, vec b) { return _mm256_max_epi32(a, b); }
    ForceInline vec srli_epi32(vec a, int n) { return _mm256_srli_epi32(a, n); }

    ForceInline int reduce_add_epi32(vec v) {
        vec_h s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        vec_h hi64 = _mm_unpackhi_epi64(s, s);
        vec_h sum64 = _mm_add_epi32(hi64, s);
        vec_h hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
        vec_h sum32 = _mm_add_epi32(sum64, hi32);
        return _mm_cvtsi128_si32(sum32);
    }

    ForceInline vec_f cvtepi32_ps(vec v) { return _mm256_cvtepi32_ps(v); }
    ForceInline vec   cvtps_epi32(vec_f v) { return _mm256_cvtps_epi32(v); }
    ForceInline vec_f mul_ps(vec_f a, vec_f b) { return _mm256_mul_ps(a, b); }

    ForceInline vec cvtepi8_epi16(vec_h v) { return _mm256_cvtepi8_epi16(v); }

    ForceInline vec_h cvtepi16_epi8(vec v) {
        return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    }

    ForceInline vec_q cvtepi32_epi8(vec v) {
        const vec_h p16 = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        return _mm_packus_epi16(p16, p16);
    }

    ForceInline vec dpbusd(vec acc, vec a, vec b) {
#if defined(__AVXVNNI__)
        return _mm256_dpbusd_avx_epi32(acc, a, b);
#else
        vec i16 = _mm256_maddubs_epi16(a, b);
        vec one = _mm256_set1_epi16(1);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(i16, one));
#endif
    }
#endif
}