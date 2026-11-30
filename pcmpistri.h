#ifndef STR_PCMPISTRI_H
#define STR_PCMPISTRI_H
#include "common.h"

static inline __m128i load16_from(const u8 *p, size_t *valid) {
    size_t k = (uintptr_t)p & 15;
    __m128i idx = _mm_add_epi8(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm_set1_epi8((char)k));
    idx = _mm_or_si128(idx, _mm_cmpgt_epi8(idx, _mm_set1_epi8(15)));
    *valid = 16 - k;
    return _mm_shuffle_epi8(load16a(align_down(p, 16)), idx);
}

static inline int load_set16(const u8 *set, __m128i *out) {
    __m128i v;

    if (page_left(set) >= 16) {
        v = load16(set);
    } else {
        size_t valid;
        v = load16_from(set, &valid);

        if (!(zero_mask16(v) & ((1u << valid) - 1))) {
            __m128i idx = _mm_sub_epi8(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm_set1_epi8((char)valid));
            v = _mm_or_si128(v, _mm_shuffle_epi8(load16a(set + valid), idx));
        }
    }

    if (zero_mask16(v) || set[16] == 0) {
        *out = v;
        return 1;
    }

    return 0;
}

static inline __m128i load_head16(const u8 *s, size_t *valid) {
    if (page_left(s) >= 16) {
        *valid = 16;
        return load16(s);
    }

    return load16_from(s, valid);
}

static inline const u8 *after_head(const u8 *s, size_t valid) {
    return valid == 16 ? align_down(s + 16, 16) : s + valid;
}

#define SPN_MODE (_SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_NEGATIVE_POLARITY | _SIDD_LEAST_SIGNIFICANT)
#define CSPN_MODE (_SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_POSITIVE_POLARITY | _SIDD_LEAST_SIGNIFICANT)

static inline unsigned cspn_index(__m128i set, __m128i text) {
    unsigned i = (unsigned)_mm_cmpistri(set, text, CSPN_MODE);

    if (i == 16 && _mm_cmpistrz(set, text, CSPN_MODE)) {
        i = ctz(zero_mask16(text));
    }

    return i;
}

static inline unsigned cspn_stop(__m128i set, __m128i text) {
    unsigned i = (unsigned)_mm_cmpistri(set, text, CSPN_MODE);
    return i < 16 ? i : ctz(zero_mask16(text));
}

#define SPN_MASK_MODE (SPN_MODE | _SIDD_BIT_MASK)
#define CSPN_MASK_MODE (CSPN_MODE | _SIDD_BIT_MASK)

static inline int load_set_second16(const u8 *set, __m128i *out) {
    return load_set16(set + 16, out);
}

static inline unsigned spn2_misses(__m128i set1, __m128i set2, __m128i text) {
    return (unsigned)_mm_cvtsi128_si32(_mm_cmpistrm(set1, text, SPN_MASK_MODE))
           & (unsigned)_mm_cvtsi128_si32(_mm_cmpistrm(set2, text, SPN_MASK_MODE));
}

static inline unsigned cspn2_index(__m128i set1, __m128i set2, __m128i text) {
    unsigned m = (unsigned)_mm_cvtsi128_si32(_mm_cmpistrm(set1, text, CSPN_MASK_MODE))
               | (unsigned)_mm_cvtsi128_si32(_mm_cmpistrm(set2, text, CSPN_MASK_MODE));

    if (m) {
        return ctz(m);
    }

    if (_mm_cmpistrz(set1, text, CSPN_MASK_MODE)) {
        return ctz(zero_mask16(text));
    }

    return 16;
}

#endif
