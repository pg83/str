#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#include "common.h"

static const int32_t window[16] __attribute__((aligned(64))) = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};

static inline __m256i mask_cmp(size_t n) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(n >> 2)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

static inline __m256i mask_table(size_t n) {
    return _mm256_loadu_si256((const __m256i *)(window + 8 - (n >> 2)));
}

static inline uint32_t ld32(const void *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline void st32(void *p, uint32_t v) {
    memcpy(p, &v, 4);
}

static inline void *copy_tiny(u8 *d, const u8 *s, size_t n) {
    if (n >= 2) {
        uint16_t x;
        memcpy(&x, s, 2);
        u8 y = s[n - 1];
        memcpy(d, &x, 2);
        d[n - 1] = y;
    } else if (n) {
        d[0] = s[0];
    }

    return d;
}

static inline void *copy_mid(u8 *d, const u8 *s, size_t n) {
    if (n <= 64) {
        __m256i x = _mm256_loadu_si256((const __m256i *)s), y = _mm256_loadu_si256((const __m256i *)(s + n - 32));
        _mm256_storeu_si256((__m256i *)d, x);
        _mm256_storeu_si256((__m256i *)(d + n - 32), y);
        return d;
    }

    return str_table.copy_no[size_class(n)](d, s, n);
}

void *kl_memcpy_avx2_mask_cmp(void *dst, const void *src, size_t n) {
    u8 *d = dst;
    const u8 *s = src;

    if (n <= 32) {
        if (n < 4) {
            return copy_tiny(d, s, n);
        }

        __m256i m = mask_cmp(n);
        __m256i x = _mm256_maskload_epi32((const int *)s, m);
        uint32_t t = ld32(s + n - 4);
        _mm256_maskstore_epi32((int *)d, m, x);
        st32(d + n - 4, t);
        return dst;
    }

    return copy_mid(d, s, n);
}

void *kl_memcpy_avx2_mask_table(void *dst, const void *src, size_t n) {
    u8 *d = dst;
    const u8 *s = src;

    if (n <= 32) {
        if (n < 4) {
            return copy_tiny(d, s, n);
        }

        __m256i m = mask_table(n);
        __m256i x = _mm256_maskload_epi32((const int *)s, m);
        uint32_t t = ld32(s + n - 4);
        _mm256_maskstore_epi32((int *)d, m, x);
        st32(d + n - 4, t);
        return dst;
    }

    return copy_mid(d, s, n);
}

static inline void *fill_mid(u8 *d, int c, size_t n) {
    if (n <= 128) {
        __m256i v = _mm256_set1_epi8((char)c);
        _mm256_storeu_si256((__m256i *)d, v);
        _mm256_storeu_si256((__m256i *)(d + n - 32), v);

        if (n > 64) {
            _mm256_storeu_si256((__m256i *)(d + 32), v);
            _mm256_storeu_si256((__m256i *)(d + n - 64), v);
        }

        return d;
    }

    return str_table.fill[size_class(n)](d, c, n);
}

void *kl_memset_avx2_mask_cmp(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 32) {
        if (n < 4) {
            if (n >= 2) {
                uint16_t q = (uint16_t)((u8)c * 0x0101u);
                memcpy(d, &q, 2);
                d[n - 1] = (u8)c;
            } else if (n) {
                d[0] = (u8)c;
            }

            return dst;
        }

        __m256i v = _mm256_set1_epi8((char)c);
        _mm256_maskstore_epi32((int *)d, mask_cmp(n), v);
        st32(d + n - 4, (uint32_t)_mm256_cvtsi256_si32(v));
        return dst;
    }

    return fill_mid(d, c, n);
}

void *kl_memset_avx2_mask_table(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 32) {
        if (n < 4) {
            if (n >= 2) {
                uint16_t q = (uint16_t)((u8)c * 0x0101u);
                memcpy(d, &q, 2);
                d[n - 1] = (u8)c;
            } else if (n) {
                d[0] = (u8)c;
            }

            return dst;
        }

        __m256i v = _mm256_set1_epi8((char)c);
        _mm256_maskstore_epi32((int *)d, mask_table(n), v);
        st32(d + n - 4, (uint32_t)_mm256_cvtsi256_si32(v));
        return dst;
    }

    return fill_mid(d, c, n);
}
