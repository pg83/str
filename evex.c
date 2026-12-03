#include "common.h"

static inline void mstore16(void *p, __mmask16 k, __m128i v) {
    _mm_mask_storeu_epi8(p, k, v);
}

static inline __m256i load256(const void *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline __m256i load256a(const void *p) {
    return _mm256_load_si256((const __m256i *)p);
}

static inline void store256(void *p, __m256i v) {
    _mm256_storeu_si256((__m256i *)p, v);
}

static inline __mmask32 low_mask32(size_t n) {
    return (__mmask32)_bzhi_u32(0xffffffffu, (unsigned)n);
}

static inline unsigned through_first(unsigned m) {
    return m ^ (m - 1);
}

static inline int window_out(const void *p, unsigned w) {
    return ((uintptr_t)p & 4095) > 4096 - w;
}

static inline unsigned zero_mask32(__m256i v) {
    return _mm256_testn_epi8_mask(v, v);
}

static inline unsigned nonzero_mask32(__m256i v) {
    return _mm256_test_epi8_mask(v, v);
}

static inline void *found_before(const u8 *r, const u8 *end) {
    return r < end ? (void *)r : 0;
}

void *chr_loop_evex(const u8 *s, u8 c, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    __m256i v = _mm256_set1_epi8((char)c);
    const u8 *end = s + n, *from = align_down(s + 32, 16), *a = align_down(from, 32);
    unsigned m = _mm256_cmpeq_epi8_mask(load256a(a), v) >> (from - a) << (from - a);

    if (m) {
        return found_before(a + ctz(m), end);
    }

    for (a += 32; ((uintptr_t)a & 127) && a < end; a += 32) {
        m = _mm256_cmpeq_epi8_mask(load256a(a), v);

        if (m) {
            return found_before(a + ctz(m), end);
        }
    }

    for (; a < end; a += 128) {
        __m256i x0 = _mm256_xor_si256(load256a(a), v), x1 = _mm256_xor_si256(load256a(a + 32), v);
        __m256i x2 = _mm256_xor_si256(load256a(a + 64), v), x3 = _mm256_xor_si256(load256a(a + 96), v);

        if (zero_mask32(_mm256_min_epu8(_mm256_min_epu8(x0, x1), _mm256_min_epu8(x2, x3)))) {
            m = zero_mask32(x0);

            if (m) {
                return found_before(a + ctz(m), end);
            }

            m = zero_mask32(x1);

            if (m) {
                return found_before(a + 32 + ctz(m), end);
            }

            m = zero_mask32(x2);

            if (m) {
                return found_before(a + 64 + ctz(m), end);
            }

            return found_before(a + 96 + ctz(zero_mask32(x3)), end);
        }
    }

    return 0;
}

static inline int diff4(const u8 *a, const u8 *b, size_t i, __m256i x0, __m256i x1, __m256i x2, __m256i x3) {
    unsigned m = nonzero_mask32(x0);

    if (m) {
        return byte_diff(a, b, i + ctz(m));
    }

    m = nonzero_mask32(x1);

    if (m) {
        return byte_diff(a, b, i + 32 + ctz(m));
    }

    m = nonzero_mask32(x2);

    if (m) {
        return byte_diff(a, b, i + 64 + ctz(m));
    }

    return byte_diff(a, b, i + 96 + ctz(nonzero_mask32(x3)));
}

int cmp_loop_evex(const u8 *a, const u8 *b, size_t n) {
    __m256i x0, x1, x2, x3;

    for (size_t i = 64 - ((uintptr_t)a & 31); i + 128 < n; i += 128) {
        x0 = _mm256_xor_si256(load256a(a + i), load256(b + i));
        x1 = _mm256_xor_si256(load256a(a + i + 32), load256(b + i + 32));
        x2 = _mm256_xor_si256(load256a(a + i + 64), load256(b + i + 64));
        x3 = _mm256_xor_si256(load256a(a + i + 96), load256(b + i + 96));

        if (nonzero_mask32(_mm256_or_si256(_mm256_ternarylogic_epi32(x0, x1, x2, 0xfe), x3))) {
            return diff4(a, b, i, x0, x1, x2, x3);
        }
    }

    size_t i = n - 128;
    x0 = _mm256_xor_si256(load256(a + i), load256(b + i));
    x1 = _mm256_xor_si256(load256(a + i + 32), load256(b + i + 32));
    x2 = _mm256_xor_si256(load256(a + i + 64), load256(b + i + 64));
    x3 = _mm256_xor_si256(load256(a + i + 96), load256(b + i + 96));
    return nonzero_mask32(_mm256_or_si256(_mm256_ternarylogic_epi32(x0, x1, x2, 0xfe), x3)) ? diff4(a, b, i, x0, x1, x2, x3) : 0;
}

void *memchr_evex(const void *p, int c, size_t n) {
    const u8 *s = (const u8 *)p;
    __m256i v = _mm256_set1_epi8((char)c);
    unsigned m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);
    const u8 *a = align_down(s, 32) + 32;

    if (left >= 32) {
        m = _mm256_cmpeq_epi8_mask(load256(s), v);

        size_t i = _tzcnt_u32(m);

        if (n <= 32) {
            return i < n ? (void *)(s + i) : 0;
        }

        if (i < 32) {
            return (void *)(s + i);
        }
    } else {
        m = _mm256_cmpeq_epi8_mask(load256a(align_down(s, 32)), v) >> ((uintptr_t)s & 31);

        if (m) {
            size_t i = ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left) {
            return 0;
        }

        m = _mm256_cmpeq_epi8_mask(load256a(s + left), v);

        if (m) {
            size_t i = left + ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left + 32) {
            return 0;
        }

        a = s + left + 32;
    }

    for (int k = 0; k < 2; k++, a += 32) {
        m = _mm256_cmpeq_epi8_mask(load256a(a), v);

        if (m) {
            size_t i = (size_t)(a - s) + ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if ((size_t)(a - s) + 32 >= n) {
            return 0;
        }
    }

    const u8 *from = a - 32;
    size_t rest = n - (size_t)(from - s);
    return str_table.chr[size_class(rest)](from, (u8)c, rest);
}

int strcmp_evex(const char *left, const char *right) {
    const u8 *a = (const u8 *)left, *b = (const u8 *)right;

    for (;;) {
        if (__builtin_expect(both_in_page(a, b, 32), 1)) {
            __m256i x = load256(a);
            unsigned k = _mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, load256(b)) + 1;

            if (__builtin_expect(k != 0, 1)) {
                return byte_diff(a, b, ctz(k));
            }

            if (both_in_page(a, b, 128)) {
                x = load256(a + 32);
                k = _mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, load256(b + 32)) + 1;

                if (k != 0) {
                    return byte_diff(a, b, 32 + ctz(k));
                }

                x = load256(a + 64);
                k = _mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, load256(b + 64)) + 1;

                if (k != 0) {
                    return byte_diff(a, b, 64 + ctz(k));
                }

                x = load256(a + 96);
                k = _mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, load256(b + 96)) + 1;

                if (k != 0) {
                    return byte_diff(a, b, 96 + ctz(k));
                }

                const u8 *next = align_down(a + 128, 32);
                b += next - a;
                a = next;
            } else {
                a += 32;
                b += 32;
            }

            return str_table.strcmp_tail(a, b);
        }

        size_t n = page_left(a) < page_left(b) ? page_left(a) : page_left(b);

        if (n > 32) {
            n = 32;
        }

        __mmask32 k = low_mask32(n);
        __m256i x = _mm256_maskz_loadu_epi8(k, a);
        unsigned m = _mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, _mm256_maskz_loadu_epi8(k, b)) + 1;

        if (m && ctz(m) < n) {
            return byte_diff(a, b, ctz(m));
        }

        a += n;
        b += n;
    }
}

static inline unsigned stop_mask32(__m256i x, __m256i y) {
    return ~_mm256_mask_cmpeq_epi8_mask(_mm256_test_epi8_mask(x, x), x, y);
}

int strcmp_tail_evex(const u8 *a, const u8 *b) {
    for (;;) {
        if (((uintptr_t)a & 31) == 0) {
            size_t left = page_left(a) < page_left(b) ? page_left(a) : page_left(b);

            if (left >= 128) {
                size_t groups = left / 128;

                do {
                    __m256i x0 = load256a(a), x1 = load256a(a + 32), x2 = load256a(a + 64), x3 = load256a(a + 96);
                    __m256i d0 = _mm256_xor_si256(x0, load256(b)), d1 = _mm256_xor_si256(x1, load256(b + 32));
                    __m256i d2 = _mm256_xor_si256(x2, load256(b + 64)), d3 = _mm256_xor_si256(x3, load256(b + 96));
                    __m256i lo = _mm256_min_epu8(_mm256_min_epu8(x0, x1), _mm256_min_epu8(x2, x3));
                    __m256i d = _mm256_ternarylogic_epi32(d0, d1, _mm256_ternarylogic_epi32(d2, d3, d0, 0xfe), 0xfe);
                    unsigned k = _mm256_mask_testn_epi8_mask(_mm256_test_epi8_mask(lo, lo), d, d) + 1;

                    if (k) {
                        unsigned m = _mm256_mask_testn_epi8_mask(_mm256_test_epi8_mask(x0, x0), d0, d0) + 1;

                        if (m) {
                            return byte_diff(a, b, ctz(m));
                        }

                        m = _mm256_mask_testn_epi8_mask(_mm256_test_epi8_mask(x1, x1), d1, d1) + 1;

                        if (m) {
                            return byte_diff(a, b, 32 + ctz(m));
                        }

                        m = _mm256_mask_testn_epi8_mask(_mm256_test_epi8_mask(x2, x2), d2, d2) + 1;

                        if (m) {
                            return byte_diff(a, b, 64 + ctz(m));
                        }

                        return byte_diff(a, b, 96 + ctz(_mm256_mask_testn_epi8_mask(_mm256_test_epi8_mask(x3, x3), d3, d3) + 1));
                    }

                    a += 128;
                    b += 128;
                    __asm__("" : "+r"(a), "+r"(b));
                } while (--groups);

                continue;
            }
        }

        size_t n = 32 - ((uintptr_t)a & 31);

        if (page_left(b) < n) {
            n = page_left(b);
        }

        __mmask32 km = low_mask32(n);
        unsigned m = stop_mask32(_mm256_maskz_loadu_epi8(km, a), _mm256_maskz_loadu_epi8(km, b));

        if (m) {
            size_t i = ctz(m);

            if (i < n) {
                return byte_diff(a, b, i);
            }
        }

        a += n;
        b += n;
    }
}

static NOINLINE void *strcpy_long(u8 *d, const u8 *s) {
    const u8 *a = align_down(s, 16);
    unsigned m = zero_mask16(load16a(a)) >> ((uintptr_t)s & 15);

    if (m) {
        copy_small(d, s, ctz(m) + 1);
        RETURN_OPAQUE(d);
    }

    return str_table.strcpy_long(d, s, a + 16);
}

char *strcpy_evex(char *dst, const char *src) {
    const u8 *s = (const u8 *)src;
    u8 *d = (u8 *)dst;
    size_t left = page_left(s);

    if (left >= 32) {
        __m256i v = load256(s);
        unsigned m = _mm256_cmpeq_epi8_mask(v, _mm256_setzero_si256());

        if (m) {
            unsigned k = through_first(m);

            if (__builtin_expect(!window_out(d, 32), 1)) {
                _mm256_mask_storeu_epi8(d, k, v);
            } else {
                unsigned n = ctz(m) + 1;
                k <<= 32 - n;
                _mm256_mask_storeu_epi8(d + n - 32, k, _mm256_maskz_loadu_epi8(k, s + n - 32));
            }

            return dst;
        }

        const u8 *a = align_down(s, 32) + 32;

        for (int k = 0; k < 3; k++, a += 32) {
            m = _mm256_cmpeq_epi8_mask(load256a(a), _mm256_setzero_si256());

            if (m) {
                size_t n = (size_t)(a - s) + ctz(m) + 1;
                size_t off = 0;

                for (; off + 32 < n; off += 32) {
                    store256(d + off, load256(s + off));
                }

                store256(d + n - 32, load256(s + n - 32));
                return dst;
            }
        }

        return str_table.strcpy_long(d, s, a);
    } else if (left >= 16) {
        __m128i v = load16(s);
        unsigned m = _mm_cmpeq_epi8_mask(v, _mm_setzero_si128());

        if (m) {
            unsigned k = through_first(m);

            if (__builtin_expect(!window_out(d, 16), 1)) {
                mstore16(d, (__mmask16)k, v);
            } else {
                unsigned n = ctz(m) + 1;
                k <<= 16 - n;
                mstore16(d + n - 16, (__mmask16)k, _mm_maskz_loadu_epi8((__mmask16)k, s + n - 16));
            }

            return dst;
        }
    }

    return strcpy_long(d, s);
}

static NOINLINE char *strcat_long(char *dst, const char *src) {
    str_strcpy(dst + str_strlen(dst), src);
    RETURN_OPAQUE(dst);
}

char *strcat_evex(char *dst, const char *src) {
    const u8 *d = (const u8 *)dst, *s = (const u8 *)src;

    if (both_in_page(d, s, 32)) {
        unsigned md = _mm256_cmpeq_epi8_mask(load256(d), _mm256_setzero_si256());

        if (md) {
            __m256i v = load256(s);
            unsigned ms = _mm256_cmpeq_epi8_mask(v, _mm256_setzero_si256());

            if (ms) {
                u8 *e = (u8 *)dst + ctz(md);
                unsigned k = through_first(ms);

                if (__builtin_expect(!window_out(e, 32), 1)) {
                    _mm256_mask_storeu_epi8(e, k, v);
                } else {
                    unsigned n = ctz(ms) + 1;
                    k <<= 32 - n;
                    _mm256_mask_storeu_epi8(e + n - 32, k, _mm256_maskz_loadu_epi8(k, s + n - 32));
                }

                return dst;
            }
        }
    }

    return strcat_long(dst, src);
}
