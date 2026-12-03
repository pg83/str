#include "common.h"

static inline __mmask64 low_mask64(size_t n) {
    return (__mmask64)_bzhi_u64(~0ull, (unsigned)n);
}

static inline __m512i load512(const void *p) {
    return _mm512_loadu_si512(p);
}

static inline __m512i load512a(const void *p) {
    return _mm512_load_si512(p);
}

static inline void store512(void *p, __m512i v) {
    _mm512_storeu_si512(p, v);
}

static inline void store512a(void *p, __m512i v) {
    _mm512_store_si512(p, v);
}

static inline __m512i mload64(const void *p, __mmask64 k) {
    return _mm512_maskz_loadu_epi8(k, p);
}

static inline void mstore64(void *p, __mmask64 k, __m512i v) {
    _mm512_mask_storeu_epi8(p, k, v);
}

static inline int window_out(const void *p) {
    return ((uintptr_t)p & 4095) > 4096 - 64;
}

static inline void copy_le64(u8 *d, const u8 *s, size_t n) {
    if (__builtin_expect(!window_out(d), 1)) {
        __mmask64 k = low_mask64(n);
        mstore64(d, k, mload64(s, k));
    } else {
        __mmask64 k = ~low_mask64(64 - n);
        mstore64(d + n - 64, k, mload64(s + n - 64, k));
    }
}

static inline unsigned long long zero_mask64(__m512i v) {
    return _mm512_testn_epi8_mask(v, v);
}

static inline unsigned ctz64(unsigned long long m) {
    return (unsigned)__builtin_ctzll(m);
}

static inline unsigned long long nonzero_mask64(__m512i v) {
    return _mm512_test_epi8_mask(v, v);
}

static inline void *found_before(const u8 *r, const u8 *end) {
    return r < end ? (void *)r : 0;
}

void *chr_loop_evex512(const u8 *s, u8 c, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    __m512i v = _mm512_set1_epi8((char)c);
    const u8 *end = s + n, *from = align_down(s + 32, 16), *a = align_down(from, 64);
    unsigned long long m = _mm512_cmpeq_epi8_mask(load512a(a), v) >> (from - a) << (from - a);

    if (m) {
        return found_before(a + ctz64(m), end);
    }

    for (a += 64; ((uintptr_t)a & 255) && a < end; a += 64) {
        m = _mm512_cmpeq_epi8_mask(load512a(a), v);

        if (m) {
            return found_before(a + ctz64(m), end);
        }
    }

    for (; a < end; a += 256) {
        __m512i x0 = _mm512_xor_si512(load512a(a), v), x1 = _mm512_xor_si512(load512a(a + 64), v);
        __m512i x2 = _mm512_xor_si512(load512a(a + 128), v), x3 = _mm512_xor_si512(load512a(a + 192), v);

        if (zero_mask64(_mm512_min_epu8(_mm512_min_epu8(x0, x1), _mm512_min_epu8(x2, x3)))) {
            m = zero_mask64(x0);

            if (m) {
                return found_before(a + ctz64(m), end);
            }

            m = zero_mask64(x1);

            if (m) {
                return found_before(a + 64 + ctz64(m), end);
            }

            m = zero_mask64(x2);

            if (m) {
                return found_before(a + 128 + ctz64(m), end);
            }

            return found_before(a + 192 + ctz64(zero_mask64(x3)), end);
        }
    }

    return 0;
}

size_t strlen_tail_evex512(const u8 *a, const u8 *s) {
    const u8 *start = align_down(a, 64);
    unsigned long long first = zero_mask64(load512a(start)) >> (a - start);

    if (first) {
        return (size_t)(a - s) + ctz64(first);
    }

    a = start + 64;

    while ((uintptr_t)a & 255) {
        unsigned long long m = zero_mask64(load512a(a));

        if (m) {
            return (size_t)(a - s) + ctz64(m);
        }

        a += 64;
    }

    for (;;) {
        __m512i x0 = load512a(a), x1 = load512a(a + 64), x2 = load512a(a + 128), x3 = load512a(a + 192);
        __m512i m = _mm512_min_epu8(_mm512_min_epu8(x0, x1), _mm512_min_epu8(x2, x3));

        if (_mm512_testn_epi8_mask(m, m)) {
            unsigned long long k = zero_mask64(x0);

            if (k) {
                return (size_t)(a - s) + ctz64(k);
            }

            k = zero_mask64(x1);

            if (k) {
                return (size_t)(a - s) + 64 + ctz64(k);
            }

            k = zero_mask64(x2);

            if (k) {
                return (size_t)(a - s) + 128 + ctz64(k);
            }

            return (size_t)(a - s) + 192 + ctz64(zero_mask64(x3));
        }

        a += 256;
    }
}

size_t strlen_evex512(const char *str) {
    const u8 *s = (const u8 *)str;
    unsigned long long m;

    if (page_left(s) >= 64) {
        m = zero_mask64(load512(s));
    } else {
        m = zero_mask64(load512a(align_down(s, 64))) >> ((uintptr_t)s & 63);
    }

    if (m) {
        return ctz64(m);
    }

    return str_table.strlen_tail(align_down(s, 64) + 64, s);
}

void *memchr_evex512(const void *p, int c, size_t n) {
    const u8 *s = (const u8 *)p;
    __m512i v = _mm512_set1_epi8((char)c);
    unsigned long long m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);
    const u8 *a = align_down(s, 64) + 64;

    if (left >= 64) {
        m = _mm512_cmpeq_epi8_mask(load512(s), v);

        size_t i = _tzcnt_u64(m);

        if (n <= 64) {
            return i < n ? (void *)(s + i) : 0;
        }

        if (i < 64) {
            return (void *)(s + i);
        }
    } else {
        m = _mm512_cmpeq_epi8_mask(load512a(align_down(s, 64)), v) >> ((uintptr_t)s & 63);

        if (m) {
            size_t i = ctz64(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left) {
            return 0;
        }

        m = _mm512_cmpeq_epi8_mask(load512a(s + left), v);

        if (m) {
            size_t i = left + ctz64(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left + 64) {
            return 0;
        }

        a = s + left + 64;
    }

    for (int k = 0; k < 2; k++, a += 64) {
        m = _mm512_cmpeq_epi8_mask(load512a(a), v);

        if (m) {
            size_t i = (size_t)(a - s) + ctz64(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if ((size_t)(a - s) + 64 >= n) {
            return 0;
        }
    }

    const u8 *from = a - 32;
    size_t rest = n - (size_t)(from - s);
    return str_table.chr[size_class(rest)](from, (u8)c, rest);
}

size_t strnlen_evex512(const char *str, size_t n) {
    const u8 *s = (const u8 *)str;
    unsigned long long m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);
    const u8 *a = align_down(s, 64) + 64;

    if (left >= 64) {
        m = zero_mask64(load512(s));

        size_t i = _tzcnt_u64(m);

        if (n <= 64) {
            return i < n ? i : n;
        }

        if (i < 64) {
            return i;
        }
    } else {
        m = zero_mask64(load512a(align_down(s, 64))) >> ((uintptr_t)s & 63);

        if (m) {
            size_t i = ctz64(m);
            return i < n ? i : n;
        }

        if (n <= left) {
            return n;
        }

        m = zero_mask64(load512a(s + left));

        if (m) {
            size_t i = left + ctz64(m);
            return i < n ? i : n;
        }

        if (n <= left + 64) {
            return n;
        }

        a = s + left + 64;
    }

    for (int k = 0; k < 2; k++, a += 64) {
        m = zero_mask64(load512a(a));

        if (m) {
            size_t i = (size_t)(a - s) + ctz64(m);
            return i < n ? i : n;
        }

        if ((size_t)(a - s) + 64 >= n) {
            return n;
        }
    }

    const u8 *from = a - 32;
    return str_table.strnlen_large(s, from, n);
}

static inline void *copy_128(u8 *d, const u8 *s, size_t n) {
    __m512i x = load512(s), y = load512(s + n - 64);
    store512(d, x);
    store512(d + n - 64, y);
    return d;
}

static inline void *copy_256(u8 *d, const u8 *s, size_t n) {
    __m512i x0 = load512(s), x1 = load512(s + 64), y0 = load512(s + n - 128), y1 = load512(s + n - 64);
    store512(d, x0);
    store512(d + 64, x1);
    store512(d + n - 128, y0);
    store512(d + n - 64, y1);
    return d;
}

static inline void *copy_512(u8 *d, const u8 *s, size_t n) {
    __m512i x0 = load512(s), x1 = load512(s + 64), x2 = load512(s + 128), x3 = load512(s + 192);
    __m512i y0 = load512(s + n - 256), y1 = load512(s + n - 192), y2 = load512(s + n - 128), y3 = load512(s + n - 64);
    store512(d, x0);
    store512(d + 64, x1);
    store512(d + 128, x2);
    store512(d + 192, x3);
    store512(d + n - 256, y0);
    store512(d + n - 192, y1);
    store512(d + n - 128, y2);
    store512(d + n - 64, y3);
    return d;
}

void *copy_no_128_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_128(d, s, n));
}

void *copy_of_128_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_128(d, s, n));
}

void *copy_ob_128_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_128(d, s, n));
}

void *copy_no_256_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_256(d, s, n));
}

void *copy_of_256_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_256(d, s, n));
}

void *copy_ob_256_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_256(d, s, n));
}

void *copy_no_512_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_512(d, s, n));
}

void *copy_of_512_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_512(d, s, n));
}

void *copy_ob_512_evex512(u8 *d, const u8 *s, size_t n) {
    RETURN_OPAQUE(copy_512(d, s, n));
}

void *memcpy_evex512(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 64) {
        copy_le64(d, s, n);
        return d;
    }

    if (n <= 128) {
        return copy_128(d, s, n);
    }

    if (n <= 256) {
        return copy_256(d, s, n);
    }

    return str_table.copy_no[size_class(n)](d, s, n);
}

void *memmove_evex512(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 64) {
        copy_le64(d, s, n);
        return d;
    }

    if (n <= 128) {
        return copy_128(d, s, n);
    }

    if (n <= 256) {
        return copy_256(d, s, n);
    }

    if (overlap_back(d, s, n)) {
        return str_table.copy_ob[size_class(n)](d, s, n);
    }

    if (overlap_forth(d, s, n)) {
        return str_table.copy_of[size_class(n)](d, s, n);
    }

    return str_table.memcpy(dst, src, n);
}

static inline void copy_forward_loop(u8 *d, const u8 *s, size_t n) {
    size_t skew = 64 - ((uintptr_t)d & 63);
    u8 *dp = d + skew;
    const u8 *sp = s + skew;
    size_t left = n - skew;
    __m512i t0 = load512(s + n - 256), t1 = load512(s + n - 192), t2 = load512(s + n - 128), t3 = load512(s + n - 64);
    __m512i x0 = load512(sp), x1 = load512(sp + 64), x2 = load512(sp + 128), x3 = load512(sp + 192);

    for (;;) {
        if (left < 512) {
            break;
        }

        __m512i y0 = load512(sp + 256), y1 = load512(sp + 320), y2 = load512(sp + 384), y3 = load512(sp + 448);
        store512a(dp, x0);
        store512a(dp + 64, x1);
        store512a(dp + 128, x2);
        store512a(dp + 192, x3);
        dp += 256;
        sp += 256;
        left -= 256;

        if (left < 512) {
            x0 = y0;
            x1 = y1;
            x2 = y2;
            x3 = y3;
            break;
        }

        x0 = load512(sp + 256);
        x1 = load512(sp + 320);
        x2 = load512(sp + 384);
        x3 = load512(sp + 448);
        store512a(dp, y0);
        store512a(dp + 64, y1);
        store512a(dp + 128, y2);
        store512a(dp + 192, y3);
        dp += 256;
        sp += 256;
        left -= 256;
    }

    store512a(dp, x0);
    store512a(dp + 64, x1);
    store512a(dp + 128, x2);
    store512a(dp + 192, x3);
    store512(d + n - 64, t3);
    store512(d + n - 128, t2);
    store512(d + n - 192, t1);
    store512(d + n - 256, t0);
}

static NOINLINE void *copy_forward(u8 *d, const u8 *s, size_t n) {
    __m512i head = load512(s);
    copy_forward_loop(d, s, n);
    store512(d, head);
    RETURN_OPAQUE(d);
}

static NOINLINE void *copy_backward(u8 *d, const u8 *s, size_t n) {
    __m512i h0 = load512(s), h1 = load512(s + 64), h2 = load512(s + 128), h3 = load512(s + 192), tail = load512(s + n - 64);
    size_t off = n - ((uintptr_t)(d + n) & 63);
    __m512i x0 = load512(s + off - 256), x1 = load512(s + off - 192), x2 = load512(s + off - 128), x3 = load512(s + off - 64);

    while (off > 512) {
        __m512i y0 = load512(s + off - 512), y1 = load512(s + off - 448), y2 = load512(s + off - 384), y3 = load512(s + off - 320);
        store512a(d + off - 64, x3);
        store512a(d + off - 128, x2);
        store512a(d + off - 192, x1);
        store512a(d + off - 256, x0);
        off -= 256;
        x0 = y0;
        x1 = y1;
        x2 = y2;
        x3 = y3;
    }

    store512a(d + off - 64, x3);
    store512a(d + off - 128, x2);
    store512a(d + off - 192, x1);
    store512a(d + off - 256, x0);
    store512(d + n - 64, tail);
    store512(d + 192, h3);
    store512(d + 128, h2);
    store512(d + 64, h1);
    store512(d, h0);
    RETURN_OPAQUE(d);
}

void *copy_no_loop_evex512(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_of_loop_evex512(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_ob_loop_evex512(u8 *d, const u8 *s, size_t n) {
    return copy_backward(d, s, n);
}

static inline void *fill_loop(u8 *d, int c, size_t n) {
    __m512i v = _mm512_set1_epi8((char)c);
    store512(d, v);
    store512(d + 64, v);
    store512(d + 128, v);
    store512(d + 192, v);
    u8 *end = d + n - 256;
    u8 *dp = (u8 *)align_down(d + 256, 64);

    NO_UNROLL
    while (dp < end) {
        store512a(dp, v);
        store512a(dp + 64, v);
        store512a(dp + 128, v);
        store512a(dp + 192, v);
        dp += 256;
    }

    store512(end, v);
    store512(end + 64, v);
    store512(end + 128, v);
    store512(end + 192, v);
    RETURN_OPAQUE(d);
}

void *fill_256_evex512(u8 *d, int c, size_t n) {
    __m512i v = _mm512_set1_epi8((char)c);
    store512(d, v);
    store512(d + 64, v);
    store512(d + n - 128, v);
    store512(d + n - 64, v);
    RETURN_OPAQUE(d);
}

void *fill_loop_evex512(u8 *d, int c, size_t n) {
    return fill_loop(d, c, n);
}

void *memset_evex512(void *dst, int c, size_t n) {
    u8 *d = (u8 *)dst;
    __m512i v = _mm512_set1_epi8((char)c);

    if (n <= 64) {
        if (__builtin_expect(!window_out(d), 1)) {
            mstore64(d, low_mask64(n), v);
        } else {
            mstore64(d + n - 64, ~low_mask64(64 - n), v);
        }

        return dst;
    }

    if (n <= 128) {
        store512(d, v);
        store512(d + n - 64, v);
        return dst;
    }

    if (n <= 256) {
        store512(d, v);
        store512(d + 64, v);
        store512(d + n - 128, v);
        store512(d + n - 64, v);
        return dst;
    }

    return str_table.fill[size_class(n)](d, c, n);
}

static inline int diff4(const u8 *a, const u8 *b, size_t i, __m512i x0, __m512i x1, __m512i x2, __m512i x3) {
    unsigned long long m = nonzero_mask64(x0);

    if (m) {
        return byte_diff(a, b, i + ctz64(m));
    }

    m = nonzero_mask64(x1);

    if (m) {
        return byte_diff(a, b, i + 64 + ctz64(m));
    }

    m = nonzero_mask64(x2);

    if (m) {
        return byte_diff(a, b, i + 128 + ctz64(m));
    }

    return byte_diff(a, b, i + 192 + ctz64(nonzero_mask64(x3)));
}

int cmp_loop_evex512(const u8 *a, const u8 *b, size_t n) {
    unsigned long long m;

    if (n <= 256) {
        m = _mm512_cmpneq_epu8_mask(load512(a + 64), load512(b + 64));

        if (m) {
            return byte_diff(a, b, 64 + ctz64(m));
        }

        m = _mm512_cmpneq_epu8_mask(load512(a + n - 128), load512(b + n - 128));

        if (m) {
            return byte_diff(a, b, n - 128 + ctz64(m));
        }

        m = _mm512_cmpneq_epu8_mask(load512(a + n - 64), load512(b + n - 64));
        return m ? byte_diff(a, b, n - 64 + ctz64(m)) : 0;
    }

    __m512i x0, x1, x2, x3;

    for (size_t i = 64 - ((uintptr_t)a & 63); i + 256 < n; i += 256) {
        x0 = _mm512_xor_si512(load512a(a + i), load512(b + i));
        x1 = _mm512_xor_si512(load512a(a + i + 64), load512(b + i + 64));
        x2 = _mm512_xor_si512(load512a(a + i + 128), load512(b + i + 128));
        x3 = _mm512_xor_si512(load512a(a + i + 192), load512(b + i + 192));

        if (nonzero_mask64(_mm512_or_si512(_mm512_ternarylogic_epi32(x0, x1, x2, 0xfe), x3))) {
            return diff4(a, b, i, x0, x1, x2, x3);
        }
    }

    size_t i = n - 256;
    x0 = _mm512_xor_si512(load512(a + i), load512(b + i));
    x1 = _mm512_xor_si512(load512(a + i + 64), load512(b + i + 64));
    x2 = _mm512_xor_si512(load512(a + i + 128), load512(b + i + 128));
    x3 = _mm512_xor_si512(load512(a + i + 192), load512(b + i + 192));
    return nonzero_mask64(_mm512_or_si512(_mm512_ternarylogic_epi32(x0, x1, x2, 0xfe), x3)) ? diff4(a, b, i, x0, x1, x2, x3) : 0;
}

int memcmp_evex512(const void *pa, const void *pb, size_t n) {
    const u8 *a = (const u8 *)pa, *b = (const u8 *)pb;
    unsigned long long m;

    if (n <= 64) {
        if (n == 0) {
            return 0;
        }

        __mmask64 k = low_mask64(n);
        return memcmp_answer(a, b, _mm512_mask_cmpneq_epu8_mask(k, mload64(a, k), mload64(b, k)), n);
    }

    m = _mm512_cmpneq_epu8_mask(load512(a), load512(b));

    if (n <= 128) {
        return memcmp_answer2(a, b, m, _mm512_cmpneq_epu8_mask(load512(a + n - 64), load512(b + n - 64)), n);
    }

    if (m) {
        return byte_diff(a, b, ctz64(m));
    }

    return str_table.cmp[size_class(n)](a, b, n);
}

static inline unsigned long long stop_mask64(__m512i x, __m512i y) {
    return ~_mm512_mask_cmpeq_epi8_mask(_mm512_test_epi8_mask(x, x), x, y);
}

int strcmp_tail_evex512(const u8 *a, const u8 *b) {
    if (page_left(a) >= 128 && page_left(b) >= 128) {
        unsigned long long m = stop_mask64(load512(a), load512(b));

        if (m) {
            return byte_diff(a, b, ctz64(m));
        }

        m = stop_mask64(load512(a + 64), load512(b + 64));

        if (m) {
            return byte_diff(a, b, 64 + ctz64(m));
        }

        size_t step = (size_t)(align_down(a, 64) + 128 - a);
        a += step;
        b += step;
    }

    for (;;) {
        if (((uintptr_t)a & 63) == 0) {
            size_t left = page_left(a) < page_left(b) ? page_left(a) : page_left(b);

            if (left >= 256) {
                size_t groups = left / 256;

                do {
                    __m512i x0 = load512a(a), x1 = load512a(a + 64), x2 = load512a(a + 128), x3 = load512a(a + 192);
                    __m512i d0 = _mm512_xor_si512(x0, load512(b)), d1 = _mm512_xor_si512(x1, load512(b + 64));
                    __m512i d2 = _mm512_xor_si512(x2, load512(b + 128)), d3 = _mm512_xor_si512(x3, load512(b + 192));
                    __m512i lo = _mm512_min_epu8(_mm512_min_epu8(x0, x1), _mm512_min_epu8(x2, x3));
                    __m512i d = _mm512_ternarylogic_epi32(d0, d1, _mm512_ternarylogic_epi32(d2, d3, d0, 0xfe), 0xfe);
                    unsigned long long k = _mm512_mask_testn_epi8_mask(_mm512_test_epi8_mask(lo, lo), d, d) + 1;

                    if (k) {
                        unsigned long long m = _mm512_mask_testn_epi8_mask(_mm512_test_epi8_mask(x0, x0), d0, d0) + 1;

                        if (m) {
                            return byte_diff(a, b, ctz64(m));
                        }

                        m = _mm512_mask_testn_epi8_mask(_mm512_test_epi8_mask(x1, x1), d1, d1) + 1;

                        if (m) {
                            return byte_diff(a, b, 64 + ctz64(m));
                        }

                        m = _mm512_mask_testn_epi8_mask(_mm512_test_epi8_mask(x2, x2), d2, d2) + 1;

                        if (m) {
                            return byte_diff(a, b, 128 + ctz64(m));
                        }

                        return byte_diff(a, b, 192 + ctz64(_mm512_mask_testn_epi8_mask(_mm512_test_epi8_mask(x3, x3), d3, d3) + 1));
                    }

                    a += 256;
                    b += 256;
                    __asm__("" : "+r"(a), "+r"(b));
                } while (--groups);

                continue;
            }
        }

        size_t n = 64 - ((uintptr_t)a & 63);

        if (page_left(b) < n) {
            n = page_left(b);
        }

        __mmask64 km = low_mask64(n);
        unsigned long long m = stop_mask64(mload64(a, km), mload64(b, km));

        if (m) {
            size_t i = ctz64(m);

            if (i < n) {
                return byte_diff(a, b, i);
            }
        }

        a += n;
        b += n;
    }
}

static inline void copy_le128(u8 *d, const u8 *s, size_t n) {
    if (n <= 64) {
        copy_le64(d, s, n);
    } else {
        __m512i x = load512(s), y = load512(s + n - 64);
        store512(d, x);
        store512(d + n - 64, y);
    }
}

void *strcpy_long_evex512(u8 *d, const u8 *s, const u8 *known) {
    const u8 *a = align_down(known, 64);
    __m512i x = load512a(a);
    unsigned long long m = zero_mask64(x) >> (known - a);

    if (m) {
        size_t n = (size_t)(known - s) + ctz64(m) + 1;

        if (n <= 128) {
            copy_le128(d, s, n);
        } else {
            store512(d, load512(s));
            store512(d + 64, load512(s + 64));
            store512(d + n - 64, load512(s + n - 64));
        }

        RETURN_OPAQUE(d);
    }

    if (a < s) {
        a += 64;
        x = load512a(a);
        m = zero_mask64(x);

        if (m) {
            copy_le128(d, s, (size_t)(a - s) + ctz64(m) + 1);
            RETURN_OPAQUE(d);
        }

        store512(d, load512(s));
    } else {
        for (size_t off = 0; off < (size_t)(a - s); off += 64) {
            store512(d + off, load512(s + off));
        }
    }

    store512(d + (a - s), x);
    a += 64;

    while ((uintptr_t)a & 255) {
        x = load512a(a);
        m = zero_mask64(x);

        if (m) {
            goto last;
        }

        store512(d + (a - s), x);
        a += 64;
    }

    for (;;) {
        __m512i x0 = load512a(a), x1 = load512a(a + 64), x2 = load512a(a + 128), x3 = load512a(a + 192);
        __m512i lo = _mm512_min_epu8(_mm512_min_epu8(x0, x1), _mm512_min_epu8(x2, x3));

        if (_mm512_testn_epi8_mask(lo, lo)) {
            u8 *o = d + (a - s);

            if ((m = zero_mask64(x0))) {
                goto last;
            }

            store512(o, x0);
            a += 64;

            if ((m = zero_mask64(x1))) {
                goto last;
            }

            store512(o + 64, x1);
            a += 64;

            if ((m = zero_mask64(x2))) {
                goto last;
            }

            store512(o + 128, x2);
            a += 64;
            m = zero_mask64(x3);
            goto last;
        }

        u8 *o = d + (a - s);
        store512(o, x0);
        store512(o + 64, x1);
        store512(o + 128, x2);
        store512(o + 192, x3);
        a += 256;
    }

last:;
    const u8 *nul = a + ctz64(m);
    store512(d + (nul - s) - 63, load512(nul - 63));
    RETURN_OPAQUE(d);
}
