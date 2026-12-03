#include "common.h"

static inline uint64_t zero_mask64x4(const u8 *a) {
    return zero_mask16(load16a(a)) | (uint64_t)zero_mask16(load16a(a + 16)) << 16 | (uint64_t)zero_mask16(load16a(a + 32)) << 32 |
           (uint64_t)zero_mask16(load16a(a + 48)) << 48;
}

static inline int has_zero64x4(const u8 *a) {
    __m128i lo = _mm_min_epu8(load16a(a), load16a(a + 16)), hi = _mm_min_epu8(load16a(a + 32), load16a(a + 48));
    return zero_mask16(_mm_min_epu8(lo, hi)) != 0;
}

size_t strlen_tail_sse2(const u8 *a, const u8 *s) {
    for (int k = 0; k < 4; k++, a += 16) {
        unsigned m = zero_mask16(load16a(a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    a = align_down(a, 64);

    while (!has_zero64x4(a)) {
        a += 64;
    }

    return (size_t)(a - s) + (size_t)__builtin_ctzll(zero_mask64x4(a));
}

size_t strlen_sse2(const char *str) {
    const u8 *s = (const u8 *)str, *next = 0;
    size_t n = strlen_prefix64(s, &next);
    return n != SIZE_MAX ? n : str_table.strlen_tail(next, s);
}

size_t strcspn_1_sse2(const u8 *from, const u8 *s, u8 c) {
    __m128i needle = splat16(c);
    const u8 *a = align_down(from, 16);
    __m128i v = load16a(a);
    unsigned m = (eq_mask16(v, needle) | zero_mask16(v)) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 16;
        v = load16a(a);
        m = eq_mask16(v, needle) | zero_mask16(v);

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strcspn_2_sse2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    __m128i n0 = splat16(c0), n1 = splat16(c1);
    const u8 *a = align_down(from, 16);
    __m128i v = load16a(a);
    unsigned m = (eq_mask16(v, n0) | eq_mask16(v, n1) | zero_mask16(v)) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 16;
        v = load16a(a);
        m = eq_mask16(v, n0) | eq_mask16(v, n1) | zero_mask16(v);

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strspn_1_sse2(const u8 *from, const u8 *s, u8 c) {
    __m128i needle = splat16(c);
    const u8 *a = align_down(from, 16);
    __m128i v = load16a(a);
    unsigned m = (eq_mask16(v, needle) ^ 0xffffu) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 16;
        v = load16a(a);
        m = eq_mask16(v, needle) ^ 0xffffu;

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strspn_2_sse2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    __m128i n0 = splat16(c0), n1 = splat16(c1);
    const u8 *a = align_down(from, 16);
    __m128i v = load16a(a);
    unsigned m = ((eq_mask16(v, n0) | eq_mask16(v, n1)) ^ 0xffffu) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 16;
        v = load16a(a);
        m = (eq_mask16(v, n0) | eq_mask16(v, n1)) ^ 0xffffu;

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

static void *copy_forward(u8 *d, const u8 *s, size_t n) {
    __m128i head = load16(s), tail = load16(s + n - 16);
    size_t skew = 16 - ((uintptr_t)d & 15);
    u8 *dp = d + skew;
    const u8 *sp = s + skew;
    size_t left = n - skew;

    while (left >= 64) {
        __m128i x0 = load16(sp), x1 = load16(sp + 16), x2 = load16(sp + 32), x3 = load16(sp + 48);
        store16a(dp, x0);
        store16a(dp + 16, x1);
        store16a(dp + 32, x2);
        store16a(dp + 48, x3);
        dp += 64;
        sp += 64;
        left -= 64;
    }

    while (left >= 16) {
        store16a(dp, load16(sp));
        dp += 16;
        sp += 16;
        left -= 16;
    }

    store16(d + n - 16, tail);
    store16(d, head);
    RETURN_OPAQUE(d);
}

static void *copy_backward(u8 *d, const u8 *s, size_t n) {
    __m128i head = load16(s), tail = load16(s + n - 16);
    size_t off = n - ((uintptr_t)(d + n) & 15);

    while (off >= 64) {
        off -= 64;
        __m128i x0 = load16(s + off), x1 = load16(s + off + 16), x2 = load16(s + off + 32), x3 = load16(s + off + 48);
        store16a(d + off, x0);
        store16a(d + off + 16, x1);
        store16a(d + off + 32, x2);
        store16a(d + off + 48, x3);
    }

    while (off >= 16) {
        off -= 16;
        store16a(d + off, load16(s + off));
    }

    store16(d, head);
    store16(d + n - 16, tail);
    RETURN_OPAQUE(d);
}

static inline void copy_128(u8 *d, const u8 *s, size_t n) {
    __m128i x0 = load16(s), x1 = load16(s + 16), x2 = load16(s + 32), x3 = load16(s + 48);
    __m128i y0 = load16(s + n - 64), y1 = load16(s + n - 48), y2 = load16(s + n - 32), y3 = load16(s + n - 16);
    store16(d, x0);
    store16(d + 16, x1);
    store16(d + 32, x2);
    store16(d + 48, x3);
    store16(d + n - 64, y0);
    store16(d + n - 48, y1);
    store16(d + n - 32, y2);
    store16(d + n - 16, y3);
}

void *copy_no_128_sse2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_of_128_sse2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_ob_128_sse2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_no_loop_sse2(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_of_loop_sse2(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_ob_loop_sse2(u8 *d, const u8 *s, size_t n) {
    return copy_backward(d, s, n);
}

void *copy_no_rep(u8 *d, const u8 *s, size_t n) {
    rep_movsb(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_of_rep(u8 *d, const u8 *s, size_t n) {
    rep_movsb(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_no_nt_sse2(u8 *d, const u8 *s, size_t n) {
    __m128i h0 = load16(s), h1 = load16(s + 16), h2 = load16(s + 32), h3 = load16(s + 48);
    __m128i t0 = load16(s + n - 64), t1 = load16(s + n - 48), t2 = load16(s + n - 32), t3 = load16(s + n - 16);
    size_t skew = 64 - ((uintptr_t)d & 63);
    u8 *dp = d + skew, *end = d + n - 64;
    const u8 *sp = s + skew;

    NO_UNROLL
    while (dp < end) {
        __m128i x0 = load16(sp), x1 = load16(sp + 16), x2 = load16(sp + 32), x3 = load16(sp + 48);
        _mm_stream_si128((__m128i *)dp, x0);
        _mm_stream_si128((__m128i *)(dp + 16), x1);
        _mm_stream_si128((__m128i *)(dp + 32), x2);
        _mm_stream_si128((__m128i *)(dp + 48), x3);
        dp += 64;
        sp += 64;
    }

    __asm__ volatile("sfence" : : : "memory");
    store16(end, t0);
    store16(end + 16, t1);
    store16(end + 32, t2);
    store16(end + 48, t3);
    store16(d, h0);
    store16(d + 16, h1);
    store16(d + 32, h2);
    store16(d + 48, h3);
    RETURN_OPAQUE(d);
}

void *memcpy_sse2(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 32) {
        copy_small(d, s, n);
    } else if (n <= 64) {
        copy_33_64(d, s, n);
    } else {
        return str_table.copy_no[size_class(n)](d, s, n);
    }

    return dst;
}

void *memmove_sse2(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 32) {
        copy_small(d, s, n);
    } else if (n <= 64) {
        copy_33_64(d, s, n);
    } else if (overlap_back(d, s, n)) {
        return str_table.copy_ob[size_class(n)](d, s, n);
    } else if (overlap_forth(d, s, n)) {
        return str_table.copy_of[size_class(n)](d, s, n);
    } else {
        return str_table.memcpy(dst, src, n);
    }

    return dst;
}

static inline void *fill_loop(u8 *d, __m128i v, size_t n) {
    store16(d, v);
    size_t skew = 16 - ((uintptr_t)d & 15);
    u8 *dp = d + skew;
    size_t left = n - skew;

    while (left >= 64) {
        store16a(dp, v);
        store16a(dp + 16, v);
        store16a(dp + 32, v);
        store16a(dp + 48, v);
        dp += 64;
        left -= 64;
    }

    while (left >= 16) {
        store16a(dp, v);
        dp += 16;
        left -= 16;
    }

    store16(d + n - 16, v);
    RETURN_OPAQUE(d);
}

void *fill_loop_sse2(u8 *d, int c, size_t n) {
    return fill_loop(d, splat16(c), n);
}

void *fill_rep(u8 *d, int c, size_t n) {
    rep_stosb(d, c, n);
    RETURN_OPAQUE(d);
}

void *fill_nt_sse2(u8 *d, int c, size_t n) {
    __m128i v = splat16(c);
    u8 *end = d + n - 64;
    u8 *p = (u8 *)align_down(d, 64) + 64;
    store16(d, v);
    store16(d + 16, v);
    store16(d + 32, v);
    store16(d + 48, v);

    NO_UNROLL
    while (p < end) {
        _mm_stream_si128((__m128i *)p, v);
        _mm_stream_si128((__m128i *)(p + 16), v);
        _mm_stream_si128((__m128i *)(p + 32), v);
        _mm_stream_si128((__m128i *)(p + 48), v);
        p += 64;
    }

    __asm__ volatile("sfence" : : : "memory");
    store16(end, v);
    store16(end + 16, v);
    store16(end + 32, v);
    store16(end + 48, v);
    RETURN_OPAQUE(d);
}

void *memset_sse2(void *dst, int c, size_t n) {
    u8 *d = (u8 *)dst;
    __m128i v = splat16(c);

    if (n <= 32) {
        fill_small(d, v, c, n);
    } else if (n <= 64) {
        fill_33_64(d, v, n);
    } else if (n <= 128) {
        store16(d, v);
        store16(d + 16, v);
        store16(d + 32, v);
        store16(d + 48, v);
        store16(d + n - 64, v);
        store16(d + n - 48, v);
        store16(d + n - 32, v);
        store16(d + n - 16, v);
    } else {
        return str_table.fill[size_class(n)](d, c, n);
    }

    return dst;
}

int cmp_loop_sse2(const u8 *a, const u8 *b, size_t n) {
    size_t i = 0;

    while (i + 16 < n) {
        unsigned m = ne_mask16(load16(a + i), load16(b + i));

        if (m) {
            return byte_diff(a, b, i + ctz(m));
        }

        i += 16;
    }

    unsigned m = ne_mask16(load16(a + n - 16), load16(b + n - 16));
    return m ? byte_diff(a, b, n - 16 + ctz(m)) : 0;
}

int memcmp_sse2(const void *pa, const void *pb, size_t n) {
    const u8 *a = (const u8 *)pa, *b = (const u8 *)pb;

    if (n - 1 < 32) {
        if (__builtin_expect(both_in_page(a, b, 32), 1)) {
            uint64_t m = ne_mask16(load16(a), load16(b)) | (uint64_t)ne_mask16(load16(a + 16), load16(b + 16)) << 16;
            return memcmp_answer(a, b, m, n);
        }

        return n <= 16 ? memcmp_le16(a, b, n) : memcmp_17_32(a, b, n);
    }

    if (n == 0) {
        return 0;
    }

    if (n <= 64) {
        return memcmp_33_64(a, b, n);
    }

    uint64_t lo = 0, hi = 0;

    for (size_t i = 0; i < 64; i += 16) {
        lo |= (uint64_t)ne_mask16(load16(a + i), load16(b + i)) << i;
    }

    if (n <= 128) {
        for (size_t i = 0; i < 64; i += 16) {
            hi |= (uint64_t)ne_mask16(load16(a + n - 64 + i), load16(b + n - 64 + i)) << i;
        }

        return memcmp_answer2(a, b, lo, hi, n);
    }

    if (lo) {
        return byte_diff(a, b, (size_t)__builtin_ctzll(lo));
    }

    return str_table.cmp[size_class(n)](a, b, n);
}

int strcmp_tail_sse2(const u8 *a, const u8 *b) {
    int result;

    for (;;) {
        if (both_have(a, b, 16)) {
            unsigned m = diff_or_zero_mask16(load16(a), load16(b));

            if (m) {
                return byte_diff(a, b, ctz(m));
            }

            a += 16;
            b += 16;
        } else if (strcmp_to_page_end(&a, &b, &result)) {
            return result;
        }
    }
}

int strcmp_sse2(const char *left, const char *right) {
    const u8 *a = (const u8 *)left, *b = (const u8 *)right;
    int result;

    if (strcmp_block16(&a, &b, &result)) {
        return result;
    }

    return str_table.strcmp_tail(a, b);
}

void *strcpy_long_sse2(u8 *d, const u8 *s, const u8 *a) {
    (void)a;
    return strcpy_long16(d, s);
}

char *strcpy_sse2(char *dst, const char *src) {
    const u8 *s = (const u8 *)src;
    u8 *d = (u8 *)dst;
    const u8 *a = align_down(s, 16);
    unsigned m = zero_mask16(load16a(a)) >> ((uintptr_t)s & 15);

    if (m) {
        copy_small(d, s, ctz(m) + 1);
        return dst;
    }

    return str_table.strcpy_long(d, s, a + 16);
}

char *strcat_sse2(char *dst, const char *src) {
    str_strcpy(dst + str_strlen(dst), src);
    return dst;
}

void *chr_loop_sse2(const u8 *s, u8 c, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    __m128i v = splat16(c);
    const u8 *end = s + n, *a = align_down(s + 32, 16);

    while (((uintptr_t)a & 63) && end - a >= 16) {
        unsigned m = mask16(_mm_cmpeq_epi8(load16a(a), v));

        if (m) {
            return (void *)(a + ctz(m));
        }

        a += 16;
    }

    for (const u8 *last = a + ((size_t)(end - a) & ~(size_t)63); a != last; a += 64) {
        __m128i lo = _mm_or_si128(_mm_cmpeq_epi8(load16a(a), v), _mm_cmpeq_epi8(load16a(a + 16), v));
        __m128i hi = _mm_or_si128(_mm_cmpeq_epi8(load16a(a + 32), v), _mm_cmpeq_epi8(load16a(a + 48), v));

        if (mask16(_mm_or_si128(lo, hi))) {
            uint64_t m = eq_mask16(load16a(a), v) | (uint64_t)eq_mask16(load16a(a + 16), v) << 16 | (uint64_t)eq_mask16(load16a(a + 32), v) << 32 |
                         (uint64_t)eq_mask16(load16a(a + 48), v) << 48;
            return (void *)(a + __builtin_ctzll(m));
        }
    }

    while (end - a >= 16) {
        unsigned m = eq_mask16(load16a(a), v);

        if (m) {
            return (void *)(a + ctz(m));
        }

        a += 16;
    }

    if (a < end) {
        unsigned m = eq_mask16(load16(end - 16), v) >> (16 - (end - a));

        if (m) {
            return (void *)(a + ctz(m));
        }
    }

    return 0;
}

void *memchr_sse2(const void *p, int c, size_t n) {
    const u8 *s = (const u8 *)p;
    __m128i v = splat16(c);
    unsigned m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);

    if (left >= 16) {
        m = eq_mask16(load16(s), v);

        if (m) {
            size_t i = ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= 16) {
            return 0;
        }
    } else {
        m = eq_mask16(load16a(align_down(s, 16)), v) >> ((uintptr_t)s & 15);

        if (m) {
            size_t i = ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left) {
            return 0;
        }
    }

    const u8 *a = align_down(s, 16) + 16;
    m = eq_mask16(load16a(a), v);

    if (m) {
        size_t i = (size_t)(a - s) + ctz(m);
        return i < n ? (void *)(s + i) : 0;
    }

    if ((size_t)(a - s) + 16 >= n) {
        return 0;
    }

    return str_table.chr[size_class(n)](s, (u8)c, n);
}

size_t strnlen_sse2(const char *str, size_t n) {
    const u8 *s = (const u8 *)str;
    unsigned m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);

    if (left >= 16) {
        m = zero_mask16(load16(s));

        if (m) {
            size_t i = ctz(m);
            return i < n ? i : n;
        }

        if (n <= 16) {
            return n;
        }
    } else {
        m = zero_mask16(load16a(align_down(s, 16))) >> ((uintptr_t)s & 15);

        if (m) {
            size_t i = ctz(m);
            return i < n ? i : n;
        }

        if (n <= left) {
            return n;
        }
    }

    const u8 *a = align_down(s, 16) + 16;
    m = zero_mask16(load16a(a));

    if (m) {
        size_t i = (size_t)(a - s) + ctz(m);
        return i < n ? i : n;
    }

    if ((size_t)(a - s) + 16 >= n) {
        return n;
    }

    return str_table.strnlen_large(s, s, n);
}

size_t strnlen_large_sse2(const u8 *s, const u8 *from, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    const u8 *end = s + n, *a = align_down(from + 32, 16);

    for (int k = 0; k < 4 && end - a >= 16; k++, a += 16) {
        unsigned m = zero_mask16(load16a(a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    const u8 *g = align_down(a, 64);

    for (const u8 *last = g + ((size_t)(end - g) & ~(size_t)63); g != last; g += 64) {
        if (has_zero64x4(g)) {
            return (size_t)(g - s) + (size_t)__builtin_ctzll(zero_mask64x4(g));
        }
    }

    a = g > a ? g : a;

    while (end - a >= 16) {
        unsigned m = zero_mask16(load16a(a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }

        a += 16;
    }

    if (a < end) {
        unsigned m = zero_mask16(load16(end - 16)) >> (16 - (end - a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    return n;
}

static inline void table_build(u8 table[256], const u8 *set) {
    __m128i zero = _mm_setzero_si128();

    for (int i = 0; i < 256; i += 16) {
        store16a(table + i, zero);
    }

    for (; *set; set++) {
        table[*set] = 1;
    }
}

size_t strspn_table_sse2(const u8 *s, const u8 *set) {
    u8 table[256] __attribute__((aligned(16)));
    table_build(table, set);

    if (!table[s[0]]) {
        return 0;
    }

    if (!table[s[1]]) {
        return 1;
    }

    if (!table[s[2]]) {
        return 2;
    }

    if (!table[s[3]]) {
        return 3;
    }

    const u8 *p = align_down(s, 4);
    unsigned c0, c1, c2, c3;

    do {
        p += 4;
        c0 = table[p[0]];
        c1 = table[p[1]];
        c2 = table[p[2]];
        c3 = table[p[3]];
    } while (c0 & c1 & c2 & c3);

    size_t count = (size_t)(p - s);
    return (c0 & c1) == 0 ? count + c0 : count + 2 + c2;
}

size_t strcspn_table_sse2(const u8 *s, const u8 *set) {
    u8 table[256] __attribute__((aligned(16)));
    table_build(table, set);
    table[0] = 1;

    if (table[s[0]]) {
        return 0;
    }

    if (table[s[1]]) {
        return 1;
    }

    if (table[s[2]]) {
        return 2;
    }

    if (table[s[3]]) {
        return 3;
    }

    const u8 *p = align_down(s, 4);
    unsigned c0, c1, c2, c3;

    do {
        p += 4;
        c0 = table[p[0]];
        c1 = table[p[1]];
        c2 = table[p[2]];
        c3 = table[p[3]];
    } while ((c0 | c1 | c2 | c3) == 0);

    size_t count = (size_t)(p - s);
    return (c0 | c1) != 0 ? count + 1 - c0 : count + 3 - c2;
}

size_t strspn_sse2(const char *str, const char *accept) {
    const u8 *s = (const u8 *)str, *set = (const u8 *)accept;

    if (!set[0]) {
        return 0;
    }

    if (!set[1]) {
        return str_table.strspn_1(s, s, set[0]);
    }

    if (!set[2]) {
        return str_table.strspn_2(s, s, set[0], set[1]);
    }

    return strspn_table_sse2(s, set);
}

size_t strcspn_sse2(const char *str, const char *reject) {
    const u8 *s = (const u8 *)str, *set = (const u8 *)reject;

    if (!set[0]) {
        return str_strlen(str);
    }

    if (!set[1]) {
        return str_table.strcspn_1(s, s, set[0]);
    }

    if (!set[2]) {
        return str_table.strcspn_2(s, s, set[0], set[1]);
    }

    return strcspn_table_sse2(s, set);
}
