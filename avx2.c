#include "common.h"
#include "pcmpistri.h"

static inline __m256i load256(const void *p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline __m256i load256a(const void *p) {
    return _mm256_load_si256((const __m256i *)p);
}

static inline void store256(void *p, __m256i v) {
    _mm256_storeu_si256((__m256i *)p, v);
}

static inline void store256a(void *p, __m256i v) {
    _mm256_store_si256((__m256i *)p, v);
}

static inline unsigned mask256(__m256i v) {
    return (unsigned)_mm256_movemask_epi8(v);
}

static inline __m256i eq_zero(__m256i v) {
    return _mm256_cmpeq_epi8(v, _mm256_setzero_si256());
}

static inline void truffle_tables(const u8 *set, int with_nul, __m128i *low, __m128i *high) {
    uint64_t t[4] = {with_nul ? 1u : 0u, 0, 0, 0};

    for (; *set; set++) {
        unsigned b = *set;
        t[((b >> 7) << 1) | ((b >> 3) & 1)] |= (uint64_t)(1u << ((b >> 4) & 7)) << (8 * (b & 7));
    }

    *low = _mm_set_epi64x((long long)t[1], (long long)t[0]);
    *high = _mm_set_epi64x((long long)t[3], (long long)t[2]);
}

static inline unsigned truffle_members(__m256i x, __m256i low, __m256i high, __m256i bits) {
    __m256i t = _mm256_or_si256(_mm256_shuffle_epi8(low, x), _mm256_shuffle_epi8(high, _mm256_xor_si256(x, _mm256_set1_epi8((char)0x80))));
    __m256i b = _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16(x, 4), _mm256_set1_epi8(7)));
    return ~mask256(_mm256_cmpeq_epi8(_mm256_and_si256(t, b), _mm256_setzero_si256()));
}

#define TRUFFLE_BITS _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 0, 0, 0, 0, 0, 0, 0, 0))

static inline void truffle_tables32(__m128i set1, __m128i set2, size_t count, int with_nul, __m128i *low, __m128i *high) {
    __m256i s = _mm256_inserti128_si256(_mm256_castsi128_si256(set1), set2, 1);
    __m256i pos = _mm256_or_si256(_mm256_and_si256(s, _mm256_set1_epi8(15)), _mm256_and_si256(_mm256_srli_epi16(s, 3), _mm256_set1_epi8(16)));
    __m256i val = _mm256_shuffle_epi8(TRUFFLE_BITS, _mm256_and_si256(_mm256_srli_epi16(s, 4), _mm256_set1_epi8(7)));
    __m256i iota = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
    __m256i t = _mm256_castsi128_si256(_mm_cvtsi32_si128(with_nul));
    u8 p[32] __attribute__((aligned(32))), v[32] __attribute__((aligned(32)));

    _mm256_store_si256((__m256i *)p, pos);
    _mm256_store_si256((__m256i *)v, val);

    for (size_t k = 0; k < count; k++) {
        t = _mm256_or_si256(t, _mm256_and_si256(_mm256_cmpeq_epi8(iota, _mm256_set1_epi8((char)p[k])), _mm256_set1_epi8((char)v[k])));
    }

    *low = _mm256_castsi256_si128(t);
    *high = _mm256_extracti128_si256(t, 1);
}

static NOINLINE size_t truffle_scan(const u8 *from, const u8 *s, __m128i low16, __m128i high16, int members) {
    __m256i low = _mm256_broadcastsi128_si256(low16), high = _mm256_broadcastsi128_si256(high16), bits = TRUFFLE_BITS;
    unsigned flip = members ? 0 : 0xffffffffu;
    const u8 *a = align_down(from, 32);
    unsigned m = (truffle_members(load256a(a), low, high, bits) ^ flip) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 32;
        m = truffle_members(load256a(a), low, high, bits) ^ flip;

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

static NOINLINE size_t truffle_scan32(const u8 *from, const u8 *s, __m128i set1, __m128i set2, size_t count, int members) {
    __m128i low, high;
    truffle_tables32(set1, set2, count, members, &low, &high);
    return truffle_scan(from, s, low, high, members);
}

static NOINLINE size_t truffle_scan_long(const u8 *from, const u8 *s, const u8 *set, int members) {
    __m128i low, high;
    truffle_tables(set, members, &low, &high);
    return truffle_scan(from, s, low, high, members);
}

size_t strcspn_1_avx2(const u8 *from, const u8 *s, u8 c) {
    __m256i needle = _mm256_set1_epi8((char)c);
    const u8 *a = align_down(from, 32);
    __m256i v = load256a(a);
    unsigned m = mask256(_mm256_or_si256(_mm256_cmpeq_epi8(v, needle), eq_zero(v))) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 32;
        v = load256a(a);
        m = mask256(_mm256_or_si256(_mm256_cmpeq_epi8(v, needle), eq_zero(v)));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strcspn_2_avx2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    __m256i n0 = _mm256_set1_epi8((char)c0), n1 = _mm256_set1_epi8((char)c1);
    const u8 *a = align_down(from, 32);
    __m256i v = load256a(a);
    unsigned m = mask256(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, n0), _mm256_cmpeq_epi8(v, n1)), eq_zero(v))) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 32;
        v = load256a(a);
        m = mask256(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi8(v, n0), _mm256_cmpeq_epi8(v, n1)), eq_zero(v)));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strspn_1_avx2(const u8 *from, const u8 *s, u8 c) {
    __m256i needle = _mm256_set1_epi8((char)c);
    const u8 *a = align_down(from, 32);
    __m256i v = load256a(a);
    unsigned m = ~mask256(_mm256_cmpeq_epi8(v, needle)) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 32;
        v = load256a(a);
        m = ~mask256(_mm256_cmpeq_epi8(v, needle));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

size_t strspn_2_avx2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    __m256i n0 = _mm256_set1_epi8((char)c0), n1 = _mm256_set1_epi8((char)c1);
    const u8 *a = align_down(from, 32);
    __m256i v = load256a(a);
    unsigned m = ~mask256(_mm256_or_si256(_mm256_cmpeq_epi8(v, n0), _mm256_cmpeq_epi8(v, n1))) >> (from - a);

    if (m) {
        return (size_t)(from - s) + ctz(m);
    }

    for (;;) {
        a += 32;
        v = load256a(a);
        m = ~mask256(_mm256_or_si256(_mm256_cmpeq_epi8(v, n0), _mm256_cmpeq_epi8(v, n1)));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }
}

#define PCMPISTRM_PAIR_BLOCKS 4

ALWAYS_INLINE size_t set_scan(const char *str, const char *setstr, int members) {
    const u8 *s = (const u8 *)str, *set = (const u8 *)setstr;
    __m128i set1, set2;
    const u8 *from = s;
    size_t valid;

    if (load_set16(set, &set1)) {
        __m128i x = load_head16(s, &valid);
        unsigned i = members ? cspn_index(set1, x) : (unsigned)_mm_cmpistri(set1, x, SPN_MODE);
        unsigned z = zero_mask16(set1);

        if (i < valid) {
            return i;
        }

        from = after_head(s, valid);

        if (z & 6) {
            unsigned w = (unsigned)_mm_cvtsi128_si32(set1);

            if (z & 2) {
                return members ? str_table.strcspn_1(from, s, (u8)w) : str_table.strspn_1(from, s, (u8)w);
            }

            return members ? str_table.strcspn_2(from, s, (u8)w, (u8)(w >> 8)) : str_table.strspn_2(from, s, (u8)w, (u8)(w >> 8));
        }

        for (size_t blocks = str_table.scan_tables / 16; blocks; blocks--, from += 16) {
            x = load16a(from);

            if (members ? !_mm_cmpistra(set1, x, CSPN_MODE) : _mm_cmpistrc(set1, x, SPN_MODE)) {
                return (size_t)(from - s) + (members ? cspn_stop(set1, x) : (unsigned)_mm_cmpistri(set1, x, SPN_MODE));
            }
        }

        return truffle_scan32(from, s, set1, _mm_setzero_si128(), z ? ctz(z) : 16, members);
    }

    if (load_set_second16(set, &set2)) {
        set1 = load16(set);
        __m128i x = load_head16(s, &valid);
        unsigned i = members ? cspn2_index(set1, set2, x) : ctz(spn2_misses(set1, set2, x) | 1u << 16);

        if (i < valid) {
            return i;
        }

        from = after_head(s, valid);

        for (int k = 0; k < PCMPISTRM_PAIR_BLOCKS; k++, from += 16) {
            x = load16a(from);
            i = members ? cspn2_index(set1, set2, x) : ctz(spn2_misses(set1, set2, x) | 1u << 16);

            if (i < 16) {
                return (size_t)(from - s) + i;
            }
        }

        unsigned z = zero_mask16(set2);
        return truffle_scan32(from, s, set1, set2, 16 + (z ? ctz(z) : 16), members);
    }

    return truffle_scan_long(from, s, set, members);
}

ALWAYS_INLINE size_t cspn_avx2(const char *str, const char *reject) {
    if (!reject[0]) {
        return str_strlen(str);
    }

    return set_scan(str, reject, 1);
}

size_t strcspn_avx2(const char *str, const char *reject) {
    return cspn_avx2(str, reject);
}

size_t strcspn_avx2_flags(const char *str, const char *reject) {
    return cspn_avx2(str, reject);
}

size_t strspn_avx2(const char *str, const char *accept) {
    if (!accept[0]) {
        return 0;
    }

    return set_scan(str, accept, 0);
}

size_t strlen_tail_avx2(const u8 *a, const u8 *s) {
    const u8 *start = align_down(a, 32);
    unsigned m = mask256(eq_zero(load256a(start))) >> (a - start);

    if (m) {
        return (size_t)(a - s) + ctz(m);
    }

    for (int k = 1; k < 4; k++) {
        m = mask256(eq_zero(load256a(start + 32 * k)));

        if (m) {
            return (size_t)(start + 32 * k - s) + ctz(m);
        }
    }

    a = align_down(start + 128, 128);

    for (;;) {
        __m256i lo = _mm256_min_epu8(load256a(a), load256a(a + 32));
        __m256i hi = _mm256_min_epu8(load256a(a + 64), load256a(a + 96));
        m = mask256(eq_zero(_mm256_min_epu8(lo, hi)));

        if (m) {
            for (int k = 0; k < 3; k++) {
                unsigned mk = mask256(eq_zero(load256a(a + 32 * k)));

                if (mk) {
                    return (size_t)(a + 32 * k - s) + ctz(mk);
                }
            }

            return (size_t)(a - s) + 96 + ctz(m);
        }

        a += 128;
    }
}

size_t strlen_avx2(const char *str) {
    const u8 *s = (const u8 *)str;
    unsigned m;

    if (page_left(s) >= 32) {
        m = mask256(eq_zero(load256(s)));
    } else {
        m = mask256(eq_zero(load256a(align_down(s, 32)))) >> ((uintptr_t)s & 31);
    }

    if (m) {
        return ctz(m);
    }

    const u8 *a = align_down(s + 32, 32);

    for (int k = 0; k < 3; k++, a += 32) {
        m = mask256(eq_zero(load256a(a)));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    return str_table.strlen_tail(a, s);
}

void *chr_loop_avx2(const u8 *s, u8 c, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    __m256i v = _mm256_set1_epi8((char)c);
    const u8 *end = s + n, *a = align_down(s + 32, 32);

    while (((uintptr_t)a & 127) && end - a >= 32) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256a(a), v));

        if (m) {
            return (void *)(a + ctz(m));
        }

        a += 32;
    }

    while (end - a >= 128) {
        __m256i e0 = _mm256_cmpeq_epi8(load256a(a), v), e1 = _mm256_cmpeq_epi8(load256a(a + 32), v);
        __m256i e2 = _mm256_cmpeq_epi8(load256a(a + 64), v), e3 = _mm256_cmpeq_epi8(load256a(a + 96), v);

        if (mask256(_mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3)))) {
            unsigned m = mask256(e0);

            if (m) {
                return (void *)(a + ctz(m));
            }

            m = mask256(e1);

            if (m) {
                return (void *)(a + 32 + ctz(m));
            }

            m = mask256(e2);

            if (m) {
                return (void *)(a + 64 + ctz(m));
            }

            return (void *)(a + 96 + ctz(mask256(e3)));
        }

        a += 128;
    }

    while (end - a >= 32) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256a(a), v));

        if (m) {
            return (void *)(a + ctz(m));
        }

        a += 32;
    }

    if (a < end) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256(end - 32), v)) >> (32 - (end - a));

        if (m) {
            return (void *)(a + ctz(m));
        }
    }

    return 0;
}

size_t strnlen_avx2(const char *str, size_t n) {
    const u8 *s = (const u8 *)str;
    __m256i zero = _mm256_setzero_si256();
    unsigned m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);
    const u8 *a = align_down(s, 32) + 32;

    if (left >= 32) {
        m = mask256(_mm256_cmpeq_epi8(load256(s), zero));

        size_t i = _tzcnt_u32(m);

        if (n <= 32) {
            return i < n ? i : n;
        }

        if (i < 32) {
            return i;
        }
    } else {
        m = mask256(_mm256_cmpeq_epi8(load256a(align_down(s, 32)), zero)) >> ((uintptr_t)s & 31);

        if (m) {
            size_t i = ctz(m);
            return i < n ? i : n;
        }

        if (n <= left) {
            return n;
        }

        m = mask256(_mm256_cmpeq_epi8(load256a(s + left), zero));

        if (m) {
            size_t i = left + ctz(m);
            return i < n ? i : n;
        }

        if (n <= left + 32) {
            return n;
        }

        a = s + left + 32;
    }

    for (int k = 0; k < 2; k++, a += 32) {
        m = mask256(_mm256_cmpeq_epi8(load256a(a), zero));

        if (m) {
            size_t i = (size_t)(a - s) + ctz(m);
            return i < n ? i : n;
        }

        if ((size_t)(a - s) + 32 >= n) {
            return n;
        }
    }

    return str_table.strnlen_large(s, a - 32, n);
}

size_t strnlen_large_avx2(const u8 *s, const u8 *from, size_t n) {
    if (n > PTRDIFF_MAX) {
        n = PTRDIFF_MAX;
    }

    __m256i zero = _mm256_setzero_si256();
    const u8 *end = s + n, *a = align_down(from + 32, 32);

    while (((uintptr_t)a & 127) && end - a >= 32) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256a(a), zero));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }

        a += 32;
    }

    while (end - a >= 128) {
        __m256i x0 = load256a(a), x1 = load256a(a + 32), x2 = load256a(a + 64), x3 = load256a(a + 96);

        if (mask256(_mm256_cmpeq_epi8(_mm256_min_epu8(_mm256_min_epu8(x0, x1), _mm256_min_epu8(x2, x3)), zero))) {
            unsigned m = mask256(_mm256_cmpeq_epi8(x0, zero));

            if (m) {
                return (size_t)(a - s) + ctz(m);
            }

            m = mask256(_mm256_cmpeq_epi8(x1, zero));

            if (m) {
                return (size_t)(a - s) + 32 + ctz(m);
            }

            m = mask256(_mm256_cmpeq_epi8(x2, zero));

            if (m) {
                return (size_t)(a - s) + 64 + ctz(m);
            }

            return (size_t)(a - s) + 96 + ctz(mask256(_mm256_cmpeq_epi8(x3, zero)));
        }

        a += 128;
    }

    while (end - a >= 32) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256a(a), zero));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }

        a += 32;
    }

    if (a < end) {
        unsigned m = mask256(_mm256_cmpeq_epi8(load256(end - 32), zero)) >> (32 - (end - a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    return n;
}

void *memchr_avx2(const void *p, int c, size_t n) {
    const u8 *s = (const u8 *)p;
    __m256i v = _mm256_set1_epi8((char)c);
    unsigned m;

    if (n == 0) {
        return 0;
    }

    size_t left = page_left(s);
    const u8 *a = align_down(s, 32) + 32;

    if (left >= 32) {
        m = mask256(_mm256_cmpeq_epi8(load256(s), v));

        size_t i = _tzcnt_u32(m);

        if (n <= 32) {
            return i < n ? (void *)(s + i) : 0;
        }

        if (i < 32) {
            return (void *)(s + i);
        }
    } else {
        m = mask256(_mm256_cmpeq_epi8(load256a(align_down(s, 32)), v)) >> ((uintptr_t)s & 31);

        if (m) {
            size_t i = ctz(m);
            return i < n ? (void *)(s + i) : 0;
        }

        if (n <= left) {
            return 0;
        }

        m = mask256(_mm256_cmpeq_epi8(load256a(s + left), v));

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
        m = mask256(_mm256_cmpeq_epi8(load256a(a), v));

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

static inline void copy_forward_loop(u8 *d, const u8 *s, size_t n) {
    size_t skew = 32 - ((uintptr_t)d & 31);
    u8 *dp = d + skew;
    const u8 *sp = s + skew;
    size_t left = n - skew;
    __m256i t0 = load256(s + n - 128), t1 = load256(s + n - 96), t2 = load256(s + n - 64), t3 = load256(s + n - 32);
    __m256i x0 = load256(sp), x1 = load256(sp + 32), x2 = load256(sp + 64), x3 = load256(sp + 96);

    for (;;) {
        if (left < 256) {
            break;
        }

        __m256i y0 = load256(sp + 128), y1 = load256(sp + 160), y2 = load256(sp + 192), y3 = load256(sp + 224);
        store256a(dp, x0);
        store256a(dp + 32, x1);
        store256a(dp + 64, x2);
        store256a(dp + 96, x3);
        dp += 128;
        sp += 128;
        left -= 128;

        if (left < 256) {
            x0 = y0;
            x1 = y1;
            x2 = y2;
            x3 = y3;
            break;
        }

        x0 = load256(sp + 128);
        x1 = load256(sp + 160);
        x2 = load256(sp + 192);
        x3 = load256(sp + 224);
        store256a(dp, y0);
        store256a(dp + 32, y1);
        store256a(dp + 64, y2);
        store256a(dp + 96, y3);
        dp += 128;
        sp += 128;
        left -= 128;
    }

    store256a(dp, x0);
    store256a(dp + 32, x1);
    store256a(dp + 64, x2);
    store256a(dp + 96, x3);
    store256(d + n - 32, t3);
    store256(d + n - 64, t2);
    store256(d + n - 96, t1);
    store256(d + n - 128, t0);
}

static inline void copy_128(u8 *d, const u8 *s, size_t n) {
    __m256i x0 = load256(s), x1 = load256(s + 32), y0 = load256(s + n - 64), y1 = load256(s + n - 32);
    store256(d, x0);
    store256(d + 32, x1);
    store256(d + n - 32, y1);
    store256(d + n - 64, y0);
}

static inline void copy_256(u8 *d, const u8 *s, size_t n) {
    __m256i x0 = load256(s), x1 = load256(s + 32), x2 = load256(s + 64), x3 = load256(s + 96);
    __m256i y0 = load256(s + n - 128), y1 = load256(s + n - 96), y2 = load256(s + n - 64), y3 = load256(s + n - 32);
    store256(d, x0);
    store256(d + 32, x1);
    store256(d + 64, x2);
    store256(d + 96, x3);
    store256(d + n - 32, y3);
    store256(d + n - 64, y2);
    store256(d + n - 96, y1);
    store256(d + n - 128, y0);
}

void *copy_no_128_avx2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_of_128_avx2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_ob_128_avx2(u8 *d, const u8 *s, size_t n) {
    copy_128(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_no_256_avx2(u8 *d, const u8 *s, size_t n) {
    copy_256(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_of_256_avx2(u8 *d, const u8 *s, size_t n) {
    copy_256(d, s, n);
    RETURN_OPAQUE(d);
}

void *copy_ob_256_avx2(u8 *d, const u8 *s, size_t n) {
    copy_256(d, s, n);
    RETURN_OPAQUE(d);
}

static NOINLINE void *copy_backward(u8 *d, const u8 *s, size_t n) {
    __m256i h0 = load256(s), h1 = load256(s + 32), h2 = load256(s + 64), h3 = load256(s + 96), tail = load256(s + n - 32);
    size_t off = n - ((uintptr_t)(d + n) & 31);
    __m256i x0 = load256(s + off - 128), x1 = load256(s + off - 96), x2 = load256(s + off - 64), x3 = load256(s + off - 32);

    while (off > 256) {
        __m256i y0 = load256(s + off - 256), y1 = load256(s + off - 224), y2 = load256(s + off - 192), y3 = load256(s + off - 160);
        store256a(d + off - 32, x3);
        store256a(d + off - 64, x2);
        store256a(d + off - 96, x1);
        store256a(d + off - 128, x0);
        off -= 128;
        x0 = y0;
        x1 = y1;
        x2 = y2;
        x3 = y3;
    }

    store256a(d + off - 32, x3);
    store256a(d + off - 64, x2);
    store256a(d + off - 96, x1);
    store256a(d + off - 128, x0);
    store256(d + n - 32, tail);
    store256(d + 96, h3);
    store256(d + 64, h2);
    store256(d + 32, h1);
    store256(d, h0);
    RETURN_OPAQUE(d);
}

static NOINLINE void *copy_forward(u8 *d, const u8 *s, size_t n) {
    __m256i head = load256(s);
    copy_forward_loop(d, s, n);
    store256(d, head);
    RETURN_OPAQUE(d);
}

void *copy_no_loop_avx2(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_of_loop_avx2(u8 *d, const u8 *s, size_t n) {
    return copy_forward(d, s, n);
}

void *copy_ob_loop_avx2(u8 *d, const u8 *s, size_t n) {
    return copy_backward(d, s, n);
}

void *memcpy_avx2(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 32) {
        copy_small(d, s, n);
    } else if (n <= 64) {
        __m256i x = load256(s), y = load256(s + n - 32);
        store256(d, x);
        store256(d + n - 32, y);
    } else {
        return str_table.copy_no[size_class(n)](d, s, n);
    }

    return dst;
}

void *memmove_avx2(void *dst, const void *src, size_t n) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;

    if (n <= 32) {
        copy_small(d, s, n);
    } else if (n <= 64) {
        __m256i x = load256(s), y = load256(s + n - 32);
        store256(d, x);
        store256(d + n - 32, y);
    } else if (overlap_back(d, s, n)) {
        return str_table.copy_ob[size_class(n)](d, s, n);
    } else if (overlap_forth(d, s, n)) {
        return str_table.copy_of[size_class(n)](d, s, n);
    } else {
        return str_table.memcpy(dst, src, n);
    }

    return dst;
}

enum { BY_AROUND, BY_LOOP, BY_REP, BY_WAYS };

static inline unsigned long long fenced_ticks(void) {
    unsigned lo, hi;
    __asm__ volatile("mfence" : : : "memory");
    __asm__ volatile("lfence" : : : "memory");
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi) : : "memory");
    return (unsigned long long)hi << 32 | lo;
}

void *copy_no_nt_avx2(u8 *d, const u8 *s, size_t n) {
    __m256i h0 = load256(s), h1 = load256(s + 32);
    __m256i t0 = load256(s + n - 128), t1 = load256(s + n - 96), t2 = load256(s + n - 64), t3 = load256(s + n - 32);
    size_t skew = 64 - ((uintptr_t)d & 63);
    u8 *dp = d + skew, *end = d + n - 128;
    const u8 *sp = s + skew;

    NO_UNROLL
    while (dp < end) {
        __m256i x0 = load256(sp), x1 = load256(sp + 32), x2 = load256(sp + 64), x3 = load256(sp + 96);
        _mm256_stream_si256((__m256i *)dp, x0);
        _mm256_stream_si256((__m256i *)(dp + 32), x1);
        _mm256_stream_si256((__m256i *)(dp + 64), x2);
        _mm256_stream_si256((__m256i *)(dp + 96), x3);
        dp += 128;
        sp += 128;
    }

    __asm__ volatile("sfence" : : : "memory");
    store256(end, t0);
    store256(end + 32, t1);
    store256(end + 64, t2);
    store256(end + 96, t3);
    store256(d, h0);
    store256(d + 32, h1);
    RETURN_OPAQUE(d);
}

static inline void *fill_loop(u8 *d, __m256i v, size_t n) {
    store256(d, v);
    store256(d + 32, v);
    store256(d + 64, v);
    store256(d + 96, v);
    u8 *end = d + n - 128;
    u8 *dp = (u8 *)align_down(d + 128, 32);

    NO_UNROLL
    while (dp < end) {
        store256a(dp, v);
        store256a(dp + 32, v);
        store256a(dp + 64, v);
        store256a(dp + 96, v);
        dp += 128;
    }

    store256(end + 96, v);
    store256(end + 64, v);
    store256(end + 32, v);
    store256(end, v);
    RETURN_OPAQUE(d);
}

void *fill_256_avx2(u8 *d, int c, size_t n) {
    __m256i v = _mm256_set1_epi8((char)c);
    store256(d, v);
    store256(d + 32, v);
    store256(d + 64, v);
    store256(d + 96, v);
    store256(d + n - 32, v);
    store256(d + n - 64, v);
    store256(d + n - 96, v);
    store256(d + n - 128, v);
    RETURN_OPAQUE(d);
}

void *fill_loop_avx2(u8 *d, int c, size_t n) {
    return fill_loop(d, _mm256_set1_epi8((char)c), n);
}

void *fill_nt_avx2(u8 *d, int c, size_t n) {
    __m256i v = _mm256_set1_epi8((char)c);
    u8 *end = d + n - 128;
    u8 *p = (u8 *)align_down(d, 32) + 32;
    store256(d, v);

    NO_UNROLL
    while (p < end) {
        _mm256_stream_si256((__m256i *)p, v);
        _mm256_stream_si256((__m256i *)(p + 32), v);
        _mm256_stream_si256((__m256i *)(p + 64), v);
        _mm256_stream_si256((__m256i *)(p + 96), v);
        p += 128;
    }

    __asm__ volatile("sfence" : : : "memory");
    store256(end, v);
    store256(end + 32, v);
    store256(end + 64, v);
    store256(end + 96, v);
    RETURN_OPAQUE(d);
}

static inline void copy_by(int way, u8 *p, u8 *stop, const u8 *s) {
    if (way == BY_REP) {
        rep_movsb(p, s, (size_t)(stop - p));
    } else if (way == BY_AROUND) {
        NO_UNROLL
        for (; p < stop; p += 128, s += 128) {
            __m256i x0 = load256(s), x1 = load256(s + 32), x2 = load256(s + 64), x3 = load256(s + 96);
            _mm256_stream_si256((__m256i *)p, x0);
            _mm256_stream_si256((__m256i *)(p + 32), x1);
            _mm256_stream_si256((__m256i *)(p + 64), x2);
            _mm256_stream_si256((__m256i *)(p + 96), x3);
        }
    } else {
        NO_UNROLL
        for (; p < stop; p += 128, s += 128) {
            __m256i x0 = load256(s), x1 = load256(s + 32), x2 = load256(s + 64), x3 = load256(s + 96);
            store256a(p, x0);
            store256a(p + 32, x1);
            store256a(p + 64, x2);
            store256a(p + 96, x3);
        }
    }
}

void *copy_no_probe_avx2(u8 *d, const u8 *s, size_t n) {
    __m256i h0 = load256(s), h1 = load256(s + 32);
    __m256i t0 = load256(s + n - 128), t1 = load256(s + n - 96), t2 = load256(s + n - 64), t3 = load256(s + n - 32);
    size_t skew = 64 - ((uintptr_t)d & 63);
    u8 *dp = d + skew, *end = d + n - 128;
    const u8 *sp = s + skew;
    size_t part = str_table.copy_probe;
    int way = BY_LOOP;

    while ((size_t)(end - dp) / BY_WAYS >= part) {
        unsigned long long t = fenced_ticks(), least = ~0ull;

        for (int w = 0; w < BY_WAYS; w++) {
            copy_by(w, dp, dp + part, sp);
            dp += part;
            sp += part;
            unsigned long long u = fenced_ticks();

            if (u - t < least) {
                least = u - t;
                way = w;
            }

            t = u;
        }

        size_t left = (size_t)(end - dp) & ~(size_t)127, span = left < part << 7 ? left : part << 7;
        copy_by(way, dp, dp + span, sp);
        dp += span;
        sp += span;
    }

    copy_by(way, dp, end, sp);
    __asm__ volatile("sfence" : : : "memory");
    store256(end, t0);
    store256(end + 32, t1);
    store256(end + 64, t2);
    store256(end + 96, t3);
    store256(d, h0);
    store256(d + 32, h1);
    RETURN_OPAQUE(d);
}

static inline void fill_by(int way, u8 *p, u8 *stop, __m256i v, int c) {
    if (way == BY_REP) {
        rep_stosb(p, c, (size_t)(stop - p));
    } else if (way == BY_AROUND) {
        NO_UNROLL
        for (; p < stop; p += 128) {
            _mm256_stream_si256((__m256i *)p, v);
            _mm256_stream_si256((__m256i *)(p + 32), v);
            _mm256_stream_si256((__m256i *)(p + 64), v);
            _mm256_stream_si256((__m256i *)(p + 96), v);
        }
    } else {
        NO_UNROLL
        for (; p < stop; p += 128) {
            store256a(p, v);
            store256a(p + 32, v);
            store256a(p + 64, v);
            store256a(p + 96, v);
        }
    }
}

void *fill_probe_avx2(u8 *d, int c, size_t n) {
    __m256i v = _mm256_set1_epi8((char)c);
    u8 *end = d + n - 128;
    u8 *p = (u8 *)align_down(d, 32) + 32;
    size_t part = str_table.fill_probe;
    int way = BY_LOOP;
    store256(d, v);

    while ((size_t)(end - p) / BY_WAYS >= part) {
        unsigned long long t = fenced_ticks(), least = ~0ull;

        for (int w = 0; w < BY_WAYS; w++) {
            fill_by(w, p, p + part, v, c);
            p += part;
            unsigned long long u = fenced_ticks();

            if (u - t < least) {
                least = u - t;
                way = w;
            }

            t = u;
        }

        size_t left = (size_t)(end - p) & ~(size_t)127;
        u8 *stop = p + (left < part << 7 ? left : part << 7);
        fill_by(way, p, stop, v, c);
        p = stop;
    }

    fill_by(way, p, end, v, c);
    __asm__ volatile("sfence" : : : "memory");
    store256(end, v);
    store256(end + 32, v);
    store256(end + 64, v);
    store256(end + 96, v);
    RETURN_OPAQUE(d);
}

void *memset_avx2(void *dst, int c, size_t n) {
    u8 *d = (u8 *)dst;

    if (n <= 32) {
        fill_small(d, splat16(c), c, n);
    } else if (n <= 128) {
        __m256i v = _mm256_set1_epi8((char)c);
        store256(d, v);
        store256(d + n - 32, v);

        if (n > 64) {
            store256(d + 32, v);
            store256(d + n - 64, v);
        }
    } else if (n <= 256) {
        __m256i v = _mm256_set1_epi8((char)c);
        store256(d, v);
        store256(d + 32, v);
        store256(d + 64, v);
        store256(d + 96, v);
        store256(d + n - 32, v);
        store256(d + n - 64, v);
        store256(d + n - 96, v);
        store256(d + n - 128, v);
    } else {
        return str_table.fill[size_class(n)](d, c, n);
    }

    return dst;
}

static inline int pair_differs(const u8 *a, const u8 *b, size_t o1, size_t o2, int *result) {
    __m256i e0 = _mm256_cmpeq_epi8(load256(a + o1), load256(b + o1));
    __m256i e1 = _mm256_cmpeq_epi8(load256(a + o2), load256(b + o2));

    if (mask256(_mm256_and_si256(e0, e1)) == 0xffffffffu) {
        return 0;
    }

    unsigned m = mask256(e0) ^ 0xffffffffu;
    *result = m ? byte_diff(a, b, o1 + ctz(m)) : byte_diff(a, b, o2 + ctz(mask256(e1) ^ 0xffffffffu));
    return 1;
}

int cmp_loop_avx2(const u8 *a, const u8 *b, size_t n) {
    int result;
    size_t i = 64 - ((uintptr_t)(a + 64) & 31);

    while (n - i > 128) {
        __m256i e0 = _mm256_cmpeq_epi8(load256a(a + i), load256(b + i)), e1 = _mm256_cmpeq_epi8(load256a(a + i + 32), load256(b + i + 32));
        __m256i e2 = _mm256_cmpeq_epi8(load256a(a + i + 64), load256(b + i + 64)), e3 = _mm256_cmpeq_epi8(load256a(a + i + 96), load256(b + i + 96));
        unsigned m = mask256(_mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3))) + 1;

        if (m) {
            unsigned m0 = mask256(e0) + 1;

            if (m0) {
                return byte_diff(a, b, i + ctz(m0));
            }

            m0 = mask256(e1) + 1;

            if (m0) {
                return byte_diff(a, b, i + 32 + ctz(m0));
            }

            m0 = mask256(e2) + 1;

            if (m0) {
                return byte_diff(a, b, i + 64 + ctz(m0));
            }

            return byte_diff(a, b, i + 96 + ctz(m));
        }

        i += 128;
    }

    if (n - i > 64 && pair_differs(a, b, i, i + 32, &result)) {
        return result;
    }

    if (pair_differs(a, b, n - 64, n - 32, &result)) {
        return result;
    }

    return 0;
}

int memcmp_avx2(const void *pa, const void *pb, size_t n) {
    const u8 *a = (const u8 *)pa, *b = (const u8 *)pb;

    if (n - 1 < 32) {
        if (__builtin_expect(both_in_page(a, b, 32), 1)) {
            return memcmp_answer(a, b, ~mask256(_mm256_cmpeq_epi8(load256(a), load256(b))), n);
        }

        return n <= 16 ? memcmp_le16(a, b, n) : memcmp_17_32(a, b, n);
    }

    if (n > 32) {
        uint64_t lo = (uint32_t)~mask256(_mm256_cmpeq_epi8(load256(a), load256(b)));

        if (n <= 64) {
            lo |= (uint64_t)(uint32_t)~mask256(_mm256_cmpeq_epi8(load256(a + n - 32), load256(b + n - 32))) << (n - 32);
            return memcmp_answer(a, b, lo, n);
        }

        lo |= (uint64_t)(uint32_t)~mask256(_mm256_cmpeq_epi8(load256(a + 32), load256(b + 32))) << 32;

        if (n <= 128) {
            uint64_t hi = (uint32_t)~mask256(_mm256_cmpeq_epi8(load256(a + n - 64), load256(b + n - 64))) |
                          (uint64_t)(uint32_t)~mask256(_mm256_cmpeq_epi8(load256(a + n - 32), load256(b + n - 32))) << 32;
            return memcmp_answer2(a, b, lo, hi, n);
        }

        if (lo) {
            return byte_diff(a, b, (size_t)__builtin_ctzll(lo));
        }

        return str_table.cmp[size_class(n)](a, b, n);
    }

    return 0;
}

static inline __m256i same_and_nonzero(__m256i x, __m256i y) {
    return _mm256_andnot_si256(eq_zero(x), _mm256_cmpeq_epi8(x, y));
}

static inline __m256i same_nonzero_value(__m256i x, __m256i y) {
    return _mm256_and_si256(x, _mm256_cmpeq_epi8(x, y));
}

int strcmp_tail_avx2(const u8 *a, const u8 *b) {
    int result;

    for (;;) {
        size_t left = page_left(a) < page_left(b) ? page_left(a) : page_left(b);

        if (left >= 128) {
            size_t groups = left / 128;

            do {
                __m256i s0 = same_nonzero_value(load256(a), load256(b)), s1 = same_nonzero_value(load256(a + 32), load256(b + 32));
                __m256i s2 = same_nonzero_value(load256(a + 64), load256(b + 64)), s3 = same_nonzero_value(load256(a + 96), load256(b + 96));
                __asm__("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3));
                unsigned m = mask256(eq_zero(_mm256_min_epu8(_mm256_min_epu8(s0, s1), _mm256_min_epu8(s2, s3))));

                if (m) {
                    unsigned m0 = mask256(eq_zero(s0));

                    if (m0) {
                        return byte_diff(a, b, ctz(m0));
                    }

                    m0 = mask256(eq_zero(s1));

                    if (m0) {
                        return byte_diff(a, b, 32 + ctz(m0));
                    }

                    m0 = mask256(eq_zero(s2));

                    if (m0) {
                        return byte_diff(a, b, 64 + ctz(m0));
                    }

                    return byte_diff(a, b, 96 + ctz(m));
                }

                a += 128;
                b += 128;
            } while (--groups);
        } else if (both_have(a, b, 32)) {
            unsigned m = mask256(same_and_nonzero(load256(a), load256(b))) ^ 0xffffffffu;

            if (m) {
                return byte_diff(a, b, ctz(m));
            }

            a += 32;
            b += 32;
        } else if (strcmp_to_page_end(&a, &b, &result)) {
            return result;
        }
    }
}

int strcmp_avx2(const char *left, const char *right) {
    const u8 *a = (const u8 *)left, *b = (const u8 *)right;

    if (__builtin_expect(both_in_page(a, b, 32), 1)) {
        unsigned m = mask256(same_and_nonzero(load256(a), load256(b))) + 1;

        if (__builtin_expect(m != 0, 1)) {
            return byte_diff(a, b, ctz(m));
        }

        if (both_in_page(a, b, 128)) {
            m = mask256(same_and_nonzero(load256(a + 32), load256(b + 32))) + 1;

            if (m) {
                return byte_diff(a, b, 32 + ctz(m));
            }

            m = mask256(same_and_nonzero(load256(a + 64), load256(b + 64))) + 1;

            if (m) {
                return byte_diff(a, b, 64 + ctz(m));
            }

            m = mask256(same_and_nonzero(load256(a + 96), load256(b + 96))) + 1;

            if (m) {
                return byte_diff(a, b, 96 + ctz(m));
            }

            const u8 *next = align_down(a + 128, 32);
            b += next - a;
            a = next;
        } else {
            a += 32;
            b += 32;
        }
    } else {
        int result;

        if (strcmp_block16(&a, &b, &result)) {
            return result;
        }
    }

    return str_table.strcmp_tail(a, b);
}

void *strcpy_long_avx2(u8 *d, const u8 *s, const u8 *a) {
    if ((uintptr_t)a & 31) {
        unsigned m16 = zero_mask16(load16a(a));

        if (m16) {
            copy_small(d, s, (size_t)(a - s) + ctz(m16) + 1);
            RETURN_OPAQUE(d);
        }

        a += 16;
    }

    __m256i x = load256a(a);
    unsigned m = mask256(eq_zero(x));

    if (m) {
        size_t n = (size_t)(a - s) + ctz(m) + 1;

        if (n <= 32) {
            copy_small(d, s, n);
        } else {
            size_t off = 0;

            for (; off + 32 < n; off += 32) {
                store256(d + off, load256(s + off));
            }

            store256(d + n - 32, load256(s + n - 32));
        }

        RETURN_OPAQUE(d);
    }

    size_t off = 0;

    for (; off < (size_t)(a - s); off += 32) {
        store256(d + off, load256(s + off));
    }

    off = (size_t)(a - s);

    for (;;) {
        store256(d + off, x);
        a += 32;
        off += 32;

        if (!((uintptr_t)a & 127)) {
            break;
        }

        x = load256a(a);
        m = mask256(eq_zero(x));

        if (m) {
            goto last;
        }
    }

    __m256i x0 = load256a(a), x1 = load256a(a + 32), x2 = load256a(a + 64), x3 = load256a(a + 96);
    m = mask256(eq_zero(_mm256_min_epu8(_mm256_min_epu8(x0, x1), _mm256_min_epu8(x2, x3))));

    while (!m) {
        __m256i y0 = load256a(a + 128), y1 = load256a(a + 160), y2 = load256a(a + 192), y3 = load256a(a + 224);
        m = mask256(eq_zero(_mm256_min_epu8(_mm256_min_epu8(y0, y1), _mm256_min_epu8(y2, y3))));
        store256(d + off, x0);
        store256(d + off + 32, x1);
        store256(d + off + 64, x2);
        store256(d + off + 96, x3);
        a += 128;
        off += 128;

        if (m) {
            x0 = y0;
            x1 = y1;
            x2 = y2;
            x3 = y3;
            break;
        }

        x0 = load256a(a + 128);
        x1 = load256a(a + 160);
        x2 = load256a(a + 192);
        x3 = load256a(a + 224);
        m = mask256(eq_zero(_mm256_min_epu8(_mm256_min_epu8(x0, x1), _mm256_min_epu8(x2, x3))));
        store256(d + off, y0);
        store256(d + off + 32, y1);
        store256(d + off + 64, y2);
        store256(d + off + 96, y3);
        a += 128;
        off += 128;
    }

    {
        unsigned m0 = mask256(eq_zero(x0));

        if (m0) {
            m = m0;
            goto last;
        }

        store256(d + off, x0);
        a += 32;
        off += 32;
        m0 = mask256(eq_zero(x1));

        if (m0) {
            m = m0;
            goto last;
        }

        store256(d + off, x1);
        a += 32;
        off += 32;
        m0 = mask256(eq_zero(x2));

        if (m0) {
            m = m0;
            goto last;
        }

        store256(d + off, x2);
        a += 32;
        off += 32;
    }

last:;
    const u8 *nul = a + ctz(m);
    store256(d + (nul - s) - 31, load256(nul - 31));
    RETURN_OPAQUE(d);
}

static NOINLINE void *strcpy_long(u8 *d, const u8 *s, const u8 *a) {
    return str_table.strcpy_long(d, s, a);
}

ALWAYS_INLINE const u8 *strcpy_short(u8 *d, const u8 *s) {
    unsigned m;

    if (page_left(s) >= 32) {
        m = mask256(eq_zero(load256(s)));
    } else {
        m = mask256(eq_zero(load256a(align_down(s, 32)))) >> ((uintptr_t)s & 31);
    }

    if (m) {
        copy_small(d, s, ctz(m) + 1);
        return 0;
    }

    const u8 *a = align_down(s, 32) + 32;
    __m256i y = load256a(a);
    m = mask256(eq_zero(y));

    if (m) {
        size_t n = (size_t)(a - s) + ctz(m) + 1;

        if (n <= 32) {
            copy_small(d, s, n);
        } else {
            __m256i head = load256(s), tail = load256(s + n - 32);
            store256(d, head);
            store256(d + n - 32, tail);
        }

        return 0;
    }

    store256(d, load256(s));
    store256(d + (a - s), y);

    for (int k = 0; k < 2; k++) {
        a += 32;
        y = load256a(a);
        m = mask256(eq_zero(y));

        if (m) {
            size_t n = (size_t)(a - s) + ctz(m) + 1;
            store256(d + n - 32, load256(s + n - 32));
            return 0;
        }

        store256(d + (a - s), y);
    }

    return a + 32;
}

char *strcpy_avx2(char *dst, const char *src) {
    const u8 *a = strcpy_short((u8 *)dst, (const u8 *)src);

    if (a) {
        return strcpy_long((u8 *)dst, (const u8 *)src, a);
    }

    return dst;
}

static NOINLINE char *strcat_long(char *dst, const char *src) {
    str_strcpy(dst + str_strlen(dst), src);
    RETURN_OPAQUE(dst);
}

static NOINLINE char *strcat_copy(char *dst, u8 *e, const char *src, const u8 *a) {
    str_table.strcpy_long(e, (const u8 *)src, a);
    RETURN_OPAQUE(dst);
}

char *strcat_avx2(char *dst, const char *src) {
    const u8 *d = (const u8 *)dst;
    const u8 *a = align_down(d, 32);
    unsigned m = mask256(eq_zero(load256a(a))) >> ((uintptr_t)d & 31);
    u8 *e;

    if (m) {
        e = (u8 *)dst + ctz(m);
    } else {
        for (int k = 0; k < 3 && !m; k++) {
            a += 32;
            m = mask256(eq_zero(load256a(a)));
        }

        if (!m) {
            return strcat_long(dst, src);
        }

        e = (u8 *)dst + (a - d) + ctz(m);
    }

    const u8 *rest = strcpy_short(e, (const u8 *)src);

    if (rest) {
        return strcat_copy(dst, e, src, rest);
    }

    return dst;
}
