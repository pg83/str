#ifndef STR_COMMON_H
#define STR_COMMON_H
#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>

#define PAGE_SIZE 4096
#define PAGE_MASK (PAGE_SIZE - 1)

typedef unsigned char u8;

#define STR_CLASSES 64
static inline unsigned size_class(size_t n) {
    return 63u ^ (unsigned)__builtin_clzll(n - 1);
}

#define NOINLINE __attribute__((noinline))
#define UNCOVERABLE
#if defined(__has_builtin) && __has_builtin(__builtin_unpredictable)
#define UNPREDICTABLE(x) __builtin_unpredictable(x)
#else
#define UNPREDICTABLE(x) (x)
#endif
#define ALWAYS_INLINE static inline __attribute__((always_inline))
#ifdef __clang__
    #define NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
    #define NO_UNROLL _Pragma("GCC unroll 1")
#endif

struct str_table {
    void *(*memcpy)(void *, const void *, size_t);
    void *(*memmove)(void *, const void *, size_t);
    void *(*memset)(void *, int, size_t);
    int (*memcmp)(const void *, const void *, size_t);
    size_t (*strlen)(const char *);
    char *(*strcpy)(char *, const char *);
    char *(*strcat)(char *, const char *);
    int (*strcmp)(const char *, const char *);
    size_t (*strspn)(const char *, const char *);
    size_t (*strcspn)(const char *, const char *);
    void *(*memchr)(const void *, int, size_t);
    size_t (*strnlen)(const char *, size_t);
    size_t (*strlen_tail)(const u8 *a, const u8 *s);
    int (*strcmp_tail)(const u8 *a, const u8 *b);
    void *(*strcpy_long)(u8 *d, const u8 *s, const u8 *a);
    size_t (*strnlen_large)(const u8 *s, const u8 *from, size_t n);
    size_t (*strspn_1)(const u8 *from, const u8 *s, u8 c);
    size_t (*strspn_2)(const u8 *from, const u8 *s, u8 c0, u8 c1);
    size_t (*strcspn_1)(const u8 *from, const u8 *s, u8 c);
    size_t (*strcspn_2)(const u8 *from, const u8 *s, u8 c0, u8 c1);
    void *(*copy_no[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_of[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_ob[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*fill[STR_CLASSES])(u8 *d, int c, size_t n);
    int (*cmp[STR_CLASSES])(const u8 *a, const u8 *b, size_t n);
    void *(*chr[STR_CLASSES])(const u8 *s, u8 c, size_t n);
    size_t scan_tables;
    size_t fill_probe;
    size_t copy_probe;
};

extern struct str_table str_table;

void *str_memcpy(void *, const void *, size_t);
void *str_memmove(void *, const void *, size_t);
void *str_memset(void *, int, size_t);
int str_memcmp(const void *, const void *, size_t);
size_t str_strlen(const char *);
char *str_strcpy(char *, const char *);
char *str_strcat(char *, const char *);
int str_strcmp(const char *, const char *);
size_t str_strspn(const char *, const char *);
size_t str_strcspn(const char *, const char *);
void *str_memchr(const void *, int, size_t);

int str_bcmp(const void *, const void *, size_t);
void str_bcopy(const void *, void *, size_t);
void str_bzero(void *, size_t);
void str_explicit_bzero(void *, size_t);
void *str_mempcpy(void *, const void *, size_t);
size_t str_strnlen(const char *, size_t);
char *str_strncat(char *, const char *, size_t);
size_t str_strlcpy(char *, const char *, size_t);
size_t str_strlcat(char *, const char *, size_t);
char *str_strpbrk(const char *, const char *);
char *str_strsep(char **, const char *);
char *str_strtok_r(char *, const char *, char **);
char *str_strtok(char *, const char *);
void *str_memmem(const void *, size_t, const void *, size_t);
char *str_strstr(const char *, const char *);

void *memcpy_sse2(void *, const void *, size_t);
void *memmove_sse2(void *, const void *, size_t);
void *memset_sse2(void *, int, size_t);
int memcmp_sse2(const void *, const void *, size_t);
size_t strlen_sse2(const char *);
char *strcpy_sse2(char *, const char *);
char *strcat_sse2(char *, const char *);
int strcmp_sse2(const char *, const char *);
size_t strspn_sse2(const char *, const char *);
size_t strcspn_sse2(const char *, const char *);
void *memchr_sse2(const void *, int, size_t);
size_t strnlen_sse2(const char *, size_t);
size_t strnlen_large_sse2(const u8 *s, const u8 *from, size_t n);
size_t strlen_tail_sse2(const u8 *a, const u8 *s);
int strcmp_tail_sse2(const u8 *a, const u8 *b);
void *strcpy_long_sse2(u8 *d, const u8 *s, const u8 *a);
size_t strspn_table_sse2(const u8 *s, const u8 *set);
size_t strcspn_table_sse2(const u8 *s, const u8 *set);
size_t strspn_1_sse2(const u8 *from, const u8 *s, u8 c);
size_t strspn_2_sse2(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strcspn_1_sse2(const u8 *from, const u8 *s, u8 c);
size_t strcspn_2_sse2(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strspn_sse42(const char *, const char *);
size_t strcspn_sse42(const char *, const char *);
size_t strcspn_sse42_flags(const char *, const char *);
void *memcpy_avx2(void *, const void *, size_t);
void *memmove_avx2(void *, const void *, size_t);
void *memset_avx2(void *, int, size_t);
int memcmp_avx2(const void *, const void *, size_t);
size_t strlen_avx2(const char *);
char *strcpy_avx2(char *, const char *);
char *strcat_avx2(char *, const char *);
int strcmp_avx2(const char *, const char *);
size_t strspn_avx2(const char *, const char *);
size_t strcspn_avx2(const char *, const char *);
size_t strcspn_avx2_flags(const char *, const char *);
size_t strspn_1_avx2(const u8 *from, const u8 *s, u8 c);
size_t strspn_2_avx2(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strcspn_1_avx2(const u8 *from, const u8 *s, u8 c);
size_t strcspn_2_avx2(const u8 *from, const u8 *s, u8 c0, u8 c1);
void *memchr_avx2(const void *, int, size_t);
size_t strnlen_avx2(const char *, size_t);
size_t strnlen_large_avx2(const u8 *s, const u8 *from, size_t n);
size_t strlen_tail_avx2(const u8 *a, const u8 *s);
int strcmp_tail_avx2(const u8 *a, const u8 *b);
void *strcpy_long_avx2(u8 *d, const u8 *s, const u8 *a);
char *strcpy_evex(char *, const char *);
char *strcat_evex(char *, const char *);
int strcmp_evex(const char *, const char *);
int strcmp_tail_evex(const u8 *a, const u8 *b);
void *memchr_evex(const void *, int, size_t);
void *memcpy_evex512(void *, const void *, size_t);
void *memmove_evex512(void *, const void *, size_t);
void *memset_evex512(void *, int, size_t);
int memcmp_evex512(const void *, const void *, size_t);
size_t strlen_evex512(const char *);
void *memchr_evex512(const void *, int, size_t);
size_t strnlen_evex512(const char *, size_t);
size_t strlen_tail_evex512(const u8 *a, const u8 *s);
int strcmp_tail_evex512(const u8 *a, const u8 *b);
void *strcpy_long_evex512(u8 *d, const u8 *s, const u8 *a);
#define STR_COPY_NO(name, from, to) void *name(u8 *d, const u8 *s, size_t n);
#define STR_COPY_OF(name, from, to) void *name(u8 *d, const u8 *s, size_t n);
#define STR_COPY_OB(name, from, to) void *name(u8 *d, const u8 *s, size_t n);
#define STR_FILL(name, from, to) void *name(u8 *d, int c, size_t n);
#define STR_CMP(name, from, to) int name(const u8 *a, const u8 *b, size_t n);
#define STR_CHR(name, from, to) void *name(const u8 *s, u8 c, size_t n);
STR_COPY_NO(copy_no_128_sse2, 6, 6)
STR_COPY_NO(copy_no_loop_sse2, 7, 63)
STR_COPY_NO(copy_no_rep, 7, 63)
STR_COPY_NO(copy_no_nt_sse2, 8, 63)
STR_COPY_NO(copy_no_128_avx2, 6, 6)
STR_COPY_NO(copy_no_256_avx2, 7, 7)
STR_COPY_NO(copy_no_loop_avx2, 8, 63)
STR_COPY_NO(copy_no_nt_avx2, 8, 63)
STR_COPY_NO(copy_no_probe_avx2, 8, 63)
STR_COPY_NO(copy_no_128_evex512, 6, 6)
STR_COPY_NO(copy_no_256_evex512, 7, 7)
STR_COPY_NO(copy_no_512_evex512, 8, 8)
STR_COPY_NO(copy_no_loop_evex512, 9, 63)
STR_COPY_OF(copy_of_128_sse2, 6, 6)
STR_COPY_OF(copy_of_loop_sse2, 7, 63)
STR_COPY_OF(copy_of_rep, 7, 63)
STR_COPY_OF(copy_of_128_avx2, 6, 6)
STR_COPY_OF(copy_of_256_avx2, 7, 7)
STR_COPY_OF(copy_of_loop_avx2, 8, 63)
STR_COPY_OF(copy_of_128_evex512, 6, 6)
STR_COPY_OF(copy_of_256_evex512, 7, 7)
STR_COPY_OF(copy_of_512_evex512, 8, 8)
STR_COPY_OF(copy_of_loop_evex512, 9, 63)
STR_COPY_OB(copy_ob_128_sse2, 6, 6)
STR_COPY_OB(copy_ob_loop_sse2, 7, 63)
STR_COPY_OB(copy_ob_128_avx2, 6, 6)
STR_COPY_OB(copy_ob_256_avx2, 7, 7)
STR_COPY_OB(copy_ob_loop_avx2, 8, 63)
STR_COPY_OB(copy_ob_128_evex512, 6, 6)
STR_COPY_OB(copy_ob_256_evex512, 7, 7)
STR_COPY_OB(copy_ob_512_evex512, 8, 8)
STR_COPY_OB(copy_ob_loop_evex512, 9, 63)
STR_FILL(fill_loop_sse2, 7, 63)
STR_FILL(fill_rep, 7, 63)
STR_FILL(fill_nt_sse2, 8, 63)
STR_FILL(fill_256_avx2, 7, 7)
STR_FILL(fill_loop_avx2, 7, 63)
STR_FILL(fill_nt_avx2, 8, 63)
STR_FILL(fill_probe_avx2, 8, 63)
STR_FILL(fill_256_evex512, 7, 7)
STR_FILL(fill_loop_evex512, 8, 63)
STR_CMP(cmp_loop_sse2, 7, 63)
STR_CMP(cmp_loop_avx2, 7, 63)
STR_CMP(cmp_loop_evex, 7, 63)
STR_CMP(cmp_loop_evex512, 7, 63)
STR_CHR(chr_loop_sse2, 4, 63)
STR_CHR(chr_loop_avx2, 4, 63)
STR_CHR(chr_loop_evex, 4, 63)
STR_CHR(chr_loop_evex512, 4, 63)
static inline size_t page_left(const void *p) {
    return PAGE_SIZE - ((uintptr_t)p & PAGE_MASK);
}

static inline const u8 *align_down(const void *p, size_t a) {
    return (const u8 *)((uintptr_t)p & ~(uintptr_t)(a - 1));
}

static inline int both_in_page(const void *a, const void *b, size_t bytes) {
    return (((uintptr_t)a | (uintptr_t)b) & PAGE_MASK) <= PAGE_SIZE - bytes;
}

static inline int both_have(const void *a, const void *b, size_t bytes) {
    return page_left(a) >= bytes && page_left(b) >= bytes;
}

static inline __m128i load16(const void *p) {
    return _mm_loadu_si128((const __m128i *)p);
}

static inline __m128i load16a(const void *p) {
    return _mm_load_si128((const __m128i *)p);
}

static inline void store16(void *p, __m128i v) {
    _mm_storeu_si128((__m128i *)p, v);
}

static inline void store16a(void *p, __m128i v) {
    _mm_store_si128((__m128i *)p, v);
}

static inline uint64_t load64(const void *p) {
    uint64_t v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

static inline void store64(void *p, uint64_t v) {
    __builtin_memcpy(p, &v, 8);
}

static inline uint32_t load32(const void *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

static inline void store32(void *p, uint32_t v) {
    __builtin_memcpy(p, &v, 4);
}

static inline uint16_t load16b(const void *p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

static inline void store16b(void *p, uint16_t v) {
    __builtin_memcpy(p, &v, 2);
}

static inline unsigned mask16(__m128i v) {
    return (unsigned)_mm_movemask_epi8(v);
}

static inline unsigned zero_mask16(__m128i v) {
    return mask16(_mm_cmpeq_epi8(v, _mm_setzero_si128()));
}

static inline unsigned eq_mask16(__m128i a, __m128i b) {
    return mask16(_mm_cmpeq_epi8(a, b));
}

static inline unsigned ne_mask16(__m128i a, __m128i b) {
    return eq_mask16(a, b) ^ 0xffffu;
}

static inline unsigned diff_or_zero_mask16(__m128i a, __m128i b) {
    return ne_mask16(a, b) | zero_mask16(a);
}

static inline __m128i splat16(int c) {
    return _mm_set1_epi8((char)c);
}

static inline unsigned ctz(unsigned m) {
    return UNCOVERABLE (unsigned)__builtin_ctz(m);
}

static inline int byte_diff(const u8 *a, const u8 *b, size_t i) {
    return (int)a[i] - (int)b[i];
}

static inline int memcmp_answer(const u8 *a, const u8 *b, uint64_t m, size_t n) {
    return byte_diff(a, b, (size_t)__builtin_ctzll(m | 1ull << (n - 1)));
}

static inline int memcmp_answer2(const u8 *a, const u8 *b, uint64_t lo, uint64_t hi, size_t n) {
    size_t lo_i = (size_t)__builtin_ctzll(lo | 1ull << 63), hi_i = n - 64 + (size_t)__builtin_ctzll(hi | 1ull << 63);
    return byte_diff(a, b, UNPREDICTABLE(lo != 0) ? lo_i : hi_i);
}

static inline void rep_movsb(u8 *d, const u8 *s, size_t n) {
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
}

static inline void rep_stosb(u8 *d, int c, size_t n) {
    __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory");
}

#define RETURN_OPAQUE(p) do { void *r_ = (p); __asm__("" : "+r"(r_)); return r_; } while (0)

static inline int overlap_back(const void *d, const void *s, size_t n) {
    return (uintptr_t)d - (uintptr_t)s < n;
}

static inline int overlap_forth(const void *d, const void *s, size_t n) {
    return (uintptr_t)s - (uintptr_t)d < n;
}

static inline void copy_small(u8 *d, const u8 *s, size_t n) {
    if (__builtin_expect(n < 2, 0)) {
        if (n) {
            d[0] = s[0];
        }
    } else if (__builtin_expect(n < 4, 0)) {
        uint16_t x = load16b(s);
        u8 y = s[n - 1];
        store16b(d, x);
        d[n - 1] = y;
    } else if (__builtin_expect(n < 8, 0)) {
        uint32_t x = load32(s), y = load32(s + n - 4);
        store32(d, x);
        store32(d + n - 4, y);
    } else if (__builtin_expect(n < 16, 0)) {
        uint64_t x = load64(s), y = load64(s + n - 8);
        store64(d, x);
        store64(d + n - 8, y);
    } else {
        __m128i x = load16(s), y = load16(s + n - 16);
        store16(d, x);
        store16(d + n - 16, y);
    }
}

static inline void copy_33_64(u8 *d, const u8 *s, size_t n) {
    __m128i x0 = load16(s), x1 = load16(s + 16), x2 = load16(s + n - 32), x3 = load16(s + n - 16);
    store16(d, x0);
    store16(d + 16, x1);
    store16(d + n - 32, x2);
    store16(d + n - 16, x3);
}

static inline void fill_small(u8 *d, __m128i v, int c, size_t n) {
    if (__builtin_expect(n < 2, 0)) {
        if (n) {
            d[0] = (u8)c;
        }
    } else if (__builtin_expect(n < 4, 0)) {
        d[0] = (u8)c;
        d[1] = (u8)c;
        d[n - 1] = (u8)c;
    } else if (__builtin_expect(n < 8, 0)) {
        _mm_storeu_si32(d, v);
        _mm_storeu_si32(d + n - 4, v);
    } else if (__builtin_expect(n < 16, 0)) {
        _mm_storel_epi64((__m128i *)d, v);
        _mm_storel_epi64((__m128i *)(d + n - 8), v);
    } else {
        store16(d, v);
        store16(d + n - 16, v);
    }
}

static inline void fill_33_64(u8 *d, __m128i v, size_t n) {
    store16(d, v);
    store16(d + 16, v);
    store16(d + n - 32, v);
    store16(d + n - 16, v);
}

static inline int memcmp_le16(const u8 *a, const u8 *b, size_t n) {
    if (both_in_page(a, b, 16)) {
        return memcmp_answer(a, b, ne_mask16(load16(a), load16(b)), n);
    }

    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return byte_diff(a, b, i);
        }
    }

    return 0;
}

static inline int memcmp_17_32(const u8 *a, const u8 *b, size_t n) {
    uint64_t m = ne_mask16(load16(a), load16(b)) | (uint64_t)ne_mask16(load16(a + n - 16), load16(b + n - 16)) << (n - 16);
    return memcmp_answer(a, b, m, n);
}

static inline int memcmp_33_64(const u8 *a, const u8 *b, size_t n) {
    uint64_t m = ne_mask16(load16(a), load16(b)) | (uint64_t)ne_mask16(load16(a + 16), load16(b + 16)) << 16 |
                 (uint64_t)ne_mask16(load16(a + n - 32), load16(b + n - 32)) << (n - 32) |
                 (uint64_t)ne_mask16(load16(a + n - 16), load16(b + n - 16)) << (n - 16);
    return memcmp_answer(a, b, m, n);
}

static inline int strcmp_block16(const u8 **pa, const u8 **pb, int *result) {
    const u8 *a = *pa, *b = *pb;

    if (!both_in_page(a, b, 16)) {
        return 0;
    }

    unsigned m = diff_or_zero_mask16(load16(a), load16(b));

    if (m) {
        *result = byte_diff(a, b, ctz(m));
        return 1;
    }

    *pa = a + 16;
    *pb = b + 16;
    return 0;
}

static inline int strcmp_to_page_end(const u8 **pa, const u8 **pb, int *result) {
    const u8 *a = *pa, *b = *pb;
    size_t n = page_left(a), k = page_left(b);

    if (n > k) {
        n = k;
    }

    size_t i = 0;

    for (; i + 8 <= n; i += 8) {
        uint64_t x = load64(a + i), y = load64(b + i);
        uint64_t stop = ((x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull) | (x ^ y);

        if (stop) {
            size_t j = UNCOVERABLE i + (size_t)__builtin_ctzll(stop) / 8;
            *result = byte_diff(a, b, j);
            return 1;
        }
    }

    for (; i < n; i++) {
        if (a[i] != b[i]) {
            *result = byte_diff(a, b, i);
            return 1;
        }

        if (!a[i]) {
            *result = 0;
            return 1;
        }
    }

    *pa = a + n;
    *pb = b + n;
    return 0;
}

static inline size_t strlen_prefix64(const u8 *s, const u8 **next) {
    const u8 *a = align_down(s, 16);
    unsigned m = zero_mask16(load16a(a)) >> ((uintptr_t)s & 15);

    if (m) {
        return ctz(m);
    }

    for (int k = 1; k < 4; k++) {
        a += 16;
        m = zero_mask16(load16a(a));

        if (m) {
            return (size_t)(a - s) + ctz(m);
        }
    }

    *next = a + 16;
    return SIZE_MAX;
}

static inline void *strcpy_long16(u8 *d, const u8 *s) {
    const u8 *a = align_down(s, 16) + 16;
    __m128i next = load16a(a);
    unsigned m = zero_mask16(next);

    if (m) {
        copy_small(d, s, (size_t)(a - s) + ctz(m) + 1);
        RETURN_OPAQUE(d);
    }

    store16(d, load16(s));
    size_t off = (size_t)(a - s);

    for (;;) {
        __m128i block = next;
        a += 16;
        next = load16a(a);
        m = zero_mask16(next);
        store16(d + off, block);
        off += 16;

        if (m) {
            break;
        }
    }

    const u8 *nul = a + ctz(m);
    store16(d + (nul - s) - 15, load16(nul - 15));
    RETURN_OPAQUE(d);
}

#endif
