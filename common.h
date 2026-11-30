/*
 * common.h: shared helpers and short paths for the string library.
 *
 * Included by every implementation file. Everything here is SSE2 and compiles
 * under each file's own -march, so the same short path is emitted once per file.
 *
 * Memory safety rules, every function obeys them:
 *   - the page size is 4096 B; an aligned 16- or 32-byte load never crosses
 *     a page, so it may be issued whenever its first byte is readable;
 *   - an unaligned load is issued only after checking that it stays inside
 *     the page, or when it lies entirely inside [p, p+n);
 *   - groups of aligned loads are issued only when the whole group lies in
 *     one page (a 128-byte aligned group always does);
 *   - reads may extend past a NUL but never past the page that holds it;
 *   - stores never touch bytes outside [dst, dst+n).
 */
#ifndef STR_COMMON_H
#define STR_COMMON_H
#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>

#define PAGE_SIZE 4096
#define PAGE_MASK (PAGE_SIZE - 1)

typedef unsigned char u8;

/* A copy's and a fill's kernel is taken by the length's class: class k is 2^k < n <= 2^(k+1), so 128, 256 and
   4096 are the tops of their classes (a kernel for "up to 128" takes exactly 128 with nothing spare). The entries
   settle n <= 64 themselves (a fill's up to 128 or 256): the classes are used from 6, the slots below them null. */
#define STR_CLASSES 64
static inline unsigned size_class(size_t n) { return 63u ^ (unsigned)__builtin_clzll(n - 1); } /* n > 1: its bsr */

#define NOINLINE __attribute__((noinline))
/* A condition the branch predictor cannot learn: a select (cmov), not a branch. */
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

/* The one table of primitives: the public functions and the kernels they hand
   the long cases to. Every implementation does its own hot path and reaches
   any other primitive only through the str_* entry points below, which jump
   through this table, so dispatch.c can fill the
   slots from cpuid with any mix: a 64-byte first block can continue in a
   64-byte tail on one machine and in a 32-byte one on another.
   A copy and a fill are keyed by the length at the first level: the entry
   settles the short ones and jumps through copy[size_class(n)] or
   fill[size_class(n)], one kernel a class and each kernel one method (a loop
   of a width, rep movsb, the stores around the caches), so where a method
   takes over from another is which class holds which kernel, a host's own. */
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
    /* kernels; the contracts every implementation keeps: */
    int (*memcmp_large)(const u8 *a, const u8 *b, size_t n);   /* n > 128, the first 64 bytes equal */
    size_t (*strlen_tail)(const u8 *a, const u8 *s);           /* a 16-aligned, s < a, no NUL in [s, a) */
    int (*strcmp_tail)(const u8 *a, const u8 *b);              /* any pointers */
    void *(*strcpy_long)(u8 *d, const u8 *s, const u8 *a);     /* no NUL in [s, a), a 16-aligned, past s by 1..128, by 16 at most unless 32-aligned */
    void *(*memchr_large)(const u8 *s, u8 c, size_t n);        /* no match in [s, A), n > A - s, A = align_down(s, 16) + 32; aligned loads only (C11) */
    size_t (*strnlen_large)(const u8 *s, const u8 *from, size_t n); /* strnlen(s, n) with no NUL in [s, A), A = align_down(from, 16) + 32 > s, n > A - s; aligned loads only */
    void *(*copy_back)(u8 *d, const u8 *s, size_t n);          /* n > 128, s < d < s + n: from the end down; a class's kernel passes such a copy here */
    void *(*copy_nt)(u8 *d, const u8 *s, size_t n);            /* the stores around the caches: not called through these two slots, */
    void *(*fill_nt)(u8 *d, int c, size_t n);                  /* str_classes puts them into the classes the host's L3 gives them */
    /* by the length's class (STR_COPY and STR_FILL below have each kernel's classes) */
    void *(*copy[STR_CLASSES])(u8 *d, const u8 *s, size_t n);  /* 2^k < n <= 2^(k+1), k >= 6, any overlap */
    void *(*fill[STR_CLASSES])(u8 *d, int c, size_t n);        /* 2^k < n <= 2^(k+1), k >= 7 */
};

extern struct str_table str_table;

/* The sizes kernels decide by that are the host's, not the code's: str_select sets them with
   the table, the kernels read them on their large paths alone. (Where a copy's or a fill's method
   takes over is no size here: it is the table's classes.) */
struct str_params {
    size_t scan_tables;   /* strspn_avx2 and strcspn_avx2, a set of up to 16 bytes: pcmpistri over this much of the
                             text (its whole 16-byte blocks), the shuffle scan's tables past it (for a set of one
                             byte the compare with the byte) */
};

extern struct str_params str_params;

/* What dispatch.c tells of a host, the facts, as bits of str_host(): a kind of machine is a set
   of them. STR_ZMM: 512-bit registers cost nothing extra. STR_AMD: the vendor is AMD (cpuid's
   AuthenticAMD), whose rep movsb and rep stosb are not Intel's: glibc keeps both off there (its
   BZ #30994), and the fleet's AMDs and Intels of the same features want different thresholds. */
enum { STR_SSE42 = 1, STR_AVX2 = 2, STR_AVX512 = 4, STR_ZMM = 8, STR_ERMS = 16, STR_AMD = 32 };
unsigned str_host(void);
/* The decisions are pure functions of a cpuid snapshot, so that the test can
   make them for any host on the one it runs on. */
struct str_cpuid {
    unsigned max_leaf;                             /* cpuid(0).eax */
    unsigned vendor_ebx, vendor_edx, vendor_ecx;   /* cpuid(0) */
    unsigned eax1, ecx1;                           /* cpuid(1) */
    unsigned ebx7;                                 /* cpuid(7, 0) */
    unsigned ecx81;                                /* cpuid(0x80000001) */
    unsigned xcr0;                                 /* xgetbv(0), 0 without OSXSAVE */
    unsigned l3_kib;                               /* the L3 the core shares, KiB (cpuid 4; AMD's 0x80000006): 0 unknown */
    unsigned translated;                           /* 1 under Apple's Rosetta 2: the brand string (cpuid 0x80000002) "VirtualApple" */
};

void str_cpuid_read(struct str_cpuid *c);
unsigned str_host_of(const struct str_cpuid *c);
const struct str_config *str_choose_for(unsigned host);
/* The configurations dispatch.c chooses from: a name, the facts its code executes on, its table; the
   test runs every one whose needs the host meets. */
struct str_config {
    const char *name;
    unsigned needs;
    struct str_table table;
    struct str_params params;         /* the thresholds made with the table (dev/rules.py): never is SIZE_MAX */
    /* the stores around the caches (the table's copy_nt and fill_nt): the share of the host's L3, in 256ths, a
       copy or a fill starts them from (0: never). Which class that is depends on the host: str_select has its L3
       and puts the kernels into the classes from there on (str_classes) */
    unsigned copy_nt_l3, fill_nt_l3;
};

extern const struct str_config str_configs[];
extern const unsigned str_nconfigs;
/* A kind of machine: the facts dispatch tells of it (str_host_of's bits) and the configuration the
   build made for the fleet's machines of that kind (dev/rules.py), an index into str_configs. Every
   kind the fleet has a machine of is here, the one of no facts first; nothing of the list is typed. */
struct str_kind {
    unsigned facts;
    unsigned config;
};

extern const struct str_kind str_kinds[];
extern const unsigned str_nkinds;
/* Every implementation the configurations were chosen from, a row a unit's (needs: what its code
   executes on), a slot it has none for null: the test runs each, whichever the tables took. */
extern const struct str_config str_candidates[];
extern const unsigned str_ncandidates;
/* The host's choice, a pure function of its snapshot: the configuration of its kind (the entries
   laid out for it) and that configuration's thresholds. */
void str_select(const struct str_cpuid *c, struct str_config *out, struct str_params *params);
/* A configuration's classes for a host whose L3 is l3_kib (0: unknown): the stores around the caches in the classes
   that begin at its share of that L3 or past it, and at 1 MiB or past it (below that nothing measured them) */
void str_classes(struct str_config *config, unsigned l3_kib);
/* The L3's size in KiB from what cpuid says of the caches (str_cpuid_read's l3_kib; dispatch.c) */
unsigned str_l3_kib(const struct str_cpuid *c, unsigned ext_max, unsigned edx86, const unsigned *leaf4, const unsigned *leaf1d);
const struct str_config *str_choose(void);   /* this host's choice, str_select's */
void str_dispatch(void);                     /* str_table and str_params the host's */

/* The entry points of the public functions: each jumps through its slot of the
   table. Implementations call the public functions through these (a
   configuration's copy of an entry calls its own configuration's copies
   directly, dev/opt/library.py) and a kernel through its slot,
   str_table.strlen_tail(...): the kernels have no entry points (one more jump
   in front of the slot's cost Broadwell's strcmp and Skylake-SP's strlen 1%). */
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

/* derived.c: the functions made of the entry points above */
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

/* sse2.c: every primitive, the baseline the table starts as */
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
void *memchr_large_sse2(const u8 *s, u8 c, size_t n);
size_t strnlen_sse2(const char *, size_t);
size_t strnlen_large_sse2(const u8 *s, const u8 *from, size_t n);
int memcmp_large_sse2(const u8 *a, const u8 *b, size_t n);
size_t strlen_tail_sse2(const u8 *a, const u8 *s);
int strcmp_tail_sse2(const u8 *a, const u8 *b);
void *strcpy_long_sse2(u8 *d, const u8 *s, const u8 *a);
void *copy_back_sse2(u8 *d, const u8 *s, size_t n);
size_t strspn_table_sse2(const u8 *s, const u8 *set);
size_t strcspn_table_sse2(const u8 *s, const u8 *set);
size_t find_byte_or_nul_sse2(const u8 *s, u8 c);
size_t skip_byte_sse2(const u8 *s, u8 c);
/* sse42.c */
size_t strspn_sse42(const char *, const char *);
size_t strcspn_sse42(const char *, const char *);
/* avx2.c */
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
void *memchr_avx2(const void *, int, size_t);
void *memchr_large_avx2(const u8 *s, u8 c, size_t n);
size_t strnlen_avx2(const char *, size_t);
size_t strnlen_large_avx2(const u8 *s, const u8 *from, size_t n);
int memcmp_large_avx2(const u8 *a, const u8 *b, size_t n);
size_t strlen_tail_avx2(const u8 *a, const u8 *s);
int strcmp_tail_avx2(const u8 *a, const u8 *b);
void *strcpy_long_avx2(u8 *d, const u8 *s, const u8 *a);
void *copy_back_avx2(u8 *d, const u8 *s, size_t n);
/* evex.c: AVX-512 with 256-bit registers */
char *strcpy_evex(char *, const char *);
char *strcat_evex(char *, const char *);
int strcmp_evex(const char *, const char *);
int strcmp_tail_evex(const u8 *a, const u8 *b);
void *memchr_evex(const void *, int, size_t);
/* evex512.c: AVX-512 with 512-bit registers */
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
/* The class kernels, each one method. STR_COPY(unit, name, method, from, to) declares a copy's kernel, the unit whose
   code it is, its method and the classes it may hold (its contract: 2^from < n, any overlap, a backward one passed
   on through str_table.copy_back); STR_FILL a fill's. dev/rules.py reads the list as it reads the slots'
   implementations, and fills each configuration's classes from it by what the fleet measured.
   ends: the vectors of the class from both ends, no loop. loop: the unit's aligned loop. rep: rep movsb and rep
   stosb. nt: the stores around the caches (the lines written without being read first, and not kept), an sfence
   after them. mid: the ends of the unit's first classes and its loop in one kernel, a compare of the length
   between them: one target for the entry's jump whatever the class, where the classes' own kernels are one
   each (the jump goes where the last call's class went, and a program's lengths do not come in classes). */
#define STR_COPY(unit, name, method, from, to) void *name(u8 *d, const u8 *s, size_t n);
#define STR_FILL(unit, name, method, from, to) void *name(u8 *d, int c, size_t n);
STR_COPY(sse2, copy_mid_sse2, mid, 6, 63)
STR_COPY(sse2, copy_128_sse2, ends, 6, 6)
STR_COPY(sse2, copy_loop_sse2, loop, 7, 63)
STR_COPY(sse2, copy_rep, rep, 7, 63)
STR_COPY(sse2, copy_nt_sse2, nt, 8, 63)
STR_COPY(avx2, copy_mid_avx2, mid, 6, 63)
STR_COPY(avx2, copy_128_avx2, ends, 6, 6)
STR_COPY(avx2, copy_256_avx2, ends, 7, 7)
STR_COPY(avx2, copy_loop_avx2, loop, 8, 63)
STR_COPY(avx2, copy_nt_avx2, nt, 8, 63)
STR_COPY(evex512, copy_128_evex512, ends, 6, 6)
STR_COPY(evex512, copy_256_evex512, ends, 7, 7)
STR_COPY(evex512, copy_loop_evex512, loop, 9, 63)
STR_FILL(sse2, fill_loop_sse2, loop, 7, 63)
STR_FILL(sse2, fill_rep, rep, 7, 63)
STR_FILL(sse2, fill_nt_sse2, nt, 8, 63)
STR_FILL(avx2, fill_256_avx2, ends, 7, 7)
STR_FILL(avx2, fill_loop_avx2, loop, 7, 63)
STR_FILL(avx2, fill_nt_avx2, nt, 8, 63)
STR_FILL(evex512, fill_256_evex512, ends, 7, 7)
STR_FILL(evex512, fill_loop_evex512, loop, 8, 63)
/* The same list for the tests and the lab, a row a kernel (configs.inc): its method, the facts its unit's code
   executes on, its classes, and the function, a copy's or a fill's. */
struct str_kernel {
    const char *name, *method;
    unsigned needs, from, to;
    void *(*copy)(u8 *d, const u8 *s, size_t n);
    void *(*fill)(u8 *d, int c, size_t n);
};

extern const struct str_kernel str_kernels[];
extern const unsigned str_nkernels;

/* -------------------------------------------------------------- basics */

static inline size_t page_left(const void *p) {
    return PAGE_SIZE - ((uintptr_t)p & PAGE_MASK);
}

static inline const u8 *align_down(const void *p, size_t a) {
    return (const u8 *)((uintptr_t)p & ~(uintptr_t)(a - 1));
}

/* True when `bytes` bytes from both a and b stay inside their pages.
   Conservative: the OR can exceed the limit when each offset alone passes
   (a at 0x7c0 and b at 0x800, say). Fine for an entry's first block, whose
   fallback is a few bytes; a tail that compares byte by byte to the nearer
   page end on a miss must use the exact test, or that walk can be 2 KiB. */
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

/* Bit i set when a[i] != b[i] or a[i] == 0. */
static inline unsigned diff_or_zero_mask16(__m128i a, __m128i b) {
    return ne_mask16(a, b) | zero_mask16(a);
}

static inline __m128i splat16(int c) {
    return _mm_set1_epi8((char)c);
}

static inline unsigned ctz(unsigned m) { return (unsigned)__builtin_ctz(m); } /* uncoverable: m != 0 by contract, the zero branch is the compiler's */
static inline int byte_diff(const u8 *a, const u8 *b, size_t i) {
    return (int)a[i] - (int)b[i];
}

/* memcmp's answer from the mask of the differing bytes of [0, n), 1 <= n <=
   64 (bit i: byte i differs; bits at n and beyond do not matter): the first
   difference, or byte n - 1 when there is none, which is equal then. No
   branch on the data: half the comparisons of a workload come out equal,
   and a branch on that is a coin toss (FreeBSD's memcmp does the same). */
static inline int memcmp_answer(const u8 *a, const u8 *b, uint64_t m, size_t n) {
    return byte_diff(a, b, (size_t)__builtin_ctzll(m | 1ull << (n - 1)));
}

/* 65..128 bytes: lo for bytes 0..63, hi for bytes n - 64..n - 1. */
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

static inline int overlap_backward(const u8 *d, const u8 *s, size_t n) {
    return d > s && d < s + n;
}

/* Hide "returns its argument" from the compiler: otherwise it reuses the
   argument after a call instead of the result, which costs a saved register
   and prevents the wrappers from tail-calling the kernels. */
#define RETURN_OPAQUE(p) do { void *r_ = (p); __asm__("" : "+r"(r_)); return r_; } while (0)

/* ------------------------------------------------------- short copy/fill */

/* n <= 32. Every load happens before every store, so overlap is fine. The
   size classes in rising order, each but 16..32 jumped to: one taken branch
   at most, where the descending tree took four for one byte. Broadwell, the
   calls of pizdos's programs (dev/lab/pizdos.py trace, ns a call): CPython's
   dict copies of 1 to 3 bytes 2.69 to 1.37 (glibc 1.98), djvu's single bytes
   3.44 to 2.50 (glibc 2.84); the classes from 8 bytes up pay three compares
   more, CPython's fannkuch, its copies of 8 to 32 bytes, 2.55 to 3.28. */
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

/* 33..64: all loads first, then all stores, overlap-safe. */
static inline void copy_33_64(u8 *d, const u8 *s, size_t n) {
    __m128i x0 = load16(s), x1 = load16(s + 16), x2 = load16(s + n - 32), x3 = load16(s + n - 16);
    store16(d, x0);
    store16(d + 16, x1);
    store16(d + n - 32, x2);
    store16(d + n - 16, x3);
}

/* n <= 32. The 8- and 4-byte stores go straight from the vector, 2..3
   bytes as three byte stores of c (glibc's): no move to a general register
   first. The classes in rising order as copy_small's: one taken branch at
   most, none for 16..32 (glibc's descending order with every class jumped
   to cost that one 1.27x in Broadwell's matrix and CPython's 16..32-byte
   fills 1.27x in pizdos's calls; this one, CPython's exceptions, 92% of
   them 16..32, 2.20 to 2.45 ns a call, glibc 2.51). */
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

/* 33..64. */
static inline void fill_33_64(u8 *d, __m128i v, size_t n) {
    store16(d, v);
    store16(d + 16, v);
    store16(d + n - 32, v);
    store16(d + n - 16, v);
}

/* --------------------------------------------------------- short compare */

/* 1 <= n <= 16 (the callers settle 0 before). A 16-byte load is taken only
   when both pointers have room in their pages; bit 16 bounds the search
   without a variable shift. */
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

/* 17..32: two overlapping blocks, their masks in one at their positions. */
static inline int memcmp_17_32(const u8 *a, const u8 *b, size_t n) {
    uint64_t m = ne_mask16(load16(a), load16(b)) | (uint64_t)ne_mask16(load16(a + n - 16), load16(b + n - 16)) << (n - 16);
    return memcmp_answer(a, b, m, n);
}

/* 33..64: four blocks, two from each end. */
static inline int memcmp_33_64(const u8 *a, const u8 *b, size_t n) {
    uint64_t m = ne_mask16(load16(a), load16(b)) | (uint64_t)ne_mask16(load16(a + 16), load16(b + 16)) << 16 |
                 (uint64_t)ne_mask16(load16(a + n - 32), load16(b + n - 32)) << (n - 32) |
                 (uint64_t)ne_mask16(load16(a + n - 16), load16(b + n - 16)) << (n - 16);
    return memcmp_answer(a, b, m, n);
}

/* First 16 bytes of strcmp when both strings have room in their pages.
   Returns 1 with the answer in *result, else 0 with the pointers advanced. */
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

/* Compare up to the nearer page end, eight bytes at a time (x ^ y marks the
   differing bytes, (x - 1..) & ~x & 0x80.. the first NUL exactly, the
   lowest set bit of either is the first stop), the rest byte by byte.
   Returns 1 with the answer in *result, or 0 with both pointers advanced to
   the page boundary. */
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
            size_t j = i + (size_t)__builtin_ctzll(stop) / 8; /* uncoverable: stop != 0, the zero branch is the compiler's */
            *result = byte_diff(a, b, j); /* 0 when both are NUL */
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

/* ------------------------------------------------------------- short NUL */

/* First 64 bytes of strlen with aligned blocks; the first block is aligned
   down to cover s and its mask is shifted by the misalignment. Returns the
   length, or SIZE_MAX with *next = the 16-aligned address 64 bytes on. */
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

/* ---------------------------------------------------------- long strcpy */

/* One pass over a string that has no NUL before the 16-byte boundary after s
   (the caller checked at least that much). Each aligned source block is tested

   for NUL before the previous one is stored, and the last 16 bytes of the
   string are copied as one overlapping pair, as in FreeBSD's stpcpy. */
static inline void *strcpy_long16(u8 *d, const u8 *s) {
    const u8 *a = align_down(s, 16) + 16;
    __m128i next = load16a(a); /* aligned: never crosses a page */
    unsigned m = zero_mask16(next);

    if (m) {
        copy_small(d, s, (size_t)(a - s) + ctz(m) + 1); /* at most 32 bytes */
        RETURN_OPAQUE(d);
    }

    store16(d, load16(s)); /* [s, s+16) lies within the two blocks just checked */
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
    store16(d + (nul - s) - 15, load16(nul - 15)); /* the string is longer than 16 here */
    RETURN_OPAQUE(d);
}

#endif
