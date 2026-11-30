/* Correctness test against the host C library. Covers exhaustive small sizes
   and alignments, selected large sizes, every overlap direction, guard pages
   on both ends, every pair of page offsets of two pointers (the page checks
   of the two disagree in ways a sweep of one misses), every page offset of
   one, random fuzzing; the whole suite runs for each configuration the host
   can execute and for the dispatched table, then a quick suite with every
   slot replaced by every other implementation in turn (the contracts between
   first blocks and kernels hold for any mix), and the host decisions are made
   again from synthetic cpuid snapshots of other machines. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "common.h"

/* Every call goes through junk(): the unused argument registers hold garbage, so
   a function that reads an argument it was not given (a tail call's second
   argument prepared on the wrong path, say) cannot pass by luck. */
static inline int junk(void) {
    __asm__ volatile("movq $0x5a5a5a5a5a5a5a5a, %%rsi\n\tmovq $0x5a5a5a5a5a5a5a5a, %%rdx\n\tmovq $0x5a5a5a5a5a5a5a5a, %%rcx" ::: "rsi", "rdx", "rcx");
    return 0;
}
#define T (junk(), Table)

/* Every check goes through T; main runs the whole suite once per table. */
static const struct str_table *Table;

static size_t checks;
static const char *phase = "start";
static char phase_buf[128];
static char mix[160] = "";   /* which one-slot mix runs, for the message */
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr, "FAIL %s%s line %d check %zu: %s\n", phase, mix, __LINE__, checks, #x); exit(2); } } while (0)
static int sign(int v) {
    return (v > 0) - (v < 0);
}

static uint32_t state = 0x9e3779b9;
static uint32_t rnd(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void pattern(unsigned char *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (unsigned char)(1 + (i * 37 + seed * 11 + (i >> 7)) % 255);
    }
}

static unsigned char *guard_pages(size_t pages) {
    /* PROT_NONE page, then `pages` writable pages, then PROT_NONE page. */
    unsigned char *m = mmap(0, (pages + 2) * 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m != MAP_FAILED);
    CHECK(!mprotect(m + 4096, pages * 4096, PROT_READ | PROT_WRITE));
    return m + 4096;
}

/* The functions of derived.c are not slots: they call the entry points, so
   through str_table, which main points at each table in turn. */
#define D(f) (junk(), f)

/* The first occurrence of n[0, nl) in h[0, hl), the reference for memmem and strstr. */
static const unsigned char *naive_find(const unsigned char *h, size_t hl, const unsigned char *n, size_t nl) {
    for (size_t i = 0; i + nl <= hl; i++) {
        if (!memcmp(h + i, n, nl)) {
            return h + i;
        }
    }

    return 0;
}

/* derived.c on this table: each function at the sizes and offsets where the
   primitives it calls change paths, quick enough for every mix. */
static void derived_quick(unsigned char *a, unsigned char *b, unsigned char *ref) {
    phase = "derived functions";

    for (size_t n = 0; n <= 80; n++) {
        for (size_t off = 0; off < 40; off += 13) {
            unsigned char *s = a + 4096 + off, *d = b + 4096 + off * 3 % 40;
            pattern(s, n, (unsigned)n);
            s[n] = 0;

            for (size_t lim = n > 2 ? n - 2 : 0; lim <= n + 2; lim++) {
                CHECK(D(str_strnlen)((char *)s, lim) == (lim < n ? lim : n));
                memset(d, 0x55, n + 8);
                CHECK(D(str_strlcpy)((char *)d, (char *)s, lim) == n);
                CHECK(lim == 0 ? d[0] == 0x55 : !memcmp(d, s, lim <= n ? lim - 1 : n) && d[lim <= n ? lim - 1 : n] == 0 && d[lim <= n ? lim : n + 1] == 0x55);
                /* strlcat and strncat onto "xy" */
                memset(d, 0x55, n + 8);
                d[0] = 'x'; d[1] = 'y'; d[2] = 0;
                size_t room = lim + 2, want = room <= 2 ? room + n : 2 + n;
                CHECK(D(str_strlcat)((char *)d, (char *)s, room) == want);
                size_t kept = room <= 2 ? 0 : (n < room - 3 ? n : room - 3);
                CHECK(room <= 2 ? d[2] == 0 && d[3] == 0x55 : !memcmp(d + 2, s, kept) && d[2 + kept] == 0 && d[3 + kept] == 0x55);
                memset(d, 0x55, n + 8);
                d[0] = 'x'; d[1] = 0;
                CHECK(D(str_strncat)((char *)d, (char *)s, lim) == (char *)d);
                size_t took = lim < n ? lim : n;
                CHECK(d[0] == 'x' && !memcmp(d + 1, s, took) && d[1 + took] == 0 && d[2 + took] == 0x55);
            }

            CHECK(D(str_mempcpy)(d, s, n) == d + n && !memcmp(d, s, n));
            CHECK(!D(str_bcmp)(d, s, n));

            if (n) {
                d[n - 1] ^= 1;
                CHECK(D(str_bcmp)(d, s, n) != 0);
            }

            memset(d, 0x55, n + 2);
            D(str_bzero)(d, n);
            CHECK((n == 0 || (d[0] == 0 && d[n - 1] == 0)) && d[n] == 0x55);
            memset(d, 0x55, n + 2);
            D(str_explicit_bzero)(d, n);
            CHECK((n == 0 || (d[0] == 0 && d[n - 1] == 0)) && d[n] == 0x55);
            D(str_bcopy)(s, d, n + 1);
            CHECK(!memcmp(d, s, n + 1));
            D(str_bcopy)(d, d + 1, n);   /* overlapping, forward */
            CHECK(!memcmp(d + 1, s, n));
            /* strpbrk, strsep and strtok_r on words of s split at the bytes of a set */
            const char *set = n % 3 ? ",; " : "\x7f\x01";

            for (size_t i = 0; i < n; i++) {
                s[i] = (unsigned char)(i % 7 == 3 ? set[i % 2] : 'a' + i % 26);
            }

            CHECK(D(str_strpbrk)((char *)s, set) == strpbrk((char *)s, set));
            memcpy(d, s, n + 1);
            memcpy(ref, s, n + 1);
            char *rest = (char *)d, *ref_rest = (char *)ref;

            for (;;) {
                char *t1 = D(str_strsep)(&rest, set), *t2 = strsep(&ref_rest, set);
                CHECK((t1 == 0) == (t2 == 0));

                if (!t1) {
                    break;
                }

                CHECK(t1 - (char *)d == t2 - (char *)ref && !strcmp(t1, t2));
            }

            CHECK(!memcmp(d, ref, n + 1));
            memcpy(d, s, n + 1);
            memcpy(ref, s, n + 1);
            char *save = 0, *ref_save = 0;
            char *t1 = D(str_strtok_r)((char *)d, set, &save), *t2 = strtok_r((char *)ref, set, &ref_save);

            for (;;) {
                CHECK((t1 == 0) == (t2 == 0));

                if (!t1) {
                    break;
                }

                CHECK(t1 - (char *)d == t2 - (char *)ref && !strcmp(t1, t2));
                t1 = D(str_strtok_r)(0, set, &save);
                t2 = strtok_r(0, set, &ref_save);
            }

            CHECK(D(str_strtok_r)(0, set, &save) == 0);   /* and once more past the end */
            CHECK(!memcmp(d, ref, n + 1));
            /* memmem and strstr: the needle a piece of s, a byte changed or not */
            pattern(s, n, (unsigned)n);
            s[n] = 0;

            for (size_t nl = 0; nl <= n && nl <= 9; nl++) {
                size_t at = n - nl;
                memcpy(d, s + at, nl);
                d[nl] = 0;
                CHECK(D(str_memmem)(s, n, d, nl) == naive_find(s, n, d, nl));
                CHECK(D(str_strstr)((char *)s, (char *)d) == (char *)naive_find(s, n, d, nl));

                if (nl) {
                    d[nl - 1] ^= 0x20;
                    CHECK(D(str_memmem)(s, n, d, nl) == naive_find(s, n, d, nl));
                    CHECK(D(str_strstr)((char *)s, (char *)d) == (char *)naive_find(s, n, d, nl));
                }
            }
        }
    }
}

static void check_copy(unsigned char *d, const unsigned char *s, size_t n, unsigned char *ref, size_t span) {
    /* d and s may overlap; ref holds a copy of the whole span containing both. */
    memcpy(ref, d < s ? d : s, span);
    size_t doff = (size_t)(d - (d < s ? d : s)), soff = (size_t)(s - (d < s ? d : s));
    memmove(ref + doff, ref + soff, n);
    CHECK(T->memmove(d, s, n) == d);
    CHECK(!memcmp(d < s ? d : s, ref, span));
}

/* The bits of a configuration's needs that say what it executes; the others
   (ERMS, ZMM) say where it is fast, and the test runs it anyway. */
#define EXECUTES (STR_SSE42 | STR_AVX2 | STR_AVX512)

/* str_table as base with a kernel of the classes in every class it may hold: 0 where the host
   does not execute the kernel; of: its name, for the phase's */
static int in_classes(const struct str_table *base, const struct str_kernel *kernel, char *of, size_t size) {
    if (kernel->needs & EXECUTES & ~str_host()) {
        return 0;
    }

    str_table = *base;

    for (unsigned c = kernel->from; c <= kernel->to; c++) {
        if (kernel->copy) {
            str_table.copy[c] = kernel->copy;
        } else {
            str_table.fill[c] = kernel->fill;
        }
    }

    snprintf(of, size, ", %s in its classes", kernel->name);
    return 1;
}

static void suite(int full) {
    CHECK(sysconf(_SC_PAGESIZE) == 4096);
    const size_t cap = 1u << 21;
    unsigned char *a = malloc(cap + 512), *b = malloc(cap + 512), *ref = malloc(cap + 512), *ref2 = malloc(cap + 512);
    CHECK(a && b && ref && ref2);

    phase = "small sizes, all alignments";

    for (size_t n = 0; n <= 300; n++) {
        for (size_t ao = 0; ao < 48; ao += (ao < 20 ? 1 : 7)) {
            for (size_t bo = 0; bo < 48; bo += (bo < 20 ? 1 : 7)) {
                unsigned char *s = a + ao, *d = b + bo;
                pattern(s, n + 2, (unsigned)n);
                memset(d, 0x55, n + 2);
                CHECK(T->memcpy(d, s, n) == d);
                CHECK(!memcmp(d, s, n) && d[n] == 0x55);
                CHECK(T->memcmp(d, s, n) == 0);

                if (n) {
                    size_t at = rnd() % n;
                    unsigned char old = d[at];
                    d[at] = (unsigned char)(old ^ 0x80);
                    CHECK(sign(T->memcmp(d, s, n)) == sign(memcmp(d, s, n)));
                    CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
                    d[at] = old;
                    d[n - 1] = (unsigned char)(old + 1);
                    CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
                }

                /* memchr: a byte that is there, with the int's high bits set as the
                   standard converts it, the first of several, and one that is not */
                CHECK(T->memchr(s, 0x100 | s[n / 2], n) == memchr(s, s[n / 2], n));
                CHECK(T->memchr(s, 0x9a, n) == memchr(s, 0x9a, n));
                CHECK(T->memchr(s, s[n + 1], 0) == 0);

                if (n) {
                    size_t at = rnd() % n;
                    unsigned char old = s[at];
                    s[at] = 0x9a;
                    CHECK(T->memchr(s, 0x9a, n) == memchr(s, 0x9a, n)); /* at `at` unless the pattern has one before */
                    CHECK(T->memchr(s, 0x9a, at) == memchr(s, 0x9a, at));
                    CHECK(T->memchr(s, 0x9a, SIZE_MAX) == memchr(s, 0x9a, n)); /* C11: the object may end at the match; s + n wraps */
                    s[at] = old;
                }

                const int fills[] = {0, 0x5a, -1, 0x1ff};

                for (size_t k = 0; k < 4; k++) {
                    memset(d, 0x55, n + 2);
                    CHECK(T->memset(d, fills[k], n) == d);
                    memset(ref, fills[k], n);
                    CHECK(!memcmp(d, ref, n) && d[n] == 0x55);
                }

                s[n] = 0;
                CHECK(T->strlen((char *)s) == n);
                CHECK(T->strnlen((char *)s, n + 2) == n && T->strnlen((char *)s, n) == n && T->strnlen((char *)s, n / 2) == n / 2);
                CHECK(T->strnlen((char *)s, SIZE_MAX) == n && T->strnlen((char *)s, 0) == 0);
                memset(d, 0x55, n + 2);
                CHECK(T->strcpy((char *)d, (char *)s) == (char *)d);
                CHECK(!memcmp(d, s, n + 1) && d[n + 1] == 0x55);
                CHECK(T->strcmp((char *)s, (char *)d) == 0);

                if (n) {
                    size_t at = rnd() % n;
                    d[at] = (unsigned char)(1 + rnd() % 255);
                    CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                    CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
                    d[at] = 0; /* d is a prefix of s */
                    CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                    CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
                }

                d[0] = 'x'; d[1] = 0; d[n + 2] = 0x55;
                CHECK(T->strcat((char *)d, (char *)s) == (char *)d);
                CHECK(d[0] == 'x' && !memcmp(d + 1, s, n + 1) && d[n + 2] == 0x55);
            }
        }
    }

    phase = "long strcat and set scans";

    for (size_t n = 0; n <= 600; n += (n < 70 ? 1 : 37)) {
        for (size_t m = 0; m <= 600; m += (m < 70 ? 1 : 41)) {
            unsigned char *s = a + 4096 + (n * 5 % 48), *d = b + 4096 + (m * 7 % 48);
            pattern(s, n, (unsigned)n);
            s[n] = 0;
            pattern(d, m, (unsigned)m + 3);
            d[m] = 0;
            d[m + n + 1] = 0x55;
            memcpy(ref, d, m);
            memcpy(ref + m, s, n + 1);
            CHECK(T->strcat((char *)d, (char *)s) == (char *)d);
            CHECK(!memcmp(d, ref, m + n + 1) && d[m + n + 1] == 0x55);
        }
    }

    {
        /* the set scans under every share pcmpistri may have of the text (str_params.scan_tables): the host's, none
           (the tables at once), a block, 1 and 2 KiB, all of it */
        const size_t host_tables = str_params.scan_tables;
        const size_t shares[] = {host_tables, 0, 16, 1024, 2048, SIZE_MAX};

        for (size_t share = 0; share < sizeof shares / sizeof *shares; share++) {
            str_params.scan_tables = shares[share];
            const size_t setlens[] = {1, 2, 3, 15, 16, 17, 31, 32, 33, 64, 200};

            for (size_t k = 0; k < sizeof setlens / sizeof *setlens; k++) {
                size_t m = setlens[k];
                unsigned char *set = b + 8192 + k * 7;

                for (size_t i = 0; i < m; i++) {
                    set[i] = (unsigned char)(1 + (i * 97 + 13) % 255);
                }

                set[m] = 0;

                /* the runs reach past pcmpistri's share of the text into the shuffle scan */
                for (size_t run = 0; run <= 4300; run += (run < 70 ? 1 : run < 600 ? 29 : 900)) {
                    for (size_t off = 0; off < 48; off += 5) {
                        unsigned char *s = a + 4096 + off;

                        for (size_t i = 0; i < run; i++)   /* members, then a byte outside the set */
                            s[i] = set[i % m];
                        s[run] = (unsigned char)(m == 200 ? 200 : 254);   /* 254 is in no set here, 200 not in the long one */
                        s[run + 1] = set[0];
                        s[run + 2] = 0;
                        CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));

                        for (size_t i = 0; i < run; i++)   /* non-members, then a member */
                            s[i] = (unsigned char)(m == 200 ? 200 + i % 50 : 254 - i % 2);
                        s[run] = set[m / 2];
                        s[run + 1] = 0;
                        CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));
                        s[run] = 0;   /* and the NUL instead */
                        CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
                        CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));
                    }
                }
            }
        }

        str_params.scan_tables = host_tables;
    }

    derived_quick(a, b, ref);

    if (!full) {
        goto guards;
    }

    /* the copies and the fills at these sizes: the table's own classes, then (full 2: once, the
       kernels are the same code under every table) each kernel of the classes (str_kernels) this
       host executes in every class it may hold, one kernel at a time: the vectors of a class, the
       loops, rep movsb and rep stosb, the stores around the caches, each at every size of its
       classes here whatever the tables took of it */
    const struct str_table own = str_table;

    for (unsigned set = 0; set <= (full > 1 ? str_nkernels : 0); set++) {
        char of[64] = "";

        if (set && !in_classes(&own, &str_kernels[set - 1], of, sizeof of)) {
            continue;
        }

        phase = (snprintf(phase_buf, sizeof phase_buf, "overlap%s", of), phase_buf);
        const size_t sizes[] = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 200,
                                255, 256, 257, 300, 511, 512, 513, 1000, 2047, 2048, 2049, 4095, 4096, 4097, 8192,
                                65535, 65536, 65537, 1000003, 1048576, 1048577};

        for (size_t k = 0; k < sizeof sizes / sizeof *sizes; k++) {
            size_t n = sizes[k];
            const long deltas[] = {-4097, -4096, -300, -257, -256, -129, -128, -65, -64, -33, -32, -17, -16, -15, -8, -3, -1, 0,
                                   1, 3, 8, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 300, 4096, 4097};

            for (size_t j = 0; j < sizeof deltas / sizeof *deltas; j++) {
                for (size_t align = 0; align < 3; align++) {
                    unsigned char *s = a + 8192 + align * 5;
                    unsigned char *d = s + deltas[j];
                    size_t span = n + (size_t)(deltas[j] < 0 ? -deltas[j] : deltas[j]);
                    pattern(a, span + 16384, (unsigned)(n + j));
                    check_copy(d, s, n, ref, span);
                    pattern(a, span + 16384, (unsigned)(n + j + 1));

                    if (d + n <= s || s + n <= d) {
                        memcpy(ref, s, n);
                        CHECK(T->memcpy(d, s, n) == d);
                        CHECK(!memcmp(d, ref, n));
                    }
                }
            }
        }

        phase = (snprintf(phase_buf, sizeof phase_buf, "large sizes%s", of), phase_buf);

        for (size_t k = 0; k < sizeof sizes / sizeof *sizes; k++) {
            for (size_t ao = 0; ao < 64; ao += 13) {
                for (size_t bo = 0; bo < 64; bo += 17) {
                    size_t n = sizes[k];
                    unsigned char *s = a + ao, *d = b + bo;
                    pattern(s, n + 1, (unsigned)k);
                    memset(d, 0x55, n + 1);
                    CHECK(T->memcpy(d, s, n) == d && !memcmp(d, s, n) && d[n] == 0x55);
                    /* and back from the other buffer: of the two copies one has its destination
                       below its source and one above */
                    unsigned char past = s[n];
                    pattern(d, n, (unsigned)k + 7);
                    CHECK(T->memcpy(s, d, n) == s && !memcmp(s, d, n) && s[n] == past);
                    CHECK(T->memcmp(d, s, n) == 0);

                    if (n) {
                        for (int t = 0; t < 8; t++) {
                            size_t at = t < 2 ? (t ? n - 1 : 0) : rnd() % n;
                            unsigned char old = d[at];
                            d[at] = (unsigned char)(old ^ (1 + rnd() % 255));
                            CHECK(sign(T->memcmp(d, s, n)) == sign(memcmp(d, s, n)));
                            CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
                            d[at] = old;
                        }
                    }

                    CHECK(T->memset(d, 0xa7, n) == d);
                    memset(ref, 0xa7, n);
                    CHECK(!memcmp(d, ref, n) && d[n] == 0x55);
                    s[n] = 0;
                    CHECK(T->strlen((char *)s) == n);
                    CHECK(T->strnlen((char *)s, n + 1) == n && T->strnlen((char *)s, n + 4096) == n && T->strnlen((char *)s, n - n / 3) == n - n / 3);
                    CHECK(T->strcpy((char *)d, (char *)s) == (char *)d && !memcmp(d, s, n + 1));
                    CHECK(T->strcmp((char *)s, (char *)d) == 0);

                    if (n) {
                        size_t at = rnd() % n;
                        d[at] ^= 0x40;
                        CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                    }
                }
            }
        }
    }

    str_table = own;

    /* past 8 MiB, the classes no size above has: a fill and a copy each way by every kernel that
       may hold them (the ends by ordinary stores, the steps between them aligned) */
    size_t mib8 = (size_t)8 << 20;
    unsigned char *h = malloc(2 * (mib8 + 8192));
    CHECK(h);
    const size_t huge[] = {mib8 - 1, mib8, mib8 + 1, mib8 + 127, mib8 + 4097};

    for (unsigned set = 0; set <= (full > 1 ? str_nkernels : 0); set++) {
        char of[64] = "";

        if (set && (str_kernels[set - 1].to < 23 || !in_classes(&own, &str_kernels[set - 1], of, sizeof of))) {
            continue;
        }

        phase = (snprintf(phase_buf, sizeof phase_buf, "huge fills and copies%s", of), phase_buf);

        for (size_t k = 0; k < sizeof huge / sizeof *huge; k++) {
            for (size_t o = 0; o < 64; o += 31) {
                unsigned char *d = h + 64 + o, *e = h + mib8 + 8192 + 2 * o, bad = 0;
                size_t n = huge[k];
                d[-1] = 0x11;
                d[n] = 0x22;

                if (!set || str_kernels[set - 1].fill) {
                    CHECK(T->memset(d, 0xc3, n) == d && d[-1] == 0x11 && d[n] == 0x22);

                    for (size_t i = 0; i < n; i++) {
                        bad |= d[i] ^ 0xc3;
                    }

                    CHECK(!bad);
                }

                if (!set || str_kernels[set - 1].copy) {
                    for (size_t i = 0; i < n; i += 61) {   /* marks the fill above does not have */
                        d[i] = (unsigned char)(i * 7 + k);
                    }

                    e[-1] = 0x33;
                    e[n] = 0x44;
                    CHECK(T->memcpy(e, d, n) == e && e[-1] == 0x33 && e[n] == 0x44 && !memcmp(e, d, n));
                    /* and onto its own later and earlier bytes */
                    memcpy(e, d, n);
                    CHECK(T->memmove(d + 97, d, n - 97) == d + 97 && !memcmp(d + 97, e, n - 97));
                    memcpy(d, e, n);
                    CHECK(T->memmove(d, d + 97, n - 97) == d && !memcmp(d, e + 97, n - 97) && d[n] == 0x22);
                }
            }
        }
    }

    free(h);
    str_table = own;

guards:;
    phase = "guard pages";
    unsigned char *ga = guard_pages(3), *gb = guard_pages(3), *gs = guard_pages(1);

    /* objects across a page boundary between two mapped pages: an entry's
       page-end path checks the first page's part and hands over the rest
       (memchr_sse2 once left 13..32 bytes of the second page unchecked) */

    for (size_t k = 1; k <= 64; k++) {
        unsigned char *s = ga + 4096 - k, *d = gb + 4096 - k;

        for (size_t n = 1; n <= 200; n++) {
            pattern(s, n + 1, (unsigned)(n + k));
            memcpy(d, s, n + 1);
            CHECK(T->memchr(s, 0x9a, n) == memchr(s, 0x9a, n));
            CHECK(!T->memcmp(s, d, n));
            const size_t at[] = {k - 1, k, k + 1, k + 15, k + 16, k + 31, k + 32, k + 63, n - 1};

            for (size_t i = 0; i < sizeof at / sizeof *at; i++) {
                if (at[i] >= n) {
                    continue;
                }

                unsigned char keep = s[at[i]];
                s[at[i]] = 0x9a;
                CHECK(T->memchr(s, 0x9a, n) == memchr(s, 0x9a, n));
                CHECK(T->memchr(s, 0x9a, at[i]) == memchr(s, 0x9a, at[i])); /* the match right past n, maybe in the head block */
                CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
                s[at[i]] = 0; /* a string ending there */
                CHECK(T->strlen((char *)s) == strlen((char *)s));
                CHECK(T->strnlen((char *)s, n) == strnlen((char *)s, n) && T->strnlen((char *)s, at[i]) == at[i]);
                CHECK(T->strnlen((char *)s, n + 100) == strnlen((char *)s, n) && T->strnlen((char *)s, k + 1) == strnlen((char *)s, k + 1));
                CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                /* copied and appended: the first block cut short by the page end, the NUL past it */
                unsigned char *t = ref2 + 64, *u = ref2 + 4096;
                CHECK(T->strcpy((char *)t, (char *)s) == (char *)t && !memcmp(t, s, strlen((char *)s) + 1));
                u[0] = 'x';
                u[1] = 0;
                CHECK(T->strcat((char *)u, (char *)s) == (char *)u && u[0] == 'x' && !memcmp(u + 1, s, strlen((char *)s) + 1));
                s[at[i]] = keep;
            }
        }
    }

    for (size_t n = 0; n <= 12288; n += (n < 8192 ? 1 : 97)) {
        unsigned char *s = ga + 12288 - n, *d = gb + 12288 - n; /* ranges end at the guard */
        pattern(s, n, (unsigned)n);
        CHECK(T->memcpy(d, s, n) == d && !memcmp(d, s, n));
        CHECK(T->memmove(d, s, n) == d && !memcmp(d, s, n));
        CHECK(!T->memcmp(d, s, n));

        if (n) {
            d[n - 1] ^= 1;
            CHECK(sign(T->memcmp(d, s, n)) == sign(memcmp(d, s, n)));
            CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
            d[0] ^= 1;
            CHECK(sign(T->memcmp(d, s, n)) == sign(memcmp(d, s, n)));
        }

        CHECK(T->memset(d, 0x11, n) == d);
        memset(ref, 0x11, n);
        CHECK(!memcmp(d, ref, n));

        if (n) {
            /* strings ending exactly at the guard: NUL is the last mapped byte */
            s[n - 1] = 0;
            CHECK(T->strlen((char *)s) == n - 1);
            CHECK(T->memchr(s, 0x9a, n) == memchr(s, 0x9a, n));     /* scans to the guard */
            CHECK(T->memchr(s, 0, n) == memchr(s, 0, n));           /* the last byte before it at the latest */
            /* C11: the object may end at the match, n past it and past the page:
               no load may touch the guard (the unaligned 4-block groups of the
               long kernels did, dev/proof found it) */
            CHECK(T->memchr(s, 0, n + 1000) == memchr(s, 0, n));
            CHECK(T->memchr(s, 0, SIZE_MAX) == memchr(s, 0, n));
            CHECK(T->strnlen((char *)s, n) == n - 1 && T->strnlen((char *)s, n - 1) == n - 1 && T->strnlen((char *)s, n + 1000) == n - 1);
            CHECK(T->strnlen((char *)s, SIZE_MAX) == n - 1);
            CHECK(T->memchr(s, s[0], n) == s);
            CHECK(T->memchr(s, 0x9a, n - 1) == memchr(s, 0x9a, n - 1));
            CHECK(T->strcpy((char *)d, (char *)s) == (char *)d && !memcmp(d, s, n));
            CHECK(!T->strcmp((char *)s, (char *)d));

            if (n > 1) {
                d[n - 2] ^= 0x80;
                CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
            }

            /* strings at the start of the mapping, before the low guard */
            unsigned char *s0 = ga, *d0 = gb;

            if (n - 1 < 12288) {
                pattern(s0, n - 1, 3);
                s0[n - 1] = 0;
                CHECK(T->strlen((char *)s0) == n - 1);
                CHECK(T->strcpy((char *)d0, (char *)s0) == (char *)d0);
                CHECK(!T->strcmp((char *)s0, (char *)d0));
            }

            /* sets ending at the guard */
            const size_t setlens[] = {1, 2, 3, 15, 16, 17, 31, 32, 33, 100};

            for (size_t k = 0; k < sizeof setlens / sizeof *setlens; k++) {
                size_t m = setlens[k];
                unsigned char *set = gs + 4096 - m - 1;

                for (size_t i = 0; i < m; i++) {
                    set[i] = (unsigned char)('a' + i % 26);
                }

                set[m] = 0;

                for (size_t i = 0; i + 1 < n; i++) {
                    s[i] = (unsigned char)((i % 5) ? 'a' + i % 26 : '0' + i % 10);
                }

                CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
                CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));

                for (size_t i = 0; i + 1 < n; i++) {
                    s[i] = (unsigned char)('a' + i % (m < 26 ? m : 26));
                }

                CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
                CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));

                if (m == 1 && n > 1) {
                    for (size_t i = 0; i + 1 < n; i++) {
                        s[i] = 'a';
                    }

                    CHECK(T->strspn((char *)s, (char *)set) == n - 1);
                    CHECK(T->strcspn((char *)s, (char *)set) == 0);
                    s[0] = 'b';
                    CHECK(T->strspn((char *)s, (char *)set) == 0);
                    CHECK(T->strcspn((char *)s, (char *)set) == (n > 2 ? 1 : 1));
                }
            }

            CHECK(T->strspn((char *)s, "") == 0);
            CHECK(T->strcspn((char *)s, "") == strlen((char *)s));
        }
    }

    if (!full) {
        munmap(ga - 4096, 5 * 4096);
        munmap(gb - 4096, 5 * 4096);
        munmap(gs - 4096, 3 * 4096);
        free(a); free(b); free(ref); free(ref2);
        return;
    }

    /* Two strings ending at different distances from their guards: the page
       checks of the two pointers disagree, near the end of one page and far
       from the end of the other. */
    phase = "page offsets";
    const size_t lens[] = {33, 40, 64, 65, 100, 127, 128, 129, 141, 200, 255, 256, 257, 353, 600, 4100};

    for (size_t k = 0; k < sizeof lens / sizeof *lens; k++) {
        for (size_t ga_ = 0; ga_ < 320; ga_ += 7) {
            for (size_t gb_ = 0; gb_ < 320; gb_ += 11) {
                size_t n = lens[k];
                unsigned char *s = ga + 12288 - ga_ - n - 1, *d = gb + 12288 - gb_ - n - 1;
                pattern(s, n, (unsigned)(n + ga_));
                s[n] = 0;
                memcpy(d, s, n + 1);
                CHECK(!T->strcmp((char *)s, (char *)d));
                size_t at = rnd() % n;
                d[at] = (unsigned char)(d[at] == 0x40 ? 0x41 : 0x40);
                CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
                memset(d, 0x55, n + 1);
                CHECK(T->strcpy((char *)d, (char *)s) == (char *)d && !memcmp(d, s, n + 1));
                /* strcat: a destination of its own length m, then s appended up to the guard */
                size_t m = (n + gb_) % 40;
                unsigned char *dd = gb + 12288 - gb_ - m - n - 2;
                pattern(dd, m, 5);
                dd[m] = 0;
                CHECK(T->strcat((char *)dd, (char *)s) == (char *)dd && dd[m + n] == 0 && !memcmp(dd + m, s, n + 1));
            }
        }
    }

    /* Every pair of page offsets of two pointers. The decisions of a two-pointer
       function depend on both offsets at once (and on their bits: both_in_page
       ORs them), so a sweep of one pointer with the other fixed misses cases. The
       strings start in the middle page of a three-page mapping and may run into
       the next one; the lengths pin the first-block logic, with every offset pair

       for a few of them and every offset of the first pointer against every
       thirteenth of the second for the rest. */
    phase = "offset pairs";
    {
        const size_t full_lens[] = {1, 33, 65};
        const size_t grid_lens[] = {2, 5, 15, 16, 17, 31, 32, 47, 48, 63, 64, 100, 127, 128, 129, 255, 256, 257, 300};

        for (int pass = 0; pass < 2; pass++) {
            const size_t *lens = pass ? grid_lens : full_lens;
            size_t nlens = pass ? sizeof grid_lens / sizeof *grid_lens : sizeof full_lens / sizeof *full_lens;
            size_t step = pass ? 13 : 1;

            for (size_t oa = 0; oa < 4096; oa++) {
                for (size_t ob = 0; ob < 4096; ob += step) {
                    for (size_t k = 0; k < nlens; k++) {
                        size_t n = lens[k];
                        unsigned char *s = ga + 4096 + oa, *d = gb + 4096 + ob;
                        pattern(s, n, (unsigned)(oa * 7 + ob));
                        s[n] = 0;
                        memcpy(d, s, n + 1);
                        CHECK(!T->strcmp((char *)s, (char *)d));
                        CHECK(!T->memcmp(s, d, n));
                        d[n - 1] ^= 0x40; /* the last byte differs */
                        CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                        CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
                        CHECK(sign(T->memcmp(s, d, n)) == sign(memcmp(s, d, n)));
                        d[n - 1] ^= 0x40;
                        d[0] ^= 0x40; /* the first byte differs */
                        CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                        d[0] ^= 0x40;
                        d[n] = 'x'; /* d longer than s */
                        d[n + 1] = 0;
                        CHECK(sign(T->strcmp((char *)s, (char *)d)) == sign(strcmp((char *)s, (char *)d)));
                        memset(d, 0x55, n + 2);
                        CHECK(T->strcpy((char *)d, (char *)s) == (char *)d && !memcmp(d, s, n + 1) && d[n + 1] == 0x55);
                        CHECK(T->memcpy(d, s, n) == d && !memcmp(d, s, n));
                    }
                }
            }
        }
    }

    /* Every page offset of one pointer: the string ends before the guard when it
       fits, else runs into the next page. */
    phase = "single offsets";
    {
        const size_t one_lens[] = {0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 191, 192, 255, 256, 257, 383, 384, 511, 512, 513, 1000, 4095, 4096, 4097};

        for (size_t oa = 0; oa < 4096; oa++) {
            for (size_t k = 0; k < sizeof one_lens / sizeof *one_lens; k++) {
                size_t n = one_lens[k];

                if (oa + n + 1 > 8192) {
                    continue;
                }

                unsigned char *s = ga + (oa + n + 1 <= 4096 ? 8192 : 4096) + oa, *d = gb + 4096 + (n > 300 ? 0 : oa * 3 % 4096);
                pattern(s, n, (unsigned)(n + oa));
                s[n] = 0;
                CHECK(T->strlen((char *)s) == n);
                CHECK(T->strcpy((char *)d, (char *)s) == (char *)d && !memcmp(d, s, n + 1));
                CHECK(T->memset(d, (int)oa, n) == d && (n == 0 || (d[0] == (unsigned char)oa && d[n - 1] == (unsigned char)oa)));

                if (n && k % 3 == 0) {
                    for (size_t i = 0; i < n; i++) {
                        s[i] = (unsigned char)('a' + (i * 7 + oa) % 26);
                    }

                    CHECK(T->strspn((char *)s, "abcdefghijklm") == strspn((char *)s, "abcdefghijklm"));
                    CHECK(T->strcspn((char *)s, "xyz") == strcspn((char *)s, "xyz"));
                    CHECK(T->strcspn((char *)s, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") == strcspn((char *)s, "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
                    CHECK(T->strspn((char *)s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ") == strspn((char *)s, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJ"));
                }
            }
        }

        /* and of the set: its load has page logic of its own; the set ends before
           the guard when it fits the page, else runs into the next (mapped) one */
        unsigned char *gs2 = guard_pages(2);

        for (size_t os = 0; os < 4096; os++) {
            const size_t setlens[] = {1, 2, 15, 16, 17, 31, 32, 33, 40};

            for (size_t k = 0; k < sizeof setlens / sizeof *setlens; k++) {
                size_t m = setlens[k];
                unsigned char *set = (os + m + 1 <= 4096 ? gs + os : gs2 + os);

                for (size_t i = 0; i < m; i++) {
                    set[i] = (unsigned char)('A' + i % 26);
                }

                set[m] = 0;
                unsigned char *s = ga + 4096 + (os * 5 % 4096);

                for (size_t i = 0; i < 70; i++) {
                    s[i] = (unsigned char)(i < 20 + os % 50 ? 'A' + i % (m < 26 ? m : 26) : 'a' + i % 26);
                }

                s[70] = 0;
                CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
                CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));
                s[0] = 'z';
                CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
                CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));
            }
        }

        munmap(gs2 - 4096, 4 * 4096);
    }

    phase = "random";
    unsigned char set[520];

    for (int t = 0; t < 300000; t++) {
        size_t n = rnd() % (t % 50 == 0 ? 70000 : 400), ao = rnd() % 4096, bo = rnd() % 4096;
        unsigned char *s = a + 4096 + ao, *d = b + 4096 + bo;

        for (size_t i = 0; i < n; i++) {
            s[i] = (unsigned char)(1 + rnd() % 255);
        }

        s[n] = 0;
        CHECK(T->strlen((char *)s) == n);
        memcpy(ref, s, n + 1);
        CHECK(T->memcpy(d, s, n) == d && !memcmp(d, ref, n));
        CHECK(!T->memcmp(d, s, n));

        if (n) {
            size_t at = rnd() % n;
            d[at] = (unsigned char)(rnd() % 256);
            CHECK(sign(T->memcmp(d, s, n)) == sign(memcmp(d, s, n)));
            d[at] = (unsigned char)(1 + rnd() % 255);
            CHECK(sign(T->strcmp((char *)d, (char *)s)) == sign(strcmp((char *)d, (char *)s)));
        }

        int v = (int)(rnd() % 512) - 256;
        CHECK(T->memset(d, v, n) == d);
        memset(ref, v, n);
        CHECK(!memcmp(d, ref, n));
        /* overlap within a */
        long delta = (long)(rnd() % 2001) - 1000;
        unsigned char *od = s + delta;
        size_t span = n + (size_t)(delta < 0 ? -delta : delta);
        pattern(a, span + 8192, (unsigned)t);
        check_copy(od, s, n, ref, span);
        /* sets */
        size_t m = rnd() % 40;

        if (t % 7 == 0) {
            m = rnd() % 300;
        }

        for (size_t i = 0; i < m; i++) {
            set[i] = (unsigned char)(1 + rnd() % (t % 3 ? 60 : 255));
        }

        set[m] = 0;

        for (size_t i = 0; i < n; i++) {
            s[i] = (unsigned char)(1 + rnd() % (t % 2 ? 60 : 255));
        }

        CHECK(T->strspn((char *)s, (char *)set) == strspn((char *)s, (char *)set));
        CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));

        if (m) {
            size_t at = rnd() % (n + 1);

            if (at < n) {
                s[at] = set[rnd() % m];
                CHECK(T->strcspn((char *)s, (char *)set) == strcspn((char *)s, (char *)set));
            }
        }
    }

    printf("PASS %zu checks: small sizes x alignments, long strcat and set scans, overlap directions, large sizes, guard pages, offset pairs, single offsets, random\n", checks);
    munmap(ga - 4096, 5 * 4096);
    munmap(gb - 4096, 5 * 4096);
    munmap(gs - 4096, 3 * 4096);
    free(a); free(b); free(ref); free(ref2);
}

/* The slots of a table as an array, for the mixes. */
#define NSLOTS (sizeof(struct str_table) / sizeof(void *))
#define NSCALAR (offsetof(struct str_table, copy) / sizeof(void *)) /* the slots before the classes' */
static void slots_of(const struct str_table *t, void **slots) {
    memcpy(slots, t, sizeof *t);
}

static void table_of(struct str_table *t, void *const *slots) {
    memcpy(t, slots, sizeof *t);
}

/* Other hosts, as cpuid snapshots: the decisions are pure, so they can be made
   here for machines this one is not. */
#define B(i) (1u << (i))
#define V2_ECX1 (B(0) | B(9) | B(13) | B(19) | B(20) | B(23))                     /* SSE3 SSSE3 CX16 SSE4.1 SSE4.2 POPCNT */
#define V3_ECX1 (V2_ECX1 | B(12) | B(22) | B(27) | B(28) | B(29))                /* FMA MOVBE OSXSAVE AVX F16C */
#define V3_EBX7 (B(3) | B(5) | B(8))                                             /* BMI1 AVX2 BMI2 */
#define ERMS_EBX7 B(9)
#define V4_EBX7 (V3_EBX7 | B(16) | B(17) | B(28) | B(30) | B(31))                /* AVX512 F DQ CD BW VL */
#define V2_ECX81 B(0)                                                            /* LAHF/SAHF */
#define V3_ECX81 (V2_ECX81 | B(5))                                               /* LZCNT */
#define INTEL 0x756e6547, 0x49656e69, 0x6c65746e
#define AMD 0x68747541, 0x69746e65, 0x444d4163

/* The public entry points, through the dispatched table. */
static void entries(void) {
    phase = "entry points";
    char s[64] = "hello, world", d[64];
    CHECK(str_strlen(s) == 12);
    CHECK(str_strcpy(d, s) == d && !strcmp(d, s));
    CHECK(str_strcat(d, s) == d && str_strlen(d) == 24);
    CHECK(str_strcmp(s, d) < 0 && str_strcmp(d, s) > 0 && str_strcmp(s, s) == 0);
    CHECK(str_memcpy(d, s, 13) == d && str_memcmp(d, s, 13) == 0);
    CHECK(str_memmove(d + 1, d, 13) == d + 1 && !strcmp(d + 1, s));
    CHECK(str_memset(d, 'x', 5) == d && d[0] == 'x' && d[4] == 'x' && d[5] == 'o');
    CHECK(str_memcmp(s, d, 13) < 0);
    CHECK(str_strspn(s, "ehl") == 4 && str_strcspn(s, ",") == 5);
    CHECK(str_memchr(s, 'w', 13) == s + 7 && str_memchr(s, 'z', 13) == 0);
    printf("entry points: PASS %zu checks\n", checks);
}

/* derived.c once more, on the dispatched table: memmem and strstr on every
   needle and haystack of small alphabets, plainly and behind a prefix that
   spends the scan's budget (the rest found by two-way), on long and
   periodic needles; every function on objects that end at a guard page;
   the edges of each. */
static void derived(void) {
    phase = "memmem and strstr, small alphabets";
    unsigned char *h = malloc(1 << 17), *nd = malloc(4096);
    CHECK(h && nd);
    const size_t prefix = 200;   /* the needle's first byte, then one not in it: a place every other byte, none a match */

    for (int alpha = 0; alpha < 3; alpha++) {
        /* {a, b}: needles up to 6 bytes, haystacks up to 10; {a, b, c}: 4 and 6; {0, 1}: NULs inside, memmem only */
        const unsigned char base = alpha == 2 ? 0 : 'a';
        const size_t k = alpha == 1 ? 3 : 2, maxn = alpha == 1 ? 4 : 6, maxh = alpha == 1 ? 6 : 10;

        for (size_t nl = 1; nl <= maxn; nl++) {
            size_t ncount = 1;

            for (size_t i = 0; i < nl; i++) {
                ncount *= k;
            }

            for (size_t ni = 0; ni < ncount; ni++) {
                for (size_t i = 0, v = ni; i < nl; i++, v /= k) {
                    nd[i] = (unsigned char)(base + v % k);
                }

                nd[nl] = 0;

                for (size_t hl = 0; hl <= maxh; hl++) {
                    size_t hcount = 1;

                    for (size_t i = 0; i < hl; i++) {
                        hcount *= k;
                    }

                    for (size_t hi = 0; hi < hcount; hi++) {
                        for (size_t f = 0; f <= (nl > 1 ? prefix : 0); f += prefix) {
                            for (size_t i = 0; i < f; i++) {
                                h[i] = i % 2 ? 'x' : nd[0];
                            }

                            for (size_t i = 0, v = hi; i < hl; i++, v /= k) {
                                h[f + i] = (unsigned char)(base + v % k);
                            }

                            h[f + hl] = 0;
                            const unsigned char *want = naive_find(h, f + hl, nd, nl);
                            CHECK(D(str_memmem)(h, f + hl, nd, nl) == want);

                            if (alpha != 2) {
                                CHECK(D(str_strstr)((char *)h, (char *)nd) == (char *)want);
                            }
                        }
                    }
                }
            }
        }
    }

    phase = "memmem and strstr, long and periodic";

    for (int t = 0; t < 20000; t++) {
        size_t q = 1 + rnd() % 8, nl = 1 + rnd() % (t % 10 == 0 ? 700 : 40);
        size_t hl = t % 50 == 0 ? rnd() % 100000 : rnd() % (nl > 40 ? 5000 : 3000);
        unsigned char seed[8];

        for (size_t i = 0; i < q; i++) {
            seed[i] = (unsigned char)('a' + rnd() % 3);
        }

        for (size_t i = 0; i < nl; i++) {
            nd[i] = seed[i % q];
        }

        if (rnd() % 2) {
            nd[rnd() % nl] = (unsigned char)('a' + rnd() % 4);
        }

        nd[nl] = 0;

        for (size_t i = 0; i < hl; i++) {
            h[i] = rnd() % 16 ? seed[i % q] : (unsigned char)('a' + rnd() % 4);
        }

        if (rnd() % 2 && hl >= nl) {
            memcpy(h + rnd() % (hl - nl + 1), nd, nl);
        }

        h[hl] = 0;
        const unsigned char *want = naive_find(h, hl, nd, nl);
        CHECK(D(str_memmem)(h, hl, nd, nl) == want);
        CHECK(D(str_strstr)((char *)h, (char *)nd) == (char *)want);
    }

    phase = "derived functions at a guard page";
    unsigned char *g = guard_pages(2), *gd = guard_pages(2);

    for (size_t n = 0; n <= 300; n++) {
        unsigned char *s = g + 8192 - n - 1, *d = gd + 8192 - n - 1;   /* the NULs the last mapped bytes */
        pattern(s, n, (unsigned)n);
        s[n] = 0;
        CHECK(D(str_strnlen)((char *)s, n + 1000) == n);
        CHECK(D(str_strnlen)((char *)s, SIZE_MAX) == n);
        CHECK(D(str_strlcpy)((char *)d, (char *)s, n + 1) == n && !memcmp(d, s, n + 1));
        CHECK(D(str_strlcpy)((char *)d, (char *)s, SIZE_MAX) == n && !memcmp(d, s, n + 1));
        d[0] = 0;
        CHECK(D(str_strlcat)((char *)d, (char *)s, n + 1) == n && !memcmp(d, s, n + 1));
        d[0] = 0;
        CHECK(D(str_strncat)((char *)d, (char *)s, SIZE_MAX) == (char *)d && !memcmp(d, s, n + 1));
        CHECK(D(str_strpbrk)((char *)s, "\x01\x02") == strpbrk((char *)s, "\x01\x02"));

        for (size_t nl = 1; nl <= n && nl <= 40; nl += 1 + nl / 4) {
            CHECK(D(str_memmem)(s, n, s + n - nl, nl) == naive_find(s, n, s + n - nl, nl));
            CHECK(D(str_strstr)((char *)s, (char *)s + n - nl) == (char *)naive_find(s, n, s + n - nl, nl));
        }

        /* a place every other byte up to the guard: two-way finds the haystack's NUL by memchr as it goes */
        for (size_t i = 0; i < n; i++) {
            s[i] = i % 2 ? 'x' : 'a';
        }

        CHECK(D(str_strstr)((char *)s, "ab") == 0 && D(str_strstr)((char *)s, "axaxay") == 0);
        CHECK(D(str_memmem)(s, n, "ab", 2) == 0);
    }

    phase = "derived functions, edges";
    char text[64] = "  a,b ,, c ", *p = 0, *save = 0;
    CHECK(D(str_memmem)(h, 0, nd, 0) == h && D(str_memmem)(h, 3, nd, 4) == 0);
    CHECK(D(str_strstr)(text, "") == text && D(str_strstr)(text + 11, "") == text + 11 && D(str_strstr)(text + 11, "a") == 0);
    CHECK(D(str_strsep)(&p, ",") == 0 && p == 0);
    CHECK(D(str_strtok_r)(0, ",", &save) == 0);
    CHECK(!strcmp(D(str_strtok)(text, " ,"), "a") && !strcmp(D(str_strtok)(0, " ,"), "b") && !strcmp(D(str_strtok)(0, " ,"), "c"));
    CHECK(D(str_strtok)(0, " ,") == 0 && D(str_strtok)(0, " ,") == 0);
    strcpy(text, "ab");
    CHECK(D(str_strlcpy)(text, "xyz", 0) == 3 && !strcmp(text, "ab"));
    CHECK(D(str_strlcat)(text, "xyz", 1) == 4 && !strcmp(text, "ab"));
    CHECK(D(str_strncat)(text, "xyz", 0) == text && !strcmp(text, "ab"));
    CHECK(D(str_bcmp)(text, "zz", 0) == 0);

    munmap(g - 4096, 4 * 4096);
    munmap(gd - 4096, 4 * 4096);
    free(h);
    free(nd);
    printf("derived: PASS %zu checks: memmem and strstr on small alphabets and periodic needles, guard pages, edges\n", checks);
}

/* The configuration a host of these facts is to get, by the rule and not by str_choose_for's code: its
   own kind's where the fleet has the kind; else that of a kind which shares the most facts with it, of
   those it executes (EXECUTES: the facts that are instructions), the later of equal ones. */
static const struct str_config *config_of(unsigned facts) {
    const unsigned all = STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD;
    int best = -1, most = -1;

    for (unsigned k = 0; k < str_nkinds; k++) {
        int shared = 0;

        for (unsigned bit = 1; bit <= all; bit <<= 1) {
            shared += (bit & all) && !((str_kinds[k].facts ^ facts) & bit);
        }

        if (str_kinds[k].facts == facts) {
            return &str_configs[str_kinds[k].config];
        }

        if (!(str_configs[str_kinds[k].config].needs & EXECUTES & ~facts) && shared >= most) {
            best = (int)k;
            most = shared;
        }
    }

    return &str_configs[str_kinds[best].config];
}

/* str_choose asked before the library's constructor has run, by one of the program's own ahead
   of it: it makes the host's choice there and then */
static const char *chosen_first;

__attribute__((constructor(101))) static void choose_first(void) {
    chosen_first = str_choose()->name;
}

static void hosts(void) {
    const struct {
        const char *name;
        struct str_cpuid c;
        unsigned bits;
    } machines[] = {
        {"no leaf 7", {6, INTEL, 0, 0, 0, 0, 0}, 0},
        {"core 2", {7, INTEL, 0x6f6, B(0) | B(9) | B(13), 0, 0, 0}, 0},
        {"nehalem", {7, INTEL, 0x106a5, V2_ECX1, 0, V2_ECX81, 0}, STR_SSE42},
        {"ivy bridge", {0xd, INTEL, 0x306a9, V2_ECX1 | B(27) | B(28) | B(29), ERMS_EBX7, V2_ECX81, 0x7, 6144}, STR_SSE42 | STR_ERMS},
        {"bulldozer", {0xd, AMD, 0x600f12, V2_ECX1 | B(27) | B(28), 0, V2_ECX81, 0x7, 8192}, STR_SSE42 | STR_AMD},
        /* an M1's Rosetta 2 (strbench's cpuid): a Westmere by its features, the sse2 configuration by str_select */
        {"rosetta", {0xd, INTEL, 0x206c0, 0x6ed8320f, 0x8, 0x21, 0x3, 0, 1}, STR_SSE42},
        {"haswell", {7, INTEL, 0x306c3, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"broadwell-ep", {7, INTEL, 0x406f1, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 56320}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"broadwell-ep, its l3 unknown", {7, INTEL, 0x406f1, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 0}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"kaby lake", {7, INTEL, 0x906e9, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 6144}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"raptor lake", {7, INTEL, 0xb06a2, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 12288}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"alder lake-n", {7, INTEL, 0xb06e0, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 6144}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"haswell, os without ymm", {7, INTEL, 0x306c3, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x1}, STR_SSE42 | STR_ERMS},
        {"avx2 without erms", {7, AMD, 0x800f12, V3_ECX1, V3_EBX7, V3_ECX81, 0x7}, STR_SSE42 | STR_AVX2 | STR_AMD},
        {"zen 2, without erms, its l3 known", {7, AMD, 0x830f10, V3_ECX1, V3_EBX7, V3_ECX81, 0x7, 16384}, STR_SSE42 | STR_AVX2 | STR_AMD},
        {"zen 3, its l3 known", {7, AMD, 0xa20f10, V3_ECX1, V3_EBX7 | ERMS_EBX7, V3_ECX81, 0x7, 32768}, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD},
        {"skylake-sp", {7, INTEL, 0x50654, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ERMS},
        {"skylake-sp, os without zmm", {7, INTEL, 0x50654, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0x7}, STR_SSE42 | STR_AVX2 | STR_ERMS},
        {"ice lake", {7, INTEL, 0x606a6, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
        {"zen 4", {7, AMD, 0xa60f12, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD},
        {"zen 4, its l3 known", {7, AMD, 0xa60f12, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7, 16384}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD},
        {"zen 5", {7, AMD, 0xb20f40, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD},
        {"sapphire rapids", {7, INTEL, 0x806f8, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
        {"avx-512 without erms", {7, AMD, 0xa60f12, V3_ECX1, V4_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_AMD},
        {"vendor like intel in ebx only", {7, 0x756e6547, 0, 0, 0x50654, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
        {"vendor like intel in ebx and edx", {7, 0x756e6547, 0x49656e69, 0, 0x50654, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
        {"vendor like amd in ebx only", {7, 0x68747541, 0, 0, 0xa60f12, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
        {"vendor like amd in ebx and edx", {7, 0x68747541, 0x69746e65, 0, 0xa60f12, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7}, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS},
    };
    phase = "hosts";

    for (size_t i = 0; i < sizeof machines / sizeof *machines; i++) {
        unsigned bits = str_host_of(&machines[i].c);

        if (bits != machines[i].bits || str_choose_for(bits) != config_of(bits) || (str_choose_for(bits)->needs & ~bits)) {
            fprintf(stderr, "FAIL hosts: %s: bits %#x, configuration %s\n", machines[i].name, bits, str_choose_for(bits)->name);
            exit(2);
        }

        /* the whole choice from the snapshot: the configuration, its table as the host's
           microarchitecture wants it (every slot one of the configurations' implementations of
           the slot that the host runs), the parameters within what the kernels take */
        struct str_config chosen;
        struct str_params params;
        str_select(&machines[i].c, &chosen, &params);
        int known = params.scan_tables == chosen.params.scan_tables; /* the threshold made with the configuration's table */

        for (size_t j = 0; j < NSLOTS; j++) {
            void *slots[NSLOTS], *fn;
            slots_of(&chosen.table, slots);
            fn = slots[j];
            /* a class's may be the stores around the caches, put there for the host's L3 */
            int found = !fn || (j >= NSCALAR && (fn == (void *)chosen.table.copy_nt || fn == (void *)chosen.table.fill_nt));

            for (unsigned k = 0; k < str_nconfigs && !found; k++) {
                void *other[NSLOTS];
                slots_of(&str_configs[k].table, other);
                found = other[j] == fn && !(str_configs[k].needs & EXECUTES & ~bits);
            }

            known &= found;
        }

        /* and the classes: the kind's own, with the stores around the caches in those that begin at
           the kind's share of this snapshot's L3 or past it, and at 1 MiB or past it; in none with
           no L3 told or no share */
        const char *name = machines[i].name;
        const struct str_config *kind = config_of(machines[i].c.translated ? bits & ~(unsigned)STR_SSE42 : bits); /* Rosetta's SSE4.2 is not taken */
        struct str_table expect = kind->table;
        size_t l3 = (size_t)machines[i].c.l3_kib << 10;
        unsigned stores = 0;

        for (unsigned k = 0; k < STR_CLASSES; k++) {
            size_t low = (size_t)1 << k;

            if (kind->copy_nt_l3 && l3 && low >= (1u << 20) && low >= l3 / 256 * kind->copy_nt_l3) {
                expect.copy[k] = kind->table.copy_nt;
                stores++;
            }

            if (kind->fill_nt_l3 && l3 && low >= (1u << 20) && low >= l3 / 256 * kind->fill_nt_l3) {
                expect.fill[k] = kind->table.fill_nt;
                stores++;
            }
        }

        int wanted = params.scan_tables == kind->params.scan_tables && !memcmp(&chosen.table, &expect, sizeof expect);

        if (strcmp(chosen.name, kind->name) || !known || !wanted) {
            fprintf(stderr, "FAIL hosts: %s: str_select took %s, every slot one the host runs: %d, its own: %d (%u classes of the stores around the caches)\n",
                    name, chosen.name, known, wanted, stores);
            exit(2);
        }

        checks++;
    }

    /* a configuration's classes, every case of the rule on configurations made here: no share, no
       stores; a share of an L3 of 32 MiB (an eighth, 4 MiB: from the class that begins there; a
       64th, 512 KiB: no lower than 1 MiB); of no L3 told: none */
    {
        struct str_config made = str_configs[0];
        const struct str_table *was = &str_configs[0].table;
        str_classes(&made, 32768);
        int none = !memcmp(&made.table, was, sizeof *was);
        made.copy_nt_l3 = 32;
        made.fill_nt_l3 = 4;
        str_classes(&made, 32768);
        int shared = made.table.copy[21] == was->copy[21] && made.table.copy[22] == was->copy_nt && made.table.copy[63] == was->copy_nt &&
                     made.table.fill[19] == was->fill[19] && made.table.fill[20] == was->fill_nt && made.table.fill[63] == was->fill_nt;
        made = str_configs[0];
        made.copy_nt_l3 = 4; /* and the two the other way round */
        made.fill_nt_l3 = 32;
        str_classes(&made, 32768);
        int swapped = made.table.copy[19] == was->copy[19] && made.table.copy[20] == was->copy_nt && made.table.fill[21] == was->fill[21] &&
                      made.table.fill[22] == was->fill_nt && made.table.fill[63] == was->fill_nt;
        made = str_configs[0];
        made.copy_nt_l3 = 32;
        made.fill_nt_l3 = 4;
        str_classes(&made, 0);
        int untold = !memcmp(&made.table, was, sizeof *was);

        if (!none || !shared || !swapped || !untold) {
            fprintf(stderr, "FAIL hosts: a configuration's classes: no share %d, a share of the L3 %d and %d, no L3 told %d\n", none, shared, swapped, untold);
            exit(2);
        }

        checks++;
    }

    /* every feature bit missing on its own from a Zen 4: the level that needs it is
       lost, the ones below stay (each test of the checks fails in turn) */
    const struct { int word; unsigned bit; unsigned keep; } one_missing[] = {
        {1, 0, STR_ERMS | STR_AMD}, {1, 9, STR_ERMS | STR_AMD}, {1, 19, STR_ERMS | STR_AMD}, {1, 20, STR_ERMS | STR_AMD},
        {1, 23, STR_ERMS | STR_AMD}, {1, 13, STR_ERMS | STR_AMD}, {3, 0, STR_ERMS | STR_AMD},
        {1, 27, STR_SSE42 | STR_ERMS | STR_AMD}, {1, 28, STR_SSE42 | STR_ERMS | STR_AMD}, {1, 29, STR_SSE42 | STR_ERMS | STR_AMD},
        {1, 12, STR_SSE42 | STR_ERMS | STR_AMD}, {1, 22, STR_SSE42 | STR_ERMS | STR_AMD}, {2, 5, STR_SSE42 | STR_ERMS | STR_AMD},
        {2, 3, STR_SSE42 | STR_ERMS | STR_AMD}, {2, 8, STR_SSE42 | STR_ERMS | STR_AMD}, {3, 5, STR_SSE42 | STR_ERMS | STR_AMD},
        {2, 16, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD}, {2, 30, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD},
        {2, 28, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD}, {2, 17, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD},
        {2, 31, STR_SSE42 | STR_AVX2 | STR_ERMS | STR_AMD},
    };

    for (size_t i = 0; i < sizeof one_missing / sizeof *one_missing; i++) {
        struct str_cpuid c = {7, AMD, 0xa60f12, V3_ECX1, V4_EBX7 | ERMS_EBX7, V3_ECX81, 0xe7};
        unsigned *word = one_missing[i].word == 1 ? &c.ecx1 : one_missing[i].word == 2 ? &c.ebx7 : &c.ecx81;
        *word &= ~B(one_missing[i].bit);
        unsigned bits = str_host_of(&c);

        if (bits != one_missing[i].keep || str_choose_for(bits) != config_of(bits) || (str_choose_for(bits)->needs & ~bits)) {
            fprintf(stderr, "FAIL hosts: without word %d bit %u: bits %#x, configuration %s\n", one_missing[i].word, one_missing[i].bit, bits, str_choose_for(bits)->name);
            exit(2);
        }

        checks++;
    }

    /* the L3's size from what cpuid says of the caches (str_cpuid_read reads it all, str_l3_kib
       believes what it may): an AMD's 0x8000001d, else its 0x80000006, anyone else's leaf 4 (a
       Broadwell-EP's L1d, L1i, L2 and 55 MB of L3), and what does not tell */
    const struct str_cpuid amd = {0x10, AMD}, intel = {0x14, INTEL}, intel_old = {2, INTEL};
    const unsigned broadwell[24] = {0x21, 0x1c0003f, 63, 0x22, 0x1c0003f, 63, 0x43, 0x1c0003f, 511, 0x63, 0x4c0003f, 45055};
    unsigned no_l3[24];

    for (int k = 0; k < 8; k++) { /* eight caches, none of the third level */
        no_l3[3 * k] = 0x43;
        no_l3[3 * k + 1] = 0x1c0003f;
        no_l3[3 * k + 2] = 511;
    }

    /* an EPYC 7B12's (strbench's cpuid): 0x80000006 the package's 256 MB, 0x8000001d a CCX's 16 */
    const unsigned rome[24] = {0x4121, 0x1c0003f, 0x3f, 0x4122, 0x1c0003f, 0x3f, 0x4143, 0x1c0003f, 0x3ff, 0x1c163, 0x3c0003f, 0x3fff};
    const unsigned none[24] = {0};
    CHECK(str_l3_kib(&amd, 0x80000021u, 0x08009140u, broadwell, rome) == 16384);
    CHECK(str_l3_kib(&amd, 0x80000021u, 0x08009140u, broadwell, none) == 262144);
    CHECK(str_l3_kib(&amd, 0x80000008u, 64u << 18, broadwell, rome) == 32768);
    CHECK(str_l3_kib(&amd, 0x80000004u, 64u << 18, broadwell, rome) == 0);
    CHECK(str_l3_kib(&intel, 0x80000008u, 0, broadwell, rome) == 56320);
    CHECK(str_l3_kib(&intel, 0x80000008u, 0, no_l3, rome) == 0);
    CHECK(str_l3_kib(&intel_old, 0x80000008u, 0, broadwell, rome) == 0);
    /* str_choose asked before the library's constructor ran (choose_first): the host's choice */
    CHECK(chosen_first && !strcmp(chosen_first, str_choose()->name));
    printf("hosts: PASS %zu machines\n", checks);
}

int main(void) {
    /* every configuration the host can execute, then the host's own choice */
    unsigned host = str_host();

    for (unsigned i = 0; i < str_nconfigs; i++) {
        if (str_configs[i].needs & EXECUTES & ~host) {
            continue;
        }

        str_table = str_configs[i].table;
        Table = &str_table;
        printf("%s: ", str_configs[i].name);
        checks = 0;
        suite(1);
    }

    str_dispatch();
    Table = &str_table;
    printf("dispatched (%s): ", str_choose()->name);
    checks = 0;
    suite(2);
    /* every slot of the first and of the best configuration replaced by every
       other implementation the host can run, one at a time: the quick suite.
       The others: the configurations' (their own copies of the entries, the
       padded twins) and every candidate there is (str_candidates), whether a
       configuration took it or not; and every kernel of the classes
       (str_kernels) in every class it may hold, one kernel at a time */
    const struct str_config *bases[2] = {&str_configs[0], str_choose()};
    size_t mixes = 0;
    checks = 0;

    for (int bi = 0; bi < 2; bi++) {
        void *base[NSLOTS];
        slots_of(&bases[bi]->table, base);

        for (unsigned k = 0; k < str_nkernels; k++) {
            char of[64];

            if (in_classes(&bases[bi]->table, &str_kernels[k], of, sizeof of)) {
                Table = &str_table;
                snprintf(mix, sizeof mix, " (%s with %s in its classes)", bases[bi]->name, str_kernels[k].name);
                suite(0);
                mixes++;
            }
        }

        for (size_t j = 0; j < NSCALAR; j++) {
            void *tried[32];
            size_t ntried = 0;

            for (unsigned k = 0; k < str_nconfigs + str_ncandidates; k++) {
                const struct str_config *from = k < str_nconfigs ? &str_configs[k] : &str_candidates[k - str_nconfigs];

                if (from->needs & EXECUTES & ~host) {
                    continue;
                }

                void *other[NSLOTS];
                slots_of(&from->table, other);
                int seen = !other[j] || other[j] == base[j];

                for (size_t m = 0; m < ntried && !seen; m++) {
                    seen = tried[m] == other[j];
                }

                if (seen) {
                    continue;
                }

                tried[ntried++] = other[j];
                void *slots[NSLOTS];
                memcpy(slots, base, sizeof slots);
                slots[j] = other[j];
                table_of(&str_table, slots);
                Table = &str_table;
                snprintf(mix, sizeof mix, " (%s with slot %zu from %s%s)", bases[bi]->name, j, k < str_nconfigs ? "" : "the candidates of ", from->name);
                suite(0);
                mixes++;
            }
        }
    }

    mix[0] = 0;
    printf("mixes: PASS %zu checks in %zu one-slot mixes of %s and %s\n", checks, mixes, bases[0]->name, bases[1]->name);
    checks = 0;
    hosts();
    checks = 0;
    entries();
    checks = 0;
    derived();
    return 0;
}
