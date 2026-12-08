/* The bench: what decides a slot of str_table on this machine.
 *
 * A slot below 513 bytes is decided on the cut mixed trace
 * (dev/lab/workload.py), a class from 513 bytes on the grid, and the table as
 * a whole is taken against glibc as dispatched (the acceptance). Every one of
 * them is a tournament of pairs: what ran against the same thing with that one
 * slot another kernel, over the same calls, so everywhere a call does not
 * reach the slot the two are one code measured twice. All of it runs under the
 * load of the same work on the other cores of the cache, every run is a
 * process of its own, and every call that writes is read back, or the stores
 * that do not read the line they write would be given that read for free.
 *
 * dev/lab/README.md states the method; dev/lab/lab.py builds this, runs it and
 * solves the table out of what it prints.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "common.h"
#include "dispatch.h"

/* glibc 2.43's string.h makes these five function-like macros, to give a const
 * argument a const return type with _Generic. Here the names are wanted as the
 * functions they are: the bench takes their addresses and has members of its
 * own by those names. */
#undef memchr
#undef strchr
#undef strrchr
#undef strpbrk
#undef strstr

/* Every count of a measurement is fixed before the run. TRACE_ITERS makes a
 * run of the cut trace some 10 ms on the machine this was written for;
 * GRID_BYTES is the calls one run of a class makes; BLOCKS_MAX is 120 runs a
 * side and LOOKS the block counts the test is taken at. */
enum { TRACE_ITERS = 2 };
enum { GRID_BYTES = 32 << 20, GRID_HALF = 32 << 20 };
enum { GRID_FROM = 9, GRID_TO = 23 };
enum { BLOCKS_MAX = 60, LOOK_COUNT = 5 };

/* The fewest calls of the trace that must enter a class slot before the bench
 * will decide it. A call of 512 bytes or less is a hundred nanoseconds or so,
 * and the bench resolves the run it is part of to a tenth of a percent at
 * best, which is some seventy microseconds: under a thousand calls the whole
 * slot is below what the measurement can see, and whatever the test then says
 * about it is about something else. */
enum { REACH_MIN = 1000 };
enum { LOADERS_MAX = 32, CANDS_MAX = 32 };
enum { GUARD = 64, CHECK_CLASS = 13, CHECK_LARGE = 20 };
/* What a caller has already done when it passes a call on to a class kernel:
 * a compare has its first CMP_KEPT bytes equal, and a search has no match in
 * its first CHR_KEPT (32 bytes, and up to 31 more to the alignment the kernel
 * starts at). The check plants its difference and its match past them. */
enum { CMP_KEPT = 64, CHR_KEPT = 64 };

static const int LOOKS[LOOK_COUNT] = {15, 23, 35, 53, 60};
static const double ALPHA = 0.05;
static const int FLIPS = 200000;
static const int FLIPS_EXACT = 20;

enum {
    OP_MEMCPY,
    OP_MEMMOVE,
    OP_MEMMOVE_OVERLAP,
    OP_MEMSET,
    OP_MEMCMP,
    OP_STRLEN,
    OP_STRCPY,
    OP_STRCAT,
    OP_STRCMP,
    OP_STRSPN,
    OP_STRCSPN,
    OP_MEMCHR,
    OP_STRNLEN,
    OP_STRSTR,
    OP_MEMMEM,
    OP_STRPBRK,
    OP_STRLCPY,
    OP_MEMPCPY,
    OP_STRLCAT,
    OP_STRNCAT,
    OP_STRSEP,
    OP_STRTOK,
    OP_STRTOK_R,
    OP_BCMP,
    OP_BZERO,
    OP_BCOPY
};

/* A call of the trace: the primitive, the length, a second and a third number
 * (a limit, the byte sought, a destination's prefix) and the two objects as
 * offsets into the pools. */
struct record {
    uint32_t op, n, k, m;
    uint64_t a, b;
};

/* A block of calls drawn for one slot the mixed trace hardly enters -- a size
 * class of one family, or a kernel behind an entry: the slot it is for, where
 * it begins among the records, how many calls it is, and how many passes over
 * it make one run. */
struct segment {
    char slot[20];
    uint32_t first, count, passes;
};

struct workload {
    const uint8_t *src;
    const uint8_t *dst_image;
    size_t src_len, dst_len;
    const struct record *trace;
    size_t calls, records;
    const struct segment *segs;
    size_t nsegs;
};

/* The library under measurement: ours through str_table, or glibc as its own
 * startup dispatched it. */
struct lib {
    const char *name;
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
    char *(*strstr)(const char *, const char *);
    void *(*memmem)(const void *, size_t, const void *, size_t);
    char *(*strpbrk)(const char *, const char *);
    size_t (*strlcpy)(char *, const char *, size_t);
    void *(*mempcpy)(void *, const void *, size_t);
    size_t (*strlcat)(char *, const char *, size_t);
    char *(*strncat)(char *, const char *, size_t);
    char *(*strsep)(char **, const char *);
    char *(*strtok)(char *, const char *);
    char *(*strtok_r)(char *, const char *, char **);
    int (*bcmp)(const void *, const void *, size_t);
    void (*bzero)(void *, size_t);
    void (*bcopy)(const void *, void *, size_t);
};

/* A function of the library by its place in the one .text it is: the kernels
 * are local symbols, so names.inc holds their offsets and the offset of
 * str_memcpy, whose address the linker did give us. */
struct named {
    const char *name;
    unsigned long at;
};

#include "names.inc"

enum { WORK_TRACE, WORK_GRID, WORK_STAND };
enum { SLOT_NONE, SLOT_SCALAR, SLOT_CLASS, SLOT_VALUE };

/* What one run does: the work, the records it replays (the whole mixed trace
 * when count is zero), the one slot it overrides, and with what. */
struct spec {
    int work;
    unsigned first, count, passes;
    int slot_kind;
    unsigned slot_off;
    unsigned slot_index;
    void *fn;
    size_t value;
    const struct lib *lib;
    int family, cls;
    uint64_t seed;
};

struct cand {
    const char *name;
    void *fn;
    size_t value;
};

/* Volatile, and so is the sum every call's result goes into: a run happens in a
 * child that reports its time and exits, and nothing of it is read after. The
 * compiler is free to drop a dead store, and dropping these would drop the
 * read-back with them. */
static volatile uint64_t sink;
static struct workload wl;
static const struct lib *ours;
static const struct lib *reference;
static int measured_cpu = -1;
static int loaders[LOADERS_MAX];
static int loader_count;
static int loader_cpus[LOADERS_MAX];
static int loader_cpu_count;
static int verbose;
static int self_test;

static void die(const char *what) {
    fprintf(stderr, "%s: %s\n", what, strerror(errno));
    exit(2);
}

static void out(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
    fflush(stdout);
}

/* Nothing of a figure is printed as a float: a ratio and a p-value go out in
 * parts per million, a time in nanoseconds, and lab.py reads them. */
static long ppm(double x) {
    return (long)(x * 1e6 + (x < 0 ? -0.5 : 0.5));
}

static uint64_t next_random(uint64_t *s) {
    uint64_t x = (*s += 0x9e3779b97f4a7c15ull);
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ x >> 27) * 0x94d049bb133111ebull;
    return x ^ x >> 31;
}

/* Each measurement seeds its inputs and its order from its own name, so it is
 * the same wherever and after whatever it runs. */
static uint64_t seed_of(const char *text) {
    uint64_t h = 0xcbf29ce484222325ull;

    for (; *text; text++) {
        h = (h ^ (uint8_t)*text) * 0x100000001b3ull;
    }

    return h;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void pin(int cpu) {
    cpu_set_t set;

    if (cpu < 0) {
        return;
    }

    CPU_ZERO(&set);
    CPU_SET(cpu, &set);

    if (sched_setaffinity(0, sizeof set, &set)) {
        die("sched_setaffinity");
    }
}

static size_t min_size(size_t a, size_t b) {
    return a < b ? a : b;
}

/* ---- the workload ---- */

static void load_workload(const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;

    if (fd < 0) {
        die(path);
    }

    if (fstat(fd, &st)) {
        die(path);
    }

    uint8_t *base = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);

    if (base == MAP_FAILED) {
        die("mmap workload");
    }

    close(fd);

    if (memcmp(base, "STRL", 4) || *(const uint32_t *)(base + 4) != 2) {
        fprintf(stderr, "%s: not a workload of version 2\n", path);
        exit(2);
    }

    const uint64_t *h = (const uint64_t *)(base + 8);
    wl.src_len = h[0];
    wl.dst_len = h[1];
    wl.calls = h[2];
    wl.records = h[3];
    wl.nsegs = h[4];
    wl.src = base + h[5];
    wl.dst_image = base + h[6];
    wl.trace = (const struct record *)(base + h[7]);
    wl.segs = (const struct segment *)(base + h[8]);
}

static const struct segment *segment_of(const char *slot) {
    for (size_t i = 0; i < wl.nsegs; i++) {
        if (!strncmp(wl.segs[i].slot, slot, sizeof wl.segs[i].slot)) {
            return &wl.segs[i];
        }
    }

    return 0;
}

/* A run's destination pool is its own: a private copy of the image, so the
 * calls that write start from the bytes the generator put there and no run
 * reads what another one left. */
static uint8_t *fresh_dst(void) {
    uint8_t *p = mmap(0, wl.dst_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (p == MAP_FAILED) {
        die("mmap destination");
    }

    memcpy(p, wl.dst_image, wl.dst_len);
    return p;
}

/* ---- the stand ---- */

/* Read back what the call wrote: a byte of every line and the last byte. An
 * ordinary store into a line that is not in the cache reads it first; rep
 * stosb, rep movsb and the non-temporal stores do not, so a bench whose
 * destination nobody reads hands those three that read for free. */
static inline uint64_t readback(const uint8_t *d, size_t n) {
    uint64_t s = 0;

    for (size_t i = 0; i < n; i += 64) {
        s += d[i];
    }

    return n ? s + d[n - 1] : s;
}

/* A pointer a call returns goes into the sum as an offset: the pools sit at
 * another address in every process, and the sum is what says two tables did
 * the same work. */
static inline uint64_t where(const void *p, const void *base) {
    return p ? (uint64_t)((const uint8_t *)p - (const uint8_t *)base) + 1 : 0;
}

static uint64_t replay(const struct lib *l, uint8_t *dst, int call, size_t first, size_t count) {
    const struct record *trace = wl.trace + first;
    const uint8_t *src = wl.src;
    size_t calls = count;
    uint64_t s = 0;

    for (size_t i = 0; i < calls; i++) {
        const struct record *r = &trace[i];
        const uint8_t *a = src + r->a;
        const uint8_t *set = src + r->b;
        uint8_t *d = dst + r->b;
        size_t n = r->n, k = r->k, m = r->m;

        if (!call) {
            s += n + k + m + r->a + r->b;
            continue;
        }

        switch (r->op) {
            case OP_MEMCPY:
                l->memcpy(d, a, n);
                s += readback(d, n);
                break;

            case OP_MEMMOVE:
                l->memmove(d, a, n);
                s += readback(d, n);
                break;

            case OP_MEMMOVE_OVERLAP:
                l->memmove(d, dst + r->a, n);
                s += readback(d, n);
                break;

            case OP_MEMSET:
                l->memset(d, (int)k, n);
                s += readback(d, n);
                break;

            case OP_MEMCMP:
                s += (unsigned)l->memcmp(a, set, n);
                break;

            case OP_STRLEN:
                s += l->strlen((const char *)a);
                break;

            case OP_STRCPY:
                l->strcpy((char *)d, (const char *)a);
                s += readback(d, n + 1);
                break;

            case OP_STRCAT:
                d[m] = 0;
                l->strcat((char *)d, (const char *)a);
                s += readback(d + m, n + 1);
                break;

            case OP_STRCMP:
                s += (unsigned)l->strcmp((const char *)a, (const char *)set);
                break;

            case OP_STRSPN:
                s += l->strspn((const char *)a, (const char *)set);
                break;

            case OP_STRCSPN:
                s += l->strcspn((const char *)a, (const char *)set);
                break;

            case OP_MEMCHR:
                s += where(l->memchr(a, (int)k, n), src);
                break;

            case OP_STRNLEN:
                s += l->strnlen((const char *)a, k);
                break;

            case OP_STRSTR:
                s += where(l->strstr((const char *)a, (const char *)set), src);
                break;

            case OP_MEMMEM:
                s += where(l->memmem(a, n, set, k), src);
                break;

            case OP_STRPBRK:
                s += where(l->strpbrk((const char *)a, (const char *)set), src);
                break;

            case OP_STRLCPY:
                s += l->strlcpy((char *)d, (const char *)a, k);
                s += readback(d, k ? min_size(n + 1, k) : 0);
                break;

            case OP_MEMPCPY:
                s += where(l->mempcpy(d, a, n), dst);
                s += readback(d, n);
                break;

            case OP_STRLCAT:
                d[m] = 0;
                s += l->strlcat((char *)d, (const char *)a, k);
                s += readback(d, min_size(k, m + n + 1));
                break;

            case OP_STRNCAT:
                d[m] = 0;
                l->strncat((char *)d, (const char *)a, k);
                s += readback(d + m, min_size(n, k) + 1);
                break;

            /* The one call whose first object it writes to: the token stands
             * in the destination pool at a, the separators in the source pool
             * at b, and the two offsets are not the same number. */
            case OP_STRSEP: {
                uint8_t *w = dst + r->a;
                char *p = (char *)w;
                w[n] = ',';
                s += where(l->strsep(&p, (const char *)set), dst);
                s += readback(w, n + 1);
                break;
            }

            case OP_STRTOK: {
                uint8_t *w = dst + r->a;
                w[n] = ',';
                s += where(l->strtok((char *)w, (const char *)set), dst);
                s += readback(w, n + 1);
                break;
            }

            case OP_STRTOK_R: {
                uint8_t *w = dst + r->a;
                char *save = 0;
                w[n] = ',';
                s += where(l->strtok_r((char *)w, (const char *)set, &save), dst);
                s += readback(w, n + 1);
                break;
            }

            case OP_BCMP:
                s += (unsigned)l->bcmp(a, set, n);
                break;

            case OP_BZERO:
                l->bzero(d, n);
                s += readback(d, n);
                break;

            default:
                l->bcopy(a, d, n);
                s += readback(d, n);
                break;
        }
    }

    return s;
}

static uint64_t run_trace(const struct lib *l, int call, size_t first, size_t count, unsigned passes) {
    uint8_t *dst = fresh_dst();
    uint64_t s = 0;
    uint64_t started = now_ns();

    for (unsigned i = 0; i < passes; i++) {
        s += replay(l, dst, call, first, count);
    }

    uint64_t took = now_ns() - started;
    sink = sink + s;
    munmap(dst, wl.dst_len);
    return took;
}

/* ---- the grid ---- */

/* One class, one function, one sequence of calls: each length drawn evenly
 * within the class, as many calls as make GRID_BYTES, the kernel called
 * itself. An overlapping copy takes the distance between the two objects
 * evenly in 1..n-1, so the first object's room is twice the class.
 *
 * Each call stands somewhere else in a pool of GRID_HALF a side, drawn evenly,
 * which also draws its offset in its page evenly. The pool is larger than the
 * L3 on purpose: a run of 32 MiB walks across it, so a call's bytes are the
 * ones the calls before it pushed out, which is what a program copying over an
 * array it does not hold in the cache does. Measured over one call's worth of
 * room instead, every call after the first would find its bytes in L1, `rep
 * movsb` and the non-temporal stores would pay their setup for nothing, and
 * the wide loop would win every class -- which is what this bench said before
 * the pool was made larger than one call. */
struct grid {
    uint8_t *base;
    uint8_t *one, *two;
    size_t one_span, two_span, total;
};

static int family_overlaps(int family) {
    return family == 1 || family == 2;
}

static size_t grid_span(size_t want) {
    return want > (size_t)GRID_HALF ? want : (size_t)GRID_HALF;
}

static void grid_open(struct grid *g, int family, int cls) {
    size_t most = (size_t)2 << cls;
    g->one_span = grid_span(family_overlaps(family) ? 2 * most : most);
    g->two_span = grid_span(most);
    g->total = g->one_span + g->two_span;
    g->base = mmap(0, g->total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);

    if (g->base == MAP_FAILED) {
        die("mmap grid");
    }

    g->one = g->base;
    g->two = g->base + g->one_span;
}

/* Somewhere in the half, with room for want bytes after it. */
static size_t grid_where(size_t span, size_t want, uint64_t *rng) {
    return (size_t)(next_random(rng) % (span - want + 1));
}

/* Where a compare meets its difference or a search its byte: in half the
   calls nowhere (n), in the other half somewhere in the second half of the
   length, so that a kernel's way out is in its time as its loop is. */
static size_t grid_exit(size_t n, uint64_t *rng) {
    uint64_t r = next_random(rng);
    return (r & 1) ? n : n / 2 + (size_t)((r >> 1) % (n - n / 2));
}

static void grid_close(struct grid *g) {
    munmap(g->base, g->total);
}

static void grid_call(int family, void *fn, struct grid *g, size_t n, uint64_t *rng, uint64_t *acc) {
    uint8_t *one, *two;

    switch (family) {
        case 0:
            one = g->one + grid_where(g->one_span, n, rng);
            two = g->two + grid_where(g->two_span, n, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(two, one, n);
            *acc += readback(two, n);
            break;

        case 1: {
            size_t delta = 1 + (size_t)(next_random(rng) % (n - 1));
            one = g->one + grid_where(g->one_span, n + delta, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(one, one + delta, n);
            *acc += readback(one, n);
            break;
        }

        case 2: {
            size_t delta = 1 + (size_t)(next_random(rng) % (n - 1));
            one = g->one + grid_where(g->one_span, n + delta, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(one + delta, one, n);
            *acc += readback(one + delta, n);
            break;
        }

        case 3:
            two = g->two + grid_where(g->two_span, n, rng);
            ((void *(*)(u8 *, int, size_t))fn)(two, (int)(n & 0xff), n);
            *acc += readback(two, n);
            break;

        case 4: {
            size_t at = grid_exit(n, rng);
            one = g->one + grid_where(g->one_span, n, rng);
            two = g->two + grid_where(g->two_span, n, rng);

            if (at < n) {
                two[at] = (uint8_t)(1 + (next_random(rng) & 1) * 0xfe);
            }

            *acc += (unsigned)((int (*)(const u8 *, const u8 *, size_t))fn)(one, two, n);
            if (at < n) {
                two[at] = 0;
            }

            break;
        }

        default: {
            size_t at = grid_exit(n, rng);
            one = g->one + grid_where(g->one_span, n, rng);

            if (at < n) {
                one[at] = 0x01;
            }

            *acc += where(((void *(*)(const u8 *, u8, size_t))fn)(one, 0x01, n), one);
            if (at < n) {
                one[at] = 0;
            }

            break;
        }
    }
}

static uint64_t run_grid(const struct spec *s) {
    struct grid g;
    size_t low = (size_t)1 << s->cls;
    uint64_t rng = s->seed, bytes = 0, acc = 0;
    grid_open(&g, s->family, s->cls);
    uint64_t started = now_ns();

    while (bytes < (uint64_t)GRID_BYTES) {
        size_t n = low + 1 + (size_t)(next_random(&rng) % low);
        bytes += n;
        grid_call(s->family, s->fn, &g, n, &rng, &acc);
    }

    uint64_t took = now_ns() - started;
    sink = sink + acc;
    grid_close(&g);
    return took;
}

/* ---- the table a run uses ---- */

static const unsigned class_offsets[6] = {
    offsetof(struct str_table, copy_no),
    offsetof(struct str_table, copy_of),
    offsetof(struct str_table, copy_ob),
    offsetof(struct str_table, fill),
    offsetof(struct str_table, cmp),
    offsetof(struct str_table, chr),
};

static const char *const family_names[6] = {"copy_no", "copy_of", "copy_ob", "fill", "cmp", "chr"};

/* How far the trace reaches into a slot. A verdict about a slot the calls
 * hardly enter is noise whatever its p-value, and the classes just under the
 * cut are such slots: the entry reads the first 192 bytes itself, so a search
 * of 512 bytes enters the class of 257 to 512 only when the byte is not in
 * them. Counting it costs one untimed replay with a shim in the slot that
 * passes the call on to the kernel the dispatch chose. */
static uint64_t reach_count;
static uint64_t trace_reach[6][GRID_FROM];
static uint64_t focus_reach[6][GRID_FROM];
static uint64_t scalar_reach[24];
static uint64_t scalar_focus[24];
static void *(*reach_copy)(u8 *, const u8 *, size_t);
static void *(*reach_fill)(u8 *, int, size_t);
static int (*reach_cmp)(const u8 *, const u8 *, size_t);
static void *(*reach_chr)(const u8 *, u8, size_t);

static void *count_copy(u8 *d, const u8 *s, size_t n) {
    reach_count++;
    return reach_copy(d, s, n);
}

static void *count_fill(u8 *d, int c, size_t n) {
    reach_count++;
    return reach_fill(d, c, n);
}

static int count_cmp(const u8 *a, const u8 *b, size_t n) {
    reach_count++;
    return reach_cmp(a, b, n);
}

static void *count_chr(const u8 *s, u8 c, size_t n) {
    reach_count++;
    return reach_chr(s, c, n);
}

/* The same for a scalar slot, which needs a shim of its own signature: a
 * primitive's entry, or a kernel one of them calls for the tail of a string,
 * for a long copy, for a set of one or two bytes. A slot the cut trace does
 * not enter cannot be decided on it either, and some of these are reached only
 * by lengths the trace does not have. */
#define SHIM(slot, ret, params, args)   \
    static ret (*reach_##slot) params;  \
    static ret count_##slot params {    \
        reach_count++;                  \
        return reach_##slot args;       \
    }

SHIM(memcpy, void *, (void *d, const void *s, size_t n), (d, s, n))
SHIM(memmove, void *, (void *d, const void *s, size_t n), (d, s, n))
SHIM(memset, void *, (void *d, int c, size_t n), (d, c, n))
SHIM(memcmp, int, (const void *a, const void *b, size_t n), (a, b, n))
SHIM(strlen, size_t, (const char *s), (s))
SHIM(strcpy, char *, (char *d, const char *s), (d, s))
SHIM(strcat, char *, (char *d, const char *s), (d, s))
SHIM(strcmp, int, (const char *a, const char *b), (a, b))
SHIM(strspn, size_t, (const char *s, const char *set), (s, set))
SHIM(strcspn, size_t, (const char *s, const char *set), (s, set))
SHIM(memchr, void *, (const void *s, int c, size_t n), (s, c, n))
SHIM(strnlen, size_t, (const char *s, size_t n), (s, n))
SHIM(strlen_tail, size_t, (const u8 *a, const u8 *s), (a, s))
SHIM(strcmp_tail, int, (const u8 *a, const u8 *b), (a, b))
SHIM(strcpy_long, void *, (u8 *d, const u8 *s, const u8 *a), (d, s, a))
SHIM(strnlen_large, size_t, (const u8 *s, const u8 *from, size_t n), (s, from, n))
SHIM(strspn_1, size_t, (const u8 *from, const u8 *s, u8 c), (from, s, c))
SHIM(strspn_2, size_t, (const u8 *from, const u8 *s, u8 c0, u8 c1), (from, s, c0, c1))
SHIM(strcspn_1, size_t, (const u8 *from, const u8 *s, u8 c), (from, s, c))
SHIM(strcspn_2, size_t, (const u8 *from, const u8 *s, u8 c0, u8 c1), (from, s, c0, c1))

struct shim {
    unsigned off;
    void *fn;
    void **saved;
};

#define SHIM_AT(slot) {offsetof(struct str_table, slot), (void *)count_##slot, (void **)&reach_##slot}

static const struct shim shims[] = {
    SHIM_AT(memcpy), SHIM_AT(memmove), SHIM_AT(memset), SHIM_AT(memcmp), SHIM_AT(strlen), SHIM_AT(strcpy), SHIM_AT(strcat), SHIM_AT(strcmp),
    SHIM_AT(strspn), SHIM_AT(strcspn), SHIM_AT(memchr), SHIM_AT(strnlen), SHIM_AT(strlen_tail), SHIM_AT(strcmp_tail), SHIM_AT(strcpy_long),
    SHIM_AT(strnlen_large), SHIM_AT(strspn_1), SHIM_AT(strspn_2), SHIM_AT(strcspn_1), SHIM_AT(strcspn_2),
};

static uint64_t reach(const struct spec *s) {
    char *t = (char *)&str_table;
    void **slot;
    str_dispatch();
    slot = (void **)(t + s->slot_off) + s->slot_index;
    reach_count = 0;

    if (s->slot_kind == SLOT_SCALAR) {
        for (unsigned i = 0; i < sizeof shims / sizeof shims[0]; i++) {
            if (shims[i].off == s->slot_off) {
                *shims[i].saved = *slot;
                *slot = shims[i].fn;
                break;
            }
        }
    } else if (s->slot_off == class_offsets[3]) {
        reach_fill = (void *(*)(u8 *, int, size_t))*slot;
        *slot = (void *)count_fill;
    } else if (s->slot_off == class_offsets[4]) {
        reach_cmp = (int (*)(const u8 *, const u8 *, size_t))*slot;
        *slot = (void *)count_cmp;
    } else if (s->slot_off == class_offsets[5]) {
        reach_chr = (void *(*)(const u8 *, u8, size_t))*slot;
        *slot = (void *)count_chr;
    } else {
        reach_copy = (void *(*)(u8 *, const u8 *, size_t))*slot;
        *slot = (void *)count_copy;
    }

    run_trace(ours, 1, s->first, s->count ? s->count : wl.calls, 1);
    return reach_count;
}

static void apply(const struct spec *s) {
    char *t = (char *)&str_table;

    switch (s->slot_kind) {
        case SLOT_SCALAR:
            *(void **)(t + s->slot_off) = s->fn;
            break;

        case SLOT_CLASS:
            ((void **)(t + s->slot_off))[s->slot_index] = s->fn;
            break;

        case SLOT_VALUE:
            *(size_t *)(t + s->slot_off) = s->value;
            break;

        default:
            break;
    }
}

static uint64_t perform(const struct spec *s) {
    str_dispatch();
    apply(s);

    if (s->work == WORK_GRID) {
        return run_grid(s);
    }

    return run_trace(s->lib ? s->lib : ours, s->work != WORK_STAND, s->first, s->count ? s->count : wl.calls,
                     s->passes ? s->passes : TRACE_ITERS);
}

/* ---- a run is a process of its own ---- */

static int child_value(uint64_t (*body)(const struct spec *), const struct spec *s, uint64_t *into) {
    int fds[2];

    if (pipe(fds)) {
        die("pipe");
    }

    pid_t pid = fork();

    if (pid < 0) {
        die("fork");
    }

    if (!pid) {
        close(fds[0]);
        pin(measured_cpu);
        uint64_t value = body(s);
        ssize_t wrote = write(fds[1], &value, sizeof value);
        _exit(wrote == sizeof value ? 0 : 3);
    }

    close(fds[1]);
    ssize_t got = read(fds[0], into, sizeof *into);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return got == (ssize_t)sizeof *into && !status;
}

static uint64_t measure(const struct spec *s) {
    uint64_t took = 0;

    if (!child_value(perform, s, &took)) {
        fprintf(stderr, "a run of %s died\n", s->work == WORK_GRID ? "the grid" : "the trace");
        exit(2);
    }

    return took;
}

/* ---- the load ---- */

/* A worker on every other core of the measured one's cache does the same work
 * the while, its times thrown away: alone is not the machine a library runs
 * on, and a kernel chosen on an idle machine is chosen for a machine no one
 * uses. */
static void load_start(const struct spec *a, const struct spec *b) {
    for (int i = 0; i < loader_cpu_count; i++) {
        pid_t pid = fork();

        if (pid < 0) {
            die("fork");
        }

        if (!pid) {
            uint64_t rng = seed_of("load") + (uint64_t)i;
            pin(loader_cpus[i]);

            for (;;) {
                perform(b && (next_random(&rng) & 1) ? b : a);
            }
        }

        loaders[loader_count++] = pid;
    }
}

static void load_stop(void) {
    for (int i = 0; i < loader_count; i++) {
        kill(loaders[i], SIGKILL);
        waitpid(loaders[i], 0, 0);
    }

    loader_count = 0;
}

/* ---- what else the machine was doing ---- */

/* A figure of a run taken while another process had the core is not the
 * machine's answer, and on a workstation that happens. Each phase reports the
 * share of the time the measured CPU, its SMT sibling and the cores the load
 * was put on were busy, read from /proc/stat: our own runs are in the first of
 * those, the rest is somebody else. */
struct busy {
    unsigned long long measured, sibling, loaders, total;
};

/* /proc/stat's line for one CPU, parsed by hand: the obvious scanf of it asks
 * glibc for long double arithmetic the bench does not link. */
static unsigned long long cpu_busy(int cpu, unsigned long long *total) {
    char text[4096], want[16];
    unsigned long long values[7] = {0};
    int fd = open("/proc/stat", O_RDONLY);
    int got;

    if (fd < 0) {
        return 0;
    }

    got = (int)read(fd, text, sizeof text - 1);
    close(fd);
    text[got > 0 ? got : 0] = 0;
    snprintf(want, sizeof want, "cpu%d ", cpu);
    const char *at = strstr(text, want);

    if (!at) {
        return 0;
    }

    at += strlen(want);

    for (int i = 0; i < 7; i++) {
        while (*at == ' ') {
            at++;
        }

        for (; *at >= '0' && *at <= '9'; at++) {
            values[i] = values[i] * 10 + (unsigned)(*at - '0');
        }
    }

    *total = 0;

    for (int i = 0; i < 7; i++) {
        *total += values[i];
    }

    return *total - values[3] - values[4];
}

static int sibling_of(int cpu) {
    char path[128], text[64];
    int fd, got, first = -1, second = -1;

    if (cpu < 0) {
        return -1;
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    fd = open(path, O_RDONLY);

    if (fd < 0) {
        return -1;
    }

    got = (int)read(fd, text, sizeof text - 1);
    close(fd);
    text[got > 0 ? got : 0] = 0;
    first = (int)strtol(text, 0, 10);
    const char *comma = strchr(text, ',');
    second = comma ? (int)strtol(comma + 1, 0, 10) : -1;
    return first == cpu ? second : first;
}

static void busy_read(struct busy *b) {
    unsigned long long total = 0;
    b->measured = measured_cpu >= 0 ? cpu_busy(measured_cpu, &total) : 0;
    b->sibling = cpu_busy(sibling_of(measured_cpu), &total);
    b->loaders = 0;

    for (int i = 0; i < loader_cpu_count; i++) {
        unsigned long long one = 0;
        b->loaders += cpu_busy(loader_cpus[i], &one);
    }

    b->total = total;
}

static void busy_report(const char *phase, const struct busy *before) {
    struct busy now;
    busy_read(&now);
    unsigned long long span = now.total - before->total;
    int loaders = loader_cpu_count ? loader_cpu_count : 1;

    if (!span) {
        return;
    }

    out("PB phase=%s measured_ppm=%ld sibling_ppm=%ld loaders_ppm=%ld", phase, ppm((double)(now.measured - before->measured) / (double)span),
        ppm((double)(now.sibling - before->sibling) / (double)span), ppm((double)(now.loaders - before->loaders) / (double)span / loaders));
}

/* ---- the test ---- */

/* A one-sided sign-flip permutation test on the blocks' log ratios: every flip
 * up to FLIPS_EXACT blocks, FLIPS drawn ones past them. With sign 1 it answers
 * for "the right side is faster", with -1 for "slower". */
static double signflip(const double *x, int n, int sign) {
    double total = 0;
    long hits = 0, tried = 0;

    for (int i = 0; i < n; i++) {
        total += sign * x[i];
    }

    if (n <= FLIPS_EXACT) {
        for (long mask = 0; mask < 1l << n; mask++) {
            double sum = 0;

            for (int i = 0; i < n; i++) {
                sum += (mask >> i & 1 ? -sign : sign) * x[i];
            }

            hits += sum <= total;
            tried++;
        }
    } else {
        uint64_t rng = seed_of("signflip") + (uint64_t)n;

        for (int f = 0; f < FLIPS; f++) {
            double sum = 0;
            uint64_t bits = 0;

            for (int i = 0; i < n; i++) {
                if (!(i & 63)) {
                    bits = next_random(&rng);
                }

                sum += (bits >> (i & 63) & 1 ? -sign : sign) * x[i];
            }

            hits += sum <= total;
            tried++;
        }
    }

    return (double)(hits + 1) / (double)(tried + 1);
}

static double mean(const double *x, int n) {
    double s = 0;

    for (int i = 0; i < n; i++) {
        s += x[i];
    }

    return n ? s / n : 0;
}

/* ---- the tournament ---- */

/* A block: one run of the leader that is not measured, then four runs, LRRL or
 * RLLR, whose two pairs give the block its value. */
static double block(const struct spec *leader, const struct spec *challenger, uint64_t *rng) {
    int first = (int)(next_random(rng) & 1);
    double r = 0;
    measure(leader);

    for (int pair = 0; pair < 2; pair++) {
        int left = pair ? !first : first;
        uint64_t one = measure(left ? leader : challenger);
        uint64_t two = measure(left ? challenger : leader);
        uint64_t took_leader = left ? one : two;
        uint64_t took_challenger = left ? two : one;
        r += log((double)took_challenger / (double)took_leader) / 2;

        if (verbose) {
            out("B leader_ns=%llu cand_ns=%llu", (unsigned long long)took_leader, (unsigned long long)took_challenger);
        }
    }

    return r;
}

/* The leader is the first candidate, every other runs against it in turn, and
 * a challenger decided faster takes the lead. The level of the j-th test is
 * Holm's in the order of the tests, ALPHA over the challengers not yet taken,
 * split over the looks: whatever the order, the chance that the lead passes to
 * a kernel that is not faster stays within ALPHA a slot. */
/* A slot's own A/A: the list it is given becomes two candidates that are one
 * kernel, so the difference the test is shown is nothing. What comes out of it
 * is this slot's share of the bench's own bias, which a slot the calls hardly
 * reach is otherwise free to mistake for its kernels. */
static int selfify(struct cand *cands, int n) {
    if (!self_test || n < 1) {
        return n;
    }

    cands[1] = cands[0];
    cands[0].name = "self.a";
    cands[1].name = "self.b";
    return 2;
}

static int tournament(const char *slot, const char *where, const struct spec *base, const struct cand *cands, int n) {
    struct busy before;
    int leader = 0, decided = 0;
    busy_read(&before);

    for (int j = 1; j < n; j++) {
        struct spec a = *base, b = *base;
        double x[BLOCKS_MAX];
        uint64_t rng = seed_of(slot) + seed_of(cands[j].name);
        int look = 0, blocks = 0, taken = 0, settled = 0;
        a.fn = cands[leader].fn;
        a.value = cands[leader].value;
        b.fn = cands[j].fn;
        b.value = cands[j].value;

        while (blocks < BLOCKS_MAX) {
            x[blocks++] = block(&a, &b, &rng);

            if (blocks != LOOKS[look]) {
                continue;
            }

            double alpha = ALPHA / (double)(n - j) / LOOK_COUNT;
            double faster = signflip(x, blocks, 1);
            double slower = signflip(x, blocks, -1);
            const char *verdict = faster < alpha ? "faster" : slower < alpha ? "slower" : "-";
            out("T slot=%s where=%s cand=%s leader=%s runs=%d ratio_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld verdict=%s", slot, where, cands[j].name,
                cands[leader].name, blocks * 2, ppm(mean(x, blocks)), ppm(faster), ppm(slower), ppm(alpha), verdict);
            look++;

            if (faster < alpha || slower < alpha) {
                taken = faster < alpha;
                settled = 1;
                break;
            }
        }

        decided += settled;

        if (taken) {
            leader = j;
        }
    }

    busy_report(slot, &before);

    /* Of the candidates the test could not tell apart, the first by the CPU's
     * facts keeps the slot, so the line says how many of the comparisons the
     * test settled: a slot it settled none of is the order's answer, not a
     * measurement's. */
    out("W slot=%s where=%s winner=%s decided=%d challengers=%d", slot, where, cands[leader].name, decided, n - 1);
    return leader;
}

/* ---- the slots and their candidates ---- */

struct scalar_slot {
    const char *name;
    unsigned off;
};

static const struct scalar_slot scalars[] = {
    {"memcpy", offsetof(struct str_table, memcpy)},
    {"memmove", offsetof(struct str_table, memmove)},
    {"memset", offsetof(struct str_table, memset)},
    {"memcmp", offsetof(struct str_table, memcmp)},
    {"strlen", offsetof(struct str_table, strlen)},
    {"strcpy", offsetof(struct str_table, strcpy)},
    {"strcat", offsetof(struct str_table, strcat)},
    {"strcmp", offsetof(struct str_table, strcmp)},
    {"strspn", offsetof(struct str_table, strspn)},
    {"strcspn", offsetof(struct str_table, strcspn)},
    {"memchr", offsetof(struct str_table, memchr)},
    {"strnlen", offsetof(struct str_table, strnlen)},
    {"strlen_tail", offsetof(struct str_table, strlen_tail)},
    {"strcmp_tail", offsetof(struct str_table, strcmp_tail)},
    {"strcpy_long", offsetof(struct str_table, strcpy_long)},
    {"strnlen_large", offsetof(struct str_table, strnlen_large)},
    {"strspn_1", offsetof(struct str_table, strspn_1)},
    {"strspn_2", offsetof(struct str_table, strspn_2)},
    {"strcspn_1", offsetof(struct str_table, strcspn_1)},
    {"strcspn_2", offsetof(struct str_table, strcspn_2)},
};

/* A threshold is a slot of the same kind whose candidates are its values.
 *
 * `scan_tables` is read by every strspn and strcspn, so the mixed trace sees
 * it. The other two belong to one kernel each and to lengths the trace does
 * not have: `fill_probe_avx2` and `copy_no_probe_avx2` race `rep stosb` and
 * `rep movsb` against their loop over a run of `part` bytes at a time, and
 * they do not race at all until the call is twice that -- 4 KiB at the
 * smallest value, 32 KiB at the largest. A call of 512 bytes or less cannot
 * tell those values apart, and a tournament of them on the trace would be a
 * tournament of nothing. They are measured where they act: the grid at
 * PROBE_CLASS, that kernel in the slot, the values as the candidates. */
static const struct scalar_slot values[] = {
    {"scan_tables", offsetof(struct str_table, scan_tables)},
    {"fill_probe", offsetof(struct str_table, fill_probe)},
    {"copy_probe", offsetof(struct str_table, copy_probe)},
};

static const char *const value_kernels[3] = {0, "fill_probe_avx2", "copy_no_probe_avx2"};
static const int value_families[3] = {0, 3, 0};
enum { PROBE_CLASS = 16 };

static const size_t value_choices[3][8] = {
    {0, 256, 512, 1024, 2048, 4096, (size_t)-1},
    {2048, 4096, 8192, 16384},
    {2048, 4096, 8192, 16384},
};

static const int value_counts[3] = {7, 4, 4};
static char value_names[3][8][24];

static const char *name_of(const void *fn) {
    const char *base = (const char *)(const void *)str_memcpy - names_anchor;
    unsigned long at = (unsigned long)((const char *)fn - base);

    for (unsigned i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (names[i].at == at) {
            return names[i].name;
        }
    }

    return "?";
}

/* A twin laid out for the JCC erratum: the library names a cloned one jcc.NAME
 * and a declared one NAME_jcc. */
static int is_jcc(const char *name) {
    size_t n = strlen(name);
    return !strncmp(name, "jcc.", 4) || (n > 4 && !strcmp(name + n - 4, "_jcc"));
}

/* The order the candidates run in: the widest instruction set first, rep before
 * SSE2, and the twins after all of them in the same order. It is a name's,
 * because the facts a kernel needs do not tell 512-bit EVEX from 256-bit. */
static int isa_rank(const char *name) {
    static const char *const sets[] = {"sse2", "rep", "sse42", "avx2", "evex", "evex512"};

    for (int i = (int)(sizeof sets / sizeof sets[0]) - 1; i >= 0; i--) {
        if (strstr(name, sets[i])) {
            return i + 1;
        }
    }

    return 0;
}

static int before(const struct cand *a, const struct cand *b) {
    int ja = is_jcc(a->name), jb = is_jcc(b->name);
    return ja != jb ? ja < jb : isa_rank(a->name) > isa_rank(b->name);
}

static void order_cands(struct cand *c, int n) {
    for (int i = 1; i < n; i++) {
        struct cand x = c[i];
        int k = i;

        while (k > 0 && before(&x, &c[k - 1])) {
            c[k] = c[k - 1];
            k--;
        }

        c[k] = x;
    }
}

static int add_cand(struct cand *into, int n, const char *name, void *fn) {
    for (int k = 0; k < n; k++) {
        if (into[k].fn == fn) {
            return n;
        }
    }

    if (n >= CANDS_MAX) {
        return n;
    }

    into[n].name = name;
    into[n].fn = fn;
    into[n].value = 0;
    return n + 1;
}

/* A slot's candidates are the ones common.h declares correct there and the CPU
 * executes, widest instruction set first, a _jcc twin only on a CPU with the
 * erratum. */
static int scalar_candidates(unsigned off, unsigned host, struct cand *into) {
    int n = 0;

    for (unsigned i = 0; i < str_ncandidates; i++) {
        const struct str_config *c = &str_candidates[i];
        void *fn = *(void *const *)((const char *)&c->table + off);
        const char *name;

        if (!fn || (c->needs & ~host)) {
            continue;
        }

        name = name_of(fn);

        if (!is_jcc(name) || (host & STR_JCC)) {
            n = add_cand(into, n, name, fn);
        }
    }

    order_cands(into, n);
    return n;
}

static int class_candidates(int family, int cls, unsigned host, struct cand *into) {
    int n = 0;

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];
        void *fn;

        if ((int)k->family != family || (k->needs & ~host) || cls < (int)k->from || cls > (int)k->to) {
            continue;
        }

        if (is_jcc(k->name) && !(host & STR_JCC)) {
            continue;
        }

        fn = k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
        n = add_cand(into, n, k->name, fn);
    }

    order_cands(into, n);
    return n;
}

/* ---- what a candidate must do before it is timed ---- */

/* The whole cut trace through a table of this one candidate: the result of
 * every call and a digest of the destination pool must be what glibc leaves,
 * which is every call the tournament will make, on the same bytes. */
static uint64_t trace_digest(const struct spec *s) {
    uint8_t *dst = fresh_dst();
    str_dispatch();
    apply(s);
    uint64_t h = replay(s->lib ? s->lib : ours, dst, 1, 0, wl.records);

    for (size_t i = 0; i < wl.dst_len; i += 64) {
        h = h * 1000003 + dst[i];
    }

    munmap(dst, wl.dst_len);
    return h;
}

/* A class kernel is checked against glibc on planted data: the whole of both
 * buffers must be left as glibc leaves them, so a byte written anywhere
 * outside the destination is caught too. It runs in the smallest classes the
 * kernel declares, where a length is cheap, and once in a large one, where the
 * non-temporal and the rep kernels take their other path. A class above that
 * is the same code with more turns of the loop and is not checked again. */
static int check_class(int family, int cls, void *fn, uint64_t *rng) {
    size_t low = (size_t)1 << cls;
    size_t span = 4 * low + PAGE_SIZE + 4 * GUARD;
    uint8_t *room = mmap(0, 3 * span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int bad = 0;

    if (room == MAP_FAILED) {
        die("mmap check");
    }

    uint8_t *a = room, *b = room + span, *w = room + 2 * span;

    for (int t = 0; t < 3 && !bad; t++) {
        size_t n = t == 2 ? 2 * low : low + 1 + (size_t)(next_random(rng) % low);
        size_t off1 = GUARD + (size_t)(next_random(rng) % PAGE_SIZE);
        size_t off2 = GUARD + (size_t)(next_random(rng) % PAGE_SIZE);
        size_t at = (size_t)(next_random(rng) % n);
        int planted = (int)(next_random(rng) & 1);

        /* A search is passed on from the SSE2 entry only when n + (s & 15) is
         * past 32: the entry has read that far itself, and the kernel starts
         * at align_down(s + 32, 32). The shortest call a class can see is
         * bound to the pointer, so the check puts the pointer where the class
         * is reachable. */
        if (family == 5 && n <= 32) {
            off1 = (off1 & ~(size_t)15) | 15;
            n = n <= 17 ? 18 : n;
        }

        for (size_t i = 0; i < span; i++) {
            a[i] = (uint8_t)(i * 7 + (size_t)t);
        }

        memset(b, 0xa5, span);

        switch (family) {
            case 0:
                memcpy(w, b, span);
                memcpy(w + off2, a + off1, n);
                ((void *(*)(u8 *, const u8 *, size_t))fn)(b + off2, a + off1, n);
                bad += memcmp(b, w, span) != 0;
                break;

            case 1:
            case 2: {
                size_t delta = 1 + (size_t)(next_random(rng) % (n - 1));
                size_t d = off1 + (family == 2 ? delta : 0);
                size_t s = off1 + (family == 1 ? delta : 0);
                memcpy(w, a, span);
                memmove(w + d, w + s, n);
                ((void *(*)(u8 *, const u8 *, size_t))fn)(a + d, a + s, n);
                bad += memcmp(a, w, span) != 0;
                break;
            }

            case 3:
                memcpy(w, b, span);
                memset(w + off2, 0x5c, n);
                ((void *(*)(u8 *, int, size_t))fn)(b + off2, 0x5c, n);
                bad += memcmp(b, w, span) != 0;
                break;

            case 4: {
                /* The caller has compared the first 64 bytes equal before it
                 * passes a compare on, and the kernel may start past them. */
                memcpy(b + off2, a + off1, n);

                if (planted && n > CMP_KEPT) {
                    size_t where_at = CMP_KEPT + at % (n - CMP_KEPT);
                    b[off2 + where_at] = (uint8_t)(b[off2 + where_at] ^ 0x80);
                }

                memcpy(w, b, span);
                int got = ((int (*)(const u8 *, const u8 *, size_t))fn)(a + off1, b + off2, n);
                int want = memcmp(a + off1, b + off2, n);
                bad += (got < 0) != (want < 0) || (got > 0) != (want > 0) || memcmp(b, w, span) != 0;
                break;
            }

            default: {
                /* A search is passed on with no match before the next 16-byte
                 * boundary past 32 bytes of the pointer, and the kernel starts
                 * at align_down(s + 32, 32). */
                memset(a, 'z', span);

                if (planted && n > CHR_KEPT) {
                    a[off1 + CHR_KEPT + at % (n - CHR_KEPT)] = 0x01;
                }

                memcpy(w, a, span);
                const void *got = ((void *(*)(const u8 *, u8, size_t))fn)(a + off1, 0x01, n);
                const void *want = memchr(a + off1, 0x01, n);
                bad += got != want || memcmp(a, w, span) != 0;
                break;
            }
        }
    }

    munmap(room, 3 * span);
    return !bad;
}

/* ---- the host ---- */

static unsigned host_facts(void) {
    struct str_cpuid c;
    str_cpuid_read(&c);
    return str_host_of(&c);
}

/* ---- the phases ---- */

static int wanted_slot(const char *slot, char **only, int n) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(slot, only[i])) {
            return 1;
        }
    }

    return !n;
}

static void class_name(char *into, size_t size, int family, int cls) {
    snprintf(into, size, "%s.%d", family_names[family], cls);
}

static void phase_trace(unsigned host, char **only, int nonly) {
    struct spec base, load;
    memset(&base, 0, sizeof base);
    base.work = WORK_TRACE;
    base.lib = ours;
    load = base;

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);
        struct spec s = base;
        const char *where = "trace";

        if (n < 2 || !wanted_slot(scalars[i].name, only, nonly)) {
            continue;
        }

        s.slot_kind = SLOT_SCALAR;
        s.slot_off = scalars[i].off;

        /* A kernel the cut trace does not enter is in the same place as a class
         * it does not reach, and it takes the same way out: the block drawn
         * for it, which holds the calls that do enter it. What reaches these
         * is a shape the mixed distribution is short of, not a length the cut
         * took away -- a set of one or two bytes with a long run of them to
         * skip, a string with no end in its first hundred bytes. */
        if (scalar_reach[i] < REACH_MIN) {
            const struct segment *seg = segment_of(scalars[i].name);

            if (!seg || scalar_focus[i] < REACH_MIN) {
                out("S slot=%s where=none reach=%llu focus=%llu under=%d", scalars[i].name, (unsigned long long)scalar_reach[i],
                    (unsigned long long)scalar_focus[i], REACH_MIN);
                continue;
            }

            where = "focus";
            s.first = seg->first;
            s.count = seg->count;
            s.passes = seg->passes;
        }

        load_start(&load, 0);
        tournament(scalars[i].name, where, &s, cands, selfify(cands, n));
        load_stop();
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls < GRID_FROM; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            struct spec s = base;
            const char *where = "trace";
            char slot[64];
            class_name(slot, sizeof slot, family, cls);

            if (n < 2 || !wanted_slot(slot, only, nonly)) {
                continue;
            }

            s.slot_kind = SLOT_CLASS;
            s.slot_off = class_offsets[family];
            s.slot_index = (unsigned)cls;

            /* The mixed trace decides a class it enters REACH_MIN times or
             * more. Below that its verdict would be a verdict about the noise,
             * and the block drawn for the class takes over: the same pools and
             * the same entry, the lengths all inside the class. A class
             * neither of them enters is one no entry of this configuration can
             * reach -- the compare of 200 bytes whose first 64 differ, the
             * copy of 100 the entry does itself -- and its kernel is never
             * called, whichever it is: the order keeps that slot. */
            if (trace_reach[family][cls] < REACH_MIN) {
                const struct segment *seg = segment_of(slot);

                if (!seg || focus_reach[family][cls] < REACH_MIN) {
                    out("S slot=%s where=none reach=%llu focus=%llu under=%d", slot, (unsigned long long)trace_reach[family][cls],
                        (unsigned long long)focus_reach[family][cls], REACH_MIN);
                    continue;
                }

                where = "focus";
                s.first = seg->first;
                s.count = seg->count;
                s.passes = seg->passes;
            }

            load_start(&load, 0);
            tournament(slot, where, &s, cands, selfify(cands, n));
            load_stop();
        }
    }

    /* A threshold's leader is the value the table already has, so that a
     * tournament that decides nothing leaves it where it was. */
    for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
        struct cand cands[CANDS_MAX];
        struct spec s = base;
        size_t have = *(const size_t *)((const char *)&str_table + values[i].off);
        int n = 0;

        if (value_kernels[i] || !wanted_slot(values[i].name, only, nonly)) {
            continue;
        }

        for (int k = -1; k < value_counts[i]; k++) {
            size_t value = k < 0 ? have : value_choices[i][k];

            if (k >= 0 && value == have) {
                continue;
            }

            snprintf(value_names[i][n], sizeof value_names[i][n], "%zu", value);
            cands[n].name = value_names[i][n];
            cands[n].fn = 0;
            cands[n].value = value;
            n++;
        }

        s.slot_kind = SLOT_VALUE;
        s.slot_off = values[i].off;
        load_start(&load, 0);
        tournament(values[i].name, "trace", &s, cands, selfify(cands, n));
        load_stop();
    }
}

static void phase_grid(unsigned host, char **only, int nonly) {
    for (int family = 0; family < 6; family++) {
        for (int cls = GRID_FROM; cls <= GRID_TO; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            struct spec s, load;
            char slot[64];
            class_name(slot, sizeof slot, family, cls);

            if (n < 2 || !wanted_slot(slot, only, nonly)) {
                continue;
            }

            memset(&s, 0, sizeof s);
            s.work = WORK_GRID;
            s.family = family;
            s.cls = cls;
            s.seed = seed_of(slot);
            load = s;
            load.fn = cands[0].fn;
            load.seed = s.seed + 1;
            load_start(&load, 0);
            tournament(slot, "grid", &s, cands, selfify(cands, n));
            load_stop();
        }
    }
}

static void *kernel_named(const char *name, unsigned host) {
    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];

        if (strcmp(k->name, name) || (k->needs & ~host)) {
            continue;
        }

        return k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
    }

    return 0;
}

/* The thresholds of the two probe kernels, on the grid in a class where every
 * one of their values races: the run is one kernel called directly, as the
 * grid's runs are, and the slot the tournament overrides is the threshold that
 * kernel reads. */
static void phase_probes(unsigned host, char **only, int nonly) {
    for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
        struct cand cands[CANDS_MAX];
        struct spec s, load;
        size_t have = *(const size_t *)((const char *)&str_table + values[i].off);
        void *fn = value_kernels[i] ? kernel_named(value_kernels[i], host) : 0;
        int n = 0;

        if (!value_kernels[i] || !wanted_slot(values[i].name, only, nonly)) {
            continue;
        }

        if (!fn) {
            out("S slot=%s where=grid reach=0 focus=0 under=%d", values[i].name, REACH_MIN);
            continue;
        }

        for (int k = -1; k < value_counts[i]; k++) {
            size_t value = k < 0 ? have : value_choices[i][k];

            if (k >= 0 && value == have) {
                continue;
            }

            snprintf(value_names[i][n], sizeof value_names[i][n], "%zu", value);
            cands[n].name = value_names[i][n];
            cands[n].fn = fn;
            cands[n].value = value;
            n++;
        }

        memset(&s, 0, sizeof s);
        s.work = WORK_GRID;
        s.family = value_families[i];
        s.cls = PROBE_CLASS;
        s.seed = seed_of(values[i].name);
        s.slot_kind = SLOT_VALUE;
        s.slot_off = values[i].off;
        load = s;
        load.fn = fn;
        load.value = have;
        load.seed = s.seed + 1;
        load_start(&load, 0);
        tournament(values[i].name, "grid", &s, cands, selfify(cands, n));
        load_stop();
    }
}

static int check_classes_of(const struct str_kernel *k, int *into) {
    int n = 0;

    for (int cls = (int)k->from; cls <= (int)k->to && cls <= CHECK_CLASS; cls++) {
        into[n++] = cls;
    }

    if ((int)k->to > CHECK_CLASS) {
        into[n++] = (int)k->to < CHECK_LARGE ? (int)k->to : CHECK_LARGE;
    }

    return n;
}

static void phase_validate(unsigned host) {
    struct spec ref;
    uint64_t digest = 0;
    int bad = 0;
    memset(&ref, 0, sizeof ref);
    ref.work = WORK_TRACE;
    ref.lib = reference;

    if (!child_value(trace_digest, &ref, &digest)) {
        out("V reference=glibc FAILED");
        exit(1);
    }

    out("V reference=glibc digest=0x%llx", (unsigned long long)digest);

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);

        for (int k = 0; k < n; k++) {
            struct spec s;
            uint64_t got = 0;
            memset(&s, 0, sizeof s);
            s.work = WORK_TRACE;
            s.lib = ours;
            s.slot_kind = SLOT_SCALAR;
            s.slot_off = scalars[i].off;
            s.fn = cands[k].fn;
            int ok = child_value(trace_digest, &s, &got) && got == digest;
            bad += !ok;

            if (!ok || verbose) {
                out("V slot=%s cand=%s %s", scalars[i].name, cands[k].name, ok ? "ok" : "WRONG");
            }
        }
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls < GRID_FROM; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            char slot[64];
            class_name(slot, sizeof slot, family, cls);

            for (int k = 0; k < n; k++) {
                struct spec s;
                uint64_t got = 0;
                memset(&s, 0, sizeof s);
                s.work = WORK_TRACE;
                s.lib = ours;
                s.slot_kind = SLOT_CLASS;
                s.slot_off = class_offsets[family];
                s.slot_index = (unsigned)cls;
                s.fn = cands[k].fn;
                int ok = child_value(trace_digest, &s, &got) && got == digest;
                bad += !ok;

                if (!ok || verbose) {
                    out("V slot=%s cand=%s %s", slot, cands[k].name, ok ? "ok" : "WRONG");
                }
            }
        }
    }

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];
        uint64_t rng = seed_of(k->name);
        int classes[GRID_TO + 4];
        int n = check_classes_of(k, classes);
        void *fn = k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;

        if ((k->needs & ~host) || (is_jcc(k->name) && !(host & STR_JCC))) {
            continue;
        }

        for (int c = 0; c < n; c++) {
            int ok = check_class((int)k->family, classes[c], fn, &rng);
            bad += !ok;

            if (!ok || verbose) {
                out("V kernel=%s class=%d %s", k->name, classes[c], ok ? "ok" : "WRONG");
            }
        }
    }

    out("V done bad=%d", bad);

    if (bad) {
        exit(1);
    }
}

/* The acceptance: the table as it ships against glibc as dispatched, over the
 * whole cut trace, a process a run, under the load of the same A/B. The figure
 * is net of the stand, which is the same loop over the same calls with nothing
 * in the call's place. */
static void phase_accept(void) {
    struct spec a, b, stand;
    double x[BLOCKS_MAX];
    uint64_t rng = seed_of("accept"), stand_ns = 0, ours_ns = 0, other_ns = 0;
    int blocks = 0, look = 0, stands = 0;
    memset(&a, 0, sizeof a);
    a.work = WORK_TRACE;
    a.lib = ours;
    b = a;
    b.lib = reference;
    stand = a;
    stand.work = WORK_STAND;
    load_start(&a, &b);

    while (blocks < BLOCKS_MAX) {
        int first = (int)(next_random(&rng) & 1);
        double r = 0;
        stand_ns += measure(&stand);
        stands++;
        measure(&b);

        for (int pair = 0; pair < 2; pair++) {
            int left = pair ? !first : first;
            uint64_t one = measure(left ? &a : &b);
            uint64_t two = measure(left ? &b : &a);
            uint64_t took_ours = left ? one : two;
            uint64_t took_other = left ? two : one;
            ours_ns += took_ours;
            other_ns += took_other;
            r += log((double)took_ours / (double)took_other) / 2;
        }

        x[blocks++] = r;

        if (blocks != LOOKS[look]) {
            continue;
        }

        double alpha = ALPHA / LOOK_COUNT;
        double faster = signflip(x, blocks, 1);
        double slower = signflip(x, blocks, -1);
        const char *verdict = faster < alpha ? "ours faster" : slower < alpha ? "ours slower" : "-";
        double runs = (double)(blocks * 2);
        double mine = (double)ours_ns / runs, theirs = (double)other_ns / runs, empty = (double)stand_ns / (double)stands;
        out("A runs=%d ratio_ppm=%ld net_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld ours_ns=%llu glibc_ns=%llu stand_ns=%llu verdict=%s",
            blocks * 2, ppm(mean(x, blocks)), ppm((mine - theirs) / (theirs - empty)), ppm(faster), ppm(slower), ppm(alpha),
            (unsigned long long)mine, (unsigned long long)theirs, (unsigned long long)empty, verdict);
        look++;

        if (faster < alpha || slower < alpha) {
            break;
        }
    }

    load_stop();
}

/* The shipped table against itself: two candidates that are one function, so
 * the two sides are the same code measured twice. What it says is what this
 * bench can resolve, and it must come out undecided. */
static void phase_aa(void) {
    struct cand cands[2] = {{"ours", 0, 0}, {"ours", 0, 0}};
    struct spec s;
    memset(&s, 0, sizeof s);
    s.work = WORK_TRACE;
    s.lib = ours;
    load_start(&s, 0);
    tournament("aa", "trace", &s, cands, 2);
    load_stop();
}

/* The same thing measured again and again: what a figure of this bench can
 * resolve is the spread of this, and an A/A of two candidates that are one
 * function must come out undecided. */
static void phase_probe(int times) {
    struct spec s, stand;
    memset(&s, 0, sizeof s);
    s.work = WORK_TRACE;
    s.lib = ours;
    stand = s;
    stand.work = WORK_STAND;

    for (int i = 0; i < times; i++) {
        out("P run=%d trace_ns=%llu stand_ns=%llu", i, (unsigned long long)measure(&s), (unsigned long long)measure(&stand));
    }
}

static uint64_t reach_in(struct spec *s, const struct segment *seg) {
    uint64_t got = 0;

    if (seg) {
        s->first = seg->first;
        s->count = seg->count;
    }

    return child_value(reach, s, &got) ? got : 0;
}

static uint64_t scalar_reach_of(unsigned off, const struct segment *seg) {
    struct spec s;
    memset(&s, 0, sizeof s);
    s.slot_kind = SLOT_SCALAR;
    s.slot_off = off;
    return reach_in(&s, seg);
}

static uint64_t reach_of(int family, int cls, const struct segment *seg) {
    struct spec s;
    memset(&s, 0, sizeof s);
    s.slot_kind = SLOT_CLASS;
    s.slot_off = class_offsets[family];
    s.slot_index = (unsigned)cls;
    return reach_in(&s, seg);
}

static void phase_list(unsigned host) {
    char text[2048];

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);
        size_t at = 0;

        for (int k = 0; k < n; k++) {
            at += (size_t)snprintf(text + at, sizeof text - at, k ? ",%s" : "%s", cands[k].name);
        }

        const struct segment *seg = segment_of(scalars[i].name);
        scalar_reach[i] = scalar_reach_of(scalars[i].off, 0);
        scalar_focus[i] = seg ? scalar_reach_of(scalars[i].off, seg) : 0;
        out("C slot=%s where=trace cands=%s reach=%llu focus=%llu of=%u", scalars[i].name, n ? text : "-", (unsigned long long)scalar_reach[i],
            (unsigned long long)scalar_focus[i], seg ? seg->count : 0);
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls <= GRID_TO; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            char slot[64];
            size_t at = 0;
            class_name(slot, sizeof slot, family, cls);

            if (!n) {
                continue;
            }

            for (int k = 0; k < n; k++) {
                at += (size_t)snprintf(text + at, sizeof text - at, k ? ",%s" : "%s", cands[k].name);
            }

            if (cls < GRID_FROM) {
                const struct segment *seg = segment_of(slot);
                trace_reach[family][cls] = reach_of(family, cls, 0);
                focus_reach[family][cls] = seg ? reach_of(family, cls, seg) : 0;
                out("C slot=%s where=trace cands=%s reach=%llu focus=%llu of=%u", slot, text, (unsigned long long)trace_reach[family][cls],
                    (unsigned long long)focus_reach[family][cls], seg ? seg->count : 0);
            } else {
                out("C slot=%s where=grid cands=%s", slot, text);
            }
        }
    }

    for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
        size_t have = *(const size_t *)((const char *)&str_table + values[i].off);
        size_t at = (size_t)snprintf(text, sizeof text, "%zu", have);

        for (int k = 0; k < value_counts[i]; k++) {
            if (value_choices[i][k] != have) {
                at += (size_t)snprintf(text + at, sizeof text - at, ",%zu", value_choices[i][k]);
            }
        }

        out("C slot=%s where=%s cands=%s", values[i].name, value_kernels[i] ? "grid" : "trace", text);
    }
}

/* ---- ours and glibc ---- */

static size_t glibc_strlcpy(char *d, const char *s, size_t n) {
    return strlcpy(d, s, n);
}

static size_t glibc_strlcat(char *d, const char *s, size_t n) {
    return strlcat(d, s, n);
}

static void glibc_bzero(void *d, size_t n) {
    memset(d, 0, n);
}

static void glibc_bcopy(const void *s, void *d, size_t n) {
    memmove(d, s, n);
}

static const struct lib lib_glibc = {
    "glibc",
    memcpy,
    memmove,
    memset,
    memcmp,
    strlen,
    strcpy,
    strcat,
    strcmp,
    strspn,
    strcspn,
    memchr,
    strnlen,
    strstr,
    memmem,
    strpbrk,
    glibc_strlcpy,
    mempcpy,
    glibc_strlcat,
    strncat,
    strsep,
    strtok,
    strtok_r,
    bcmp,
    glibc_bzero,
    glibc_bcopy,
};

static const struct lib lib_ours = {
    "ours",
    str_memcpy,
    str_memmove,
    str_memset,
    str_memcmp,
    str_strlen,
    str_strcpy,
    str_strcat,
    str_strcmp,
    str_strspn,
    str_strcspn,
    str_memchr,
    str_strnlen,
    str_strstr,
    str_memmem,
    str_strpbrk,
    str_strlcpy,
    str_mempcpy,
    str_strlcat,
    str_strncat,
    str_strsep,
    str_strtok,
    str_strtok_r,
    str_bcmp,
    str_bzero,
    str_bcopy,
};

static void parse_cpus(const char *text, int *into, int *count) {
    *count = 0;

    while (*text && *count < LOADERS_MAX) {
        char *end;
        long v = strtol(text, &end, 10);

        if (end == text) {
            break;
        }

        into[(*count)++] = (int)v;
        text = *end ? end + 1 : end;
    }
}

static void report_host(void) {
    const struct str_config *config = str_choose();
    out("H facts=0x%x config=%s cpu=%d loaders=%d calls=%zu iters=%d grid_bytes=%d blocks=%zu block_calls=%zu", host_facts(), config->name,
        measured_cpu, loader_cpu_count, wl.calls, TRACE_ITERS, GRID_BYTES, wl.nsegs, wl.records - wl.calls);
    out("G memcpy=%p memmove=%p memset=%p memcmp=%p strlen=%p strcpy=%p strcmp=%p memchr=%p", (void *)lib_glibc.memcpy, (void *)lib_glibc.memmove,
        (void *)lib_glibc.memset, (void *)lib_glibc.memcmp, (void *)lib_glibc.strlen, (void *)lib_glibc.strcpy, (void *)lib_glibc.strcmp,
        (void *)lib_glibc.memchr);
}

int main(int argc, char **argv) {
    const char *path = "workload.bin";
    char *only[64];
    int nonly = 0;
    int do_list = 0, do_validate = 0, do_trace = 0, do_grid = 0, do_accept = 0, do_aa = 0, probe = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (!strcmp(arg, "--workload") && i + 1 < argc) {
            path = argv[++i];
        } else if (!strcmp(arg, "--cpu") && i + 1 < argc) {
            measured_cpu = atoi(argv[++i]);
        } else if (!strcmp(arg, "--workers") && i + 1 < argc) {
            parse_cpus(argv[++i], loader_cpus, &loader_cpu_count);
        } else if (!strcmp(arg, "--slots") && i + 1 < argc) {
            char *text = argv[++i];

            while (*text && nonly < 64) {
                char *comma = strchr(text, ',');
                only[nonly++] = text;

                if (!comma) {
                    break;
                }

                *comma = 0;
                text = comma + 1;
            }
        } else if (!strcmp(arg, "--list")) {
            do_list = 1;
        } else if (!strcmp(arg, "--validate")) {
            do_validate = 1;
        } else if (!strcmp(arg, "--trace")) {
            do_trace = 1;
        } else if (!strcmp(arg, "--grid")) {
            do_grid = 1;
        } else if (!strcmp(arg, "--accept")) {
            do_accept = 1;
        } else if (!strcmp(arg, "--selftest")) {
            self_test = 1;
        } else if (!strcmp(arg, "--aa")) {
            do_aa = 1;
        } else if (!strcmp(arg, "--probe") && i + 1 < argc) {
            probe = atoi(argv[++i]);
        } else if (!strcmp(arg, "--verbose")) {
            verbose = 1;
        } else {
            fprintf(stderr, "unknown argument: %s\n", arg);
            return 2;
        }
    }

    ours = &lib_ours;
    reference = &lib_glibc;
    load_workload(path);
    str_dispatch();
    unsigned host = host_facts();

    if (!do_list && !do_validate && !do_trace && !do_grid && !do_accept && !do_aa && !probe) {
        do_validate = do_trace = do_grid = do_accept = 1;
    }

    report_host();
    struct busy before;
    busy_read(&before);
    phase_list(host);

    if (do_list) {
        return 0;
    }

    if (probe) {
        load_start(&(struct spec){.work = WORK_TRACE, .lib = ours}, 0);
        phase_probe(probe);
        load_stop();
    }

    if (do_validate) {
        phase_validate(host);
    }

    if (do_aa) {
        phase_aa();
    }

    if (do_trace) {
        phase_trace(host, only, nonly);
    }

    if (do_grid) {
        phase_grid(host, only, nonly);
        phase_probes(host, only, nonly);
    }

    if (do_accept) {
        phase_accept();
    }

    busy_report("all", &before);
    out("E sink=0x%llx", (unsigned long long)sink);
    return 0;
}
