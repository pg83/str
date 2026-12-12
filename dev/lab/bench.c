/* The bench: what decides a slot of str_table on this machine.
 *
 * A slot below 513 bytes is decided on the cut mixed trace
 * (dev/lab/workload.py), a class from 513 bytes on the grid, and the table as
 * a whole is taken against glibc as dispatched (the acceptance: both cut and
 * full traces with the large tail, plus per-primitive slices).
 *
 * Every measurement runs under stationary load across every physical core of
 * the same cache/core type and its SMT sibling. Within each comparison or
 * acceptance slice, memory is allocated and warmed once so both sides share
 * the same physical pages, warm TLB, and steady-state cache without per-block
 * mmap churn; arms are timed with CLOCK_THREAD_CPUTIME_ID and preempted blocks
 * are retried. Background loaders allocate their working memory once and start
 * at randomized offsets before looping. Every writing call is read back.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "str_abi.h"

/* glibc 2.43's string.h makes these five function-like macros with _Generic.
 * Here the names are wanted as plain functions. */
#undef memchr
#undef strchr
#undef strrchr
#undef strpbrk
#undef strstr

enum { TRACE_ITERS = 2 };
enum { GRID_BYTES = 32 << 20, GRID_HALF = 32 << 20 };
enum { GRID_FROM = 9, GRID_TO = 23 };
enum { BLOCKS_MAX = 60, LOOK_COUNT = 5 };
enum { REACH_MIN = 1000, TRACE_SHARE_MIN = 20000 };
enum { DELAY_Q = 256, DELAY_BYTES = 2 << 20 };
enum { MAX_CPUS = 256, CANDS_MAX = 32, SLOTS_MAX = 256 };
enum { CHECK_CLASS = 13, CHECK_LARGE = 20 };
enum { CMP_KEPT = 64, CHR_KEPT = 64 };
enum { SEG_BIG = 1 };

static const int LOOKS[LOOK_COUNT] = {15, 23, 35, 53, 60};
static const double ALPHA = 0.05;
static const double RES_BAND = 0.004;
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

struct record {
    uint32_t op, n, k, m;
    uint64_t a, b;
};

struct segment {
    char slot[20];
    uint32_t first, count, passes, flags;
};

struct workload {
    const uint8_t *src;
    const uint8_t *dst_image;
    size_t src_len, dst_len, big_src, big_dst;
    const struct record *trace;
    size_t calls, records;
    const struct segment *segs;
    size_t nsegs;
};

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

struct named {
    const char *name;
    unsigned long at;
};

#include "names.inc"

enum { WORK_TRACE, WORK_GRID, WORK_STAND };
enum { SLOT_NONE, SLOT_SCALAR, SLOT_CLASS, SLOT_VALUE };
enum { BG_TRACE, BG_GRID, BG_ACCEPT };

struct spec {
    int work;
    unsigned first, count, passes;
    int big;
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

struct pool_ctrl {
    _Atomic int next_slot;
    _Atomic int done_workers;
    _Atomic int ready_loaders;
    _Atomic int stop_load;
};

static volatile uint64_t sink;
static struct workload wl;
static const struct lib *ours;
static const struct lib *reference;

static int measured_cpu = -1;
static size_t measured_l3_bytes = 16 << 20;
static int measured_sib = -1;
static int phys_cpus[MAX_CPUS];
static int smt_cpus[MAX_CPUS];
static int phys_count;
static int workers_explicit;
static const char *workers_arg;
static int use_smt = 1;
static int use_parallel = 1;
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

static long ppm(double x) {
    return (long)(x * 1e6 + (x < 0 ? -0.5 : 0.5));
}

static uint64_t next_random(uint64_t *s) {
    uint64_t x = (*s += 0x9e3779b97f4a7c15ull);
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ x >> 27) * 0x94d049bb133111ebull;
    return x ^ x >> 31;
}

static uint64_t seed_of(const char *text) {
    uint64_t h = 0xcbf29ce484222325ull;

    for (; *text; text++) {
        h = (h ^ (uint8_t)*text) * 0x100000001b3ull;
    }

    return h;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static int was_preempted(uint64_t m0, uint64_t c0) {
    uint64_t md = mono_ns() - m0;
    uint64_t cd = now_ns() - c0;
    return md > cd && (md - cd) * 33 > md;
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

/* ---- sysfs topology ---- */

static int read_file_str(const char *path, char *buf, size_t sz) {
    int fd = open(path, O_RDONLY);

    if (fd < 0) {
        return 0;
    }

    ssize_t got = read(fd, buf, sz - 1);
    close(fd);

    if (got <= 0) {
        return 0;
    }

    buf[got] = 0;

    while (got > 0 && (buf[got - 1] == '\n' || buf[got - 1] == '\r' || buf[got - 1] == ' ')) {
        buf[--got] = 0;
    }

    return 1;
}

static int sibling_of(int cpu) {
    char path[128], text[64];

    if (cpu < 0) {
        return -1;
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);

    if (!read_file_str(path, text, sizeof text)) {
        return -1;
    }

    char *end = 0;
    long first = strtol(text, &end, 10);

    if (end == text || (*end != ',' && *end != '-')) {
        return -1;
    }

    long second = strtol(end + 1, 0, 10);

    if (second == first) {
        return -1;
    }

    return (int)(first == cpu ? second : first);
}

static long l3_size_kb(int cpu) {
    char path[128], text[64];

    if (cpu < 0) {
        return -1;
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index3/size", cpu);

    if (!read_file_str(path, text, sizeof text)) {
        return -1;
    }

    char *end = 0;
    long v = strtol(text, &end, 10);

    if (end == text) {
        return -1;
    }

    if (*end == 'M' || *end == 'm') {
        v *= 1024;
    }

    return v;
}

static long core_type_of(int cpu) {
    char path[128], text[64];

    if (cpu < 0) {
        return -1;
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_type", cpu);

    if (!read_file_str(path, text, sizeof text)) {
        return -1;
    }

    return strtol(text, 0, 0);
}

static void parse_cpu_list(const char *text, int *into, int *count) {
    *count = 0;

    while (*text && *count < MAX_CPUS) {
        char *end;
        long v = strtol(text, &end, 10);

        if (end == text) {
            break;
        }

        into[(*count)++] = (int)v;
        text = *end ? end + 1 : end;
    }
}

static void discover_topology(void) {
    cpu_set_t allowed;
    unsigned char seen[MAX_CPUS];
    memset(seen, 0, sizeof seen);

    if (sched_getaffinity(0, sizeof allowed, &allowed)) {
        die("sched_getaffinity");
    }

    if (measured_cpu < 0) {
        long best_l3 = -2;

        for (int c = 0; c < MAX_CPUS; c++) {
            if (!CPU_ISSET(c, &allowed)) {
                continue;
            }

            long l3 = l3_size_kb(c);

            if (measured_cpu < 0 || l3 > best_l3) {
                measured_cpu = c;
                best_l3 = l3;
            }
        }

        if (measured_cpu < 0) {
            measured_cpu = 0;
        }
    }

    if (measured_cpu >= MAX_CPUS || !CPU_ISSET(measured_cpu, &allowed)) {
        fprintf(stderr, "cpu %d is not in allowed affinity set\n", measured_cpu);
        exit(2);
    }

    int sib0 = sibling_of(measured_cpu);

    if (sib0 < 0 || sib0 >= MAX_CPUS || !CPU_ISSET(sib0, &allowed)) {
        sib0 = -1;
    }

    phys_count = 0;
    phys_cpus[phys_count] = measured_cpu;
    smt_cpus[phys_count] = sib0;
    phys_count++;
    seen[measured_cpu] = 1;

    if (sib0 >= 0) {
        seen[sib0] = 1;
    }

    measured_sib = sib0;
    long my_l3 = l3_size_kb(measured_cpu);

    if (my_l3 > 0) {
        measured_l3_bytes = (size_t)my_l3 << 10;
    }

    if (workers_explicit && strcmp(workers_arg, "auto")) {
        int list[MAX_CPUS], n = 0;
        parse_cpu_list(workers_arg, list, &n);

        for (int i = 0; i < n && phys_count < MAX_CPUS; i++) {
            int c = list[i];

            if (c < 0 || c >= MAX_CPUS || seen[c] || !CPU_ISSET(c, &allowed)) {
                continue;
            }

            int sib = sibling_of(c);

            if (sib < 0 || sib >= MAX_CPUS || seen[sib] || !CPU_ISSET(sib, &allowed)) {
                sib = -1;
            }

            phys_cpus[phys_count] = c;
            smt_cpus[phys_count] = sib;
            phys_count++;
            seen[c] = 1;

            if (sib >= 0) {
                seen[sib] = 1;
            }
        }

        return;
    }

    long want_l3 = l3_size_kb(measured_cpu);
    long want_type = core_type_of(measured_cpu);

    for (int c = 0; c < MAX_CPUS && phys_count < MAX_CPUS; c++) {
        if (seen[c] || !CPU_ISSET(c, &allowed)) {
            continue;
        }

        if (want_l3 > 0 && l3_size_kb(c) != want_l3) {
            continue;
        }

        if (want_type >= 0 && core_type_of(c) != want_type) {
            continue;
        }

        int sib = sibling_of(c);

        if (sib < 0 || sib >= MAX_CPUS || seen[sib] || !CPU_ISSET(sib, &allowed)) {
            sib = -1;
        }

        phys_cpus[phys_count] = c;
        smt_cpus[phys_count] = sib;
        phys_count++;
        seen[c] = 1;

        if (sib >= 0) {
            seen[sib] = 1;
        }
    }
}

static int count_smt_cpus(void) {
    int n = 0;

    if (!use_smt) {
        return 0;
    }

    for (int i = 0; i < phys_count; i++) {
        if (smt_cpus[i] >= 0) {
            n++;
        }
    }

    return n;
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

    if (memcmp(base, "STRL", 4) || *(const uint32_t *)(base + 4) != 3) {
        fprintf(stderr, "%s: not a workload of version 3\n", path);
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
    wl.big_src = h[9];
    wl.big_dst = h[10];
}

static const struct segment *segment_of(const char *slot) {
    for (size_t i = 0; i < wl.nsegs; i++) {
        if (!strncmp(wl.segs[i].slot, slot, sizeof wl.segs[i].slot)) {
            return &wl.segs[i];
        }
    }

    return 0;
}

/* ---- real noop stand (exact same switch, indirect call and readback) ---- */

static __attribute__((noinline)) void *noop_memcpy(void *d, const void *s, size_t n) {
    return d;
}

static __attribute__((noinline)) void *noop_memmove(void *d, const void *s, size_t n) {
    return d;
}

static __attribute__((noinline)) void *noop_memset(void *d, int c, size_t n) {
    return d;
}

static __attribute__((noinline)) int noop_memcmp(const void *a, const void *b, size_t n) {
    return 0;
}

static __attribute__((noinline)) size_t noop_strlen(const char *s) {
    return 0;
}

static __attribute__((noinline)) char *noop_strcpy(char *d, const char *s) {
    return d;
}

static __attribute__((noinline)) char *noop_strcat(char *d, const char *s) {
    return d;
}

static __attribute__((noinline)) int noop_strcmp(const char *a, const char *b) {
    return 0;
}

static __attribute__((noinline)) size_t noop_strspn(const char *s, const char *set) {
    return 0;
}

static __attribute__((noinline)) size_t noop_strcspn(const char *s, const char *set) {
    return 0;
}

static __attribute__((noinline)) void *noop_memchr(const void *s, int c, size_t n) {
    return 0;
}

static __attribute__((noinline)) size_t noop_strnlen(const char *s, size_t n) {
    return 0;
}

static __attribute__((noinline)) char *noop_strstr(const char *h, const char *n) {
    return 0;
}

static __attribute__((noinline)) void *noop_memmem(const void *h, size_t hl, const void *n, size_t nl) {
    return 0;
}

static __attribute__((noinline)) char *noop_strpbrk(const char *s, const char *set) {
    return 0;
}

static __attribute__((noinline)) size_t noop_strlcpy(char *d, const char *s, size_t n) {
    return 0;
}

static __attribute__((noinline)) void *noop_mempcpy(void *d, const void *s, size_t n) {
    return d;
}

static __attribute__((noinline)) size_t noop_strlcat(char *d, const char *s, size_t n) {
    return 0;
}

static __attribute__((noinline)) char *noop_strncat(char *d, const char *s, size_t n) {
    return d;
}

static __attribute__((noinline)) char *noop_strsep(char **p, const char *set) {
    return *p;
}

static __attribute__((noinline)) char *noop_strtok(char *s, const char *set) {
    return s;
}

static __attribute__((noinline)) char *noop_strtok_r(char *s, const char *set, char **save) {
    return s;
}

static __attribute__((noinline)) int noop_bcmp(const void *a, const void *b, size_t n) {
    return 0;
}

static __attribute__((noinline)) void noop_bzero(void *d, size_t n) {
}

static __attribute__((noinline)) void noop_bcopy(const void *s, void *d, size_t n) {
}

static const struct lib lib_noop = {
    "noop",       noop_memcpy,  noop_memmove, noop_memset, noop_memcmp,  noop_strlen,  noop_strcpy,  noop_strcat,  noop_strcmp,
    noop_strspn,  noop_strcspn, noop_memchr,  noop_strnlen, noop_strstr, noop_memmem,  noop_strpbrk, noop_strlcpy, noop_mempcpy,
    noop_strlcat, noop_strncat, noop_strsep,  noop_strtok, noop_strtok_r, noop_bcmp,   noop_bzero,   noop_bcopy,
};

/* ---- the stand ---- */

static inline uint64_t readback(const uint8_t *d, size_t n) {
    uint64_t s = 0;

    for (size_t i = 0; i < n; i += 64) {
        s += d[i];
    }

    return n ? s + d[n - 1] : s;
}

static inline uint64_t where(const void *p, const void *base) {
    return p ? (uint64_t)((const uint8_t *)p - (const uint8_t *)base) + 1 : 0;
}

static inline uint64_t cmp_sign(int r) {
    return (uint64_t)(r > 0) + 2u * (uint64_t)(r < 0);
}

static uint64_t replay(const struct lib *l, const uint8_t *src, uint8_t *dst, size_t first, size_t count) {
    const struct record *trace = wl.trace + first;
    uint64_t s = 0;

    for (size_t i = 0; i < count; i++) {
        const struct record *r = &trace[i];
        const uint8_t *a = src + r->a;
        const uint8_t *set = src + r->b;
        uint8_t *d = dst + r->b;
        size_t n = r->n, k = r->k, m = r->m;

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
                s += cmp_sign(l->memcmp(a, set, n));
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
                s += cmp_sign(l->strcmp((const char *)a, (const char *)set));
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
                s += l->bcmp(a, set, n) != 0;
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

/* ---- per-comparison trace memory (allocated and warmed once per slice) ---- */

struct trace_mem {
    uint8_t *src;
    uint8_t *dst;
    size_t src_len;
    size_t dst_len;
};

static void trace_mem_close(struct trace_mem *m) {
    if (m->src) {
        munmap(m->src, m->src_len);
        m->src = 0;
    }

    if (m->dst) {
        munmap(m->dst, m->dst_len);
        m->dst = 0;
    }
}

static void trace_mem_reset(struct trace_mem *m, int big) {
    trace_mem_close(m);
    m->src_len = wl.src_len + (big ? wl.big_src : 0);
    m->dst_len = wl.dst_len + (big ? wl.big_dst : 0);
    m->src = mmap(0, m->src_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    m->dst = mmap(0, m->dst_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (m->src == MAP_FAILED || m->dst == MAP_FAILED) {
        die("mmap trace");
    }

    memcpy(m->src, wl.src, wl.src_len);
    memcpy(m->dst, wl.dst_image, wl.dst_len);

    if (big) {
        memset(m->src + wl.src_len, 0x55, wl.big_src);
        memset(m->dst + wl.dst_len, 0x55, wl.big_dst);
    }
}

static void apply(const struct spec *s);

static uint64_t trace_run_arm(struct trace_mem *m, const struct spec *s, unsigned passes_override) {
    const struct lib *lib = s->work == WORK_STAND ? &lib_noop : (s->lib ? s->lib : ours);
    unsigned passes = passes_override ? passes_override : (s->passes ? s->passes : TRACE_ITERS);
    size_t count = s->count ? s->count : wl.calls;
    str_dispatch();
    apply(s);
    memcpy(m->dst, wl.dst_image, wl.dst_len);
    uint64_t acc = 0;
    uint64_t started = now_ns();

    for (unsigned i = 0; i < passes; i++) {
        acc += replay(lib, m->src, m->dst, s->first, count);
    }

    uint64_t took = now_ns() - started;
    sink = sink + acc;
    return took;
}

/* ---- the grid (non-zero physical pages, allocated once per pair) ---- */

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
    g->base = mmap(0, g->total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (g->base == MAP_FAILED) {
        die("mmap grid");
    }

    /* Break Linux's shared zero page on every page before timing so reads
     * hit distinct physical pages and planted writes never COW-fault. */
    memset(g->base, 0x55, g->total);
    g->one = g->base;
    g->two = g->base + g->one_span;
}

static void grid_close(struct grid *g) {
    if (g->base) {
        munmap(g->base, g->total);
        g->base = 0;
    }
}

static size_t grid_where(size_t span, size_t want, uint64_t *rng) {
    return (size_t)(next_random(rng) % (span - want + 1));
}

static size_t grid_exit(size_t n, uint64_t *rng) {
    uint64_t r = next_random(rng);
    return (r & 1) ? n : n / 2 + (size_t)((r >> 1) % (n - n / 2));
}

struct delay_entry {
    const uint8_t *p;
    size_t n;
};

struct delay_ring {
    struct delay_entry q[DELAY_Q];
    unsigned head, tail, count;
    uint64_t bytes;
};

static void delay_push(struct delay_ring *dr, const uint8_t *p, size_t n, uint64_t *acc) {
    while (dr->count >= DELAY_Q - 1 || (dr->count > 0 && dr->bytes + n > (uint64_t)DELAY_BYTES)) {
        struct delay_entry e = dr->q[dr->head];
        dr->head = (dr->head + 1) & (DELAY_Q - 1);
        dr->count--;
        dr->bytes -= e.n;
        *acc += readback(e.p, e.n);
    }

    dr->q[dr->tail].p = p;
    dr->q[dr->tail].n = n;
    dr->tail = (dr->tail + 1) & (DELAY_Q - 1);
    dr->count++;
    dr->bytes += n;
}

static void delay_flush(struct delay_ring *dr, uint64_t *acc) {
    while (dr->count > 0) {
        struct delay_entry e = dr->q[dr->head];
        dr->head = (dr->head + 1) & (DELAY_Q - 1);
        dr->count--;
        dr->bytes -= e.n;
        *acc += readback(e.p, e.n);
    }
}

static size_t grid_pick_off(size_t span, size_t want, int mode, size_t *cursor, size_t warm_span, uint64_t *rng) {
    if (mode == 0 && warm_span > want) {
        size_t lim = warm_span < span ? warm_span : span;
        return (size_t)(next_random(rng) % (lim - want + 1));
    }

    if (mode == 1) {
        size_t align = (size_t)(next_random(rng) & 63);
        size_t step = (want + align + 127) & ~(size_t)63;

        if (*cursor + want + align > span) {
            *cursor = 0;
        }

        size_t off = *cursor + align;
        *cursor += step;

        if (off + want > span) {
            off = 0;
        }

        return off;
    }

    return grid_where(span, want, rng);
}

static void grid_call_mode(int family, void *fn, struct grid *g, size_t n, int mode, size_t *cur1, size_t *cur2, size_t warm_span, uint64_t *rng,
                           uint64_t *acc, struct delay_ring *dr, int delayed) {
    uint8_t *one, *two;

    switch (family) {
        case 0:
            one = g->one + grid_pick_off(g->one_span, n, mode, cur1, warm_span, rng);
            two = g->two + grid_pick_off(g->two_span, n, mode, cur2, warm_span, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(two, one, n);

            if (delayed && dr) {
                delay_push(dr, two, n, acc);
            } else {
                *acc += readback(two, n);
            }

            break;

        case 1: {
            size_t delta = 1 + (size_t)(next_random(rng) % (n - 1));
            one = g->one + grid_pick_off(g->one_span, n + delta, mode, cur1, warm_span, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(one, one + delta, n);

            if (delayed && dr) {
                delay_push(dr, one, n, acc);
            } else {
                *acc += readback(one, n);
            }

            break;
        }

        case 2: {
            size_t delta = 1 + (size_t)(next_random(rng) % (n - 1));
            one = g->one + grid_pick_off(g->one_span, n + delta, mode, cur1, warm_span, rng);
            ((void *(*)(u8 *, const u8 *, size_t))fn)(one + delta, one, n);

            if (delayed && dr) {
                delay_push(dr, one + delta, n, acc);
            } else {
                *acc += readback(one + delta, n);
            }

            break;
        }

        case 3:
            two = g->two + grid_pick_off(g->two_span, n, mode, cur2, warm_span, rng);
            ((void *(*)(u8 *, int, size_t))fn)(two, (int)(n & 0xff), n);

            if (delayed && dr) {
                delay_push(dr, two, n, acc);
            } else {
                *acc += readback(two, n);
            }

            break;

        case 4: {
            size_t at = grid_exit(n, rng);
            one = g->one + grid_pick_off(g->one_span, n, mode, cur1, warm_span, rng);
            two = g->two + grid_pick_off(g->two_span, n, mode, cur2, warm_span, rng);

            if (at < n) {
                two[at] = (uint8_t)(0x55 ^ (1 + (next_random(rng) & 1) * 0xfe));
            }

            *acc += (unsigned)((int (*)(const u8 *, const u8 *, size_t))fn)(one, two, n);

            if (at < n) {
                two[at] = 0x55;
            }

            break;
        }

        default: {
            size_t at = grid_exit(n, rng);
            one = g->one + grid_pick_off(g->one_span, n, mode, cur1, warm_span, rng);

            if (at < n) {
                one[at] = 0x01;
            }

            *acc += where(((void *(*)(const u8 *, u8, size_t))fn)(one, 0x01, n), one);

            if (at < n) {
                one[at] = 0x55;
            }

            break;
        }
    }
}

static void grid_call(int family, void *fn, struct grid *g, size_t n, uint64_t *rng, uint64_t *acc) {
    grid_call_mode(family, fn, g, n, 2, 0, 0, 0, rng, acc, 0, 0);
}

/* Composite memory regime per class (still GRID_BYTES total, zero slowdown):
 * tapers smoothly from L2/L3-warm reuse at 513 B..8 KiB into cold sequential
 * streaming (prefetcher active) + cold scattered random (TLB/DRAM latency),
 * with mixed immediate and delayed readback (all writes still read back). */
static uint64_t grid_run_arm(struct grid *g, const struct spec *s, uint64_t seed) {
    size_t low = (size_t)1 << s->cls;
    uint64_t rng = seed, bytes = 0, acc = 0;
    size_t warm_span = 0;
    uint64_t warm_end = 0, seq_end = 0;

    size_t l3_warm = (measured_l3_bytes * 3 / 8) & ~(size_t)4095;

    if (l3_warm > GRID_HALF) {
        l3_warm = GRID_HALF;
    }

    if (s->cls <= 10) {
        warm_span = 512 << 10;
        warm_end = (uint64_t)GRID_BYTES * 50 / 100;
        seq_end = (uint64_t)GRID_BYTES * 75 / 100;
    } else if (s->cls <= 12) {
        warm_span = 1 << 20;
        warm_end = (uint64_t)GRID_BYTES * 35 / 100;
        seq_end = (uint64_t)GRID_BYTES * 70 / 100;
    } else if (s->cls <= 15) {
        warm_span = 2 << 20;
        warm_end = (uint64_t)GRID_BYTES * 30 / 100;
        seq_end = (uint64_t)GRID_BYTES * 65 / 100;
    } else if (s->cls <= 22 && low * 2 <= l3_warm) {
        warm_span = l3_warm;
        warm_end = (uint64_t)GRID_BYTES * 75 / 100;
        seq_end = (uint64_t)GRID_BYTES * 88 / 100;
    } else {
        warm_span = 0;
        warm_end = 0;
        seq_end = (uint64_t)GRID_BYTES * 50 / 100;
    }

    struct delay_ring dr;
    memset(&dr, 0, sizeof dr);
    size_t cur1 = 0, cur2 = 0;
    uint64_t call_idx = 0;
    str_dispatch();
    apply(s);
    uint64_t started = now_ns();

    while (bytes < (uint64_t)GRID_BYTES) {
        size_t n = low + 1 + (size_t)(next_random(&rng) % low);
        int mode = bytes < warm_end ? 0 : bytes < seq_end ? 1 : 2;
        int delayed = (s->cls >= 23) && (mode != 0) && ((call_idx & 1) != 0);
        bytes += n;
        call_idx++;
        grid_call_mode(s->family, s->fn, g, n, mode, &cur1, &cur2, warm_span, &rng, &acc, &dr, delayed);
    }

    delay_flush(&dr, &acc);
    uint64_t took = now_ns() - started;
    sink = sink + acc;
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

    uint8_t *dst = mmap(0, wl.dst_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (dst == MAP_FAILED) {
        die("mmap reach");
    }

    memcpy(dst, wl.dst_image, wl.dst_len);
    sink = sink + replay(ours, wl.src, dst, s->first, s->count ? s->count : wl.calls);
    munmap(dst, wl.dst_len);
    str_dispatch();
    return reach_count;
}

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
    return got == (ssize_t)sizeof *into && WIFEXITED(status) && !WEXITSTATUS(status);
}

/* ---- stationary background load (allocated once, never mmaps in loop) ---- */

static void bg_run(int kind, const struct spec *a, const struct spec *b, _Atomic int *ready, _Atomic int *stop, uint64_t seed) {
    uint64_t rng = seed;
    str_dispatch();

    if (kind == BG_GRID) {
        struct grid g;
        g.one_span = GRID_HALF;
        g.two_span = GRID_HALF;
        g.total = g.one_span + g.two_span;
        g.base = mmap(0, g.total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (g.base == MAP_FAILED) {
            die("mmap bg grid");
        }

        memset(g.base, 0x55, g.total);
        g.one = g.base;
        g.two = g.base + g.one_span;

        if (ready) {
            atomic_fetch_add(ready, 1);
        }

        uint64_t acc = 0;
        int fam = 0;

        /* Cycle across all 6 families call-by-call (513 B .. 16 KiB) over the
         * 64 MiB arena so SMT/L3/DRAM contention is stationary on a ~5 us
         * timescale rather than beating in multi-millisecond bursts. */
        while (!atomic_load_explicit(stop, memory_order_relaxed)) {
            for (int iter = 0; iter < 64; iter++) {
                int cls = GRID_FROM + (int)(next_random(&rng) % 5);
                void *fn = ((void **)((char *)&str_table + class_offsets[fam]))[cls];
                size_t low = (size_t)1 << cls;
                size_t n = low + 1 + (size_t)(next_random(&rng) % low);
                grid_call(fam, fn, &g, n, &rng, &acc);
                fam = (fam + 1 == 6) ? 0 : fam + 1;
            }
        }

        sink = sink + acc;
        grid_close(&g);
        return;
    }

    int big = a && a->big;
    const uint8_t *src = wl.src;
    uint8_t *src_owned = 0;
    size_t src_len = wl.src_len + (big ? wl.big_src : 0);
    size_t dst_len = wl.dst_len + (big ? wl.big_dst : 0);

    if (big) {
        src_owned = mmap(0, src_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (src_owned == MAP_FAILED) {
            die("mmap bg src");
        }

        memcpy(src_owned, wl.src, wl.src_len);
        memset(src_owned + wl.src_len, 0x55, wl.big_src);
        src = src_owned;
    }

    uint8_t *dst = mmap(0, dst_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (dst == MAP_FAILED) {
        die("mmap bg dst");
    }

    memcpy(dst, wl.dst_image, wl.dst_len);

    if (big) {
        memset(dst + wl.dst_len, 0x55, wl.big_dst);
    }

    if (ready) {
        atomic_fetch_add(ready, 1);
    }

    uint64_t acc = 0;
    size_t first = a ? a->first : 0;
    size_t count = a && a->count ? a->count : wl.calls;
    size_t pos = count ? (size_t)(next_random(&rng) % count) : 0;

    /* Replay in 4096-call chunks (~0.2 ms) without periodic 2 MiB memcpy resets,
     * keeping SMT/L3 contention stationary and shutdown prompt. */
    while (!atomic_load_explicit(stop, memory_order_relaxed)) {
        const struct spec *pick = (b && (next_random(&rng) & 1)) ? b : a;
        const struct lib *lib = pick && pick->lib ? pick->lib : ours;
        size_t chunk = count - pos;

        if (chunk > 4096) {
            chunk = 4096;
        }

        acc += replay(lib, src, dst, first + pos, chunk);
        pos += chunk;

        if (pos >= count) {
            pos = 0;
        }
    }

    sink = sink + acc;
    munmap(dst, dst_len);

    if (src_owned) {
        munmap(src_owned, src_len);
    }
}

/* ---- /proc/stat busy accounting (handles 88+ CPUs cleanly) ---- */

struct busy {
    unsigned long long measured, measured_tot;
    unsigned long long sibling, sibling_tot;
    unsigned long long loaders, loaders_tot;
    uint64_t mono, cputime;
};

static int read_proc_stat(char *text, size_t cap) {
    int fd = open("/proc/stat", O_RDONLY);

    if (fd < 0) {
        return 0;
    }

    size_t pos = 0;

    while (pos + 1 < cap) {
        ssize_t got = read(fd, text + pos, cap - 1 - pos);

        if (got <= 0) {
            break;
        }

        pos += (size_t)got;
    }

    close(fd);
    text[pos] = 0;
    return pos > 0;
}

static unsigned long long parse_cpu_busy(const char *text, int cpu, unsigned long long *total) {
    char want[24];
    unsigned long long values[7] = {0};

    if (cpu < 0) {
        *total = 0;
        return 0;
    }

    snprintf(want, sizeof want, "\ncpu%d ", cpu);
    const char *at = strstr(text, want);

    if (!at) {
        *total = 0;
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

    unsigned long long sum = 0;

    for (int i = 0; i < 7; i++) {
        sum += values[i];
    }

    *total = sum;
    return sum - values[3] - values[4];
}

static void busy_read(struct busy *b) {
    char text[32768];
    memset(b, 0, sizeof *b);

    if (!read_proc_stat(text, sizeof text)) {
        return;
    }

    b->measured = parse_cpu_busy(text, measured_cpu, &b->measured_tot);
    b->sibling = parse_cpu_busy(text, measured_sib, &b->sibling_tot);
    b->mono = mono_ns();
    b->cputime = now_ns();

    for (int i = 0; i < phys_count; i++) {
        if (phys_cpus[i] != measured_cpu) {
            unsigned long long t = 0;
            b->loaders += parse_cpu_busy(text, phys_cpus[i], &t);
            b->loaders_tot += t;
        }

        if (use_smt && smt_cpus[i] >= 0 && smt_cpus[i] != measured_sib) {
            unsigned long long t = 0;
            b->loaders += parse_cpu_busy(text, smt_cpus[i], &t);
            b->loaders_tot += t;
        }
    }
}

static void busy_report(const char *phase, const struct busy *before) {
    struct busy now;
    busy_read(&now);
    unsigned long long dm = now.measured_tot - before->measured_tot;
    unsigned long long ds = now.sibling_tot - before->sibling_tot;
    unsigned long long dl = now.loaders_tot - before->loaders_tot;

    if (!dm) {
        return;
    }

    long m_ppm = ppm((double)(now.measured - before->measured) / (double)dm);
    long s_ppm = ds ? ppm((double)(now.sibling - before->sibling) / (double)ds) : 0;
    long l_ppm = dl ? ppm((double)(now.loaders - before->loaders) / (double)dl) : 0;
    uint64_t md = now.mono - before->mono;
    uint64_t cd = now.cputime - before->cputime;
    long stolen = (md && md > cd) ? ppm((double)(md - cd) / (double)md) : 0;
    out("PB phase=%s cpu=%d measured_ppm=%ld sibling_ppm=%ld loaders_ppm=%ld stolen_ppm=%ld", phase, measured_cpu, m_ppm, s_ppm, l_ppm, stolen);
}

/* ---- statistics: sign-invariant Winsorized sign-flip + SE ---- */

/* Clipping |x[i]| at 3 * q75(|x|) depends only on the unsigned magnitudes
 * {|x[0]|, ..., |x[n-1]|}, so it is strictly invariant to sign flips under
 * H0 (exact finite-sample p-value). Under Gaussian noise 3*q75(|Z|) ~= 3.45s
 * leaves 99.94% of clean blocks untouched while capping single-block external
 * preemption spikes without discarding loaded blocks. */
static void winsorize(const double *x, int n, double *w) {
    double absx[BLOCKS_MAX];

    for (int i = 0; i < n; i++) {
        double v = x[i] < 0 ? -x[i] : x[i];
        int k = i;

        while (k > 0 && absx[k - 1] > v) {
            absx[k] = absx[k - 1];
            k--;
        }

        absx[k] = v;
    }

    double q75 = absx[(3 * n) / 4];
    double cap = q75 > 0 ? 3.0 * q75 : 1e9;

    for (int i = 0; i < n; i++) {
        double v = x[i];

        if (v > cap) {
            v = cap;
        } else if (v < -cap) {
            v = -cap;
        }

        w[i] = v;
    }
}

static double signflip(const double *x, int n, int sign) {
    double w[BLOCKS_MAX];
    double total = 0;
    winsorize(x, n, w);

    for (int i = 0; i < n; i++) {
        total += sign * w[i];
    }

    long hits = 0, tried = 0;

    if (n <= FLIPS_EXACT) {
        for (long mask = 0; mask < 1l << n; mask++) {
            double sum = 0;

            for (int i = 0; i < n; i++) {
                sum += (mask >> i & 1 ? -sign : sign) * w[i];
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

                sum += (bits >> (i & 63) & 1 ? -sign : sign) * w[i];
            }

            hits += sum <= total;
            tried++;
        }
    }

    return (double)(hits + 1) / (double)(tried + 1);
}

static double mean_of(const double *x, int n) {
    double s = 0;

    for (int i = 0; i < n; i++) {
        s += x[i];
    }

    return n ? s / n : 0;
}

static double se_of(const double *x, int n, double m) {
    if (n < 2) {
        return 0;
    }

    double v = 0;

    for (int i = 0; i < n; i++) {
        double d = x[i] - m;
        v += d * d;
    }

    return sqrt(v / (double)(n - 1) / (double)n);
}

static double erfc_approx(double x) {
    double t = 1.0 / (1.0 + 0.3275911 * x);
    double poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return poly * exp(-x * x);
}

static double normal_z(double alpha) {
    double lo = 0, hi = 10;

    for (int i = 0; i < 32; i++) {
        double mid = (lo + hi) * 0.5;

        if (0.5 * erfc_approx(mid / sqrt(2.0)) > alpha) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    return hi;
}

static double hypot2(double a, double b) {
    return sqrt(a * a + b * b);
}

/* ---- paired comparison and 2-stage tournament ---- */

static double compare_pair(const char *slot, const char *where, int stage, const struct spec *a, const struct spec *b, const char *a_name,
                           const char *b_name, double alpha, int early, double *out_se, int *out_full, int *out_verdict) {
    double x[BLOCKS_MAX];
    uint64_t rng = seed_of(slot) ^ seed_of(a_name) ^ (seed_of(b_name) * 3) ^ (uint64_t)stage;
    int look = 0, blocks = 0, verdict_code = 0;
    struct trace_mem tm;
    struct grid g;
    memset(&tm, 0, sizeof tm);
    memset(&g, 0, sizeof g);

    if (a->work == WORK_GRID) {
        grid_open(&g, a->family, a->cls);
        grid_run_arm(&g, a, a->seed ^ 0x123456789abcdef0ull);
        grid_run_arm(&g, b, a->seed ^ 0x0fedcba987654321ull);
    } else {
        trace_mem_reset(&tm, a->big);
        trace_run_arm(&tm, a, 0);
        trace_run_arm(&tm, b, 0);
    }

    int retries = 0;

    while (blocks < BLOCKS_MAX) {
        int first = (int)(next_random(&rng) & 1);
        double r = 0;
        uint64_t bseed = a->seed + (uint64_t)(blocks + 1) * 0x9e3779b97f4a7c15ull;
        uint64_t ta[2], tb[2];
        uint64_t m0 = mono_ns(), c0 = now_ns();

        for (int pair = 0; pair < 2; pair++) {
            int left = pair ? !first : first;
            uint64_t one, two;

            if (a->work == WORK_GRID) {
                one = grid_run_arm(&g, left ? a : b, bseed);
                two = grid_run_arm(&g, left ? b : a, bseed);
            } else {
                one = trace_run_arm(&tm, left ? a : b, 0);
                two = trace_run_arm(&tm, left ? b : a, 0);
            }

            ta[pair] = left ? one : two;
            tb[pair] = left ? two : one;
            r += log((double)tb[pair] / (double)ta[pair]) * 0.5;
        }

        if (was_preempted(m0, c0) && retries < 6) {
            retries++;
            continue;
        }

        if (verbose) {
            for (int pair = 0; pair < 2; pair++) {
                out("B slot=%s leader_ns=%llu cand_ns=%llu", slot, (unsigned long long)ta[pair], (unsigned long long)tb[pair]);
            }
        }

        x[blocks++] = r;

        if (blocks != LOOKS[look]) {
            continue;
        }

        double w[BLOCKS_MAX];
        winsorize(x, blocks, w);
        double m = mean_of(w, blocks);
        double se = se_of(w, blocks, m);
        double faster = signflip(x, blocks, 1);
        double slower = signflip(x, blocks, -1);
        int is_last = (look + 1 == LOOK_COUNT);
        int stop_here = (early || is_last) && (faster < alpha || slower < alpha);
        const char *vstr = stop_here ? (faster < alpha ? "faster" : "slower") : "-";
        out("T slot=%s where=%s stage=%d cand=%s leader=%s runs=%d ratio_ppm=%ld se_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld verdict=%s",
            slot, where, stage, b_name, a_name, blocks * 2, ppm(m), ppm(se), ppm(faster), ppm(slower), ppm(alpha), vstr);
        look++;

        if (stop_here) {
            verdict_code = faster < alpha ? 1 : -1;

            if (early) {
                break;
            }
        }
    }

    if (a->work == WORK_GRID) {
        grid_close(&g);
    } else {
        trace_mem_close(&tm);
    }

    double w[BLOCKS_MAX];
    winsorize(x, blocks, w);
    double m = mean_of(w, blocks);
    *out_se = se_of(w, blocks, m);
    *out_full = (blocks == BLOCKS_MAX);
    *out_verdict = verdict_code;
    return m;
}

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
    double cost[CANDS_MAX], se[CANDS_MAX];
    int full[CANDS_MAX], verdict[CANDS_MAX];
    busy_read(&before);
    cost[0] = 0;
    se[0] = 0;
    full[0] = 1;
    verdict[0] = 0;
    double alpha = ALPHA / (double)(n - 1) / LOOK_COUNT;
    int best = 0;

    /* Stage 1: every candidate directly against candidate 0 (with early stop). */
    for (int j = 1; j < n; j++) {
        struct spec a = *base, b = *base;
        a.fn = cands[0].fn;
        a.value = cands[0].value;
        b.fn = cands[j].fn;
        b.value = cands[j].value;
        cost[j] = compare_pair(slot, where, 1, &a, &b, cands[0].name, cands[j].name, alpha, 1, &se[j], &full[j], &verdict[j]);

        if (cost[j] < cost[best]) {
            best = j;
        }
    }

    /* Stage 2: direct full-length comparison of close candidates against the stage-1 best. */
    double z = normal_z(alpha);
    int ref = best;

    if (n > 2) {
        double base_cost = cost[ref], base_se = se[ref];
        double rel[CANDS_MAX], rse[CANDS_MAX];

        for (int j = 0; j < n; j++) {
            rel[j] = cost[j] - base_cost;
            rse[j] = (j == ref) ? 0 : hypot2(se[j], base_se);
        }

        for (int j = 0; j < n; j++) {
            cost[j] = rel[j];
            se[j] = rse[j];
        }

        for (int j = 0; j < n; j++) {
            if (j == ref) {
                continue;
            }

            if (rel[j] > log(1.0 + RES_BAND) + z * rse[j]) {
                continue;
            }

            if (ref == 0 && full[j]) {
                continue;
            }

            struct spec a = *base, b = *base;
            a.fn = cands[ref].fn;
            a.value = cands[ref].value;
            b.fn = cands[j].fn;
            b.value = cands[j].value;
            cost[j] = compare_pair(slot, where, 2, &a, &b, cands[ref].name, cands[j].name, alpha, 0, &se[j], &full[j], &verdict[j]);

            if (cost[j] < cost[best]) {
                best = j;
            }
        }
    }

    /* Pick earliest candidate (by CPU facts order) within resolution/uncertainty of best. */
    int winner = -1, in_ties = 0;
    char ties[1024];
    size_t wpos = 0;
    ties[0] = 0;

    for (int j = 0; j < n; j++) {
        double band = log(1.0 + RES_BAND);
        double unc = z * hypot2(se[j], se[best]);
        double tol = band > unc ? band : unc;

        if (j == best || cost[j] - cost[best] <= tol) {
            if (winner < 0) {
                winner = j;
            }

            in_ties++;
            wpos += wpos < sizeof ties - 64 ? (size_t)snprintf(ties + wpos, sizeof ties - wpos, "%s%s", wpos ? ";" : "", cands[j].name) : 0;
        }
    }

    if (winner < 0) {
        winner = best;
    }

    int decided = n - in_ties;
    busy_report(slot, &before);
    out("W slot=%s where=%s winner=%s best=%s ties=%s decided=%d challengers=%d", slot, where, cands[winner].name, cands[best].name, ties, decided,
        n - 1);
    return winner;
}

/* ---- parallel work-stealing runner with stationary load retention ---- */

static int make_memfd(void) {
    int fd = (int)syscall(SYS_memfd_create, "bench-w", 0);

    if (fd < 0) {
        die("memfd_create");
    }

    return fd;
}

static void drain_fd(int fd) {
    char buf[16384];
    lseek(fd, 0, SEEK_SET);

    for (;;) {
        ssize_t n = read(fd, buf, sizeof buf);

        if (n <= 0) {
            break;
        }

        if (fwrite(buf, 1, (size_t)n, stdout) != (size_t)n) {
            break;
        }
    }

    fflush(stdout);
}

static void run_parallel_phase(int nslots, void (*run_one)(void *ctx, int idx), void *ctx, int bg_kind, const struct spec *bg_a,
                               const struct spec *bg_b) {
    if (nslots <= 0) {
        return;
    }

    struct pool_ctrl *ctrl = mmap(0, PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);

    if (ctrl == MAP_FAILED) {
        die("mmap pool_ctrl");
    }

    memset(ctrl, 0, sizeof *ctrl);
    pid_t parent = getpid();
    pid_t bg_pids[MAX_CPUS * 2];
    int nbg = 0;

    /* Spawn stationary SMT sibling loaders for every active physical core. */
    if (use_smt) {
        for (int i = 0; i < phys_count; i++) {
            if (smt_cpus[i] < 0) {
                continue;
            }

            pid_t pid = fork();

            if (pid < 0) {
                die("fork smt loader");
            }

            if (!pid) {
                prctl(PR_SET_PDEATHSIG, SIGKILL);

                if (getppid() != parent) {
                    _exit(0);
                }

                pin(smt_cpus[i]);
                bg_run(bg_kind, bg_a, bg_b, &ctrl->ready_loaders, &ctrl->stop_load, seed_of("smt") + (uint64_t)i);
                _exit(0);
            }

            bg_pids[nbg++] = pid;
        }
    }

    /* Single-worker mode (or --parallel 0): other physical cores also run stationary background load. */
    if (!use_parallel || phys_count == 1) {
        for (int i = 1; i < phys_count; i++) {
            pid_t pid = fork();

            if (pid < 0) {
                die("fork phys loader");
            }

            if (!pid) {
                prctl(PR_SET_PDEATHSIG, SIGKILL);

                if (getppid() != parent) {
                    _exit(0);
                }

                pin(phys_cpus[i]);
                bg_run(bg_kind, bg_a, bg_b, &ctrl->ready_loaders, &ctrl->stop_load, seed_of("phys") + (uint64_t)i);
                _exit(0);
            }

            bg_pids[nbg++] = pid;
        }

        while (atomic_load(&ctrl->ready_loaders) < nbg) {
            usleep(1000);
        }

        pin(phys_cpus[0]);
        measured_cpu = phys_cpus[0];
        measured_sib = smt_cpus[0];

        for (int i = 0; i < nslots; i++) {
            run_one(ctx, i);
        }

        atomic_store(&ctrl->stop_load, 1);

        for (int i = 0; i < nbg; i++) {
            waitpid(bg_pids[i], 0, 0);
        }

        munmap(ctrl, PAGE_SIZE);
        return;
    }

    /* Wait for all SMT loaders to finish one-time buffer initialization before timing starts. */
    while (atomic_load(&ctrl->ready_loaders) < nbg) {
        usleep(1000);
    }

    pid_t wpids[MAX_CPUS];
    int wfds[MAX_CPUS];
    fflush(stdout);
    fflush(stderr);

    for (int w = 0; w < phys_count; w++) {
        wfds[w] = make_memfd();
        pid_t pid = fork();

        if (pid < 0) {
            die("fork worker");
        }

        if (!pid) {
            prctl(PR_SET_PDEATHSIG, SIGKILL);

            if (getppid() != parent) {
                _exit(0);
            }

            dup2(wfds[w], 1);

            for (int k = 0; k <= w; k++) {
                close(wfds[k]);
            }

            pin(phys_cpus[w]);
            measured_cpu = phys_cpus[w];
            measured_sib = smt_cpus[w];

            for (;;) {
                int idx = atomic_fetch_add(&ctrl->next_slot, 1);

                if (idx >= nslots) {
                    break;
                }

                run_one(ctx, idx);
            }

            fflush(stdout);

            /* Finished workers stay busy on background load until all workers finish. */
            if (atomic_fetch_add(&ctrl->done_workers, 1) + 1 == phys_count) {
                atomic_store(&ctrl->stop_load, 1);
            } else {
                bg_run(bg_kind, bg_a, bg_b, 0, &ctrl->stop_load, seed_of("tail") + (uint64_t)w);
            }

            _exit(0);
        }

        wpids[w] = pid;
    }

    int failed = 0;

    for (int w = 0; w < phys_count; w++) {
        int status = 0;
        waitpid(wpids[w], &status, 0);

        if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            failed = 1;
        }
    }

    atomic_store(&ctrl->stop_load, 1);

    for (int i = 0; i < nbg; i++) {
        waitpid(bg_pids[i], 0, 0);
    }

    for (int w = 0; w < phys_count; w++) {
        drain_fd(wfds[w]);
        close(wfds[w]);
    }

    munmap(ctrl, PAGE_SIZE);

    if (failed) {
        fprintf(stderr, "a measurement worker failed\n");
        exit(2);
    }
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

static const char *const core_prims[] = {"memcpy", "memmove", "memset", "memcmp",  "strlen", "strcpy",
                                         "strcat", "strcmp",  "strspn", "strcspn", "memchr", "strnlen"};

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

static int is_jcc(const char *name) {
    size_t n = strlen(name);
    return !strncmp(name, "jcc.", 4) || (n > 4 && !strcmp(name + n - 4, "_jcc"));
}

static void jcc_stem(const char *name, char *out_buf, size_t cap) {
    size_t n = strlen(name);

    if (!strncmp(name, "jcc.", 4)) {
        snprintf(out_buf, cap, "%s", name + 4);
    } else if (n > 4 && !strcmp(name + n - 4, "_jcc")) {
        snprintf(out_buf, cap, "%.*s", (int)(n - 4), name);
    } else {
        snprintf(out_buf, cap, "%s", name);
    }
}

/* On a CPU with STR_JCC, when both X and X_jcc/jcc.X exist, keep only the JCC
 * twin (01ae302 proved keeping both doubles runtime and hurts stability). */
static int filter_jcc(struct cand *c, int n, unsigned host) {
    if (!(host & STR_JCC)) {
        return n;
    }

    int out_n = 0;

    for (int i = 0; i < n; i++) {
        if (!is_jcc(c[i].name)) {
            int has_twin = 0;

            for (int k = 0; k < n; k++) {
                if (is_jcc(c[k].name)) {
                    char stem[96];
                    jcc_stem(c[k].name, stem, sizeof stem);

                    if (!strcmp(stem, c[i].name)) {
                        has_twin = 1;
                        break;
                    }
                }
            }

            if (has_twin) {
                continue;
            }
        }

        c[out_n++] = c[i];
    }

    return out_n;
}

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

    n = filter_jcc(into, n, host);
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

    n = filter_jcc(into, n, host);
    order_cands(into, n);
    return n;
}

/* ---- validation (with PROT_NONE guard pages in forked child) ---- */

static uint64_t trace_digest(const struct spec *s) {
    struct trace_mem tm;
    memset(&tm, 0, sizeof tm);
    trace_mem_reset(&tm, s->big);
    str_dispatch();
    apply(s);
    uint64_t h = replay(s->lib ? s->lib : ours, tm.src, tm.dst, s->first, s->count ? s->count : wl.records);

    for (size_t i = 0; i < wl.dst_len; i += 64) {
        h = h * 1000003 + tm.dst[i];
    }

    trace_mem_close(&tm);
    return h;
}

static uint8_t *alloc_guarded(size_t usable, uint8_t **raw_out, size_t *raw_len_out) {
    size_t raw_len = usable + 2 * PAGE_SIZE;
    uint8_t *raw = mmap(0, raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (raw == MAP_FAILED) {
        die("mmap guarded");
    }

    if (mprotect(raw, PAGE_SIZE, PROT_NONE) || mprotect(raw + PAGE_SIZE + usable, PAGE_SIZE, PROT_NONE)) {
        die("mprotect guard");
    }

    *raw_out = raw;
    *raw_len_out = raw_len;
    return raw + PAGE_SIZE;
}

static int check_class_body(int family, int cls, void *fn, uint64_t seed) {
    uint64_t rng = seed;
    size_t low = (size_t)1 << cls;
    size_t need = 4 * low + PAGE_SIZE;
    size_t usable = (need + PAGE_SIZE - 1) & ~(size_t)(PAGE_SIZE - 1);
    uint8_t *raw_a, *raw_b;
    size_t raw_a_len, raw_b_len;
    uint8_t *a = alloc_guarded(usable, &raw_a, &raw_a_len);
    uint8_t *b = alloc_guarded(usable, &raw_b, &raw_b_len);
    uint8_t *w = mmap(0, usable, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    int bad = 0;

    if (w == MAP_FAILED) {
        die("mmap check ref");
    }

    /* 4 placements: start of page, flush to rear PROT_NONE guard page,
     * random unaligned at 2*low, flush to rear PROT_NONE guard page at 2*low. */
    for (int t = 0; t < 4 && !bad; t++) {
        size_t n = (t >= 2) ? 2 * low : low + 1 + (size_t)(next_random(&rng) % low);
        size_t off1, off2;
        size_t at = (size_t)(next_random(&rng) % n);
        int planted = (int)(next_random(&rng) & 1);
        int at_end = (t == 1 || t == 3);

        if (family == 5 && n <= 32) {
            n = n <= 17 ? 18 : n;
            off1 = at_end ? (((usable - n) & ~(size_t)15) - 1) : 15;
            off2 = 0;
        } else if (at_end) {
            off1 = usable - n;
            off2 = usable - n;
        } else if (t == 0) {
            off1 = 0;
            off2 = 0;
        } else {
            off1 = (size_t)(next_random(&rng) % PAGE_SIZE);
            off2 = (size_t)(next_random(&rng) % PAGE_SIZE);
        }

        for (size_t i = 0; i < usable; i++) {
            a[i] = (uint8_t)(i * 7 + (size_t)t);
        }

        memset(b, 0xa5, usable);

        switch (family) {
            case 0:
                memcpy(w, b, usable);
                memcpy(w + off2, a + off1, n);
                ((void *(*)(u8 *, const u8 *, size_t))fn)(b + off2, a + off1, n);
                bad += memcmp(b, w, usable) != 0;
                break;

            case 1:
            case 2: {
                size_t delta = 1 + (size_t)(next_random(&rng) % (n - 1));
                size_t base = at_end ? (usable - n - delta) : (t == 0 ? 0 : (size_t)(next_random(&rng) % PAGE_SIZE));
                size_t d = base + (family == 2 ? delta : 0);
                size_t s = base + (family == 1 ? delta : 0);
                memcpy(w, a, usable);
                memmove(w + d, w + s, n);
                ((void *(*)(u8 *, const u8 *, size_t))fn)(a + d, a + s, n);
                bad += memcmp(a, w, usable) != 0;
                break;
            }

            case 3:
                memcpy(w, b, usable);
                memset(w + off2, 0x5c, n);
                ((void *(*)(u8 *, int, size_t))fn)(b + off2, 0x5c, n);
                bad += memcmp(b, w, usable) != 0;
                break;

            case 4: {
                memcpy(b + off2, a + off1, n);

                if (planted && n > CMP_KEPT) {
                    size_t where_at = CMP_KEPT + at % (n - CMP_KEPT);
                    b[off2 + where_at] = (uint8_t)(b[off2 + where_at] ^ 0x80);
                }

                memcpy(w, b, usable);
                int got = ((int (*)(const u8 *, const u8 *, size_t))fn)(a + off1, b + off2, n);
                int want = memcmp(a + off1, b + off2, n);
                bad += (got < 0) != (want < 0) || (got > 0) != (want > 0) || memcmp(b, w, usable) != 0;
                break;
            }

            default: {
                memset(a, 'z', usable);

                if (planted && n > CHR_KEPT) {
                    a[off1 + CHR_KEPT + at % (n - CHR_KEPT)] = 0x01;
                }

                memcpy(w, a, usable);
                const void *got = ((void *(*)(const u8 *, u8, size_t))fn)(a + off1, 0x01, n);
                const void *want = memchr(a + off1, 0x01, n);
                bad += got != want || memcmp(a, w, usable) != 0;
                break;
            }
        }
    }

    munmap(raw_a, raw_a_len);
    munmap(raw_b, raw_b_len);
    munmap(w, usable);
    return !bad;
}

static int check_class(int family, int cls, void *fn, uint64_t *rng) {
    uint64_t seed = next_random(rng);
    pid_t pid = fork();

    if (pid < 0) {
        die("fork check");
    }

    if (!pid) {
        _exit(check_class_body(family, cls, fn, seed) ? 0 : 1);
    }

    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && !WEXITSTATUS(status);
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

struct slot_task {
    char slot[64];
    const char *where;
    struct spec spec;
    struct cand cands[CANDS_MAX];
    int ncands;
};

static void run_slot_task(void *ctx, int idx) {
    struct slot_task *tasks = (struct slot_task *)ctx;
    struct slot_task *t = &tasks[idx];
    tournament(t->slot, t->where, &t->spec, t->cands, selfify(t->cands, t->ncands));
}

static void phase_trace(unsigned host, char **only, int nonly) {
    static struct slot_task tasks[SLOTS_MAX];
    int ntasks = 0;
    struct spec base;
    memset(&base, 0, sizeof base);
    base.work = WORK_TRACE;
    base.lib = ours;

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

        const struct segment *seg = segment_of(scalars[i].name);
        char bname[32];
        snprintf(bname, sizeof bname, "boost.%s", scalars[i].name);
        const struct segment *bseg = segment_of(bname);

        if (scalar_reach[i] < TRACE_SHARE_MIN && seg && scalar_focus[i] >= REACH_MIN) {
            where = "focus";
            s.first = seg->first;
            s.count = seg->count;
            s.passes = seg->passes;
            s.big = (seg->flags & SEG_BIG) != 0;
        } else if (bseg) {
            where = "boost";
            s.first = bseg->first;
            s.count = bseg->count;
            s.passes = bseg->passes;
            s.big = (bseg->flags & SEG_BIG) != 0;
        } else if (scalar_reach[i] < REACH_MIN) {
            out("S slot=%s where=none reach=%llu focus=%llu under=%d", scalars[i].name, (unsigned long long)scalar_reach[i],
                (unsigned long long)scalar_focus[i], REACH_MIN);
            continue;
        }

        struct slot_task *t = &tasks[ntasks++];
        snprintf(t->slot, sizeof t->slot, "%s", scalars[i].name);
        t->where = where;
        t->spec = s;
        memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
        t->ncands = n;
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

            if (trace_reach[family][cls] < TRACE_SHARE_MIN) {
                const struct segment *seg = segment_of(slot);

                if (seg && focus_reach[family][cls] >= REACH_MIN) {
                    where = "focus";
                    s.first = seg->first;
                    s.count = seg->count;
                    s.passes = seg->passes;
                    s.big = (seg->flags & SEG_BIG) != 0;
                } else if (trace_reach[family][cls] < REACH_MIN) {
                    out("S slot=%s where=none reach=%llu focus=%llu under=%d", slot, (unsigned long long)trace_reach[family][cls],
                        (unsigned long long)focus_reach[family][cls], REACH_MIN);
                    continue;
                }
            }

            struct slot_task *t = &tasks[ntasks++];
            snprintf(t->slot, sizeof t->slot, "%s", slot);
            t->where = where;
            t->spec = s;
            memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
            t->ncands = n;
        }
    }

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
        const char *where = "trace";
        const struct segment *vseg = segment_of(values[i].name);

        if (vseg) {
            where = "focus";
            s.first = vseg->first;
            s.count = vseg->count;
            s.passes = vseg->passes;
            s.big = (vseg->flags & SEG_BIG) != 0;
        }

        struct slot_task *t = &tasks[ntasks++];
        snprintf(t->slot, sizeof t->slot, "%s", values[i].name);
        t->where = where;
        t->spec = s;
        memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
        t->ncands = n;
    }

    run_parallel_phase(ntasks, run_slot_task, tasks, BG_TRACE, &base, 0);
}

static void *kernel_named(const char *name, unsigned host) {
    char jcc_name[96];
    snprintf(jcc_name, sizeof jcc_name, "%s_jcc", name);

    if (host & STR_JCC) {
        for (unsigned i = 0; i < str_nkernels; i++) {
            const struct str_kernel *k = &str_kernels[i];

            if (!strcmp(k->name, jcc_name) && !(k->needs & ~host)) {
                return k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
            }
        }
    }

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];

        if (strcmp(k->name, name) || (k->needs & ~host)) {
            continue;
        }

        return k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
    }

    return 0;
}

static void phase_grid(unsigned host, char **only, int nonly) {
    static struct slot_task small_tasks[SLOTS_MAX];
    static struct slot_task large_tasks[SLOTS_MAX];
    int nsmall = 0, nlarge = 0;

    /* Interleave families across classes so parallel workers exercise mixed
     * read/write/compare/search memory traffic simultaneously. Classes >= 20
     * (>= 1 MiB) run sequentially under realistic mixed cut background load so
     * 40 parallel 64 MiB streams do not artificially destroy L3 and bias NT. */
    for (int cls = GRID_FROM; cls <= GRID_TO; cls++) {
        for (int family = 0; family < 6; family++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            char slot[64];
            class_name(slot, sizeof slot, family, cls);

            if (n < 2 || !wanted_slot(slot, only, nonly)) {
                continue;
            }

            struct slot_task *t = (cls >= 20) ? &large_tasks[nlarge++] : &small_tasks[nsmall++];
            memset(&t->spec, 0, sizeof t->spec);
            snprintf(t->slot, sizeof t->slot, "%s", slot);
            t->where = "grid";
            t->spec.work = WORK_GRID;
            t->spec.family = family;
            t->spec.cls = cls;
            t->spec.seed = seed_of(slot);
            memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
            t->ncands = n;
        }
    }

    for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
        struct cand cands[CANDS_MAX];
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

        struct slot_task *t = &small_tasks[nsmall++];
        memset(&t->spec, 0, sizeof t->spec);
        snprintf(t->slot, sizeof t->slot, "%s", values[i].name);
        t->where = "grid";
        t->spec.work = WORK_GRID;
        t->spec.family = value_families[i];
        t->spec.cls = PROBE_CLASS;
        t->spec.seed = seed_of(values[i].name);
        t->spec.slot_kind = SLOT_VALUE;
        t->spec.slot_off = values[i].off;
        memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
        t->ncands = n;
    }

    run_parallel_phase(nsmall, run_slot_task, small_tasks, BG_GRID, 0, 0);

    if (nlarge > 0) {
        struct spec bg;
        memset(&bg, 0, sizeof bg);
        bg.work = WORK_TRACE;
        bg.lib = ours;
        int saved_parallel = use_parallel;
        use_parallel = 0;
        run_parallel_phase(nlarge, run_slot_task, large_tasks, BG_TRACE, &bg, 0);
        use_parallel = saved_parallel;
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
    ref.first = 0;
    ref.count = (unsigned)wl.records;
    ref.big = 1;

    if (!child_value(trace_digest, &ref, &digest)) {
        out("V reference=glibc FAILED");
        exit(1);
    }

    out("V reference=glibc digest=0x%llx", (unsigned long long)digest);

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);

        for (int k = 0; k < n; k++) {
            struct spec s = ref;
            uint64_t got = 0;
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
                struct spec s = ref;
                uint64_t got = 0;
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

/* ---- acceptance (ours vs glibc, net of real noop stand, under full A/B load) ---- */

struct accept_task {
    const char *name;
    struct spec a, b, stand;
};

static void run_accept_one(void *ctx, int idx) {
    struct accept_task *t = &((struct accept_task *)ctx)[idx];
    struct busy before;
    struct trace_mem tm;
    double x[BLOCKS_MAX];
    uint64_t rng = seed_of("accept") ^ seed_of(t->name);
    uint64_t stand_ns = 0, ours_ns = 0, other_ns = 0;
    int blocks = 0, look = 0, stands = 0;
    memset(&tm, 0, sizeof tm);
    busy_read(&before);
    trace_mem_reset(&tm, t->a.big);
    trace_run_arm(&tm, &t->b, 0);
    trace_run_arm(&tm, &t->a, 0);
    int retries = 0;

    while (blocks < BLOCKS_MAX) {
        int first = (int)(next_random(&rng) & 1);
        int stand_after = (int)(next_random(&rng) & 1);
        double r = 0;
        uint64_t b_ours = 0, b_other = 0, b_stand = 0;
        uint64_t m0 = mono_ns(), c0 = now_ns();

        if (!stand_after) {
            b_stand = trace_run_arm(&tm, &t->stand, 0);
        }

        for (int pair = 0; pair < 2; pair++) {
            int left = pair ? !first : first;
            uint64_t one = trace_run_arm(&tm, left ? &t->a : &t->b, 0);
            uint64_t two = trace_run_arm(&tm, left ? &t->b : &t->a, 0);
            uint64_t took_ours = left ? one : two;
            uint64_t took_other = left ? two : one;
            b_ours += took_ours;
            b_other += took_other;
            r += log((double)took_ours / (double)took_other) * 0.5;
        }

        if (stand_after) {
            b_stand = trace_run_arm(&tm, &t->stand, 0);
        }

        if (was_preempted(m0, c0) && retries < 6) {
            retries++;
            continue;
        }

        ours_ns += b_ours;
        other_ns += b_other;
        stand_ns += b_stand;
        stands++;
        x[blocks++] = r;

        if (blocks != LOOKS[look]) {
            continue;
        }

        double alpha = ALPHA / LOOK_COUNT;
        double w[BLOCKS_MAX];
        winsorize(x, blocks, w);
        double m = mean_of(w, blocks);
        double se = se_of(w, blocks, m);
        double faster = signflip(x, blocks, 1);
        double slower = signflip(x, blocks, -1);
        int can_stop = (look + 1 == LOOK_COUNT) || (blocks == LOOKS[0] ? se < 0.005 : blocks == LOOKS[1] ? (se < 0.008 || fabs(m) > 6.0 * se) : 1);
        int decided = can_stop && (faster < alpha || slower < alpha);
        const char *verdict = decided ? (faster < alpha ? "ours_faster" : "ours_slower") : "-";
        double runs = (double)(blocks * 2);
        double mine = (double)ours_ns / runs, theirs = (double)other_ns / runs, empty = (double)stand_ns / (double)stands;
        double denom = theirs - empty;
        double net = denom > 1.0 ? (exp(m) - 1.0) * theirs / denom : 0;
        out("A what=%s runs=%d ratio_ppm=%ld se_ppm=%ld net_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld ours_ns=%llu glibc_ns=%llu stand_ns=%llu verdict=%s",
            t->name, blocks * 2, ppm(m), ppm(se), ppm(net), ppm(faster), ppm(slower), ppm(alpha), (unsigned long long)mine,
            (unsigned long long)theirs, (unsigned long long)empty, verdict);
        look++;

        if (decided) {
            break;
        }
    }

    trace_mem_close(&tm);
    busy_report(t->name, &before);
}

static void accept_segment(const char *name, const struct segment *seg, int bg_mix) {
    struct accept_task task;
    memset(&task, 0, sizeof task);
    task.name = name;
    task.a.work = WORK_TRACE;
    task.a.lib = ours;

    if (seg) {
        task.a.first = seg->first;
        task.a.count = seg->count;
        task.a.passes = seg->passes;
        task.a.big = (seg->flags & SEG_BIG) != 0;
    }

    task.b = task.a;
    task.b.lib = reference;
    task.stand = task.a;
    task.stand.work = WORK_STAND;
    struct spec bg_a, bg_b;
    memset(&bg_a, 0, sizeof bg_a);
    bg_a.work = WORK_TRACE;
    bg_a.lib = ours;
    bg_b = bg_a;
    bg_b.lib = reference;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_accept_one, &task, BG_ACCEPT, bg_mix ? &bg_a : &task.a, bg_mix ? &bg_b : &task.b);
    use_parallel = saved_parallel;
}

static void phase_accept(void) {
    accept_segment("cut", 0, 0);
    const struct segment *full = segment_of("full");

    if (full) {
        accept_segment("full", full, 0);
    }

    const struct segment *real = segment_of("real");

    if (real) {
        accept_segment("real", real, 0);
    }
}

static void phase_accept_prims(char **only, int nonly) {
    for (unsigned i = 0; i < sizeof core_prims / sizeof core_prims[0]; i++) {
        char segname[32];
        snprintf(segname, sizeof segname, "prim.%s", core_prims[i]);

        if (!wanted_slot(core_prims[i], only, nonly) && !wanted_slot(segname, only, nonly)) {
            continue;
        }

        const struct segment *seg = segment_of(segname);

        if (seg) {
            accept_segment(segname, seg, 1);
        }
    }
}

static inline uint64_t rdtsc_now(void) {
    unsigned lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return (uint64_t)hi << 32 | lo;
}

static unsigned diag_bucket(size_t n) {
    if (n == 0) {
        return 0;
    }

    if (n <= 16) {
        return 1;
    }

    if (n <= 32) {
        return 2;
    }

    if (n <= 64) {
        return 3;
    }

    if (n <= 256) {
        return 4;
    }

    if (n <= 4096) {
        return 5;
    }

    if (n <= 65536) {
        return 6;
    }

    return 7;
}

static const char *const op_names[26] = {
    "memcpy",  "memmove", "memmove_ov", "memset", "memcmp", "strlen", "strcpy", "strcat", "strcmp",  "strspn", "strcspn", "memchr", "strnlen",
    "strstr",  "memmem",  "strpbrk",    "strlcpy", "mempcpy", "strlcat", "strncat", "strsep", "strtok", "strtok_r", "bcmp", "bzero", "bcopy",
};

static const char *const bucket_names[8] = {"0", "1..16", "17..32", "33..64", "65..256", "257..4K", "4K..64K", ">64K"};

struct diag_stats {
    uint64_t calls[26][8];
    uint64_t ticks[26][8];
};

static uint64_t replay_diag(const struct lib *l, const uint8_t *src, uint8_t *dst, size_t first, size_t count, struct diag_stats *st) {
    const struct record *trace = wl.trace + first;
    uint64_t s = 0;

    for (size_t i = 0; i < count; i++) {
        const struct record *r = &trace[i];
        const uint8_t *a = src + r->a;
        const uint8_t *set = src + r->b;
        uint8_t *d = dst + r->b;
        size_t n = r->n, k = r->k, m = r->m;
        unsigned b = diag_bucket(n);
        uint64_t t0 = rdtsc_now();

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
                s += cmp_sign(l->memcmp(a, set, n));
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
                s += cmp_sign(l->strcmp((const char *)a, (const char *)set));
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
                s += l->bcmp(a, set, n) != 0;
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

        uint64_t dt = rdtsc_now() - t0;
        st->calls[r->op][b]++;
        st->ticks[r->op][b] += dt;
    }

    return s;
}

static void run_diag_one(void *ctx, int idx) {
    struct accept_task *t = &((struct accept_task *)ctx)[idx];
    struct trace_mem tm;
    struct diag_stats so, sg;
    memset(&tm, 0, sizeof tm);
    memset(&so, 0, sizeof so);
    memset(&sg, 0, sizeof sg);
    trace_mem_reset(&tm, t->a.big);
    trace_run_arm(&tm, &t->b, 1);
    size_t count = t->a.count ? t->a.count : wl.calls;

    for (int rep = 0; rep < 3; rep++) {
        str_dispatch();
        memcpy(tm.dst, wl.dst_image, wl.dst_len);
        sink += replay_diag(ours, tm.src, tm.dst, t->a.first, count, &so);
        memcpy(tm.dst, wl.dst_image, wl.dst_len);
        sink += replay_diag(reference, tm.src, tm.dst, t->a.first, count, &sg);
    }

    for (int op = 0; op < 26; op++) {
        for (int b = 0; b < 8; b++) {
            if (!so.calls[op][b]) {
                continue;
            }

            long long delta = (long long)so.ticks[op][b] - (long long)sg.ticks[op][b];
            out("D what=%s op=%s bucket=%s calls=%llu ours_ticks=%llu glibc_ticks=%llu delta_ticks=%lld", t->name, op_names[op], bucket_names[b],
                (unsigned long long)so.calls[op][b], (unsigned long long)so.ticks[op][b], (unsigned long long)sg.ticks[op][b], delta);
        }
    }

    trace_mem_close(&tm);
}

static void diagnose_segment(const char *name, const struct segment *seg) {
    struct accept_task task;
    memset(&task, 0, sizeof task);
    task.name = name;
    task.a.work = WORK_TRACE;
    task.a.lib = ours;

    if (seg) {
        task.a.first = seg->first;
        task.a.count = seg->count;
        task.a.passes = seg->passes;
        task.a.big = (seg->flags & SEG_BIG) != 0;
    }

    task.b = task.a;
    task.b.lib = reference;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_diag_one, &task, BG_ACCEPT, &task.a, &task.b);
    use_parallel = saved_parallel;
}

static void phase_diagnose(void) {
    const struct segment *real = segment_of("real");
    const struct segment *full = segment_of("full");

    if (real) {
        diagnose_segment("real", real);
    }

    if (full) {
        diagnose_segment("full", full);
    }
}

static void phase_aa(void) {
    struct slot_task task;
    memset(&task, 0, sizeof task);
    snprintf(task.slot, sizeof task.slot, "aa");
    task.where = "trace";
    task.spec.work = WORK_TRACE;
    task.spec.lib = ours;
    task.cands[0].name = "ours.a";
    task.cands[1].name = "ours.b";
    task.ncands = 2;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_slot_task, &task, BG_TRACE, &task.spec, 0);
    use_parallel = saved_parallel;
}

static void run_probe_one(void *ctx, int idx) {
    int times = *(const int *)ctx;
    struct spec s, stand;
    struct trace_mem tm;
    memset(&s, 0, sizeof s);
    memset(&tm, 0, sizeof tm);
    s.work = WORK_TRACE;
    s.lib = ours;
    stand = s;
    stand.work = WORK_STAND;
    trace_mem_reset(&tm, 0);
    trace_run_arm(&tm, &s, 1);

    for (int i = 0; i < times; i++) {
        out("P run=%d trace_ns=%llu stand_ns=%llu", i, (unsigned long long)trace_run_arm(&tm, &s, 0),
            (unsigned long long)trace_run_arm(&tm, &stand, 0));
    }

    trace_mem_close(&tm);
}

static void phase_probe(int times) {
    struct spec bg;
    memset(&bg, 0, sizeof bg);
    bg.work = WORK_TRACE;
    bg.lib = ours;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_probe_one, &times, BG_TRACE, &bg, 0);
    use_parallel = saved_parallel;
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
    "glibc",     memcpy,        memmove,      memset,      memcmp,     strlen,     strcpy,     strcat,     strcmp,
    strspn,      strcspn,       memchr,       strnlen,     strstr,     memmem,     strpbrk,    glibc_strlcpy, mempcpy,
    glibc_strlcat, strncat,     strsep,       strtok,      strtok_r,   bcmp,       glibc_bzero, glibc_bcopy,
};

static const struct lib lib_ours = {
    "ours",       str_memcpy,  str_memmove, str_memset,  str_memcmp,  str_strlen,  str_strcpy,  str_strcat,  str_strcmp,
    str_strspn,   str_strcspn, str_memchr,  str_strnlen, str_strstr,  str_memmem,  str_strpbrk, str_strlcpy, str_mempcpy,
    str_strlcat,  str_strncat, str_strsep,  str_strtok,  str_strtok_r, str_bcmp,   str_bzero,   str_bcopy,
};

static void report_host(void) {
    const struct str_config *config = str_choose();
    int nsmt = count_smt_cpus();
    int total_loaders = (phys_count - 1) + nsmt;
    out("H facts=0x%x config=%s cpu=%d phys=%d smt=%d loaders=%d parallel=%d calls=%zu iters=%d grid_bytes=%d blocks=%zu block_calls=%zu",
        host_facts(), config->name, measured_cpu, phys_count, nsmt, total_loaders, use_parallel, wl.calls, TRACE_ITERS, GRID_BYTES, wl.nsegs,
        wl.records - wl.calls);
    char gov[64], mhz[64], cpu_list[1024];
    out("F key=started value=%lld", (long long)time(0));
    out("F key=l3_kb value=%ld", l3_size_kb(measured_cpu));
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor", measured_cpu);

    if (read_file_str(path, gov, sizeof gov)) {
        out("F key=governor value=%s", gov);
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", measured_cpu);

    if (read_file_str(path, mhz, sizeof mhz)) {
        out("F key=cur_khz value=%s", mhz);
    }

    size_t pos = 0;
    cpu_list[0] = 0;

    for (int i = 0; i < phys_count && pos < sizeof cpu_list - 16; i++) {
        pos += (size_t)snprintf(cpu_list + pos, sizeof cpu_list - pos, i ? ",%d" : "%d", phys_cpus[i]);
    }

    out("F key=phys_cpus value=%s", cpu_list);
    pos = 0;
    cpu_list[0] = 0;

    for (int i = 0; i < phys_count && pos < sizeof cpu_list - 16; i++) {
        if (use_smt && smt_cpus[i] >= 0) {
            pos += (size_t)snprintf(cpu_list + pos, sizeof cpu_list - pos, pos ? ",%d" : "%d", smt_cpus[i]);
        }
    }

    out("F key=smt_cpus value=%s", pos ? cpu_list : "-");
    out("G memcpy=%p memmove=%p memset=%p memcmp=%p strlen=%p strcpy=%p strcmp=%p memchr=%p", (void *)lib_glibc.memcpy, (void *)lib_glibc.memmove,
        (void *)lib_glibc.memset, (void *)lib_glibc.memcmp, (void *)lib_glibc.strlen, (void *)lib_glibc.strcpy, (void *)lib_glibc.strcmp,
        (void *)lib_glibc.memchr);
}

int main(int argc, char **argv) {
    const char *path = "workload.bin";
    char *only[64];
    int nonly = 0;
    int do_list = 0, do_validate = 0, do_trace = 0, do_grid = 0, do_accept = 0, do_accept_prims = 0, do_diagnose = 0, do_aa = 0, probe = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (!strcmp(arg, "--workload") && i + 1 < argc) {
            path = argv[++i];
        } else if (!strcmp(arg, "--cpu") && i + 1 < argc) {
            measured_cpu = atoi(argv[++i]);
        } else if (!strcmp(arg, "--workers") && i + 1 < argc) {
            workers_explicit = 1;
            workers_arg = argv[++i];
        } else if (!strcmp(arg, "--smt") && i + 1 < argc) {
            use_smt = atoi(argv[++i]) != 0;
        } else if (!strcmp(arg, "--parallel") && i + 1 < argc) {
            use_parallel = atoi(argv[++i]) != 0;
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
        } else if (!strcmp(arg, "--accept-prims")) {
            do_accept_prims = 1;
        } else if (!strcmp(arg, "--diagnose")) {
            do_diagnose = 1;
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
    discover_topology();
    load_workload(path);
    str_dispatch();
    unsigned host = host_facts();

    if (!do_list && !do_validate && !do_trace && !do_grid && !do_accept && !do_accept_prims && !do_diagnose && !do_aa && !probe) {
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
        phase_probe(probe);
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
    }

    if (do_accept) {
        phase_accept();
    }

    if (do_accept_prims) {
        phase_accept_prims(only, nonly);
    }

    if (do_diagnose) {
        phase_diagnose();
    }

    busy_report("all", &before);
    out("E sink=0x%llx", (unsigned long long)sink);
    return 0;
}
