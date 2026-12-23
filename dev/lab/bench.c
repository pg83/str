/* The bench: one unified engine for both acceptance and slot search.
 *
 * Acceptance is a weighted geometric mean of:
 *   - mix (50%): emu <= 512B covering the 12 core scalar entries,
 *   - str_long (5%): balanced tail-scalar & scan_tables workload,
 *   - classes (45%): honest per-class ring/sliding-window benchmark calling the
 *     exact public API (lib->memcpy/memmove/memset/memcmp/memchr) with smooth
 *     locality, realistic alignments, and uniform delayed readback (no step
 *     functions, no grid bypass).
 *
 * All physical cores and SMT siblings execute the exact same weighted mix of
 * acceptance tasks in shuffled order — zero synthetic background load. Both
 * acceptance (ours vs glibc) and search (random-table OLS with epoch-SE and
 * pruning on mix/str_long; paired tournaments with page-coloring rotation on
 * each class) run directly on these identical measurement primitives.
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
enum { CLASS_POOL = 64 << 20, CLASS_BYTES = 16 << 20 };
enum { CLASS_FROM = 9, CLASS_TO = 23 };
enum { BLOCKS_MAX = 60, LOOK_COUNT = 5 };
enum { REACH_MIN = 1000 };
enum { DELAY_Q = 16, DELAY_CALLS = 1 };
enum { MAX_CPUS = 256, CANDS_MAX = 32, SLOTS_MAX = 256 };
enum { CHECK_CLASS = 13, CHECK_LARGE = 20 };
enum { CMP_KEPT = 64, CHR_KEPT = 192 };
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

struct kernel_sig {
    const char *name;
    const char *sym;
    unsigned long at;
    const void *fn;
    unsigned size;
    const char *sha;
};

extern const unsigned long names_anchor;
extern const struct named names[];
extern const unsigned names_count;
extern const unsigned bench_format_ver;
extern const char bench_code_sig[];
extern const char bench_ours_sig[];
extern const char bench_glibc_sig[];
extern const char bench_sz_sig[];
extern const char bench_workload_sig[];
extern const struct kernel_sig bench_our_sigs[];
extern const unsigned bench_our_sigs_count;
extern const struct kernel_sig bench_glibc_sigs[];
extern const unsigned bench_glibc_sigs_count;
extern const struct kernel_sig bench_sz_sigs[];
extern const unsigned bench_sz_sigs_count;

extern void sz_lab_init(void);
extern void *(*sz_lab_copy)(void *, const void *, size_t);
extern void *(*sz_lab_move)(void *, const void *, size_t);
extern void *(*sz_lab_fill)(void *, int, size_t);
extern int (*sz_lab_order)(const void *, const void *, size_t);
extern void *(*sz_lab_find_byte)(const void *, int, size_t);

enum { WORK_TRACE, WORK_CLASS, WORK_STAND };
enum { SLOT_NONE, SLOT_SCALAR, SLOT_CLASS, SLOT_VALUE };
enum { BG_OURS, BG_ACCEPT };

struct spec {
    int work;
    unsigned first, count, passes;
    int big;
    int diverse;
    int cold;
    int slot_kind;
    unsigned slot_off;
    unsigned slot_index;
    void *fn;
    size_t value;
    const struct lib *lib;
    int family, cls;
    uint64_t seed;
    uint64_t bytes;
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
    _Atomic int ready_workers;
    _Atomic int stop_load;
};

static volatile uint64_t sink;
static struct workload wl;
static const struct lib *ours;
static const struct lib *reference;

static int measured_cpu = -1;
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
static const char *preset_name;
static struct str_table preset_table;
static int has_preset;

static void dispatch_table(void) {
    str_dispatch();

    if (has_preset) {
        str_table = preset_table;
    }
}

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

        if (*end == '-') {
            char *end2;
            long hi = strtol(end + 1, &end2, 10);

            if (end2 > end + 1 && hi >= v) {
                for (long c = v; c <= hi && *count < MAX_CPUS; c++) {
                    into[(*count)++] = (int)c;
                }

                text = *end2 ? end2 + 1 : end2;
                continue;
            }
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

static char loaded_workload_sig[65];

static inline uint32_t sha_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];

    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }

    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];

    for (int i = 0; i < 64; i++) {
        uint32_t s1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
    st[4] += e;
    st[5] += f;
    st[6] += g;
    st[7] += h;
}

static void sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    size_t off = 0;

    while (off + 64 <= len) {
        sha256_block(st, data + off);
        off += 64;
    }

    uint8_t tail[128];
    size_t rem = len - off;
    memset(tail, 0, sizeof tail);

    if (rem) {
        memcpy(tail, data + off, rem);
    }

    tail[rem] = 0x80;
    size_t total = (rem < 56) ? 64 : 128;
    uint64_t bits = (uint64_t)len * 8;

    for (int i = 0; i < 8; i++) {
        tail[total - 1 - i] = (uint8_t)(bits >> (i * 8));
    }

    sha256_block(st, tail);

    if (total == 128) {
        sha256_block(st, tail + 64);
    }

    static const char hex[] = "0123456789abcdef";

    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            out_hex[i * 8 + j] = hex[(st[i] >> (28 - j * 4)) & 0xf];
        }
    }

    out_hex[64] = 0;
}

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
    sha256_hex(base, (size_t)st.st_size, loaded_workload_sig);

    if (bench_workload_sig[0] && strcmp(loaded_workload_sig, bench_workload_sig)) {
        fprintf(stderr, "%s: workload sha256 mismatch (bench built for %s, got %s)\n", path, bench_workload_sig, loaded_workload_sig);
        exit(2);
    }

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

static int use_diverse = 0;
static int use_cold = 0;

static inline __attribute__((always_inline)) uint64_t exec_one(const struct lib *l, const uint8_t *src, uint8_t *dst, const struct record *r) {
    uint64_t s = 0;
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

    return s;
}

/* 8 distinct call-site wrappers at staggered mod-64 / mod-4096 offsets to
 * break single-callsite BTB/TAGE aliasing with bench.c. */
#define DEF_SITE(ID, PAD) \
    static __attribute__((noinline, aligned(64))) uint64_t call_site_##ID( \
        const struct lib *l, const uint8_t *src, uint8_t *dst, const struct record *r) { \
        __asm__ volatile(".nops " #PAD); \
        return exec_one(l, src, dst, r); \
    }

DEF_SITE(0, 1)
DEF_SITE(1, 9)
DEF_SITE(2, 17)
DEF_SITE(3, 25)
DEF_SITE(4, 33)
DEF_SITE(5, 41)
DEF_SITE(6, 49)
DEF_SITE(7, 57)

/* 256 branchy ~128B blocks (~32 KB total .text, 1024 conditional branches) to
 * simulate real application L1I / Op-Cache (DSB) / BTB pressure between calls. */
#define CHURN_1(NAME, VAL)                                                                  \
    static __attribute__((noinline, aligned(64))) uint64_t churn_##NAME(uint64_t x) {       \
        uint64_t a = x ^ (0x9e3779b97f4a7c15ULL * (uint64_t)((VAL) + 1));                   \
        { if (a & 1) a = (a >> 1) ^ 0xbf58476d1ce4e5b9ULL; else a += 0x94d049bb133111ebULL; } \
        { if (a & 4) a ^= (a << 13); else a ^= (a >> 7); }                                  \
        { if (a & 16) a *= 0x517cc1b727220a95ULL; else a += (a >> 17); }                    \
        { if (a & 64) a ^= (a << 5); else a -= 0x2545f4914f6cdd1dULL; }                     \
        __asm__ volatile("" : "+r"(a));                                                     \
        return a;                                                                           \
    }
#define CHURN_ROW(H) \
    CHURN_1(H##0, 0x##H##0) CHURN_1(H##1, 0x##H##1) CHURN_1(H##2, 0x##H##2) CHURN_1(H##3, 0x##H##3) \
    CHURN_1(H##4, 0x##H##4) CHURN_1(H##5, 0x##H##5) CHURN_1(H##6, 0x##H##6) CHURN_1(H##7, 0x##H##7) \
    CHURN_1(H##8, 0x##H##8) CHURN_1(H##9, 0x##H##9) CHURN_1(H##a, 0x##H##a) CHURN_1(H##b, 0x##H##b) \
    CHURN_1(H##c, 0x##H##c) CHURN_1(H##d, 0x##H##d) CHURN_1(H##e, 0x##H##e) CHURN_1(H##f, 0x##H##f)

CHURN_ROW(0) CHURN_ROW(1) CHURN_ROW(2) CHURN_ROW(3)
CHURN_ROW(4) CHURN_ROW(5) CHURN_ROW(6) CHURN_ROW(7)
CHURN_ROW(8) CHURN_ROW(9) CHURN_ROW(a) CHURN_ROW(b)
CHURN_ROW(c) CHURN_ROW(d) CHURN_ROW(e) CHURN_ROW(f)

#define CROW_PTRS(H) \
    churn_##H##0, churn_##H##1, churn_##H##2, churn_##H##3, \
    churn_##H##4, churn_##H##5, churn_##H##6, churn_##H##7, \
    churn_##H##8, churn_##H##9, churn_##H##a, churn_##H##b, \
    churn_##H##c, churn_##H##d, churn_##H##e, churn_##H##f

static uint64_t (*const churn_fns[256])(uint64_t) = {
    CROW_PTRS(0), CROW_PTRS(1), CROW_PTRS(2), CROW_PTRS(3),
    CROW_PTRS(4), CROW_PTRS(5), CROW_PTRS(6), CROW_PTRS(7),
    CROW_PTRS(8), CROW_PTRS(9), CROW_PTRS(a), CROW_PTRS(b),
    CROW_PTRS(c), CROW_PTRS(d), CROW_PTRS(e), CROW_PTRS(f),
};

static __attribute__((noinline)) uint64_t icache_churn(uint64_t x) {
    for (int step = 0; step < 12; step++) {
        x = churn_fns[x & 255](x);
    }

    return x;
}

static uint64_t replay(const struct lib *l, const uint8_t *src, uint8_t *dst, size_t first, size_t count, int diverse, int cold) {
    const struct record *trace = wl.trace + first;
    uint64_t s = 0;

    if (!diverse && !cold) {
        for (size_t i = 0; i < count; i++) {
            s += exec_one(l, src, dst, &trace[i]);
        }

        return s;
    }

    for (size_t i = 0; i < count; i++) {
        switch ((i * 5 + (i >> 3)) & 7) {
            case 0: s += call_site_0(l, src, dst, &trace[i]); break;
            case 1: s += call_site_1(l, src, dst, &trace[i]); break;
            case 2: s += call_site_2(l, src, dst, &trace[i]); break;
            case 3: s += call_site_3(l, src, dst, &trace[i]); break;
            case 4: s += call_site_4(l, src, dst, &trace[i]); break;
            case 5: s += call_site_5(l, src, dst, &trace[i]); break;
            case 6: s += call_site_6(l, src, dst, &trace[i]); break;
            default: s += call_site_7(l, src, dst, &trace[i]); break;
        }

        if (cold && (i & 7) == 7) {
            s ^= icache_churn(s ^ (uint64_t)i);
        }
    }

    return s;
}

/* ---- per-worker trace memory (mapped once per process, page-colored by pointer shift) ---- */

enum { TRACE_COLOR_PAGES = 256 };

struct trace_mem {
    uint8_t *src;
    uint8_t *dst;
    uint8_t *src_raw;
    uint8_t *dst_raw;
    size_t src_len;
    size_t dst_len;
    size_t src_map_len;
    size_t dst_map_len;
};

static void trace_mem_close(struct trace_mem *m) {
    if (m->src_raw) {
        munmap(m->src_raw, m->src_map_len);
        m->src_raw = 0;
        m->src = 0;
        m->src_map_len = 0;
    }

    if (m->dst_raw) {
        munmap(m->dst_raw, m->dst_map_len);
        m->dst_raw = 0;
        m->dst = 0;
        m->dst_map_len = 0;
    }

    m->src_len = m->dst_len = 0;
}

static void trace_mem_reset_colored(struct trace_mem *m, int big, uint64_t *rng) {
    size_t pad = (size_t)TRACE_COLOR_PAGES * PAGE_SIZE;
    size_t src_shift = rng ? (size_t)(next_random(rng) % TRACE_COLOR_PAGES) * PAGE_SIZE : 0;
    size_t dst_shift = rng ? (size_t)(next_random(rng) % TRACE_COLOR_PAGES) * PAGE_SIZE : 0;
    size_t src_len = wl.src_len + (big ? wl.big_src : 0);
    size_t dst_len = wl.dst_len + (big ? wl.big_dst : 0);
    size_t need_src = src_len + pad;
    size_t need_dst = dst_len + pad;

    if (!m->src_raw || m->src_map_len < need_src || m->dst_map_len < need_dst) {
        trace_mem_close(m);
        size_t alloc_src = wl.src_len + wl.big_src + pad;
        size_t alloc_dst = wl.dst_len + wl.big_dst + pad;
        uint8_t *src_raw = mmap(0, alloc_src, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        uint8_t *dst_raw = mmap(0, alloc_dst, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (src_raw == MAP_FAILED || dst_raw == MAP_FAILED) {
            die("mmap trace");
        }

        /* Fault every page once locally on this worker's NUMA node; never mmap/munmap again. */
        memset(src_raw, 0x55, alloc_src);
        memset(dst_raw, 0x55, alloc_dst);
        m->src_raw = src_raw;
        m->dst_raw = dst_raw;
        m->src_map_len = alloc_src;
        m->dst_map_len = alloc_dst;
    } else if (big) {
        /* Restore 0x55 guard bytes in the shifted border if a previous epoch used a larger offset. */
        memset(m->src_raw + src_shift + wl.src_len, 0x55, pad);
        memset(m->dst_raw + dst_shift + wl.dst_len, 0x55, pad);
    }

    m->src = m->src_raw + src_shift;
    m->dst = m->dst_raw + dst_shift;
    m->src_len = src_len;
    m->dst_len = dst_len;
    memcpy(m->src, wl.src, wl.src_len);
    memcpy(m->dst, wl.dst_image, wl.dst_len);
}

static void trace_mem_reset(struct trace_mem *m, int big) {
    trace_mem_reset_colored(m, big, 0);
}

static void apply(const struct spec *s);

static uint64_t trace_run_arm_current(struct trace_mem *m, const struct spec *s, unsigned passes_override) {
    const struct lib *lib = s->work == WORK_STAND ? &lib_noop : (s->lib ? s->lib : ours);
    unsigned passes = passes_override ? passes_override : (s->passes ? s->passes : TRACE_ITERS);
    size_t count = s->count ? s->count : wl.calls;
    memcpy(m->dst, wl.dst_image, wl.dst_len);
    uint64_t acc = 0;
    uint64_t started = now_ns();

    for (unsigned i = 0; i < passes; i++) {
        acc += replay(lib, m->src, m->dst, s->first, count, s->diverse || use_diverse, s->cold || use_cold);
    }

    uint64_t took = now_ns() - started;
    sink = sink + acc;
    return took;
}

static uint64_t trace_run_arm(struct trace_mem *m, const struct spec *s, unsigned passes_override) {
    dispatch_table();
    apply(s);
    return trace_run_arm_current(m, s, passes_override);
}

/* ---- unified class runner (public API, smooth ring + sliding window, uniform delay_ring) ---- */

struct class_mem {
    uint8_t *one, *two;
    uint8_t *one_raw, *two_raw;
    size_t map_len;
    int two_dirty;
};

static struct trace_mem worker_tm;
static struct class_mem worker_cm;

static void class_mem_close(struct class_mem *cm) {
    if (cm->one_raw) {
        munmap(cm->one_raw, cm->map_len);
        cm->one_raw = 0;
        cm->one = 0;
    }

    if (cm->two_raw) {
        munmap(cm->two_raw, cm->map_len);
        cm->two_raw = 0;
        cm->two = 0;
    }

    cm->map_len = 0;
    cm->two_dirty = 0;
}

static void class_mem_reset_colored(struct class_mem *cm, uint64_t *rng) {
    size_t pad = (size_t)TRACE_COLOR_PAGES * PAGE_SIZE;
    size_t s1 = rng ? (size_t)(next_random(rng) % TRACE_COLOR_PAGES) * PAGE_SIZE : 0;
    size_t s2 = rng ? (size_t)(next_random(rng) % TRACE_COLOR_PAGES) * PAGE_SIZE : 0;
    size_t map_len = (size_t)CLASS_POOL + pad;

    if (!cm->one_raw || cm->map_len < map_len) {
        class_mem_close(cm);
        uint8_t *one_raw = mmap(0, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        uint8_t *two_raw = mmap(0, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

        if (one_raw == MAP_FAILED || two_raw == MAP_FAILED) {
            die("mmap class");
        }

        /* Break Linux's shared zero page once locally on this worker's NUMA node. */
        memset(one_raw, 0x55, map_len);
        memset(two_raw, 0x55, map_len);
        cm->one_raw = one_raw;
        cm->two_raw = two_raw;
        cm->map_len = map_len;
        cm->two_dirty = 0;
    }

    cm->one = cm->one_raw + s1;
    cm->two = cm->two_raw + s2;
}

static void class_mem_prepare(struct class_mem *cm, int family, uint64_t *rng) {
    class_mem_reset_colored(cm, rng);

    if (family == 4 && cm->two_dirty) {
        memset(cm->two_raw, 0x55, cm->map_len);
        cm->two_dirty = 0;
    } else if (family == 3) {
        cm->two_dirty = 1;
    }
}

static void worker_mem_init(void) {
    trace_mem_reset(&worker_tm, 1);
    class_mem_reset_colored(&worker_cm, 0);
}

static void worker_mem_close(void) {
    class_mem_close(&worker_cm);
    trace_mem_close(&worker_tm);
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
    while (dr->count >= DELAY_CALLS) {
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

/* Realistic alignment distribution matching real/emu: ~15% 64B, 20% 16B, 15% 8B, 50% unaligned. */
static inline size_t draw_align(uint64_t *rng) {
    uint64_t r = next_random(rng);
    unsigned p = (unsigned)(r & 127);

    if (p < 19) {
        return 0;
    }

    if (p < 45) {
        return (size_t)(((r >> 8) % 3) + 1) * 16;
    }

    if (p < 64) {
        return (size_t)((r >> 8) & 3) * 16 + 8;
    }

    size_t a = (size_t)((r >> 8) & 63);
    return (a & 7) ? a : a + 1;
}

/* Scale-invariant ring + sliding window (~2*n per-buffer footprint, clamped to [64 KiB, 64 MiB])
 * slowly drifting across CLASS_POOL so small classes stay warm in L2, medium classes live in
 * L2/L3, and >L3/share classes naturally spill to DRAM without premature NT eviction. */
static inline size_t class_pick_off(size_t want, int streaming, size_t *win_base, size_t *ring_cur, uint64_t *rng) {
    size_t lim = (size_t)CLASS_POOL - want - 64;
    size_t align = draw_align(rng);
    size_t win = want * 2;

    if (win < (64u << 10)) {
        win = 64u << 10;
    }

    if (win > lim) {
        win = lim;
    }

    size_t span = win > want ? win - want : 1;
    size_t off;

    if (streaming) {
        size_t stride = (want + 127) & ~(size_t)63;
        size_t rel = *ring_cur;

        if (rel >= span) {
            rel = 0;
            *win_base = (*win_base + (win >> 2)) % lim;
        }

        off = (*win_base + rel) % lim;
        *ring_cur = rel + stride;
    } else {
        off = (*win_base + (size_t)(next_random(rng) % span)) % lim;
    }

    off = (off & ~(size_t)63) | align;
    return off;
}

static size_t class_draw_len(int family, int cls, uint64_t *rng) {
    size_t low = (size_t)1 << cls;

    if (family != 5) {
        return low + 1 + (size_t)(next_random(rng) % low);
    }

    if (cls >= CLASS_FROM) {
        return low + 161 + (size_t)(next_random(rng) % (low - 160));
    }

    size_t lo = low + 98;
    size_t hi = 2 * low + 160;
    return lo + (size_t)(next_random(rng) % (hi - lo + 1));
}

static uint64_t class_run_arm_body(struct class_mem *cm, const struct lib *lib, int family, int cls, uint64_t bytes_limit, uint64_t seed,
                                   uint64_t *out_acc) {
    uint64_t rng = seed, bytes = 0, acc = 0, call_idx = 0;
    size_t win1 = (size_t)(next_random(&rng) % (CLASS_POOL / 2));
    size_t win2 = (size_t)(next_random(&rng) % (CLASS_POOL / 2));
    size_t seq1 = 0, seq2 = 0;
    struct delay_ring dr;
    memset(&dr, 0, sizeof dr);
    uint64_t started = now_ns();

    while (bytes < bytes_limit) {
        size_t n = class_draw_len(family, cls, &rng);
        int streaming = (int)(call_idx & 1);
        bytes += n;
        call_idx++;

        switch (family) {
            case 0: {
                size_t o1 = class_pick_off(n, streaming, &win1, &seq1, &rng);
                size_t o2 = class_pick_off(n, streaming, &win2, &seq2, &rng);

                /* 25% realistic malloc/mmap 4K page-offset pairs ((dst - src) % 4096 in {0, 2, 8, 16}). */
                if ((call_idx & 3) == 0) {
                    static const size_t alias_d[4] = {0, 2, 8, 16};
                    size_t want_p = (o1 + alias_d[(call_idx >> 2) & 3]) & (PAGE_SIZE - 1);
                    size_t cand = (o2 & ~(size_t)(PAGE_SIZE - 1)) | want_p;

                    if (cand + n + 64 <= (size_t)CLASS_POOL) {
                        o2 = cand;
                    }
                }

                lib->memcpy(cm->two + o2, cm->one + o1, n);
                delay_push(&dr, cm->two + o2, n, &acc);
                break;
            }

            case 1: {
                size_t delta = 1 + (size_t)(next_random(&rng) % (n - 1));
                size_t o1 = class_pick_off(n + delta, streaming, &win1, &seq1, &rng);
                lib->memmove(cm->one + o1, cm->one + o1 + delta, n);
                delay_push(&dr, cm->one + o1, n, &acc);
                break;
            }

            case 2: {
                size_t delta = 1 + (size_t)(next_random(&rng) % (n - 1));
                size_t o1 = class_pick_off(n + delta, streaming, &win1, &seq1, &rng);
                lib->memmove(cm->one + o1 + delta, cm->one + o1, n);
                delay_push(&dr, cm->one + o1 + delta, n, &acc);
                break;
            }

            case 3: {
                size_t o2 = class_pick_off(n, streaming, &win2, &seq2, &rng);
                lib->memset(cm->two + o2, (int)((n ^ call_idx) & 0xff), n);
                delay_push(&dr, cm->two + o2, n, &acc);
                break;
            }

            case 4: {
                size_t o1 = class_pick_off(n, streaming, &win1, &seq1, &rng);
                size_t o2 = class_pick_off(n, streaming, &win2, &seq2, &rng);
                size_t at = (next_random(&rng) & 1) ? n : (n / 2 + (size_t)(next_random(&rng) % (n - n / 2)));

                if (at < CMP_KEPT && at < n) {
                    at = CMP_KEPT;
                }

                if (at < n) {
                    cm->two[o2 + at] = (uint8_t)(0x55 ^ (1 + (next_random(&rng) & 1) * 0xfe));
                }

                acc += cmp_sign(lib->memcmp(cm->one + o1, cm->two + o2, n));

                if (at < n) {
                    cm->two[o2 + at] = 0x55;
                }

                break;
            }

            default: {
                size_t o1 = class_pick_off(n, streaming, &win1, &seq1, &rng);
                size_t at = n;

                if (n > CHR_KEPT + 16 && (next_random(&rng) & 1)) {
                    size_t lo_at = n / 2 > CHR_KEPT ? n / 2 : CHR_KEPT;
                    at = lo_at + (size_t)(next_random(&rng) % (n - lo_at));
                }

                if (at < n) {
                    cm->one[o1 + at] = 0x01;
                }

                acc += where(lib->memchr(cm->one + o1, 0x01, n), cm->one + o1);

                if (at < n) {
                    cm->one[o1 + at] = 0x55;
                }

                break;
            }
        }
    }

    delay_flush(&dr, &acc);
    uint64_t took = now_ns() - started;
    sink = sink + acc;

    if (out_acc) {
        *out_acc = acc;
    }

    return took;
}

static uint64_t class_run_arm(struct class_mem *cm, const struct spec *s, uint64_t seed, uint64_t *out_acc) {
    const struct lib *lib = s->lib ? s->lib : ours;
    uint64_t min_bytes = (uint64_t)2 * ((uint64_t)1 << s->cls);
    uint64_t def_bytes = (uint64_t)CLASS_BYTES > min_bytes ? (uint64_t)CLASS_BYTES : min_bytes;
    uint64_t bytes_limit = s->bytes ? s->bytes : def_bytes;
    dispatch_table();
    apply(s);
    return class_run_arm_body(cm, lib, s->family, s->cls, bytes_limit, seed, out_acc);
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

static const unsigned cut_offsets[6] = {
    offsetof(struct str_table, copy_no_cut),
    offsetof(struct str_table, copy_of_cut),
    offsetof(struct str_table, copy_ob_cut),
    offsetof(struct str_table, fill_cut),
    offsetof(struct str_table, cmp_cut),
    offsetof(struct str_table, chr_cut),
};

static const char *const family_names[6] = {"copy_no", "copy_of", "copy_ob", "fill", "cmp", "chr"};

static uint64_t reach_count;
static uint64_t class_reach[6][CLASS_TO + 1];
static uint64_t scalar_reach[24];
static unsigned reach_cls;
static void *reach_fns[STR_REGIMES];
static size_t reach_cuts[STR_CUTS];

static unsigned size_class_c(size_t n) {
    return n > 1 ? 63u ^ (unsigned)__builtin_clzll(n - 1) : 0u;
}

static void *pick_reach_fn(size_t n) {
    if (n <= reach_cuts[0]) {
        return reach_fns[0];
    }

    if (n <= reach_cuts[1]) {
        return reach_fns[1];
    }

    return reach_fns[2];
}

static void *count_copy(u8 *d, const u8 *s, size_t n) {
    if (size_class_c(n) == reach_cls) {
        reach_count++;
    }

    return ((void *(*)(u8 *, const u8 *, size_t))pick_reach_fn(n))(d, s, n);
}

static void *count_fill(u8 *d, int c, size_t n) {
    if (size_class_c(n) == reach_cls) {
        reach_count++;
    }

    return ((void *(*)(u8 *, int, size_t))pick_reach_fn(n))(d, c, n);
}

static int count_cmp(const u8 *a, const u8 *b, size_t n) {
    if (size_class_c(n) == reach_cls) {
        reach_count++;
    }

    return ((int (*)(const u8 *, const u8 *, size_t))pick_reach_fn(n))(a, b, n);
}

static void *count_chr(const u8 *s, u8 c, size_t n) {
    if (size_class_c(n) == reach_cls) {
        reach_count++;
    }

    return ((void *(*)(const u8 *, u8, size_t))pick_reach_fn(n))(s, c, n);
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

        case SLOT_CLASS: {
            void **fns = (void **)(t + class_offsets[s->family]);
            size_t *cuts = (size_t *)(t + cut_offsets[s->family]);

            for (unsigned i = 0; i < STR_REGIMES; i++) {
                fns[i] = s->fn;
            }

            for (unsigned i = 0; i < STR_CUTS; i++) {
                cuts[i] = SIZE_MAX;
            }

            break;
        }

        case SLOT_VALUE:
            *(size_t *)(t + s->slot_off) = s->value;
            break;

        default:
            break;
    }
}

static uint64_t reach(const struct spec *s) {
    char *t = (char *)&str_table;
    str_dispatch();
    reach_count = 0;

    if (s->slot_kind == SLOT_SCALAR) {
        void **slot = (void **)(t + s->slot_off);

        for (unsigned i = 0; i < sizeof shims / sizeof shims[0]; i++) {
            if (shims[i].off == s->slot_off) {
                *shims[i].saved = *slot;
                *slot = shims[i].fn;
                break;
            }
        }
    } else {
        void **fns = (void **)(t + class_offsets[s->family]);
        size_t *cuts = (size_t *)(t + cut_offsets[s->family]);
        void *shim = s->family == 3 ? (void *)count_fill
                   : s->family == 4 ? (void *)count_cmp
                   : s->family == 5 ? (void *)count_chr
                                    : (void *)count_copy;
        reach_cls = s->slot_index;

        for (unsigned i = 0; i < STR_REGIMES; i++) {
            reach_fns[i] = fns[i];
            fns[i] = shim;
        }

        for (unsigned i = 0; i < STR_CUTS; i++) {
            reach_cuts[i] = cuts[i];
            cuts[i] = SIZE_MAX;
        }
    }

    if (s->work == WORK_CLASS) {
        struct class_mem cm;
        memset(&cm, 0, sizeof cm);
        class_mem_reset_colored(&cm, 0);
        class_run_arm_body(&cm, ours, s->family, s->cls, s->bytes ? s->bytes : (1u << 20), s->seed ? s->seed : 1, 0);
        class_mem_close(&cm);
    } else {
        struct trace_mem tm;
        memset(&tm, 0, sizeof tm);
        trace_mem_reset(&tm, s->big);
        sink = sink + replay(ours, tm.src, tm.dst, s->first, s->count ? s->count : wl.calls, 0, 0);
        trace_mem_close(&tm);
    }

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

/* ---- stationary mixed-acceptance load (no synthetic background; every core runs the acceptance suite) ---- */

static void bg_run(int kind, _Atomic int *ready, _Atomic int *stop, uint64_t seed) {
    uint64_t rng = seed;
    dispatch_table();
    const struct segment *seg_mix = segment_of("mix");
    const struct segment *seg_long = segment_of("str_long");
    worker_mem_init();

    if (ready) {
        atomic_fetch_add(ready, 1);
    }

    uint64_t acc = 0;
    size_t mix_first = seg_mix ? seg_mix->first : 0;
    size_t mix_count = seg_mix ? seg_mix->count : wl.calls;
    size_t long_first = seg_long ? seg_long->first : 0;
    size_t long_count = seg_long ? seg_long->count : wl.calls;

    /* Sample components in exact geomean acceptance proportions:
     *   50% mix, 5% str_long, 20% copy_no, 10% fill, 5% cmp, 4% chr, 3% copy_of, 3% copy_ob. */
    while (!atomic_load_explicit(stop, memory_order_relaxed)) {
        const struct lib *lib = (kind == BG_ACCEPT && (next_random(&rng) & 1)) ? reference : ours;
        unsigned u = (unsigned)(next_random(&rng) % 100);

        if (u < 50) {
            size_t pos = mix_count ? (size_t)(next_random(&rng) % mix_count) : 0;
            size_t chunk = mix_count - pos;

            if (chunk > 8192) {
                chunk = 8192;
            }

            acc += replay(lib, worker_tm.src, worker_tm.dst, mix_first + pos, chunk, 0, 0);
        } else if (u < 55) {
            size_t pos = long_count ? (size_t)(next_random(&rng) % long_count) : 0;
            size_t chunk = long_count - pos;

            if (chunk > 2048) {
                chunk = 2048;
            }

            acc += replay(lib, worker_tm.src, worker_tm.dst, long_first + pos, chunk, 0, 0);
        } else {
            int fam, lo_cls;

            if (u < 75) {
                fam = 0;
                lo_cls = CLASS_FROM;
            } else if (u < 85) {
                fam = 3;
                lo_cls = CLASS_FROM;
            } else if (u < 90) {
                fam = 4;
                lo_cls = 7;
            } else if (u < 94) {
                fam = 5;
                lo_cls = 5;
            } else if (u < 97) {
                fam = 1;
                lo_cls = CLASS_FROM;
            } else {
                fam = 2;
                lo_cls = CLASS_FROM;
            }

            int cls = lo_cls + (int)(next_random(&rng) % (unsigned)(CLASS_TO - lo_cls + 1));
            class_run_arm_body(&worker_cm, lib, fam, cls, 4u << 20, next_random(&rng), 0);
        }
    }

    sink = sink + acc;
    worker_mem_close();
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

    if (a->work == WORK_CLASS) {
        class_mem_prepare(&worker_cm, a->family, &rng);
        class_run_arm(&worker_cm, a, a->seed ^ 0x123456789abcdef0ull, 0);
        class_run_arm(&worker_cm, b, a->seed ^ 0x0fedcba987654321ull, 0);
    } else {
        trace_mem_reset_colored(&worker_tm, a->big, &rng);
        trace_run_arm(&worker_tm, a, 0);
        trace_run_arm(&worker_tm, b, 0);
    }

    int retries = 0;
    int epoch = (a->work == WORK_CLASS) ? 8 : 5;
    int epoch_at = 0;
    double z = normal_z(alpha);

    while (blocks < BLOCKS_MAX) {
        if (blocks > epoch_at && (blocks % epoch) == 0) {
            if (a->work == WORK_CLASS) {
                struct spec wa = *a, wb = *b;
                wa.bytes = 4u << 20;
                wb.bytes = 4u << 20;
                class_mem_prepare(&worker_cm, a->family, &rng);
                class_run_arm(&worker_cm, &wa, a->seed ^ (uint64_t)blocks, 0);
                class_run_arm(&worker_cm, &wb, a->seed ^ (uint64_t)blocks, 0);
            } else {
                trace_mem_reset_colored(&worker_tm, a->big, &rng);
                trace_run_arm(&worker_tm, a, 1);
                trace_run_arm(&worker_tm, b, 1);
            }

            epoch_at = blocks;
        }

        int first = (int)(next_random(&rng) & 1);
        double r = 0;
        uint64_t bseed = a->seed + (uint64_t)(blocks + 1) * 0x9e3779b97f4a7c15ull;
        uint64_t ta[2], tb[2];

        /* Untimed lead-in on bseed absorbs the one-time cold-window fault and makes the
         * ABBA palindrome execute all 4 ordered transitions {A|A, B|A, B|B, A|B} identically
         * for both coin flips of `first`. */
        if (a->work == WORK_CLASS) {
            class_run_arm(&worker_cm, first ? b : a, bseed, 0);
            class_run_arm(&worker_cm, first ? a : b, bseed, 0);
        }

        uint64_t m0 = mono_ns(), c0 = now_ns();

        for (int pair = 0; pair < 2; pair++) {
            int left = pair ? !first : first;
            uint64_t one, two;

            if (a->work == WORK_CLASS) {
                one = class_run_arm(&worker_cm, left ? a : b, bseed, 0);
                two = class_run_arm(&worker_cm, left ? b : a, bseed, 0);
            } else {
                one = trace_run_arm(&worker_tm, left ? a : b, 0);
                two = trace_run_arm(&worker_tm, left ? b : a, 0);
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
        int can_stop = is_last || (blocks == LOOKS[0] ? (se < 0.005 || fabs(m) > 6.0 * se) : 1);
        int sig = (faster < alpha || slower < alpha);
        int equiv = (!early && blocks >= LOOKS[1] && (fabs(m) + z * se < log(1.0 + RES_BAND)));
        int stop_sig = can_stop && sig;
        const char *vstr = stop_sig ? (faster < alpha ? "faster" : "slower") : "-";
        out("T slot=%s where=%s stage=%d cand=%s leader=%s runs=%d ratio_ppm=%ld se_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld verdict=%s",
            slot, where, stage, b_name, a_name, blocks * 2, ppm(m), ppm(se), ppm(faster), ppm(slower), ppm(alpha), vstr);
        look++;

        if (stop_sig) {
            verdict_code = faster < alpha ? 1 : -1;
            break;
        }

        if (equiv) {
            break;
        }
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

/* ---- simultaneous random-table OLS search with epoch-SE & pruning (mix / str_long) ---- */

enum { DOE_MAX_SLOTS = 16, DOE_MAX_DIM = 128, DOE_MAX_M = 256, DOE_MAX_EPOCHS = 24, DOE_MAX_ROUNDS = 4 };

struct doe_slot {
    char name[64];
    int slot_kind;
    unsigned slot_off;
    struct cand cands[CANDS_MAX];
    int ncands;
    int active[CANDS_MAX];
    int nactive;
    int locked_cand;
};

static int solve_linear_system(int n, double *a, double *b, double *x) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        double best = fabs(a[i * n + i]);

        for (int r = i + 1; r < n; r++) {
            double v = fabs(a[r * n + i]);

            if (v > best) {
                best = v;
                piv = r;
            }
        }

        if (best < 1e-12) {
            return 0;
        }

        if (piv != i) {
            for (int c = i; c < n; c++) {
                double tmp = a[i * n + c];
                a[i * n + c] = a[piv * n + c];
                a[piv * n + c] = tmp;
            }

            double tb = b[i];
            b[i] = b[piv];
            b[piv] = tb;
        }

        double diag = a[i * n + i];

        for (int r = i + 1; r < n; r++) {
            double f = a[r * n + i] / diag;

            if (f == 0.0) {
                continue;
            }

            for (int c = i; c < n; c++) {
                a[r * n + c] -= f * a[i * n + c];
            }

            b[r] -= f * b[i];
        }
    }

    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];

        for (int c = i + 1; c < n; c++) {
            s -= a[i * n + c] * x[c];
        }

        x[i] = s / a[i * n + i];
    }

    return 1;
}

static void doe_apply_slot(const struct doe_slot *ds, int cand_idx) {
    char *t = (char *)&str_table;

    if (ds->slot_kind == SLOT_VALUE) {
        *(size_t *)(t + ds->slot_off) = ds->cands[cand_idx].value;
    } else {
        *(void **)(t + ds->slot_off) = ds->cands[cand_idx].fn;
    }
}

static void search_trace_doe(const char *where, const struct spec *base, struct doe_slot *slots, int nslots) {
    if (nslots <= 0) {
        return;
    }

    struct busy before;
    busy_read(&before);
    uint64_t rng = seed_of("doe") ^ seed_of(where);

    for (int s = 0; s < nslots; s++) {
        slots[s].nactive = slots[s].ncands;
        slots[s].locked_cand = 0;

        for (int c = 0; c < slots[s].ncands; c++) {
            slots[s].active[c] = 1;
        }
    }

    static const int round_epochs[DOE_MAX_ROUNDS] = {6, 8, 12, 16};
    double (*beta_ep)[CANDS_MAX][DOE_MAX_EPOCHS] = calloc((size_t)nslots, sizeof *beta_ep);
    double *xtx = calloc(DOE_MAX_DIM * DOE_MAX_DIM, sizeof(double));
    double *xty = calloc(DOE_MAX_DIM, sizeof(double));
    double *sol = calloc(DOE_MAX_DIM, sizeof(double));
    double *xrow = calloc(DOE_MAX_DIM, sizeof(double));
    int (*assign)[DOE_MAX_M] = calloc((size_t)nslots, sizeof *assign);

    if (!beta_ep || !xtx || !xty || !sol || !xrow || !assign) {
        die("calloc doe");
    }

    int last_round = 0, last_E = 0, last_M = 0;

    for (int rd = 0; rd < DOE_MAX_ROUNDS; rd++) {
        int col_off[DOE_MAX_SLOTS];
        int active_ids[DOE_MAX_SLOTS][CANDS_MAX];
        int P = 0;

        for (int s = 0; s < nslots; s++) {
            col_off[s] = -1;

            if (slots[s].nactive < 2) {
                continue;
            }

            int k = 0;

            for (int c = 0; c < slots[s].ncands; c++) {
                if (slots[s].active[c]) {
                    active_ids[s][k++] = c;
                }
            }

            col_off[s] = 1 + P;
            P += k - 1;
        }

        if (P == 0) {
            break;
        }

        int dim = 1 + P;

        if (dim > DOE_MAX_DIM) {
            fprintf(stderr, "doe dim %d exceeds %d\n", dim, DOE_MAX_DIM);
            exit(2);
        }

        /* Even run count M -> M/2 adjacent pairs; dy = y[2p+1] - y[2p] cancels
         * all frequency/thermal/load drift slower than one pair (~20-40 ms). */
        int M = 2 * (2 * P + 8);

        if (M < 32) {
            M = 32;
        }

        if (M > DOE_MAX_M) {
            M = DOE_MAX_M;
        }

        M &= ~1;
        int E_want = round_epochs[rd];
        int E = 0;
        memset(beta_ep, 0, (size_t)nslots * sizeof *beta_ep);

        for (int ep = 0; ep < E_want; ep++) {
            trace_mem_reset_colored(&worker_tm, base->big, &rng);
            dispatch_table();

            for (int s = 0; s < nslots; s++) {
                if (slots[s].nactive == 1) {
                    doe_apply_slot(&slots[s], slots[s].locked_cand);
                }
            }

            trace_run_arm_current(&worker_tm, base, 1);

            /* Stratified balanced random assignment per active slot within epoch. */
            for (int s = 0; s < nslots; s++) {
                if (slots[s].nactive < 2) {
                    continue;
                }

                int A = slots[s].nactive;

                for (int r = 0; r < M; r++) {
                    assign[s][r] = active_ids[s][r % A];
                }

                for (int r = M - 1; r > 0; r--) {
                    int j = (int)(next_random(&rng) % (unsigned)(r + 1));
                    int tmp = assign[s][r];
                    assign[s][r] = assign[s][j];
                    assign[s][j] = tmp;
                }
            }

            memset(xtx, 0, (size_t)dim * (size_t)dim * sizeof(double));
            memset(xty, 0, (size_t)dim * sizeof(double));

            for (int p = 0; p < M / 2; p++) {
                int r0 = 2 * p;
                int r1 = 2 * p + 1;
                uint64_t t0 = 0, t1 = 0;

                for (int retry = 0; retry < 4; retry++) {
                    uint64_t m0 = mono_ns(), c0 = now_ns();
                    dispatch_table();

                    for (int s = 0; s < nslots; s++) {
                        int c = slots[s].nactive == 1 ? slots[s].locked_cand : assign[s][r0];
                        doe_apply_slot(&slots[s], c);
                    }

                    t0 = trace_run_arm_current(&worker_tm, base, 0);
                    dispatch_table();

                    for (int s = 0; s < nslots; s++) {
                        int c = slots[s].nactive == 1 ? slots[s].locked_cand : assign[s][r1];
                        doe_apply_slot(&slots[s], c);
                    }

                    t1 = trace_run_arm_current(&worker_tm, base, 0);

                    if (!was_preempted(m0, c0)) {
                        break;
                    }
                }

                double dy = log((double)(t1 ? t1 : 1) / (double)(t0 ? t0 : 1));
                memset(xrow, 0, (size_t)dim * sizeof(double));
                xrow[0] = 1.0;

                for (int s = 0; s < nslots; s++) {
                    if (slots[s].nactive < 2) {
                        continue;
                    }

                    int c0 = assign[s][r0];
                    int c1 = assign[s][r1];

                    if (c0 == c1) {
                        continue;
                    }

                    for (int k = 1; k < slots[s].nactive; k++) {
                        if (active_ids[s][k] == c1) {
                            xrow[col_off[s] + k - 1] += 1.0;
                        }

                        if (active_ids[s][k] == c0) {
                            xrow[col_off[s] + k - 1] -= 1.0;
                        }
                    }
                }

                for (int i = 0; i < dim; i++) {
                    double xi = xrow[i];

                    if (xi == 0.0) {
                        continue;
                    }

                    xty[i] += xi * dy;

                    for (int j = i; j < dim; j++) {
                        double xj = xrow[j];

                        if (xj != 0.0) {
                            xtx[i * dim + j] += xi * xj;
                        }
                    }
                }
            }

            for (int i = 0; i < dim; i++) {
                xtx[i * dim + i] += 1e-9;

                for (int j = 0; j < i; j++) {
                    xtx[i * dim + j] = xtx[j * dim + i];
                }
            }

            if (!solve_linear_system(dim, xtx, xty, sol)) {
                continue;
            }

            for (int s = 0; s < nslots; s++) {
                if (slots[s].nactive < 2) {
                    continue;
                }

                beta_ep[s][active_ids[s][0]][E] = 0.0;

                for (int k = 1; k < slots[s].nactive; k++) {
                    beta_ep[s][active_ids[s][k]][E] = sol[col_off[s] + k - 1];
                }
            }

            E++;
        }

        if (E < 4) {
            break;
        }

        last_round = rd;
        last_E = E;
        last_M = M;
        int need_more = 0;

        for (int s = 0; s < nslots; s++) {
            if (slots[s].nactive < 2) {
                continue;
            }

            int A = slots[s].nactive;
            double mu[CANDS_MAX];
            int best_c = -1;

            /* Center per epoch across active candidates so best_c is reference-invariant. */
            for (int c = 0; c < slots[s].ncands; c++) {
                if (!slots[s].active[c]) {
                    continue;
                }

                double centered[DOE_MAX_EPOCHS], w[DOE_MAX_EPOCHS];

                for (int e = 0; e < E; e++) {
                    double sum = 0;

                    for (int k = 0; k < A; k++) {
                        sum += beta_ep[s][active_ids[s][k]][e];
                    }

                    centered[e] = beta_ep[s][c][e] - sum / (double)A;
                }

                winsorize(centered, E, w);
                mu[c] = mean_of(w, E);

                if (best_c < 0 || mu[c] < mu[best_c]) {
                    best_c = c;
                }
            }

            double alpha = ALPHA / (double)(A - 1) / (double)DOE_MAX_ROUNDS;
            int runs = E * (M / A);

            for (int c = 0; c < slots[s].ncands; c++) {
                if (!slots[s].active[c] || c == best_c) {
                    continue;
                }

                double diff[DOE_MAX_EPOCHS], w[DOE_MAX_EPOCHS];

                for (int e = 0; e < E; e++) {
                    diff[e] = beta_ep[s][c][e] - beta_ep[s][best_c][e];
                }

                winsorize(diff, E, w);
                double m = mean_of(w, E);
                double se = se_of(w, E, m);
                double faster = signflip(diff, E, 1);
                double slower = signflip(diff, E, -1);

                if (rd + 1 < DOE_MAX_ROUNDS && m > 0.0 && slower < alpha && m > 2.5 * se) {
                    out("T slot=%s where=%s stage=%d cand=%s leader=%s runs=%d ratio_ppm=%ld se_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld verdict=slower",
                        slots[s].name, where, rd + 1, slots[s].cands[c].name, slots[s].cands[best_c].name, runs, ppm(m), ppm(se), ppm(faster),
                        ppm(slower), ppm(alpha));
                    slots[s].active[c] = 0;
                    slots[s].nactive--;
                } else if (se > 0.0005) {
                    need_more = 1;
                }
            }

            if (slots[s].nactive == 1) {
                slots[s].locked_cand = best_c;
                out("W slot=%s where=%s winner=%s best=%s ties=%s decided=%d challengers=%d", slots[s].name, where, slots[s].cands[best_c].name,
                    slots[s].cands[best_c].name, slots[s].cands[best_c].name, slots[s].ncands - 1, slots[s].ncands - 1);
            }
        }

        if (!need_more) {
            break;
        }
    }

    /* Finalize all slots that still have >= 2 surviving close contenders. */
    for (int s = 0; s < nslots; s++) {
        if (slots[s].nactive < 2) {
            continue;
        }

        int A = slots[s].nactive;
        int act[CANDS_MAX], na = 0;

        for (int c = 0; c < slots[s].ncands; c++) {
            if (slots[s].active[c]) {
                act[na++] = c;
            }
        }

        double mu[CANDS_MAX];
        int best_c = -1;

        for (int i = 0; i < na; i++) {
            int c = act[i];
            double centered[DOE_MAX_EPOCHS], w[DOE_MAX_EPOCHS];

            for (int e = 0; e < last_E; e++) {
                double sum = 0;

                for (int k = 0; k < na; k++) {
                    sum += beta_ep[s][act[k]][e];
                }

                centered[e] = beta_ep[s][c][e] - sum / (double)na;
            }

            winsorize(centered, last_E, w);
            mu[c] = mean_of(w, last_E);

            if (best_c < 0 || mu[c] < mu[best_c]) {
                best_c = c;
            }
        }

        double alpha = ALPHA / (double)(A - 1) / (double)DOE_MAX_ROUNDS;
        double z = normal_z(alpha);
        int runs = last_E * (last_M / A);
        double rel[CANDS_MAX], rse[CANDS_MAX];
        rel[best_c] = 0.0;
        rse[best_c] = 0.0;

        for (int i = 0; i < na; i++) {
            int c = act[i];

            if (c == best_c) {
                continue;
            }

            double diff[DOE_MAX_EPOCHS], w[DOE_MAX_EPOCHS];

            for (int e = 0; e < last_E; e++) {
                diff[e] = beta_ep[s][c][e] - beta_ep[s][best_c][e];
            }

            winsorize(diff, last_E, w);
            double m = mean_of(w, last_E);
            double se = se_of(w, last_E, m);
            double faster = signflip(diff, last_E, 1);
            double slower = signflip(diff, last_E, -1);
            const char *vstr = (slower < alpha) ? "slower" : (faster < alpha ? "faster" : "-");
            rel[c] = m;
            rse[c] = se;
            out("T slot=%s where=%s stage=%d cand=%s leader=%s runs=%d ratio_ppm=%ld se_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld verdict=%s",
                slots[s].name, where, last_round + 1, slots[s].cands[c].name, slots[s].cands[best_c].name, runs, ppm(m), ppm(se), ppm(faster),
                ppm(slower), ppm(alpha), vstr);
        }

        int winner = -1, in_ties = 0;
        char ties[1024];
        size_t wpos = 0;
        ties[0] = 0;

        for (int i = 0; i < na; i++) {
            int c = act[i];
            double band = 0.001;
            double unc = z * rse[c];
            double tol = band > unc ? band : unc;

            if (c == best_c || rel[c] <= tol) {
                if (winner < 0) {
                    winner = c;
                }

                in_ties++;
                wpos += wpos < sizeof ties - 64 ? (size_t)snprintf(ties + wpos, sizeof ties - wpos, "%s%s", wpos ? ";" : "", slots[s].cands[c].name) : 0;
            }
        }

        if (winner < 0) {
            winner = best_c;
        }

        out("W slot=%s where=%s winner=%s best=%s ties=%s decided=%d challengers=%d", slots[s].name, where, slots[s].cands[winner].name,
            slots[s].cands[best_c].name, ties, slots[s].ncands - in_ties, slots[s].ncands - 1);
    }

    busy_report(where, &before);
    free(beta_ep);
    free(xtx);
    free(xty);
    free(sol);
    free(xrow);
    free(assign);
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

static void run_parallel_phase(int nslots, void (*run_one)(void *ctx, int idx), void *ctx, int bg_kind) {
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

    /* Spawn stationary SMT sibling loaders running the exact same mixed acceptance load. */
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
                bg_run(bg_kind, &ctrl->ready_loaders, &ctrl->stop_load, seed_of("smt") + (uint64_t)i);
                _exit(0);
            }

            bg_pids[nbg++] = pid;
        }
    }

    /* Single-worker mode (or --parallel 0): other physical cores also run mixed acceptance load. */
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
                bg_run(bg_kind, &ctrl->ready_loaders, &ctrl->stop_load, seed_of("phys") + (uint64_t)i);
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
        worker_mem_init();

        for (int i = 0; i < nslots; i++) {
            run_one(ctx, i);
        }

        worker_mem_close();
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
            worker_mem_init();
            atomic_fetch_add(&ctrl->ready_workers, 1);

            while (atomic_load(&ctrl->ready_workers) < phys_count) {
                usleep(1000);
            }

            for (;;) {
                int idx = atomic_fetch_add(&ctrl->next_slot, 1);

                if (idx >= nslots) {
                    break;
                }

                run_one(ctx, idx);
            }

            fflush(stdout);

            /* Finished workers stay busy on mixed acceptance load until all workers finish. */
            if (atomic_fetch_add(&ctrl->done_workers, 1) + 1 == phys_count) {
                atomic_store(&ctrl->stop_load, 1);
                worker_mem_close();
            } else {
                bg_run(bg_kind, 0, &ctrl->stop_load, seed_of("tail") + (uint64_t)w);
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

/* ---- glibc candidate adapters (libc.a IFUNCs adapted to str_table ABIs) ---- */

static __attribute__((noinline, aligned(64))) void *glibc_w_memcpy(void *d, const void *s, size_t n) {
    return memcpy(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_memmove(void *d, const void *s, size_t n) {
    return memmove(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_memset(void *d, int c, size_t n) {
    return memset(d, c, n);
}

static __attribute__((noinline, aligned(64))) int glibc_w_memcmp(const void *a, const void *b, size_t n) {
    return memcmp(a, b, n);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strlen(const char *s) {
    return strlen(s);
}

static __attribute__((noinline, aligned(64))) char *glibc_w_strcpy(char *d, const char *s) {
    return strcpy(d, s);
}

static __attribute__((noinline, aligned(64))) char *glibc_w_strcat(char *d, const char *s) {
    return strcat(d, s);
}

static __attribute__((noinline, aligned(64))) int glibc_w_strcmp(const char *a, const char *b) {
    return strcmp(a, b);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strspn(const char *s, const char *set) {
    return strspn(s, set);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strcspn(const char *s, const char *set) {
    return strcspn(s, set);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_memchr(const void *s, int c, size_t n) {
    return memchr(s, c, n);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strnlen(const char *s, size_t n) {
    return strnlen(s, n);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strlen_tail(const u8 *a, const u8 *s) {
    return (size_t)(a - s) + strlen((const char *)a);
}

static __attribute__((noinline, aligned(64))) int glibc_w_strcmp_tail(const u8 *a, const u8 *b) {
    return strcmp((const char *)a, (const char *)b);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_strcpy_long(u8 *d, const u8 *s, const u8 *a) {
    (void)a;
    return strcpy((char *)d, (const char *)s);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strnlen_large(const u8 *s, const u8 *from, size_t n) {
    size_t off = (size_t)(from - s);
    return off + strnlen((const char *)from, n - off);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strspn_1(const u8 *from, const u8 *s, u8 c) {
    char set[2] = {(char)c, 0};
    return (size_t)(from - s) + strspn((const char *)from, set);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strspn_2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    char set[3] = {(char)c0, (char)c1, 0};
    return (size_t)(from - s) + strspn((const char *)from, set);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strcspn_1(const u8 *from, const u8 *s, u8 c) {
    char set[2] = {(char)c, 0};
    return (size_t)(from - s) + strcspn((const char *)from, set);
}

static __attribute__((noinline, aligned(64))) size_t glibc_w_strcspn_2(const u8 *from, const u8 *s, u8 c0, u8 c1) {
    char set[3] = {(char)c0, (char)c1, 0};
    return (size_t)(from - s) + strcspn((const char *)from, set);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_copy_no(u8 *d, const u8 *s, size_t n) {
    return memcpy(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_copy_of(u8 *d, const u8 *s, size_t n) {
    return memmove(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_copy_ob(u8 *d, const u8 *s, size_t n) {
    return memmove(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_fill(u8 *d, int c, size_t n) {
    return memset(d, c, n);
}

static __attribute__((noinline, aligned(64))) int glibc_w_cmp(const u8 *a, const u8 *b, size_t n) {
    return memcmp(a, b, n);
}

static __attribute__((noinline, aligned(64))) void *glibc_w_chr(const u8 *s, u8 c, size_t n) {
    return memchr(s, (int)c, n);
}

/* ---- StringZilla candidate adapters (runtime-dispatched via sz_lab_init) ---- */

static __attribute__((noinline, aligned(64))) void *sz_w_memcpy(void *d, const void *s, size_t n) {
    return sz_lab_copy(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_memmove(void *d, const void *s, size_t n) {
    return sz_lab_move(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_memset(void *d, int c, size_t n) {
    return sz_lab_fill(d, c, n);
}

static __attribute__((noinline, aligned(64))) int sz_w_memcmp(const void *a, const void *b, size_t n) {
    return sz_lab_order(a, b, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_memchr(const void *s, int c, size_t n) {
    return sz_lab_find_byte(s, c, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_copy_no(u8 *d, const u8 *s, size_t n) {
    return sz_lab_copy(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_copy_of(u8 *d, const u8 *s, size_t n) {
    return sz_lab_move(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_copy_ob(u8 *d, const u8 *s, size_t n) {
    return sz_lab_move(d, s, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_fill(u8 *d, int c, size_t n) {
    return sz_lab_fill(d, c, n);
}

static __attribute__((noinline, aligned(64))) int sz_w_cmp(const u8 *a, const u8 *b, size_t n) {
    return sz_lab_order(a, b, n);
}

static __attribute__((noinline, aligned(64))) void *sz_w_chr(const u8 *s, u8 c, size_t n) {
    return sz_lab_find_byte(s, (int)c, n);
}

/* ---- the slots and their candidates ---- */

struct scalar_slot {
    const char *name;
    unsigned off;
    const char *glibc_name;
    void *glibc_fn;
    const void *glibc_impl;
    const char *sz_name;
    void *sz_fn;
    const void *sz_impl_ptr;
};

static const struct scalar_slot scalars[] = {
    {"memcpy", offsetof(struct str_table, memcpy), "memcpy_glibc", (void *)glibc_w_memcpy, (const void *)memcpy, "memcpy_sz", (void *)sz_w_memcpy, (const void *)&sz_lab_copy},
    {"memmove", offsetof(struct str_table, memmove), "memmove_glibc", (void *)glibc_w_memmove, (const void *)memmove, "memmove_sz", (void *)sz_w_memmove, (const void *)&sz_lab_move},
    {"memset", offsetof(struct str_table, memset), "memset_glibc", (void *)glibc_w_memset, (const void *)memset, "memset_sz", (void *)sz_w_memset, (const void *)&sz_lab_fill},
    {"memcmp", offsetof(struct str_table, memcmp), "memcmp_glibc", (void *)glibc_w_memcmp, (const void *)memcmp, "memcmp_sz", (void *)sz_w_memcmp, (const void *)&sz_lab_order},
    {"strlen", offsetof(struct str_table, strlen), "strlen_glibc", (void *)glibc_w_strlen, (const void *)strlen, 0, 0, 0},
    {"strcpy", offsetof(struct str_table, strcpy), "strcpy_glibc", (void *)glibc_w_strcpy, (const void *)strcpy, 0, 0, 0},
    {"strcat", offsetof(struct str_table, strcat), "strcat_glibc", (void *)glibc_w_strcat, (const void *)strcat, 0, 0, 0},
    {"strcmp", offsetof(struct str_table, strcmp), "strcmp_glibc", (void *)glibc_w_strcmp, (const void *)strcmp, 0, 0, 0},
    {"strspn", offsetof(struct str_table, strspn), "strspn_glibc", (void *)glibc_w_strspn, (const void *)strspn, 0, 0, 0},
    {"strcspn", offsetof(struct str_table, strcspn), "strcspn_glibc", (void *)glibc_w_strcspn, (const void *)strcspn, 0, 0, 0},
    {"memchr", offsetof(struct str_table, memchr), "memchr_glibc", (void *)glibc_w_memchr, (const void *)memchr, "memchr_sz", (void *)sz_w_memchr, (const void *)&sz_lab_find_byte},
    {"strnlen", offsetof(struct str_table, strnlen), "strnlen_glibc", (void *)glibc_w_strnlen, (const void *)strnlen, 0, 0, 0},
    {"strlen_tail", offsetof(struct str_table, strlen_tail), "strlen_tail_glibc", (void *)glibc_w_strlen_tail, (const void *)strlen, 0, 0, 0},
    {"strcmp_tail", offsetof(struct str_table, strcmp_tail), "strcmp_tail_glibc", (void *)glibc_w_strcmp_tail, (const void *)strcmp, 0, 0, 0},
    {"strcpy_long", offsetof(struct str_table, strcpy_long), "strcpy_long_glibc", (void *)glibc_w_strcpy_long, (const void *)strcpy, 0, 0, 0},
    {"strnlen_large", offsetof(struct str_table, strnlen_large), "strnlen_large_glibc", (void *)glibc_w_strnlen_large, (const void *)strnlen, 0, 0, 0},
    {"strspn_1", offsetof(struct str_table, strspn_1), "strspn_1_glibc", (void *)glibc_w_strspn_1, (const void *)strspn, 0, 0, 0},
    {"strspn_2", offsetof(struct str_table, strspn_2), "strspn_2_glibc", (void *)glibc_w_strspn_2, (const void *)strspn, 0, 0, 0},
    {"strcspn_1", offsetof(struct str_table, strcspn_1), "strcspn_1_glibc", (void *)glibc_w_strcspn_1, (const void *)strcspn, 0, 0, 0},
    {"strcspn_2", offsetof(struct str_table, strcspn_2), "strcspn_2_glibc", (void *)glibc_w_strcspn_2, (const void *)strcspn, 0, 0, 0},
};

static const char *const family_glibc_names[6] = {
    "copy_no_glibc", "copy_of_glibc", "copy_ob_glibc", "fill_glibc", "cmp_glibc", "chr_glibc",
};

static void *const family_glibc_fns[6] = {
    (void *)glibc_w_copy_no, (void *)glibc_w_copy_of, (void *)glibc_w_copy_ob,
    (void *)glibc_w_fill, (void *)glibc_w_cmp, (void *)glibc_w_chr,
};

static const void *const family_glibc_impls[6] = {
    (const void *)memcpy, (const void *)memmove, (const void *)memmove,
    (const void *)memset, (const void *)memcmp, (const void *)memchr,
};

static const char *const family_sz_names[6] = {
    "copy_no_sz", "copy_of_sz", "copy_ob_sz", "fill_sz", "cmp_sz", "chr_sz",
};

static void *const family_sz_fns[6] = {
    (void *)sz_w_copy_no, (void *)sz_w_copy_of, (void *)sz_w_copy_ob,
    (void *)sz_w_fill, (void *)sz_w_cmp, (void *)sz_w_chr,
};

static const void *const family_sz_impl_ptrs[6] = {
    (const void *)&sz_lab_copy, (const void *)&sz_lab_move, (const void *)&sz_lab_move,
    (const void *)&sz_lab_fill, (const void *)&sz_lab_order, (const void *)&sz_lab_find_byte,
};

struct value_slot {
    const char *name;
    unsigned off;
};

static const struct value_slot values[] = {
    {"scan_tables", offsetof(struct str_table, scan_tables)},
};

static const size_t value_choices[1][8] = {
    {0, 256, 512, 1024, 2048, 4096, (size_t)-1},
};

static const int value_counts[1] = {7};
static char value_names[1][8][24];

static const char *const core_prims[] = {"memcpy", "memmove", "memset", "memcmp",  "strlen", "strcpy",
                                         "strcat", "strcmp",  "strspn", "strcspn", "memchr", "strnlen"};
static const char *const derived_prims[] = {"strstr", "memmem", "strpbrk", "strlcpy", "mempcpy", "strlcat", "strncat",
                                            "strsep", "strtok", "strtok_r", "bcmp", "bzero", "bcopy"};

static __attribute__((noinline)) const char *name_of(const void *fn) {
    const char *base = (const char *)(const void *)str_memcpy - names_anchor;
    unsigned long at = (unsigned long)((const char *)fn - base);

    for (unsigned i = 0; i < names_count; i++) {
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

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        if (scalars[i].off == off) {
            if (scalars[i].glibc_fn) {
                n = add_cand(into, n, scalars[i].glibc_name, scalars[i].glibc_fn);
            }

            if (scalars[i].sz_fn) {
                n = add_cand(into, n, scalars[i].sz_name, scalars[i].sz_fn);
            }

            break;
        }
    }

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

    if (!n) {
        return 0;
    }

    n = filter_jcc(into, n, host);
    order_cands(into, n);
    n = add_cand(into, n, family_glibc_names[family], family_glibc_fns[family]);
    n = add_cand(into, n, family_sz_names[family], family_sz_fns[family]);
    return n;
}

/* ---- validation (with PROT_NONE guard pages in forked child) ---- */

static uint64_t trace_digest(const struct spec *s) {
    struct trace_mem tm;
    memset(&tm, 0, sizeof tm);
    trace_mem_reset(&tm, s->big);
    dispatch_table();
    apply(s);
    uint64_t h = replay(s->lib ? s->lib : ours, tm.src, tm.dst, s->first, s->count ? s->count : wl.records, 0, 0);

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

enum { CORE_SCALARS = 12 };
enum { TASK_SLOT, TASK_DOE };

struct slot_task {
    int kind;
    char slot[64];
    const char *where;
    struct spec spec;
    struct cand cands[CANDS_MAX];
    int ncands;
    struct doe_slot doe[DOE_MAX_SLOTS];
    int ndoe;
};

static void run_slot_task(void *ctx, int idx) {
    struct slot_task *tasks = (struct slot_task *)ctx;
    struct slot_task *t = &tasks[idx];

    if (t->kind == TASK_DOE) {
        search_trace_doe(t->where, &t->spec, t->doe, t->ndoe);
    } else {
        tournament(t->slot, t->where, &t->spec, t->cands, selfify(t->cands, t->ncands));
    }
}

static void init_segment_spec(struct spec *s, const struct segment *seg) {
    memset(s, 0, sizeof *s);
    s->work = WORK_TRACE;
    s->lib = ours;

    if (seg) {
        s->first = seg->first;
        s->count = seg->count;
        s->passes = seg->passes;
        s->big = (seg->flags & SEG_BIG) != 0;
    }
}

static void phase_trace(unsigned host, char **only, int nonly) {
    static struct slot_task tasks[SLOTS_MAX];
    int ntasks = 0;
    const struct segment *seg_mix = segment_of("mix");
    const struct segment *seg_long = segment_of("str_long");

    /* Task 0: simultaneous random-table OLS search on mix (12 core scalars). */
    struct slot_task mix_t;
    memset(&mix_t, 0, sizeof mix_t);
    mix_t.kind = TASK_DOE;
    snprintf(mix_t.slot, sizeof mix_t.slot, "mix");
    mix_t.where = "mix";
    init_segment_spec(&mix_t.spec, seg_mix);

    for (unsigned i = 0; i < CORE_SCALARS; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);

        if (n < 2 || !wanted_slot(scalars[i].name, only, nonly)) {
            continue;
        }

        n = selfify(cands, n);
        struct doe_slot *ds = &mix_t.doe[mix_t.ndoe++];
        snprintf(ds->name, sizeof ds->name, "%s", scalars[i].name);
        ds->slot_kind = SLOT_SCALAR;
        ds->slot_off = scalars[i].off;
        memcpy(ds->cands, cands, (size_t)n * sizeof cands[0]);
        ds->ncands = n;
    }

    if (mix_t.ndoe > 0) {
        tasks[ntasks++] = mix_t;
    }

    /* Task 1: simultaneous random-table OLS search on str_long (8 tail scalars + scan_tables). */
    struct slot_task long_t;
    memset(&long_t, 0, sizeof long_t);
    long_t.kind = TASK_DOE;
    snprintf(long_t.slot, sizeof long_t.slot, "str_long");
    long_t.where = "str_long";
    init_segment_spec(&long_t.spec, seg_long);

    for (unsigned i = CORE_SCALARS; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);

        if (n < 2 || !wanted_slot(scalars[i].name, only, nonly)) {
            continue;
        }

        n = selfify(cands, n);
        struct doe_slot *ds = &long_t.doe[long_t.ndoe++];
        snprintf(ds->name, sizeof ds->name, "%s", scalars[i].name);
        ds->slot_kind = SLOT_SCALAR;
        ds->slot_off = scalars[i].off;
        memcpy(ds->cands, cands, (size_t)n * sizeof cands[0]);
        ds->ncands = n;
    }

    for (unsigned i = 0; i < sizeof values / sizeof values[0]; i++) {
        if (!wanted_slot(values[i].name, only, nonly)) {
            continue;
        }

        struct cand cands[CANDS_MAX];
        size_t have = *(const size_t *)((const char *)&str_table + values[i].off);
        int n = 0;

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

        n = selfify(cands, n);
        struct doe_slot *ds = &long_t.doe[long_t.ndoe++];
        snprintf(ds->name, sizeof ds->name, "%s", values[i].name);
        ds->slot_kind = SLOT_VALUE;
        ds->slot_off = values[i].off;
        memcpy(ds->cands, cands, (size_t)n * sizeof cands[0]);
        ds->ncands = n;
    }

    if (long_t.ndoe > 0) {
        tasks[ntasks++] = long_t;
    }

    /* Tasks 2..N: all reachable class tournaments on the exact same unified class runner. */
    int class_start = ntasks;

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls <= CLASS_TO; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);
            char slot[64];
            class_name(slot, sizeof slot, family, cls);

            if (n < 2 || !wanted_slot(slot, only, nonly)) {
                continue;
            }

            if (cls < CLASS_FROM && class_reach[family][cls] < REACH_MIN) {
                out("S slot=%s where=none reach=%llu under=%d", slot, (unsigned long long)class_reach[family][cls], REACH_MIN);
                continue;
            }

            struct slot_task *t = &tasks[ntasks++];
            memset(t, 0, sizeof *t);
            t->kind = TASK_SLOT;
            snprintf(t->slot, sizeof t->slot, "%s", slot);
            t->where = "class";
            t->spec.work = WORK_CLASS;
            t->spec.lib = ours;
            t->spec.slot_kind = SLOT_CLASS;
            t->spec.slot_off = class_offsets[family];
            t->spec.slot_index = (unsigned)cls;
            t->spec.family = family;
            t->spec.cls = cls;
            t->spec.seed = seed_of(slot);
            memcpy(t->cands, cands, (size_t)n * sizeof cands[0]);
            t->ncands = n;
        }
    }

    /* Deterministically shuffle class tasks so all cores process a stationary
     * mix of families and sizes rather than sweeping k=9..23 in lockstep. */
    uint64_t shuf = seed_of("shuffle-search");

    for (int i = ntasks - 1; i > class_start; i--) {
        int j = class_start + (int)(next_random(&shuf) % (unsigned)(i - class_start + 1));
        struct slot_task tmp = tasks[i];
        tasks[i] = tasks[j];
        tasks[j] = tmp;
    }

    run_parallel_phase(ntasks, run_slot_task, tasks, BG_ACCEPT);
}

static void phase_tune(unsigned host, char **only, int nonly) {
    static struct slot_task tasks[SLOTS_MAX];
    int ntasks = 0;
    const struct str_config *cfg = str_choose();
    const char *base_addr = (const char *)(const void *)str_memcpy - names_anchor;
    struct spec base;
    memset(&base, 0, sizeof base);
    base.work = WORK_TRACE;
    base.lib = ours;

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        if (!wanted_slot(scalars[i].name, only, nonly)) {
            continue;
        }

        void *base_fn = *(void *const *)((const char *)&cfg->table + scalars[i].off);

        if (!base_fn) {
            continue;
        }

        const char *base_name = name_of(base_fn);

        if (!strcmp(base_name, "?")) {
            continue;
        }

        char prefix[192];
        snprintf(prefix, sizeof prefix, "%s__v__", base_name);
        size_t plen = strlen(prefix);
        struct cand cands[CANDS_MAX];
        int n = 0;
        n = add_cand(cands, n, base_name, base_fn);

        for (unsigned k = 0; k < names_count; k++) {
            if (!strncmp(names[k].name, prefix, plen)) {
                void *vfn = (void *)(base_addr + names[k].at);
                n = add_cand(cands, n, names[k].name, vfn);
            }
        }

        if (n < 2) {
            continue;
        }

        struct spec s = base;
        s.slot_kind = SLOT_SCALAR;
        s.slot_off = scalars[i].off;
        char segname[64];
        snprintf(segname, sizeof segname, "prim.%s", scalars[i].name);
        const struct segment *seg = segment_of(segname);
        const char *where = "prim";

        if (!seg) {
            seg = segment_of(scalars[i].name);
            where = seg ? "focus" : "trace";
        }

        if (seg) {
            s.first = seg->first;
            s.count = seg->count;
            s.passes = seg->passes;
            s.big = (seg->flags & SEG_BIG) != 0;
        }

        /* Quick correctness check against base variant on the target slice. */
        struct spec chk = s;
        chk.fn = cands[0].fn;
        uint64_t want = trace_digest(&chk);
        int ok = 1;

        for (int j = 1; j < n; j++) {
            chk.fn = cands[j].fn;

            if (trace_digest(&chk) != want) {
                out("V tune_bad slot=%s variant=%s", scalars[i].name, cands[j].name);
                continue;
            }

            cands[ok++] = cands[j];
        }

        if (ok < 2) {
            continue;
        }

        struct slot_task *t = &tasks[ntasks++];
        memset(t, 0, sizeof *t);
        t->kind = TASK_SLOT;
        snprintf(t->slot, sizeof t->slot, "%s", scalars[i].name);
        t->where = where;
        t->spec = s;
        memcpy(t->cands, cands, (size_t)ok * sizeof cands[0]);
        t->ncands = ok;
    }

    if (ntasks > 0) {
        run_parallel_phase(ntasks, run_slot_task, tasks, BG_OURS);
    }

    (void)host;
}

static uint64_t class_digest(const struct spec *s) {
    struct class_mem cm;
    uint64_t acc = 0;
    memset(&cm, 0, sizeof cm);
    class_mem_reset_colored(&cm, 0);
    class_run_arm(&cm, s, s->seed, &acc);
    class_mem_close(&cm);
    return acc;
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
    uint64_t digest = 0, got_all = 0;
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
    struct spec ours_all = ref;
    ours_all.lib = ours;

    if (!child_value(trace_digest, &ours_all, &got_all) || got_all != digest) {
        out("V slot=all cand=default WRONG");
        bad++;
    }

    const struct segment *seg_mix = segment_of("mix");
    const struct segment *seg_long = segment_of("str_long");
    struct spec ref_mix, ref_long;
    uint64_t d_mix = 0, d_long = 0;
    init_segment_spec(&ref_mix, seg_mix);
    ref_mix.lib = reference;
    init_segment_spec(&ref_long, seg_long);
    ref_long.lib = reference;

    if (!child_value(trace_digest, &ref_mix, &d_mix) || !child_value(trace_digest, &ref_long, &d_long)) {
        out("V reference=mix/str_long FAILED");
        exit(1);
    }

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);
        const struct spec *tref = (i < CORE_SCALARS) ? &ref_mix : &ref_long;
        uint64_t want = (i < CORE_SCALARS) ? d_mix : d_long;

        for (int k = 0; k < n; k++) {
            struct spec s = *tref;
            uint64_t got = 0;
            s.lib = ours;
            s.slot_kind = SLOT_SCALAR;
            s.slot_off = scalars[i].off;
            s.fn = cands[k].fn;
            int ok = child_value(trace_digest, &s, &got) && got == want;
            bad += !ok;

            if (!ok || verbose) {
                out("V slot=%s cand=%s %s", scalars[i].name, cands[k].name, ok ? "ok" : "WRONG");
            }
        }
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls <= CLASS_TO; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);

            if (!n || (cls < CLASS_FROM && class_reach[family][cls] < REACH_MIN)) {
                continue;
            }

            char slot[64];
            class_name(slot, sizeof slot, family, cls);
            struct spec cref, cours;
            memset(&cref, 0, sizeof cref);
            cref.work = WORK_CLASS;
            cref.lib = reference;
            cref.family = family;
            cref.cls = cls;
            cref.seed = seed_of(slot);
            cref.bytes = ((size_t)2 << cls) > (1u << 20) ? ((size_t)2 << cls) : (1u << 20);
            cours = cref;
            cours.lib = ours;
            uint64_t want = 0, got = 0;
            int ok = child_value(class_digest, &cref, &want) && child_value(class_digest, &cours, &got) && got == want;
            bad += !ok;

            if (!ok || verbose) {
                out("V class=%s %s", slot, ok ? "ok" : "WRONG");
            }
        }
    }

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];
        uint64_t rng = seed_of(k->name);
        int classes[CLASS_TO + 4];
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

    for (int family = 0; family < 6; family++) {
        uint64_t rng = seed_of(family_glibc_names[family]);
        int ok = check_class(family, CHECK_CLASS, family_glibc_fns[family], &rng);
        bad += !ok;

        if (!ok || verbose) {
            out("V kernel=%s class=%d %s", family_glibc_names[family], CHECK_CLASS, ok ? "ok" : "WRONG");
        }
    }

    for (int family = 0; family < 6; family++) {
        uint64_t rng = seed_of(family_sz_names[family]);
        int ok = check_class(family, CHECK_CLASS, family_sz_fns[family], &rng);
        bad += !ok;

        if (!ok || verbose) {
            out("V kernel=%s class=%d %s", family_sz_names[family], CHECK_CLASS, ok ? "ok" : "WRONG");
        }
    }

    out("V done bad=%d", bad);

    if (bad) {
        exit(1);
    }
}

/* ---- acceptance (unified geomean over mix + str_long + classes, all cores running the same mix) ---- */

struct accept_result {
    double log_ratio;
    double se;
    double net;
    double ours_ns;
    double glibc_ns;
    double stand_ns;
    int runs;
    int valid;
};

struct accept_task {
    char name[64];
    int group; /* -2=mix, -1=str_long, 0..5=family */
    double weight;
    struct spec a, b, stand;
    struct accept_result *out_res;
};

static void run_accept_one(void *ctx, int idx) {
    struct accept_task *t = &((struct accept_task *)ctx)[idx];
    struct busy before;
    double x[BLOCKS_MAX];
    uint64_t rng = seed_of("accept") ^ seed_of(t->name);
    uint64_t stand_ns = 0, ours_ns = 0, other_ns = 0;
    int blocks = 0, look = 0, stands = 0;
    int is_class = (t->a.work == WORK_CLASS);
    busy_read(&before);

    if (is_class) {
        class_mem_prepare(&worker_cm, t->a.family, &rng);
        class_run_arm(&worker_cm, &t->b, t->a.seed ^ 0x123456789abcdef0ull, 0);
        class_run_arm(&worker_cm, &t->a, t->a.seed ^ 0x0fedcba987654321ull, 0);
    } else {
        trace_mem_reset_colored(&worker_tm, t->a.big, &rng);
        trace_run_arm(&worker_tm, &t->b, 0);
        trace_run_arm(&worker_tm, &t->a, 0);
    }

    int retries = 0;
    int epoch = is_class ? 8 : 5;
    int epoch_at = 0;
    double last_m = 0, last_se = 0, last_net = 0, last_mine = 0, last_theirs = 0, last_empty = 0;
    double alpha = ALPHA / LOOK_COUNT;
    double z = normal_z(alpha);

    while (blocks < BLOCKS_MAX) {
        if (blocks > epoch_at && (blocks % epoch) == 0) {
            if (is_class) {
                struct spec wa = t->a, wb = t->b;
                wa.bytes = 4u << 20;
                wb.bytes = 4u << 20;
                class_mem_prepare(&worker_cm, t->a.family, &rng);
                class_run_arm(&worker_cm, &wb, t->a.seed ^ (uint64_t)blocks, 0);
                class_run_arm(&worker_cm, &wa, t->a.seed ^ (uint64_t)blocks, 0);
            } else {
                trace_mem_reset_colored(&worker_tm, t->a.big, &rng);
                trace_run_arm(&worker_tm, &t->b, 1);
                trace_run_arm(&worker_tm, &t->a, 1);
            }

            epoch_at = blocks;
        }

        int first = (int)(next_random(&rng) & 1);
        int stand_after = (int)(next_random(&rng) & 1);
        double r = 0;
        uint64_t bseed = t->a.seed + (uint64_t)(blocks + 1) * 0x9e3779b97f4a7c15ull;
        uint64_t b_ours = 0, b_other = 0, b_stand = 0;

        if (is_class) {
            class_run_arm(&worker_cm, first ? &t->b : &t->a, bseed, 0);
            class_run_arm(&worker_cm, first ? &t->a : &t->b, bseed, 0);
        }

        uint64_t m0 = mono_ns(), c0 = now_ns();

        if (!is_class && !stand_after) {
            b_stand = trace_run_arm(&worker_tm, &t->stand, 0);
        }

        for (int pair = 0; pair < 2; pair++) {
            int left = pair ? !first : first;
            uint64_t one, two;

            if (is_class) {
                one = class_run_arm(&worker_cm, left ? &t->a : &t->b, bseed, 0);
                two = class_run_arm(&worker_cm, left ? &t->b : &t->a, bseed, 0);
            } else {
                one = trace_run_arm(&worker_tm, left ? &t->a : &t->b, 0);
                two = trace_run_arm(&worker_tm, left ? &t->b : &t->a, 0);
            }

            uint64_t took_ours = left ? one : two;
            uint64_t took_other = left ? two : one;
            b_ours += took_ours;
            b_other += took_other;
            r += log((double)took_ours / (double)took_other) * 0.5;
        }

        if (!is_class && stand_after) {
            b_stand = trace_run_arm(&worker_tm, &t->stand, 0);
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

        double w[BLOCKS_MAX];
        winsorize(x, blocks, w);
        double m = mean_of(w, blocks);
        double se = se_of(w, blocks, m);
        double faster = signflip(x, blocks, 1);
        double slower = signflip(x, blocks, -1);
        int is_last = (look + 1 == LOOK_COUNT);
        int can_stop = is_last || (blocks == LOOKS[0] ? (se < 0.005 || fabs(m) > 6.0 * se) : blocks == LOOKS[1] ? (se < 0.008 || fabs(m) > 6.0 * se) : 1);
        int decided = can_stop && (faster < alpha || slower < alpha);
        int equiv = (!is_last && blocks >= LOOKS[1] && (fabs(m) + z * se < log(1.0 + RES_BAND)));
        const char *verdict = decided ? (faster < alpha ? "ours_faster" : "ours_slower") : "-";
        double runs = (double)(blocks * 2);
        double mine = (double)ours_ns / runs, theirs = (double)other_ns / runs;
        double empty = is_class ? 0.0 : (double)stand_ns / (double)stands;
        double denom = theirs - empty;
        double net = is_class ? (exp(m) - 1.0) : (denom > 1.0 ? (exp(m) - 1.0) * theirs / denom : 0.0);
        last_m = m;
        last_se = se;
        last_net = net;
        last_mine = mine;
        last_theirs = theirs;
        last_empty = empty;
        out("A what=%s runs=%d ratio_ppm=%ld se_ppm=%ld net_ppm=%ld p_faster_ppm=%ld p_slower_ppm=%ld alpha_ppm=%ld ours_ns=%llu glibc_ns=%llu stand_ns=%llu verdict=%s",
            t->name, blocks * 2, ppm(m), ppm(se), ppm(net), ppm(faster), ppm(slower), ppm(alpha), (unsigned long long)mine,
            (unsigned long long)theirs, (unsigned long long)empty, verdict);
        look++;

        if (decided || equiv) {
            break;
        }
    }

    if (t->out_res) {
        t->out_res->log_ratio = last_m;
        t->out_res->se = last_se;
        t->out_res->net = last_net;
        t->out_res->ours_ns = last_mine;
        t->out_res->glibc_ns = last_theirs;
        t->out_res->stand_ns = last_empty;
        t->out_res->runs = blocks * 2;
        t->out_res->valid = 1;
    }

    busy_report(t->name, &before);
}

static void accept_segment_mode(const char *name, const struct segment *seg, int diverse, int cold) {
    struct accept_task task;
    memset(&task, 0, sizeof task);
    snprintf(task.name, sizeof task.name, "%s", name);
    init_segment_spec(&task.a, seg);
    task.a.diverse = diverse;
    task.a.cold = cold;
    task.b = task.a;
    task.b.lib = reference;
    task.stand = task.a;
    task.stand.work = WORK_STAND;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_accept_one, &task, BG_ACCEPT);
    use_parallel = saved_parallel;
}

static void accept_segment(const char *name, const struct segment *seg) {
    accept_segment_mode(name, seg, 0, 0);
}

static void phase_accept_cold(void) {
    accept_segment_mode("cut.diverse", 0, 1, 0);
    accept_segment_mode("cut.cold", 0, 1, 1);
    const struct segment *real = segment_of("real");

    if (real) {
        accept_segment_mode("real.cold", real, 1, 1);
    }

    const struct segment *emu = segment_of("emu");

    if (emu) {
        accept_segment_mode("emu.cold", emu, 1, 1);
    }
}

static void emit_geomean_line(const char *what, double w_sum, double log_raw, double log_net, double var_se) {
    if (w_sum <= 0.0) {
        return;
    }

    double m = log_raw / w_sum;
    double net = exp(log_net / w_sum) - 1.0;
    double se = sqrt(var_se) / w_sum;
    const char *verdict = (net < -2.0 * se) ? "ours_faster" : (net > 2.0 * se ? "ours_slower" : "-");
    out("A what=%s runs=0 ratio_ppm=%ld se_ppm=%ld net_ppm=%ld p_faster_ppm=0 p_slower_ppm=0 alpha_ppm=10000 ours_ns=0 glibc_ns=0 stand_ns=0 verdict=%s",
        what, ppm(m), ppm(se), ppm(net), verdict);
}

static void phase_accept(unsigned host) {
    static const double fam_weights[6] = {0.20, 0.03, 0.03, 0.10, 0.05, 0.04};
    static struct accept_task tasks[SLOTS_MAX];
    int ntasks = 0;
    size_t res_bytes = (size_t)SLOTS_MAX * sizeof(struct accept_result);
    size_t res_map = (res_bytes + PAGE_SIZE - 1) & ~(size_t)(PAGE_SIZE - 1);
    struct accept_result *results = mmap(0, res_map, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);

    if (results == MAP_FAILED) {
        die("mmap accept_results");
    }

    memset(results, 0, res_map);
    const struct segment *seg_mix = segment_of("mix");
    const struct segment *seg_long = segment_of("str_long");

    /* 1. Core mix (50%) and tail str_long (5%). */
    if (seg_mix) {
        struct accept_task *t = &tasks[ntasks];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "mix");
        t->group = -2;
        t->weight = 0.50;
        init_segment_spec(&t->a, seg_mix);
        t->b = t->a;
        t->b.lib = reference;
        t->stand = t->a;
        t->stand.work = WORK_STAND;
        t->out_res = &results[ntasks];
        ntasks++;
    }

    if (seg_long) {
        struct accept_task *t = &tasks[ntasks];
        memset(t, 0, sizeof *t);
        snprintf(t->name, sizeof t->name, "str_long");
        t->group = -1;
        t->weight = 0.05;
        init_segment_spec(&t->a, seg_long);
        t->b = t->a;
        t->b.lib = reference;
        t->stand = t->a;
        t->stand.work = WORK_STAND;
        t->out_res = &results[ntasks];
        ntasks++;
    }

    /* 2. All reachable classes (45% split across the 6 families). */
    for (int family = 0; family < 6; family++) {
        int active_cls[CLASS_TO + 1], nact = 0;

        for (int cls = 0; cls <= CLASS_TO; cls++) {
            struct cand cands[CANDS_MAX];

            if (!class_candidates(family, cls, host, cands)) {
                continue;
            }

            if (cls < CLASS_FROM && class_reach[family][cls] < REACH_MIN) {
                continue;
            }

            active_cls[nact++] = cls;
        }

        if (!nact) {
            continue;
        }

        double w_each = fam_weights[family] / (double)nact;

        for (int k = 0; k < nact; k++) {
            int cls = active_cls[k];
            struct accept_task *t = &tasks[ntasks];
            memset(t, 0, sizeof *t);
            class_name(t->name, sizeof t->name, family, cls);
            t->group = family;
            t->weight = w_each;
            t->a.work = WORK_CLASS;
            t->a.lib = ours;
            t->a.family = family;
            t->a.cls = cls;
            t->a.seed = seed_of(t->name);
            t->b = t->a;
            t->b.lib = reference;
            t->out_res = &results[ntasks];
            ntasks++;
        }
    }

    /* Shuffle task order so all physical cores run a stationary mix of mix, str_long, and classes. */
    uint64_t shuf = seed_of("shuffle-accept");

    for (int i = ntasks - 1; i > 0; i--) {
        int j = (int)(next_random(&shuf) % (unsigned)(i + 1));
        struct accept_task tmp = tasks[i];
        tasks[i] = tasks[j];
        tasks[j] = tmp;
    }

    run_parallel_phase(ntasks, run_accept_one, tasks, BG_ACCEPT);

    /* Aggregate per-family geomeans and headline weighted geomean. */
    double fam_w[6] = {0}, fam_raw[6] = {0}, fam_net[6] = {0}, fam_var[6] = {0};
    double tot_w = 0, tot_raw = 0, tot_net = 0, tot_var = 0;

    for (int i = 0; i < ntasks; i++) {
        const struct accept_result *r = tasks[i].out_res;

        if (!r || !r->valid) {
            continue;
        }

        double w = tasks[i].weight;
        double ln_net = log(1.0 + r->net > 1e-6 ? 1.0 + r->net : 1e-6);
        tot_w += w;
        tot_raw += w * r->log_ratio;
        tot_net += w * ln_net;
        tot_var += w * w * r->se * r->se;

        if (tasks[i].group >= 0 && tasks[i].group < 6) {
            int f = tasks[i].group;
            fam_w[f] += w;
            fam_raw[f] += w * r->log_ratio;
            fam_net[f] += w * ln_net;
            fam_var[f] += w * w * r->se * r->se;
        }
    }

    for (int f = 0; f < 6; f++) {
        emit_geomean_line(family_names[f], fam_w[f], fam_raw[f], fam_net[f], fam_var[f]);
    }

    emit_geomean_line("geomean", tot_w, tot_raw, tot_net, tot_var);
    munmap(results, res_map);

    /* External sanity checks (not optimized directly): full real-program trace & full emu. */
    const struct segment *real = segment_of("real");

    if (real) {
        accept_segment("real", real);
    }

    const struct segment *emu = segment_of("emu");

    if (emu) {
        accept_segment("emu", emu);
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
            accept_segment(segname, seg);
        }
    }
}

static void phase_accept_derived(char **only, int nonly) {
    for (unsigned i = 0; i < sizeof derived_prims / sizeof derived_prims[0]; i++) {
        char segname[32];
        snprintf(segname, sizeof segname, "derived.%s", derived_prims[i]);

        if (!wanted_slot(derived_prims[i], only, nonly) && !wanted_slot(segname, only, nonly)) {
            continue;
        }

        const struct segment *seg = segment_of(segname);

        if (seg) {
            accept_segment(segname, seg);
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
    uint64_t rng = seed_of("diag") ^ seed_of(t->name);
    memset(&tm, 0, sizeof tm);
    memset(&so, 0, sizeof so);
    memset(&sg, 0, sizeof sg);
    size_t count = t->a.count ? t->a.count : wl.calls;

    for (int rep = 0; rep < 4; rep++) {
        trace_mem_reset_colored(&tm, t->a.big, &rng);
        trace_run_arm(&tm, &t->b, 1);
        dispatch_table();

        if (rep & 1) {
            memcpy(tm.dst, wl.dst_image, wl.dst_len);
            sink += replay_diag(reference, tm.src, tm.dst, t->a.first, count, &sg);
            memcpy(tm.dst, wl.dst_image, wl.dst_len);
            sink += replay_diag(ours, tm.src, tm.dst, t->a.first, count, &so);
        } else {
            memcpy(tm.dst, wl.dst_image, wl.dst_len);
            sink += replay_diag(ours, tm.src, tm.dst, t->a.first, count, &so);
            memcpy(tm.dst, wl.dst_image, wl.dst_len);
            sink += replay_diag(reference, tm.src, tm.dst, t->a.first, count, &sg);
        }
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
    snprintf(task.name, sizeof task.name, "%s", name);
    init_segment_spec(&task.a, seg);
    task.b = task.a;
    task.b.lib = reference;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_diag_one, &task, BG_ACCEPT);
    use_parallel = saved_parallel;
}

static void phase_diagnose(void) {
    const struct segment *mix = segment_of("mix");
    const struct segment *real = segment_of("real");
    const struct segment *emu = segment_of("emu");

    if (mix) {
        diagnose_segment("mix", mix);
    }

    if (real) {
        diagnose_segment("real", real);
    }

    if (emu) {
        diagnose_segment("emu", emu);
    }
}

static void phase_aa(void) {
    struct slot_task task;
    memset(&task, 0, sizeof task);
    task.kind = TASK_SLOT;
    snprintf(task.slot, sizeof task.slot, "aa");
    task.where = "mix";
    init_segment_spec(&task.spec, segment_of("mix"));
    task.cands[0].name = "ours.a";
    task.cands[1].name = "ours.b";
    task.ncands = 2;
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_slot_task, &task, BG_OURS);
    use_parallel = saved_parallel;
}

static void run_probe_one(void *ctx, int idx) {
    int times = *(const int *)ctx;
    struct spec s, stand;
    struct trace_mem tm;
    memset(&tm, 0, sizeof tm);
    init_segment_spec(&s, segment_of("mix"));
    stand = s;
    stand.work = WORK_STAND;
    trace_mem_reset(&tm, s.big);
    trace_run_arm(&tm, &s, 1);

    for (int i = 0; i < times; i++) {
        out("P run=%d trace_ns=%llu stand_ns=%llu", i, (unsigned long long)trace_run_arm(&tm, &s, 0),
            (unsigned long long)trace_run_arm(&tm, &stand, 0));
    }

    trace_mem_close(&tm);
}

static void phase_probe(int times) {
    int saved_parallel = use_parallel;
    use_parallel = 0;
    run_parallel_phase(1, run_probe_one, &times, BG_OURS);
    use_parallel = saved_parallel;
}

static uint64_t reach_in(struct spec *s, const struct segment *seg) {
    uint64_t got = 0;

    if (seg) {
        s->first = seg->first;
        s->count = seg->count;
        s->big = (seg->flags & SEG_BIG) != 0;
    }

    return child_value(reach, s, &got) ? got : 0;
}

static uint64_t scalar_reach_of(unsigned off, const struct segment *seg) {
    struct spec s;
    memset(&s, 0, sizeof s);
    s.work = WORK_TRACE;
    s.slot_kind = SLOT_SCALAR;
    s.slot_off = off;
    return reach_in(&s, seg);
}

static uint64_t class_reach_of(int family, int cls) {
    struct spec s;
    uint64_t got = 0;
    memset(&s, 0, sizeof s);
    s.work = WORK_CLASS;
    s.slot_kind = SLOT_CLASS;
    s.slot_off = class_offsets[family];
    s.slot_index = (unsigned)cls;
    s.family = family;
    s.cls = cls;
    s.seed = seed_of("reach") ^ ((uint64_t)family << 8) ^ (uint64_t)cls;
    s.bytes = 1u << 20;
    return child_value(reach, &s, &got) ? got : 0;
}

static void phase_list(unsigned host) {
    char text[2048];
    const struct segment *seg_mix = segment_of("mix");
    const struct segment *seg_long = segment_of("str_long");

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);
        size_t at = 0;

        for (int k = 0; k < n; k++) {
            at += (size_t)snprintf(text + at, sizeof text - at, k ? ",%s" : "%s", cands[k].name);
        }

        const struct segment *seg = (i < CORE_SCALARS) ? seg_mix : seg_long;
        const char *where = (i < CORE_SCALARS) ? "mix" : "str_long";
        scalar_reach[i] = scalar_reach_of(scalars[i].off, seg);
        out("C slot=%s where=%s cands=%s reach=%llu of=%u", scalars[i].name, where, n ? text : "-", (unsigned long long)scalar_reach[i],
            seg ? seg->count : 0);
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls <= CLASS_TO; cls++) {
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

            if (cls < CLASS_FROM) {
                class_reach[family][cls] = class_reach_of(family, cls);
                out("C slot=%s where=class cands=%s reach=%llu", slot, text, (unsigned long long)class_reach[family][cls]);
            } else {
                class_reach[family][cls] = REACH_MIN;
                out("C slot=%s where=class cands=%s", slot, text);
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

        out("C slot=%s where=str_long cands=%s", values[i].name, text);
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

static const void *resolve_iplt(const void *p) {
    const u8 *b = (const u8 *)p;

    if (b[0] == 0xf3 && b[1] == 0x0f && b[2] == 0x1e && b[3] == 0xfa) {
        b += 4;
    }

    if (b[0] == 0xff && b[1] == 0x25) {
        int32_t disp;
        memcpy(&disp, b + 2, sizeof disp);
        const void *const *slot = (const void *const *)(b + 6 + (intptr_t)disp);
        return *slot;
    }

    return p;
}

static const struct kernel_sig *find_our_sig(const char *name) {
    for (unsigned i = 0; i < bench_our_sigs_count; i++) {
        if (!strcmp(bench_our_sigs[i].name, name) || !strcmp(bench_our_sigs[i].sym, name)) {
            return &bench_our_sigs[i];
        }
    }

    return 0;
}

static const struct kernel_sig *find_glibc_sig(const void *fn) {
    const void *target = resolve_iplt(fn);

    for (unsigned i = 0; i < bench_glibc_sigs_count; i++) {
        if (bench_glibc_sigs[i].fn == target) {
            return &bench_glibc_sigs[i];
        }
    }

    return 0;
}

static const struct kernel_sig *find_sz_sig(const void *impl_ptr) {
    const void *target = *(const void *const *)impl_ptr;

    for (unsigned i = 0; i < bench_sz_sigs_count; i++) {
        if (bench_sz_sigs[i].fn == target) {
            return &bench_sz_sigs[i];
        }
    }

    return 0;
}

static int seen_kname(const char **seen, unsigned *nseen, const char *name) {
    for (unsigned i = 0; i < *nseen; i++) {
        if (!strcmp(seen[i], name)) {
            return 1;
        }
    }

    if (*nseen < 512) {
        seen[(*nseen)++] = name;
    }

    return 0;
}

static void emit_our_ksig(const char **seen, unsigned *nseen, const char *name) {
    const struct kernel_sig *ks = find_our_sig(name);

    if (!ks) {
        fprintf(stderr, "missing machine-code signature for kernel %s\n", name);
        exit(1);
    }

    if (seen_kname(seen, nseen, ks->name)) {
        return;
    }

    out("K name=%s sym=%s size=%u sha=%s", ks->name, ks->sym, ks->size, ks->sha);
}

static void emit_glibc_ksig(const char **seen, unsigned *nseen, const char *name, const void *impl) {
    if (seen_kname(seen, nseen, name)) {
        return;
    }

    const struct kernel_sig *ks = find_glibc_sig(impl);

    if (!ks) {
        fprintf(stderr, "unresolved glibc IFUNC implementation for %s (%p -> %p)\n", name, impl, resolve_iplt(impl));
        exit(1);
    }

    out("K name=%s sym=%s size=%u sha=%s", name, ks->sym, ks->size, ks->sha);
}

static void emit_sz_ksig(const char **seen, unsigned *nseen, const char *name, const void *impl_ptr) {
    if (seen_kname(seen, nseen, name)) {
        return;
    }

    const struct kernel_sig *ks = find_sz_sig(impl_ptr);

    if (!ks) {
        fprintf(stderr, "unresolved StringZilla implementation for %s (%p)\n", name, *(const void *const *)impl_ptr);
        exit(1);
    }

    out("K name=%s sym=%s size=%u sha=%s", name, ks->sym, ks->size, ks->sha);
}

static void report_kernel_sigs(unsigned host) {
    const char *seen[512];
    unsigned nseen = 0;
    emit_our_ksig(seen, &nseen, "str_cpuid_read");
    emit_our_ksig(seen, &nseen, "str_host_of");
    emit_our_ksig(seen, &nseen, "str_facts_of");

    for (unsigned i = 0; i < sizeof scalars / sizeof scalars[0]; i++) {
        struct cand cands[CANDS_MAX];
        int n = scalar_candidates(scalars[i].off, host, cands);

        for (int k = 0; k < n; k++) {
            if (!strcmp(cands[k].name, scalars[i].glibc_name)) {
                emit_glibc_ksig(seen, &nseen, cands[k].name, scalars[i].glibc_impl);
            } else if (scalars[i].sz_name && !strcmp(cands[k].name, scalars[i].sz_name)) {
                emit_sz_ksig(seen, &nseen, cands[k].name, scalars[i].sz_impl_ptr);
            } else {
                emit_our_ksig(seen, &nseen, cands[k].name);
            }
        }
    }

    for (int family = 0; family < 6; family++) {
        for (int cls = 0; cls <= CLASS_TO; cls++) {
            struct cand cands[CANDS_MAX];
            int n = class_candidates(family, cls, host, cands);

            for (int k = 0; k < n; k++) {
                if (!strcmp(cands[k].name, family_glibc_names[family])) {
                    emit_glibc_ksig(seen, &nseen, cands[k].name, family_glibc_impls[family]);
                } else if (!strcmp(cands[k].name, family_sz_names[family])) {
                    emit_sz_ksig(seen, &nseen, cands[k].name, family_sz_impl_ptrs[family]);
                } else {
                    emit_our_ksig(seen, &nseen, cands[k].name);
                }
            }
        }
    }
}

static void report_host(void) {
    const struct str_config *config = str_choose();
    struct str_cpuid cp;
    str_cpuid_read(&cp);
    unsigned hfacts = str_host_of(&cp);
    int nsmt = count_smt_cpus();
    int total_loaders = (phys_count - 1) + nsmt;
    out("H facts=0x%x config=%s cpu=%d phys=%d smt=%d loaders=%d parallel=%d calls=%zu iters=%d class_bytes=%d blocks=%zu block_calls=%zu",
        hfacts, config->name, measured_cpu, phys_count, nsmt, total_loaders, use_parallel, wl.calls, TRACE_ITERS, CLASS_BYTES, wl.nsegs,
        wl.records - wl.calls);
    char gov[64], mhz[64], cpu_list[1024];
    out("F key=format_ver value=%u", bench_format_ver);
    out("F key=code_sig value=%s", bench_code_sig);
    out("F key=ours_sig value=%s", bench_ours_sig);
    out("F key=glibc_sig value=%s", bench_glibc_sig);

    if (bench_sz_sig[0]) {
        out("F key=sz_sig value=%s", bench_sz_sig);
    }

    out("F key=workload_sig value=%s", loaded_workload_sig);
    out("F key=started value=%lld", (long long)time(0));
    out("F key=vendor value=0x%08x:0x%08x:0x%08x", cp.vendor_ebx, cp.vendor_edx, cp.vendor_ecx);
    out("F key=eax1 value=0x%08x", cp.eax1);
    out("F key=ecx1 value=0x%08x", cp.ecx1);
    out("F key=ebx7 value=0x%08x", cp.ebx7);
    out("F key=ecx7 value=0x%08x", cp.ecx7);
    out("F key=edx7 value=0x%08x", cp.edx7);
    out("F key=eax7_1 value=0x%08x", cp.eax7_1);
    out("F key=eax1a value=0x%08x", cp.eax1a);
    out("F key=ecx81 value=0x%08x", cp.ecx81);
    out("F key=eax821 value=0x%08x", cp.eax821);
    out("F key=l1d_kb value=%u", cp.l1d_kb);
    out("F key=l2_kb value=%u", cp.l2_kb);
    out("F key=l3_kb value=%ld", cp.l3_kb ? (long)cp.l3_kb : l3_size_kb(measured_cpu));
    out("F key=l3_sharing value=%u", cp.l3_sharing);
    out("F key=cache_flags value=0x%x", cp.cache_flags);
    out("F key=fsrm value=%u", (hfacts & STR_FSRM) ? 1u : 0u);
    out("F key=fsrs value=%u", (hfacts & STR_FSRS) ? 1u : 0u);
    out("F key=fzrm value=%u", (hfacts & STR_FZRM) ? 1u : 0u);
    out("F key=l3_incl value=%u", (hfacts & STR_L3_INCL) ? 1u : 0u);
    out("F key=zen5 value=%u", (hfacts & STR_ZEN5) ? 1u : 0u);
    out("F key=hv value=%u", (hfacts & STR_HV) ? 1u : 0u);
    out("F key=ecore value=%u", (hfacts & STR_ECORE) ? 1u : 0u);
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
    report_kernel_sigs(hfacts);
}

static void *kernel_by_name(const char *name, unsigned host) {
    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *k = &str_kernels[i];

        if ((k->needs & ~host) || strcmp(k->name, name)) {
            continue;
        }

        return k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
    }

    return 0;
}

static void overlay_cand_scalars(struct str_table *dst, const char *cand_name, unsigned host) {
    for (unsigned i = 0; i < str_ncandidates; i++) {
        const struct str_config *c = &str_candidates[i];

        if ((c->needs & ~host) || strcmp(c->name, cand_name)) {
            continue;
        }

        for (unsigned s = 0; s < sizeof scalars / sizeof scalars[0]; s++) {
            void *fn = *(void *const *)((const char *)&c->table + scalars[s].off);

            if (fn && !is_jcc(name_of(fn))) {
                *(void **)((char *)dst + scalars[s].off) = fn;
            }
        }

        break;
    }
}

static void set_family_regimes(struct str_table *dst, int family, void *f0, size_t c0, void *f1, size_t c1, void *f2) {
    if (!f0) {
        return;
    }

    void **fns = (void **)((char *)dst + class_offsets[family]);
    size_t *cuts = (size_t *)((char *)dst + cut_offsets[family]);
    fns[0] = f0;
    fns[1] = f1 ? f1 : f0;
    fns[2] = f2 ? f2 : fns[1];
    cuts[0] = f1 ? c0 : SIZE_MAX;
    cuts[1] = f2 ? c1 : SIZE_MAX;
}

static void init_preset(unsigned host) {
    if (!preset_name || !strcmp(preset_name, "auto")) {
        return;
    }

    str_dispatch();
    struct str_table t = str_table;
    int tier = -1;

    if (!strcmp(preset_name, "base")) {
        tier = 0;
    } else if (!strcmp(preset_name, "sse42")) {
        tier = 1;
    } else if (!strcmp(preset_name, "avx2")) {
        tier = 2;
    } else if (!strcmp(preset_name, "evex")) {
        tier = 3;
    } else if (!strcmp(preset_name, "evex512")) {
        tier = 4;
    }

    if (tier >= 0) {
        overlay_cand_scalars(&t, "sse2", host);
        set_family_regimes(&t, 0, kernel_by_name("copy_no_loop_sse2", host), 1ull << 22,
                           kernel_by_name("copy_no_nt_sse2", host), SIZE_MAX, NULL);
        set_family_regimes(&t, 1, kernel_by_name("copy_of_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 2, kernel_by_name("copy_ob_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 3, kernel_by_name("fill_loop_sse2", host), 1ull << 23,
                           kernel_by_name("fill_nt_sse2", host), SIZE_MAX, NULL);
        set_family_regimes(&t, 4, kernel_by_name("cmp_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 5, kernel_by_name("chr_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);

        if (tier >= 1) {
            overlay_cand_scalars(&t, "sse42", host);
        }

        if (tier >= 2) {
            overlay_cand_scalars(&t, "avx2", host);
            set_family_regimes(&t, 0, kernel_by_name("copy_no_loop_avx2", host), 1ull << 22,
                               kernel_by_name("copy_no_nt_avx2", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 1, kernel_by_name("copy_of_loop_avx2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 2, kernel_by_name("copy_ob_loop_avx2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 3, kernel_by_name("fill_loop_avx2", host), 1ull << 23,
                               kernel_by_name("fill_nt_avx2", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 4, kernel_by_name("cmp_loop_avx2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 5, kernel_by_name("chr_loop_avx2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        }

        if (tier >= 3) {
            overlay_cand_scalars(&t, "evex", host);
            set_family_regimes(&t, 0, kernel_by_name("copy_no_loop_evex", host), 1ull << 22,
                               kernel_by_name("copy_no_nt_evex", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 1, kernel_by_name("copy_of_loop_evex", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 2, kernel_by_name("copy_ob_loop_evex", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 3, kernel_by_name("fill_loop_evex", host), 1ull << 23,
                               kernel_by_name("fill_nt_evex", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 4, kernel_by_name("cmp_loop_evex", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 5, kernel_by_name("chr_loop_evex", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        }

        if (tier >= 4) {
            overlay_cand_scalars(&t, "evex512", host);
            set_family_regimes(&t, 0, kernel_by_name("copy_no_loop_evex512", host), 1ull << 22,
                               kernel_by_name("copy_no_nt_evex512", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 1, kernel_by_name("copy_of_loop_evex512", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 2, kernel_by_name("copy_ob_loop_evex512", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 3, kernel_by_name("fill_loop_evex512", host), 1ull << 23,
                               kernel_by_name("fill_nt_evex512", host), SIZE_MAX, NULL);
            set_family_regimes(&t, 4, kernel_by_name("cmp_loop_evex512", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
            set_family_regimes(&t, 5, kernel_by_name("chr_loop_evex512", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        }
    } else if (!strcmp(preset_name, "no_nt")) {
        void *cl = kernel_by_name("copy_no_loop_evex512", host);

        if (!cl) {
            cl = kernel_by_name("copy_no_loop_avx2", host);
        }

        if (!cl) {
            cl = kernel_by_name("copy_no_loop_sse2", host);
        }

        void *fl = kernel_by_name("fill_loop_evex512", host);

        if (!fl) {
            fl = kernel_by_name("fill_loop_avx2", host);
        }

        if (!fl) {
            fl = kernel_by_name("fill_loop_sse2", host);
        }

        set_family_regimes(&t, 0, cl, SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 3, fl, SIZE_MAX, NULL, SIZE_MAX, NULL);
    } else if (!strcmp(preset_name, "rep_copy")) {
        set_family_regimes(&t, 0, kernel_by_name("copy_no_rep", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
    } else if (!strcmp(preset_name, "sse2_cmp")) {
        const struct str_table *s2 = &str_candidates[0].table;
        t.memcmp = s2->memcmp;
        t.strcmp = s2->strcmp;
        t.strcmp_tail = s2->strcmp_tail;
        set_family_regimes(&t, 4, kernel_by_name("cmp_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
    } else if (!strcmp(preset_name, "sse2_str")) {
        const struct str_table *s2 = &str_candidates[0].table;
        t.strlen = s2->strlen;
        t.strlen_tail = s2->strlen_tail;
        t.strnlen = s2->strnlen;
        t.strnlen_large = s2->strnlen_large;
        t.memchr = s2->memchr;
        set_family_regimes(&t, 5, kernel_by_name("chr_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
    } else if (!strcmp(preset_name, "sse2_copy")) {
        const struct str_table *s2 = &str_candidates[0].table;
        t.memcpy = s2->memcpy;
        t.memmove = s2->memmove;
        t.memset = s2->memset;
        set_family_regimes(&t, 0, kernel_by_name("copy_no_loop_sse2", host), 1ull << 22,
                           kernel_by_name("copy_no_nt_sse2", host), SIZE_MAX, NULL);
        set_family_regimes(&t, 1, kernel_by_name("copy_of_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 2, kernel_by_name("copy_ob_loop_sse2", host), SIZE_MAX, NULL, SIZE_MAX, NULL);
        set_family_regimes(&t, 3, kernel_by_name("fill_loop_sse2", host), 1ull << 23,
                           kernel_by_name("fill_nt_sse2", host), SIZE_MAX, NULL);
    } else {
        fprintf(stderr, "unknown preset: %s\n", preset_name);
        exit(2);
    }

    preset_table = t;
    has_preset = 1;
    str_table = preset_table;
}

int main(int argc, char **argv) {
    const char *path = "workload.bin";
    char *only[64];
    int nonly = 0;
    int do_list = 0, do_validate = 0, do_trace = 0, do_accept = 0, do_accept_prims = 0, do_accept_derived = 0, do_accept_cold = 0,
        do_diagnose = 0, do_aa = 0, do_tune = 0, probe = 0;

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
        } else if (!strcmp(arg, "--trace") || !strcmp(arg, "--search")) {
            do_trace = 1;
        } else if (!strcmp(arg, "--accept")) {
            do_accept = 1;
        } else if (!strcmp(arg, "--accept-prims")) {
            do_accept_prims = 1;
        } else if (!strcmp(arg, "--accept-derived")) {
            do_accept_derived = 1;
        } else if (!strcmp(arg, "--accept-cold")) {
            do_accept_cold = 1;
        } else if (!strcmp(arg, "--diverse")) {
            use_diverse = 1;
        } else if (!strcmp(arg, "--cold")) {
            use_diverse = 1;
            use_cold = 1;
        } else if (!strcmp(arg, "--diagnose")) {
            do_diagnose = 1;
        } else if (!strcmp(arg, "--tune")) {
            do_tune = 1;
        } else if (!strcmp(arg, "--selftest")) {
            self_test = 1;
        } else if (!strcmp(arg, "--aa")) {
            do_aa = 1;
        } else if (!strcmp(arg, "--probe") && i + 1 < argc) {
            probe = atoi(argv[++i]);
        } else if (!strcmp(arg, "--preset") && i + 1 < argc) {
            preset_name = argv[++i];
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
    pin(measured_cpu);
    load_workload(path);
    str_dispatch();
    sz_lab_init();
    unsigned host = host_facts();
    init_preset(host);

    if (!do_list && !do_validate && !do_trace && !do_accept && !do_accept_prims && !do_accept_derived && !do_accept_cold &&
        !do_diagnose && !do_aa && !do_tune && !probe) {
        do_validate = do_trace = 1;
    }

    report_host();
    struct busy before;
    busy_read(&before);

    if (!do_tune || do_list || do_trace || do_accept || do_validate) {
        phase_list(host);
    }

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

    if (do_tune) {
        phase_tune(host, only, nonly);
    }

    if (do_trace) {
        phase_trace(host, only, nonly);
    }

    if (do_accept) {
        phase_accept(host);
    }

    if (do_accept_prims) {
        phase_accept_prims(only, nonly);
    }

    if (do_accept_derived) {
        phase_accept_derived(only, nonly);
    }

    if (do_accept_cold) {
        phase_accept_cold();
    }

    if (do_diagnose) {
        phase_diagnose();
    }

    busy_report("all", &before);
    out("E sink=0x%llx", (unsigned long long)sink);
    return 0;
}
