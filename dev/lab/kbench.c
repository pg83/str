/*
 * kbench: the kernel lab's driver. Every implementation of every primitive
 * in the binary is a kernel (kernels-gen.c lists them, written by lab.py
 * from nm of the link inputs); ours are built here from the configurations
 * and the slot implementations: each configuration whole, then the host's
 * configuration with one slot of the primitive (its entry or a kernel behind
 * it) replaced by every other implementation of that slot.
 *
 * Every kernel the host can run is validated first, in a child process of
 * its own (a crash or a wrong answer drops the kernel, not the run): sizes,
 * alignments, contents, overlap, guard pages on both sides. Then the matrix:
 * per primitive, scenario, size and alignment pair all kernels of the
 * primitive in a shuffled order per round, a batch of calls each, the minimum
 * and median ns per call over the rounds. Regimes: thr (independent calls)
 * and lat (each call's pointers depend on the previous result). Then the
 * workload traces (workload.py) per primitive with every kernel.
 *
 * Output: CSV on stdout (prim,scenario,regime,n,align,kernel,min_ns,med_ns,iters,ghz,pmu),
 * progress on stderr, facts (host, features, kernels, validation, the glibc
 * and our dispatch) as JSON in --meta FILE.
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "common.h"
#include "dev/lab/kl.h"
#include "dev/lab/workload.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "kbench: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(2); } } while (0)

/* Every line of results goes out here: counted and summed (CRC-32), so that the
   plan's last line (--auto) tells whether what comes back is what was written. */
static uint32_t out_crc = 0xffffffffu;
static uint64_t out_lines, out_bytes;

static void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void out(const char *fmt, ...) {
    char buf[16384];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    CHECK(n >= 0 && (size_t)n < sizeof buf);

    for (int i = 0; i < n; i++) {
        out_crc ^= (u8)buf[i];

        for (int b = 0; b < 8; b++) {
            out_crc = (out_crc >> 1) ^ (0xedb88320u & (0u - (out_crc & 1)));
        }

        out_lines += buf[i] == '\n';
    }

    out_bytes += (uint64_t)n;
    fwrite(buf, 1, (size_t)n, stdout);
}

static const char *PN[P_N] = {"memcpy", "memmove", "memset", "memcmp", "strlen", "strcpy", "strcat", "strcmp", "strspn", "strcspn", "memchr", "strnlen"};
static const char *SLOTN[] = {"memcpy", "memmove", "memset", "memcmp", "strlen", "strcpy", "strcat", "strcmp", "strspn", "strcspn", "memchr", "strnlen",
                              "memcmp_large", "strlen_tail", "strcmp_tail", "strcpy_long", "memchr_large", "strnlen_large", "copy_back", "copy_nt",
                              "fill_nt"};
#define SLOT(f) ((int)(offsetof(struct str_table, f) / sizeof(void *)))
#define NSLOTS SLOT(copy) /* the slots before the classes': a copy's and a fill's classes are the table's last, str_kernels has their kernels */
#define NPOINTERS ((int)(sizeof(struct str_table) / sizeof(void *)))

typedef void *(*f_cpy)(void *, const void *, size_t);
typedef void *(*f_set)(void *, int, size_t);
typedef int (*f_cmp)(const void *, const void *, size_t);
typedef size_t (*f_len)(const char *);
typedef char *(*f_scpy)(char *, const char *);
typedef int (*f_scmp)(const char *, const char *);
typedef size_t (*f_spn)(const char *, const char *);
typedef void *(*f_chr)(const void *, int, size_t);
/* derived.c's functions (kl.h D_*), in the mix */
typedef void (*f_bcopy)(const void *, void *, size_t);
typedef void (*f_bzero)(void *, size_t);
typedef size_t (*f_nlen)(const char *, size_t);
typedef char *(*f_ncat)(char *, const char *, size_t);
typedef size_t (*f_lcpy)(char *, const char *, size_t);
typedef char *(*f_pbrk)(const char *, const char *);
typedef char *(*f_sep)(char **, const char *);
typedef char *(*f_tok)(char *, const char *);
typedef char *(*f_tok_r)(char *, const char *, char **);
typedef void *(*f_memmem)(const void *, size_t, const void *, size_t);
static const char *DN[D_N] = {"bcmp", "bcopy", "bzero", "mempcpy", "strncat", "strlcpy", "strlcat", "strpbrk", "strsep", "strtok", "strtok_r", "memmem",
                              "strstr"};

/* ------------------------------------------------------------------ host */

static unsigned host;
static char brand[49];
/* --as FACTS: the run as a host of these facts would have it (str_host's bits, as dispatch tells them): its kind's
   configuration and thresholds, and no code past them. To try the plan on the kinds of machine the lab has none of:
   the times are this machine's, not such a host's. */
static unsigned as_facts = ~0u;

static unsigned ours_host(void) {
    return as_facts == ~0u ? str_host() : as_facts;
}

static struct str_config as_config; /* that kind's, its classes as this machine's L3 has them */

static const struct str_config *ours_config(void) {
    return as_facts == ~0u ? str_choose() : &as_config;
}

/* sched_setaffinity by its number: <sched.h> with _GNU_SOURCE wants the kernel's
   headers, which Debian's libc6-dev does not carry */
static int pin(int cpu) {
    unsigned long mask[16] = {0};
    long r;
    mask[cpu / 64] |= 1ul << (cpu % 64);
    __asm__ volatile("syscall" : "=a"(r) : "a"(203), "D"(0), "S"(sizeof mask), "d"(mask) : "rcx", "r11", "memory");
    return (int)r;
}

static void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}

static unsigned detect(void) {
    unsigned r[4], f = 0;
    cpuid(0, 0, r);
    unsigned max = r[0];
    cpuid(1, 0, r);
    unsigned ecx1 = r[2];
    unsigned xcr0 = 0;

    if (ecx1 & (1u << 27)) {
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = lo;
    }

    int ymm = (xcr0 & 6) == 6, zmm = ymm && (xcr0 & 0xe0) == 0xe0;

    if (ecx1 & (1u << 9)) {
        f |= F_SSSE3;
    }

    if (ecx1 & (1u << 20)) {
        f |= F_SSE42;
    }

    if (ecx1 & (1u << 22)) {
        f |= F_MOVBE;
    }

    if ((ecx1 & (1u << 28)) && ymm) {
        f |= F_AVX;
    }

    if (max >= 7) {
        cpuid(7, 0, r);
        unsigned b = r[1], d = r[3];
        cpuid(0x80000001u, 0, r);
        int lzcnt = (r[2] >> 5) & 1, fma = (ecx1 >> 12) & 1;

        if ((b & (1u << 5)) && (b & (1u << 3)) && (b & (1u << 8)) && lzcnt && fma && (f & F_MOVBE) && (f & F_AVX)) {
            f |= F_AVX2;
        }

        unsigned v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);

        if ((b & v4) == v4 && zmm && (f & F_AVX2)) {
            f |= F_AVX512;
        }

        if (b & (1u << 9)) {
            f |= F_ERMS;
        }

        if (b & (1u << 11)) {
            f |= F_RTM;
        }

        if (d & (1u << 4)) {
            f |= F_FSRM;
        }
    }

    for (unsigned i = 0; i < 3; i++) {
        cpuid(0x80000002u + i, 0, r);
        memcpy(brand + 16 * i, r, 16);
    }

    brand[48] = 0;
    return f;
}

/* ---------------------------------------------------------------- kernels */

typedef struct {
    char name[200];
    const char *origin;
    int prim;
    void *fn;
    unsigned needs;
    int ours;
    struct str_table table;
    struct str_table *tgt; /* where installing it writes: str_table, or a variant's of ours (0: str_table) */
    const void *base;      /* the base revision's table, its own struct (kl_base_table_bytes of it): installed as its bytes */
    int status; /* 0 untested, 1 valid, -1 failed, -2 not for this host */
    char why[160];
    double est;   /* ns per call, for the batch size */
    size_t iters; /* this cell's batch */
    double s[64]; /* this cell's samples */
    uint64_t sum; /* a trace's checksum */
    double ghz[64]; /* the core's average clock in each trace pass, when the MSRs can be read */
    double own;     /* the median ns a call on its primitive's own trace (0: not run) */
    int params;     /* the sweeps' variants of ours: pv the copies' and fills' thresholds while it runs */
    struct str_params pv;
    int trusted; /* not validated here: at the validation's sizes (to 12289 bytes) it runs what another kernel does, validated as that */
} Kernel;

static Kernel *K;
static int NK, CAPK;
static const struct str_config *base_config;
static struct str_params host_params; /* str_dispatch's for this host: ours run with them but the sweeps' variants */

static Kernel *add_kernel(void) {
    if (NK == CAPK) {
        CAPK = CAPK ? 2 * CAPK : 256;
        K = realloc(K, CAPK * sizeof *K);
        CHECK(K);
    }

    Kernel *k = &K[NK++];
    memset(k, 0, sizeof *k);
    return k;
}

/* str_params.scan_tables as the plan tries it, and a table's name with one: ours/CONFIG.t+scan_tables=N */
static const size_t SHARES[] = {0, 256, 512, 1024, 2048, 4096, SIZE_MAX};
#define NSHARES ((int)(sizeof SHARES / sizeof *SHARES))

static void share_name(char *name, size_t cap, size_t share) {
    if (share == SIZE_MAX) {
        snprintf(name, cap, "ours/%s.t+scan_tables=never", base_config->name);
    } else {
        snprintf(name, cap, "ours/%s.t+scan_tables=%zu", base_config->name, share);
    }
}

/* The base revision's configurations (lab.py --base): as many as it says, each as long as it is there. The name, the
   needs and the table lie as ours do; what follows the table is that revision's own. */
static unsigned base_nconfigs(void) {
    return kl_base_count ? *kl_base_count : 0;
}

static const struct str_config *base_cfg(unsigned c) {
    return (const struct str_config *)(const void *)((const char *)kl_base_configs + c * (kl_base_bytes / *kl_base_count));
}

static const char *slot_fn_name(int slot, void *fn) {
    for (unsigned i = 0; i < kl_nslots; i++) {
        if (kl_slots[i].slot == slot && kl_slots[i].fn == fn) {
            return kl_slots[i].name;
        }
    }

    return "?";
}

static unsigned slot_fn_needs(int slot, void *fn) {
    for (unsigned i = 0; i < kl_nslots; i++) {
        if (kl_slots[i].slot == slot && kl_slots[i].fn == fn) {
            return kl_slots[i].needs;
        }
    }

    return 0;
}

/* A configuration's table with every slot's plain implementation in place of
   the post pass's copy for the configuration: the copies call each other
   directly, the plain ones through str_table, so a kernel replaced in the
   table is the one the public functions reach. */
static void through_table(struct str_table *t, const char *config) {
    int jcc = 0; /* the post pass laid this configuration out with the JCC padding: its copies are the *_jcc code */

    for (int i = 0; kl_jcc_configs[i]; i++) {
        jcc |= !strcmp(kl_jcc_configs[i], config);
    }

    for (int s = 0; s < NSLOTS; s++) {
        const char *nm = slot_fn_name(s, ((void **)t)[s]);
        const char *dot = strchr(nm, '.');
        char want[160];
        snprintf(want, sizeof want, "%s%s", dot ? dot + 1 : "", jcc ? "_jcc" : "");

        for (unsigned i = 0; dot && i < kl_nslots; i++) {
            if (kl_slots[i].slot == s && !kl_slots[i].spec && !strcmp(kl_slots[i].name, want)) {
                ((void **)t)[s] = kl_slots[i].fn;
            }
        }
    }
}

/* The slots a primitive's calls go through: its own, then the kernels behind it. */
static int prim_slots(int p, int *out) {
    int n = 0;
    out[n++] = p;

    switch (p) {
    case P_MEMCPY: case P_MEMMOVE: out[n++] = SLOT(copy_back); break; /* and the classes of a copy, of a fill for memset: class_slots() */
    case P_MEMCMP: out[n++] = SLOT(memcmp_large); break;
    case P_STRLEN: out[n++] = SLOT(strlen_tail); break;
    case P_STRCPY: out[n++] = SLOT(strcpy_long); break;
    case P_STRCAT: out[n++] = SLOT(strlen); out[n++] = SLOT(strcpy); out[n++] = SLOT(strlen_tail); out[n++] = SLOT(strcpy_long); break;
    case P_STRCMP: out[n++] = SLOT(strcmp_tail); break;
    case P_MEMCHR: out[n++] = SLOT(memchr_large); break;
    case P_STRNLEN: out[n++] = SLOT(strnlen_large); break;
    default: break;
    }

    return n;
}

/* The classes a primitive's calls go through: the table's copy[] or fill[], null for the others */
static void *const *class_slots(const struct str_table *t, int p) {
    return p == P_MEMCPY || p == P_MEMMOVE ? (void *const *)t->copy : p == P_MEMSET ? (void *const *)t->fill : 0;
}

/* A class's kernel by its function: common.h's list (str_kernels), or the padded twin of one of it (lab.py's
   kl_twins: a JCC configuration's table has those); null for none */
static const struct str_kernel *kernel_of(void *fn, int *twin) {
    *twin = 0;

    for (unsigned i = 0; fn && i < str_nkernels; i++) {
        if ((void *)str_kernels[i].copy == fn || (void *)str_kernels[i].fill == fn) {
            return &str_kernels[i];
        }
    }

    for (unsigned j = 0; fn && j < kl_ntwins; j++) {
        for (unsigned i = 0; kl_twins[j].fn == fn && i < str_nkernels; i++) {
            if (!strcmp(str_kernels[i].name, kl_twins[j].name)) {
                *twin = 1;
                return &str_kernels[i];
            }
        }
    }

    return 0;
}

/* A kernel of the classes as a table laid out as cfg takes it: its padded twin where the configuration is a JCC one
   and the library has the twin */
static void *kernel_fn(const struct str_kernel *k, int jcc) {
    for (unsigned j = 0; jcc && j < kl_ntwins; j++) {
        if (!strcmp(kl_twins[j].name, k->name)) {
            return kl_twins[j].fn;
        }
    }

    return k->copy ? (void *)k->copy : (void *)k->fill;
}

static unsigned kernel_needs(const struct str_kernel *k) {
    return (k->needs & STR_SSE42 ? F_SSE42 : 0) | (k->needs & STR_AVX2 ? F_AVX2 : 0) | (k->needs & STR_AVX512 ? F_AVX512 : 0);
}

static int same_slots(const struct str_table *a, const struct str_table *b, int p) {
    int sl[8], n = prim_slots(p, sl);

    for (int i = 0; i < n; i++) {
        if (((void *const *)a)[sl[i]] != ((void *const *)b)[sl[i]]) {
            return 0;
        }
    }

    return !class_slots(a, p) || !memcmp(class_slots(a, p), class_slots(b, p), STR_CLASSES * sizeof(void *));
}

static int have_ours(int p, const struct str_table *t) {
    for (int i = 0; i < NK; i++) {
        if (K[i].ours && K[i].prim == p && same_slots(&K[i].table, t, p)) {
            return 1;
        }
    }

    return 0;
}

static unsigned table_needs(const struct str_table *t, int p) {
    int sl[8], n = prim_slots(p, sl);
    unsigned needs = 0;

    for (int i = 0; i < n; i++) {
        needs |= slot_fn_needs(sl[i], ((void *const *)t)[sl[i]]);
    }

    for (int c = 0, twin; class_slots(t, p) && c < STR_CLASSES; c++) {
        const struct str_kernel *k = kernel_of(class_slots(t, p)[c], &twin);
        needs |= k ? kernel_needs(k) : 0;
    }

    return needs;
}

/* The classes' kernels against each other, and the classes they take over at (plan 5):
   - every kernel of common.h's list the host executes, in the classes below 4 KiB it may hold and in those from it:
     ours/CONFIG.t+copy.mid=KERNEL and +copy.huge=KERNEL (fill.), the padded twin for a JCC configuration where the
     library has it; its time at a size is that kernel's in the size's class, whichever the table has there; and
     ours/CONFIG.t+copy.mid=split, a kernel of its own in each class below 4 KiB;
   - the grid, ours/CONFIG.t+copy.huge=LOOP+rep=CLASS+nt=N/256l3: from the class past 4 KiB on a loop (the host's widest
     two), from a class on rep movsb or rep stosb (never: no class), from a share of the L3 cpuid tells the stores
     around the caches (never, an eighth, a half, all of it; no lower than 1 MiB), the classes below 4 KiB the
     table's own. The sweeps have a method at one size and in one state of the caches, and those states disagree (a
     Skylake-SP's rep stosb to its loop at 8 KiB..1 MiB: 15..24% ahead with the lines in L3, 10..30% behind with them
     in no cache); a function's trace and the mixed one are what a program's calls are. */
static void **classes_in(struct str_table *t, int fill) {
    return fill ? (void **)t->fill : (void **)t->copy;
}

static int jcc_config(const char *name);

static void class_variants(int p, const struct str_table *plain) {
    static const int reps[] = {11, 12, 14, 16, 18, 20, 22, -1};
    static const unsigned shares[] = {0, 32, 128, 256};
    int fill = p == P_MEMSET, jcc = jcc_config(base_config->name), nloops = 0;
    const char *family = fill ? "fill" : "copy";
    const struct str_kernel *rep = 0, *loops[8];
    struct str_cpuid id;
    str_cpuid_read(&id);
    size_t l3 = (size_t)id.l3_kib << 10;

    /* a kernel in the classes below 4 KiB it may hold (.mid) and in those from it (.huge), apart: what a class's
       kernel does is its sizes', and the two halves are different questions (the vectors of a length against a
       loop; a loop against rep and the stores) */

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *kn = &str_kernels[i];

        if (!!kn->fill != fill || (kernel_needs(kn) & ~host)) {
            continue;
        }

        if (!strcmp(kn->method, "rep")) {
            rep = kn;
        } else if (!strcmp(kn->method, "loop") && nloops < 8) {
            loops[nloops++] = kn;
        }

        for (int huge = 0; huge < 2; huge++) {
            struct str_table t = *plain;

            for (unsigned c = kn->from < 12 && huge ? 12 : kn->from; c <= (huge || kn->to < 11 ? kn->to : 11); c++) {
                classes_in(&t, fill)[c] = kernel_fn(kn, jcc);
            }

            if (have_ours(p, &t)) {
                continue; /* the table that ran has it in every class of those, or it has none of them */
            }

            Kernel *k = add_kernel();
            snprintf(k->name, sizeof k->name, "ours/%s.t+%s.%s=%s", base_config->name, family, huge ? "huge" : "mid", kn->name);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = t;
            k->fn = ((void **)&t)[p];
            k->needs = table_needs(&t, p);
        }
    }

    /* the classes below 4 KiB each its own kernel, ours/CONFIG.t+copy.mid=split: the widest unit's vectors of the
       class where it has them, its loop where not. The table may hold one kernel for them all (mid), one target for
       the entry's jump; this is a target a class, each without the compares of the length in front */

    if (!fill) {
        struct str_table t = *plain;

        for (unsigned c = 6; c < 12; c++) {
            const struct str_kernel *best = 0;

            for (unsigned i = 0; i < str_nkernels; i++) {
                const struct str_kernel *kn = &str_kernels[i];
                int ends = !strcmp(kn->method, "ends");

                if (kn->copy && !(kernel_needs(kn) & ~host) && c >= kn->from && c <= kn->to && (ends || !strcmp(kn->method, "loop")) &&
                    (!best || ends >= !strcmp(best->method, "ends"))) {
                    best = kn; /* common.h lists the units the narrowest first: the last of a method is the widest's */
                }
            }

            t.copy[c] = best ? kernel_fn(best, jcc) : t.copy[c];
        }

        if (!have_ours(p, &t)) {
            Kernel *k = add_kernel();
            snprintf(k->name, sizeof k->name, "ours/%s.t+copy.mid=split", base_config->name);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = t;
            k->fn = ((void **)&t)[p];
            k->needs = table_needs(&t, p);
        }
    }

    for (int q = nloops > 2 ? nloops - 2 : 0; q < nloops; q++) { /* common.h lists the units the narrowest first */

        for (unsigned a = 0; a < sizeof reps / sizeof *reps; a++) {
            if ((reps[a] >= 0 && !rep) || (reps[a] == 11 && !fill)) { /* a copy's classes below 4 KiB are no loop's or rep's question: their own vectors */
                continue;
            }

            for (unsigned b = 0; b < sizeof shares / sizeof *shares; b++) {
                if (shares[b] && !l3) {
                    continue;
                }

                struct str_table t = *plain;
                void **cl = classes_in(&t, fill);
                size_t from = shares[b] ? l3 / 256 * shares[b] : 0;
                from = from && from < (1u << 20) ? 1u << 20 : from;

                for (unsigned c = 12; c < STR_CLASSES; c++) {
                    cl[c] = c >= loops[q]->from ? kernel_fn(loops[q], jcc) : cl[c];
                }

                for (unsigned c = reps[a] < 0 ? STR_CLASSES : (unsigned)reps[a]; c < STR_CLASSES; c++) {
                    cl[c] = kernel_fn(rep, jcc);
                }

                for (unsigned c = 20; from && c < STR_CLASSES; c++) {
                    cl[c] = ((size_t)1 << c) >= from ? (fill ? (void *)plain->fill_nt : (void *)plain->copy_nt) : cl[c];
                }

                Kernel *k = add_kernel();
                char ra[24], rn[24];
                snprintf(ra, sizeof ra, reps[a] < 0 ? "never" : "%d", reps[a]);
                snprintf(rn, sizeof rn, shares[b] ? "%u/256l3" : "never", shares[b]);
                snprintf(k->name, sizeof k->name, "ours/%s.t+%s.huge=%s+rep=%s+nt=%s", base_config->name, family, loops[q]->name, ra, rn);
                k->origin = "ours";
                k->prim = p;
                k->ours = 1;
                k->table = t;
                /* the validation's sizes end at 12289 bytes, the class 13: the tables of the grid whose rep begins
                   there or below it run it; in the others every kernel is one a table above was validated with */
                k->trusted = reps[a] < 0 || reps[a] > 13 || shares[b];
                k->status = k->trusted;
                k->fn = ((void **)&k->table)[p];
                k->needs = table_needs(&k->table, p);
            }
        }
    }
}

static void build_kernels(void) {
    CHECK(NSLOTS == (int)(sizeof SLOTN / sizeof *SLOTN));

    for (unsigned i = 0; i < kl_ndefs; i++) {
        int dup = 0; /* an alias of a variant already listed (FreeBSD's resolved names) */

        for (int j = 0; j < NK; j++) {
            if (K[j].prim == kl_defs[i].prim && K[j].fn == kl_defs[i].fn) {
                dup = 1;
            }
        }

        if (dup) {
            continue;
        }

        Kernel *k = add_kernel();
        snprintf(k->name, sizeof k->name, "%s/%s", kl_defs[i].origin, kl_defs[i].name);
        k->origin = kl_defs[i].origin;
        k->prim = kl_defs[i].prim;
        k->fn = kl_defs[i].fn;
        k->needs = kl_defs[i].needs;
    }

    /* ours: every configuration whole, as dispatch installs it (the post pass's
       copies for that configuration, their calls to each other direct); then the
       host's configuration through the table (every slot's plain implementation,
       whose calls go through str_table), and that with one slot of the primitive
       replaced by every other implementation of the slot */
    base_config = ours_config();
    struct str_table plain = base_config->table;
    through_table(&plain, base_config->name);

    for (int p = 0; p < P_N; p++) {
        for (unsigned c = 0; c < str_nconfigs; c++) {
            const struct str_table *t = &str_configs[c].table;

            if (have_ours(p, t)) {
                continue;
            }

            Kernel *k = add_kernel();
            snprintf(k->name, sizeof k->name, "ours/%s", str_configs[c].name);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = *t;
            k->fn = ((void *const *)t)[p];
            unsigned n = str_configs[c].needs;
            k->needs = (n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0);
        }

        /* the base revision's configurations whole (lab.py --base) */
        for (unsigned c = 0; c < base_nconfigs(); c++) {
            Kernel *k = add_kernel();
            snprintf(k->name, sizeof k->name, "base/%s", base_cfg(c)->name);
            k->origin = "base";
            k->prim = p;
            k->ours = 1;
            k->base = &base_cfg(c)->table;
            k->fn = ((void *const *)k->base)[p]; /* the public slots are the first of every revision's table */
            unsigned n = base_cfg(c)->needs;
            k->needs = (n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0);
        }

        /* strbench's variants (lab.py --alt): the host's configuration of each, the
           same code with every entry at one place in its line */

        for (unsigned a = 0; a < kl_nalts; a++) {
            for (unsigned c = 0; c < kl_alts[a].nconfigs; c++) {
                if (strcmp(kl_alts[a].configs[c].name, base_config->name)) {
                    continue;
                }

                Kernel *k = add_kernel();
                snprintf(k->name, sizeof k->name, "alt/%s/%s", kl_alts[a].name, kl_alts[a].configs[c].name);
                k->origin = "alt";
                k->prim = p;
                k->ours = 1;
                k->table = kl_alts[a].configs[c].table;
                k->tgt = kl_alts[a].table;
                k->fn = ((void *const *)&k->table)[p];
                unsigned n = kl_alts[a].configs[c].needs;
                k->needs = (n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0);
            }
        }

        if (!have_ours(p, &plain)) {
            Kernel *k = add_kernel();
            snprintf(k->name, sizeof k->name, "ours/%s.t", base_config->name);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = plain;
            k->fn = ((void **)&plain)[p];
            k->needs = table_needs(&plain, p);
        }

        int sl[8], n = prim_slots(p, sl);
        int vary = n; /* strcat too: its strlen and strcpy slots change it as much as its entry */

        for (int j = 0; j < vary; j++) {
            for (unsigned i = 0; i < kl_nslots; i++) {
                if (kl_slots[i].slot != sl[j] || kl_slots[i].spec) {
                    continue;
                }

                struct str_table t = plain;
                ((void **)&t)[sl[j]] = kl_slots[i].fn;

                if (have_ours(p, &t)) {
                    continue;
                }

                Kernel *k = add_kernel();
                snprintf(k->name, sizeof k->name, "ours/%s.t+%s=%s", base_config->name, SLOTN[sl[j]], kl_slots[i].name);
                k->origin = "ours";
                k->prim = p;
                k->ours = 1;
                k->table = t;
                k->fn = ((void **)&t)[p];
                k->needs = table_needs(&t, p);
            }
        }

        /* the set scans' threshold (str_params.scan_tables): the table that ran with pcmpistri over none of the text (the
           shuffle scan's tables at once), over its first 256 bytes .. 4 KiB, over all of it, where what scans there reads
           the threshold: which share a host wants, from one run of it */
        const char *scans = slot_fn_name(p, ((void **)&plain)[p]);
        scans = strrchr(scans, '.') ? strrchr(scans, '.') + 1 : scans; /* a JCC configuration's entry is its own copy: evex.strspn_avx2 */

        for (int i = 0; i < NSHARES && (!strncmp(scans, "strspn_avx2", 11) || !strncmp(scans, "strcspn_avx2", 12)); i++) {
            Kernel *k = add_kernel();
            share_name(k->name, sizeof k->name, SHARES[i]);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = plain;
            k->fn = ((void **)&plain)[p];
            k->needs = table_needs(&plain, p);
            k->params = 1;
            k->pv = host_params;
            k->pv.scan_tables = SHARES[i];
        }

        if (p == P_MEMCPY || p == P_MEMMOVE || p == P_MEMSET) {
            class_variants(p, &plain);
        }
    }
}

static void install(const Kernel *k) {
    if (k->base) {
        memcpy(kl_base_table, k->base, kl_base_table_bytes);
    } else if (k->ours) {
        *(k->tgt ? k->tgt : &str_table) = k->table;
        str_params = k->params ? k->pv : host_params;
    }
}

/* ------------------------------------------------------------- references */

typedef unsigned char u8x;

static int ref_cmp(const u8x *a, const u8x *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return a[i] - b[i];
        }
    }

    return 0;
}

static size_t ref_len(const u8x *s) {
    size_t i = 0;

    while (s[i]) {
        i++;
    }

    return i;
}

static int ref_scmp(const u8x *a, const u8x *b) {
    size_t i = 0;

    while (a[i] && a[i] == b[i]) {
        i++;
    }

    return a[i] - b[i];
}

static size_t ref_spn(const u8x *s, const u8x *set, int accept) {
    u8x map[256] = {0};

    for (; *set; set++) {
        map[*set] = 1;
    }

    size_t i = 0;

    while (s[i] && map[s[i]] == accept) {
        i++;
    }

    return i;
}

static const u8x *ref_chr(const u8x *s, int c, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == (u8x)c) {
            return s + i;
        }
    }

    return 0;
}

static int sgn(int x) {
    return (x > 0) - (x < 0);
}

/* -------------------------------------------------------------- validation */

static char vwhy[160];
#define VFAIL(...) do { snprintf(vwhy, sizeof vwhy, __VA_ARGS__); return 0; } while (0)

static void fill_pattern(u8x *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (u8x)(1 + (i * 7 + seed) % 251); /* never 0, 0xfc..0xff absent */
    }
}

/* One region with an inaccessible page before and after it. */
typedef struct { u8x *lo, *hi; } Area;
static Area area_new(size_t pages) {
    u8x *m = mmap(0, (pages + 2) * 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(m != MAP_FAILED);
    CHECK(!mprotect(m + 4096, pages * 4096, PROT_READ | PROT_WRITE));
    return (Area){m + 4096, m + 4096 + pages * 4096};
}

static const size_t VOFF[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 48, 49, 63};
#define NVOFF (sizeof VOFF / sizeof *VOFF)
static const size_t VOFF_BIG[] = {0, 1, 17, 31, 63};

static size_t vsizes[512];
static int nvsizes;
static void make_vsizes(void) {
    for (size_t n = 0; n <= 160; n++) {
        vsizes[nvsizes++] = n;
    }

    static const size_t more[] = {191, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512, 513, 767, 768, 1023, 1024, 1025,
                                  2047, 2048, 2049, 3000, 4095, 4096, 4097, 8191, 8192, 8193, 12289};

    for (size_t i = 0; i < sizeof more / sizeof *more; i++) {
        vsizes[nvsizes++] = more[i];
    }
}

/* One case of a kernel: objects at s and d (d may be unused), n bytes;
   sroom and droom are the bytes accessible from s and from d on. */
static int vcase(const Kernel *k, u8x *s, size_t sroom, u8x *d, size_t droom, size_t n) {
    size_t dend = k->prim == P_STRCPY ? n + 1 : n; /* the bytes the call may write */
    const size_t G = droom > dend ? (droom - dend < 16 ? droom - dend : 16) : 0;

    switch (k->prim) {
    case P_MEMCPY: case P_MEMMOVE: {
        fill_pattern(s, n, (unsigned)n);
        memset(d, 0x55, n + G);
        void *r = ((f_cpy)k->fn)(d, s, n);

        if (r != d) {
            VFAIL("returns %p, not d", r);
        }

        if (ref_cmp(s, d, n)) {
            VFAIL("copy differs");
        }

        for (size_t i = 0; i < G; i++) {
            if (d[n + i] != 0x55) {
                VFAIL("writes past the end (+%zu)", i);
            }
        }

        return 1;
    }

    case P_MEMSET: {
        static const int cs[] = {0, 0x5a, 0xa5, 0x1ff};

        for (int ci = 0; ci < 4; ci++) {
            memset(d, 0x33, n + G);
            void *r = ((f_set)k->fn)(d, cs[ci], n);

            if (r != d) {
                VFAIL("returns %p, not d", r);
            }

            for (size_t i = 0; i < n; i++) {
                if (d[i] != (u8x)cs[ci]) {
                    VFAIL("byte %zu is %02x, c=%x", i, d[i], cs[ci]);
                }
            }

            for (size_t i = 0; i < G; i++) {
                if (d[n + i] != 0x33) {
                    VFAIL("writes past the end (+%zu)", i);
                }
            }
        }

        return 1;
    }

    case P_MEMCMP: {
        fill_pattern(s, n, 3);
        memcpy(d, s, n);

        if (((f_cmp)k->fn)(s, d, n) != 0) {
            VFAIL("equal blocks compare unequal");
        }

        size_t pl = page_left(s); /* and positions around the page boundary */
        size_t ps[] = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, n / 2, n - 1, pl - 1, pl, pl + 1, pl + 15, pl + 16, pl + 31, pl + 32, pl + 63};

        for (size_t i = 0; i < sizeof ps / sizeof *ps && n; i++) {
            size_t p = ps[i];

            if (p >= n) {
                continue;
            }

            u8x keep = d[p];
            static const u8x pairs[][2] = {{0x80, 0x7f}, {0x7f, 0x80}, {0x01, 0xff}, {0xff, 0x00}};

            for (int j = 0; j < 4; j++) {
                u8x ks = s[p];
                s[p] = pairs[j][0];
                d[p] = pairs[j][1];
                int r = ((f_cmp)k->fn)(s, d, n), e = ref_cmp(s, d, n);
                s[p] = ks;

                if (sgn(r) != sgn(e)) {
                    VFAIL("difference at %zu (%02x vs %02x): %d", p, pairs[j][0], pairs[j][1], r);
                }
            }

            d[p] = keep;
        }

        return 1;
    }

    case P_STRLEN: {
        fill_pattern(s, n, 5);
        s[n] = 0;
        size_t r = ((f_len)k->fn)((char *)s);

        if (r != n) {
            VFAIL("%zu", r);
        }

        return 1;
    }

    case P_STRNLEN: {
        fill_pattern(s, n, 5);
        s[n] = 0;
        f_nlen f = (f_nlen)k->fn;
        size_t r = f((char *)s, n + 1);

        if (r != n) {
            VFAIL("%zu with the NUL within the limit", r);
        }

        if (f((char *)s, n) != n || f((char *)s, n / 2) != n / 2 || f((char *)s, 0) != 0) {
            VFAIL("the limit does not cut");
        }

        if (f((char *)s, SIZE_MAX) != n) {
            VFAIL("%zu for SIZE_MAX", f((char *)s, SIZE_MAX));
        }

        return 1;
    }

    case P_STRCPY: {
        fill_pattern(s, n, 9);
        s[n] = 0;
        memset(d, 0x55, n + 1 + G);
        char *r = ((f_scpy)k->fn)((char *)d, (char *)s);

        if (r != (char *)d) {
            VFAIL("returns %p, not d", (void *)r);
        }

        if (ref_cmp(s, d, n + 1)) {
            VFAIL("copy differs");
        }

        for (size_t i = 0; i < G; i++) {
            if (d[n + 1 + i] != 0x55) {
                VFAIL("writes past the NUL (+%zu)", i);
            }
        }

        return 1;
    }

    case P_STRCAT: {
        static const size_t ms[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100};
        fill_pattern(s, n, 11);
        s[n] = 0;

        for (size_t j = 0; j < sizeof ms / sizeof *ms; j++) {
            size_t m = ms[j];

            if (m + n + 1 > droom) {
                continue;
            }

            size_t g = droom - (m + n + 1) < 16 ? droom - (m + n + 1) : 16;
            memset(d, 0x55, m + n + 1 + g);
            fill_pattern(d, m, 13);
            d[m] = 0;
            char *r = ((f_scpy)k->fn)((char *)d, (char *)s);

            if (r != (char *)d) {
                VFAIL("returns %p, not d", (void *)r);
            }

            if (ref_cmp(s, d + m, n + 1)) {
                VFAIL("append to %zu bytes differs", m);
            }

            for (size_t i = 0; i < g; i++) {
                if (d[m + n + 1 + i] != 0x55) {
                    VFAIL("writes past the NUL (+%zu), prefix %zu", i, m);
                }
            }
        }

        return 1;
    }

    case P_STRCMP: {
        fill_pattern(s, n, 17);
        s[n] = 0;
        memcpy(d, s, n + 1);

        if (((f_scmp)k->fn)((char *)s, (char *)d) != 0) {
            VFAIL("equal strings compare unequal");
        }

        size_t pl = page_left(s); /* and positions around the page boundary */
        size_t ps[] = {0, 1, 15, 16, 31, 32, 63, 64, n / 2, n - 1, pl - 1, pl, pl + 1, pl + 15, pl + 16, pl + 31, pl + 32, pl + 63};

        for (size_t i = 0; i < sizeof ps / sizeof *ps && n; i++) {
            size_t p = ps[i];

            if (p >= n) {
                continue;
            }

            static const u8x vals[][2] = {{0x80, 0x7f}, {0x7f, 0x80}, {0x01, 0xff}, {0x00, 0x41}, {0x41, 0x00}};

            for (int j = 0; j < 5; j++) {
                u8x ks = s[p], kd = d[p];
                s[p] = vals[j][0];
                d[p] = vals[j][1];
                int r = ((f_scmp)k->fn)((char *)s, (char *)d), e = ref_scmp(s, d);
                s[p] = ks;
                d[p] = kd;

                if (sgn(r) != sgn(e)) {
                    VFAIL("difference at %zu (%02x vs %02x): %d", p, vals[j][0], vals[j][1], r);
                }
            }
        }

        /* the bytes after the NUL differ: still equal */
        if (n + 2 <= sroom && n + 2 <= droom) {
            s[n + 1] = 1;
            d[n + 1] = 2;

            if (((f_scmp)k->fn)((char *)s, (char *)d) != 0) {
                VFAIL("compares past the NUL");
            }
        }

        return 1;
    }

    case P_MEMCHR: {
        fill_pattern(s, n + (n + 1 <= sroom ? 1 : 0), 19);

        if (((f_chr)k->fn)(s, 0xfe, n)) {
            VFAIL("finds an absent byte");
        }

        size_t pl = page_left(s); /* and positions around the page boundary */
        size_t ps[] = {0, 1, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, n / 2, n - 1, pl - 1, pl, pl + 1, pl + 15, pl + 16, pl + 17, pl + 31, pl + 32, pl + 33, pl + 63, pl + 64};

        for (size_t i = 0; i < sizeof ps / sizeof *ps && n; i++) {
            size_t p = ps[i];

            if (p >= n) {
                continue;
            }

            u8x keep = s[p];
            s[p] = 0xfe;
            const void *r = ((f_chr)k->fn)(s, 0x1fe, n), *e = ref_chr(s, 0xfe, n);
            s[p] = keep;

            if (r != e) {
                VFAIL("byte at %zu: %p, expected %p", p, r, e);
            }
        }

        if (n + 1 <= sroom) { /* a match just past the end is not found */
            s[n] = 0xfe;
            const void *r = ((f_chr)k->fn)(s, 0xfe, n);
            s[n] = 1;

            if (r) {
                VFAIL("finds the byte after the end");
            }
        }

        return 1;
    }

    default: return 1;
    }
}

/* strspn/strcspn: sets of many sizes; strings that stop at position p. */
static const char *vsets[] = {"a", "ab", " \t", "abc", " \t\r\n", "abcdefghijklmno", "abcdefghijklmnop", "abcdefghijklmnopq",
                              "abcdefghijklmnopqrstuvwxyz01234", "abcdefghijklmnopqrstuvwxyz012345", "abcdefghijklmnopqrstuvwxyz0123456",
                              "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/",
                              "\x80", "\xff\x80\x81", "\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c\x8d\x8e\x8f\x90",
                              "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ \t\r\n\x7f\xc0\xd0\xe0\xf0"};
#define NVSETS (sizeof vsets / sizeof *vsets)

static int vspan(const Kernel *k, u8x *s, size_t p, const u8x *set, size_t room) {
    int accept = k->prim == P_STRSPN;
    u8x in[256], out[256];
    int nin = 0, nout = 0;
    u8x map[256] = {0};

    for (const u8x *q = set; *q; q++) {
        map[*q] = 1;
    }

    for (int b = 1; b < 256; b++) {
        if (map[b]) {
            in[nin++] = (u8x)b;
        } else {
            out[nout++] = (u8x)b;
        }
    }

    if (p + 3 > room) {
        return 1;
    }

    const u8x *run = accept ? in : out;
    int nrun = accept ? nin : nout;
    const u8x *stop = accept ? out : in;
    int nstop = accept ? nout : nin;

    for (size_t i = 0; i < p; i++) {
        s[i] = nrun ? run[(i * 7) % nrun] : 1;
    }

    for (int variant = 0; variant < 2; variant++) {
        if (variant == 0) {
            if (!nstop) {
                continue;
            }

            s[p] = stop[p % nstop];
            s[p + 1] = run && nrun ? run[0] : 1;
            s[p + 2] = 0;
        } else {
            s[p] = 0;
        }

        size_t r = ((f_spn)k->fn)((char *)s, (const char *)set), e = ref_spn(s, set, accept);

        if (r != e) {
            VFAIL("set of %zu, stop at %zu (%s): %zu, expected %zu", ref_len(set), p, variant ? "NUL" : "byte", r, e);
        }
    }

    return 1;
}

static int validate_kernel(Kernel *k) {
    Area A = area_new(8), B = area_new(8);
    size_t span = (size_t)(A.hi - A.lo);

    if (k->prim == P_STRSPN || k->prim == P_STRCSPN) {
        static const size_t ps[] = {0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 511, 1000, 4096, 6000};

        for (size_t si = 0; si < NVSETS; si++) {
            /* the set at an ordinary place and at the very end of its page */
            size_t sl = strlen(vsets[si]) + 1;
            u8x *set1 = B.lo + 100, *set2 = B.hi - sl;
            memcpy(set1, vsets[si], sl);
            memcpy(set2, vsets[si], sl);

            for (size_t oi = 0; oi < NVOFF; oi++) {
                for (size_t pi = 0; pi < sizeof ps / sizeof *ps; pi++) {
                    if (!vspan(k, A.lo + VOFF[oi], ps[pi], set1, span - VOFF[oi])) {
                        return 0;
                    }

                    if (oi < 3 && !vspan(k, A.lo + VOFF[oi], ps[pi], set2, span - VOFF[oi])) {
                        return 0;
                    }
                }
            }

            for (size_t p = 0; p < 300; p++) /* the string's NUL at the page end */

                if (!vspan(k, A.hi - p - 3, p, set1, p + 3)) {
                    return 0;
                }
        }

        /* the empty set */
        memcpy(A.lo, "abc", 4);
        size_t r = ((f_spn)k->fn)((char *)A.lo, "");

        if (r != (k->prim == P_STRSPN ? 0u : 3u)) {
            VFAIL("empty set: %zu", r);
        }

        return 1;
    }

    for (int si = 0; si < nvsizes; si++) {
        size_t n = vsizes[si];
        int big = n > 1100;
        const size_t *offs = big ? VOFF_BIG : VOFF;
        size_t noffs = big ? 5 : NVOFF;
        size_t need = (k->prim == P_STRCAT ? 2 * n + 200 : n + 64);

        if (need + 64 > span) {
            continue;
        }

        int two = k->prim == P_MEMCPY || k->prim == P_MEMMOVE || k->prim == P_MEMCMP || k->prim == P_STRCPY || k->prim == P_STRCAT || k->prim == P_STRCMP;

        for (size_t i = 0; i < noffs; i++) {
            for (size_t j = 0; j < (two ? noffs : 1); j++) {
                u8x *s = A.lo + offs[i], *d = B.lo + offs[two ? j : i];

                if (!vcase(k, s, (size_t)(A.hi - s), d, (size_t)(B.hi - d), n)) {
                    return 0;
                }
            }
        }

        if (k->prim == P_MEMMOVE) {
            long ds[] = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, (long)n / 2, (long)n - 1};
            static u8x ref[8 * 4096];

            for (size_t i = 0; i < (big ? 3u : 5u); i++) {
                for (size_t di = 0; di < sizeof ds / sizeof *ds; di++) {
                    for (int sign = -1; sign <= 1; sign += 2) {
                        long delta = ds[di] * sign;

                        if (!delta) {
                            continue;
                        }

                        size_t lo = (size_t)(ds[di] + 64), off = lo + offs[i];

                        if (off + n + (size_t)ds[di] + 64 > span) {
                            continue;
                        }

                        u8x *s = A.lo + off, *d = s + delta;
                        fill_pattern(A.lo, span, (unsigned)(n + di));
                        memcpy(ref, A.lo, span);
                        memmove(ref + (d - A.lo), ref + (s - A.lo), n);
                        void *r = ((f_cpy)k->fn)(d, s, n);

                        if (r != d) {
                            VFAIL("overlap %ld: returns %p, not d", delta, r);
                        }

                        if (ref_cmp(A.lo, ref, span)) {
                            VFAIL("overlap %ld, n %zu: differs", delta, n);
                        }
                    }
                }
            }
        }
    }

    /* across a page boundary inside the area: the object starts k bytes before
       a page end and goes on into the next page, readable; the page-end paths
       of the entries hand over to kernels there */
    {
        static const size_t ks[] = {1, 2, 3, 7, 8, 13, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64, 65, 96, 127};
        static const size_t kd[] = {1, 7, 16, 31, 33, 63, 200};
        int two = k->prim == P_MEMCPY || k->prim == P_MEMMOVE || k->prim == P_MEMCMP || k->prim == P_STRCPY || k->prim == P_STRCAT || k->prim == P_STRCMP;

        for (size_t n = 0; n <= 300; n += (n < 140 ? 1 : 7)) {
            for (size_t i = 0; i < sizeof ks / sizeof *ks; i++) {
                for (size_t j = 0; j < (two ? sizeof kd / sizeof *kd : 1); j++) {
                    u8x *s = A.lo + 4096 - ks[i], *d = B.lo + 2 * 4096 - (two ? kd[j] : ks[i]);

                    if (!vcase(k, s, (size_t)(A.hi - s), d, (size_t)(B.hi - d), n)) {
                        return 0;
                    }
                }
            }
        }
    }

    /* guard pages: the objects' last bytes against the inaccessible page after
       them, their first bytes against the one before them */

    for (size_t n = 0; n <= 8192; n += (n < 300 ? 1 : n < 1100 ? 37 : 511)) {
        if (k->prim == P_STRCAT) {
            break; /* below */
        }

        int str = k->prim == P_STRLEN || k->prim == P_STRNLEN || k->prim == P_STRCPY || k->prim == P_STRCMP;
        size_t ls = n + (str ? 1 : 0), ld = n + (k->prim == P_STRCPY || k->prim == P_STRCMP ? 1 : 0);
        u8x *ss[2] = {A.hi - ls, A.lo}, *dd[2] = {B.hi - ld, B.lo};

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                if (!vcase(k, ss[i], (size_t)(A.hi - ss[i]), dd[j], (size_t)(B.hi - dd[j]), n)) {
                    return 0;
                }
            }
        }
    }

    /* strcat: the appended string's NUL at the end of its page; the result at the end of its */
    if (k->prim == P_STRCAT) {
        for (size_t n = 0; n <= 300; n++) {
            u8x *s = A.hi - n - 1;

            if (!vcase(k, s, n + 1, B.lo + 1, span - 1, n)) {
                return 0;
            }

            if (!vcase(k, s, n + 1, B.hi - (2 * n + 1), 2 * n + 1, n)) {
                return 0;
            }
        }
    }

    return 1;
}

static void validate_all(int jobs) {
    make_vsizes();
    int running = 0, next = 0;
    pid_t *pids = calloc(NK, sizeof *pids);
    int *pipes = calloc(NK, sizeof *pipes);

    for (int i = 0; i < NK; i++) {
        if ((K[i].needs & ~host) != 0) {
            K[i].status = -2;
            snprintf(K[i].why, sizeof K[i].why, "needs %#x, host %#x", K[i].needs, host);
        }
    }

    for (;;) {
        while (running < jobs && next < NK) {
            Kernel *k = &K[next];

            if (k->status == -2 || k->trusted) {
                next++;
                continue;
            }

            int fd[2];
            CHECK(!pipe(fd));
            pid_t pid = fork();
            CHECK(pid >= 0);

            if (!pid) {
                close(fd[0]);
                alarm(120); /* a kernel that loops forever is a failure too */
                install(k);
                int ok = validate_kernel(k);

                if (!ok) {
                    CHECK(write(fd[1], vwhy, strlen(vwhy)) >= 0);
                }

                _exit(ok ? 0 : 3);
            }

            close(fd[1]);
            pids[next] = pid;
            pipes[next] = fd[0];
            running++;
            next++;
        }

        if (!running) {
            break;
        }

        int st;
        pid_t pid = wait(&st);
        CHECK(pid > 0);

        for (int i = 0; i < NK; i++) {
            if (pids[i] == pid) {
                Kernel *k = &K[i];
                ssize_t got = read(pipes[i], k->why, sizeof k->why - 1);
                k->why[got > 0 ? got : 0] = 0;
                close(pipes[i]);

                if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                    k->status = 1;
                } else {
                    k->status = -1;

                    if (WIFSIGNALED(st)) {
                        snprintf(k->why, sizeof k->why, WTERMSIG(st) == SIGALRM ? "hangs" : "signal %d", WTERMSIG(st));
                    }

                    fprintf(stderr, "INVALID %s: %s\n", k->name, k->why);
                }

                pids[i] = 0;
                running--;
            }
        }
    }

    int ok = 0, bad = 0, skip = 0;

    for (int i = 0; i < NK; i++) {
        ok += K[i].status == 1, bad += K[i].status == -1, skip += K[i].status == -2;
    }

    fprintf(stderr, "validation: %d valid, %d invalid, %d not for this host\n", ok, bad, skip);
    free(pids);
    free(pipes);
}

/* ------------------------------------------------------------------ timing */

typedef struct {
    int prim;
    const char *scenario;
    size_t n, ao, bo;
    char aname[16];
    u8x *s, *d; /* the objects */
    int c;      /* memset value, memchr byte */
    const char *set;
    size_t strcat_len;
} Cell;

static volatile uintptr_t vzero;
static volatile uintptr_t vsink;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

__attribute__((noinline)) static void run(const Kernel *k, const Cell *c, size_t iters, int lat) {
    uintptr_t acc = 0, off = 0, z = lat ? vzero : 0;
    u8x *s = c->s, *d = c->d;
    size_t n = c->n;
#define LOOP(CALL) do { if (!lat) { for (size_t i = 0; i < iters; i++) { acc += (uintptr_t)(CALL); } } \
                        else { for (size_t i = 0; i < iters; i++) { uintptr_t r = (uintptr_t)(CALL); acc += r; off = r & z; } } } while (0)

    switch (k->prim) {
    case P_MEMCPY: case P_MEMMOVE: { f_cpy f = (f_cpy)k->fn; LOOP(f(d + off, s + off, n)); break; }
    case P_MEMSET: { f_set f = (f_set)k->fn; int v = c->c; LOOP(f(d + off, v, n)); break; }
    case P_MEMCMP: { f_cmp f = (f_cmp)k->fn; LOOP((intptr_t)f(s + off, d + off, n)); break; }
    case P_STRLEN: { f_len f = (f_len)k->fn; LOOP(f((char *)s + off)); break; }
    case P_STRCPY: { f_scpy f = (f_scpy)k->fn; LOOP(f((char *)d + off, (char *)s + off)); break; }
    case P_STRCAT: { f_scpy f = (f_scpy)k->fn; size_t m = c->strcat_len; LOOP((d[m + off] = 0, f((char *)d + off, (char *)s + off))); break; }
    case P_STRCMP: { f_scmp f = (f_scmp)k->fn; LOOP((intptr_t)f((char *)s + off, (char *)d + off)); break; }
    case P_STRSPN: case P_STRCSPN: { f_spn f = (f_spn)k->fn; const char *set = c->set; LOOP(f((char *)s + off, set)); break; }
    case P_MEMCHR: { f_chr f = (f_chr)k->fn; int v = c->c; LOOP(f(s + off, v, n)); break; }
    case P_STRNLEN: { f_nlen f = (f_nlen)k->fn; size_t lim = c->c ? n : n + 64; LOOP(f((char *)s + off, lim)); break; }
    }
#undef LOOP
    vsink += acc;
}

static double measure(Kernel *k, const Cell *c, size_t iters, int lat) {
    install(k);
    uint64_t t0 = now();
    run(k, c, iters, lat);
    uint64_t t1 = now();
    return (double)(t1 - t0) / (double)iters;
}

/* The core clock: a chain of dependent adds retires one add per cycle. */
static double clock_ghz(void) {
    uint64_t x = 0, t0 = now();

    for (long i = 0; i < 50000000; i++) {
        __asm__ volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0" : "+r"(x));
    }

    return 2e8 / (double)(now() - t0);
}

static double ghz_start, ghz_end;

/* The core's real clock over a stretch of code: IA32_APERF counts its cycles,
   IA32_MPERF counts at the TSC's rate, both only while it runs; the TSC rate
   times their ratio is the average clock, AVX-512 licenses and turbo in it.
   Needs /dev/cpu/N/msr (root): the lab hosts have it. */
static int msr_fd = -1;
static double tsc_ghz;

static uint64_t rdmsr(unsigned reg) {
    uint64_t v = 0;
    return pread(msr_fd, &v, 8, reg) == 8 ? v : 0;
}

static uint64_t rdtsc(void) {
    unsigned lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return (uint64_t)hi << 32 | lo;
}

static void msr_open(int cpu) {
    char path[64];
    snprintf(path, sizeof path, "/dev/cpu/%d/msr", cpu);
    FILE *f = fopen(path, "r"); /* <fcntl.h> wants the kernel's headers; pread on the stream's descriptor */
    msr_fd = f ? fileno(f) : -1;

    if (msr_fd < 0 || !rdmsr(0xe7)) {
        msr_fd = -1;
        return;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t c0 = rdtsc();

    do {
        clock_gettime(CLOCK_MONOTONIC, &t1);
    } while ((t1.tv_sec - t0.tv_sec) * 1000000000l + (t1.tv_nsec - t0.tv_nsec) < 50000000);

    tsc_ghz = (double)(rdtsc() - c0) / (double)((t1.tv_sec - t0.tv_sec) * 1000000000l + (t1.tv_nsec - t0.tv_nsec));
}

/* --pmu EV,...: the core's counters over one more pass of each trace per
   kernel or table, after the timed passes, per call in the column pmu
   (EV=count;...). perf_event_open and ioctl by their numbers (the kernel's
   headers again), for this thread in user mode. EV: cycles, instructions,
   branches, branch-misses, or rHEX, a raw event of the CPU (Intel: umask << 8
   | event, cmask << 24; r20c4 the taken branches retired, Broadwell to Ice
   Lake). More events than the core has counters take turns, each scaled. */
static int pmu_n, pmu_fd[8];
static const char *pmu_ev[8];

static void pmu_open(char *spec) {
    static const char *hw[] = {"cycles", "instructions", "cache-references", "cache-misses", "branches", "branch-misses"};
    char *sv;

    for (char *e = strtok_r(spec, ",", &sv); e; e = strtok_r(0, ",", &sv)) {
        struct { uint32_t type, size; uint64_t config, period, sample_type, read_format, flags; uint32_t wakeup, bp_type; uint64_t config1; } at = {0};
        at.size = sizeof at; /* PERF_ATTR_SIZE_VER0 */
        at.config = ~0ull;
        at.flags = 1 | 1 << 5 | 1 << 6; /* disabled, exclude_kernel, exclude_hv */
        at.read_format = 1 | 2;          /* the time enabled and running: more events than counters share them */

        for (unsigned i = 0; i < sizeof hw / sizeof *hw; i++) {
            if (!strcmp(e, hw[i])) {
                at.config = i; /* PERF_TYPE_HARDWARE */
            }
        }

        if (e[0] == 'r' && e[1]) {
            at.type = 4; /* PERF_TYPE_RAW */
            at.config = strtoull(e + 1, 0, 16);
        }

        CHECK(at.config != ~0ull && pmu_n < 8);
        long fd = syscall(298, &at, 0, -1, -1, 0);

        if (fd < 0) {
            fprintf(stderr, "kbench: --pmu %s: perf_event_open failed\n", e);
            exit(2);
        }

        pmu_fd[pmu_n] = (int)fd;
        pmu_ev[pmu_n++] = e;
    }
}

static void pmu_start(void) {
    for (int i = 0; i < pmu_n; i++) {
        syscall(16, pmu_fd[i], 0x2403, 0); /* PERF_EVENT_IOC_RESET */
    }

    for (int i = 0; i < pmu_n; i++) {
        syscall(16, pmu_fd[i], 0x2400, 0); /* PERF_EVENT_IOC_ENABLE */
    }
}

static void pmu_stop(char *out, size_t cap, double calls) {
    size_t w = 0;
    out[0] = 0;

    for (int i = 0; i < pmu_n; i++) {
        syscall(16, pmu_fd[i], 0x2401, 0); /* PERF_EVENT_IOC_DISABLE */
    }

    for (int i = 0; i < pmu_n && w < cap; i++) {
        uint64_t v[3] = {0};
        CHECK(read(pmu_fd[i], v, sizeof v) == sizeof v);
        double n = v[2] ? (double)v[0] * (double)v[1] / (double)v[2] : 0; /* the count over the time it ran, scaled to the time enabled */
        w += (size_t)snprintf(out + w, cap - w, "%s%s=%.3f", i ? ";" : "", pmu_ev[i], n / calls);
    }
}

static unsigned long long rng_state = 88172645463325252ull;
static unsigned rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (unsigned)(rng_state >> 11);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int samples = 5;
static double target_ns = 40000;
/* --auto's matrix: a line a cell, the kernels' minima in the order of the primitive's MK line */
static int compact;

/* ns a call in three digits or so: the matrix's figures, short */
static const char *num(double v, char *buf, size_t cap) {
    snprintf(buf, cap, v < 10 ? "%.2f" : v < 100 ? "%.1f" : "%.0f", v);
    return buf;
}

static void time_cell(Kernel **ks, int nk, const Cell *c, const char *regime) {
    int lat = !strcmp(regime, "lat");

    /* calibrate: a batch of about target_ns per kernel, from the last estimate */
    for (int i = 0; i < nk; i++) {
        Kernel *k = ks[i];
        install(k);
        run(k, c, 2, lat);

        if (k->est <= 0) {
            /* a scenario's first cell: the batch from two calls timed, not sized for the fastest call there is (a
               third of a ns: 133 thousand calls, seconds a kernel where the cell is a text of 32 KiB) */
            k->est = measure(k, c, 2, lat);
        }

        for (int tries = 0; tries < 4; tries++) {
            double est = k->est > 0.3 ? k->est : 0.3;
            size_t it = (size_t)(target_ns / est);

            if (it < 2) {
                it = 2;
            }

            if (it > 50000000) {
                it = 50000000;
            }

            double ns = measure(k, c, it, lat);
            k->iters = it;
            double total = ns * (double)it;
            k->est = ns;

            if (total > target_ns / 3 && total < target_ns * 3) {
                break;
            }
        }
    }

    int order[1024];
    CHECK(nk <= 1024 && samples <= 64);

    for (int r = 0; r < samples; r++) {
        for (int i = 0; i < nk; i++) {
            order[i] = i;
        }

        for (int i = nk - 1; i > 0; i--) {
            int j = (int)(rnd() % (unsigned)(i + 1)), t = order[i];
            order[i] = order[j];
            order[j] = t;
        }

        for (int i = 0; i < nk; i++) {
            Kernel *k = ks[order[i]];
            k->s[r] = measure(k, c, k->iters, lat);
        }
    }

    for (int i = 0; i < nk; i++) {
        Kernel *k = ks[i];
        double v[64];
        memcpy(v, k->s, samples * sizeof *v);
        qsort(v, samples, sizeof *v, cmp_double);
        k->est = v[0];

        if (!compact) {
            out("%s,%s,%s,%zu,%s,%s,%.4f,%.4f,%zu,,\n", PN[c->prim], c->scenario, regime, c->n, c->aname, k->name, v[0], v[samples / 2], k->iters);
        }
    }

    if (compact) {
        char line[8192], b[32];
        size_t w = (size_t)snprintf(line, sizeof line, "M,%s,%s,%s,%zu,%s", PN[c->prim], c->scenario, regime, c->n, c->aname);

        for (int i = 0; i < nk && w < sizeof line - 32; i++) {
            w += (size_t)snprintf(line + w, sizeof line - w, ",%s", num(ks[i]->est, b, sizeof b));
        }

        out("%s\n", line);
    }
}

/* ---------------------------------------------------------------- the matrix */

static size_t *sizes;
static int nsizes;
typedef struct { int ao, bo; char name[16]; } Align; /* -1: the object ends at a page end */
static Align al2[64], al1[64];
static int nal2, nal1;
static u8x *bufA, *bufB;
static size_t bufcap;

static size_t place(int off, size_t len) {
    if (off >= 0) {
        return (size_t)off;
    }

    return (4096 - len % 4096) % 4096;
}

static const char *spn_sets[] = {"a", " \t\r\n", "abcdefghijklmnop", "abcdefghijklmnopqrstuvwxyz012345",
                                 "abcdefghijklmnopqrstuvwx", "abcdefghijklmnopqrstuvwxyz0123456789ABCD",
                                 " \t", "abcdefgh", "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXY_-."};
static const char *cspn_sets[] = {",", ",;=\t", "!\"#$%&'()*+,-./:", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
                                  "!\"#$%&'()*+,-./:;<=>?@[\\", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ 0123456",
                                  ",;", ",;=\t :|&", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ 0123456789ABCDEFGHIJKLMNOPQRSTU"};
/* The lengths of a set, the powers of two from 1 to 64: 1..16 (pcmpistri, then the shuffle scan's tables, for a byte
   the compare with it), 32 (a pair of pcmpistrm, then the tables), 64 (the tables built from the string); and 24 and
   40, inside the two paths past pcmpistri's. In the order they were added: the first six are the earlier plans'
   (whose strcspn set_32 was of 33 bytes, a space more: the tables' path, as set_40, and not the pair's). */
static const char *set_names[] = {"set_1", "set_4", "set_16", "set_32", "set_24", "set_40", "set_2", "set_8", "set_64"};
#define NSETS ((int)(sizeof set_names / sizeof *set_names))

static int scenarios(int p, const char **out) {
    switch (p) {
    case P_MEMMOVE: out[0] = "disjoint"; out[1] = "ovl_dst+1"; out[2] = "ovl_dst-1"; out[3] = "ovl_dst+half"; out[4] = "ovl_dst-half"; return 5;
    case P_MEMSET: out[0] = "byte"; out[1] = "zero"; return 2;
    case P_MEMCMP: case P_STRCMP: out[0] = "equal"; out[1] = "diff_first"; out[2] = "diff_last"; return 3;
    case P_STRSPN: case P_STRCSPN: for (int i = 0; i < NSETS; i++) out[i] = set_names[i]; return NSETS;
    case P_MEMCHR: out[0] = "absent"; out[1] = "last"; return 2;
    case P_STRNLEN: out[0] = "nul"; out[1] = "cut"; return 2; /* the NUL at n within the limit; the limit n cutting a longer string */
    default: out[0] = "full"; return 1;
    }
}

static int two_pointer(int p, const char *sc) {
    switch (p) {
    case P_MEMCPY: case P_MEMCMP: case P_STRCPY: case P_STRCAT: case P_STRCMP: return 1;
    case P_MEMMOVE: return !strcmp(sc, "disjoint");
    default: return 0;
    }
}

/* Lay out the cell's objects in the buffers and fill them. */
static void setup(Cell *c, const Align *al) {
    size_t n = c->n;
    int p = c->prim;
    size_t lens = n + 1, lend = n + 1;

    if (p == P_STRCAT) {
        lend = 2 * n + 1;
    }

    if (p == P_MEMCPY || p == P_MEMMOVE || p == P_MEMSET || p == P_MEMCMP || p == P_MEMCHR) {
        lens = lend = n ? n : 1;
    }

    size_t ao = place(al->ao, lens), bo = place(al->bo, lend);
    c->ao = ao;
    c->bo = bo;
    snprintf(c->aname, sizeof c->aname, "%s", al->name);
    u8x *a = bufA + 4096 * 2, *b = bufB + 4096 * 2;
    c->s = a + ao;
    c->d = b + bo;

    switch (p) {
    case P_MEMMOVE:

        if (strcmp(c->scenario, "disjoint")) {
            long delta = !strcmp(c->scenario, "ovl_dst+1") ? 1 : !strcmp(c->scenario, "ovl_dst-1") ? -1
                       : !strcmp(c->scenario, "ovl_dst+half") ? (long)(n / 2 ? n / 2 : 1) : -(long)(n / 2 ? n / 2 : 1);
            c->s = a + ((n / 2 + 4095) & ~(size_t)4095) + ao; /* room for the negative shift */
            c->d = c->s + delta;
        }

        fill_pattern(c->s, n, 1);
        break;
    case P_MEMCPY: fill_pattern(c->s, n, 1); break;
    case P_MEMSET: c->c = !strcmp(c->scenario, "zero") ? 0 : 0x5a; break;
    case P_MEMCMP: case P_STRCMP:
        fill_pattern(c->s, n, 2);
        memcpy(c->d, c->s, n);

        if (p == P_STRCMP) {
            c->s[n] = c->d[n] = 0;
        }

        if (n && !strcmp(c->scenario, "diff_first")) {
            c->d[0] ^= 0x80;
        }

        if (n && !strcmp(c->scenario, "diff_last")) {
            c->d[n - 1] ^= 0x80;
        }

        break;
    case P_STRLEN: case P_STRCPY: fill_pattern(c->s, n, 3); c->s[n] = 0; break;
    case P_STRCAT:
        fill_pattern(c->s, n, 3);
        c->s[n] = 0;
        fill_pattern(c->d, n, 4);
        c->d[n] = 0;
        c->strcat_len = n;
        break;
    case P_STRSPN: case P_STRCSPN: {
        int si = 0;

        while (strcmp(set_names[si], c->scenario)) {
            si++;
        }

        const char *set = p == P_STRSPN ? spn_sets[si] : cspn_sets[si];
        c->set = set;
        size_t sl = strlen(set);

        for (size_t i = 0; i < n; i++) {
            c->s[i] = p == P_STRSPN ? (u8x)set[(i * 7) % sl] : (u8x)('a' + i % 26);
        }

        c->s[n] = p == P_STRSPN ? 'Z' : (u8x)set[0];
        c->s[n + 1] = 0;
        break;
    }

    case P_MEMCHR:
        fill_pattern(c->s, n, 5);
        c->c = 0xfe;

        if (n && !strcmp(c->scenario, "last")) {
            c->s[n - 1] = 0xfe;
        }

        break;
    case P_STRNLEN:
        fill_pattern(c->s, n, 5);
        c->s[n] = 0;
        c->c = !strcmp(c->scenario, "cut"); /* the limit n, else n + 64 */
        break;
    }
}

static int want_prim[P_N];
static int want_mixed, want_libs, no_trace, want_hybrid;
static const char *kfilter, *kexclude;

static int kernel_wanted(const Kernel *k) {
    if (k->status != 1 || !want_prim[k->prim]) {
        return 0;
    }

    if (kexclude) {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", kexclude);
        char *sv;

        for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
            if (strstr(k->name, t)) {
                return 0;
            }
        }
    }

    if (!kfilter) {
        return 1;
    }

    char buf[512];
    snprintf(buf, sizeof buf, "%s", kfilter);
    char *sv;

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
        if (strstr(k->name, t)) {
            return 1;
        }
    }

    return 0;
}

/* ---------------------------------------------------------------- the reach */

/* Which slots' code a call gets to: the table that ran, called through the table, every slot of it a stub that counts
   and jumps on to what the slot held. An entry does a call of up to some length itself and passes a longer one on, a
   kernel passes on to another: a one-slot table differs from the table that ran only where the call gets to that
   slot, and everywhere else the two are one code measured twice, their difference the noise's. Without this that is
   a solver's hand knowledge (fleet.py, works(): no kernel where the first bytes differ); here it is counted. R: for
   a function, a scenario and an alignment of the by-size phases the sizes run (slot *) and the sizes at which a call
   reached each slot (copy, fill: a class of them, the size's). RT: for a trace the records of a pass and the calls
   each slot took, a class of a copy or a fill a slot (copy.12): which classes a program's calls are in. */
#define REACH_STUBS 160
__attribute__((used)) uint64_t kb_reach_count[REACH_STUBS];
__attribute__((used)) void *kb_reach_real[REACH_STUBS];
extern const char kb_reach_stubs[];
__asm__(".pushsection .text\n"
        ".balign 16\n"
        ".globl kb_reach_stubs\n"
        ".hidden kb_reach_stubs\n"
        "kb_reach_stubs:\n"
        ".irp a,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n"
        ".irp b,0,1,2,3,4,5,6,7,8,9\n"
        "incq kb_reach_count+80*\\a+8*\\b(%rip)\n"
        "jmp *kb_reach_real+80*\\a+8*\\b(%rip)\n"
        ".balign 16\n"
        ".endr\n"
        ".endr\n"
        ".popsection\n");
#define REACH_COPY 30 /* the bits of a cell's mask past the slots': some class of a copy, of a fill */
#define REACH_FILL 31

static int reach_probe;                 /* the matrix: R lines for its cells */
static int reach_traces;                /* the traces: RT lines */
static unsigned reach_masks[64][1024];  /* alignment, size -> the slots reached */
static char reach_seen[64][1024];

static void reach_table(struct str_table *t) {
    CHECK(NSLOTS <= REACH_COPY && NPOINTERS <= REACH_STUBS);
    *t = base_config->table;
    through_table(t, base_config->name);

    for (int s = 0; s < NPOINTERS; s++) {
        kb_reach_real[s] = ((void **)t)[s];

        if (kb_reach_real[s]) { /* a class no length has stays null */
            ((void **)t)[s] = (void *)(uintptr_t)(kb_reach_stubs + 16 * s);
        }
    }

    memset(kb_reach_count, 0, sizeof kb_reach_count);
}

static unsigned reach_cell(int p, const Cell *c) {
    static Kernel k;
    memset(&k, 0, sizeof k);
    reach_table(&k.table);
    k.prim = p;
    k.ours = 1;
    k.fn = ((void **)&k.table)[p];
    install(&k);
    run(&k, c, 1, 0);
    unsigned mask = 0;

    for (int s = 0; s < NSLOTS; s++) {
        mask |= kb_reach_count[s] ? 1u << s : 0;
    }

    for (int c = 0; c < STR_CLASSES; c++) {
        mask |= (kb_reach_count[SLOT(copy) + c] ? 1u << REACH_COPY : 0) | (kb_reach_count[SLOT(fill) + c] ? 1u << REACH_FILL : 0);
    }

    return mask;
}

static void reach_lines(int p, const char *scenario, const Align *list, int nal) {
    for (int ai = 0; ai < nal && ai < 64; ai++) {
        for (int s = -1; s <= REACH_FILL; s++) {
            char line[8192];
            size_t w = 0;
            int any = 0;

            if (s >= NSLOTS && s < REACH_COPY) {
                continue;
            }

            for (int si = 0; si < nsizes && si < 1024; si++) {
                if (reach_seen[ai][si] && (s < 0 || reach_masks[ai][si] >> s & 1) && w < sizeof line - 32) {
                    w += (size_t)snprintf(line + w, sizeof line - w, "%s%zu", any++ ? " " : "", sizes[si]);
                }
            }

            if (any) {
                out("R,%s,%s,%s,%s,%s\n", PN[p], scenario, list[ai].name, s < 0 ? "*" : s == REACH_COPY ? "copy" : s == REACH_FILL ? "fill" : SLOTN[s], line);
            }
        }
    }
}

static void reach_trace_line(const char *name, uint64_t count) {
    char line[4096];
    size_t w = 0;

    for (int s = 0; s < NPOINTERS && w < sizeof line - 64; s++) {
        if (!kb_reach_count[s]) {
            continue;
        }

        if (s < NSLOTS) {
            w += (size_t)snprintf(line + w, sizeof line - w, "%s%s=%" PRIu64, w ? ";" : "", SLOTN[s], kb_reach_count[s]);
        } else {
            int fill = s >= SLOT(fill);
            w += (size_t)snprintf(line + w, sizeof line - w, "%s%s.%d=%" PRIu64, w ? ";" : "", fill ? "fill" : "copy", s - (fill ? SLOT(fill) : SLOT(copy)), kb_reach_count[s]);
        }
    }

    out("RT,%s,%" PRIu64 ",%s\n", name, count, w ? line : "");
}

static void matrix(const char *regimes) {
    Kernel **ks = malloc(NK * sizeof *ks);

    for (int p = 0; p < P_N; p++) {
        if (!want_prim[p]) {
            continue;
        }

        int nk = 0;

        for (int i = 0; i < NK; i++) {
            if (K[i].prim == p && kernel_wanted(&K[i])) {
                ks[nk++] = &K[i];
            }
        }

        if (!nk) {
            continue;
        }

        if (compact) {
            char line[16384];
            size_t w = (size_t)snprintf(line, sizeof line, "MK,%s,%d", PN[p], nk);

            for (int i = 0; i < nk && w < sizeof line - 256; i++) {
                w += (size_t)snprintf(line + w, sizeof line - w, ",%s", ks[i]->name);
            }

            out("%s\n", line);
        }

        const char *sc[16];
        int nsc = scenarios(p, sc);
        char rbuf[64];
        snprintf(rbuf, sizeof rbuf, "%s", regimes);
        char *sv;

        for (char *regime = strtok_r(rbuf, ",", &sv); regime; regime = strtok_r(0, ",", &sv)) {
            for (int j = 0; j < nsc; j++) {
                time_t t0 = time(0);

                for (int i = 0; i < nk; i++) {
                    ks[i]->est = 0;
                }

                int two = two_pointer(p, sc[j]);
                int ovl = p == P_MEMMOVE && !two;
                memset(reach_seen, 0, sizeof reach_seen);

                for (int si = 0; si < nsizes; si++) {
                    size_t n = sizes[si];

                    if (2 * n + 3 * 4096 > bufcap) {
                        continue;
                    }

                    const Align *list = two ? al2 : al1;
                    int nal = two ? nal2 : nal1;

                    for (int ai = 0; ai < nal; ai++) {
                        if (ovl && ai >= 3) {
                            break; /* overlap: the first three source offsets */
                        }

                        Cell c = {.prim = p, .scenario = sc[j], .n = n};
                        setup(&c, &list[ai]);
                        time_cell(ks, nk, &c, regime);

                        if (reach_probe && ai < 64 && si < 1024) {
                            reach_masks[ai][si] = reach_cell(p, &c);
                            reach_seen[ai][si] = 1;
                        }
                    }

                    fflush(stdout);
                }

                if (reach_probe) {
                    reach_lines(p, sc[j], two ? al2 : al1, two ? nal2 : nal1);
                }

                fprintf(stderr, "%s %s %s: %d kernels, %ld s\n", PN[p], sc[j], regime, nk, (long)(time(0) - t0));
            }
        }
    }

    free(ks);
}

/* -------------------------------------------------------------- the traces */

typedef WRec Rec; /* workload.h: {u8 op, pad[3]; u32 n; u64 a, b} */
/* W_MEMCPY_DST: a memcpy with both objects in dst (pizdos.py trace: a program's
   memory is one), as W_MEMMOVE_OVL is a memmove's. From W_BCMP on derived.c's
   functions (workload.py OPS, the same order), in the mixed trace and their own
   traces, run by whole tables only (tables_trace): strncat, strlcat and memmem
   pack two lengths into n (the limit or the needle's in the high half); strsep,
   strtok and strtok_r write a NUL over the delimiter, which the stand puts back
   before each call (dst[a + n] = the set's byte), as it re-terminates strcat's
   destination. */
enum { W_MEMCPY, W_MEMMOVE, W_MEMMOVE_OVL, W_MEMSET, W_MEMCMP, W_STRLEN, W_STRCPY, W_STRCAT, W_STRCMP, W_STRSPN, W_STRCSPN, W_MEMCHR, W_MEMCPY_DST,
       W_BCMP, W_BCOPY, W_BZERO, W_MEMPCPY, W_STRNLEN, W_STRNCAT, W_STRLCPY, W_STRLCAT, W_STRPBRK, W_STRSEP, W_STRTOK, W_STRTOK_R, W_MEMMEM, W_STRSTR };

static inline __attribute__((always_inline)) uint64_t trace_body(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    uint64_t sum = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];

        switch (q->op) {
        case W_MEMCPY: case W_MEMMOVE: sum += (uintptr_t)((f_cpy)k->fn)(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMMOVE_OVL: case W_MEMCPY_DST: sum += (uintptr_t)((f_cpy)k->fn)(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMSET: sum += (uintptr_t)((f_set)k->fn)(dst + q->b, (int)q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMCMP: sum += (uint64_t)(sgn(((f_cmp)k->fn)(src + q->a, src + q->b, q->n)) + 1); break;
        case W_STRLEN: sum += ((f_len)k->fn)((const char *)src + q->a); break;
        case W_STRCPY: sum += (uintptr_t)((f_scpy)k->fn)((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b); break;
        case W_STRCAT: dst[q->b + q->n] = 0; sum += (uintptr_t)((f_scpy)k->fn)((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b); break;
        case W_STRCMP: sum += (uint64_t)(sgn(((f_scmp)k->fn)((const char *)src + q->a, (const char *)src + q->b)) + 1); break;
        case W_STRSPN: case W_STRCSPN: sum += ((f_spn)k->fn)((const char *)src + q->a, (const char *)src + q->b); break;
        case W_MEMCHR: { const u8x *r = ((f_chr)k->fn)(src + q->a, (int)q->b, q->n); sum += r ? (uint64_t)(r - (src + q->a)) : q->n; break; }
        case W_STRNLEN: sum += ((f_nlen)k->fn)((const char *)src + q->a, q->n); break;
        }
    }

    return sum;
}

/* Whole tables on the mixed trace: every function in the workload's
   proportions, as a program calls them. A clock license one function takes
   (AVX-512 on Skylake-SP) slows the others too, which the per-function
   traces cannot show. A table: each configuration of ours the host runs,
   glibc as its IFUNCs chose, and --table NAME=CONFIG:SLOT=FN,... */
typedef struct {
    char name[128]; /* ours/CONFIG.t+SLOT=FN: a configuration's name is its kinds' facts */
    struct str_table t; /* public slots only for the other libraries; a null one: the library has no such function */
    void *d[D_N];       /* derived.c's functions: ours through the table, a library's own; null: it has none */
    int ours;
    struct str_table *tgt; /* as Kernel's */
    const void *base;      /* the base revision's table, installed as its bytes: a table of it whole (t its public slots alone), or
                              --hybrid's, the base revision's configuration beside ours (its functions call through it) */
    int whole;             /* the table is the base revision's: nothing of ours installed */
    int params;                   /* ours with a threshold another than the host's: pv while it runs */
    struct str_params pv;
    int on; /* runs the current trace: has every function it calls */
    double s[64], ghz[64];
    size_t iters;
    uint64_t sum;
} Table;

static Table tables[64];

static void table_install(const Table *x) {
    if (!x->whole) {
        *(x->tgt ? x->tgt : &str_table) = x->t;
    }

    if (x->ours && !x->tgt && !x->whole) {
        str_params = x->params ? x->pv : host_params;
    }

    if (x->base) {
        memcpy(kl_base_table, x->base, kl_base_table_bytes);
    }
}

static int ntables;
static const char *table_specs[16];
static int ntable_specs;

/* --libs: whole libraries on the workload (the stand bench.c --workload had):
   each library's own function for every primitive, as its dispatch or alias
   resolves it here (FreeBSD's names are the variants its archlevel picks, LLVM
   libc the build for the host's level, asmlib its dispatchers); a function it
   lacks, or one validation rejected, leaves the traces calling it out. noop,
   functions that return at once, measures the stand's own cost per call: the
   summary subtracts it. */
static void *noop_cpy(void *d, const void *s, size_t n) {
    (void)s;
    (void)n;
    return d;
}

static void *noop_set(void *d, int c, size_t n) {
    (void)c;
    (void)n;
    return d;
}

static int noop_cmp(const void *a, const void *b, size_t n) {
    (void)a;
    (void)b;
    (void)n;
    return 0;
}

static size_t noop_len(const char *s) {
    (void)s;
    return 0;
}

static char *noop_scpy(char *d, const char *s) {
    (void)s;
    return d;
}

static int noop_scmp(const char *a, const char *b) {
    (void)a;
    (void)b;
    return 0;
}

static size_t noop_spn(const char *s, const char *set) {
    (void)s;
    (void)set;
    return 0;
}

static void *noop_chr(const void *s, int c, size_t n) {
    (void)s;
    (void)c;
    (void)n;
    return 0;
}

static void noop_bcopy(const void *s, void *d, size_t n) {
    (void)s;
    (void)d;
    (void)n;
}

static void noop_bzero(void *d, size_t n) {
    (void)d;
    (void)n;
}

static size_t noop_nlen(const char *s, size_t n) {
    (void)s;
    (void)n;
    return 0;
}

static char *noop_ncat(char *d, const char *s, size_t n) {
    (void)s;
    (void)n;
    return d;
}

static size_t noop_lcpy(char *d, const char *s, size_t n) {
    (void)d;
    (void)s;
    (void)n;
    return 0;
}

static char *noop_pbrk(const char *s, const char *set) {
    (void)s;
    (void)set;
    return 0;
}

static char *noop_sep(char **sp, const char *set) {
    (void)set;
    return *sp;
}

static char *noop_tok(char *s, const char *set) {
    (void)set;
    return s;
}

static char *noop_tok_r(char *s, const char *set, char **last) {
    (void)set;
    (void)last;
    return s;
}

static void *noop_memmem(const void *h, size_t hl, const void *n, size_t nl) {
    (void)h;
    (void)hl;
    (void)n;
    (void)nl;
    return 0;
}

/* A library's derived function by its prefixed name (FreeBSD's __strlcpy, __strtok_r too). */
static void *lib_derived(const char *prefix, int d) {
    char want[2][96];
    snprintf(want[0], sizeof want[0], "%s%s", prefix, DN[d]);
    snprintf(want[1], sizeof want[1], "%s__%s", prefix, DN[d]);

    for (unsigned i = 0; i < kl_nderived; i++) {
        if (kl_derived[i].fn == d && (!strcmp(kl_derived[i].name, want[0]) || !strcmp(kl_derived[i].name, want[1]))) {
            return kl_derived[i].addr;
        }
    }

    return 0;
}

/* Ours (str_*, through str_table) or the base revision's (base_str_*, through its table). */
static void derived_of(const char *origin, void *out[D_N]) {
    for (int d = 0; d < D_N; d++) {
        out[d] = 0;

        for (unsigned i = 0; i < kl_nderived; i++) {
            if (kl_derived[i].fn == d && !strcmp(kl_derived[i].origin, origin)) {
                out[d] = kl_derived[i].addr;
            }
        }
    }
}

/* A library's public function by its prefixed name, if it runs here; *absent
   set when the library has the function and it does not (the host lacks its
   instructions, or it failed validation) */
static void *lib_fn(const char *prefix, int p, int *absent) {
    char want[2][96];
    snprintf(want[0], sizeof want[0], "%s%s", prefix, PN[p]);
    snprintf(want[1], sizeof want[1], "%s__%s", prefix, PN[p]); /* FreeBSD's __strcspn, __memchr */

    for (unsigned i = 0; i < kl_ndefs; i++) {
        if (kl_defs[i].prim == p && (!strcmp(kl_defs[i].name, want[0]) || !strcmp(kl_defs[i].name, want[1]))) {
            for (int j = 0; j < NK; j++) {
                if (K[j].prim == p && K[j].fn == kl_defs[i].fn) {
                    if (K[j].status == 1) {
                        return kl_defs[i].fn;
                    }

                    *absent = 1;
                    return 0;
                }
            }
        }
    }

    return 0;
}

static void library(const char *name, const char *prefix, int noop) {
    Table *x = &tables[ntables++];
    snprintf(x->name, sizeof x->name, "%s", name);

    if (noop) {
        void *const f[] = {(void *)noop_cpy, (void *)noop_cpy, (void *)noop_set, (void *)noop_cmp, (void *)noop_len, (void *)noop_scpy,
                           (void *)noop_scpy, (void *)noop_scmp, (void *)noop_spn, (void *)noop_spn, (void *)noop_chr, (void *)noop_nlen};
        void *const g[D_N] = {(void *)noop_cmp, (void *)noop_bcopy, (void *)noop_bzero, (void *)noop_cpy, (void *)noop_ncat,
                              (void *)noop_lcpy, (void *)noop_lcpy, (void *)noop_pbrk, (void *)noop_sep, (void *)noop_tok, (void *)noop_tok_r,
                              (void *)noop_memmem, (void *)noop_pbrk};
        memcpy(&x->t, f, sizeof f);
        memcpy(x->d, g, sizeof g);
        return;
    }

    int absent = 0;

    for (int p = 0; p < P_N; p++) {
        ((void **)&x->t)[p] = lib_fn(prefix, p, &absent);
    }

    /* its derived functions call its public ones directly, not through the
       slots: FreeBSD's strpbrk, strsep and strtok its strcspn and strspn, the
       SSE4.2 variants (a Core 2 took SIGILL in strpbrk's trace), LLVM's v2 its
       own; with one of those not running here, none of them */

    for (int d = 0; d < D_N; d++) {
        x->d[d] = absent ? 0 : lib_derived(prefix, d);
    }
}

static void build_tables(void) {
    for (unsigned c = 0; c < str_nconfigs; c++) {
        unsigned n = str_configs[c].needs;
        unsigned needs = (n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0);

        if (needs & ~host) {
            continue;
        }

        Table *x = &tables[ntables++];
        snprintf(x->name, sizeof x->name, "ours/%s", str_configs[c].name);
        x->t = str_configs[c].table;
        x->ours = 1;
        derived_of("ours", x->d);
    }

    for (unsigned c = 0; c < base_nconfigs(); c++) {
        unsigned n = base_cfg(c)->needs;

        if (((n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0)) & ~host) {
            continue;
        }

        Table *x = &tables[ntables++];
        snprintf(x->name, sizeof x->name, "base/%s", base_cfg(c)->name);
        memcpy(&x->t, &base_cfg(c)->table, P_N * sizeof(void *)); /* its public slots: the calls; the rest of it is its own struct */
        x->ours = 1;
        x->base = &base_cfg(c)->table;
        x->whole = 1;
        derived_of("base", x->d);

        /* --hybrid: the host's configuration of ours with one public function the
           base revision's, for each: which of them a difference of the two on
           the mixed trace comes from */

        for (int p = 0; want_hybrid && strcmp(base_cfg(c)->name, base_config->name) == 0 && p < P_N; p++) {
            Table *h = &tables[ntables++];
            CHECK(ntables <= (int)(sizeof tables / sizeof *tables));
            snprintf(h->name, sizeof h->name, "hyb/%s", PN[p]);
            h->t = base_config->table;
            ((void **)&h->t)[p] = ((void *const *)&base_cfg(c)->table)[p];
            h->ours = 1;
            h->base = &base_cfg(c)->table;
            derived_of("ours", h->d);
        }
    }

    Table *g = &tables[ntables++];
    snprintf(g->name, sizeof g->name, "glibc/dispatch");
    void *pub[P_N], *der[D_N];

    for (int p = 0; p < P_N; p++) {
        pub[p] = resolved_glibc(kl_glibc_entries[p]);
    }

    for (int d = 0; d < D_N; d++) {
        der[d] = resolved_glibc(kl_glibc_entries[P_N + d]);
    }

    memcpy(&g->t, pub, sizeof pub);
    memcpy(g->d, der, sizeof der);

    /* --hybrid: the host's configuration of ours with one public function
       glibc's, for each: which of ours lose to glibc's in the mix */

    for (int p = 0; want_hybrid && p < P_N; p++) {
        Table *h = &tables[ntables++];
        CHECK(ntables <= (int)(sizeof tables / sizeof *tables));
        snprintf(h->name, sizeof h->name, "hybg/%s", PN[p]);
        h->t = base_config->table;
        ((void **)&h->t)[p] = pub[p];
        h->ours = 1;
        derived_of("ours", h->d);
    }

    if (want_libs) {
        library("freebsd", "fbsd_", 0);
        library("musl", "musl_", 0);
        library("llvm", host & F_AVX512 ? "llvm_v4_" : host & F_AVX2 ? "llvm_v3_" : "llvm_v2_", 0);
        library("asmlib", "asm_A_", 0);
        library("noop", 0, 1);
    }

    for (int i = 0; i < ntable_specs; i++) {
        char buf[512], *sv;
        snprintf(buf, sizeof buf, "%s", table_specs[i]);
        char *eq = strchr(buf, '='), *colon = eq ? strchr(eq, ':') : 0;
        CHECK(eq && colon); /* NAME=CONFIG:SLOT=FN,... */
        *eq = *colon = 0;
        Table *x = &tables[ntables++];
        snprintf(x->name, sizeof x->name, "ours/%s", buf);
        x->ours = 1;
        derived_of("ours", x->d);
        int found = 0;

        for (unsigned c = 0; c < str_nconfigs; c++) {
            if (!strcmp(str_configs[c].name, eq + 1)) {
                x->t = str_configs[c].table;
                found = 1;
            }
        }

        CHECK(found);
        /* through the table, as ours/CONFIG.t: a kernel slot replaced in the
           configuration's own copies would not be reached (they call their
           kernels directly); NAME=CONFIG: with nothing replaced is the
           reference with the same calls */
        through_table(&x->t, eq + 1);

        for (char *a = strtok_r(colon + 1, ",", &sv); a; a = strtok_r(0, ",", &sv)) {
            char *e = strchr(a, '=');
            CHECK(e);
            *e = 0;
            int slot = -1, done = 0;

            for (int s = 0; s < NSLOTS; s++) {
                if (!strcmp(SLOTN[s], a)) {
                    slot = s;
                }
            }

            CHECK(slot >= 0);

            for (unsigned j = 0; j < kl_nslots; j++) {
                if (kl_slots[j].slot == slot && !strcmp(kl_slots[j].name, e + 1)) {
                    ((void **)&x->t)[slot] = kl_slots[j].fn;
                    done = 1;
                }
            }

            /* a public slot: any kernel of the primitive (dev/lab/kernels, the
               other libraries), by its symbol */

            for (unsigned j = 0; !done && slot < P_N && j < kl_ndefs; j++) {
                if (kl_defs[j].prim == slot && !strcmp(kl_defs[j].name, e + 1)) {
                    ((void **)&x->t)[slot] = kl_defs[j].fn;
                    done = 1;
                }
            }

            if (!done) {
                fprintf(stderr, "kbench: --table: no %s implementation %s\n", a, e + 1);
                exit(2);
            }
        }
    }
}

static inline __attribute__((always_inline)) uint64_t mixed_body(const struct str_table *t, void *const *d, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    uint64_t sum = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];

        switch (q->op) {
        case W_MEMCPY: sum += (uintptr_t)t->memcpy(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMMOVE: sum += (uintptr_t)t->memmove(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMMOVE_OVL: sum += (uintptr_t)t->memmove(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMCPY_DST: sum += (uintptr_t)t->memcpy(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMSET: sum += (uintptr_t)t->memset(dst + q->b, (int)q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_MEMCMP: sum += (uint64_t)(sgn(t->memcmp(src + q->a, src + q->b, q->n)) + 1); break;
        case W_STRLEN: sum += t->strlen((const char *)src + q->a); break;
        case W_STRCPY: sum += (uintptr_t)t->strcpy((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b); break;
        case W_STRCAT: dst[q->b + q->n] = 0; sum += (uintptr_t)t->strcat((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b); break;
        case W_STRCMP: sum += (uint64_t)(sgn(t->strcmp((const char *)src + q->a, (const char *)src + q->b)) + 1); break;
        case W_STRSPN: sum += t->strspn((const char *)src + q->a, (const char *)src + q->b); break;
        case W_STRCSPN: sum += t->strcspn((const char *)src + q->a, (const char *)src + q->b); break;
        case W_MEMCHR: { const u8x *r = (t->memchr)(src + q->a, (int)q->b, q->n); /* glibc's string.h has a memchr macro */ sum += r ? (uint64_t)(r - (src + q->a)) : q->n; break; }
        case W_BCMP: sum += (uint64_t)(((f_cmp)d[D_BCMP])(src + q->a, src + q->b, q->n) != 0); break;
        case W_BCOPY: ((f_bcopy)d[D_BCOPY])(src + q->a, dst + q->b, q->n); sum += q->n; break;
        case W_BZERO: ((f_bzero)d[D_BZERO])(dst + q->b, q->n); sum += q->n; break;
        case W_MEMPCPY: sum += (uintptr_t)((f_cpy)d[D_MEMPCPY])(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b); break;
        case W_STRNLEN: sum += t->strnlen((const char *)src + q->a, q->n); break;
        case W_STRNCAT: dst[q->b + (q->n & 0xffff)] = 0; sum += (uintptr_t)((f_ncat)d[D_STRNCAT])((char *)dst + q->b, (const char *)src + q->a, q->n >> 16) - (uintptr_t)(dst + q->b); break;
        case W_STRLCPY: sum += ((f_lcpy)d[D_STRLCPY])((char *)dst + q->b, (const char *)src + q->a, q->n); break;
        case W_STRLCAT: dst[q->b + (q->n & 0xffff)] = 0; sum += ((f_lcpy)d[D_STRLCAT])((char *)dst + q->b, (const char *)src + q->a, q->n >> 16); break;
        case W_STRPBRK: { const char *r = ((f_pbrk)d[D_STRPBRK])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        case W_STRSEP: { char *p = (char *)dst + q->a; dst[q->a + q->n] = src[q->b]; char *r = ((f_sep)d[D_STRSEP])(&p, (const char *)src + q->b); sum += p ? (uint64_t)(p - r) : 0; break; }
        case W_STRTOK: { dst[q->a + q->n] = src[q->b]; char *r = ((f_tok)d[D_STRTOK])((char *)dst + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; break; }
        case W_STRTOK_R: { char *last; dst[q->a + q->n] = src[q->b]; char *r = ((f_tok_r)d[D_STRTOK_R])((char *)dst + q->a, (const char *)src + q->b, &last); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; break; }
        case W_MEMMEM: { const u8x *r = ((f_memmem)d[D_MEMMEM])(src + q->a, q->n & 0xffff, src + q->b, q->n >> 16); sum += r ? (uint64_t)(r - (src + q->a)) : q->n & 0xffff; break; }
        case W_STRSTR: { const char *r = ((f_pbrk)d[D_STRSTR])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        }
    }

    return sum;
}

/* The stand: the loops over a trace, four copies 64-aligned with 0, 16, 32 or
   48 bytes of nops (run once a replay) before the loop, --stand K picks one.
   The loop's place against the 32- and 64-byte boundaries is the stand's own
   share of a measurement: its compare-and-branch pairs and the indirect call
   are cut by a 32-byte boundary or not (Skylake's JCC erratum: such a branch
   is not kept in the decoded-uop cache), and its uops share the frontend with
   the function's. */
#define STAND(K)                                                                                                                                    \
    __attribute__((noinline, aligned(64))) static uint64_t trace_run_##K(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {  \
        __asm__ volatile(".skip " #K " * 16, 0x90");                                                                                            \
        return trace_body(k, recs, count, src, dst);                                                                                            \
    }                                                                                                                                           \
    __attribute__((noinline, aligned(64))) static uint64_t mixed_run_##K(const struct str_table *t, void *const *d, const Rec *recs,              \
                                                                       uint64_t count, u8x *src, u8x *dst) {                                     \
        __asm__ volatile(".skip " #K " * 16, 0x90");                                                                                            \
        return mixed_body(t, d, recs, count, src, dst);                                                                                         \
    }

STAND(0)
STAND(1)
STAND(2)
STAND(3)

static int stand;
static uint64_t (*const trace_runs[])(const Kernel *, const Rec *, uint64_t, u8x *, u8x *) = {trace_run_0, trace_run_1, trace_run_2, trace_run_3};
static uint64_t (*const mixed_runs[])(const struct str_table *, void *const *, const Rec *, uint64_t, u8x *, u8x *) = {mixed_run_0, mixed_run_1, mixed_run_2, mixed_run_3};

static uint64_t trace_run(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    return trace_runs[stand](k, recs, count, src, dst);
}

static uint64_t mixed_run(const Table *x, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    return mixed_runs[stand](&x->t, x->d, recs, count, src, dst);
}

/* The functions a record calls: a public slot of a table, or P_N + a derived one. */
static int rec_slot(int op) {
    static const int slot[] = {[W_MEMCPY] = P_MEMCPY, [W_MEMMOVE] = P_MEMMOVE, [W_MEMMOVE_OVL] = P_MEMMOVE, [W_MEMSET] = P_MEMSET, [W_MEMCMP] = P_MEMCMP,
                               [W_STRLEN] = P_STRLEN, [W_STRCPY] = P_STRCPY, [W_STRCAT] = P_STRCAT, [W_STRCMP] = P_STRCMP, [W_STRSPN] = P_STRSPN,
                               [W_STRCSPN] = P_STRCSPN, [W_MEMCHR] = P_MEMCHR, [W_MEMCPY_DST] = P_MEMCPY, [W_BCMP] = P_N + D_BCMP,
                               [W_BCOPY] = P_N + D_BCOPY, [W_BZERO] = P_N + D_BZERO, [W_MEMPCPY] = P_N + D_MEMPCPY, [W_STRNLEN] = P_STRNLEN,
                               [W_STRNCAT] = P_N + D_STRNCAT, [W_STRLCPY] = P_N + D_STRLCPY, [W_STRLCAT] = P_N + D_STRLCAT, [W_STRPBRK] = P_N + D_STRPBRK,
                               [W_STRSEP] = P_N + D_STRSEP, [W_STRTOK] = P_N + D_STRTOK, [W_STRTOK_R] = P_N + D_STRTOK_R, [W_MEMMEM] = P_N + D_MEMMEM,
                               [W_STRSTR] = P_N + D_STRSTR};
    return slot[op];
}

/* Has the table a function for every call of the trace? */
static int table_runs(const Table *x, uint64_t used) {
    for (int p = 0; p < P_N; p++) {
        if ((used >> p & 1) && !((void *const *)&x->t)[p]) {
            return 0;
        }
    }

    for (int d = 0; d < D_N; d++) {
        if ((used >> (P_N + d) & 1) && !x->d[d]) {
            return 0;
        }
    }

    return 1;
}

static void tables_trace(const char *name, const Rec *recs, uint64_t count, u8x *src, u8x *dst, const u8x *image, size_t dsz, int passes) {
    time_t t0 = time(0);
    uint64_t used = 0;
    int ref = -1, non = 0;

    for (uint64_t i = 0; i < count; i++) {
        used |= 1ull << rec_slot(recs[i].op);
    }

    if (reach_traces && !strcmp(name, "mixed")) { /* the mix's: derived.c's functions through the table too */
        static Table rx;
        memset(&rx, 0, sizeof rx);
        reach_table(&rx.t);
        rx.ours = 1;
        derived_of("ours", rx.d);
        table_install(&rx);
        memcpy(dst, image, dsz);
        vsink += mixed_run(&rx, recs, count, src, dst);
        reach_trace_line(name, count);
    }

    for (int i = 0; i < ntables; i++) {
        Table *x = &tables[i];
        x->on = table_runs(x, used);

        if (!x->on) {
            continue;
        }

        non++;

        if (x->ours) {
            table_install(x);
        }

        memcpy(dst, image, dsz);
        uint64_t a = now();
        x->sum = mixed_run(x, recs, count, src, dst);
        double est = (double)(now() - a) / (double)count;
        x->iters = est * count > 1e7 ? 1 : (size_t)(1e7 / (est * count)) + 1;

        if (!strcmp(x->name, "glibc/dispatch")) {
            ref = i;
        }
    }

    for (int i = 0; i < ntables; i++) {
        if (tables[i].on && ref >= 0 && strcmp(tables[i].name, "noop") && tables[i].sum != tables[ref].sum) {
            fprintf(stderr, "TABLES %s: %s checksum %" PRIu64 " != glibc %" PRIu64 "\n", name, tables[i].name, tables[i].sum, tables[ref].sum);
        }
    }

    int order[64], np = passes < 63 ? passes : 63;

    for (int r = 0; r < np; r++) {
        for (int i = 0; i < ntables; i++) {
            order[i] = i;
        }

        for (int i = ntables - 1; i > 0; i--) {
            int j = (int)(rnd() % (unsigned)(i + 1)), x = order[i];
            order[i] = order[j];
            order[j] = x;
        }

        for (int i = 0; i < ntables; i++) {
            Table *x = &tables[order[i]];

            if (!x->on) {
                continue;
            }

            if (x->ours) {
                table_install(x);
            }

            memcpy(dst, image, dsz);
            uint64_t a = now(), ap = msr_fd >= 0 ? rdmsr(0xe8) : 0, mp = msr_fd >= 0 ? rdmsr(0xe7) : 0;

            for (size_t it = 0; it < x->iters; it++) {
                vsink += mixed_run(x, recs, count, src, dst);
            }

            uint64_t b = now();
            x->s[r] = (double)(b - a) / (double)(count * x->iters);
            x->ghz[r] = msr_fd >= 0 ? tsc_ghz * (double)(rdmsr(0xe8) - ap) / (double)(rdmsr(0xe7) - mp + 1) : 0;
        }
    }

    for (int i = 0; i < ntables; i++) {
        if (!tables[i].on) {
            continue;
        }

        double v[64], g[64];
        memcpy(v, tables[i].s, np * sizeof *v);
        memcpy(g, tables[i].ghz, np * sizeof *g);
        qsort(v, np, sizeof *v, cmp_double);
        qsort(g, np, sizeof *g, cmp_double);
        char pm[256] = "";

        if (pmu_n) {
            Table *x = &tables[i];

            if (x->ours) {
                table_install(x);
            }

            memcpy(dst, image, dsz);
            pmu_start();

            for (size_t it = 0; it < x->iters; it++) {
                vsink += mixed_run(x, recs, count, src, dst);
            }

            pmu_stop(pm, sizeof pm, (double)(count * x->iters));
        }

        out("lib,trace:%s,trace,%" PRIu64 ",-,%s,%.4f,%.4f,%zu,%.3f,%s\n", name, count, tables[i].name, v[0], v[np / 2], tables[i].iters, g[np / 2], pm);
    }

    fflush(stdout);
    fprintf(stderr, "trace %s: %d tables, %ld s\n", name, non, (long)(time(0) - t0));
}

/* --traces: the traces to run, by name (default every one); --tables-only: of each, the
   whole tables alone (--auto's tuned table on the mixed trace) */
static const char *tfilter;
static int tables_only;

static int trace_wanted(const char *name) {
    if (!tfilter) {
        return 1;
    }

    char buf[1024], *sv;
    snprintf(buf, sizeof buf, "%s", tfilter);

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
        if (!strcmp(t, name)) {
            return 1;
        }
    }

    return 0;
}

/* The primitive a trace calls, by its name: NAME, or NAME/... for a part of
   NAME's trace (split.py's buckets of sizes). */
static int trace_prim(const char *full) {
    char name[64];
    snprintf(name, sizeof name, "%s", full);
    char *slash = strchr(name, '/');

    if (slash) {
        *slash = 0;
    }

    static const struct { const char *t; int p; } map[] = {{"memcpy", P_MEMCPY}, {"memmove", P_MEMMOVE}, {"memset", P_MEMSET}, {"memcmp", P_MEMCMP},
        {"strlen", P_STRLEN}, {"strcpy", P_STRCPY}, {"strcat", P_STRCAT}, {"strcmp", P_STRCMP}, {"strspn", P_STRSPN}, {"strcspn", P_STRCSPN},
        {"memchr", P_MEMCHR}, {"strnlen", P_STRNLEN}, {"strspn_long", P_STRSPN}, {"strcspn_long", P_STRCSPN}};

    for (size_t i = 0; i < sizeof map / sizeof *map; i++) {
        if (!strcmp(map[i].t, name)) {
            return map[i].p;
        }
    }

    return -1;
}

/* The end of what a trace's records write in dst, or read there (an
   overlapping memmove's source), rounded up to a line. */
static size_t written(const Rec *recs, uint64_t count, size_t dsz) {
    size_t end = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];
        size_t e = 0;

        switch (q->op) {
        case W_MEMCPY: case W_MEMMOVE: case W_MEMSET: e = q->b + q->n; break;
        case W_MEMMOVE_OVL: case W_MEMCPY_DST: e = (q->a > q->b ? q->a : q->b) + q->n; break;
        case W_STRCPY: case W_STRCAT: e = dsz; break; /* their lengths are in the bytes */
        }

        if (e > end) {
            end = e;
        }
    }

    end = (end + 63) & ~(size_t)63;
    return end < dsz ? end : dsz;
}

/* A workload file (workload.py's format, version 1 to 3: the pools, then the traces) into
   memory; *zero for version 2 (pizdos.py trace, bigfill.py): the pools zeros, not in the
   file, a run resetting only what its trace writes. */
static void load_workload(const char *path, Workload *w, int *zero) {
    FILE *f = fopen(path, "rb");
    CHECK(f);
    char magic[4];
    uint32_t version, ntraces;
    memset(w, 0, sizeof *w);
    CHECK(fread(magic, 1, 4, f) == 4 && !memcmp(magic, "STRW", 4));
    CHECK(fread(&version, 4, 1, f) == 1 && fread(&w->src_size, 8, 1, f) == 1 && fread(&w->dst_size, 8, 1, f) == 1 && fread(&ntraces, 4, 1, f) == 1 &&
          version >= 1 && version <= 3 && ntraces <= sizeof w->traces / sizeof *w->traces);

    /* version 3: each pool continues in zeros, not in the file (the workload's tail of large blocks) */
    if (version == 3) {
        CHECK(fread(&w->src_zeros, 8, 1, f) == 1 && fread(&w->dst_zeros, 8, 1, f) == 1);
    }

    *zero = version == 2;
    CHECK((w->src = calloc(1, w->src_size + 1)) && (w->dst = calloc(1, w->dst_size + 1)));

    if (version != 2) {
        CHECK(fread(w->src, 1, w->src_size, f) == w->src_size && fread(w->dst, 1, w->dst_size, f) == w->dst_size);
    }

    for (uint32_t t = 0; t < ntraces; t++) {
        WTrace *x = &w->traces[w->ntraces++];
        uint32_t nl;
        CHECK(fread(&nl, 4, 1, f) == 1 && nl < sizeof x->name && fread(x->name, 1, nl, f) == nl);
        x->name[nl] = 0;
        CHECK(fread(&x->count, 8, 1, f) == 1);
        x->recs = malloc(x->count * sizeof *x->recs + 1);
        CHECK(x->recs && fread(x->recs, sizeof *x->recs, x->count, f) == x->count);
    }

    fclose(f);
}

static void traces(const Workload *w, int zero, int passes) {
    uint64_t ssz = w->src_size, dsz = w->dst_size;
    u8x *src, *dst, *image;
    CHECK(!posix_memalign((void **)&src, 4096, ssz + w->src_zeros) && !posix_memalign((void **)&dst, 4096, dsz + w->dst_zeros) &&
          !posix_memalign((void **)&image, 4096, dsz + w->dst_zeros));
    memcpy(src, w->src, ssz);
    memcpy(image, w->dst, dsz);
    memset(src + ssz, 0, w->src_zeros);
    memset(image + dsz, 0, w->dst_zeros);
    ssz += w->src_zeros;
    dsz += w->dst_zeros;

    Kernel **ks = malloc(NK * sizeof *ks);

    for (int t = 0; t < w->ntraces; t++) {
        const char *name = w->traces[t].name;
        uint64_t count = w->traces[t].count;
        const Rec *recs = w->traces[t].recs;
        int p = trace_prim(name);
        size_t reset = !zero ? dsz : written(recs, count, dsz);

        if (!trace_wanted(name)) {
            continue;
        }

        if (count && (want_libs || (want_mixed && !strcmp(name, "mixed")))) {
            tables_trace(name, recs, count, src, dst, image, reset, passes);
        }

        if (p < 0 || !want_prim[p] || !count || tables_only) {
            continue;
        }

        int nk = 0;

        for (int i = 0; i < NK; i++) {
            if (K[i].prim == p && kernel_wanted(&K[i])) {
                ks[nk++] = &K[i];
            }
        }

        if (reach_traces) { /* the calls each slot takes in a pass, the table that ran through the table */
            static Kernel rk;
            memset(&rk, 0, sizeof rk);
            reach_table(&rk.table);
            rk.prim = p;
            rk.ours = 1;
            rk.fn = ((void **)&rk.table)[p];
            install(&rk);
            memcpy(dst, image, reset);
            vsink += trace_run(&rk, recs, count, src, dst);
            reach_trace_line(name, count);
        }

        /* the reference checksum: glibc's dispatched implementation */
        uint64_t want = 0;
        int have_want = 0;
        time_t t0 = time(0);

        for (int i = 0; i < nk; i++) {
            Kernel *k = ks[i];
            install(k);
            memcpy(dst, image, reset);
            uint64_t a = now(), sum = trace_run(k, recs, count, src, dst), b = now();
            k->est = (double)(b - a) / (double)count;
            k->iters = k->est * count > 1e7 ? 1 : (size_t)(1e7 / (k->est * count)) + 1; /* about 10 ms a pass */

            if (!have_want && !strcmp(k->origin, "glibc")) {
                want = sum, have_want = 1;
            }

            k->sum = sum;
        }

        for (int i = 0; i < nk; i++) {
            if (have_want && ks[i]->sum != want) {
                fprintf(stderr, "TRACE %s: %s checksum %" PRIu64 " != glibc %" PRIu64 "\n", name, ks[i]->name, ks[i]->sum, want);
            }
        }

        int order[1024];

        for (int r = 0; r < passes && r < 63; r++) {
            for (int i = 0; i < nk; i++) {
                order[i] = i;
            }

            for (int i = nk - 1; i > 0; i--) {
                int j = (int)(rnd() % (unsigned)(i + 1)), x = order[i];
                order[i] = order[j];
                order[j] = x;
            }

            for (int i = 0; i < nk; i++) {
                Kernel *k = ks[order[i]];
                install(k);
                memcpy(dst, image, reset);
                uint64_t a = now(), ap = msr_fd >= 0 ? rdmsr(0xe8) : 0, mp = msr_fd >= 0 ? rdmsr(0xe7) : 0;

                for (size_t it = 0; it < k->iters; it++) {
                    vsink += trace_run(k, recs, count, src, dst);
                }

                uint64_t b = now();
                k->s[r] = (double)(b - a) / (double)(count * k->iters);
                k->ghz[r] = msr_fd >= 0 ? tsc_ghz * (double)(rdmsr(0xe8) - ap) / (double)(rdmsr(0xe7) - mp + 1) : 0;
            }
        }

        for (int i = 0; i < nk; i++) {
            double v[64];
            int np = passes < 63 ? passes : 63;
            memcpy(v, ks[i]->s, np * sizeof *v);
            qsort(v, np, sizeof *v, cmp_double);
            double g[64];
            memcpy(g, ks[i]->ghz, np * sizeof *g);
            qsort(g, np, sizeof *g, cmp_double);
            char pm[256] = "";

            if (pmu_n) {
                Kernel *k = ks[i];
                install(k);
                memcpy(dst, image, reset);
                pmu_start();

                for (size_t it = 0; it < k->iters; it++) {
                    vsink += trace_run(k, recs, count, src, dst);
                }

                pmu_stop(pm, sizeof pm, (double)(count * k->iters));
            }

            out("%s,trace:%s,trace,%" PRIu64 ",-,%s,%.4f,%.4f,%zu,%.3f,%s\n", PN[p], name, count, ks[i]->name, v[0], v[np / 2], ks[i]->iters, g[np / 2], pm);

            if (!strcmp(name, PN[p])) {
                ks[i]->own = v[np / 2]; /* its primitive's own trace: what --auto's tuning weighs */
            }
        }

        fflush(stdout);
        fprintf(stderr, "trace %s: %d kernels, %ld s\n", name, nk, (long)(time(0) - t0));
    }

    free(ks);
    free(src);
    free(dst);
    free(image);
}

/* -------------------------------------------------------------------- main */

static void parse_sizes(const char *spec) {
    static const size_t quick[] = {0, 1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 256, 384, 512,
                                   1024, 2048, 4096, 8192, 65536, 1048576};
    sizes = calloc(1024, sizeof *sizes);
    nsizes = 0;

    if (!strcmp(spec, "quick")) {
        for (size_t i = 0; i < sizeof quick / sizeof *quick; i++) {
            sizes[nsizes++] = quick[i];
        }

        return;
    }

    if (!strcmp(spec, "full")) {
        for (size_t n = 0; n <= 64; n++) {
            sizes[nsizes++] = n;
        }

        static const size_t more[] = {72, 80, 88, 96, 104, 112, 120, 127, 128, 129, 144, 160, 176, 192, 208, 224, 240, 255, 256, 257,
                                      288, 320, 352, 384, 416, 448, 480, 511, 512, 513, 640, 768, 896, 1023, 1024, 1025, 1536, 2048, 3072,
                                      4096, 6144, 8192, 12288, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};

        for (size_t i = 0; i < sizeof more / sizeof *more; i++) {
            sizes[nsizes++] = more[i];
        }

        return;
    }

    for (const char *s = spec; *s;) {
        char *e;
        sizes[nsizes++] = strtoul(s, &e, 10);
        s = *e == ',' ? e + 1 : e;
    }
}

static void parse_aligns(const char *spec, Align *out, int *n, int two) {
    *n = 0;
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", spec);
    char *sv;

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
        Align a = {0, 0, ""};
        snprintf(a.name, sizeof a.name, "%s", t);
        char *colon = strchr(t, ':');

        if (colon) {
            *colon = 0;
        }

        a.ao = !strcmp(t, "pe") ? -1 : atoi(t);

        if (two) {
            a.bo = colon ? (!strcmp(colon + 1, "pe") ? -1 : atoi(colon + 1)) : a.ao;
        }

        if (!two) {
            snprintf(a.name, sizeof a.name, "%s", t);
        }

        out[(*n)++] = a;
    }
}

static void meta(const char *path) {
    FILE *f = fopen(path, "w");
    CHECK(f);
    fprintf(f, "{\n \"brand\": \"%s\",\n \"features\": %u,\n \"clock_ghz\": [%.3f, %.3f],\n \"ours_config\": \"%s\",\n \"base_rev\": \"%s\",\n \"stand\": %d,\n \"glibc\": {",
            brand, host, ghz_start, ghz_end, base_config->name, kl_base_rev, stand);

    for (int p = 0; p < P_N; p++) {
        fprintf(f, "%s\"%s\": \"%s\"", p ? ", " : "", PN[p], glibc_variant(resolved_glibc(kl_glibc_entries[p])));
    }

    fprintf(f, "},\n \"kernels\": [\n");

    for (int i = 0; i < NK; i++) {
        Kernel *k = &K[i];
        char why[200];
        size_t w = 0;

        for (const char *q = k->why; *q && w + 2 < sizeof why; q++) {
            if (*q == '"' || *q == '\\') {
                why[w++] = '\\';
            }

            why[w++] = (*q >= 32 && *q < 127) ? *q : '?';
        }

        why[w] = 0;
        fprintf(f, "  {\"name\": \"%s\", \"origin\": \"%s\", \"prim\": \"%s\", \"needs\": %u, \"status\": %d, \"why\": \"%s\"}%s\n", k->name, k->origin,
                PN[k->prim], k->needs, k->status, why, i + 1 < NK ? "," : "");
    }

    fprintf(f, " ]\n}\n");
    fclose(f);
}

/* ------------------------------------------------------------------ --auto */

/* The plan (strbench's default, kbench --auto): what a host's table and its
   thresholds are chosen from, in one run that comes back as its output alone
   (dev/lab/README.md, "strbench"). What the host is; every kernel validated; on
   the idlest core (and, on Intel's hybrids, on one of the other kind) the
   workload's traces with every kernel and every whole library, and the table
   those propose checked on the mixed trace; then the matrix of sizes, the long
   inputs through every kernel of ours, and the large copies and fills by size,
   cold and warm. Results on stdout, a line each, its kind first (F a fact, C a
   cpuid leaf, K a kernel, the CSV rows of the traces, MK and M the matrix, T the
   tuned table, SK and SW the sweeps, P the phases, E the end: lines, bytes and
   CRC-32 of everything before it); progress on stderr. dev/lab/strbench.py
   reads it. Nothing else is written, nothing is sent anywhere, no privilege is
   needed. */

#define PLAN_VERSION 5 /* 2: every candidate on the mixed trace too; 3: the set scans' threshold, by the length of the text;
                          4: the copies' and the fills' thresholds on the traces and on the mixed one, every table of ours by
                          size from 0 bytes, twice, and the reach; 5: a copy and a fill keyed by the length's class, the classes'
                          kernels one against another and the grid of the classes they take over at */

static time_t plan_t0;

static void phase(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void phase(const char *fmt, ...) {
    char what[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    long t = (long)(time(0) - plan_t0);
    fprintf(stderr, "strbench: %4ld s  %s\n", t, what);
    out("P,%ld,%s\n", t, what);
    fflush(stdout);
}

/* F,key,value: a fact, the value to the end of the line (newlines and commas kept out) */
static void fact(const char *key, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fact(const char *key, const char *fmt, ...) {
    char v[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(v, sizeof v, fmt, ap);
    va_end(ap);

    for (char *q = v; *q; q++) {
        if (*q == '\n' || *q == '\r' || *q == ',' || (unsigned char)*q < 32) {
            *q = *q == ',' ? ';' : ' ';
        }
    }

    out("F,%s,%s\n", key, v);
}

/* Every cpuid leaf, and the subleaves of those that have them. */
static void cpuid_leaf(unsigned leaf) {
    static const unsigned multi[] = {4, 7, 0xb, 0xd, 0xf, 0x10, 0x12, 0x14, 0x17, 0x18, 0x1b, 0x1d, 0x1e, 0x1f, 0x20, 0x23, 0x24, 0x8000001du,
                                     0x80000020u, 0x80000026u};
    int subs = 1;

    for (size_t i = 0; i < sizeof multi / sizeof *multi; i++) {
        subs = multi[i] == leaf ? 32 : subs;
    }

    for (int sub = 0; sub < subs; sub++) {
        unsigned r[4];
        cpuid(leaf, (unsigned)sub, r);
        int last = ((leaf == 4 || leaf == 0x8000001du) && !(r[0] & 31)) || ((leaf == 0xb || leaf == 0x1f || leaf == 0x80000026u) && !((r[2] >> 8) & 255));

        if (sub && !(r[0] | r[1] | r[2] | r[3])) {
            continue;
        }

        out("C,%x,%x,%08x,%08x,%08x,%08x\n", leaf, (unsigned)sub, r[0], r[1], r[2], r[3]);

        if (last) {
            break;
        }
    }
}

static void cpuid_dump(void) {
    unsigned r[4];
    cpuid(0, 0, r);
    unsigned max = r[0];
    int centaur = r[1] == 0x746e6543 || r[1] == 0x68532020; /* CentaurHauls, "  Shanghai  " */
    cpuid(1, 0, r);
    int hv = (r[2] >> 31) & 1, osxsave = (r[2] >> 27) & 1;

    for (unsigned leaf = 0; leaf <= max && leaf < 0x40; leaf++) {
        cpuid_leaf(leaf);
    }

    cpuid(0x80000000u, 0, r);

    for (unsigned leaf = 0x80000000u, top = r[0]; top >= 0x80000000u && leaf <= top && leaf < 0x80000040u; leaf++) {
        cpuid_leaf(leaf);
    }

    if (hv) {
        cpuid(0x40000000u, 0, r);

        for (unsigned leaf = 0x40000000u, top = r[0]; leaf <= top && leaf < 0x40000020u; leaf++) {
            cpuid_leaf(leaf);
        }
    }

    if (centaur) {
        cpuid(0xc0000000u, 0, r);

        for (unsigned leaf = 0xc0000000u, top = r[0]; top >= 0xc0000000u && leaf <= top && leaf < 0xc0000010u; leaf++) {
            cpuid_leaf(leaf);
        }
    }

    if (osxsave) {
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        out("C,xcr0,0,%08x,%08x,0,0\n", lo, hi);
    }
}

/* A file's first line, or its line that starts with key (to the colon), trimmed. */
static int read_line(const char *path, const char *key, char *out_, size_t cap) {
    FILE *f = fopen(path, "r");
    char line[8192];
    int found = 0;

    if (!f) {
        return 0;
    }

    while (!found && fgets(line, sizeof line, f)) {
        if (key && strncmp(line, key, strlen(key))) {
            continue;
        }

        char *v = key ? strchr(line, ':') : line;

        if (!v) {
            continue;
        }

        v += key ? 1 : 0;

        while (*v == ' ' || *v == '\t') {
            v++;
        }

        v[strcspn(v, "\n")] = 0;
        snprintf(out_, cap, "%s", v);
        found = 1;
    }

    fclose(f);
    return found;
}

/* The CPUs this process may run on (sched_getaffinity by its number). */
static int allowed_cpus(int *cpus, int cap) {
    unsigned long mask[16] = {0};
    long r;
    int n = 0;
    __asm__ volatile("syscall" : "=a"(r) : "a"(204), "D"(0), "S"(sizeof mask), "d"(mask) : "rcx", "r11", "memory");

    for (int i = 0; r > 0 && i < (int)(8 * r) && i < 1024 && n < cap; i++) {
        if (mask[i / 64] >> (i % 64) & 1) {
            cpus[n++] = i;
        }
    }

    return n;
}

static void restore_affinity(const int *cpus, int n) {
    unsigned long mask[16] = {0};
    long r;

    for (int i = 0; i < n; i++) {
        mask[cpus[i] / 64] |= 1ul << (cpus[i] % 64);
    }

    __asm__ volatile("syscall" : "=a"(r) : "a"(203), "D"(0), "S"(sizeof mask), "d"(mask) : "rcx", "r11", "memory");
    (void)r;
}

/* /proc/stat's idle and total time per CPU: 0 where it cannot be read */
static int cpu_times(unsigned long long *idle, unsigned long long *total, int cap) {
    FILE *f = fopen("/proc/stat", "r");
    char line[1024];
    int n = 0;

    if (!f) {
        return 0;
    }

    while (fgets(line, sizeof line, f)) {
        unsigned long long v[8] = {0};
        int cpu;

        if (strncmp(line, "cpu", 3) || line[3] < '0' || line[3] > '9' ||
            sscanf(line + 3, "%d %llu %llu %llu %llu %llu %llu %llu %llu", &cpu, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) < 5 || cpu < 0 ||
            cpu >= cap) {
            continue;
        }

        idle[cpu] = v[3] + v[4];
        total[cpu] = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
        n = cpu + 1 > n ? cpu + 1 : n;
    }

    fclose(f);
    return n;
}

/* The CPUs a sysfs list names ("0-3,12-15"), marked in in[]: how many; 0 where it cannot be read */
static int sysfs_cpus(const char *path, unsigned char *in, int cap) {
    FILE *f = fopen(path, "r");
    char text[4096];
    int n = 0;

    if (!f) {
        return 0;
    }

    if (fgets(text, sizeof text, f)) {
        for (char *p = text; *p >= '0' && *p <= '9';) {
            long lo = strtol(p, &p, 10), hi = *p == '-' ? strtol(p + 1, &p, 10) : lo;

            for (long c = lo; c <= hi && c < cap; c++) {
                n += !in[c];
                in[c] = 1;
            }

            p += *p == ',';
        }
    }

    fclose(f);
    return n;
}

/* What else ran beside the measuring core while it measured: the busy share of its SMT
   siblings' time and of the other CPUs of its L3, from neighbours_start to neighbours_busy
   (a validation's jobs before it do not count); -1 where there are none or /proc/stat is shut. */
static unsigned long long nb_idle[1024], nb_total[1024];
static int nb_cpu = -1;

static void neighbours_start(int cpu) {
    nb_cpu = cpu_times(nb_idle, nb_total, 1024) > cpu ? cpu : -1;
}

static void neighbours_busy(double busy[2]) {
    static unsigned long long idle[1024], total[1024];
    unsigned char sib[1024] = {0}, l3[1024] = {0};
    char path[128];
    busy[0] = busy[1] = -1;

    if (nb_cpu < 0 || !cpu_times(idle, total, 1024)) {
        return;
    }

    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", nb_cpu);
    sysfs_cpus(path, sib, 1024);
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", nb_cpu);
    sysfs_cpus(path, l3, 1024);

    for (int g = 0; g < 2; g++) {
        unsigned long long i = 0, t = 0;

        for (int c = 0; c < 1024; c++) {
            if (c != nb_cpu && (g ? l3[c] && !sib[c] : sib[c]) && total[c] > nb_total[c]) {
                i += idle[c] - nb_idle[c];
                t += total[c] - nb_total[c];
            }
        }

        busy[g] = t ? 100.0 * (1.0 - (double)i / (double)t) : -1;
    }
}

/* The core type of a CPU on a hybrid (cpuid 0x1a: 0x40 the big cores, 0x20 the
   small), 0 elsewhere; the process runs there after. */
static unsigned core_type(int cpu) {
    unsigned r[4];
    cpuid(0, 0, r);

    if (r[0] < 0x1a) {
        return 0;
    }

    cpuid(7, 0, r);

    if (!(r[3] >> 15 & 1) || pin(cpu)) {
        return 0;
    }

    cpuid(0x1a, 0, r);
    return r[0] >> 24;
}

/* The CPUs to measure on: the idlest one (CPU 0 last: it takes the interrupts), and
   on a hybrid the idlest of the small cores as well. */
static int choose_cpus(int *chosen, unsigned *types) {
    static int cpus[1024];
    static unsigned long long i0[1024], t0[1024], i1[1024], t1[1024];
    int n = allowed_cpus(cpus, 1024), have = cpu_times(i0, t0, 1024) > 0;

    if (!n) {
        cpus[n++] = 0;
    }

    struct timespec nap = {0, 500000000};
    nanosleep(&nap, 0);
    have = have && cpu_times(i1, t1, 1024) > 0;
    int k = 0;
    unsigned want[2] = {0, 0x20};
    unsigned type0 = core_type(cpus[0]);
    want[0] = type0 ? 0x40 : 0;

    for (int t = 0; t < (type0 ? 2 : 1); t++) {
        int best = -1;
        double best_idle = -1;

        for (int i = 0; i < n; i++) {
            int c = cpus[i];
            unsigned ty = type0 ? core_type(c) : 0;
            double idle = have && t1[c] > t0[c] ? (double)(i1[c] - i0[c]) / (double)(t1[c] - t0[c]) : 0.5;

            if (ty != want[t]) {
                continue;
            }

            idle -= (c == 0 && n > 1) ? 0.5 : 0;

            if (idle > best_idle + 1e-9) {
                best = c;
                best_idle = idle;
            }
        }

        if (best >= 0) {
            chosen[k] = best;
            types[k++] = want[t];
        }
    }

    restore_affinity(cpus, n);
    return k;
}

static void host_facts(int cpu, unsigned type, int allowed) {
    struct utsname u;
    char v[8192];

    if (!uname(&u)) { /* everything but the host's name */
        fact("uname", "%s %s %s %s", u.sysname, u.release, u.version, u.machine);
    }

    fact("cpu", "%d", cpu);
    fact("core_type", "0x%x", type);
    fact("brand", "%s", brand);
    fact("cpus.allowed", "%d", allowed);

    if (read_line("/sys/devices/system/cpu/online", 0, v, sizeof v)) {
        fact("cpus.online", "%s", v);
    }

    /* /proc/cpuinfo's lines of the CPU measured */
    FILE *f = fopen("/proc/cpuinfo", "r");
    int mine = 0;
    char line[8192];

    while (f && fgets(line, sizeof line, f)) {
        int p;

        if (sscanf(line, "processor : %d", &p) == 1 || sscanf(line, "processor\t: %d", &p) == 1) {
            mine = p == cpu;
        }

        static const char *keys[] = {"model name", "microcode", "flags", "bugs", "cpu MHz"};

        for (size_t i = 0; mine && i < sizeof keys / sizeof *keys; i++) {
            if (!strncmp(line, keys[i], strlen(keys[i])) && strchr(line, ':')) {
                char *q = strchr(line, ':') + 1;
                q += strspn(q, " \t");
                q[strcspn(q, "\n")] = 0;
                char key[64];
                snprintf(key, sizeof key, "cpuinfo.%s", keys[i]);

                for (char *c = key; *c; c++) {
                    *c = *c == ' ' ? '_' : *c;
                }

                fact(key, "%s", q);
            }
        }
    }

    if (f) {
        fclose(f);
    }

    static const char *files[][2] = {{"meminfo.MemTotal", "/proc/meminfo"}, {"meminfo.MemAvailable", "/proc/meminfo"},
                                     {"perf_event_paranoid", "/proc/sys/kernel/perf_event_paranoid"},
                                     {"cpufreq.driver", "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_driver"},
                                     {"cpufreq.governor", "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_governor"},
                                     {"cpufreq.max_khz", "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq"},
                                     {"cpufreq.base_khz", "/sys/devices/system/cpu/cpu%d/cpufreq/base_frequency"},
                                     {"cpufreq.boost", "/sys/devices/system/cpu/cpufreq/boost"},
                                     {"intel_pstate.no_turbo", "/sys/devices/system/cpu/intel_pstate/no_turbo"},
                                     {"smt.active", "/sys/devices/system/cpu/smt/active"},
                                     {"thp", "/sys/kernel/mm/transparent_hugepage/enabled"}};

    for (size_t i = 0; i < sizeof files / sizeof *files; i++) {
        char path[256];
        snprintf(path, sizeof path, files[i][1], cpu);
        const char *key = strncmp(files[i][0], "meminfo.", 8) ? 0 : files[i][0] + 8;

        if (read_line(path, key, v, sizeof v)) {
            fact(files[i][0], "%s", v);
        }
    }

    fact("features", "%#x", host); /* kl.h F_*: what the kernels' needs are matched against */

    for (int sl = 0; sl < NSLOTS; sl++) { /* the dispatched configuration's functions, dev/phases.json's names */
        char key[64];
        snprintf(key, sizeof key, "ours.slot.%s", SLOTN[sl]);
        fact(key, "%s", slot_fn_name(sl, ((void *const *)&base_config->table)[sl]));
    }

    fact("ours.host", "%#x", ours_host());
    fact("ours.config", "%s", ours_config()->name);

    if (as_facts != ~0u) {
        fact("ours.as", "%#x", as_facts); /* not this machine's kind: a trial of the plan, no evidence of anything */
    }

    struct str_cpuid id;
    str_cpuid_read(&id);
    fact("ours.l3_kib", "%u", id.l3_kib); /* the L3 cpuid tells, which str_select's thresholds come of */
    fact("ours.params", "scan_tables=%zu", str_params.scan_tables); /* the host's, as str_dispatch set them */

    for (int fill = 0; fill < 2; fill++) { /* the classes of a copy and of a fill as the host has them: KERNEL:FROM-TO;... */
        void *const *cl = fill ? (void *const *)base_config->table.fill : (void *const *)base_config->table.copy;
        char line[1024];
        size_t w = 0;

        for (int c = 0, from = 0; c < STR_CLASSES; c++) {
            if (cl[c] && (c + 1 == STR_CLASSES || cl[c + 1] != cl[c])) {
                int twin;
                const struct str_kernel *kn = kernel_of(cl[c], &twin);
                w += (size_t)snprintf(line + w, sizeof line - w, "%s%s%s:%d-%d", w ? ";" : "", kn ? kn->name : "?", twin ? "_jcc" : "", from, c);
            }

            from = c + 1 < STR_CLASSES && cl[c + 1] != cl[c] ? c + 1 : from;
        }

        fact(fill ? "ours.fill" : "ours.copy", "%s", line);
    }

    fact("ours.nt_l3", "copy=%u;fill=%u", base_config->copy_nt_l3, base_config->fill_nt_l3); /* the shares of the L3 the stores around the caches start from, in 256ths */

    for (int p = 0; p < P_N; p++) {
        char key[64];
        snprintf(key, sizeof key, "glibc.%s", PN[p]);
        fact(key, "%s", glibc_variant(resolved_glibc(kl_glibc_entries[p])));
    }

    kl_glibc_facts(v, sizeof v);
    fact("glibc.facts", "{%s}", v);
}

/* ------------------------------------------------------------ the tuned table */

/* The table the traces propose, dev/lab/tune.py's rule: for every slot of the
   host's configuration, its implementation whose time on the traces of the
   primitives through the slot, each to the configuration's own table (through
   the table: ours/CONFIG.t) and weighted by the primitive's share of the mix,
   is the lowest, where that gains TUNE_GAIN. Then the mixed trace decides: that
   table beside the configuration's, the same through the table, and glibc's. */
#define TUNE_GAIN 0.03
static const double MIXW[P_N] = {25, 5, 10, 10, 20, 8, 2, 12, 3, 5, 5, 1}; /* workload.py MIX in P_* order */

static int jcc_config(const char *name) {
    for (int i = 0; kl_jcc_configs[i]; i++) {
        if (!strcmp(kl_jcc_configs[i], name)) {
            return 1;
        }
    }

    return 0;
}

static int tune(char *spec, size_t cap) {
    const char *cfg = base_config->name;
    char base[96];
    snprintf(base, sizeof base, "ours/%s.t", cfg);
    double own[P_N] = {0};

    for (int i = 0; i < NK; i++) {
        if (!strcmp(K[i].name, base) && K[i].own > 0) {
            own[K[i].prim] = K[i].own;
        }
    }

    int changes = 0;
    size_t w = 0;
    spec[0] = 0;

    for (int slot = 0; slot < NSLOTS; slot++) {
        /* the candidates: implementation -> its ratio on each primitive's trace */
        struct { char fn[96]; double r[P_N]; unsigned have; } c[32];
        int nc = 0;
        unsigned prims = 0;
        char pre[160];
        snprintf(pre, sizeof pre, "%s+%s=", base, SLOTN[slot]);

        for (int i = 0; i < NK; i++) {
            Kernel *k = &K[i];

            if (strncmp(k->name, pre, strlen(pre)) || k->own <= 0 || own[k->prim] <= 0) {
                continue;
            }

            const char *fn = k->name + strlen(pre);
            size_t fl = strlen(fn);

            if (strchr(fn, '+')) { /* an implementation with its thresholds set otherwise: the generator's (fleet.py, choose_thresholds()) */
                continue;
            }

            if ((fl > 4 && !strcmp(fn + fl - 4, "_jcc")) != jcc_config(cfg)) {
                continue;
            }

            int j = 0;

            while (j < nc && strcmp(c[j].fn, fn)) {
                j++;
            }

            if (j == nc) {
                if (nc == 32) {
                    continue;
                }

                memset(&c[nc], 0, sizeof c[nc]);
                snprintf(c[nc++].fn, sizeof c[0].fn, "%s", fn);
            }

            c[j].r[k->prim] = k->own / own[k->prim];
            c[j].have |= 1u << k->prim;
            prims |= 1u << k->prim;
        }

        double best = 1;
        int bj = -1;

        for (int j = 0; j < nc; j++) {
            if (c[j].have != prims) {
                continue;
            }

            double sum = 0, total = 0;

            for (int p = 0; p < P_N; p++) {
                if (prims >> p & 1) {
                    sum += MIXW[p] * c[j].r[p];
                    total += MIXW[p];
                }
            }

            double score = sum / total;
            char ev[512];
            size_t e = 0;
            ev[0] = 0;

            for (int p = 0; p < P_N; p++) {
                if (prims >> p & 1) {
                    e += (size_t)snprintf(ev + e, sizeof ev - e, "%s%s=%.3f", e ? ";" : "", PN[p], c[j].r[p]);
                }
            }

            out("TS,%s,%s,%.4f,%s\n", SLOTN[slot], c[j].fn, score, ev);

            if (score < best) {
                best = score;
                bj = j;
            }
        }

        if (bj >= 0 && best <= 1 - TUNE_GAIN) {
            w += (size_t)snprintf(spec + w, cap - w, "%s%s=%s", changes++ ? "," : "", SLOTN[slot], c[bj].fn);
        }
    }

    out("T,%s,%s\n", cfg, changes ? spec : "none");
    return changes;
}

/* The mixed trace with the tuned table beside the configuration's own (its copies;
   through the table), glibc's and the empty stand's. */
static void tuned_on_mixed(const Workload *w, const char *spec, int passes) {
    static Table saved[64];
    int nsaved = ntables;
    memcpy(saved, tables, sizeof tables);
    ntables = 0;
    const char *cfg = base_config->name;

    for (int i = 0; i < nsaved; i++) {
        char own[96];
        snprintf(own, sizeof own, "ours/%s", cfg);

        if (!strcmp(saved[i].name, own) || !strcmp(saved[i].name, "glibc/dispatch") || !strcmp(saved[i].name, "noop")) {
            tables[ntables++] = saved[i];
        }
    }

    for (int t = 0; t < (spec[0] ? 2 : 1); t++) {
        Table *x = &tables[ntables++];
        memset(x, 0, sizeof *x);
        snprintf(x->name, sizeof x->name, "ours/%s%s", cfg, t ? "-tuned" : ".t");
        x->t = base_config->table;
        x->ours = 1;
        derived_of("ours", x->d);
        through_table(&x->t, cfg);

        char buf[1024], *sv;
        snprintf(buf, sizeof buf, "%s", t ? spec : "");

        for (char *a = strtok_r(buf, ",", &sv); a; a = strtok_r(0, ",", &sv)) {
            char *e = strchr(a, '=');
            CHECK(e);
            *e = 0;

            for (int s = 0; s < NSLOTS; s++) {
                for (unsigned j = 0; !strcmp(SLOTN[s], a) && j < kl_nslots; j++) {
                    if (kl_slots[j].slot == s && !kl_slots[j].spec && !strcmp(kl_slots[j].name, e + 1)) {
                        ((void **)&x->t)[s] = kl_slots[j].fn;
                    }
                }
            }
        }
    }

    const char *tf = tfilter;
    int lib = want_libs, to = tables_only;
    tfilter = "mixed";
    want_libs = 1;
    tables_only = 1;
    traces(w, 0, passes);
    tfilter = tf;
    want_libs = lib;
    tables_only = to;
    memcpy(tables, saved, sizeof tables);
    ntables = nsaved;
}

/* Every candidate on the mixed trace: the configuration's table, called through the table, with
   one slot another implementation (ours/CONFIG.t+SLOT=FN, as its functions' traces had it), a
   batch of them at a time beside the empty stand and that table itself, twice (the same code:
   the mix's noise in this run). A candidate's own trace has what it does for its function; what
   it costs the others (the vector state it leaves them, a clock license, the lines its code takes
   from theirs) only the mix has: tables chosen on the functions' traces alone ran it 1.5% to 7%
   longer (dev/lab/fleet.py, choose()).
   grid: the classes' grid instead (class_variants(): ours/CONFIG.t+copy=LOOP+rep=CLASS+nt=SHARE),
   the same way: between a function's large copies the mix has the other functions' calls, and
   what a copy finds in the caches there is not what its own trace has. */
#define MIX_BATCH 12

static void candidates_on_mixed(const Workload *w, int passes, int cpu, int grid) {
    static Table saved[64];
    int nsaved = ntables, stand = -1, n = 0, batch = 0;
    int *at_k = malloc((size_t)(NK + 1) * sizeof *at_k);
    CHECK(at_k);
    memcpy(saved, tables, sizeof tables);
    const char *cfg = base_config->name;
    char pre[160];
    snprintf(pre, sizeof pre, "ours/%s.t+", cfg);
    size_t pl = strlen(pre);

    for (int i = 0; i < nsaved; i++) {
        if (!strcmp(saved[i].name, "noop")) {
            stand = i;
        }
    }

    for (int i = 0; i < NK; i++) { /* a table is a kernel of each function through it (a copy's of memcpy and of memmove): once */
        int j = 0;

        while (j < n && strcmp(K[at_k[j]].name, K[i].name)) {
            j++;
        }

        if (j == n && !strncmp(K[i].name, pre, pl) && !strstr(K[i].name + pl, "+rep=") == !grid && K[i].status == 1) {
            at_k[n++] = i;
        }
    }

    const char *tf = tfilter;
    int lib = want_libs, to = tables_only;
    tfilter = "mixed";
    want_libs = 1;
    tables_only = 1;

    for (int at = 0; at < n; at += MIX_BATCH) {
        ntables = 0;

        if (stand >= 0) {
            tables[ntables++] = saved[stand];
        }

        for (int j = -2; j < MIX_BATCH && at + j < n; j++) {
            Table *x = &tables[ntables++];
            memset(x, 0, sizeof *x);
            x->t = base_config->table;
            x->ours = 1;
            derived_of("ours", x->d);
            through_table(&x->t, cfg);

            if (j < 0) {
                snprintf(x->name, sizeof x->name, "ours/%s.t%s", cfg, j == -2 ? "" : ".again");
                continue;
            }

            const Kernel *k = &K[at_k[at + j]];
            x->t = k->table; /* that table: one slot another implementation, a kernel in its classes, a threshold another */
            x->params = k->params;
            x->pv = k->pv;
            snprintf(x->name, sizeof x->name, "%s", k->name);
        }

        phase(grid ? "the classes' grid on the mixed trace on cpu %d, batch %d" : "the candidates on the mixed trace on cpu %d, batch %d", cpu, ++batch);
        traces(w, 0, passes);
    }

    tfilter = tf;
    want_libs = lib;
    tables_only = to;
    memcpy(tables, saved, sizeof tables);
    ntables = nsaved;
    free(at_k);
}

/* ------------------------------------------------------------------ sweeps */

/* Large copies and fills by size (bigfill.py's question, every copy and fill kernel):
   warm, the same bytes again and again; cold, each call at the next place of a pool
   four times the last level of cache, never in it; for copies also warm with the two
   objects at different offsets in their lines (rep movsb's slow case). SK: the kernels
   in order, SW: their minimum ns a call over the passes. */
static size_t llc_bytes(void) {
    unsigned r[4], best = 0;
    cpuid(0, 0, r);
    unsigned max = r[0];
    int amd = r[1] == 0x68747541 || r[1] == 0x6f677948; /* AuthenticAMD, HygonGenuine */

    for (unsigned sub = 0; !amd && max >= 4 && sub < 16; sub++) {
        cpuid(4, sub, r);

        if (!(r[0] & 31)) {
            break;
        }

        unsigned size = ((r[1] >> 22) + 1) * (((r[1] >> 12) & 0x3ff) + 1) * ((r[1] & 0xfff) + 1) * (r[2] + 1);
        best = size > best ? size : best;
    }

    for (unsigned sub = 0; amd && sub < 16; sub++) {
        cpuid(0x8000001du, sub, r);

        if (!(r[0] & 31)) {
            break;
        }

        unsigned size = ((r[1] >> 22) + 1) * (((r[1] >> 12) & 0x3ff) + 1) * ((r[1] & 0xfff) + 1) * (r[2] + 1);
        best = size > best ? size : best;
    }

    return best ? best : 32u << 20;
}

static double sweep_once(const Kernel *k, u8x *d, u8x *s, size_t n, size_t span, int cold, size_t calls) {
    install(k);
    size_t step = (n + 4095) & ~(size_t)4095, off = 0;
    uint64_t t0 = now();

    for (size_t i = 0; i < calls; i++) {
        if (k->prim == P_MEMSET) {
            vsink += (uintptr_t)((f_set)k->fn)(d + off, 0x5a, n);
        } else {
            vsink += (uintptr_t)((f_cpy)k->fn)(d + off, s + off, n);
        }

        if (cold) {
            off = off + step + n > span ? 0 : off + step;
        }
    }

    return (double)(now() - t0) / (double)calls;
}

static void sweeps(int passes, int quick) {
    static const size_t sizes_[] = {4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1u << 20, 2u << 20, 4u << 20, 8u << 20, 16u << 20, 32u << 20,
                                    64u << 20};
    size_t nsz = sizeof sizes_ / sizeof *sizes_ - (quick ? 6 : 0);
    size_t pool = 4 * llc_bytes(), avail = 0;
    char v[256];

    if (read_line("/proc/meminfo", "MemAvailable", v, sizeof v)) {
        avail = (size_t)strtoull(v, 0, 10) << 10;
    }

    pool = pool < (64u << 20) ? 64u << 20 : pool > (1u << 30) ? 1u << 30 : pool;

    if (avail && 2 * pool > avail / 4) {
        pool = avail / 8;
    }

    while (sizes_[nsz - 1] > pool / 2 && nsz > 1) {
        nsz--;
    }

    u8x *s, *d;

    if (posix_memalign((void **)&s, 4096, pool + 4096) || posix_memalign((void **)&d, 4096, pool + 4096)) {
        fact("sweeps", "no memory for two pools of %zu bytes", pool);
        return;
    }

    memset(s, 1, pool + 4096);
    memset(d, 2, pool + 4096);
    fact("sweeps.pool", "%zu", pool);
    fact("sweeps.llc", "%zu", llc_bytes());
    /* warm: the same lines again and again, in L1 or L2 as far as they fit; cold: from place to place
       over the pool, four times the LLC, lines in none of the caches; l3: from place to place over half
       the LLC, lines in L3 but not in L2 (the memset trace's fills past 4 KiB, into a 16 MB region,
       went rep stosb's way where the sweeps without it went the loop's, 2026-11-28), sizes up to a
       quarter of it; warm_skew: warm with the destination 33 bytes off the source's offset in its line */
    static const struct { int prim; const char *mode; int cold, skew; } modes[] = {
        {P_MEMCPY, "warm", 0, 0}, {P_MEMCPY, "cold", 1, 0}, {P_MEMCPY, "l3", 2, 0}, {P_MEMCPY, "warm_skew", 0, 33},
        {P_MEMSET, "warm", 0, 0}, {P_MEMSET, "cold", 1, 0}, {P_MEMSET, "l3", 2, 0}};
    /* the kernels: whole tables and every slot of ours (and of the base revision, when linked), every
       library's, the lab's rep and non-temporal ones. A method of ours at a size is a table of the classes'
       kernels (ours/CONFIG.t+copy.huge=KERNEL: that kernel in every class of its from 4 KiB): the loops, rep, the
       stores */
    static const char *keep[] = {"ours/", "base/", "glibc/", "musl/", "llvm/", "freebsd/", "kl/kl_memcpy_sse2_rep", "kl/kl_memset_avx2_nt", "kl/kl_memset_evex512_rep",
                                 "kl/kl_memset_sse2_rep"};
    Kernel **ks = malloc((NK + 16) * sizeof *ks);

    for (size_t m = 0; m < sizeof modes / sizeof *modes; m++) {
        int nk = 0, p = modes[m].prim;

        for (int i = 0; i < NK; i++) {
            int keepit = 0;

            for (size_t j = 0; j < sizeof keep / sizeof *keep; j++) {
                keepit |= !strncmp(K[i].name, keep[j], strlen(keep[j]));
            }

            if (K[i].prim == p && K[i].status == 1 && keepit && !strstr(K[i].name, "+rep=")) { /* the traces' grid: a setting at a size is one of the methods below */
                ks[nk++] = &K[i];
            }
        }

        char line[16384], b[32];
        size_t w = (size_t)snprintf(line, sizeof line, "SK,%s,%s,%d", PN[p], modes[m].mode, nk);

        for (int i = 0; i < nk && w < sizeof line - 256; i++) {
            w += (size_t)snprintf(line + w, sizeof line - w, ",%s", ks[i]->name);
        }

        out("%s\n", line);

        size_t span = modes[m].cold == 2 ? llc_bytes() / 2 : pool;

        for (size_t z = 0; z < nsz && (modes[m].cold != 2 || sizes_[z] <= span / 4); z++) {
            size_t n = sizes_[z];
            u8x *dd = d + modes[m].skew;
            double best[1024];
            size_t calls[1024];

            for (int i = 0; i < nk; i++) {
                double one = sweep_once(ks[i], dd, s, n, span, modes[m].cold, 1); /* the first call faults nothing in: the pools are touched */
                calls[i] = (size_t)(5e6 / (one > 1 ? one : 1)) + 1; /* some 5 ms a measurement */
                calls[i] = calls[i] > 100000 ? 100000 : calls[i];
                best[i] = 1e300;
            }

            int order[1024];

            for (int r = 0; r < passes; r++) {
                for (int i = 0; i < nk; i++) {
                    order[i] = i;
                }

                for (int i = nk - 1; i > 0; i--) {
                    int j = (int)(rnd() % (unsigned)(i + 1)), t = order[i];
                    order[i] = order[j];
                    order[j] = t;
                }

                for (int i = 0; i < nk; i++) {
                    int x = order[i];
                    double t = sweep_once(ks[x], dd, s, n, span, modes[m].cold, calls[x]);
                    best[x] = t < best[x] ? t : best[x];
                }
            }

            w = (size_t)snprintf(line, sizeof line, "SW,%s,%s,%zu", PN[p], modes[m].mode, n);

            for (int i = 0; i < nk && w < sizeof line - 32; i++) {
                w += (size_t)snprintf(line + w, sizeof line - w, ",%s", num(best[i], b, sizeof b));
            }

            out("%s\n", line);
            fflush(stdout);
        }
    }

    str_params = host_params;
    free(ks);
    free(s);
    free(d);
}

/* --------------------------------------------------------------- the plan */

/* The counters --pmu would open, those of them perf_event_open allows here (a
   paranoid kernel, a VM without them: none). */
static void pmu_try(char *list, size_t cap) {
    static const struct { const char *name; uint64_t config; } ev[] = {{"cycles", 0}, {"instructions", 1}, {"branch-misses", 5}};
    size_t w = 0;
    list[0] = 0;

    for (size_t i = 0; i < sizeof ev / sizeof *ev; i++) {
        struct { uint32_t type, size; uint64_t config, period, sample_type, read_format, flags; uint32_t wakeup, bp_type; uint64_t config1; } at = {0};
        at.size = sizeof at;
        at.config = ev[i].config;
        at.flags = 1 | 1 << 5 | 1 << 6;
        long fd = syscall(298, &at, 0, -1, -1, 0);

        if (fd >= 0) {
            close((int)fd);
            w += (size_t)snprintf(list + w, cap - w, "%s%s", w ? "," : "", ev[i].name);
        }
    }
}

static void auto_plan(int passes, int jobs, int forced_cpu, int quick) {
    plan_t0 = time(0);
    out("STRBENCH,%d,%s\n", PLAN_VERSION, kl_build_id);
    phase("host");
    int all[1024], nall = allowed_cpus(all, 1024); /* before any pin: validation runs on all of them */
    int cpus[2];
    unsigned types[2] = {0, 0};
    int ncpu = forced_cpu >= 0 ? (cpus[0] = forced_cpu, 1) : choose_cpus(cpus, types);
    CHECK(ncpu > 0 && !pin(cpus[0]));
    host_facts(cpus[0], types[0], nall);
    cpuid_dump();

    if (ncpu > 1) {
        CHECK(!pin(cpus[1]));
        fact("cpu.second", "%d", cpus[1]);
        fact("core_type.second", "0x%x", types[1]);
        out("C,second,0,0,0,0,0\n"); /* the leaves on the other kind of core follow */
        cpuid_dump();
    }

    if (nall) {
        restore_affinity(all, nall);
    }

    phase("validation of %d kernels on %d jobs", NK, jobs);
    validate_all(jobs);

    for (int i = 0; i < NK; i++) {
        Kernel *k = &K[i];
        char why[160];
        snprintf(why, sizeof why, "%s", k->status == 1 ? "" : k->why);

        for (char *q = why; *q; q++) {
            *q = *q == ',' ? ';' : (*q == '\n' || (unsigned char)*q < 32) ? ' ' : *q;
        }

        out("K,%d,%s,%s,%s,%#x,%d,%s\n", i, PN[k->prim], k->origin, k->name, k->needs, k->status, why);
    }

    phase("workload");
    Workload w;
    CHECK(!workload_generate(&w));
    want_libs = 1;
    want_hybrid = 1;
    build_tables();
    static char ev[128];
    pmu_try(ev, sizeof ev);

    if (ev[0]) {
        pmu_open(ev); /* strtok_r writes the list: its own copy */
    }

    fact("pmu", "%s", pmu_n ? "cycles,instructions,branch-misses (those that opened)" : "none");
    parse_sizes(quick ? "0,1,7,8,16,31,32,63,64,127,128,256,1024,4096,65536" : "quick");
    parse_aligns("0:0,1:33,pe:pe", al2, &nal2, 1);
    parse_aligns("0,17,pe", al1, &nal1, 0);
    size_t maxn = 1 << 20;
    bufcap = 2 * maxn + 6 * 4096;
    CHECK(!posix_memalign((void **)&bufA, 4096, bufcap) && !posix_memalign((void **)&bufB, 4096, bufcap));
    memset(bufA, 1, bufcap);
    memset(bufB, 1, bufcap);

    for (int c = 0; c < ncpu; c++) {
        const char *where = c ? "second" : "main";
        CHECK(!pin(cpus[c]));
        neighbours_start(cpus[c]);
        msr_open(cpus[c]);
        double ghz = clock_ghz();
        fact(c ? "clock_ghz.second.start" : "clock_ghz.start", "%.3f", ghz);
        out("prim,scenario,regime,n,align,kernel,min_ns,med_ns,iters,ghz,pmu,%s\n", where);
        phase("traces on cpu %d (%s)", cpus[c], where);
        kfilter = kexclude = 0;
        reach_traces = !c; /* what a slot is reached by is the table's and the trace's, not the core's */
        traces(&w, 0, passes);
        reach_traces = 0;
        phase("the tuned table on cpu %d", cpus[c]);
        char spec[2048];
        tune(spec, sizeof spec);
        tuned_on_mixed(&w, spec, 2 * passes);
        candidates_on_mixed(&w, 4 * passes, cpus[c], 0); /* a candidate's cost to the other functions is a per cent or two of the mix: more passes than a trace's */
        candidates_on_mixed(&w, 2 * passes, cpus[c], 1);

        if (!c) {
            phase("the matrix");
            compact = 1;
            kexclude = ".t+,kl/,alt/";
            matrix("thr");
            /* every table of ours, the one-slot ones too, by size: to 16 KiB the powers of two with the sizes one
               byte to each side of them (where an entry changes its path and passes the call on, where a kernel
               starts) and the half octaves between, at three alignments; from there an octave a step to 1 MiB at two
               (the kernels' loops). The hosts we only hear from run this once: what a candidate does at a size nobody
               asked of it then is not known later. And twice over, the second round after the whole of the first: a
               call of some ten cycles comes out a cycle or three apart with the same code (a third of its time), and
               one number a point cannot say which it is; two of them minutes apart can (fleet.py takes the least, and
               has their difference for the noise at that very point). */
            kexclude = "alt/,+rep="; /* the thresholds' variants are the traces' */
            kfilter = "ours/";

            for (int round = 0; round < (quick ? 1 : 2); round++) {
                phase(round ? "every table of ours by size to 16 KiB again" : "every table of ours by size to 16 KiB");
                reach_probe = !round;
                parse_sizes(quick ? "64,4096"
                                  : "0,1,2,3,4,5,7,8,9,12,15,16,17,24,31,32,33,48,63,64,65,96,127,128,129,192,255,256,257,384,511,512,513,768,1023,1024,"
                                    "1025,1536,2047,2048,2049,3072,4095,4096,4097,6144,8191,8192,8193,12288,16384");
                parse_aligns(quick ? "0:0" : "0:0,1:33,pe:pe", al2, &nal2, 1);
                parse_aligns(quick ? "0" : "0,17,pe", al1, &nal1, 0);
                matrix("thr");
                phase(round ? "long inputs through every kernel of ours again" : "long inputs through every kernel of ours");
                parse_sizes(quick ? "65536" : "32768,65536,131072,262144,524288,1048576");
                parse_aligns(quick ? "0:0" : "0:0,1:33", al2, &nal2, 1);
                parse_aligns(quick ? "0" : "0,17", al1, &nal1, 0);
                matrix("thr");
            }

            reach_probe = 0;
            phase("the set scans by the share of the text pcmpistri has");
            kfilter = "+scan_tables=";
            parse_sizes(quick ? "256,1024" : "64,128,256,1024,4096"); /* with the long inputs' 512, 2048 and 8192: where the tables overtake */
            matrix("thr");
            kfilter = 0;
            compact = 0;
            phase("large copies and fills");
            sweeps(quick ? 2 : 3, quick);
        }

        fact(c ? "clock_ghz.second.end" : "clock_ghz.end", "%.3f", clock_ghz());
        double busy[2];
        neighbours_busy(busy);
        fact(c ? "neighbours.second" : "neighbours", "%.1f,%.1f", busy[0], busy[1]); /* % busy: the SMT siblings, the rest of the L3 */
    }

    phase("end");
    uint64_t lines = out_lines, bytes = out_bytes;
    uint32_t crc = ~out_crc;
    out("E,%" PRIu64 ",%" PRIu64 ",%08x\n", lines, bytes, crc);
    fflush(stdout);
    fprintf(stderr, "strbench: done in %ld s, %" PRIu64 " lines, %" PRIu64 " bytes\n", (long)(time(0) - plan_t0), lines + 1, out_bytes);
}

#define STRBENCH_HELP \
    "strbench: the string and memory functions of github.com/pg83/str, of glibc, musl, FreeBSD and LLVM libc,\n" \
    "timed on this machine, so that str can be tuned for it. It runs for some 6 to 15 minutes, mostly on one\n" \
    "core (the idlest; the validation at first on all of them), reads what the CPU and the kernel say about the\n" \
    "machine (cpuid, /proc/cpuinfo, uname but the host's name, the memory's size), writes nothing but its\n" \
    "results on stdout and its progress on stderr, sends nothing anywhere and needs no privilege. Its output\n" \
    "is text: read it before you send it.\n" \
    "\n" \
    "    ./strbench > strbench.txt     the whole plan\n" \
    "    ./strbench --quick > q.txt    a short one, to see that it runs\n" \
    "    ./strbench --cpu N > s.txt    the whole plan on CPU N, not the idlest\n" \
    "    ./strbench --licenses         what it is made of, and under which terms\n"

/* strbench: the plan, without arguments or with no more than --cpu N, --jobs J and --tty */
static int plan_args(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu") || !strcmp(argv[i], "--jobs") || !strcmp(argv[i], "--as")) {
            i++;
        } else if (strcmp(argv[i], "--tty")) {
            return 0;
        }
    }

    return 1;
}

static void usage(void) {
    fprintf(stderr, "kbench [--cpu N] [--samples S] [--target-us T] [--prims list] [--kernels substrings] [--exclude substrings]\n"
                    "       [--sizes quick|full|list] [--aligns2 list] [--aligns1 list] [--regimes thr,lat] [--trace FILE|builtin] [--traces NAMES] [--passes P]\n"
                    "       [--auto [--quick] [--tty]] [--facts] [--as HEX: as a host of these facts] [--write-workload FILE]\n"
                    "       [--jobs J] [--meta FILE] [--list] [--validate-only] [--sweeps] [--no-matrix] [--no-trace] [--mixed|--libs [--table NAME=CONFIG:SLOT=FN,...]]\n"
                    "       [--pmu cycles,instructions,branches,branch-misses,rHEX] [--stand 0..3]\n"
                    "       [--hybrid: ours with each public function glibc's, and the base revision's if linked]\n");
    exit(2);
}

int main(int argc, char **argv) {
    kl_glibc_init(); /* strbench: before any call of glibc's functions */
    host_params = str_params;
    int cpu = -1, jobs = 4, list = 0, validate_only = 0, no_matrix = 0, passes = 7, plan = kl_portable && plan_args(argc, argv), quick = 0, tty = 0, facts_only = 0;
    int sweeps_only = 0; /* --sweeps: the plan's large copies and fills alone (SK/SW rows), --passes of them */
    const char *prims = 0, *sizespec = "full", *regimes = "thr", *trace = 0, *metafile = 0, *write_workload = 0;
    const char *a2 = "0:0,1:1,0:1,1:0,3:3,7:7,8:8,15:15,16:16,17:17,31:31,32:32,33:33,48:48,63:63,0:32,32:0,1:63,63:1,0:63,pe:pe,pe:0";
    const char *a1 = "0,1,3,7,8,15,16,17,31,32,33,48,63,pe";

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : 0;
#define OPT(s) (!strcmp(a, s) && v && (++i, 1))
        if (OPT("--cpu")) {
            cpu = atoi(v);
        } else if (OPT("--samples")) {
            samples = atoi(v);
        } else if (OPT("--target-us")) {
            target_ns = atof(v) * 1000;
        } else if (OPT("--prims")) {
            prims = v;
        } else if (OPT("--kernels")) {
            kfilter = v;
        } else if (OPT("--exclude")) {
            kexclude = v;
        } else if (OPT("--sizes")) {
            sizespec = v;
        } else if (OPT("--aligns2")) {
            a2 = v;
        } else if (OPT("--aligns1")) {
            a1 = v;
        } else if (OPT("--regimes")) {
            regimes = v;
        } else if (OPT("--trace")) {
            trace = v;
        } else if (OPT("--table")) {
            CHECK(ntable_specs < 16);
            table_specs[ntable_specs++] = v;
        } else if (OPT("--stand")) {
            stand = atoi(v) & 3;
        } else if (OPT("--pmu")) {
            pmu_open(argv[i]);
        } else if (!strcmp(a, "--no-trace")) {
            no_trace = 1;
        } else if (!strcmp(a, "--mixed")) {
            want_mixed = 1;
        } else if (!strcmp(a, "--hybrid")) {
            want_hybrid = 1;
        } else if (!strcmp(a, "--libs")) {
            want_libs = 1;
        } else if (OPT("--passes")) {
            passes = atoi(v);
        } else if (OPT("--jobs")) {
            jobs = atoi(v);
        } else if (OPT("--meta")) {
            metafile = v;
        } else if (!strcmp(a, "--list")) {
            list = 1;
        } else if (!strcmp(a, "--validate-only")) {
            validate_only = 1;
        } else if (!strcmp(a, "--sweeps")) {
            sweeps_only = 1;
        } else if (!strcmp(a, "--no-matrix")) {
            no_matrix = 1;
        } else if (OPT("--traces")) {
            tfilter = v;
        } else if (OPT("--write-workload")) {
            write_workload = v;
        } else if (!strcmp(a, "--auto")) {
            plan = 1;
        } else if (!strcmp(a, "--quick")) {
            plan = quick = 1;
        } else if (!strcmp(a, "--tty")) {
            tty = 1;
        } else if (OPT("--as")) {
            as_facts = (unsigned)strtoul(v, 0, 16);
        } else if (!strcmp(a, "--facts")) {
            facts_only = 1;
        } else if (!strcmp(a, "--licenses")) {
            fputs(kl_licenses[0] ? kl_licenses : "kbench: the lab's binary, not given away; strbench has the notices\n", stdout);
            return 0;
        } else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            if (kl_portable) {
                fprintf(stderr, "%s", STRBENCH_HELP);
                return 0;
            }

            usage();
        } else {
            usage();
        }
#undef OPT
    }

    if (samples < 1) {
        samples = 1;
    }

    if (samples > 63) {
        samples = 63;
    }

    if (write_workload) {
        /* workload.py's file, made here: check_workload compares the two */
        Workload w;
        FILE *f = fopen(write_workload, "wb");
        CHECK(f && !workload_generate(&w) && !workload_write(&w, f) && !fclose(f));
        return 0;
    }

    if (plan && !tty && isatty(1)) {
        fprintf(stderr, "%s\nThe results go to stdout: run it as  ./strbench > strbench.txt  (or with --tty to see them here).\n", STRBENCH_HELP);
        return 2;
    }

    host = detect();

    if (as_facts != ~0u) {
        struct str_cpuid id;
        str_cpuid_read(&id);
        host &= ~(as_facts & STR_SSE42 ? 0u : F_SSSE3 | F_SSE42 | F_AVX | F_AVX2 | F_AVX512 | F_MOVBE | F_RTM);
        host &= ~(as_facts & STR_AVX2 ? 0u : F_AVX | F_AVX2 | F_AVX512 | F_MOVBE | F_RTM);
        host &= ~(as_facts & STR_AVX512 ? 0u : (unsigned)F_AVX512);
        host &= ~(as_facts & STR_ERMS ? 0u : F_ERMS | F_FSRM);
        as_config = *str_choose_for(as_facts);
        str_classes(&as_config, id.l3_kib);
        str_table = as_config.table;
        str_params = as_config.params;
        host_params = str_params;
    }

    for (int p = 0; p < P_N; p++) {
        want_prim[p] = !prims || strstr(prims, PN[p]) != 0;
    }

    if (prims) /* exact names: "memcpy" must not select memmove's rows by substring luck, nor strspn strcspn's */

        for (int p = 0; p < P_N; p++) {
            char buf[256];
            snprintf(buf, sizeof buf, "%s", prims);
            want_prim[p] = 0;
            char *sv;

            for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
                if (!strcmp(t, PN[p])) {
                    want_prim[p] = 1;
                }
            }
        }

    build_kernels();
    /* asmlib's entries read the cache limits its dispatcher sets on the first call */
    {
        static u8x x[64], y[64];

        for (int i = 0; i < NK; i++) {
            if (!strcmp(K[i].origin, "asmlib") && strstr(K[i].name, "asm_A_") && !(K[i].needs & ~host)) {
                if (K[i].prim == P_MEMCPY || K[i].prim == P_MEMMOVE) {
                    ((f_cpy)K[i].fn)(x, y, 8);
                }

                if (K[i].prim == P_MEMSET) {
                    ((f_set)K[i].fn)(x, 0, 8);
                }

                if (K[i].prim == P_MEMCMP) {
                    ((f_cmp)K[i].fn)(x, y, 8);
                }
            }
        }
    }

    fprintf(stderr, "host: %s features %#x; ours: %s; %d kernels\n", brand, host, base_config->name, NK);

    if (facts_only) { /* --facts: the plan's first part, what the host is */
        int all[1024], n = allowed_cpus(all, 1024);
        host_facts(cpu >= 0 ? cpu : n ? all[0] : 0, 0, n);
        cpuid_dump();
        return 0;
    }

    if (plan) {
        int all[1024], n = allowed_cpus(all, 1024);
        auto_plan(quick ? 3 : 9, n < 1 ? 1 : n > 32 ? 32 : n, cpu, quick);
        return 0;
    }

    if (list) {
        for (int i = 0; i < NK; i++) {
            printf("%-8s %-60s needs %#x%s\n", PN[K[i].prim], K[i].name, K[i].needs, (K[i].needs & ~host) ? " (not here)" : "");
        }

        return 0;
    }

    validate_all(jobs);

    if (metafile) {
        meta(metafile);
    }

    if (validate_only) {
        return 0;
    }

    if (cpu >= 0) {
        CHECK(!pin(cpu));
    }

    msr_open(cpu >= 0 ? cpu : 0);
    neighbours_start(cpu);
    ghz_start = clock_ghz();
    fprintf(stderr, "clock: %.3f GHz%s\n", ghz_start, msr_fd >= 0 ? "; APERF/MPERF readable: traces report the clock of each pass" : "");
    parse_sizes(sizespec);
    parse_aligns(a2, al2, &nal2, 1);
    parse_aligns(a1, al1, &nal1, 0);
    size_t maxn = 0;

    for (int i = 0; i < nsizes; i++) {
        maxn = sizes[i] > maxn ? sizes[i] : maxn;
    }

    bufcap = 2 * maxn + 6 * 4096;
    CHECK(!posix_memalign((void **)&bufA, 4096, bufcap) && !posix_memalign((void **)&bufB, 4096, bufcap));
    memset(bufA, 1, bufcap);
    memset(bufB, 1, bufcap);
    out("prim,scenario,regime,n,align,kernel,min_ns,med_ns,iters,ghz,pmu\n");

    if (sweeps_only) { /* after the clock and the pin, as the plan's, with its tables; then the end of any run */
        want_libs = 1;
        build_tables();
        sweeps(passes, quick);
        no_matrix = no_trace = 1;
    }

    if (!no_matrix) {
        matrix(regimes);
    }

    if (trace && !no_trace) {
        Workload w;
        int zero = 0;

        if (!strcmp(trace, "builtin")) {
            CHECK(!workload_generate(&w)); /* workload.py's, made here */
        } else {
            load_workload(trace, &w, &zero);
        }

        if (want_mixed || want_libs) {
            build_tables();
        }

        traces(&w, zero, passes);
    }

    ghz_end = clock_ghz();
    fprintf(stderr, "clock: %.3f GHz at the end\n", ghz_end);
    double busy[2];
    neighbours_busy(busy);
    fprintf(stderr, "neighbours: %.1f%% busy of the SMT siblings' time, %.1f%% of the rest of the L3's, while measuring\n", busy[0], busy[1]);

    if (metafile) {
        meta(metafile);
    }

    return 0;
}
