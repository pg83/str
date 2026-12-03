#define _GNU_SOURCE
#include <emmintrin.h>
#include <inttypes.h>
#include <math.h>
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

#include "dispatch.h"
#include "dev/lab/kl.h"
#include "dev/lab/workload.h"
#include "dev/lab/counts.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "kbench: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(2); } } while (0)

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
                              "strlen_tail", "strcmp_tail", "strcpy_long", "strnlen_large", "strspn_1", "strspn_2", "strcspn_1", "strcspn_2"};
#define SLOT(f) ((int)(offsetof(struct str_table, f) / sizeof(void *)))
#define NSLOTS SLOT(copy_no)
#define NPOINTERS SLOT(scan_tables)
static const char *FAMN[] = {"copy_no", "copy_of", "copy_ob", "fill", "cmp", "chr"};
#define NFAM 6
#define FILLS 3
#define CMPS 4
#define CHRS 5
#define GRID_FROM 9

typedef void *(*f_cpy)(void *, const void *, size_t);
typedef void *(*f_set)(void *, int, size_t);
typedef int (*f_cmp)(const void *, const void *, size_t);
typedef size_t (*f_len)(const char *);
typedef char *(*f_scpy)(char *, const char *);
typedef int (*f_scmp)(const char *, const char *);
typedef size_t (*f_spn)(const char *, const char *);
typedef void *(*f_chr)(const void *, int, size_t);
typedef int (*f_kcmp)(const u8 *, const u8 *, size_t);
typedef void *(*f_kchr)(const u8 *, u8, size_t);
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

static unsigned host;
static char brand[49];
static unsigned as_facts = ~0u;

static unsigned ours_host(void) {
    return as_facts == ~0u ? str_host() : as_facts;
}

static struct str_config as_config;

static const struct str_config *ours_config(void) {
    return as_facts == ~0u ? str_choose() : &as_config;
}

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

typedef struct {
    char name[200];
    const char *origin;
    int prim;
    void *fn;
    unsigned needs;
    int ours;
    struct str_table table;
    struct str_table *tgt;
    int status;
    char why[160];
    double est;
    size_t iters;
    double s[64];
    uint64_t sum;
    double ghz[64];
    double own;
    int at;
    int off;
    double next;
    double pq[2];
    int stub;
} Kernel;

static Kernel *K;
static int NK, CAPK;
static const struct str_config *base_config;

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

static const size_t SHARES[] = {0, 256, 512, 1024, 2048, 4096, SIZE_MAX};
#define NSHARES ((int)(sizeof SHARES / sizeof *SHARES))

static void share_name(char *name, size_t cap, size_t share) {
    if (share == SIZE_MAX) {
        snprintf(name, cap, "ours/%s.t+scan_tables=never", base_config->name);
    } else {
        snprintf(name, cap, "ours/%s.t+scan_tables=%zu", base_config->name, share);
    }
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

static void through_table(struct str_table *t) {
    for (int s = 0; s < NSLOTS; s++) {
        const char *nm = slot_fn_name(s, ((void **)t)[s]);
        const char *dot = strchr(nm, '.');

        for (unsigned i = 0; dot && i < kl_nslots; i++) {
            if (kl_slots[i].slot == s && !kl_slots[i].spec && !strcmp(kl_slots[i].name, dot + 1)) {
                ((void **)t)[s] = kl_slots[i].fn;
            }
        }
    }
}

static int prim_slots(int p, int *out) {
    int n = 0;
    out[n++] = p;

    switch (p) {
    case P_MEMMOVE: out[n++] = SLOT(memcpy); break;
    case P_STRLEN: out[n++] = SLOT(strlen_tail); break;
    case P_STRCPY: out[n++] = SLOT(strcpy_long); break;
    case P_STRCAT: out[n++] = SLOT(strlen); out[n++] = SLOT(strcpy); out[n++] = SLOT(strlen_tail); out[n++] = SLOT(strcpy_long); break;
    case P_STRCMP: out[n++] = SLOT(strcmp_tail); break;
    case P_STRSPN: out[n++] = SLOT(strspn_1); out[n++] = SLOT(strspn_2); break;
    case P_STRCSPN: out[n++] = SLOT(strcspn_1); out[n++] = SLOT(strcspn_2); break;
    case P_STRNLEN: out[n++] = SLOT(strnlen_large); break;
    default: break;
    }

    return n;
}

static unsigned prim_families(int p) {
    return p == P_MEMCPY ? 1u : p == P_MEMMOVE ? 7u : p == P_MEMSET ? 1u << FILLS : p == P_MEMCMP ? 1u << CMPS : p == P_MEMCHR ? 1u << CHRS : 0;
}

static void *const *family_slots(const struct str_table *t, int f) {
    return (void *const *)t + NSLOTS + f * STR_CLASSES;
}

static const struct str_kernel *kernel_of(void *fn) {
    for (unsigned i = 0; fn && i < str_nkernels; i++) {
        if ((void *)str_kernels[i].copy == fn || (void *)str_kernels[i].fill == fn || (void *)str_kernels[i].cmp == fn || (void *)str_kernels[i].chr == fn) {
            return &str_kernels[i];
        }
    }

    return 0;
}

static void *kernel_fn(const struct str_kernel *k) {
    return k->copy ? (void *)k->copy : k->fill ? (void *)k->fill : k->cmp ? (void *)k->cmp : (void *)k->chr;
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

    if ((p == P_STRSPN || p == P_STRCSPN) && a->scan_tables != b->scan_tables) {
        return 0;
    }

    if ((p == P_MEMSET && a->fill_probe != b->fill_probe) || ((p == P_MEMCPY || p == P_MEMMOVE) && a->copy_probe != b->copy_probe)) {
        return 0;
    }

    for (int f = 0; f < NFAM; f++) {
        if ((prim_families(p) >> f & 1) && memcmp(family_slots(a, f), family_slots(b, f), STR_CLASSES * sizeof(void *))) {
            return 0;
        }
    }

    return 1;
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

    for (int f = 0; f < NFAM; f++) {
        for (int c = 0; (prim_families(p) >> f & 1) && c < STR_CLASSES; c++) {
            const struct str_kernel *k = kernel_of(family_slots(t, f)[c]);
            needs |= k ? kernel_needs(k) : 0;
        }
    }

    return needs;
}

static void **classes_in(struct str_table *t, int f) {
    return (void **)t + NSLOTS + f * STR_CLASSES;
}

static void *stub_copy(u8 *d, const u8 *s, size_t n) {
    (void)s;
    (void)n;
    return d;
}

static void *stub_fill(u8 *d, int c, size_t n) {
    (void)c;
    (void)n;
    return d;
}

static int stub_cmp(const u8 *a, const u8 *b, size_t n) {
    (void)a;
    (void)b;
    (void)n;
    return 0;
}

static void *stub_chr(const u8 *s, u8 c, size_t n) {
    (void)s;
    (void)c;
    (void)n;
    return 0;
}

static void *stub_of(int f) {
    return f == FILLS ? (void *)stub_fill : f == CMPS ? (void *)stub_cmp : f == CHRS ? (void *)stub_chr : (void *)stub_copy;
}

static int prim_of_family(int f) {
    return f == FILLS ? P_MEMSET : f == CMPS ? P_MEMCMP : f == CHRS ? P_MEMCHR : P_MEMCPY;
}

static void class_variants(int p, const struct str_table *plain) {
    for (int f = 0; f < NFAM; f++) {
        for (unsigned c = 0; (prim_families(p) >> f & 1) && c < GRID_FROM; c++) {
            if (family_slots(plain, f)[c]) {
                Kernel *k = add_kernel();
                snprintf(k->name, sizeof k->name, "ours/%s.t+%s.%u=stub", base_config->name, FAMN[f], c);
                k->origin = "ours";
                k->prim = p;
                k->ours = 1;
                k->table = *plain;
                classes_in(&k->table, f)[c] = stub_of(f);
                k->at = NSLOTS + f * STR_CLASSES + (int)c;
                k->fn = ((void **)&k->table)[p];
                k->needs = table_needs(plain, p);
                k->stub = 1;
            }

            for (unsigned i = 0; i < str_nkernels; i++) {
                const struct str_kernel *kn = &str_kernels[i];
                struct str_table t = *plain;

                if ((int)kn->family != f || (kernel_needs(kn) & ~host) || c < kn->from || c > kn->to || !classes_in(&t, f)[c]) {
                    continue;
                }

                classes_in(&t, f)[c] = kernel_fn(kn);

                if (have_ours(p, &t)) {
                    continue;
                }

                Kernel *k = add_kernel();
                snprintf(k->name, sizeof k->name, "ours/%s.t+%s.%u=%s", base_config->name, FAMN[f], c, kn->name);
                k->origin = "ours";
                k->prim = p;
                k->ours = 1;
                k->table = t;
                k->at = NSLOTS + f * STR_CLASSES + (int)c;
                k->fn = ((void **)&t)[p];
                k->needs = table_needs(&t, p);
            }
        }
    }
}

static void build_kernels(void) {
    CHECK(NSLOTS == (int)(sizeof SLOTN / sizeof *SLOTN));

    for (unsigned i = 0; i < kl_ndefs; i++) {
        int dup = 0;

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

    base_config = ours_config();
    struct str_table plain = base_config->table;
    through_table(&plain);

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
        int vary = n;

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

        const char *scans = slot_fn_name(p, ((void **)&plain)[p]);
        scans = strrchr(scans, '.') ? strrchr(scans, '.') + 1 : scans;

        for (int i = 0; i < NSHARES && (!strncmp(scans, "strspn_avx2", 11) || !strncmp(scans, "strcspn_avx2", 12)); i++) {
            Kernel *k = add_kernel();
            share_name(k->name, sizeof k->name, SHARES[i]);
            k->origin = "ours";
            k->prim = p;
            k->ours = 1;
            k->table = plain;
            k->table.scan_tables = SHARES[i];
            k->fn = ((void **)&plain)[p];
            k->needs = table_needs(&plain, p);
        }

        if (prim_families(p)) {
            class_variants(p, &plain);
        }
    }
}

static void install(const Kernel *k) {
    if (k->ours) {
        *(k->tgt ? k->tgt : &str_table) = k->table;
    }
}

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

static char vwhy[160];
#define VFAIL(...) do { snprintf(vwhy, sizeof vwhy, __VA_ARGS__); return 0; } while (0)

static void fill_pattern(u8x *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (u8x)(1 + (i * 7 + seed) % 251);
    }
}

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

static int vcase(const Kernel *k, u8x *s, size_t sroom, u8x *d, size_t droom, size_t n) {
    size_t dend = k->prim == P_STRCPY ? n + 1 : n;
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

        size_t pl = page_left(s);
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

        size_t pl = page_left(s);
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

        size_t pl = page_left(s);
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

        if (n + 1 <= sroom) {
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

static int class_of(const Kernel *k) {
    return (k->at - NSLOTS) % STR_CLASSES;
}

static int vskip(const Kernel *k, size_t n) {
    return k->at && (n < 2 || (int)size_class(n) != class_of(k));
}

static int validate_kernel(Kernel *k) {
    Area A = area_new(8), B = area_new(8);
    size_t span = (size_t)(A.hi - A.lo);

    if (k->prim == P_STRSPN || k->prim == P_STRCSPN) {
        static const size_t ps[] = {0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 511, 1000, 4096, 6000};

        for (size_t si = 0; si < NVSETS; si++) {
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

            for (size_t p = 0; p < 300; p++) {
                if (!vspan(k, A.hi - p - 3, p, set1, p + 3)) {
                    return 0;
                }
            }
        }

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

        if (vskip(k, n)) {
            continue;
        }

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

    {
        static const size_t ks[] = {1, 2, 3, 7, 8, 13, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64, 65, 96, 127};
        static const size_t kd[] = {1, 7, 16, 31, 33, 63, 200};
        int two = k->prim == P_MEMCPY || k->prim == P_MEMMOVE || k->prim == P_MEMCMP || k->prim == P_STRCPY || k->prim == P_STRCAT || k->prim == P_STRCMP;

        for (size_t n = 0; n <= 300; n += (n < 140 ? 1 : 7)) {
            for (size_t i = 0; i < sizeof ks / sizeof *ks && !vskip(k, n); i++) {
                for (size_t j = 0; j < (two ? sizeof kd / sizeof *kd : 1); j++) {
                    u8x *s = A.lo + 4096 - ks[i], *d = B.lo + 2 * 4096 - (two ? kd[j] : ks[i]);

                    if (!vcase(k, s, (size_t)(A.hi - s), d, (size_t)(B.hi - d), n)) {
                        return 0;
                    }
                }
            }
        }
    }

    for (size_t n = 0; n <= 8192; n += (n < 300 ? 1 : n < 1100 ? 37 : 511)) {
        if (k->prim == P_STRCAT) {
            break;
        }

        if (vskip(k, n)) {
            continue;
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

            if (k->status == -2) {
                next++;
                continue;
            }

            if (k->stub || (k->at && class_of(k) > (int)size_class(vsizes[nvsizes - 1]))) {
                k->status = 1;
                next++;
                continue;
            }

            int fd[2];
            CHECK(!pipe(fd));
            pid_t pid = fork();
            CHECK(pid >= 0);

            if (!pid) {
                close(fd[0]);
                alarm(120);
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

#define VARIANTS 16
#define TURNS (1u << 20)

typedef struct {
    int prim;
    const char *scenario;
    size_t n, ao, bo;
    char aname[16];
    u8x *s, *d;
    int c;
    const char *set;
    size_t lo;
    int vary, nv;
    u8x *vs[VARIANTS], *vd[VARIANTS];
    size_t vn[VARIANTS];
    int walk;
    size_t stride, places;
    long by[VARIANTS];
    size_t from;
} Cell;

static unsigned char *turns;

static void turns_make(void) {
    uint64_t x = 88172645463325252ull;
    turns = malloc(TURNS);
    CHECK(turns);

    for (size_t i = 0; i < TURNS; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        turns[i] = (unsigned char)(x >> 32);
    }
}

static volatile uintptr_t vzero;
static volatile uintptr_t vsink;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

__attribute__((noinline)) static void run(const Kernel *k, const Cell *c, size_t iters, int lat) {
    uintptr_t acc = 0, off = 0, z = lat ? vzero : 0;
    u8x *const *vs = (u8x *const *)c->vs, *const *vd = (u8x *const *)c->vd;
    const size_t *vn = c->vn;
    const unsigned char *turn = turns;
    size_t from = c->from;
    unsigned nv = (unsigned)c->nv;
#define PICK(OFF) unsigned j = turn[(from + i) % TURNS] * nv >> 8; u8x *s = vs[j] + (OFF), *d = vd[j] + (OFF); size_t n = vn[j]; (void)s; (void)d; (void)n
#define LOOP(CALL) do { if (!lat) { for (size_t i = 0; i < iters; i++) { PICK(0); acc += (uintptr_t)(CALL); } } \
                        else { for (size_t i = 0; i < iters; i++) { PICK(off); uintptr_t r = (uintptr_t)(CALL); acc += r; off = r & z; } } } while (0)

    switch (k->prim) {
    case P_MEMCPY: case P_MEMMOVE: {
        f_cpy f = (f_cpy)k->fn;

        if (c->walk && !lat) {
            u8x *base = c->vs[0];
            size_t stride = c->stride, mask = c->places - 1;
            const long *by = c->by;

            for (size_t i = 0; i < iters; i++) {
                unsigned j = turn[(from + i) % TURNS] * nv >> 8;
                u8x *s = base + (i & mask) * stride;
                acc += (uintptr_t)f(s + by[j], s, vn[j]);
            }
        } else {
            LOOP(f(d, s, n));
        }

        break;
    }

    case P_MEMSET: { f_set f = (f_set)k->fn; int v = c->c; LOOP(f(d, v, n)); break; }
    case P_MEMCMP: { f_cmp f = (f_cmp)k->fn; LOOP((intptr_t)f(s, d, n)); break; }
    case P_STRLEN: { f_len f = (f_len)k->fn; LOOP(f((char *)s)); break; }
    case P_STRCPY: { f_scpy f = (f_scpy)k->fn; LOOP(f((char *)d, (char *)s)); break; }
    case P_STRCAT: { f_scpy f = (f_scpy)k->fn; LOOP((d[n] = 0, f((char *)d, (char *)s))); break; }
    case P_STRCMP: { f_scmp f = (f_scmp)k->fn; LOOP((intptr_t)f((char *)s, (char *)d)); break; }
    case P_STRSPN: case P_STRCSPN: { f_spn f = (f_spn)k->fn; const char *set = c->set; LOOP(f((char *)s, set)); break; }
    case P_MEMCHR: { f_chr f = (f_chr)k->fn; int v = c->c; LOOP(f(s, v, n)); break; }
    case P_STRNLEN: { f_nlen f = (f_nlen)k->fn; size_t more = c->c ? 0 : 64; LOOP(f((char *)s, n + more)); break; }
    }
#undef LOOP
#undef PICK
    vsink += acc;
}

static double measure(Kernel *k, const Cell *c, size_t iters, int lat) {
    install(k);
    uint64_t t0 = now();
    run(k, c, iters, lat);
    uint64_t t1 = now();
    return (double)(t1 - t0) / (double)iters;
}

static double clock_ghz(void) {
    uint64_t x = 0, t0 = now();

    for (long i = 0; i < 50000000; i++) {
        __asm__ volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0" : "+r"(x));
    }

    return 2e8 / (double)(now() - t0);
}

static double ghz_start, ghz_end;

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
    FILE *f = fopen(path, "r");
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

static int pmu_n, pmu_fd[8];
static const char *pmu_ev[8];

static void pmu_open(char *spec) {
    static const char *hw[] = {"cycles", "instructions", "cache-references", "cache-misses", "branches", "branch-misses"};
    char *sv;

    for (char *e = strtok_r(spec, ",", &sv); e; e = strtok_r(0, ",", &sv)) {
        struct { uint32_t type, size; uint64_t config, period, sample_type, read_format, flags; uint32_t wakeup, bp_type; uint64_t config1; } at = {0};
        at.size = sizeof at;
        at.config = ~0ull;
        at.flags = 1 | 1 << 5 | 1 << 6;
        at.read_format = 1 | 2;

        for (unsigned i = 0; i < sizeof hw / sizeof *hw; i++) {
            if (!strcmp(e, hw[i])) {
                at.config = i;
            }
        }

        if (e[0] == 'r' && e[1]) {
            at.type = 4;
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
        syscall(16, pmu_fd[i], 0x2403, 0);
    }

    for (int i = 0; i < pmu_n; i++) {
        syscall(16, pmu_fd[i], 0x2400, 0);
    }
}

static void pmu_stop(char *out, size_t cap, double calls) {
    size_t w = 0;
    out[0] = 0;

    for (int i = 0; i < pmu_n; i++) {
        syscall(16, pmu_fd[i], 0x2401, 0);
    }

    for (int i = 0; i < pmu_n && w < cap; i++) {
        uint64_t v[3] = {0};
        CHECK(read(pmu_fd[i], v, sizeof v) == sizeof v);
        double n = v[2] ? (double)v[0] * (double)v[1] / (double)v[2] : 0;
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

static int samples = 31;
#define POINTS "4,8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,12288,16384"
#define TAIL 0.05

static int sign_rank(int n) {
    double p = 1, below;
    int k = 0;

    for (int i = 0; i < n; i++) {
        p /= 2;
    }

    below = p;

    while (k < n / 2 && below <= TAIL) {
        k++;
        p *= (double)(n - k + 1) / k;
        below += p;
    }

    return k;
}

static void paired(const double *s, const double *ref, int n, double out[2]) {
    double q[64];

    for (int r = 0; r < n; r++) {
        q[r] = s[r] / ref[r];
    }

    qsort(q, n, sizeof *q, cmp_double);
    double med = n & 1 ? q[n / 2] : (q[n / 2 - 1] + q[n / 2]) / 2;
    int k = sign_rank(n);
    out[0] = med;
    out[1] = !k ? -1 : (q[n - k] - med > med - q[k - 1] ? q[n - k] - med : med - q[k - 1]) / med;
}

static uint64_t reseed(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    uint64_t h = 14695981039346656037ull;

    for (const char *q = buf; *q; q++) {
        h = (h ^ (unsigned char)*q) * 1099511628211ull;
    }

    rng_state = h | 1;
    return h;
}

static size_t trace_count(const char *name) {
    for (size_t i = 0; i < sizeof TRACE_ITERS / sizeof *TRACE_ITERS; i++) {
        if (!strcmp(TRACE_ITERS[i].name, name)) {
            return TRACE_ITERS[i].iters;
        }
    }

    fprintf(stderr, "kbench: no count of replays for the trace %s\n", name);
    exit(1);
}

static size_t cell_count(const Cell *c, const char *regime) {
    for (size_t i = 0; i < sizeof CELL_CALLS / sizeof *CELL_CALLS; i++) {
        if (CELL_CALLS[i].n == c->n && !strcmp(CELL_CALLS[i].prim, PN[c->prim]) && !strcmp(CELL_CALLS[i].scenario, c->scenario) &&
            !strcmp(CELL_CALLS[i].regime, regime)) {
            return CELL_CALLS[i].calls;
        }
    }

    fprintf(stderr, "kbench: no count of calls for %s %s %s %zu\n", PN[c->prim], c->scenario, regime, c->n);
    exit(1);
}

static const char *pair_text(const double pq[2], char *buf, size_t cap) {
    if (pq[1] < 0) {
        snprintf(buf, cap, "%.2f:-", (pq[0] - 1) * 100);
    } else {
        snprintf(buf, cap, "%.2f:%.2f", (pq[0] - 1) * 100, pq[1] * 100);
    }

    return buf;
}

static int reference_of(const char *const *names, int n) {
    char t[256], plain[256];
    snprintf(t, sizeof t, "ours/%s.t", base_config->name);
    snprintf(plain, sizeof plain, "ours/%s", base_config->name);

    for (int i = 0; i < n; i++) {
        if (!strcmp(names[i], t)) {
            return i;
        }
    }

    for (int i = 0; i < n; i++) {
        if (!strcmp(names[i], plain)) {
            return i;
        }
    }

    return 0;
}

static int kernel_reference(Kernel **ks, int n) {
    const char *names[1024];

    for (int i = 0; i < n; i++) {
        names[i] = ks[i]->name;
    }

    return reference_of(names, n);
}

static void fastest(const double *v, int n, double out[2]) {
    out[0] = out[1] = v[0];

    for (int i = 1; i < n; i++) {
        if (v[i] < out[0]) {
            out[1] = out[0];
            out[0] = v[i];
        } else if (v[i] < out[1] || i == 1) {
            out[1] = v[i];
        }
    }
}

static int compact;

static const char *num(double v, char *buf, size_t cap) {
    snprintf(buf, cap, v < 10 ? "%.2f" : v < 100 ? "%.1f" : "%.0f", v);
    return buf;
}

static void time_cell(Kernel **all, int nall, Cell *c, const char *regime) {
    int lat = !strcmp(regime, "lat"), nk = 0;
    Kernel *ks[1024];
    CHECK(nall <= 1024 && samples <= 63);

    for (int i = 0; i < nall; i++) {
        if (!all[i]->off) {
            ks[nk++] = all[i];
        }
    }

    size_t calls = cell_count(c, regime);
    uint64_t seed = reseed("cell,%s,%s,%s,%zu,%s", PN[c->prim], c->scenario, regime, c->n, c->aname);
    c->from = seed % TURNS;

    for (int i = 0; i < nk; i++) {
        Kernel *k = ks[i];
        install(k);
        run(k, c, 2, lat);
        k->iters = calls;
    }

    int order[1024], taken = 0;
    int ref = kernel_reference(ks, nk);

    for (; taken < samples; taken++) {
        c->from = (seed + (uint64_t)taken * calls) % TURNS;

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
            k->s[taken] = measure(k, c, calls, lat);
        }
    }

    for (int i = 0; i < nk; i++) {
        paired(ks[i]->s, ks[ref]->s, taken, ks[i]->pq);
    }

    for (int i = 0; i < nk; i++) {
        Kernel *k = ks[i];
        double v[64], two[2];
        memcpy(v, k->s, taken * sizeof *v);
        qsort(v, taken, sizeof *v, cmp_double);
        fastest(k->s, taken, two);
        k->est = two[0];
        k->next = two[1];

        if (!compact) {
            out("%s,%s,%s,%zu,%s,%s,%.4f,%.4f,%zu,,\n", PN[c->prim], c->scenario, regime, c->n, c->aname, k->name, v[0], v[taken / 2], k->iters);
        }
    }

    for (int rep = 0; !compact && pmu_n && rep < 8; rep++) {
        c->from = (seed + (uint64_t)(taken + rep) * calls) % TURNS;

        for (int i = 0; i < nk; i++) {
            Kernel *k = ks[(i * 7 + rep * 3) % nk];
            char pm[256];
            install(k);
            pmu_start();
            uint64_t t0 = now();
            run(k, c, k->iters, lat);
            uint64_t t1 = now();
            pmu_stop(pm, sizeof pm, (double)k->iters);
            out("X,%s,%s,%zu,%s,%s,%.3f,%s\n", PN[c->prim], c->scenario, c->n, c->aname, k->name, (double)(t1 - t0) / (double)k->iters, pm);
        }
    }

    for (int pair = 0; compact && pair < 2; pair++) {
        char line[16384], b[32];
        size_t w = (size_t)snprintf(line, sizeof line, "%s,%s,%s,%s,%zu,%s", pair ? "Q" : "M", PN[c->prim], c->scenario, regime, c->n, c->aname);

        for (int i = 0; i < nall && w < sizeof line - 32; i++) {
            const char *v = all[i]->off ? "" : pair ? pair_text(all[i]->pq, b, sizeof b) : num(all[i]->est, b, sizeof b);
            w += (size_t)snprintf(line + w, sizeof line - w, ",%s", v);
        }

        out("%s\n", line);
    }

    for (int i = 0; !compact && i < nk; i++) {
        char b[32];
        out("Q,%s,%s,%s,%zu,%s,%s,%s\n", PN[c->prim], c->scenario, regime, c->n, c->aname, ks[i]->name, pair_text(ks[i]->pq, b, sizeof b));
    }
}

static size_t *sizes;
static int nsizes;
typedef struct { int ao, bo; char name[16]; } Align;
static Align al2[64], al1[64];
static int nal2, nal1;
static u8x *bufA, *bufB;
static size_t bufcap;

#define AGAIN_SPAN 16384
#define AGAIN_GAP 64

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
static const char *set_names[] = {"set_1", "set_4", "set_16", "set_32", "set_24", "set_40", "set_2", "set_8", "set_64"};
#define NSETS ((int)(sizeof set_names / sizeof *set_names))

static int scenarios(int p, const char **out) {
    switch (p) {
    case P_MEMMOVE: out[0] = "disjoint"; out[1] = "ovl_dst+1"; out[2] = "ovl_dst-1"; out[3] = "ovl_dst+half"; out[4] = "ovl_dst-half"; return 5;
    case P_MEMSET: out[0] = "byte"; out[1] = "zero"; return 2;
    case P_MEMCMP: case P_STRCMP: out[0] = "equal"; out[1] = "diff_first"; out[2] = "diff_last"; return 3;
    case P_STRSPN: case P_STRCSPN: for (int i = 0; i < NSETS; i++) out[i] = set_names[i]; return NSETS;
    case P_MEMCHR: out[0] = "absent"; out[1] = "last"; return 2;
    case P_STRNLEN: out[0] = "nul"; out[1] = "cut"; return 2;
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

static void lay(Cell *c, const Align *al, size_t n, size_t at, long delta) {
    int p = c->prim;
    size_t lens = n + 1, lend = n + 1;

    if (p == P_STRCAT) {
        lend = 2 * n + 1;
    }

    if (p == P_MEMCPY || p == P_MEMMOVE || p == P_MEMSET || p == P_MEMCMP || p == P_MEMCHR) {
        lens = lend = n ? n : 1;
    }

    size_t ao = place(al->ao, lens), bo = place(p == P_MEMSET ? al->ao : al->bo, lend);
    c->ao = ao;
    c->bo = bo;
    u8x *a = bufA + 4096 * 2 + at, *b = bufB + 4096 * 2 + at;
    c->s = a + ao;
    c->d = b + bo;

    switch (p) {
    case P_MEMMOVE:

        if (delta) {
            c->s = a + ((c->n / 2 + 4095) & ~(size_t)4095) + ao;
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
        c->c = !strcmp(c->scenario, "cut");
        break;
    }
}

static long move_by(const Cell *c, size_t n) {
    if (c->prim != P_MEMMOVE || !strcmp(c->scenario, "disjoint")) {
        return 0;
    }

    long half = (long)(n / 2 ? n / 2 : 1);
    return !strcmp(c->scenario, "ovl_dst+1") ? 1 : !strcmp(c->scenario, "ovl_dst-1") ? -1 : !strcmp(c->scenario, "ovl_dst+half") ? half : -half;
}

static void setup(Cell *c, const Align *al) {
    int p = c->prim, moves = move_by(c, c->n) != 0, pe = al->ao < 0 || al->bo < 0, apart = 0, nv = c->vary ? VARIANTS : 1;
    int plain = p == P_MEMCPY || p == P_MEMSET || (p == P_MEMMOVE && !moves);
    int prefix = (p == P_MEMCMP && strcmp(c->scenario, "diff_last")) || (p == P_MEMCHR && !strcmp(c->scenario, "absent"));
    size_t stride = 0, wide = p == P_STRCAT ? 2 * c->n : c->n, taken = 4096 * 4 + c->n / 2 + 2 * wide + 256;
    snprintf(c->aname, sizeof c->aname, "%s", al->name);
    c->walk = 0;

    if (!turns) {
        turns_make();
    }

    if (moves) {
        stride = 64;

        while (stride < c->n + c->n / 2 + 2 * AGAIN_GAP) {
            stride <<= 1;
        }

        size_t places = AGAIN_SPAN / stride < 4 ? 4 : AGAIN_SPAN / stride;
        c->walk = !pe && taken + places * stride <= bufcap && places * stride <= 4 * AGAIN_SPAN;
        c->stride = stride;
        c->places = places;
    } else if (c->vary && !plain && !(prefix && !pe)) {
        stride = pe ? (wide + 2 * AGAIN_GAP + 4096 + 4095) & ~(size_t)4095 : ((wide + 3 * AGAIN_GAP + 63) & ~(size_t)63) | 64;
        nv = (int)(AGAIN_SPAN / stride);
        nv = nv < 2 ? 2 : nv > VARIANTS ? VARIANTS : nv;
        nv = pe && nv > 4 ? 4 : nv;
        apart = taken + (size_t)nv * stride <= bufcap;
        nv = apart ? nv : 1;
    }

    size_t first = c->vary ? c->lo + 1 : c->n, more = c->n - first;
    nv = more + 1 < (size_t)nv ? (int)more + 1 : nv;

    for (int j = nv - 1; j >= 0; j--) {
        size_t n = nv > 1 ? first + more * (size_t)j / (size_t)(nv - 1) : c->n;
        lay(c, al, n, apart ? (size_t)j * stride : 0, move_by(c, n));
        c->vs[j] = c->s;
        c->vd[j] = c->d;
        c->vn[j] = n;
        c->by[j] = move_by(c, n);
    }

    c->nv = nv;
    c->from = 0;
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

#define REACH_STUBS 410
__attribute__((used)) uint64_t kb_reach_count[REACH_STUBS];
__attribute__((used)) void *kb_reach_real[REACH_STUBS];
extern const char kb_reach_stubs[];
__asm__(".pushsection .text\n"
        ".balign 16\n"
        ".globl kb_reach_stubs\n"
        ".hidden kb_reach_stubs\n"
        "kb_reach_stubs:\n"
        ".irp a,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40\n"
        ".irp b,0,1,2,3,4,5,6,7,8,9\n"
        "incq kb_reach_count+80*\\a+8*\\b(%rip)\n"
        "jmp *kb_reach_real+80*\\a+8*\\b(%rip)\n"
        ".balign 16\n"
        ".endr\n"
        ".endr\n"
        ".popsection\n");

static int reach_probe;
static int reach_traces;
static unsigned reach_masks[64][1024];
static char reach_seen[64][1024];
static signed char reach_class[NFAM][64][1024];
static int reached[NFAM];
static uint64_t mixed_reach[REACH_STUBS];
static int mixed_probed;

static void reach_table(struct str_table *t) {
    CHECK(NSLOTS <= 32 && NPOINTERS <= REACH_STUBS);
    *t = base_config->table;
    through_table(t);

    for (int s = 0; s < NPOINTERS; s++) {
        kb_reach_real[s] = ((void **)t)[s];

        if (kb_reach_real[s]) {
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
    run(&k, c, c->nv > 1 ? 256 : 1, 0);
    unsigned mask = 0;

    for (int s = 0; s < NSLOTS; s++) {
        mask |= kb_reach_count[s] ? 1u << s : 0;
    }

    for (int f = 0; f < NFAM; f++) {
        reached[f] = -1;

        for (int cl = 0; cl < STR_CLASSES; cl++) {
            reached[f] = kb_reach_count[NSLOTS + f * STR_CLASSES + cl] ? cl : reached[f];
        }
    }

    return mask;
}

static void reach_off(Kernel **ks, int nk, int probed) {
    for (int i = 0; i < nk; i++) {
        ks[i]->off = ks[i]->stub || (probed && ks[i]->at && !kb_reach_count[ks[i]->at]);
    }
}

static void reach_lines(int p, const char *scenario, const Align *list, int nal) {
    for (int ai = 0; ai < nal && ai < 64; ai++) {
        for (int s = -1; s < NSLOTS + NFAM * STR_CLASSES; s++) {
            char line[8192], name[32];
            size_t w = 0;
            int any = 0, f = s < NSLOTS ? 0 : (s - NSLOTS) / STR_CLASSES, cl = s < NSLOTS ? 0 : (s - NSLOTS) % STR_CLASSES;

            if (s < 0) {
                snprintf(name, sizeof name, "*");
            } else if (s < NSLOTS) {
                snprintf(name, sizeof name, "%s", SLOTN[s]);
            } else {
                snprintf(name, sizeof name, "%s.%d", FAMN[f], cl);
            }

            for (int si = 0; si < nsizes && si < 1024; si++) {
                int hit = s < 0 || (s < NSLOTS ? (int)(reach_masks[ai][si] >> s & 1) : reach_class[f][ai][si] == cl);

                if (reach_seen[ai][si] && hit && w < sizeof line - 32) {
                    w += (size_t)snprintf(line + w, sizeof line - w, "%s%zu", any++ ? " " : "", sizes[si]);
                }
            }

            if (any) {
                out("R,%s,%s,%s,%s,%s\n", PN[p], scenario, list[ai].name, name, line);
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
            w += (size_t)snprintf(line + w, sizeof line - w, "%s%s.%d=%" PRIu64, w ? ";" : "", FAMN[(s - NSLOTS) / STR_CLASSES], (s - NSLOTS) % STR_CLASSES,
                                  kb_reach_count[s]);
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
        int nsc = scenarios(p, sc), classed = 0;
        char rbuf[64];
        snprintf(rbuf, sizeof rbuf, "%s", regimes);
        char *sv;

        for (int i = 0; i < nk; i++) {
            classed |= ks[i]->at != 0;
        }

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
                        if (ovl && (ai >= 3 || list[ai].ao < 0)) {
                            continue;
                        }

                        Cell c = {.prim = p, .scenario = sc[j], .n = n, .lo = si ? sizes[si - 1] : (size_t)-1, .vary = !strcmp(regime, "var")};
                        setup(&c, &list[ai]);
                        unsigned mask = reach_probe || classed ? reach_cell(p, &c) : 0;
                        reach_off(ks, nk, reach_probe || classed);
                        time_cell(ks, nk, &c, regime);

                        if (reach_probe && ai < 64 && si < 1024) {
                            reach_masks[ai][si] = mask;

                            for (int f = 0; f < NFAM; f++) {
                                reach_class[f][ai][si] = (signed char)reached[f];
                            }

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

typedef WRec Rec;
enum { W_MEMCPY, W_MEMMOVE, W_MEMMOVE_OVL, W_MEMSET, W_MEMCMP, W_STRLEN, W_STRCPY, W_STRCAT, W_STRCMP, W_STRSPN, W_STRCSPN, W_MEMCHR, W_MEMCPY_DST,
       W_BCMP, W_BCOPY, W_BZERO, W_MEMPCPY, W_STRNLEN, W_STRNCAT, W_STRLCPY, W_STRLCAT, W_STRPBRK, W_STRSEP, W_STRTOK, W_STRTOK_R, W_MEMMEM, W_STRSTR };

static void *ours_d[D_N];

static inline __attribute__((always_inline)) uint64_t trace_body(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    uint64_t sum = 0;
    void *const *d = ours_d;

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
        case W_STRPBRK: { const char *r = ((f_pbrk)d[D_STRPBRK])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        case W_STRSEP: { char *p = (char *)dst + q->a; dst[q->a + q->n] = src[q->b]; char *r = ((f_sep)d[D_STRSEP])(&p, (const char *)src + q->b); sum += p ? (uint64_t)(p - r) : 0; break; }
        case W_STRTOK: { dst[q->a + q->n] = src[q->b]; char *r = ((f_tok)d[D_STRTOK])((char *)dst + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; break; }
        case W_STRTOK_R: { char *last; dst[q->a + q->n] = src[q->b]; char *r = ((f_tok_r)d[D_STRTOK_R])((char *)dst + q->a, (const char *)src + q->b, &last); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; break; }
        }
    }

    return sum;
}

typedef struct {
    char name[128];
    struct str_table t;
    void *d[D_N];
    int ours;
    struct str_table *tgt;
    int on;
    double s[64], ghz[64];
    size_t iters;
    uint64_t sum;
} Table;

static Table tables[64];

static void table_install(const Table *x) {
    *(x->tgt ? x->tgt : &str_table) = x->t;
}

static int ntables;
static const char *table_specs[16];
static int slot_pointer(const char *slot);
static int ntable_specs;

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

static void *lib_fn(const char *prefix, int p, int *absent) {
    char want[2][96];
    snprintf(want[0], sizeof want[0], "%s%s", prefix, PN[p]);
    snprintf(want[1], sizeof want[1], "%s__%s", prefix, PN[p]);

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

    for (unsigned a = 0; a < kl_nalts; a++) {
        char origin[64];
        snprintf(origin, sizeof origin, "alt/%s", kl_alts[a].name);

        for (unsigned c = 0; c < kl_alts[a].nconfigs; c++) {
            unsigned n = kl_alts[a].configs[c].needs;

            if (((n & STR_SSE42 ? F_SSE42 : 0) | (n & STR_AVX2 ? F_AVX2 : 0) | (n & STR_AVX512 ? F_AVX512 : 0)) & ~host) {
                continue;
            }

            Table *x = &tables[ntables++];
            CHECK(ntables <= (int)(sizeof tables / sizeof *tables));
            snprintf(x->name, sizeof x->name, "alt/%s/%s", kl_alts[a].name, kl_alts[a].configs[c].name);
            x->t = kl_alts[a].configs[c].table;
            x->tgt = kl_alts[a].table;
            x->ours = 1;
            derived_of(origin, x->d);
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
        char buf[8192], *sv;
        snprintf(buf, sizeof buf, "%s", table_specs[i]);
        char *eq = strchr(buf, '='), *colon = eq ? strchr(eq, ':') : 0;
        CHECK(eq && colon);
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
        through_table(&x->t);

        for (char *a = strtok_r(colon + 1, ",", &sv); a; a = strtok_r(0, ",", &sv)) {
            char *e = strchr(a, '=');
            CHECK(e);
            *e = 0;
            int slot = slot_pointer(a), done = 0;
            size_t *set = !strcmp(a, "scan_tables") ? &x->t.scan_tables : !strcmp(a, "fill_probe") ? &x->t.fill_probe : !strcmp(a, "copy_probe") ? &x->t.copy_probe : 0;

            if (set) {
                *set = !strcmp(e + 1, "never") ? SIZE_MAX : (size_t)strtoull(e + 1, 0, 10);
                continue;
            }

            CHECK(slot >= 0);

            for (unsigned j = 0; slot >= NSLOTS && j < str_nkernels; j++) {
                if ((int)str_kernels[j].family == (slot - NSLOTS) / STR_CLASSES && !strcmp(str_kernels[j].name, e + 1)) {
                    ((void **)&x->t)[slot] = kernel_fn(&str_kernels[j]);
                    done = 1;
                }
            }

            for (unsigned j = 0; j < kl_nslots; j++) {
                if (kl_slots[j].slot == slot && !strcmp(kl_slots[j].name, e + 1)) {
                    ((void **)&x->t)[slot] = kl_slots[j].fn;
                    done = 1;
                }
            }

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

static const char *WN[] = {"memcpy", "memmove", "memmove_ovl", "memset", "memcmp", "strlen", "strcpy", "strcat", "strcmp", "strspn", "strcspn", "memchr",
                           "memcpy_dst", "bcmp", "bcopy", "bzero", "mempcpy", "strnlen", "strncat", "strlcpy", "strlcat", "strpbrk", "strsep", "strtok",
                           "strtok_r", "memmem", "strstr"};

static inline __attribute__((always_inline)) uint64_t tsc_begin(void) {
    uint32_t lo, hi;
    __asm__ volatile("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi) : : "memory");
    return (uint64_t)hi << 32 | lo;
}

static inline __attribute__((always_inline)) uint64_t tsc_end(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) : : "rcx", "memory");
    return (uint64_t)hi << 32 | lo;
}

static inline __attribute__((always_inline)) uint64_t mixed_body(const struct str_table *t, void *const *d, const Rec *recs, uint64_t count, u8x *src, u8x *dst,
                                                                 uint32_t *cyc) {
    uint64_t sum = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];
        uint64_t t0 = cyc ? tsc_begin() : 0;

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
        case W_MEMCHR: { const u8x *r = (t->memchr)(src + q->a, (int)q->b, q->n);  sum += r ? (uint64_t)(r - (src + q->a)) : q->n; break; }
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

        if (cyc) {
            cyc[i] = (uint32_t)(tsc_end() - t0);
        }
    }

    return sum;
}

#define STAND(K)                                                                                                                                    \
    __attribute__((noinline, aligned(64))) static uint64_t trace_run_##K(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {  \
        __asm__ volatile(".skip " #K " * 16, 0x90");                                                                                            \
        return trace_body(k, recs, count, src, dst);                                                                                            \
    }                                                                                                                                           \
    __attribute__((noinline, aligned(64))) static uint64_t mixed_run_##K(const struct str_table *t, void *const *d, const Rec *recs,              \
                                                                       uint64_t count, u8x *src, u8x *dst) {                                     \
        __asm__ volatile(".skip " #K " * 16, 0x90");                                                                                            \
        return mixed_body(t, d, recs, count, src, dst, 0);                                                                                      \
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

__attribute__((noinline, aligned(64))) static uint64_t mixed_timed(const Table *x, const Rec *recs, uint64_t count, u8x *src, u8x *dst, uint32_t *cyc) {
    return mixed_body(&x->t, x->d, recs, count, src, dst, cyc);
}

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

static const char *tabfilter;

static int table_wanted(const char *name) {
    if (!tabfilter) {
        return 1;
    }

    char buf[1024], *sv;
    snprintf(buf, sizeof buf, "%s", tabfilter);

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
        if (!strcmp(t, name)) {
            return 1;
        }
    }

    return 0;
}

static int table_rank(const char *name) {
    char buf[1024], *sv;
    int r = 0;
    snprintf(buf, sizeof buf, "%s", tabfilter ? tabfilter : "");

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv), r++) {
        if (!strcmp(t, name)) {
            return r;
        }
    }

    return -1;
}

static int ab_mode;

static double ab_flips(const double *v, int n, double sign, uint64_t seed) {
    double observed = 0;

    for (int i = 0; i < n; i++) {
        observed += sign * v[i];
    }

    double tolerance = 1e-14 * (fabs(observed) > 1 ? fabs(observed) : 1);
    uint64_t extreme = 0, total = n <= 20 ? 1ull << n : 200000;

    for (uint64_t m = 0; m < total; m++) {
        double sum = 0;

        for (int i = 0; i < n; i++) {
            if (n > 20) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
            }

            sum += ((n <= 20 ? m >> i : seed) & 1) ? v[i] : -v[i];
        }

        extreme += sum <= observed + tolerance;
    }

    return n <= 20 ? (double)extreme / (double)total : (double)(extreme + 1) / (double)(total + 1);
}

static const char *once_table, *ab_trace_path;
static int ab_cpu = -1;

static void once_trace(const char *name, const Rec *recs, uint64_t count, u8x *src, u8x *dst, const u8x *image, size_t dsz) {
    Table *x = 0, *stand = 0;

    for (int i = 0; i < ntables; i++) {
        x = !strcmp(tables[i].name, once_table) ? &tables[i] : x;
        stand = !strcmp(tables[i].name, "noop") ? &tables[i] : stand;
    }

    CHECK(x && stand);
    size_t iters = trace_count(name);
    double t[3] = {0, 0, 0};

    for (int j = -2; j < 3; j++) {
        Table *y = j == -1 || j == 1 ? x : stand;

        if (y->ours) {
            table_install(y);
        }

        memcpy(dst, image, dsz);
        uint64_t a = now();

        for (size_t it = 0; it < (j < 0 ? 1 : iters); it++) {
            vsink += mixed_run(y, recs, count, src, dst);
        }

        if (j >= 0) {
            t[j] = (double)(now() - a);
        }
    }

    out("ONCE,%s,%s,%.1f,%.1f\n", name, once_table, t[1], (t[0] + t[2]) / 2);
}

static int ab_in_process;
static size_t ab_src_size, ab_dst_size;
static void *ab_maps[512];
static int ab_nmaps;
static u8x *ab_block_src, *ab_block_dst;

static void ab_block_map(const u8x *src0) {
    ab_block_src = mmap(0, ab_src_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ab_block_dst = mmap(0, ab_dst_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(ab_block_src != MAP_FAILED && ab_block_dst != MAP_FAILED && ab_nmaps + 2 <= (int)(sizeof ab_maps / sizeof *ab_maps));
    ab_maps[ab_nmaps++] = ab_block_src;
    ab_maps[ab_nmaps++] = ab_block_dst;
    memcpy(ab_block_src, src0, ab_src_size);
}

static double ab_inrun(const char *name, const Rec *recs, uint64_t count, const u8x *src0, const u8x *image, size_t reset, const char *table, double *st) {
    Table *x = 0, *stand = 0;

    for (int i = 0; i < ntables; i++) {
        x = !strcmp(tables[i].name, table) ? &tables[i] : x;
        stand = !strcmp(tables[i].name, "noop") ? &tables[i] : stand;
    }

    CHECK(x && stand);

    if (ab_in_process == 1) {
        ab_block_map(src0);
    }

    u8x *src = ab_block_src, *dst = ab_block_dst;
    size_t iters = trace_count(name);
    double t[3] = {0, 0, 0};

    for (int j = -2; j < 3; j++) {
        Table *y = j == -1 || j == 1 ? x : stand;

        if (y->ours) {
            table_install(y);
        }

        memcpy(dst, image, reset);
        uint64_t a = now();

        for (size_t it = 0; it < (j < 0 ? 1 : iters); it++) {
            vsink += mixed_run(y, recs, count, src, dst);
        }

        if (j >= 0) {
            t[j] = (double)(now() - a);
        }
    }

    *st = (t[0] + t[2]) / 2;
    return t[1];
}

static double ab_child(const char *name, const char *table, double *stand) {
    char cpu[16], *argv[64];
    int argc = 0, fd[2];
    snprintf(cpu, sizeof cpu, "%d", ab_cpu);
    argv[argc++] = "kbench";

    if (ab_cpu >= 0) {
        argv[argc++] = "--cpu";
        argv[argc++] = cpu;
    }

    argv[argc++] = "--trace";
    argv[argc++] = (char *)ab_trace_path;
    argv[argc++] = "--traces";
    argv[argc++] = (char *)name;
    argv[argc++] = "--libs";
    argv[argc++] = "--once";
    argv[argc++] = (char *)table;

    for (int i = 0; i < ntable_specs; i++) {
        argv[argc++] = "--table";
        argv[argc++] = (char *)table_specs[i];
    }

    argv[argc] = 0;
    fflush(stdout);
    CHECK(!pipe(fd));
    pid_t pid = fork();
    CHECK(pid >= 0);

    if (!pid) {
        FILE *null = fopen("/dev/null", "w");
        dup2(fd[1], 1);
        dup2(null ? fileno(null) : fd[1], 2);
        close(fd[0]);
        close(fd[1]);
        execv("/proc/self/exe", argv);
        _exit(127);
    }

    close(fd[1]);
    char buf[1 << 16];
    size_t got = 0;

    for (ssize_t r; got < sizeof buf - 1 && (r = read(fd[0], buf + got, sizeof buf - 1 - got)) > 0;) {
        got += (size_t)r;
    }

    buf[got] = 0;
    close(fd[0]);
    int status;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
    char *line = strstr(buf, "\nONCE,");
    double x;
    CHECK(line);
    line = strchr(line + 6, ',');
    CHECK(line && (line = strchr(line + 1, ',')) && sscanf(line + 1, "%lf,%lf", &x, stand) == 2 && x > 0);
    return x;
}

static void ab_trace(const char *name, const Rec *recs, uint64_t count, u8x *src, u8x *dst, const u8x *image, size_t dsz) {
    enum { MIN_RUNS = 30, MAX_RUNS = 120 };
    Table *side[2] = {0, 0};
    uint64_t used = 0;
    int looks[16], nlooks = 0;
    double logs[MAX_RUNS / 2];
    (void)dst;

    for (uint64_t i = 0; i < count; i++) {
        used |= 1ull << rec_slot(recs[i].op);
    }

    Table *want[2] = {0, 0};
    int nwant = 0;

    for (int i = 0; i < ntables; i++) {
        if (strcmp(tables[i].name, "noop") && table_runs(&tables[i], used) && table_wanted(tables[i].name)) {
            side[!strncmp(tables[i].name, "ours/", 5)] = &tables[i];
            want[nwant < 2 ? nwant : 1] = &tables[i];
            nwant++;
        }
    }

    if (nwant == 2 && !side[0]) {
        int first = table_rank(want[0]->name) > table_rank(want[1]->name);
        side[0] = want[first];
        side[1] = want[!first];
    }

    CHECK(side[1] && ab_trace_path);
    side[0] = side[0] ? side[0] : side[1];

    for (int b = MIN_RUNS / 2; b < MAX_RUNS / 2; b = (int)ceil(b * 1.5) > b + 1 ? (int)ceil(b * 1.5) : b + 1) {
        looks[nlooks++] = 2 * b;
    }

    looks[nlooks++] = MAX_RUNS;
    double alpha = 0.05 / nlooks;
    reseed("ab,%s", name);
    out("ABK,%s,%s,%s,%d,%g,noop\n", name, side[0]->name, side[1]->name, nlooks, alpha);

    double sum[2] = {0, 0}, stands = 0;

    for (int b = -1, nb = 0, look = 0; b < MAX_RUNS / 2; b++) {
        static const int lrrl[4] = {0, 1, 1, 0}, rllr[4] = {1, 0, 0, 1};
        const int *order = rnd() & 1 ? rllr : lrrl;
        double t[2][2], s[2][2];
        int k[2] = {0, 0};

        if (ab_in_process == 2) {
            ab_block_map(src);
        }

        for (int j = 0; j < 4; j++) {
            int x = order[j];
            t[x][k[x]] = ab_in_process ? ab_inrun(name, recs, count, src, image, dsz, side[x]->name, &s[x][k[x]]) : ab_child(name, side[x]->name, &s[x][k[x]]);
            k[x]++;
        }

        if (b < 0) {
            continue;
        }

        logs[nb++] = (log(t[1][0]) + log(t[1][1]) - log(t[0][0]) - log(t[0][1])) / 2;
        out("ABB,%s,%d,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", name, nb, order == lrrl ? "lrrl" : "rllr", t[0][0], t[0][1], t[1][0], t[1][1], s[0][0], s[0][1],
            s[1][0], s[1][1]);
        sum[0] += t[0][0] + t[0][1];
        sum[1] += t[1][0] + t[1][1];
        stands += s[0][0] + s[0][1] + s[1][0] + s[1][1];

        if (2 * nb != looks[look]) {
            continue;
        }

        double fast = ab_flips(logs, nb, 1, 0x9e3779b97f4a7c15ull ^ (uint64_t)nb), slow = ab_flips(logs, nb, -1, 0x94d049bb133111ebull ^ (uint64_t)nb);
        const char *verdict = fast <= alpha ? "faster" : slow <= alpha ? "slower" : ++look == nlooks ? "same" : 0;
        out("AB,%s,%d,%.4f,%.6g,%.6g,%s\n", name, 2 * nb, 100 * (sum[1] - sum[0]) / (sum[0] - stands / 2), fast, slow, verdict ? verdict : "-");
        fflush(stdout);

        if (verdict) {
            break;
        }
    }

    for (int i = 0; i < ab_nmaps; i++) {
        munmap(ab_maps[i], i % 2 ? ab_dst_size : ab_src_size);
    }

    ab_nmaps = 0;
}

static const char *calls_file;
static int calls_reps = 31;

static void calls_trace(const char *name, const Rec *recs, uint64_t count, u8x *src, u8x *dst, const u8x *image, size_t dsz) {
    Table *side[3] = {0, 0, 0};
    uint64_t used = 0;

    for (uint64_t i = 0; i < count; i++) {
        used |= 1ull << rec_slot(recs[i].op);
    }

    for (int i = 0; i < ntables; i++) {
        if (!strcmp(tables[i].name, "noop")) {
            side[2] = &tables[i];
        } else if (table_runs(&tables[i], used) && table_wanted(tables[i].name)) {
            side[!strncmp(tables[i].name, "ours/", 5)] = &tables[i];
        }
    }

    CHECK(side[0] && side[1] && side[2]);
    uint32_t *best = malloc(3 * count * sizeof *best), *cyc = malloc(count * sizeof *cyc);
    CHECK(best && cyc);
    memset(best, 0xff, 3 * count * sizeof *best);
    reseed("calls,%s", name);

    for (int r = 0; r < calls_reps; r++) {
        int order[3] = {0, 1, 2};

        for (int i = 2; i > 0; i--) {
            int j = (int)(rnd() % (unsigned)(i + 1)), x = order[i];
            order[i] = order[j];
            order[j] = x;
        }

        for (int j = 0; j < 3; j++) {
            Table *x = side[order[j]];
            uint32_t *b = best + (size_t)order[j] * count;

            if (x->ours) {
                table_install(x);
            }

            memcpy(dst, image, dsz);
            vsink += mixed_timed(x, recs, count, src, dst, cyc);

            for (uint64_t i = 0; i < count; i++) {
                b[i] = cyc[i] < b[i] ? cyc[i] : b[i];
            }
        }
    }

    FILE *f = fopen(calls_file, "wb");
    CHECK(f);
    fprintf(f, "STRCALLS,1,%s,%" PRIu64 ",%d,%.6f,%s,%s,%s,", name, count, calls_reps, tsc_ghz, side[0]->name, side[1]->name, side[2]->name);

    for (size_t i = 0; i < sizeof WN / sizeof *WN; i++) {
        fprintf(f, "%s%s", i ? ";" : "", WN[i]);
    }

    fputc('\n', f);

    for (uint64_t i = 0; i < count; i++) {
        uint32_t row[7] = {recs[i].op, recs[i].n, (uint32_t)recs[i].a, (uint32_t)recs[i].b, best[i], best[count + i], best[2 * count + i]};
        CHECK(fwrite(row, sizeof row, 1, f) == 1);
    }

    CHECK(!fclose(f));
    out("CALLS,%s,%s,%" PRIu64 ",%d\n", name, calls_file, count, calls_reps);
    free(best);
    free(cyc);
}

static void tables_trace(const char *name, const Rec *recs, uint64_t count, u8x *src, u8x *dst, const u8x *image, size_t dsz, int passes) {
    time_t t0 = time(0);
    uint64_t used = 0;
    int ref = -1, non = 0;

    for (uint64_t i = 0; i < count; i++) {
        used |= 1ull << rec_slot(recs[i].op);
    }

    if (reach_traces && !strcmp(name, "mixed")) {
        static Table rx;
        memset(&rx, 0, sizeof rx);
        reach_table(&rx.t);
        rx.ours = 1;
        derived_of("ours", rx.d);
        table_install(&rx);
        memcpy(dst, image, dsz);
        vsink += mixed_run(&rx, recs, count, src, dst);
        reach_trace_line(name, count);
        memcpy(mixed_reach, kb_reach_count, sizeof mixed_reach);
        mixed_probed = 1;
    }

    for (int i = 0; i < ntables; i++) {
        Table *x = &tables[i];
        x->on = table_runs(x, used) && table_wanted(x->name);

        if (!x->on) {
            continue;
        }

        non++;

        if (x->ours) {
            table_install(x);
        }

        memcpy(dst, image, dsz);
        x->sum = mixed_run(x, recs, count, src, dst);

        if (!strcmp(x->name, "glibc/dispatch")) {
            ref = i;
        }
    }

    size_t iters = trace_count(name);

    for (int i = 0; i < ntables; i++) {
        tables[i].iters = iters;
    }

    reseed("tables,%s", name);

    for (int i = 0; i < ntables; i++) {
        if (tables[i].on && ref >= 0 && strcmp(tables[i].name, "noop") && tables[i].sum != tables[ref].sum) {
            fprintf(stderr, "TABLES %s: %s checksum %" PRIu64 " != glibc %" PRIu64 "\n", name, tables[i].name, tables[i].sum, tables[ref].sum);
        }
    }

    int order[64], np = passes < 63 ? passes : 63;
    const char *names[64];

    for (int i = 0; i < ntables; i++) {
        names[i] = tables[i].on ? tables[i].name : "";
    }

    int lref = reference_of(names, ntables);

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

        if (tables[lref].on) {
            double pq[2];
            char b[32];
            paired(tables[i].s, tables[lref].s, np, pq);
            out("QT,lib,%s,%s,%s\n", name, tables[i].name, pair_text(pq, b, sizeof b));
        }
    }

    fflush(stdout);
    fprintf(stderr, "trace %s: %d tables, %ld s\n", name, non, (long)(time(0) - t0));
}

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

static int trace_prim(const char *full) {
    char name[64];
    snprintf(name, sizeof name, "%s", full);
    char *slash = strchr(name, '/');

    if (slash) {
        *slash = 0;
    }

    static const struct { const char *t; int p; } map[] = {{"memcpy", P_MEMCPY}, {"memmove", P_MEMMOVE}, {"memset", P_MEMSET}, {"memcmp", P_MEMCMP},
        {"strlen", P_STRLEN}, {"strcpy", P_STRCPY}, {"strcat", P_STRCAT}, {"strcmp", P_STRCMP}, {"strspn", P_STRSPN}, {"strcspn", P_STRCSPN},
        {"memchr", P_MEMCHR}, {"strnlen", P_STRNLEN}, {"strspn_long", P_STRSPN}, {"strcspn_long", P_STRCSPN}, {"strcspn_one", P_STRCSPN},
        {"strpbrk", P_STRCSPN}, {"strsep", P_STRCSPN}, {"strtok", P_STRSPN}, {"strtok_r", P_STRCSPN}};

    for (size_t i = 0; i < sizeof map / sizeof *map; i++) {
        if (!strcmp(map[i].t, name)) {
            return map[i].p;
        }
    }

    return -1;
}

static size_t written(const Rec *recs, uint64_t count, size_t dsz) {
    size_t end = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];
        size_t e = 0;

        switch (q->op) {
        case W_MEMCPY: case W_MEMMOVE: case W_MEMSET: e = q->b + q->n; break;
        case W_MEMMOVE_OVL: case W_MEMCPY_DST: e = (q->a > q->b ? q->a : q->b) + q->n; break;
        case W_STRCPY: case W_STRCAT: e = dsz; break;
        }

        if (e > end) {
            end = e;
        }
    }

    end = (end + 63) & ~(size_t)63;
    return end < dsz ? end : dsz;
}

static int trace_wanted(const char *name);

static void load_workload(const char *path, Workload *w, int *zero) {
    FILE *f = fopen(path, "rb");
    CHECK(f);
    char magic[4];
    uint32_t version, ntraces;
    memset(w, 0, sizeof *w);
    CHECK(fread(magic, 1, 4, f) == 4 && !memcmp(magic, "STRW", 4));
    CHECK(fread(&version, 4, 1, f) == 1 && fread(&w->src_size, 8, 1, f) == 1 && fread(&w->dst_size, 8, 1, f) == 1 && fread(&ntraces, 4, 1, f) == 1 &&
          version >= 1 && version <= 3 && ntraces <= sizeof w->traces / sizeof *w->traces);

    if (version == 3) {
        CHECK(fread(&w->src_zeros, 8, 1, f) == 1 && fread(&w->dst_zeros, 8, 1, f) == 1);
    }

    *zero = version == 2;
    CHECK((w->src = calloc(1, w->src_size + 1)) && (w->dst = calloc(1, w->dst_size + 1)));

    if (version != 2) {
        CHECK(fread(w->src, 1, w->src_size, f) == w->src_size && fread(w->dst, 1, w->dst_size, f) == w->dst_size);
    }

    for (uint32_t t = 0; t < ntraces; t++) {
        WTrace *x = &w->traces[w->ntraces];
        uint32_t nl;
        CHECK(fread(&nl, 4, 1, f) == 1 && nl < sizeof x->name && fread(x->name, 1, nl, f) == nl);
        x->name[nl] = 0;
        CHECK(fread(&x->count, 8, 1, f) == 1);

        if (!trace_wanted(x->name)) {
            CHECK(!fseeko(f, (off_t)(x->count * sizeof *x->recs), SEEK_CUR));
            continue;
        }

        w->ntraces++;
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
    ab_src_size = ssz;
    ab_dst_size = dsz;

    Kernel **ks = malloc(NK * sizeof *ks);
    derived_of("ours", ours_d);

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
            if (calls_file) {
                calls_trace(name, recs, count, src, dst, image, reset);
            } else if (once_table) {
                once_trace(name, recs, count, src, dst, image, reset);
            } else if (ab_mode) {
                ab_trace(name, recs, count, src, dst, image, reset);
            } else {
                tables_trace(name, recs, count, src, dst, image, reset, passes);
            }
        }

        if (p < 0 || !want_prim[p] || !count || tables_only) {
            continue;
        }

        int nk = 0, classed = 0;
        int derived = !strcmp(name, "strpbrk") || !strcmp(name, "strsep") || !strcmp(name, "strtok") || !strcmp(name, "strtok_r");

        for (int i = 0; i < NK; i++) {
            if (K[i].prim == p && kernel_wanted(&K[i]) && (!derived || (K[i].ours && !K[i].tgt))) {
                ks[nk++] = &K[i];
                classed |= K[i].at != 0;
            }
        }

        if (reach_traces || classed) {
            static Kernel rk;
            memset(&rk, 0, sizeof rk);
            reach_table(&rk.table);
            rk.prim = p;
            rk.ours = 1;
            rk.fn = ((void **)&rk.table)[p];
            install(&rk);
            memcpy(dst, image, reset);
            vsink += trace_run(&rk, recs, count, src, dst);
            int all = nk;
            nk = 0;

            for (int i = 0; i < all; i++) {
                if (!ks[i]->at || kb_reach_count[ks[i]->at]) {
                    ks[nk++] = ks[i];
                }
            }

            if (reach_traces) {
                reach_trace_line(name, count);
            }
        }

        uint64_t want = 0;
        int have_want = 0;
        time_t t0 = time(0);

        for (int i = 0; i < nk; i++) {
            Kernel *k = ks[i];
            install(k);
            memcpy(dst, image, reset);
            uint64_t sum = trace_run(k, recs, count, src, dst);

            if (!have_want && !strcmp(k->origin, "glibc")) {
                want = sum, have_want = 1;
            }

            k->sum = sum;
        }

        size_t iters = trace_count(name);

        for (int i = 0; i < nk; i++) {
            ks[i]->iters = iters;
        }

        reseed("trace,%s", name);

        for (int i = 0; i < nk; i++) {
            if (have_want && ks[i]->sum != want && !ks[i]->stub) {
                fprintf(stderr, "TRACE %s: %s checksum %" PRIu64 " != glibc %" PRIu64 "\n", name, ks[i]->name, ks[i]->sum, want);
            }
        }

        int order[1024], ref = kernel_reference(ks, nk);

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
            double pq[2];
            char b[32];
            paired(ks[i]->s, ks[ref]->s, np, pq);
            out("QT,%s,%s,%s,%s\n", PN[p], name, ks[i]->name, pair_text(pq, b, sizeof b));

            if (!strcmp(name, PN[p])) {
                ks[i]->own = v[np / 2];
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
    fprintf(f, "{\n \"brand\": \"%s\",\n \"features\": %u,\n \"clock_ghz\": [%.3f, %.3f],\n \"ours_config\": \"%s\",\n \"stand\": %d,\n \"glibc\": {",
            brand, host, ghz_start, ghz_end, base_config->name, stand);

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

#define PLAN_VERSION 30

static time_t plan_t0;

static void phase_load(void);

static void phase(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void phase(const char *fmt, ...) {
    char what[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    va_end(ap);
    phase_load();
    long t = (long)(time(0) - plan_t0);
    fprintf(stderr, "strbench: %4ld s  %s\n", t, what);
    out("P,%ld,%s\n", t, what);
    fflush(stdout);
}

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
    int centaur = r[1] == 0x746e6543 || r[1] == 0x68532020;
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

static unsigned long long nb_idle[1024], nb_total[1024];
static int nb_cpu = -1;

static void neighbours_start(int cpu) {
    nb_cpu = cpu_times(nb_idle, nb_total, 1024) > cpu ? cpu : -1;
}

static void neighbours_since(const unsigned long long *idle0, const unsigned long long *total0, double busy[2]) {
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
            if (c != nb_cpu && (g ? l3[c] && !sib[c] : sib[c]) && total[c] > total0[c]) {
                i += idle[c] - idle0[c];
                t += total[c] - total0[c];
            }
        }

        busy[g] = t ? 100.0 * (1.0 - (double)i / (double)t) : -1;
    }
}

static void neighbours_busy(double busy[2]) {
    neighbours_since(nb_idle, nb_total, busy);
}

static unsigned long long ph_idle[1024], ph_total[1024];
static int ph_on;

static void phase_load(void) {
    if (nb_cpu < 0) {
        return;
    }

    if (ph_on) {
        double busy[2];
        neighbours_since(ph_idle, ph_total, busy);
        out("PB,%.1f,%.1f\n", busy[0], busy[1]);
    }

    ph_on = cpu_times(ph_idle, ph_total, 1024) > nb_cpu;
}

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

    if (!uname(&u)) {
        fact("uname", "%s %s %s %s", u.sysname, u.release, u.version, u.machine);
    }

    fact("cpu", "%d", cpu);
    fact("core_type", "0x%x", type);
    fact("brand", "%s", brand);
    fact("cpus.allowed", "%d", allowed);

    if (read_line("/sys/devices/system/cpu/online", 0, v, sizeof v)) {
        fact("cpus.online", "%s", v);
    }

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

    fact("features", "%#x", host);

    for (int sl = 0; sl < NSLOTS; sl++) {
        char key[64];
        snprintf(key, sizeof key, "ours.slot.%s", SLOTN[sl]);
        fact(key, "%s", slot_fn_name(sl, ((void *const *)&base_config->table)[sl]));
    }

    fact("ours.host", "%#x", ours_host());
    fact("ours.config", "%s", ours_config()->name);

    if (as_facts != ~0u) {
        fact("ours.as", "%#x", as_facts);
    }

    fact("ours.params", "scan_tables=%zu;fill_probe=%zu;copy_probe=%zu", base_config->table.scan_tables, base_config->table.fill_probe,
         base_config->table.copy_probe);

    for (int f = 0; f < NFAM; f++) {
        void *const *cl = family_slots(&base_config->table, f);
        char line[1024];
        size_t w = 0;

        for (int c = 0, from = 0; c < STR_CLASSES; c++) {
            if (cl[c] && (c + 1 == STR_CLASSES || cl[c + 1] != cl[c])) {
                const struct str_kernel *kn = kernel_of(cl[c]);
                w += (size_t)snprintf(line + w, sizeof line - w, "%s%s:%d-%d", w ? ";" : "", kn ? kn->name : "?", from, c);
            }

            from = c + 1 < STR_CLASSES && cl[c + 1] != cl[c] ? c + 1 : from;
        }

        char key[32];
        snprintf(key, sizeof key, "ours.%s", FAMN[f]);
        fact(key, "%s", line);
    }

    for (int p = 0; p < P_N; p++) {
        char key[64];
        snprintf(key, sizeof key, "glibc.%s", PN[p]);
        fact(key, "%s", glibc_variant(resolved_glibc(kl_glibc_entries[p])));
    }

    kl_glibc_facts(v, sizeof v);
    fact("glibc.facts", "{%s}", v);
}

#define TUNE_GAIN 0.03

static const size_t PROBES[] = {2048, 4096, 8192, 16384};
#define NPROBES ((int)(sizeof PROBES / sizeof *PROBES))

static int grid_candidates(int f, unsigned c, Kernel *ks) {
    int nk = 0;

    for (unsigned i = 0; i < str_nkernels; i++) {
        const struct str_kernel *kn = &str_kernels[i];

        if ((int)kn->family != f || (kernel_needs(kn) & ~host) || c < kn->from || c > kn->to) {
            continue;
        }

        int probe = !strncmp(kn->name, "copy_no_probe_avx2", 18) || !strncmp(kn->name, "fill_probe_avx2", 15);

        for (int v = 0; v < (probe ? NPROBES : 1); v++) {
            Kernel *k = &ks[nk++];
            memset(k, 0, sizeof *k);
            k->origin = "ours";
            k->prim = prim_of_family(f);
            k->ours = 1;
            k->table = base_config->table;
            k->fn = kernel_fn(kn);
            snprintf(k->name, sizeof k->name, "%s", kn->name);

            if (probe) {
                *(f == FILLS ? &k->table.fill_probe : &k->table.copy_probe) = PROBES[v];
                snprintf(k->name, sizeof k->name, "%s+%s=%zu", kn->name, f == FILLS ? "fill_probe" : "copy_probe", PROBES[v]);
            }
        }
    }

    return nk;
}

#define GRID_TO 23

typedef struct {
    uint32_t n, s, d;
} GridCall;

static size_t grid_calls(int f, unsigned c, GridCall *calls, size_t cap, size_t hi, size_t *bytes_out) {
    size_t lo = (size_t)1 << c, ncalls = 0, bytes = 0;
    reseed("grid,%s,%u", FAMN[f], c);

    while (bytes < GRID_BYTES && ncalls < cap) {
        GridCall *g = &calls[ncalls++];
        size_t n = lo + 1 + rnd() % lo, so = rnd() % 4096, other = rnd();

        if (f == 1) {
            g->s = (uint32_t)(hi + 4096 + so);
            g->d = (uint32_t)(g->s - (1 + other % (n - 1)));
        } else if (f == 2) {
            g->s = (uint32_t)so;
            g->d = (uint32_t)(g->s + 1 + other % (n - 1));
        } else {
            g->s = (uint32_t)so;
            g->d = (uint32_t)(other % 4096);
        }

        g->n = (uint32_t)n;
        bytes += n;
    }

    *bytes_out = bytes;
    return ncalls;
}

static void grid_pass(const Kernel *x, int f, u8x *a, u8x *b, const GridCall *calls, size_t ncalls) {
    u8x *src = a, *dst = f == 1 || f == 2 ? a : b;

    for (size_t i = 0; i < ncalls; i++) {
        if (f == FILLS) {
            vsink += (uintptr_t)((f_set)x->fn)(dst + calls[i].d, 0x5a, calls[i].n);
        } else if (f == CMPS) {
            vsink += (uintptr_t)((f_kcmp)x->fn)(src + calls[i].s, dst + calls[i].d, calls[i].n);
        } else if (f == CHRS) {
            vsink += (uintptr_t)((f_kchr)x->fn)(src + calls[i].s, 0x5a, calls[i].n);
        } else {
            vsink += (uintptr_t)((f_cpy)x->fn)(dst + calls[i].d, src + calls[i].s, calls[i].n);
        }
    }
}

typedef struct {
    void *ctx;
    void (*block)(void *ctx, int leader);
    double (*run)(void *ctx, int arm);
} Arms;

enum { T_MIN_RUNS = 30, T_MAX_RUNS = 120, T_MAXB = T_MAX_RUNS / 2, T_MAXARMS = 64 };

static int tournament(const Arms *a, int m, char (*names)[96], const char *ab, const char *win, const char *head) {
    double logs[T_MAXB];
    int looks[16], nlooks = 0, leader = 0, switches = 0;

    for (int b = T_MIN_RUNS / 2; b < T_MAX_RUNS / 2; b = (int)ceil(b * 1.5) > b + 1 ? (int)ceil(b * 1.5) : b + 1) {
        looks[nlooks++] = 2 * b;
    }

    looks[nlooks++] = T_MAX_RUNS;

    for (int j = 1; j < m; j++) {
        double alpha = 0.05 / (double)(m - 1 - switches) / nlooks, sum[2] = {0, 0}, fast = 1, slow = 1;
        const char *verdict = 0;
        int nb = 0, look = 0;
        reseed("t,%s,%d", head, j);

        for (int b = -1; b < T_MAXB && !verdict; b++) {
            int first = (int)(rnd() & 1), arm[2] = {first ? j : leader, first ? leader : j};
            double tm[2][2];
            a->block(a->ctx, leader);

            for (int q = 0; q < 4; q++) {
                int pos = q < 2 ? q : 3 - q;
                tm[pos][q < 2 ? 0 : 1] = a->run(a->ctx, arm[pos]);
            }

            if (b < 0) {
                continue;
            }

            int lp = arm[0] == leader ? 0 : 1, cp = 1 - lp;
            logs[nb++] = (log(tm[cp][0]) + log(tm[cp][1]) - log(tm[lp][0]) - log(tm[lp][1])) / 2;
            sum[0] += tm[lp][0] + tm[lp][1];
            sum[1] += tm[cp][0] + tm[cp][1];

            if (2 * nb != looks[look]) {
                continue;
            }

            fast = ab_flips(logs, nb, 1, 0x9e3779b97f4a7c15ull ^ (uint64_t)nb);
            slow = ab_flips(logs, nb, -1, 0x94d049bb133111ebull ^ (uint64_t)nb);
            verdict = fast <= alpha ? "faster" : slow <= alpha ? "slower" : ++look == nlooks ? "same" : 0;
        }

        out("%s,%s,%s,%s,%d,%.4f,%.6g,%.6g,%.6g,%s\n", ab, head, names[leader], names[j], 2 * nb, 100 * (sum[1] - sum[0]) / sum[0], fast, slow, alpha * nlooks,
            verdict);
        fflush(stdout);

        if (!strcmp(verdict, "faster")) {
            leader = j;
            switches++;
        }
    }

    out("%s,%s,%s\n", win, head, names[leader]);
    fflush(stdout);
    return leader;
}

static int plan_cpus[8], plan_ncpus = 1;
static const char *workers_spec;

static int cpu_topo(int cpu, const char *what) {
    char path[128], v[32];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
    return read_line(path, 0, v, sizeof v) ? atoi(v) : -1;
}

static void plan_workers(int main_cpu, const int *all, int n) {
    int pkg = cpu_topo(main_cpu, "physical_package_id"), core = cpu_topo(main_cpu, "core_id"), used[8];
    plan_cpus[0] = main_cpu;
    plan_ncpus = 1;
    used[0] = pkg;

    if (workers_spec) {
        char buf[256], *sv;
        snprintf(buf, sizeof buf, "%s", workers_spec);

        for (char *w = strtok_r(buf, ",", &sv); w && plan_ncpus < 8; w = strtok_r(0, ",", &sv)) {
            plan_cpus[plan_ncpus++] = atoi(w);
        }

        return;
    }

    for (int i = 0; i < n && plan_ncpus < 8 && pkg >= 0; i++) {
        int p = cpu_topo(all[i], "physical_package_id"), seen = 0;

        for (int j = 0; j < plan_ncpus; j++) {
            seen |= used[j] == p;
        }

        if (!seen && cpu_topo(all[i], "core_id") == core) {
            used[plan_ncpus] = p;
            plan_cpus[plan_ncpus++] = all[i];
        }
    }
}

static void shared_decisions(int n, void (*one)(void *ctx, int i), void (*localize)(void *ctx), void *ctx) {
    FILE *tf[8];
    pid_t pids[8];
    fflush(stdout);

    for (int w = 1; w < plan_ncpus; w++) {
        int fd = (int)syscall(319, "kbench-worker", 0);
        CHECK(fd >= 0 && (tf[w] = fdopen(fd, "w+")));
        pids[w] = fork();
        CHECK(pids[w] >= 0);

        if (!pids[w]) {
            dup2(fileno(tf[w]), 1);
            CHECK(!pin(plan_cpus[w]));

            if (localize) {
                localize(ctx);
            }

            for (int i = w; i < n; i += plan_ncpus) {
                one(ctx, i);
            }

            fflush(stdout);
            _exit(0);
        }
    }

    for (int i = 0; i < n; i += plan_ncpus) {
        one(ctx, i);
    }

    for (int w = 1; w < plan_ncpus; w++) {
        int status;
        CHECK(waitpid(pids[w], &status, 0) == pids[w] && WIFEXITED(status) && !WEXITSTATUS(status));
        rewind(tf[w]);
        char line[16384];

        while (fgets(line, sizeof line, tf[w])) {
            out("%s", line);
        }

        fclose(tf[w]);
    }

    fflush(stdout);
}

typedef struct {
    int f;
    unsigned c;
    GridCall *calls;
    size_t ncalls, span;
    Kernel *ks;
    u8x *a, *b;
} GridCtx;

static void grid_unmap(GridCtx *x) {
    if (x->a) {
        munmap(x->a, x->span);
        munmap(x->b, x->span);
        x->a = x->b = 0;
    }
}

static void grid_block(void *p, int leader) {
    GridCtx *x = p;
    grid_unmap(x);
    x->a = mmap(0, x->span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    x->b = mmap(0, x->span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(x->a != MAP_FAILED && x->b != MAP_FAILED);
    memset(x->a, 1, x->span);
    memset(x->b, x->f == CMPS ? 1 : 2, x->span);
    install(&x->ks[leader]);
    grid_pass(&x->ks[leader], x->f, x->a, x->b, x->calls, x->ncalls);
}

static double grid_arm(void *p, int arm) {
    GridCtx *x = p;
    install(&x->ks[arm]);
    uint64_t t0 = now();
    grid_pass(&x->ks[arm], x->f, x->a, x->b, x->calls, x->ncalls);
    return (double)(now() - t0);
}

static int value_rank(const char *v, double *num);

static int grid_slots[STR_CLASSES * NFAM][2], grid_nslots;

static void grid_one(void *unused, int i) {
    (void)unused;
    int f = grid_slots[i][0];
    unsigned c = (unsigned)grid_slots[i][1];
    Kernel *ks = calloc(T_MAXARMS, sizeof *ks), *sorted = calloc(T_MAXARMS, sizeof *sorted);
    static char names[T_MAXARMS][96];
    int nk = grid_candidates(f, c, ks), rank[T_MAXARMS], order[T_MAXARMS];
    double num;
    CHECK(ks && sorted && nk <= T_MAXARMS);

    for (int k = 0; k < nk; k++) {
        rank[k] = value_rank(ks[k].name, &num);
        order[k] = k;
    }

    for (int k = 1; k < nk; k++) {
        for (int j = k; j > 0; j--) {
            int x = order[j], y = order[j - 1], jx = rank[x] >= 16, jy = rank[y] >= 16;

            if (jx < jy || (jx == jy && rank[x] % 16 > rank[y] % 16)) {
                order[j] = y;
                order[j - 1] = x;
            }
        }
    }

    char line[16384], head[64];
    snprintf(head, sizeof head, "%s,%u", FAMN[f], c);
    size_t w = (size_t)snprintf(line, sizeof line, "GK,%s,%d", head, nk);

    for (int k = 0; k < nk; k++) {
        sorted[k] = ks[order[k]];
        snprintf(names[k], sizeof names[k], "%s", sorted[k].name);
        w += (size_t)snprintf(line + w, sizeof line - w, ",%s", names[k]);
    }

    out("%s\n", line);
    size_t hi = (size_t)2 << c, cap = GRID_BYTES / ((size_t)1 << c) + 1, bytes;
    GridCtx x = {f, c, malloc(cap * sizeof(GridCall)), 0, 2 * hi + 3 * 4096, sorted, 0, 0};
    CHECK(x.calls);
    x.ncalls = grid_calls(f, c, x.calls, cap, hi, &bytes);
    Arms arms = {&x, grid_block, grid_arm};
    tournament(&arms, nk, names, "GA", "GW", head);
    grid_unmap(&x);
    free(x.calls);
    free(ks);
    free(sorted);
}

static void grid(int quick) {
    Kernel *ks = calloc(T_MAXARMS, sizeof *ks);
    CHECK(ks);
    grid_nslots = 0;

    for (int f = 0; f < NFAM; f++) {
        for (unsigned c = GRID_FROM; c <= (quick ? GRID_FROM : GRID_TO); c++) {
            if (grid_candidates(f, c, ks) >= 2) {
                grid_slots[grid_nslots][0] = f;
                grid_slots[grid_nslots++][1] = (int)c;
            }
        }
    }

    free(ks);
    fact("grid.bytes", "%zu", GRID_BYTES);
    fact("grid.test", "a leader against each challenger in turn; LRRL/RLLR blocks on a fresh mapping each; a sign-flip test at 5 looks; Holm's 0.05 over the challengers");
    shared_decisions(grid_nslots, grid_one, 0, 0);
}

typedef struct {
    char slot[64], value[96];
    Table t;
    int rank;
    double num;
} SlotCand;

static int value_rank(const char *v, double *num) {
    static const char *units[] = {"sse2", "rep", "sse42", "avx2", "evex", "evex512"};
    size_t l = strlen(v);
    int jcc = l > 4 && !strcmp(v + l - 4, "_jcc"), r = 0;
    char *end;
    *num = !strcmp(v, "never") ? HUGE_VAL : strtod(v, &end);

    if (strcmp(v, "never") && (end == v || *end)) {
        *num = 0;
    }

    for (int i = 0; i < 6; i++) {
        char tok[16];
        snprintf(tok, sizeof tok, "_%s", units[i]);

        for (const char *q = strstr(v, tok); q; q = strstr(q + 1, tok)) {
            char after = q[strlen(tok)];
            r = (after == 0 || after == '_') && i > r ? i : r;
        }
    }

    return jcc * 16 + r;
}

static int cand_order(const void *pa, const void *pb) {
    const SlotCand *a = pa, *b = pb;
    int ja = a->rank >= 16, jb = b->rank >= 16;

    if (ja != jb) {
        return ja < jb ? -1 : 1;
    }

    if (a->rank != b->rank) {
        return a->rank > b->rank ? -1 : 1;
    }

    if (a->num != b->num) {
        return a->num < b->num ? -1 : 1;
    }

    return strcmp(a->value, b->value);
}

typedef struct {
    const Rec *recs;
    uint64_t count;
    size_t iters, ssz, dsz;
    const u8x *src0, *image;
    u8x *src, *dst;
    SlotCand *cands;
    int ncands;
} SlotCtx;

static void slot_unmap(SlotCtx *x) {
    if (x->src) {
        munmap(x->src, x->ssz);
        munmap(x->dst, x->dsz);
        x->src = x->dst = 0;
    }
}

static double slot_replays(SlotCtx *x, int arm, size_t n) {
    const Table *y = &x->cands[arm].t;
    table_install(y);
    memcpy(x->dst, x->image, x->dsz);
    uint64_t a = now();

    for (size_t it = 0; it < n; it++) {
        vsink += mixed_run(y, x->recs, x->count, x->src, x->dst);
    }

    return (double)(now() - a);
}

static void slot_block(void *p, int leader) {
    SlotCtx *x = p;
    slot_unmap(x);
    x->src = mmap(0, x->ssz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    x->dst = mmap(0, x->dsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(x->src != MAP_FAILED && x->dst != MAP_FAILED);
    memcpy(x->src, x->src0, x->ssz);
    slot_replays(x, leader, 1);
}

static double slot_arm(void *p, int arm) {
    SlotCtx *x = p;
    return slot_replays(x, arm, x->iters);
}

static int slot_pointer(const char *slot) {
    for (int s = 0; s < NSLOTS; s++) {
        if (!strcmp(SLOTN[s], slot)) {
            return s;
        }
    }

    const char *dot = strchr(slot, '.');

    for (int f = 0; dot && f < NFAM; f++) {
        if ((size_t)(dot - slot) == strlen(FAMN[f]) && !strncmp(slot, FAMN[f], strlen(FAMN[f]))) {
            return NSLOTS + f * STR_CLASSES + atoi(dot + 1);
        }
    }

    return -1;
}

static struct {
    const int *start, *count;
} slot_decisions;

static void slot_one(void *p, int i) {
    SlotCtx *x = p;
    static char names[T_MAXARMS][96];
    SlotCand *c = x->cands + slot_decisions.start[i];
    int m = slot_decisions.count[i];
    SlotCtx y = *x;
    y.cands = c;
    y.ncands = m;
    y.src = y.dst = 0;

    for (int j = 0; j < m; j++) {
        snprintf(names[j], sizeof names[j], "%s", c[j].value);
    }

    Arms arms = {&y, slot_block, slot_arm};
    tournament(&arms, m, names, "TA", "TW", c[0].slot);
    slot_unmap(&y);
}

static void slot_localize(void *p) {
    SlotCtx *x = p;
    Rec *recs = malloc(x->count * sizeof *recs);
    u8x *src0, *image;
    CHECK(recs && !posix_memalign((void **)&src0, 4096, x->ssz) && !posix_memalign((void **)&image, 4096, x->dsz));
    memcpy(recs, x->recs, x->count * sizeof *recs);
    memcpy(src0, x->src0, x->ssz);
    memcpy(image, x->image, x->dsz);
    x->recs = recs;
    x->src0 = src0;
    x->image = image;
}

static void slot_tournament(const Workload *w, int quick) {
    enum { CUT = 512 };
    const WTrace *mixed = 0;

    for (int i = 0; i < w->ntraces; i++) {
        mixed = !strcmp(w->traces[i].name, "mixed") ? &w->traces[i] : mixed;
    }

    CHECK(mixed && mixed->count);
    Rec *cut = malloc(mixed->count * sizeof *cut);
    uint64_t ncut = 0;
    CHECK(cut);

    for (uint64_t i = 0; i < mixed->count; i++) {
        const Rec *q = &mixed->recs[i];
        uint32_t n = q->op == W_STRNCAT || q->op == W_STRLCAT || q->op == W_MEMMEM ? (q->n & 0xffff) : q->n;

        if (n <= CUT) {
            cut[ncut++] = *q;
        }
    }

    size_t ssz = w->src_size + w->src_zeros, dsz = w->dst_size + w->dst_zeros, iters = trace_count("mixed");
    u8x *src, *image, *dst;
    CHECK(!posix_memalign((void **)&src, 4096, ssz) && !posix_memalign((void **)&image, 4096, dsz) && !posix_memalign((void **)&dst, 4096, dsz));
    memcpy(src, w->src, w->src_size);
    memset(src + w->src_size, 0, w->src_zeros);
    memcpy(image, w->dst, w->dst_size);
    memset(image + w->dst_size, 0, w->dst_zeros);
    fact("slots.trace", "mixed without its calls above %d bytes: %" PRIu64 " calls of %" PRIu64 "; %zu replays a run", CUT, ncut, mixed->count, iters);
    Table base;
    memset(&base, 0, sizeof base);
    base.t = base_config->table;
    through_table(&base.t);
    base.ours = 1;
    derived_of("ours", base.d);
    static Kernel rk;
    memset(&rk, 0, sizeof rk);
    reach_table(&rk.table);
    Table rt = base;
    rt.t = rk.table;
    table_install(&rt);
    memcpy(dst, image, dsz);
    vsink += mixed_run(&rt, cut, ncut, src, dst);
    reach_trace_line("mixed512", ncut);
    uint64_t reach[REACH_STUBS];
    memcpy(reach, kb_reach_count, sizeof reach);
    const char *cfg = base_config->name;
    char pre[160];
    snprintf(pre, sizeof pre, "ours/%s.t+", cfg);
    size_t pl = strlen(pre);
    SlotCand *cs = calloc((size_t)NK + 64, sizeof *cs);
    int nc = 0;
    CHECK(cs);

    for (int i = 0; i < NK; i++) {
        const char *sv = K[i].name + pl, *eq = strchr(sv, '=');

        if (strncmp(K[i].name, pre, pl) || K[i].status != 1 || K[i].stub || !eq || (size_t)(eq - sv) >= sizeof cs->slot) {
            continue;
        }

        SlotCand c;
        memset(&c, 0, sizeof c);
        snprintf(c.slot, sizeof c.slot, "%.*s", (int)(eq - sv), sv);
        snprintf(c.value, sizeof c.value, "%s", eq + 1);
        int dup = 0;

        for (int j = 0; j < nc && !dup; j++) {
            dup = !strcmp(cs[j].slot, c.slot) && !strcmp(cs[j].value, c.value);
        }

        if (dup) {
            continue;
        }

        c.t = base;
        c.t.t = K[i].table;
        snprintf(c.t.name, sizeof c.t.name, "%s", K[i].name);
        c.rank = value_rank(c.value, &c.num);
        cs[nc++] = c;
    }

    for (int i = 0, n0 = nc; i < n0; i++) {
        int seen = 0;

        for (int j = 0; j < i && !seen; j++) {
            seen = !strcmp(cs[j].slot, cs[i].slot);
        }

        if (seen) {
            continue;
        }

        SlotCand c;
        memset(&c, 0, sizeof c);
        snprintf(c.slot, sizeof c.slot, "%s", cs[i].slot);
        int s = slot_pointer(c.slot);

        if (!strcmp(c.slot, "scan_tables")) {
            if (base.t.scan_tables == SIZE_MAX) {
                snprintf(c.value, sizeof c.value, "never");
            } else {
                snprintf(c.value, sizeof c.value, "%zu", base.t.scan_tables);
            }
        } else if (s >= NSLOTS) {
            const struct str_kernel *kn = kernel_of(((void **)&base.t)[s]);
            snprintf(c.value, sizeof c.value, "%s", kn ? kn->name : "?");
        } else if (s >= 0) {
            const char *nm = slot_fn_name(s, ((void **)&base.t)[s]), *dot = strchr(nm, '.');
            snprintf(c.value, sizeof c.value, "%s", dot ? dot + 1 : nm);
        } else {
            continue;
        }

        int at = -1;

        for (int j = 0; j < nc; j++) {
            at = !strcmp(cs[j].slot, c.slot) && !strcmp(cs[j].value, c.value) ? j : at;
        }

        c.t = base;
        snprintf(c.t.name, sizeof c.t.name, "%s%s=%s", pre, c.slot, c.value);
        c.rank = value_rank(c.value, &c.num);

        if (at >= 0) {
            cs[at] = c;
        } else {
            cs[nc++] = c;
        }
    }

    static SlotCand dc[T_MAXARMS];
    static int dstart[512], dcount[512];
    int nd = 0;
    SlotCand *sorted = calloc((size_t)nc + 1, sizeof *sorted);
    int ns = 0;
    CHECK(sorted);

    for (int i = 0; i < nc; i++) {
        int seen = 0, m = 0;

        for (int j = 0; j < i && !seen; j++) {
            seen = !strcmp(cs[j].slot, cs[i].slot);
        }

        if (seen) {
            continue;
        }

        for (int j = i; j < nc && m < T_MAXARMS; j++) {
            if (!strcmp(cs[j].slot, cs[i].slot)) {
                dc[m++] = cs[j];
            }
        }

        int s = slot_pointer(dc[0].slot);
        uint64_t hits = !strcmp(dc[0].slot, "scan_tables") ? reach[SLOT(strspn)] + reach[SLOT(strcspn)] : s >= 0 ? reach[s] : 0;

        if (m < 2 || !hits || (quick && strcmp(dc[0].slot, "memcmp")) || nd >= 512) {
            continue;
        }

        qsort(dc, (size_t)m, sizeof *dc, cand_order);
        dstart[nd] = ns;
        dcount[nd++] = m;
        memcpy(sorted + ns, dc, sizeof *dc * (size_t)m);
        ns += m;
        char line[16384];
        size_t wl = (size_t)snprintf(line, sizeof line, "TK,%s,%" PRIu64 ",%d", dc[0].slot, hits, m);

        for (int j = 0; j < m && wl < sizeof line - 256; j++) {
            wl += (size_t)snprintf(line + wl, sizeof line - wl, ",%s", dc[j].value);
        }

        out("%s\n", line);
    }

    fact("slots.test", "a leader against each challenger in turn; LRRL/RLLR blocks on a fresh mapping each; a sign-flip test at 5 looks; Holm's 0.05 over the challengers");
    SlotCtx ctx = {cut, ncut, iters, ssz, dsz, src, image, 0, 0, sorted, 0};
    slot_decisions.start = dstart;
    slot_decisions.count = dcount;
    shared_decisions(nd, slot_one, slot_localize, &ctx);
    free(sorted);
    free(cs);
    free(cut);
    free(src);
    free(image);
    free(dst);
}

static int aa_arms, aa_reps = 1;

static void aa_tournaments(const Workload *w) {
    enum { CUT = 512 };
    const WTrace *mixed = 0;

    for (int i = 0; i < w->ntraces; i++) {
        mixed = !strcmp(w->traces[i].name, "mixed") ? &w->traces[i] : mixed;
    }

    CHECK(mixed && mixed->count && aa_arms >= 2 && aa_arms <= T_MAXARMS);
    Rec *cut = malloc(mixed->count * sizeof *cut);
    uint64_t ncut = 0;
    CHECK(cut);

    for (uint64_t i = 0; i < mixed->count; i++) {
        const Rec *q = &mixed->recs[i];
        uint32_t n = q->op == W_STRNCAT || q->op == W_STRLCAT || q->op == W_MEMMEM ? (q->n & 0xffff) : q->n;

        if (n <= CUT) {
            cut[ncut++] = *q;
        }
    }

    size_t ssz = w->src_size + w->src_zeros, dsz = w->dst_size + w->dst_zeros;
    u8x *src, *image;
    CHECK(!posix_memalign((void **)&src, 4096, ssz) && !posix_memalign((void **)&image, 4096, dsz));
    memcpy(src, w->src, w->src_size);
    memset(src + w->src_size, 0, w->src_zeros);
    memcpy(image, w->dst, w->dst_size);
    memset(image + w->dst_size, 0, w->dst_zeros);
    SlotCand *c = calloc((size_t)aa_arms, sizeof *c);
    static char names[T_MAXARMS][96];
    CHECK(c);

    for (int i = 0; i < aa_arms; i++) {
        c[i].t.t = base_config->table;
        through_table(&c[i].t.t);
        c[i].t.ours = 1;
        derived_of("ours", c[i].t.d);
        snprintf(c[i].slot, sizeof c[i].slot, "aa");
        snprintf(names[i], sizeof names[i], "a%d", i);
    }

    for (int r = 0; r < aa_reps; r++) {
        SlotCtx x = {cut, ncut, trace_count("mixed"), ssz, dsz, src, image, 0, 0, c, aa_arms};
        Arms arms = {&x, slot_block, slot_arm};
        char head[32];
        snprintf(head, sizeof head, "aa%d", r);
        tournament(&arms, aa_arms, names, "TA", "TW", head);
        slot_unmap(&x);
    }

    free(c);
    free(cut);
    free(src);
    free(image);
}

static void auto_plan(int jobs, int forced_cpu, int quick) {
    plan_t0 = time(0);
    out("STRBENCH,%d,%s\n", PLAN_VERSION, kl_build_id);
    phase("host");
    int all[1024], nall = allowed_cpus(all, 1024);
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
        out("C,second,0,0,0,0,0\n");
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
    CHECK(!workload_generate(&w, 0));
    CHECK(!pin(cpus[0]));
    neighbours_start(cpus[0]);
    msr_open(cpus[0]);
    fact("clock_ghz.start", "%.3f", clock_ghz());
    plan_workers(cpus[0], all, nall);
    fact("workers", "%d", plan_ncpus);

    for (int i = 1; i < plan_ncpus; i++) {
        fact("worker.cpu", "%d", plan_cpus[i]);
    }

    phase("the slots below 513 bytes on the mixed trace, a leader against its challengers");
    slot_tournament(&w, quick);
    phase("the slots from 513 bytes on the grid, a leader against its challengers");
    grid(quick);
    fact("clock_ghz.end", "%.3f", clock_ghz());
    double busy[2];
    neighbours_busy(busy);
    fact("neighbours", "%.1f,%.1f", busy[0], busy[1]);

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

static int plan_args(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu") || !strcmp(argv[i], "--jobs") || !strcmp(argv[i], "--as") || !strcmp(argv[i], "--workers")) {
            i++;
        } else if (strcmp(argv[i], "--tty")) {
            return 0;
        }
    }

    return 1;
}

static void usage(void) {
    fprintf(stderr, "kbench [--cpu N] [--samples S] [--prims list] [--kernels substrings] [--exclude substrings]\n"
                    "       [--sizes quick|full|list] [--aligns2 list] [--aligns1 list] [--regimes thr,lat] [--trace FILE|builtin] [--traces NAMES] [--passes P]\n"
                    "       [--auto [--quick] [--tty]] [--facts] [--as HEX: as a host of these facts] [--write-workload FILE]\n"
                    "       [--jobs J] [--meta FILE] [--list] [--validate-only] [--grid] [--no-matrix] [--no-trace] [--mixed|--libs [--table NAME=CONFIG:SLOT=FN,...]]\n"
                    "       [--tables NAMES [--ab: the other against ours on the traces (ours against itself if no other), net of the stand, alternating until decided, a process a run]\n"
                    "        [--once TABLE: one process's run of a trace through TABLE between two through the stand, each its replays of counts.h (what --ab runs)]\n"
                    "        [--calls FILE [--calls-reps R]: each call's least TSC ticks over R runs, the other, ours and the stand, to FILE]]\n"
                    "       [--pmu cycles,instructions,branches,branch-misses,rHEX] [--stand 0..3]\n"
                    "       [--hybrid: ours with each public function glibc's]\n");
    exit(2);
}

int main(int argc, char **argv) {
    kl_glibc_init();
    int cpu = -1, jobs = 4, list = 0, validate_only = 0, no_matrix = 0, passes = 7, plan = kl_portable && plan_args(argc, argv), quick = 0, tty = 0, facts_only = 0;
    int grid_only = 0;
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
        } else if (!strcmp(a, "--grid")) {
            grid_only = 1;
        } else if (!strcmp(a, "--ab")) {
            ab_mode = 1;
        } else if (OPT("--workers")) {
            workers_spec = v;
        } else if (OPT("--aa-arms")) {
            aa_arms = atoi(v);
        } else if (OPT("--aa-reps")) {
            aa_reps = atoi(v);
        } else if (!strcmp(a, "--in-process")) {
            ab_in_process = 1;
        } else if (!strcmp(a, "--in-process-block")) {
            ab_in_process = 2;
        } else if (OPT("--once")) {
            once_table = v;
        } else if (OPT("--calls")) {
            calls_file = v;
        } else if (OPT("--calls-reps")) {
            calls_reps = atoi(v);
        } else if (!strcmp(a, "--no-matrix")) {
            no_matrix = 1;
        } else if (OPT("--traces")) {
            tfilter = v;
        } else if (OPT("--tables")) {
            tabfilter = v;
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
        Workload w;
        FILE *f = fopen(write_workload, "wb");
        CHECK(f && !workload_generate(&w, 1) && !workload_write(&w, f) && !fclose(f));
        return 0;
    }

    if (plan && !tty && isatty(1)) {
        fprintf(stderr, "%s\nThe results go to stdout: run it as  ./strbench > strbench.txt  (or with --tty to see them here).\n", STRBENCH_HELP);
        return 2;
    }

    host = detect();

    if (as_facts != ~0u) {
        host &= ~(as_facts & STR_SSE42 ? 0u : F_SSSE3 | F_SSE42 | F_AVX | F_AVX2 | F_AVX512 | F_MOVBE | F_RTM);
        host &= ~(as_facts & STR_AVX2 ? 0u : F_AVX | F_AVX2 | F_AVX512 | F_MOVBE | F_RTM);
        host &= ~(as_facts & STR_AVX512 ? 0u : (unsigned)F_AVX512);
        host &= ~(as_facts & STR_ERMS ? 0u : F_ERMS | F_FSRM);
        as_config = *str_choose_for(as_facts);
        str_table = as_config.table;
    }

    for (int p = 0; p < P_N; p++) {
        want_prim[p] = !prims || strstr(prims, PN[p]) != 0;
    }

    if (prims) {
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
    }

    build_kernels();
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

    if (facts_only) {
        int all[1024], n = allowed_cpus(all, 1024);
        host_facts(cpu >= 0 ? cpu : n ? all[0] : 0, 0, n);
        cpuid_dump();
        return 0;
    }

    if (plan) {
        int all[1024], n = allowed_cpus(all, 1024);
        auto_plan(n < 1 ? 1 : n > 32 ? 32 : n, cpu, quick);
        return 0;
    }

    if (list) {
        for (int i = 0; i < NK; i++) {
            printf("%-8s %-60s needs %#x%s\n", PN[K[i].prim], K[i].name, K[i].needs, (K[i].needs & ~host) ? " (not here)" : "");
        }

        return 0;
    }

    ab_cpu = cpu;
    ab_trace_path = trace;
    tables_only |= ab_mode || once_table;

    if (aa_arms) {
        Workload w;
        int zero = 0;

        if (cpu >= 0) {
            CHECK(!pin(cpu));
        }

        if (trace && strcmp(trace, "builtin")) {
            load_workload(trace, &w, &zero);
        } else {
            CHECK(!workload_generate(&w, 0));
        }

        aa_tournaments(&w);
        return 0;
    }

    if (once_table) {
        if (cpu >= 0) {
            CHECK(!pin(cpu));
        }

        Workload w;
        int zero = 0;
        CHECK(trace && tfilter);
        load_workload(trace, &w, &zero);
        want_libs = 1;
        build_tables();
        out("ONCE-START\n");
        traces(&w, zero, passes);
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

    if (grid_only) {
        want_libs = 1;
        build_tables();
        plan_cpus[0] = cpu;
        grid(quick);
        no_matrix = no_trace = 1;
    }

    if (!no_matrix) {
        matrix(regimes);
    }

    if (trace && !no_trace) {
        Workload w;
        int zero = 0;

        if (!strcmp(trace, "builtin")) {
            CHECK(!workload_generate(&w, 1));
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
