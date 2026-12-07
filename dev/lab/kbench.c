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

static void die_with_parent(void) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(157), "D"(1), "S"(SIGKILL) : "rcx", "r11", "memory");
    (void)r;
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
    uint64_t sum;
    int at;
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

static const char *kfilter, *kexclude;
static unsigned validate_prims;

static int kernel_named(const Kernel *k) {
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

static void validate_all(int jobs) {
    make_vsizes();
    int running = 0, next = 0;
    pid_t *pids = calloc(NK, sizeof *pids);
    int *pipes = calloc(NK, sizeof *pipes);

    for (int i = 0; i < NK; i++) {
        if ((K[i].needs & ~host) != 0) {
            K[i].status = -2;
            snprintf(K[i].why, sizeof K[i].why, "needs %#x, host %#x", K[i].needs, host);
        } else if (validate_prims && (!(validate_prims >> K[i].prim & 1) || !kernel_named(&K[i]))) {
            K[i].status = -3;
            snprintf(K[i].why, sizeof K[i].why, "not asked for");
        }
    }

    for (;;) {
        while (running < jobs && next < NK) {
            Kernel *k = &K[next];

            if (k->status == -2 || k->status == -3) {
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

    int ok = 0, bad = 0, skip = 0, asked = 0;

    for (int i = 0; i < NK; i++) {
        ok += K[i].status == 1, bad += K[i].status == -1, skip += K[i].status == -2, asked += K[i].status == -3;
    }

    fprintf(stderr, "validation: %d valid, %d invalid, %d not for this host, %d not asked for\n", ok, bad, skip, asked);
    free(pids);
    free(pipes);
}

static volatile uintptr_t vsink;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static double clock_ghz(void) {
    uint64_t x = 0, t0 = now();

    for (long i = 0; i < 50000000; i++) {
        __asm__ volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0" : "+r"(x));
    }

    return 2e8 / (double)(now() - t0);
}

static double ghz_start, ghz_end;

static int pmu_n, pmu_fd[8];
static const char *pmu_ev[8];

static void pmu_default(void) {
    static const struct {
        const char *name;
        uint32_t type;
        uint64_t config;
    } ev[] = {{"cycles", 0, 0}, {"instructions", 0, 1}, {"branch-misses", 0, 5}, {"l1d-misses", 3, 0x10000}};

    for (unsigned i = 0; i < sizeof ev / sizeof *ev; i++) {
        struct { uint32_t type, size; uint64_t config, period, sample_type, read_format, flags; uint32_t wakeup, bp_type; uint64_t config1; } at = {0};
        at.type = ev[i].type;
        at.size = sizeof at;
        at.config = ev[i].config;
        at.flags = 1 | 1 << 5 | 1 << 6;
        at.read_format = 1 | 2;
        long fd = syscall(298, &at, 0, -1, -1, 0);

        if (fd < 0) {
            fprintf(stderr, "kbench: the counter %s: perf_event_open failed, left out\n", ev[i].name);
            continue;
        }

        pmu_fd[pmu_n] = (int)fd;
        pmu_ev[pmu_n++] = ev[i].name;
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

static int kernel_wanted(const Kernel *k) {
    return k->status == 1 && kernel_named(k);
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

static uint64_t use_written(const u8x *d, size_t n) {
    if (!n) {
        return 0;
    }

    const volatile u8x *v = d;
    uint64_t acc = v[n - 1];

    for (size_t o = 0; o < n; o += 64) {
        acc += v[o];
    }

    return acc;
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
        case W_MEMCPY: case W_MEMMOVE: sum += (uintptr_t)((f_cpy)k->fn)(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMMOVE_OVL: case W_MEMCPY_DST: sum += (uintptr_t)((f_cpy)k->fn)(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMSET: sum += (uintptr_t)((f_set)k->fn)(dst + q->b, (int)q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMCMP: sum += (uint64_t)(sgn(((f_cmp)k->fn)(src + q->a, src + q->b, q->n)) + 1); break;
        case W_STRLEN: sum += ((f_len)k->fn)((const char *)src + q->a); break;
        case W_STRCPY: sum += (uintptr_t)((f_scpy)k->fn)((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n + 1); break;
        case W_STRCAT: dst[q->b + q->n] = 0; sum += (uintptr_t)((f_scpy)k->fn)((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n + 1); break;
        case W_STRCMP: sum += (uint64_t)(sgn(((f_scmp)k->fn)((const char *)src + q->a, (const char *)src + q->b)) + 1); break;
        case W_STRSPN: case W_STRCSPN: sum += ((f_spn)k->fn)((const char *)src + q->a, (const char *)src + q->b); break;
        case W_MEMCHR: { const u8x *r = ((f_chr)k->fn)(src + q->a, (int)q->b, q->n); sum += r ? (uint64_t)(r - (src + q->a)) : q->n; break; }
        case W_STRNLEN: sum += ((f_nlen)k->fn)((const char *)src + q->a, q->n); break;
        case W_STRPBRK: { const char *r = ((f_pbrk)d[D_STRPBRK])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        case W_STRSEP: { char *p = (char *)dst + q->a; dst[q->a + q->n] = src[q->b]; char *r = ((f_sep)d[D_STRSEP])(&p, (const char *)src + q->b); sum += p ? (uint64_t)(p - r) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
        case W_STRTOK: { dst[q->a + q->n] = src[q->b]; char *r = ((f_tok)d[D_STRTOK])((char *)dst + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
        case W_STRTOK_R: { char *last; dst[q->a + q->n] = src[q->b]; char *r = ((f_tok_r)d[D_STRTOK_R])((char *)dst + q->a, (const char *)src + q->b, &last); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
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
} Table;

static Table tables[64];

static void table_install(const Table *x) {
    *(x->tgt ? x->tgt : &str_table) = x->t;
}

static int ntables;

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

static void noop_table(void) {
    Table *x = &tables[ntables++];
    snprintf(x->name, sizeof x->name, "noop");
    void *const f[] = {(void *)noop_cpy, (void *)noop_cpy, (void *)noop_set, (void *)noop_cmp, (void *)noop_len, (void *)noop_scpy,
                       (void *)noop_scpy, (void *)noop_scmp, (void *)noop_spn, (void *)noop_spn, (void *)noop_chr, (void *)noop_nlen};
    void *const g[D_N] = {(void *)noop_cmp, (void *)noop_bcopy, (void *)noop_bzero, (void *)noop_cpy, (void *)noop_ncat,
                          (void *)noop_lcpy, (void *)noop_lcpy, (void *)noop_pbrk, (void *)noop_sep, (void *)noop_tok, (void *)noop_tok_r,
                          (void *)noop_memmem, (void *)noop_pbrk};
    memcpy(&x->t, f, sizeof f);
    memcpy(x->d, g, sizeof g);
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

    noop_table();
}

static inline __attribute__((always_inline)) uint64_t mixed_body(const struct str_table *t, void *const *d, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    uint64_t sum = 0;

    for (uint64_t i = 0; i < count; i++) {
        const Rec *q = &recs[i];

        switch (q->op) {
        case W_MEMCPY: sum += (uintptr_t)t->memcpy(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMMOVE: sum += (uintptr_t)t->memmove(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMMOVE_OVL: sum += (uintptr_t)t->memmove(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMCPY_DST: sum += (uintptr_t)t->memcpy(dst + q->b, dst + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMSET: sum += (uintptr_t)t->memset(dst + q->b, (int)q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_MEMCMP: sum += (uint64_t)(sgn(t->memcmp(src + q->a, src + q->b, q->n)) + 1); break;
        case W_STRLEN: sum += t->strlen((const char *)src + q->a); break;
        case W_STRCPY: sum += (uintptr_t)t->strcpy((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n + 1); break;
        case W_STRCAT: dst[q->b + q->n] = 0; sum += (uintptr_t)t->strcat((char *)dst + q->b, (const char *)src + q->a) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n + 1); break;
        case W_STRCMP: sum += (uint64_t)(sgn(t->strcmp((const char *)src + q->a, (const char *)src + q->b)) + 1); break;
        case W_STRSPN: sum += t->strspn((const char *)src + q->a, (const char *)src + q->b); break;
        case W_STRCSPN: sum += t->strcspn((const char *)src + q->a, (const char *)src + q->b); break;
        case W_MEMCHR: { const u8x *r = (t->memchr)(src + q->a, (int)q->b, q->n);  sum += r ? (uint64_t)(r - (src + q->a)) : q->n; break; }
        case W_BCMP: sum += (uint64_t)(((f_cmp)d[D_BCMP])(src + q->a, src + q->b, q->n) != 0); break;
        case W_BCOPY: ((f_bcopy)d[D_BCOPY])(src + q->a, dst + q->b, q->n); sum += q->n + use_written(dst + q->b, q->n); break;
        case W_BZERO: ((f_bzero)d[D_BZERO])(dst + q->b, q->n); sum += q->n + use_written(dst + q->b, q->n); break;
        case W_MEMPCPY: sum += (uintptr_t)((f_cpy)d[D_MEMPCPY])(dst + q->b, src + q->a, q->n) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, q->n); break;
        case W_STRNLEN: sum += t->strnlen((const char *)src + q->a, q->n); break;
        case W_STRNCAT: dst[q->b + (q->n & 0xffff)] = 0; sum += (uintptr_t)((f_ncat)d[D_STRNCAT])((char *)dst + q->b, (const char *)src + q->a, q->n >> 16) - (uintptr_t)(dst + q->b) + use_written(dst + q->b, (q->n & 0xffff) + (q->n >> 16) + 1); break;
        case W_STRLCPY: sum += ((f_lcpy)d[D_STRLCPY])((char *)dst + q->b, (const char *)src + q->a, q->n) + use_written(dst + q->b, q->n); break;
        case W_STRLCAT: dst[q->b + (q->n & 0xffff)] = 0; sum += ((f_lcpy)d[D_STRLCAT])((char *)dst + q->b, (const char *)src + q->a, q->n >> 16) + use_written(dst + q->b, q->n >> 16); break;
        case W_STRPBRK: { const char *r = ((f_pbrk)d[D_STRPBRK])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        case W_STRSEP: { char *p = (char *)dst + q->a; dst[q->a + q->n] = src[q->b]; char *r = ((f_sep)d[D_STRSEP])(&p, (const char *)src + q->b); sum += p ? (uint64_t)(p - r) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
        case W_STRTOK: { dst[q->a + q->n] = src[q->b]; char *r = ((f_tok)d[D_STRTOK])((char *)dst + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
        case W_STRTOK_R: { char *last; dst[q->a + q->n] = src[q->b]; char *r = ((f_tok_r)d[D_STRTOK_R])((char *)dst + q->a, (const char *)src + q->b, &last); sum += r ? (uint64_t)(r - ((char *)dst + q->a)) : 0; sum += use_written(dst + q->a, q->n + 1); break; }
        case W_MEMMEM: { const u8x *r = ((f_memmem)d[D_MEMMEM])(src + q->a, q->n & 0xffff, src + q->b, q->n >> 16); sum += r ? (uint64_t)(r - (src + q->a)) : q->n & 0xffff; break; }
        case W_STRSTR: { const char *r = ((f_pbrk)d[D_STRSTR])((const char *)src + q->a, (const char *)src + q->b); sum += r ? (uint64_t)(r - ((const char *)src + q->a)) : q->n; break; }
        }
    }

    return sum;
}

__attribute__((noinline, aligned(64))) static uint64_t trace_run(const Kernel *k, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    return trace_body(k, recs, count, src, dst);
}

__attribute__((noinline, aligned(64))) static uint64_t mixed_run(const Table *x, const Rec *recs, uint64_t count, u8x *src, u8x *dst) {
    return mixed_body(&x->t, x->d, recs, count, src, dst);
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
static int ab_cpu = -1, load_all[1024], load_nall, load_cpu;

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
    argv[argc++] = "--once";
    argv[argc++] = (char *)table;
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

static int load_cores(const char *what, void (*work)(void *), void *ctx, int main_cpu, pid_t *pids, int *cpus);
static void load_release(const pid_t *pids, const int *cpus, int n);

typedef struct {
    const char *name;
    Table *const *side;
} AbLoad;

static void ab_load(void *p) {
    AbLoad *a = p;
    double stand;
    ab_cpu = load_cpu;
    reseed("ab,load,%s,%d", a->name, load_cpu);

    for (;;) {
        ab_child(a->name, a->side[rnd() & 1]->name, &stand);
    }
}

static void ab_trace(const char *name, const Rec *recs, uint64_t count) {
    enum { MIN_RUNS = 30, MAX_RUNS = 120 };
    Table *side[2] = {0, 0};
    uint64_t used = 0;
    int looks[16], nlooks = 0;
    double logs[MAX_RUNS / 2];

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
    pid_t pids[1024];
    AbLoad load = {name, side};
    int cpus[1024], nload = load_cores("the same A/B", ab_load, &load, ab_cpu, pids, cpus);
    out("ABK,%s,%s,%s,%d,%g,noop,%d\n", name, side[0]->name, side[1]->name, nlooks, alpha, nload);

    double sum[2] = {0, 0}, stands = 0;

    for (int b = -1, nb = 0, look = 0; b < MAX_RUNS / 2; b++) {
        static const int lrrl[4] = {0, 1, 1, 0}, rllr[4] = {1, 0, 0, 1};
        const int *order = rnd() & 1 ? rllr : lrrl;
        double t[2][2], s[2][2];
        int k[2] = {0, 0};

        for (int j = 0; j < 4; j++) {
            int x = order[j];
            t[x][k[x]] = ab_child(name, side[x]->name, &s[x][k[x]]);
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

    load_release(pids, cpus, nload);
}

static const char *tfilter;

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

static void meta(const char *path) {
    FILE *f = fopen(path, "w");
    CHECK(f);
    fprintf(f, "{\n \"brand\": \"%s\",\n \"features\": %u,\n \"clock_ghz\": [%.3f, %.3f],\n \"ours_config\": \"%s\",\n \"glibc\": {",
            brand, host, ghz_start, ghz_end, base_config->name);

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

#define PLAN_VERSION 39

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
    struct tm tm;
    time_t now = time(0);
    char v[8192];

    strftime(v, sizeof v, "%Y-%m-%dT%H:%M:%SZ", gmtime_r(&now, &tm));
    fact("start", "%s", v);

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

static void twin_of(const char *v, char *out, size_t cap) {
    const char *plus = strchr(v, '+');
    size_t l = plus ? (size_t)(plus - v) : strlen(v);
    int jcc = l > 4 && !strncmp(v + l - 4, "_jcc", 4);
    snprintf(out, cap, "%.*s%s%s", (int)(jcc ? l - 4 : l), v, jcc ? "" : "_jcc", plus ? plus : "");
}

static int twin_unwanted(const char *v) {
    const char *plus = strchr(v, '+');
    size_t l = plus ? (size_t)(plus - v) : strlen(v);
    int jcc = l > 4 && !strncmp(v + l - 4, "_jcc", 4);
    return jcc != ((ours_host() & STR_JCC) != 0);
}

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

    int *drop = calloc((size_t)nk + 1, sizeof *drop), kept = 0;
    CHECK(drop);

    for (int k = 0; k < nk; k++) {
        char tw[96];
        twin_of(ks[k].name, tw, sizeof tw);

        for (int j = 0; j < nk && !drop[k]; j++) {
            drop[k] = !strcmp(ks[j].name, tw) && twin_unwanted(ks[k].name);
        }
    }

    for (int k = 0; k < nk; k++) {
        if (!drop[k]) {
            ks[kept++] = ks[k];
        }
    }

    free(drop);
    return kept;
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

typedef struct {
    void *ctx;
    void (*block)(void *ctx, int leader);
    double (*run)(void *ctx, int arm);
} Arms;

enum { T_MIN_RUNS = 30, T_MAX_RUNS = 120, T_MAXB = T_MAX_RUNS / 2, T_MAXARMS = 64 };
#define RES_TRACE 0.004
#define RES_GRID 0.02

static void cand_facts(const char *v, int *jcc, int *unit, double *num) {
    static const char *units[] = {"sse2", "rep", "sse42", "avx2", "evex", "evex512"};
    const char *plus = strchr(v, '+'), *eq = strchr(v, '='), *n = eq ? eq + 1 : v;
    char base[128], *end;
    size_t l = plus ? (size_t)(plus - v) : strlen(v);
    snprintf(base, sizeof base, "%.*s", (int)l, v);
    *jcc = l > 4 && !strcmp(base + l - 4, "_jcc");
    *unit = -1;

    for (int i = 0; i < 6; i++) {
        char tok[16];
        snprintf(tok, sizeof tok, "_%s", units[i]);

        for (const char *q = strstr(base, tok); q; q = strstr(q + 1, tok)) {
            char after = q[strlen(tok)];
            *unit = (after == 0 || after == '_') && i > *unit ? i : *unit;
        }
    }

    *num = !strcmp(n, "never") ? HUGE_VAL : strtod(n, &end);

    if (strcmp(n, "never") && (end == n || *end)) {
        *num = 0;
    }
}

static int unit_pref(int unit, unsigned facts) {
    static const int zmm[] = {5, 4, 3, 2, 1, 0}, ymm[] = {5, 4, 3, 2, 0, 1};
    return unit < 0 ? 6 : (facts & STR_ZMM ? zmm : ymm)[unit];
}

static int cand_before(const char *a, double ca, const char *b, double cb, unsigned facts) {
    int ja, ua, jb, ub, want = (facts & STR_JCC) != 0;
    double na, nb;
    cand_facts(a, &ja, &ua, &na);
    cand_facts(b, &jb, &ub, &nb);

    if ((ja == want) != (jb == want)) {
        return ja == want;
    }

    if (unit_pref(ua, facts) != unit_pref(ub, facts)) {
        return unit_pref(ua, facts) < unit_pref(ub, facts);
    }

    if (na != nb) {
        return na < nb;
    }

    return ca != cb ? ca < cb : strcmp(a, b) < 0;
}

static double paired(const Arms *a, int ref, int j, char (*names)[96], const char *ab, const char *head, const int *looks, int nlooks, double alpha, int early,
                     double *se) {
    double logs[T_MAXB], sum[2] = {0, 0}, fast = 1, slow = 1, mean = 0, var = 0;
    const char *verdict = 0;
    int nb = 0, look = 0;

    if (ref) {
        reseed("t2,%s,%d,%d", head, ref, j);
    } else {
        reseed("t,%s,%d", head, j);
    }

    for (int b = -1; b < T_MAXB && !verdict; b++) {
        int first = (int)(rnd() & 1), arm[2] = {first ? j : ref, first ? ref : j};
        double tm[2][2];
        a->block(a->ctx, ref);

        for (int q = 0; q < 4; q++) {
            int pos = q < 2 ? q : 3 - q;
            tm[pos][q < 2 ? 0 : 1] = a->run(a->ctx, arm[pos]);
        }

        if (b < 0) {
            continue;
        }

        int lp = arm[0] == ref ? 0 : 1, cp = 1 - lp;
        logs[nb++] = (log(tm[cp][0]) + log(tm[cp][1]) - log(tm[lp][0]) - log(tm[lp][1])) / 2;
        sum[0] += tm[lp][0] + tm[lp][1];
        sum[1] += tm[cp][0] + tm[cp][1];

        if (2 * nb != looks[look]) {
            continue;
        }

        fast = ab_flips(logs, nb, 1, 0x9e3779b97f4a7c15ull ^ (uint64_t)nb);
        slow = ab_flips(logs, nb, -1, 0x94d049bb133111ebull ^ (uint64_t)nb);
        int last = ++look == nlooks;
        verdict = (early || last) && fast <= alpha ? "faster" : (early || last) && slow <= alpha ? "slower" : last ? "same" : 0;
    }

    for (int i = 0; i < nb; i++) {
        mean += logs[i] / nb;
    }

    for (int i = 0; i < nb; i++) {
        var += (logs[i] - mean) * (logs[i] - mean) / (nb - 1);
    }

    *se = sqrt(var / nb);
    out("%s,%s,%s,%s,%d,%.4f,%.6g,%.6g,%.6g,%s,%.4f\n", ab, head, names[ref], names[j], 2 * nb, 100 * (sum[1] - sum[0]) / sum[0], fast, slow, alpha * nlooks,
        verdict, 100 * *se);
    fflush(stdout);
    return log(sum[1] / sum[0]);
}

static int tournament(const Arms *a, int m, char (*names)[96], const char *ab, const char *win, const char *head, double res) {
    static unsigned long long t_idle[1024], t_total[1024];
    double cost[T_MAXARMS], se[T_MAXARMS], busy[2], lo = 0, hi = 10;
    int looks[16], nlooks = 0, best = 0, pick = -1, on = nb_cpu >= 0 && cpu_times(t_idle, t_total, 1024) > nb_cpu;
    unsigned facts = ours_host();

    for (int b = T_MIN_RUNS / 2; b < T_MAX_RUNS / 2; b = (int)ceil(b * 1.5) > b + 1 ? (int)ceil(b * 1.5) : b + 1) {
        looks[nlooks++] = 2 * b;
    }

    looks[nlooks++] = T_MAX_RUNS;
    double alpha = 0.05 / (double)(m - 1) / nlooks;
    cost[0] = se[0] = 0;

    for (int j = 1; j < m; j++) {
        cost[j] = paired(a, 0, j, names, ab, head, looks, nlooks, alpha, 1, &se[j]);
        best = cost[j] < cost[best] ? j : best;
    }

    while (hi - lo > 1e-6) {
        double mid = (lo + hi) / 2;
        *(0.5 * erfc(mid / sqrt(2)) > alpha ? &lo : &hi) = mid;
    }

    int ref = best;
    double base = cost[ref], sr = se[ref];

    for (int j = 0; j < m; j++) {
        cost[j] -= base;
        se[j] = j == ref ? 0 : sqrt(se[j] * se[j] + sr * sr);
    }

    for (int j = 0; j < m; j++) {
        if (j != ref && cost[j] <= log1p(res) + hi * se[j]) {
            cost[j] = paired(a, ref, j, names, ab, head, looks, nlooks, alpha, 0, &se[j]);
            best = cost[j] < cost[best] ? j : best;
        }
    }

    char line[8192];
    size_t w = 0;
    line[0] = 0;

    for (int j = 0; j < m; j++) {
        if (cost[j] - cost[best] <= fmax(log1p(res), hi * sqrt(se[j] * se[j] + se[best] * se[best]))) {
            pick = pick < 0 || cand_before(names[j], cost[j], names[pick], cost[pick], facts) ? j : pick;
            w += w < sizeof line - 128 ? (size_t)snprintf(line + w, sizeof line - w, "%s%s", w ? ";" : "", names[j]) : 0;
        }
    }

    out("%s,%s,%s,%s\n", win, head, names[pick], line);

    if (on) {
        neighbours_since(t_idle, t_total, busy);
        out("SB,%s,%.1f,%.1f\n", head, busy[0], busy[1]);
    }

    fflush(stdout);
    return pick;
}

#define T_MAXCPUS 256
static int plan_cpus[T_MAXCPUS], plan_ncpus = 1;
static const char *workers_spec;

static int cpu_topo(int cpu, const char *what) {
    char path[128], v[32];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
    return read_line(path, 0, v, sizeof v) ? atoi(v) : -1;
}

static long cache_of(int cpu, int index, const char *what) {
    char path[128], v[32];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cache/index%d/%s", cpu, index, what);

    if (!read_line(path, 0, v, sizeof v)) {
        return -1;
    }

    char *end;
    long x = strtol(v, &end, 10);
    return *end == 'K' ? x << 10 : *end == 'M' ? x << 20 : x;
}

static void plan_workers(int main_cpu, const int *all, int n) {
    int pkg = cpu_topo(main_cpu, "physical_package_id");
    long l3 = cache_of(main_cpu, 3, "id");
    unsigned type = core_type(main_cpu);
    plan_cpus[0] = main_cpu;
    plan_ncpus = 1;

    if (workers_spec) {
        char buf[4096], *sv;
        snprintf(buf, sizeof buf, "%s", workers_spec);

        for (char *w = strtok_r(buf, ",", &sv); w && plan_ncpus < T_MAXCPUS; w = strtok_r(0, ",", &sv)) {
            plan_cpus[plan_ncpus++] = atoi(w);
        }
    }

    for (int i = 0; i < n && plan_ncpus < T_MAXCPUS && !workers_spec; i++) {
        int c = all[i], p = cpu_topo(c, "physical_package_id"), same = c == main_cpu;

        for (int j = 0; j < plan_ncpus && !same; j++) {
            same = cpu_topo(plan_cpus[j], "physical_package_id") == p && cpu_topo(plan_cpus[j], "core_id") == cpu_topo(c, "core_id");
        }

        if (!same && (p != pkg || cache_of(c, 3, "id") == l3) && core_type(c) == type) {
            plan_cpus[plan_ncpus++] = c;
        }
    }

    CHECK(!pin(main_cpu));
}

static int load_cores(const char *what, void (*work)(void *), void *ctx, int main_cpu, pid_t *pids, int *cpus) {
    pid_t parent = getpid();
    int n = 0;
    plan_workers(main_cpu, load_all, load_nall);
    fflush(stdout);
    fflush(stderr);

    for (int w = 1; w < plan_ncpus; w++) {
        pid_t pid = fork();
        CHECK(pid >= 0);

        if (!pid) {
            setpgid(0, 0);
            die_with_parent();

            if (getppid() != parent) {
                _exit(0);
            }

            CHECK(freopen("/dev/null", "w", stdout));
            load_cpu = plan_cpus[w];
            CHECK(!pin(load_cpu));
            work(ctx);
            _exit(0);
        }

        setpgid(pid, pid);
        pids[n] = pid;
        cpus[n++] = plan_cpus[w];
    }

    fprintf(stderr, "load: %s on %d cores beside cpu %d:", what, n, main_cpu);

    for (int i = 0; i < n; i++) {
        fprintf(stderr, " %d", cpus[i]);
    }

    fprintf(stderr, "\n");
    return n;
}

static void load_release(const pid_t *pids, const int *cpus, int n) {
    for (int i = 0; i < n; i++) {
        kill(-pids[i], SIGKILL);
    }

    for (int i = 0; i < n; i++) {
        int status;
        CHECK(waitpid(pids[i], &status, 0) == pids[i]);

        if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
            fprintf(stderr, "kbench: the load on cpu %d stopped before the measurement did\n", cpus[i]);
        }
    }
}

static void shared_decisions(int n, void (*one)(void *ctx, int i), void (*localize)(void *ctx), void *ctx) {
    FILE *tf[T_MAXCPUS];
    pid_t pids[T_MAXCPUS];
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

static u8x *grid_arena[2];
static size_t grid_arena_size, grid_cursor[2];

static void grid_arenas(void) {
    if (grid_arena[0]) {
        return;
    }

    long l3 = cache_of(plan_cpus[0], 3, "size");
    size_t floor = (size_t)64 << 20, twice = l3 > 0 ? 2 * (size_t)l3 : 0;
    grid_arena_size = twice > floor ? twice : floor;

    for (int k = 0; k < 2; k++) {
        grid_arena[k] = mmap(0, grid_arena_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(grid_arena[k] != MAP_FAILED);
        memset(grid_arena[k], k ? 2 : 1, grid_arena_size);
    }
}

static u8x *grid_at(int k, size_t n, size_t off) {
    size_t need = (n + off + 127) & ~(size_t)63;

    if (grid_cursor[k] + need > grid_arena_size) {
        grid_cursor[k] = 0;
    }

    u8x *p = grid_arena[k] + grid_cursor[k] + off;
    grid_cursor[k] += need;
    return p;
}

static void grid_pass(const Kernel *x, int f, const GridCall *calls, size_t ncalls) {
    uint64_t acc = 0;

    for (size_t i = 0; i < ncalls; i++) {
        const GridCall *g = &calls[i];
        size_t n = g->n;

        if (f == FILLS) {
            u8x *d = grid_at(1, n, g->d & 63);
            vsink += (uintptr_t)((f_set)x->fn)(d, 0x5a, n);
            acc += use_written(d, n);
        } else if (f == CMPS) {
            u8x *s = grid_at(0, n, g->s & 63), *d = grid_at(0, n, g->d & 63);
            vsink += (uintptr_t)((f_kcmp)x->fn)(s, d, n);
        } else if (f == CHRS) {
            vsink += (uintptr_t)((f_kchr)x->fn)(grid_at(0, n, g->s & 63), 0x5a, n);
        } else if (f == 1 || f == 2) {
            size_t lo = g->s < g->d ? g->s : g->d, hi = g->s < g->d ? g->d : g->s;
            u8x *base = grid_at(0, hi - lo + n, lo & 63) - (lo & 63);
            u8x *d = base + (g->d - lo) + (lo & 63);
            vsink += (uintptr_t)((f_cpy)x->fn)(d, base + (g->s - lo) + (lo & 63), n);
            acc += use_written(d, n);
        } else {
            u8x *s = grid_at(0, n, g->s & 63), *d = grid_at(1, n, g->d & 63);
            vsink += (uintptr_t)((f_cpy)x->fn)(d, s, n);
            acc += use_written(d, n);
        }
    }

    vsink += acc;
}

typedef struct {
    int f;
    unsigned c;
    GridCall *calls;
    size_t ncalls;
    Kernel *ks;
} GridCtx;

static void grid_block(void *p, int leader) {
    GridCtx *x = p;
    grid_arenas();
    install(&x->ks[leader]);
    grid_pass(&x->ks[leader], x->f, x->calls, x->ncalls);
}

static double grid_arm(void *p, int arm) {
    GridCtx *x = p;
    install(&x->ks[arm]);
    uint64_t t0 = now();
    grid_pass(&x->ks[arm], x->f, x->calls, x->ncalls);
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
    GridCtx x = {f, c, malloc(cap * sizeof(GridCall)), 0, sorted};
    CHECK(x.calls);
    x.ncalls = grid_calls(f, c, x.calls, cap, hi, &bytes);
    Arms arms = {&x, grid_block, grid_arm};
    tournament(&arms, nk, names, "GA", "GW", head, RES_GRID);
    free(x.calls);
    free(ks);
    free(sorted);
}

static const char *slots_spec;

static int slot_wanted(const char *slot) {
    if (!slots_spec) {
        return 1;
    }

    char buf[1024], *sv;
    snprintf(buf, sizeof buf, "%s", slots_spec);

    for (char *t = strtok_r(buf, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
        if (!strcmp(t, slot)) {
            return 1;
        }
    }

    return 0;
}

static void grid(void) {
    Kernel *ks = calloc(T_MAXARMS, sizeof *ks);
    CHECK(ks);
    grid_nslots = 0;

    for (int f = 0; f < NFAM; f++) {
        for (unsigned c = GRID_FROM; c <= GRID_TO; c++) {
            char name[32];
            snprintf(name, sizeof name, "%s.%u", FAMN[f], c);

            if (slot_wanted(name) && grid_candidates(f, c, ks) >= 2) {
                grid_slots[grid_nslots][0] = f;
                grid_slots[grid_nslots++][1] = (int)c;
            }
        }
    }

    free(ks);
    fact("grid.bytes", "%zu", GRID_BYTES);
    fact("grid.test", "each call at the next place of an area of twice the L3 and at least 64 MiB a worker, its destination read a byte a line right after it in the run; of twins X and X_jcc only the one the CPU wants (X_jcc with STR_JCC); each candidate against the first in blocks LRRL or RLLR, a sign-flip test at 5 looks, Holm's 0.05 over the candidates; then those within %.2f%%%% and Holm's z standard errors of the best against the best, 120 runs each; the pick of those within %.2f%%%% of the best or that the best does not beat at that z: a _jcc twin only with STR_JCC; evex512 before evex only with STR_ZMM; wider before narrower; smaller thresholds; then the fastest", RES_GRID * 100, RES_GRID * 100);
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
    tournament(&arms, m, names, "TA", "TW", c[0].slot, RES_TRACE);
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

static void slot_tournament(const Workload *w) {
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

    int *gone = calloc((size_t)nc + 1, sizeof *gone), kept = 0;
    CHECK(gone);

    for (int i = 0; i < nc; i++) {
        char tw[96];
        twin_of(cs[i].value, tw, sizeof tw);

        for (int j = 0; j < nc && !gone[i]; j++) {
            gone[i] = !strcmp(cs[j].slot, cs[i].slot) && !strcmp(cs[j].value, tw) && twin_unwanted(cs[i].value);
        }
    }

    for (int i = 0; i < nc; i++) {
        if (!gone[i]) {
            cs[kept++] = cs[i];
        }
    }

    free(gone);
    nc = kept;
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

        if (m < 2 || !hits || !slot_wanted(dc[0].slot) || nd >= 512) {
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

    fact("slots.test", "of twins X and X_jcc only the one the CPU wants (X_jcc with STR_JCC); each candidate against the first in blocks LRRL or RLLR on a fresh mapping each, a sign-flip test at 5 looks, Holm's 0.05 over the candidates; then those within %.2f%%%% and Holm's z standard errors of the best against the best, 120 runs each; the pick of those within %.2f%%%% of the best or that the best does not beat at that z: a _jcc twin only with STR_JCC; evex512 before evex only with STR_ZMM; wider before narrower; smaller thresholds; then the fastest", RES_TRACE * 100, RES_TRACE * 100);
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

typedef struct {
    const Rec *recs;
    uint64_t count;
    size_t iters, ssz, dsz, reset;
    const u8x *src0, *image;
    u8x *src, *dst;
    Kernel **ks;
} KernelCtx;

static void kernel_unmap(KernelCtx *x) {
    if (x->src) {
        munmap(x->src, x->ssz);
        munmap(x->dst, x->dsz);
        x->src = x->dst = 0;
    }
}

static void kernel_map(KernelCtx *x) {
    kernel_unmap(x);
    x->src = mmap(0, x->ssz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    x->dst = mmap(0, x->dsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(x->src != MAP_FAILED && x->dst != MAP_FAILED);
    memcpy(x->src, x->src0, x->ssz);
}

static double kernel_replays(KernelCtx *x, int arm, size_t n) {
    const Kernel *k = x->ks[arm];
    install(k);
    memcpy(x->dst, x->image, x->reset);
    uint64_t a = now();

    for (size_t it = 0; it < n; it++) {
        vsink += trace_run(k, x->recs, x->count, x->src, x->dst);
    }

    return (double)(now() - a);
}

static void kernel_block(void *p, int leader) {
    KernelCtx *x = p;
    kernel_map(x);
    kernel_replays(x, leader, 1);
}

static double kernel_arm(void *p, int arm) {
    KernelCtx *x = p;
    return kernel_replays(x, arm, x->iters);
}

typedef struct {
    const KernelCtx *x;
    const Kernel *k;
} TraceLoad;

static void kernel_load(void *p) {
    const TraceLoad *t = p;
    KernelCtx own = *t->x;
    kernel_map(&own);
    install(t->k);

    for (;;) {
        memcpy(own.dst, own.image, own.reset);

        for (size_t it = 0; it < own.iters; it++) {
            vsink += trace_run(t->k, own.recs, own.count, own.src, own.dst);
        }
    }
}

static void kernel_counters(KernelCtx *x, int arm, const char *name) {
    const Kernel *k = x->ks[arm];
    char pm[256];
    kernel_block(x, arm);
    install(k);
    memcpy(x->dst, x->image, x->reset);
    pmu_start();
    uint64_t a = now();

    for (size_t it = 0; it < x->iters; it++) {
        vsink += trace_run(k, x->recs, x->count, x->src, x->dst);
    }

    uint64_t b = now();
    pmu_stop(pm, sizeof pm, (double)(x->count * x->iters));
    out("KC,%s,%s,%.4f,%s\n", name, k->name, (double)(b - a) / (double)(x->count * x->iters), pm);
}

static void kernel_trace(const char *name, int p, const Rec *recs, uint64_t count, const u8x *src0, const u8x *image, size_t ssz, size_t dsz, size_t reset,
                         Kernel **ks) {
    static char names[T_MAXARMS][96];
    time_t t0 = time(0);
    int nk = 0, classed = 0, lead = -1;
    int derived = !strcmp(name, "strpbrk") || !strcmp(name, "strsep") || !strcmp(name, "strtok") || !strcmp(name, "strtok_r");

    char table[256];
    snprintf(table, sizeof table, "ours/%s.t", base_config->name);

    for (int i = 0; i < NK; i++) {
        if (K[i].prim == p && kernel_wanted(&K[i]) && !K[i].stub && (!derived || (K[i].ours && !K[i].tgt))) {
            ks[nk++] = &K[i];
            classed |= K[i].at != 0;
        }
    }

    KernelCtx x = {recs, count, trace_count(name), ssz, dsz, reset, src0, image, 0, 0, ks};
    kernel_map(&x);

    if (classed) {
        static Kernel rk;
        memset(&rk, 0, sizeof rk);
        reach_table(&rk.table);
        rk.prim = p;
        rk.ours = 1;
        rk.fn = ((void **)&rk.table)[p];
        install(&rk);
        memcpy(x.dst, image, reset);
        vsink += trace_run(&rk, recs, count, x.src, x.dst);
        int all = nk;
        nk = 0;

        for (int i = 0; i < all; i++) {
            if (!ks[i]->at || kb_reach_count[ks[i]->at]) {
                ks[nk++] = ks[i];
            }
        }
    }

    uint64_t want = 0;
    int have_want = 0;

    for (int i = 0; i < nk; i++) {
        install(ks[i]);
        memcpy(x.dst, image, reset);
        ks[i]->sum = trace_run(ks[i], recs, count, x.src, x.dst);

        if (!have_want && !strcmp(ks[i]->origin, "glibc")) {
            want = ks[i]->sum, have_want = 1;
        }

        lead = !strcmp(ks[i]->name, table) ? i : lead;
    }

    for (int i = 0; i < nk; i++) {
        if (have_want && ks[i]->sum != want) {
            fprintf(stderr, "TRACE %s: %s checksum %" PRIu64 " != glibc %" PRIu64 "\n", name, ks[i]->name, ks[i]->sum, want);
        }
    }

    if (lead > 0) {
        Kernel *k = ks[lead];
        memmove(ks + 1, ks, (size_t)lead * sizeof *ks);
        ks[0] = k;
    }

    if (nk > T_MAXARMS) {
        fprintf(stderr, "kbench: the trace %s: %d kernels, the first %d taken\n", name, nk, T_MAXARMS);
        nk = T_MAXARMS;
    }

    const Kernel *whole = 0;

    for (int i = 0; i < NK; i++) {
        whole = K[i].prim == p && !strcmp(K[i].name, table) ? &K[i] : whole;
    }

    pid_t pids[1024];
    TraceLoad load = {&x, whole ? whole : ks[0]};
    int cpus[1024], nload = load_cores(whole ? "the same trace through ours" : "the same trace through the leader",
                                       kernel_load, &load, ab_cpu, pids, cpus);
    char line[16384];
    size_t wl = (size_t)snprintf(line, sizeof line, "KK,%s,%" PRIu64 ",%d,%d", name, count, nk, nload);

    for (int i = 0; i < nk; i++) {
        snprintf(names[i], sizeof names[i], "%s", ks[i]->name);
        wl += wl < sizeof line - 256 ? (size_t)snprintf(line + wl, sizeof line - wl, ",%s", ks[i]->name) : 0;
    }

    out("%s\n", line);

    if (nk >= 2) {
        Arms arms = {&x, kernel_block, kernel_arm};
        tournament(&arms, nk, names, "KA", "KW", name, RES_TRACE);
    }

    for (int i = 0; i < nk; i++) {
        kernel_counters(&x, i, name);
    }

    load_release(pids, cpus, nload);
    kernel_unmap(&x);
    fflush(stdout);
    fprintf(stderr, "trace %s: %d kernels, %ld s\n", name, nk, (long)(time(0) - t0));
}

static void traces(const Workload *w, int zero) {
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
    CHECK(ks);
    derived_of("ours", ours_d);

    for (int t = 0; t < w->ntraces; t++) {
        const char *name = w->traces[t].name;
        uint64_t count = w->traces[t].count;
        const Rec *recs = w->traces[t].recs;
        int p = trace_prim(name);
        size_t reset = !zero ? dsz : written(recs, count, dsz);

        if (!trace_wanted(name) || !count) {
            continue;
        }

        if (once_table) {
            once_trace(name, recs, count, src, dst, image, reset);
        } else if (ab_mode) {
            ab_trace(name, recs, count);
        } else if (p < 0) {
            fprintf(stderr, "kbench: the trace %s is not one function's: left out\n", name);
        } else {
            kernel_trace(name, p, recs, count, src, image, ssz, dsz, reset, ks);
        }
    }

    free(ks);
    free(src);
    free(dst);
    free(image);
}

static void auto_plan(int jobs, int forced_cpu) {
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
    fact("clock_ghz.start", "%.3f", clock_ghz());
    plan_workers(cpus[0], all, nall);
    fact("workers", "%d", plan_ncpus);

    for (int i = 1; i < plan_ncpus; i++) {
        fact("worker.cpu", "%d", plan_cpus[i]);
    }

    if (slots_spec) {
        fact("slots.only", "%s", slots_spec);
    }

    phase("the slots below 513 bytes on the mixed trace, each candidate against the first, the close ones against the best");
    slot_tournament(&w);
    phase("the slots from 513 bytes on the grid, each candidate against the first, the close ones against the best");
    grid();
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
    "    ./strbench > strbench.txt            the whole plan\n" \
    "    ./strbench --slots memcmp > q.txt    one slot, to see that it runs\n" \
    "    ./strbench --cpu N > s.txt           the whole plan on CPU N, not the idlest\n" \
    "    ./strbench --licenses                what it is made of, and under which terms\n"

static int plan_args(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu") || !strcmp(argv[i], "--jobs") || !strcmp(argv[i], "--as") || !strcmp(argv[i], "--workers") ||
            !strcmp(argv[i], "--slots")) {
            i++;
        } else if (strcmp(argv[i], "--tty")) {
            return 0;
        }
    }

    return 1;
}

static void usage(void) {
    fprintf(stderr, "kbench --auto [--slots SLOTS] [--workers CPUS] [--tty]: every slot by a tournament (the plan), or the slots named (memcmp,fill.8)\n"
                    "kbench --cpu N --traces NAMES [--trace FILE|builtin] [--kernels SUBSTRINGS] [--exclude SUBSTRINGS] [--workers CPUS]: each\n"
                    "       function's kernels on its own trace by a tournament, with the counters of each, under the load of the same trace\n"
                    "       through ours on every other core\n"
                    "kbench --ab --cpu N --trace FILE --traces mixed --tables OURS,OTHER [--workers CPUS]: the acceptance, a process a run, net of\n"
                    "       the stand, under the load of the same A/B on every other core (the workers the plan would take, or CPUS)\n"
                    "kbench --list | --validate-only | --facts [--as HEX] | --write-workload FILE | --licenses\n"
                    "       and with each: [--cpu N] [--jobs J] [--meta FILE]\n");
    exit(2);
}

int main(int argc, char **argv) {
    kl_glibc_init();
    int cpu = -1, jobs = 4, list = 0, validate_only = 0, plan = kl_portable && plan_args(argc, argv), tty = 0, facts_only = 0;
    const char *trace = 0, *metafile = 0, *write_workload = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : 0;
#define OPT(s) (!strcmp(a, s) && v && (++i, 1))
        if (OPT("--cpu")) {
            cpu = atoi(v);
        } else if (OPT("--kernels")) {
            kfilter = v;
        } else if (OPT("--exclude")) {
            kexclude = v;
        } else if (OPT("--trace")) {
            trace = v;
        } else if (OPT("--traces")) {
            tfilter = v;
        } else if (OPT("--tables")) {
            tabfilter = v;
        } else if (!strcmp(a, "--ab")) {
            ab_mode = 1;
        } else if (OPT("--once")) {
            once_table = v;
        } else if (OPT("--jobs")) {
            jobs = atoi(v);
        } else if (OPT("--meta")) {
            metafile = v;
        } else if (!strcmp(a, "--list")) {
            list = 1;
        } else if (!strcmp(a, "--validate-only")) {
            validate_only = 1;
        } else if (OPT("--workers")) {
            workers_spec = v;
        } else if (OPT("--slots")) {
            slots_spec = v;
            plan = 1;
        } else if (OPT("--write-workload")) {
            write_workload = v;
        } else if (!strcmp(a, "--auto")) {
            plan = 1;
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

    if (!plan && !list && !validate_only && !facts_only && !once_table && !tfilter) {
        usage();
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
        auto_plan(n < 1 ? 1 : n > 32 ? 32 : n, cpu);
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
    Workload w;
    int zero = 0;

    if (once_table) {
        if (cpu >= 0) {
            CHECK(!pin(cpu));
        }

        CHECK(trace && tfilter);
        load_workload(trace, &w, &zero);
        build_tables();
        out("ONCE-START\n");
        traces(&w, zero);
        return 0;
    }

    if (cpu < 0 && !validate_only) {
        fprintf(stderr, "kbench: --ab and --traces need --cpu: the measurement runs on that core under the load of the same work on every other\n");
        return 2;
    }

    if (!validate_only && !ab_mode) {
        char buf[1024], *sv;
        snprintf(buf, sizeof buf, "%s", tfilter);

        for (char *n = strtok_r(buf, ",", &sv); n; n = strtok_r(0, ",", &sv)) {
            int p = trace_prim(n);
            validate_prims |= p >= 0 ? 1u << p : 0;
        }

        if (!validate_prims) {
            fprintf(stderr, "kbench: --traces %s: none of them is one function's\n", tfilter);
            return 2;
        }
    }

    validate_all(jobs);

    if (metafile) {
        meta(metafile);
    }

    if (validate_only) {
        return 0;
    }

    load_nall = allowed_cpus(load_all, 1024);

    if (cpu >= 0) {
        CHECK(!pin(cpu));
    }

    neighbours_start(cpu);
    ghz_start = clock_ghz();
    fprintf(stderr, "clock: %.3f GHz\n", ghz_start);

    if (ab_mode) {
        CHECK(trace && strcmp(trace, "builtin") && tabfilter);
        load_workload(trace, &w, &zero);
        build_tables();
    } else {
        if (trace && strcmp(trace, "builtin")) {
            load_workload(trace, &w, &zero);
        } else {
            CHECK(!workload_generate(&w, 1));
        }

        pmu_default();
    }

    traces(&w, zero);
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
