/*
 * dispatch.c: the table of primitives, chosen from cpuid, and the public entry
 * points. str_table starts as the SSE2 set, so a call before the constructor
 * ran is correct on any x86-64. The constructor replaces it with the table of
 * the machine's kind, a configuration. Neither the kinds nor their tables are
 * typed: a kind is a set of the facts str_host_of tells that some machine of
 * the fleet has, and the build makes every slot of its table from what those
 * machines measured (dev/rules.py, configs.inc), with the thresholds it
 * measured at several values (scan_tables); the kinds whose tables came out
 * the same share a configuration. They mix freely, since implementations reach
 * each other only through the table. A copy and a fill past what the entry
 * settles go to the kernel of the length's class (the table's copy[] and
 * fill[], common.h): a loop, rep movsb or rep stosb, the stores around the
 * caches, each where the kind's machines measured it best; the classes of
 * those stores are the host's, by its L3 (str_classes).
 *
 * What a host runs is chosen in two tiers (dev/opt/library.py lays them out):
 * a configuration's entries, the first blocks of the public functions, are its
 * own copies, together in a few pages; the kernels behind them are reached
 * through the table, so str_select may give a host any kernel and the
 * parameters the kernels read (str_params) whatever its configuration.
 *
 * The entry points str_memcpy and so on jump through the table; they are the
 * public functions (a libc build renames them with -Dstr_memcpy=memcpy ... on
 * the command line) and the way implementations call the public functions;
 * the kernels they call through their slots themselves.
 */
#include "common.h"

/* The tables: the initial str_table and str_params, str_configs with their thresholds, str_kinds.
   They are not typed: dev/rules.py makes them when this file is compiled (configs.inc), of what the
   machines of the fleet measured (dev/lab/fleet/, by dev/lab/fleet.py's rule). */
/* clang-format off */
#include "configs.inc"
/* clang-format on */

const unsigned str_nconfigs = sizeof str_configs / sizeof str_configs[0];
const unsigned str_nkinds = sizeof str_kinds / sizeof str_kinds[0];
const unsigned str_nkernels = sizeof str_kernels / sizeof str_kernels[0];

static inline void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}

static inline int bit(unsigned word, unsigned i) {
    return (word >> i) & 1;
}

/* The instructions; everything the decisions need, so that they can be made
   again from any snapshot (the test feeds it other hosts). */
void str_cpuid_read(struct str_cpuid *c) {
    unsigned r[4];
    cpuid(0, 0, r);
    c->max_leaf = r[0];
    c->vendor_ebx = r[1];
    c->vendor_edx = r[3];
    c->vendor_ecx = r[2];
    /* leaf 7 past the highest leaf reads as the highest one on Intel, garbage
       either way: str_host_of looks at max_leaf before it believes ebx7 */
    cpuid(1, 0, r);
    c->eax1 = r[0];
    c->ecx1 = r[2];
    cpuid(7, 0, r);
    c->ebx7 = r[1];
    cpuid(0x80000001u, 0, r);
    c->ecx81 = r[2];
    c->xcr0 = 0;
    /* what cpuid says of the caches, all of it read (past a CPU's leaves it answers with
       another's): str_l3_kib believes what it may */
    unsigned ext[4], amd[4], leaf4[24], leaf1d[24], brand[4];
    cpuid(0x80000000u, 0, ext);
    cpuid(0x80000006u, 0, amd);
    cpuid(0x80000002u, 0, brand);
    /* Rosetta 2 says GenuineIntel, a Westmere (6/0x2c) with BMI1, which none was: its brand string
       tells it, "VirtualApple @ 2.50GHz"; no branch, the leaf read whatever the CPU has */
    c->translated = (ext[0] >= 0x80000004u) & (brand[0] == 0x74726956) & (brand[1] == 0x416c6175) & (brand[2] == 0x656c7070);

    for (unsigned sub = 0; sub < 8; sub++) {
        cpuid(4, sub, r);
        leaf4[3 * sub] = r[0];
        leaf4[3 * sub + 1] = r[1];
        leaf4[3 * sub + 2] = r[2];
        cpuid(0x8000001du, sub, r);
        leaf1d[3 * sub] = r[0];
        leaf1d[3 * sub + 1] = r[1];
        leaf1d[3 * sub + 2] = r[2];
    }

    c->l3_kib = str_l3_kib(c, ext[0], amd[3], leaf4, leaf1d);

    if (bit(c->ecx1, 27)) { /* uncoverable: xgetbv faults without OSXSAVE, a CPU this test does not run on */
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        c->xcr0 = lo;
    }
}

/* A snapshot's vendor, its family and model with their extended fields (Intel's 6 and AMD's
   0x19 and 0x1a are base 6 and base 15 plus the extension), for a microarchitecture's choices. */
static int is_intel(const struct str_cpuid *c) {
    return c->vendor_ebx == 0x756e6547 && c->vendor_edx == 0x49656e69 && c->vendor_ecx == 0x6c65746e;
}

static int is_amd(const struct str_cpuid *c) {
    return c->vendor_ebx == 0x68747541 && c->vendor_edx == 0x69746e65 && c->vendor_ecx == 0x444d4163;
}

/* The third-level cache of the deterministic cache parameters (Intel's leaf 4, AMD's 0x8000001d,
   one encoding: eax, ebx and ecx of subleaves 0..7, a cache each up to the first null one), KiB,
   0 for none. */
static unsigned l3_of(const unsigned *leaf) {
    unsigned kib = 0;

    for (unsigned sub = 0; sub < 8; sub++) {
        const unsigned *r = leaf + 3 * sub;

        if (!(r[0] & 31)) {
            break;
        }

        if ((r[0] >> 5 & 7) == 3) {
            kib = (unsigned)(((r[1] >> 22) + 1ull) * ((r[1] >> 12 & 0x3ff) + 1) * ((r[1] & 0xfff) + 1) * (r[2] + 1) >> 10);
        }
    }

    return kib;
}

/* The L3 the core shares, KiB, 0 unknown: an AMD's 0x8000001d, one CCX's L3 (where the highest
   extended leaf, ext_max, reaches it), else its 0x80000006 edx, the size in 512 KiB units in bits
   31..18, which on an EPYC is the whole package's (a 7B12's 256 MB for its CCXs' 16, glibc's
   16 MB); anyone else's leaf 4 (leaf4), where the highest leaf reaches 4. */
unsigned str_l3_kib(const struct str_cpuid *c, unsigned ext_max, unsigned edx86, const unsigned *leaf4, const unsigned *leaf1d) {
    if (is_amd(c)) {
        unsigned ccx = ext_max >= 0x8000001du ? l3_of(leaf1d) : 0;
        return ccx ? ccx : ext_max >= 0x80000006u ? (edx86 >> 18) * 512 : 0;
    }

    return c->max_leaf >= 4 ? l3_of(leaf4) : 0;
}

static unsigned family_of(const struct str_cpuid *c) {
    unsigned f = (c->eax1 >> 8) & 0xf;
    return f == 0xf ? f + ((c->eax1 >> 20) & 0xff) : f;
}

/* The model with its extended field: the one question asked of it is of a family 6 */
static unsigned model_of(const struct str_cpuid *c) {
    return ((c->eax1 >> 4) & 0xf) | ((c->eax1 >> 12) & 0xf0);
}

unsigned str_host_of(const struct str_cpuid *c) {
    unsigned have = is_amd(c) ? STR_AMD : 0;

    if (c->max_leaf < 7) {
        return have;
    }

    int intel = is_intel(c);
    unsigned family = family_of(c), model = model_of(c);
    unsigned ecx1 = c->ecx1, ebx7 = c->ebx7, ecx81 = c->ecx81;
    have |= bit(ebx7, 9) ? STR_ERMS : 0;   /* fast rep movsb/stosb */

    /* x86-64-v2: SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF/SAHF */
    if (!(bit(ecx1, 0) && bit(ecx1, 9) && bit(ecx1, 19) && bit(ecx1, 20) && bit(ecx1, 23) && bit(ecx1, 13) && bit(ecx81, 0))) {
        return have;
    }

    have |= STR_SSE42;

    /* x86-64-v3: AVX, AVX2, BMI1, BMI2, F16C, FMA, LZCNT, MOVBE, OSXSAVE with YMM state */
    if (!(bit(ecx1, 27) && bit(ecx1, 28) && bit(ecx1, 29) && bit(ecx1, 12) && bit(ecx1, 22)
          && bit(ebx7, 5) && bit(ebx7, 3) && bit(ebx7, 8) && bit(ecx81, 5))) {
        return have;
    }

    if ((c->xcr0 & 0x06) != 0x06) {
        return have;
    }

    have |= STR_AVX2;

    /* x86-64-v4: AVX512F, BW, CD, DQ, VL with opmask and ZMM state */
    if (!(bit(ebx7, 16) && bit(ebx7, 30) && bit(ebx7, 28) && bit(ebx7, 17) && bit(ebx7, 31) && (c->xcr0 & 0xe0) == 0xe0)) {
        return have;
    }

    have |= STR_AVX512;
    /* 512-bit registers lower the clock of Skylake-SP and its Cascade/Cooper Lake
       siblings (family 6 model 0x55); glibc keeps to 256 bits there too */

    if (!(intel && family == 6 && model == 0x55)) {
        have |= STR_ZMM;
    }

    return have;
}

unsigned str_host(void) {
    struct str_cpuid c;
    str_cpuid_read(&c);
    return str_host_of(&c);
}

/* The last configuration whose needs the host meets. */
/* The configuration of the host's kind. A host of a kind the fleet has no machine of takes the kind
   that shares the most facts with it, of those whose configuration its features execute (the first
   is any x86-64's); of equal ones the later, which has more of them. */
const struct str_config *str_choose_for(unsigned host) {
    const unsigned facts = STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD;
    const struct str_kind *best = &str_kinds[0];
    unsigned most = 0;

    for (unsigned i = 0; i < str_nkinds; i++) {
        unsigned shared = 0;

        for (unsigned same = ~(str_kinds[i].facts ^ host) & facts; same; same &= same - 1) {
            shared++;
        }

        if (!(str_configs[str_kinds[i].config].needs & ~host) && shared >= most) {
            best = &str_kinds[i];
            most = shared;
        }
    }

    return &str_configs[best->config];
}

/* A configuration's classes for a host: the stores around the caches, the table's copy_nt and fill_nt, in every
   class that begins at the configuration's share of the host's L3 (in 256ths; 0: in none) or past it, and at
   1 MiB or past it, below which nothing measured those stores; in none where cpuid tells no L3. */
void str_classes(struct str_config *config, unsigned l3_kib) {
    size_t copy_from = (size_t)l3_kib * 4 * config->copy_nt_l3, fill_from = (size_t)l3_kib * 4 * config->fill_nt_l3;

    for (unsigned k = 20; k < STR_CLASSES; k++) {
        if (copy_from && ((size_t)1 << k) >= copy_from) {
            config->table.copy[k] = config->table.copy_nt;
        }

        if (fill_from && ((size_t)1 << k) >= fill_from) {
            config->table.fill[k] = config->table.fill_nt;
        }
    }
}

/* The host's choice: the configuration of its kind, its classes as the host's L3 has them, and its
   thresholds. Nothing of it is a rule about a model: what a kind of machine takes, its kernels and where
   each method of theirs starts, the build made of the fleet's measurements (configs.inc). */
void str_select(const struct str_cpuid *c, struct str_config *out, struct str_params *params) {
    unsigned host = str_host_of(c);

    if (c->translated) {
        /* Rosetta translates pcmpistri 28..32x slower than sse2's table scans run: strspn 317 ns a
           call of its trace against 11.3, strcspn 790 against 24.8, the mixed trace 75.0 against
           19.2 (glibc, pcmpistri's too, 91.2; an M1 and an M5 under OrbStack, strbench 2026-11-29) */
        host &= ~(unsigned)STR_SSE42;
    }

    *out = *str_choose_for(host);
    str_classes(out, c->l3_kib);
    *params = out->params;
}

static struct str_config chosen; /* str_dispatch's: the host's */

const struct str_config *str_choose(void) {
    if (!chosen.name) {
        str_dispatch();
    }

    return &chosen;
}

void str_dispatch(void) {
    struct str_cpuid c;
    str_cpuid_read(&c);
    str_select(&c, &chosen, &str_params);
    str_table = chosen.table;
}

__attribute__((constructor)) static void select_table(void) {
    str_dispatch();
}

void *str_memcpy(void *d, const void *s, size_t n) {
    return str_table.memcpy(d, s, n);
}

void *str_memmove(void *d, const void *s, size_t n) {
    return str_table.memmove(d, s, n);
}

void *str_memset(void *d, int c, size_t n) {
    return str_table.memset(d, c, n);
}

int str_memcmp(const void *a, const void *b, size_t n) {
    return str_table.memcmp(a, b, n);
}

size_t str_strlen(const char *s) {
    return str_table.strlen(s);
}

char *str_strcpy(char *d, const char *s) {
    return str_table.strcpy(d, s);
}

char *str_strcat(char *d, const char *s) {
    return str_table.strcat(d, s);
}

int str_strcmp(const char *a, const char *b) {
    return str_table.strcmp(a, b);
}

size_t str_strspn(const char *s, const char *set) {
    return str_table.strspn(s, set);
}

size_t str_strcspn(const char *s, const char *set) {
    return str_table.strcspn(s, set);
}

void *str_memchr(const void *s, int c, size_t n) {
    return str_table.memchr(s, c, n);
}

size_t str_strnlen(const char *s, size_t n) {
    return str_table.strnlen(s, n);
}
