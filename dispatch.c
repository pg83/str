/*
 * dispatch.c: the table of primitives, chosen from cpuid, and the public entry
 * points. str_table starts as the SSE2 set, so a call before the constructor
 * ran is correct on any x86-64. The constructor replaces it with one of the
 * configurations below: each one names every slot explicitly, and they mix
 * freely, since implementations reach each other only through the table. A
 * Skylake-SP gets the 256-bit AVX-512 first blocks over the AVX2 kernels, a
 * Zen 4 the 512-bit ones, an AVX2 machine the AVX2 set; strspn and strcspn
 * are SSE4.2 (pcmpistri) on the SSE4.2 hosts and shuffle-based 32-byte scans
 * above; copies and fills of 4096 bytes
 * and more go to the copy_huge and fill_huge slots, rep movsb/stosb where
 * str_select found them fast (never without ERMS).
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

/* clang-format off */
struct str_table str_table = {
    .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
    .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
    .strspn = strspn_sse2, .strcspn = strcspn_sse2,
    .copy_large = copy_large_sse2, .fill_large = fill_large_sse2, .memcmp_large = memcmp_large_sse2,
    .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2,
    .copy_huge = copy_huge_sse2, .fill_huge = fill_huge_sse2,
    .memchr = memchr_sse2, .memchr_large = memchr_large_sse2,
    .strnlen = strnlen_sse2, .strnlen_large = strnlen_large_sse2,
};

const struct str_config str_configs[] = {
    {"sse2", 0, {
        .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
        .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
        .strspn = strspn_sse2, .strcspn = strcspn_sse2,
        .copy_large = copy_large_sse2, .fill_large = fill_large_sse2, .memcmp_large = memcmp_large_sse2,
        .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2,
        .copy_huge = copy_huge_sse2, .fill_huge = fill_huge_sse2,
        .memchr = memchr_sse2, .memchr_large = memchr_large_sse2,
        .strnlen = strnlen_sse2, .strnlen_large = strnlen_large_sse2,
    }},
    /* The SSE4.2 hosts: Intel's Nehalem to Ivy Bridge for the most part, whose rep stosb fills
       from 4 KiB (str_select gives anyone else the loop). With it the memset trace ran 0.72x the
       loop's on an Ivy Bridge, 0.73..0.77x on two Sandy Bridges, 0.91x on a Sandy Bridge Xeon,
       the mixed trace 0.976, 0.987 and 0.996, 0.990; cold 1.2..2.3x the GB/s (strbench,
       2026-11-29), a Sandy Bridge's warm fills of 4..16 KiB 0.68..0.89x. */
    {"sse42", STR_SSE42, {
        .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
        .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
        .strspn = strspn_sse42, .strcspn = strcspn_sse42,
        .copy_large = copy_large_sse2, .fill_large = fill_large_sse2, .memcmp_large = memcmp_large_sse2,
        .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2,
        .copy_huge = copy_huge_sse2, .fill_huge = fill_huge_rep,
        .memchr = memchr_sse2, .memchr_large = memchr_large_sse2,
        .strnlen = strnlen_sse2, .strnlen_large = strnlen_large_sse2,
    }},
    {"avx2", STR_SSE42 | STR_AVX2, {
        .memcpy = memcpy_avx2, .memmove = memmove_avx2, .memset = memset_avx2, .memcmp = memcmp_avx2,
        .strlen = strlen_avx2, .strcpy = strcpy_avx2, .strcat = strcat_avx2, .strcmp = strcmp_avx2,
        .strspn = strspn_avx2, .strcspn = strcspn_avx2,
        .copy_large = copy_large_avx2, .fill_large = fill_large_avx2, .memcmp_large = memcmp_large_avx2,
        .strlen_tail = strlen_tail_avx2, .strcmp_tail = strcmp_tail_avx2, .strcpy_long = strcpy_long_avx2,
        .copy_huge = copy_huge_avx2, .fill_huge = fill_huge_avx2,
        .memchr = memchr_avx2, .memchr_large = memchr_large_avx2,
        .strnlen = strnlen_avx2, .strnlen_large = strnlen_large_avx2,
    }},
    /* Skylake-SP and its Cascade/Cooper Lake siblings: AVX-512 mostly at 256
       bits (glibc keeps to 256 bits there for the clock licenses), and the
       entries and kernels laid out with branches kept off 32-byte boundaries

       for the JCC erratum (*_jcc). memmove, memset, memcmp and strlen take
       their 64-byte entries: on a Xeon Gold 6148 with turbo, the workload's
       traces of them run 0.63x, 0.80x, 0.86x and 0.71x the time of the
       256-bit ones, and the mixed trace 0.90x (11.6 ns a call against 12.8;
       glibc 14.7); strnlen's its trace 0.79..0.96x on the fleet's five
       Skylake-SPs and Cascade Lakes (strbench, 2026-11-29). The core's
       clock is the same either way (3.20 GHz against 3.18 by APERF/MPERF):
       the EVEX code at 256 bits takes the license too.
       memcpy's 64-byte entry: the mixed trace 0.987x with turbo, 0.971x with
       the clock held. strcpy, strcat, strspn and strcmp lose with 64-byte
       entries (up to 1.23x), memchr comes out even (dev/lab, 2026-11-04;
       dev/lab/tune.py proposes, the mixed trace decides). */
    {"evex", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .memcpy = memcpy_evex512_jcc, .memmove = memmove_evex512_jcc, .memset = memset_evex512_jcc, .memcmp = memcmp_evex512_jcc,
        .strlen = strlen_evex512_jcc, .strcpy = strcpy_evex_jcc, .strcat = strcat_evex_jcc, .strcmp = strcmp_evex_jcc,
        .strspn = strspn_avx2_jcc, .strcspn = strcspn_avx2_jcc,
        .copy_large = copy_large_avx2_jcc, .fill_large = fill_large_avx2_jcc, .memcmp_large = memcmp_large_avx2_jcc,
        .strlen_tail = strlen_tail_avx2_jcc, .strcmp_tail = strcmp_tail_evex_jcc, .strcpy_long = strcpy_long_avx2_jcc,
        .copy_huge = copy_huge_evex512_jcc, .fill_huge = fill_huge_rep_jcc,
        .memchr = memchr_evex_jcc, .memchr_large = memchr_large_avx2_jcc,
        .strnlen = strnlen_evex512_jcc, .strnlen_large = strnlen_large_avx2_jcc,
    }},
    /* AVX-512 at 512 bits: Zen 4 and 5, Ice Lake and later. The memory functions
       and strlen take one 64-byte block first; strcpy, strcat and strcmp keep
       the 16-byte first blocks (measured best), their strcpy_long and
       strcmp_tail kernels are 64-byte; copy_large and memcmp_large stay
       32-byte. copy_huge is copy_huge_evex512's 64-byte loop: a Ryzen 7
       9700X's copies of 4..16 KiB warm 301..317 GB/s against the 32-byte
       loop's 191..220, skewed 200..277 against 182..207, cold 19.4..20.8
       against 21.9..22.8, its memcpy and memmove traces 0.99..1.02x; the
       local Zen 5's warm 1.4x, cold 0.88..0.93x; a Sapphire Rapids' warm
       124..130 against 88..103 at 4..8 KiB (strbench, 2026-11-27 and 29).
       Zen 4's is the 32-byte loop, ahead at 4..8 KiB there (an EPYC 9654's
       79.8 and 93.0 GB/s against 69.8 and 80.3; 115 against 97 before). Zen 5's
       memset was rep stosb, whose short start won the workload's memset trace
       (0.80x, the evex512r configuration, 2026-11-04); on the 20 programs' own
       calls it lost on 18 and tied on 2 (dev/lab/pizdos.py trace, 2026-11-10:
       0.77 of glibc's time over them against this configuration's 0.32). */
    {"evex512", STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM, {
        .memcpy = memcpy_evex512, .memmove = memmove_evex512, .memset = memset_evex512, .memcmp = memcmp_evex512,
        .strlen = strlen_evex512, .strcpy = strcpy_evex, .strcat = strcat_evex, .strcmp = strcmp_evex,
        .strspn = strspn_avx2_zen, .strcspn = strcspn_avx2_zen,
        .copy_large = copy_large_avx2, .fill_large = fill_large_evex512, .memcmp_large = memcmp_large_avx2,
        .strlen_tail = strlen_tail_evex512, .strcmp_tail = strcmp_tail_evex512, .strcpy_long = strcpy_long_evex512,
        .copy_huge = copy_huge_evex512, .fill_huge = fill_huge_rep,
        .memchr = memchr_evex512, .memchr_large = memchr_large_avx2,
        .strnlen = strnlen_evex512, .strnlen_large = strnlen_large_avx2,
    }},
};

const unsigned str_nconfigs = sizeof str_configs / sizeof str_configs[0];
/* clang-format on */

/* What the kernels read before the constructor runs too: str_select's for a host it knows nothing of. */
struct str_params str_params = {32768, 32768, SIZE_MAX, 8u << 20, REP_THRESHOLD};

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

/* Intel's family 6 models by core: Haswell's and Skylake's clients (Kaby, Coffee, Whiskey, Amber and
   Comet Lake are Skylake's core), and the ones with Gracemont cores, all of them (Alder Lake-N) or
   beside Golden and Raptor Cove ones (Alder and Raptor Lake, one choice for whichever core a thread
   runs on). */
static const unsigned char INTEL_CLIENT_HSW_SKL[] = {0x3c, 0x45, 0x46, 0x4e, 0x5e, 0x8e, 0x9e, 0xa5, 0xa6};
static const unsigned char INTEL_GRACEMONT[] = {0xbe, 0x97, 0x9a, 0xb7, 0xba, 0xbf};
static const unsigned char INTEL_HYBRID[] = {0x97, 0x9a, 0xb7, 0xba, 0xbf}; /* Alder and Raptor Lake */

static int listed(const unsigned char *models, unsigned n, unsigned model) {
    for (unsigned i = 0; i < n; i++) {
        if (models[i] == model) {
            return 1;
        }
    }

    return 0;
}

static unsigned family_of(const struct str_cpuid *c) {
    unsigned f = (c->eax1 >> 8) & 0xf;
    return f == 0xf ? f + ((c->eax1 >> 20) & 0xff) : f;
}

static unsigned model_of(const struct str_cpuid *c) {
    unsigned f = (c->eax1 >> 8) & 0xf, m = (c->eax1 >> 4) & 0xf;
    return f == 6 || f == 0xf ? m | ((c->eax1 >> 12) & 0xf0) : m;
}

unsigned str_host_of(const struct str_cpuid *c) {
    if (c->max_leaf < 7) {
        return 0;
    }

    int intel = is_intel(c);
    unsigned family = family_of(c), model = model_of(c);
    unsigned ecx1 = c->ecx1, ebx7 = c->ebx7, ecx81 = c->ecx81;
    unsigned have = bit(ebx7, 9) ? STR_ERMS : 0;   /* fast rep movsb/stosb */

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
const struct str_config *str_choose_for(unsigned host) {
    const struct str_config *best = &str_configs[0];

    for (unsigned i = 1; i < str_nconfigs; i++) {
        if ((str_configs[i].needs & ~host) == 0) {
            best = &str_configs[i];
        }
    }

    return best;
}

/* The configuration by the host's features; then what its microarchitecture wants of the
   kernels and the parameters, each a measured choice. The copies' figures are strbench's
   sweeps (dev/lab/strbench.py, 2026-11-27: a core with the clock held at its nominal
   frequency, GB/s of copies again and again into lines that stay in the caches as far as
   they fit, "warm", or not, "cold"; "skewed": the destination 33 bytes off the source's
   offset in its line), the EPYC 9654's taken once on a host we only hear back from; the fleet's
   of 2026-11-29 (.lab/fleet-1129) from 31 runs on 26 kinds of host, most of them VMs. */
void str_select(const struct str_cpuid *c, struct str_config *out, struct str_params *params) {
    unsigned host = str_host_of(c);

    if (c->translated) {
        /* Rosetta translates pcmpistri 28..32x slower than sse2's table scans run: strspn 317 ns a
           call of its trace against 11.3, strcspn 790 against 24.8, the mixed trace 75.0 against
           19.2 (glibc, pcmpistri's too, 91.2; an M1 and an M5 under OrbStack, strbench 2026-11-29) */
        host &= ~(unsigned)STR_SSE42;
    }

    *out = *str_choose_for(host);
    unsigned family = family_of(c), model = model_of(c);
    /* rep movsb skewed: 5x slower than the loop at 4..8 KiB on Broadwell, no faster at 16; 1.5x
       slower up to 16 KiB on Zen 5, ahead from 32 */
    params->copy_rep = params->copy_rep_skew = 32768;
    params->copy_nt = SIZE_MAX;
    /* the stores around the caches from 8 MiB: of 1 to 32 MiB the best over pizdos's programs'
       fills on Broadwell (avx2.c) */
    params->fill_nt = 8u << 20;
    params->fill_rep = REP_THRESHOLD;

    if (is_intel(c) && family == 6 && model != 0x55 && (out->needs & STR_AVX2) && !(out->needs & STR_AVX512)) {
        /* Intel's AVX2 cores, Broadwell-EP's measured first (E5-2696 v4 with 55 MB of L3, E5-2690 v4
           with 35): skewed at 32..128 KiB the loop 20.4 GB/s, rep movsb 15.2 (16.8 against 15.1 at
           128), rep ahead from 256 (13.3 against 12.2); and once source and destination fill half
           the L3, rep movsb 4.3..6.0 GB/s, the stores around the caches 8.4..11.8 (the 55 MB one warm
           at 32 MiB 11.8 against 4.9, even at 16; the 35 MB one 13.2 against 9.4 at 16), as glibc's
           from L3/8. The fleet's Haswells, Skylakes, Raptor Lake and Alder Lake-N the same (strbench,
           2026-11-29): skewed at 32..128 KiB the loop 1.06..1.73x rep's GB/s, rep ahead from 256 KiB
           on the Haswells and Skylakes; cold from 1 MiB the stores around the caches 1.2..1.9x the
           loop's and rep's (an E5-2673 v3 9.4..10.4 against 5.2..6.0, an N150 9.2..9.9 against 5.4),
           warm from 4 MiB 1.3..2x, where their memcpy trace spends most of its time; at 1..2 MiB
           warm 0.84..1.36x (an N150's 19.2 against 22.8 at 1 MiB, a Raptor Lake's 31.2 against
           23.0). */
        params->copy_rep_skew = 262144;
        params->copy_nt = c->l3_kib ? (size_t)c->l3_kib << 8 : SIZE_MAX;
        /* fills stay rep stosb's from 4 KiB: on Broadwell fill_large's loop up to 32 KiB was ahead in
           the sweeps (warm 67.0..68.6 GB/s against 58.1..66.6 at 4..16 KiB, cold 11.2..7.2 against
           10.1..5.3) but the memset trace, its fills past 4 KiB into L3, ran 1.009 and 1.017 of it
           there (an A/B in both link orders, 2026-11-28): the sweeps have no lines in L3 */

        if (listed(INTEL_CLIENT_HSW_SKL, sizeof INTEL_CLIENT_HSW_SKL, model)) {
            /* the clients' rep movsb ahead from 16 KiB at one offset: warm 1.10..1.32x the loop's
               GB/s (an i5-8600 110.0 against 83.6..92.0), cold 1.14..1.42x; at 8 KiB the loop warm
               1.13..1.18x, rep cold 1.15..1.41x (i7-4770K, i5-7500, i5-8600). The servers (an
               E5-2673 v3, an E5-2687W v4) cold at 16..32 KiB rep 0.86..0.88x: 32 KiB there. */
            params->copy_rep = 16384;
        }

        if (listed(INTEL_GRACEMONT, sizeof INTEL_GRACEMONT, model)) {
            /* a Gracemont's rep movsb skewed behind the loop up to 512 KiB (an N150 25.4..26.2 GB/s
               against 28.3..28.9 at 64..512 KiB, even at 1 MiB), and its rep stosb at 4..32 KiB
               warm 41.0..49.8 GB/s against fill_huge_sse2's loop 56.7..87.0, level from 64 KiB */
            params->copy_rep_skew = SIZE_MAX;
            params->fill_rep = 65536;
        }

        if (listed(INTEL_HYBRID, sizeof INTEL_HYBRID, model)) {
            /* Alder and Raptor Lake: the stores around the caches from 1 MiB, warm 1.36..1.63x rep's
               and the loop's GB/s at 1..4 MiB (an i5-1340P 31.2 against 23.0 at 1 MiB, an i7-1260P
               25.2 against 15.5), cold 1.27..1.43x; an N150's, Gracemont's alone, behind at 1 MiB
               (19.2 against 22.8): L3/4 there */
            params->copy_nt = 1u << 20;
        }
    } else if (is_intel(c) && family == 6 && model == 0x55 && (out->needs & STR_AVX512)) {
        /* Skylake-SP (Xeon Gold 6148; the evex configuration, its 64-byte loop): no rep movsb. The
           loop 105 and 125 GB/s at 4 and 8 KiB against rep movsb's 72 and 97, skewed 87..80 at 4..16
           against 43..62. In L1 and L2 rep was ahead from 16 KiB (112 GB/s against 88, 21 against 12
           at 1 MiB), but in L3 the loops copy 16 KiB..1 MiB at 8.6..9.8 GB/s against its 7.5..8.3
           (kbench --sweeps' l3), and the traces, their copies past 4 KiB into L3, ran without it at
           0.976..0.983 (memmove), 0.990..0.995 (memcpy) and 0.995 (the mix) of rep from 16 KiB (an
           A/B in both link orders, 2026-11-28). The stores around the caches 7 GB/s at every size:
           none. */
        params->copy_rep = params->copy_rep_skew = SIZE_MAX;
    } else if (is_amd(c) && family == 0x19 && (out->needs & STR_ZMM)) {
        /* Zen 4 (EPYC 9654 under KVM): no rep movsb skewed, 24..36 GB/s at 32 KiB..4 MiB, the loop
           56..45 (glibc's own threshold there is 12 MiB). At one offset rep movsb from 1 MiB, where
           it keeps up (warm 45.4..45.8 GB/s at 1..4 MiB, the loop skewed 44.5..44.9), not below
           (22.3 GB/s warm at 512 KiB, the loops 41.5..46.2). The stores around the caches from 3/4
           of the L3 cpuid tells, glibc's own threshold (12 MiB there, where KVM tells 16 MB): cold
           21.7..22.9 GB/s at 8..32 MiB against 17.2..18.7, warm 26.7 against 22.1 at 16 MiB, but
           27.4 against 35.9 at 8, skewed 27.2 against 38.7 (strbench, 2026-11-28; 3/8 of it put
           8 MiB among them). */
        out->table.copy_huge = copy_huge_avx2; /* the 32-byte loop and the stores around the caches */
        params->copy_rep = 1u << 20;
        params->copy_rep_skew = SIZE_MAX;
        params->copy_nt = c->l3_kib ? (size_t)c->l3_kib * 768 : SIZE_MAX;
    } else if (is_amd(c) && (family == 0x17 || family == 0x19)) {
        /* Zen 1, 2 and 3 (family 0x19 without 512-bit registers): no rep movsb or stosb, the stores
           around the caches from 3/4 of the L3, glibc's own thresholds there. A Ryzen 5 5500X3D's
           copies warm at 1..16 MiB rep movsb 23.1..24.8 GB/s, the loop 41.5..44.2, skewed 13.3..15.2
           against 39.5..44.4, its memcpy trace 1.41 of glibc's time and 0.99 without rep; its fills
           warm at 1..16 MiB rep stosb 21.5..24.7, glibc's loop 68.4..77.8; an EPYC 7763's warm at
           4..32 KiB rep stosb 60.5..87.6, the loop 95.0..97.3; its copies warm at 16 and 32 MiB the
           stores around the caches 22.0 and 20.7 against the loop's 19.1 and 13.6, at 8 MiB 21.8
           against 27.1 (strbench, 2026-11-29). Fills reach fill_huge from fill_nt on: its stores
           around the caches. */
        params->copy_rep = params->copy_rep_skew = SIZE_MAX;
        params->copy_nt = c->l3_kib ? (size_t)c->l3_kib * 768 : SIZE_MAX;
        params->fill_nt = c->l3_kib ? (size_t)c->l3_kib * 768 : params->fill_nt;
        params->fill_rep = params->fill_nt;
    }

    if (!is_intel(c) && out->table.fill_huge == fill_huge_rep && !(out->needs & STR_AVX2)) {
        /* the sse42 configuration's rep stosb is Intel's: anyone else's fills the loop's */
        out->table.fill_huge = fill_huge_sse2;
    }

    if (!(host & STR_ERMS)) {
        /* no fast rep movsb and stosb (a Zen 1 or 2, a VM that hides the bit): the loops, the
           configuration the vectors allow (an EPYC Rome's mixed trace 0.923 of glibc's time with
           avx2's, 1.133 with sse42's, which it took when the vector configurations wanted ERMS);
           Intel's rep stosb as its rule says, fast strings without ERMS */
        params->copy_rep = params->copy_rep_skew = SIZE_MAX;

        if (!is_intel(c)) {
            params->fill_rep = params->fill_rep > params->fill_nt ? params->fill_rep : params->fill_nt;
        }
    }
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
