#include "common.h"

#include "configs.inc"

const unsigned str_nconfigs = sizeof str_configs / sizeof str_configs[0];
const unsigned str_nkinds = sizeof str_kinds / sizeof str_kinds[0];
const unsigned str_nkernels = sizeof str_kernels / sizeof str_kernels[0];

static inline void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}

static inline int bit(unsigned word, unsigned i) {
    return (word >> i) & 1;
}

void str_cpuid_read(struct str_cpuid *c) {
    unsigned r[4];
    cpuid(0, 0, r);
    c->max_leaf = r[0];
    c->vendor_ebx = r[1];
    c->vendor_edx = r[3];
    c->vendor_ecx = r[2];
    cpuid(1, 0, r);
    c->eax1 = r[0];
    c->ecx1 = r[2];
    cpuid(7, 0, r);
    c->ebx7 = r[1];
    cpuid(0x80000001u, 0, r);
    c->ecx81 = r[2];
    c->xcr0 = 0;
    unsigned ext[4], amd[4], leaf4[24], leaf1d[24], brand[4];
    cpuid(0x80000000u, 0, ext);
    cpuid(0x80000006u, 0, amd);
    cpuid(0x80000002u, 0, brand);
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

    if (UNCOVERABLE bit(c->ecx1, 27)) {
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        c->xcr0 = lo;
    }
}

static int is_intel(const struct str_cpuid *c) {
    return c->vendor_ebx == 0x756e6547 && c->vendor_edx == 0x49656e69 && c->vendor_ecx == 0x6c65746e;
}

static int is_amd(const struct str_cpuid *c) {
    return c->vendor_ebx == 0x68747541 && c->vendor_edx == 0x69746e65 && c->vendor_ecx == 0x444d4163;
}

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
    have |= bit(ebx7, 9) ? STR_ERMS : 0;

    if (!(bit(ecx1, 0) && bit(ecx1, 9) && bit(ecx1, 19) && bit(ecx1, 20) && bit(ecx1, 23) && bit(ecx1, 13) && bit(ecx81, 0))) {
        return have;
    }

    have |= STR_SSE42;

    if (!(bit(ecx1, 27) && bit(ecx1, 28) && bit(ecx1, 29) && bit(ecx1, 12) && bit(ecx1, 22)
          && bit(ebx7, 5) && bit(ebx7, 3) && bit(ebx7, 8) && bit(ecx81, 5))) {
        return have;
    }

    if ((c->xcr0 & 0x06) != 0x06) {
        return have;
    }

    have |= STR_AVX2;

    if (!(bit(ebx7, 16) && bit(ebx7, 30) && bit(ebx7, 28) && bit(ebx7, 17) && bit(ebx7, 31) && (c->xcr0 & 0xe0) == 0xe0)) {
        return have;
    }

    have |= STR_AVX512;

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

void str_select(const struct str_cpuid *c, struct str_config *out, struct str_params *params) {
    unsigned host = str_host_of(c);

    if (c->translated) {
        host &= ~(unsigned)STR_SSE42;
    }

    *out = *str_choose_for(host);
    str_classes(out, c->l3_kib);
    *params = out->params;
}

static struct str_config chosen;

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
