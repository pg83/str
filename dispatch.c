#include "dispatch.h"

#include "configs.inc"

static inline void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __asm__ volatile("cpuid" : "=a"(r[0]), "=b"(r[1]), "=c"(r[2]), "=d"(r[3]) : "a"(leaf), "c"(sub));
}

static inline int bit(unsigned word, unsigned i) {
    return (word >> i) & 1;
}

STR_INTERNAL void str_cpuid_read(struct str_cpuid *c) {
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
    unsigned ext[4], brand[4];
    cpuid(0x80000000u, 0, ext);
    cpuid(0x80000002u, 0, brand);
    c->translated = (ext[0] >= 0x80000004u) & (brand[0] == 0x74726956) & (brand[1] == 0x416c6175) & (brand[2] == 0x656c7070);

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

static unsigned family_of(const struct str_cpuid *c) {
    unsigned f = (c->eax1 >> 8) & 0xf;
    return f == 0xf ? f + ((c->eax1 >> 20) & 0xff) : f;
}

static unsigned model_of(const struct str_cpuid *c) {
    return ((c->eax1 >> 4) & 0xf) | ((c->eax1 >> 12) & 0xf0);
}

static const unsigned jcc_erratum[] = {0x406e3, 0x506e3, 0x50654, 0x50657, 0x806e9, 0x806ea, 0x806eb, 0x806ec,
                                       0x906e9, 0x906ea, 0x906eb, 0x906ec, 0x906ed, 0xa0652, 0xa0653, 0xa0660};

STR_INTERNAL unsigned str_host_of(const struct str_cpuid *c) {
    unsigned have = is_amd(c) ? STR_AMD : 0;

    if (c->max_leaf < 7) {
        return have;
    }

    int intel = is_intel(c);
    unsigned family = family_of(c), model = model_of(c);
    unsigned ecx1 = c->ecx1, ebx7 = c->ebx7, ecx81 = c->ecx81;
    have |= bit(ebx7, 9) ? STR_ERMS : 0;

    for (unsigned i = 0; intel && i < sizeof jcc_erratum / sizeof *jcc_erratum; i++) {
        have |= (c->eax1 & 0xfff0fff) == jcc_erratum[i] ? STR_JCC : 0;
    }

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

#ifdef STR_TEST
unsigned str_host(void) {
    struct str_cpuid c;
    str_cpuid_read(&c);
    return str_host_of(&c);
}
#endif

STR_INTERNAL const struct str_config *str_choose_for(unsigned host) {
    const unsigned facts = STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD | STR_JCC;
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

STR_INTERNAL const struct str_config *str_select(const struct str_cpuid *c) {
    unsigned host = str_host_of(c);

    if (c->translated) {
        host &= ~(unsigned)STR_SSE42;
    }

    return str_choose_for(host);
}

static const struct str_config *chosen;

const struct str_config *str_choose(void) {
    if (!chosen) {
        str_dispatch();
    }

    return chosen;
}

void str_dispatch(void) {
    struct str_cpuid c;
    str_cpuid_read(&c);
    chosen = str_select(&c);
    str_table = chosen->table;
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
