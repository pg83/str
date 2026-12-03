#ifndef STR_DISPATCH_H
#define STR_DISPATCH_H
#include "common.h"

enum { STR_SSE42 = 1, STR_AVX2 = 2, STR_AVX512 = 4, STR_ZMM = 8, STR_ERMS = 16, STR_AMD = 32, STR_JCC = 64 };

struct str_cpuid {
    unsigned max_leaf;
    unsigned vendor_ebx, vendor_edx, vendor_ecx;
    unsigned eax1, ecx1;
    unsigned ebx7;
    unsigned ecx81;
    unsigned xcr0;
    unsigned translated;
};

struct str_config {
    const char *name;
    unsigned needs;
    struct str_table table;
};

struct str_kind {
    unsigned facts;
    unsigned config;
};

struct str_kernel {
    const char *name;
    unsigned needs, from, to, family;
    void *(*copy)(u8 *d, const u8 *s, size_t n);
    void *(*fill)(u8 *d, int c, size_t n);
    int (*cmp)(const u8 *a, const u8 *b, size_t n);
    void *(*chr)(const u8 *s, u8 c, size_t n);
};

const struct str_config *str_choose(void);
void str_dispatch(void);

#ifdef STR_TEST
#define STR_INTERNAL
extern const struct str_config str_configs[];
extern const unsigned str_nconfigs;
extern const struct str_kind str_kinds[];
extern const unsigned str_nkinds;
extern const struct str_config str_candidates[];
extern const unsigned str_ncandidates;
extern const struct str_kernel str_kernels[];
extern const unsigned str_nkernels;
unsigned str_host(void);
void str_cpuid_read(struct str_cpuid *c);
unsigned str_host_of(const struct str_cpuid *c);
const struct str_config *str_choose_for(unsigned host);
const struct str_config *str_select(const struct str_cpuid *c);
#else
#define STR_INTERNAL static
#endif

#endif
