#ifndef STR_ABI_H
#define STR_ABI_H

#ifdef STR_FREESTANDING
typedef __SIZE_TYPE__ size_t;
#else
#include <stddef.h>
#include <stdint.h>
#endif

typedef unsigned char u8;

enum { PAGE_SIZE = 4096, PAGE_MASK = PAGE_SIZE - 1 };
enum { STR_REGIMES = 3, STR_CUTS = 2 };
enum {
    STR_SSE42 = 1,
    STR_AVX2 = 2,
    STR_AVX512 = 4,
    STR_ZMM = 8,
    STR_ERMS = 16,
    STR_AMD = 32,
    STR_JCC = 64,
    STR_FSRM = 128,
    STR_FSRS = 256,
    STR_FZRM = 512,
    STR_L3_INCL = 1024,
    STR_ZEN5 = 2048,
    STR_HV = 4096,
    STR_ECORE = 8192,
};

struct str_table {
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
    size_t (*strlen_tail)(const u8 *a, const u8 *s);
    int (*strcmp_tail)(const u8 *a, const u8 *b);
    void *(*strcpy_long)(u8 *d, const u8 *s, const u8 *a);
    size_t (*strnlen_large)(const u8 *s, const u8 *from, size_t n);
    size_t (*strspn_1)(const u8 *from, const u8 *s, u8 c);
    size_t (*strspn_2)(const u8 *from, const u8 *s, u8 c0, u8 c1);
    size_t (*strcspn_1)(const u8 *from, const u8 *s, u8 c);
    size_t (*strcspn_2)(const u8 *from, const u8 *s, u8 c0, u8 c1);
    void *(*copy_no[STR_REGIMES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_of[STR_REGIMES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_ob[STR_REGIMES])(u8 *d, const u8 *s, size_t n);
    void *(*fill[STR_REGIMES])(u8 *d, int c, size_t n);
    int (*cmp[STR_REGIMES])(const u8 *a, const u8 *b, size_t n);
    void *(*chr[STR_REGIMES])(const u8 *s, u8 c, size_t n);
    size_t copy_no_cut[STR_CUTS];
    size_t copy_of_cut[STR_CUTS];
    size_t copy_ob_cut[STR_CUTS];
    size_t fill_cut[STR_CUTS];
    size_t cmp_cut[STR_CUTS];
    size_t chr_cut[STR_CUTS];
    size_t scan_tables;
};

struct str_cpuid {
    unsigned max_leaf;
    unsigned vendor_ebx, vendor_edx, vendor_ecx;
    unsigned eax1, ecx1;
    unsigned ebx7, ecx7, edx7, eax7_1, eax1a;
    unsigned ecx81, eax821;
    unsigned xcr0;
    unsigned translated;
    unsigned l1d_kb, l2_kb, l3_kb;
    unsigned l3_sharing, cache_flags;
};

struct str_facts {
    unsigned bits;
    unsigned l1_log2, l2_log2, l3_log2, l3_share_log2;
};

struct str_config {
    const char *name;
    unsigned needs;
    struct str_table table;
};

struct str_kernel {
    const char *name;
    unsigned needs, from, to, family;
    void *(*copy)(u8 *d, const u8 *s, size_t n);
    void *(*fill)(u8 *d, int c, size_t n);
    int (*cmp)(const u8 *a, const u8 *b, size_t n);
    void *(*chr)(const u8 *s, u8 c, size_t n);
};

extern struct str_table str_table;

void *str_memcpy(void *, const void *, size_t);
void *str_memmove(void *, const void *, size_t);
void *str_memset(void *, int, size_t);
int str_memcmp(const void *, const void *, size_t);
size_t str_strlen(const char *);
char *str_strcpy(char *, const char *);
char *str_strcat(char *, const char *);
int str_strcmp(const char *, const char *);
size_t str_strspn(const char *, const char *);
size_t str_strcspn(const char *, const char *);
void *str_memchr(const void *, int, size_t);
size_t str_strnlen(const char *, size_t);

int str_bcmp(const void *, const void *, size_t);
void str_bcopy(const void *, void *, size_t);
void str_bzero(void *, size_t);
void str_explicit_bzero(void *, size_t);
void *str_mempcpy(void *, const void *, size_t);
char *str_strncat(char *, const char *, size_t);
size_t str_strlcpy(char *, const char *, size_t);
size_t str_strlcat(char *, const char *, size_t);
char *str_strpbrk(const char *, const char *);
char *str_strsep(char **, const char *);
char *str_strtok_r(char *, const char *, char **);
char *str_strtok(char *, const char *);
void *str_memmem(const void *, size_t, const void *, size_t);
char *str_strstr(const char *, const char *);

const struct str_config *str_choose(void);
void str_dispatch(void);

#ifdef STR_TEST
extern const struct str_config str_candidates[];
extern const unsigned str_ncandidates;
extern const struct str_kernel str_kernels[];
extern const unsigned str_nkernels;
unsigned str_host(void);
void str_cpuid_read(struct str_cpuid *c);
unsigned str_host_of(const struct str_cpuid *c);
void str_facts_of(const struct str_cpuid *c, struct str_facts *f);
#endif

#endif
