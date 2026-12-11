#ifndef STR_ABI_H
#define STR_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef unsigned char u8;

enum { PAGE_SIZE = 4096, PAGE_MASK = PAGE_SIZE - 1 };
enum { STR_CLASSES = 64 };
enum { STR_SSE42 = 1, STR_AVX2 = 2, STR_AVX512 = 4, STR_ZMM = 8, STR_ERMS = 16, STR_AMD = 32, STR_JCC = 64 };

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
    void *(*copy_no[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_of[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*copy_ob[STR_CLASSES])(u8 *d, const u8 *s, size_t n);
    void *(*fill[STR_CLASSES])(u8 *d, int c, size_t n);
    int (*cmp[STR_CLASSES])(const u8 *a, const u8 *b, size_t n);
    void *(*chr[STR_CLASSES])(const u8 *s, u8 c, size_t n);
    size_t scan_tables, fill_probe, copy_probe;
};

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
#endif

#endif
