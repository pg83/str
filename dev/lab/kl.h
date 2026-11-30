#ifndef KL_H
#define KL_H
#include <stddef.h>

enum { P_MEMCPY, P_MEMMOVE, P_MEMSET, P_MEMCMP, P_STRLEN, P_STRCPY, P_STRCAT, P_STRCMP, P_STRSPN, P_STRCSPN, P_MEMCHR, P_STRNLEN, P_N };

enum { F_SSSE3 = 1, F_SSE42 = 2, F_AVX = 4, F_AVX2 = 8, F_AVX512 = 16, F_ERMS = 32, F_FSRM = 64, F_MOVBE = 128, F_RTM = 256 };

typedef struct {
    const char *origin;
    const char *name;
    int prim;
    void *fn;
    unsigned needs;
} KlDef;

typedef struct {
    int slot;
    const char *name;
    void *fn;
    unsigned needs;
    int spec;
} KlSlot;

enum { D_BCMP, D_BCOPY, D_BZERO, D_MEMPCPY, D_STRNCAT, D_STRLCPY, D_STRLCAT, D_STRPBRK, D_STRSEP, D_STRTOK, D_STRTOK_R, D_MEMMEM, D_STRSTR, D_N };

typedef struct {
    const char *origin;
    const char *name;
    int fn;
    void *addr;
    unsigned needs;
} KlDerived;

extern const KlDef kl_defs[];
extern const unsigned kl_ndefs;
extern const KlSlot kl_slots[];
extern const unsigned kl_nslots;

typedef struct {
    const char *name;
    void *fn;
} KlTwin;

extern const KlTwin kl_twins[];
extern const unsigned kl_ntwins;
extern const KlDerived kl_derived[];
extern const unsigned kl_nderived;
extern const char *const kl_jcc_configs[];

extern const struct str_config *const kl_base_configs;
extern const unsigned *const kl_base_count;
extern const unsigned kl_base_bytes;
extern void *const kl_base_table;
extern const unsigned kl_base_table_bytes;
extern const char kl_base_rev[];

const char *glibc_variant(void *p);
void *resolved_glibc(void *entry);

typedef struct {
    const char *name;
    const struct str_config *configs;
    unsigned nconfigs;
    struct str_table *table;
} KlAlt;

extern const KlAlt kl_alts[];
extern const unsigned kl_nalts;

extern void *const kl_glibc_entries[P_N + D_N];
void kl_glibc_init(void);
int kl_glibc_facts(char *out, size_t cap);
extern const int kl_portable;
extern const char kl_build_id[];
extern const char kl_licenses[];
#endif
