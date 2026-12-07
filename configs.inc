void *chr_loop_avx2_jcc(const u8 *s, u8 c, size_t n);
void *chr_loop_evex512_jcc(const u8 *s, u8 c, size_t n);
void *chr_loop_evex_jcc(const u8 *s, u8 c, size_t n);
void *chr_loop_sse2_jcc(const u8 *s, u8 c, size_t n);
int cmp_loop_avx2_jcc(const u8 *a, const u8 *b, size_t n);
int cmp_loop_evex512_jcc(const u8 *a, const u8 *b, size_t n);
int cmp_loop_evex_jcc(const u8 *a, const u8 *b, size_t n);
int cmp_loop_sse2_jcc(const u8 *a, const u8 *b, size_t n);
void *copy_no_128_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_128_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_128_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_256_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_256_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_512_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_loop_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_loop_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_loop_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_nt_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_nt_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_probe_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_no_rep_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_128_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_128_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_128_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_256_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_256_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_512_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_loop_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_loop_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_ob_loop_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_128_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_128_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_128_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_256_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_256_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_512_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_loop_avx2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_loop_evex512_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_loop_sse2_jcc(u8 *d, const u8 *s, size_t n);
void *copy_of_rep_jcc(u8 *d, const u8 *s, size_t n);
void *fill_256_avx2_jcc(u8 *d, int c, size_t n);
void *fill_256_evex512_jcc(u8 *d, int c, size_t n);
void *fill_loop_avx2_jcc(u8 *d, int c, size_t n);
void *fill_loop_evex512_jcc(u8 *d, int c, size_t n);
void *fill_loop_sse2_jcc(u8 *d, int c, size_t n);
void *fill_nt_avx2_jcc(u8 *d, int c, size_t n);
void *fill_nt_sse2_jcc(u8 *d, int c, size_t n);
void *fill_probe_avx2_jcc(u8 *d, int c, size_t n);
void *fill_rep_jcc(u8 *d, int c, size_t n);
void *memchr_avx2_jcc(const void *, int, size_t);
void *memchr_evex512_jcc(const void *, int, size_t);
void *memchr_evex_jcc(const void *, int, size_t);
void *memchr_sse2_jcc(const void *, int, size_t);
int memcmp_avx2_jcc(const void *, const void *, size_t);
int memcmp_evex512_jcc(const void *, const void *, size_t);
int memcmp_sse2_jcc(const void *, const void *, size_t);
void *memcpy_avx2_jcc(void *, const void *, size_t);
void *memcpy_evex512_jcc(void *, const void *, size_t);
void *memcpy_sse2_jcc(void *, const void *, size_t);
void *memmove_avx2_jcc(void *, const void *, size_t);
void *memmove_evex512_jcc(void *, const void *, size_t);
void *memmove_sse2_jcc(void *, const void *, size_t);
void *memset_avx2_jcc(void *, int, size_t);
void *memset_evex512_jcc(void *, int, size_t);
void *memset_sse2_jcc(void *, int, size_t);
char *strcat_avx2_jcc(char *, const char *);
char *strcat_evex_jcc(char *, const char *);
char *strcat_sse2_jcc(char *, const char *);
int strcmp_avx2_jcc(const char *, const char *);
int strcmp_evex_jcc(const char *, const char *);
int strcmp_sse2_jcc(const char *, const char *);
int strcmp_tail_avx2_jcc(const u8 *a, const u8 *b);
int strcmp_tail_evex512_jcc(const u8 *a, const u8 *b);
int strcmp_tail_evex_jcc(const u8 *a, const u8 *b);
int strcmp_tail_sse2_jcc(const u8 *a, const u8 *b);
char *strcpy_avx2_jcc(char *, const char *);
char *strcpy_evex_jcc(char *, const char *);
void *strcpy_long_avx2_jcc(u8 *d, const u8 *s, const u8 *a);
void *strcpy_long_evex512_jcc(u8 *d, const u8 *s, const u8 *a);
void *strcpy_long_sse2_jcc(u8 *d, const u8 *s, const u8 *a);
char *strcpy_sse2_jcc(char *, const char *);
size_t strcspn_1_avx2_jcc(const u8 *from, const u8 *s, u8 c);
size_t strcspn_1_sse2_jcc(const u8 *from, const u8 *s, u8 c);
size_t strcspn_2_avx2_jcc(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strcspn_2_sse2_jcc(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strcspn_avx2_flags_jcc(const char *, const char *);
size_t strcspn_avx2_jcc(const char *, const char *);
size_t strcspn_sse2_jcc(const char *, const char *);
size_t strcspn_sse42_flags_jcc(const char *, const char *);
size_t strcspn_sse42_jcc(const char *, const char *);
size_t strlen_avx2_jcc(const char *);
size_t strlen_evex512_jcc(const char *);
size_t strlen_sse2_jcc(const char *);
size_t strlen_tail_avx2_jcc(const u8 *a, const u8 *s);
size_t strlen_tail_evex512_jcc(const u8 *a, const u8 *s);
size_t strlen_tail_sse2_jcc(const u8 *a, const u8 *s);
size_t strnlen_avx2_jcc(const char *, size_t);
size_t strnlen_evex512_jcc(const char *, size_t);
size_t strnlen_large_avx2_jcc(const u8 *s, const u8 *from, size_t n);
size_t strnlen_large_sse2_jcc(const u8 *s, const u8 *from, size_t n);
size_t strnlen_sse2_jcc(const char *, size_t);
size_t strspn_1_avx2_jcc(const u8 *from, const u8 *s, u8 c);
size_t strspn_1_sse2_jcc(const u8 *from, const u8 *s, u8 c);
size_t strspn_2_avx2_jcc(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strspn_2_sse2_jcc(const u8 *from, const u8 *s, u8 c0, u8 c1);
size_t strspn_avx2_jcc(const char *, const char *);
size_t strspn_sse2_jcc(const char *, const char *);
size_t strspn_sse42_jcc(const char *, const char *);

struct str_table str_table = {
    .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
    .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
    .strspn = strspn_sse2, .strcspn = strcspn_sse2, .memchr = memchr_sse2, .strnlen = strnlen_sse2,
    .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2, .strnlen_large = strnlen_large_sse2,
    .strspn_1 = strspn_1_sse2, .strspn_2 = strspn_2_sse2, .strcspn_1 = strcspn_1_sse2, .strcspn_2 = strcspn_2_sse2,
    .copy_no = {
        0, 0, 0, 0, 0, 0, copy_no_128_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
    },
    .copy_of = {
        0, 0, 0, 0, 0, 0, copy_of_128_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
    },
    .copy_ob = {
        0, 0, 0, 0, 0, 0, copy_ob_128_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
    },
    .fill = {
        0, 0, 0, 0, 0, 0, 0, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
    },
    .cmp = {
        0, 0, 0, 0, 0, 0, 0, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
    },
    .chr = {
        0, 0, 0, 0, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
    },
    .scan_tables = SIZE_MAX,
    .fill_probe = 4096,
    .copy_probe = 4096,
};

STR_INTERNAL const struct str_config str_configs[] = {
    {"base", 0, {
        .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
        .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
        .strspn = strspn_sse2, .strcspn = strcspn_sse2, .memchr = memchr_sse2, .strnlen = strnlen_sse2,
        .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2, .strnlen_large = strnlen_large_sse2,
        .strspn_1 = strspn_1_sse2, .strspn_2 = strspn_2_sse2, .strcspn_1 = strcspn_1_sse2, .strcspn_2 = strcspn_2_sse2,
        .copy_no = {
            0, 0, 0, 0, 0, 0, copy_no_128_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
            copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2, copy_no_loop_sse2,
        },
        .copy_of = {
            0, 0, 0, 0, 0, 0, copy_of_128_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
            copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2, copy_of_loop_sse2,
        },
        .copy_ob = {
            0, 0, 0, 0, 0, 0, copy_ob_128_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
            copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2, copy_ob_loop_sse2,
        },
        .fill = {
            0, 0, 0, 0, 0, 0, 0, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
            fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2,
        },
        .cmp = {
            0, 0, 0, 0, 0, 0, 0, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
            cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2, cmp_loop_sse2,
        },
        .chr = {
            0, 0, 0, 0, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
            chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2, chr_loop_sse2,
        },
        .scan_tables = SIZE_MAX,
        .fill_probe = 4096,
        .copy_probe = 4096,
    }},
    {"sse42_avx2_erms", STR_SSE42 | STR_AVX2, {
        .memcpy = memcpy_avx2, .memmove = memmove_avx2, .memset = memset_avx2, .memcmp = memcmp_avx2,
        .strlen = strlen_avx2, .strcpy = strcpy_avx2, .strcat = strcat_avx2, .strcmp = strcmp_avx2,
        .strspn = strspn_avx2, .strcspn = strcspn_avx2, .memchr = memchr_avx2, .strnlen = strnlen_avx2,
        .strlen_tail = strlen_tail_avx2, .strcmp_tail = strcmp_tail_avx2, .strcpy_long = strcpy_long_avx2, .strnlen_large = strnlen_large_avx2,
        .strspn_1 = strspn_1_avx2, .strspn_2 = strspn_2_avx2, .strcspn_1 = strcspn_1_avx2, .strcspn_2 = strcspn_2_avx2,
        .copy_no = {
            0, 0, 0, 0, 0, 0, copy_no_128_avx2, copy_no_256_avx2,
            copy_no_loop_avx2, copy_no_loop_sse2, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep,
            copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_rep, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
        },
        .copy_of = {
            0, 0, 0, 0, 0, 0, copy_of_128_sse2, copy_of_256_avx2,
            copy_of_loop_avx2, copy_of_loop_avx2, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
        },
        .copy_ob = {
            0, 0, 0, 0, 0, 0, copy_ob_128_avx2, copy_ob_256_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
            copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2, copy_ob_loop_avx2,
        },
        .fill = {
            0, 0, 0, 0, 0, 0, 0, fill_256_avx2,
            fill_loop_avx2, fill_loop_sse2, fill_loop_sse2, fill_loop_sse2, fill_rep, fill_rep, fill_rep, fill_rep,
            fill_rep, fill_rep, fill_rep, fill_rep, fill_rep, fill_rep, fill_probe_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
        },
        .cmp = {
            0, 0, 0, 0, 0, 0, 0, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
            cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2, cmp_loop_avx2,
        },
        .chr = {
            0, 0, 0, 0, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
            chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2, chr_loop_avx2,
        },
        .scan_tables = 0,
        .fill_probe = 16384,
        .copy_probe = 4096,
    }},
    {"sse42_avx2_avx512_erms_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .memcpy = memcpy_evex512_jcc, .memmove = memmove_evex512_jcc, .memset = memset_evex512_jcc, .memcmp = memcmp_evex512_jcc,
        .strlen = strlen_evex512_jcc, .strcpy = strcpy_evex_jcc, .strcat = strcat_evex_jcc, .strcmp = strcmp_evex_jcc,
        .strspn = strspn_avx2_jcc, .strcspn = strcspn_avx2_flags_jcc, .memchr = memchr_evex_jcc, .strnlen = strnlen_evex512_jcc,
        .strlen_tail = strlen_tail_evex512_jcc, .strcmp_tail = strcmp_tail_evex_jcc, .strcpy_long = strcpy_long_evex512_jcc, .strnlen_large = strnlen_large_avx2_jcc,
        .strspn_1 = strspn_1_avx2_jcc, .strspn_2 = strspn_2_avx2_jcc, .strcspn_1 = strcspn_1_avx2_jcc, .strcspn_2 = strcspn_2_avx2_jcc,
        .copy_no = {
            0, 0, 0, 0, 0, 0, copy_no_128_evex512_jcc, copy_no_256_evex512_jcc,
            copy_no_512_evex512_jcc, copy_no_loop_sse2_jcc, copy_no_loop_sse2_jcc, copy_no_rep_jcc, copy_no_rep_jcc, copy_no_rep_jcc, copy_no_rep_jcc, copy_no_rep_jcc,
            copy_no_rep_jcc, copy_no_rep_jcc, copy_no_rep_jcc, copy_no_rep_jcc, copy_no_probe_avx2_jcc, copy_no_probe_avx2_jcc, copy_no_probe_avx2_jcc, copy_no_nt_avx2_jcc,
            copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc,
            copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc,
            copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc,
            copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc,
            copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc, copy_no_nt_avx2_jcc,
        },
        .copy_of = {
            0, 0, 0, 0, 0, 0, copy_of_128_evex512_jcc, copy_of_256_evex512_jcc,
            copy_of_512_evex512_jcc, copy_of_loop_evex512_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_loop_avx2_jcc,
            copy_of_loop_avx2_jcc, copy_of_loop_avx2_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
            copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
            copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
            copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
            copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
            copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc, copy_of_rep_jcc,
        },
        .copy_ob = {
            0, 0, 0, 0, 0, 0, copy_ob_128_evex512_jcc, copy_ob_256_evex512_jcc,
            copy_ob_512_evex512_jcc, copy_ob_loop_evex512_jcc, copy_ob_loop_evex512_jcc, copy_ob_loop_evex512_jcc, copy_ob_loop_evex512_jcc, copy_ob_loop_evex512_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_sse2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
            copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc, copy_ob_loop_avx2_jcc,
        },
        .fill = {
            0, 0, 0, 0, 0, 0, 0, fill_256_evex512_jcc,
            fill_loop_evex512_jcc, fill_loop_sse2_jcc, fill_loop_sse2_jcc, fill_loop_sse2_jcc, fill_rep_jcc, fill_rep_jcc, fill_rep_jcc, fill_loop_sse2_jcc,
            fill_rep_jcc, fill_rep_jcc, fill_rep_jcc, fill_rep_jcc, fill_rep_jcc, fill_rep_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
            fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
            fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
            fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
            fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
            fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc, fill_nt_avx2_jcc,
        },
        .cmp = {
            0, 0, 0, 0, 0, 0, 0, cmp_loop_evex_jcc,
            cmp_loop_evex_jcc, cmp_loop_evex_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex_jcc, cmp_loop_evex_jcc, cmp_loop_evex_jcc, cmp_loop_evex512_jcc, cmp_loop_evex_jcc, cmp_loop_evex_jcc, cmp_loop_evex512_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc,
            cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc, cmp_loop_evex512_jcc,
        },
        .chr = {
            0, 0, 0, 0, chr_loop_evex512, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
            chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc, chr_loop_evex_jcc,
        },
        .scan_tables = SIZE_MAX,
        .fill_probe = 4096,
        .copy_probe = 4096,
    }},
    {"sse42_avx2_avx512_zmm_erms_amd", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .memcpy = memcpy_evex512, .memmove = memmove_evex512, .memset = memset_evex512, .memcmp = memcmp_evex512,
        .strlen = strlen_evex512, .strcpy = strcpy_evex, .strcat = strcat_evex, .strcmp = strcmp_evex,
        .strspn = strspn_avx2, .strcspn = strcspn_avx2, .memchr = memchr_evex512, .strnlen = strnlen_evex512,
        .strlen_tail = strlen_tail_evex512, .strcmp_tail = strcmp_tail_evex512, .strcpy_long = strcpy_long_evex512, .strnlen_large = strnlen_large_avx2,
        .strspn_1 = strspn_1_avx2, .strspn_2 = strspn_2_avx2, .strcspn_1 = strcspn_1_avx2, .strcspn_2 = strcspn_2_avx2,
        .copy_no = {
            0, 0, 0, 0, 0, 0, copy_no_128_evex512, copy_no_256_evex512,
            copy_no_512_evex512, copy_no_loop_sse2, copy_no_loop_avx2, copy_no_loop_avx2, copy_no_loop_avx2, copy_no_loop_avx2, copy_no_rep, copy_no_rep,
            copy_no_rep, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
            copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2, copy_no_nt_avx2,
        },
        .copy_of = {
            0, 0, 0, 0, 0, 0, copy_of_128_evex512, copy_of_256_evex512,
            copy_of_512_evex512, copy_of_loop_evex512, copy_of_loop_evex512, copy_of_loop_evex512, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_loop_avx2,
            copy_of_loop_avx2, copy_of_loop_avx2, copy_of_loop_avx2, copy_of_rep, copy_of_loop_avx2, copy_of_loop_avx2, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
            copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep, copy_of_rep,
        },
        .copy_ob = {
            0, 0, 0, 0, 0, 0, copy_ob_128_evex512, copy_ob_256_evex512,
            copy_ob_512_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_avx2, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_sse2, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512,
            copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512, copy_ob_loop_evex512,
        },
        .fill = {
            0, 0, 0, 0, 0, 0, 0, fill_256_evex512,
            fill_loop_evex512, fill_loop_sse2, fill_loop_sse2, fill_rep, fill_rep, fill_rep, fill_rep, fill_rep,
            fill_rep, fill_rep, fill_rep, fill_rep, fill_loop_avx2, fill_loop_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
            fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2, fill_nt_avx2,
        },
        .cmp = {
            0, 0, 0, 0, 0, 0, 0, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
            cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512, cmp_loop_evex512,
        },
        .chr = {
            0, 0, 0, 0, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex, chr_loop_evex, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
            chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512, chr_loop_evex512,
        },
        .scan_tables = 0,
        .fill_probe = 4096,
        .copy_probe = 4096,
    }},
};

STR_INTERNAL const struct str_kind str_kinds[] = {
    {0, 0},
    {STR_SSE42 | STR_AVX2 | STR_ERMS, 1},
    {STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ERMS | STR_JCC, 2},
    {STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM | STR_ERMS | STR_AMD, 3},
};

STR_INTERNAL const unsigned str_nkinds = sizeof str_kinds / sizeof str_kinds[0];

#ifdef STR_TEST
const unsigned str_nconfigs = sizeof str_configs / sizeof str_configs[0];

const struct str_config str_candidates[] = {
    {"sse2", 0, {
        .memcpy = memcpy_sse2, .memmove = memmove_sse2, .memset = memset_sse2, .memcmp = memcmp_sse2,
        .strlen = strlen_sse2, .strcpy = strcpy_sse2, .strcat = strcat_sse2, .strcmp = strcmp_sse2,
        .strspn = strspn_sse2, .strcspn = strcspn_sse2, .memchr = memchr_sse2, .strnlen = strnlen_sse2,
        .strlen_tail = strlen_tail_sse2, .strcmp_tail = strcmp_tail_sse2, .strcpy_long = strcpy_long_sse2, .strnlen_large = strnlen_large_sse2,
        .strspn_1 = strspn_1_sse2, .strspn_2 = strspn_2_sse2, .strcspn_1 = strcspn_1_sse2, .strcspn_2 = strcspn_2_sse2,
    }},
    {"sse2", 0, {
        .memcpy = memcpy_sse2_jcc, .memmove = memmove_sse2_jcc, .memset = memset_sse2_jcc, .memcmp = memcmp_sse2_jcc,
        .strlen = strlen_sse2_jcc, .strcpy = strcpy_sse2_jcc, .strcat = strcat_sse2_jcc, .strcmp = strcmp_sse2_jcc,
        .strspn = strspn_sse2_jcc, .strcspn = strcspn_sse2_jcc, .memchr = memchr_sse2_jcc, .strnlen = strnlen_sse2_jcc,
        .strlen_tail = strlen_tail_sse2_jcc, .strcmp_tail = strcmp_tail_sse2_jcc, .strcpy_long = strcpy_long_sse2_jcc, .strnlen_large = strnlen_large_sse2_jcc,
        .strspn_1 = strspn_1_sse2_jcc, .strspn_2 = strspn_2_sse2_jcc, .strcspn_1 = strcspn_1_sse2_jcc, .strcspn_2 = strcspn_2_sse2_jcc,
    }},
    {"sse42", STR_SSE42, {
        .strspn = strspn_sse42, .strcspn = strcspn_sse42,
    }},
    {"sse42", STR_SSE42, {
        .strspn = strspn_sse42_jcc, .strcspn = strcspn_sse42_flags,
    }},
    {"sse42", STR_SSE42, {
        .strcspn = strcspn_sse42_jcc,
    }},
    {"sse42", STR_SSE42, {
        .strcspn = strcspn_sse42_flags_jcc,
    }},
    {"avx2", STR_SSE42 | STR_AVX2, {
        .memcpy = memcpy_avx2, .memmove = memmove_avx2, .memset = memset_avx2, .memcmp = memcmp_avx2,
        .strlen = strlen_avx2, .strcpy = strcpy_avx2, .strcat = strcat_avx2, .strcmp = strcmp_avx2,
        .strspn = strspn_avx2, .strcspn = strcspn_avx2, .memchr = memchr_avx2, .strnlen = strnlen_avx2,
        .strlen_tail = strlen_tail_avx2, .strcmp_tail = strcmp_tail_avx2, .strcpy_long = strcpy_long_avx2, .strnlen_large = strnlen_large_avx2,
        .strspn_1 = strspn_1_avx2, .strspn_2 = strspn_2_avx2, .strcspn_1 = strcspn_1_avx2, .strcspn_2 = strcspn_2_avx2,
    }},
    {"avx2", STR_SSE42 | STR_AVX2, {
        .memcpy = memcpy_avx2_jcc, .memmove = memmove_avx2_jcc, .memset = memset_avx2_jcc, .memcmp = memcmp_avx2_jcc,
        .strlen = strlen_avx2_jcc, .strcpy = strcpy_avx2_jcc, .strcat = strcat_avx2_jcc, .strcmp = strcmp_avx2_jcc,
        .strspn = strspn_avx2_jcc, .strcspn = strcspn_avx2_flags, .memchr = memchr_avx2_jcc, .strnlen = strnlen_avx2_jcc,
        .strlen_tail = strlen_tail_avx2_jcc, .strcmp_tail = strcmp_tail_avx2_jcc, .strcpy_long = strcpy_long_avx2_jcc, .strnlen_large = strnlen_large_avx2_jcc,
        .strspn_1 = strspn_1_avx2_jcc, .strspn_2 = strspn_2_avx2_jcc, .strcspn_1 = strcspn_1_avx2_jcc, .strcspn_2 = strcspn_2_avx2_jcc,
    }},
    {"avx2", STR_SSE42 | STR_AVX2, {
        .strcspn = strcspn_avx2_jcc,
    }},
    {"avx2", STR_SSE42 | STR_AVX2, {
        .strcspn = strcspn_avx2_flags_jcc,
    }},
    {"evex", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .strcpy = strcpy_evex, .strcat = strcat_evex, .strcmp = strcmp_evex, .memchr = memchr_evex,
        .strcmp_tail = strcmp_tail_evex,
    }},
    {"evex", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .strcpy = strcpy_evex_jcc, .strcat = strcat_evex_jcc, .strcmp = strcmp_evex_jcc, .memchr = memchr_evex_jcc,
        .strcmp_tail = strcmp_tail_evex_jcc,
    }},
    {"evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .memcpy = memcpy_evex512, .memmove = memmove_evex512, .memset = memset_evex512, .memcmp = memcmp_evex512,
        .strlen = strlen_evex512, .memchr = memchr_evex512, .strnlen = strnlen_evex512, .strlen_tail = strlen_tail_evex512,
        .strcmp_tail = strcmp_tail_evex512, .strcpy_long = strcpy_long_evex512,
    }},
    {"evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, {
        .memcpy = memcpy_evex512_jcc, .memmove = memmove_evex512_jcc, .memset = memset_evex512_jcc, .memcmp = memcmp_evex512_jcc,
        .strlen = strlen_evex512_jcc, .memchr = memchr_evex512_jcc, .strnlen = strnlen_evex512_jcc, .strlen_tail = strlen_tail_evex512_jcc,
        .strcmp_tail = strcmp_tail_evex512_jcc, .strcpy_long = strcpy_long_evex512_jcc,
    }},
};

const unsigned str_ncandidates = sizeof str_candidates / sizeof str_candidates[0];

const struct str_kernel str_kernels[] = {
    {"copy_no_128_sse2", 0, 6, 6, 0, copy_no_128_sse2, 0, 0, 0},
    {"copy_no_loop_sse2", 0, 7, 63, 0, copy_no_loop_sse2, 0, 0, 0},
    {"copy_no_rep", 0, 7, 63, 0, copy_no_rep, 0, 0, 0},
    {"copy_no_nt_sse2", 0, 8, 63, 0, copy_no_nt_sse2, 0, 0, 0},
    {"copy_no_128_avx2", STR_SSE42 | STR_AVX2, 6, 6, 0, copy_no_128_avx2, 0, 0, 0},
    {"copy_no_256_avx2", STR_SSE42 | STR_AVX2, 7, 7, 0, copy_no_256_avx2, 0, 0, 0},
    {"copy_no_loop_avx2", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_loop_avx2, 0, 0, 0},
    {"copy_no_nt_avx2", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_nt_avx2, 0, 0, 0},
    {"copy_no_probe_avx2", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_probe_avx2, 0, 0, 0},
    {"copy_no_128_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 0, copy_no_128_evex512, 0, 0, 0},
    {"copy_no_256_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 0, copy_no_256_evex512, 0, 0, 0},
    {"copy_no_512_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 0, copy_no_512_evex512, 0, 0, 0},
    {"copy_no_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 0, copy_no_loop_evex512, 0, 0, 0},
    {"copy_no_128_sse2_jcc", 0, 6, 6, 0, copy_no_128_sse2_jcc, 0, 0, 0},
    {"copy_no_loop_sse2_jcc", 0, 7, 63, 0, copy_no_loop_sse2_jcc, 0, 0, 0},
    {"copy_no_rep_jcc", 0, 7, 63, 0, copy_no_rep_jcc, 0, 0, 0},
    {"copy_no_nt_sse2_jcc", 0, 8, 63, 0, copy_no_nt_sse2_jcc, 0, 0, 0},
    {"copy_no_128_avx2_jcc", STR_SSE42 | STR_AVX2, 6, 6, 0, copy_no_128_avx2_jcc, 0, 0, 0},
    {"copy_no_256_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 7, 0, copy_no_256_avx2_jcc, 0, 0, 0},
    {"copy_no_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_loop_avx2_jcc, 0, 0, 0},
    {"copy_no_nt_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_nt_avx2_jcc, 0, 0, 0},
    {"copy_no_probe_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 0, copy_no_probe_avx2_jcc, 0, 0, 0},
    {"copy_no_128_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 0, copy_no_128_evex512_jcc, 0, 0, 0},
    {"copy_no_256_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 0, copy_no_256_evex512_jcc, 0, 0, 0},
    {"copy_no_512_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 0, copy_no_512_evex512_jcc, 0, 0, 0},
    {"copy_no_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 0, copy_no_loop_evex512_jcc, 0, 0, 0},
    {"copy_of_128_sse2", 0, 6, 6, 1, copy_of_128_sse2, 0, 0, 0},
    {"copy_of_loop_sse2", 0, 7, 63, 1, copy_of_loop_sse2, 0, 0, 0},
    {"copy_of_rep", 0, 7, 63, 1, copy_of_rep, 0, 0, 0},
    {"copy_of_128_avx2", STR_SSE42 | STR_AVX2, 6, 6, 1, copy_of_128_avx2, 0, 0, 0},
    {"copy_of_256_avx2", STR_SSE42 | STR_AVX2, 7, 7, 1, copy_of_256_avx2, 0, 0, 0},
    {"copy_of_loop_avx2", STR_SSE42 | STR_AVX2, 8, 63, 1, copy_of_loop_avx2, 0, 0, 0},
    {"copy_of_128_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 1, copy_of_128_evex512, 0, 0, 0},
    {"copy_of_256_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 1, copy_of_256_evex512, 0, 0, 0},
    {"copy_of_512_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 1, copy_of_512_evex512, 0, 0, 0},
    {"copy_of_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 1, copy_of_loop_evex512, 0, 0, 0},
    {"copy_of_128_sse2_jcc", 0, 6, 6, 1, copy_of_128_sse2_jcc, 0, 0, 0},
    {"copy_of_loop_sse2_jcc", 0, 7, 63, 1, copy_of_loop_sse2_jcc, 0, 0, 0},
    {"copy_of_rep_jcc", 0, 7, 63, 1, copy_of_rep_jcc, 0, 0, 0},
    {"copy_of_128_avx2_jcc", STR_SSE42 | STR_AVX2, 6, 6, 1, copy_of_128_avx2_jcc, 0, 0, 0},
    {"copy_of_256_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 7, 1, copy_of_256_avx2_jcc, 0, 0, 0},
    {"copy_of_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 1, copy_of_loop_avx2_jcc, 0, 0, 0},
    {"copy_of_128_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 1, copy_of_128_evex512_jcc, 0, 0, 0},
    {"copy_of_256_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 1, copy_of_256_evex512_jcc, 0, 0, 0},
    {"copy_of_512_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 1, copy_of_512_evex512_jcc, 0, 0, 0},
    {"copy_of_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 1, copy_of_loop_evex512_jcc, 0, 0, 0},
    {"copy_ob_128_sse2", 0, 6, 6, 2, copy_ob_128_sse2, 0, 0, 0},
    {"copy_ob_loop_sse2", 0, 7, 63, 2, copy_ob_loop_sse2, 0, 0, 0},
    {"copy_ob_128_avx2", STR_SSE42 | STR_AVX2, 6, 6, 2, copy_ob_128_avx2, 0, 0, 0},
    {"copy_ob_256_avx2", STR_SSE42 | STR_AVX2, 7, 7, 2, copy_ob_256_avx2, 0, 0, 0},
    {"copy_ob_loop_avx2", STR_SSE42 | STR_AVX2, 8, 63, 2, copy_ob_loop_avx2, 0, 0, 0},
    {"copy_ob_128_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 2, copy_ob_128_evex512, 0, 0, 0},
    {"copy_ob_256_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 2, copy_ob_256_evex512, 0, 0, 0},
    {"copy_ob_512_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 2, copy_ob_512_evex512, 0, 0, 0},
    {"copy_ob_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 2, copy_ob_loop_evex512, 0, 0, 0},
    {"copy_ob_128_sse2_jcc", 0, 6, 6, 2, copy_ob_128_sse2_jcc, 0, 0, 0},
    {"copy_ob_loop_sse2_jcc", 0, 7, 63, 2, copy_ob_loop_sse2_jcc, 0, 0, 0},
    {"copy_ob_128_avx2_jcc", STR_SSE42 | STR_AVX2, 6, 6, 2, copy_ob_128_avx2_jcc, 0, 0, 0},
    {"copy_ob_256_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 7, 2, copy_ob_256_avx2_jcc, 0, 0, 0},
    {"copy_ob_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 2, copy_ob_loop_avx2_jcc, 0, 0, 0},
    {"copy_ob_128_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 6, 6, 2, copy_ob_128_evex512_jcc, 0, 0, 0},
    {"copy_ob_256_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 2, copy_ob_256_evex512_jcc, 0, 0, 0},
    {"copy_ob_512_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 8, 2, copy_ob_512_evex512_jcc, 0, 0, 0},
    {"copy_ob_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 9, 63, 2, copy_ob_loop_evex512_jcc, 0, 0, 0},
    {"fill_loop_sse2", 0, 7, 63, 3, 0, fill_loop_sse2, 0, 0},
    {"fill_rep", 0, 7, 63, 3, 0, fill_rep, 0, 0},
    {"fill_nt_sse2", 0, 8, 63, 3, 0, fill_nt_sse2, 0, 0},
    {"fill_256_avx2", STR_SSE42 | STR_AVX2, 7, 7, 3, 0, fill_256_avx2, 0, 0},
    {"fill_loop_avx2", STR_SSE42 | STR_AVX2, 7, 63, 3, 0, fill_loop_avx2, 0, 0},
    {"fill_nt_avx2", STR_SSE42 | STR_AVX2, 8, 63, 3, 0, fill_nt_avx2, 0, 0},
    {"fill_probe_avx2", STR_SSE42 | STR_AVX2, 8, 63, 3, 0, fill_probe_avx2, 0, 0},
    {"fill_256_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 3, 0, fill_256_evex512, 0, 0},
    {"fill_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 63, 3, 0, fill_loop_evex512, 0, 0},
    {"fill_loop_sse2_jcc", 0, 7, 63, 3, 0, fill_loop_sse2_jcc, 0, 0},
    {"fill_rep_jcc", 0, 7, 63, 3, 0, fill_rep_jcc, 0, 0},
    {"fill_nt_sse2_jcc", 0, 8, 63, 3, 0, fill_nt_sse2_jcc, 0, 0},
    {"fill_256_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 7, 3, 0, fill_256_avx2_jcc, 0, 0},
    {"fill_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 63, 3, 0, fill_loop_avx2_jcc, 0, 0},
    {"fill_nt_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 3, 0, fill_nt_avx2_jcc, 0, 0},
    {"fill_probe_avx2_jcc", STR_SSE42 | STR_AVX2, 8, 63, 3, 0, fill_probe_avx2_jcc, 0, 0},
    {"fill_256_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 7, 3, 0, fill_256_evex512_jcc, 0, 0},
    {"fill_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 8, 63, 3, 0, fill_loop_evex512_jcc, 0, 0},
    {"cmp_loop_sse2", 0, 7, 63, 4, 0, 0, cmp_loop_sse2, 0},
    {"cmp_loop_avx2", STR_SSE42 | STR_AVX2, 7, 63, 4, 0, 0, cmp_loop_avx2, 0},
    {"cmp_loop_evex", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 63, 4, 0, 0, cmp_loop_evex, 0},
    {"cmp_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 63, 4, 0, 0, cmp_loop_evex512, 0},
    {"cmp_loop_sse2_jcc", 0, 7, 63, 4, 0, 0, cmp_loop_sse2_jcc, 0},
    {"cmp_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 7, 63, 4, 0, 0, cmp_loop_avx2_jcc, 0},
    {"cmp_loop_evex_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 63, 4, 0, 0, cmp_loop_evex_jcc, 0},
    {"cmp_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 7, 63, 4, 0, 0, cmp_loop_evex512_jcc, 0},
    {"chr_loop_sse2", 0, 4, 63, 5, 0, 0, 0, chr_loop_sse2},
    {"chr_loop_avx2", STR_SSE42 | STR_AVX2, 4, 63, 5, 0, 0, 0, chr_loop_avx2},
    {"chr_loop_evex", STR_SSE42 | STR_AVX2 | STR_AVX512, 4, 63, 5, 0, 0, 0, chr_loop_evex},
    {"chr_loop_evex512", STR_SSE42 | STR_AVX2 | STR_AVX512, 4, 63, 5, 0, 0, 0, chr_loop_evex512},
    {"chr_loop_sse2_jcc", 0, 4, 63, 5, 0, 0, 0, chr_loop_sse2_jcc},
    {"chr_loop_avx2_jcc", STR_SSE42 | STR_AVX2, 4, 63, 5, 0, 0, 0, chr_loop_avx2_jcc},
    {"chr_loop_evex_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 4, 63, 5, 0, 0, 0, chr_loop_evex_jcc},
    {"chr_loop_evex512_jcc", STR_SSE42 | STR_AVX2 | STR_AVX512, 4, 63, 5, 0, 0, 0, chr_loop_evex512_jcc},
};

const unsigned str_nkernels = sizeof str_kernels / sizeof str_kernels[0];
#endif
