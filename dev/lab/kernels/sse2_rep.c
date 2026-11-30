#include <stddef.h>
#include <stdint.h>

void *kl_memcpy_sse2_rep(void *d, const void *s, size_t n) {
    void *dp = d;
    __asm__ volatile("rep movsb" : "+D"(dp), "+S"(s), "+c"(n) : : "memory");
    return d;
}

void *kl_memmove_sse2_rep(void *d, const void *s, size_t n) {
    void *dp = d;

    if ((uintptr_t)d - (uintptr_t)s >= n) {
        __asm__ volatile("rep movsb" : "+D"(dp), "+S"(s), "+c"(n) : : "memory");
    } else if (n) {
        const char *sp = (const char *)s + n - 1;
        dp = (char *)d + n - 1;
        __asm__ volatile("std\n\trep movsb\n\tcld" : "+D"(dp), "+S"(sp), "+c"(n) : : "memory");
    }

    return d;
}

int kl_memcmp_sse2_rep(const void *a, const void *b, size_t n) {
    const unsigned char *p = a, *q = b;

    if (!n) {
        return 0;
    }

    __asm__ volatile("repe cmpsb" : "+S"(p), "+D"(q), "+c"(n) : : "memory", "cc");
    return p[-1] - q[-1];
}

static inline size_t scan_nul(const char *s) {
    size_t n = (size_t)-1;
    __asm__ volatile("repne scasb" : "+D"(s), "+c"(n) : "a"(0) : "memory", "cc");
    return ~n - 1;
}

size_t kl_strlen_sse2_rep(const char *s) {
    return scan_nul(s);
}

void *kl_memchr_sse2_rep(const void *s, int c, size_t n) {
    const unsigned char *p = s;
    int found;

    if (!n) {
        return 0;
    }

    __asm__ volatile("repne scasb" : "+D"(p), "+c"(n), "=@ccz"(found) : "a"(c) : "memory");
    return found ? (void *)(p - 1) : 0;
}

char *kl_strcpy_sse2_rep(char *d, const char *s) {
    size_t n = scan_nul(s) + 1;
    char *dp = d;
    __asm__ volatile("rep movsb" : "+D"(dp), "+S"(s), "+c"(n) : : "memory");
    return d;
}

char *kl_strcat_sse2_rep(char *d, const char *s) {
    char *dp = d + scan_nul(d);
    size_t n = scan_nul(s) + 1;
    __asm__ volatile("rep movsb" : "+D"(dp), "+S"(s), "+c"(n) : : "memory");
    return d;
}

int kl_strcmp_sse2_rep(const char *a, const char *b) {
    const unsigned char *p = (const unsigned char *)a, *q = (const unsigned char *)b;
    size_t n = scan_nul(a) + 1;
    __asm__ volatile("repe cmpsb" : "+S"(p), "+D"(q), "+c"(n) : : "memory", "cc");
    return p[-1] - q[-1];
}
