/* LD_PRELOAD call recorder for real dynamic programs (run inside ../arch/root
 * via ld-linux-x86-64.so.2). Records op, lengths, raw virtual addresses (for
 * alignment, overlap, stride and reuse distance), mismatch/match positions and
 * small set/needle bytes into a pre-mapped buffer flushed on exit via raw
 * syscalls. No malloc or stdio inside hooks; inline fallback loops handle
 * early ld.so calls before dlsym resolves real_* pointers.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
    OP_MEMCPY,
    OP_MEMMOVE,
    OP_MEMMOVE_OVERLAP,
    OP_MEMSET,
    OP_MEMCMP,
    OP_STRLEN,
    OP_STRCPY,
    OP_STRCAT,
    OP_STRCMP,
    OP_STRSPN,
    OP_STRCSPN,
    OP_MEMCHR,
    OP_STRNLEN,
    OP_STRSTR,
    OP_MEMMEM,
    OP_STRPBRK,
    OP_STRLCPY,
    OP_MEMPCPY,
    OP_STRLCAT,
    OP_STRNCAT,
    OP_STRSEP,
    OP_STRTOK,
    OP_STRTOK_R,
    OP_BCMP,
    OP_BZERO,
    OP_BCOPY
};

enum { REC_CAP = 1 << 20 };

struct rec {
    uint8_t op;
    uint8_t flags;
    uint16_t slen;
    uint32_t n;
    uint32_t k;
    uint32_t m;
    uint64_t dst;
    uint64_t src;
    uint8_t sample[32];
};

static struct rec *ring;
static _Atomic uint32_t ring_len;
static volatile int ready;
static __thread int in_hook;

static void *(*real_memcpy)(void *, const void *, size_t);
static void *(*real_memmove)(void *, const void *, size_t);
static void *(*real_memset)(void *, int, size_t);
static int (*real_memcmp)(const void *, const void *, size_t);
static size_t (*real_strlen)(const char *);
static char *(*real_strcpy)(char *, const char *);
static char *(*real_strcat)(char *, const char *);
static int (*real_strcmp)(const char *, const char *);
static size_t (*real_strspn)(const char *, const char *);
static size_t (*real_strcspn)(const char *, const char *);
static void *(*real_memchr)(const void *, int, size_t);
static size_t (*real_strnlen)(const char *, size_t);
static char *(*real_strstr)(const char *, const char *);
static void *(*real_memmem)(const void *, size_t, const void *, size_t);
static char *(*real_strpbrk)(const char *, const char *);
static void *(*real_mempcpy)(void *, const void *, size_t);
static char *(*real_strncat)(char *, const char *, size_t);

static void *fb_memcpy(void *d, const void *s, size_t n) {
    uint8_t *a = d;
    const uint8_t *b = s;

    for (size_t i = 0; i < n; i++) {
        a[i] = b[i];
    }

    return d;
}

static void *fb_memmove(void *d, const void *s, size_t n) {
    uint8_t *a = d;
    const uint8_t *b = s;

    if (a < b) {
        for (size_t i = 0; i < n; i++) {
            a[i] = b[i];
        }
    } else if (a > b) {
        for (size_t i = n; i > 0; i--) {
            a[i - 1] = b[i - 1];
        }
    }

    return d;
}

static void *fb_memset(void *d, int c, size_t n) {
    uint8_t *a = d;

    for (size_t i = 0; i < n; i++) {
        a[i] = (uint8_t)c;
    }

    return d;
}

static int fb_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *x = a, *y = b;

    for (size_t i = 0; i < n; i++) {
        if (x[i] != y[i]) {
            return (int)x[i] - (int)y[i];
        }
    }

    return 0;
}

static size_t fb_strlen(const char *s) {
    size_t i = 0;

    while (s[i]) {
        i++;
    }

    return i;
}

static int fb_strcmp(const char *a, const char *b) {
    const uint8_t *x = (const uint8_t *)a, *y = (const uint8_t *)b;

    while (*x && *x == *y) {
        x++;
        y++;
    }

    return (int)*x - (int)*y;
}

static void *fb_memchr(const void *s, int c, size_t n) {
    const uint8_t *p = s;

    for (size_t i = 0; i < n; i++) {
        if (p[i] == (uint8_t)c) {
            return (void *)(p + i);
        }
    }

    return 0;
}

static size_t fb_strnlen(const char *s, size_t n) {
    size_t i = 0;

    while (i < n && s[i]) {
        i++;
    }

    return i;
}

static char *fb_strcpy(char *d, const char *s) {
    size_t i = 0;

    for (; s[i]; i++) {
        d[i] = s[i];
    }

    d[i] = 0;
    return d;
}

static char *fb_strcat(char *d, const char *s) {
    fb_strcpy(d + fb_strlen(d), s);
    return d;
}

static size_t fb_span(const char *s, const char *set, int inside) {
    size_t i = 0;

    for (; s[i]; i++) {
        int found = 0;

        for (size_t j = 0; set[j]; j++) {
            if (s[i] == set[j]) {
                found = 1;
                break;
            }
        }

        if (found != inside) {
            break;
        }
    }

    return i;
}

static struct rec *slot_alloc(void) {
    if (!ready || !ring) {
        return 0;
    }

    uint32_t idx = atomic_fetch_add_explicit(&ring_len, 1, memory_order_relaxed);

    if (idx >= REC_CAP) {
        atomic_store_explicit(&ring_len, REC_CAP, memory_order_relaxed);
        return 0;
    }

    return &ring[idx];
}

static void copy_sample(struct rec *r, const void *src, size_t len) {
    if (len > sizeof r->sample) {
        len = sizeof r->sample;
    }

    r->slen = (uint16_t)len;
    fb_memcpy(r->sample, src, len);
}

static void record_basic(uint8_t op, uint32_t n, uint32_t k, uint32_t m, const void *dst, const void *src, uint8_t flags, const void *samp,
                         size_t slen) {
    struct rec *r = slot_alloc();

    if (!r) {
        return;
    }

    r->op = op;
    r->flags = flags;
    r->slen = 0;
    r->n = n;
    r->k = k;
    r->m = m;
    r->dst = (uint64_t)(uintptr_t)dst;
    r->src = (uint64_t)(uintptr_t)src;

    if (samp && slen) {
        copy_sample(r, samp, slen);
    }
}

static uint32_t diff_offset(const uint8_t *a, const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return (uint32_t)i;
        }
    }

    return (uint32_t)n;
}

static uint32_t str_diff_offset(const char *a, const char *b) {
    size_t i = 0;

    while (a[i] && a[i] == b[i]) {
        i++;
    }

    return (uint32_t)i;
}

__attribute__((constructor)) static void rec_init(void) {
    in_hook++;
    ring = mmap(0, (size_t)REC_CAP * sizeof *ring, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (ring == MAP_FAILED) {
        ring = 0;
    }

    real_memcpy = dlsym(RTLD_NEXT, "memcpy");
    real_memmove = dlsym(RTLD_NEXT, "memmove");
    real_memset = dlsym(RTLD_NEXT, "memset");
    real_memcmp = dlsym(RTLD_NEXT, "memcmp");
    real_strlen = dlsym(RTLD_NEXT, "strlen");
    real_strcpy = dlsym(RTLD_NEXT, "strcpy");
    real_strcat = dlsym(RTLD_NEXT, "strcat");
    real_strcmp = dlsym(RTLD_NEXT, "strcmp");
    real_strspn = dlsym(RTLD_NEXT, "strspn");
    real_strcspn = dlsym(RTLD_NEXT, "strcspn");
    real_memchr = dlsym(RTLD_NEXT, "memchr");
    real_strnlen = dlsym(RTLD_NEXT, "strnlen");
    real_strstr = dlsym(RTLD_NEXT, "strstr");
    real_memmem = dlsym(RTLD_NEXT, "memmem");
    real_strpbrk = dlsym(RTLD_NEXT, "strpbrk");
    real_mempcpy = dlsym(RTLD_NEXT, "mempcpy");
    real_strncat = dlsym(RTLD_NEXT, "strncat");
    ready = 1;
    in_hook--;
}

__attribute__((destructor)) static void rec_fini(void) {
    ready = 0;
    in_hook++;
    const char *path = getenv("STR_TRACE_OUT");
    uint32_t n = atomic_load_explicit(&ring_len, memory_order_acquire);

    if (n > REC_CAP) {
        n = REC_CAP;
    }

    if (path && *path && ring && n > 0) {
        int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);

        if (fd >= 0) {
            const uint8_t *p = (const uint8_t *)ring;
            size_t left = (size_t)n * sizeof *ring;

            while (left > 0) {
                ssize_t w = write(fd, p, left);

                if (w <= 0) {
                    break;
                }

                p += w;
                left -= (size_t)w;
            }

            close(fd);
        }
    }

    in_hook--;
}

void *memcpy(void *d, const void *s, size_t n) {
    if (in_hook || !real_memcpy) {
        return real_memcpy ? real_memcpy(d, s, n) : fb_memcpy(d, s, n);
    }

    in_hook++;
    record_basic(OP_MEMCPY, (uint32_t)n, 0, 0, d, s, 0, 0, 0);
    void *r = real_memcpy(d, s, n);
    in_hook--;
    return r;
}

void *memmove(void *d, const void *s, size_t n) {
    if (in_hook || !real_memmove) {
        return real_memmove ? real_memmove(d, s, n) : fb_memmove(d, s, n);
    }

    in_hook++;
    uintptr_t du = (uintptr_t)d, su = (uintptr_t)s;
    int ov = n > 1 && ((du > su && du - su < n) || (su > du && su - du < n));
    record_basic(ov ? OP_MEMMOVE_OVERLAP : OP_MEMMOVE, (uint32_t)n, 0, 0, d, s, (uint8_t)ov, 0, 0);
    void *r = real_memmove(d, s, n);
    in_hook--;
    return r;
}

void *memset(void *d, int c, size_t n) {
    if (in_hook || !real_memset) {
        return real_memset ? real_memset(d, c, n) : fb_memset(d, c, n);
    }

    in_hook++;
    record_basic(OP_MEMSET, (uint32_t)n, (uint32_t)(c & 0xff), 0, d, 0, 0, 0, 0);
    void *r = real_memset(d, c, n);
    in_hook--;
    return r;
}

int memcmp(const void *a, const void *b, size_t n) {
    if (in_hook || !real_memcmp) {
        return real_memcmp ? real_memcmp(a, b, n) : fb_memcmp(a, b, n);
    }

    in_hook++;
    int r = real_memcmp(a, b, n);
    uint32_t at = r ? diff_offset(a, b, n) : (uint32_t)n;
    record_basic(OP_MEMCMP, (uint32_t)n, at, 0, b, a, r != 0, 0, 0);
    in_hook--;
    return r;
}

size_t strlen(const char *s) {
    if (in_hook || !real_strlen) {
        return real_strlen ? real_strlen(s) : fb_strlen(s);
    }

    in_hook++;
    size_t r = real_strlen(s);
    record_basic(OP_STRLEN, (uint32_t)r, 0, 0, 0, s, 0, 0, 0);
    in_hook--;
    return r;
}

size_t strnlen(const char *s, size_t lim) {
    if (in_hook || !real_strnlen) {
        return real_strnlen ? real_strnlen(s, lim) : fb_strnlen(s, lim);
    }

    in_hook++;
    size_t r = real_strnlen(s, lim);
    record_basic(OP_STRNLEN, (uint32_t)r, (uint32_t)(lim > 0xffffffffu ? 0xffffffffu : lim), 0, 0, s, r == lim, 0, 0);
    in_hook--;
    return r;
}

char *strcpy(char *d, const char *s) {
    if (in_hook || !real_strcpy) {
        return real_strcpy ? real_strcpy(d, s) : fb_strcpy(d, s);
    }

    in_hook++;
    size_t n = real_strlen ? real_strlen(s) : fb_strlen(s);
    record_basic(OP_STRCPY, (uint32_t)n, 0, 0, d, s, 0, 0, 0);
    char *r = real_strcpy(d, s);
    in_hook--;
    return r;
}

char *strcat(char *d, const char *s) {
    if (in_hook || !real_strcat) {
        return real_strcat ? real_strcat(d, s) : fb_strcat(d, s);
    }

    in_hook++;
    size_t m = real_strlen ? real_strlen(d) : fb_strlen(d);
    size_t n = real_strlen ? real_strlen(s) : fb_strlen(s);
    record_basic(OP_STRCAT, (uint32_t)n, 0, (uint32_t)m, d, s, 0, 0, 0);
    char *r = real_strcat(d, s);
    in_hook--;
    return r;
}

int strcmp(const char *a, const char *b) {
    if (in_hook || !real_strcmp) {
        return real_strcmp ? real_strcmp(a, b) : fb_strcmp(a, b);
    }

    in_hook++;
    int r = real_strcmp(a, b);
    uint32_t at = str_diff_offset(a, b);
    record_basic(OP_STRCMP, at, r != 0, 0, b, a, r != 0, 0, 0);
    in_hook--;
    return r;
}

size_t strspn(const char *s, const char *set) {
    if (in_hook || !real_strspn) {
        return real_strspn ? real_strspn(s, set) : fb_span(s, set, 1);
    }

    in_hook++;
    size_t r = real_strspn(s, set);
    size_t slen = real_strlen ? real_strlen(set) : fb_strlen(set);
    record_basic(OP_STRSPN, (uint32_t)r, (uint32_t)slen, 0, set, s, 0, set, slen);
    in_hook--;
    return r;
}

size_t strcspn(const char *s, const char *set) {
    if (in_hook || !real_strcspn) {
        return real_strcspn ? real_strcspn(s, set) : fb_span(s, set, 0);
    }

    in_hook++;
    size_t r = real_strcspn(s, set);
    size_t slen = real_strlen ? real_strlen(set) : fb_strlen(set);
    uint8_t hit = (uint8_t)s[r];
    record_basic(OP_STRCSPN, (uint32_t)r, (uint32_t)slen, hit, set, s, hit != 0, set, slen);
    in_hook--;
    return r;
}

void *memchr(const void *s, int c, size_t n) {
    if (in_hook || !real_memchr) {
        return real_memchr ? real_memchr(s, c, n) : fb_memchr(s, c, n);
    }

    in_hook++;
    void *r = real_memchr(s, c, n);
    uint32_t at = r ? (uint32_t)((const uint8_t *)r - (const uint8_t *)s) : (uint32_t)n;
    record_basic(OP_MEMCHR, (uint32_t)n, (uint32_t)(c & 0xff), at, 0, s, r != 0, 0, 0);
    in_hook--;
    return r;
}

char *strstr(const char *h, const char *nd) {
    if (in_hook || !real_strstr) {
        return real_strstr ? real_strstr(h, nd) : 0;
    }

    in_hook++;
    char *r = real_strstr(h, nd);
    size_t hl = real_strlen ? real_strlen(h) : fb_strlen(h);
    size_t nl = real_strlen ? real_strlen(nd) : fb_strlen(nd);
    uint32_t at = r ? (uint32_t)(r - h) : (uint32_t)hl;
    record_basic(OP_STRSTR, (uint32_t)hl, (uint32_t)nl, at, nd, h, r != 0, nd, nl);
    in_hook--;
    return r;
}

void *memmem(const void *h, size_t hl, const void *nd, size_t nl) {
    if (in_hook || !real_memmem) {
        return real_memmem ? real_memmem(h, hl, nd, nl) : 0;
    }

    in_hook++;
    void *r = real_memmem(h, hl, nd, nl);
    uint32_t at = r ? (uint32_t)((const uint8_t *)r - (const uint8_t *)h) : (uint32_t)hl;
    record_basic(OP_MEMMEM, (uint32_t)hl, (uint32_t)nl, at, nd, h, r != 0, nd, nl);
    in_hook--;
    return r;
}

char *strpbrk(const char *s, const char *set) {
    if (in_hook || !real_strpbrk) {
        return real_strpbrk ? real_strpbrk(s, set) : 0;
    }

    in_hook++;
    char *r = real_strpbrk(s, set);
    size_t slen = real_strlen ? real_strlen(set) : fb_strlen(set);
    uint32_t at = r ? (uint32_t)(r - s) : (uint32_t)(real_strlen ? real_strlen(s) : fb_strlen(s));
    record_basic(OP_STRPBRK, at, (uint32_t)slen, r ? (uint8_t)*r : 0, set, s, r != 0, set, slen);
    in_hook--;
    return r;
}

void *mempcpy(void *d, const void *s, size_t n) {
    if (in_hook || !real_mempcpy) {
        return real_mempcpy ? real_mempcpy(d, s, n) : (uint8_t *)fb_memcpy(d, s, n) + n;
    }

    in_hook++;
    record_basic(OP_MEMPCPY, (uint32_t)n, 0, 0, d, s, 0, 0, 0);
    void *r = real_mempcpy(d, s, n);
    in_hook--;
    return r;
}

char *strncat(char *d, const char *s, size_t lim) {
    if (in_hook || !real_strncat) {
        return real_strncat ? real_strncat(d, s, lim) : d;
    }

    in_hook++;
    size_t m = real_strlen ? real_strlen(d) : fb_strlen(d);
    size_t n = real_strnlen ? real_strnlen(s, lim) : fb_strnlen(s, lim);
    record_basic(OP_STRNCAT, (uint32_t)n, (uint32_t)(lim > 0xffffffffu ? 0xffffffffu : lim), (uint32_t)m, d, s, 0, 0, 0);
    char *r = real_strncat(d, s, lim);
    in_hook--;
    return r;
}
