#include "common.h"

int str_bcmp(const void *a, const void *b, size_t n) {
    return str_memcmp(a, b, n);
}

void str_bcopy(const void *s, void *d, size_t n) {
    str_memmove(d, s, n);
}

void str_bzero(void *d, size_t n) {
    str_memset(d, 0, n);
}

void str_explicit_bzero(void *d, size_t n) {
    str_memset(d, 0, n);
}

void *str_mempcpy(void *d, const void *s, size_t n) {
    return (u8 *)str_memcpy(d, s, n) + n;
}

char *str_strncat(char *d, const char *s, size_t n) {
    char *e = d + str_strlen(d);
    size_t k = str_strnlen(s, n);
    str_memcpy(e, s, k);
    e[k] = 0;
    return d;
}

size_t str_strlcpy(char *d, const char *s, size_t n) {
    size_t l = str_strlen(s);

    if (n) {
        size_t k = UNPREDICTABLE(l < n - 1) ? l : n - 1;
        str_memcpy(d, s, k);
        d[k] = 0;
    }

    return l;
}

size_t str_strlcat(char *d, const char *s, size_t n) {
    size_t l = str_strnlen(d, n);

    if (l == n) {
        return l + str_strlen(s);
    }

    return l + str_strlcpy(d + l, s, n - l);
}

char *str_strpbrk(const char *s, const char *set) {
    s += str_strcspn(s, set);
    return UNPREDICTABLE(*s != 0) ? (char *)s : 0;
}

char *str_strsep(char **sp, const char *sep) {
    char *s = *sp;

    if (!s) {
        return 0;
    }

    char *e = s + str_strcspn(s, sep);

    if (*e) {
        *e = 0;
        *sp = e + 1;
    } else {
        *sp = 0;
    }

    return s;
}

char *str_strtok_r(char *s, const char *sep, char **last) {
    if (!s) {
        s = *last;

        if (!s) {
            return 0;
        }
    }

    s += str_strspn(s, sep);

    if (!*s) {
        *last = 0;
        return 0;
    }

    char *e = s + str_strcspn(s, sep);

    if (*e) {
        *e = 0;
        *last = e + 1;
    } else {
        *last = 0;
    }

    return s;
}

#ifndef STR_SHARED
static char *strtok_last;

char *str_strtok(char *s, const char *sep) {
    return str_strtok_r(s, sep, &strtok_last);
}
#endif

static size_t maximal_suffix(const u8 *n, size_t l, int rev, size_t *period) {
    size_t a = 0, b = 1, k = 1, p = 1;

    while (b + k <= l) {
        u8 x = n[a + k - 1], y = n[b + k - 1];

        if (x == y) {
            if (k == p) {
                b += p;
                k = 1;
            } else {
                k++;
            }
        } else if (rev ? x < y : x > y) {
            b += k;
            k = 1;
            p = b - a;
        } else {
            a = b;
            b = a + 1;
            k = p = 1;
        }
    }

    *period = p;
    return a;
}

static const u8 *two_way(const u8 *h, const u8 *end, const u8 *n, size_t l, int grow) {
    size_t p, p2;
    size_t ms = maximal_suffix(n, l, 0, &p), ms2 = maximal_suffix(n, l, 1, &p2);

    if (ms2 > ms) {
        ms = ms2;
        p = p2;
    }

    size_t mem0 = 0;

    if (!str_memcmp(n, n + p, ms)) {
        mem0 = l - p;
    } else {
        p = (ms > l - ms ? ms : l - ms + 1);
    }

    u8 shift[256];
    str_memset(shift, l < 255 ? (int)l : 255, 256);

    for (size_t i = 0; i < l; i++) {
        size_t s = l - 1 - i;
        shift[n[i]] = (u8)(s < 255 ? s : 255);
    }

    size_t mem = 0;

    for (;;) {
        while ((size_t)(end - h) < l) {
            if (!grow) {
                return 0;
            }

            const u8 *z = str_memchr(end, 0, l | 63);

            if (z) {
                end = z;
                grow = 0;
            } else {
                end += l | 63;
            }
        }

        size_t k = shift[h[l - 1]];

        if (k) {
            h += k;
            mem = 0;
            continue;
        }

        for (k = ms > mem ? ms : mem; k < l && n[k] == h[k]; k++) {
        }

        if (k < l) {
            h += k - ms + 1;
            mem = 0;
            continue;
        }

        for (k = ms; k > mem && n[k - 1] == h[k - 1]; k--) {
        }

        if (k <= mem) {
            return h;
        }

        h += p;
        mem = mem0;
    }
}

#define CANDIDATE 8
#define BUDGET 256

void *str_memmem(const void *hay, size_t hl, const void *needle, size_t nl) {
    const u8 *h = hay, *n = needle;

    if (!nl) {
        return (void *)h;
    }

    if (hl < nl) {
        return 0;
    }

    if (nl == 1) {
        return str_memchr(h, n[0], hl);
    }

    const u8 *start = h, *end = h + hl, *last = end - nl;
    size_t work = 0;

    for (;;) {
        const u8 *p = str_memchr(h, n[0], (size_t)(last - h) + 1);

        if (!p) {
            return 0;
        }

        if (p[1] == n[1]) {
            if (!str_memcmp(p + 2, n + 2, nl - 2)) {
                return (void *)p;
            }

            work += nl;
        }

        if (p == last) {
            return 0;
        }

        h = p + 1;
        work += CANDIDATE;

        if (work > (size_t)(h - start) + 2 * nl + BUDGET) {
            return (void *)two_way(h, end, n, nl, 0);
        }
    }
}

static const u8 *strstr_short(const u8 *h, __m128i nv, u8 n0, unsigned need, const u8 **rest) {
    __m128i first = splat16(n0);

    while (page_left(h) >= 16) {
        __m128i hv = load16(h);
        unsigned z = zero_mask16(hv), stop = eq_mask16(hv, first) | z;

        while (stop) {
            unsigned i = ctz(stop);

            if (z >> i & 1) {
                return 0;
            }

            if (page_left(h + i) < 16) {
                *rest = h + i;
                return 0;
            }

            if ((eq_mask16(load16(h + i), nv) & need) == need) {
                return h + i;
            }

            stop &= stop - 1;
        }

        h += 16;
    }

    *rest = h;
    return 0;
}

char *str_strstr(const char *hay, const char *needle) {
    const u8 *h = (const u8 *)hay, *n = (const u8 *)needle;

    if (!n[0]) {
        return (char *)h;
    }

    if (page_left(n) >= 16) {
        __m128i nv = load16(n);
        unsigned nz = zero_mask16(nv);

        if (nz) {
            const u8 *rest = 0;
            const u8 *p = strstr_short(h, nv, n[0], (1u << ctz(nz)) - 1, &rest);

            if (p || !rest) {
                return (char *)p;
            }

            h = rest;
        }
    }

    u8 first[2];
    first[0] = n[0];
    first[1] = 0;
    const u8 *start = h;
    size_t work = 0;

    for (;;) {
        h += str_strcspn((const char *)h, (const char *)first);

        if (!*h) {
            return 0;
        }

        size_t j = 1;

        while (n[j] && h[j] == n[j]) {
            j++;
        }

        if (!n[j]) {
            return (char *)h;
        }

        if (!h[j]) {
            return 0;
        }

        h++;
        work += CANDIDATE + j;

        if (work > (size_t)(h - start) + BUDGET) {
            return (char *)two_way(h, h, n, str_strlen(needle), 1);
        }
    }
}
