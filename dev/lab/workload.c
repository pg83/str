/*
 * workload.c: dev/lab/workload.py's workload made in C, byte for byte: the
 * same pools and traces from the same seeds. The stand carries this, not the
 * 65 MB of its file, and its numbers are on the lab's trace.
 *
 * workload.py draws everything from CPython's random module, so this is that
 * module where workload.py uses it: the Mersenne Twister and its seeding by
 * an int (Modules/_randommodule.c), random(), getrandbits() and the
 * algorithms of Lib/random.py over them (randrange, choice, choices, sample,
 * gauss, expovariate, randbytes), with the C library's log, exp, sqrt, sin
 * and cos as CPython calls them. Floating point only as Python's: no
 * contraction into FMA, every operation rounded where Python's is.
 * check_workload (build.py) compares the file this writes with workload.py's.
 */
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev/lab/workload.h"

/* ---------------------------------------------------- CPython's random */

enum { MT_N = 624, MT_M = 397 };

typedef struct {
    uint32_t mt[MT_N];
    int index;
    int has_gauss;
    double gauss_next;
} Rng;

static uint32_t genrand(Rng *r) {
    static const uint32_t mag01[2] = {0, 0x9908b0dfu};
    uint32_t y, *mt = r->mt;

    if (r->index >= MT_N) {
        int k;

        for (k = 0; k < MT_N - MT_M; k++) {
            y = (mt[k] & 0x80000000u) | (mt[k + 1] & 0x7fffffffu);
            mt[k] = mt[k + MT_M] ^ (y >> 1) ^ mag01[y & 1];
        }

        for (; k < MT_N - 1; k++) {
            y = (mt[k] & 0x80000000u) | (mt[k + 1] & 0x7fffffffu);
            mt[k] = mt[k + (MT_M - MT_N)] ^ (y >> 1) ^ mag01[y & 1];
        }

        y = (mt[MT_N - 1] & 0x80000000u) | (mt[0] & 0x7fffffffu);
        mt[MT_N - 1] = mt[MT_M - 1] ^ (y >> 1) ^ mag01[y & 1];
        r->index = 0;
    }

    y = mt[r->index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

/* random.Random(seed) for a seed of one 32-bit word: init_by_array([seed]) */
static void rng_seed(Rng *r, uint32_t seed) {
    uint32_t *mt = r->mt;
    mt[0] = 19650218u;

    for (int i = 1; i < MT_N; i++) {
        mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
    }

    size_t i = 1, j = 0;

    for (size_t k = MT_N; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525u)) + seed + (uint32_t)j;
        i++;
        j = 0; /* one word of key */

        if (i >= MT_N) {
            mt[0] = mt[MT_N - 1];
            i = 1;
        }
    }

    for (size_t k = MT_N - 1; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;

        if (i >= MT_N) {
            mt[0] = mt[MT_N - 1];
            i = 1;
        }
    }

    mt[0] = 0x80000000u;
    r->index = MT_N;
    r->has_gauss = 0;
}

static double rnd_random(Rng *r) {
    uint32_t a = genrand(r) >> 5, b = genrand(r) >> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
}

static uint32_t getrandbits(Rng *r, int k) { /* 0 < k <= 32 */
    return genrand(r) >> (32 - k);
}

static int bit_length(uint64_t n) {
    int k = 0;

    while (n) {
        k++;
        n >>= 1;
    }

    return k;
}

/* _randbelow_with_getrandbits: n > 0, below 2^32 here */
static uint64_t randbelow(Rng *r, uint64_t n) {
    int k = bit_length(n);
    uint64_t x = getrandbits(r, k);

    while (x >= n) {
        x = getrandbits(r, k);
    }

    return x;
}

/* randrange(stop), randrange(start, stop), randrange(start, stop, step) for step > 0 */
static int64_t randrange(Rng *r, int64_t start, int64_t stop, int64_t step) {
    int64_t width = stop - start;

    if (step == 1) {
        return start + (int64_t)randbelow(r, (uint64_t)width);
    }

    int64_t n = (width + step - 1) / step;
    return start + step * (int64_t)randbelow(r, (uint64_t)n);
}

static uint64_t below(Rng *r, uint64_t n) {
    return randbelow(r, n);
}

/* randbytes(n): getrandbits(8n).to_bytes(n, 'little') */
static void randbytes(Rng *r, uint8_t *out, size_t n) {
    size_t k = 8 * n;

    for (size_t i = 0; k; i++) {
        uint32_t w = genrand(r);
        size_t take = k < 32 ? k : 32;

        if (k < 32) {
            w >>= 32 - k;
        }

        for (size_t b = 0; b < take / 8; b++) {
            out[4 * i + b] = (uint8_t)(w >> (8 * b));
        }

        k -= take;
    }
}

static double gauss(Rng *r, double mu, double sigma) {
    double z;

    if (r->has_gauss) {
        z = r->gauss_next;
        r->has_gauss = 0;
    } else {
        double x2pi = rnd_random(r) * 6.283185307179586;
        double g2rad = sqrt(-2.0 * log(1.0 - rnd_random(r)));
        z = cos(x2pi) * g2rad;
        r->gauss_next = sin(x2pi) * g2rad;
        r->has_gauss = 1;
    }

    return mu + z * sigma;
}

static double expovariate(Rng *r, double lambd) {
    return -log(1.0 - rnd_random(r)) / lambd;
}

/* round(x) for a float, as CPython's: halfway cases to even */
static double py_round(double x) {
    double y = round(x);

    if (fabs(x - y) == 0.5) {
        y = 2.0 * round(x / 2.0);
    }

    return y;
}

/* ---------------------------------------------------------- the workload */

#define SRC_SIZE (8u << 20)
#define WORK_SET (2u << 20)
#define DST_SIZE (2u << 20)
#define RECORDS (1u << 18)
#define PER_FUNCTION (1u << 17)
#define TAIL_MAX (8u << 20)
#define BIG (16u << 20)

/* workload.py OPS: the record's op is its index */
enum { O_MEMCPY, O_MEMMOVE, O_MEMMOVE_OVL, O_MEMSET, O_MEMCMP, O_STRLEN, O_STRCPY, O_STRCAT, O_STRCMP, O_STRSPN, O_STRCSPN, O_MEMCHR, O_MEMCPY_DST,
       O_BCMP, O_BCOPY, O_BZERO, O_MEMPCPY, O_STRNLEN, O_STRNCAT, O_STRLCPY, O_STRLCAT, O_STRPBRK, O_STRSEP, O_STRTOK, O_STRTOK_R, O_MEMMEM, O_STRSTR };

/* MIX in its order, with the weights */
static const struct { int op; const char *name; double w; } MIX[] = {
    {O_MEMCPY, "memcpy", 25.0}, {O_STRLEN, "strlen", 20.0}, {O_STRCMP, "strcmp", 12.0}, {O_MEMSET, "memset", 10.0}, {O_MEMCMP, "memcmp", 10.0},
    {O_STRCPY, "strcpy", 8.0}, {O_STRCSPN, "strcspn", 5.0}, {O_MEMMOVE, "memmove", 5.0}, {O_MEMCHR, "memchr", 5.0}, {O_STRSPN, "strspn", 3.0},
    {O_STRCAT, "strcat", 2.0}, {O_STRNLEN, "strnlen", 1.0}, {O_STRSTR, "strstr", 1.0}, {O_MEMMEM, "memmem", 0.5}, {O_STRPBRK, "strpbrk", 0.5},
    {O_STRLCPY, "strlcpy", 0.5}, {O_MEMPCPY, "mempcpy", 0.5}, {O_STRLCAT, "strlcat", 0.3}, {O_STRNCAT, "strncat", 0.3}, {O_STRSEP, "strsep", 0.3},
    {O_STRTOK, "strtok", 0.3}, {O_STRTOK_R, "strtok_r", 0.3}, {O_BCMP, "bcmp", 0.3}, {O_BZERO, "bzero", 0.3}, {O_BCOPY, "bcopy", 0.2},
};
#define NMIX ((int)(sizeof MIX / sizeof *MIX))

static int primitive(int op) { /* workload.py PRIMITIVES */

    switch (op) {
    case O_MEMCPY: case O_MEMMOVE: case O_MEMSET: case O_MEMCMP: case O_STRLEN: case O_STRCPY: case O_STRCAT: case O_STRCMP: case O_STRSPN:
    case O_STRCSPN: case O_MEMCHR: case O_STRNLEN: return 1;
    default: return 0;
    }
}

enum { K_STRING, K_MEMCPY, K_MEMMOVE, K_MEMCMP, K_MEMSET };
/* LOGNORMAL: median, sigma of ln n, share of zero sizes */
static const double LOGN[][3] = {{8, 1.2, 0.04}, {16, 1.8, 0.025}, {14, 1.3, 0.01}, {14, 0.95, 0.001}, {29, 1.6, 0.007}};

static const uint8_t LETTERS[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
#define NLETTERS 63

typedef struct {
    uint8_t *data;
    size_t size, pos;
} Pool;

typedef struct { uint64_t n, a, b, c; } Obj;
typedef struct { Obj *v; size_t len, cap; } Objs;

typedef struct {
    Rng rng, tail;
    Pool src, dst, cat;
    uint64_t sets[5]; /* ws d1 d2 d3 d4 */
    Objs memcmp_, strlen_, strcmp_, strspn_, memchr_, strcat_, strncat_, strsep_, strtok_, strstr_, strcspn_;
    uint8_t buf[8192 + 64];
    int failed;
} Gen;

static void push(Objs *o, uint64_t n, uint64_t a, uint64_t b, uint64_t c) {
    if (o->len == o->cap) {
        o->cap = o->cap ? 2 * o->cap : 4096;
        o->v = realloc(o->v, o->cap * sizeof *o->v);
    }

    o->v[o->len++] = (Obj){n, a, b, c};
}

static const Obj *pick(Gen *g, const Objs *o) { /* rng.choice(list) */
    return &o->v[below(&g->rng, o->len)];
}

static uint64_t place(Gen *g, Pool *p, const uint8_t *blob, size_t len) {
    p->pos += (size_t)below(&g->rng, 16);

    if (p->pos + len + 64 > p->size) {
        g->failed = 1; /* workload.py: RuntimeError('pool full') */
        return 0;
    }

    memcpy(p->data + p->pos, blob, len);
    uint64_t off = p->pos;
    p->pos += len;
    return off;
}

static size_t text(Gen *g, uint8_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = LETTERS[below(&g->rng, NLETTERS)];
    }

    return n;
}

static uint64_t draw(Gen *g, int kind) {
    const double *l = LOGN[kind];

    if (rnd_random(&g->rng) < l[2]) {
        return 0;
    }

    double x = py_round(exp(gauss(&g->rng, log(l[0]), l[1])));
    return x < 1 ? 1 : x > 4096 ? 4096 : (uint64_t)x;
}

static uint64_t min_u(uint64_t a, uint64_t b) {
    return a < b ? a : b;
}

static void objects(Gen *g) {
    Rng *r = &g->rng;
    uint8_t *b = g->buf, tmp[4200];
    static const char *const setv[5] = {" \t", ",", ";", "=\t", " ,;"};

    for (int i = 0; i < 5; i++) {
        size_t l = strlen(setv[i]) + 1;
        g->sets[i] = place(g, &g->src, (const uint8_t *)setv[i], l);
    }

    for (int i = 0; i < 4096; i++) {
        uint64_t n = draw(g, K_MEMCMP);
        randbytes(r, b, n);
        memcpy(tmp, b, n);

        if (n && rnd_random(r) < 0.5) {
            uint64_t k = below(r, n);
            tmp[k] ^= (uint8_t)(1 + below(r, 255));
        }

        uint64_t a = place(g, &g->src, b, n);
        push(&g->memcmp_, n, a, place(g, &g->src, tmp, n), 0);
    }

    for (int i = 0; i < 8192; i++) {
        uint64_t n = draw(g, K_STRING);
        text(g, b, n);
        b[n] = 0;
        push(&g->strlen_, n, place(g, &g->src, b, n + 1), 0, 0);
    }

    for (int i = 0; i < 4096; i++) {
        uint64_t n = draw(g, K_STRING);
        size_t m;
        text(g, b, n);

        if (rnd_random(r) < 0.3) {
            memcpy(tmp, b, n);
            m = n;
        } else {
            uint64_t prefix = min_u(n, (uint64_t)expovariate(r, 1.0));
            uint64_t tl = draw(g, K_STRING);
            memcpy(tmp, b, prefix < n ? prefix : n);
            m = prefix < n ? prefix : n;
            tmp[m++] = prefix < n ? (uint8_t)(b[prefix] ^ 1) : (uint8_t)'x';
            m += text(g, tmp + m, tl);
        }

        b[n] = 0;
        tmp[m] = 0;
        uint64_t a = place(g, &g->src, b, n + 1);
        push(&g->strcmp_, n, a, place(g, &g->src, tmp, m + 1), 0);
    }

    for (int i = 0; i < 4096; i++) {
        uint64_t k = min_u((uint64_t)expovariate(r, 1.0), 3);
        uint64_t n = draw(g, K_STRING);

        for (uint64_t j = 0; j < k; j++) {
            b[j] = " \t"[below(r, 2)];
        }

        text(g, b + k, n);
        b[k + n] = 0;
        push(&g->strspn_, k, place(g, &g->src, b, k + n + 1), g->sets[0], 0);
    }

    for (int i = 0; i < 4096; i++) {
        uint64_t n = draw(g, K_STRING), c = 1;
        text(g, b, n);

        if (n && rnd_random(r) < 0.5) {
            b[below(r, n)] = ',';
            c = ',';
        }

        push(&g->memchr_, n, place(g, &g->src, b, n), c, 0);
    }

    g->cat.pos = DST_SIZE / 2;

    for (int i = 0; i < 8192; i++) {
        const Obj *s = pick(g, &g->strlen_);
        uint64_t n = s->n, a = s->a, m = min_u(draw(g, K_STRING), 64);
        text(g, b, m);
        memset(b + m, 0, n + 2);
        uint64_t slot = place(g, &g->cat, b, m + 1 + n + 1);
        memcpy(g->dst.data + slot, g->cat.data + slot, m + 1);
        push(&g->strcat_, m, a, slot, 0);
        push(&g->strncat_, m, n, a, slot);
    }

    for (int op = 0; op < 2; op++) { /* strsep, strtok */

        for (int i = 0; i < 4096; i++) {
            uint64_t k = op ? min_u((uint64_t)expovariate(r, 1.0), 2) : 0, w = 0;

            for (uint64_t j = 0; j < k; j++) {
                b[w++] = ',';
            }

            uint64_t tl = draw(g, K_STRING);
            w += text(g, b + w, tl);
            b[w++] = ',';
            uint64_t rest = (uint64_t)randrange(r, 0, 8, 1);
            w += text(g, b + w, rest);
            b[w++] = 0;
            uint64_t slot = place(g, &g->cat, b, w);
            memcpy(g->dst.data + slot, b, w);
            push(op ? &g->strtok_ : &g->strsep_, k + tl, slot, g->sets[1], 0);
        }
    }

    static const uint8_t marks[] = "!#$%&*+-./:<>?@^~";

    for (int i = 0; i < 4096; i++) {
        uint64_t hl = min_u(4096, 8 + 3 * draw(g, K_STRING));
        text(g, b, hl);
        uint64_t nl = 1 + min_u((uint64_t)expovariate(r, 0.5), 7);

        if (rnd_random(r) < 0.5) {
            uint64_t at = below(r, hl - nl + 1);
            memcpy(tmp, b + at, nl);
        } else {
            for (uint64_t j = 0; j < nl; j++) {
                tmp[j] = marks[below(r, sizeof marks - 1)];
            }
        }

        b[hl] = 0;
        tmp[nl] = 0;
        uint64_t h = place(g, &g->src, b, hl + 1);
        push(&g->strstr_, hl, h, place(g, &g->src, tmp, nl + 1), nl);
    }

    for (int i = 0; i < 4096; i++) {
        uint64_t n = draw(g, K_STRING);
        int set = 1 + (int)below(r, 4); /* d1..d4 */
        static const uint8_t delim[5] = {0, ',', ';', '=', ','};
        text(g, b, n);
        b[n] = delim[set];
        uint64_t rest = (uint64_t)randrange(r, 0, 8, 1);
        text(g, b + n + 1, rest);
        b[n + 1 + rest] = 0;
        push(&g->strcspn_, n, place(g, &g->src, b, n + 2 + rest), g->sets[set], 0);
    }
}

static WRec body(Gen *g, int op) {
    Rng *r = &g->rng;
    WRec q = {0};
    q.op = (uint8_t)op;

    switch (op) {
    case O_MEMCPY: case O_MEMMOVE: {
        uint64_t n = draw(g, op == O_MEMCPY ? K_MEMCPY : K_MEMMOVE);
        int64_t align = rnd_random(r) < 0.5 ? 8 : 1;
        uint64_t a = (uint64_t)randrange(r, 0, WORK_SET - 4096, align);

        if (op == O_MEMMOVE && rnd_random(r) < 0.5) {
            int64_t bb = randrange(r, DST_SIZE / 4, DST_SIZE / 2 - 8192, align);
            int64_t delta = randrange(r, 1, (int64_t)(n + 1 > 2 ? n + 1 : 2), 1) * (below(r, 2) ? 1 : -1);
            q.op = O_MEMMOVE_OVL;
            q.n = (uint32_t)n;
            q.a = (uint64_t)bb;
            q.b = (uint64_t)(bb + delta);
            return q;
        }

        q.n = (uint32_t)n;
        q.a = a;
        q.b = (uint64_t)randrange(r, 0, DST_SIZE / 2 - 4096, align);
        return q;
    }

    case O_MEMSET: {
        uint64_t n = draw(g, K_MEMSET);
        int64_t align = rnd_random(r) < 0.5 ? 8 : 1;
        q.b = (uint64_t)randrange(r, 0, DST_SIZE / 2 - 4096, align);
        q.n = (uint32_t)n;
        q.a = rnd_random(r) < 0.8 ? 0 : below(r, 256);
        return q;
    }

    case O_STRCPY: {
        const Obj *s = pick(g, &g->strlen_);
        q.n = (uint32_t)s->n;
        q.a = s->a;
        q.b = (uint64_t)randrange(r, 0, DST_SIZE / 2 - 4096, 1);
        return q;
    }

    case O_BCOPY: case O_MEMPCPY: {
        WRec x = body(g, O_MEMCPY);
        x.op = (uint8_t)op;
        return x;
    }

    case O_BZERO: {
        WRec x = body(g, O_MEMSET);
        x.op = (uint8_t)op;
        x.a = 0;
        return x;
    }

    case O_BCMP: {
        const Obj *s = pick(g, &g->memcmp_);
        q.n = (uint32_t)s->n;
        q.a = s->a;
        q.b = s->b;
        return q;
    }

    case O_STRNLEN: {
        const Obj *s = pick(g, &g->strlen_);
        uint64_t n = s->n;
        q.n = (uint32_t)(n && rnd_random(r) < 0.5 ? below(r, n) : n + 1 + below(r, 16));
        q.a = s->a;
        return q;
    }

    case O_STRLCPY: {
        const Obj *s = pick(g, &g->strlen_);
        uint64_t n = s->n;
        q.n = (uint32_t)(rnd_random(r) < 0.3 ? below(r, n + 1) : n + 1 + below(r, 8));
        q.a = s->a;
        q.b = (uint64_t)randrange(r, 0, DST_SIZE / 2 - 4096, 1);
        return q;
    }

    case O_STRNCAT: case O_STRLCAT: {
        const Obj *s = pick(g, &g->strncat_);
        uint64_t m = s->n, n = s->a, limit;

        if (op == O_STRNCAT) {
            limit = rnd_random(r) < 0.3 ? below(r, n + 1) : n + 1 + below(r, 8);
        } else {
            limit = rnd_random(r) < 0.3 ? m + below(r, n + 1) : m + n + 1 + below(r, 8);
        }

        q.n = (uint32_t)(limit << 16 | m);
        q.a = s->b;
        q.b = s->c;
        return q;
    }

    case O_STRPBRK: {
        const Obj *s = pick(g, &g->strcspn_);
        q.n = (uint32_t)s->n;
        q.a = s->a;
        q.b = s->b;
        return q;
    }

    case O_STRSTR: case O_MEMMEM: {
        const Obj *s = pick(g, &g->strstr_);
        q.n = (uint32_t)(op == O_MEMMEM ? s->c << 16 | s->n : s->n);
        q.a = s->a;
        q.b = s->b;
        return q;
    }

    default: {
        const Objs *o = op == O_MEMCMP ? &g->memcmp_ : op == O_STRLEN ? &g->strlen_ : op == O_STRCMP ? &g->strcmp_ : op == O_STRSPN ? &g->strspn_
                        : op == O_STRCSPN ? &g->strcspn_ : op == O_MEMCHR ? &g->memchr_ : op == O_STRCAT ? &g->strcat_ : op == O_STRSEP ? &g->strsep_
                        : &g->strtok_;
        const Obj *s = pick(g, o);
        q.n = (uint32_t)s->n;
        q.a = s->a;
        q.b = s->b;
        return q;
    }
    }
}

static WRec record(Gen *g, int op) {
    WRec q = body(g, op);

    if (op == O_MEMCPY || op == O_MEMMOVE || op == O_MEMSET) {
        if (rnd_random(&g->tail) < 0.01) {
            /* min(TAIL_MAX, max(4097, int(4096 / (1 - u)))): x may pass 2^64 as u nears 1 */
            double x = 4096 / (1 - rnd_random(&g->tail));
            uint64_t n = x >= (double)TAIL_MAX ? TAIL_MAX : x > 4097 ? (uint64_t)x : 4097;
            uint64_t a = SRC_SIZE + below(&g->tail, BIG - n), b = DST_SIZE + below(&g->tail, BIG - n);
            q.op = (uint8_t)op; /* a memmove's tail is not an overlapping one */
            q.n = (uint32_t)n;
            q.b = b;

            if (op != O_MEMSET) {
                q.a = a;
            }
        }
    }

    return q;
}

static WTrace *trace(Workload *w, const char *name, uint64_t count) {
    WTrace *t = &w->traces[w->ntraces++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->count = count;
    t->recs = malloc(count * sizeof *t->recs);
    return t;
}

int workload_generate(Workload *w) {
    Gen *g = calloc(1, sizeof *g);
    memset(w, 0, sizeof *w);
    rng_seed(&g->rng, 1);
    rng_seed(&g->tail, 1001);
    g->src = (Pool){calloc(1, SRC_SIZE), SRC_SIZE, 0};
    g->dst = (Pool){calloc(1, DST_SIZE), DST_SIZE, 0};
    g->cat = (Pool){calloc(1, DST_SIZE), DST_SIZE, 0};
    objects(g);
    /* the mix: every call's function drawn first (choices), then the records */
    double cum[NMIX], total;
    cum[0] = MIX[0].w;

    for (int i = 1; i < NMIX; i++) {
        cum[i] = cum[i - 1] + MIX[i].w;
    }

    total = cum[NMIX - 1] + 0.0;
    WTrace *mixed = trace(w, "mixed", RECORDS);

    for (uint64_t i = 0; i < RECORDS; i++) {
        double x = rnd_random(&g->rng) * total;
        int lo = 0, hi = NMIX - 1;

        while (lo < hi) {
            int mid = (lo + hi) / 2;

            if (x < cum[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }

        mixed->recs[i].op = (uint8_t)MIX[lo].op;
    }

    for (uint64_t i = 0; i < RECORDS; i++) {
        mixed->recs[i] = record(g, mixed->recs[i].op);
    }

    for (int m = 0; m < NMIX; m++) {
        uint64_t count = primitive(MIX[m].op) ? PER_FUNCTION : PER_FUNCTION / 4;
        WTrace *t = trace(w, MIX[m].name, count);

        for (uint64_t i = 0; i < count; i++) {
            t->recs[i] = record(g, MIX[m].op);
        }
    }

    /* the set scans on long strings with larger sets */
    if (g->src.pos < WORK_SET) {
        g->src.pos = WORK_SET;
    }

    uint64_t long_sets[16];

    for (int i = 0; i < 16; i++) {
        int64_t k = 8 + randrange(&g->rng, 0, 40, 1), n = 127, setsize = 21;
        uint8_t pool[127], picked[48], in[128] = {0};

        if (k > 5) { /* 4 ** ceil(log(k * 3, 4)): the logarithm Python's, the power an int's */
            setsize += (int64_t)1 << (2 * (int)ceil(log((double)(k * 3)) / log(4.0)));
        }

        for (int j = 0; j < 127; j++) {
            pool[j] = (uint8_t)(j + 1);
        }

        if (n <= setsize) {
            for (int64_t j = 0; j < k; j++) {
                uint64_t x = below(&g->rng, (uint64_t)(n - j));
                picked[j] = pool[x];
                pool[x] = pool[n - j - 1];
            }
        } else {
            for (int64_t j = 0; j < k; j++) {
                uint64_t x = below(&g->rng, (uint64_t)n);

                while (in[x]) {
                    x = below(&g->rng, (uint64_t)n);
                }

                in[x] = 1;
                picked[j] = (uint8_t)(x + 1);
            }
        }

        uint8_t sorted[49];
        size_t len = 0;
        memset(in, 0, sizeof in);

        for (int64_t j = 0; j < k; j++) {
            in[picked[j]] = 1;
        }

        for (int v = 1; v < 128; v++) {
            if (in[v]) {
                sorted[len++] = (uint8_t)v;
            }
        }

        sorted[len++] = 0;
        long_sets[i] = place(g, &g->src, sorted, len);
    }

    WTrace *spn = trace(w, "strspn_long", 4096), *cspn = trace(w, "strcspn_long", 4096);
    uint8_t *b = g->buf;

    for (int i = 0; i < 4096; i++) {
        uint64_t n = 64 + (uint64_t)randrange(&g->rng, 0, 961, 1);
        uint64_t setpos = long_sets[below(&g->rng, 16)];
        const uint8_t *set = g->src.data + setpos;
        size_t sl = strlen((const char *)set);

        for (uint64_t j = 0; j < n; j++) {
            b[j] = set[below(&g->rng, sl)];
        }

        b[n] = 'x';
        text(g, b + n + 1, 8);
        b[n + 9] = 0;
        spn->recs[i] = (WRec){O_STRSPN, {0}, (uint32_t)n, place(g, &g->src, b, n + 10), setpos};
        uint8_t others[NLETTERS];
        size_t no = 0;

        for (int j = 0; j < NLETTERS; j++) {
            if (!memchr(set, LETTERS[j], sl)) {
                others[no++] = LETTERS[j];
            }
        }

        if (!no) {
            others[no++] = 'a';
        }

        for (uint64_t j = 0; j < n; j++) {
            b[j] = others[below(&g->rng, no)];
        }

        b[n] = set[0];
        text(g, b + n + 1, 8);
        b[n + 9] = 0;
        cspn->recs[i] = (WRec){O_STRCSPN, {0}, (uint32_t)n, place(g, &g->src, b, n + 10), setpos};
    }

    w->src = g->src.data;
    w->src_size = SRC_SIZE;
    w->dst = g->dst.data;
    w->dst_size = DST_SIZE;
    w->src_zeros = w->dst_zeros = BIG;
    int failed = g->failed;
    free(g->cat.data);
    Objs *all[] = {&g->memcmp_, &g->strlen_, &g->strcmp_, &g->strspn_, &g->memchr_, &g->strcat_, &g->strncat_, &g->strsep_, &g->strtok_,
                   &g->strstr_, &g->strcspn_};

    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        free(all[i]->v);
    }

    free(g);
    return failed ? -1 : 0;
}

int workload_write(const Workload *w, FILE *f) {
    uint32_t version = 3, n = (uint32_t)w->ntraces;
    uint64_t ss = w->src_size, ds = w->dst_size;
    int ok = fwrite("STRW", 1, 4, f) == 4 && fwrite(&version, 4, 1, f) == 1 && fwrite(&ss, 8, 1, f) == 1 && fwrite(&ds, 8, 1, f) == 1 &&
             fwrite(&n, 4, 1, f) == 1 && fwrite(&w->src_zeros, 8, 1, f) == 1 && fwrite(&w->dst_zeros, 8, 1, f) == 1 &&
             fwrite(w->src, 1, ss, f) == ss && fwrite(w->dst, 1, ds, f) == ds;

    for (int i = 0; ok && i < w->ntraces; i++) {
        const WTrace *t = &w->traces[i];
        uint32_t nl = (uint32_t)strlen(t->name);
        ok = fwrite(&nl, 4, 1, f) == 1 && fwrite(t->name, 1, nl, f) == nl && fwrite(&t->count, 8, 1, f) == 1 &&
             fwrite(t->recs, sizeof *t->recs, t->count, f) == t->count;
    }

    return ok ? 0 : -1;
}

#ifdef WORKLOAD_MAIN
int main(int argc, char **argv) {
    Workload w;

    if (argc != 2 || workload_generate(&w)) {
        fprintf(stderr, "usage: workload OUT (the pools overflowed: workload.py would have failed too)\n");
        return 2;
    }

    FILE *f = fopen(argv[1], "wb");
    return !f || workload_write(&w, f) || fclose(f) ? 1 : 0;
}
#endif
