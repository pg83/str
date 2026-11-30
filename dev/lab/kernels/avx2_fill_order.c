#include <immintrin.h>
#include <stdint.h>

#include "common.h"

void *memset_avx2(void *dst, int c, size_t n);

#define SU(p, v) _mm256_storeu_si256((__m256i *)(p), v)
#define SA(p, v) _mm256_store_si256((__m256i *)(p), v)

void *kl_memset_avx2_gasc(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 128) {
        return memset_avx2(dst, c, n);
    }

    if (n >= 4096) {
        return str_table.fill[size_class(n)](d, c, n);
    }

    __m256i v = _mm256_set1_epi8((char)c);
    SU(d, v);
    SU(d + 32, v);
    SU(d + 64, v);
    SU(d + 96, v);
    u8 *end = d + n - 128, *p = (u8 *)align_down(d + 128, 32);

    for (; p < end; p += 128) {
        SA(p, v);
        SA(p + 32, v);
        SA(p + 64, v);
        SA(p + 96, v);
    }

    SU(end, v);
    SU(end + 32, v);
    SU(end + 64, v);
    SU(end + 96, v);
    return dst;
}

void *kl_memset_avx2_gdesc(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 128) {
        return memset_avx2(dst, c, n);
    }

    if (n >= 4096) {
        return str_table.fill[size_class(n)](d, c, n);
    }

    __m256i v = _mm256_set1_epi8((char)c);
    SU(d, v);
    SU(d + 32, v);
    SU(d + 64, v);
    SU(d + 96, v);
    u8 *end = d + n - 128, *p = (u8 *)align_down(d + 128, 32);

    for (; p < end; p += 128) {
        SA(p, v);
        SA(p + 32, v);
        SA(p + 64, v);
        SA(p + 96, v);
    }

    SU(end + 96, v);
    SU(end + 64, v);
    SU(end + 32, v);
    SU(end, v);
    return dst;
}

void *kl_memset_avx2_ht(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 128) {
        return memset_avx2(dst, c, n);
    }

    if (n >= 4096) {
        return str_table.fill[size_class(n)](d, c, n);
    }

    __m256i v = _mm256_set1_epi8((char)c);
    u8 *end = d + n, *p = (u8 *)align_down(d + 32, 32);
    SU(d, v);
    SU(end - 32, v);

    for (; p + 128 <= end; p += 128) {
        SA(p, v);
        SA(p + 32, v);
        SA(p + 64, v);
        SA(p + 96, v);
    }

    for (; p + 32 <= end; p += 32) {
        SA(p, v);
    }

    return dst;
}

void *kl_memset_avx2_htd(void *dst, int c, size_t n) {
    u8 *d = dst;

    if (n <= 128) {
        return memset_avx2(dst, c, n);
    }

    if (n >= 4096) {
        return str_table.fill[size_class(n)](d, c, n);
    }

    __m256i v = _mm256_set1_epi8((char)c);
    u8 *end = d + n, *lo = (u8 *)align_down(d + 32, 32), *p = (u8 *)align_down(end, 32);
    SU(d, v);
    SU(end - 32, v);

    for (; p - 128 >= lo; p -= 128) {
        SA(p - 32, v);
        SA(p - 64, v);
        SA(p - 96, v);
        SA(p - 128, v);
    }

    for (; p - 32 >= lo; p -= 32) {
        SA(p - 32, v);
    }

    return dst;
}
