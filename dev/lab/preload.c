/* Fortified _FORTIFY_SOURCE wrappers for libstr.so.
 *
 * The 26 standard libc functions (memcpy..strnlen, strstr, memmem, strpbrk,
 * strlcpy, mempcpy, strlcat, strncat, strsep, strtok, strtok_r, bcmp, bzero,
 * bcopy, explicit_bzero) are exported directly as zero-overhead symbol aliases
 * to str_* via -Wl,--defsym=<fn>=str_<fn>.
 *
 * Arch Linux packages are built with -D_FORTIFY_SOURCE=3, so bounded copies
 * and fills call __memcpy_chk / __memmove_chk / __memset_chk / __mempcpy_chk.
 * Exporting these 4 bounds-checked tail-calls ensures those calls also execute
 * libstr's SIMD kernels rather than falling back to glibc.
 */
#ifdef STR_FREESTANDING
typedef __SIZE_TYPE__ size_t;
#else
#include <stddef.h>
#endif
#include "str_abi.h"

extern void __chk_fail(void) __attribute__((noreturn));

void *__memcpy_chk(void *d, const void *s, size_t n, size_t dstlen) {
    if (__builtin_expect(n > dstlen, 0)) {
        __chk_fail();
    }

    return str_table.memcpy(d, s, n);
}

void *__memmove_chk(void *d, const void *s, size_t n, size_t dstlen) {
    if (__builtin_expect(n > dstlen, 0)) {
        __chk_fail();
    }

    return str_table.memmove(d, s, n);
}

void *__memset_chk(void *d, int c, size_t n, size_t dstlen) {
    if (__builtin_expect(n > dstlen, 0)) {
        __chk_fail();
    }

    return str_table.memset(d, c, n);
}

void *__mempcpy_chk(void *d, const void *s, size_t n, size_t dstlen) {
    if (__builtin_expect(n > dstlen, 0)) {
        __chk_fail();
    }

    return str_mempcpy(d, s, n);
}
