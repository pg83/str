/* Multi-ISA StringZilla v5.3.2 shim for dev/lab/bench.
 *
 * Exposes concrete per-backend functions matching libc ABIs (so sigs.py can
 * hash each backend's normalized machine code exactly like glibc IFUNCs) and
 * resolves the host's active backend once at startup using StringZilla's own
 * CPUID capability detector.
 */
#include <stddef.h>
#include <stdint.h>

#include <stringzilla/stringzilla.h>

#if defined(__clang__) && defined(SZ_CLANG_HAS_EVEX512_) && SZ_CLANG_HAS_EVEX512_
#define SZ_LAB_TARGET_SKYLAKE_ "avx,avx512f,avx512vl,avx512bw,bmi,bmi2,lzcnt,evex512"
#else
#define SZ_LAB_TARGET_SKYLAKE_ "avx,avx512f,avx512vl,avx512bw,bmi,bmi2,lzcnt"
#endif

__attribute__((noinline, aligned(64))) void *sz_b_copy_serial(void *d, const void *s, size_t n) {
    sz_copy_serial((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64), target("avx2"))) void *sz_b_copy_haswell(void *d, const void *s, size_t n) {
    sz_copy_haswell((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64), target(SZ_LAB_TARGET_SKYLAKE_))) void *sz_b_copy_skylake(
    void *d, const void *s, size_t n) {
    sz_copy_skylake((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64))) void *sz_b_move_serial(void *d, const void *s, size_t n) {
    sz_move_serial((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64), target("avx2"))) void *sz_b_move_haswell(void *d, const void *s, size_t n) {
    sz_move_haswell((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64), target(SZ_LAB_TARGET_SKYLAKE_))) void *sz_b_move_skylake(
    void *d, const void *s, size_t n) {
    sz_move_skylake((sz_ptr_t)d, (sz_cptr_t)s, (sz_size_t)n);
    return d;
}

__attribute__((noinline, aligned(64))) void *sz_b_fill_serial(void *d, int c, size_t n) {
    sz_fill_serial((sz_ptr_t)d, (sz_size_t)n, (sz_u8_t)c);
    return d;
}

__attribute__((noinline, aligned(64), target("avx2"))) void *sz_b_fill_haswell(void *d, int c, size_t n) {
    sz_fill_haswell((sz_ptr_t)d, (sz_size_t)n, (sz_u8_t)c);
    return d;
}

__attribute__((noinline, aligned(64), target(SZ_LAB_TARGET_SKYLAKE_))) void *sz_b_fill_skylake(
    void *d, int c, size_t n) {
    sz_fill_skylake((sz_ptr_t)d, (sz_size_t)n, (sz_u8_t)c);
    return d;
}

__attribute__((noinline, aligned(64))) int sz_b_order_serial(const void *a, const void *b, size_t n) {
    return (int)sz_order_serial((sz_cptr_t)a, (sz_size_t)n, (sz_cptr_t)b, (sz_size_t)n);
}

__attribute__((noinline, aligned(64), target(SZ_LAB_TARGET_SKYLAKE_))) int sz_b_order_skylake(
    const void *a, const void *b, size_t n) {
    return (int)sz_order_skylake((sz_cptr_t)a, (sz_size_t)n, (sz_cptr_t)b, (sz_size_t)n);
}

__attribute__((noinline, aligned(64))) void *sz_b_find_byte_serial(const void *s, int c, size_t n) {
    char ch = (char)c;
    return (void *)sz_find_byte_serial((sz_cptr_t)s, (sz_size_t)n, &ch);
}

__attribute__((noinline, aligned(64), target("sse4.2,bmi,lzcnt"))) void *sz_b_find_byte_westmere(
    const void *s, int c, size_t n) {
    char ch = (char)c;
    return (void *)sz_find_byte_westmere((sz_cptr_t)s, (sz_size_t)n, &ch);
}

__attribute__((noinline, aligned(64), target("avx2,bmi,bmi2,lzcnt"))) void *sz_b_find_byte_haswell(
    const void *s, int c, size_t n) {
    char ch = (char)c;
    return (void *)sz_find_byte_haswell((sz_cptr_t)s, (sz_size_t)n, &ch);
}

__attribute__((noinline, aligned(64), target(SZ_LAB_TARGET_SKYLAKE_))) void *sz_b_find_byte_skylake(
    const void *s, int c, size_t n) {
    char ch = (char)c;
    return (void *)sz_find_byte_skylake((sz_cptr_t)s, (sz_size_t)n, &ch);
}

void *(*sz_lab_copy)(void *, const void *, size_t) = sz_b_copy_serial;
void *(*sz_lab_move)(void *, const void *, size_t) = sz_b_move_serial;
void *(*sz_lab_fill)(void *, int, size_t) = sz_b_fill_serial;
int (*sz_lab_order)(const void *, const void *, size_t) = sz_b_order_serial;
void *(*sz_lab_find_byte)(const void *, int, size_t) = sz_b_find_byte_serial;

__attribute__((constructor)) void sz_lab_init(void) {
    sz_capability_t caps = sz_capabilities_implementation_x86_();

    sz_lab_copy = sz_b_copy_serial;
    sz_lab_move = sz_b_move_serial;
    sz_lab_fill = sz_b_fill_serial;
    sz_lab_order = sz_b_order_serial;
    sz_lab_find_byte = sz_b_find_byte_serial;

    if (caps & sz_cap_westmere_k) {
        sz_lab_find_byte = sz_b_find_byte_westmere;
    }

    if (caps & sz_cap_haswell_k) {
        sz_lab_copy = sz_b_copy_haswell;
        sz_lab_move = sz_b_move_haswell;
        sz_lab_fill = sz_b_fill_haswell;
        sz_lab_find_byte = sz_b_find_byte_haswell;
    }

    if (caps & sz_cap_skylake_k) {
        sz_lab_copy = sz_b_copy_skylake;
        sz_lab_move = sz_b_move_skylake;
        sz_lab_fill = sz_b_fill_skylake;
        sz_lab_order = sz_b_order_skylake;
        sz_lab_find_byte = sz_b_find_byte_skylake;
    }
}
