/* The names glibc's static libc.a asks of a compiler runtime the bench does
 * not link. Four of them are in paths it never enters: the unwinder's two,
 * which only the cold half of stdio's buffered writes references, and the
 * long double comparisons of printf's float formatting, which nothing here
 * prints (dev/lab/bench.c puts every figure out as an integer). They abort if
 * they are ever reached, so a run that enters one of those paths fails loudly
 * instead of being measured. __popcountdi2 is real: malloc's initialization
 * calls it.
 */
#include <stdlib.h>

void _Unwind_Resume(void *context) {
    (void)context;
    abort();
}

int __gcc_personality_v0(int version, int actions, unsigned long long class_of_exception, void *exception, void *context) {
    (void)version;
    (void)actions;
    (void)class_of_exception;
    (void)exception;
    (void)context;
    abort();
}

int __unordtf2(long double a, long double b) {
    (void)a;
    (void)b;
    abort();
}

int __letf2(long double a, long double b) {
    (void)a;
    (void)b;
    abort();
}

int __popcountdi2(unsigned long long x) {
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0full;
    return (int)((x * 0x0101010101010101ull) >> 56);
}
