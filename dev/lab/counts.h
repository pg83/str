#ifndef KL_COUNTS_H
#define KL_COUNTS_H
#include <stddef.h>

static const struct {
    const char *name;
    size_t iters;
} TRACE_ITERS[] = {

    {"bcmp", 36},
    {"bcopy", 19},
    {"bzero", 21},
    {"memchr", 5},
    {"memcmp", 12},
    {"memcpy", 3},
    {"memmem", 9},
    {"memmove", 3},
    {"mempcpy", 18},
    {"memset", 4},
    {"mixed", 2},
    {"strcat", 4},
    {"strcmp", 11},
    {"strcpy", 7},
    {"strcspn", 4},
    {"strcspn_long", 17},
    {"strcspn_one", 4},
    {"strlcat", 10},
    {"strlcpy", 18},
    {"strlen", 11},
    {"strncat", 12},
    {"strnlen", 10},
    {"strpbrk", 14},
    {"strsep", 13},
    {"strspn", 17},
    {"strspn_long", 17},
    {"strstr", 8},
    {"strtok", 9},
    {"strtok_r", 9},
};

static const size_t GRID_BYTES = (size_t)512 << 20;
#endif
