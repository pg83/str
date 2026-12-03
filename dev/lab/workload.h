#ifndef KL_WORKLOAD_H
#define KL_WORKLOAD_H
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint8_t op, pad[3];
    uint32_t n;
    uint64_t a, b;
} WRec;

typedef struct {
    char name[32];
    uint64_t count;
    WRec *recs;
} WTrace;

typedef struct {
    uint8_t *src, *dst;
    uint64_t src_size, dst_size;
    uint64_t src_zeros, dst_zeros;
    int ntraces;
    WTrace traces[48];
} Workload;

int workload_generate(Workload *w, int full);
int workload_write(const Workload *w, FILE *f);
#endif
