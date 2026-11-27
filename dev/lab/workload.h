/* dev/lab/workload.py's workload in memory (workload.c makes it, byte for byte
   the same as the file): the pools and the traces kbench runs. */
#ifndef KL_WORKLOAD_H
#define KL_WORKLOAD_H
#include <stdint.h>
#include <stdio.h>

/* A call: workload.py OPS's op, its size or packed sizes, two offsets (or a value) */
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
    uint8_t *src, *dst;          /* the pool images, src_size and dst_size bytes */
    uint64_t src_size, dst_size;
    uint64_t src_zeros, dst_zeros; /* each pool goes on in this many zeros (the tail's large blocks) */
    int ntraces;
    WTrace traces[32];
} Workload;

/* workload.py's generate() with its seeds: 0, or -1 where it would have failed */
int workload_generate(Workload *w);
/* workload.py's file (version 3) */
int workload_write(const Workload *w, FILE *f);
#endif
