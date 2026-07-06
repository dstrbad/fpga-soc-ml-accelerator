#ifndef TILED_GEMM_H
#define TILED_GEMM_H

#include <stdint.h>

#define GEMM_TILE 64

typedef struct {
    int32_t           *a_scratch;
    int32_t           *b_scratch;
    int32_t           *c_scratch;

    uint64_t           a_phys;
    uint64_t           b_phys;
    uint64_t           c_phys;
    volatile uint32_t *csr;
    uint64_t           mm_base;
} gemm_ctx_t;

int tiled_gemm(gemm_ctx_t *ctx,
               const int32_t *A, const int32_t *B, int32_t *C,
               int M, int K, int N);

#endif
