#ifndef TILED_GEMM_H
#define TILED_GEMM_H

#include <stdint.h>
#include "accel_regs.h"

#define GEMM_TILE ACCEL_MAX_DIM

typedef struct {
    int32_t  *a_scratch;
    int32_t  *b_scratch;
    int32_t  *c_scratch;

    uint64_t  a_phys;
    uint64_t  b_phys;
    uint64_t  c_phys;
} gemm_ctx_t;

int tiled_gemm(gemm_ctx_t *ctx,
               const int32_t *A, const int32_t *B, int32_t *C,
               int M, int K, int N);

#endif
