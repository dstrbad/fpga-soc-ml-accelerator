#include "tiled_gemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void ref_gemm(const int32_t *A, const int32_t *B, int32_t *C,
                     int M, int K, int N)
{
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int32_t s = 0;
            for (int k = 0; k < K; k++)
                s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

static void fill(int32_t *m, int n, unsigned seed)
{
    unsigned x = seed * 2654435761u + 1u;
    for (int i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        m[i] = (int32_t)((x >> 16) % 17) - 8;
    }
}

static int run_case(int M, int K, int N)
{
    int32_t *A = malloc((size_t)M * K * sizeof(int32_t));
    int32_t *B = malloc((size_t)K * N * sizeof(int32_t));
    int32_t *C = malloc((size_t)M * N * sizeof(int32_t));
    int32_t *R = malloc((size_t)M * N * sizeof(int32_t));

    gemm_ctx_t ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.a_scratch = malloc((size_t)GEMM_TILE * GEMM_TILE * sizeof(int32_t));
    ctx.b_scratch = malloc((size_t)GEMM_TILE * GEMM_TILE * sizeof(int32_t));
    ctx.c_scratch = malloc((size_t)GEMM_TILE * GEMM_TILE * sizeof(int32_t));

    fill(A, M * K, (unsigned)(M * 131 + K * 17 + N));
    fill(B, K * N, (unsigned)(N * 977 + K * 31 + M));

    ref_gemm(A, B, R, M, K, N);
    int rc = tiled_gemm(&ctx, A, B, C, M, K, N);
    int ok = (rc == 0) && (memcmp(C, R, (size_t)M * N * sizeof(int32_t)) == 0);

    if (!ok) {
        int shown = 0;
        for (int t = 0; t < M * N && shown < 4; t++)
            if (C[t] != R[t]) {
                printf("    [%d] got %d want %d\n", t, C[t], R[t]);
                shown++;
            }
    }
    printf("  [%s] %3d x %3d * %3d x %3d\n", ok ? "PASS" : "FAIL", M, K, K, N);

    free(A); free(B); free(C); free(R);
    free(ctx.a_scratch); free(ctx.b_scratch); free(ctx.c_scratch);
    return ok;
}

int main(void)
{
    struct { int M, K, N; } cases[] = {
        {1, 1, 1},
        {3, 5, 2},
        {64, 64, 64},
        {65, 64, 64},
        {64, 65, 64},
        {64, 64, 65},
        {65, 65, 65},
        {100, 100, 100},
        {128, 128, 128},
        {128, 256, 64},
        {200, 50, 130},
        {256, 256, 256},
    };
    int n = (int)(sizeof(cases) / sizeof(cases[0]));
    int allok = 1;

    printf("=== tiled_gemm host verification (EMU microkernel) ===\n");
    for (int i = 0; i < n; i++)
        allok &= run_case(cases[i].M, cases[i].K, cases[i].N);

    printf("\n%s\n", allok ? "ALL PASS" : "SOME FAILED");
    return allok ? 0 : 1;
}
