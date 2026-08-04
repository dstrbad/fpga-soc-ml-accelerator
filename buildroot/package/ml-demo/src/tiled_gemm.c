#include "tiled_gemm.h"
#include <string.h>

#ifdef USE_FPGA
#include "accel.h"

static int kernel(gemm_ctx_t *ctx, int m, int k, int n)
{
    return accel_gemm(ctx->a_phys, ctx->b_phys, ctx->c_phys, m, k, n);
}

#else

static int kernel(gemm_ctx_t *ctx, int m, int k, int n)
{
    const int32_t *a = ctx->a_scratch, *b = ctx->b_scratch;
    int32_t       *c = ctx->c_scratch;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            int32_t s = 0;
            for (int t = 0; t < k; t++)
                s += a[i * k + t] * b[t * n + j];
            c[i * n + j] = s;
        }
    return 0;
}

#endif

static void pack_A(int32_t *dst, const int32_t *A, int K,
                   int mi, int kk, int tm, int tk)
{
    for (int r = 0; r < tm; r++)
        memcpy(&dst[r * tk], &A[(mi + r) * K + kk], (size_t)tk * sizeof(int32_t));
}

static void pack_B(int32_t *dst, const int32_t *B, int N,
                   int kk, int nj, int tk, int tn)
{
    for (int r = 0; r < tk; r++)
        memcpy(&dst[r * tn], &B[(kk + r) * N + nj], (size_t)tn * sizeof(int32_t));
}

static void accum_C(int32_t *C, const int32_t *src, int N,
                    int mi, int nj, int tm, int tn)
{
    for (int r = 0; r < tm; r++) {
        int32_t       *crow = &C[(mi + r) * N + nj];
        const int32_t *srow = &src[r * tn];
        for (int cc = 0; cc < tn; cc++)
            crow[cc] += srow[cc];
    }
}

int tiled_gemm(gemm_ctx_t *ctx,
               const int32_t *A, const int32_t *B, int32_t *C,
               int M, int K, int N)
{
    const int T = GEMM_TILE;

    for (int i = 0; i < M; i++)
        memset(&C[i * N], 0, (size_t)N * sizeof(int32_t));

    for (int mi = 0; mi < M; mi += T) {
        int tm = (M - mi < T) ? (M - mi) : T;
        for (int nj = 0; nj < N; nj += T) {
            int tn = (N - nj < T) ? (N - nj) : T;
            for (int kk = 0; kk < K; kk += T) {
                int tk = (K - kk < T) ? (K - kk) : T;

                pack_A(ctx->a_scratch, A, K, mi, kk, tm, tk);
                pack_B(ctx->b_scratch, B, N, kk, nj, tk, tn);

                if (kernel(ctx, tm, tk, tn) != 0)
                    return -1;

                accum_C(C, ctx->c_scratch, N, mi, nj, tm, tn);
            }
        }
    }
    return 0;
}
