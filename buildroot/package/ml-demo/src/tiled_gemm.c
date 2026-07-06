#include "tiled_gemm.h"
#include <string.h>

#ifdef USE_FPGA
#include <stdint.h>

#define CSR_REGION_BASE 0xf0000000UL
#define REG_A 0x00
#define REG_B 0x04
#define REG_C 0x08
#define REG_M 0x0c
#define REG_K 0x10
#define REG_N 0x14
#define REG_START  0x18
#define REG_STATUS 0x1c

static inline void mm_wr(gemm_ctx_t *c, uint32_t off, uint32_t v)
{
    c->csr[(c->mm_base - CSR_REGION_BASE + off) / 4] = v;
}
static inline uint32_t mm_rd(gemm_ctx_t *c, uint32_t off)
{
    return c->csr[(c->mm_base - CSR_REGION_BASE + off) / 4];
}

static int kernel(gemm_ctx_t *ctx, int m, int k, int n)
{
    mm_wr(ctx, REG_A, (uint32_t)ctx->a_phys);
    mm_wr(ctx, REG_B, (uint32_t)ctx->b_phys);
    mm_wr(ctx, REG_C, (uint32_t)ctx->c_phys);
    mm_wr(ctx, REG_M, (uint32_t)m);
    mm_wr(ctx, REG_K, (uint32_t)k);
    mm_wr(ctx, REG_N, (uint32_t)n);

    __asm__ volatile("" ::: "memory");
    mm_wr(ctx, REG_START, 1);
    for (long s = 0; s < 200000000L; s++)
        if (mm_rd(ctx, REG_STATUS) & 0x2)
            return 0;
    return -1;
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
