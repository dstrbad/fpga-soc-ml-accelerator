#include "tiled_gemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>

#define CSR_REGION_BASE 0xf0000000UL
#define CSR_REGION_SIZE 0x10000
#ifndef DMA_MATMUL_BASE
#define DMA_MATMUL_BASE 0xf0000800UL
#endif

#define SCRATCH_BASE 0x41F00000UL
#define SCRATCH_SIZE 0x10000
#define OFF_A 0x0000
#define OFF_B 0x4000
#define OFF_C 0x8000

static uint64_t now_ns(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static void cpu_gemm(const int32_t *A, const int32_t *B, int32_t *C,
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

int main(void)
{
    struct { int M, K, N; } shapes[] = {
        {32, 32, 32},
        {64, 64, 64},
        {96, 96, 96},
        {128, 128, 128},
        {192, 192, 192},
        {256, 256, 256},
        {128, 256, 64},
        {200, 50, 130},
    };
    int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem"); return 1; }
    volatile uint32_t *csr = mmap(NULL, CSR_REGION_SIZE, PROT_READ | PROT_WRITE,
                                  MAP_SHARED, fd, CSR_REGION_BASE);
    if (csr == MAP_FAILED) { perror("mmap csr"); return 1; }
    void *scr = mmap(NULL, SCRATCH_SIZE, PROT_READ | PROT_WRITE,
                     MAP_SHARED, fd, SCRATCH_BASE);
    if (scr == MAP_FAILED) { perror("mmap scratch"); return 1; }

    gemm_ctx_t ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.a_scratch = (int32_t *)((char *)scr + OFF_A);
    ctx.b_scratch = (int32_t *)((char *)scr + OFF_B);
    ctx.c_scratch = (int32_t *)((char *)scr + OFF_C);
    ctx.a_phys = SCRATCH_BASE + OFF_A;
    ctx.b_phys = SCRATCH_BASE + OFF_B;
    ctx.c_phys = SCRATCH_BASE + OFF_C;
    ctx.csr = csr;
    ctx.mm_base = DMA_MATMUL_BASE;

    printf("=== Generalized tiled GEMM (any size) vs CPU ===\n");
    printf("tile=%dx%d, dma_matmul @ 0x%08lx, scratch @ 0x%08lx\n\n",
           GEMM_TILE, GEMM_TILE, (unsigned long)DMA_MATMUL_BASE,
           (unsigned long)SCRATCH_BASE);
    printf("   M    K    N    CPU (us)    FPGA (us)   result   speedup\n");
    printf("  ---  ---  ---  ----------  -----------  -------  -------\n");

    for (int s = 0; s < nshapes; s++) {
        int M = shapes[s].M, K = shapes[s].K, N = shapes[s].N;
        int32_t *A  = malloc((size_t)M * K * sizeof(int32_t));
        int32_t *B  = malloc((size_t)K * N * sizeof(int32_t));
        int32_t *Cf = malloc((size_t)M * N * sizeof(int32_t));
        int32_t *Cc = malloc((size_t)M * N * sizeof(int32_t));
        if (!A || !B || !Cf || !Cc) { fprintf(stderr, "alloc failed\n"); return 1; }

        fill(A, M * K, (unsigned)(M * 131 + K * 17 + N));
        fill(B, K * N, (unsigned)(N * 977 + K * 31 + M));

        uint64_t t0 = now_ns();
        cpu_gemm(A, B, Cc, M, K, N);
        uint64_t t1 = now_ns();
        int rc = tiled_gemm(&ctx, A, B, Cf, M, K, N);
        uint64_t t2 = now_ns();

        double cpu_us  = (t1 - t0) / 1000.0;
        double fpga_us = (t2 - t1) / 1000.0;
        const char *res = rc ? "TIMEOUT"
                             : (memcmp(Cf, Cc, (size_t)M * N * sizeof(int32_t)) == 0
                                ? "match" : "MISMATCH");

        printf("  %-3d  %-3d  %-3d  %10.1f  %11.1f  %-7s", M, K, N, cpu_us, fpga_us, res);
        if (!rc && fpga_us > 0) printf("  %.2fx\n", cpu_us / fpga_us);
        else                    printf("\n");

        free(A); free(B); free(Cf); free(Cc);
    }

    printf("\n(Full matrices stay in cached userspace; the accelerator only DMAs\n");
    printf(" the packed <=64x64 tiles from the reserved region. CPU work per tile\n");
    printf(" is O(tile^2) pack+add, device work O(tile^3), so speedup grows with size.)\n");
    return 0;
}
