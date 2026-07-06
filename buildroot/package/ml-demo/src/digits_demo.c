#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>

#include "digits_weights.h"

#define CSR_REGION_BASE  0xf0000000UL
#define CSR_REGION_SIZE  0x10000
#ifndef DMA_MATMUL_BASE
#define DMA_MATMUL_BASE  0xf0000800UL
#endif
#define REG_A 0x00
#define REG_B 0x04
#define REG_C 0x08
#define REG_M 0x0c
#define REG_K 0x10
#define REG_N 0x14
#define REG_START 0x18
#define REG_STATUS 0x1c

#define SCRATCH_BASE 0x41F00000UL
#define SCRATCH_SIZE 0x10000
#define OFF_X   0x00000
#define OFF_W1  0x04000
#define OFF_C1  0x08000
#define OFF_W2  0x0C000
#define OFF_C2  0x0D000

static volatile uint32_t *csr;

static inline void     mm_wr(uint32_t o, uint32_t v) { csr[(DMA_MATMUL_BASE - CSR_REGION_BASE + o)/4] = v; }
static inline uint32_t mm_rd(uint32_t o)             { return csr[(DMA_MATMUL_BASE - CSR_REGION_BASE + o)/4]; }

static uint64_t now_ns(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static int gemm_fpga(uint64_t a, uint64_t b, uint64_t c, int M, int K, int N)
{
    mm_wr(REG_A, (uint32_t)a); mm_wr(REG_B, (uint32_t)b); mm_wr(REG_C, (uint32_t)c);
    mm_wr(REG_M, M); mm_wr(REG_K, K); mm_wr(REG_N, N);
    mm_wr(REG_START, 1);
    for (long s = 0; s < 200000000; s++)
        if (mm_rd(REG_STATUS) & 0x2) return 0;
    return -1;
}

static void finish_layer(int32_t *out, const int32_t *accel, const uint32_t *act,
                         int M, int K, int N, int zw, const int32_t *bias, int relu_shift)
{
    for (int i = 0; i < M; i++) {
        int32_t rs = 0;
        for (int k = 0; k < K; k++) rs += act[i * K + k];
        for (int j = 0; j < N; j++) {
            int32_t z = accel[i * N + j] - zw * rs + bias[j];
            if (relu_shift >= 0) z = (z < 0 ? 0 : z) >> relu_shift;
            out[i * N + j] = z;
        }
    }
}

static int argmax(const int32_t *row, int n)
{
    int best = 0; for (int j = 1; j < n; j++) if (row[j] > row[best]) best = j; return best;
}

static void infer_cpu(const uint32_t *X, int32_t *pred)
{
    static int32_t z1[D_BATCH * D_NHID], h[D_BATCH * D_NHID], z2[D_BATCH * D_NOUT];
    for (int i = 0; i < D_BATCH; i++)
        for (int j = 0; j < D_NHID; j++) {
            int32_t s = 0;
            for (int k = 0; k < D_NIN; k++)
                s += (int32_t)X[i * D_NIN + k] * ((int32_t)d_w1u[k * D_NHID + j] - D_ZW1);
            z1[i * D_NHID + j] = s + d_b1[j];
        }
    for (int t = 0; t < D_BATCH * D_NHID; t++) { int32_t v = z1[t]; h[t] = (v < 0 ? 0 : v) >> D_SHIFT1; }
    for (int i = 0; i < D_BATCH; i++)
        for (int c = 0; c < D_NOUT; c++) {
            int32_t s = 0;
            for (int k = 0; k < D_NHID; k++)
                s += (int32_t)h[i * D_NHID + k] * ((int32_t)d_w2u[k * D_NOUT + c] - D_ZW2);
            z2[i * D_NOUT + c] = s + d_b2[c];
        }
    for (int i = 0; i < D_BATCH; i++) pred[i] = argmax(&z2[i * D_NOUT], D_NOUT);
}

int main(void)
{
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem"); return 1; }
    csr = mmap(NULL, CSR_REGION_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CSR_REGION_BASE);
    if (csr == MAP_FAILED) { perror("mmap csr"); return 1; }
    void *scr = mmap(NULL, SCRATCH_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, SCRATCH_BASE);
    if (scr == MAP_FAILED) { perror("mmap scratch"); return 1; }

    printf("=== MNIST-style digit classification (8x8) on FPGA ===\n");
    printf("Model: %d -> %d (ReLU) -> %d MLP, batch of %d, accelerator @ 0x%08lx\n",
           D_NIN, D_NHID, D_NOUT, D_BATCH, (unsigned long)DMA_MATMUL_BASE);
    printf("DMA scratch (reserved): 0x%08lx\n\n", (unsigned long)SCRATCH_BASE);

    uint32_t *X  = (uint32_t *)((char *)scr + OFF_X);
    uint32_t *W1 = (uint32_t *)((char *)scr + OFF_W1);
    int32_t  *C1 = (int32_t  *)((char *)scr + OFF_C1);
    uint32_t *W2 = (uint32_t *)((char *)scr + OFF_W2);
    int32_t  *C2 = (int32_t  *)((char *)scr + OFF_C2);
    uint64_t pX = SCRATCH_BASE+OFF_X, pW1 = SCRATCH_BASE+OFF_W1, pC1 = SCRATCH_BASE+OFF_C1;
    uint64_t pW2 = SCRATCH_BASE+OFF_W2, pC2 = SCRATCH_BASE+OFF_C2;

    memcpy(X,  d_xb,  D_BATCH * D_NIN  * sizeof(uint32_t));
    memcpy(W1, d_w1u, D_NIN   * D_NHID * sizeof(uint32_t));
    memcpy(W2, d_w2u, D_NHID  * D_NOUT * sizeof(uint32_t));

    static int32_t pred_fpga[D_BATCH], pred_cpu[D_BATCH], z2[D_BATCH * D_NOUT];

    uint64_t t0 = now_ns();
    if (gemm_fpga(pX, pW1, pC1, D_BATCH, D_NIN, D_NHID)) { fprintf(stderr,"L1 timeout\n"); return 2; }

    finish_layer((int32_t *)C1, C1, X, D_BATCH, D_NIN, D_NHID, D_ZW1, d_b1, D_SHIFT1);
    if (gemm_fpga(pC1, pW2, pC2, D_BATCH, D_NHID, D_NOUT)) { fprintf(stderr,"L2 timeout\n"); return 2; }
    finish_layer(z2, C2, (uint32_t *)C1, D_BATCH, D_NHID, D_NOUT, D_ZW2, d_b2, -1);
    for (int i = 0; i < D_BATCH; i++) pred_fpga[i] = argmax(&z2[i * D_NOUT], D_NOUT);
    uint64_t t1 = now_ns();

    infer_cpu(d_xb, pred_cpu);
    uint64_t t2 = now_ns();

    int correct_f = 0, correct_c = 0, mism = 0;
    for (int i = 0; i < D_BATCH; i++) {
        correct_f += (pred_fpga[i] == d_yb[i]);
        correct_c += (pred_cpu[i]  == d_yb[i]);
        mism      += (pred_fpga[i] != pred_cpu[i]);
    }
    double fpga_us = (t1 - t0) / 1000.0, cpu_us = (t2 - t1) / 1000.0;

    printf("Predictions (first 16):\n  true: ");
    for (int i = 0; i < 16; i++) printf("%d ", d_yb[i]);
    printf("\n  fpga: ");
    for (int i = 0; i < 16; i++) printf("%d ", pred_fpga[i]);
    printf("\n\n");
    printf("Accuracy : FPGA %d/%d (%.1f%%)   CPU %d/%d (%.1f%%)\n",
           correct_f, D_BATCH, 100.0*correct_f/D_BATCH,
           correct_c, D_BATCH, 100.0*correct_c/D_BATCH);
    printf("FPGA vs CPU predictions: %s (%d mismatches)\n",
           mism ? "DIFFER" : "identical", mism);
    printf("Inference time: CPU %.1f us   FPGA %.1f us   speedup %.2fx\n",
           cpu_us, fpga_us, fpga_us > 0 ? cpu_us / fpga_us : 0.0);
    return 0;
}
