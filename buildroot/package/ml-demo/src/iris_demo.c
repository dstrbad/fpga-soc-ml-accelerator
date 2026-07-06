#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>

#include "iris_weights.h"

#define CSR_BASE      0xf0000000
#define ML_A00        0x00
#define ML_A01        0x04
#define ML_A10        0x08
#define ML_A11        0x0c
#define ML_B00        0x10
#define ML_B01        0x14
#define ML_B10        0x18
#define ML_B11        0x1c
#define ML_C00        0x20
#define ML_C01        0x24
#define ML_C10        0x28
#define ML_C11        0x2c

static volatile uint32_t *ml_regs = NULL;

static void reg_write(int offset, int32_t val)
{
    ml_regs[offset / 4] = (uint32_t)val;
}

static int32_t reg_read(int offset)
{
    return (int32_t)ml_regs[offset / 4];
}

static void matmul_2x2_fpga(int32_t a00, int32_t a01, int32_t a10, int32_t a11,
                             int32_t b00, int32_t b01, int32_t b10, int32_t b11,
                             int32_t *c00, int32_t *c01, int32_t *c10, int32_t *c11)
{

    reg_write(ML_A00, a00);
    reg_write(ML_A01, a01);
    reg_write(ML_A10, a10);
    reg_write(ML_A11, a11);
    reg_write(ML_B00, b00);
    reg_write(ML_B01, b01);
    reg_write(ML_B10, b10);
    reg_write(ML_B11, b11);

    *c00 = reg_read(ML_C00);
    *c01 = reg_read(ML_C01);
    *c10 = reg_read(ML_C10);
    *c11 = reg_read(ML_C11);
}

static void matmul_2x2_cpu(int32_t a00, int32_t a01, int32_t a10, int32_t a11,
                            int32_t b00, int32_t b01, int32_t b10, int32_t b11,
                            int32_t *c00, int32_t *c01, int32_t *c10, int32_t *c11)
{
    *c00 = a00 * b00 + a01 * b10;
    *c01 = a00 * b01 + a01 * b11;
    *c10 = a10 * b00 + a11 * b10;
    *c11 = a10 * b01 + a11 * b11;
}

typedef void (*matmul_fn)(int32_t, int32_t, int32_t, int32_t,
                          int32_t, int32_t, int32_t, int32_t,
                          int32_t *, int32_t *, int32_t *, int32_t *);

static void matmul_tiled(const int16_t *A, const int16_t *B, int32_t *C,
                          int M, int K, int N, matmul_fn mul2x2)
{
    int i, j, k;

    for (i = 0; i < M * N; i++)
        C[i] = 0;

    for (i = 0; i < M; i += 2) {
        for (j = 0; j < N; j += 2) {
            int32_t acc00 = 0, acc01 = 0, acc10 = 0, acc11 = 0;

            for (k = 0; k < K; k += 2) {
                int32_t a00 = A[(i+0)*K + (k+0)];
                int32_t a01 = A[(i+0)*K + (k+1)];
                int32_t a10 = A[(i+1)*K + (k+0)];
                int32_t a11 = A[(i+1)*K + (k+1)];

                int32_t b00 = B[(k+0)*N + (j+0)];
                int32_t b01 = B[(k+0)*N + (j+1)];
                int32_t b10 = B[(k+1)*N + (j+0)];
                int32_t b11 = B[(k+1)*N + (j+1)];

                int32_t c00, c01, c10, c11;
                mul2x2(a00, a01, a10, a11,
                       b00, b01, b10, b11,
                       &c00, &c01, &c10, &c11);

                acc00 += c00;
                acc01 += c01;
                acc10 += c10;
                acc11 += c11;
            }

            C[(i+0)*N + (j+0)] = acc00 >> FRAC_BITS;
            C[(i+0)*N + (j+1)] = acc01 >> FRAC_BITS;
            C[(i+1)*N + (j+0)] = acc10 >> FRAC_BITS;
            C[(i+1)*N + (j+1)] = acc11 >> FRAC_BITS;
        }
    }
}

static int classify(const int32_t raw_x10[4], matmul_fn mul2x2)
{
    int i;
    static const int32_t min_x10[4] = {INPUT_MIN_X10_0, INPUT_MIN_X10_1,
                                        INPUT_MIN_X10_2, INPUT_MIN_X10_3};
    static const int32_t range_x10[4] = {INPUT_RANGE_X10_0, INPUT_RANGE_X10_1,
                                          INPUT_RANGE_X10_2, INPUT_RANGE_X10_3};

    int16_t x[4];
    for (i = 0; i < 4; i++) {
        int32_t norm = ((raw_x10[i] - min_x10[i]) * SCALE) / range_x10[i];
        if (norm < 0) norm = 0;
        if (norm > SCALE) norm = SCALE;
        x[i] = (int16_t)norm;
    }

    int16_t x_pad[2 * 4];
    for (i = 0; i < 4; i++) x_pad[i] = x[i];
    for (i = 4; i < 8; i++) x_pad[i] = 0;

    int32_t z1_pad[2 * 4];
    matmul_tiled(x_pad, w1, z1_pad, 2, 4, 4, mul2x2);

    int16_t a1_pad[2 * 4];
    for (i = 0; i < 4; i++) {
        int32_t val = z1_pad[i] + (int32_t)b1[i];
        a1_pad[i] = (int16_t)(val > 0 ? val : 0);
    }
    for (i = 4; i < 8; i++) a1_pad[i] = 0;

    int16_t w2_pad[4 * 4];
    for (i = 0; i < 4; i++) {
        w2_pad[i * 4 + 0] = w2[i * 3 + 0];
        w2_pad[i * 4 + 1] = w2[i * 3 + 1];
        w2_pad[i * 4 + 2] = w2[i * 3 + 2];
        w2_pad[i * 4 + 3] = 0;
    }

    int32_t z2_pad[2 * 4];
    matmul_tiled(a1_pad, w2_pad, z2_pad, 2, 4, 4, mul2x2);

    int32_t z2[3];
    for (i = 0; i < 3; i++)
        z2[i] = z2_pad[i] + (int32_t)b2[i];

    int best = 0;
    for (i = 1; i < 3; i++)
        if (z2[i] > z2[best])
            best = i;

    return best;
}

static int init_fpga(void)
{
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("open /dev/mem");
        return -1;
    }

    ml_regs = mmap(NULL, 0x100, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CSR_BASE);
    close(fd);

    if (ml_regs == MAP_FAILED) {
        perror("mmap");
        return -1;
    }

    reg_write(ML_A00, 3);
    reg_write(ML_A01, 0);
    reg_write(ML_A10, 0);
    reg_write(ML_A11, 3);
    reg_write(ML_B00, 2);
    reg_write(ML_B01, 0);
    reg_write(ML_B10, 0);
    reg_write(ML_B11, 2);
    int32_t c00 = reg_read(ML_C00);
    if (c00 != 6) {
        printf("FPGA sanity check failed: 3*2+0*0 = %d (expected 6)\n", c00);
        return -1;
    }

    return 0;
}

static uint64_t read_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void run_classification(const char *label, matmul_fn mul2x2, int show_results)
{
    int i, correct = 0;

    if (show_results)
        printf("--- %s: Classifying %d samples ---\n\n", label, NUM_TEST_SAMPLES);

    for (i = 0; i < NUM_TEST_SAMPLES; i++) {
        int pred = classify(test_inputs[i], mul2x2);
        int true_label = test_labels[i];
        int ok = (pred == true_label);
        correct += ok;

        if (show_results)
            printf("  [%d.%d, %d.%d, %d.%d, %d.%d] -> %-12s (true: %-12s) %s\n",
                   test_inputs[i][0] / 10, test_inputs[i][0] % 10,
                   test_inputs[i][1] / 10, test_inputs[i][1] % 10,
                   test_inputs[i][2] / 10, test_inputs[i][2] % 10,
                   test_inputs[i][3] / 10, test_inputs[i][3] % 10,
                   class_names[pred], class_names[true_label],
                   ok ? "OK" : "WRONG");
    }

    if (show_results)
        printf("\n  Accuracy: %d/%d (%d%%)\n", correct, NUM_TEST_SAMPLES,
               correct * 100 / NUM_TEST_SAMPLES);
}

static uint64_t benchmark(const char *label, matmul_fn mul2x2, int iterations)
{
    int iter, i;
    volatile int sink = 0;

    uint64_t start = read_ns();
    for (iter = 0; iter < iterations; iter++) {
        for (i = 0; i < NUM_TEST_SAMPLES; i++) {
            sink += classify(test_inputs[i], mul2x2);
        }
    }
    uint64_t end = read_ns();
    (void)sink;

    uint64_t total = end - start;
    uint64_t per_inference = total / ((uint64_t)iterations * NUM_TEST_SAMPLES);

    printf("  %-8s: %llu ns total, %llu ns/inference (%d iters x %d samples)\n",
           label, (unsigned long long)total, (unsigned long long)per_inference,
           iterations, NUM_TEST_SAMPLES);

    return per_inference;
}

int main(int argc, char *argv[])
{
    printf("=== Iris Flower Classification Demo ===\n");
    printf("Network: 4 -> 4 (ReLU) -> 3 (argmax)\n");
    printf("Fixed-point Q%d (scale=%d), pure integer inference\n\n", FRAC_BITS, SCALE);

    int fpga_ok = 0;
    int cpu_only = (argc > 1 && strcmp(argv[1], "--cpu") == 0);

    if (!cpu_only) {
        if (init_fpga() == 0) {
            fpga_ok = 1;
            printf("FPGA connected at 0x%08x\n\n", CSR_BASE);
        } else {
            printf("FPGA not available\n\n");
        }
    }

    if (fpga_ok) {
        run_classification("FPGA", matmul_2x2_fpga, 1);
        printf("\n");
    }
    run_classification("CPU", matmul_2x2_cpu, 1);
    printf("\n");

    printf("=== Performance Benchmark ===\n\n");

    int iters = 100;

    uint64_t cpu_ns = benchmark("CPU", matmul_2x2_cpu, iters);

    if (fpga_ok) {
        uint64_t fpga_ns = benchmark("FPGA", matmul_2x2_fpga, iters);
        printf("\n");

        if (fpga_ns > 0 && cpu_ns > 0) {

            if (fpga_ns < cpu_ns) {
                unsigned long r10 = (unsigned long)(cpu_ns * 10 / fpga_ns);
                printf("  FPGA is %lu.%lux faster than CPU\n", r10 / 10, r10 % 10);
            } else if (fpga_ns > cpu_ns) {
                unsigned long r10 = (unsigned long)(fpga_ns * 10 / cpu_ns);
                printf("  CPU is %lu.%lux faster (CSR I/O overhead dominates for tiny matrices)\n",
                       r10 / 10, r10 % 10);
                printf("  Note: FPGA advantage grows with matrix size (DMA would help)\n");
            } else {
                printf("  CPU and FPGA are comparable\n");
            }
        }
    }

    printf("\n=== Summary ===\n");
    printf("  Model: Iris classifier (4->4->3), trained on 120 samples\n");
    printf("  Weights: Q10 fixed-point, %zu bytes total\n",
           sizeof(w1) + sizeof(b1) + sizeof(w2) + sizeof(b2));
    printf("  Matmul: tiled 2x2 blocks, %s\n",
           fpga_ok ? "FPGA + CPU comparison" : "CPU only");
    printf("  All inference uses pure integer arithmetic (no FPU)\n");

    return 0;
}
