#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <string.h>

#define ML_ACCEL_BASE 0xf0000000
#define PAGE_SIZE 4096
#define NUM_ITERATIONS 1000

#define A00 0x00
#define A01 0x04
#define A10 0x08
#define A11 0x0C
#define B00 0x10
#define B01 0x14
#define B10 0x18
#define B11 0x1C
#define C00 0x20
#define C01 0x24
#define C10 0x28
#define C11 0x2C

volatile uint32_t *ml_accel = NULL;

int init_ml_accel() {
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("Cannot open /dev/mem");
        return -1;
    }

    ml_accel = mmap(NULL, PAGE_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                    fd, ML_ACCEL_BASE);
    if (ml_accel == MAP_FAILED) {
        perror("mmap failed");
        close(fd);
        return -1;
    }

    close(fd);
    return 0;
}

void cpu_matrix_multiply_2x2(int a[2][2], int b[2][2], int c[2][2]) {
    c[0][0] = a[0][0] * b[0][0] + a[0][1] * b[1][0];
    c[0][1] = a[0][0] * b[0][1] + a[0][1] * b[1][1];
    c[1][0] = a[1][0] * b[0][0] + a[1][1] * b[1][0];
    c[1][1] = a[1][0] * b[0][1] + a[1][1] * b[1][1];
}

void fpga_matrix_multiply_2x2(int a[2][2], int b[2][2], int c[2][2]) {

    ml_accel[A00/4] = a[0][0];  ml_accel[A01/4] = a[0][1];
    ml_accel[A10/4] = a[1][0];  ml_accel[A11/4] = a[1][1];

    ml_accel[B00/4] = b[0][0];  ml_accel[B01/4] = b[0][1];
    ml_accel[B10/4] = b[1][0];  ml_accel[B11/4] = b[1][1];

    c[0][0] = ml_accel[C00/4];  c[0][1] = ml_accel[C01/4];
    c[1][0] = ml_accel[C10/4];  c[1][1] = ml_accel[C11/4];
}

long long get_time_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int verify_results(int cpu_result[2][2], int fpga_result[2][2]) {
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (cpu_result[i][j] != fpga_result[i][j]) {
                printf("Mismatch at [%d,%d]: CPU=%d, FPGA=%d\n",
                       i, j, cpu_result[i][j], fpga_result[i][j]);
                return 0;
            }
        }
    }
    return 1;
}

int main() {
    printf("=== CPU vs FPGA Matrix Multiplication Benchmark ===\n\n");

    if (init_ml_accel() != 0) {
        printf("Failed to initialize ML accelerator\n");
        return 1;
    }
    printf("ML accelerator initialized\n\n");

    int a[2][2] = {{1, 2}, {3, 4}};
    int b[2][2] = {{5, 6}, {7, 8}};
    int cpu_result[2][2], fpga_result[2][2];

    printf("Test matrices:\n");
    printf("A = [[%d,%d],[%d,%d]]\n", a[0][0], a[0][1], a[1][0], a[1][1]);
    printf("B = [[%d,%d],[%d,%d]]\n", b[0][0], b[0][1], b[1][0], b[1][1]);
    printf("Expected C = [[19,22],[43,50]]\n\n");

    printf("=== Single Operation Test ===\n");

    long long cpu_start = get_time_ns();
    cpu_matrix_multiply_2x2(a, b, cpu_result);
    long long cpu_end = get_time_ns();

    long long fpga_start = get_time_ns();
    fpga_matrix_multiply_2x2(a, b, fpga_result);
    long long fpga_end = get_time_ns();

    printf("CPU result:  [[%d,%d],[%d,%d]]\n",
           cpu_result[0][0], cpu_result[0][1], cpu_result[1][0], cpu_result[1][1]);
    printf("FPGA result: [[%d,%d],[%d,%d]]\n",
           fpga_result[0][0], fpga_result[0][1], fpga_result[1][0], fpga_result[1][1]);

    if (verify_results(cpu_result, fpga_result)) {
        printf("Results match\n\n");
    } else {
        printf("Results do not match\n\n");
        return 1;
    }

    long long cpu_time_ns = cpu_end - cpu_start;
    long long fpga_time_ns = fpga_end - fpga_start;

    printf("Single operation timing:\n");
    printf("CPU:  %lld ns (%0.3f us)\n", cpu_time_ns, cpu_time_ns / 1000.0);
    printf("FPGA: %lld ns (%0.3f us)\n", fpga_time_ns, fpga_time_ns / 1000.0);

    if (fpga_time_ns < cpu_time_ns) {
        double speedup = (double)cpu_time_ns / fpga_time_ns;
        printf("FPGA is %.2fx faster\n\n", speedup);
    } else if (cpu_time_ns < fpga_time_ns) {
        double slowdown = (double)fpga_time_ns / cpu_time_ns;
        printf("CPU is %.2fx faster (overhead dominates)\n\n", slowdown);
    } else {
        printf("Equal performance\n\n");
    }

    printf("=== Batch Test (%d iterations) ===\n", NUM_ITERATIONS);

    volatile int sink = 0;
    long long cpu_batch_start = get_time_ns();
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        cpu_matrix_multiply_2x2(a, b, cpu_result);
        sink += cpu_result[0][0];
    }
    long long cpu_batch_end = get_time_ns();
    (void)sink;

    long long fpga_batch_start = get_time_ns();
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        fpga_matrix_multiply_2x2(a, b, fpga_result);
    }
    long long fpga_batch_end = get_time_ns();

    long long cpu_batch_time = cpu_batch_end - cpu_batch_start;
    long long fpga_batch_time = fpga_batch_end - fpga_batch_start;

    printf("Batch timing (%d operations):\n", NUM_ITERATIONS);
    printf("CPU total:  %lld ns (%0.3f ms)\n", cpu_batch_time, cpu_batch_time / 1000000.0);
    printf("FPGA total: %lld ns (%0.3f ms)\n", fpga_batch_time, fpga_batch_time / 1000000.0);

    double cpu_per_op = (double)cpu_batch_time / NUM_ITERATIONS;
    double fpga_per_op = (double)fpga_batch_time / NUM_ITERATIONS;

    printf("CPU per operation:  %0.1f ns\n", cpu_per_op);
    printf("FPGA per operation: %0.1f ns\n", fpga_per_op);

    if (fpga_per_op < cpu_per_op) {
        double batch_speedup = cpu_per_op / fpga_per_op;
        printf("FPGA achieves %.2fx speedup in batch mode\n", batch_speedup);
    } else {
        double batch_slowdown = fpga_per_op / cpu_per_op;
        printf("CPU is %.2fx faster (memory access overhead)\n", batch_slowdown);
    }

    printf("\n=== Performance Analysis ===\n");
    printf("Matrix computation: 2x2 = 8 multiplications + 4 additions\n");
    printf("FPGA advantage: 0-cycle computation (combinatorial logic)\n");
    printf("FPGA overhead: CSR register access via memory mapping\n");
    printf("Optimal use case: Large batches or larger matrices\n");

    printf("\nBenchmark complete\n");
    return 0;
}
