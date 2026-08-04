#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>

#include "accel.h"

static uint64_t virt_to_phys(void *vaddr)
{
    long page = sysconf(_SC_PAGESIZE);
    uintptr_t v = (uintptr_t)vaddr;
    uint64_t entry;
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) return 0;
    off_t off = (off_t)(v / page) * sizeof(uint64_t);
    ssize_t n = pread(fd, &entry, sizeof(entry), off);
    close(fd);
    if (n != sizeof(entry) || !(entry & (1ULL << 63))) return 0;
    return (entry & ((1ULL << 55) - 1)) * (uint64_t)page + (v % page);
}

static void *alloc_dma_buf(long page)
{
    void *p = NULL;
    if (posix_memalign(&p, page, page) || mlock(p, page)) return NULL;
    return p;
}

static void cpu_matmul(const int32_t *A, const int32_t *B, int32_t *C, int N)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int32_t s = 0;
            for (int k = 0; k < N; k++)
                s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

int main(void)
{
    long page = sysconf(_SC_PAGESIZE);
    int sizes[] = {4, 8, 16, 32};

    if (accel_open() != 0) { perror("accel_open"); return 1; }

    int32_t *A = alloc_dma_buf(page), *B = alloc_dma_buf(page);
    int32_t *Cf = alloc_dma_buf(page), *Cc = malloc(page);
    if (!A || !B || !Cf || !Cc) { fprintf(stderr, "alloc failed\n"); return 1; }

    uint64_t ap = virt_to_phys(A), bp = virt_to_phys(B), cp = virt_to_phys(Cf);
    if (!ap || !bp || !cp) { fprintf(stderr, "phys resolve failed (need root)\n"); return 1; }

    printf("=== DMA matmul accelerator vs CPU ===\n");
    printf("dma_matmul base: 0x%08lx\n\n", (unsigned long)DMA_MATMUL_BASE);
    printf("  N    CPU (us)   FPGA (us)   result   speedup\n");
    printf("  ---  ---------  ----------  -------  -------\n");

    for (unsigned s = 0; s < sizeof(sizes)/sizeof(sizes[0]); s++) {
        int N = sizes[s];
        for (int t = 0; t < N * N; t++) { A[t] = t % 7; B[t] = (t * 3 + 1) % 5; }
        memset(Cf, 0, N * N * sizeof(int32_t));

        uint64_t t0 = now_ns();
        cpu_matmul(A, B, Cc, N);
        uint64_t t1 = now_ns();
        int rc = accel_gemm(ap, bp, cp, N, N, N);
        uint64_t t2 = now_ns();

        double cpu_us  = (t1 - t0) / 1000.0;
        double fpga_us = (t2 - t1) / 1000.0;
        const char *res = rc ? "TIMEOUT" : (memcmp(Cf, Cc, N * N * sizeof(int32_t)) == 0 ? "match" : "MISMATCH");

        printf("  %-3d  %9.1f  %10.1f  %-7s", N, cpu_us, fpga_us, res);
        if (!rc && fpga_us > 0)
            printf("  %.2fx\n", cpu_us / fpga_us);
        else
            printf("\n");
    }

    printf("\n(FPGA fetches A,B from and writes C to the CPU's cached buffers via\n");
    printf(" the coherent dma_bus; the CPU only writes 7 registers per matmul.)\n");
    return 0;
}
