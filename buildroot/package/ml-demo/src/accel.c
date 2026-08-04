#include "accel.h"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

#define ACCEL_TIMEOUT_NS 2000000000ULL

static volatile uint32_t *csr;
static int devmem_fd = -1;

uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

int accel_open(void)
{
    if (csr)
        return 0;
    devmem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (devmem_fd < 0)
        return -1;
    csr = mmap(NULL, CSR_REGION_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
               devmem_fd, CSR_REGION_BASE);
    if (csr == MAP_FAILED) {
        csr = NULL;
        close(devmem_fd);
        devmem_fd = -1;
        return -1;
    }
    return 0;
}

void *accel_map_scratch(void)
{
    void *p;
    if (accel_open() != 0)
        return NULL;
    p = mmap(NULL, ACCEL_SCRATCH_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
             devmem_fd, ACCEL_SCRATCH_BASE);
    return p == MAP_FAILED ? NULL : p;
}

void mm_wr(uint32_t off, uint32_t v)
{
    csr[(DMA_MATMUL_BASE - CSR_REGION_BASE + off) / 4] = v;
}

uint32_t mm_rd(uint32_t off)
{
    return csr[(DMA_MATMUL_BASE - CSR_REGION_BASE + off) / 4];
}

int accel_gemm(uint64_t a_phys, uint64_t b_phys, uint64_t c_phys,
               int m, int k, int n)
{
    uint64_t t0;
    unsigned spin;

    mm_wr(DMA_MATMUL_REG_A_ADDR, (uint32_t)a_phys);
    mm_wr(DMA_MATMUL_REG_B_ADDR, (uint32_t)b_phys);
    mm_wr(DMA_MATMUL_REG_C_ADDR, (uint32_t)c_phys);
    mm_wr(DMA_MATMUL_REG_M, (uint32_t)m);
    mm_wr(DMA_MATMUL_REG_K, (uint32_t)k);
    mm_wr(DMA_MATMUL_REG_N, (uint32_t)n);
    __asm__ volatile("fence w,o" ::: "memory");
    mm_wr(DMA_MATMUL_REG_START, 1);

    t0 = 0;
    for (spin = 0;; spin++) {
        if (mm_rd(DMA_MATMUL_REG_STATUS) & DMA_MATMUL_STATUS_DONE)
            break;
        if ((spin & 0xfff) == 0xfff) {
            if (t0 == 0)
                t0 = now_ns();
            else if (now_ns() - t0 > ACCEL_TIMEOUT_NS)
                return -1;
        }
    }
    __asm__ volatile("fence i,r" ::: "memory");
    return 0;
}
