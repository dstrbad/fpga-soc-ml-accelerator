#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#define CSR_REGION_BASE  0xf0000000UL
#define CSR_REGION_SIZE  0x10000

#ifndef DMA_COPY_BASE
#define DMA_COPY_BASE    0xf0000800UL
#endif

#define REG_SRC     0x00
#define REG_DST     0x04
#define REG_NBYTES  0x08
#define REG_START   0x0c
#define REG_STATUS  0x10

static volatile uint32_t *csr;

static inline void     dma_wr(uint32_t off, uint32_t v) { csr[(DMA_COPY_BASE - CSR_REGION_BASE + off) / 4] = v; }
static inline uint32_t dma_rd(uint32_t off)             { return csr[(DMA_COPY_BASE - CSR_REGION_BASE + off) / 4]; }

static uint64_t virt_to_phys(void *vaddr)
{
    long page = sysconf(_SC_PAGESIZE);
    uintptr_t v = (uintptr_t)vaddr;
    uint64_t entry;
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) { perror("open pagemap"); return 0; }
    off_t off = (off_t)(v / page) * sizeof(uint64_t);
    ssize_t n = pread(fd, &entry, sizeof(entry), off);
    close(fd);
    if (n != sizeof(entry)) { perror("pread pagemap"); return 0; }
    if (!(entry & (1ULL << 63))) { fprintf(stderr, "page not present\n"); return 0; }
    uint64_t pfn = entry & ((1ULL << 55) - 1);
    return pfn * (uint64_t)page + (v % page);
}

int main(int argc, char *argv[])
{
    long page = sysconf(_SC_PAGESIZE);
    uint32_t nbytes = (argc > 1) ? (uint32_t)strtoul(argv[1], NULL, 0) : 1024;

    if (nbytes == 0 || (nbytes & 3) || nbytes > (uint32_t)page) {
        fprintf(stderr, "nbytes must be 4-byte aligned and <= page size (%ld)\n", page);
        return 1;
    }

    printf("=== Coherent DMA copy test ===\n");
    printf("dma_copy base : 0x%08lx   nbytes: %u\n\n", (unsigned long)DMA_COPY_BASE, nbytes);

    void *src = NULL, *dst = NULL;
    if (posix_memalign(&src, page, page) || posix_memalign(&dst, page, page)) {
        perror("posix_memalign"); return 1;
    }
    if (mlock(src, page) || mlock(dst, page)) { perror("mlock"); return 1; }

    uint32_t *s = (uint32_t *)src, *d = (uint32_t *)dst;
    uint32_t words = nbytes / 4;
    for (uint32_t i = 0; i < words; i++) s[i] = 0xA5A50000u | i;
    memset(dst, 0, nbytes);

    uint64_t src_phys = virt_to_phys(src);
    uint64_t dst_phys = virt_to_phys(dst);
    if (!src_phys || !dst_phys) { fprintf(stderr, "phys resolve failed\n"); return 1; }
    printf("src virt %p -> phys 0x%08llx\n", src, (unsigned long long)src_phys);
    printf("dst virt %p -> phys 0x%08llx\n\n", dst, (unsigned long long)dst_phys);

    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("open /dev/mem"); return 1; }
    csr = mmap(NULL, CSR_REGION_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CSR_REGION_BASE);
    if (csr == MAP_FAILED) { perror("mmap csr"); return 1; }

    dma_wr(REG_SRC,    (uint32_t)src_phys);
    dma_wr(REG_DST,    (uint32_t)dst_phys);
    dma_wr(REG_NBYTES, nbytes);
    dma_wr(REG_START,  1);

    uint32_t status = 0;
    long spins = 0, limit = 100000000;
    while (spins < limit) {
        status = dma_rd(REG_STATUS);
        if (status & 0x2) break;
        spins++;
    }
    printf("status=0x%08x after %ld spins (%s)\n", status, spins,
           (status & 0x2) ? "DONE" : "TIMEOUT");
    if (!(status & 0x2)) {
        fprintf(stderr, "DMA did not complete. Most likely there is NO dma_copy engine at\n"
                        "0x%08lx in this bitstream (the shipped SoC has dma_matmul there).\n"
                        "See the header of this file. Only with a DMACopyAccel bitstream would\n"
                        "this indicate a coherency/handshake bug.\n",
                        (unsigned long)DMA_COPY_BASE);
        return 2;
    }

    uint32_t errors = 0, first_bad = 0;
    for (uint32_t i = 0; i < words; i++) {
        if (d[i] != s[i]) {
            if (!errors) first_bad = i;
            errors++;
        }
    }

    if (errors == 0) {
        printf("\nRESULT: PASS - %u words copied, all match.\n", words);
        printf("Coherent DMA works: CPU's cached src reached the DMA, and the\n");
        printf("DMA's writes invalidated the CPU's stale cached dst.\n");
        return 0;
    }

    printf("\nRESULT: FAIL - %u/%u words wrong (first at index %u: got 0x%08x want 0x%08x)\n",
           errors, words, first_bad, d[first_bad], s[first_bad]);
    if (d[first_bad] == 0)
        printf("dst still reads 0 -> likely WRITE-side coherency miss (CPU sees stale cache).\n");
    return 3;
}
