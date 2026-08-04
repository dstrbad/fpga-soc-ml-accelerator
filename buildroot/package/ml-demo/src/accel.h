#ifndef ACCEL_H
#define ACCEL_H

#include <stdint.h>
#include "accel_regs.h"

uint64_t now_ns(void);
int accel_open(void);
void *accel_map_scratch(void);
void mm_wr(uint32_t off, uint32_t v);
uint32_t mm_rd(uint32_t off);
int accel_gemm(uint64_t a_phys, uint64_t b_phys, uint64_t c_phys,
               int m, int k, int n);

#endif
