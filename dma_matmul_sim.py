#!/usr/bin/env python3

from migen import *
from litex.soc.interconnect import wishbone
from dma_matmul_accel import DMAMatmulAccel

def matmul_ref(A, B, M, K, N):
    C = [0] * (M * N)
    for i in range(M):
        for j in range(N):
            s = 0
            for k in range(K):
                s += A[i * K + k] * B[k * N + j]
            C[i * N + j] = s & 0xFFFFFFFF
    return C

def run_case(M, K, N, max_dim=8, verbose=True):
    A_BYTE, B_BYTE, C_BYTE = 0x000, 0x400, 0x800
    A_W, B_W, C_W = A_BYTE // 4, B_BYTE // 4, C_BYTE // 4

    A = [((i * 7 + 1) % 13) for i in range(M * K)]
    B = [((i * 5 + 2) % 11) for i in range(K * N)]
    expected = matmul_ref(A, B, M, K, N)

    MEM_WORDS = 1024
    init = [0] * MEM_WORDS
    for t, v in enumerate(A):
        init[A_W + t] = v
    for t, v in enumerate(B):
        init[B_W + t] = v

    dut = DMAMatmulAccel(max_dim=max_dim)
    sram = wishbone.SRAM(MEM_WORDS * 4, init=init,
                         bus=wishbone.Interface(data_width=32, address_width=32, addressing="word"))
    arbiter = wishbone.Arbiter([dut.read_bus, dut.write_bus], sram.bus)
    dut.submodules.sram = sram
    dut.submodules.arbiter = arbiter

    result = {}

    def tb():
        yield from dut._a_addr.write(A_BYTE)
        yield from dut._b_addr.write(B_BYTE)
        yield from dut._c_addr.write(C_BYTE)
        yield from dut._m.write(M)
        yield from dut._k.write(K)
        yield from dut._n.write(N)
        yield from dut._start.write(1)

        done = False
        for _ in range(20000):
            yield
            if (yield dut._status.status) & 0x2:
                done = True
                break
        result["done"] = done

        memc, sramc, mema, memb = [], [], [], []
        for t in range(M * N):
            memc.append((yield dut.mem_c[t]))
        for t in range(M * N):
            sramc.append((yield sram.mem[C_W + t]))
        for t in range(M * K):
            mema.append((yield dut.mem_a[t]))
        for t in range(K * N):
            memb.append((yield dut.mem_b[t]))
        result["memc"] = memc
        result["sramc"] = sramc
        result["mema"] = mema
        result["memb"] = memb

    run_simulation(dut, tb())

    ok_memc = result["memc"] == expected
    ok_sram = result["sramc"] == expected
    ok = result["done"] and ok_memc and ok_sram
    if verbose:
        tag = f"{M}x{K} * {K}x{N}"
        print(f"[{ 'PASS' if ok else 'FAIL'}] {tag:14s} done={result['done']} "
              f"compute={'ok' if ok_memc else 'BAD'} dma_store={'ok' if ok_sram else 'BAD'}")
        if not ok:
            print("   A in    :", A, " mem_a:", result["mema"])
            print("   B in    :", B, " mem_b:", result["memb"])
            print("   expected:", expected)
            print("   mem_c   :", result["memc"])
            print("   sram C  :", result["sramc"])
    return ok

if __name__ == "__main__":
    cases = [(2, 3, 4), (4, 4, 4), (1, 1, 1), (3, 5, 2), (8, 8, 8)]
    allok = True
    for (M, K, N) in cases:
        allok &= run_case(M, K, N, max_dim=8)
    print("\nALL PASS" if allok else "\nSOME FAILED")
