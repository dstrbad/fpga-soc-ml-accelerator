#!/usr/bin/env python3

from migen import *

from litex.gen import LiteXModule
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.csr import AutoCSR, CSRStorage, CSRStatus
from litex.soc.cores.dma import WishboneDMAReader, WishboneDMAWriter

class DMAMatmulAccel(LiteXModule, AutoCSR):
    autocsr_exclude = {"mem_a", "mem_b", "mem_c"}

    def __init__(self, max_dim=64):
        self.max_dim = max_dim
        depth = max_dim * max_dim
        aw    = bits_for(depth - 1)
        dw    = bits_for(max_dim)

        self._a_addr = CSRStorage(32, description="A base byte address")
        self._b_addr = CSRStorage(32, description="B base byte address")
        self._c_addr = CSRStorage(32, description="C base byte address")
        self._m      = CSRStorage(16, description="M (rows A / rows C)")
        self._k      = CSRStorage(16, description="K (cols A / rows B)")
        self._n      = CSRStorage(16, description="N (cols B / cols C)")
        self._start  = CSRStorage(32, description="write to start")
        self._status = CSRStatus(32,  description="bit0=busy, bit1=done")

        self.read_bus  = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.write_bus = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.reader = WishboneDMAReader(self.read_bus, endianness="big")
        self.writer = WishboneDMAWriter(self.write_bus, endianness="big")
        self.reader.add_ctrl()

        self.mem_a = Memory(32, depth)
        self.mem_b = Memory(32, depth)
        self.mem_c = Memory(32, depth)
        a_wr = self.mem_a.get_port(write_capable=True)
        a_rd = self.mem_a.get_port()
        b_wr = self.mem_b.get_port(write_capable=True)
        b_rd = self.mem_b.get_port()
        c_wr = self.mem_c.get_port(write_capable=True)
        c_rd = self.mem_c.get_port()
        self.specials += [self.mem_a, self.mem_b, self.mem_c,
                          a_wr, a_rd, b_wr, b_rd, c_wr, c_rd]

        M = Signal(16); K = Signal(16); N = Signal(16)
        mk = Signal(32); kn = Signal(32); mn = Signal(32)
        cnt = Signal(aw + 1)

        i = Signal(dw); j = Signal(dw); k = Signal(dw)
        a_row = Signal(aw)
        a_idx = Signal(aw)
        b_idx = Signal(aw)
        c_idx = Signal(aw)
        acc   = Signal(32)

        busy = Signal(); done = Signal()
        self.comb += self._status.status.eq(Cat(busy, done))

        self.comb += [a_rd.adr.eq(a_idx), b_rd.adr.eq(b_idx)]

        self.submodules.fsm = fsm = FSM(reset_state="IDLE")

        fsm.act("IDLE",
            If(self._start.re,
                NextValue(M, self._m.storage),
                NextValue(K, self._k.storage),
                NextValue(N, self._n.storage),
                NextValue(done, 0),
                NextState("SETUP"),
            )
        )
        fsm.act("SETUP",
            busy.eq(1),
            NextValue(mk, M * K),
            NextValue(kn, K * N),
            NextValue(mn, M * N),
            NextValue(cnt, 0),
            NextState("LOAD_A"),
        )

        fsm.act("LOAD_A",
            busy.eq(1),
            self.reader.base.eq(self._a_addr.storage),
            self.reader.length.eq(mk << 2),
            self.reader.enable.eq(1),
            self.reader.source.ready.eq(1),
            a_wr.adr.eq(cnt),
            a_wr.dat_w.eq(self.reader.source.data),
            a_wr.we.eq(self.reader.source.valid),
            If(self.reader.source.valid,
                NextValue(cnt, cnt + 1),
                If(cnt == (mk - 1),
                    NextValue(cnt, 0),
                    NextState("LOAD_RST"),
                )
            )
        )
        fsm.act("LOAD_RST",
            busy.eq(1),
            NextState("LOAD_B"),
        )
        fsm.act("LOAD_B",
            busy.eq(1),
            self.reader.base.eq(self._b_addr.storage),
            self.reader.length.eq(kn << 2),
            self.reader.enable.eq(1),
            self.reader.source.ready.eq(1),
            b_wr.adr.eq(cnt),
            b_wr.dat_w.eq(self.reader.source.data),
            b_wr.we.eq(self.reader.source.valid),
            If(self.reader.source.valid,
                NextValue(cnt, cnt + 1),
                If(cnt == (kn - 1),
                    NextValue(i, 0), NextValue(j, 0),
                    NextValue(a_row, 0), NextValue(c_idx, 0),
                    NextState("MM_START"),
                )
            )
        )

        fsm.act("MM_START",
            busy.eq(1),
            NextValue(acc, 0),
            NextValue(k, 0),
            NextValue(a_idx, a_row),
            NextValue(b_idx, j),
            NextState("MM_ISSUE"),
        )
        fsm.act("MM_ISSUE",
            busy.eq(1),
            NextState("MM_MAC"),
        )
        fsm.act("MM_MAC",
            busy.eq(1),
            NextValue(acc, acc + a_rd.dat_r * b_rd.dat_r),
            If(k == (K - 1),
                NextState("MM_WRITE"),
            ).Else(
                NextValue(k, k + 1),
                NextValue(a_idx, a_idx + 1),
                NextValue(b_idx, b_idx + N),
                NextState("MM_ISSUE"),
            )
        )
        fsm.act("MM_WRITE",
            busy.eq(1),
            c_wr.adr.eq(c_idx),
            c_wr.dat_w.eq(acc),
            c_wr.we.eq(1),
            NextValue(c_idx, c_idx + 1),
            If(j == (N - 1),
                NextValue(j, 0),
                If(i == (M - 1),
                    NextValue(cnt, 0),
                    NextState("STORE_ADDR"),
                ).Else(
                    NextValue(i, i + 1),
                    NextValue(a_row, a_row + K),
                    NextState("MM_START"),
                )
            ).Else(
                NextValue(j, j + 1),
                NextState("MM_START"),
            )
        )

        c_addr_word = Signal(30)
        self.comb += c_addr_word.eq(self._c_addr.storage[2:])
        self.comb += c_rd.adr.eq(cnt)
        fsm.act("STORE_ADDR",
            busy.eq(1),
            NextState("STORE_DATA"),
        )
        fsm.act("STORE_DATA",
            busy.eq(1),
            self.writer.sink.valid.eq(1),
            self.writer.sink.address.eq(c_addr_word + cnt),
            self.writer.sink.data.eq(c_rd.dat_r),
            If(self.writer.sink.ready,
                NextValue(cnt, cnt + 1),
                If(cnt == (mn - 1),
                    NextState("FINISH"),
                ).Else(
                    NextState("STORE_ADDR"),
                )
            )
        )
        fsm.act("FINISH",
            NextValue(done, 1),
            NextState("IDLE"),
        )

if __name__ == "__main__":
    dut = DMAMatmulAccel()
    print(f"DMA matmul accelerator (max {dut.max_dim}x{dut.max_dim}, coherent dma_bus)")
