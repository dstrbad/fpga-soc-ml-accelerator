#!/usr/bin/env python3

from migen import *

from litex.gen import LiteXModule
from litex.soc.interconnect import wishbone
from litex.soc.interconnect.csr import AutoCSR, CSRStorage, CSRStatus
from litex.soc.cores.dma import WishboneDMAReader, WishboneDMAWriter

class DMACopyAccel(LiteXModule, AutoCSR):
    def __init__(self):
        self.read_bus  = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.write_bus = wishbone.Interface(data_width=32, address_width=32, addressing="word")

        self.reader = WishboneDMAReader(self.read_bus)
        self.writer = WishboneDMAWriter(self.write_bus)
        self.reader.add_ctrl()
        self.writer.add_ctrl()

        self.comb += self.reader.source.connect(self.writer.sink)

        self._src    = CSRStorage(32, description="Source byte address")
        self._dst    = CSRStorage(32, description="Destination byte address")
        self._nbytes = CSRStorage(32, description="Length in bytes (multiple of 4)")
        self._start  = CSRStorage(32, description="Write to start the copy")
        self._status = CSRStatus(32,  description="bit0=busy, bit1=done(latched)")

        running = Signal()
        done    = Signal()

        self.sync += [
            If(self._start.re,
                running.eq(1),
                done.eq(0),
            ).Elif(running & self.writer.done,
                running.eq(0),
                done.eq(1),
            ),
        ]

        self.comb += [
            self.reader.base.eq(self._src.storage),
            self.reader.length.eq(self._nbytes.storage),
            self.reader.enable.eq(running),
            self.writer.base.eq(self._dst.storage),
            self.writer.length.eq(self._nbytes.storage),
            self.writer.enable.eq(running),
            self._status.status.eq(Cat(running, done)),
        ]

if __name__ == "__main__":
    dut = DMACopyAccel()
    print("DMA copy accelerator (coherent dma_bus, ack-correct WishboneDMA*)")
