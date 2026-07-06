#!/usr/bin/env python3

from migen import *
from litex.soc.interconnect.csr import *

class CSROnlyMLAccel(Module, AutoCSR):

    def __init__(self):
        self._a00 = CSRStorage(32, description="Matrix A[0,0]")
        self._a01 = CSRStorage(32, description="Matrix A[0,1]")
        self._a10 = CSRStorage(32, description="Matrix A[1,0]")
        self._a11 = CSRStorage(32, description="Matrix A[1,1]")

        self._b00 = CSRStorage(32, description="Matrix B[0,0]")
        self._b01 = CSRStorage(32, description="Matrix B[0,1]")
        self._b10 = CSRStorage(32, description="Matrix B[1,0]")
        self._b11 = CSRStorage(32, description="Matrix B[1,1]")

        self._c00 = CSRStatus(32, description="Result C[0,0]")
        self._c01 = CSRStatus(32, description="Result C[0,1]")
        self._c10 = CSRStatus(32, description="Result C[1,0]")
        self._c11 = CSRStatus(32, description="Result C[1,1]")

        self._control = CSRStorage(32, description="Control: [0]=compute (vestigial, see below)")
        self._status = CSRStatus(32, description="Status: [0]=busy, [1]=done (vestigial, see below)")

        busy = Signal()
        done = Signal()

        self.sync += [
            If(self._control.storage[0] & ~busy,
                busy.eq(1),
                done.eq(0)
            ).Elif(busy,
                busy.eq(0),
                done.eq(1)
            )
        ]

        self.comb += [
            self._c00.status.eq((self._a00.storage * self._b00.storage +
                                self._a01.storage * self._b10.storage)[:32]),
            self._c01.status.eq((self._a00.storage * self._b01.storage +
                                self._a01.storage * self._b11.storage)[:32]),
            self._c10.status.eq((self._a10.storage * self._b00.storage +
                                self._a11.storage * self._b10.storage)[:32]),
            self._c11.status.eq((self._a10.storage * self._b01.storage +
                                self._a11.storage * self._b11.storage)[:32]),

            self._status.status.eq(Cat(busy, done))
        ]

if __name__ == "__main__":
    dut = CSROnlyMLAccel()
    print("CSR-only ML accelerator")
    print("2x2 matrix multiplication via registers")