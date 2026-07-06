#!/usr/bin/env python3

import os
import sys
import json
import shutil
import argparse
import subprocess

from migen import *

from litex.soc.cores.cpu.vexriscv_smp import VexRiscvSMP
from litex.soc.integration.builder import Builder
from litex.tools.litex_json2dts_linux import generate_dts

from litex_boards.targets.radiona_ulx3s import BaseSoC

from ml_accelerator_csr_only import CSROnlyMLAccel
from dma_matmul_accel import DMAMatmulAccel

VexRiscvSMP.wishbone_memory = True
VexRiscvSMP.cpu_count = 1
VexRiscvSMP.coherent_dma = True
VexRiscvSMP.with_fpu = False
VexRiscvSMP.with_rvc = False

BOARD_NAME     = "ulx3s"
DEVICE         = "LFE5U-85F"
SYS_CLK_FREQ   = int(50e6)
UART_BAUDRATE  = 115200

def build_soc(args):
    cpu_parser = argparse.ArgumentParser()
    VexRiscvSMP.args_fill(cpu_parser)
    mock_args = cpu_parser.parse_args(['--cpu-count', '1', '--with-wishbone-memory', '--hardware-breakpoints', '0', '--with-coherent-dma'])
    VexRiscvSMP.args_read(mock_args)
    VexRiscvSMP.coherent_dma = True

    soc = BaseSoC(
        device              = DEVICE,
        revision            = "2.0",
        toolchain           = "trellis",
        sys_clk_freq        = SYS_CLK_FREQ,
        sdram_module_cls    = "MT48LC16M16",
        sdram_rate          = "1:1",
        cpu_type            = "vexriscv_smp",
        cpu_variant         = "linux",
        integrated_rom_size  = 0x10000,
        integrated_sram_size = 0x1800,
        l2_size              = 2048,
        uart_baudrate       = UART_BAUDRATE,
        with_led_chaser     = True,
    )

    soc.add_spi_sdcard()

    soc.submodules.ml_accel = CSROnlyMLAccel()
    soc.add_csr("ml_accel")
    print("Added ML accelerator: CSR-only matrix multiplier")
    print("Resource usage: minimal (combinatorial logic only)")
    print("2x2 matrix multiplication via CSR registers")

    soc.submodules.dma_matmul = DMAMatmulAccel(max_dim=64)
    soc.add_csr("dma_matmul")
    soc.dma_bus.add_master(name="dma_matmul_read",  master=soc.dma_matmul.read_bus)
    soc.dma_bus.add_master(name="dma_matmul_write", master=soc.dma_matmul.write_bus)
    print("Added DMA matmul accelerator (max 64x64) on coherent dma_bus")

    build_dir = os.path.join("build", BOARD_NAME)
    builder = Builder(soc,
        output_dir   = build_dir,
        bios_console = "full",
        csr_json     = os.path.join(build_dir, "csr.json"),
        csr_csv      = os.path.join(build_dir, "csr.csv"),
    )
    builder.build(run=args.build, build_name=BOARD_NAME)

    generate_dts_dtb(build_dir)

    if args.load:
        print("WARNING: --load uses openFPGALoader/.svf, which is unreliable on "
              "the ULX3S (see README). Prefer: make load-flash")
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram", ext=".svf"))

    return soc, builder

def generate_dts_dtb(build_dir):
    json_path = os.path.join(build_dir, "csr.json")
    dts_path  = os.path.join(build_dir, f"{BOARD_NAME}.dts")
    dtb_path  = os.path.join(build_dir, f"{BOARD_NAME}.dtb")
    images_dir = "images"

    if not os.path.exists(json_path):
        print(f"Warning: {json_path} not found, skipping DTS/DTB generation.")
        return

    with open(json_path) as f:
        dts_content = generate_dts(json.load(f), polling=False)

    memory_node_32mb = "reg = <0x40000000 0x2000000>"
    if memory_node_32mb not in dts_content:
        raise RuntimeError(
            "DTS memory node not found for the 32MB->31MB patch; "
            "generate_dts output format changed? Fix the pattern in build_soc.py.")
    dts_content = dts_content.replace(
        memory_node_32mb,
        "reg = <0x40000000 0x1f00000>")

    ml_accel_node = """
        ml_accel0: ml-accelerator@f0000000 {
            compatible = "litex,ml-accelerator";
            reg = <0xf0000000 0x100>;
            status = "okay";
        };
"""

    soc_start = dts_content.find("soc {")
    if soc_start != -1:
        brace_count = 0
        pos = soc_start + len("soc {")
        while pos < len(dts_content):
            if dts_content[pos] == '{':
                brace_count += 1
            elif dts_content[pos] == '}':
                if brace_count == 0:
                    soc_end = pos
                    break
                brace_count -= 1
            pos += 1
        else:
            soc_end = dts_content.rfind("};")

        dts_content = dts_content[:soc_end] + ml_accel_node + dts_content[soc_end:]
        print("Added ml-accelerator device tree node")
    else:
        print("Warning: no 'soc {' block found in DTS; ml-accelerator node NOT added")

    with open(dts_path, "w") as f:
        f.write(dts_content)
    print(f"Generated: {dts_path}")

    subprocess.check_call(f"dtc -O dtb -o {dtb_path} {dts_path}", shell=True)
    print(f"Compiled:  {dtb_path}")

    os.makedirs(images_dir, exist_ok=True)
    dtb_out = os.path.join(images_dir, "rv32.dtb")
    shutil.copyfile(dtb_path, dtb_out)
    print(f"Copied:    {dtb_out}")

def main():
    parser = argparse.ArgumentParser(description="Build minimal Linux SoC for ULX3S 85F")
    parser.add_argument("--build", action="store_true", help="Build the FPGA bitstream")
    parser.add_argument("--load",  action="store_true",
                        help="Volatile SRAM load via openFPGALoader/.svf - unreliable "
                             "on ULX3S, prefer `make load-flash` (fujprog + .bit)")
    args = parser.parse_args()

    if not args.build and not args.load:
        print("Nothing to do. Use --build and/or --load.")
        parser.print_help()
        sys.exit(1)

    build_soc(args)

if __name__ == "__main__":
    main()
