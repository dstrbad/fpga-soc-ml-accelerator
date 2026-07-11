# Linux on FPGA with Neural Network Hardware Accelerator(s)

This project builds a complete computer inside an FPGA chip, boots Linux on it,
and runs neural networks whose matrix multiplications execute in custom FPGA
hardware. Everything is reproducible from this directory.

| | |
|---|---|
| **Board** | Radiona ULX3S rev 2.0 (Lattice ECP5 LFE5U-85F) |
| **CPU** | VexRiscv-SMP, RV32IMA + MMU, 1 core @ 50 MHz, synthesized in the FPGA |
| **OS** | Linux 6.9 + BusyBox (musl libc), booted from SD card |
| **Accelerators** | CSR-only 2×2 matmul (`0xf0000000`) + cache-coherent DMA GEMM up to 64×64 (`0xf0000800`) |
| **Demos** | Iris classifier (100 % accuracy); 8×8 digit classifier (98.4 %, FPGA ≡ CPU predictions); GEMM benchmarks (up to ~6.8× vs soft CPU at 32×32, growing with size) |

Everything in this directory is project-original code. **Third-party components
(LiteX, Buildroot, kernel, toolchains) are not vendored**, they are downloaded
at pinned versions; see [THIRD_PARTY.md](THIRD_PARTY.md) for the full manifest
and exact commits.

## Project Structure

```
working-project/
  Makefile                    # Build orchestration (litex-setup, soc, linux, sdcard, verify-host)
  setup.sh                    # Environment setup (PYTHONPATH, tool checks) — `source setup.sh`
  boot.json                   # File -> load-address map read by the LiteX BIOS at boot

  # Gateware (FPGA hardware, described in Python/Migen)
  build_soc.py                # SoC definition: CPU + RAM + UART + SD + both accelerators + DTS generation
  ml_accelerator_csr_only.py  # Accelerator 1: CSR-only combinatorial 2x2 matrix multiplier
  dma_matmul_accel.py         # Accelerator 2: coherent-DMA integer GEMM (up to 64x64, BRAM-buffered)
  dma_copy_accel.py           # Stage-0 coherency proof (HISTORICAL — not in the current SoC)
  dma_matmul_sim.py           # Migen testbench: verify dma_matmul in simulation before any FPGA build

  buildroot/                  # OUR Buildroot external tree (NOT Buildroot itself — see THIRD_PARTY.md)
    configs/ulx3s_vexriscv_defconfig   # rv32ima + musl + Linux 6.9 + OpenSBI configuration
    board/ulx3s/              # kernel config, busybox fragment, rootfs overlay, post-image hook
    patches/                  # Linux 6.9 LiteX driver patches (20) + OpenSBI patches (2)
    package/ml-demo/          # Buildroot package: all on-target demos
      src/                    # CANONICAL location of the target C sources:
                              #   iris_demo.c, digits_demo.c, neural_network_demo.c,
                              #   matmul_bench.c, tiled_gemm.{h,c}, tiled_gemm_bench.c,
                              #   dma_copy_test.c, timing_benchmark.c, *_weights.h

  training/                   # Host-side model training (optional; weights are checked in)
    train_iris.py             #   4->4->3 iris MLP -> Q10 fixed-point -> iris_weights.h
    train_digits.py           #   64->64->10 digits MLP (sklearn) -> quantized -> digits_weights.h
    iris_explain.py           #   presentation/visualization helper
    gen_digit_tikz.py         #   TikZ digit figures for the LaTeX docs

  host-tests/                 # Host-side verification (no board needed) — `make verify-host`
    tiled_gemm_test.c         #   bit-exact tiled-GEMM check vs naive reference (EMU microkernel)

  prebuilt/                   # The exact binaries proven on hardware 2026-05-20:
    ulx3s.bit                 #   FPGA bitstream (flash with fujprog)
    Image, rootfs.cpio,       #   Linux kernel + root filesystem with all demos
    opensbi.bin, rv32.dtb,    #   bootloader + device tree (31 MB memory node!)
    boot.json                 #   -> copy all five non-bitstream files to the SD card

  # Created by the build (not in the repo):
  build/                      # gateware build output (bitstream, csr.json, dts)
  images/                     # boot images produced by `make soc` + `make linux`
  buildroot-src/              # Buildroot 2024.08 (downloaded by `make setup`)
  buildroot-build/            # Buildroot output tree (~8 GB)
```

## Quick Start

If you just want to see it run, the hardware-proven binaries are in `prebuilt/`:

```bash
brew install fujprog                       # third-party programmer (see THIRD_PARTY.md)
fujprog -j flash prebuilt/ulx3s.bit        # program SPI flash (persistent)
make sdcard IMAGES_DIR=$PWD/prebuilt       # copy the 5 boot files to a FAT32 SD card
# insert SD into the ULX3S, power-cycle the board, then:
screen /dev/tty.usbserial-* 115200         # login: root (no password)
```

To build everything from source instead, continue below.

## Prerequisites

A macOS machine (Apple Silicon assumed; Linux works with path adjustments) with:

1. **Python 3.11 or 3.12** — Migen breaks on 3.13+.
   `brew install python@3.11 && python3.11 -m pip install packaging meson ninja`
2. **RISC-V bare-metal toolchain** (BIOS):
   `brew tap riscv-software-src/riscv && brew install riscv-tools`
3. **Device tree compiler**: `brew install dtc`
4. **oss-cad-suite** (yosys + nextpnr-ecp5 + ecppack): download the macOS ARM64
   release from https://github.com/YosysHQ/oss-cad-suite-build/releases and
   extract to `/opt/homebrew/share/oss-cad-suite/` (setup.sh adds it to PATH).
5. **Docker runtime** (OrbStack or Docker Desktop) — Buildroot needs real
   Linux + GCC; the Linux build runs in an ARM64 Ubuntu 22.04 container.
   On a non-ARM host pass `make linux DOCKER_PLATFORM=linux/amd64`. Network
   access is needed on every `make linux`/`make ml-rebuild` (the container
   apt-installs its build deps each run).
6. **fujprog** for flashing: `brew install fujprog`.
7. **LiteX framework** — installed by the Makefile:

```bash
make litex-setup        # clones 10 repos into ~/src/litex-packages, pins ALL of them
```

> **Version pinning matters.** The bitstream was proven with litex `dd54d77`
> (recorded in the generated Verilog header). Current LiteX masters are NOT
> compatible with that commit, when re-verifying this project from scratch we
> hit `NameError: SoCCore` with a new litex-boards against the pinned litex.
> `make litex-setup` therefore pins **all ten repositories** to the
> date-consistent set 

If LiteX lives somewhere else, `export LITEX_DIR=/your/path` (or pass it to make).

## How to Build (step by step)

### Step 0: Verify the environment

```bash
source setup.sh        # picks Python, sets PYTHONPATH, checks all tools
```

You should see `All required tools found.`

### Step 1: Build the FPGA bitstream (the "hardware")

```bash
make soc               # ~15-30 min (place & route dominates)
```

Python (Migen/LiteX) elaborates the SoC into Verilog, yosys synthesizes it,
nextpnr-ecp5 places & routes, ecppack emits the bitstream. This also generates
the device tree (`images/rv32.dtb`) from the SoC's actual register map.

**Output**: `build/ulx3s/gateware/ulx3s.bit`

### Step 2: Build Linux (the "software")

```bash
make linux             # first build 30-60 min (cross-toolchain), rebuilds ~5 min
```

Inside Docker, Buildroot builds the riscv32 musl cross-toolchain, Linux 6.9
(+ 20 LiteX driver patches), OpenSBI, BusyBox, and the `ml-demo` package
(every demo binary), then packs `rootfs.cpio`.

**Output** (in `images/`): `Image`, `opensbi.bin`, `rootfs.cpio` (+ `rv32.dtb`
and `boot.json` from step 1).

After editing any demo C file under `buildroot/package/ml-demo/src/`, rebuild
just that package (fast): `make ml-rebuild`.

### Step 3: Verify on the host (no board needed)

```bash
make verify-host
```

This compiles the tiled GEMM with the **emulated** microkernel and checks it
bit-exact against a naive reference across edge shapes (1×1 … 256×256, ragged
tiles, K≫tile, non-square), then runs the iris classifier's CPU path
(15/15 = 100 % expected). The outer code is identical to the on-board build
(`-DUSE_FPGA` swaps only the microkernel), so a host pass validates the
arithmetic the hardware will execute. The DMA accelerator gateware can likewise
be verified in seconds without hardware: `$PYTHON dma_matmul_sim.py` (after
`source setup.sh`).

### Step 4: Program the FPGA

```bash
make load-flash        # fujprog -j flash build/ulx3s/gateware/ulx3s.bit
```

Then **power-cycle the board**, the bitstream only loads from SPI flash at
power-up.

### Step 5: SD card

Format a microSD as **FAT32 on MBR** (not GPT), then:

```bash
make sdcard                            # defaults to /Volumes/LITEXBOOT
make sdcard SDCARD=/Volumes/YOURCARD   # if mounted elsewhere
```

Copies the five files the LiteX BIOS needs (`Image`, `rv32.dtb`, `rootfs.cpio`,
`opensbi.bin`, `boot.json`) and strips macOS metadata files that break the BIOS
FAT parser.

### Step 6: Boot

Insert the SD card, power-cycle, and attach the console:

```bash
screen /dev/tty.usbserial-* 115200
```

```
LiteX BIOS ... booting from SD card
OpenSBI v1.3.1 ... Liftoff!
Linux version 6.9.0 ... riscv32
Welcome to Buildroot
buildroot login: root          # no password
```

## Running the Demos

All demos are in the root filesystem (`/usr/bin`), built by Buildroot:

| Command | What it shows | Proven result on hardware |
|---|---|---|
| `iris_demo` | Iris classifier on the CSR 2×2 accelerator (`--cpu` for software path) | 15/15 = 100 % both paths; CPU ~1.4× *faster* (MMIO cost dominates 2×2 tiles — this motivates DMA) |
| `matmul_bench` | DMA-GEMM vs CPU, N=4…32, results verified equal | 4.0× / 3.7× / 4.2× / **6.8×** at N=4/8/16/32 |
| `digits_demo` | 8×8 handwritten digits, 64→64→10 MLP, both layers on the DMA accelerator | **98.4 %** (63/64), FPGA predictions ≡ CPU predictions |
| `tiled_gemm_bench` | Arbitrary-size GEMM (beyond 64×64) tiled over the accelerator | host-verified bit-exact; speedup grows with N |
| `neural_network_demo` | Minimal XOR network on the CSR accelerator | working |
| `timing_benchmark` | Raw CSR-accelerator timing (batch numbers are the meaningful ones) | working |

Poke the CSR accelerator directly from the shell:

```bash
devmem 0xf0000000 32 1 ; devmem 0xf0000004 32 2   # A = [[1,2],[3,4]]
devmem 0xf0000008 32 3 ; devmem 0xf000000c 32 4
devmem 0xf0000010 32 5 ; devmem 0xf0000014 32 6   # B = [[5,6],[7,8]]
devmem 0xf0000018 32 7 ; devmem 0xf000001c 32 8
devmem 0xf0000020 32   # C[0,0] = 0x13 (19)       # C = A*B = [[19,22],[43,50]]
devmem 0xf0000024 32 ; devmem 0xf0000028 32 ; devmem 0xf000002c 32
```

> On-target timing uses `clock_gettime(CLOCK_MONOTONIC)`. Do **not** use
> `rdcycle` in user space — this VexRiscv config doesn't expose the cycle CSR to
> U-mode and the instruction traps as SIGILL.

## After You Change Something (workflow cheat sheet)

| You changed | Rebuild with | Then |
|---|---|---|
| A demo `.c` file (`buildroot/package/ml-demo/src/`) | `make ml-rebuild` (~3–5 min) | `make sdcard`, reinsert, power-cycle. No reflash. |
| Gateware (`*.py` accelerators, `build_soc.py`) | `$PYTHON dma_matmul_sim.py` first, then `make soc` (~15–30 min) | `make load-flash`, power-cycle, **and** `make sdcard` (the DTB may have changed) |
| Kernel config (`buildroot/board/ulx3s/linux.config`) | `make linux-rebuild` | `make sdcard`, power-cycle |
| Model / training scripts | rerun the training script, copy the new `*_weights.h` into `buildroot/package/ml-demo/src/` | `make ml-rebuild` + `make sdcard` |
| Nothing yet (fresh machine) | `make litex-setup`, `source setup.sh`, `make setup` | then Steps 1–6 above |

Rule of thumb: the bitstream and the SD card are independent artifacts. C-only
changes never need a reflash, gateware changes always need both a reflash
(power-cycle!) and a fresh `rv32.dtb` on the card.

## Retraining the Models (optional)

Quantized weights are checked in; retrain only to change the architectures:

```bash
python3.11 training/train_iris.py      # -> iris_weights.h   (needs numpy)
python3.11 training/train_digits.py    # -> digits_weights.h (needs scikit-learn)
```

Copy the regenerated headers into `buildroot/package/ml-demo/src/` and run
`make ml-rebuild`.

## Boot Memory Layout

| Artifact | Load address |
|---|---|
| Linux `Image` | `0x40000000` |
| Device tree `rv32.dtb` | `0x40ef0000` |
| OpenSBI `opensbi.bin` | `0x40f00000` |
| Rootfs `rootfs.cpio` | `0x41000000` |
| **Reserved DMA scratch** (not given to Linux) | `0x41f00000` – `0x41ffffff` |

The device tree advertises only 31 MB so the top 1 MB stays physically
contiguous for the DMA accelerator (userspace pages are scattered; DMA needs
contiguous buffers).
