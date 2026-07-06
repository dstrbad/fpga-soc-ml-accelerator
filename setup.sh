#!/usr/bin/env bash

LITEX_DIR="${LITEX_DIR:-$HOME/src/litex-packages}"

if command -v python3.11 &>/dev/null; then
    PYTHON=python3.11
elif command -v python3.12 &>/dev/null; then
    PYTHON=python3.12
else
    PYTHON=python3
    echo "WARNING: python3.11/3.12 not found. Migen may fail on Python 3.13+."
fi
export PYTHON
echo "Using Python: $PYTHON ($($PYTHON --version 2>&1))"

LITEX_PACKAGES=(
    litex
    litex-boards
    migen
    litedram
    litespi
    liteeth
    pythondata-cpu-vexriscv-smp
    pythondata-software-picolibc
    pythondata-software-compiler_rt
    pythondata-misc-tapcfg
)

NEW_PYTHONPATH=""
for pkg in "${LITEX_PACKAGES[@]}"; do
    pkg_dir="$LITEX_DIR/$pkg"
    if [ -d "$pkg_dir" ]; then
        NEW_PYTHONPATH="$pkg_dir:$NEW_PYTHONPATH"
    else
        echo "WARNING: package directory not found: $pkg_dir"
    fi
done

NEW_PYTHONPATH="${NEW_PYTHONPATH%:}"

export PYTHONPATH="$NEW_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
echo "PYTHONPATH set with ${#LITEX_PACKAGES[@]} LiteX packages."

$PYTHON -c "import packaging" 2>/dev/null || {
    echo "Installing missing Python dependency: packaging"
    $PYTHON -m pip install --break-system-packages packaging
}

OSS_CAD_SUITE="/opt/homebrew/share/oss-cad-suite"
if [ -d "$OSS_CAD_SUITE/bin" ]; then
    export PATH="$OSS_CAD_SUITE/bin:$PATH"
    echo "oss-cad-suite added to PATH."
fi

REQUIRED_TOOLS=(yosys nextpnr-ecp5 ecppack dtc riscv64-unknown-elf-gcc docker fujprog)
MISSING=()

for tool in "${REQUIRED_TOOLS[@]}"; do
    if ! command -v "$tool" &>/dev/null; then
        MISSING+=("$tool")
    fi
done

if [ ${#MISSING[@]} -ne 0 ]; then
    echo ""
    echo "Missing tools: ${MISSING[*]}"
    echo ""
    for tool in "${MISSING[@]}"; do
        case "$tool" in
            nextpnr-ecp5)
                echo "  nextpnr-ecp5: Install via 'brew install --HEAD nextpnr' or oss-cad-suite"
                ;;
            yosys)
                echo "  yosys: Install via 'brew install yosys' or oss-cad-suite"
                ;;
            ecppack)
                echo "  ecppack: Install via 'brew install prjtrellis' or oss-cad-suite"
                ;;
            dtc)
                echo "  dtc: Install via 'brew install dtc'"
                ;;
            riscv64-unknown-elf-gcc)
                echo "  riscv64-unknown-elf-gcc: Install via 'brew tap riscv-software-src/riscv && brew install riscv-tools'"
                ;;
            docker)
                echo "  docker: Install OrbStack or Docker Desktop (needed by 'make linux')"
                ;;
            fujprog)
                echo "  fujprog: Install via 'brew install fujprog' (needed by 'make load-flash')"
                ;;
        esac
    done
    echo ""
    echo "Install missing tools before building."
else
    echo "All required tools found."
fi

echo ""
echo "Environment ready. You can now run:"
echo "  make soc          - Build FPGA bitstream"
echo "  make linux        - Build Linux via Buildroot (Docker)"
echo "  make verify-host  - Host-side correctness checks (no board)"
echo "  make load-flash   - Program FPGA flash (fujprog, then power-cycle)"
echo "  make sdcard       - Copy boot images to the FAT32 SD card"
