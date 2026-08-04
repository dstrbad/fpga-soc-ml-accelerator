
SHELL          := /bin/bash
PROJECT_DIR    := $(shell pwd)

LITEX_DIR      ?= $(HOME)/src/litex-packages
export LITEX_DIR

LITEX_PINS := \
	enjoy-digital/litex@dd54d77db \
	litex-hub/litex-boards@18aab14 \
	m-labs/migen@2828df5 \
	enjoy-digital/litedram@a1da8cb \
	enjoy-digital/liteeth@3cf0854 \
	litex-hub/litespi@74e1825 \
	litex-hub/pythondata-cpu-vexriscv-smp@0a97182 \
	litex-hub/pythondata-software-picolibc@a5e1122 \
	litex-hub/pythondata-software-compiler_rt@fcb0324 \
	litex-hub/pythondata-misc-tapcfg@fbcb024

BUILDROOT_DIR  := $(PROJECT_DIR)/buildroot
BUILDROOT_SRC  := $(PROJECT_DIR)/buildroot-src
BUILDROOT_OUT  := $(PROJECT_DIR)/buildroot-build
IMAGES_DIR     := $(PROJECT_DIR)/images
BUILD_DIR      := $(PROJECT_DIR)/build/ulx3s

SDCARD         ?= /Volumes/LITEXBOOT

BUILDROOT_VERSION := 2024.08
BUILDROOT_URL     := https://buildroot.org/downloads/buildroot-$(BUILDROOT_VERSION).tar.xz

DOCKER_PLATFORM ?= linux/arm64
DOCKER_RUN := docker run --rm \
	--platform $(DOCKER_PLATFORM) \
	--network host \
	--dns 8.8.8.8 \
	-v $(PROJECT_DIR):/work \
	-e FORCE_UNSAFE_CONFIGURE=1 \
	-w /work \
	ubuntu:22.04

DOCKER_DEPS := set -e && \
	apt-get update -qq && \
	apt-get install -y -qq \
		build-essential gcc g++ make \
		git wget curl cpio unzip rsync bc \
		python3 perl file \
		libncurses-dev libssl-dev \
		>/dev/null 2>&1

.PHONY: all
all: soc linux

.PHONY: litex-setup
litex-setup:
	@echo "==> Cloning + pinning the LiteX framework into $(LITEX_DIR)..."
	@mkdir -p $(LITEX_DIR)
	@cd $(LITEX_DIR) && for pin in $(LITEX_PINS); do \
		org_repo=$${pin%@*}; commit=$${pin#*@}; repo=$${org_repo#*/}; \
		if [ ! -d $$repo ]; then \
			echo "--> $$org_repo @ $$commit"; \
			git clone --filter=tree:0 https://github.com/$$org_repo.git $$repo || exit 1; \
		fi; \
		git -C $$repo checkout --quiet $$commit || { \
			echo "ERROR: cannot checkout $$commit in $$repo (shallow clone from an older setup?)."; \
			echo "       Fix: cd $(LITEX_DIR)/$$repo && git fetch --unshallow && git checkout $$commit"; \
			exit 1; }; \
	done
	@echo "==> Initializing submodules (picolibc/vexriscv data live in submodules)..."
	@cd $(LITEX_DIR) && for d in pythondata-*; do \
		[ -f $$d/.gitmodules ] && git -C $$d submodule update --init || true; \
	done
	@echo "==> LiteX ready - all 10 repos pinned to the THIRD_PARTY.md set."

.PHONY: setup
setup:
	@echo "==> Setting up environment..."
	@source $(PROJECT_DIR)/setup.sh && echo "==> Environment check passed."
	@echo "==> Checking for buildroot source..."
	$(MAKE) buildroot-src

.PHONY: buildroot-src
buildroot-src: $(BUILDROOT_SRC)/.stamp_downloaded

$(BUILDROOT_SRC)/.stamp_downloaded:
	@echo "==> Downloading Buildroot $(BUILDROOT_VERSION)..."
	@mkdir -p $(BUILDROOT_SRC)
	curl -L $(BUILDROOT_URL) | tar -xJ --strip-components=1 -C $(BUILDROOT_SRC)
	touch $@

.PHONY: soc
soc:
	@echo "==> Building SoC bitstream..."
	source $(PROJECT_DIR)/setup.sh && LITEX_DIR=$(LITEX_DIR) $$PYTHON $(PROJECT_DIR)/build_soc.py --build

.PHONY: linux
linux: $(BUILDROOT_SRC)/.stamp_downloaded
	@echo "==> Building Linux via Buildroot (Docker)..."
	@mkdir -p $(BUILDROOT_OUT) $(IMAGES_DIR)
	$(DOCKER_RUN) /bin/bash -c '\
		$(DOCKER_DEPS) && \
		echo "==> Applying defconfig..." && \
		make -C /work/buildroot-src \
			BR2_EXTERNAL=/work/buildroot \
			O=/work/buildroot-build \
			ulx3s_vexriscv_defconfig && \
		echo "==> Starting full build (this will take a while)..." && \
		make -C /work/buildroot-src \
			BR2_EXTERNAL=/work/buildroot \
			O=/work/buildroot-build \
			all \
	'
	@echo "==> Build complete. Copying images..."
	@cp -f $(BUILDROOT_OUT)/images/fw_jump.bin $(IMAGES_DIR)/opensbi.bin 2>/dev/null || true
	@cp -f $(BUILDROOT_OUT)/images/Image $(IMAGES_DIR)/Image 2>/dev/null || true
	@cp -f $(BUILDROOT_OUT)/images/rootfs.cpio $(IMAGES_DIR)/rootfs.cpio 2>/dev/null || true
	@cp -f $(PROJECT_DIR)/boot.json $(IMAGES_DIR)/boot.json 2>/dev/null || true
	@echo "==> Linux images ready in $(IMAGES_DIR)/"

.PHONY: linux-rebuild
linux-rebuild:
	$(DOCKER_RUN) /bin/bash -c '\
		$(DOCKER_DEPS) && \
		make -C /work/buildroot-src \
			BR2_EXTERNAL=/work/buildroot \
			O=/work/buildroot-build \
			linux-rebuild all \
	'

.PHONY: ml-rebuild
ml-rebuild:
	$(DOCKER_RUN) /bin/bash -c '\
		$(DOCKER_DEPS) && \
		make -C /work/buildroot-src \
			BR2_EXTERNAL=/work/buildroot \
			O=/work/buildroot-build \
			ml-demo-rebuild all \
	'
	@cp -f $(BUILDROOT_OUT)/images/rootfs.cpio $(IMAGES_DIR)/rootfs.cpio 2>/dev/null || true
	@echo "==> rootfs.cpio rebuilt with updated ml-demo programs (in $(IMAGES_DIR)/)."

ML_SRC := $(BUILDROOT_DIR)/package/ml-demo/src

.PHONY: verify-host
verify-host:
	@echo "==> [1/2] tiled GEMM (EMU backend, edge shapes 1x1 ... 256x256)..."
	@mkdir -p $(PROJECT_DIR)/build/host
	cc -O2 -Wall -Wextra -I$(ML_SRC) \
		$(ML_SRC)/tiled_gemm.c $(PROJECT_DIR)/host-tests/tiled_gemm_test.c \
		-o $(PROJECT_DIR)/build/host/tiled_gemm_test
	$(PROJECT_DIR)/build/host/tiled_gemm_test
	@echo "==> [2/2] Iris classifier (CPU path, 15 test samples)..."
	cc -O2 -Wall -I$(ML_SRC) $(ML_SRC)/iris_demo.c -o $(PROJECT_DIR)/build/host/iris_demo
	$(PROJECT_DIR)/build/host/iris_demo --cpu
	@echo "==> Host verification PASSED."

.PHONY: load-flash
load-flash:
	@command -v fujprog >/dev/null || { echo "ERROR: fujprog not found. Install: brew install fujprog (see THIRD_PARTY.md)"; exit 1; }
	@echo "==> Programming bitstream to SPI Flash (persistent)..."
	fujprog -j flash $(BUILD_DIR)/gateware/ulx3s.bit
	@echo "==> Done. POWER-CYCLE the board for the new bitstream to take effect."

.PHONY: sdcard
sdcard:
	@test -d "$(SDCARD)" || { echo "ERROR: SD card not mounted at $(SDCARD). Insert card or set SDCARD=/Volumes/YOURCARD"; exit 1; }
	@for f in Image rv32.dtb rootfs.cpio opensbi.bin boot.json; do \
		test -f "$(IMAGES_DIR)/$$f" || { \
			echo "ERROR: $(IMAGES_DIR)/$$f missing."; \
			echo "       Image/rootfs.cpio/opensbi.bin come from 'make linux'; rv32.dtb from 'make soc'."; \
			echo "       Or use the proven binaries: make sdcard IMAGES_DIR=$(PROJECT_DIR)/prebuilt"; \
			exit 1; }; \
	done
	@echo "==> Copying boot images to $(SDCARD)..."
	cp -f $(IMAGES_DIR)/Image       "$(SDCARD)/"
	cp -f $(IMAGES_DIR)/rv32.dtb    "$(SDCARD)/"
	cp -f $(IMAGES_DIR)/rootfs.cpio "$(SDCARD)/"
	cp -f $(IMAGES_DIR)/opensbi.bin "$(SDCARD)/"
	cp -f $(IMAGES_DIR)/boot.json   "$(SDCARD)/"
	@echo "==> Removing macOS metadata (._* / .DS_Store)..."
	-dot_clean "$(SDCARD)"
	-rm -f "$(SDCARD)"/._* "$(SDCARD)/.DS_Store"
	@sync
	@echo "==> SD card ready. Eject it, insert into ULX3S, then power-cycle the board."

.PHONY: clean
clean:
	rm -rf build/
	rm -rf $(BUILDROOT_OUT)
	rm -rf $(IMAGES_DIR)

.PHONY: clean-all
clean-all: clean
	rm -rf $(BUILDROOT_SRC)
