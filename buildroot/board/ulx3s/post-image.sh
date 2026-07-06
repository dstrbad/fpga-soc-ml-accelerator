#!/bin/bash

set -e

ULX3S_OUT_DIR=$BR2_EXTERNAL_ULX3S_LITEX_PATH/../images
DST_OPENSBI=$ULX3S_OUT_DIR/opensbi.bin
DST_IMAGE=$ULX3S_OUT_DIR/Image
DST_ROOTFS=$ULX3S_OUT_DIR/rootfs.cpio

mkdir -p "$ULX3S_OUT_DIR"

cp -f "$BINARIES_DIR/fw_jump.bin" "$DST_OPENSBI"
cp -f "$BINARIES_DIR/Image"       "$DST_IMAGE"
cp -f "$BINARIES_DIR/rootfs.cpio" "$DST_ROOTFS"

DTB_SRC="$BR2_EXTERNAL_ULX3S_LITEX_PATH/../build/ulx3s/ulx3s.dtb"
if [ -f "$DTB_SRC" ]; then
    cp -f "$DTB_SRC" "$ULX3S_OUT_DIR/rv32.dtb"
    echo "Copied device tree: rv32.dtb"
fi

cat > "$ULX3S_OUT_DIR/boot.json" << 'EOF'
{
    "Image":       "0x40000000",
    "rv32.dtb":    "0x40ef0000",
    "rootfs.cpio": "0x41000000",
    "opensbi.bin": "0x40f00000"
}
EOF

echo ""
echo "Build artifacts copied to $ULX3S_OUT_DIR:"
echo "  opensbi.bin ($(du -h "$DST_OPENSBI" | cut -f1))"
echo "  Image       ($(du -h "$DST_IMAGE" | cut -f1))"
echo "  rootfs.cpio ($(du -h "$DST_ROOTFS" | cut -f1))"
if [ -f "$ULX3S_OUT_DIR/rv32.dtb" ]; then
    echo "  rv32.dtb    ($(du -h "$ULX3S_OUT_DIR/rv32.dtb" | cut -f1))"
fi
echo ""
echo "For SD card boot: Copy all files above to FAT32 SD card"
echo ""
