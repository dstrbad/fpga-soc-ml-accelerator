
ML_DEMO_VERSION = 1.0
ML_DEMO_SITE_METHOD = local
ML_DEMO_SITE = $(BR2_EXTERNAL_ULX3S_LITEX_PATH)/package/ml-demo/src
ML_DEMO_LICENSE = MIT
ML_DEMO_LICENSE_FILES = LICENSE

define ML_DEMO_BUILD_CMDS
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) \
		$(@D)/neural_network_demo.c -o $(@D)/neural_network_demo
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) \
		$(@D)/timing_benchmark.c -o $(@D)/timing_benchmark
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) \
		$(@D)/iris_demo.c -o $(@D)/iris_demo
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) \
		$(@D)/accel.c $(@D)/matmul_bench.c -o $(@D)/matmul_bench
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) \
		$(@D)/accel.c $(@D)/digits_demo.c -o $(@D)/digits_demo
	$(TARGET_CC) $(TARGET_CFLAGS) $(TARGET_LDFLAGS) -DUSE_FPGA \
		$(@D)/accel.c $(@D)/tiled_gemm.c $(@D)/tiled_gemm_bench.c -o $(@D)/tiled_gemm_bench
endef

define ML_DEMO_INSTALL_TARGET_CMDS
	$(INSTALL) -D -m 0755 $(@D)/neural_network_demo $(TARGET_DIR)/usr/bin/neural_network_demo
	$(INSTALL) -D -m 0755 $(@D)/timing_benchmark $(TARGET_DIR)/usr/bin/timing_benchmark
	$(INSTALL) -D -m 0755 $(@D)/iris_demo $(TARGET_DIR)/usr/bin/iris_demo
	$(INSTALL) -D -m 0755 $(@D)/matmul_bench $(TARGET_DIR)/usr/bin/matmul_bench
	$(INSTALL) -D -m 0755 $(@D)/digits_demo $(TARGET_DIR)/usr/bin/digits_demo
	$(INSTALL) -D -m 0755 $(@D)/tiled_gemm_bench $(TARGET_DIR)/usr/bin/tiled_gemm_bench
endef

$(eval $(generic-package))