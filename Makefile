NVCC := /usr/local/cuda/bin/nvcc
ARCH ?= native
NVCC_FLAGS := -O3 -std=c++17 -arch=$(ARCH) -Wno-deprecated-gpu-targets -Iinclude -I.
LDFLAGS := -lnvrtc -lcuda

BIN_DIR := build
TARGETS := $(BIN_DIR)/evolve_flex_attn_ada \
           $(BIN_DIR)/libcubean_bean_emitter.so \
           $(BIN_DIR)/libcubean_evo_worker.so \
           $(BIN_DIR)/libbench_flex_nvrtc.so \
           $(BIN_DIR)/test_dropin_header

.PHONY: all clean bean_build test status

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/evolve_flex_attn_ada: orchestrator/evolve_flex_attn_ada.cu include/cubean/arch_profile.h include/cubean/anti_hack.h include/cubean/flex_attn_ada.h tier1/nvrtc_driver.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/libcubean_bean_emitter.so: bean_bridge/bean_emitter_ffi.cu include/cubean/flex_attn_ada.h include/cubean/arch_profile.h | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Iinclude -I. $< -o $@

$(BIN_DIR)/libcubean_evo_worker.so: tier1/cubean_evo_worker.cu | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Wno-deprecated-gpu-targets $< -o $@ $(LDFLAGS) -lpthread

$(BIN_DIR)/libbench_flex_nvrtc.so: scripts/bench_flex_nvrtc_lib.cu include/cubean/arch_profile.h tier1/nvrtc_driver.h | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Iinclude -I. $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_dropin_header: export/test_dropin_header.cu export/cubean_flex_attention.cuh | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) $< -o $@

bean_build: all
	$(MAKE) -C external/Bean lean_core runtime

status:
	python3 -m cubean status

test: bean_build
	./$(BIN_DIR)/test_dropin_header
	python3 -m cubean regress

clean:
	rm -rf $(BIN_DIR)
