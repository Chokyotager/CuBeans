NVCC := /usr/local/cuda/bin/nvcc
# Architecture-agnostic build: detects host SM automatically via -arch=native!
ARCH ?= native
NVCC_FLAGS := -O3 -std=c++17 -arch=$(ARCH) -Wno-deprecated-gpu-targets -Iinclude -I.
LDFLAGS := -lcublas -lnvrtc -lcuda

BIN_DIR := build
TARGETS := $(BIN_DIR)/test_arch_probe $(BIN_DIR)/test_positive_ctrl $(BIN_DIR)/test_cheater_suite \
           $(BIN_DIR)/test_tier0_ablation $(BIN_DIR)/cubean_evolve $(BIN_DIR)/test_phase4 \
           $(BIN_DIR)/evolve_sdpa_v100 $(BIN_DIR)/evolve_sdpa_bwd_v100 $(BIN_DIR)/evolve_sdpa_ada \
           $(BIN_DIR)/evolve_flex_attn_ada $(BIN_DIR)/libcubean_bean_emitter.so \
           $(BIN_DIR)/libbench_flex_nvrtc.so

.PHONY: all clean test bean_build bean_test

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/test_arch_probe: tests/test_arch_probe.cu include/cubean/arch_profile.h backends/registry.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_positive_ctrl: tests/test_positive_ctrl.cu include/cubean/*.h backends/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_cheater_suite: tests/test_cheater_suite.cu include/cubean/*.h backends/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_tier0_ablation: tests/test_tier0_ablation.cu include/cubean/*.h backends/*.h tier0/*.cuh | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/cubean_evolve: orchestrator/cubean_evolve.cu include/cubean/*.h backends/*.h tier0/*.cuh tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_phase4: tests/test_phase4.cu include/cubean/*.h backends/*.h tier1/*.h verify_lean/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/evolve_sdpa_v100: orchestrator/evolve_sdpa_v100.cu include/cubean/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/evolve_sdpa_bwd_v100: orchestrator/evolve_sdpa_bwd_v100.cu include/cubean/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/evolve_sdpa_ada: orchestrator/evolve_sdpa_ada.cu include/cubean/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/evolve_flex_attn_ada: orchestrator/evolve_flex_attn_ada.cu include/cubean/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/libbench_flex_nvrtc.so: scripts/bench_flex_nvrtc_lib.cu include/cubean/*.h tier1/*.h | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Iinclude -I. $< -o $@ -lnvrtc -lcuda

$(BIN_DIR)/libcubean_bean_emitter.so: bean_bridge/bean_emitter_ffi.cu include/cubean/sdpa_ampere_mma.h include/cubean/flex_attn_ada.h | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Iinclude -I. $< -o $@

bean_build: $(BIN_DIR)/libcubean_bean_emitter.so $(BIN_DIR)/evolve_sdpa_ada
	$(MAKE) -C external/Bean lean_core runtime

bean_test: bean_build
	python3 bean_bridge/evolve_bean_sdpa.py bean_bridge/flash_attn_causal_f16.bean --certify-json checkpoints/run2h_ada_d64_causal_best.json --D 64 --gpu 0
	python3 bean_bridge/evolve_bean_sdpa.py bean_bridge/flash_attn_causal_f16.bean --certify-json checkpoints/run2h_ada_d128_causal_best.json --D 128 --gpu 0
	python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_softcap_sw_bf16.bean --D 128 --gpu 0
	python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_sink_sw_f16.bean --D 128 --gpu 0
	python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_alibi_causal_bf16.bean --D 128 --gpu 0
	python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_custom_quad_f16.bean --D 128 --gpu 0

test: all
	./$(BIN_DIR)/test_arch_probe
	./$(BIN_DIR)/test_positive_ctrl
	./$(BIN_DIR)/test_cheater_suite
	./$(BIN_DIR)/test_tier0_ablation
	./$(BIN_DIR)/test_phase4

clean:
	rm -rf $(BIN_DIR)
