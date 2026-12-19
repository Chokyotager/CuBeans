NVCC := /usr/local/cuda/bin/nvcc
# Architecture-agnostic build: detects host SM automatically via -arch=native!
ARCH ?= native
NVCC_FLAGS := -O3 -std=c++17 -arch=$(ARCH) -Wno-deprecated-gpu-targets -Iinclude -I.
LDFLAGS := -lcublas -lnvrtc -lcuda

BIN_DIR := build
TARGETS := $(BIN_DIR)/test_arch_probe $(BIN_DIR)/test_positive_ctrl $(BIN_DIR)/test_cheater_suite \
           $(BIN_DIR)/test_tier0_ablation $(BIN_DIR)/cubean_evolve $(BIN_DIR)/test_phase4 \
           $(BIN_DIR)/evolve_sdpa_v100 $(BIN_DIR)/evolve_sdpa_bwd_v100 $(BIN_DIR)/evolve_sdpa_ada

.PHONY: all clean test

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

test: all
	./$(BIN_DIR)/test_arch_probe
	./$(BIN_DIR)/test_positive_ctrl
	./$(BIN_DIR)/test_cheater_suite
	./$(BIN_DIR)/test_tier0_ablation
	./$(BIN_DIR)/test_phase4

clean:
	rm -rf $(BIN_DIR)
