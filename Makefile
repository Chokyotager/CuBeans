NVCC := $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else command -v nvcc; fi)
ARCH ?= native
LDFLAGS := -lnvrtc -lcuda
PY_TORCH ?= $(shell if [ -x /home/hilbert/miniconda3/envs/distogram/bin/python3 ]; then echo /home/hilbert/miniconda3/envs/distogram/bin/python3; else echo python3; fi)

BIN_DIR := build
TARGETS := $(BIN_DIR)/libcubean_evo_worker.so

.PHONY: all clean bean_build install math_lean math_specs test status

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/libcubean_evo_worker.so: tier1/cubean_evo_worker.cu | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC -Wno-deprecated-gpu-targets $< -o $@ $(LDFLAGS) -lpthread

bean_build: all
	$(MAKE) -C external/Bean lean_core runtime

install:
	$(PY_TORCH) -m pip install --no-build-isolation --no-deps -e .

status:
	$(PY_TORCH) -m cubeans info

math_lean:
	@set -e; \
	out=$$(lean verify/CuBeanMathSpecs.lean 2>&1) || { printf '%s\n' "$$out"; exit 1; }; \
	printf '%s\n' "$$out"; \
	if printf '%s\n' "$$out" | grep -q 'sorryAx'; then \
	  echo "FAIL: sorryAx found in verify/CuBeanMathSpecs.lean!" >&2; \
	  exit 1; \
	fi

math_specs:
	$(PY_TORCH) -u tests/test_math_specs.py
	$(PY_TORCH) -u tests/test_new_primitives_v03.py

test: bean_build math_lean
	$(PY_TORCH) -m pytest -q tests/test_cubeans_package.py tests/test_model_training.py

clean:
	rm -rf $(BIN_DIR)
