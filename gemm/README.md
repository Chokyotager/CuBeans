# `gemm/` — Generalized Multi-Regime Evolved GEMM

Shape-polymorphic, **zero-handwritten-CUDA** GEMM portfolios evolved purely from Bean specs (`quant/fp8_gemm_fwd`, `gemm/dense_gemm_epilogue_fwd`) that execute accurately at **any and all `(M, N, K)` shapes** — including `M=1` decode, prime/odd unaligned shapes where `torch._scaled_mm` fails, and large transformer projections.

## Architecture

1. **Canonical Shape Regimes ([regimes.py](regimes.py))**: Partitions `(M, N, K)` into 9 regimes (`decode_m1`, `decode`, `small_batch`, `small_gemm`, `tall_skinny`, `wide_proj`, `deep_k`, `large_square`, `irregular`) with structured multi-basin warm-start priors and a zero-dependency regret-minimizing decision tree router (`fit_router_tree` / `eval_router_tree`).
2. **Global-Warm-Start Multi-Regime Evolver ([evolver.py](evolver.py))**: Runs Bean's fat-CUBIN GPU evolver (`PT_EMC` + 4-process parallel NVRTC) per regime, verifying every winning schedule on aligned, prime/odd irregular, and unseen held-out shapes with **0 B register spills**, deduplicates champions, and fits the GPU latency-regret decision tree into `portfolios/<variant>_<arch>.json`.
3. **Fast Runtime Router ([router.py](router.py))**: `GeneralizedGEMM` lazily compiles unique champion kernels, caches `(M, N, K) -> (kernel, dims, grid)` plans in O(1), and dispatches via direct pre-bound `ctypes` calls.

## Quickstart

```python
import torch
from gemm import GeneralizedGEMM

# Works at ANY (M, N, K) — including M=1 decode and odd/prime dimensions!
gemm = GeneralizedGEMM.fp8(precompile=True)
A = torch.randn(317, 773, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
B = torch.randn(1021, 773, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
C = gemm(A, B)  # -> bf16 [317, 1021]
```

### Re-Evolving & Benchmarking

```bash
# Evolve a 9-regime FP8 portfolio (budget=256), fit GPU router, and benchmark 14 shapes
python3 -m gemm.bench --variant fp8 --evolve --budget 256 --bench

# Re-fit only the GPU regret-minimizing router on an existing portfolio
python3 -m gemm.bench --variant fp8 --fit-router --bench
```

## Measured Results (`fp8_sm_89.json`, RTX 4080 SUPER 150 W Steady-State)

Evolved at **`budget=256` × 9 regimes (`2,313` GPU-verified schedules in `311.7 s`)** into **7 unique pure-Bean kernels** (all `0 B` spills) with a GPU-fitted decision-tree router (**`1.1428×` heuristic overhead → `1.0000×` exact oracle** across the 24-shape calibration grid):

- **Beats cuBLAS BF16 on 13 / 14 shapes (`1.44×` geomean across all 14 shapes including `M=1` decode and odd primes)**!

| Shape | `(M, N, K)` | Kernel | cuBLAS BF16 | cuBLASLt FP8 | Bean `GeneralizedGEMM` | vs BF16 | vs cuBLASLt FP8 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `decode_m1` | `(1, 4096, 4096)` | `k2` | `0.0187 ms` | *unsupported* | **`0.0148 ms`** | **`1.27×`** | — |
| `decode_m3_odd` | `(3, 1536, 8960)` | `k2` | `0.0387 ms` | *unsupported* | **`0.0254 ms`** | **`1.52×`** | — |
| `prime_tiny` *(prime)* | `(13, 509, 311)` | `k2` | `0.0119 ms` | *unsupported* | **`0.0095 ms`** | **`1.25×`** | — |
| `prime_med` *(prime)* | `(317, 1021, 773)` | `k6` | `0.0209 ms` | *unsupported* | **`0.0182 ms`** | **`1.15×`** | — |
| `small_batch_32` | `(32, 8960, 1536)` | `k0` | `0.0444 ms` | `0.0170 ms` | **`0.0181 ms`** | **`2.46×`** | **`0.94×`** |
| `small_sq_256` | `(256, 256, 256)` | `k5` | `0.0103 ms` | `0.0093 ms` | **`0.0096 ms`** | **`1.07×`** | **`0.97×`** |
| `unseen_tall` *(unseen)* | `(4096, 512, 512)` | `k5` | `0.0305 ms` | `0.0240 ms` | **`0.0233 ms`** | **`1.31×`** | **`1.03×`** |
| `qwen15b_up` | `(2048, 8960, 1536)` | `k5` | `0.7115 ms` | `0.5542 ms` | `0.6430 ms` | **`1.11×`** | `0.86×` |
| `qwen15b_down` | `(2048, 1536, 8960)` | `k5` | `0.7822 ms` | `0.4349 ms` | `0.5705 ms` | **`1.37×`** | `0.76×` |
| `llama3_8b_qkv` *(unseen)* | `(1024, 6144, 4096)` | `k5` | `0.7328 ms` | `0.3775 ms` | `0.5077 ms` | **`1.44×`** | `0.74×` |
| `llama3_8b_down` *(unseen)* | `(1024, 4096, 14336)` | `k5` | `1.8135 ms` | `1.2703 ms` | `1.4789 ms` | **`1.23×`** | `0.86×` |
| `large_sq_2048` | `(2048, 2048, 2048)` | `k5` | `0.3242 ms` | `0.1302 ms` | `0.1413 ms` | **`2.29×`** | **`0.92×`** |
