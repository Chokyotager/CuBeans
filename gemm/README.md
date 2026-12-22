# `gemm/` — Generalized Multi-Regime Evolved GEMM

Shape-polymorphic, **zero-handwritten-CUDA** GEMM portfolios evolved purely from Bean specs (`quant/fp8_gemm_fwd`, `gemm/dense_gemm_epilogue_fwd`) that execute accurately at **any and all `(M, N, K)` shapes** — including `M=1` decode, prime/odd unaligned shapes where `torch._scaled_mm` fails, and large transformer projections.

## Architecture

1. **Canonical Shape Regimes ([regimes.py](regimes.py))**: Partitions the `(M, N, K)` space into 7 regimes (`decode`, `small_batch`, `small_gemm`, `wide_proj`, `deep_k`, `large_square`, `irregular`) with an O(1) deterministic router `classify_shape(M, N, K)`.
2. **Global-Warm-Start Multi-Regime Evolver ([evolver.py](evolver.py))**: Runs Bean's fat-CUBIN GPU evolver (`PT_EMC` seeded with structured TC-MMA / decode priors + stratified global explorers) per regime, verifying every winning schedule on aligned, prime/odd irregular, and unseen held-out shapes with **0 B register spills**, then deduplicates identical champions into a portable JSON portfolio (`portfolios/<variant>_<arch>.json`).
3. **Runtime Router ([router.py](router.py))**: `GeneralizedGEMM` loads a portfolio, lazily compiles the unique champion kernels via CuBeans, and routes any `(..., K) @ (N, K)^T` call in O(1) time.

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
# Evolve a 7-regime FP8 portfolio and benchmark across 14 seen + unseen shapes
python3 -m gemm.bench --variant fp8 --evolve --budget 48 --bench

# Evolve a fused BF16 GEMM + Bias + SiLU + Residual portfolio
python3 -m gemm.bench --variant bf16_epilogue --evolve --budget 48 --bench
```

## Measured Results (`fp8_sm_89.json`, RTX 4080 SUPER 150 W Steady-State)

Evolved in **80.6 s** into **5 unique pure-Bean kernels** (all `0 B` register spills; verified across all 14 seen + unseen shapes including primes `(7, 1021, 773)`, `(13, 509, 311)`, `(317, 1021, 773)`):

| Shape | `(M, N, K)` | Regime | cuBLAS BF16 | cuBLASLt FP8 | Bean `GeneralizedGEMM` | vs BF16 | vs cuBLASLt FP8 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `small_batch_32` | `(32, 8960, 1536)` | `small_batch` | `0.0444 ms` | `0.0170 ms` | `0.0244 ms` | **`1.82×`** | `0.69×` |
| `unseen_tall` *(unseen)* | `(4096, 512, 512)` | `large_square` | `0.0305 ms` | `0.0239 ms` | **`0.0234 ms`** | **`1.30×`** | **`1.03×`** |
| `qwen15b_up` | `(2048, 8960, 1536)` | `wide_proj` | `0.7156 ms` | `0.5338 ms` | `0.6287 ms` | **`1.14×`** | `0.85×` |
| `qwen15b_down` | `(2048, 1536, 8960)` | `deep_k` | `0.7671 ms` | `0.4284 ms` | `0.5645 ms` | **`1.36×`** | `0.76×` |
| `llama3_8b_qkv` *(unseen)* | `(1024, 6144, 4096)` | `large_square` | `0.7305 ms` | `0.3782 ms` | `0.5151 ms` | **`1.42×`** | `0.73×` |
| `llama3_8b_down` *(unseen)* | `(1024, 4096, 14336)` | `deep_k` | `1.7768 ms` | `1.2354 ms` | `1.4522 ms` | **`1.22×`** | `0.85×` |
| `large_sq_2048` | `(2048, 2048, 2048)` | `large_square` | `0.3198 ms` | `0.1309 ms` | `0.1376 ms` | **`2.32×`** | `0.95×` |
| `prime_med` *(unseen prime)* | `(317, 1021, 773)` | `irregular` | `0.0210 ms` | *unsupported* | `0.0469 ms` | `0.45×` | *(works; max err `0.0312`)* |
| `decode_m7_prime` *(unseen)* | `(7, 1021, 773)` | `decode` | `0.0090 ms` | *unsupported* | `0.0189 ms` | `0.48×` | *(works; max err `0.0312`)* |
