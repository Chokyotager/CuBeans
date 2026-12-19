# CuBean (CuBeans)

**CuBean** is a GPU-architecture-agnostic DSL and closed-loop evolutionary compiler for CUDA machine learning kernels, driven by **Parallel-Tempered Discontinuous Hamiltonian Monte Carlo (PT-DHMC)** with **MAP-Elites Quality-Diversity** and defense-in-depth **anti-reward-hacking** verification.

## Key Highlights

- **Architecture-Agnostic DSL + Multi-Arch Backends**: Auto-probes live GPU hardware roofs (`HBM`, `FFMA`, `DP4A`, `WMMA/MMA`) and supports portable WMMA (`backends/generic_wmma.h`), Volta `sm_70` (`backends/sm70_volta.h`), Ampere `sm_80` (`backends/sm80_ampere.h`), and Hopper `sm_90a` (`backends/sm90_hopper.h`).
- **7-Layer Anti-Reward-Hacking Harness** (`include/cubean/anti_hack.h`):
  - Hard `0 B` register spill & local-memory gate via Driver API `ptxas` audit.
  - Poison-`NaN` output pre-fill + 16 KB canary guard bands + 100% full-tensor GPU audit against independent FP64 oracles on both aligned (`N=128`) and non-divisible (`N=137`, plus fresh-seed `N=193` on every new record) shapes.
  - Mandatory `>= 2.5× L2` cache flush before every timed launch + interleaved paired `A/B/B/A` timing + 21-iteration confirmation gate on every new record.
  - Red-team verified (`tests/test_cheater_suite.cu`: 9/9 synthetic cheaters caught).
- **Lean 4 Formal Verification** (`verify_lean/CuBeanCert.lean`, `verify_lean/CuBeanSdpaCert.lean`): Machine-checked proofs (zero `sorryAx`) of XOR swizzle involutions, `sm_70/sm_80/sm_90` fragment bijections, Volta 2-shuffle softmax row completeness, zero-SMEM register-shuffle `P` routing, and in-register `dS_T -> dS` backward transpose (`volta_reg_shfl_dS_transpose_exact`).
- **Volta `sm_70` `HMMA.884` FlashAttention-2 Forward & Backward Evolvers**:
  - **Forward** (`include/cubean/sdpa_volta_hmma.h`, `orchestrator/evolve_sdpa_v100.cu`): 20-coordinate DSL, 320-niche MAP-Elites archive, decoupled per-niche spill/speed calibration.
  - **Backward (`dQ, dK, dV`)** (`include/cubean/sdpa_bwd_volta_hmma.h`, `orchestrator/evolve_sdpa_bwd_v100.cu`): 18-coordinate DSL supporting both `SPLIT_2K` (zero-atomic 2-kernel) and `FUSED_1K` (5-GEMM in-register transpose + atomic `dQ`), 288-niche MAP-Elites archive, and 3-tensor Poison-`NaN` + canary FP64 backward oracle verification.
  - ~1.7–2.2 billion Tier-0 GPU PT-DHMC evaluations/sec paired with real NVRTC Tier-1 compilation, verification, and L2-flushed benchmarking.

## Volta Tesla V100-SXM2-32GB (150W) FlashAttention-2 Results

### Forward Pass (`BH=16, N=4096, Causal`, V3 MAP-Elites)

| Workload | Evolved Peak (L2-flushed A/B) | vs `cuBLAS` FP16 TC | vs **PyTorch `2.14.1+cu126`** `EFFICIENT_ATTENTION` (CUTLASS) | vs PyTorch `MATH` | Audit (`0 B` spill, FP64 oracle) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FWD D=64` Causal** | **`43.02 TFLOPS`** (`0.799 ms` on GPU 1) | **`7.15×`** | **`1.71×`** (GPU 0 L2-flushed A/B) | **`22.4×+`** | `regs=255`, `smem=32 KB`, `maxErr=1.43e-4` |
| **`FWD D=128` Causal** | **`43.46 TFLOPS`** (`1.581 ms` on GPU 0) | **`3.79×`** | **`1.45×`** (`1.664 ms` vs `2.420 ms` on GPU 0) | **`16.01×`** | `regs=255`, `smem=96 KB`, `maxErr=1.61e-4` |

### Backward Pass (`dQ, dK, dV`) & Full `F+B` (`BH=16, N=4096, Causal`, 2-Hour Evolution)

| Workload | Evolved Peak (L2-flushed A/B) | vs `cuBLAS` FP16 TC Bwd | vs **PyTorch `2.14.1+cu126`** `EFFICIENT_ATTENTION` (CUTLASS) | vs PyTorch `MATH` | Audit (`0 B` spill, 3-Tensor FP64 Oracle) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`BWD D=64` Causal** | **`28.45 TFLOPS`** (`3.020 ms` on GPU 1) | **`2.88×`** | **`1.70×`** (`3.064 ms` vs `5.201 ms` on GPU 0) | **`7.01×`** | `SPLIT_2K`, `regs=251/194`, `dQ/dK/dV <= 2.73e-4` (vs PyTorch `5.41e-4`) |
| **`F+B D=64` Causal** | **`30.21 TFLOPS`** (`3.981 ms` on GPU 0) | — | **`1.68×`** (`3.981 ms` vs `6.675 ms` on GPU 0) | — | Zero-shot `N=2048`: **`1.49×` BWD / `1.50×` F+B** |
| **`BWD D=128` Causal** | **`27.00 TFLOPS`** (`6.362 ms` on GPU 0; `24.76 TF` in evo) | **`1.44×`** | **`1.35×`** (`6.362 ms` vs `8.586 ms` on GPU 0) | **`4.94×`** | `SPLIT_2K`, `regs=224/231`, `dQ/dK/dV <= 2.96e-4` (vs PyTorch `5.08e-4`) |
| **`F+B D=128` Causal** | **`29.67 TFLOPS`** (`8.106 ms` on GPU 0) | — | **`1.36×`** (`8.106 ms` vs `10.993 ms` on GPU 0) | — | Zero-shot `N=2048`: **`1.29×` BWD / `1.21×` F+B** |

- Forward curves & kernels: `plots/run_qd_d{64,128}_causal_curve.png`, `checkpoints/run_qd_d{64,128}_causal_best.cu`
- Backward curves & kernels: `plots/run2h_bwd_d{64,128}_causal_curve.png`, `checkpoints/run2h_bwd_d{64,128}_causal_best_k{1,2}.cu`

## Build & Run

```bash
make all
make test

# Run Volta FlashAttention-2 Forward evolution (1 hour, D=64 causal):
./build/evolve_sdpa_v100 --BH 16 --N 4096 --D 64 --causal 1 --duration-sec 3600 --batch 8

# Run Volta FlashAttention-2 Backward evolution (2 hours, D=64 causal):
./build/evolve_sdpa_bwd_v100 --BH 16 --N 4096 --D 64 --causal 1 --duration-sec 7200 --batch 8

# Plot evolution history (pure Python 3 stdlib — no matplotlib/PIL required):
python3 scripts/plot_evolution.py checkpoints/run2h_bwd_d64_causal_history.csv --out-prefix plots/run2h_bwd_d64_causal --ascii
```

See [DESIGN.md](DESIGN.md) for the full architecture and anti-reward-hacking specification.
