# CuBean (CuBeans)

**CuBean** is a GPU-architecture-agnostic DSL and closed-loop evolutionary compiler for CUDA machine learning kernels, driven by **Parallel-Tempered Discontinuous Hamiltonian Monte Carlo (PT-DHMC)** with **MAP-Elites Quality-Diversity** and defense-in-depth **anti-reward-hacking** verification.

## Key Highlights

- **Architecture-Agnostic DSL + Multi-Arch Backends**: Auto-probes live GPU hardware roofs (`HBM`, `FFMA`, `DP4A`, `WMMA/MMA`) and supports portable WMMA (`backends/generic_wmma.h`), Volta `sm_70` (`backends/sm70_volta.h`), Ampere `sm_80` (`backends/sm80_ampere.h`), and Hopper `sm_90a` (`backends/sm90_hopper.h`).
- **7-Layer Anti-Reward-Hacking Harness** (`include/cubean/anti_hack.h`):
  - Hard `0 B` register spill & local-memory gate via Driver API `ptxas` audit.
  - Poison-`NaN` output pre-fill + 16 KB canary guard bands + 100% full-tensor GPU audit against independent FP64 oracles on both aligned (`N=128`) and non-divisible (`N=137`, plus fresh-seed `N=193` on every new record) shapes.
  - Mandatory `>= 2.5× L2` cache flush before every timed launch + interleaved paired `A/B/B/A` timing + 21-iteration confirmation gate on every new record.
  - Red-team verified (`tests/test_cheater_suite.cu`: 9/9 synthetic cheaters caught).
- **Lean 4 Formal Verification** (`verify_lean/CuBeanCert.lean`, `verify_lean/CuBeanSdpaCert.lean`): Machine-checked proofs (zero `sorryAx`) of XOR swizzle involutions, `sm_70/sm_80/sm_90` fragment bijections, Volta 2-shuffle softmax row completeness, and zero-SMEM register-shuffle `P` routing.
- **20-Coordinate Volta `sm_70` `HMMA.884` FlashAttention-2 Evolver** (`include/cubean/sdpa_volta_hmma.h`, `orchestrator/evolve_sdpa_v100.cu`):
  - ~1.7–2.0 billion Tier-0 GPU PT-DHMC evaluations/sec paired with real NVRTC Tier-1 compilation, verification, and L2-flushed benchmarking.
  - V3 adds a 320-niche **MAP-Elites** archive and **decoupled per-niche spill/speed Tier-2 calibration**.

## Volta Tesla V100-SXM2-32GB (150W) FlashAttention-2 Results

### 2-Hour Evolution Campaign (`BH=16, N=4096, Causal`)

| Workload | Evolved Peak (L2-flushed A/B) | vs `cuBLAS` FP16 TC SDPA | vs **PyTorch `2.14.1+cu126`** `AUTO` (`EFFICIENT_ATTENTION` CUTLASS) | vs PyTorch `MATH` | Audit (`0 B` spill, FP64 oracle) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`D=64` Causal** | **`40.23 TFLOPS`** (`0.854 ms` on GPU 1) | **`6.79×`** | **`1.62× – 1.65×`** (`0.956 ms` vs `1.553 ms` on GPU 0) | **`22.42×`** | `regs=164`, `smem=8 KB`, `maxErr=1.58e-4` (vs PyTorch `2.90e-4–5.84e-4`) |
| **`D=128` Causal** | **`43.46 TFLOPS`** (`1.581 ms` on GPU 0) | **`3.75×`** | **`1.45×`** (`1.664 ms` vs `2.420 ms` on GPU 0) | **`16.01×`** | `regs=255`, `smem=96 KB`, `maxErr=1.94e-4` (vs PyTorch `4.24e-4–5.67e-4`) |

- Evolution curves: `plots/run2h_d64_causal_curve.png`, `plots/run2h_d128_causal_curve.png`
- Exported winning CUDA kernels: `checkpoints/run2h_d64_causal_best.cu`, `checkpoints/run2h_d128_causal_best.cu`

## Build & Run

```bash
make all
make test

# Run Volta FlashAttention-2 / SDPA evolution (1 hour, D=64 causal):
./build/evolve_sdpa_v100 --BH 16 --N 4096 --D 64 --causal 1 --duration-sec 3600 --batch 8

# Plot evolution history (pure Python 3 stdlib — no matplotlib/PIL required):
python3 scripts/plot_evolution.py checkpoints/run2h_d64_causal_history.csv --out-prefix plots/run2h_d64_causal --ascii
```

See [DESIGN.md](DESIGN.md) for the full architecture and anti-reward-hacking specification.
