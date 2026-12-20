# CuBean (CuBeans)

**CuBean** is a GPU-architecture-agnostic DSL and closed-loop evolutionary compiler for CUDA machine learning kernels, driven by **Parallel-Tempered Discontinuous Hamiltonian Monte Carlo (PT-DHMC)** with **MAP-Elites Quality-Diversity** and defense-in-depth **anti-reward-hacking** verification.

## Key Highlights

- **Architecture-Agnostic DSL + Multi-Arch Backends**: Auto-probes live GPU hardware roofs (`HBM`, `FFMA`, `DP4A`, `WMMA/MMA`) and supports portable WMMA (`backends/generic_wmma.h`), Volta `sm_70` (`backends/sm70_volta.h`), Ampere `sm_80` (`backends/sm80_ampere.h`), and Hopper `sm_90a` (`backends/sm90_hopper.h`).
- **7-Layer Anti-Reward-Hacking Harness** (`include/cubean/anti_hack.h`):
  - Hard `0 B` register spill & local-memory gate via Driver API `ptxas` audit.
  - Poison-`NaN` output pre-fill + 16 KB canary guard bands + 100% full-tensor GPU audit against independent FP64 oracles on both aligned (`N=128`) and non-divisible (`N=137`, plus fresh-seed `N=193` on every new record) shapes.
  - Mandatory `>= 2.5× L2` cache flush before every timed launch + interleaved paired `A/B/B/A` timing + 21-iteration confirmation gate on every new record.
  - Red-team verified (`tests/test_cheater_suite.cu`: 9/9 synthetic cheaters caught).
- **Upstream GitHub [Bean](https://github.com/Chokyotager/Bean) Integration & Generalized Bean-Native FlexAttention** (`external/Bean` submodule + `bean_bridge/`):
  - Folds CuBean's Ada/Ampere Tensor-Core PT-DHMC + MAP-Elites evolver onto unmodified upstream `Bean` (`v0.1`): pure-math `.bean` specs (`flash_attn_causal_f16.bean`, `flex_softcap_sw_bf16.bean`, `flex_sink_sw_f16.bean`, `flex_alibi_causal_bf16.bean`, `flex_custom_quad_f16.bean`) are parsed, type-checked, SHA-256 frozen in `CompilationCampaign`, structurally lowered (including arbitrary `.bean` `score_mod`/`mask_mod` expressions compiled straight into `sm_89` Tensor-Core registers!), independently verified via `external/Bean/build/bean_run_cuda` against Bean's `interpret_bean_safe` FP64 AST oracle (`0 B` spill), and formally certified by unmodified Lean 4 (`*_bean_cert.lean` + `bean_bridge/CuBeanAdaCert.lean`, zero `sorryAx`).
- **Lean 4 Formal Verification** (`verify_lean/CuBeanCert.lean`, `verify_lean/CuBeanSdpaCert.lean`, `bean_bridge/CuBeanAdaCert.lean`): Machine-checked proofs (zero `sorryAx`) of XOR swizzle involutions, `sm_70/sm_80/sm_89/sm_90` fragment bijections, 2-shuffle softmax row completeness, zero-SMEM register-shuffle/zero-shuffle `P` routing, and in-register `dS_T -> dS` backward transpose (`volta_reg_shfl_dS_transpose_exact`).
- **Generalized Ada/Ampere `sm_80/sm_89` FlexAttention + Volta `sm_70` FlashAttention-2 Evolvers**:
  - **Ada/Ampere Generalized FlexAttention** (`include/cubean/flex_attn_ada.h`, `orchestrator/evolve_flex_attn_ada.cu`): 23-coordinate native `mma.m16n8k16` DSL supporting **FP16 & BF16**, **GQA/MQA** (`Hq / Hkv`) with GQA-aligned L2 CTA scheduling (`gqaG`/`rgqaG`), **cross-attention** (`Nq != Nkv`), evolvable PTX `tanh.approx.f32` / `tanhf` / `ex2` tanh, algebraic soft-cap & ALiBi fusions, automatic 1- and 2-segment block-sparse KV skipping (`full`, `causal`, `sw`, `softcap_sw`, `alibi`, `sink_sw`), and arbitrary `.bean`-compiled `score_mod`/`mask_mod` (`custom_bean`).
  - **Ada/Ampere FlashAttention-2 Forward** (`include/cubean/sdpa_ampere_mma.h`, `orchestrator/evolve_sdpa_ada.cu`): 22-coordinate DSL with native `mma.m16n8k16.f32.f16.f16.f32`, streaming 4–8 reg `ldmatrix.x4/.trans`, zero-SMEM zero-shuffle in-register `S -> P` aliasing via `cvt.rn.f16x2.f32`, 5 `cp.async.cg/ca` KV pipelines, and 320-niche MAP-Elites QD.
  - **Volta Forward** (`include/cubean/sdpa_volta_hmma.h`, `orchestrator/evolve_sdpa_v100.cu`): 20-coordinate DSL, 320-niche MAP-Elites archive, decoupled per-niche spill/speed calibration.
  - **Volta Backward (`dQ, dK, dV`)** (`include/cubean/sdpa_bwd_volta_hmma.h`, `orchestrator/evolve_sdpa_bwd_v100.cu`): 18-coordinate DSL supporting both `SPLIT_2K` (zero-atomic 2-kernel) and `FUSED_1K` (5-GEMM in-register transpose + atomic `dQ`), 288-niche MAP-Elites archive, and 3-tensor Poison-`NaN` + canary FP64 backward oracle verification.
  - ~2.4–2.8 billion Tier-0 GPU PT-DHMC evaluations/sec paired with real NVRTC Tier-1 compilation, verification, and L2-flushed benchmarking.

## Ada Lovelace (`sm_89`) Generalized Bean-FlexAttention Results (15-Hour Dual-GPU Campaign)

15-hour dual-GPU campaign (**30 GPU-hours** across 6 flagship GQA 4:1 `Hq=16, Hkv=4` FlexAttention workloads — **216,157 real NVRTC-compiled, FP64-audited Tier-1 kernels**, **176,167 verified 0-spill**, ~115B Tier-0 PT-DHMC evaluations). Head-to-head **51-iteration interleaved `A/B/B/A` benchmark with `>= 2.5× L2` flush** (`160 MB` on RTX 4080 SUPER, `120 MB` on RTX 4070 Ti SUPER) vs **PyTorch `2.7.1+cu126` `torch.compile(flex_attention)` (Triton)** & **FlashAttention `v2.8.3.post2`** (**20/20 paired wins across both GPUs**, including zero-shot cross-GPU transfer):

| Workload (GQA 4:1 `Hq=16, Hkv=4`) | RTX 4080 SUPER (`sm_89`, 150W) | vs PyTorch `flex_attention` (4080S / 4070TiS) | vs **`flash-attn 2.8.3.post2`** (4080S / 4070TiS) | Evolved Schedule & Audit (`0 B` spill, Lean 4 `0 sorryAx`) |
| :--- | :---: | :---: | :---: | :--- |
| **Gemma-2 Soft-Cap + SW** (`BF16, D=128, W=1024, cap=50`) | **`0.390 ms`** (`77.07 TF`) | **`1.405×`** / **`1.390×`** | **`1.196×`** / **`1.179×`** | `Br=64 Bc=32 deep4 ptxTh rbhS4 lz=2 mr=168` (`32 KB`, 3 CTAs/SM, `err=4.5e-3`) |
| **Gemma-2 Soft-Cap + SW** (`BF16, D=64, W=1024, cap=50`) | **`0.199 ms`** (`75.71 TF`) | **`1.526×`** / **`1.543×`** | **`1.253×`** / **`1.231×`** | `Br=64 Bc=64 inter3 ptxTh rbhS4 lz=2 mr=144` (`24 KB`, `r=141`, `err=3.8e-3`) |
| **StreamingLLM Sinks + SW** (`FP16, D=128, S=64, W=1024`) | **`0.425 ms`** (`74.50 TF`) | **`1.255×`** / **`1.262×`** | N/A *(unsupported in FA-2)* | 2-segment block-sparse `Br=64 Bc=64 inter3 snk rbhS4` (`48 KB`, `err=5.3e-4`) |
| **ALiBi Causal** (`BF16, D=128, N=4096`) | **`0.823 ms`** (`83.49 TF`) | **`1.282×`** / **`1.245×`** | **`1.221×`** / **`1.201×`** | `Br=64 Bc=64 inter3 blk rgqaG mr=192` (`48 KB`, `err=5.0e-3`) |
| **Mistral/Qwen SW** (`FP16, D=128, W=512`) | **`0.228 ms`** (`70.54 TF`) | **`1.282×`** / **`1.263×`** | **`1.207×`** / **`1.176×`** | `Br=64 Bc=32 deep4 rgqaG lz=2 mr=168` (`32 KB`, 3 CTAs/SM, `err=5.3e-4`) |
| **Cross-Attention Causal** (`BF16, D=128, Nq=2048, Nkv=4096`) | **`0.221 ms`** (`77.71 TF`) | **`1.338×`** / **`1.386×`** | N/A *(bottom-right in FA-2)* | `Br=64 Bc=64 1buf blk rbhS4 mr=224` (`16 KB`, `err=3.5e-3`) |

- FlexAttention evolution curves, kernels, benchmark JSON & Lean 4 certs: `plots/run15h_flex_*_curve.png`, `checkpoints/run15h_flex_*_best.{cu,json}`, `checkpoints/run15h_flex_*_bean_cert.lean`, `checkpoints/run15h_flex_bench_results.json`, `scripts/bench_flex_vs_baselines.py`.

## Ada Lovelace (`sm_89`) RTX 4080 SUPER & RTX 4070 Ti SUPER (150W) FlashAttention-2 Results

2-hour dual-GPU evolution (`11,061` Tier-1 evals on RTX 4080 SUPER for `D=128`, `11,039` Tier-1 evals on RTX 4070 Ti SUPER for `D=64`; `22,100` real kernels & `11.77B` Tier-0 PT-DHMC evals total). Head-to-head **51-iteration interleaved `A/B/B/A` benchmark with `>= 2.5× L2` flush** (`160 MB` on RTX 4080 SUPER, `120 MB` on RTX 4070 Ti SUPER) vs **FlashAttention `v2.8.3.post2`** & **PyTorch `2.7.1+cu126`** SDPA:

| GPU (`sm_89`, 150W) | Workload (`Causal`) | vs **FlashAttention `2.8.3.post2`** | vs **PyTorch `CUDNN_ATTN`** | vs **PyTorch `FLASH_ATTN`** | vs **PyTorch `EFFICIENT`** | Audit (`0 B` spill, FP64 oracle) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **RTX 4080 SUPER** | `BH=16, N=4096, D=64` | **`1.147×`** (`0.466` vs `0.535 ms`) | **`1.107×`** | **`1.181×`** | **`1.345×`** | `regs=222`, `smem=32 KB`, `maxErr=2.90e-4` |
| **RTX 4080 SUPER** | `BH=16, N=4096, D=128` | **`1.115×`** (`1.113` vs `1.241 ms`; evo peak `99.86 TF`) | **`1.120×`** | **`1.132×`** | **`1.661×`** | `regs=222`, `smem=48 KB`, `maxErr=4.24e-4` |
| **RTX 4080 SUPER** | Zero-shot `N=2048` (`D=64 / 128`) | **`1.207×` / `1.135×`** | **`1.051×` / `1.116×`** | **`1.125×` / `1.158×`** | **`1.215×` / `1.617×`** | Exact parity with FA-2.8.3 on `N=137, 512` |
| **RTX 4070 Ti SUPER** | `BH=16, N=4096, D=64` | **`1.254×`** (`0.488` vs `0.612 ms`; evo peak `80.85 TF`) | **`1.239×`** | **`1.278×`** | **`1.456×`** | `regs=232`, `smem=16 KB`, `maxErr=2.90e-4` |
| **RTX 4070 Ti SUPER** | `BH=16, N=4096, D=128` | **`1.102×`** (`1.243` vs `1.370 ms`) | **`1.118×`** | **`1.119×`** | **`1.643×`** | `regs=222`, `smem=48 KB`, `maxErr=4.24e-4` |
| **RTX 4070 Ti SUPER** | Zero-shot `N=2048` (`D=64 / 128`) | **`1.058×` / `1.208×`** | **`1.012×` / `1.186×`** | **`1.069×` / `1.204×`** | **`1.190×` / `1.749×`** | Exact parity with FA-2.8.3 on `N=137, 512` |

- Ada evolution curves & kernels: `plots/run2h_ada_d{64,128}_causal_curve.{png,svg}`, `checkpoints/run2h_ada_d{64,128}_causal_best.cu`, `scripts/bench_ada_vs_flashattn.py`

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

# Build upstream GitHub Bean (Lean 4 core + CUDA runner) & certify evolved Ada SDPA kernels:
make bean_build
make bean_test

# Evolve & Lean-certify directly from a .bean FlashAttention specification:
python3 bean_bridge/evolve_bean_sdpa.py bean_bridge/flash_attn_causal_f16.bean --BH 16 --N 4096 --D 128 --duration-sec 7200 --gpu 0

# Run Generalized Ada/Ampere FlexAttention evolution (Gemma-2 softcap+SW, StreamingLLM sinks+SW, ALiBi, GQA, BF16/FP16):
./build/evolve_flex_attn_ada --mode softcap_sw --dtype bf16 --Hq 16 --Hkv 4 --N 4096 --D 128 --window 1024 --softcap 50.0 --duration-sec 18000 --t0-gpu 0 --t1-gpu 0
./build/evolve_flex_attn_ada --mode sink_sw    --dtype fp16 --Hq 16 --Hkv 4 --N 4096 --D 128 --window 1024 --sinks 64 --duration-sec 18000 --t0-gpu 0 --t1-gpu 0

# Certify any .bean FlexAttention spec (AST FP64 oracle + bean_run_cuda + Lean 4 0 sorryAx):
python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_softcap_sw_bf16.bean --D 128 --gpu 0
python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_custom_quad_f16.bean --D 128 --gpu 0

# Run Ampere/Ada sm_80/sm_89 FlashAttention-2 Forward evolution (2 hours, D=128 causal on GPU 0 & D=64 on GPU 1):
./build/evolve_sdpa_ada --BH 16 --N 4096 --D 128 --causal 1 --duration-sec 7200 --batch 8 --t0-gpu 0 --t1-gpu 0
./build/evolve_sdpa_ada --BH 16 --N 4096 --D 64  --causal 1 --duration-sec 7200 --batch 8 --t0-gpu 1 --t1-gpu 1

# Run Volta FlashAttention-2 Forward evolution (1 hour, D=64 causal):
./build/evolve_sdpa_v100 --BH 16 --N 4096 --D 64 --causal 1 --duration-sec 3600 --batch 8

# Run Volta FlashAttention-2 Backward evolution (2 hours, D=64 causal):
./build/evolve_sdpa_bwd_v100 --BH 16 --N 4096 --D 64 --causal 1 --duration-sec 7200 --batch 8

# Plot evolution history (pure Python 3 stdlib — no matplotlib/PIL required):
python3 scripts/plot_evolution.py checkpoints/run2h_bwd_d64_causal_history.csv --out-prefix plots/run2h_bwd_d64_causal --ascii
```

See [DESIGN.md](DESIGN.md) for the full architecture and anti-reward-hacking specification.
