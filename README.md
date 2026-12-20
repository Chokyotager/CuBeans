# CuBean (CuBeans) — Comprehensive GPU Kernel Optimisation Suite

**CuBean** is a modular, automated GPU kernel evolution and formal verification suite built on unmodified upstream **[Bean](https://github.com/Chokyotager/Bean)** (`v0.2`, `ded6831`), combining **Parallel-Tempered Discontinuous Hamiltonian Monte Carlo (PT-DHMC)** + **MAP-Elites Quality-Diversity**, defense-in-depth **anti-reward-hacking** auditing, **Lean 4 `strict_v1`** compiler-correctness proofs (`0 sorryAx`), and **Lean 4 + FP64 PyTorch autograd** mathematical-specification proofs (`0 sorryAx`).

## Architecture (Migrated to Upstream Bean `ded6831` / `v0.2`)

- **Immutable Mathematical Specs (`specs/`)**: Pure-math, parameterized `.bean` and lossless `.gbean` v2 specifications frozen by SHA-256 `spec_hash` during schedule search.
- **Two-Layer Formal & Numerical Verification**:
  - **Compiler Correctness (`cubean/bean_engine.py`, `external/Bean`)**: Unmodified upstream Bean `ded6831` (`v0.2`) proves the emitted CUDA refines the `.bean` AST (`strict_v1`, `0 sorryAx`) across multi-dtype (`bf16`/`f16`/`f32`) and `i32` mode specializations, lossless `.gbean` v2 encoding, and multi-schedule Pareto `.cuh`/PyTorch bundles (`bean_bundle.py`).
  - **Mathematical Specification Correctness (`verify/CuBeanMathSpecs.lean`, `tests/test_math_specs.py`)**:
    - `verify/CuBeanMathSpecs.lean`: **32 Lean 4 Core theorems** (`Lean.Grind.CommRing`, **`0 sorryAx`**, zero custom axioms) proving RoPE orthogonality/norm preservation/adjoint, exact analytical first-order VJPs for SwiGLU, GeGLU, RMSNorm/Gemma, Modulated RMSNorm, LayerNorm, Softmax, LogSoftmax, shift-invariances, unified Cross-Entropy & FLCE gradients, KL/Reverse-KL/Generalized-JSD derivatives, GRPO/DAPO k3-KL & DPO label-smoothing cancellation, Generalized FlexAttention backward (`dQ`/`dK`/`dV`/`Delta`), Fused AdamW & Muon Newton-Schulz symmetry/quintic polynomial, and GRN-v3 Conv4+SiLU, single-pass recurrent step, Stage-3 `dR`, HeadRMSNorm+SiLU, and exact 2-step **WY chunkwise $\equiv$ recurrent equivalence**.
    - `tests/test_math_specs.py`: Independent **FP64 PyTorch + `torch.autograd.grad` + GRN-v3 reference** adversarial stress suite (extreme `±50` logits, zero-variance constant rows, irregular prime shapes, every `i32` mode/branch) verifying all **54 `.bean` specs** directly against compiled CUDA execution.
- **High-Throughput Multi-GPU Schedule Evolver (`cubean/evolver.py`, `cubean/gpu_worker.py`, `tier1/cubean_evo_worker.cu`)**:
  - Always compares **Seed vs Matched-Budget Random Search vs PT-DHMC + MAP-Elites QD** (default `budget = 4,096` -> `8,192` total evals on large spaces, auto-exhaustive when `total_space <= budget`), optimizing **multi-shape geometric-mean latency** across `bench_shapes` and exporting regime-dispatched `WorkloadRule(dim_bounds=...)` Pareto bundles.
  - Persistent CUDA contexts, VRAM-resident fixtures, GPU-side 16 KB canary + FP32-oracle reduction, fat-CUBIN NVRTC batching (`k_per_tu=6`), pipelined `>= 2.6× L2`-flushed event-array timing, and two-stage screen/confirm evaluation (`137 – 332 evals/s`, `97% – 100%` GPU duty).
  - Enforces `0 B` spill/lmem, Poison-NaN + 16 KB canary guard bands, aligned/irregular (prime)/unseen held-out shapes, and Lean 4 `strict_v1` IEEE FP contracts.
- **L2-Flushed Benchmark & Gradient Suite (`cubean/bench.py`, `scripts/bench_p1_vs_liger.py`)**:
  - Compiles any Bean-evolved CUDA kernel into an in-process `.so` for zero-copy PyTorch CUDA tensor execution (`data_ptr()`), verifying independent FP64 PyTorch forward references and FP64 autograd gradients alongside 51-iteration interleaved `A/B/B/A` timing with `256 MB` (`>= 4× L2`) cache flush.
- **Machine-Readable 18-Section Registry (`registry/kernels.json`, `cubean/registry.py`)**:
  - Tracks all **634 kernels** across Sections 01–18 (including GRN-v3 reference `https://github.com/Chokyotager/GatedRelayNet`), distinguishing **compiler correctness (`strict_v1_lean`)** from **mathematical specification correctness (`math_ref_verified`)**.
- **Clean Minimal Layout (`archive/`)**: Legacy pre-Bean & Volta code/checkpoints are preserved cleanly under `archive/`.

---

## P1 Liger-Equivalent Suite Results (`strict_v1` Lean 4 Certified, `0 sorryAx`)

Every P1 kernel below is synthesized from a clean 10–30 line `.bean` spec, exported as a lossless `.gbean` v2 + verified multi-dtype (`bf16`/`f16`/`f32`) Pareto `.cuh`/PyTorch bundle (`export/p1/`), verified against independent FP64 PyTorch & autograd on aligned/irregular/unseen shapes, and benchmarked with **51-iteration interleaved `A/B/B/A` timing + `256 MB` L2 flush** against PyTorch `2.7.1+cu126` Eager, `torch.compile` (Inductor), and **Liger Kernel `0.8.7`**:

| Kernel (`BF16`, Lean 4 `strict_v1` `0 sorryAx`, `0 B` spill) | RTX 4080 SUPER (BW) | vs PyTorch Eager (4080S / 4070TiS) | vs `torch.compile` (4080S / 4070TiS) | vs **Liger `0.8.7`** (4080S / 4070TiS) |
| :--- | :---: | :---: | :---: | :---: |
| **`cross_entropy_fwd_bwd`** (`2048×32768`) | **`0.639 ms`** (`630.1 GB/s`) | **`2.11×`** / **`2.07×`** | — | **`1.064×`** / **`1.083×`** |
| **`rmsnorm_bwd`** (`4096×4096`, `dX+dW`) | **`0.186 ms`** (`540.3 GB/s`) | **`16.34×`** / **`17.10×`** | **`1.396×`** / **`1.519×`** | **`1.044×`** / **`1.016×`** |
| **`residual_rmsnorm_fwd`** (`4096×4096`) | **`0.221 ms`** (`606.9 GB/s`) | **`4.52×`** / **`4.86×`** | **`1.032×`** / `0.974×` | **`1.011×`** / `0.978×` |
| **`qknorm_rope_fwd`** (`64×2048×2×64`) | **`0.121 ms`** (`559.7 GB/s`) | **`11.12×`** / **`11.15×`** | **`1.356×`** / **`1.274×`** | *(no Liger fused op)* |
| **`rmsnorm_fwd`** (`4096×4096`, + Gemma offset) | **`0.116 ms`** (`580.0 GB/s`) | **`7.38×`** / **`7.82×`** | `0.976×` / `0.926×` | `0.982×` / `0.918×` |
| **`layernorm_fwd`** (`4096×4096`) | **`0.115 ms`** (`585.3 GB/s`) | **`1.03×`** / **`1.00×`** | `0.990×` / `0.941×` | `0.991×` / `0.941×` |
| **`layernorm_bwd`** (`4096×4096`, `dX+dW+dB`) | **`0.218 ms`** (`461.7 GB/s`) | **`1.98×`** / **`1.82×`** | — | `0.922×` / `0.808×` |
| **`modulated_rmsnorm_fwd`** (`4096×4096`) | **`0.254 ms`** (`528.6 GB/s`) | **`8.43×`** / **`8.96×`** | `0.843×` / `0.911×` | `0.876×` / `0.931×` |
| **`swiglu_fwd`** (`4096×11008`) | **`0.477 ms`** (`566.9 GB/s`) | **`1.51×`** / **`1.35×`** | `0.912×` / `0.814×` | `0.901×` / `0.818×` |
| **`swiglu_bwd`** (`4096×11008`, `dG+dU`) | **`0.732 ms`** (`615.8 GB/s`) | **`12.11×`** / **`12.29×`** | `0.997×` / `0.995×` | `0.982×` / `0.986×` |
| **`geglu_fwd`** (`4096×11008`) | **`0.449 ms`** (`602.0 GB/s`) | **`1.61×`** / **`1.53×`** | `0.968×` / `0.922×` | `0.978×` / `0.926×` |
| **`geglu_bwd`** (`4096×11008`, `dG+dU`) | **`0.732 ms`** (`615.8 GB/s`) | **`24.13×`** / **`24.40×`** | `0.996×` / `0.995×` | `0.989×` / `0.982×` |
| **`rope_fwd`** (`64×2048×2×64`) | **`0.116 ms`** (`584.7 GB/s`) | **`3.26×`** / **`3.91×`** | `0.983×` / `0.959×` | **`1.598×` BW** / **`1.860×` BW** |
| **`rope_bwd`** (`64×2048×2×64`) | **`0.116 ms`** (`584.5 GB/s`) | **`3.26×`** / **`3.90×`** | `0.991×` / `0.959×` | **`1.593×` BW** / **`1.851×` BW** |
| **`softmax_fwd`** (`4096×4096`, + Scaled/Log) | **`0.116 ms`** (`580.0 GB/s`) | **`1.14×`** / **`1.21×`** | `0.956×` / `0.909×` | `0.956×` / `0.926×` |
| **`softmax_bwd`** (`4096×4096`) | **`0.182 ms`** (`552.3 GB/s`) | **`1.64×`** / **`1.71×`** | `0.912×` / `0.924×` | `0.916×` / `0.929×` |

- Evolution reports (seed vs matched-random vs PT-DHMC + Pareto fronts): `checkpoints/p1_*_report.json`
- Multi-dtype (`bf16`/`f16`/`f32`) strict_v1 Pareto `.cuh` + PyTorch bundles: `export/p1/`
- Full benchmark JSONs: `checkpoints/p1_bench_gpu0.json`, `checkpoints/p1_bench_gpu1.json`

---

## P0 Regression Champions: Ada (`sm_89`) Generalized Bean-FlexAttention (15-Hour Dual-GPU Campaign)

**30 GPU-hours** across 6 flagship GQA 4:1 (`Hq=16, Hkv=4`) workloads (**216,157 real Tier-1 kernels**, **176,167 verified 0-spill**, **20/20 L2-flushed 51-iter paired wins** across RTX 4080 SUPER & RTX 4070 Ti SUPER). Also exported as a single drop-in header (`export/cubean_flex_attention.cuh`) and native 4D Bean v2 spec (`specs/attention/gqa_flex_attention.bean`, `export/gqa_flex_attention.gbean`):

| Workload (GQA 4:1 `Hq=16, Hkv=4`) | RTX 4080 SUPER (`sm_89`, 150W) | vs PyTorch `flex_attention` (4080S / 4070TiS) | vs **`flash-attn 2.8.3.post2`** (4080S / 4070TiS) |
| :--- | :---: | :---: | :---: |
| **Gemma-2 Soft-Cap + SW** (`BF16, D=128, W=1024, cap=50`) | **`0.390 ms`** (`77.07 TF`) | **`1.405×`** / **`1.390×`** | **`1.196×`** / **`1.179×`** |
| **Gemma-2 Soft-Cap + SW** (`BF16, D=64, W=1024, cap=50`) | **`0.199 ms`** (`75.71 TF`) | **`1.526×`** / **`1.543×`** | **`1.253×`** / **`1.231×`** |
| **StreamingLLM Sinks + SW** (`FP16, D=128, S=64, W=1024`) | **`0.425 ms`** (`74.50 TF`) | **`1.255×`** / **`1.262×`** | N/A |
| **ALiBi Causal** (`BF16, D=128, N=4096`) | **`0.823 ms`** (`83.49 TF`) | **`1.282×`** / **`1.245×`** | **`1.221×`** / **`1.201×`** |
| **Mistral/Qwen SW** (`FP16, D=128, W=512`) | **`0.228 ms`** (`70.54 TF`) | **`1.282×`** / **`1.263×`** | **`1.207×`** / **`1.176×`** |
| **Cross-Attention Causal** (`BF16, D=128, Nq=2048, Nkv=4096`) | **`0.221 ms`** (`77.71 TF`) | **`1.338×`** / **`1.386×`** | N/A |

---

## Quick Start

```bash
# Build CuBean core + upstream Bean Lean core & CUDA runtime
make bean_build

# Run full verification: Lean 4 math-spec proofs + FP64 PyTorch autograd + P0 regression + registry audit
make test
make math_lean
make math_specs
python3 -m cubean status
python3 -m cubean audit

# Verify any .bean/.gbean spec (0-spill CUDA + Lean 4 strict_v1)
python3 -m cubean verify specs/norm/rmsnorm_fwd.bean --dims R=37,D=131 --scalars eps=1e-5,weight_offset=0.0 --dtype bf16 --strict

# Evolve any .bean/.gbean spec (PT-DHMC + MAP-Elites vs Seed & Matched-Budget Random Search)
python3 -m cubean evolve specs/pos/qknorm_rope_fwd.bean \
  --out-prefix my_qknorm_rope --dtype bf16 \
  --aligned BH=4,T=32,Dh=32 --irregular BH=5,T=29,Dh=37 --unseen BH=3,T=41,Dh=48 \
  --bench BH=64,T=2048,Dh=64 --scalars eps=1e-5,weight_offset=0.0 --budget 16 --gpu 0
```
