# CuBeans (`cubeans`) — Evolutionarily Optimised, Formally Verified GPU ML Kernel Library

**CuBeans** is a PyTorch-native Python package and automated GPU kernel evolution suite powered by unmodified upstream **[Bean](https://github.com/Chokyotager/Bean)** (`v0.3`). Instead of shipping architecture-locked fat binaries, CuBeans packages **143 pure-math `.bean` / `.gbean` kernel specifications** (with **110+ harvested 0-spill evolved schedules**), compiles them natively on the host GPU via upstream Bean into a persistent disk cache (`~/.cache/cubeans`), and exposes drop-in `torch.library` ops, `nn.Module` layers, `torch.compile` integration, Liger/HuggingFace/vLLM hooks, host autotuning, and full PT-EMC + MAP-Elites evolution.

---

## Bean vs. CuBeans Responsibility Boundary

| Responsibility | Bean | CuBeans |
|---|:---:|:---:|
| Language, type system and genome ISA | ✅ | |
| Formal compiler correctness (`strict_v1`, `CertifiedOpt`) | ✅ | |
| Verified autodiff (`VJP.lean`) | ✅ | |
| CUDA, ROCm, CPU and Triton emission | ✅ | |
| Hardware-aware scheduling primitives | ✅ | |
| Compiler fuzzing (`BeanFuzz`) | ✅ | |
| Generic kernel export and ABI | ✅ | |
| Evolutionary kernel optimisation | | ✅ |
| Optimised kernel library | | ✅ |
| PyTorch operator registration (`torch.ops.cubeans.*`) | | ✅ |
| Automatic hardware dispatch of evolved kernels | | ✅ |
| HuggingFace and vLLM integration | | ✅ |
| Drop-in Liger replacement | | ✅ |
| Performance benchmarking against competitors | | ✅ |

---

## Installation

```bash
# Editable install (uses upstream Bean from external/Bean or installed bean-lang)
pip install --no-build-isolation --no-deps -e .

# Optional: build Bean Lean 4 core + CUDA evolution worker
make bean_build
```

---

## Quick Start (Python API)

```python
import torch
import cubeans

# 1. Model-level acceleration (module patching + CuBeans+Inductor double-compilation)
model = cubeans.compile(
    model,
    mode="default",          # "default" | "autotune" | "max-autotune"
    dtype="bf16",            # "auto" | "bf16" | "fp16" | "fp32"
    precision="auto",        # "auto" | "fp8" (dynamic per-row FP8 E4M3 Tensor Cores!)
    use_torch_compile=True,  # compose CuBeans kernels + Inductor glue fusion
    verify_strict=False,     # True -> require Lean 4 strict_v1 before caching
    fallback="pytorch",      # "pytorch" (4-tier fallback) | "raise"
)

# Also usable directly as a torch.compile backend:
model = torch.compile(model, backend=cubeans.backend)

# 2. Drop-in Liger / HuggingFace / vLLM patching & nn.Module layers
cubeans.apply_to_model(model)                 # patches Llama/Qwen/Mistral/Gemma/DeepSeek layers
norm = cubeans.nn.RMSNorm(hidden_size=4096)   # backed by torch.ops.cubeans.rmsnorm_fwd/bwd
out  = cubeans.ops.flash_attention(q, k, v, causal=True)
flex = cubeans.ops.flex_attention(q, k, v, causal=True, window=256, sinks=4, softcap=50.0)

# 3. Fast host-machine autotuning (persists 0-spill winners to ~/.cache/cubeans/tuned/)
cubeans.autotune(model, example_inputs=(x,), cache=True)
cubeans.autotune("norm/rmsnorm_fwd", shapes={"R": 4096, "D": 4096}, dtype="bf16")

# 4. Full hardware-in-the-loop evolutionary optimisation (PT-EMC + MAP-Elites + anti-hack gates)
res = cubeans.evolve(
    "norm/rmsnorm_fwd",
    shapes=[{"R": 4096, "D": 4096}, {"R": 2048, "D": 8192}],
    dtype="bf16",
    budget=2048,
    verify_strict=True,
    export_gbean="my_rmsnorm.gbean",
)

# 5. Reproducible L2-flushed paired A/B benchmarking vs competitors
report = cubeans.benchmark(
    op="rmsnorm",
    baselines=["torch_eager", "torch_compile", "liger"],
)
print(report.summary())
```

### CLI

```bash
cubeans info                                       # Hardware, Bean version, catalog & cache stats
cubeans list --category norm                       # List packaged .bean/.gbean specs
cubeans autotune norm/rmsnorm_fwd --shapes R=4096,D=4096 --dtype bf16
cubeans benchmark flash_attention --baselines torch_sdpa,flash_attn --dtype bf16
cubeans cache --clear                              # Clear ~/.cache/cubeans compiled kernels
```

---

## Package Architecture

```text
cubeans/
├── __init__.py                 # compile, backend, apply_to_model, autotune, evolve, benchmark
├── cli.py                      # `cubeans` CLI entrypoint
├── library/
│   ├── __init__.py             # Spec discovery, resolution, and catalog builder (142 specs)
│   └── catalog.json            # Prepackaged spec hashes + harvested 0-spill evolved schedules
├── runtime/
│   ├── cache.py                # Persistent disk cache (~/.cache/cubeans/<bean_ver>/<arch>/...)
│   ├── dispatch.py             # Live HardwareSpec probe + 4-tier graceful fallback chain
│   └── jit.py                  # Upstream Bean host JIT + 0 B spill gate + optional Lean strict_v1
├── ops/
│   └── torch_ops.py            # torch.library custom ops (Meta/FakeTensor + autograd + CUDA streams)
├── nn/
│   └── __init__.py             # Drop-in RMSNorm, LayerNorm, SwiGLUMLP, GeGLUMLP, RoPE, FLCE, FlashAttention
├── integrations/
│   ├── compile_backend.py      # cubeans.compile(model) + torch.compile FX custom backend
│   ├── huggingface.py          # HuggingFace Transformers patching (Llama/Qwen/Mistral/Gemma/DeepSeek)
│   ├── liger_compat.py         # Drop-in Liger API (apply_cubeans_kernel_to_*, Liger* aliases)
│   └── vllm.py                 # vLLM custom-op hooks
├── evolve/
│   └── engine.py               # cubeans.autotune(...) + cubeans.evolve(...) (PT-EMC + MAP-Elites)
└── bench/
    └── __init__.py             # 51-iter interleaved A/B/B/A L2-flushed competitor benchmarks
```

### 4-Tier Graceful Fallback Chain

1. **Tier 1 (Host-matched)**: Local `~/.cache/cubeans/tuned/schedules.json` or exact `(arch, dtype)` evolved schedule in `cubeans/library/catalog.json`.
2. **Tier 2 (CertifiedOpt / Portfolio)**: Live upstream Bean `CertifiedOpt` (`1.01×`) selection or nearest cross-architecture schedule transfer.
3. **Tier 3 (Bean portable)**: Safe conservative upstream Bean lowering (`0 B` spill gated).
4. **Tier 4 (PyTorch eager)**: Reference PyTorch fallback with a one-time diagnostic warning when CUDA/nvcc, dtype, or shape is unsupported (`fallback="raise"` disables fallback).

---

## Verification & Testing

- **Mathematical Specification Proofs ([verify/CuBeanMathSpecs.lean](file:///data/c/CuBeans/verify/CuBeanMathSpecs.lean))**: **75 Lean 4 Core theorems** (`0 sorryAx`, `0 warnings`, standard axioms `{propext, Classical.choice, Quot.sound}`).
- **Compiler Correctness**: Upstream Bean Lean 4 `strict_v1` translation validation (`verify_strict=True`), enforced `0 B` register spill gate, and independent FP64 PyTorch + `torch.autograd.grad` numerical verification.

```bash
make math_lean                                    # 75/75 Lean 4 mathematical-spec proofs (0 sorryAx)
pytest -v tests/test_cubeans_package.py           # Full cubeans package GPU verification
pytest -v tests/test_model_training.py            # End-to-end Mini-Llama training + benchmark parity
python3 -u tests/test_new_primitives_v03.py       # 26 v0.3 primitive specs vs FP64 PyTorch
python3 -u tests/test_math_specs.py               # Full 89-spec FP64 differential suite
```
