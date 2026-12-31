# CuBeans Design & Architecture

**Repository Layout**: paths below are relative to the repository root.

**Compiler & Formal Verifier Backend**: Unmodified upstream **[Bean](https://github.com/Chokyotager/Bean)** (`v0.5.2`).

---

## 1. Architectural Boundary: Bean vs. CuBeans

Compiler lowering, code emission, and formal compiler verification live strictly in **Bean**; evolutionary schedule search, the curated `.bean`/`.gbean` kernel library, PyTorch operator registration, runtime hardware dispatch, framework integrations, and competitor benchmarking live strictly in **CuBeans**:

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

## 2. `cubeans` Python Package Layout

```text
cubeans/
├── __init__.py                 # Top-level API: compile, backend, apply_to_model, autotune, evolve, benchmark
├── cli.py                      # `cubeans` CLI entrypoint
├── library/
│   ├── __init__.py             # Spec discovery, resolution, and catalog builder
│   └── catalog.json            # 180 specs (179 evolved) + harvested 0-spill schedules
├── runtime/
│   ├── cache.py                # Persistent disk cache (~/.cache/cubeans/<bean_ver>/<arch>/...)
│   ├── dispatch.py             # Live HardwareSpec probe + 4-tier graceful fallback chain
│   └── jit.py                  # Host JIT via upstream Bean + 0 B spill gate + optional Lean strict_v1
├── ops/
│   └── torch_ops.py            # torch.library custom ops (Meta/FakeTensor, autograd, CUDA streams)
├── nn/
│   └── __init__.py             # Drop-in nn.Module layers (RMSNorm, LayerNorm, SwiGLUMLP, RoPE, FLCE, FlashAttention)
├── integrations/
│   ├── compile_backend.py      # cubeans.compile(model) + torch.compile FX custom backend
│   ├── huggingface.py          # HuggingFace Transformers patching (Llama/Qwen/Mistral/Gemma/DeepSeek)
│   ├── liger_compat.py         # Drop-in Liger API (apply_cubeans_kernel_to_*, Liger* aliases)
│   └── vllm.py                 # vLLM custom-op hooks
├── evolve/
│   └── engine.py               # cubeans.autotune(...) + cubeans.evolve(...) (PT-EMC + MAP-Elites)
└── bench/
    └── __init__.py             # L2-flushed paired A/B competitor benchmarking
```

---

## 3. Host JIT Compilation & 4-Tier Graceful Fallback Chain

Wheels package kilobyte-sized `.bean` / `.gbean` specs instead of architecture-locked fat binaries. Kernels compile natively on first invocation via upstream Bean and are cached under `~/.cache/cubeans/kernels/<bean_ver>/<arch>/<spec_hash>_<sched_hash>_<dtype>.so` (`<1 ms` reload on subsequent runs). Every kernel passes a `0 B` register-spill gate (`--ptxas-options=-v`) and optional Lean 4 `strict_v1` verification before entering the cache.

Runtime dispatch follows a strict four-tier fallback chain:

1. **Tier 1 (Host-matched)**: Exact `(arch, dtype, regime)` schedule from `~/.cache/cubeans/tuned/schedules.json` or packaged `cubeans/library/catalog.json`.
2. **Tier 2 (CertifiedOpt / Portfolio)**: Live upstream Bean `CertifiedOpt` (`1.01×`) selection over the host's probed `HardwareSpec`, or nearest cross-architecture portfolio transfer.
3. **Tier 3 (Bean portable)**: Conservative upstream Bean default lowering (`0 B` spill gated).
4. **Tier 4 (PyTorch eager)**: Reference PyTorch fallback with a one-time diagnostic warning when CUDA/nvcc, dtype, or shape is unsupported (or raises immediately when `fallback="raise"`).

---

## 4. Non-Negotiable Verification & Anti-Hack Invariants

- **Zero manual CUDA kernels in CuBeans**: Every production kernel is lowered strictly from an immutable `.bean`/`.gbean` spec in `specs/` by upstream Bean.
- **Full PyTorch composability**: Ops are registered via `torch.library.custom_op` with `register_fake` and `register_autograd`, propagate the active CUDA stream, and introduce zero host-device synchronizations.
- **Defense-in-depth verification**:
  - **Mathematical specs**: 75 Lean 4 Core theorems in `verify/CuBeanMathSpecs.lean` (`0 sorryAx`, `0 warnings`, standard axioms only) + independent FP64 PyTorch and `torch.autograd.grad` differential tests.
  - **Compiler correctness**: Upstream Bean Lean 4 `strict_v1` proofs (`verify_strict=True`).
  - **Evolution anti-hack**: `0 B` spill gating, Poison-NaN + 16 KiB guard canaries (`tier1/cubean_evo_worker.cu`), aligned/irregular/unseen shapes, and L2-flushed paired A/B timing.
