# CuBeans (`cubeans`) — Evolutionarily Optimised, Formally Verified GPU ML Kernel Library

**CuBeans** is a PyTorch-native Python package and automated GPU kernel evolution suite powered by unmodified upstream **[Bean](https://github.com/Chokyotager/Bean)** (`v0.5.2`). Instead of shipping architecture-locked fat binaries or hand-written CUDA, CuBeans packages **182 pure-math `.bean` / `.gbean` kernel specifications** (**179/182 — 98.4% evolved with `0 B` register spill**), compiles them natively on the host GPU via upstream Bean into a persistent disk cache (`~/.cache/cubeans`), and exposes drop-in `torch.library` ops, `nn.Module` layers, `torch.compile` integration, Liger/HuggingFace/vLLM hooks, automated mixed-precision/sparsity/memory Pareto search, and full PT-EMC + Surrogate MAP-Elites evolution (including native FP8/INT8/FP4 NVRTC evaluation).

---

## Highlights — Speed & Memory Benchmarks (RTX 4080 SUPER `sm_89`)

CuBeans stacks with `torch.compile()` (PyTorch Inductor) **by default** (`use_torch_compile=True`, `fallback="torch_compile"`): matched ops dispatch to formally verified, `0 B`-spill Bean CUDA kernels while all surrounding glue and fallback ops are fused automatically by Inductor.

![CuBeans Speed & Memory Benchmarks vs PyTorch & torch.compile()](https://raw.githubusercontent.com/Chokyotager/CuBeans/main/docs/cubeans_benchmarks.png)

---

## Bean vs. CuBeans Responsibility Boundary

| Responsibility | Bean | CuBeans |
|---|:---:|:---:|
| Language, type system, megakernel IR and genome ISA | ✅ | |
| Formal compiler correctness (`strict_v1`, `MegaSound`, `CertifiedOpt`) | ✅ | |
| Verified autodiff (`VJP.lean`) | ✅ | |
| CUDA, ROCm, CPU and Triton emission | ✅ | |
| Hardware-aware scheduling primitives & fuzzing (`BeanFuzz`) | ✅ | |
| Evolutionary kernel, megakernel & policy optimisation | | ✅ |
| Optimised `.bean`/`.gbean` library (`182` specs, `179` evolved) | | ✅ |
| PyTorch operator registration (`torch.ops.cubeans.*`) & `nn.Module` layers | | ✅ |
| Automatic hardware dispatch & 4-tier graceful fallback | | ✅ |
| HuggingFace, Liger, vLLM & structural biology (`specs/bio/`) modules | | ✅ |
| Reproducible L2-flushed benchmarking against competitors | | ✅ |

---

## Installation

```bash
# Early alpha from PyPI (bundles all .bean/.gbean specs + evolved catalog)
pip install cubeans
pip install "cubeans[torch]"     # with PyTorch runtime

# Or editable install from source (uses external/Bean)
pip install --no-build-isolation --no-deps -e .
make build/libcubean_evo_worker.so   # optional: CUDA/NVRTC evolution worker (supports BF16/FP16/FP8/INT8/FP4)
```

---

## Quick Start (Python API)

```python
import torch
import cubeans

# 1. Drop-in model acceleration (stacks CuBeans kernels + torch.compile/Inductor by default!)
model = cubeans.compile(
    model,
    mode="default",            # "default" | "autotune" | "max-autotune" | "min-memory"
    dtype="bf16",              # "auto" | "bf16" | "fp16" | "fp32"
    precision="auto",          # "auto" | "fp8" | "pareto"
    sparsity="none",           # "none" | "auto" | "pareto"
    use_torch_compile=True,    # default True: stacks CuBeans kernels + Inductor glue/fallback fusion
    fallback="torch_compile",  # default "torch_compile" | "pytorch" | "raise"
)

# 2. Bit-exact LLM inference/training & structural biology modules
attn  = cubeans.nn.VarlenFlashAttention()
tree  = cubeans.nn.SpeculativeTreeAttention()
lora  = cubeans.nn.MultiLoRALinear(4096, 4096, max_adapters=32, rank=16)
mla   = cubeans.nn.MLAAbsorbedDecode(d_nope=128, d_pe=64, d_c=512, num_heads=16)
pair  = cubeans.nn.PairformerBlock(c_z=128, c_hidden_tri=128, num_heads=4, head_dim=32)
atom  = cubeans.nn.AtomBlockPairAttention()

# 3. Host autotuning & hardware-in-the-loop evolution (PT-EMC + Surrogate MAP-Elites)
cubeans.autotune("norm/rmsnorm_fwd_stats", shapes={"R": 4096, "D": 4096}, dtype="bf16")
res = cubeans.evolve(
    "bio/triangle_mult_contract_fp8_fwd",
    shapes=[{"C": 128, "N": 640}],
    dtype="native",
    budget=64,
    verify_strict=False,
)

# 4. Reproducible L2-flushed paired A/B benchmarking
report = cubeans.benchmark(op="rmsnorm", baselines=["torch_eager", "torch_compile", "liger"])
print(report.summary())
```

### CLI

```bash
cubeans info                                       # Hardware, Bean version, catalog & cache stats
cubeans list --category bio                        # List packaged .bean/.gbean specs
cubeans autotune norm/rmsnorm_fwd_stats --shapes R=4096,D=4096 --dtype bf16 \
    --objective balanced --optimizer pt_emc --candidates 32 --compile-workers 4 --seed 42
cubeans benchmark flash_attention --baselines torch_sdpa,flash_attn --dtype bf16
cubeans cache --clear                              # Clear ~/.cache/cubeans compiled kernels
```

### Reading an autotune result

Calling `cubeans.autotune` directly requires a CUDA device and NVCC. With
`cubeans.compile`, supplying example inputs on a host without those dependencies
issues a warning and keeps the requested graph optimizations. Set `fallback="raise"`
to require the tuner.

The candidate budget counts proposed schedules. When several proposals generate
identical CUDA, launcher code and launch geometry, CuBeans builds and times one
representative per run. Every proposal still receives feedback. The seed controls
the search and the private generator for sample tensors. A model forward used
to collect shapes may still draw random numbers. Measured times can vary between
runs. The DSA lightning indexer benchmarks its full score matrix by default.
Pass `scalars={"is_causal": 1}` for a causal workload.

The CLI returns JSON. `evaluated` counts successful measurements, `skipped_duplicates`
counts reused results, and `failures` groups rejected candidates by stage. If the default
schedule fails, `default_ms` and `speedup` are `null`. Use `--no-cache` to skip saving
the winner. Compiled kernels can still be reused.

If a module uses the same kernel at multiple sizes, the result keys include
dimensions, for example `norm/rmsnorm_fwd_stats:bf16:D=128,R=16`.

When strict verification rejects an automatically selected schedule, CuBeans warns
and tries the portable schedule under the same verification and spill requirements.
Explicit schedules and tuning candidates report their own failures without a retry.

---

## Package Architecture

```text
cubeans/
├── __init__.py                 # compile, backend, apply_to_model, autotune, evolve, benchmark
├── cli.py                      # `cubeans` CLI entrypoint
├── library/
│   ├── __init__.py             # Spec discovery & resolution (dev checkout + PyPI wheel bundled specs)
│   └── catalog.json            # 180 catalog entries, 179 with zero-spill schedules
├── runtime/
│   ├── cache.py                # Persistent disk cache (~/.cache/cubeans/<bean_ver>/<arch>/...)
│   ├── dispatch.py             # Live HardwareSpec probe + 4-tier graceful fallback chain
│   └── jit.py                  # Upstream Bean host JIT + 0 B spill gate + optional Lean strict_v1
├── ops/
│   ├── torch_ops.py            # torch.library custom ops (Meta/FakeTensor + autograd + CUDA streams)
│   └── bio_ops.py              # AF3 / OpenBind-0 / Boltz-2 Pairformer & Diffusion atom ops
├── nn/
│   ├── __init__.py             # Drop-in RMSNorm, LayerNorm, SwiGLUMLP, RoPE, FLCE, FlashAttention, FP8Linear
│   ├── exact.py                # VarlenFlashAttention, SpeculativeTree, MultiLoRA, Cascade, Paged, ChunkedGRPO
│   ├── sparse.py               # AdaptiveLinear (FP8/2:4), SparseMoE, FP8FusedSwiGLUMLP, Mamba2Scan, GRNScan
│   ├── ssm.py                  # ChunkedSSDAttention, MLAAbsorbedDecode
│   └── bio.py                  # PairformerBlock, TriangleAttention, TriangleMultiplication, AtomBlockPairAttention
├── mega/                       # 3-megakernel split & persistent DAG compilation via Bean v0.5.2
├── integrations/               # cubeans.compile, HuggingFace, Liger-compat, vLLM hooks
├── evolve/                     # SurrogateMAPElites, evolve_megakernel, evolve_precision/sparsity/memory
└── bench/                      # Interleaved A/B/B/A L2-flushed competitor benchmarks
```

---

## Verification & Testing

- **Mathematical Specification Proofs ([verify/CuBeanMathSpecs.lean](verify/CuBeanMathSpecs.lean))**: **75 Lean 4 Core theorems** (`0 sorryAx`, `0 warnings`, standard axioms `{propext, Classical.choice, Quot.sound}`).
- **Compiler Correctness**: Upstream Bean Lean 4 `strict_v1` translation validation (`verify_strict=True`), enforced `0 B` register spill gate, GPU-side 16 KB canary + poison-NaN + FP64 oracle auditing, and `torch.autograd.grad` numerical parity tests.

```bash
make math_lean                                    # 75/75 Lean 4 mathematical-spec proofs (0 sorryAx)
pytest -v tests/test_cubeans_package.py           # Full cubeans package GPU verification
pytest -v tests/test_model_training.py            # End-to-end Mini-Llama training + benchmark parity
```

## License

MIT — see [LICENSE](LICENSE).
