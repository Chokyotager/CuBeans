# CuBeans (`cubeans`) — Evolutionarily Optimised, Formally Verified GPU ML Kernel Library

**CuBeans** is a PyTorch-native Python package and automated GPU kernel evolution suite powered by unmodified upstream **[Bean](https://github.com/Chokyotager/Bean)** (`v0.4-alpha`). Instead of shipping architecture-locked fat binaries or hand-written CUDA, CuBeans packages **162 pure-math `.bean` / `.gbean` kernel specifications** (**161/162 — 99.4% evolved with `0 B` register spill**), compiles them natively on the host GPU via upstream Bean into a persistent disk cache (`~/.cache/cubeans`), and exposes drop-in `torch.library` ops, `nn.Module` layers, `torch.compile` integration, Liger/HuggingFace/vLLM hooks, automated mixed-precision/sparsity/memory Pareto search, and full PT-EMC + Surrogate MAP-Elites evolution (including native FP8/INT8/FP4 NVRTC evaluation).

---

## Highlights (Verified on RTX 4080 SUPER `sm_89`)

| Workload / Primitive | Precision | CuBeans | Baseline (`torch.compile()`) | Speedup / Memory Win |
|---|---|---:|---:|---:|
| **AF3 / OpenBind-0 `PairformerBlock`** (`N=600, C=128`) | BF16 | **59.88 ms** | 146.42 ms *(225.75 ms eager)* | **2.45×** (`3.77×` vs eager) |
| **AF3 Block-Sparse `AtomBlockPairAttention`** (`S=5, 4096 atoms, 32×128`) | BF16 | **0.068 ms** | 6.72 ms *(10.65 ms eager)* | **99×** (`157×` vs eager) |
| **DeepSeek `MLAAbsorbedDecode`** (`T=2048`) | BF16 / FP8 KV | **0.11 ms** | 2.38 ms (unabsorbed) | **21.6×** & **8.9–71×** less KV |
| **Speculative Tree Attention** (`K=8..16` @ 75% accept) | BF16 (bit-exact) | **5.15–11.0×** | `K=1` decode | **5.15–11.0×** |
| **Cascade Shared-Prefix Attention** (`2-way LSE merge`) | BF16 (bit-exact) | **2.94–5.79×** | full recompute | **2.94–5.79×** & **13–43×** less KV |
| **Multi-LoRA Batched Linear** (`32 adapters`) | BF16 (bit-exact) | **0.476 ms** | 1.654 ms | **3.47×** |
| **Varlen Packed FlashAttention** (Training Fwd+Bwd) | BF16 (bit-exact) | **2.71×** | padded `torch.compile()` | **2.71×** (`0.00000` diff) |
| **Chunked SSD / Mamba-2 Parallel Scan** (`T=16K` Fwd+Bwd) | BF16 | **2.06×** vs FA2 | sequential scan | **492×** vs sequential |
| **Chunked GRPO KL + Entropy Loss** (`V=128K, BT=4096`) | BF16 (bit-exact) | **895 MB** | 4,266 MB | **4.8×** less peak VRAM |
| **MXFP4 / NVFP4 Decode GEMV** (`sm_89`) | FP4 weights | **0.104 ms** | 0.131 ms (cuBLAS BF16) | **1.26×** & **3.76×** smaller weights |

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
| Optimised `.bean`/`.gbean` library (`162` specs, `161` evolved) | | ✅ |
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

# 1. Drop-in model acceleration + Pareto mixed-precision / sparsity / memory search
model = cubeans.compile(
    model,
    mode="default",          # "default" | "autotune" | "max-autotune"
    dtype="bf16",            # "auto" | "bf16" | "fp16" | "fp32"
    precision="auto",        # "auto" | "fp8" | "pareto"
    sparsity="none",         # "none" | "auto" | "pareto"
    use_torch_compile=True,  # compose CuBeans kernels + Inductor glue fusion
    fallback="pytorch",      # 4-tier graceful fallback
)

# 2. Bit-exact LLM inference/training & structural biology modules
attn  = cubeans.nn.VarlenFlashAttention()
tree  = cubeans.nn.SpeculativeTreeAttention()
lora  = cubeans.nn.MultiLoRALinear(4096, 4096, max_adapters=32, rank=16)
mla   = cubeans.nn.MLAAbsorbedDecode(d_nope=128, d_pe=64, d_c=512, num_heads=16)
pair  = cubeans.nn.PairformerBlock(c_z=128, c_hidden_tri=128, num_heads=4, head_dim=32)
atom  = cubeans.nn.AtomBlockPairAttention()

# 3. Host autotuning & hardware-in-the-loop evolution (PT-EMC + Surrogate MAP-Elites)
cubeans.autotune("norm/rmsnorm_fwd", shapes={"R": 4096, "D": 4096}, dtype="bf16")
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
│   ├── __init__.py             # Spec discovery & resolution (dev checkout + PyPI wheel bundled specs)
│   └── catalog.json            # 162 specs (161/162 evolved, 0 B register spill)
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
├── mega/                       # 3-megakernel split & persistent DAG compilation via Bean v0.4
├── integrations/               # cubeans.compile, HuggingFace, Liger-compat, vLLM hooks
├── evolve/                     # SurrogateMAPElites, evolve_megakernel, evolve_precision/sparsity/memory
└── bench/                      # Interleaved A/B/B/A L2-flushed competitor benchmarks
```

---

## Verification & Testing

- **Mathematical Specification Proofs ([verify/CuBeanMathSpecs.lean](file:///data/c/CuBeans/verify/CuBeanMathSpecs.lean))**: **75 Lean 4 Core theorems** (`0 sorryAx`, `0 warnings`, standard axioms `{propext, Classical.choice, Quot.sound}`).
- **Compiler Correctness**: Upstream Bean Lean 4 `strict_v1` translation validation (`verify_strict=True`), enforced `0 B` register spill gate, GPU-side 16 KB canary + poison-NaN + FP64 oracle auditing, and `torch.autograd.grad` numerical parity tests.

```bash
make math_lean                                    # 75/75 Lean 4 mathematical-spec proofs (0 sorryAx)
pytest -v tests/test_cubeans_package.py           # Full cubeans package GPU verification
pytest -v tests/test_model_training.py            # End-to-end Mini-Llama training + benchmark parity
```

## License

MIT — see [LICENSE](file:///data/c/CuBeans/LICENSE).
