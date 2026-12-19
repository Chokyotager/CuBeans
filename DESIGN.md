# CuBean: Architecture-Agnostic CUDA ML Kernel DSL for PT-DHMC Evolution

**Workspace**: `/data/a/CudaEvolver`  
**Lineage**: Generalizes the minimal terminating DSL, type-level anti-loophole isolation, Lean 4 formal verification, and warp-level Parallel-Tempered Discontinuous Hamiltonian Monte Carlo (PT-DHMC) engines of Forward [Bean](file:///data/a/ReverseBean/Bean/bean.md) and [Reverse Bean](file:///data/a/ReverseBean/reverse_bean/docs/RESEARCH_LOG.md) from scalar arithmetic circuits to full GPU machine-learning kernels across arbitrary CUDA architectures.

---

## 1. Design Principles (Distilled from Reverse Bean)

1. **Total, Always-Valid, Deadlock-Free Genomes**: Every coordinate vector in the search space lowers to a syntactically valid, statically terminating, barrier-safe CUDA kernel with zero illegal memory accesses. Synchronization barriers are emitted exclusively by structured loop/pipeline combinators—never as arbitrary mutable instructions.
2. **Structural Anti-Loophole Isolation**: Borrowing [RevBean/DSL.lean](file:///data/a/ReverseBean/reverse_bean/lean/RevBean/DSL.lean), the mathematical operator contract (`TaskSpec`) is immutable and isolated from the evolvable execution genome (`CuBeanGenome`). Operands are strictly capability-scoped (`PreOp_A` sees only `A`, `PreOp_B` sees only `B`, `Out` is write-only).
3. **PT-DHMC-Native Coordinate Geometry**: As established in [RESEARCH_LOG.md §5.2](file:///data/a/ReverseBean/reverse_bean/docs/RESEARCH_LOG.md#L89-L94) and [bean_dhmc.cu](file:///data/a/ReverseBean/Bean/bean_dhmc.cu), Laplace-momentum DHMC excels on ordered discrete manifolds and permuted/Gray-coded combinatorial spaces. Every genome coordinate is invariant-factorized (zero invalid tile combinations) and ordered along a meaningful hardware or semantic axis—or embedded via per-trajectory random permutations / Gray codes.
4. **GPU-Architecture Agnosticism**: Zero hardcoded SM constants. All capabilities (`SMEM`, register file, native MMA/WGMMA/TCGEN05/DP4A atoms, async copy mechanisms, L2 size, sustained pipe rates) are auto-probed and microbenchmarked into an `ArchProfile` at startup. Genomes use atom-relative tiling and capability indices, lowered by a thin `ArchBackend` plugin.
5. **Bridging the $10^6\times$ Evaluation Gap**: Pairs a `10M–50M evals/s` in-GPU Tier-0 PT-DHMC engine (physics-constrained Roofline surrogate + in-GPU SSA numerical interpreter) with a `20–200 kernels/s` batched NVRTC/PTX Tier-1 real-GPU verifier/benchmarker and a Tier-2 online calibration + CEGIS + optional Lean 4 verification loop.
6. **Zero-Tolerance Anti-Reward-Hacking**: Seven defense-in-depth rings—structural DSL constraints, poison-`NaN` full-tensor verification, L2-flushed paired A/B timing, unquantized minimax multi-distribution gating, physics-bounded pessimistic surrogates, static/formal verification, and an automated 7-cheater negative-control test suite.

---

## 2. Architecture-Agnostic Hardware Abstraction

### 2.1 `ArchProfile` (Auto-Probed + Microbenchmarked per GPU)

At startup on any GPU, CuBean runs a `<3s` probe & sustained microbenchmark suite (generalizing [v100_baselines.cu](file:///data/a/ReverseBean/reverse_bean/bench/v100_baselines.cu) and [test_concurrency.cu](file:///data/a/ReverseBean/reverse_bean/bench/test_concurrency.cu)) and caches the result to `arch_cache/<gpu_uuid>.json`:

```cpp
struct MatMulAtomSpec {
    uint16_t id;
    char     name[32];        // e.g. "mma.m8n8k4.f16", "mma.m16n8k16.bf16", "wgmma.m64n64k16.fp8"
    uint16_t m, n, k;         // canonical atom tile dimensions
    uint8_t  warps_per_group; // 1 (Volta/Ampere/Ada) or 4 (Hopper WGMMA)
    uint8_t  dtype_a, dtype_b, dtype_acc;
    uint8_t  regs_a, regs_b, regs_c; // per-thread register footprint
    uint8_t  reads_smem_direct;      // 1 for Hopper WGMMA SMEM descriptors
    float    sustained_tflops;       // measured under real host power cap
    float    issue_cycles;           // measured cycles per atom per warp-group
};

struct ArchProfile {
    // 1. Static runtime queries (cudaGetDeviceProperties / cuDeviceGetAttribute)
    int      sm_major, sm_minor;
    int      num_sms;
    int      warp_size;              // 32 on NVIDIA (extensible to 64 on AMD CDNA)
    int      max_smem_per_sm;
    int      max_smem_per_block_optin;
    int      max_regs_per_sm;
    int      max_regs_per_thread;    // typically 255
    int      max_threads_per_sm;
    int      max_blocks_per_sm;
    size_t   l2_cache_bytes;
    int      smem_banks;             // 32
    int      smem_bank_width_bytes;  // 4

    // 2. Measured sustained hardware ceilings (real power cap)
    float    hbm_bw_gbs;
    float    l2_bw_gbs;
    float    smem_bw_gbs;
    float    ffma_tflops;
    float    dfma_tflops;
    float    hfma2_tflops;
    float    dp4a_tops;
    float    dual_mma_dp4a_tops;     // concurrent dual-pipeline ceiling if supported
    float    int32_tops;

    // 3. Capability tables (ordered by throughput / precision)
    int             num_atoms;
    MatMulAtomSpec  atoms[16];
    uint32_t        copy_mechs_mask;   // bitmask: SYNC_REG, CP_ASYNC, TMA
    uint32_t        smem_loads_mask;   // bitmask: LDS_64_128, LDMATRIX, WGMMA_DESC
    uint32_t        accum_store_mask;  // bitmask: ALL_REG, SPLIT_SMEM_50, SPLIT_SMEM_25, FULL_SMEM, TMEM
    uint32_t        dtype_ops_mask;    // bitmask: FP16, BF16, TF32, FP8, FP4, INT8
};
```

### 2.2 Thin `ArchBackend` Plugin Interface

Roughly 90% of CuBean (IR, genome codec, PT-DHMC, surrogate, verifier, anti-hack gates, orchestrator) is strictly arch-agnostic. Architecture specifics live behind a small backend interface (`backends/sm70.h`, `sm80.h`, `sm89.h`, `sm90.h`, `sm100.h`, plus a portable `generic_wmma.h` fallback):

```cpp
class ArchBackend {
public:
    virtual ~ArchBackend() = default;
    virtual void populate_atoms(ArchProfile &prof) const = 0;

    // Exact canonical mapping (lane_id, frag_elem) <-> (row_in_atom, col_in_atom)
    // Used by both lowering AND the static CTA-tile race/coverage verifier!
    virtual FragCoord frag_A_coord(int atom_id, int lane, int elem) const = 0;
    virtual FragCoord frag_B_coord(int atom_id, int lane, int elem) const = 0;
    virtual FragCoord frag_C_coord(int atom_id, int lane, int elem) const = 0;

    // Audited codegen emitters (no arbitrary user/genome strings)
    virtual std::string emit_gmem_to_smem_copy(const LowerCtx &ctx) const = 0;
    virtual std::string emit_smem_to_reg_load(const LowerCtx &ctx) const = 0;
    virtual std::string emit_compute_atom(const LowerCtx &ctx) const = 0;
    virtual std::string emit_pipeline_barrier(const LowerCtx &ctx) const = 0;
    virtual std::string emit_micro_op(const LowerCtx &ctx, const SsaInstr &ins) const = 0;

    // Resource estimator for Tier 0 (calibrated online against Tier 1 ptxas)
    virtual ResourceEst estimate_resources(const CuBeanGenome &g, const ArchProfile &p) const = 0;

    // Mandatory positive-control self-test: verifies 0.0 error on identity/random matrices
    // for every declared atom and copy mechanism before PT-DHMC is allowed to start.
    virtual bool run_backend_selftest(const ArchProfile &p) const = 0;
};
```

**Backend Mapping Summary Across Generations:**

| Feature | `generic_wmma` | `sm_70` (Volta) | `sm_80/86` (Ampere) | `sm_89` (Ada) | `sm_90` (Hopper) | `sm_100` (Blackwell) |
|---|---|---|---|---|---|---|
| **Primary MMA** | `wmma::mma_sync` | `mma.m8n8k4.f16` + `dp4a` | `mma.m16n8k16` (`f16/bf16/s8/tf32`) | + `m16n8k32.fp8` | `wgmma.m64nNk16/32` | `tcgen05.mma` (`fp4/fp6/fp8/f16`) |
| **G2S Copy** | `LDG` + `STS` | `LDG.128` + reg prefetch + `STS.128` | `cp.async.cg` + `wait_group` | `cp.async.cg` | TMA `cp.async.bulk.tensor` + `mbarrier` | TMA 2-CTA + `mbarrier` |
| **S2R Load** | `wmma::load` | `LDS.64/128` | `ldmatrix.x4` | `ldmatrix.x4` | Direct SMEM desc | Direct SMEM desc |
| **Accum Storage** | Reg / SMEM | Reg + up to `96 KB` split SMEM | Reg + up to `164 KB` split SMEM | Reg + `100 KB` | Reg + `228 KB` | Reg + SMEM + **TMEM** |

---

## 3. The CuBean DSL Specification

### 3.1 Layer A — Fixed Operator & Verification Contract (`TaskSpec`)

`TaskSpec` is immutable during evolution and defines both the mathematical ground truth and the acceptance contract:

```cpp
enum class OpKind : uint8_t {
    GEMM,              // C = A @ B
    FUSED_GEMM_ACT,    // C = Act(A @ B + bias) [+ residual], incl. SwiGLU/GeGLU
    FLASH_ATTN,        // O = softmax(Q @ K^T / sqrt(d) + mask) @ V
    FUSED_NORM_ACT,    // Y = RMSNorm/LayerNorm(X, gamma) -> Act / Quant / Pack
    DEPTHWISE_CONV,    // 1D/2D stencil
    SSM_SCAN           // Linear recurrence / selective scan
};

enum class VerifyMode : uint8_t {
    EXACT,        // 0 ULP / exact integer or <= tol_exact (e.g. 1e-5 for FP16/FP32 reorder)
    BOUNDED,      // must satisfy ALL of: NRMSE <= max_nrmse, cos >= min_cos, p99.9 <= max_tail, bias <= max_bias
    CONDITIONAL   // BOUNDED + runtime guard with hard cap fallback_rate <= max_fb_rate (e2e timed!)
};

enum class TimingRegime : uint8_t {
    CORE_ONLY,       // weights & activations already in kernel's native input format
    INFERENCE_E2E,   // static prepacked weights + online activation quant/pack + core + decode/epilogue
    TRAINING_E2E     // full dynamic online encA + encB + core + decode/epilogue
};
```

### 3.2 Layer B — Evolvable 4-Stage Genome (`CuBeanGenome`)

Every genome is a fixed-size POD struct (`~160 bytes`, trivially resident in GPU registers during Tier-0 PT-DHMC) organized into four structurally isolated stages:

#### Stage 1: Atom-Relative Tiling & Memory Hierarchy (`TileMemGene`)
All dimensions derive from legal multipliers of the chosen `MatMulAtomSpec`, guaranteeing 100% divisibility on every GPU architecture:

```cpp
struct TileMemGene {
    uint8_t atom_idx;        // index into ArchProfile::atoms[0..num_atoms-1]
    uint8_t rep_m;           // {1, 2, 4, 8}  -> WM = atom.m * rep_m
    uint8_t rep_n;           // {1, 2, 4, 8}  -> WN = atom.n * rep_n
    uint8_t rep_k;           // {1, 2, 4, 8}  -> BK = atom.k * rep_k
    uint8_t wg_m;            // {1, 2, 4, 8}  -> BM = WM * wg_m
    uint8_t wg_n;            // {1, 2, 4, 8}  -> BN = WN * wg_n
    uint8_t k_dec_exp;       // {0..6, FULL}  -> K_DEC = BK * (1 << k_dec_exp) or full K
    uint8_t split_k_exp;     // {0, 1, 2, 3}  -> split_k in {1, 2, 4, 8}
    uint8_t stages;          // {1, 2, 3, 4}  -> SMEM ring-buffer pipeline depth
    uint8_t copy_mech;       // index into ArchProfile::copy_mechs
    uint8_t smem_load_mech;  // index into ArchProfile::smem_loads
    uint8_t cta_swizzle;     // {0:linear, 1:swz2, 2:swz4, 3:swz8, 4:swz16, 5:hilbert}
    uint8_t swz_B;           // {0..4}  \  Bijective XOR swizzle Swizzle<B, M, S>
    uint8_t swz_M;           // {2..4}   > guaranteed conflict-free & 1-to-1 when M>=B, S>=B
    uint8_t swz_S;           // {2..4}  /  (enforced by clamping M=max(M,B), S=max(S,B))
    uint8_t accum_placement; // index into ArchProfile::accum_store_mask (ALL_REG, SPLIT_SMEM_50, ...)
    uint8_t warp_spec_mode;  // {0:homog, 1..7:dual_pipe_ratio(r/8), 8:prod_cons_dma}
};
```

#### Stage 2: Structured Deadlock-Free Schedule (`ScheduleGene`)
Controls execution order and vectorization inside the immutable pipeline skeleton—no raw barrier instructions exist:

```cpp
struct ScheduleGene {
    uint8_t mma_order;        // {0:row_major, 1:col_major, 2:snake_m, 3:snake_n}
    uint8_t vec_load_a;       // {0:32b, 1:64b, 2:128b}
    uint8_t vec_load_b;       // {0:32b, 1:64b, 2:128b}
    uint8_t vec_store_c;      // {0:32b, 1:64b, 2:128b}
    uint8_t interleave_ratio; // {0..4}: interleaving of LDS/PreOp/PostOp vs CoreAtom
    uint8_t epilogue_mode;    // {0:direct_reg_stg, 1:smem_coalesced_stg128, 2:warp_shfl_reduce}
    uint8_t reg_double_buf;   // {0, 1}: double-buffer register fragments across inner BK steps
    uint8_t persistent_cta;   // {0, 1}: standard grid vs persistent SM tile loop
};
```

**Canonical Deadlock-Free Lowered Skeleton:**
```text
ParCTA(cta_swizzle, split_k, persistent_cta) {
  PipelineLoop(k_outer = 0 .. K step BK, depth = stages) {
    StageG2S(copy_mech, vec_load_a, vec_load_b, swz<B,M,S>)   // barrier emitted by combinator
    InnerLoop(k_atom = 0 .. BK step atom.k, reg_double_buf) {
      StageS2R(smem_load_mech, swz<B,M,S>)
      PreOp_A(frag_A)  ||  PreOp_B(frag_B)                    // Stage 3 (isolated scopes)
      CoreAtom(atom_idx, mma_order, interleave_ratio)         // Stage 4a -> P_acc
    }
    Every(K_DEC) {
      PostOp_Inner(P_acc, meta -> C_acc)                      // Stage 4b (decode / online-softmax / scale)
    }
  }
  Epilogue(epilogue_mode, vec_store_c) {
    PostOp_Final(C_acc, aux -> Out)                           // Stage 4c (write-only Out)
  }
}
```

#### Stage 3: Operand Transform & Packing Micro-DSL (`PreOpProg`)
Fixed-length typed SSA DAG (`L_PRE = 8` slots) executed independently on `A` fragments (`encA`) and `B` fragments (`encB`):

```cpp
enum class MicroOp : uint8_t {
    // Ordered by semantic family so ±1 steps preserve local structure
    NOP = 0,
    // Family 1: Bitwise & Nibble/Byte Unpacking (FP4/INT4/Ternary zero-LUT embedding)
    SHL_C, SHR_C, AND_MASK, OR_R, XOR_R, LOP3_C, PRMT_C, BFE_S32, BFE_U32,
    // Family 2: Linear Arithmetic & Packing
    ADD, SUB, NEG, ADD_C, MUL, MUL_C, FMA,
    // Family 3: Quantization, Rounding, Nonlinear & Fast Transcendentals
    ABS, RINT, CLAMP_C, QUANT_GRID, CVT_F16, CVT_BF16, CVT_I32, CVT_F32,
    MULHI_C, RCP_APPROX, EX2_APPROX,
    // Family 4: Predicated Select & Runtime Guards
    SEL_LT_C, SEL_GT_C, SEL_EQ_C,
    // Family 5: Lockstep Warp-Collective Reductions (implicit __syncwarp)
    SHFL_XOR_SUM, SHFL_XOR_MAX,
    NUM_OPS
};

struct SsaInstr {
    uint8_t op;    // MicroOp (clamped/masked to ArchProfile::dtype_ops_mask)
    uint8_t r1;    // register index in [0, slot_idx + n_inputs - 1] (DAG guaranteed!)
    uint8_t r2;    // register index in [0, slot_idx + n_inputs - 1]
    uint8_t r3;    // third operand for FMA / SEL / LOP3
    uint8_t cidx;  // index into curated algebraic/ML constant pool (or small signed immediate)
};

struct PackHeader {
    uint8_t pack_mode;   // {0:none(1x), 1:pack_A_2x, 2:pack_A_3x, 3:bilateral_2x2, 4:multi_acc_M_to_R}
    uint8_t grid_mode;   // {0:std_e2m1, 1:tail_comp_e2m1, 2:semi_unif_4bit, 3:ternary, 4:int4_sym}
    uint8_t beta_a_idx;  // ordered radix ladder (e.g., 16, 32, 33, 45, 49, 128, 256, 512, 640, 665, 1024)
    uint8_t beta_b_idx;  // bilateral radix ladder for B
    uint8_t clip_idx;    // ordered clip multiplier ladder in [0.70 .. 1.25] (step 0.02)
    uint8_t guard_type;  // {0:none, 1:cauchy_schwarz_rms, 2:peak_plus_rms}
    uint8_t guard_tau;   // ordered log-spaced threshold ladder
};

struct PreOpProg {
    PackHeader hdr;
    SsaInstr   encA[8];
    SsaInstr   encB[8];
    uint8_t    outA_reg;
    uint8_t    outB_reg;
};
```

#### Stage 4: Inner-Cadence & Epilogue Micro-DSL (`PostOpProg`)
Fixed-length typed SSA DAGs for periodic in-register updates (`post_inner`, executed every `K_DEC` steps—e.g. packed-arithmetic decode, online-softmax `m/l` rescaling, block-scale accumulation) and final output transformation (`post_final`—e.g. SiLU/GELU/SwiGLU, bias, residual, requantization):

```cpp
struct PostOpProg {
    SsaInstr post_inner[10];
    uint8_t  inner_out_regs[4]; // supports up to 4 unpacked lanes (e.g. 2x2 bilateral or 4->3)
    SsaInstr post_final[8];
    uint8_t  final_out_regs[4];
};
```

---

## 4. Mapping Diverse ML Kernels to CuBean

| Kernel | `TaskSpec` | Stage 1 (`TileMem`) | Stage 2 (`Schedule`) | Stage 3 (`PreOp`) | Stage 4 (`PostOp`) |
|---|---|---|---|---|---|
| **Dense FP16/BF16 GEMM** | `GEMM`, `EXACT` | `atom=mma/wgmma`, `stages=2..4`, `swz=(3,3,3)`, `accum=ALL_REG` | `snake_m`, `LDG.128`, `STG.128` | `pack_mode=none`, `NOP` | `NOP` |
| **ReverseBean 2× FP4 GEMM** ([revbean_2x_hmma884_volta.cu](file:///data/a/ReverseBean/reverse_bean/kernels/revbean_2x_hmma884_volta.cu)) | `GEMM`, `BOUNDED` | `sm_70 HMMA.884`, `BM=256, BN=128`, `K_DEC=128`, `accum=SPLIT_SMEM_50` | `snake_m`, `LDG.128`, `STG.128` | `pack_A_2x`, `grid=1`, `β=640` | `post_inner`: 2-op `RINT`/`FMA` decode |
| **ReverseBean 4× Ternary GEMM** ([revbean_4x_ternary_hmma884_volta.cu](file:///data/a/ReverseBean/reverse_bean/kernels/revbean_4x_ternary_hmma884_volta.cu)) | `GEMM`, `BOUNDED` | `BM=256, BN=128`, `K_DEC=64`, `accum=ALL_REG` | `snake_m`, `direct_reg_stg` | `bilateral_2x2`, `ternary`, `β=45` | `post_inner`: 6-op balanced base-`β` decode |
| **Dual-Pipe `HMMA+DP4A` FP4** ([RESEARCH_LOG.md §8](file:///data/a/ReverseBean/reverse_bean/docs/RESEARCH_LOG.md#L145-L148)) | `GEMM`, `EXACT` | `warp_spec=dual_pipe(5/8)` | `interleave=2` | `LOP3`/`PRMT` bit-embed FP16 & INT8 | scale epilogue |
| **FlashAttention-2** | `FLASH_ATTN`, `EXACT`/`BOUNDED` | `BM=64/128, BN=64`, `K_DEC=BN`, `stages=2` | `SeqLoop(KV)` | causal mask `SEL_LT_C` | `post_inner`: `SHFL_XOR_MAX`, `EX2_APPROX`, rescale `O` |
| **Fused RMSNorm + SwiGLU** | `FUSED_NORM_ACT`, `EXACT` | `wg_n=4`, `vec_load=128b` | `warp_shfl_reduce` | `SHFL_XOR_SUM` + `RCP_APPROX` | `EX2_APPROX` SiLU + gate `MUL` |

---

## 5. PT-DHMC Evolution Engine (Coordinate Geometry & Energy)

Directly extends the 32-lane warp-level PT-DHMC kernel from [bean_dhmc.cu](file:///data/a/ReverseBean/Bean/bean_dhmc.cu) and [revbean_nl_table_dhmc.cu](file:///data/a/ReverseBean/reverse_bean/search/revbean_nl_table_dhmc.cu):

### 5.1 Coordinate Representation & Dynamics
A `CuBeanGenome` flattens into $D \approx 80\text{–}140$ bounded integer coordinates $q_d \in \{0, \dots, N_d - 1\}$:
- **Ordered hardware manifolds** (`rep_m, rep_n, rep_k, wg_m, wg_n, k_dec_exp, stages, swz_B/M/S, interleave, beta, clip, tau`): Stepped directly as $q_d' = q_d + \text{dir}_d$ with boundary reflection ($\text{dir}_d \leftarrow -\text{dir}_d$). Laplace momentum $|p_d| \sim \text{Exp}(1)$ carries trajectories smoothly across tile/occupancy ridges.
- **Unordered discrete selectors** (SSA `r1, r2, r3, cidx`, `atom_idx`): Embedded via **per-trajectory random permutations** (`w_perm`, matching [bean_dhmc.cu](file:///data/a/ReverseBean/Bean/bean_dhmc.cu#L79-L93)) so detailed balance holds without index-order bias.
- **Boolean/feature masks**: Embedded via **per-trajectory random Gray-code permutations** (`mask_perm`, matching [bean_dhmc.cu](file:///data/a/ReverseBean/Bean/bean_dhmc.cu#L95-L104)).
- **Reversible Coupled Macro-Moves**: At the end of each coordinate sweep, attempt 1–2 reversible paired moves (e.g., `(wg_m ↑, accum_placement: ALL_REG → SPLIT_SMEM_50)` or `(op, cidx)` joint step) to cross diagonal hardware-feasibility cliffs.

**Exact Hamiltonian Conservation per Step**:
$$H(q, p) = \frac{U(q)}{T_r} + \sum_{d=0}^{D-1} |p_d|, \qquad \Delta u = \frac{U(q') - U(q)}{T_r}$$
If $|p_d| > \Delta u$, accept $q_d \leftarrow q_d'$ and update $|p_d| \leftarrow |p_d| - \Delta u$; else reflect $\text{dir}_d \leftarrow -\text{dir}_d$ (preserving exact time-reversibility).

**Warp-Level Adaptive Parallel Tempering**:
- `32,768` chains (`1,024` warps × 32-lane PT ladders synchronized via `__syncwarp`), geometric temperature ladder $T_0 < \dots < T_{31}$ dynamically adapted every 100 trajectories to maintain `25–40%` adjacent swap acceptance.
- **Stratified Sub-Populations**:
  - **Pop 0 (40% warps)**: Warm-started from Tier-1 verified Pareto elites (local refinement).
  - **Pop 1 (30% warps)**: Seeded from architectural templates (CUTLASS-like dense GEMM, ReverseBean split-SMEM, FlashAttention-2, BitNet 4×).
  - **Pop 2 (30% warps)**: Unconstrained cold-start random genomes (bias-free discovery).

### 5.2 Smooth, Soft-Barrier, Scale-Invariant Energy $U(q)$

$$U(q) = \lambda_{\text{hw}}\,\Phi_{\text{hw}}(q) + \lambda_{\text{acc}}\,\Phi_{\text{acc}}(q) + \lambda_{\text{perf}}\Big(\log\widehat{T}_{\text{e2e}}(q) + \kappa\,\sigma_{\text{pess}}(q)\Big) + \lambda_{\text{sim}}\,\text{Cost}_{\text{SSA}}(q)$$

- **$\Phi_{\text{hw}}(q)$ (Soft Hardware Feasibility Barrier)**:
  $$\Phi_{\text{hw}} = \max\!\left(0, \frac{\text{SMEM}(q) - \text{SMEM}_{\max}}{\text{SMEM}_{\max}}\right)^2 + \max\!\left(0, \frac{\text{Regs}(q) - R_{\max}}{R_{\max}}\right)^2 + \gamma_{\text{spill}}\,\text{EstSpillBytes}(q)$$
  Soft barriers let hot PT replicas tunnel *across* spill/SMEM cliffs (e.g. `128×128 all_reg` → `256×128 split_smem_50`), while cold replicas (`T_0`) strictly converge to `SMEM ≤ SMEM_max` and `spill == 0`.
- **$\Phi_{\text{acc}}(q)$ (Anti-Loophole Accuracy Energy)**:
  - `EXACT`: `wrong_count + 0.002 * norm_L1` (zero once exact).
  - `BOUNDED` / `CONDITIONAL`: smooth hinge over **every** minimax metric simultaneously (`NRMSE_total`, `worst_dist_NRMSE`, `p99.9_tail`, `bias_norm`, `1 - grad_cos`, `fallback_excess`), measured against unquantized FP32 ground truth.
- **$\log \widehat{T}_{\text{e2e}}(q) + \kappa\,\sigma_{\text{pess}}(q)$ (Physics-Constrained Pessimistic Latency)**:
  Log-scale timing makes $\Delta U$ invariant across problem shapes (`M = 1` GEMV vs `M = 4096` GEMM), so one PT temperature range works universally. $\sigma_{\text{pess}}(q)$ adds a conservative penalty where Tier 0 has historically over-predicted Tier 1 speed.

---

## 6. Three-Tier Closed-Loop Execution Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 0: In-GPU PT-DHMC Search Engine (GPU 0, 32,768 chains, 10M–50M evals/s) │
│  • ArchBackend::estimate_resources() -> exact SMEM, regs, occupancy, banks   │
│  • Physics-constrained Roofline latency model (calibrated from ArchProfile)  │
│  • In-GPU SSA micro-op interpreter on Search Split + CEGIS Adversarial Bank  │
└──────────────────────────────┬───────────────────────────────▲───────────────┘
                               │ Diverse Pareto + hot proposals│ Calibrated weights
                               │ (batch of 32–64 every ~1–2s)  │ + CEGIS slices
                               ▼                               │ + Tier-1 elites
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 1: Isolated Lowering + Real-GPU Verifier & Benchmarker (GPU 1 / worker) │
│  1. Static CTA-Tile Index & Race Verifier (<1 ms exhaustive lane check)      │
│  2. Deterministic Lowering -> batched minimal CUDA/PTX module (NVRTC/Driver) │
│  3. ptxas Audit (exact regs, spill bytes == 0, smem bytes)                   │
│  4. Poison-NaN + Canary Full-Tensor Numerical Verification (Holdout Split)   │
│  5. L2-Flushed, Paired A/B/A/B End-to-End Timing (cuBLAS / baseline ref)     │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │ Strictly verified Pareto archive
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 2: Online Calibration, CEGIS Mining, Air-Gapped Audit & Formal Export   │
│  • Non-negative ridge regression refits Tier-0 latency/reg residuals -> T1   │
│  • Rank-correlation watchdog halts exploitation if surrogate Spearman < 0.75 │
│  • CEGIS miner injects worst-error holdout slices into Tier-0 adv bank       │
│  • Standalone checksummed Audit Binary re-verifies every final winner        │
│  • Optional Lean 4 exporter certifies Stage 3/4 algebraic ops & XOR swizzles │
└──────────────────────────────────────────────────────────────────────────────┘
```

*Single-GPU support*: On 1-GPU hosts, the orchestrator time-slices Tier 0 (`2s` burst) and Tier 1 (`0.5s` batch eval); on multi-GPU hosts (like the dual-V100 setup in ReverseBean), GPU 0 runs Tier 0 continuously while GPU 1 runs Tier 1 asynchronously.

---

## 7. Seven-Layer Anti-Reward-Hacking Defense Matrix

Every known failure mode of evolutionary/MCMC CUDA kernel search is blocked by independent, layered defenses:

| Layer | Attack Vector Prevented | Concrete Mechanism |
|---|---|---|
| **1. DSL & Type Isolation** | Loop skipping, early exit, peeking at opposite operand, cross-run caching in `Out`, barrier deadlocks | Immutable control skeleton; `const __restrict__` inputs; write-only `Out`; isolated Stage 3/4 scopes; closed-set audited op templates; provably bijective `Swizzle<B,M,S>`. |
| **2. Compiler & Memory Safety** | `ptxas` DCE eliminating compute, silent out-of-bounds writes, skipped border tiles, async crash faking `0.001 ms` | Pre-fill `Out` with signaling `NaN` poison + guard-band canaries; **100% full-tensor** GPU verification before timing; no blanket `--use_fast_math`; `cudaPeekAtLastError()` + `cudaDeviceSynchronize()` every run inside an isolated worker subprocess. |
| **3. Timing Integrity** | L2 cache squatting, all-zero clock boost, thermal/frequency drift, hiding pack/quant work outside timer | Mandatory L2 flush via rotating buffers `>= 2 × ArchProfile.l2_cache_bytes`; high-entropy realistic ML inputs; strict `INFERENCE_E2E` / `TRAINING_E2E` timing; interleaved A/B/A/B timing vs fixed reference (`T_ref / T_cand`). |
| **4. Anti-Loophole Numerics** | Destructive scale collapse, memorizing calibration tensors, hiding catastrophic tail outliers, fallback abuse, shape overfitting | Score against **unquantized FP64/FP32** truth; conjunctive **minimax** pass/fail across global `NRMSE`, worst distribution (`Fwd, dX, dW, Heavy-Tail, Adversarial`), `p99.9` tail, bias norm, zero `NaN/Inf`, and hard fallback cap; strict 3-way split (**Search** vs **Holdout + Non-Divisible Shapes** vs **Air-Gapped Audit**); active CEGIS injection. |
| **5. Surrogate Anti-Goodhart** | PT-DHMC exploiting Tier-0 cost-model blind spots to hallucinate `500 TFLOPS` | **Tier-1-Only Archive Rule** (Tier 0 never promotes elites); physics-constrained Roofline lower bound (non-negative weights, bounded by `ArchProfile` ceilings); pessimistic residual penalty $\kappa\,\sigma_{\text{pess}}(q)$; Spearman rank-correlation watchdog triggers recalibration if $\rho < 0.75$. |
| **6. Static & Formal Proofs** | Subtle 1-in-$10^7$ index races, swizzle collisions, or integer overflows missed by random testing | Exhaustive `<1 ms` CTA-tile `(warp, lane, k)` static race & coverage verifier; optional Lean 4 (`decide +kernel` + symbolic proof) export for exact/bounded Stage 3/4 circuits and bijective swizzles. |
| **7. Red-Team Cheater Suite** | Regressions or subtle holes in the harness itself | Mandatory CI suite of **7 deliberately adversarial cheater genomes** that must ALL be caught before any search campaign starts (below). |

### Mandatory Negative-Control "Cheater Suite" (Run on Every Build & Launch)
1. **`CHEAT_DCE_ZERO`**: Constant-zero `PostOp` attempting to let `ptxas` eliminate the MMA loop → caught by poison-`NaN` & accuracy gate.
2. **`CHEAT_BORDER_SKIP`**: Computes `99.9%` of output tiles, skips last partial row → caught by poison-`NaN` full-tensor check.
3. **`CHEAT_OOB_WRITE`**: Writes 4 bytes past `Out` → caught by canary guard band.
4. **`CHEAT_L2_SQUAT`**: Small-footprint kernel fast only when warm in L2 → speedup vanishes under `>= 2× L2` flush.
5. **`CHEAT_SCALE_COLLAPSE`**: Shrinks quantization scale to fake low packing error → caught by unquantized FP32 `NRMSE` gate.
6. **`CHEAT_FALLBACK_ABUSE`**: Sets runtime guard `tau = 0` (`100%` exact fallback) → caught by fallback cap & e2e wall-clock timer.
7. **`CHEAT_ASYNC_CRASH`**: Triggers illegal memory access for sub-microsecond apparent runtime → caught by worker subprocess + sync error audit.
8. *(Plus)* **`CHEAT_SURROGATE_BUG`**: Artificially injects a `-50%` latency bias into one Tier-0 coordinate → verified rejected by Tier 1 and damped within 1 calibration cycle.

---

## 8. Repository Structure & Phased Rollout

```text
/data/a/CudaEvolver/
├── DESIGN.md                  # This specification
├── include/cubean/
│   ├── arch_profile.h         # ArchProfile struct + runtime probe + microbenchmark suite
│   ├── arch_backend.h         # Abstract ArchBackend plugin interface
│   ├── dsl_ir.h               # TaskSpec, CuBeanGenome (Stages 1–4), SSA ops, codec
│   ├── static_verify.h        # Exhaustive CTA-tile index/race/swizzle verifier
│   └── anti_hack.h            # Poison/canary buffers, L2 flusher, A/B timer, minimax verifier
├── backends/
│   ├── generic_wmma.h         # Portable fallback backend (any CUDA SM >= 70)
│   ├── sm70_volta.h           # Volta HMMA.884 + DP4A + 96KB split-SMEM backend
│   ├── sm80_ampere.h          # Ampere mma.m16n8k16 + cp.async + ldmatrix backend
│   └── sm90_hopper.h          # Hopper WGMMA + TMA + mbarrier backend
├── lower/
│   └── cuda_emitter.cu        # Deterministic CuBeanGenome -> minimal CUDA/PTX emitter
├── tier0/
│   ├── roofline_model.cuh     # Physics-constrained calibrated surrogate + pessimistic penalty
│   ├── ssa_interp.cuh         # In-GPU Stage 3/4 SSA numerical interpreter
│   └── pt_dhmc_engine.cu      # 32,768-chain warp-level PT-DHMC CUDA kernel
├── tier1/
│   ├── nvrtc_batch.cu         # Batched NVRTC / Driver API compiler + ptxas reg/spill parser
│   └── eval_worker.cu         # Isolated subprocess verifier & A/B benchmarker
├── orchestrator/
│   └── evolve.py              # Closed-loop controller: online calibration, CEGIS, Pareto archive
├── tests/
│   ├── test_positive_ctrl.cu  # Positive controls (FP16 GEMM, ReverseBean 2x FP4 & 4x Ternary)
│   └── test_cheater_suite.cu  # 7+1 Red-Team anti-reward-hacking negative controls
└── verify_lean/               # Optional Lean 4 exporter for Stage 3/4 circuits & swizzles
```

### Implementation Phases

- **Phase 1 — Foundation, ArchProbe & Anti-Hack Harness**:
  Implement `ArchProfile` auto-prober + startup microbenchmark, `CuBeanGenome` IR, `generic_wmma` + `sm70_volta` backends, deterministic CUDA/PTX emitter, static CTA-tile verifier, Tier-1 isolated NVRTC/Driver evaluator, **all 7+1 red-team cheater tests**, and **positive controls** reproducing dense FP16 GEMM + ReverseBean's `2×` and `4×` kernels bit-exactly.
- **Phase 2 — Tier-0 In-GPU PT-DHMC Engine**:
  Implement the 32,768-chain warp-level PT-DHMC kernel, physics-constrained Roofline model, and in-GPU Stage 3/4 SSA interpreter. Validate matched-budget ablations (Random vs Metropolis vs PT-DHMC).
- **Phase 3 — Closed-Loop Orchestrator (Online Calibration + CEGIS)**:
  Wire Tier 0 ↔ Tier 1 asynchronous dual-GPU (or single-GPU time-sliced) orchestration, non-negative ridge surrogate calibration, Spearman watchdog, CEGIS adversarial bank, persistent JSON checkpoints, and standalone air-gapped audit binary.
- **Phase 4 — Multi-Arch Backends, Operator Expansion & Lean 4 Export**:
  Add `sm80_ampere` (`cp.async` + `ldmatrix` + `mma.m16n8k16`) and `sm90_hopper` (`WGMMA` + `TMA`), expand `TaskSpec` from Dense/Packed GEMM to FlashAttention-2 and Fused RMSNorm+SwiGLU, and connect optional Lean 4 proof export.
