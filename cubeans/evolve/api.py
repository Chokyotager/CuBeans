"""Unified CuBeans Lossy Evolution API (`cubeans.evolve.api`).

Provides three ergonomic frontends into ONE pure-Bean `.gbean v2` / `.cbean` evolution engine:
  1. `cubeans.evolve_op(ref, inputs, ...)` — pass ANY PyTorch callable (GEMM, Attention,
     custom fused MLP/Norm/elementwise via FX-to-`.bean` transpilation) or raw `.bean`/`.cbean`.
     `ref(*inputs)` + PyTorch autograd automatically serves as the exact ground-truth oracle.
  2. `cubeans.evolve_einsum("m k, n k -> m n", shapes=..., ...)` — terse einsum shorthand for
     pure tensor contractions (GEMM, transposed GEMM, batched matmul).
  3. `cubeans.compile(model, mode="lossy", ...)` — end-to-end model-level lossy compilation
     evolving or loading `.cbean` capsules for both linear GEMMs and attention layers.

Every evolved operator returns an `EvolvedOp`:
  - Immediately callable in PyTorch (`out = op(*args)`) with full autograd (`trainable=True`)
    and `@torch.library.custom_op` compatibility for `torch.compile` / `CUDAGraph`.
  - Exposes `.pareto`, `.select(max_rmse=..., min_cosine=...)`, `.fastest()`, `.cleanest()`.
  - Exports to and reloads from a portable verified Bean `v0.5.1` `.cbean` (`cbean 1`) file
    via `op.save("my_op.cbean")` and `cubeans.load_cbean("my_op.cbean")`.
"""

# Keep annotations evaluated for torch.library.infer_schema on PyTorch 2.5.

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import ensure_bean_on_path

ensure_bean_on_path()
from bean_ast import Param, parse_bean_source
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    format_cbean,
    parse_cbean_file,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source


# ============================================================================
# 1. Public Specs & Result Types
# ============================================================================

@dataclass(frozen=True)
class AccuracySpec:
    """Target accuracy, unbiasedness & trainability specification for lossy evolution.

    Default `"unbiased"` mode optimizes empirically validated, network-agnostic, zero-corpus
    training metrics across 3 universal adversarial tensor regimes (`iso`, `outlier`/`sharp_needle`,
    `tiny_1e-6`/`high_logit_tiny`):
      - `max_pers_bias`: worst-case multi-step cycle-averaged relative error (`||mean(Y_t) - Y_ref|| / ||Y_ref||`)
      - `max_log_norm`: worst-case cycle-averaged log-norm scale drift (`|log(||mean(Y_t)|| / ||Y_ref||)|`)
      - `max_step_log_norm`: worst-case single-step log-norm scale excursion
      - `max_adam_cycle`: worst-case cycle-averaged AdamW/EMA cosine error across legs & regimes
      - `max_muon_cycle`: worst-case cycle-averaged Muon NewtonSchulz5 polar-factor error (`dB`)
      - `max_step_var`: optional ceiling on single-step RMS variance ratio (`||g_t - g_ref|| / ||g_ref||`)
      - `max_fwd_err`: worst-case exact forward relative error (SDPA)

    Legacy single-matrix metrics (`max_rmse`, `min_cosine`, `max_val_loss_delta`) remain fully
    supported for generic FX ops and `mode="legacy"`.
    """

    max_rmse: Optional[float] = 0.50
    min_cosine: Optional[float] = 0.90
    max_val_loss_delta: Optional[float] = None
    require_trainable: bool = False
    require_zero_spill: bool = False
    # Universal zero-corpus training metrics (validated r=0.95-0.97 vs real WikiText-103!)
    max_pers_bias: Optional[float] = 0.12
    max_log_norm: Optional[float] = 0.15
    max_step_log_norm: Optional[float] = 2.20
    max_adam_cycle: Optional[float] = 0.28
    max_muon_cycle: Optional[float] = 0.28
    max_step_var: Optional[float] = None
    max_fwd_err: Optional[float] = 0.08
    mode: str = "unbiased"  # "unbiased" | "legacy"

    @classmethod
    def universal(
        cls,
        *,
        max_pers_bias: float = 0.12,
        max_log_norm: float = 0.15,
        max_step_log_norm: float = 2.20,
        max_adam_cycle: float = 0.28,
        max_muon_cycle: float = 0.28,
        max_step_var: Optional[float] = None,
        max_fwd_err: float = 0.08,
        require_zero_spill: bool = False,
    ) -> "AccuracySpec":
        """Explicit constructor for universal network-agnostic, zero-corpus unbiased evolution."""
        return cls(
            max_pers_bias=max_pers_bias,
            max_log_norm=max_log_norm,
            max_step_log_norm=max_step_log_norm,
            max_adam_cycle=max_adam_cycle,
            max_muon_cycle=max_muon_cycle,
            max_step_var=max_step_var,
            max_fwd_err=max_fwd_err,
            require_trainable=True,
            require_zero_spill=require_zero_spill,
            mode="unbiased",
        )


def _norm_str_tuple(val: Optional[Union[str, Sequence[str]]]) -> Optional[Tuple[str, ...]]:
    if val is None:
        return None
    if isinstance(val, str):
        return (val.strip().lower(),)
    return tuple(str(x).strip().lower() for x in val)


@dataclass(frozen=True)
class EvolutionConstraints:
    """Optional fine-grained oversight guardrails for pure-Bean evolution.

    Leave omitted or pass `EvolutionConstraints()` to impose ZERO extra user-side restrictions.
    Note: Even with empty `EvolutionConstraints()`, each evolver still operates within explicit
    harness, safety-guard, and upstream compiler/hardware boundaries; call
    `describe_evolution_boundaries(...)` (also written into every portfolio JSON under
    `"search_space_transparency"`) for an exact, machine-readable manifest of what is truly
    free-rein vs. what is fixed or bounded.
    Set any subset of fields to constrain hardware execution units, numeric formats, sparsity families,
    mutation scope, ptxas resource budgets, or Lean 4 formal verification:
      - `allowed_cores`: e.g. `("tc_mma",)`, `("tc_mma", "simt")`, `("tma", "tc_mma")`
      - `allowed_dtypes`: e.g. `("bf16",)`, `("f8e4m3",)`, `("i8", "f8e4m3")`
      - `allowed_sparsity`: e.g. `("dense",)` or `("dense", "top_energy", "sink_window", "nsa_topk", "head_hybrid", "fold")`
      - `allow_asymmetric_bwd`: if `False`, locks backward legs to match forward dtype/sparsity
      - `allow_bytecode_mutation`: if `False`, freezes `.gbean v2` bytecode ops (schedule/parameter search only)
      - `allow_const_mutation`: if `False`, freezes `.gbean v2` constants & scale/temperature parameters
      - `require_zero_spill`: reject any candidate with `> 0 B` ptxas register spill
      - `max_regs_per_thread`: reject candidates exceeding this ptxas register budget
      - `max_smem_bytes`: reject candidates exceeding this shared-memory byte budget
      - `verify_lean`: run Bean `verify_cbean_strict(..., verify_lean=True)` on the winning `.cbean`
    """

    allowed_cores: Optional[Tuple[str, ...]] = None
    allowed_dtypes: Optional[Tuple[str, ...]] = None
    allowed_sparsity: Optional[Tuple[str, ...]] = None
    allow_asymmetric_bwd: bool = True
    allow_bytecode_mutation: bool = True
    allow_const_mutation: bool = True
    require_zero_spill: bool = False
    max_regs_per_thread: Optional[int] = None
    max_smem_bytes: Optional[int] = None
    verify_lean: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_cores", _norm_str_tuple(self.allowed_cores))
        object.__setattr__(self, "allowed_dtypes", _norm_str_tuple(self.allowed_dtypes))
        object.__setattr__(self, "allowed_sparsity", _norm_str_tuple(self.allowed_sparsity))

    def is_free_rein(self) -> bool:
        """True iff the USER imposed no extra constraints (see `describe_evolution_boundaries` for harness limits)."""
        return (
            self.allowed_cores is None
            and self.allowed_dtypes is None
            and self.allowed_sparsity is None
            and self.allow_asymmetric_bwd
            and self.allow_bytecode_mutation
            and self.allow_const_mutation
            and not self.require_zero_spill
            and self.max_regs_per_thread is None
            and self.max_smem_bytes is None
            and not self.verify_lean
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed_cores": list(self.allowed_cores) if self.allowed_cores is not None else None,
            "allowed_dtypes": list(self.allowed_dtypes) if self.allowed_dtypes is not None else None,
            "allowed_sparsity": list(self.allowed_sparsity) if self.allowed_sparsity is not None else None,
            "allow_asymmetric_bwd": self.allow_asymmetric_bwd,
            "allow_bytecode_mutation": self.allow_bytecode_mutation,
            "allow_const_mutation": self.allow_const_mutation,
            "require_zero_spill": self.require_zero_spill,
            "max_regs_per_thread": self.max_regs_per_thread,
            "max_smem_bytes": self.max_smem_bytes,
            "verify_lean": self.verify_lean,
        }


def describe_evolution_boundaries(
    evolver: str,
    *,
    full_isa: bool = True,
    max_error: Optional[float] = None,
    min_cosine: Optional[float] = None,
    require_zero_spill: bool = False,
    constraints: Optional[EvolutionConstraints] = None,
    extra_fixed: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return an explicit, auditable manifest of what IS truly free-rein vs. what is fixed/bounded.

    Written into every saved evolution portfolio JSON under `"search_space_transparency"` so
    experiments are 100% honest about structural DAG templates, parameter ranges, safety guards,
    user constraints, and upstream Bean / GPU hardware limits.
    """
    c = constraints if isinstance(constraints, EvolutionConstraints) else EvolutionConstraints()

    free_axes: List[str] = [
        f"Per-kernel .gbean v2 byte-genome mutation ({'all 122 universal ISA ops' if full_isa else 'seed ISA ops'})"
        if c.allow_bytecode_mutation else "DISABLED by user constraint: bytecode mutation",
        "Per-kernel .gbean v2 float const_pool & int_const_pool multi-scale mutation"
        if c.allow_const_mutation else "DISABLED by user constraint: const mutation",
        "Unclamped @cuda schedule vector evolution (tile_m/n/k, warps_m/n, pipe_stages, cta_order, split_k, unroll, frag_reuse, mma_mode)",
    ]
    fixed_harness: List[str] = [
        "Static GPU-hang guard (_validate_gbean_safety): rejects par_depth > out_rank, while_tile, for-over-contract, and untiled M*N-grid contract launches",
        "External I/O contract & accuracy/trainability evaluation gates (not mutated by evolution)",
    ]
    upstream_hw: List[str] = [
        "Upstream bean-lang 0.5.2 lowering & schedule schema (no handwritten CUDA inside candidates)",
        "Target GPU ISA (Ada sm_89 has BF16/FP16/FP8/INT8 Tensor Cores + 2:4 mma.sp; no native FP4/INT4 TCs)",
    ]

    if evolver == "bf16_gemm_joint":
        free_axes.extend([
            "Asymmetric per-leg (Fwd, dX, dW) selection across dtypes {bf16, f16, f8e4m3, f8e5m2, i8}",
            "Per-leg sparsity mechanisms {dense/slice, energy top-K, sp24 2:4, fold_k, mixed_mc} with k_frac in [0.125..1.0]",
            "Per-leg scaling mode {none, tensor, row}, reuse_fwd_q, bwd_stream_overlap, fused_bwd_gather",
            "Continuous per-leg output scales (CMA-ME + log-normal mutation)",
        ])
        fixed_harness.extend([
            "Capsule DAG topology chosen from fixed Python structural families (cannot synthesize arbitrary new multi-kernel DAG graphs from scratch)",
            "Output scale multipliers bounded to [0.5, 2.5]",
            f"Feasibility gate: max_leg_rel_rmse <= {max_error} and min_leg_cosine >= {min_cosine} + 20-step micro-Transformer trainability probe",
        ])
    elif evolver == "fp8_gemm_joint":
        free_axes.extend([
            "Asymmetric per-leg (Fwd, dX, dW) selection across dtypes {f8e4m3, i8, f8e5m2, bf16, f16}",
            "Per-leg sparsity mechanisms {dense/slice, energy top-K, sp24 2:4, fold_k, mixed_mc} with k_frac in [0.125..1.0]",
            "Per-leg dynamic scaling mode {none, tensor, row} (including f8e4m3), reuse_cross_leg, bwd_stream_overlap",
            "Continuous per-leg output scales (CMA-ME + log-normal mutation)",
        ])
        fixed_harness.extend([
            "Capsule DAG topology chosen from fixed Python structural families (cannot synthesize arbitrary new multi-kernel DAG graphs from scratch)",
            "External FP8 I/O uses per-tensor 1/sqrt(K_leg) base scaling and [-448, 448] output clamp (no dynamic 1x128 block/MXFP8 scaling yet)",
            "Output scale multipliers bounded to [0.1, 10.0]",
            f"Feasibility gate: max_leg_rel_rmse <= {max_error} and min_leg_cosine >= {min_cosine} + 20-step micro-Transformer trainability probe",
        ])
        upstream_hw.append(
            "Upstream bean-lang 0.5.2 single-kernel sub_k (0..KE / 0..K:2) falls back to scalar 1B loads (~0.21x cuBLAS FP8) and k_gather fails launch (CUDA err 1), so K-sparse FP8 uses a 2-kernel gather+mm DAG"
        )
    elif evolver == "lossy_sdpa":
        free_axes.extend([
            "Attention families {dense, sink+window (w128..w1024, s0..s32), NSA block top-K, head-hybrid (global+SW)}",
            "Mixed fwd/bwd dtypes {bf16, f16, f8e4m3}, backward sparsity ratio, softmax temperature, stream overlap",
        ])
        fixed_harness.extend([
            "Capsule DAG topology chosen from fixed FlashAttention-2 / Sink+Window / NSA / Head-Hybrid stage families",
            "Backward dKV uses templated Bean source with evolvable @cuda schedule (fwd/pre/dQ use full .gbean v2 byte mutation)",
            f"Sanity gate before live train probe: fwd_rel_rmse <= {max_error} and fwd_cosine >= {min_cosine}; true quality gate is 20-step Transformer trainability probe",
        ])
    elif evolver == "unbiased_bf16_gemm_fb":
        free_axes.extend([
            "Asymmetric per-leg (F, dA, dB) selection across dtypes {bf16, i8, f8e4m3, f8e5m2}, scaling {row, tensor}, and rotating K-block denominators {1, 2, 4, 8} with exact Horvitz-Thompson epilogue gain",
            "Per-stage @cuda schedule evolution + safe matmul-stage .gbean v2 bytecode mutation",
        ])
        fixed_harness.extend([
            "100% pure-Bean multi-stream (dA || dB) .cbean DAG with 1e-12 scale floor (zero corpus)",
            "Universal 3-regime zero-corpus gates (iso + outlier + tiny_1e-6): pers_bias, mean_log_norm, step_log_norm, adam_cycle, muon_cycle",
        ])
    elif evolver == "unbiased_bf16_sdpa_fb":
        free_axes.extend([
            "100% exact BF16 dense forward + asymmetric/symmetric rotating (dQ || dK || dV) backward across {1, 2, 4, 8, 16}",
            "Per-stage @cuda schedule evolution across fwd_mm, bwd_dq, bwd_dk, bwd_dv, bwd_pre, bwd_pack_kv, bwd_pack_q",
        ])
        fixed_harness.extend([
            "100% pure-Bean 3-stream (dQ || dK || dV) .cbean DAG with fused strided gather-pack (zero corpus)",
            "Universal 3-regime zero-corpus gates (iso + sharp_needle + high_logit_tiny): fwd_err, pers_bias, mean_log_norm, adam_cycle",
        ])
    elif evolver == "single_gemm_pair":
        free_axes.extend([
            "Single/pair (pack.gbean + mm.gbean) across dtypes {bf16, f16, f8e4m3, f8e5m2, i8}, sparsity {slice, energy, sp24, fold_k, mixed_mc}, k_frac in [0.125..1.0], scale_mode {none, tensor, row}",
        ])
        fixed_harness.extend([
            "2-stage (optional score + optional pack + mm) DAG structure fixed in Python",
            f"Feasibility gate: rel_rmse <= {max_error} and cosine >= {min_cosine}",
        ])

    if require_zero_spill or c.require_zero_spill:
        fixed_harness.append("Zero-spill gate active (spill_bytes == 0)")
    if not c.is_free_rein():
        fixed_harness.append(f"User EvolutionConstraints active: {c.to_dict()}")
    if extra_fixed:
        fixed_harness.extend(str(x) for x in extra_fixed)

    return {
        "evolver": evolver,
        "strictly_unrestricted_dag": False,  # Honest flag: kernels are free-rein v2, DAG topology is templated
        "user_constraints_free_rein": c.is_free_rein(),
        "free_rein_axes": free_axes,
        "fixed_or_bounded_by_harness": fixed_harness,
        "upstream_or_hardware_limits": upstream_hw,
    }


@dataclass(frozen=True)
class EvolvedParetoPoint:
    """One verified Pareto-optimal `.cbean` / `.gbean v2` implementation."""

    kind: str                       # "unbiased_gemm" | "unbiased_sdpa" | "joint_gemm" | "pair_gemm" | "lossy_attn" | "generic_v2"
    fingerprint: str
    desc: str
    speedup: float                  # Primary fwd+bwd speedup vs PyTorch/cuBLAS/FA2 baseline
    native_speedup: float           # Forward-only or native precision speedup
    rel_rmse: float                 # Worst-leg/forward relative RMSE (or pareto_err for unbiased ops)
    cosine: float                   # Worst-leg/forward cosine (or 1 - adam_cycle for unbiased ops)
    trainable: bool
    val_loss_delta: Optional[float]
    genome: Dict[str, Any]
    meta: Dict[str, Any] = field(default_factory=dict)
    # Universal network-agnostic, zero-corpus training metrics
    pers_bias: Optional[float] = None
    mean_log_norm: Optional[float] = None
    step_log_norm: Optional[float] = None
    adam_cycle: Optional[float] = None
    muon_cycle: Optional[float] = None
    step_var: Optional[float] = None
    fwd_err: Optional[float] = None


def _parse_time_budget(budget: Optional[Union[str, float, int]]) -> Optional[float]:
    """Parse wall-clock duration strings (`'30s'`, `'15m'`, `'1.5h'`) or float seconds."""
    if budget is None:
        return None
    if isinstance(budget, (int, float)):
        return float(budget)
    s = str(budget).strip().lower()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(s|sec|secs|m|min|mins|h|hr|hrs)?", s)
    if not m:
        raise ValueError(f"Cannot parse time_budget={budget!r}; expected e.g. '30s', '15m', '1h', or seconds")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    if unit.startswith("h"):
        return val * 3600.0
    if unit.startswith("m"):
        return val * 60.0
    return val


def _torch_dtype_from_name(name: str) -> torch.dtype:
    m = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "f16": torch.float16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "f32": torch.float32,
        "fp32": torch.float32,
        "float32": torch.float32,
        "f8e4m3": torch.float8_e4m3fn,
        "fp8": torch.float8_e4m3fn,
        "f8e5m2": torch.float8_e5m2,
        "i8": torch.int8,
        "i32": torch.int32,
    }
    key = name.strip().lower()
    if key not in m:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(m.keys())}")
    return m[key]


def _bean_dtype_from_torch(dt: torch.dtype) -> str:
    m = {
        torch.bfloat16: "bf16",
        torch.float16: "f16",
        torch.float32: "f32",
        torch.float8_e4m3fn: "f8e4m3",
        torch.float8_e5m2: "f8e5m2",
        torch.int8: "i8",
        torch.int32: "i32",
    }
    if dt not in m:
        raise ValueError(f"Unsupported torch dtype for Bean: {dt}")
    return m[dt]


# ============================================================================
# 2. `@torch.library.custom_op` Bridges (torch.compile + CUDAGraph Safe!)
# ============================================================================

_ACTIVE_OP_REGISTRY: Dict[str, Any] = {}
_CUSTOM_OPS_REGISTERED = False


def _get_compiled_entry(handle: str) -> Dict[str, Any]:
    entry = _ACTIVE_OP_REGISTRY[handle]
    if entry["compiled"] is None:
        entry["op"]._ensure_compiled()
        entry = _ACTIVE_OP_REGISTRY[handle]
    return entry


def _ensure_custom_ops_registered() -> None:
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return

    @torch.library.custom_op("cubeans::evolved_gemm_fwd", mutates_args=())
    def _evolved_gemm_fwd(x: torch.Tensor, w: torch.Tensor, handle: str) -> torch.Tensor:
        entry = _get_compiled_entry(handle)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w2 = w.contiguous()
        if entry["kind"] == "unbiased_gemm":
            y2 = entry["compiled"].forward(x2, w2, phase=entry["step"]).clone()
        elif entry["kind"] == "joint_gemm":
            y2, saved = entry["compiled"].forward_with_ctx(x2, w2, step=entry["step"])
            entry["last_saved"] = saved
        else:
            y2 = entry["compiled"](x2, w2, step=entry["step"])
        return y2.view(*x.shape[:-1], w2.shape[0])

    @_evolved_gemm_fwd.register_fake
    def _evolved_gemm_fwd_fake(x: torch.Tensor, w: torch.Tensor, handle: str) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], w.shape[0]), device=x.device, dtype=torch.bfloat16)

    @torch.library.custom_op("cubeans::evolved_gemm_bwd", mutates_args=())
    def _evolved_gemm_bwd(
        x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = _get_compiled_entry(handle)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w2 = w.contiguous()
        dy2 = dy.reshape(-1, dy.shape[-1]).contiguous()
        if entry["kind"] == "unbiased_gemm":
            ph = entry["step"]
            entry["step"] = ph + 1
            dx2, dw = entry["compiled"].backward(dy2, x2, w2, phase=ph)
            return dx2.clone().view(*x.shape[:-1], x2.shape[1]), dw.clone()
        elif entry["kind"] == "joint_gemm":
            dx2, dw = entry["compiled"].backward(x2, w2, dy2, entry.get("last_saved") or {}, step=entry["step"])
        else:
            from gemm.sparse_evo.stage2_train import bean_transpose_bf16
            dx2 = entry["compiled"](dy2, bean_transpose_bf16(w2), step=entry["step"] + 1)
            dw = entry["compiled"](bean_transpose_bf16(dy2), bean_transpose_bf16(x2), step=entry["step"] + 2)
        return dx2.view(*x.shape[:-1], x2.shape[1]), dw

    @_evolved_gemm_bwd.register_fake
    def _evolved_gemm_bwd_fake(
        x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(x.shape, device=x.device, dtype=torch.bfloat16),
            torch.empty(w.shape, device=w.device, dtype=torch.bfloat16),
        )

    def _setup_gemm_ctx(ctx, inputs, output):
        x, w, handle = inputs
        ctx.save_for_backward(x, w)
        ctx.handle = handle

    def _bwd_gemm(ctx, grad_out):
        x, w = ctx.saved_tensors
        dx, dw = torch.ops.cubeans.evolved_gemm_bwd(x, w, grad_out, ctx.handle)
        return dx, dw, None

    _evolved_gemm_fwd.register_autograd(_bwd_gemm, setup_context=_setup_gemm_ctx)

    @torch.library.custom_op("cubeans::evolved_attn_fwd", mutates_args=())
    def _evolved_attn_fwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, handle: str
    ) -> torch.Tensor:
        entry = _get_compiled_entry(handle)
        o, saved = entry["compiled"].forward_with_ctx(q.contiguous(), k.contiguous(), v.contiguous())
        entry["last_saved"] = saved
        return o

    @_evolved_attn_fwd.register_fake
    def _evolved_attn_fwd_fake(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, handle: str
    ) -> torch.Tensor:
        return torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)

    @torch.library.custom_op("cubeans::evolved_attn_bwd", mutates_args=())
    def _evolved_attn_bwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, do: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = _get_compiled_entry(handle)
        return entry["compiled"].backward(
            q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous(),
            entry.get("last_saved") or {},
        )

    @_evolved_attn_bwd.register_fake
    def _evolved_attn_bwd_fake(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, do: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(q.shape, device=q.device, dtype=torch.bfloat16),
            torch.empty(k.shape, device=k.device, dtype=torch.bfloat16),
            torch.empty(v.shape, device=v.device, dtype=torch.bfloat16),
        )

    def _setup_attn_ctx(ctx, inputs, output):
        q, k, v, handle = inputs
        ctx.save_for_backward(q, k, v, output)
        ctx.handle = handle

    def _bwd_attn(ctx, grad_out):
        q, k, v, o = ctx.saved_tensors
        dq, dk, dv = torch.ops.cubeans.evolved_attn_bwd(q, k, v, o, grad_out, ctx.handle)
        return dq, dk, dv, None

    _evolved_attn_fwd.register_autograd(_bwd_attn, setup_context=_setup_attn_ctx)

    # Full-graph zero-copy custom ops for 100% pure-Bean Unbiased Exact-Fwd + Rotating-Bwd SDPA
    @torch.library.custom_op("cubeans::api_usdpa_fwd", mutates_args=())
    def _api_usdpa_fwd(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = _get_compiled_entry(handle)
        return entry["compiled"].forward(q, k, v)

    @_api_usdpa_fwd.register_fake
    def _api_usdpa_fwd_fake(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty(q.shape, device=q.device, dtype=torch.bfloat16),
            torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32),
        )

    @torch.library.custom_op("cubeans::api_usdpa_bwd", mutates_args=())
    def _api_usdpa_bwd(
        do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = _get_compiled_entry(handle)
        ph = entry["step"]
        entry["step"] = ph + 1
        return entry["compiled"].backward(do, q, k, v, o, lse, phase=ph)

    @_api_usdpa_bwd.register_fake
    def _api_usdpa_bwd_fake(
        do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, handle: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(q.shape, device=q.device, dtype=torch.bfloat16),
            torch.empty(k.shape, device=k.device, dtype=torch.bfloat16),
            torch.empty(v.shape, device=v.device, dtype=torch.bfloat16),
        )

    def _setup_usdpa_ctx(ctx, inputs, output):
        q, k, v, handle = inputs
        o, lse = output
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.handle = handle

    def _bwd_usdpa(ctx, grad_o, grad_lse):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.cubeans.api_usdpa_bwd(grad_o, q, k, v, o, lse, ctx.handle)
        return dq, dk, dv, None

    _api_usdpa_fwd.register_autograd(_bwd_usdpa, setup_context=_setup_usdpa_ctx)
    _CUSTOM_OPS_REGISTERED = True


# ============================================================================
# 3. Unified Callable `EvolvedOp` (Drop-in, Pareto Selectable, `.cbean` Portable)
# ============================================================================

class EvolvedOp:
    """Drop-in PyTorch callable backed by an evolved pure-Bean `.cbean` / `.gbean v2` operator."""

    def __init__(
        self,
        *,
        name: str,
        kind: str,
        pareto: List[EvolvedParetoPoint],
        active_idx: int = 0,
        transpose_rhs: bool = False,
        generic_launch_spec: Optional[Dict[str, Any]] = None,
        constraints: Optional[Dict[str, Any]] = None,
        optimizer_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not pareto:
            raise ValueError("EvolvedOp requires at least one Pareto point")
        self.name = name
        self.kind = kind
        self.pareto = list(pareto)
        self.active_idx = max(0, min(active_idx, len(self.pareto) - 1))
        self.transpose_rhs = bool(transpose_rhs)
        self.generic_launch_spec = generic_launch_spec or {}
        self.constraints = dict(constraints) if constraints is not None else None
        self.optimizer_stats = dict(optimizer_stats) if optimizer_stats is not None else None
        self._compiled: Any = None
        self._handle: str = f"{name}_{self.active.fingerprint}_{id(self)}"
        _ensure_custom_ops_registered()
        _ACTIVE_OP_REGISTRY[self._handle] = {
            "op": self,
            "kind": self.active.kind,
            "compiled": None,
            "step": 0,
            "last_saved": {},
        }

    @property
    def active(self) -> EvolvedParetoPoint:
        return self.pareto[self.active_idx]

    def _ensure_compiled(self) -> Any:
        if self._compiled is not None:
            return self._compiled
        pt = self.active
        if pt.kind == "unbiased_gemm":
            from cubeans.evolve.unbiased_gemm_fb import compile_unbiased_gemm_fb
            self._compiled = compile_unbiased_gemm_fb(parse_cbean_text(pt.genome["cbean_text"]))
        elif pt.kind == "unbiased_sdpa":
            from cubeans.evolve.unbiased_sdpa_fb import compile_unbiased_sdpa_fb
            self._compiled = compile_unbiased_sdpa_fb(parse_cbean_text(pt.genome["cbean_text"]))
        elif pt.kind == "joint_gemm":
            from gemm.sparse_evo.joint_cbean import JointTrainableCBean, compile_joint_cbean
            self._compiled = compile_joint_cbean(JointTrainableCBean.from_dict(pt.genome))
        elif pt.kind == "fp8_joint_gemm":
            from gemm.sparse_evo.fp8_joint_cbean import FP8JointCBean, compile_fp8_joint_cbean
            self._compiled = compile_fp8_joint_cbean(FP8JointCBean.from_dict(pt.genome))
        elif pt.kind == "pair_gemm":
            from gemm.sparse_evo.free_rein import GBeanV2Pair, compile_gbean_v2_pair
            self._compiled = compile_gbean_v2_pair(GBeanV2Pair.from_dict(pt.genome))
        elif pt.kind == "lossy_attn":
            from gemm.sparse_evo.attn_cbean import LossyAttnCBean, compile_lossy_attn_cbean
            self._compiled = compile_lossy_attn_cbean(LossyAttnCBean.from_dict(pt.genome))
        elif pt.kind == "generic_v2":
            from gemm.sparse_evo.free_rein import _compile_single_gbean
            gf = parse_gbean_source(pt.genome["gbean_v2_text"])
            self._compiled = (_compile_single_gbean(gf), gf)
        else:
            raise ValueError(f"Unknown EvolvedOp kind: {pt.kind}")
        reg = _ACTIVE_OP_REGISTRY.get(self._handle)
        if reg is not None:
            reg["kind"] = pt.kind
            reg["compiled"] = self._compiled
        else:
            _ACTIVE_OP_REGISTRY[self._handle] = {
                "op": self,
                "kind": pt.kind,
                "compiled": self._compiled,
                "step": 0,
                "last_saved": {},
            }
        return self._compiled

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        if self.kind in ("unbiased_gemm", "joint_gemm", "pair_gemm"):
            a, b = args[0], args[1]
            if self.transpose_rhs:
                from gemm.sparse_evo.stage2_train import bean_transpose_bf16
                b = bean_transpose_bf16(b)
            return torch.ops.cubeans.evolved_gemm_fwd(a, b, self._handle)
        if self.kind == "unbiased_sdpa":
            q, k, v = args[0], args[1], args[2]
            o, _lse = torch.ops.cubeans.api_usdpa_fwd(q, k, v, self._handle)
            return o
        if self.kind == "lossy_attn":
            q, k, v = args[0], args[1], args[2]
            return torch.ops.cubeans.evolved_attn_fwd(q, k, v, self._handle)
        comp = self._ensure_compiled()
        if self.kind == "fp8_joint_gemm":
            a, b = args[0], args[1]
            if self.transpose_rhs:
                b = b.t().contiguous()
            base_scale = 1.0 / math.sqrt(float(a.shape[-1]))
            return comp.run_fwd(a, b, base_scale=base_scale, step=0)
        if self.kind == "generic_v2":
            kern, gf = comp
            return _launch_generic_v2(kern, gf, args, self.generic_launch_spec)
        raise RuntimeError(f"Unsupported EvolvedOp kind: {self.kind}")

    def select(
        self,
        *,
        max_rmse: Optional[float] = None,
        min_cosine: Optional[float] = None,
        max_pers_bias: Optional[float] = None,
        max_log_norm: Optional[float] = None,
        max_adam_cycle: Optional[float] = None,
        max_muon_cycle: Optional[float] = None,
        max_step_var: Optional[float] = None,
        max_fwd_err: Optional[float] = None,
        trainable_only: bool = False,
    ) -> "EvolvedOp":
        """Return an `EvolvedOp` pinned to the fastest Pareto point meeting the requested universal or legacy accuracy gates."""
        cands = [
            (i, p) for i, p in enumerate(self.pareto)
            if (max_rmse is None or p.rel_rmse <= max_rmse)
            and (min_cosine is None or p.cosine >= min_cosine)
            and (max_pers_bias is None or p.pers_bias is None or p.pers_bias <= max_pers_bias)
            and (max_log_norm is None or p.mean_log_norm is None or p.mean_log_norm <= max_log_norm)
            and (max_adam_cycle is None or p.adam_cycle is None or p.adam_cycle <= max_adam_cycle)
            and (max_muon_cycle is None or p.muon_cycle is None or p.muon_cycle <= max_muon_cycle)
            and (max_step_var is None or p.step_var is None or p.step_var <= max_step_var)
            and (max_fwd_err is None or p.fwd_err is None or p.fwd_err <= max_fwd_err)
            and (not trainable_only or p.trainable)
        ]
        if not cands:
            raise ValueError(
                f"No Pareto point matches max_rmse={max_rmse}, min_cosine={min_cosine}, "
                f"max_pers_bias={max_pers_bias}, max_log_norm={max_log_norm}, "
                f"max_adam_cycle={max_adam_cycle}, max_muon_cycle={max_muon_cycle}, "
                f"max_step_var={max_step_var}, trainable_only={trainable_only}"
            )
        best_i = max(cands, key=lambda ip: ip[1].speedup)[0]
        return EvolvedOp(
            name=self.name,
            kind=self.kind,
            pareto=self.pareto,
            active_idx=best_i,
            transpose_rhs=self.transpose_rhs,
            generic_launch_spec=self.generic_launch_spec,
            constraints=self.constraints,
            optimizer_stats=self.optimizer_stats,
        )

    def fastest(self, *, trainable_only: bool = False) -> "EvolvedOp":
        return self.select(trainable_only=trainable_only)

    def cleanest(self) -> "EvolvedOp":
        def _clean_key(i: int):
            p = self.pareto[i]
            if p.pers_bias is not None:
                return (p.pers_bias, p.step_var if p.step_var is not None else 0.0, -p.speedup)
            return (p.rel_rmse, 0.0, -p.speedup)

        best_i = min(range(len(self.pareto)), key=_clean_key)
        return EvolvedOp(
            name=self.name,
            kind=self.kind,
            pareto=self.pareto,
            active_idx=best_i,
            transpose_rhs=self.transpose_rhs,
            generic_launch_spec=self.generic_launch_spec,
            constraints=self.constraints,
            optimizer_stats=self.optimizer_stats,
        )

    def to_cbean(self, name: Optional[str] = None) -> CBeanCapsule:
        """Materialize the active Pareto point as a verified Bean `v0.5.2` `CBeanCapsule` (`cbean 1`)."""
        cname = name or self.name
        pt = self.active
        if pt.kind in ("unbiased_gemm", "unbiased_sdpa"):
            cap = parse_cbean_text(pt.genome["cbean_text"])
        elif pt.kind == "joint_gemm":
            from gemm.sparse_evo.joint_cbean import JointTrainableCBean
            cap = JointTrainableCBean.from_dict(pt.genome).to_cbean_capsule(name=cname)
        elif pt.kind == "fp8_joint_gemm":
            from gemm.sparse_evo.fp8_joint_cbean import FP8JointCBean
            cap = FP8JointCBean.from_dict(pt.genome).to_cbean_capsule(name=cname)
        elif pt.kind == "lossy_attn":
            from gemm.sparse_evo.attn_cbean import LossyAttnCBean
            cap = LossyAttnCBean.from_dict(pt.genome).to_cbean_capsule(name=cname)
        elif pt.kind == "pair_gemm":
            from gemm.sparse_evo.free_rein import GBeanV2Pair
            pr = GBeanV2Pair.from_dict(pt.genome)
            io_sig = CapsuleIOSig(
                inputs=(Param("A", "bf16", ["M", "K"], is_output=False), Param("B", "bf16", ["N", "K"], is_output=False)),
                outputs=(Param("C", "bf16", ["M", "N"], is_output=True),),
            )
            stages = [
                CapsuleStage(
                    stage_id="mm",
                    kind="gbean_v2",
                    inputs={"A": "A", "B": "B"},
                    outputs={"C": "C"},
                    gbean_v2=pr.mm_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            ]
            cap = CBeanCapsule(
                name=cname,
                io_sig=io_sig,
                state_sig=(),
                fwd_dag=CapsuleDagSpec(name=f"{cname}_fwd", stages=tuple(stages)),
            )
        else:
            gf = parse_gbean_source(pt.genome["gbean_v2_text"])
            prog = gf.program
            io_sig = CapsuleIOSig(inputs=tuple(prog.inputs), outputs=tuple(prog.outputs))
            st = CapsuleStage(
                stage_id="op_fwd",
                kind="gbean_v2",
                inputs={p.name: p.name for p in prog.inputs},
                outputs={p.name: p.name for p in prog.outputs},
                gbean_v2=gf,
                control=tile_control_noop(),
                regs_per_thread_est=48,
            )
            cap = CBeanCapsule(
                name=cname,
                io_sig=io_sig,
                state_sig=(),
                fwd_dag=CapsuleDagSpec(name=f"{cname}_fwd", stages=(st,)),
            )

        # Attach portable CuBeans reload & oversight-audit payload inside capsule metadata (`cbean 1` schema)
        cap.metadata["cubeans_evolved_op"] = {
            "name": cname,
            "kind": self.kind,
            "active_idx": self.active_idx,
            "transpose_rhs": self.transpose_rhs,
            "generic_launch_spec": self.generic_launch_spec,
            "constraints": self.constraints,
            "optimizer_stats": self.optimizer_stats,
            "pareto": [asdict(p) for p in self.pareto],
        }
        return cap

    def save(self, path: Union[str, Path]) -> Path:
        """Serialize this `EvolvedOp` to a verified `cbean 1` `.cbean` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        txt = format_cbean(self.to_cbean(name=p.stem))
        parse_cbean_text(txt)  # strict round-trip verification!
        p.write_text(txt, encoding="utf-8")
        return p

    def summary(self) -> str:
        lines = [f"EvolvedOp({self.name!r}, kind={self.kind}, active=P{self.active_idx:02d}, n_pareto={len(self.pareto)}):"]
        for i, p in enumerate(self.pareto):
            mark = "*" if i == self.active_idx else " "
            tr = "TRAIN" if p.trainable else "FEAS "
            if p.pers_bias is not None:
                ln_s = f" ln={p.mean_log_norm:.4f}" if p.mean_log_norm is not None else ""
                ad_s = f" adam={p.adam_cycle:.4f}" if p.adam_cycle is not None else ""
                mu_s = f" muon={p.muon_cycle:.4f}" if p.muon_cycle is not None else ""
                vr_s = f" var={p.step_var:.2f}" if p.step_var is not None else ""
                lines.append(
                    f" {mark}P{i:02d} [{tr}] spd={p.speedup:5.2f}x (F={p.native_speedup:.2f}x) pb={p.pers_bias:.4f}{ln_s}{ad_s}{mu_s}{vr_s} | {p.desc}"
                )
            else:
                dl = f" dL={p.val_loss_delta:+.3f}" if p.val_loss_delta is not None else ""
                nat = f" (nat={p.native_speedup:.2f}x)" if p.native_speedup and abs(p.native_speedup - p.speedup) > 0.03 else ""
                lines.append(
                    f" {mark}P{i:02d} [{tr}] spd={p.speedup:5.2f}x{nat} rmse={p.rel_rmse:.4f} cos={p.cosine:.4f}{dl} | {p.desc}"
                )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def load_cbean(path: Union[str, Path]) -> EvolvedOp:
    """Load any saved `cbean 1` `.cbean` file into a directly executable `EvolvedOp`."""
    p = Path(path)
    raw_txt = p.read_text(encoding="utf-8")
    cap = parse_cbean_text(raw_txt)
    meta = cap.metadata.get("cubeans_evolved_op")
    if meta is not None:
        pts = [EvolvedParetoPoint(**d) for d in meta["pareto"]]
        return EvolvedOp(
            name=str(meta["name"]),
            kind=str(meta["kind"]),
            pareto=pts,
            active_idx=int(meta.get("active_idx", 0)),
            transpose_rhs=bool(meta.get("transpose_rhs", False)),
            generic_launch_spec=dict(meta.get("generic_launch_spec") or {}),
            constraints=dict(meta["constraints"]) if meta.get("constraints") is not None else None,
            optimizer_stats=dict(meta["optimizer_stats"]) if meta.get("optimizer_stats") is not None else None,
        )
    # Direct load of raw 100% pure-Bean unbiased GEMM / SDPA capsules exported by the universal evolvers
    op_fam = str((cap.metadata or {}).get("op_family", ""))
    if op_fam in ("unbiased_bf16_gemm_fb", "unbiased_bf16_sdpa_fb"):
        kind = "unbiased_gemm" if op_fam == "unbiased_bf16_gemm_fb" else "unbiased_sdpa"
        pt = EvolvedParetoPoint(
            kind=kind,
            fingerprint=hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()[:16],
            desc=str((cap.metadata or {}).get("dag_tag", cap.name)),
            speedup=1.0,
            native_speedup=1.0,
            rel_rmse=0.0,
            cosine=1.0,
            trainable=True,
            val_loss_delta=None,
            genome={"cbean_text": raw_txt},
            pers_bias=0.0,
        )
        return EvolvedOp(name=cap.name, kind=kind, pareto=[pt])
    # Fallback: load any plain Bean v0.5.2 `.cbean` single-stage `gbean_v2` capsule directly
    st0 = cap.fwd_dag.stages[0]
    if st0.gbean_v2 is None:
        raise ValueError(f"Capsule {path} has no embedded cubeans_evolved_op or gbean_v2 leaf")
    pt = EvolvedParetoPoint(
        kind="generic_v2",
        fingerprint=hashlib.sha256(format_gbean_file(st0.gbean_v2).encode("utf-8")).hexdigest()[:16],
        desc=f"cbean:{cap.name}",
        speedup=1.0,
        native_speedup=1.0,
        rel_rmse=0.0,
        cosine=1.0,
        trainable=False,
        val_loss_delta=None,
        genome={"gbean_v2_text": format_gbean_file(st0.gbean_v2)},
    )
    return EvolvedOp(name=cap.name, kind="generic_v2", pareto=[pt])


# ============================================================================
# 4. Generic PyTorch FX -> `.bean` Transpiler + Free-Rein `.gbean v2` Evolver
# ============================================================================

def _launch_generic_v2(
    kern: Any,
    gf: GBeanFile,
    inputs: Sequence[torch.Tensor],
    launch_spec: Dict[str, Any],
) -> torch.Tensor:
    from gemm.sparse_evo.synthesizer import _launch_bean

    prog = gf.program
    out_p = prog.outputs[0]
    in_ts = [t.contiguous() for t in inputs]
    dim_map: Dict[str, int] = {}
    for p, t in zip(prog.inputs, in_ts):
        for sym, sz in zip(p.shape, t.shape):
            dim_map[str(sym)] = int(sz)
    out_shape = tuple(dim_map[str(d)] for d in out_p.shape)
    out_dt = _torch_dtype_from_name(out_p.dtype)
    out = torch.empty(out_shape, device=in_ts[0].device, dtype=out_dt)
    ptrs = tuple(t.data_ptr() for t in in_ts) + (out.data_ptr(),)
    _launch_bean(kern, ptrs, dim_map)
    return out


def transpile_fx_to_bean(
    ref: Callable[..., torch.Tensor],
    inputs: Sequence[torch.Tensor],
    *,
    name: str = "evolved_fx_op",
) -> Tuple[str, Dict[str, Any]]:
    """Transpile a general PyTorch elementwise / row-reduction / fused op to pure `.bean` source via `torch.fx`.

    Supports 1D/2D/3D/4D elementwise ops (`add`, `sub`, `mul`, `truediv`, `neg`, `abs`, `exp`,
    `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `silu`, `relu`, `clamp`, `pow(2)`), row reductions
    along the trailing dimension (`sum`, `mean`, `amax`), and broadcast scalar/1D weight tensors
    (e.g. `RMSNorm`, `SwiGLU`, `GeGLU`, custom fused activations).
    """
    from torch.fx.experimental.proxy_tensor import make_fx

    in_list = [t.detach().contiguous() for t in inputs]
    gm = make_fx(ref)(*in_list)
    with torch.no_grad():
        sample_out = ref(*in_list)
    out_shape = tuple(int(s) for s in sample_out.shape)
    out_dt = _bean_dtype_from_torch(sample_out.dtype)
    rank = len(out_shape)
    if rank not in (1, 2):
        # Flatten leading dims into 2D `[R, C]` for clean Bean `par2d` / `tile_fold` lowering!
        R = int(math.prod(out_shape[:-1]))
        C = int(out_shape[-1])
        flat_ok = all(
            (t.shape == out_shape) or (t.ndim == 1 and int(t.shape[0]) == C)
            for t in in_list
        )
        if not flat_ok:
            raise ValueError(f"Generic FX->Bean transpiler supports 1D/2D or broadcast-to-last-dim shapes, got {[tuple(t.shape) for t in in_list]}")
        # Re-trace on 2D reshaped inputs
        in_2d = [t.reshape(R, C) if t.shape == out_shape else t for t in in_list]
        return transpile_fx_to_bean(ref, in_2d, name=name)

    dim_syms = ["M"] if rank == 1 else ["M", "D"]
    idx_vars = ["m"] if rank == 1 else ["m", "d"]

    # Map FX placeholders -> Bean Param declarations
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    param_decls: List[str] = []
    node_expr: Dict[str, str] = {}
    node_is_row_scalar: Dict[str, bool] = {}  # True if value depends only on `m` (independent of `d`)
    pre_d_lets: List[str] = []
    in_d_lets: List[str] = []
    vid = 0

    def _fresh() -> str:
        nonlocal vid
        v = f"t{vid}"
        vid += 1
        return v

    def _arg_expr(a: Any) -> str:
        if isinstance(a, torch.fx.Node):
            return node_expr[a.name]
        if isinstance(a, bool):
            return "1.0" if a else "0.0"
        if isinstance(a, (int, float)):
            return f"{float(a):.8g}" if not isinstance(a, int) else f"{float(a):.1f}"
        raise ValueError(f"Unsupported FX literal arg: {a!r}")

    def _is_row_only(a: Any) -> bool:
        if isinstance(a, torch.fx.Node):
            return node_is_row_scalar.get(a.name, False)
        return True

    for i, (pn, t) in enumerate(zip(placeholders, in_list)):
        p_nm = f"X{i}"
        dt_s = _bean_dtype_from_torch(t.dtype)
        if t.ndim == rank:
            p_shp = ", ".join(dim_syms)
            idx_s = ", ".join(idx_vars)
            param_decls.append(f"{p_nm}: {dt_s}[{p_shp}]")
            raw = f"{p_nm}[{idx_s}]"
            node_expr[pn.name] = f"f32({raw})" if dt_s != "f32" else raw
            node_is_row_scalar[pn.name] = False
        elif rank == 2 and t.ndim == 1 and int(t.shape[0]) == out_shape[1]:
            param_decls.append(f"{p_nm}: {dt_s}[D]")
            raw = f"{p_nm}[d]"
            node_expr[pn.name] = f"f32({raw})" if dt_s != "f32" else raw
            node_is_row_scalar[pn.name] = False
        elif rank == 2 and t.ndim == 1 and int(t.shape[0]) == out_shape[0]:
            param_decls.append(f"{p_nm}: {dt_s}[M]")
            raw = f"{p_nm}[m]"
            node_expr[pn.name] = f"f32({raw})" if dt_s != "f32" else raw
            node_is_row_scalar[pn.name] = True
        else:
            raise ValueError(f"Unsupported FX input shape {tuple(t.shape)} for output shape {out_shape}")

    def _emit_let(expr_s: str, row_only: bool) -> str:
        vn = _fresh()
        if row_only and rank == 2:
            pre_d_lets.append(f"    let {vn} = {expr_s}")
        else:
            indent = "      " if rank == 2 else "    "
            in_d_lets.append(f"{indent}let {vn} = {expr_s}")
        return vn

    out_node_name: Optional[str] = None
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            continue
        if n.op == "output":
            ret = n.args[0]
            if isinstance(ret, (tuple, list)):
                ret = ret[0]
            out_node_name = ret.name
            continue
        if n.op != "call_function":
            raise ValueError(f"Unsupported FX node op {n.op!r} ({n.target})")

        tgt = str(n.target)
        # Casts / layout no-ops
        if any(k in tgt for k in ("_to_copy", "to.dtype", "alias", "detach", "clone", "view", "reshape", "expand", "unsqueeze", "squeeze")):
            node_expr[n.name] = _arg_expr(n.args[0])
            node_is_row_scalar[n.name] = _is_row_only(n.args[0])
            continue

        # Row reductions along last dim (for 2D tensors -> Bean `tile_fold`!)
        if rank == 2 and any(k in tgt for k in ("aten.sum", "aten.mean", "aten.amax", "aten.max.dim")):
            # Evaluate reduction expression over `k in 0..D`
            src_e = _arg_expr(n.args[0])
            # Rebind inner `d` references in `src_e` or previous `in_d_lets` -> substitute simple expr
            if src_e in {l.split("let ")[1].split(" =")[0] for l in in_d_lets}:
                # Inline single-level expressions referencing `d` into the `tile_fold` body
                env_inline: Dict[str, str] = {}
                for ln in in_d_lets:
                    lhs_v, rhs_v = ln.strip()[4:].split(" = ", 1)
                    for k_in, v_in in env_inline.items():
                        rhs_v = re.sub(rf"\b{k_in}\b", f"({v_in})", rhs_v)
                    env_inline[lhs_v] = rhs_v
                body_e = env_inline.get(src_e, src_e)
            else:
                body_e = src_e
            body_k = re.sub(r"\bd\b", "k", body_e)
            mon = "Max" if ("amax" in tgt or "max" in tgt) else "Sum"
            v_red = _fresh()
            pre_d_lets.append(f"    let {v_red} = tile_fold k in 0..D using {mon} {{ {body_k} }}")
            if "mean" in tgt:
                v_m = _fresh()
                pre_d_lets.append(f"    let {v_m} = {v_red} / f32(D)")
                node_expr[n.name] = v_m
            else:
                node_expr[n.name] = v_red
            node_is_row_scalar[n.name] = True
            continue

        ro = all(_is_row_only(a) for a in n.args)
        if "aten.add" in tgt:
            e = f"({_arg_expr(n.args[0])} + {_arg_expr(n.args[1])})"
        elif "aten.sub" in tgt:
            e = f"({_arg_expr(n.args[0])} - {_arg_expr(n.args[1])})"
        elif "aten.mul" in tgt:
            e = f"({_arg_expr(n.args[0])} * {_arg_expr(n.args[1])})"
        elif "aten.div" in tgt:
            e = f"({_arg_expr(n.args[0])} / {_arg_expr(n.args[1])})"
        elif "aten.neg" in tgt:
            e = f"(-{_arg_expr(n.args[0])})"
        elif "aten.abs" in tgt:
            e = f"abs({_arg_expr(n.args[0])})"
        elif "aten.exp" in tgt:
            e = f"exp({_arg_expr(n.args[0])})"
        elif "aten.log" in tgt:
            e = f"log({_arg_expr(n.args[0])})"
        elif "aten.sqrt" in tgt:
            e = f"sqrt({_arg_expr(n.args[0])})"
        elif "aten.rsqrt" in tgt:
            e = f"rsqrt({_arg_expr(n.args[0])})"
        elif "aten.tanh" in tgt:
            e = f"tanh({_arg_expr(n.args[0])})"
        elif "aten.sigmoid" in tgt:
            x0 = _arg_expr(n.args[0])
            e = f"(1.0 / (1.0 + exp(-({x0}))))"
        elif "aten.silu" in tgt:
            x0 = _arg_expr(n.args[0])
            e = f"(({x0}) / (1.0 + exp(-({x0}))))"
        elif "aten.relu" in tgt:
            e = f"max({_arg_expr(n.args[0])}, 0.0)"
        elif "aten.pow" in tgt:
            x0 = _arg_expr(n.args[0])
            p_val = float(n.args[1])
            if abs(p_val - 2.0) < 1e-6:
                e = f"(({x0}) * ({x0}))"
            else:
                e = f"exp(log(max(abs({x0}), 1e-6)) * {p_val:.6g})"
        elif "aten.clamp" in tgt:
            x0 = _arg_expr(n.args[0])
            lo = float(n.args[1]) if len(n.args) > 1 and n.args[1] is not None else -1e6
            hi = float(n.args[2]) if len(n.args) > 2 and n.args[2] is not None else 1e6
            e = f"clamp({x0}, {lo:.6g}, {hi:.6g})"
        else:
            raise ValueError(f"Unsupported FX op in generic transpiler: {tgt}")

        node_expr[n.name] = _emit_let(e, ro)
        node_is_row_scalar[n.name] = ro

    assert out_node_name is not None
    final_e = node_expr[out_node_name]
    cast_out = f"{out_dt}({final_e})" if out_dt != "f32" else final_e
    out_decl = f"Y: {out_dt}[{', '.join(dim_syms)}]"
    if rank == 1:
        body = "\n".join(in_d_lets + [f"    Y[m] := {cast_out}"])
        src = f"bean {name}({', '.join(param_decls)}) -> ({out_decl}) {{\n  par m in 0..M {{\n{body}\n  }}\n}}\n"
    else:
        pre_s = ("\n".join(pre_d_lets) + "\n") if pre_d_lets else ""
        in_s = "\n".join(in_d_lets + [f"      Y[m, d] := {cast_out}"])
        src = (
            f"bean {name}({', '.join(param_decls)}) -> ({out_decl}) {{\n"
            f"  par m in 0..M {{\n"
            f"{pre_s}"
            f"    par d in 0..D {{\n"
            f"{in_s}\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    return src, {"rank": rank, "out_shape": list(out_shape)}


def _evolve_generic_v2_op(
    bean_src: str,
    ref: Optional[Callable[..., torch.Tensor]],
    inputs: Sequence[torch.Tensor],
    *,
    name: str,
    target: AccuracySpec,
    constraints: Optional[EvolutionConstraints],
    optimizer: Any,
    budget: int,
    time_budget_s: Optional[float],
    full_isa: bool,
    device: str,
    seed: int,
    verbose: bool,
) -> EvolvedOp:
    """Free-rein `.gbean v2` evolution for any transpiled or user-provided `.bean` kernel."""
    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer
    from gemm.sparse_evo.free_rein import (
        _compile_single_gbean,
        _encode_gbean_v2,
        _enforce_gbean_cores,
        _pad_qvec,
        crossover_gbean_v2,
        gbean_bytecode_features,
        gbean_v2_fingerprint,
        gbean_v2_summary,
        mutate_gbean_v2,
    )
    from gemm.sparse_evo.stage1_pareto import _bench_l2_flushed_ms, _error_metrics, _make_l2_flush_buffer

    dev = torch.device(device)
    t0 = time.perf_counter()
    in_ts = [t.to(dev).contiguous() for t in inputs]
    flush_buf = _make_l2_flush_buffer(dev, size_mb=64)

    ac = constraints.allowed_cores if constraints is not None else None
    allow_bc = constraints.allow_bytecode_mutation if constraints is not None else True
    allow_cm = constraints.allow_const_mutation if constraints is not None else True
    eff_zero_spill = bool(target.require_zero_spill or (constraints.require_zero_spill if constraints is not None else False))
    max_regs = constraints.max_regs_per_thread if constraints is not None else None
    max_smem = constraints.max_smem_bytes if constraints is not None else None

    seed_gf = _encode_gbean_v2(bean_src, prefer_fast_tc=True, full_isa=full_isa)
    if ac:
        seed_gf = _enforce_gbean_cores(seed_gf, ac)
    if ref is not None:
        with torch.no_grad():
            ref_out = ref(*in_ts).float()
        base_ms = _bench_l2_flushed_ms(lambda: ref(*in_ts), flush_buf, warmup=3, iters=12)
    else:
        k0 = _compile_single_gbean(seed_gf, require_zero_spill=eff_zero_spill, max_regs_per_thread=max_regs, max_smem_bytes=max_smem)
        ref_out = _launch_generic_v2(k0, seed_gf, in_ts, {}).float()
        base_ms = _bench_l2_flushed_ms(lambda: _launch_generic_v2(k0, seed_gf, in_ts, {}), flush_buf, warmup=3, iters=12)

    m_kw = dict(allowed_cores=ac, allow_bytecode_mutation=allow_bc, allow_const_mutation=allow_cm)

    def _xover(a: GBeanFile, b: GBeanFile, r: random.Random) -> GBeanFile:
        c = crossover_gbean_v2(a, b, r)
        return _enforce_gbean_cores(c, ac) if ac else c

    space = EvolutionSpace(
        seeds=[seed_gf],
        fingerprint_fn=gbean_v2_fingerprint,
        mutate_fn=lambda g, r: mutate_gbean_v2(g, r, **m_kw),
        crossover_fn=(_xover if allow_bc else None),
        schedule_mutate_fn=lambda g, r: mutate_gbean_v2(
            g, r, allowed_cores=ac, allow_bytecode_mutation=False, allow_const_mutation=False
        ),
        mechanism_fn=lambda g: g.name,
        features_fn=lambda g: _pad_qvec(g, 12) + gbean_bytecode_features(g),
    )
    opt = resolve_optimizer(optimizer).bind(space, seed=seed)

    points: List[Tuple[GBeanFile, EvolvedParetoPoint]] = []
    evals = 0

    def _ok() -> bool:
        return ((time.perf_counter() - t0) < time_budget_s) if time_budget_s is not None else (evals < budget)

    while _ok():
        prop = opt.ask()
        if prop is None:
            break
        cand, _tag = prop
        fp = gbean_v2_fingerprint(cand)
        evals += 1
        try:
            kern = _compile_single_gbean(
                cand,
                require_zero_spill=eff_zero_spill,
                max_regs_per_thread=max_regs,
                max_smem_bytes=max_smem,
            )
            out = _launch_generic_v2(kern, cand, in_ts, {})
            torch.cuda.synchronize(dev)
            if not torch.isfinite(out).all().item():
                opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, failed=True))
                continue
            rmse, cos = _error_metrics(out, ref_out)
            ms = _bench_l2_flushed_ms(lambda: _launch_generic_v2(kern, cand, in_ts, {}), flush_buf, warmup=2, iters=8)
            spd = base_ms / max(ms, 1e-6)
            feas_ok = (target.max_rmse is None or rmse <= target.max_rmse) and (target.min_cosine is None or cos >= target.min_cosine)
            pt = EvolvedParetoPoint(
                kind="generic_v2",
                fingerprint=fp,
                desc=gbean_v2_summary(cand),
                speedup=round(spd, 4),
                native_speedup=round(spd, 4),
                rel_rmse=round(rmse, 4),
                cosine=round(cos, 4),
                trainable=False,
                val_loss_delta=None,
                genome={"gbean_v2_text": format_gbean_file(cand)},
                meta={"regs": int(getattr(kern, "regs", 0)), "smem_bytes": int(getattr(kern, "smem_bytes", 0))},
            )
            points.append((cand, pt))
            opt.tell(
                cand,
                CandidateOutcome(
                    fingerprint=fp,
                    fitness=float(spd),
                    error=float(rmse),
                    cosine=float(cos),
                    feasible=feas_ok,
                    mechanism=cand.name,
                    payload=pt,
                ),
            )
        except Exception:
            opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, failed=True))
            continue

    feas = [
        p for _, p in points
        if (target.max_rmse is None or p.rel_rmse <= target.max_rmse)
        and (target.min_cosine is None or p.cosine >= target.min_cosine)
    ]
    pool_p = feas if feas else [p for _, p in points]
    pool_p.sort(key=lambda p: (p.rel_rmse, -p.speedup))
    front: List[EvolvedParetoPoint] = []
    for a in pool_p:
        if not any(b.speedup >= a.speedup and b.rel_rmse <= a.rel_rmse and (b.speedup > a.speedup or b.rel_rmse < a.rel_rmse) for b in pool_p):
            front.append(a)
    best_i = max(range(len(front)), key=lambda i: front[i].speedup)
    op = EvolvedOp(
        name=name,
        kind="generic_v2",
        pareto=front,
        active_idx=best_i,
        constraints=constraints.to_dict() if constraints is not None else None,
        optimizer_stats=opt.stats(),
    )
    if verbose:
        print(op.summary())
    return op


# ============================================================================
# 5. Op-Family Recognition & Top-Level `evolve_op` / `evolve_einsum`
# ============================================================================

def _detect_op_family(
    ref: Callable[..., torch.Tensor], inputs: Sequence[torch.Tensor]
) -> Tuple[str, Dict[str, Any]]:
    """Inspect a PyTorch callable via `make_fx` to dispatch GEMM / Attention / Generic FX."""
    from torch.fx.experimental.proxy_tensor import make_fx

    try:
        gm = make_fx(ref)(*[t.detach() for t in inputs])
    except Exception:
        return "generic", {}

    call_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
    joined = " ".join(call_targets)

    # 1. Attention recognition (`scaled_dot_product_attention` -> `_scaled_dot_product_*`)
    if len(inputs) == 3 and ("scaled_dot_product" in joined):
        return "attention", {"causal": True}

    # 2. Pure 2-input GEMM recognition (`mm`, `linear`, `bmm`, `matmul`)
    if len(inputs) == 2 and any(k in joined for k in ("aten.mm", "aten.addmm", "aten.linear")) and not any(
        k in joined for k in ("softmax", "silu", "tanh", "exp", "rsqrt", "scaled_dot_product")
    ):
        a, b = inputs[0], inputs[1]
        if a.ndim == 2 and b.ndim == 2:
            # Check whether ref computes `a @ b.T` (`b.shape[1] == a.shape[1]`) or `a @ b` (`b.shape[0] == a.shape[1]`)
            trans_rhs = False
            if "aten.t" in joined or "aten.transpose" in joined or "aten.linear" in joined:
                trans_rhs = False
            elif a.shape[1] == b.shape[0] and (a.shape[1] != b.shape[1] or not ("aten.t" in joined)):
                trans_rhs = True
            return "gemm", {"transpose_rhs": trans_rhs}

    return "generic", {}


def _verify_cbean_lean_if_requested(
    op: EvolvedOp,
    constraints: Optional[EvolutionConstraints],
    dims: Dict[str, int],
) -> None:
    """Optionally verify the winning `CBeanCapsule` with Bean's Lean 4 `verify_cbean_strict` checker."""
    if constraints is None or not constraints.verify_lean:
        return
    from bean_cbean import verify_cbean_strict

    cap = op.to_cbean()
    rep = verify_cbean_strict(cap, dims, verify_lean=True)
    op.active.meta["lean_verified"] = bool(rep.lean_verified)
    op.active.meta["lean_cert_tier"] = str(rep.cert_tier)
    if not rep.passed:
        raise RuntimeError(f"Lean verification failed for {op.name}: {rep.errors}")


def evolve_op(
    ref: Union[Callable[..., torch.Tensor], str, Path],
    inputs: Sequence[torch.Tensor],
    *,
    name: str = "evolved_op",
    trainable: bool = True,
    target: Optional[AccuracySpec] = None,
    constraints: Optional[EvolutionConstraints] = None,
    optimizer: Optional[Union[str, Any]] = None,
    budget: int = 24,
    time_budget: Optional[Union[str, float]] = None,
    fp8_only: bool = False,
    full_isa: bool = False,
    device: str = "cuda:0",
    seed: int = 20261223,
    out_cbean: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> EvolvedOp:
    """Evolve a pure-Bean `.cbean` / `.gbean v2` operator from any PyTorch callable, `.bean`, or `.cbean`.

    Args:
        ref: PyTorch reference function (`lambda x, w: F.linear(x, w)`, `lambda q, k, v: F.scaled_dot_product_attention(...)`,
             or arbitrary custom PyTorch function), OR a `.bean` source string / file path.
        inputs: Calibration input tensors (define shapes, dtypes, and realistic activation distributions!).
        trainable: If `True` (default), co-evolves both Forward and Backward (`CBeanCapsule` with `fwd_dag` + `bwd_dag`).
        target: `AccuracySpec(max_rmse=0.50, min_cosine=0.90, ...)`.
        constraints: Optional `EvolutionConstraints(...)` oversight guardrails (default `None` = 100% free rein!).
        optimizer: Optional `EvolutionaryOptimizer` instance or name (`"pt_emc"`, `"bilevel_surrogate"`,
                   `"surrogate_map_elites"`, `"map_elites"`, `"random"`). Defaults to `PTEMCSurrogateOptimizer`.
        budget: Max evaluations when `time_budget` is `None`.
        time_budget: Optional wall-clock budget (e.g. `'5m'`, `'20m'`, `600.0`).
        fp8_only: Shorthand for `constraints=EvolutionConstraints(allowed_dtypes=("f8e4m3",))` on attention.
        out_cbean: Optional path to export the winning verified `cbean 1` `.cbean` capsule.
    """
    spec = target or AccuracySpec()
    cons = constraints
    if fp8_only:
        if cons is None:
            cons = EvolutionConstraints(allowed_dtypes=("f8e4m3",))
        elif cons.allowed_dtypes is None:
            cons = EvolutionConstraints(
                allowed_cores=cons.allowed_cores,
                allowed_dtypes=("f8e4m3",),
                allowed_sparsity=cons.allowed_sparsity,
                allow_asymmetric_bwd=cons.allow_asymmetric_bwd,
                allow_bytecode_mutation=cons.allow_bytecode_mutation,
                allow_const_mutation=cons.allow_const_mutation,
                require_zero_spill=cons.require_zero_spill,
                max_regs_per_thread=cons.max_regs_per_thread,
                max_smem_bytes=cons.max_smem_bytes,
                verify_lean=cons.verify_lean,
            )
    cons_dict = cons.to_dict() if cons is not None else None
    eff_zero_spill = bool(spec.require_zero_spill or (cons.require_zero_spill if cons is not None else False))
    tb_s = _parse_time_budget(time_budget)
    max_err = spec.max_rmse if spec.max_rmse is not None else 0.50
    min_cos = spec.min_cosine if spec.min_cosine is not None else 0.90

    # Escape hatch: raw `.bean` source string or file path
    if isinstance(ref, (str, Path)):
        p = Path(ref) if isinstance(ref, Path) else None
        if p is not None and p.suffix == ".cbean" and p.exists():
            return load_cbean(p)
        bean_src = p.read_text(encoding="utf-8") if (p is not None and p.exists()) else str(ref)
        op = _evolve_generic_v2_op(
            bean_src, None, inputs, name=name, target=spec, constraints=cons, optimizer=optimizer,
            budget=budget, time_budget_s=tb_s, full_isa=full_isa, device=device, seed=seed, verbose=verbose,
        )
        if out_cbean is not None:
            op.save(out_cbean)
        return op

    family, info = _detect_op_family(ref, inputs)
    verify_dims: Dict[str, int] = {}

    if family == "gemm":
        a, b = inputs[0], inputs[1]
        trans_rhs = bool(info.get("transpose_rhs", False))
        M, K = int(a.shape[0]), int(a.shape[1])
        N = int(b.shape[1]) if trans_rhs else int(b.shape[0])
        shapes = ((name, M, N, K),)
        verify_dims = {"M": M, "N": N, "K": K, "KE": K, "NX": N, "MW": M, "SW": 32}
        if a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn:
            from gemm.sparse_evo.fp8_joint_cbean import run_fp8_joint_cbean_evolution
            res = run_fp8_joint_cbean_evolution(
                budget=budget,
                time_budget_s=tb_s,
                max_error=max_err,
                min_cosine=min_cos,
                full_isa=full_isa,
                optimizer=optimizer,
                shapes=shapes,
                device=device,
                seed=seed,
                require_zero_spill=eff_zero_spill,
                bench_iters=6,
                run_micro_probe=trainable,
                verbose=verbose,
            )
            pf = res["pareto_front"]
            pts = [
                EvolvedParetoPoint(
                    kind="fp8_joint_gemm",
                    fingerprint=r["fingerprint"],
                    desc=r["desc"],
                    speedup=float(r["joint_speedup"]),
                    native_speedup=float(r["fwd_speedup"]),
                    rel_rmse=float(r["max_leg_rel_rmse"]),
                    cosine=float(r["min_leg_cosine"]),
                    trainable=bool(r["trainable"]),
                    val_loss_delta=r.get("micro_loss_delta"),
                    genome=r["genome"],
                )
                for r in pf
            ]
            best_i = max(range(len(pts)), key=lambda i: (int(pts[i].trainable), pts[i].speedup))
            op = EvolvedOp(
                name=name, kind="fp8_joint_gemm", pareto=pts, active_idx=best_i,
                transpose_rhs=trans_rhs, constraints=cons_dict, optimizer_stats=res.get("optimizer_stats"),
            )
        elif trainable and spec.mode == "unbiased" and cons is None:
            from cubeans.evolve.unbiased_gemm_fb import evolve_unbiased_gemm_fb
            from gemm.sparse_evo.stage1_pareto import _bench_l2_flushed_ms, _make_l2_flush_buffer

            dev = torch.device(device)
            a_dev = a.to(dev, dtype=torch.bfloat16).contiguous()
            b_dev = (b.t().contiguous() if trans_rhs else b.contiguous()).to(dev, dtype=torch.bfloat16)
            dc_dev = torch.randn((M, N), device=dev, dtype=torch.bfloat16) * 0.02
            flush = _make_l2_flush_buffer(dev, size_mb=64)
            base_f = _bench_l2_flushed_ms(lambda: torch.mm(a_dev, b_dev.t()), flush, warmup=3, iters=8)
            base_fb = _bench_l2_flushed_ms(
                lambda: (torch.mm(a_dev, b_dev.t()), torch.mm(dc_dev, b_dev), torch.mm(dc_dev.t(), a_dev)),
                flush,
                warmup=3,
                iters=8,
            )
            wls = [{"name": name, "M": M, "N": N, "K": K, "A": a_dev, "B": b_dev, "dC": dc_dev, "base_f_ms": base_f, "base_fb_ms": base_fb}]
            res = evolve_unbiased_gemm_fb(
                workloads=wls,
                max_pers_bias=spec.max_pers_bias if spec.max_pers_bias is not None else 0.12,
                max_mean_log_norm=spec.max_log_norm if spec.max_log_norm is not None else 0.15,
                max_step_log_norm=spec.max_step_log_norm if spec.max_step_log_norm is not None else 2.20,
                max_adam_cycle=spec.max_adam_cycle if spec.max_adam_cycle is not None else 0.28,
                max_muon_cycle=spec.max_muon_cycle if spec.max_muon_cycle is not None else 0.28,
                max_step_var=spec.max_step_var,
                time_budget_s=tb_s if tb_s is not None else 3600.0,
                max_evals=None if tb_s is not None else int(budget),
                require_zero_spill=eff_zero_spill,
                optimizer=optimizer,
                compile_workers=min(6, max(1, int(budget))) if tb_s is None else 6,
                device=device,
                seed=seed,
                bench_iters=4,
                verbose=verbose,
            )
            pf = res["pareto_front"]
            pts = [
                EvolvedParetoPoint(
                    kind="unbiased_gemm",
                    fingerprint=r["fingerprint"],
                    desc=r["desc"],
                    speedup=float(r["speedup_fb"]),
                    native_speedup=float(r["speedup_f"]),
                    rel_rmse=float(r["pareto_err"]),
                    cosine=max(0.0, 1.0 - float(r["adam_cycle"])),
                    trainable=bool(r["trainable"]),
                    val_loss_delta=None,
                    genome={"cbean_text": r["cbean_text"]},
                    pers_bias=float(r["pers_bias"]),
                    mean_log_norm=float(r["mean_log_norm"]),
                    step_log_norm=float(r["step_log_norm"]),
                    adam_cycle=float(r["adam_cycle"]),
                    muon_cycle=float(r["muon_cycle"]),
                    step_var=float(r["step_var"]),
                )
                for r in pf
            ]
            best_i = max(range(len(pts)), key=lambda i: (int(pts[i].trainable), pts[i].speedup))
            op = EvolvedOp(
                name=name, kind="unbiased_gemm", pareto=pts, active_idx=best_i,
                transpose_rhs=trans_rhs, constraints=cons_dict, optimizer_stats=res.get("optimizer_stats"),
            )
        elif trainable:
            from gemm.sparse_evo.joint_cbean import run_joint_cbean_evolution
            res = run_joint_cbean_evolution(
                budget=budget,
                time_budget_s=tb_s,
                max_error=max_err,
                min_cosine=min_cos,
                full_isa=full_isa,
                constraints=cons,
                optimizer=optimizer,
                shapes=shapes,
                device=device,
                seed=seed,
                require_zero_spill=eff_zero_spill,
                bench_iters=6,
                run_micro_probe=True,
                verbose=verbose,
            )
            pf = res["pareto_front"]
            pts = [
                EvolvedParetoPoint(
                    kind="joint_gemm",
                    fingerprint=r["fingerprint"],
                    desc=r["desc"],
                    speedup=float(r["joint_speedup"]),
                    native_speedup=float(r["fwd_speedup"]),
                    rel_rmse=float(r["max_leg_rel_rmse"]),
                    cosine=float(r["min_leg_cosine"]),
                    trainable=bool(r["trainable"]),
                    val_loss_delta=r.get("micro_loss_delta"),
                    genome=r["genome"],
                )
                for r in pf
            ]
            best_i = max(range(len(pts)), key=lambda i: (int(pts[i].trainable), pts[i].speedup))
            op = EvolvedOp(
                name=name, kind="joint_gemm", pareto=pts, active_idx=best_i,
                transpose_rhs=trans_rhs, constraints=cons_dict, optimizer_stats=res.get("optimizer_stats"),
            )
        else:
            from gemm.sparse_evo.free_rein import run_free_rein_evolution
            res = run_free_rein_evolution(
                budget=budget,
                time_budget_s=tb_s,
                max_error=max_err,
                min_cosine=min_cos,
                full_isa=full_isa,
                constraints=cons,
                optimizer=optimizer,
                shapes=shapes,
                device=device,
                seed=seed,
                require_zero_spill=eff_zero_spill,
                bench_iters=6,
                verbose=verbose,
            )
            pts = [
                EvolvedParetoPoint(
                    kind="pair_gemm",
                    fingerprint=r.fingerprint,
                    desc=r.desc,
                    speedup=float(r.geomean_speedup),
                    native_speedup=float(r.geomean_speedup),
                    rel_rmse=float(r.mean_rel_rmse),
                    cosine=float(r.mean_cosine_sim),
                    trainable=False,
                    val_loss_delta=None,
                    genome=r.genome,
                )
                for r in res.pareto_front
            ]
            best_i = max(range(len(pts)), key=lambda i: pts[i].speedup)
            op = EvolvedOp(
                name=name, kind="pair_gemm", pareto=pts, active_idx=best_i,
                transpose_rhs=trans_rhs, constraints=cons_dict,
            )

    elif family == "attention":
        q = inputs[0]
        B, H, T, D = (int(x) for x in q.shape)
        verify_dims = {"B": B, "H": H, "T": T, "D": D}
        if trainable and spec.mode == "unbiased" and cons is None and not fp8_only:
            from cubeans.evolve.unbiased_sdpa_fb import build_sdpa_workloads, evolve_unbiased_sdpa_fb

            dev = torch.device(device)
            wls = build_sdpa_workloads(dev, shapes=((name, B, H, T, D),), bench_iters=6)
            res = evolve_unbiased_sdpa_fb(
                workloads=wls,
                max_fwd_err=spec.max_fwd_err if spec.max_fwd_err is not None else 0.08,
                max_pers_bias=spec.max_pers_bias if spec.max_pers_bias is not None else 0.08,
                max_mean_log_norm=spec.max_log_norm if spec.max_log_norm is not None else 0.15,
                max_adam_cycle=spec.max_adam_cycle if spec.max_adam_cycle is not None else 0.05,
                max_step_var=spec.max_step_var,
                time_budget_s=tb_s if tb_s is not None else 3600.0,
                max_evals=None if tb_s is not None else int(budget),
                require_zero_spill=eff_zero_spill,
                optimizer=optimizer,
                compile_workers=min(6, max(1, int(budget))) if tb_s is None else 6,
                device=device,
                seed=seed,
                bench_iters=4,
                verbose=verbose,
            )
            pts = [
                EvolvedParetoPoint(
                    kind="unbiased_sdpa",
                    fingerprint=r["fingerprint"],
                    desc=r["desc"],
                    speedup=float(r["speedup_fb"]),
                    native_speedup=float(r["speedup_f"]),
                    rel_rmse=float(r["fwd_err"]),
                    cosine=max(0.0, 1.0 - float(r["adam_cycle"])),
                    trainable=bool(r["trainable"]),
                    val_loss_delta=None,
                    genome={"cbean_text": r["cbean_text"]},
                    pers_bias=float(r["pers_bias"]),
                    mean_log_norm=float(r["mean_log_norm"]),
                    adam_cycle=float(r["adam_cycle"]),
                    step_var=float(r["step_var"]),
                    fwd_err=float(r["fwd_err"]),
                )
                for r in res["pareto_front"]
            ]
            best_i = max(range(len(pts)), key=lambda i: (int(pts[i].trainable), pts[i].speedup))
            op = EvolvedOp(
                name=name, kind="unbiased_sdpa", pareto=pts, active_idx=best_i,
                constraints=cons_dict, optimizer_stats=res.get("optimizer_stats"),
            )
        else:
            from gemm.sparse_evo.attn_cbean import run_lossy_attn_evolution
            res = run_lossy_attn_evolution(
                budget=budget,
                time_budget_s=tb_s,
                max_error=max_err,
                min_cosine=min_cos,
                full_isa=full_isa,
                fp8_only=fp8_only,
                constraints=cons,
                optimizer=optimizer,
                shapes=((name, B, H, T, D),),
                device=device,
                seed=seed,
                require_zero_spill=eff_zero_spill,
                bench_iters=6,
                run_micro_probe=trainable,
                verbose=verbose,
            )
            pts = [
                EvolvedParetoPoint(
                    kind="lossy_attn",
                    fingerprint=r["fingerprint"],
                    desc=r["desc"],
                    speedup=float(r["fb_speedup"] if trainable else r["fwd_speedup"]),
                    native_speedup=float(r.get("native_fwd_speedup", r["fwd_speedup"])),
                    rel_rmse=float(r["fwd_rel_rmse"]),
                    cosine=float(r["fwd_cosine"]),
                    trainable=bool(r["trainable"]),
                    val_loss_delta=r.get("micro_loss_delta"),
                    genome=r["genome"],
                )
                for r in res["pareto_front"]
            ]
            best_i = max(range(len(pts)), key=lambda i: (int(pts[i].trainable), pts[i].speedup))
            op = EvolvedOp(
                name=name, kind="lossy_attn", pareto=pts, active_idx=best_i,
                constraints=cons_dict, optimizer_stats=res.get("optimizer_stats"),
            )

    else:
        bean_src, launch_spec = transpile_fx_to_bean(ref, inputs, name=name)
        op = _evolve_generic_v2_op(
            bean_src, ref, inputs, name=name, target=spec, constraints=cons, optimizer=optimizer,
            budget=budget, time_budget_s=tb_s, full_isa=full_isa, device=device, seed=seed, verbose=verbose,
        )
        op.generic_launch_spec = launch_spec
        sh = launch_spec.get("out_shape", [])
        if len(sh) == 1:
            verify_dims = {"M": int(sh[0])}
        elif len(sh) == 2:
            verify_dims = {"M": int(sh[0]), "D": int(sh[1])}

    _verify_cbean_lean_if_requested(op, cons, verify_dims)
    if out_cbean is not None:
        op.save(out_cbean)
    return op


def _parse_einsum_2in(expr: str) -> Tuple[List[str], List[str], List[str]]:
    lhs, rhs = expr.replace(" ", "").split("->")
    a_s, b_s = lhs.split(",")
    return list(a_s), list(b_s), list(rhs)


def evolve_einsum(
    expr: str,
    *,
    shapes: Dict[str, int],
    dtypes: Tuple[str, str, str] = ("bf16", "bf16", "bf16"),
    inputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    name: Optional[str] = None,
    trainable: bool = True,
    target: Optional[AccuracySpec] = None,
    constraints: Optional[EvolutionConstraints] = None,
    optimizer: Optional[Union[str, Any]] = None,
    budget: int = 24,
    time_budget: Optional[Union[str, float]] = None,
    full_isa: bool = False,
    device: str = "cuda:0",
    seed: int = 20261223,
    out_cbean: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> EvolvedOp:
    """Einsum shorthand frontend into `cubeans.evolve_op` (e.g. `'m k, n k -> m n'` or `'m k, k n -> m n'`)."""
    a_ax, b_ax, o_ax = _parse_einsum_2in(expr)
    dev = torch.device(device)
    dt_a = _torch_dtype_from_name(dtypes[0])
    dt_b = _torch_dtype_from_name(dtypes[1])
    op_name = name or ("einsum_" + re.sub(r"[^a-zA-Z0-9]+", "_", expr).strip("_"))

    if inputs is not None:
        A, B = inputs[0].to(dev), inputs[1].to(dev)
    else:
        from gemm.sparse_evo.stage1_pareto import make_realistic_training_pair
        if len(a_ax) == 2 and len(b_ax) == 2 and len(o_ax) == 2:
            m_sym, k_sym = a_ax[0], a_ax[1]
            if b_ax[1] == k_sym:
                n_sym = b_ax[0]
                A, B = make_realistic_training_pair(shapes[m_sym], shapes[n_sym], shapes[k_sym], device=dev, seed=seed)
                A, B = A.to(dt_a), B.to(dt_b)
            elif b_ax[0] == k_sym:
                n_sym = b_ax[1]
                A, Bt = make_realistic_training_pair(shapes[m_sym], shapes[n_sym], shapes[k_sym], device=dev, seed=seed)
                A, B = A.to(dt_a), Bt.t().contiguous().to(dt_b)
            else:
                A = torch.randn([shapes[x] for x in a_ax], device=dev, dtype=dt_a) * 0.05
                B = torch.randn([shapes[x] for x in b_ax], device=dev, dtype=dt_b) * 0.05
        else:
            A = torch.randn([shapes[x] for x in a_ax], device=dev, dtype=dt_a) * 0.05
            B = torch.randn([shapes[x] for x in b_ax], device=dev, dtype=dt_b) * 0.05

    # Standard 2D GEMM forms route straight through `evolve_op` (joint_cbean / free_rein)
    if len(a_ax) == 2 and len(b_ax) == 2 and len(o_ax) == 2 and o_ax[0] == a_ax[0]:
        if b_ax[1] == a_ax[1] and o_ax[1] == b_ax[0]:
            return evolve_op(
                lambda x, w: torch.mm(x, w.t()),
                (A, B),
                name=op_name,
                trainable=trainable,
                target=target,
                constraints=constraints,
                optimizer=optimizer,
                budget=budget,
                time_budget=time_budget,
                full_isa=full_isa,
                device=device,
                seed=seed,
                out_cbean=out_cbean,
                verbose=verbose,
            )
        if b_ax[0] == a_ax[1] and o_ax[1] == b_ax[1]:
            return evolve_op(
                lambda x, w: torch.mm(x, w),
                (A, B),
                name=op_name,
                trainable=trainable,
                target=target,
                constraints=constraints,
                optimizer=optimizer,
                budget=budget,
                time_budget=time_budget,
                full_isa=full_isa,
                device=device,
                seed=seed,
                out_cbean=out_cbean,
                verbose=verbose,
            )

    # General batched contraction einsum (e.g. "b m k, b n k -> b m n") -> direct Bean `contract` seed!
    k_set = (set(a_ax) & set(b_ax)) - set(o_ax)
    if len(k_set) != 1:
        raise ValueError(f"Unsupported einsum {expr!r}; expected exactly 1 contracted axis, found {k_set}")
    k_sym = next(iter(k_set))
    da_s = _bean_dtype_from_torch(A.dtype)
    db_s = _bean_dtype_from_torch(B.dtype)
    do_s = dtypes[2].strip().lower()
    a_dims = ", ".join(x.upper() for x in a_ax)
    b_dims = ", ".join(x.upper() for x in b_ax)
    o_dims = ", ".join(x.upper() for x in o_ax)
    a_idx = ", ".join(":" if x == k_sym else x for x in a_ax)
    b_idx = ", ".join(":" if x == k_sym else x for x in b_ax)
    o_idx = ", ".join(o_ax)
    rhs_t = "^T" if b_ax[-1] == k_sym else ""
    pars = "\n".join(f"{'  ' * (i + 1)}par {ax} in 0..{ax.upper()} {{" for i, ax in enumerate(o_ax))
    closes = "\n".join(f"{'  ' * (len(o_ax) - i)}}}" for i in range(len(o_ax)))
    pad = "  " * (len(o_ax) + 1)
    bean_src = (
        f"bean {op_name}(A: {da_s}[{a_dims}], B: {db_s}[{b_dims}]) -> (C: {do_s}[{o_dims}]) {{\n"
        f"{pars}\n"
        f"{pad}C[{o_idx}] := {do_s}(contract(A[{a_idx}], B[{b_idx}]{rhs_t}))\n"
        f"{closes}\n"
        f"}}\n"
    )
    op = _evolve_generic_v2_op(
        bean_src,
        lambda x, y: torch.einsum(expr, x.float(), y.float()).to(_torch_dtype_from_name(do_s)),
        (A, B),
        name=op_name,
        target=target or AccuracySpec(),
        constraints=constraints,
        optimizer=optimizer,
        budget=budget,
        time_budget_s=_parse_time_budget(time_budget),
        full_isa=full_isa,
        device=device,
        seed=seed,
        verbose=verbose,
    )
    if out_cbean is not None:
        op.save(out_cbean)
    return op


# ============================================================================
# 6. Model-Level Lossy Compiler (`compile_lossy_model` / `cubeans.compile(..., mode="lossy")`)
# ============================================================================

class EvolvedLinear(nn.Module):
    """Drop-in `nn.Linear` replacement backed by an evolved pure-Bean `.cbean` `EvolvedOp`."""

    def __init__(self, orig: nn.Linear, op: EvolvedOp) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight = orig.weight
        self.bias = orig.bias
        self.op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.op(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y


def compile_lossy_model(
    model: nn.Module,
    *,
    example_inputs: Optional[Any] = None,
    target: Optional[AccuracySpec] = None,
    constraints: Optional[EvolutionConstraints] = None,
    optimizer: Optional[Union[str, Any]] = None,
    budget: int = 16,
    time_budget: Optional[Union[str, float]] = None,
    trainable: bool = True,
    gemm_cbean: Optional[Union[str, Path, EvolvedOp]] = None,
    sdpa_cbean: Optional[Union[str, Path, EvolvedOp]] = None,
    min_linear_dim: int = 256,
    device: str = "cuda:0",
    verbose: bool = True,
) -> nn.Module:
    """Compile a PyTorch `nn.Module` in lossy `.cbean` mode, evolving or loading pure-Bean GEMM/SDPA capsules."""
    spec = target or AccuracySpec()
    # Discover eligible nn.Linear modules (skip tiny embeddings/lm_heads with small dims or non-multiple of 64)
    eligible: List[Tuple[str, nn.Module, str, nn.Linear]] = []
    rep_shape: Optional[Tuple[int, int, int]] = None
    for full_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            N, K = int(mod.out_features), int(mod.in_features)
            if N >= min_linear_dim and K >= min_linear_dim and (N % 64 == 0) and (K % 64 == 0):
                parent_name, _, attr = full_name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                eligible.append((full_name, parent, attr, mod))
                if rep_shape is None or (N * K > rep_shape[1] * rep_shape[2]):
                    M = 512
                    if isinstance(example_inputs, torch.Tensor) and example_inputs.ndim >= 2:
                        M = int(math.prod(example_inputs.shape[:-1]))
                    elif isinstance(example_inputs, (tuple, list)) and example_inputs and isinstance(example_inputs[0], torch.Tensor):
                        t0 = example_inputs[0]
                        if t0.ndim >= 2:
                            M = int(math.prod(t0.shape[:-1]))
                    M = max(128, (M // 64) * 64)
                    rep_shape = (M, N, K)

    if not eligible:
        return model

    if isinstance(gemm_cbean, EvolvedOp):
        gemm_op = gemm_cbean
    elif gemm_cbean is not None:
        gemm_op = load_cbean(gemm_cbean)
    else:
        assert rep_shape is not None
        M, N, K = rep_shape
        gemm_op = evolve_einsum(
            "m k, n k -> m n",
            shapes={"m": M, "n": N, "k": K},
            trainable=trainable,
            target=spec,
            constraints=constraints,
            optimizer=optimizer,
            budget=budget,
            time_budget=time_budget,
            device=device,
            verbose=verbose,
        )

    for _full_name, parent, attr, lin in eligible:
        setattr(parent, attr, EvolvedLinear(lin, gemm_op))

    ops_map: Dict[str, EvolvedOp] = {"gemm": gemm_op}
    if sdpa_cbean is not None:
        ops_map["sdpa"] = sdpa_cbean if isinstance(sdpa_cbean, EvolvedOp) else load_cbean(sdpa_cbean)
    setattr(model, "_cubeans_lossy_ops", ops_map)
    return model
