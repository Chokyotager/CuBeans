"""Universal Self-Calibrating `CuBeansLinear` Drop-In (`gemm/linear.py`).

Replaces **every `nn.Linear`** in **any PyTorch model** (LLM, ViT, DiT, Whisper, etc.) with
evolved `.bean` GP GEMM programs — zero model-specific code:
  1. Calibrates once on an unlabeled forward pass to discover every unique `(N, K)` shape family
     and capture representative input activations per layer.
  2. Evolves (or reuses cached) maximum-freedom `.bean` GP GEMM Pareto frontiers per `(N, K)` shape.
  3. Replaces every `nn.Linear` with a dynamic-M `CuBeansLinear` executing the fastest evolved
     `.bean` program within that layer's error budget, plus an architecture-agnostic 1-slot
     shared-input quantization cache so sibling projections sharing an input tensor (`q/k/v` or
     `gate/up`) automatically avoid redundant quantization passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gemm.gp_bean import (
    BeanProgramGenome,
    GPBeanResult,
    _BeanStageCompilerCache,
    evolve_bean_gp_gemm,
    materialize_genome_runner,
)


class CuBeansLinear(nn.Module):
    """Generic drop-in replacement for any `nn.Linear` backed by an evolved `.bean` GP genome."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        run_fn: Callable[[torch.Tensor], torch.Tensor],
        bias: Optional[torch.Tensor],
        *,
        program_name: str,
        speedup_est: float = 1.0,
        rel_l2_est: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._run_fn = run_fn
        self.program_name = program_name
        self.speedup_est = float(speedup_est)
        self.rel_l2_est = float(rel_l2_est)
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().clone())
        else:
            self.bias_buf = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        y2 = self._run_fn(x2)
        if self.bias_buf is not None:
            y2 = y2 + self.bias_buf
        return y2.view(*orig_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"program={self.program_name}, est={self.speedup_est:.2f}x, err={self.rel_l2_est:.4f}"
        )

    @classmethod
    def from_fused_view(
        cls,
        weight: torch.Tensor,
        *,
        dtype: str = "f8e4m3",
        A_cal: Optional[torch.Tensor] = None,
        view_mode: str = "static",
        block_k: int = 64,
        pipe_stages: int = 2,
        split_k: int = 1,
        split_k_mode: str = "workspace",
        bias: Optional[torch.Tensor] = None,
    ) -> "CuBeansLinear":
        """Build a zero-prep-kernel `CuBeansLinear` using Bean v0.5.2 fused Global->SMEM operand views."""
        from gemm.capsule_v3 import _quantize_weight_blockwise, _quantize_weight_rowwise
        from gemm.gp_bean import _calibrate_static_scale, _quant_bounds
        from gemm.router import GeneralizedGEMM

        N, K = int(weight.shape[0]), int(weight.shape[1])
        qmax = _quant_bounds(dtype)
        a_sc = _calibrate_static_scale(A_cal, qmax, 1.0) if A_cal is not None else (1.0 / qmax)
        inv_a = 1.0 / max(a_sc, 1e-6)
        gemm = GeneralizedGEMM.fused_view(
            dtype,
            view_mode=view_mode,
            block_k=block_k,
            pipe_stages=pipe_stages,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        if view_mode == "block_scale":
            wq, sb = _quantize_weight_blockwise(weight, dtype, block_k=block_k)
            kb = K // block_k
            sa_st: List[Any] = [0, None]
            out_st: List[Any] = [0, None]

            def _run(x2: torch.Tensor, _g=gemm, _wq=wq, _sb=sb, _inv=inv_a, _asc=a_sc, _kb=kb, _N=N, _sas=sa_st, _os=out_st):
                m = int(x2.shape[0])
                if _sas[0] != m:
                    _sas[:] = [m, torch.ones((m, _kb), device=x2.device, dtype=torch.float32)]
                if _os[0] != m:
                    _os[:] = [m, torch.empty((m, _N), device=x2.device, dtype=torch.bfloat16)]
                return _g(x2, _wq, scale_a=_sas[1], scale_b=_sb, inv_a_scale=_inv, out_scale=_asc, out=_os[1])
        else:
            wq, sb = _quantize_weight_rowwise(weight, dtype)
            out_st = [0, None]

            def _run(x2: torch.Tensor, _g=gemm, _wq=wq, _sb=sb, _inv=inv_a, _asc=a_sc, _N=N, _os=out_st):
                m = int(x2.shape[0])
                if _os[0] != m:
                    _os[:] = [m, torch.empty((m, _N), device=x2.device, dtype=torch.bfloat16)]
                return _g(x2, _wq, scale_b=_sb, inv_a_scale=_inv, out_scale=_asc, out=_os[1])

        return cls(K, N, _run, bias, program_name=f"v052_fused_view_{dtype}_{view_mode}")

    @classmethod
    def from_sp24(
        cls,
        weight: torch.Tensor,
        *,
        dtype: str = "bf16",
        col_rms: Optional[torch.Tensor] = None,
        tile_k: Optional[int] = None,
        pipe_stages: int = 2,
        split_k: int = 1,
        split_k_mode: str = "workspace",
        bias: Optional[torch.Tensor] = None,
    ) -> "CuBeansLinear":
        """Build a pure-Bean v0.5.2 `contract_sp24` `CuBeansLinear` across `bf16`/`f16`/`i8`/`f8e4m3`/`f8e5m2`."""
        from cubeans.nn.sparse import pack_sp24_weight
        from gemm.router import GeneralizedGEMM

        N, K = int(weight.shape[0]), int(weight.shape[1])
        w_nz, w_meta, w_sc = pack_sp24_weight(weight, col_rms, dtype=dtype)
        gemm = GeneralizedGEMM.sp24(
            dtype,
            tile_k=tile_k,
            pipe_stages=pipe_stages,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        out_st: List[Any] = [0, None]

        def _run(x2: torch.Tensor, _g=gemm, _wnz=w_nz, _wm=w_meta, _wsc=w_sc, _N=N, _os=out_st):
            m = int(x2.shape[0])
            if _os[0] != m:
                _os[:] = [m, torch.empty((m, _N), device=x2.device, dtype=torch.bfloat16)]
            return _g(x2, _wnz, w_meta=_wm, scale_b=_wsc, out=_os[1])

        return cls(K, N, _run, bias, program_name=f"v052_sp24_{dtype}")


@dataclass
class ReplaceLinearsReport:
    total_linears: int
    replaced: int
    skipped: int
    unique_shapes: int
    shape_results: Dict[str, Dict[str, Any]]
    layer_programs: Dict[str, str]


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _pick_pareto_candidate(res: GPBeanResult, max_rel_l2: float):
    eligible = [c for c in res.pareto_front if c.rel_l2_error <= max_rel_l2 and "branches" in c.genome]
    if eligible:
        return min(eligible, key=lambda c: c.latency_ms)
    # Fallback to most accurate non-reference candidate if budget is very tight
    non_ref = [c for c in res.pareto_front if "branches" in c.genome]
    if non_ref:
        best_acc = min(non_ref, key=lambda c: (c.rel_l2_error, c.latency_ms))
        if best_acc.rel_l2_error <= max_rel_l2 * 1.5 and best_acc.speedup_vs_bf16 > 1.02:
            return best_acc
    return None


def replace_all_linears(
    model: nn.Module,
    cal_fn: Callable[[nn.Module], Any],
    *,
    max_rel_l2: float = 0.08,
    head_max_rel_l2: Optional[float] = 0.04,
    budget_per_shape: int = 160,
    max_branches: int = 2,
    max_compiles_per_shape: int = 24,
    allow_sparsity: bool = True,
    use_cuda_graph: bool = True,
    min_dim: int = 128,
    warmup: int = 6,
    iters: int = 25,
    seed: int = 20261223,
    export_dir: Optional[Path] = None,
    pre_evolved: Optional[Dict[Tuple[int, int], GPBeanResult]] = None,
    shared_quant_cache: Optional[Dict[str, Any]] = None,
    kcache: Optional[_BeanStageCompilerCache] = None,
) -> Tuple[ReplaceLinearsReport, Dict[Tuple[int, int], GPBeanResult], Dict[str, Any], _BeanStageCompilerCache]:
    """Replace EVERY `nn.Linear` in `model` with evolved `.bean` GP GEMM programs.

    Completely model-agnostic: discovers all `nn.Linear` layers, clusters them by `(N, K)` shape,
    evolves a maximum-freedom `.bean` GP Pareto front per unique `(N, K)` shape (or reuses
    `pre_evolved`), and swaps each layer with a dynamic-M `CuBeansLinear`.
    """
    linears: List[Tuple[str, nn.Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]

    # 1. Capture one calibration activation tensor per linear layer (zero model-specific logic!)
    cal_inputs: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in linears:
        def _mk(nm: str):
            def _h(m, inp, out):
                if nm not in cal_inputs and len(inp) > 0 and isinstance(inp[0], torch.Tensor):
                    cal_inputs[nm] = inp[0].detach().reshape(-1, inp[0].shape[-1]).contiguous()
            return _h
        hooks.append(mod.register_forward_hook(_mk(name)))

    with torch.no_grad():
        cal_fn(model)
    for h in hooks:
        h.remove()

    # 2. Cluster active linear layers by `(N, K)` shape and pick a middle-layer representative per shape
    by_shape: Dict[Tuple[int, int], List[Tuple[str, nn.Linear]]] = {}
    for name, mod in linears:
        if name not in cal_inputs:
            continue
        N, K = int(mod.out_features), int(mod.in_features)
        if N < min_dim or K < min_dim:
            continue
        by_shape.setdefault((N, K), []).append((name, mod))

    if kcache is None:
        kcache = _BeanStageCompilerCache(max_compiles=max(48, max_compiles_per_shape * max(1, len(by_shape))))
    shape_results: Dict[Tuple[int, int], GPBeanResult] = dict(pre_evolved or {})

    # 3. Evolve maximum-freedom `.bean` GP Pareto front once per unique `(N, K)` shape
    for (N, K), group in by_shape.items():
        if (N, K) in shape_results:
            continue
        rep_name, rep_mod = group[len(group) // 2]
        A_rep = cal_inputs[rep_name]
        W_rep = rep_mod.weight.detach().contiguous()
        s_dir = (Path(export_dir) / f"shape_{N}x{K}") if export_dir is not None else None
        res = evolve_bean_gp_gemm(
            A_rep,
            W_rep,
            budget=budget_per_shape,
            max_branches=max_branches,
            max_rel_l2=max_rel_l2,
            allow_sparsity=allow_sparsity,
            use_cuda_graph=use_cuda_graph,
            max_compiles=max_compiles_per_shape,
            seed=seed ^ (N * 31 + K),
            warmup=warmup,
            iters=iters,
            export_dir=s_dir,
            kcache=kcache,
        )
        shape_results[(N, K)] = res

    # 4. Materialize a `CuBeansLinear` for EVERY linear layer using the evolved genome for its `(N, K)`
    qcache = shared_quant_cache if shared_quant_cache is not None else {}
    replaced = 0
    skipped = 0
    layer_programs: Dict[str, str] = {}

    for idx_l, (name, mod) in enumerate(linears):
        N, K = int(mod.out_features), int(mod.in_features)
        if name not in cal_inputs or (N, K) not in shape_results:
            skipped += 1
            continue

        # Automatically tighten error budget on very large output heads (e.g. vocab projection) or first/last layers
        is_edge = (idx_l == 0) or (idx_l == len(linears) - 1) or (N >= 32768)
        budget_err = head_max_rel_l2 if (is_edge and head_max_rel_l2 is not None) else max_rel_l2

        res = shape_results[(N, K)]
        cand = _pick_pareto_candidate(res, budget_err)
        if cand is None or cand.speedup_vs_bf16 <= 1.01:
            skipped += 1
            layer_programs[name] = "cublas_bf16_kept"
            continue

        genome = BeanProgramGenome.from_dict(cand.genome)
        A_cal = cal_inputs[name]
        W = mod.weight.detach().contiguous()
        mat = materialize_genome_runner(genome, A_cal, W, kcache, shared_quant_cache=qcache)
        if mat is None:
            skipped += 1
            layer_programs[name] = "cublas_bf16_fallback"
            continue

        run_fn, _, _ = mat
        new_mod = CuBeansLinear(
            K,
            N,
            run_fn,
            mod.bias,
            program_name=cand.name,
            speedup_est=cand.speedup_vs_bf16,
            rel_l2_est=cand.rel_l2_error,
        )
        _set_submodule(model, name, new_mod)
        replaced += 1
        layer_programs[name] = cand.name

    # Free calibration activations
    cal_inputs.clear()
    torch.cuda.empty_cache()

    summary_shapes = {
        f"{N}x{K}": {
            "baseline_ms": round(r.baseline_ms, 4),
            "pareto_count": len(r.pareto_front),
            "best": r.best_within_budget.name,
            "best_speedup": r.best_within_budget.speedup_vs_bf16,
            "best_err": r.best_within_budget.rel_l2_error,
        }
        for (N, K), r in shape_results.items()
    }
    report = ReplaceLinearsReport(
        total_linears=len(linears),
        replaced=replaced,
        skipped=skipped,
        unique_shapes=len(by_shape),
        shape_results=summary_shapes,
        layer_programs=layer_programs,
    )
    return report, shape_results, qcache, kcache
