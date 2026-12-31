"""Native FP8 / INT8 Approximate GEMM Pareto Evolver (`gemm/evolve_fp8_i8.py`).

Evolves accuracy-vs-speed Pareto frontiers *on top of* native FP8 (`f8e4m3`) and INT8 (`i8`)
Tensor-Core GEMMs on Ada (`sm_89`) using real LLM weights and held-out activations.

Contract:
    Input:  Native quantized activations `A_q: (f8e4m3 | i8)[M, K]` + `ScaleA: f32[M]`
            (as produced by fused `RMSNorm->Quant` or `SwiGLU->Quant` kernels)
    Output: `C: bf16[M, N]`
    Goal:   Simultaneously minimize cold-L2 GPU latency (`ms`, measured inside a rotating
            >80 MB cold-L2 CUDA Graph so host launch jitter is zero for ALL candidates
            and baselines) AND held-out validation `rel_rmse(C, A_bf16 @ B^T)`.

Search space on top of native FP8 / INT8:
  1. `dense`        — Native cuBLASLt FP8, PyTorch `_int_mm` + Bean dequant, or pure-Bean TC-MMA
  2. `sparse24`     — Hardware 2:4 INT8 (`mma.sp.m16n8k64` via cuSPARSELt + Bean transpose/scale)
                      with choice of Wanda / SparseGPT-Hessian / ridge-refit & optional 2:4 K-perm
  3. `sparse24_lr`  — Hardware 2:4 INT8 + activation-weighted low-rank INT8/FP8 residual
  4. `sparse24_out` — Hardware 2:4 INT8 + exact dense top-K outlier channel residual
  5. `k_pruned`     — 1-byte pure-Bean K-gather + prior-anchored ridge-refitted FP8/INT8 GEMM
  6. `lowrank`      — 2-stage activation-weighted low-rank factorization in native FP8/INT8
  7. `hybrid_k_lr`  — K-pruned + low-rank residual in native FP8/INT8
  8. `n_cur`        — Output-row CUR/Nyström factorization in native FP8/INT8
  + Per-genome `smooth_alpha` (SmoothQuant channel-scale migration for INT8 outlier taming!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel
from gemm.gp_bean import _quant_fp8_row, _quant_i8_row, synthesize_bean_stage_source


# Pure-Bean leaf kernels for 1-byte gather, INT32->BF16 dequant, and 2:4 transpose+scale epilogues
_LEAF_CACHE: Dict[str, Any] = {}


def _get_leaf_kernels() -> Dict[str, Any]:
    if _LEAF_CACHE:
        return _LEAF_CACHE
    wdir = Path(tempfile.mkdtemp(prefix="cubeans_fp8i8_evo_"))

    sources = {
        "dequant_i32_bf16": """bean evo_dequant_i32_bf16(Acc: i32[M, N], ScaleA: f32[M], ScaleB: f32[N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(f32(Acc[m, n]) * ScaleA[m] * ScaleB[n])
    }
  }
}""",
        "tr_scale_nm_bf16": """bean evo_tr_scale_nm_bf16(Ynm: bf16[N, M], ScaleA: f32[M]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(f32(Ynm[n, m]) * ScaleA[m])
    }
  }
}""",
        "tr_scale_add_nm_bf16": """bean evo_tr_scale_add_nm_bf16(Ynm: bf16[N, M], ScaleA: f32[M], Res: bf16[M, N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(f32(Ynm[n, m]) * ScaleA[m] + f32(Res[m, n]))
    }
  }
}""",
        "gather_i8_1d": """bean evo_gather_i8_1d(A: i8[M, K], Idx: i32[KA]) -> (As: i8[M, KA]) {
  par m in 0..M {
    par k in 0..KA {
      As[m, k] := A[m, clamp_idx(Idx[k], K)]
    }
  }
}""",
        "gather_f8_1d": """bean evo_gather_f8_1d(A: f8e4m3[M, K], Idx: i32[KA]) -> (As: f8e4m3[M, KA]) {
  par m in 0..M {
    par k in 0..KA {
      As[m, k] := A[m, clamp_idx(Idx[k], K)]
    }
  }
}""",
        "add_bf16_2d": """bean evo_add_bf16_2d(X: bf16[M, N], Y: bf16[M, N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(f32(X[m, n]) + f32(Y[m, n]))
    }
  }
}""",
        "row_quant_f8": """bean evo_row_quant_f8(X: bf16[M, K], q_eps: f32) -> (Q: f8e4m3[M, K], Scale: f32[M]) {
  par m in 0..M {
    let amax = tile_fold k in 0..K using Max { abs(f32(X[m, k])) }
    let sc = max(amax / 448.0, q_eps)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..K {
      Q[m, k] := f8e4m3(f32(X[m, k]) * inv_sc)
    }
  }
}""",
        "row_quant_i8": """bean evo_row_quant_i8(X: bf16[M, K], q_eps: f32) -> (Q: i8[M, K], Scale: f32[M]) {
  par m in 0..M {
    let amax = tile_fold k in 0..K using Max { abs(f32(X[m, k])) }
    let sc = max(amax / 127.0, q_eps)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..K {
      Q[m, k] := i8(clamp(f32(X[m, k]) * inv_sc, -127.0, 127.0))
    }
  }
}""",
    }
    for name, src in sources.items():
        p = wdir / f"{name}.bean"
        p.write_text(src, encoding="utf-8")
        _LEAF_CACHE[name] = compile_kernel(p, dtype="native", fp_contract="fast_math", require_zero_spill=False)

    # Pure-Bean INT8 TC-MMA kernel (evolved fast tile 64x128x128)
    p_i8 = wdir / "evo_mm_i8_fast.bean"
    p_i8.write_text(synthesize_bean_stage_source("evo_mm_i8_fast", "i8", with_scale=True, static_a_scale=False), encoding="utf-8")
    _LEAF_CACHE["bean_mm_i8"] = compile_kernel(
        p_i8, dtype="native", fp_contract="fast_math", require_zero_spill=False,
        schedule_overrides={
            "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma", "c0.tile_k": 128,
            "p0.warps_m": 2, "p1.warps_n": 4, "c0.pipe_stages": 2, "c0.swz_B": 4,
            "c0.unroll": 4, "c0.frag_reuse": "mn", "p0.cta_order": "swizzle4", "p1.epilogue_mode": "reg_pack",
        },
    )
    # Pure-Bean FP8 TC-MMA kernel
    p_f8 = wdir / "evo_mm_f8_fast.bean"
    p_f8.write_text(synthesize_bean_stage_source("evo_mm_f8_fast", "f8e4m3", with_scale=True, static_a_scale=False), encoding="utf-8")
    _LEAF_CACHE["bean_mm_f8"] = compile_kernel(
        p_f8, dtype="native", fp_contract="fast_math", require_zero_spill=False,
        schedule_overrides={
            "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma", "c0.tile_k": 64,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 3, "c0.swz_B": 5,
            "c0.unroll": 2, "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4", "p1.epilogue_mode": "smem_vec",
        },
    )
    # Fused pure-Bean INT8/FP8 residual GEMM + transpose-scale-add of 2:4 output Ynm[N, M]!
    # Eliminates 1 full kernel launch + 36 MB HBM round-trip on gate_proj!
    src_i8_add_tr = """bean evo_mm_i8_add_tr(A: i8[M, K], B: i8[N, K], ScaleA: f32[M], ScaleB: f32[N], Ynm: bf16[N, M], ScaleSp: f32[M]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let acc = contract(A[m, :], B[n, :]^T)
      C[m, n] := bf16(f32(acc) * ScaleA[m] * ScaleB[n] + f32(Ynm[n, m]) * ScaleSp[m])
    }
  }
}"""
    p_i8_tr = wdir / "evo_mm_i8_add_tr.bean"
    p_i8_tr.write_text(src_i8_add_tr, encoding="utf-8")
    _LEAF_CACHE["bean_mm_i8_add_tr"] = compile_kernel(
        p_i8_tr, dtype="native", fp_contract="fast_math", require_zero_spill=False,
        schedule_overrides={
            "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma", "c0.tile_k": 64,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2, "c0.swz_B": 4,
            "c0.unroll": 2, "c0.frag_reuse": "mn", "p0.cta_order": "swizzle4", "p1.epilogue_mode": "direct",
        },
    )
    src_f8_add_tr = """bean evo_mm_f8_add_tr(A: f8e4m3[M, K], B: f8e4m3[N, K], ScaleA: f32[M], ScaleB: f32[N], Ynm: bf16[N, M], ScaleSp: f32[M]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let acc = contract(A[m, :], B[n, :]^T)
      C[m, n] := bf16(acc * ScaleA[m] * ScaleB[n] + f32(Ynm[n, m]) * ScaleSp[m])
    }
  }
}"""
    p_f8_tr = wdir / "evo_mm_f8_add_tr.bean"
    p_f8_tr.write_text(src_f8_add_tr, encoding="utf-8")
    _LEAF_CACHE["bean_mm_f8_add_tr"] = compile_kernel(
        p_f8_tr, dtype="native", fp_contract="fast_math", require_zero_spill=False,
        schedule_overrides={
            "p0.tile_m": 64, "p1.tile_n": 128, "c0.mma_mode": "tc_mma", "c0.tile_k": 64,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.pipe_stages": 2, "c0.swz_B": 5,
            "c0.unroll": 2, "c0.frag_reuse": "nm", "p0.cta_order": "swizzle4", "p1.epilogue_mode": "direct",
        },
    )
    return _LEAF_CACHE


def _bms_cold_graph(fns: Sequence[Callable[[], Any]], warmup: int = 3, iters: int = 16) -> float:
    """Measure honest cold-L2 GPU kernel latency by capturing all rotating copies in one CUDA Graph."""
    n = len(fns)
    with torch.no_grad():
        # Warmup eagerly (ensures cuBLASLt / cuSPARSELt workspaces are allocated before capture)
        for fn in fns:
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for fn in fns:
                fn()
        torch.cuda.synchronize()
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        torch.cuda.synchronize()
    del g
    return s.elapsed_time(e) / (iters * n)


def _fast_launch(kern: Any, ptrs: Sequence[Any], dims: Dict[str, int]) -> Callable[[], None]:
    dv = tuple(dims[d] for d in kern.dim_names)
    gr = tuple(int(f(*dv)) for f in kern._grid_fns)
    fn = kern._fn
    def _call():
        sp = torch.cuda.current_stream().cuda_stream
        rc = fn(*ptrs, *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"Bean kernel {kern.kernel_name} failed rc={rc}")
    return _call


@dataclass
class FP8I8Genome:
    family: str            # "dense" | "sparse24" | "sparse24_lr" | "sparse24_out" | "k_pruned" | "lowrank" | "hybrid_k_lr" | "n_cur"
    dtype: str             # "f8e4m3" | "i8" | "bf16"
    backend: str           # "vendor" | "bean" (for dense/sub-gemm)
    prune_method: str      # "wanda" | "sparsegpt" | "wanda_perm" | "sparsegpt_perm"
    k_keep: float          # kept K fraction for k_pruned / hybrid_k_lr (0.125 .. 0.9375)
    rank: int              # low-rank bottleneck for lowrank / sparse24_lr / hybrid_k_lr
    outlier_k: int         # number of dense outlier K channels for sparse24_out
    n_keep: float          # fraction of N kept for n_cur
    smooth_alpha: float    # SmoothQuant migration exponent in {0.0, 0.25, 0.5, 0.75} (for i8)
    ridge: float           # L2 regularization / SparseGPT damping
    res_dtype: str         # "i8" | "f8e4m3" (residual branch dtype for sparse24_lr / sparse24_out)

    def key(self) -> Tuple[Any, ...]:
        return (
            self.family,
            self.dtype,
            self.backend if self.family in ("dense", "k_pruned", "lowrank", "hybrid_k_lr", "n_cur") else "cslt",
            self.prune_method if self.family.startswith("sparse24") else "none",
            round(self.k_keep, 3) if self.family in ("k_pruned", "hybrid_k_lr") else 1.0,
            self.rank if self.family in ("lowrank", "sparse24_lr", "hybrid_k_lr") else 0,
            self.outlier_k if self.family == "sparse24_out" else 0,
            round(self.n_keep, 3) if self.family == "n_cur" else 1.0,
            round(self.smooth_alpha, 2) if self.dtype == "i8" else 0.0,
            round(math.log10(max(self.ridge, 1e-8)), 1),
            self.res_dtype if self.family in ("sparse24_lr", "sparse24_out") else "none",
        )

    def short_desc(self) -> str:
        sm = f"+sm{self.smooth_alpha:.2f}" if (self.dtype == "i8" and self.smooth_alpha > 0) else ""
        bk = f"({self.backend})" if self.family == "dense" else ""
        if self.family == "dense":
            return f"dense[{self.dtype}{sm}]{bk}"
        if self.family == "sparse24":
            return f"2:4[i8{sm}]({self.prune_method})"
        if self.family == "sparse24_lr":
            return f"2:4[i8{sm}]({self.prune_method})+LR[{self.res_dtype}](r={self.rank})"
        if self.family == "sparse24_out":
            return f"2:4[i8{sm}]({self.prune_method})+Out[{self.res_dtype}](k={self.outlier_k})"
        if self.family == "k_pruned":
            return f"kPrune[{self.dtype}{sm}](k={self.k_keep*100:.0f}%)"
        if self.family == "lowrank":
            return f"lowrank[{self.dtype}{sm}](r={self.rank})"
        if self.family == "hybrid_k_lr":
            return f"hybKLR[{self.dtype}{sm}](k={self.k_keep*100:.0f}%,r={self.rank})"
        if self.family == "n_cur":
            return f"nCUR[{self.dtype}{sm}](n={self.n_keep*100:.0f}%)"
        return f"{self.family}[{self.dtype}]"


class _NativeLayerCache:
    """Precomputes calibration Gram/Hessian, SVD, SmoothQuant scales, and 2:4 SparseGPT weights once per layer."""

    def __init__(self, B_bf: torch.Tensor, A_cal: torch.Tensor, A_val: torch.Tensor):
        self.B_bf = B_bf.contiguous()
        self.N, self.K = int(B_bf.shape[0]), int(B_bf.shape[1])
        self.A_cal = A_cal.contiguous()
        self.A_val = A_val.contiguous()
        self.M = int(A_val.shape[0])

        self.B_f = B_bf.float()
        self.A_cal_f = A_cal.float()
        self.A_val_f = A_val.float()
        self.Y_cal = self.A_cal_f @ self.B_f.t()
        self.Y_val = self.A_val_f @ self.B_f.t()
        self.y_val_norm = float(self.Y_val.norm().item())

        self.gram = self.A_cal_f.t() @ self.A_cal_f  # [K, K]
        self.H = self.gram / max(self.A_cal_f.shape[0], 1)
        self.gram_diag = self.gram.diag().clamp(min=1e-8)
        self.gram_scale = float(self.gram_diag.mean().item())
        self.col_rms = self.H.diag().clamp(min=1e-8).sqrt()
        self.row_energy = (self.Y_cal ** 2).sum(dim=0)

        # Channel absmax for SmoothQuant migration
        self.act_ch_max = self.A_cal_f.abs().amax(dim=0).clamp(min=1e-5)
        self.w_ch_max = self.B_f.abs().amax(dim=0).clamp(min=1e-5)

        # Channel importance order (activation-weighted weight energy)
        self.k_imp = (self.B_f ** 2).sum(dim=0) * self.gram_diag
        self.k_order = torch.argsort(self.k_imp, descending=True)

        # Precompute native quantized A_val (f8 and i8) for default (smooth_alpha=0)
        self._a_val_cache: Dict[Tuple[str, float], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._smooth_cache: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Precompute damped Gram sqrt & SVD for instant activation-weighted low-rank!
        damp = (0.02 if self.A_cal_f.shape[0] < self.K else 0.005) * self.gram_scale
        evals, evecs = torch.linalg.eigh(self.gram + damp * torch.eye(self.K, device="cuda"))
        evals = evals.clamp(min=1e-5 * self.gram_scale)
        self.R_sqrt = evals.sqrt().unsqueeze(1) * evecs.t()
        self.R_inv = evecs * evals.rsqrt().unsqueeze(0)
        self.svd_U, self.svd_S, self.svd_Vh = torch.linalg.svd(self.R_sqrt @ self.B_f.t(), full_matrices=False)

        # Cache expensive 2:4 fits by (prune_method, smooth_alpha, ridge)
        self._sp24_cache: Dict[Tuple[str, float, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}
        self._alg_cache: Dict[Tuple[int, int, int], int] = {}

    def get_smooth_scales(self, alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(s_k, inv_s_k)` such that `(A / s_k) @ (B * s_k)^T == A @ B^T`."""
        a = round(float(alpha), 2)
        if a not in self._smooth_cache:
            if a <= 0.0:
                ones = torch.ones(self.K, device="cuda", dtype=torch.float32)
                self._smooth_cache[a] = (ones, ones)
            else:
                s = (self.act_ch_max.pow(a) / self.w_ch_max.pow(1.0 - a)).clamp(min=1e-3, max=1e3)
                self._smooth_cache[a] = (s, 1.0 / s)
        return self._smooth_cache[a]

    def get_quant_a_val(self, dtype: str, smooth_alpha: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        a = round(float(smooth_alpha), 2) if dtype == "i8" else 0.0
        key = (dtype, a)
        if key not in self._a_val_cache:
            if a > 0.0:
                _, inv_s = self.get_smooth_scales(a)
                A_eff = (self.A_val_f * inv_s.unsqueeze(0)).to(torch.bfloat16)
            else:
                A_eff = self.A_val
            if dtype == "f8e4m3":
                self._a_val_cache[key] = _quant_fp8_row(A_eff)
            elif dtype == "i8":
                self._a_val_cache[key] = _quant_i8_row(A_eff)
            else:
                raise ValueError(dtype)
        return self._a_val_cache[key]

    def get_cslt_alg(self, comp: torch.Tensor, A_col: torch.Tensor) -> int:
        key = (int(comp.shape[0]), int(A_col.shape[0]), int(A_col.shape[1]))
        if key not in self._alg_cache:
            try:
                alg = int(torch._C._cusparselt.mm_search(comp, A_col, None, None, None, False, out_dtype=torch.bfloat16))
            except Exception:
                alg = 3
            self._alg_cache[key] = alg
        return self._alg_cache[key]

    def _compute_24_perm(self, B_eff: torch.Tensor, col_rms_eff: torch.Tensor) -> torch.Tensor:
        """Balance heavy & light K channels across 4-element groups so every group has <=2 heavy channels."""
        # Score each K channel by total Wanda salience across N rows
        ch_sal = (B_eff.abs() * col_rms_eff.unsqueeze(0)).pow(2).sum(dim=0)  # [K]
        order = torch.argsort(ch_sal, descending=True)  # [K]
        G4 = self.K // 4
        # Interleave: group g gets (top[g], top[G4+g], bot[g], bot[G4+g])!
        # Wait: even better — pair (top[g], top[2*G4-1-g], bot[g], bot[2*G4-1-g]) so every 4-group has 2 high + 2 low!
        hi1 = order[:G4]
        hi2 = order[G4 : 2 * G4].flip(0)
        lo1 = order[2 * G4 : 3 * G4]
        lo2 = order[3 * G4 : 4 * G4].flip(0)
        perm = torch.stack([hi1, hi2, lo1, lo2], dim=1).reshape(-1).contiguous()
        return perm

    def fit_sparse24_i8(
        self,
        prune_method: str,
        smooth_alpha: float,
        ridge: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fit exact 2:4 sparse INT8 weights `(W_q_i8[N, K], ScaleB[N], W_hat_f32_unperm[N, K], perm_i32|None)`."""
        a = round(float(smooth_alpha), 2)
        damp_rel = max(0.005, min(0.25, float(ridge) * 10.0))
        key = (prune_method, a, round(damp_rel, 4))
        if key in self._sp24_cache:
            return self._sp24_cache[key]

        s_k, inv_s_k = self.get_smooth_scales(a)
        B_eff = self.B_f * s_k.unsqueeze(0)          # [N, K]
        col_rms_eff = self.col_rms * inv_s_k         # [K]
        use_perm = prune_method.endswith("_perm")
        base_method = prune_method.replace("_perm", "")

        perm_l: Optional[torch.Tensor] = None
        perm_i32: Optional[torch.Tensor] = None
        if use_perm:
            perm_l = self._compute_24_perm(B_eff, col_rms_eff)
            perm_i32 = perm_l.to(torch.int32).contiguous()
            B_work = B_eff[:, perm_l].contiguous()
            rms_work = col_rms_eff[perm_l]
        else:
            B_work = B_eff
            rms_work = col_rms_eff

        N, K = self.N, self.K
        if base_method == "wanda":
            score = (B_work.abs() * rms_work.unsqueeze(0)).view(N, K // 4, 4)
            top2 = score.topk(2, dim=2).indices
            mask = torch.zeros_like(score, dtype=torch.bool).scatter_(2, top2, True).view(N, K)
            W_pruned = B_work * mask
            row_sc = W_pruned.abs().amax(dim=1).clamp(min=1e-6) / 127.0
            W_q = (W_pruned / row_sc.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8).contiguous()
            W_hat_work = W_q.float() * row_sc.unsqueeze(1)
        else:
            # True block-wise SparseGPT with per-group-of-4 dynamic mask selection + INT8 quantization!
            # Scale Hessian by inv_s_k (and permute if use_perm)
            H_eff = self.H * (inv_s_k.unsqueeze(1) * inv_s_k.unsqueeze(0))
            if perm_l is not None:
                H_eff = H_eff[perm_l][:, perm_l]
            dead = H_eff.diag() <= 1e-12
            H_eff = H_eff.clone()
            H_eff[dead, dead] = 1.0
            W = B_work.clone()
            W[:, dead] = 0.0
            # Adaptive damping when M_cal < K so Cholesky inversion generalizes to held-out A_val!
            min_damp = 0.08 if self.A_cal_f.shape[0] < K else 0.01
            damp = max(damp_rel, min_damp) * H_eff.diag().mean()
            diag = torch.arange(K, device="cuda")
            H_eff[diag, diag] += damp
            H_chol = torch.linalg.cholesky(H_eff)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(H_chol), upper=True)

            row_sc = W.abs().amax(dim=1).clamp(min=1e-6) / 127.0
            blocksize = 128
            for i1 in range(0, K, blocksize):
                i2 = min(i1 + blocksize, K)
                cnt = i2 - i1
                W1 = W[:, i1:i2].clone()
                Q1 = torch.zeros_like(W1)
                Err1 = torch.zeros_like(W1)
                Hinv1 = Hinv[i1:i2, i1:i2]
                # Dynamic per-4-column group pruning (after propagating prior error!)
                for g4 in range(0, cnt, 4):
                    w4 = W1[:, g4 : g4 + 4]
                    d4 = Hinv1.diag()[g4 : g4 + 4].clamp(min=1e-8)
                    sal4 = (w4 ** 2) / (d4.unsqueeze(0) ** 2)
                    top2 = sal4.topk(2, dim=1).indices
                    m4 = torch.zeros_like(w4, dtype=torch.bool).scatter_(1, top2, True)
                    for j in range(4):
                        i = g4 + j
                        w_col = W1[:, i]
                        d_ii = Hinv1[i, i]
                        q_col = torch.where(m4[:, j], w_col, torch.zeros_like(w_col))
                        q_col = (q_col / row_sc).round().clamp(-127.0, 127.0) * row_sc
                        Q1[:, i] = q_col
                        err = (w_col - q_col) / d_ii
                        W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                        Err1[:, i] = err
                W[:, i1:i2] = Q1
                if i2 < K:
                    W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

            # Recompute tight per-row INT8 scale on the sparse quantized result while preserving exact 2:4 zeros
            nz_mask = W != 0
            row_sc = W.abs().amax(dim=1).clamp(min=1e-6) / 127.0
            W_q = (W / row_sc.unsqueeze(1)).round().clamp(-127.0, 127.0)
            W_q = torch.where(nz_mask, W_q, torch.zeros_like(W_q)).to(torch.int8).contiguous()
            W_hat_work = W_q.float() * row_sc.unsqueeze(1)

        # Unpermute & un-smooth W_hat back to original K coordinates so residual branches see exact error!
        if perm_l is not None:
            W_hat_unperm = torch.empty_like(W_hat_work)
            W_hat_unperm[:, perm_l] = W_hat_work
        else:
            W_hat_unperm = W_hat_work
        W_hat_orig = W_hat_unperm * inv_s_k.unsqueeze(0)

        res = (W_q, row_sc.contiguous(), W_hat_orig.contiguous(), perm_i32)
        self._sp24_cache[key] = res
        return res

    def fit_lowrank(self, rank: int, target_B: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        r = max(16, min(int(rank), self.K - 16, self.N - 16))
        r = (r // 16) * 16
        if target_B is None:
            U_s, S, Vh = self.svd_U[:, :r], self.svd_S[:r], self.svd_Vh[:r, :]
        else:
            q_os = min(r + 16, min(self.K, self.N))
            U_s, S, V_r = torch.svd_lowrank(self.R_sqrt @ target_B.t(), q=q_os, niter=2)
            U_s, S, Vh = U_s[:, :r], S[:r], V_r[:, :r].t()
        s_sq = S.clamp(min=0.0).sqrt()
        U_mat = (self.R_inv @ (U_s * s_sq.unsqueeze(0))).t().contiguous()  # [r, K]
        V_mat = (s_sq.unsqueeze(1) * Vh).t().contiguous()                  # [N, r]
        return U_mat, V_mat

    def fit_k_pruned(self, k_keep: float, ridge: float, target_B: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B_tgt = self.B_f if target_B is None else target_B
        KA = max(64, min(self.K, int(round(self.K * k_keep / 64.0)) * 64))
        imp = (B_tgt ** 2).sum(dim=0) * self.gram_diag
        idx = torch.topk(imp, KA, largest=True, sorted=False).indices
        idx, _ = torch.sort(idx)
        B0 = B_tgt[:, idx]  # [N, KA]
        lam = ridge * self.gram_scale
        M_cal = self.A_cal_f.shape[0]
        if KA <= M_cal:
            G_sub = self.gram[idx][:, idx] + lam * torch.eye(KA, device="cuda")
            rhs = self.gram[idx] @ B_tgt.t() + lam * B0.t()
            B_fit = torch.linalg.solve(G_sub, rhs).t().contiguous()
        else:
            A_g = self.A_cal_f[:, idx]
            Y_tgt = self.A_cal_f @ B_tgt.t()
            resid = Y_tgt - A_g @ B0.t()
            K_m = (A_g @ A_g.t()) + lam * torch.eye(M_cal, device="cuda")
            alpha = torch.linalg.solve(K_m, resid)
            B_fit = (B0 + alpha.t() @ A_g).contiguous()
        return idx.to(torch.int32).contiguous(), B_fit


def _make_native_mm(
    dtype: str,
    backend: str,
    Aq_ref: torch.Tensor,
    Sa_ref: torch.Tensor,
    W_f32: torch.Tensor,
    leaf: Dict[str, Any],
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build a native quantized GEMM runner `(A_q, ScaleA) -> C: bf16[M, N]` (ZERO activation quant overhead!)."""
    M, K = int(Aq_ref.shape[0]), int(Aq_ref.shape[1])
    N = int(W_f32.shape[0])
    W_bf = W_f32.to(torch.bfloat16)

    if dtype == "f8e4m3":
        Wq, Ws = _quant_fp8_row(W_bf)
        if backend == "bean" and K >= 64 and N >= 128:
            kern = leaf["bean_mm_f8"]
            out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            dv = tuple({"M": M, "N": N, "K": K}[d] for d in kern.dim_names)
            gr = tuple(int(f(*dv)) for f in kern._grid_fns)
            def _run_bf8(aq, sa, _wq=Wq, _ws=Ws, _o=out, _k=kern, _dv=dv, _gr=gr):
                _k._fn(aq.data_ptr(), _wq.data_ptr(), sa.data_ptr(), _ws.data_ptr(), 1.0, _o.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
                return _o
            return _run_bf8
        Wt = Wq.t()
        Ws_r = Ws.unsqueeze(0)
        out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        def _run_vf8(aq, sa, _wt=Wt, _ws=Ws_r, _o=out):
            return torch._scaled_mm(aq, _wt, scale_a=sa.unsqueeze(1), scale_b=_ws, out_dtype=torch.bfloat16, use_fast_accum=True, out=_o)
        return _run_vf8

    if dtype == "i8":
        Wq, Ws = _quant_i8_row(W_bf)
        if backend == "bean" and K >= 128 and N >= 128:
            kern = leaf["bean_mm_i8"]
            out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            dv = tuple({"M": M, "N": N, "K": K}[d] for d in kern.dim_names)
            gr = tuple(int(f(*dv)) for f in kern._grid_fns)
            def _run_bi8(aq, sa, _wq=Wq, _ws=Ws, _o=out, _k=kern, _dv=dv, _gr=gr):
                _k._fn(aq.data_ptr(), _wq.data_ptr(), sa.data_ptr(), _ws.data_ptr(), 1.0, _o.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
                return _o
            return _run_bi8
        # Vendor `torch._int_mm` (416 TOPS INT8 TC!) + fused pure-Bean INT32->BF16 dequant
        Wt = Wq.t()
        out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        k_deq = leaf["dequant_i32_bf16"]
        dv = tuple({"M": M, "N": N}[d] for d in k_deq.dim_names)
        gr = tuple(int(f(*dv)) for f in k_deq._grid_fns)
        def _run_vi8(aq, sa, _wt=Wt, _ws=Ws, _o=out, _k=k_deq, _dv=dv, _gr=gr):
            acc = torch._int_mm(aq, _wt)
            _k._fn(acc.data_ptr(), sa.data_ptr(), _ws.data_ptr(), _o.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
            return _o
        return _run_vi8

    raise ValueError(dtype)


def _eval_genome(
    g: FP8I8Genome,
    cache: _NativeLayerCache,
    leaf: Dict[str, Any],
    copies: int,
) -> Optional[Dict[str, Any]]:
    M, K, N = cache.M, cache.K, cache.N
    fam = g.family
    dt = g.dtype

    # Enforce physical divisibility
    if fam.startswith("sparse24"):
        if K % 32 != 0 or N % 32 != 0 or M % 16 != 0:
            return None
        dt = "i8"  # hardware 2:4 INT8

    with torch.no_grad():
        runners: List[Callable[[], torch.Tensor]] = []

        if fam == "dense" and dt == "bf16":
            Ws = [cache.B_bf.clone() for _ in range(copies)]
            for w in Ws:
                runners.append(lambda _w=w: F.linear(cache.A_val, _w))

        elif fam == "dense":
            Aq, Sa = cache.get_quant_a_val(dt, g.smooth_alpha)
            s_k, _ = cache.get_smooth_scales(g.smooth_alpha if dt == "i8" else 0.0)
            W_eff = cache.B_f * s_k.unsqueeze(0)
            for _ in range(copies):
                fn = _make_native_mm(dt, g.backend, Aq, Sa, W_eff.clone(), leaf)
                runners.append(lambda _f=fn, _aq=Aq, _sa=Sa: _f(_aq, _sa))

        elif fam == "sparse24":
            Aq, Sa = cache.get_quant_a_val("i8", g.smooth_alpha)
            W_q, row_sc, _, perm_i32 = cache.fit_sparse24_i8(g.prune_method, g.smooth_alpha, g.ridge)
            comp0 = torch._cslt_compress(W_q)
            A_in0 = Aq
            if perm_i32 is not None:
                A_perm = torch.empty_like(Aq)
                k_g = leaf["gather_i8_1d"]
                dv_g = tuple({"M": M, "K": K, "KA": K}[d] for d in k_g.dim_names)
                gr_g = tuple(int(f(*dv_g)) for f in k_g._grid_fns)
                k_g._fn(Aq.data_ptr(), perm_i32.data_ptr(), A_perm.data_ptr(), *dv_g, *gr_g, torch.cuda.current_stream().cuda_stream)
                A_in0 = A_perm
            alg = cache.get_cslt_alg(comp0, A_in0.t())

            k_tr = leaf["tr_scale_nm_bf16"]
            dv_t = tuple({"M": M, "N": N}[d] for d in k_tr.dim_names)
            gr_t = tuple(int(f(*dv_t)) for f in k_tr._grid_fns)
            C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            for c in range(copies):
                comp_c = comp0 if c == 0 else comp0.clone()
                sc_c = row_sc if c == 0 else row_sc.clone()
                if perm_i32 is not None:
                    pi_c = perm_i32.clone()
                    ap_c = torch.empty_like(Aq)
                    def _run_sp_p(_comp=comp_c, _sc=sc_c, _pi=pi_c, _ap=ap_c, _alg=alg):
                        sp = torch.cuda.current_stream().cuda_stream
                        k_g._fn(Aq.data_ptr(), _pi.data_ptr(), _ap.data_ptr(), *dv_g, *gr_g, sp)
                        ynm = torch._cslt_sparse_mm(_comp, _ap.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                        k_tr._fn(ynm.data_ptr(), Sa.data_ptr(), C_out.data_ptr(), *dv_t, *gr_t, sp)
                        return C_out
                    runners.append(_run_sp_p)
                else:
                    def _run_sp(_comp=comp_c, _sc=sc_c, _alg=alg):
                        sp = torch.cuda.current_stream().cuda_stream
                        ynm = torch._cslt_sparse_mm(_comp, Aq.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                        k_tr._fn(ynm.data_ptr(), Sa.data_ptr(), C_out.data_ptr(), *dv_t, *gr_t, sp)
                        return C_out
                    runners.append(_run_sp)

        elif fam == "sparse24_lr":
            r = max(64, min(g.rank, min(N, K) // 4))
            r = (r // 64) * 64
            if r < 64:
                return None
            Aq, Sa = cache.get_quant_a_val("i8", g.smooth_alpha)
            W_q, row_sc, W_hat_orig, perm_i32 = cache.fit_sparse24_i8(g.prune_method, g.smooth_alpha, g.ridge)
            # Fit activation-weighted low-rank to the EXACT residual (B - W_hat_orig)
            B_res = cache.B_f - W_hat_orig
            U_f, V_f = cache.fit_lowrank(r, target_B=B_res)
            # If res_dtype == "i8" and smooth_alpha > 0, apply same smooth scale to U_f so it shares Aq directly!
            rdt = g.res_dtype
            if rdt == "i8":
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                U_eff = U_f * s_k.unsqueeze(0)
                Aq_res, Sa_res = Aq, Sa
            else:
                U_eff = U_f
                Aq_res, Sa_res = cache.get_quant_a_val("f8e4m3", 0.0)

            comp0 = torch._cslt_compress(W_q)
            alg = cache.get_cslt_alg(comp0, Aq.t())
            k_g = leaf["gather_i8_1d"]
            dv_g = tuple({"M": M, "K": K, "KA": K}[d] for d in k_g.dim_names)
            gr_g = tuple(int(f(*dv_g)) for f in k_g._grid_fns)
            k_rq = leaf["row_quant_i8"] if rdt == "i8" else leaf["row_quant_f8"]
            dv_q = tuple({"M": M, "K": r}[d] for d in k_rq.dim_names)
            gr_q = tuple(int(f(*dv_q)) for f in k_rq._grid_fns)
            k_mm_tr = leaf["bean_mm_i8_add_tr"] if rdt == "i8" else leaf["bean_mm_f8_add_tr"]
            dv_mt = tuple({"M": M, "N": N, "K": r}[d] for d in k_mm_tr.dim_names)
            gr_mt = tuple(int(f(*dv_mt)) for f in k_mm_tr._grid_fns)
            Hq_buf = torch.empty((M, r), device="cuda", dtype=(torch.int8 if rdt == "i8" else torch.float8_e4m3fn))
            Hs_buf = torch.empty((M,), device="cuda", dtype=torch.float32)
            C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            for c in range(copies):
                comp_c = comp0 if c == 0 else comp0.clone()
                sc_c = row_sc if c == 0 else row_sc.clone()
                fn_u = _make_native_mm(rdt, "bean" if rdt == "i8" else "vendor", Aq_res, Sa_res, U_eff.clone(), leaf)
                Vq, Vs = _quant_i8_row(V_f.to(torch.bfloat16)) if rdt == "i8" else _quant_fp8_row(V_f.to(torch.bfloat16))
                pi_c = perm_i32.clone() if perm_i32 is not None else None
                ap_c = torch.empty_like(Aq) if perm_i32 is not None else None
                def _run_splr(_comp=comp_c, _sc=sc_c, _fu=fn_u, _vq=Vq, _vs=Vs, _pi=pi_c, _ap=ap_c, _alg=alg):
                    sp = torch.cuda.current_stream().cuda_stream
                    if _pi is not None:
                        k_g._fn(Aq.data_ptr(), _pi.data_ptr(), _ap.data_ptr(), *dv_g, *gr_g, sp)
                        ynm = torch._cslt_sparse_mm(_comp, _ap.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                    else:
                        ynm = torch._cslt_sparse_mm(_comp, Aq.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                    H_bf = _fu(Aq_res, Sa_res)
                    k_rq._fn(H_bf.data_ptr(), 1e-6, Hq_buf.data_ptr(), Hs_buf.data_ptr(), *dv_q, *gr_q, sp)
                    k_mm_tr._fn(Hq_buf.data_ptr(), _vq.data_ptr(), Hs_buf.data_ptr(), _vs.data_ptr(), ynm.data_ptr(), Sa.data_ptr(), C_out.data_ptr(), *dv_mt, *gr_mt, sp)
                    return C_out
                runners.append(_run_splr)

        elif fam == "sparse24_out":
            ko = max(64, min(g.outlier_k, K // 4))
            ko = (ko // 64) * 64
            if ko < 64:
                return None
            Aq, Sa = cache.get_quant_a_val("i8", g.smooth_alpha)
            W_q, row_sc, W_hat_orig, perm_i32 = cache.fit_sparse24_i8(g.prune_method, g.smooth_alpha, g.ridge)
            # Pick top-ko channels with largest residual error energy!
            B_res = cache.B_f - W_hat_orig
            res_imp = (B_res ** 2).sum(dim=0) * cache.gram_diag
            out_idx = torch.topk(res_imp, ko, largest=True, sorted=False).indices
            out_idx, _ = torch.sort(out_idx)
            out_idx_i32 = out_idx.to(torch.int32).contiguous()

            rdt = g.res_dtype
            if rdt == "i8":
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                B_out_eff = (B_res[:, out_idx] * s_k[out_idx].unsqueeze(0)).contiguous()
                Aq_res, Sa_res = Aq, Sa
                k_go = leaf["gather_i8_1d"]
                Ao_buf = torch.empty((M, ko), device="cuda", dtype=torch.int8)
            else:
                B_out_eff = B_res[:, out_idx].contiguous()
                Aq_res, Sa_res = cache.get_quant_a_val("f8e4m3", 0.0)
                k_go = leaf["gather_f8_1d"]
                Ao_buf = torch.empty((M, ko), device="cuda", dtype=torch.float8_e4m3fn)

            comp0 = torch._cslt_compress(W_q)
            alg = cache.get_cslt_alg(comp0, Aq.t())
            k_gp = leaf["gather_i8_1d"]
            dv_gp = tuple({"M": M, "K": K, "KA": K}[d] for d in k_gp.dim_names)
            gr_gp = tuple(int(f(*dv_gp)) for f in k_gp._grid_fns)
            dv_go = tuple({"M": M, "K": K, "KA": ko}[d] for d in k_go.dim_names)
            gr_go = tuple(int(f(*dv_go)) for f in k_go._grid_fns)
            k_mm_tr = leaf["bean_mm_i8_add_tr"] if rdt == "i8" else leaf["bean_mm_f8_add_tr"]
            dv_mt = tuple({"M": M, "N": N, "K": ko}[d] for d in k_mm_tr.dim_names)
            gr_mt = tuple(int(f(*dv_mt)) for f in k_mm_tr._grid_fns)
            C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            for c in range(copies):
                comp_c = comp0 if c == 0 else comp0.clone()
                sc_c = row_sc if c == 0 else row_sc.clone()
                oi_c = out_idx_i32.clone()
                Boq, Bos = _quant_i8_row(B_out_eff.to(torch.bfloat16)) if rdt == "i8" else _quant_fp8_row(B_out_eff.to(torch.bfloat16))
                pi_c = perm_i32.clone() if perm_i32 is not None else None
                ap_c = torch.empty_like(Aq) if perm_i32 is not None else None
                def _run_spo(_comp=comp_c, _sc=sc_c, _oi=oi_c, _boq=Boq, _bos=Bos, _pi=pi_c, _ap=ap_c, _alg=alg):
                    sp = torch.cuda.current_stream().cuda_stream
                    if _pi is not None:
                        k_gp._fn(Aq.data_ptr(), _pi.data_ptr(), _ap.data_ptr(), *dv_gp, *gr_gp, sp)
                        ynm = torch._cslt_sparse_mm(_comp, _ap.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                    else:
                        ynm = torch._cslt_sparse_mm(_comp, Aq.t(), alpha=_sc, transpose_result=False, alg_id=_alg, out_dtype=torch.bfloat16)
                    k_go._fn(Aq_res.data_ptr(), _oi.data_ptr(), Ao_buf.data_ptr(), *dv_go, *gr_go, sp)
                    k_mm_tr._fn(Ao_buf.data_ptr(), _boq.data_ptr(), Sa_res.data_ptr(), _bos.data_ptr(), ynm.data_ptr(), Sa.data_ptr(), C_out.data_ptr(), *dv_mt, *gr_mt, sp)
                    return C_out
                runners.append(_run_spo)

        elif fam == "k_pruned":
            if g.k_keep >= 0.98:
                return None
            idx_i32, B_fit = cache.fit_k_pruned(g.k_keep, g.ridge)
            KA = int(idx_i32.shape[0])
            if KA >= K:
                return None
            Aq, Sa = cache.get_quant_a_val(dt, g.smooth_alpha)
            if dt == "i8" and g.smooth_alpha > 0:
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                B_fit = B_fit * s_k[idx_i32.long()].unsqueeze(0)
            k_g = leaf["gather_i8_1d"] if dt == "i8" else leaf["gather_f8_1d"]
            As_buf = torch.empty((M, KA), device="cuda", dtype=(torch.int8 if dt == "i8" else torch.float8_e4m3fn))
            dv_g = tuple({"M": M, "K": K, "KA": KA}[d] for d in k_g.dim_names)
            gr_g = tuple(int(f(*dv_g)) for f in k_g._grid_fns)
            for _ in range(copies):
                idx_c = idx_i32.clone()
                fn_mm = _make_native_mm(dt, g.backend, As_buf, Sa, B_fit.clone(), leaf)
                def _run_kp(_idx=idx_c, _mm=fn_mm):
                    k_g._fn(Aq.data_ptr(), _idx.data_ptr(), As_buf.data_ptr(), *dv_g, *gr_g, torch.cuda.current_stream().cuda_stream)
                    return _mm(As_buf, Sa)
                runners.append(_run_kp)

        elif fam == "lowrank":
            r = max(32, min(g.rank, min(N, K) - 64))
            r = (r // 16) * 16
            if r < 32:
                return None
            U_f, V_f = cache.fit_lowrank(r)
            Aq, Sa = cache.get_quant_a_val(dt, g.smooth_alpha)
            if dt == "i8" and g.smooth_alpha > 0:
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                U_f = U_f * s_k.unsqueeze(0)
            k_rq = leaf["row_quant_i8"] if dt == "i8" else leaf["row_quant_f8"]
            dv_q = tuple({"M": M, "K": r}[d] for d in k_rq.dim_names)
            gr_q = tuple(int(f(*dv_q)) for f in k_rq._grid_fns)
            Hq_buf = torch.empty((M, r), device="cuda", dtype=(torch.int8 if dt == "i8" else torch.float8_e4m3fn))
            Hs_buf = torch.empty((M,), device="cuda", dtype=torch.float32)
            for _ in range(copies):
                fn1 = _make_native_mm(dt, g.backend, Aq, Sa, U_f.clone(), leaf)
                fn2 = _make_native_mm(dt, g.backend, Hq_buf, Hs_buf, V_f.clone(), leaf)
                def _run_lr(_f1=fn1, _f2=fn2):
                    H_bf = _f1(Aq, Sa)
                    k_rq._fn(H_bf.data_ptr(), 1e-6, Hq_buf.data_ptr(), Hs_buf.data_ptr(), *dv_q, *gr_q, torch.cuda.current_stream().cuda_stream)
                    return _f2(Hq_buf, Hs_buf)
                runners.append(_run_lr)

        elif fam == "hybrid_k_lr":
            r = max(32, min(g.rank, min(N, K) // 2))
            r = (r // 16) * 16
            if r < 32 or g.k_keep >= 0.92:
                return None
            idx_i32, B_fit = cache.fit_k_pruned(g.k_keep, g.ridge)
            KA = int(idx_i32.shape[0])
            if KA >= K:
                return None
            B_sp = torch.zeros_like(cache.B_f)
            B_sp[:, idx_i32.long()] = B_fit
            U_f, V_f = cache.fit_lowrank(r, target_B=cache.B_f - B_sp)

            Aq, Sa = cache.get_quant_a_val(dt, g.smooth_alpha)
            if dt == "i8" and g.smooth_alpha > 0:
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                B_fit = B_fit * s_k[idx_i32.long()].unsqueeze(0)
                U_f = U_f * s_k.unsqueeze(0)

            k_g = leaf["gather_i8_1d"] if dt == "i8" else leaf["gather_f8_1d"]
            As_buf = torch.empty((M, KA), device="cuda", dtype=(torch.int8 if dt == "i8" else torch.float8_e4m3fn))
            dv_g = tuple({"M": M, "K": K, "KA": KA}[d] for d in k_g.dim_names)
            gr_g = tuple(int(f(*dv_g)) for f in k_g._grid_fns)
            k_rq = leaf["row_quant_i8"] if dt == "i8" else leaf["row_quant_f8"]
            dv_q = tuple({"M": M, "K": r}[d] for d in k_rq.dim_names)
            gr_q = tuple(int(f(*dv_q)) for f in k_rq._grid_fns)
            Hq_buf = torch.empty((M, r), device="cuda", dtype=(torch.int8 if dt == "i8" else torch.float8_e4m3fn))
            Hs_buf = torch.empty((M,), device="cuda", dtype=torch.float32)
            k_add = leaf["add_bf16_2d"]
            dv_a = tuple({"M": M, "N": N}[d] for d in k_add.dim_names)
            gr_a = tuple(int(f(*dv_a)) for f in k_add._grid_fns)
            C_out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

            for _ in range(copies):
                idx_c = idx_i32.clone()
                fn_sp = _make_native_mm(dt, "vendor", As_buf, Sa, B_fit.clone(), leaf)
                fn_u = _make_native_mm(dt, "vendor", Aq, Sa, U_f.clone(), leaf)
                fn_v = _make_native_mm(dt, "vendor", Hq_buf, Hs_buf, V_f.clone(), leaf)
                def _run_hlr(_idx=idx_c, _fsp=fn_sp, _fu=fn_u, _fv=fn_v):
                    sp = torch.cuda.current_stream().cuda_stream
                    k_g._fn(Aq.data_ptr(), _idx.data_ptr(), As_buf.data_ptr(), *dv_g, *gr_g, sp)
                    Y1 = _fsp(As_buf, Sa)
                    H_bf = _fu(Aq, Sa)
                    k_rq._fn(H_bf.data_ptr(), 1e-6, Hq_buf.data_ptr(), Hs_buf.data_ptr(), *dv_q, *gr_q, sp)
                    Y2 = _fv(Hq_buf, Hs_buf)
                    k_add._fn(Y1.data_ptr(), Y2.data_ptr(), C_out.data_ptr(), *dv_a, *gr_a, sp)
                    return C_out
                runners.append(_run_hlr)

        elif fam == "n_cur":
            NA = max(64, min(N - 64, int(round(N * g.n_keep / 64.0)) * 64))
            if NA < 64 or NA >= N or NA > 2048:
                return None
            keep_idx = torch.topk(cache.row_energy, NA, largest=True, sorted=False).indices
            keep_idx, _ = torch.sort(keep_idx)
            B_sub = cache.B_f[keep_idx]
            Y_sub = cache.Y_cal[:, keep_idx]
            G_y = Y_sub.t() @ Y_sub
            lam = g.ridge * float(G_y.diag().mean().clamp(min=1e-8).item())
            P_t = torch.linalg.solve(G_y + lam * torch.eye(NA, device="cuda"), Y_sub.t() @ cache.Y_cal).t().contiguous()

            Aq, Sa = cache.get_quant_a_val(dt, g.smooth_alpha)
            if dt == "i8" and g.smooth_alpha > 0:
                s_k, _ = cache.get_smooth_scales(g.smooth_alpha)
                B_sub = B_sub * s_k.unsqueeze(0)
            k_rq = leaf["row_quant_i8"] if dt == "i8" else leaf["row_quant_f8"]
            dv_q = tuple({"M": M, "K": NA}[d] for d in k_rq.dim_names)
            gr_q = tuple(int(f(*dv_q)) for f in k_rq._grid_fns)
            Cq_buf = torch.empty((M, NA), device="cuda", dtype=(torch.int8 if dt == "i8" else torch.float8_e4m3fn))
            Cs_buf = torch.empty((M,), device="cuda", dtype=torch.float32)
            for _ in range(copies):
                fn1 = _make_native_mm(dt, "vendor", Aq, Sa, B_sub.clone(), leaf)
                fn2 = _make_native_mm(dt, "vendor", Cq_buf, Cs_buf, P_t.clone(), leaf)
                def _run_nc(_f1=fn1, _f2=fn2):
                    Csub = _f1(Aq, Sa)
                    k_rq._fn(Csub.data_ptr(), 1e-6, Cq_buf.data_ptr(), Cs_buf.data_ptr(), *dv_q, *gr_q, torch.cuda.current_stream().cuda_stream)
                    return _f2(Cq_buf, Cs_buf)
                runners.append(_run_nc)
        else:
            return None

        # 1. Held-out validation accuracy on A_val
        C_val = runners[0]()
        torch.cuda.synchronize()
        if not torch.isfinite(C_val).all():
            return None
        val_err = float((C_val.float() - cache.Y_val).norm().item() / max(cache.y_val_norm, 1e-6))
        cos_sim = float(F.cosine_similarity(C_val.float().reshape(-1), cache.Y_val.reshape(-1), dim=0).item())

        # 2. Honest cold-L2 GPU kernel latency via rotating CUDA Graph
        cold_ms = _bms_cold_graph(runners, warmup=3, iters=16)

        return {
            "genome": asdict(g),
            "desc": g.short_desc(),
            "family": fam,
            "dtype": dt,
            "cold_ms": round(cold_ms, 5),
            "val_rel_rmse": round(val_err, 5),
            "cosine_sim": round(cos_sim, 5),
        }


def _pareto_front(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(records, key=lambda r: (r["cold_ms"], r["val_rel_rmse"]))
    front: List[Dict[str, Any]] = []
    best_err = float("inf")
    for r in ordered:
        if r["val_rel_rmse"] < best_err - 1e-5:
            front.append(r)
            best_err = r["val_rel_rmse"]
    return front


def evolve_native_fp8_i8_layer(
    name: str,
    B_bf: torch.Tensor,
    A_cal: torch.Tensor,
    A_val: torch.Tensor,
    *,
    budget: int = 120,
    seed: int = 20261223,
) -> Dict[str, Any]:
    rng = random.Random(seed ^ hash((name, B_bf.shape)))
    leaf = _get_leaf_kernels()
    cache = _NativeLayerCache(B_bf, A_cal, A_val)
    M, N, K = cache.M, cache.N, cache.K

    # Cold-L2 rotating copies (>80 MB in 1-byte weights!)
    bytes_per_w = N * K * 1
    copies = max(4, min(16, int((80 * 1024 * 1024) // max(bytes_per_w, 1)) + 1))

    max_rank = min(N, K) // 2
    rank_choices = [r for r in (32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512, 640) if r <= max_rank]
    out_choices = [k for k in (64, 128, 192, 256, 384, 512) if k <= K // 4]
    k_choices = [0.1875, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875]
    n_choices = [0.25, 0.375, 0.50, 0.625, 0.75]
    prune_methods = ["wanda", "sparsegpt", "wanda_perm", "sparsegpt_perm"]
    smooth_choices = [0.0, 0.25, 0.5, 0.75]
    ridge_choices = [1e-4, 1e-3, 1e-2, 5e-2]
    families = ["sparse24", "sparse24_lr", "sparse24_out", "k_pruned", "lowrank", "hybrid_k_lr", "n_cur", "dense"]
    dtypes = ["f8e4m3", "i8"]

    def _rand_g() -> FP8I8Genome:
        fam = rng.choice(families)
        dt = "i8" if fam.startswith("sparse24") else rng.choice(dtypes)
        return FP8I8Genome(
            family=fam,
            dtype=dt,
            backend=rng.choice(["vendor", "bean"]),
            prune_method=rng.choice(prune_methods),
            k_keep=rng.choice(k_choices),
            rank=rng.choice(rank_choices) if rank_choices else 64,
            outlier_k=rng.choice(out_choices) if out_choices else 64,
            n_keep=rng.choice(n_choices),
            smooth_alpha=rng.choice(smooth_choices) if dt == "i8" else 0.0,
            ridge=rng.choice(ridge_choices),
            res_dtype=rng.choice(dtypes),
        )

    def _mut_g(g: FP8I8Genome) -> FP8I8Genome:
        d = asdict(g)
        for _ in range(rng.randint(1, 3)):
            f = rng.choice(["family", "dtype", "backend", "prune_method", "k_keep", "rank", "outlier_k", "n_keep", "smooth_alpha", "ridge", "res_dtype"])
            if f == "family":
                d["family"] = rng.choice(families)
            elif f == "dtype":
                d["dtype"] = rng.choice(dtypes)
            elif f == "backend":
                d["backend"] = "bean" if d["backend"] == "vendor" else "vendor"
            elif f == "prune_method":
                d["prune_method"] = rng.choice(prune_methods)
            elif f == "k_keep":
                d["k_keep"] = rng.choice(k_choices)
            elif f == "rank" and rank_choices:
                d["rank"] = rng.choice(rank_choices)
            elif f == "outlier_k" and out_choices:
                d["outlier_k"] = rng.choice(out_choices)
            elif f == "n_keep":
                d["n_keep"] = rng.choice(n_choices)
            elif f == "smooth_alpha":
                d["smooth_alpha"] = rng.choice(smooth_choices)
            elif f == "ridge":
                d["ridge"] = rng.choice(ridge_choices)
            elif f == "res_dtype":
                d["res_dtype"] = rng.choice(dtypes)
        if d["family"].startswith("sparse24"):
            d["dtype"] = "i8"
        if d["dtype"] != "i8":
            d["smooth_alpha"] = 0.0
        if d["rank"] == 0 and rank_choices:
            d["rank"] = rng.choice(rank_choices)
        return FP8I8Genome(**d)

    def _cross_g(a: FP8I8Genome, b: FP8I8Genome) -> FP8I8Genome:
        da, db = asdict(a), asdict(b)
        dc = {k: (da[k] if rng.random() < 0.5 else db[k]) for k in da}
        if dc["family"].startswith("sparse24"):
            dc["dtype"] = "i8"
        if dc["dtype"] != "i8":
            dc["smooth_alpha"] = 0.0
        if dc["rank"] == 0 and rank_choices:
            dc["rank"] = rng.choice(rank_choices)
        return FP8I8Genome(**dc)

    t0 = time.time()
    all_recs: List[Dict[str, Any]] = []
    seen = set()

    # Evaluate exact reference anchors first (BF16, dense FP8, dense INT8 vendor/bean, smooth INT8, 2:4 INT8)
    anchors = [
        FP8I8Genome("dense", "bf16", "vendor", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-3, "i8"),
        FP8I8Genome("dense", "f8e4m3", "vendor", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-3, "i8"),
        FP8I8Genome("dense", "f8e4m3", "bean", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-3, "i8"),
        FP8I8Genome("dense", "i8", "vendor", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-3, "i8"),
        FP8I8Genome("dense", "i8", "bean", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-3, "i8"),
        FP8I8Genome("dense", "i8", "bean", "wanda", 1.0, 64, 64, 1.0, 0.5, 1e-3, "i8"),
        FP8I8Genome("dense", "i8", "vendor", "wanda", 1.0, 64, 64, 1.0, 0.5, 1e-3, "i8"),
        FP8I8Genome("sparse24", "i8", "vendor", "wanda", 1.0, 64, 64, 1.0, 0.0, 1e-2, "i8"),
        FP8I8Genome("sparse24", "i8", "vendor", "sparsegpt", 1.0, 64, 64, 1.0, 0.5, 1e-2, "i8"),
        FP8I8Genome("sparse24", "i8", "vendor", "sparsegpt_perm", 1.0, 64, 64, 1.0, 0.5, 1e-2, "i8"),
    ]
    t_bf16 = t_f8 = t_i8 = None
    for anc in anchors:
        k = anc.key()
        if k in seen:
            continue
        seen.add(k)
        rec = _eval_genome(anc, cache, leaf, copies)
        if rec is None:
            continue
        if anc.family == "dense" and anc.dtype == "bf16":
            t_bf16 = rec["cold_ms"]
        elif anc.family == "dense" and anc.dtype == "f8e4m3" and anc.backend == "vendor":
            t_f8 = rec["cold_ms"]
        elif anc.family == "dense" and anc.dtype == "i8" and anc.backend == "vendor" and anc.smooth_alpha == 0.0:
            t_i8 = rec["cold_ms"]
        all_recs.append(rec)

    assert t_bf16 is not None and t_f8 is not None and t_i8 is not None
    t_best_dense8 = min(t_f8, t_i8)

    # Evolutionary 2D Pareto loop
    attempts = 0
    while len(all_recs) < budget and attempts < budget * 8:
        attempts += 1
        front = _pareto_front([r for r in all_recs if r["dtype"] != "bf16"])
        if len(all_recs) < max(28, budget // 3) or not front:
            cand = _rand_g()
        else:
            u = rng.random()
            if u < 0.45 and len(front) >= 2:
                p1, p2 = rng.sample(front, 2)
                cand = _mut_g(_cross_g(FP8I8Genome(**p1["genome"]), FP8I8Genome(**p2["genome"])))
            elif u < 0.85:
                p1 = rng.choice(front)
                cand = _mut_g(FP8I8Genome(**p1["genome"]))
            else:
                cand = _rand_g()
        k = cand.key()
        if k in seen:
            continue
        seen.add(k)
        rec = _eval_genome(cand, cache, leaf, copies)
        if rec is None:
            continue
        all_recs.append(rec)

    # Annotate speedups vs BF16, vs dense FP8, and vs dense INT8
    for r in all_recs:
        r["vs_bf16"] = round(t_bf16 / r["cold_ms"], 3)
        r["vs_fp8"] = round(t_f8 / r["cold_ms"], 3)
        r["vs_i8"] = round(t_i8 / r["cold_ms"], 3)

    dt_s = time.time() - t0
    front_all = _pareto_front(all_recs)
    front_faster_fp8 = [r for r in front_all if r["cold_ms"] <= t_f8 * 1.02 or r["family"] == "dense"]

    print(
        f"=== {name} ({M}x{N}x{K}, copies={copies}, cal={A_cal.shape[0]}) | "
        f"bf16={t_bf16:.4f}ms | dense_fp8={t_f8:.4f}ms | dense_i8={t_i8:.4f}ms | "
        f"eval={len(all_recs)} in {dt_s:.1f}s ==="
    )
    for r in front_faster_fp8:
        print(
            f"  {r['cold_ms']:.4f}ms | vs_fp8={r['vs_fp8']:4.2f}x | vs_i8={r['vs_i8']:4.2f}x | "
            f"vs_bf16={r['vs_bf16']:4.2f}x | err={r['val_rel_rmse']*100:5.2f}% (cos={r['cosine_sim']:.4f}) | {r['desc']}"
        )
    print()

    return {
        "name": name,
        "shape": [M, N, K],
        "cal_tokens": int(A_cal.shape[0]),
        "copies": copies,
        "baselines_ms": {"bf16": t_bf16, "dense_fp8": t_f8, "dense_i8": t_i8, "best_dense8": t_best_dense8},
        "n_evaluated": len(all_recs),
        "elapsed_s": round(dt_s, 1),
        "pareto_front": front_all,
    }


def run_qwen15b_fp8_i8_evolution(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    budget: int = 100,
    cal_tokens: int = 4096,
    val_tokens: int = 1024,
    out_json: str = "gemm/portfolios/fp8_i8_pareto_qwen15b.json",
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Capturing {cal_tokens} calibration + {val_tokens} held-out validation tokens from {model_id}...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()

    repo_root = Path(__file__).resolve().parents[1]
    src_files = sorted(
        list((repo_root / "gemm").glob("*.py"))
        + list((repo_root / "cubeans").rglob("*.py"))
        + list((repo_root / "tests").glob("*.py"))
        + list(repo_root.glob("*.md"))
    )
    cal_chunks, val_chunks = [], []
    for i, fp in enumerate(src_files):
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if i % 4 == 0:
            val_chunks.append(txt)
        else:
            cal_chunks.append(txt)

    cal_ids_all = tok("\n\n".join(cal_chunks), return_tensors="pt", truncation=True, max_length=cal_tokens).input_ids.cuda()
    val_ids = tok("\n\n".join(val_chunks), return_tensors="pt", truncation=True, max_length=val_tokens).input_ids.cuda()

    targets = [
        ("L14_gate_proj", model.model.layers[14].mlp.gate_proj),
        ("L14_down_proj", model.model.layers[14].mlp.down_proj),
        ("L14_q_proj",    model.model.layers[14].self_attn.q_proj),
        ("L14_o_proj",    model.model.layers[14].self_attn.o_proj),
    ]
    captured: Dict[str, Dict[str, List[torch.Tensor]]] = {n: {"cal": [], "val": []} for n, _ in targets}

    def _capture(tag: str, ids: torch.Tensor, chunk_len: int = 1024):
        for s in range(0, ids.shape[1], chunk_len):
            sub = ids[:, s : s + chunk_len]
            if sub.shape[1] < 16:
                continue
            hooks = []
            for name, mod in targets:
                def _hk(_m, inp, _out, _n=name, _t=tag):
                    captured[_n][_t].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).contiguous())
                hooks.append(mod.register_forward_hook(_hk))
            with torch.no_grad():
                model(sub)
            for h in hooks:
                h.remove()

    _capture("cal", cal_ids_all, chunk_len=1024)
    _capture("val", val_ids, chunk_len=val_tokens)

    layer_data = [
        (name, mod.weight.detach().clone(), torch.cat(captured[name]["cal"], dim=0), torch.cat(captured[name]["val"], dim=0))
        for name, mod in targets
    ]
    del model
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {"model_id": model_id, "layers": {}}
    for name, W, A_cal, A_val in layer_data:
        results["layers"][name] = evolve_native_fp8_i8_layer(name, W, A_cal, A_val, budget=budget)

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved native FP8/INT8 Pareto results to {out_p}")
    return results


if __name__ == "__main__":
    run_qwen15b_fp8_i8_evolution(budget=80)
