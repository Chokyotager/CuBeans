"""100% Pure-Bean AST Synthesizer, Compiler & Dynamic Executor (`gemm/sparse_evo/synthesizer.py`).

Every single compute kernel — dynamic column/row energy scoring, CountSketch K-folding,
fused gather+quantize, 2D/3D/gather-M TC-MMA contractions, unpermute, and residual/shrink
epilogues — is synthesized as `.bean` source code, compiled strictly through upstream
`Bean` (`cubeans.runtime.jit.compile_kernel`), and executed via direct `ctypes` launch on
the active CUDA stream.

ZERO handwritten CUDA. ZERO cuBLAS / cuBLASLt / cuSPARSELt inside candidate execution.
External contract: `(A: bf16[M, K], B: bf16[N, K], step: int = 0) -> C: bf16[M, N]`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path
from gemm.sparse_evo.genome import (
    BeanScheduleGene,
    SparseBranchGene,
    SparseGEMMGenome,
    scale_mode_multiplier,
)


# Global persistent process-local kernel compilation cache: (source_sha, sched_sha) -> BeanJITKernel
_COMPILED_CACHE: Dict[str, Any] = {}
_SIGN_TABLE_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_SAMP_IDX_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_STRIDE_IDX_CACHE: Dict[Tuple[int, int, int, int, str], torch.Tensor] = {}
_WORK_DIR: Optional[Path] = None


def _get_work_dir() -> Path:
    global _WORK_DIR
    if _WORK_DIR is None:
        _WORK_DIR = Path(tempfile.mkdtemp(prefix="cubeans_sparse_evo_"))
    return _WORK_DIR


def _compile_bean_src(
    op_name: str,
    src: str,
    schedule_overrides: Optional[Dict[str, Any]] = None,
    *,
    require_zero_spill: bool = False,
) -> Any:
    sched_key = json.dumps(schedule_overrides or {}, sort_keys=True)
    cache_key = hashlib.sha256(f"{src}\n##SCHED##\n{sched_key}\n{int(require_zero_spill)}".encode("utf-8")).hexdigest()[:24]
    if cache_key in _COMPILED_CACHE:
        return _COMPILED_CACHE[cache_key]
    p = _get_work_dir() / f"{op_name}_{cache_key}.bean"
    if not p.exists():
        p.write_text(src, encoding="utf-8")
    kern = compile_kernel(
        p,
        dtype="native",
        fp_contract="fast_math",
        require_zero_spill=require_zero_spill,
        schedule_overrides=schedule_overrides,
    )
    _COMPILED_CACHE[cache_key] = kern
    return kern


def _launch_bean(kern: Any, ptrs: Sequence[Any], dims: Dict[str, int]) -> None:
    dv = tuple(int(dims[d]) for d in kern.dim_names)
    gr = tuple(int(f(*dv)) for f in kern._grid_fns)
    rc = kern._fn(*ptrs, *dv, *gr, torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"Pure-Bean kernel {kern.kernel_name} failed rc={rc} dims={dims} grid={gr}")


def _get_rademacher_signs(K: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (K, seed, str(device))
    t = _SIGN_TABLE_CACHE.get(key)
    if t is None:
        g = torch.Generator(device="cpu").manual_seed(seed * 7919 + K * 31)
        vals = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).to(torch.bfloat16)
        t = vals.to(device=device, non_blocking=False).contiguous()
        _SIGN_TABLE_CACHE[key] = t
    return t


def _get_sample_rows(N_rows: int, S: int, device: torch.device) -> torch.Tensor:
    S_eff = max(1, min(S, N_rows))
    key = (N_rows, S_eff, str(device))
    t = _SAMP_IDX_CACHE.get(key)
    if t is None:
        t = torch.linspace(0, N_rows - 1, steps=S_eff, device=device).round().to(torch.int32).contiguous()
        _SAMP_IDX_CACHE[key] = t
    return t


def _get_rotating_k_indices(K: int, KE: int, k_block: int, phase: int, device: torch.device) -> torch.Tensor:
    blk = max(1, min(k_block, KE))
    # Ensure divisibility cleanly
    n_blocks = max(1, K // blk)
    keep_blocks = max(1, min(n_blocks, KE // blk))
    ph = phase % n_blocks
    key = (K, keep_blocks * blk, blk, ph, str(device))
    t = _STRIDE_IDX_CACHE.get(key)
    if t is None:
        # Strided block selection rotated by `ph`
        step_b = max(1, n_blocks // keep_blocks)
        b_ids = ((torch.arange(keep_blocks, device=device, dtype=torch.int32) * step_b + ph) % n_blocks)
        offs = torch.arange(blk, device=device, dtype=torch.int32)
        idx = (b_ids.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).clamp(0, K - 1).contiguous()
        _STRIDE_IDX_CACHE[key] = idx
        t = idx
    return t


# ============================================================================
# 1. Pure-Bean AST Generators (Every kernel is 100% valid `.bean` source!)
# ============================================================================

def synth_gemm_2d_src(
    op_name: str,
    dtype: str,
    *,
    epilogue_mode: str = "linear",
    shrink_thresh: float = 0.0,
) -> str:
    """Synthesize a pure-Bean 2D TC-MMA contraction kernel -> `bf16[M, N]`."""
    if dtype == "f8e4m3":
        raw_expr = "contract(A[m, :], B[n, :]^T) * SA[m] * SB[n] * out_scale"
        sig = f"bean {op_name}(A: f8e4m3[M, K], B: f8e4m3[N, K], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: bf16[M, N])"
    elif dtype == "i8":
        raw_expr = "f32(contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * out_scale"
        sig = f"bean {op_name}(A: i8[M, K], B: i8[N, K], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: bf16[M, N])"
    else:
        raw_expr = "contract(A[m, :], B[n, :]^T) * out_scale"
        sig = f"bean {op_name}(A: bf16[M, K], B: bf16[N, K], out_scale: f32) -> (C: bf16[M, N])"

    if epilogue_mode == "soft_shrink" and shrink_thresh > 0.0:
        body = (
            f"      let v = {raw_expr}\n"
            f"      C[m, n] := bf16(mask(abs(v) > {shrink_thresh:.8g}, v, 0.0))\n"
        )
    else:
        body = f"      C[m, n] := bf16({raw_expr})\n"

    return (
        f"{sig} {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"{body}"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_gemm_3d_batched_src(
    op_name: str,
    dtype: str,
    *,
    epilogue_mode: str = "linear",
    shrink_thresh: float = 0.0,
) -> str:
    """Synthesize a pure-Bean 3D batched block-diagonal TC-MMA contraction kernel."""
    if dtype == "f8e4m3":
        raw_expr = "contract(A[g, m, :], B[g, n, :]^T) * SA[g, m] * SB[g, n] * out_scale"
        sig = f"bean {op_name}(A: f8e4m3[G, M, KG], B: f8e4m3[G, NG, KG], SA: f32[G, M], SB: f32[G, NG], out_scale: f32) -> (C: bf16[G, M, NG])"
    elif dtype == "i8":
        raw_expr = "f32(contract(A[g, m, :], B[g, n, :]^T)) * SA[g, m] * SB[g, n] * out_scale"
        sig = f"bean {op_name}(A: i8[G, M, KG], B: i8[G, NG, KG], SA: f32[G, M], SB: f32[G, NG], out_scale: f32) -> (C: bf16[G, M, NG])"
    else:
        raw_expr = "contract(A[g, m, :], B[g, n, :]^T) * out_scale"
        sig = f"bean {op_name}(A: bf16[G, M, KG], B: bf16[G, NG, KG], out_scale: f32) -> (C: bf16[G, M, NG])"

    if epilogue_mode == "soft_shrink" and shrink_thresh > 0.0:
        body = (
            f"        let v = {raw_expr}\n"
            f"        C[g, m, n] := bf16(mask(abs(v) > {shrink_thresh:.8g}, v, 0.0))\n"
        )
    else:
        body = f"        C[g, m, n] := bf16({raw_expr})\n"

    return (
        f"{sig} {{\n"
        f"  par g in 0..G {{\n"
        f"    par m in 0..M {{\n"
        f"      par n in 0..NG {{\n"
        f"{body}"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_gather_scatter_m_src(op_name: str) -> str:
    """Synthesize Bean v0.5.0 P1-5 gather-indexed + predicated scatter-write TC-MMA."""
    return (
        f"bean {op_name}(A: bf16[M_src, K], B: bf16[N, K], Idx: i32[M_sel], out_scale: f32) -> (C: bf16[M_src, N]) {{\n"
        f"  par m in 0..M_sel {{\n"
        f"    let row = clamp_idx(Idx[m], M_src)\n"
        f"    par n in 0..N {{\n"
        f"      let v = bf16(contract(A[row, :], B[n, :]^T) * out_scale)\n"
        f"      if Idx[m] >= 0 && Idx[m] < M_src {{\n"
        f"        C[row, n] := v\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_kfold_pack_src(op_name: str, dtype: str, fold_factor: int, quant_clip: float = 1.0) -> str:
    """Synthesize pure-Bean CountSketch K-folding packer (`F` logical K-channels -> 1 physical channel!)."""
    terms = []
    for f in range(fold_factor):
        idx_e = "clamp_idx(k, K)" if f == 0 else f"clamp_idx(k + {f} * KE, K)"
        terms.append(f"f32(X[m, {idx_e}]) * f32(Signs[{idx_e}])")
    sum_expr = " + ".join(terms)

    if dtype == "bf16":
        return (
            f"bean {op_name}(X: bf16[M, K], Signs: bf16[K]) -> (Out: bf16[M, KE]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par k in 0..KE {{\n"
            f"      Out[m, k] := bf16({sum_expr})\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    qmax = 448.0 if dtype == "f8e4m3" else 127.0
    out_ty = "f8e4m3" if dtype == "f8e4m3" else "i8"
    clip_factor = max(0.5, min(1.0, float(quant_clip)))
    return (
        f"bean {op_name}(X: bf16[M, K], Signs: bf16[K], q_eps: f32) -> (Q: {out_ty}[M, KE], Scale: f32[M]) {{\n"
        f"  par m in 0..M {{\n"
        f"    let amax = tile_fold k in 0..KE using Max {{ abs({sum_expr}) }}\n"
        f"    let sc = max((amax * {clip_factor:.4f}) / {qmax:.1f}, q_eps)\n"
        f"    let inv_sc = 1.0 / sc\n"
        f"    Scale[m] := sc\n"
        f"    par k in 0..KE {{\n"
        f"      let v = {sum_expr}\n"
        f"      Q[m, k] := {out_ty}(clamp(v * inv_sc, -{qmax:.1f}, {qmax:.1f}))\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_gather_k_pack_src(op_name: str, dtype: str, quant_clip: float = 1.0) -> str:
    """Synthesize pure-Bean fused K-gather (+ optional dynamic row quantization)."""
    if dtype == "bf16":
        return (
            f"bean {op_name}(X: bf16[M, K], Idx: i32[KE]) -> (Out: bf16[M, KE]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par k in 0..KE {{\n"
            f"      Out[m, k] := X[m, clamp_idx(Idx[k], K)]\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    qmax = 448.0 if dtype == "f8e4m3" else 127.0
    out_ty = "f8e4m3" if dtype == "f8e4m3" else "i8"
    clip_factor = max(0.5, min(1.0, float(quant_clip)))
    return (
        f"bean {op_name}(X: bf16[M, K], Idx: i32[KE], q_eps: f32) -> (Q: {out_ty}[M, KE], Scale: f32[M]) {{\n"
        f"  par m in 0..M {{\n"
        f"    let amax = tile_fold k in 0..KE using Max {{ abs(f32(X[m, clamp_idx(Idx[k], K)])) }}\n"
        f"    let sc = max((amax * {clip_factor:.4f}) / {qmax:.1f}, q_eps)\n"
        f"    let inv_sc = 1.0 / sc\n"
        f"    Scale[m] := sc\n"
        f"    par k in 0..KE {{\n"
        f"      Q[m, k] := {out_ty}(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_row_quant_src(op_name: str, dtype: str, quant_clip: float = 1.0) -> str:
    """Synthesize pure-Bean full-K per-row dynamic quantization kernel."""
    qmax = 448.0 if dtype == "f8e4m3" else 127.0
    out_ty = "f8e4m3" if dtype == "f8e4m3" else "i8"
    clip_factor = max(0.5, min(1.0, float(quant_clip)))
    return (
        f"bean {op_name}(X: bf16[M, K], q_eps: f32) -> (Q: {out_ty}[M, K], Scale: f32[M]) {{\n"
        f"  par m in 0..M {{\n"
        f"    let amax = tile_fold k in 0..K using Max {{ abs(f32(X[m, k])) }}\n"
        f"    let sc = max((amax * {clip_factor:.4f}) / {qmax:.1f}, q_eps)\n"
        f"    let inv_sc = 1.0 / sc\n"
        f"    Scale[m] := sc\n"
        f"    par k in 0..K {{\n"
        f"      Q[m, k] := {out_ty}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_block_diag_pack_src(
    op_name: str,
    dtype: str,
    *,
    is_b: bool,
    fold_factor: int = 1,
    quant_clip: float = 1.0,
) -> str:
    """Synthesize pure-Bean 3D group packer for block-diagonal GEMM (`A[M,K]->[G,M,KG]`, `B[N,K]->[G,NG,KG]`)."""
    # For A: row is m in 0..M, group g selects K-slice [g*KG_raw .. (g+1)*KG_raw), optionally folded by F
    # For B: group g selects N-slice [g*NG .. (g+1)*NG) AND K-slice [g*KG_raw .. (g+1)*KG_raw)
    row_dim = "NG" if is_b else "M"
    in_row_dim = "N" if is_b else "M"
    row_idx = "clamp_idx(g * NG + r, N)" if is_b else "r"

    terms = []
    for f in range(fold_factor):
        k_e = f"clamp_idx(g * KG * {fold_factor} + k + {f} * KG, K)" if fold_factor > 1 else "clamp_idx(g * KG + k, K)"
        if fold_factor > 1:
            terms.append(f"f32(X[{row_idx}, {k_e}]) * f32(Signs[{k_e}])")
        else:
            terms.append(f"f32(X[{row_idx}, {k_e}])")
    val_expr = " + ".join(terms)
    signs_arg = ", Signs: bf16[K]" if fold_factor > 1 else ""

    if dtype == "bf16":
        return (
            f"bean {op_name}(X: bf16[{in_row_dim}, K]{signs_arg}) -> (Out: bf16[G, {row_dim}, KG]) {{\n"
            f"  par g in 0..G {{\n"
            f"    par r in 0..{row_dim} {{\n"
            f"      par k in 0..KG {{\n"
            f"        Out[g, r, k] := bf16({val_expr})\n"
            f"      }}\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )

    qmax = 448.0 if dtype == "f8e4m3" else 127.0
    out_ty = "f8e4m3" if dtype == "f8e4m3" else "i8"
    clip_factor = max(0.5, min(1.0, float(quant_clip)))
    return (
        f"bean {op_name}(X: bf16[{in_row_dim}, K]{signs_arg}, q_eps: f32) -> (Q: {out_ty}[G, {row_dim}, KG], Scale: f32[G, {row_dim}]) {{\n"
        f"  par g in 0..G {{\n"
        f"    par r in 0..{row_dim} {{\n"
        f"      let amax = tile_fold k in 0..KG using Max {{ abs({val_expr}) }}\n"
        f"      let sc = max((amax * {clip_factor:.4f}) / {qmax:.1f}, q_eps)\n"
        f"      let inv_sc = 1.0 / sc\n"
        f"      Scale[g, r] := sc\n"
        f"      par k in 0..KG {{\n"
        f"        Q[g, r, k] := {out_ty}(clamp(({val_expr}) * inv_sc, -{qmax:.1f}, {qmax:.1f}))\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_col_energy_src(op_name: str) -> str:
    """Synthesize pure-Bean dynamic A*B column-importance scorer (samples S rows of A and B)."""
    return (
        f"bean {op_name}(A: bf16[M, K], B: bf16[N, K], SampM: i32[S], SampN: i32[S]) -> (Score: f32[K]) {{\n"
        f"  par k in 0..K {{\n"
        f"    let ea = tile_fold i in 0..S using Sum {{ abs(f32(A[clamp_idx(SampM[i], M), k])) }}\n"
        f"    let eb = tile_fold j in 0..S using Sum {{ abs(f32(B[clamp_idx(SampN[j], N), k])) }}\n"
        f"    Score[k] := ea * eb\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_row_energy_src(op_name: str) -> str:
    """Synthesize pure-Bean dynamic row-energy scorer for `m_gather` token selection."""
    return (
        f"bean {op_name}(A: bf16[M, K], SampK: i32[S]) -> (Score: f32[M]) {{\n"
        f"  par m in 0..M {{\n"
        f"    let ea = tile_fold i in 0..S using Sum {{ abs(f32(A[m, clamp_idx(SampK[i], K)])) }}\n"
        f"    Score[m] := ea\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_gmn_to_mn_src(op_name: str) -> str:
    """Synthesize pure-Bean `[G, M, NG] -> [M, G, NG]` layout unpermute kernel."""
    return (
        f"bean {op_name}(Cg: bf16[G, M, NG]) -> (C: bf16[M, G, NG]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par g in 0..G {{\n"
        f"      par n in 0..NG {{\n"
        f"        C[m, g, n] := Cg[g, m, n]\n"
        f"      }}\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def synth_combine_src(op_name: str, post_shrink: float = 0.0) -> str:
    """Synthesize pure-Bean multi-branch additive combiner (+ optional soft-shrink)."""
    if post_shrink > 0.0:
        body = (
            f"      let v = f32(X[m, n]) * w0 + f32(Y[m, n]) * w1\n"
            f"      C[m, n] := bf16(mask(abs(v) > {post_shrink:.8g}, v, 0.0))\n"
        )
    else:
        body = "      C[m, n] := bf16(f32(X[m, n]) * w0 + f32(Y[m, n]) * w1)\n"
    return (
        f"bean {op_name}(X: bf16[M, N], Y: bf16[M, N], w0: f32, w1: f32) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"{body}"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


# ============================================================================
# 2. Compiled Pure-Bean Executable Branch & Genome Program
# ============================================================================

@dataclass
class CompiledSparseBranch:
    gene: SparseBranchGene
    bean_sources: Dict[str, str]
    kernels: Dict[str, Any]

    def run(self, A: torch.Tensor, B: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Execute this pure-Bean branch on dynamic `(A: bf16[M, K], B: bf16[N, K]) -> C: bf16[M, N]`."""
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        dev = A.device
        g = self.gene
        dt = g.compute_dtype
        q_eps = 1e-6
        smult = scale_mode_multiplier(g.scale_mode)

        if g.mechanism == "dense_pack":
            C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            if dt == "bf16":
                _launch_bean(self.kernels["mm"], (A.data_ptr(), B.data_ptr(), float(smult), C.data_ptr()), {"M": M, "N": N, "K": K})
                return C
            tdt = torch.float8_e4m3fn if dt == "f8e4m3" else torch.int8
            Aq = torch.empty((M, K), device=dev, dtype=tdt)
            Bq = torch.empty((N, K), device=dev, dtype=tdt)
            SA = torch.empty((M,), device=dev, dtype=torch.float32)
            SB = torch.empty((N,), device=dev, dtype=torch.float32)
            _launch_bean(self.kernels["quant"], (A.data_ptr(), q_eps, Aq.data_ptr(), SA.data_ptr()), {"M": M, "K": K})
            _launch_bean(self.kernels["quant"], (B.data_ptr(), q_eps, Bq.data_ptr(), SB.data_ptr()), {"M": N, "K": K})
            _launch_bean(self.kernels["mm"], (Aq.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), float(smult), C.data_ptr()), {"M": M, "N": N, "K": K})
            return C

        if g.mechanism == "k_fold":
            F = max(2, g.fold_factor)
            KE = max(32, ((K // F) // 32) * 32)
            if KE * F > K:
                KE = max(16, (K // F // 16) * 16)
            # Rotate sign seed deterministically across training steps so variance cancels across steps!
            signs = _get_rademacher_signs(K, g.seed + (step % 8) * 13, dev)
            # Note: CountSketch folding `sum_{f=0..F-1} s_{k+f*KE} A[m, k+f*KE]` is ALREADY unbiased
            # for the `F * KE` covered K elements! Only rescale for any tail `K / (F * KE)`.
            out_scale = float(K) / float(max(1, F * KE)) * smult
            C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            if dt == "bf16":
                Af = torch.empty((M, KE), device=dev, dtype=torch.bfloat16)
                Bf = torch.empty((N, KE), device=dev, dtype=torch.bfloat16)
                _launch_bean(self.kernels["pack"], (A.data_ptr(), signs.data_ptr(), Af.data_ptr()), {"M": M, "K": K, "KE": KE})
                _launch_bean(self.kernels["pack"], (B.data_ptr(), signs.data_ptr(), Bf.data_ptr()), {"M": N, "K": K, "KE": KE})
                _launch_bean(self.kernels["mm"], (Af.data_ptr(), Bf.data_ptr(), out_scale, C.data_ptr()), {"M": M, "N": N, "K": KE})
                return C
            tdt = torch.float8_e4m3fn if dt == "f8e4m3" else torch.int8
            Aq = torch.empty((M, KE), device=dev, dtype=tdt)
            Bq = torch.empty((N, KE), device=dev, dtype=tdt)
            SA = torch.empty((M,), device=dev, dtype=torch.float32)
            SB = torch.empty((N,), device=dev, dtype=torch.float32)
            _launch_bean(self.kernels["pack"], (A.data_ptr(), signs.data_ptr(), q_eps, Aq.data_ptr(), SA.data_ptr()), {"M": M, "K": K, "KE": KE})
            _launch_bean(self.kernels["pack"], (B.data_ptr(), signs.data_ptr(), q_eps, Bq.data_ptr(), SB.data_ptr()), {"M": N, "K": K, "KE": KE})
            _launch_bean(self.kernels["mm"], (Aq.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), out_scale, C.data_ptr()), {"M": M, "N": N, "K": KE})
            return C

        if g.mechanism in ("k_energy", "k_stride"):
            KE = max(32, min(K, int(round(K * g.k_keep / 32.0)) * 32))
            if g.mechanism == "k_energy":
                S = max(8, min(g.sample_rows, M, N))
                samp_m = _get_sample_rows(M, S, dev)
                samp_n = _get_sample_rows(N, S, dev)
                scores = torch.empty((K,), device=dev, dtype=torch.float32)
                _launch_bean(self.kernels["score"], (A.data_ptr(), B.data_ptr(), samp_m.data_ptr(), samp_n.data_ptr(), scores.data_ptr()), {"M": M, "N": N, "K": K, "S": S})
                blk = max(1, min(g.k_block, KE))
                if blk > 1 and K % blk == 0 and KE % blk == 0:
                    b_scores = scores.view(K // blk, blk).sum(dim=1)
                    top_b = torch.topk(b_scores, k=KE // blk, sorted=False).indices.to(torch.int32)
                    offs = torch.arange(blk, device=dev, dtype=torch.int32)
                    idx_k = (top_b.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).contiguous()
                else:
                    idx_k = torch.topk(scores, k=KE, sorted=False).indices.to(torch.int32).contiguous()
                # Energy-selected channels already carry >k_keep of energy; scale gently!
                # Unbiased energy-ratio rescale: total_score / kept_score (computed on GPU without sync? -> use scalar mode!)
                out_scale = smult
            else:
                idx_k = _get_rotating_k_indices(K, KE, g.k_block, step + g.seed, dev)
                KE = int(idx_k.numel())
                out_scale = (float(K) / float(max(1, KE))) * smult

            C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            if dt == "bf16":
                As = torch.empty((M, KE), device=dev, dtype=torch.bfloat16)
                Bs = torch.empty((N, KE), device=dev, dtype=torch.bfloat16)
                _launch_bean(self.kernels["pack"], (A.data_ptr(), idx_k.data_ptr(), As.data_ptr()), {"M": M, "K": K, "KE": KE})
                _launch_bean(self.kernels["pack"], (B.data_ptr(), idx_k.data_ptr(), Bs.data_ptr()), {"M": N, "K": K, "KE": KE})
                _launch_bean(self.kernels["mm"], (As.data_ptr(), Bs.data_ptr(), float(out_scale), C.data_ptr()), {"M": M, "N": N, "K": KE})
                return C
            tdt = torch.float8_e4m3fn if dt == "f8e4m3" else torch.int8
            Aq = torch.empty((M, KE), device=dev, dtype=tdt)
            Bq = torch.empty((N, KE), device=dev, dtype=tdt)
            SA = torch.empty((M,), device=dev, dtype=torch.float32)
            SB = torch.empty((N,), device=dev, dtype=torch.float32)
            _launch_bean(self.kernels["pack"], (A.data_ptr(), idx_k.data_ptr(), q_eps, Aq.data_ptr(), SA.data_ptr()), {"M": M, "K": K, "KE": KE})
            _launch_bean(self.kernels["pack"], (B.data_ptr(), idx_k.data_ptr(), q_eps, Bq.data_ptr(), SB.data_ptr()), {"M": N, "K": K, "KE": KE})
            _launch_bean(self.kernels["mm"], (Aq.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), float(out_scale), C.data_ptr()), {"M": M, "N": N, "K": KE})
            return C

        if g.mechanism == "block_diag":
            G = max(2, g.groups)
            while G > 1 and (N % G != 0 or K % G != 0):
                G //= 2
            F = max(1, g.fold_factor)
            if (K // G) % (32 * F) != 0:
                F = 1
            NG = N // G
            KG = (K // G) // F
            # Unbiased scale for missing off-diagonal blocks: G * smult (or 1.0 if block-structured)
            out_scale = float(G) * smult
            signs = _get_rademacher_signs(K, g.seed + (step % 8) * 7, dev) if F > 1 else None
            Cg = torch.empty((G, M, NG), device=dev, dtype=torch.bfloat16)
            if dt == "bf16":
                Ag = torch.empty((G, M, KG), device=dev, dtype=torch.bfloat16)
                Bg = torch.empty((G, NG, KG), device=dev, dtype=torch.bfloat16)
                pa = (A.data_ptr(), signs.data_ptr(), Ag.data_ptr()) if F > 1 else (A.data_ptr(), Ag.data_ptr())
                pb = (B.data_ptr(), signs.data_ptr(), Bg.data_ptr()) if F > 1 else (B.data_ptr(), Bg.data_ptr())
                _launch_bean(self.kernels["pack_a"], pa, {"M": M, "K": K, "G": G, "KG": KG})
                _launch_bean(self.kernels["pack_b"], pb, {"N": N, "K": K, "G": G, "NG": NG, "KG": KG})
                _launch_bean(self.kernels["mm"], (Ag.data_ptr(), Bg.data_ptr(), out_scale, Cg.data_ptr()), {"G": G, "M": M, "NG": NG, "KG": KG})
            else:
                tdt = torch.float8_e4m3fn if dt == "f8e4m3" else torch.int8
                Ag = torch.empty((G, M, KG), device=dev, dtype=tdt)
                Bg = torch.empty((G, NG, KG), device=dev, dtype=tdt)
                SA = torch.empty((G, M), device=dev, dtype=torch.float32)
                SB = torch.empty((G, NG), device=dev, dtype=torch.float32)
                pa = (A.data_ptr(), signs.data_ptr(), q_eps, Ag.data_ptr(), SA.data_ptr()) if F > 1 else (A.data_ptr(), q_eps, Ag.data_ptr(), SA.data_ptr())
                pb = (B.data_ptr(), signs.data_ptr(), q_eps, Bg.data_ptr(), SB.data_ptr()) if F > 1 else (B.data_ptr(), q_eps, Bg.data_ptr(), SB.data_ptr())
                _launch_bean(self.kernels["pack_a"], pa, {"M": M, "K": K, "G": G, "KG": KG})
                _launch_bean(self.kernels["pack_b"], pb, {"N": N, "K": K, "G": G, "NG": NG, "KG": KG})
                _launch_bean(self.kernels["mm"], (Ag.data_ptr(), Bg.data_ptr(), SA.data_ptr(), SB.data_ptr(), out_scale, Cg.data_ptr()), {"G": G, "M": M, "NG": NG, "KG": KG})
            C3 = torch.empty((M, G, NG), device=dev, dtype=torch.bfloat16)
            _launch_bean(self.kernels["unperm"], (Cg.data_ptr(), C3.data_ptr()), {"G": G, "M": M, "NG": NG})
            return C3.view(M, N)

        if g.mechanism == "m_gather":
            M_sel = max(32, min(M, int(round(M * g.m_keep / 32.0)) * 32))
            if g.m_selector == "energy_topk":
                S = max(8, min(g.sample_rows, K))
                samp_k = _get_sample_rows(K, S, dev)
                r_scores = torch.empty((M,), device=dev, dtype=torch.float32)
                _launch_bean(self.kernels["row_score"], (A.data_ptr(), samp_k.data_ptr(), r_scores.data_ptr()), {"M": M, "K": K, "S": S})
                idx_m = torch.topk(r_scores, k=M_sel, sorted=False).indices.to(torch.int32).contiguous()
                out_scale = smult
            else:
                off = ((step * 7 + g.seed) % max(1, M // 32)) * 32
                idx_m = ((torch.arange(M_sel, device=dev, dtype=torch.int32) + off) % M).contiguous()
                out_scale = (float(M) / float(max(1, M_sel))) * smult
            C = torch.zeros((M, N), device=dev, dtype=torch.bfloat16)
            _launch_bean(
                self.kernels["mm"],
                (A.data_ptr(), B.data_ptr(), idx_m.data_ptr(), float(out_scale), C.data_ptr()),
                {"M_src": M, "K": K, "N": N, "M_sel": M_sel},
            )
            return C

        raise ValueError(f"Unsupported mechanism: {g.mechanism}")


@dataclass
class CompiledSparseGEMM:
    """A 100% pure-Bean compiled dynamic `bf16 -> bf16` sparse GEMM program."""

    genome: SparseGEMMGenome
    branches: Tuple[CompiledSparseBranch, ...]
    combine_kernel: Optional[Any] = None
    combine_source: Optional[str] = None

    def __call__(self, A: torch.Tensor, B: torch.Tensor, step: int = 0) -> torch.Tensor:
        if len(self.branches) == 1:
            return self.branches[0].run(A, B, step=step)
        y0 = self.branches[0].run(A, B, step=step)
        y1 = self.branches[1].run(A, B, step=step)
        C = torch.empty_like(y0)
        w0, w1 = float(self.genome.branch_weights[0]), float(self.genome.branch_weights[1])
        _launch_bean(
            self.combine_kernel,
            (y0.data_ptr(), y1.data_ptr(), w0, w1, C.data_ptr()),
            {"M": int(y0.shape[0]), "N": int(y0.shape[1])},
        )
        return C

    def all_bean_sources(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for i, br in enumerate(self.branches):
            for k, src in br.bean_sources.items():
                out[f"branch{i}_{k}"] = src
        if self.combine_source is not None:
            out["combine"] = self.combine_source
        return out

    def export_gbean_v2(self, out_dir: Path) -> Dict[str, str]:
        """Export every synthesized `.bean` kernel in this genome to `.bean` + `.gbean` v2 files."""
        ensure_bean_on_path()
        from bean_ast import parse_bean_source
        from bean_gbean import GBeanFile, format_gbean_file

        out_dir.mkdir(parents=True, exist_ok=True)
        written: Dict[str, str] = {}
        for tag, src in self.all_bean_sources().items():
            bean_p = out_dir / f"{tag}.bean"
            bean_p.write_text(src, encoding="utf-8")
            written[f"{tag}.bean"] = str(bean_p)
            try:
                prog = parse_bean_source(src)
                gb = GBeanFile.from_program_v2(prog)
                gb_p = out_dir / f"{tag}.gbean"
                gb_p.write_text(format_gbean_file(gb), encoding="utf-8")
                written[f"{tag}.gbean"] = str(gb_p)
            except Exception:
                # Keep .bean export even if a particular v2 op is optional
                pass
        return written


def compile_sparse_branch(
    gene: SparseBranchGene,
    *,
    require_zero_spill: bool = False,
) -> CompiledSparseBranch:
    """Synthesize and compile all pure-Bean kernels for a single `SparseBranchGene`."""
    dt = gene.compute_dtype
    sched_ov = gene.schedule.to_overrides(dt, gathered=(gene.mechanism == "m_gather"))
    sources: Dict[str, str] = {}
    kernels: Dict[str, Any] = {}

    if gene.mechanism == "dense_pack":
        if dt != "bf16":
            s_q = synth_row_quant_src(f"se_rq_{dt}", dt, gene.quant_clip)
            sources["quant"] = s_q
            kernels["quant"] = _compile_bean_src(f"se_rq_{dt}", s_q, require_zero_spill=require_zero_spill)
        s_mm = synth_gemm_2d_src(f"se_mm2d_{dt}", dt, epilogue_mode=gene.epilogue_mode, shrink_thresh=gene.shrink_thresh)
        sources["mm"] = s_mm
        kernels["mm"] = _compile_bean_src(f"se_mm2d_{dt}", s_mm, schedule_overrides=sched_ov, require_zero_spill=require_zero_spill)

    elif gene.mechanism == "k_fold":
        F = max(2, gene.fold_factor)
        s_pk = synth_kfold_pack_src(f"se_kf{F}_{dt}", dt, F, gene.quant_clip)
        s_mm = synth_gemm_2d_src(f"se_mm2d_{dt}", dt, epilogue_mode=gene.epilogue_mode, shrink_thresh=gene.shrink_thresh)
        sources["pack"] = s_pk
        sources["mm"] = s_mm
        kernels["pack"] = _compile_bean_src(f"se_kf{F}_{dt}", s_pk, require_zero_spill=require_zero_spill)
        kernels["mm"] = _compile_bean_src(f"se_mm2d_{dt}", s_mm, schedule_overrides=sched_ov, require_zero_spill=require_zero_spill)

    elif gene.mechanism in ("k_energy", "k_stride"):
        if gene.mechanism == "k_energy":
            s_sc = synth_col_energy_src("se_col_energy")
            sources["score"] = s_sc
            kernels["score"] = _compile_bean_src("se_col_energy", s_sc, require_zero_spill=require_zero_spill)
        s_pk = synth_gather_k_pack_src(f"se_gk_{dt}", dt, gene.quant_clip)
        s_mm = synth_gemm_2d_src(f"se_mm2d_{dt}", dt, epilogue_mode=gene.epilogue_mode, shrink_thresh=gene.shrink_thresh)
        sources["pack"] = s_pk
        sources["mm"] = s_mm
        kernels["pack"] = _compile_bean_src(f"se_gk_{dt}", s_pk, require_zero_spill=require_zero_spill)
        kernels["mm"] = _compile_bean_src(f"se_mm2d_{dt}", s_mm, schedule_overrides=sched_ov, require_zero_spill=require_zero_spill)

    elif gene.mechanism == "block_diag":
        F = max(1, gene.fold_factor)
        s_pa = synth_block_diag_pack_src(f"se_bpa{F}_{dt}", dt, is_b=False, fold_factor=F, quant_clip=gene.quant_clip)
        s_pb = synth_block_diag_pack_src(f"se_bpb{F}_{dt}", dt, is_b=True, fold_factor=F, quant_clip=gene.quant_clip)
        s_mm = synth_gemm_3d_batched_src(f"se_mm3d_{dt}", dt, epilogue_mode=gene.epilogue_mode, shrink_thresh=gene.shrink_thresh)
        s_up = synth_gmn_to_mn_src("se_gmn_to_mn")
        sources.update({"pack_a": s_pa, "pack_b": s_pb, "mm": s_mm, "unperm": s_up})
        kernels["pack_a"] = _compile_bean_src(f"se_bpa{F}_{dt}", s_pa, require_zero_spill=require_zero_spill)
        kernels["pack_b"] = _compile_bean_src(f"se_bpb{F}_{dt}", s_pb, require_zero_spill=require_zero_spill)
        kernels["mm"] = _compile_bean_src(f"se_mm3d_{dt}", s_mm, schedule_overrides=sched_ov, require_zero_spill=require_zero_spill)
        kernels["unperm"] = _compile_bean_src("se_gmn_to_mn", s_up, require_zero_spill=require_zero_spill)

    elif gene.mechanism == "m_gather":
        if gene.m_selector == "energy_topk":
            s_rs = synth_row_energy_src("se_row_energy")
            sources["row_score"] = s_rs
            kernels["row_score"] = _compile_bean_src("se_row_energy", s_rs, require_zero_spill=require_zero_spill)
        s_mm = synth_gather_scatter_m_src("se_mgath_bf16")
        sources["mm"] = s_mm
        kernels["mm"] = _compile_bean_src("se_mgath_bf16", s_mm, schedule_overrides=sched_ov, require_zero_spill=require_zero_spill)

    else:
        raise ValueError(f"Unknown mechanism: {gene.mechanism}")

    return CompiledSparseBranch(gene=gene, bean_sources=sources, kernels=kernels)


def compile_sparse_genome(
    genome: SparseGEMMGenome,
    *,
    require_zero_spill: bool = False,
) -> CompiledSparseGEMM:
    """Synthesize and compile a full `SparseGEMMGenome` into a runnable pure-Bean program."""
    compiled_branches = tuple(
        compile_sparse_branch(b, require_zero_spill=require_zero_spill) for b in genome.branches
    )
    combine_k = None
    combine_src = None
    if len(compiled_branches) > 1:
        combine_src = synth_combine_src("se_combine", post_shrink=genome.post_shrink)
        combine_k = _compile_bean_src("se_combine", combine_src, require_zero_spill=require_zero_spill)
    return CompiledSparseGEMM(
        genome=genome,
        branches=compiled_branches,
        combine_kernel=combine_k,
        combine_source=combine_src,
    )
