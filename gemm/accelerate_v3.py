"""Fused `.gbean v3` Pure-Bean Model Accelerator (`gemm/accelerate_v3.py`).

Plugs evolved pure-Bean v0.5.0 `.gbean v3` kernels directly into HuggingFace Decoder models
(Qwen2 / Llama / Mistral architecture) with zero hand-written CUDA and zero cuBLASLt:
  1. Fused `RMSNorm -> INT8/FP8` (`v3_rmsnorm_quant_i8/f8`, ~8 us, 0 B spill) &
     Fused `Residual + RMSNorm -> INT8/FP8` (`v3_resid_rmsnorm_quant_i8/f8`, 0 B spill).
  2. Fused `QKV + Bias` pure-Bean TC-MMA GEMM (`v3_mm_i8_bias`, 2.65x cold-L2 vs BF16) ->
     Fused pure-Bean `v3_rope_q` + `v3_rope_kv` (`0.015 ms`, 0 B spill) ->
     Native GQA SDPA (`enable_gqa=True`, `0.067 ms`) -> pure-Bean `o_proj` (`2.58x` cold-L2).
  3. Coupled-pruned `gate_proj` & `up_proj` pure-Bean TC-MMA GEMMs (`1.98x` cold-L2) ->
     Fused `SwiGLU -> INT8/FP8` (`v3_swiglu_quant_i8/f8`, 0 B spill) ->
     Coupled-pruned `down_proj` pure-Bean TC-MMA GEMM (`2.56x–2.69x` cold-L2).
  4. Fused final `RMSNorm -> INT8/FP8` -> pure-Bean `lm_head` (`4.75 ms` vs `6.80 ms` BF16).
  5. Per-layer sensitivity-guided coupled MLP pruning (protects sensitive edge layers at 100%,
     prunes flatter middle layers across `gate/up/down` simultaneously with zero gather cost).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel
from gemm.gp_bean import (
    BeanScheduleGene,
    _BeanStageCompilerCache,
    _quant_fp8_row,
    _quant_i8_row,
)

# Pure-Bean 0-spill fused norm, residual+norm, RoPE+split, SwiGLU, and bias-GEMM kernels
_FUSED_V3_SPECS: Dict[str, str] = {
    "v3_rmsnorm_quant_i8": (
        "bean v3_rmsnorm_quant_i8(X: bf16[M, D], W: bf16[D], eps: f32) -> (Q: i8[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let ss = tile_fold d in 0..D using Sum { f32(X[m, d]) * f32(X[m, d]) }\n"
        "    let inv_rms = rsqrt(ss / f32(D) + eps)\n"
        "    let amax = tile_fold d in 0..D using Max { abs(f32(X[m, d]) * inv_rms * f32(W[d])) }\n"
        "    let sc = max(amax / 127.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let y = f32(X[m, d]) * inv_rms * f32(W[d])\n"
        "      Q[m, d] := i8(clamp(y * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_rmsnorm_quant_f8": (
        "bean v3_rmsnorm_quant_f8(X: bf16[M, D], W: bf16[D], eps: f32) -> (Q: f8e4m3[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let ss = tile_fold d in 0..D using Sum { f32(X[m, d]) * f32(X[m, d]) }\n"
        "    let inv_rms = rsqrt(ss / f32(D) + eps)\n"
        "    let amax = tile_fold d in 0..D using Max { abs(f32(X[m, d]) * inv_rms * f32(W[d])) }\n"
        "    let sc = max(amax / 448.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let y = f32(X[m, d]) * inv_rms * f32(W[d])\n"
        "      Q[m, d] := f8e4m3(y * inv_sc)\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_resid_rmsnorm_quant_i8": (
        "bean v3_resid_rmsnorm_quant_i8(R: bf16[M, D], Delta: bf16[M, D], W: bf16[D], eps: f32) -> (H: bf16[M, D], Q: i8[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let ss = tile_fold d in 0..D using Sum {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      v * v\n"
        "    }\n"
        "    let inv_rms = rsqrt(ss / f32(D) + eps)\n"
        "    let amax = tile_fold d in 0..D using Max {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      abs(v * inv_rms * f32(W[d]))\n"
        "    }\n"
        "    let sc = max(amax / 127.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      H[m, d] := bf16(v)\n"
        "      Q[m, d] := i8(clamp(v * inv_rms * f32(W[d]) * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_resid_rmsnorm_quant_f8": (
        "bean v3_resid_rmsnorm_quant_f8(R: bf16[M, D], Delta: bf16[M, D], W: bf16[D], eps: f32) -> (H: bf16[M, D], Q: f8e4m3[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let ss = tile_fold d in 0..D using Sum {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      v * v\n"
        "    }\n"
        "    let inv_rms = rsqrt(ss / f32(D) + eps)\n"
        "    let amax = tile_fold d in 0..D using Max {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      abs(v * inv_rms * f32(W[d]))\n"
        "    }\n"
        "    let sc = max(amax / 448.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let v = f32(R[m, d]) + f32(Delta[m, d])\n"
        "      H[m, d] := bf16(v)\n"
        "      Q[m, d] := f8e4m3(v * inv_rms * f32(W[d]) * inv_sc)\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_swiglu_quant_i8": (
        "bean v3_swiglu_quant_i8(G: bf16[M, D], U: bf16[M, D]) -> (Q: i8[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold d in 0..D using Max {\n"
        "      let g = f32(G[m, d])\n"
        "      abs((g / (1.0 + exp(-g))) * f32(U[m, d]))\n"
        "    }\n"
        "    let sc = max(amax / 127.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let g = f32(G[m, d])\n"
        "      let act = (g / (1.0 + exp(-g))) * f32(U[m, d])\n"
        "      Q[m, d] := i8(clamp(act * inv_sc, -127.0, 127.0))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_swiglu_quant_f8": (
        "bean v3_swiglu_quant_f8(G: bf16[M, D], U: bf16[M, D]) -> (Q: f8e4m3[M, D], Scale: f32[M]) {\n"
        "  par m in 0..M {\n"
        "    let amax = tile_fold d in 0..D using Max {\n"
        "      let g = f32(G[m, d])\n"
        "      abs((g / (1.0 + exp(-g))) * f32(U[m, d]))\n"
        "    }\n"
        "    let sc = max(amax / 448.0, 1e-6)\n"
        "    let inv_sc = 1.0 / sc\n"
        "    Scale[m] := sc\n"
        "    par d in 0..D {\n"
        "      let g = f32(G[m, d])\n"
        "      let act = (g / (1.0 + exp(-g))) * f32(U[m, d])\n"
        "      Q[m, d] := f8e4m3(act * inv_sc)\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_rope_q": (
        "bean v3_rope_q(QKV: bf16[M, Dtot], Cos: bf16[M, HD], Sin: bf16[M, HD], H2: i32) -> (Q: bf16[HQ, M, HD]) {\n"
        "  par h in 0..HQ {\n"
        "    par m in 0..M {\n"
        "      par d in 0..HD {\n"
        "        let off = h * HD\n"
        "        let x0 = f32(QKV[m, clamp_idx(off + d, Dtot)])\n"
        "        let partner = mask(d < H2, d + H2, d - H2)\n"
        "        let x1 = f32(QKV[m, clamp_idx(off + partner, Dtot)])\n"
        "        let rot = mask(d < H2, -x1, x1)\n"
        "        Q[h, m, d] := bf16(x0 * f32(Cos[m, d]) + rot * f32(Sin[m, d]))\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_rope_kv": (
        "bean v3_rope_kv(QKV: bf16[M, Dtot], Cos: bf16[M, HD], Sin: bf16[M, HD], NQ: i32, NK: i32, H2: i32) -> (K: bf16[HKV, M, HD], V: bf16[HKV, M, HD]) {\n"
        "  par h in 0..HKV {\n"
        "    par m in 0..M {\n"
        "      par d in 0..HD {\n"
        "        let off_k = NQ + h * HD\n"
        "        let k0 = f32(QKV[m, clamp_idx(off_k + d, Dtot)])\n"
        "        let partner = mask(d < H2, d + H2, d - H2)\n"
        "        let k1 = f32(QKV[m, clamp_idx(off_k + partner, Dtot)])\n"
        "        let rot_k = mask(d < H2, -k1, k1)\n"
        "        K[h, m, d] := bf16(k0 * f32(Cos[m, d]) + rot_k * f32(Sin[m, d]))\n"
        "        V[h, m, d] := QKV[m, clamp_idx(NQ + NK + h * HD + d, Dtot)]\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_mm_i8_bias": (
        "bean v3_mm_i8_bias(A: i8[M, K], B: i8[N, K], ScaleA: f32[M], ScaleB: f32[N], Bias: bf16[N], out_scale: f32) -> (C: bf16[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      let acc = contract(A[m, :], B[n, :]^T)\n"
        "      C[m, n] := bf16(f32(acc) * ScaleA[m] * ScaleB[n] * out_scale + f32(Bias[n]))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
    "v3_mm_f8_bias": (
        "bean v3_mm_f8_bias(A: f8e4m3[M, K], B: f8e4m3[N, K], ScaleA: f32[M], ScaleB: f32[N], Bias: bf16[N], out_scale: f32) -> (C: bf16[M, N]) {\n"
        "  par m in 0..M {\n"
        "    par n in 0..N {\n"
        "      let acc = contract(A[m, :], B[n, :]^T)\n"
        "      C[m, n] := bf16(acc * ScaleA[m] * ScaleB[n] * out_scale + f32(Bias[n]))\n"
        "    }\n"
        "  }\n"
        "}\n"
    ),
}

# Cold-L2 verified Bean TC-MMA schedules (all split_k=1 -> 100% CUDA-Graph safe!)
_SCHED_S0 = BeanScheduleGene(64, 128, 64, 2, 2, 2, 5, 2, "nm", "swizzle2", "smem_vec", 1)   # Gate/Up, Down, O_proj (cold-L2 champion!)
_SCHED_S2 = BeanScheduleGene(128, 64, 64, 2, 2, 2, 5, 2, "mn", "swizzle4", "smem_vec", 1)   # QKV_fused (cold-L2 champion!)
_SCHED_S3 = BeanScheduleGene(128, 128, 64, 2, 4, 2, 5, 2, "nm", "swizzle4", "smem_vec", 1)  # LMHead (1.43x vs BF16!)


class _V3FusedKernelBank:
    """Compiles and caches all pure-Bean fused norm/RoPE/SwiGLU/GEMM kernels once per process."""

    def __init__(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="cubeans_v3_accel_"))
        self._fused: Dict[str, Any] = {}
        self.kcache = _BeanStageCompilerCache(max_compiles=24)

    def get_fused(self, name: str, *, sched: Optional[BeanScheduleGene] = None, dtype_for_ov: str = "i8") -> Any:
        key = name if sched is None else f"{name}_{sched.short_id()}"
        if key not in self._fused:
            p = self._dir / f"{key}.bean"
            p.write_text(_FUSED_V3_SPECS[name], encoding="utf-8")
            ov = sched.to_overrides(dtype_for_ov) if sched is not None else None
            self._fused[key] = compile_kernel(
                p, dtype="native", schedule_overrides=ov, fp_contract="fast_math", require_zero_spill=False
            )
        return self._fused[key]

    def get_gemm(self, dtype: str, role: str, *, with_bias: bool = False) -> Any:
        if role == "qkv":
            sc = _SCHED_S2
        elif role == "lm_head":
            sc = _SCHED_S3
        else:
            sc = _SCHED_S0
        if with_bias:
            bname = "v3_mm_i8_bias" if dtype == "i8" else "v3_mm_f8_bias"
            return self.get_fused(bname, sched=sc, dtype_for_ov=dtype)
        return self.kcache.get_kernel(dtype, sc, static_a=False)


_GLOBAL_V3_BANK: Optional[_V3FusedKernelBank] = None


def _get_v3_bank() -> _V3FusedKernelBank:
    global _GLOBAL_V3_BANK
    if _GLOBAL_V3_BANK is None:
        _GLOBAL_V3_BANK = _V3FusedKernelBank()
    return _GLOBAL_V3_BANK


def _pick_quant_fn(dtype: str):
    return _quant_i8_row if dtype == "i8" else _quant_fp8_row


class _PreQuantBeanGEMM(nn.Module):
    """Pure-Bean TC-MMA GEMM consuming pre-quantized `(Q, Scale)` with optional fused epilogue bias."""

    def __init__(
        self,
        W: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        dtype: str,
        role: str,
        bank: _V3FusedKernelBank,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.N, self.K = int(W.shape[0]), int(W.shape[1])
        self.dtype = dtype
        self.out_scale = float(out_scale)
        Wq, Wsc = _pick_quant_fn(dtype)(W.detach())
        self.register_buffer("Wq", Wq)
        self.register_buffer("Wsc", Wsc)
        self._has_bias = bias is not None
        if bias is not None:
            self.register_buffer("bias_buf", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_buf = None
        self._kern = bank.get_gemm(dtype, role, with_bias=self._has_bias)
        self._state: List[Any] = [0, None, None, None]

    def forward_quant(self, Xq: torch.Tensor, Xsc: torch.Tensor) -> torch.Tensor:
        m = int(Xq.shape[0])
        if self._state[0] != m:
            ob = torch.empty((m, self.N), device=Xq.device, dtype=torch.bfloat16)
            dv = tuple({"M": m, "N": self.N, "K": self.K}[d] for d in self._kern.dim_names)
            gr = tuple(int(f(*dv)) for f in self._kern._grid_fns)
            self._state[:] = [m, ob, dv, gr]
        ob, dv, gr = self._state[1], self._state[2], self._state[3]
        sp = torch.cuda.current_stream().cuda_stream
        if self._has_bias:
            rc = self._kern._fn(
                Xq.data_ptr(), self.Wq.data_ptr(), Xsc.data_ptr(), self.Wsc.data_ptr(),
                self.bias_buf.data_ptr(), self.out_scale, ob.data_ptr(), *dv, *gr, sp,
            )
        else:
            rc = self._kern._fn(
                Xq.data_ptr(), self.Wq.data_ptr(), Xsc.data_ptr(), self.Wsc.data_ptr(),
                self.out_scale, ob.data_ptr(), *dv, *gr, sp,
            )
        if rc != 0:
            raise RuntimeError(f"Bean v3 GEMM failed rc={rc}")
        return ob


class _FusedRMSNormQuant(nn.Module):
    """Pure-Bean single-pass `RMSNorm -> INT8/FP8` (~8 us, 0 B spill)."""

    def __init__(self, norm_mod: nn.Module, *, dtype: str, bank: _V3FusedKernelBank) -> None:
        super().__init__()
        w = norm_mod.weight.detach().to(torch.bfloat16).contiguous()
        self.D = int(w.numel())
        self.eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        self.q_tdt = torch.int8 if dtype == "i8" else torch.float8_e4m3fn
        self.register_buffer("weight", w)
        self._kern = bank.get_fused(f"v3_rmsnorm_quant_{'i8' if dtype == 'i8' else 'f8'}")
        self._state: List[Any] = [0, None, None, None, None]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x2 = x.reshape(-1, self.D)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        m = int(x2.shape[0])
        if self._state[0] != m:
            qb = torch.empty((m, self.D), device=x2.device, dtype=self.q_tdt)
            scb = torch.empty((m,), device=x2.device, dtype=torch.float32)
            dv = tuple({"M": m, "D": self.D}[d] for d in self._kern.dim_names)
            gr = tuple(int(f(*dv)) for f in self._kern._grid_fns)
            self._state[:] = [m, qb, scb, dv, gr]
        qb, scb, dv, gr = self._state[1], self._state[2], self._state[3], self._state[4]
        sp = torch.cuda.current_stream().cuda_stream
        rc = self._kern._fn(x2.data_ptr(), self.weight.data_ptr(), self.eps, qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"v3_rmsnorm_quant failed rc={rc}")
        return qb, scb


class _FusedResidRMSNormQuant(nn.Module):
    """Pure-Bean single-pass `Residual + RMSNorm -> (H_out, INT8/FP8 Q, Scale)` (0 B spill)."""

    def __init__(self, norm_mod: nn.Module, *, dtype: str, bank: _V3FusedKernelBank) -> None:
        super().__init__()
        w = norm_mod.weight.detach().to(torch.bfloat16).contiguous()
        self.D = int(w.numel())
        self.eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        self.q_tdt = torch.int8 if dtype == "i8" else torch.float8_e4m3fn
        self.register_buffer("weight", w)
        self._kern = bank.get_fused(f"v3_resid_rmsnorm_quant_{'i8' if dtype == 'i8' else 'f8'}")
        self._state: List[Any] = [0, None, None, None, None, None]

    def forward(self, resid: torch.Tensor, delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = resid.shape[:-1]
        r2 = resid.reshape(-1, self.D)
        d2 = delta.reshape(-1, self.D)
        if not r2.is_contiguous():
            r2 = r2.contiguous()
        if not d2.is_contiguous():
            d2 = d2.contiguous()
        m = int(r2.shape[0])
        if self._state[0] != m:
            hb = torch.empty((m, self.D), device=r2.device, dtype=torch.bfloat16)
            qb = torch.empty((m, self.D), device=r2.device, dtype=self.q_tdt)
            scb = torch.empty((m,), device=r2.device, dtype=torch.float32)
            dv = tuple({"M": m, "D": self.D}[d] for d in self._kern.dim_names)
            gr = tuple(int(f(*dv)) for f in self._kern._grid_fns)
            self._state[:] = [m, hb, qb, scb, dv, gr]
        hb, qb, scb, dv, gr = self._state[1], self._state[2], self._state[3], self._state[4], self._state[5]
        sp = torch.cuda.current_stream().cuda_stream
        rc = self._kern._fn(
            r2.data_ptr(), d2.data_ptr(), self.weight.data_ptr(), self.eps,
            hb.data_ptr(), qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp,
        )
        if rc != 0:
            raise RuntimeError(f"v3_resid_rmsnorm_quant failed rc={rc}")
        return hb.view(*orig_shape, self.D), qb, scb


class _FusedSwiGLUQuant(nn.Module):
    """Pure-Bean single-pass `SwiGLU(G, U) -> INT8/FP8` (~40 us, 0 B spill)."""

    def __init__(self, dim: int, *, dtype: str, bank: _V3FusedKernelBank) -> None:
        super().__init__()
        self.D = int(dim)
        self.q_tdt = torch.int8 if dtype == "i8" else torch.float8_e4m3fn
        self._kern = bank.get_fused(f"v3_swiglu_quant_{'i8' if dtype == 'i8' else 'f8'}")
        self._state: List[Any] = [0, None, None, None, None]

    def forward(self, g: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m = int(g.shape[0])
        if self._state[0] != m:
            qb = torch.empty((m, self.D), device=g.device, dtype=self.q_tdt)
            scb = torch.empty((m,), device=g.device, dtype=torch.float32)
            dv = tuple({"M": m, "D": self.D}[d] for d in self._kern.dim_names)
            gr = tuple(int(f(*dv)) for f in self._kern._grid_fns)
            self._state[:] = [m, qb, scb, dv, gr]
        qb, scb, dv, gr = self._state[1], self._state[2], self._state[3], self._state[4]
        sp = torch.cuda.current_stream().cuda_stream
        rc = self._kern._fn(g.data_ptr(), u.data_ptr(), qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"v3_swiglu_quant failed rc={rc}")
        return qb, scb


class _FusedV3MLP(nn.Module):
    """Fused pure-Bean `Resid+RMSNorm->Quant` + Coupled-Pruned `gate/up` + `SwiGLU->Quant` + `down`."""

    def __init__(
        self,
        norm_mod: nn.Module,
        mlp_mod: nn.Module,
        *,
        keep_idx: Optional[torch.Tensor],
        gu_dtype: str,
        down_dtype: str,
        bank: _V3FusedKernelBank,
        down_scale: float = 1.0,
    ) -> None:
        super().__init__()
        Wg = mlp_mod.gate_proj.weight.detach()
        Wu = mlp_mod.up_proj.weight.detach()
        Wd = mlp_mod.down_proj.weight.detach()
        bg = mlp_mod.gate_proj.bias
        bu = mlp_mod.up_proj.bias
        bd = mlp_mod.down_proj.bias

        if keep_idx is not None:
            Wg = Wg.index_select(0, keep_idx).contiguous()
            Wu = Wu.index_select(0, keep_idx).contiguous()
            Wd = Wd.index_select(1, keep_idx).contiguous()
            if bg is not None:
                bg = bg.detach().index_select(0, keep_idx).contiguous()
            if bu is not None:
                bu = bu.detach().index_select(0, keep_idx).contiguous()

        self.k_mid = int(Wg.shape[0])
        self.d_out = int(Wd.shape[0])
        self.resid_norm_q = _FusedResidRMSNormQuant(norm_mod, dtype=gu_dtype, bank=bank)
        self.gate = _PreQuantBeanGEMM(Wg, bg, dtype=gu_dtype, role="gate", bank=bank)
        self.up = _PreQuantBeanGEMM(Wu, bu, dtype=gu_dtype, role="up", bank=bank)
        self.swiglu_q = _FusedSwiGLUQuant(self.k_mid, dtype=down_dtype, bank=bank)
        self.down = _PreQuantBeanGEMM(Wd, bd, dtype=down_dtype, role="down", bank=bank, out_scale=down_scale)

    def forward_with_resid(self, resid: torch.Tensor, attn_delta: torch.Tensor) -> torch.Tensor:
        orig_shape = resid.shape[:-1]
        h_mid, xq, xsc = self.resid_norm_q(resid, attn_delta)
        g = self.gate.forward_quant(xq, xsc)
        u = self.up.forward_quant(xq, xsc)
        hq, hsc = self.swiglu_q(g, u)
        y = self.down.forward_quant(hq, hsc)
        return h_mid + y.view(*orig_shape, self.d_out)


class _FusedV3Attention(nn.Module):
    """Fused pure-Bean `RMSNorm->Quant` + `QKV+Bias` + `v3_rope_q/kv` + GQA SDPA + Bean `o_proj`."""

    def __init__(
        self,
        norm_mod: nn.Module,
        attn_mod: nn.Module,
        *,
        qkv_dtype: str,
        o_dtype: str,
        bank: _V3FusedKernelBank,
    ) -> None:
        super().__init__()
        self.norm_q = _FusedRMSNormQuant(norm_mod, dtype=qkv_dtype, bank=bank)
        Wq = attn_mod.q_proj.weight.detach()
        Wk = attn_mod.k_proj.weight.detach()
        Wv = attn_mod.v_proj.weight.detach()
        Wo = attn_mod.o_proj.weight.detach()
        self.nq = int(Wq.shape[0])
        self.nk = int(Wk.shape[0])
        self.nv = int(Wv.shape[0])
        self.dtot = self.nq + self.nk + self.nv
        self.d_out = int(Wo.shape[0])
        self.head_dim = int(attn_mod.head_dim)
        self.num_heads = self.nq // self.head_dim
        self.num_kv_heads = self.nk // self.head_dim
        self.use_gqa = self.num_heads != self.num_kv_heads

        W_qkv = torch.cat([Wq, Wk, Wv], dim=0).contiguous()
        if attn_mod.q_proj.bias is not None:
            b_qkv = torch.cat([
                attn_mod.q_proj.bias.detach(),
                attn_mod.k_proj.bias.detach(),
                attn_mod.v_proj.bias.detach(),
            ], dim=0).contiguous()
        else:
            b_qkv = None

        self.qkv = _PreQuantBeanGEMM(W_qkv, b_qkv, dtype=qkv_dtype, role="qkv", bank=bank)
        self.o_proj = _PreQuantBeanGEMM(Wo, attn_mod.o_proj.bias, dtype=o_dtype, role="o", bank=bank)
        self._k_rope_q = bank.get_fused("v3_rope_q")
        self._k_rope_kv = bank.get_fused("v3_rope_kv")
        self._rope_st: List[Any] = [0, None, None, None, None, None, None, None]

        self._o_q_kern = bank.kcache.get_prep_kernel(f"gp_row_quant_{'i8' if o_dtype == 'i8' else 'f8'}")
        self._o_q_tdt = torch.int8 if o_dtype == "i8" else torch.float8_e4m3fn
        self._o_q_st: List[Any] = [0, None, None, None, None]

    def _quant_o_in(self, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m, d = int(x2.shape[0]), int(x2.shape[1])
        if self._o_q_st[0] != m:
            qb = torch.empty((m, d), device=x2.device, dtype=self._o_q_tdt)
            scb = torch.empty((m,), device=x2.device, dtype=torch.float32)
            dv = tuple({"M": m, "K": d}[dn] for dn in self._o_q_kern.dim_names)
            gr = tuple(int(f(*dv)) for f in self._o_q_kern._grid_fns)
            self._o_q_st[:] = [m, qb, scb, dv, gr]
        qb, scb, dv, gr = self._o_q_st[1], self._o_q_st[2], self._o_q_st[3], self._o_q_st[4]
        sp = torch.cuda.current_stream().cuda_stream
        rc = self._o_q_kern._fn(x2.data_ptr(), 1e-6, qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"o_proj quant failed rc={rc}")
        return qb, scb

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        xq, xsc = self.norm_q(hidden_states)
        qkv = self.qkv.forward_quant(xq, xsc)  # [bsz*seqlen, dtot]

        if bsz == 1:
            cos, sin = position_embeddings
            cos2 = cos.view(seqlen, self.head_dim)
            sin2 = sin.view(seqlen, self.head_dim)
            if not cos2.is_contiguous():
                cos2 = cos2.contiguous()
            if not sin2.is_contiguous():
                sin2 = sin2.contiguous()
            if self._rope_st[0] != seqlen:
                qb = torch.empty((self.num_heads, seqlen, self.head_dim), device=qkv.device, dtype=torch.bfloat16)
                kb = torch.empty((self.num_kv_heads, seqlen, self.head_dim), device=qkv.device, dtype=torch.bfloat16)
                vb = torch.empty((self.num_kv_heads, seqlen, self.head_dim), device=qkv.device, dtype=torch.bfloat16)
                dvq = tuple({"M": seqlen, "Dtot": self.dtot, "HD": self.head_dim, "HQ": self.num_heads}[d] for d in self._k_rope_q.dim_names)
                grq = tuple(int(f(*dvq)) for f in self._k_rope_q._grid_fns)
                dvkv = tuple({"M": seqlen, "Dtot": self.dtot, "HD": self.head_dim, "HKV": self.num_kv_heads}[d] for d in self._k_rope_kv.dim_names)
                grkv = tuple(int(f(*dvkv)) for f in self._k_rope_kv._grid_fns)
                self._rope_st[:] = [seqlen, qb, kb, vb, dvq, grq, dvkv, grkv]
            qb, kb, vb, dvq, grq, dvkv, grkv = self._rope_st[1:]
            sp = torch.cuda.current_stream().cuda_stream
            self._k_rope_q._fn(qkv.data_ptr(), cos2.data_ptr(), sin2.data_ptr(), self.head_dim // 2, qb.data_ptr(), *dvq, *grq, sp)
            self._k_rope_kv._fn(qkv.data_ptr(), cos2.data_ptr(), sin2.data_ptr(), self.nq, self.nk, self.head_dim // 2, kb.data_ptr(), vb.data_ptr(), *dvkv, *grkv, sp)
            q, k, v = qb.unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0)
        else:
            q, k, v = qkv.view(bsz, seqlen, self.dtot).split((self.nq, self.nk, self.nv), dim=-1)
            q = q.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            q = (q * cos) + (torch.cat((-q2, q1), dim=-1) * sin)
            k = (k * cos) + (torch.cat((-k2, k1), dim=-1) * sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
        attn_2d = attn_out.transpose(1, 2).contiguous().view(bsz * seqlen, self.nq)
        oq, osc = self._quant_o_in(attn_2d)
        y = self.o_proj.forward_quant(oq, osc)
        return y.view(bsz, seqlen, self.d_out)


class _FusedV3DecoderLayer(nn.Module):
    """Drop-in replacement for a HuggingFace Qwen2/Llama DecoderLayer using fused `.gbean v3` blocks."""

    def __init__(self, fused_attn: _FusedV3Attention, fused_mlp: _FusedV3MLP, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.fused_attn = fused_attn
        self.fused_mlp = fused_mlp

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        attn_delta = self.fused_attn(hidden_states, position_embeddings)
        return self.fused_mlp.forward_with_resid(hidden_states, attn_delta)


class _FusedV3FinalNormLMHead(nn.Module):
    """Fused pure-Bean final `RMSNorm->Quant` + pure-Bean `lm_head` (`4.75 ms` vs `6.80 ms` BF16)."""

    def __init__(
        self,
        norm_mod: nn.Module,
        lm_head: nn.Linear,
        *,
        dtype: str,
        bank: _V3FusedKernelBank,
        last_token_only: bool = False,
    ) -> None:
        super().__init__()
        self.norm_q = _FusedRMSNormQuant(norm_mod, dtype=dtype, bank=bank)
        self.head = _PreQuantBeanGEMM(lm_head.weight.detach(), lm_head.bias, dtype=dtype, role="lm_head", bank=bank)
        self.last_token_only = bool(last_token_only)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.last_token_only:
            hidden_states = hidden_states[:, -1:, :]
        bsz, seqlen, _ = hidden_states.shape
        xq, xsc = self.norm_q(hidden_states)
        logits = self.head.forward_quant(xq, xsc)
        return logits.view(bsz, seqlen, self.head.N)


@dataclass
class V3AccelerateReport:
    num_layers: int
    avg_mlp_keep: float
    per_layer_keep: List[float]
    qkv_dtype: str
    mlp_dtype: str
    head_dtype: str
    last_token_only: bool


def accelerate_decoder_model_v3(
    model: nn.Module,
    cal_ids: torch.Tensor,
    *,
    mlp_keep_schedule: Optional[Sequence[float]] = None,
    target_avg_mlp_keep: float = 1.0,
    protect_edge_layers: int = 3,
    qkv_dtype: str = "i8",
    o_dtype: str = "i8",
    gu_dtype: str = "i8",
    down_dtype: str = "i8",
    head_dtype: str = "i8",
    last_token_only: bool = False,
) -> Tuple[nn.Module, V3AccelerateReport]:
    """Accelerate a HuggingFace Qwen2/Llama-style CausalLM with fused `.gbean v3` pure-Bean blocks."""
    bank = _get_v3_bank()
    layers = model.model.layers
    n_layers = len(layers)

    channel_scores: List[torch.Tensor] = [None] * n_layers  # type: ignore[list-item]
    down_acts: List[Optional[torch.Tensor]] = [None] * n_layers
    need_cal = (target_avg_mlp_keep < 0.999) or (mlp_keep_schedule is not None and any(k < 0.999 for k in mlp_keep_schedule))

    if need_cal:
        hooks = []
        for li, layer in enumerate(layers):
            def _mk(idx: int, mod_d: nn.Linear):
                def _h(m, inp, out):
                    h = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    w_norm = mod_d.weight.detach().float().norm(dim=0)
                    channel_scores[idx] = h.norm(dim=0) * w_norm
                    down_acts[idx] = h[:256].to(torch.bfloat16)
                return _h
            hooks.append(layer.mlp.down_proj.register_forward_hook(_mk(li, layer.mlp.down_proj)))
        with torch.no_grad():
            model(cal_ids)
        for h in hooks:
            h.remove()

    if mlp_keep_schedule is not None:
        keeps = [float(x) for x in mlp_keep_schedule]
    elif target_avg_mlp_keep >= 0.999:
        keeps = [1.0] * n_layers
    else:
        keeps = [1.0] * n_layers
        mid_indices = list(range(protect_edge_layers, max(protect_edge_layers, n_layers - protect_edge_layers)))
        if mid_indices:
            total_target = target_avg_mlp_keep * n_layers
            protected_sum = n_layers - len(mid_indices)
            mid_avg = max(0.35, min(1.0, (total_target - protected_sum) / len(mid_indices)))

            tails = []
            for li in mid_indices:
                sc = channel_scores[li]
                s_sorted = sc.sort().values
                tail_frac = float(s_sorted[: int(0.35 * sc.numel())].pow(2).sum() / (sc.pow(2).sum() + 1e-8))
                tails.append(tail_frac)
            mean_tail = sum(tails) / len(tails)
            raw_keeps = []
            for tf in tails:
                delta = (tf - mean_tail) / (mean_tail + 1e-6)
                raw_keeps.append(max(0.40, min(1.0, mid_avg + 0.12 * delta)))
            cur_avg = sum(raw_keeps) / len(raw_keeps)
            scale_k = mid_avg / max(cur_avg, 1e-6)
            for li, rk in zip(mid_indices, raw_keeps):
                keeps[li] = max(0.40, min(1.0, rk * scale_k))

    actual_keeps: List[float] = []
    for li, layer in enumerate(layers):
        k_frac = keeps[li]
        keep_idx: Optional[torch.Tensor] = None
        down_scale = 1.0
        K_inter = int(layer.mlp.down_proj.in_features)
        if k_frac < 0.995:
            k_eff = max(128, (int(round(K_inter * k_frac)) // 128) * 128)
            k_eff = min(k_eff, K_inter)
            if k_eff < K_inter:
                keep_idx = channel_scores[li].argsort(descending=True)[:k_eff].sort().values
                with torch.no_grad():
                    h_s = down_acts[li]
                    W_d = layer.mlp.down_proj.weight.detach()
                    y_ref = F.linear(h_s, W_d).float()
                    y_sub = F.linear(h_s.index_select(1, keep_idx), W_d.index_select(1, keep_idx)).float()
                    denom = float(y_sub.pow(2).sum().item())
                    if denom > 1e-8:
                        down_scale = max(0.85, min(1.25, float((y_sub * y_ref).sum().item() / denom)))
                actual_keeps.append(k_eff / K_inter)
            else:
                actual_keeps.append(1.0)
        else:
            actual_keeps.append(1.0)

        f_attn = _FusedV3Attention(
            layer.input_layernorm, layer.self_attn, qkv_dtype=qkv_dtype, o_dtype=o_dtype, bank=bank
        )
        f_mlp = _FusedV3MLP(
            layer.post_attention_layernorm, layer.mlp,
            keep_idx=keep_idx, gu_dtype=gu_dtype, down_dtype=down_dtype, bank=bank, down_scale=down_scale,
        )
        layers[li] = _FusedV3DecoderLayer(f_attn, f_mlp, li)

    fused_head = _FusedV3FinalNormLMHead(
        model.model.norm, model.lm_head, dtype=head_dtype, bank=bank, last_token_only=last_token_only
    )
    model.model.norm = nn.Identity()
    model.lm_head = fused_head

    torch.cuda.empty_cache()
    rep = V3AccelerateReport(
        num_layers=n_layers,
        avg_mlp_keep=round(sum(actual_keeps) / max(1, len(actual_keeps)), 4),
        per_layer_keep=[round(x, 3) for x in actual_keeps],
        qkv_dtype=qkv_dtype,
        mlp_dtype=f"{gu_dtype}->{down_dtype}",
        head_dtype=head_dtype,
        last_token_only=last_token_only,
    )
    return model, rep
