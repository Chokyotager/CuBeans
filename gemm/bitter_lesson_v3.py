"""Full Bitter-Lesson Core, Schedule, and 28-Layer Model Evolver (`gemm/bitter_lesson_v3.py`).

Zero human heuristics, zero clamped `mma_mode`, zero hardcoded schedules, zero hand-picked
`protect_edge_layers` rules, and zero modifications to upstream Bean:
  - **Stage 1 (Unrestricted Core & Schedule Evolution)**: Queries Bean v0.5.0's complete
    `derive_schedule_schema(tp, "cuda")` (15–17 knobs: SIMT `fma` vs `tc_mma`, `persistent` /
    `swizzle8` / `swizzle4` / `row`, `pipe_stages` 1..4, `split_k` 1..8, `skinny_gemv` 0/1,
    `epilogue_mode`, `tile_m/n/k`, `warps_m/n`) AND vendor backends (`cublas_bf16`,
    `cublaslt_f8`), evolving directly on cold-L2 GPU silicon.
  - **Stage 2 (Unrestricted Model-Level 2D Pareto Evolution)**: Evolves per-layer genomes
    `(attn_prec, mlp_prec, mlp_keep_including_skip)` + `head_prec` from uniform random
    initialization directly against `(real_gpu_ms, cal_kl_div)` in a 16-niche 2D MAP-Elites
    archive — letting evolution discover layer sensitivity, mixed-core/mixed-precision
    placement, and redundant MLPs completely on its own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path
from gemm.accelerate_v3 import (
    _FusedResidRMSNormQuant,
    _FusedRMSNormQuant,
    _FusedSwiGLUQuant,
    _get_v3_bank,
)
from gemm.gp_bean import _quant_fp8_row, _quant_i8_row, synthesize_bean_stage_source


def _bms_cold(fns: Sequence[Callable[[], Any]], warmup: int = 2, iters: int = 10) -> float:
    n = len(fns)
    with torch.no_grad():
        for i in range(warmup * n):
            fns[i % n]()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for i in range(iters * n):
            fns[i % n]()
        e.record()
        torch.cuda.synchronize()
    return s.elapsed_time(e) / (iters * n)


@dataclass
class EvolvedCoreKernel:
    role: str
    dtype: str               # "i8" | "f8e4m3" | "bf16"
    backend: str             # "bean" | "cublas" | "cublaslt"
    mma_mode: str            # "tc_mma" | "fma" | "vendor"
    cta_order: str
    tile_shape: Tuple[int, int, int]
    cold_ms: float
    speedup_vs_bf16: float
    q_vec: Optional[List[int]]
    sdict: Dict[str, Any]
    kernel: Any = None       # compiled BeanJITKernel when backend == "bean"


def _make_gemm_source(op_name: str, dtype: str, with_bias: bool) -> str:
    if not with_bias:
        return synthesize_bean_stage_source(op_name, dtype, with_scale=True, static_a_scale=False)
    if dtype == "i8":
        return (
            f"bean {op_name}(A: i8[M, K], B: i8[N, K], ScaleA: f32[M], ScaleB: f32[N], Bias: bf16[N], out_scale: f32) -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(A[m, :], B[n, :]^T)\n"
            f"      C[m, n] := bf16(f32(acc) * ScaleA[m] * ScaleB[n] * out_scale + f32(Bias[n]))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    if dtype == "f8e4m3":
        return (
            f"bean {op_name}(A: f8e4m3[M, K], B: f8e4m3[N, K], ScaleA: f32[M], ScaleB: f32[N], Bias: bf16[N], out_scale: f32) -> (C: bf16[M, N]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par n in 0..N {{\n"
            f"      let acc = contract(A[m, :], B[n, :]^T)\n"
            f"      C[m, n] := bf16(acc * ScaleA[m] * ScaleB[n] * out_scale + f32(Bias[n]))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
    return (
        f"bean {op_name}(A: bf16[M, K], B: bf16[N, K], Bias: bf16[N], out_scale: f32) -> (C: bf16[M, N]) {{\n"
        f"  par m in 0..M {{\n"
        f"    par n in 0..N {{\n"
        f"      C[m, n] := bf16(contract(A[m, :], B[n, :]^T) * out_scale + f32(Bias[n]))\n"
        f"    }}\n"
        f"  }}\n"
        f"}}\n"
    )


def evolve_unrestricted_core_kernel(
    role: str,
    M: int,
    N: int,
    K: int,
    dtype: str,
    *,
    with_bias: bool = False,
    budget: int = 24,
    seed: int = 20261223,
    work_dir: Optional[Path] = None,
) -> EvolvedCoreKernel:
    """Evolve over Bean's COMPLETE `derive_schedule_schema()` space (`fma` SIMT vs `tc_mma`,
    `persistent`/`swizzle8`/`row`, `pipe_stages=1..4`, `split_k=1..8`, `skinny_gemv=0/1`, etc.)
    + vendor baselines under honest COLD-L2 timing. Zero artificial clamps outside verification!"""
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    det_h = int(hashlib.sha1(f"{role}:{M}:{N}:{K}:{dtype}:{with_bias}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed ^ det_h)
    wdir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="cubeans_bl_core_"))
    wdir.mkdir(parents=True, exist_ok=True)

    # Rotate across enough copies to exceed the 64 MB L2 cache (cold-L2 streaming!)
    bytes_per_w = N * K * (2 if dtype == "bf16" else 1)
    copies = max(2, min(10, int((96 * 1024 * 1024) // max(bytes_per_w, 1)) + 1))

    A_bf = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
    Ws_bf = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25 for _ in range(copies)]
    bias_bf = (torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05) if with_bias else None

    # Reference BF16 cuBLAS baseline (cold-L2)
    t_bf16 = _bms_cold([lambda _w=w: F.linear(A_bf, _w, bias_bf) for w in Ws_bf])

    # Vendor baseline competitor for this dtype (evolution picks whichever system actually wins!)
    best = EvolvedCoreKernel(
        role=role, dtype=dtype, backend="cublas", mma_mode="vendor", cta_order="vendor",
        tile_shape=(0, 0, 0), cold_ms=t_bf16, speedup_vs_bf16=1.0, q_vec=None, sdict={}, kernel=None,
    )

    if dtype == "f8e4m3" and M >= 16 and M % 16 == 0 and N % 16 == 0 and K % 16 == 0:
        Aq8, As8 = _quant_fp8_row(A_bf)
        As8c = As8.unsqueeze(1)
        Wq8s = [_quant_fp8_row(w) for w in Ws_bf]
        Wq8Ts = [(wq.t(), ws.unsqueeze(0)) for wq, ws in Wq8s]
        if with_bias:
            t_lt = _bms_cold([lambda _wt=wt, _ws=ws: torch._scaled_mm(Aq8, _wt, scale_a=As8c, scale_b=_ws, out_dtype=torch.bfloat16) + bias_bf for wt, ws in Wq8Ts])
        else:
            t_lt = _bms_cold([lambda _wt=wt, _ws=ws: torch._scaled_mm(Aq8, _wt, scale_a=As8c, scale_b=_ws, out_dtype=torch.bfloat16) for wt, ws in Wq8Ts])
        best = EvolvedCoreKernel(
            role=role, dtype=dtype, backend="cublaslt", mma_mode="vendor", cta_order="vendor",
            tile_shape=(0, 0, 0), cold_ms=t_lt, speedup_vs_bf16=round(t_bf16 / t_lt, 3), q_vec=None, sdict={}, kernel=None,
        )
    elif dtype == "i8":
        Aqi, Asi = _quant_i8_row(A_bf)
        Wqis = [_quant_i8_row(w) for w in Ws_bf]
        # Start worst-case so any valid Bean i8 kernel beats infinity
        best = EvolvedCoreKernel(
            role=role, dtype=dtype, backend="cublas", mma_mode="vendor", cta_order="vendor",
            tile_shape=(0, 0, 0), cold_ms=t_bf16 * 10.0, speedup_vs_bf16=0.1, q_vec=None, sdict={}, kernel=None,
        )

    # Derive COMPLETE unrestricted Bean schedule schema for this op
    op_name = f"bl_{role}_{dtype}_{'b' if with_bias else 'nb'}"
    src = _make_gemm_source(op_name, dtype, with_bias)
    sp = wdir / f"{op_name}.bean"
    sp.write_text(src, encoding="utf-8")
    tp = typecheck_program(parse_bean_source(src))
    schema = derive_schedule_schema(tp, "cuda")
    knobs = schema.knobs

    def _rand_q() -> List[int]:
        return [rng.randrange(k.limit) for k in knobs]

    def _mut_q(parent: List[int]) -> List[int]:
        q = list(parent)
        for idx in rng.sample(range(len(knobs)), rng.randint(1, 3)):
            q[idx] = rng.randrange(knobs[idx].limit)
        return q

    def _cross_q(a: List[int], b: List[int]) -> List[int]:
        return [a[i] if rng.random() < 0.5 else b[i] for i in range(len(knobs))]

    # Prepare evaluation buffers once
    out_buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref0 = F.linear(A_bf, Ws_bf[0], bias_bf).float()

    elites: List[Tuple[float, List[int]]] = []
    seen = set()
    tried = 0
    attempts = 0

    # Pure uniform random init + evolutionary crossover/mutation over ALL Bean knobs (incl. fma/tc_mma/persistent/swizzle8!)
    while tried < budget and attempts < budget * 5:
        attempts += 1
        if tried == 0:
            q = list(schema.default_vector())
        elif tried < max(10, budget // 2) or not elites:
            q = _rand_q()
        else:
            elites.sort(key=lambda x: x[0])
            top_k = elites[: max(2, min(5, len(elites)))]
            if len(top_k) >= 2 and rng.random() < 0.45:
                p1, p2 = rng.sample(top_k, 2)
                q = _mut_q(_cross_q(p1[1], p2[1]))
            elif rng.random() < 0.85:
                q = _mut_q(rng.choice(top_k)[1])
            else:
                q = _rand_q()

        qt = tuple(q)
        if qt in seen:
            continue
        seen.add(qt)
        sdict = schema.unpack(q)

        # Compile with Bean v0.5.0 directly via q_vec (zero human schedule clamps!)
        try:
            kern = compile_kernel(
                sp, dtype="native", q_vec=q, fp_contract="fast_math", require_zero_spill=False
            )
        except Exception:
            continue
        if kern is None:
            continue

        dv = tuple({"M": M, "N": N, "K": K}[d] for d in kern.dim_names)
        gr = tuple(int(f(*dv)) for f in kern._grid_fns)

        def _make_call(idx_w: int, _k=kern, _dv=dv, _gr=gr):
            if dtype == "f8e4m3":
                wq, ws = Wq8s[idx_w]
                if with_bias:
                    return lambda: _k._fn(Aq8.data_ptr(), wq.data_ptr(), As8.data_ptr(), ws.data_ptr(), bias_bf.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
                return lambda: _k._fn(Aq8.data_ptr(), wq.data_ptr(), As8.data_ptr(), ws.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
            if dtype == "i8":
                wq, ws = Wqis[idx_w]
                if with_bias:
                    return lambda: _k._fn(Aqi.data_ptr(), wq.data_ptr(), Asi.data_ptr(), ws.data_ptr(), bias_bf.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
                return lambda: _k._fn(Aqi.data_ptr(), wq.data_ptr(), Asi.data_ptr(), ws.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
            w = Ws_bf[idx_w]
            if with_bias:
                return lambda: _k._fn(A_bf.data_ptr(), w.data_ptr(), bias_bf.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)
            return lambda: _k._fn(A_bf.data_ptr(), w.data_ptr(), 1.0, out_buf.data_ptr(), *_dv, *_gr, torch.cuda.current_stream().cuda_stream)

        calls = [_make_call(i) for i in range(copies)]
        try:
            # Verify numerical finiteness & sanity on copy 0 before timing!
            calls[0]()
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out_buf).all().item()):
                continue
            rel_err = float((out_buf.float() - ref0).norm() / (ref0.norm() + 1e-6))
            if not math.isfinite(rel_err) or rel_err > 0.35:
                continue
            t_ms = _bms_cold(calls, warmup=2, iters=10)
        except Exception:
            continue

        tried += 1
        elites.append((t_ms, q))
        if t_ms < best.cold_ms:
            tm = int(sdict.get("p0.tile_m", 0))
            tn = int(sdict.get("p1.tile_n", 0))
            tk = int(sdict.get("c0.tile_k", 0))
            best = EvolvedCoreKernel(
                role=role,
                dtype=dtype,
                backend="bean",
                mma_mode=str(sdict.get("c0.mma_mode", "unknown")),
                cta_order=str(sdict.get("p0.cta_order", "unknown")),
                tile_shape=(tm, tn, tk),
                cold_ms=round(t_ms, 4),
                speedup_vs_bf16=round(t_bf16 / t_ms, 3),
                q_vec=list(q),
                sdict=dict(sdict),
                kernel=kern,
            )

    del A_bf, Ws_bf, out_buf, ref0
    torch.cuda.empty_cache()
    return best


class _FlexibleEvolvedGEMM(nn.Module):
    """Runtime-switchable GEMM backed by Stage-1 evolved `(backend, core, schedule)` champions."""

    def __init__(
        self,
        W: torch.Tensor,
        bias: Optional[torch.Tensor],
        champions: Dict[str, EvolvedCoreKernel],
    ) -> None:
        super().__init__()
        self.N, self.K = int(W.shape[0]), int(W.shape[1])
        self.champions = champions
        self.register_buffer("W_bf16", W.detach().to(torch.bfloat16).contiguous())
        Wq_i8, Wsc_i8 = _quant_i8_row(self.W_bf16)
        Wq_f8, Wsc_f8 = _quant_fp8_row(self.W_bf16)
        self.register_buffer("Wq_i8", Wq_i8)
        self.register_buffer("Wsc_i8", Wsc_i8)
        self.register_buffer("Wq_f8", Wq_f8)
        self.register_buffer("Wsc_f8", Wsc_f8)
        self._Wq_f8_T = self.Wq_f8.t()
        self._Wsc_f8_r = self.Wsc_f8.unsqueeze(0)
        self.bias_buf = bias.detach().to(torch.bfloat16).contiguous() if bias is not None else None
        self._out_st: Dict[Tuple[str, int, int, int], Tuple[torch.Tensor, Tuple[int, ...], Tuple[int, ...]]] = {}

    def run_slice(
        self,
        prec: str,
        x_raw: Optional[torch.Tensor],
        xq: Optional[torch.Tensor],
        xsc: Optional[torch.Tensor],
        *,
        n_eff: Optional[int] = None,
        k_eff: Optional[int] = None,
        w_override: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        N = self.N if n_eff is None else int(n_eff)
        K = self.K if k_eff is None else int(k_eff)
        ch = self.champions[prec]

        if prec == "bf16" and ch.backend == "cublas":
            W = self.W_bf16 if w_override is None else w_override[0]
            if W.shape[0] != N:
                W = W[:N]
            b = None if self.bias_buf is None else self.bias_buf[:N]
            return F.linear(x_raw, W, b)

        if prec == "f8e4m3" and ch.backend == "cublaslt":
            if w_override is None:
                wt = self._Wq_f8_T if N == self.N else self.Wq_f8[:N].t()
                ws = self._Wsc_f8_r if N == self.N else self.Wsc_f8[:N].unsqueeze(0)
            else:
                wt = w_override[0].t()
                ws = w_override[1].unsqueeze(0)
            y = torch._scaled_mm(xq, wt, scale_a=xsc.unsqueeze(1), scale_b=ws, out_dtype=torch.bfloat16)
            return y if self.bias_buf is None else (y + self.bias_buf[:N])

        # Pure evolved Bean kernel path (SIMT `fma` OR `tc_mma`, any CTA order/tile/pipe!)
        kern = ch.kernel
        in_t = x_raw if prec == "bf16" else xq
        m = int(in_t.shape[0])
        key = (prec, m, N, K)
        cached = self._out_st.get(key)
        if cached is None:
            # Evict stale shapes to keep VRAM strictly O(1) across 300+ mutations!
            self._out_st.clear()
            ob = torch.empty((m, N), device=in_t.device, dtype=torch.bfloat16)
            dv = tuple({"M": m, "N": N, "K": K}[d] for d in kern.dim_names)
            gr = tuple(int(f(*dv)) for f in kern._grid_fns)
            cached = (ob, dv, gr)
            self._out_st[key] = cached
        ob, dv, gr = cached
        sp = torch.cuda.current_stream().cuda_stream

        if prec == "bf16":
            W = self.W_bf16 if w_override is None else w_override[0]
            if self.bias_buf is not None:
                rc = kern._fn(x_raw.data_ptr(), W.data_ptr(), self.bias_buf.data_ptr(), 1.0, ob.data_ptr(), *dv, *gr, sp)
            else:
                rc = kern._fn(x_raw.data_ptr(), W.data_ptr(), 1.0, ob.data_ptr(), *dv, *gr, sp)
        else:
            if w_override is None:
                wq = self.Wq_i8 if prec == "i8" else self.Wq_f8
                ws = self.Wsc_i8 if prec == "i8" else self.Wsc_f8
            else:
                wq, ws = w_override
            if self.bias_buf is not None:
                rc = kern._fn(xq.data_ptr(), wq.data_ptr(), xsc.data_ptr(), ws.data_ptr(), self.bias_buf.data_ptr(), 1.0, ob.data_ptr(), *dv, *gr, sp)
            else:
                rc = kern._fn(xq.data_ptr(), wq.data_ptr(), xsc.data_ptr(), ws.data_ptr(), 1.0, ob.data_ptr(), *dv, *gr, sp)
        if rc != 0:
            raise RuntimeError(f"Evolved Bean kernel {kern.kernel_name} failed rc={rc}")
        return ob


class _BitterDecoderLayer(nn.Module):
    """Live-reconfigurable DecoderLayer for zero-heuristic 28-layer Bitter-Lesson evolution."""

    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        champions: Dict[str, Dict[str, EvolvedCoreKernel]],
        perm_idx: torch.Tensor,
        bank: Any,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        # Active gene (mutated live during evolution with zero copy!)
        self.attn_prec: str = "i8"
        self.attn_skip: bool = False
        self.mlp_prec: str = "i8"
        self.mlp_keep: float = 1.0  # 0.0 == full MLP skip!

        # Norm + quantizers (all 3 precisions ready)
        self.in_norm_bf16 = layer.input_layernorm
        self.in_norm_i8 = _FusedRMSNormQuant(layer.input_layernorm, dtype="i8", bank=bank)
        self.in_norm_f8 = _FusedRMSNormQuant(layer.input_layernorm, dtype="f8e4m3", bank=bank)

        self.post_norm_bf16 = layer.post_attention_layernorm
        self.post_resid_i8 = _FusedResidRMSNormQuant(layer.post_attention_layernorm, dtype="i8", bank=bank)
        self.post_resid_f8 = _FusedResidRMSNormQuant(layer.post_attention_layernorm, dtype="f8e4m3", bank=bank)

        # Attention QKV + O
        attn = layer.self_attn
        Wq, Wk, Wv, Wo = (
            attn.q_proj.weight.detach(),
            attn.k_proj.weight.detach(),
            attn.v_proj.weight.detach(),
            attn.o_proj.weight.detach(),
        )
        self.nq, self.nk, self.nv = int(Wq.shape[0]), int(Wk.shape[0]), int(Wv.shape[0])
        self.dtot = self.nq + self.nk + self.nv
        self.d_model = int(Wo.shape[0])
        self.head_dim = int(attn.head_dim)
        self.num_heads = self.nq // self.head_dim
        self.num_kv_heads = self.nk // self.head_dim
        self.use_gqa = self.num_heads != self.num_kv_heads

        W_qkv = torch.cat([Wq, Wk, Wv], dim=0).contiguous()
        b_qkv = (
            torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0).contiguous()
            if attn.q_proj.bias is not None
            else None
        )
        self.qkv = _FlexibleEvolvedGEMM(W_qkv, b_qkv, champions["qkv"])
        self.o_proj = _FlexibleEvolvedGEMM(Wo, attn.o_proj.bias, champions["o"])

        self._k_rope_q = bank.get_fused("v3_rope_q")
        self._k_rope_kv = bank.get_fused("v3_rope_kv")
        self._rope_st: List[Any] = [0, None, None, None, None, None, None, None]
        self._oq_i8 = bank.kcache.get_prep_kernel("gp_row_quant_i8")
        self._oq_f8 = bank.kcache.get_prep_kernel("gp_row_quant_f8")
        self._oq_st: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], Tuple[int, ...]]] = {}

        # Pre-permuted MLP weights (descending salience order: ANY top-k keep is a contiguous prefix!)
        mlp = layer.mlp
        Wg = mlp.gate_proj.weight.detach().index_select(0, perm_idx).contiguous()
        Wu = mlp.up_proj.weight.detach().index_select(0, perm_idx).contiguous()
        Wd = mlp.down_proj.weight.detach().index_select(1, perm_idx).contiguous()
        self.k_inter = int(Wg.shape[0])
        self.gate = _FlexibleEvolvedGEMM(Wg, None, champions["gate"])
        self.up = _FlexibleEvolvedGEMM(Wu, None, champions["gate"])
        self.down = _FlexibleEvolvedGEMM(Wd, None, champions["down"])
        self._down_slices: Dict[Tuple[str, int], Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
        self._swiglu_i8: Dict[int, _FusedSwiGLUQuant] = {}
        self._swiglu_f8: Dict[int, _FusedSwiGLUQuant] = {}
        self._bank = bank

    def _get_down_slice(self, prec: str, k_eff: int) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        if k_eff == self.k_inter:
            return None
        key = (prec, k_eff)
        if key not in self._down_slices:
            # Keep at most 1 active sliced weight per layer to stay lean on 16 GB GPUs
            self._down_slices.clear()
            w_sub = self.down.W_bf16[:, :k_eff].contiguous()
            if prec == "bf16":
                self._down_slices[key] = (w_sub, None)
            elif prec == "i8":
                self._down_slices[key] = _quant_i8_row(w_sub)
            else:
                self._down_slices[key] = _quant_fp8_row(w_sub)
        return self._down_slices[key]

    def _quant_o(self, x2: torch.Tensor, prec: str) -> Tuple[torch.Tensor, torch.Tensor]:
        m, d = int(x2.shape[0]), int(x2.shape[1])
        key = (prec, m)
        kern = self._oq_i8 if prec == "i8" else self._oq_f8
        if key not in self._oq_st:
            tdt = torch.int8 if prec == "i8" else torch.float8_e4m3fn
            qb = torch.empty((m, d), device=x2.device, dtype=tdt)
            scb = torch.empty((m,), device=x2.device, dtype=torch.float32)
            dv = tuple({"M": m, "K": d}[dn] for dn in kern.dim_names)
            gr = tuple(int(f(*dv)) for f in kern._grid_fns)
            self._oq_st[key] = (qb, scb, dv, gr)
        qb, scb, dv, gr = self._oq_st[key]
        sp = torch.cuda.current_stream().cuda_stream
        kern._fn(x2.data_ptr(), 1e-6, qb.data_ptr(), scb.data_ptr(), *dv, *gr, sp)
        return qb, scb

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
        bsz, seqlen, _ = hidden_states.shape
        if self.attn_skip:
            attn_delta = None
        else:
            ap = self.attn_prec
            if ap == "bf16":
                xn = self.in_norm_bf16(hidden_states).reshape(-1, self.d_model).contiguous()
                qkv = self.qkv.run_slice("bf16", xn, None, None)
            elif ap == "i8":
                xq, xsc = self.in_norm_i8(hidden_states)
                qkv = self.qkv.run_slice("i8", None, xq, xsc)
            else:
                xq, xsc = self.in_norm_f8(hidden_states)
                qkv = self.qkv.run_slice("f8e4m3", None, xq, xsc)

            cos, sin = position_embeddings
            cos2 = cos.view(seqlen, self.head_dim).contiguous()
            sin2 = sin.view(seqlen, self.head_dim).contiguous()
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
            attn_out = F.scaled_dot_product_attention(qb.unsqueeze(0), kb.unsqueeze(0), vb.unsqueeze(0), is_causal=True, enable_gqa=self.use_gqa)
            attn_2d = attn_out.transpose(1, 2).contiguous().view(bsz * seqlen, self.nq)
            if ap == "bf16":
                o_out = self.o_proj.run_slice("bf16", attn_2d, None, None)
            else:
                oq, osc = self._quant_o(attn_2d, ap)
                o_out = self.o_proj.run_slice(ap, None, oq, osc)
            attn_delta = o_out.view(bsz, seqlen, self.d_model)

        # MLP stage (with full-skip option `mlp_keep <= 0.0`!)
        if self.mlp_keep <= 0.0:
            return hidden_states if attn_delta is None else (hidden_states + attn_delta)

        k_eff = self.k_inter if self.mlp_keep >= 0.995 else max(64, (int(round(self.k_inter * self.mlp_keep)) // 64) * 64)
        k_eff = min(k_eff, self.k_inter)
        mp = self.mlp_prec
        if mp == "bf16":
            h_mid = hidden_states if attn_delta is None else (hidden_states + attn_delta)
            xn_m = self.post_norm_bf16(h_mid).reshape(-1, self.d_model).contiguous()
            g = self.gate.run_slice("bf16", xn_m, None, None, n_eff=k_eff)
            u = self.up.run_slice("bf16", xn_m, None, None, n_eff=k_eff)
            act = (F.silu(g) * u).contiguous()
            y_m = self.down.run_slice("bf16", act, None, None, k_eff=k_eff, w_override=self._get_down_slice("bf16", k_eff))
        else:
            if attn_delta is None:
                h_mid = hidden_states
                if mp == "i8":
                    xq_m, xsc_m = self.in_norm_i8(h_mid)
                else:
                    xq_m, xsc_m = self.in_norm_f8(h_mid)
            elif mp == "i8":
                h_mid, xq_m, xsc_m = self.post_resid_i8(hidden_states, attn_delta)
            else:
                h_mid, xq_m, xsc_m = self.post_resid_f8(hidden_states, attn_delta)
            if mp == "i8":
                if k_eff not in self._swiglu_i8:
                    self._swiglu_i8.clear()
                    self._swiglu_i8[k_eff] = _FusedSwiGLUQuant(k_eff, dtype="i8", bank=self._bank)
                sw_q = self._swiglu_i8[k_eff]
            else:
                if k_eff not in self._swiglu_f8:
                    self._swiglu_f8.clear()
                    self._swiglu_f8[k_eff] = _FusedSwiGLUQuant(k_eff, dtype="f8e4m3", bank=self._bank)
                sw_q = self._swiglu_f8[k_eff]
            g = self.gate.run_slice(mp, None, xq_m, xsc_m, n_eff=k_eff)
            u = self.up.run_slice(mp, None, xq_m, xsc_m, n_eff=k_eff)
            hq, hsc = sw_q(g, u)
            y_m = self.down.run_slice(mp, None, hq, hsc, k_eff=k_eff, w_override=self._get_down_slice(mp, k_eff))

        return h_mid + y_m.view(bsz, seqlen, self.d_model)


class _BitterFinalHead(nn.Module):
    def __init__(self, norm_mod: nn.Module, lm_head: nn.Linear, champions: Dict[str, EvolvedCoreKernel], bank: Any) -> None:
        super().__init__()
        self.head_prec: str = "i8"
        self.last_token_only: bool = False
        self.norm_bf16 = norm_mod
        self.norm_i8 = _FusedRMSNormQuant(norm_mod, dtype="i8", bank=bank)
        self.norm_f8 = _FusedRMSNormQuant(norm_mod, dtype="f8e4m3", bank=bank)
        self.head = _FlexibleEvolvedGEMM(lm_head.weight.detach(), lm_head.bias, champions)
        self.d_model = int(lm_head.in_features)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.last_token_only:
            hidden_states = hidden_states[:, -1:, :]
        bsz, seqlen, _ = hidden_states.shape
        hp = self.head_prec
        if hp == "bf16":
            xn = self.norm_bf16(hidden_states).reshape(-1, self.d_model).contiguous()
            y = self.head.run_slice("bf16", xn, None, None)
        elif hp == "i8":
            xq, xsc = self.norm_i8(hidden_states)
            y = self.head.run_slice("i8", None, xq, xsc)
        else:
            xq, xsc = self.norm_f8(hidden_states)
            y = self.head.run_slice("f8e4m3", None, xq, xsc)
        return y.view(bsz, seqlen, self.head.N)


@dataclass
class BitterModelParetoPoint:
    latency_ms: float
    cal_kl: float
    avg_mlp_keep: float
    skipped_mlps: int
    prec_counts: Dict[str, int]
    genome: Dict[str, Any]


@dataclass
class BitterModelEvolutionResult:
    evolved_cores: Dict[str, Dict[str, Dict[str, Any]]]
    pareto_front: List[BitterModelParetoPoint]
    evaluated_models: int
    wall_s: float


def evolve_model_bitter_lesson(
    model: nn.Module,
    cal_ids: torch.Tensor,
    *,
    kernel_budget: int = 20,
    model_budget: int = 180,
    seed: int = 20261223,
    work_dir: Optional[Path] = None,
) -> Tuple[nn.Module, BitterModelEvolutionResult]:
    """Full Bitter-Lesson two-stage evolution:
      1. Unrestricted core & schedule evolution (`fma` SIMT vs `tc_mma`, `persistent`/`swizzle8`/etc.
         vs cuBLAS/cuBLASLt) per role under cold-L2 timing.
      2. Unrestricted 28-layer model-level 2D Pareto evolution over per-layer `(attn_prec, mlp_prec,
         mlp_keep_including_skip)` + `head_prec` directly optimizing `(gpu_ms, cal_kl)`.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    layers = model.model.layers
    n_layers = len(layers)
    M = int(cal_ids.numel())
    L0 = layers[0]
    D = int(L0.self_attn.o_proj.in_features)
    QKV_N = int(L0.self_attn.q_proj.out_features + L0.self_attn.k_proj.out_features + L0.self_attn.v_proj.out_features)
    INTER = int(L0.mlp.gate_proj.out_features)
    VOCAB = int(model.lm_head.out_features)
    has_qkv_bias = L0.self_attn.q_proj.bias is not None

    # 1. Capture exact BF16 reference logits + per-layer MLP channel salience on cal_ids
    channel_perms: List[torch.Tensor] = [None] * n_layers  # type: ignore[list-item]
    hooks = []
    for li, layer in enumerate(layers):
        def _mk(idx: int, mod_d: nn.Linear):
            def _h(m, inp, out):
                h = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sc = h.norm(dim=0) * mod_d.weight.detach().float().norm(dim=0)
                channel_perms[idx] = sc.argsort(descending=True)
            return _h
        hooks.append(layer.mlp.down_proj.register_forward_hook(_mk(li, layer.mlp.down_proj)))
    with torch.no_grad():
        # Store compact BF16 log-probs on 256 strided calibration tokens (~75 MB instead of 1.8 GB!)
        ref_full = model(cal_ids).logits[0, :-1, :]
        step_t = max(1, int(ref_full.shape[0]) // 256)
        eval_idx = torch.arange(0, int(ref_full.shape[0]), step_t, device=ref_full.device)[:256]
        ref_lp_sub = F.log_softmax(ref_full.index_select(0, eval_idx).float(), dim=-1).to(torch.bfloat16)
        del ref_full
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()

    # 2. STAGE 1: Unrestricted core & schedule evolution per role (ZERO human schedule picks!)
    role_specs = [
        ("qkv", M, QKV_N, D, has_qkv_bias),
        ("o", M, D, D, False),
        ("gate", M, INTER, D, False),
        ("down", M, D, INTER, False),
        ("lm_head", M, VOCAB, D, False),
    ]
    champions: Dict[str, Dict[str, EvolvedCoreKernel]] = {}
    core_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for role, m_r, n_r, k_r, wb in role_specs:
        champions[role] = {}
        core_summary[role] = {}
        for dt in ("i8", "f8e4m3", "bf16"):
            ch = evolve_unrestricted_core_kernel(
                role, m_r, n_r, k_r, dt, with_bias=wb, budget=kernel_budget, seed=seed, work_dir=work_dir
            )
            champions[role][dt] = ch
            core_summary[role][dt] = {
                "backend": ch.backend,
                "mma_mode": ch.mma_mode,
                "cta_order": ch.cta_order,
                "tile": list(ch.tile_shape),
                "cold_ms": ch.cold_ms,
                "speedup_vs_bf16": ch.speedup_vs_bf16,
            }

    # 3. Wrap model in live-reconfigurable Bitter-Lesson layers
    bank = _get_v3_bank()
    bl_layers: List[_BitterDecoderLayer] = []
    for li, layer in enumerate(layers):
        bl = _BitterDecoderLayer(layer, li, champions, channel_perms[li], bank)
        layers[li] = bl
        bl_layers.append(bl)
    bl_head = _BitterFinalHead(model.model.norm, model.lm_head, champions["lm_head"], bank)
    model.model.norm = nn.Identity()
    model.lm_head = bl_head
    torch.cuda.empty_cache()

    # 4. STAGE 2: Unrestricted 28-layer 2D MAP-Elites evolution (ZERO heuristics — attn_skip & continuous mlp_keep unlocked!)
    precs = ("i8", "f8e4m3", "bf16")

    def _apply_genome(g: Dict[str, Any]) -> None:
        for li, bl in enumerate(bl_layers):
            bl.attn_prec = g["attn_prec"][li]
            bl.attn_skip = bool(g["attn_skip"][li])
            bl.mlp_prec = g["mlp_prec"][li]
            bl.mlp_keep = float(g["mlp_keep"][li])
        bl_head.head_prec = g["head_prec"]

    def _rand_keep() -> float:
        r = rng.random()
        if r < 0.10:
            return 0.0
        if r < 0.35:
            return 1.0
        return round(rng.uniform(0.15, 0.98), 3)

    def _rand_genome() -> Dict[str, Any]:
        mode = rng.random()
        if mode < 0.30:
            p_base = rng.choice(precs)
            k_base = _rand_keep()
            return {
                "attn_prec": [p_base if rng.random() < 0.7 else rng.choice(precs) for _ in range(n_layers)],
                "attn_skip": [rng.random() < 0.06 for _ in range(n_layers)],
                "mlp_prec": [p_base if rng.random() < 0.7 else rng.choice(precs) for _ in range(n_layers)],
                "mlp_keep": [k_base if rng.random() < 0.5 else _rand_keep() for _ in range(n_layers)],
                "head_prec": rng.choice(precs),
            }
        return {
            "attn_prec": [rng.choice(precs) for _ in range(n_layers)],
            "attn_skip": [rng.random() < 0.08 for _ in range(n_layers)],
            "mlp_prec": [rng.choice(precs) for _ in range(n_layers)],
            "mlp_keep": [_rand_keep() for _ in range(n_layers)],
            "head_prec": rng.choice(precs),
        }

    def _mutate_genome(g: Dict[str, Any]) -> Dict[str, Any]:
        c = {
            "attn_prec": list(g["attn_prec"]),
            "attn_skip": list(g["attn_skip"]),
            "mlp_prec": list(g["mlp_prec"]),
            "mlp_keep": list(g["mlp_keep"]),
            "head_prec": g["head_prec"],
        }
        n_mut = rng.choice([1, 2, 3, 4])
        for _ in range(n_mut):
            which = rng.randrange(5)
            li = rng.randrange(n_layers)
            if which == 0:
                c["attn_prec"][li] = rng.choice(precs)
            elif which == 1:
                c["mlp_prec"][li] = rng.choice(precs)
            elif which == 2:
                if rng.random() < 0.15:
                    c["mlp_keep"][li] = rng.choice([0.0, 1.0])
                else:
                    cur = c["mlp_keep"][li]
                    nxt = max(0.0, min(1.0, (0.5 if cur == 0.0 else cur) + rng.gauss(0.0, 0.18)))
                    c["mlp_keep"][li] = 0.0 if nxt < 0.08 else (1.0 if nxt > 0.96 else round(nxt, 3))
            elif which == 3:
                c["attn_skip"][li] = not c["attn_skip"][li]
            else:
                c["head_prec"] = rng.choice(precs)
        return c

    def _crossover(g1: Dict[str, Any], g2: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "attn_prec": [g1["attn_prec"][i] if rng.random() < 0.5 else g2["attn_prec"][i] for i in range(n_layers)],
            "attn_skip": [g1["attn_skip"][i] if rng.random() < 0.5 else g2["attn_skip"][i] for i in range(n_layers)],
            "mlp_prec": [g1["mlp_prec"][i] if rng.random() < 0.5 else g2["mlp_prec"][i] for i in range(n_layers)],
            "mlp_keep": [g1["mlp_keep"][i] if rng.random() < 0.5 else g2["mlp_keep"][i] for i in range(n_layers)],
            "head_prec": g1["head_prec"] if rng.random() < 0.5 else g2["head_prec"],
        }

    def _eval_genome(g: Dict[str, Any]) -> Tuple[float, float]:
        _apply_genome(g)
        with torch.no_grad():
            logits = model(cal_ids).logits[0, :-1, :]
            cand_lp = F.log_softmax(logits.index_select(0, eval_idx).float(), dim=-1)
            ref_lp = ref_lp_sub.float()
            kl = float((ref_lp.exp() * (ref_lp - cand_lp)).sum(dim=-1).mean().item())
            del logits, cand_lp, ref_lp
            if not math.isfinite(kl):
                return 9999.0, 9999.0
            model(cal_ids)
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(True), torch.cuda.Event(True)
            s_ev.record()
            for _ in range(5):
                model(cal_ids)
            e_ev.record()
            torch.cuda.synchronize()
            ms = s_ev.elapsed_time(e_ev) / 5.0
        return ms, max(0.0, kl)

    kl_edges = (0.005, 0.015, 0.03, 0.06, 0.10, 0.16, 0.25, 0.38, 0.55, 0.80, 1.2, 1.8, 2.8, 4.5, 8.0)

    def _niche(kl: float) -> int:
        for i, th in enumerate(kl_edges):
            if kl <= th:
                return i
        return len(kl_edges)

    archive: Dict[int, Tuple[BitterModelParetoPoint, Dict[str, Any]]] = {}
    all_pts: List[BitterModelParetoPoint] = []
    n_init = max(24, model_budget // 4)

    for step in range(model_budget):
        if step < n_init or not archive:
            g = _rand_genome()
        else:
            elites = [v[1] for v in archive.values()]
            r = rng.random()
            if len(elites) >= 2 and r < 0.45:
                p1, p2 = rng.sample(elites, 2)
                g = _mutate_genome(_crossover(p1, p2))
            elif r < 0.88:
                g = _mutate_genome(rng.choice(elites))
            else:
                g = _rand_genome()

        ms, kl = _eval_genome(g)
        if not math.isfinite(kl) or ms > 5000.0:
            continue

        pc = {"i8": 0, "f8e4m3": 0, "bf16": 0}
        for p in g["attn_prec"] + g["mlp_prec"] + [g["head_prec"]]:
            pc[p] = pc.get(p, 0) + 1
        pt = BitterModelParetoPoint(
            latency_ms=round(ms, 3),
            cal_kl=round(kl, 5),
            avg_mlp_keep=round(sum(g["mlp_keep"]) / n_layers, 3),
            skipped_mlps=sum(1 for k in g["mlp_keep"] if k <= 0.0),
            prec_counts=pc,
            genome=g,
        )
        all_pts.append(pt)
        nk = _niche(kl)
        if nk not in archive or ms < archive[nk][0].latency_ms:
            archive[nk] = (pt, g)

    # Extract strict 2D Pareto frontier `(latency_ms, cal_kl)`
    ordered = sorted(all_pts, key=lambda p: (p.latency_ms, p.cal_kl))
    front: List[BitterModelParetoPoint] = []
    best_kl = float("inf")
    for p in ordered:
        if p.cal_kl < best_kl - 1e-7:
            front.append(p)
            best_kl = p.cal_kl

    res = BitterModelEvolutionResult(
        evolved_cores=core_summary,
        pareto_front=front,
        evaluated_models=len(all_pts),
        wall_s=round(time.perf_counter() - t0, 2),
    )
    return model, res


def apply_bitter_genome(model: nn.Module, genome: Dict[str, Any], *, last_token_only: bool = False) -> None:
    """Apply any Pareto-front `ModelBitterGenome` onto an already-wrapped Bitter-Lesson model."""
    a_skips = genome.get("attn_skip", [False] * len(model.model.layers))
    for li, bl in enumerate(model.model.layers):
        bl.attn_prec = genome["attn_prec"][li]
        bl.attn_skip = bool(a_skips[li])
        bl.mlp_prec = genome["mlp_prec"][li]
        bl.mlp_keep = float(genome["mlp_keep"][li])
    model.lm_head.head_prec = genome["head_prec"]
    model.lm_head.last_token_only = bool(last_token_only)
