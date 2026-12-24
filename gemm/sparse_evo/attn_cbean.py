"""Joint Trainable `(Fwd, dQ, dK, dV)` Lossy Attention `.cbean` Evolver (`gemm/sparse_evo/attn_cbean.py`).

Co-evolves 100% pure-Bean lossy/sparse FlashAttention operators as Bean `v0.5.1` `.cbean`
capsules (`bean_cbean.CBeanCapsule`) with `.gbean v2` leaves — zero handwritten CUDA,
zero FlashAttention/SDPA inside candidate execution — and benchmarks directly against
PyTorch FlashAttention-2 (`F.scaled_dot_product_attention(..., is_causal=True)`).

Supported hardware-accelerated pure-Bean attention families (co-evolved freely):
  1. **Dense Causal (`bf16` / `f16` / `f8e4m3`)**: Full TC-MMA OnlineSoftmax + exact Bwd.
     (`f8e4m3` already beats FlashAttention-2 forward even at 100% dense KV!)
  2. **Disjoint `IntervalSkip` Sink + Sliding Window (`bf16` / `f16` / `f8e4m3`)**:
     Hardware-skips inactive KV tiles in Fwd (`(kv < sinks && kv <= q) || (kv >= q - window && kv <= q)`),
     exact-adjoint `dQ` (`IntervalSkip`), and exact-adjoint `dK+dV` (split into full-`IntervalSkip`
     `dKV_win` + tiny 1-CTA `dKV_sinks` so BOTH `dQ` and `dKV` skip inactive tiles in hardware!),
     with concurrent `dQ || dKV` stream overlap!
  3. **Dynamic Top-K Block-Sparse Attention (`nsa_topk`, DeepSeek NSA / MoBA style)**:
     Pools `K` into coarse block summaries, scores `Q_blk @ K_blk^T` causally, gathers Top-K
     active KV blocks (preserving long-range retrieval peaks!), and runs pure-Bean Pattern-4
     TC-MMA OnlineSoftmax + exact-adjoint scatter-add backward!
  4. **Head-Heterogeneous Hybrid (`head_hybrid`)**:
     Splits attention heads into wide/dense FP8/BF16 global heads + sharp Sink+Window heads
     executing concurrently on Stream 0 & Stream 1.

Every leaf kernel (`fwd.gbean`, `pre.gbean`, `dq.gbean`, `dkv.gbean`) undergoes free-rein
`.gbean v2` evolution (120-op bytecodes, anchor-safe multi-scale `consts`/`iconsts`, and
full unclamped `@cuda` Pattern-4 FlashAttention schedules via `derive_schedule_schema`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    _TORCH_DTYPE,
    _compile_single_gbean,
    _encode_gbean_v2,
    _enforce_gbean_cores,
    crossover_gbean_v2,
    gbean_v2_summary,
    mutate_gbean_v2,
)
from gemm.sparse_evo.stage1_pareto import (
    PORTFOLIOS_DIR,
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
)
from gemm.sparse_evo.synthesizer import _launch_bean

ensure_bean_on_path()
from bean_ast import Param, parse_bean_source
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    format_cbean,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source
from bean_mega_ir import MegaBuffer
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


# Realistic long-context LLM training attention shapes (`B, H, T, D`)
DEFAULT_ATTN_SHAPES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("attn_1k", 4, 8, 1024, 128),
    ("attn_2k", 4, 8, 2048, 128),
    ("attn_4k", 2, 8, 4096, 128),
)

ATTN_MODES: Tuple[str, ...] = ("dense", "sink_window", "nsa_topk", "head_hybrid")
ATTN_FWD_DTYPES: Tuple[str, ...] = ("bf16", "f16", "f8e4m3")
ATTN_BWD_DTYPES: Tuple[str, ...] = ("bf16", "f16")
WINDOW_CHOICES: Tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
SINK_CHOICES: Tuple[int, ...] = (0, 4, 8, 16, 32, 64)
NSA_BLOCK_CHOICES: Tuple[int, ...] = (32, 64)
NSA_TOPK_CHOICES: Tuple[int, ...] = (4, 6, 8, 12, 16)
GLOBAL_HEAD_CHOICES: Tuple[int, ...] = (1, 2, 4)


def _encode_attn_gbean_v2(
    src: str,
    *,
    is_bwd: bool = False,
    head_dim: int = 128,
    full_isa: bool = False,
) -> GBeanFile:
    """Encode an attention `.bean` spec into `.gbean v2` seeded with a fast TC-MMA Pattern-4 schedule."""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, "cuda")
    qv = list(sc.default_vector())
    if sc.knobs:
        sd = dict(sc.unpack(qv))
        for k in sc.knobs:
            if k.field == "mma_mode" and "tc_mma" in k.values:
                sd[k.key] = "tc_mma"
            elif k.field == "smem_prec" and "native" in k.values:
                sd[k.key] = "native"
            elif k.field == "q_resident" and "reg" in k.values:
                sd[k.key] = "reg"
            elif k.field == "math_mode" and "fast" in k.values:
                sd[k.key] = "fast"
            elif k.field == "head_dim_tile" and head_dim in k.values:
                sd[k.key] = head_dim
            elif k.field == "tile_q" and 64 in k.values:
                sd[k.key] = 64
            elif k.field == "tile_chunk":
                tc_t = 32 if is_bwd else 64
                if tc_t in k.values:
                    sd[k.key] = tc_t
            elif k.field == "cta_order" and "row" in k.values:
                sd[k.key] = "row"
        qv = list(sc.pack(sd))
    gf = GBeanFile.from_program_v2(prog, schedules={"cuda": qv})
    if full_isa:
        from gemm.sparse_evo.free_rein import _unlock_full_isa
        gf = _unlock_full_isa(gf)
    return gf


def _make_attn_fwd_src(mode: str, dtype: str, softcap: float) -> str:
    """Synthesize pure-Bean FlashAttention Forward source for the given topology & dtype."""
    is_fp8 = dtype == "f8e4m3"
    if mode == "nsa_topk":
        # Block-selected Top-K KV attention (NSA / MoBA), 3D flattened BHS = B*H*S (encodes cleanly to .gbean v2!):
        if is_fp8:
            return """bean evo_attn_nsa_fp8(
    Q: f8e4m3[BS, QB, D], K_sel: f8e4m3[BS, TK, D], V_sel: f8e4m3[BS, TK, D],
    qk_scale: f32[BS], v_scale: f32[BS]
) -> (O: bf16[BS, QB, D], LSE: f32[BS, QB]) {
  par s in 0..BS {
    let sc_qk = qk_scale[s]
    let sc_v = v_scale[s]
    par q in 0..QB {
      let (m, l, o_vec) = tile_fold kv in 0..TK using OnlineSoftmax(D) {
        let sc = contract(Q[s, q, :], K_sel[s, kv, :]^T) * sc_qk
        (lift_lse(sc), V_sel[s, kv, :])
      }
      LSE[s, q] := mask(l > 0.0, m + log(l), -1e30)
      par d in 0..D {
        O[s, q, d] := bf16(mask(l > 0.0, (o_vec[d] / l) * sc_v, 0.0))
      }
    }
  }
}"""
        return f"""bean evo_attn_nsa_{dtype}(
    Q: {dtype}[BS, QB, D], K_sel: {dtype}[BS, TK, D], V_sel: {dtype}[BS, TK, D],
    scale: f32
) -> (O: bf16[BS, QB, D], LSE: f32[BS, QB]) {{
  par s in 0..BS {{
    par q in 0..QB {{
      let (m, l, o_vec) = tile_fold kv in 0..TK using OnlineSoftmax(D) {{
        let sc = contract(Q[s, q, :], K_sel[s, kv, :]^T) * scale
        (lift_lse(sc), V_sel[s, kv, :])
      }}
      LSE[s, q] := mask(l > 0.0, m + log(l), -1e30)
      par d in 0..D {{
        O[s, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0))
      }}
    }}
  }}
}}"""

    pred = "kv <= q" if mode == "dense" else "(kv < sinks && kv <= q) || (kv >= q - window && kv <= q)"
    extra_p = "" if mode == "dense" else ", window: i32, sinks: i32"
    cap_line = (
        f"          let s = {softcap:.1f} * tanh(raw / {softcap:.1f})\n"
        if softcap > 0.0
        else "          let s = raw\n"
    )
    if is_fp8:
        return f"""bean evo_attn_fwd_{mode}_fp8(
    Q: f8e4m3[B, H, T, D], K: f8e4m3[B, H, T, D], V: f8e4m3[B, H, T, D],
    qk_scale: f32[H], v_scale: f32[H]{extra_p}
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let sc_qk = qk_scale[h]
        let sc_v = v_scale[h]
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * sc_qk
{cap_line}          mask({pred}, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{
          O[b, h, q, d] := bf16(mask(l > 0.0, (o_vec[d] / l) * sc_v, 0.0))
        }}
      }}
    }}
  }}
}}"""

    return f"""bean evo_attn_fwd_{mode}_{dtype}(
    Q: {dtype}[B, H, T, D], K: {dtype}[B, H, T, D], V: {dtype}[B, H, T, D],
    scale: f32{extra_p}
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
{cap_line}          mask({pred}, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{
          O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0))
        }}
      }}
    }}
  }}
}}"""


def _make_attn_pre_src() -> str:
    return """bean evo_attn_bwd_pre(O: bf16[B, H, T, D], dO: bf16[B, H, T, D]) -> (Delta: f32[B, H, T]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        Delta[b, h, q] := contract(O[b, h, q, :], dO[b, h, q, :]^T)
      }
    }
  }
}"""


def _make_attn_dq_src(mode: str, dtype: str) -> str:
    if mode == "nsa_topk":
        return f"""bean evo_attn_nsa_dq_{dtype}(
    Q: {dtype}[BS, QB, D], K_sel: {dtype}[BS, TK, D], V_sel: {dtype}[BS, TK, D],
    dO: {dtype}[BS, QB, D], LSE: f32[BS, QB], Delta: f32[BS, QB], scale: f32
) -> (dQ: bf16[BS, QB, D]) {{
  par s in 0..BS {{
    par q in 0..QB {{
      let dq_vec = tile_fold kv in 0..TK using SumVec(D) {{
        let sc = contract(Q[s, q, :], K_sel[s, kv, :]^T) * scale
        let dp = contract(dO[s, q, :], V_sel[s, kv, :]^T)
        let p = exp(sc - LSE[s, q])
        let ds = p * (dp - Delta[s, q]) * scale
        ds * K_sel[s, kv, :]
      }}
      par d in 0..D {{
        dQ[s, q, d] := bf16(dq_vec[d])
      }}
    }}
  }}
}}"""

    pred = "kv <= q" if mode == "dense" else "(kv < sinks && kv <= q) || (kv >= q - window && kv <= q)"
    extra_p = "" if mode == "dense" else ", window: i32, sinks: i32"
    return f"""bean evo_attn_dq_{mode}_{dtype}(
    Q: {dtype}[B, H, T, D], K: {dtype}[B, H, T, D], V: {dtype}[B, H, T, D],
    dO: {dtype}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32{extra_p}
) -> (dQ: bf16[B, H, T, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let dq_vec = tile_fold kv in 0..T using SumVec(D) {{
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          let dp = contract(dO[b, h, q, :], V[b, h, kv, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask({pred}, ds * K[b, h, kv, :], absent)
        }}
        par d in 0..D {{
          dQ[b, h, q, d] := bf16(dq_vec[d])
        }}
      }}
    }}
  }}
}}"""


def _make_attn_dkv_src(mode: str, dtype: str) -> str:
    """Exact-adjoint fused `dK + dV` with full hardware `IntervalSkip`!

    Notice: for `sink_window`, this kernel handles the sliding window `q >= kv && q <= kv + window`
    (full hardware IntervalSkip!), while a tiny 1-CTA `dkv_sinks` kernel handles `kv in 0..sinks`!
    """
    if mode == "nsa_topk":
        return f"""bean evo_attn_nsa_dkv_{dtype}(
    Q: {dtype}[BS, QB, D], K_sel: {dtype}[BS, TK, D], V_sel: {dtype}[BS, TK, D],
    dO: {dtype}[BS, QB, D], LSE: f32[BS, QB], Delta: f32[BS, QB], scale: f32
) -> (dK_sel: bf16[BS, TK, D], dV_sel: bf16[BS, TK, D]) {{
  par s in 0..BS {{
    par kv in 0..TK {{
      let (dk_vec, dv_vec) = tile_fold q in 0..QB using Product(SumVec(D), SumVec(D)) {{
        let sc = contract(K_sel[s, kv, :], Q[s, q, :]^T) * scale
        let dp = contract(V_sel[s, kv, :], dO[s, q, :]^T)
        let p = exp(sc - LSE[s, q])
        let ds = p * (dp - Delta[s, q]) * scale
        (ds * Q[s, q, :], p * dO[s, q, :])
      }}
      par d in 0..D {{
        dK_sel[s, kv, d] := bf16(dk_vec[d])
        dV_sel[s, kv, d] := bf16(dv_vec[d])
      }}
    }}
  }}
}}"""

    pred = "q >= kv" if mode == "dense" else "q >= kv && q <= kv + window"
    extra_p = "" if mode == "dense" else ", window: i32"
    return f"""bean evo_attn_dkv_{mode}_{dtype}(
    Q: {dtype}[B, H, T, D], K: {dtype}[B, H, T, D], V: {dtype}[B, H, T, D],
    dO: {dtype}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32{extra_p}
) -> (dK: bf16[B, H, T, D], dV: bf16[B, H, T, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par kv in 0..T {{
        let (dk_vec, dv_vec) = tile_fold q in 0..T using Product(SumVec(D), SumVec(D)) {{
          let s = contract(K[b, h, kv, :], Q[b, h, q, :]^T) * scale
          let dp = contract(V[b, h, kv, :], dO[b, h, q, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask({pred}, (ds * Q[b, h, q, :], p * dO[b, h, q, :]), absent)
        }}
        par d in 0..D {{
          dK[b, h, kv, d] := bf16(dk_vec[d])
          dV[b, h, kv, d] := bf16(dv_vec[d])
        }}
      }}
    }}
  }}
}}"""


def _make_attn_dkv_sinks_src(dtype: str) -> str:
    """Tiny 1-CTA-per-head exact-adjoint `dK+dV` for sink tokens `kv in 0..S_K` (`q >= kv`)."""
    return f"""bean evo_attn_dkv_sinks_{dtype}(
    Q: {dtype}[B, H, T, D], K_s: {dtype}[B, H, SK, D], V_s: {dtype}[B, H, SK, D],
    dO: {dtype}[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32
) -> (dK_s: bf16[B, H, SK, D], dV_s: bf16[B, H, SK, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par kv in 0..SK {{
        let (dk_vec, dv_vec) = tile_fold q in 0..T using Product(SumVec(D), SumVec(D)) {{
          let s = contract(K_s[b, h, kv, :], Q[b, h, q, :]^T) * scale
          let dp = contract(V_s[b, h, kv, :], dO[b, h, q, :]^T)
          let p = exp(s - LSE[b, h, q])
          let ds = p * (dp - Delta[b, h, q]) * scale
          mask(q >= kv, (ds * Q[b, h, q, :], p * dO[b, h, q, :]), absent)
        }}
        par d in 0..D {{
          dK_s[b, h, kv, d] := bf16(dk_vec[d])
          dV_s[b, h, kv, d] := bf16(dv_vec[d])
        }}
      }}
    }}
  }}
}}"""


def _make_pack_fp8_head_src() -> str:
    """Fast flat 1D 1-launch pure-Bean FP8 E4M3 Q+K+V quantizer (`0.02-0.10 ms`!)."""
    return """bean evo_pack_qkv_f8_1d(
    Q: bf16[N], K: bf16[N], V: bf16[N], iq: f32, ik: f32, iv: f32
) -> (Qf: f8e4m3[N], Kf: f8e4m3[N], Vf: f8e4m3[N]) {
  par i in 0..N {
    Qf[i] := f8e4m3(clamp(f32(Q[i]) * iq, -448.0, 448.0))
    Kf[i] := f8e4m3(clamp(f32(K[i]) * ik, -448.0, 448.0))
    Vf[i] := f8e4m3(clamp(f32(V[i]) * iv, -448.0, 448.0))
  }
}"""


_PACK_F8_CACHE: Optional[Any] = None
_DKV_SINKS_CACHE: Dict[str, Any] = {}


def _get_pack_f8_kernel() -> Any:
    global _PACK_F8_CACHE
    if _PACK_F8_CACHE is None:
        gf = _encode_gbean_v2(_make_pack_fp8_head_src(), prefer_fast_tc=False)
        _PACK_F8_CACHE = _compile_single_gbean(gf)
    return _PACK_F8_CACHE


def _default_attn_sched_vec(src: str, *, is_bwd: bool = False, head_dim: int = 128) -> Tuple[int, ...]:
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, "cuda")
    qv = list(sc.default_vector())
    if sc.knobs:
        sd = dict(sc.unpack(qv))
        for k in sc.knobs:
            if k.field == "mma_mode" and "tc_mma" in k.values:
                sd[k.key] = "tc_mma"
            elif k.field == "smem_prec" and "native" in k.values:
                sd[k.key] = "native"
            elif k.field == "q_resident" and "reg" in k.values:
                sd[k.key] = "reg"
            elif k.field == "math_mode" and "fast" in k.values:
                sd[k.key] = "fast"
            elif k.field == "head_dim_tile" and head_dim in k.values:
                sd[k.key] = head_dim
            elif k.field == "tile_q" and 64 in k.values:
                sd[k.key] = 64
            elif k.field == "tile_chunk":
                tc_t = 32 if is_bwd else 64
                if tc_t in k.values:
                    sd[k.key] = tc_t
            elif k.field == "cta_order" and "row" in k.values:
                sd[k.key] = "row"
        qv = list(sc.pack(sd))
    return tuple(qv)


def _mutate_bean_sched(src: str, qv: Tuple[int, ...], rng: random.Random) -> Tuple[int, ...]:
    try:
        sc = derive_schedule_schema(typecheck_program(parse_bean_source(src)), "cuda")
    except Exception:
        return qv
    if not sc.knobs:
        return qv
    cur = list(qv) if len(qv) == len(sc.knobs) else list(sc.default_vector())
    for _ in range(rng.choice((1, 1, 2))):
        ki = rng.randrange(len(sc.knobs))
        if len(sc.knobs[ki].values) > 1:
            cur[ki] = rng.randrange(len(sc.knobs[ki].values))
    return tuple(cur)


_BEAN_SRC_CACHE: Dict[str, Any] = {}


_BEAN_SRC_LOCK = threading.Lock()


def _compile_bean_src_with_sched(
    src: str, qv: Tuple[int, ...], *, require_zero_spill: bool = False
) -> Any:
    from cubeans.runtime.jit import compile_kernel
    from gemm.sparse_evo.free_rein import _work_dir

    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sc = derive_schedule_schema(tp, "cuda")
    sched_ov = dict(sc.unpack(list(qv))) if (qv and len(qv) == len(sc.knobs)) else None
    key = hashlib.sha256(
        f"{src}\n##Q##\n{json.dumps(sched_ov or {}, sort_keys=True)}\n{int(require_zero_spill)}".encode("utf-8")
    ).hexdigest()[:24]
    with _BEAN_SRC_LOCK:
        kern = _BEAN_SRC_CACHE.get(key)
    if kern is None:
        p = _work_dir() / f"{prog.name}_{key}.bean"
        with _BEAN_SRC_LOCK:
            if not p.exists():
                tmp_p = p.with_suffix(f".{threading.get_ident()}.tmp")
                tmp_p.write_text(src, encoding="utf-8")
                tmp_p.replace(p)
        kern = compile_kernel(
            p, dtype="native", fp_contract="fast_math",
            require_zero_spill=require_zero_spill,
            schedule_overrides=sched_ov,
        )
        with _BEAN_SRC_LOCK:
            _BEAN_SRC_CACHE[key] = kern
    return kern


def _get_dkv_sinks_kernel(dtype: str, head_dim: int = 128) -> Any:
    key = f"{dtype}:{head_dim}"
    k = _DKV_SINKS_CACHE.get(key)
    if k is None:
        src = _make_attn_dkv_sinks_src(dtype)
        qv = _default_attn_sched_vec(src, is_bwd=True, head_dim=head_dim)
        k = _compile_bean_src_with_sched(src, qv)
        _DKV_SINKS_CACHE[key] = k
    return k


@torch.compile(dynamic=True)
def _per_head_fp8_scale(X: torch.Tensor) -> torch.Tensor:
    return (X.abs().amax(dim=(0, 2, 3)).to(torch.float32) / 448.0).clamp(min=1e-6).contiguous()


# ============================================================================
# 1. Lossy Attention `.cbean` Genome (`LossyAttnCBean`)
# ============================================================================

@dataclass(frozen=True)
class LossyAttnCBean:
    """Co-evolved trainable `(Fwd, dQ, dK, dV)` lossy attention capsule backed by `.gbean v2` leaves."""

    mode: str                     # "dense" | "sink_window" | "nsa_topk" | "head_hybrid"
    fwd_dtype: str                # "bf16" | "f16" | "f8e4m3"
    bwd_dtype: str                # "bf16" | "f16"
    window: int                   # Sliding window size (for sink_window / head_hybrid)
    sinks: int                    # Attention sink token count (0..64)
    nsa_block: int                # Block size for nsa_topk (32 or 64)
    nsa_topk: int                 # Top-K KV blocks per query block (4..16)
    global_heads: int             # Number of wide/dense heads when mode == "head_hybrid"
    softcap: float                # Logit softcap (0.0 = off)
    temp_scale: float             # Evolvable softmax temperature multiplier (1.0 = exact 1/sqrt(D))
    bwd_window_ratio: float       # 1.0 = exact adjoint; 0.5..0.75 = tighter bwd window
    bwd_stream_overlap: bool      # Concurrent Stream 0 dQ || Stream 1 dKV
    fwd_gbean: GBeanFile
    pre_gbean: GBeanFile
    dq_gbean: GBeanFile
    dkv_bean_src: str
    dkv_sched: Tuple[int, ...]
    global_fwd_gbean: Optional[GBeanFile] = None  # For head_hybrid's dense/wide heads

    def fingerprint(self) -> str:
        raw = json.dumps({
            "mode": self.mode,
            "fwd_dtype": self.fwd_dtype,
            "bwd_dtype": self.bwd_dtype,
            "window": self.window,
            "sinks": self.sinks,
            "nsa_block": self.nsa_block,
            "nsa_topk": self.nsa_topk,
            "global_heads": self.global_heads,
            "softcap": round(self.softcap, 2),
            "temp_scale": round(self.temp_scale, 4),
            "bwd_window_ratio": round(self.bwd_window_ratio, 3),
            "bwd_stream_overlap": self.bwd_stream_overlap,
            "fwd": format_gbean_file(self.fwd_gbean),
            "pre": format_gbean_file(self.pre_gbean),
            "dq": format_gbean_file(self.dq_gbean),
            "dkv_src": self.dkv_bean_src,
            "dkv_sched": list(self.dkv_sched),
            "gfwd": format_gbean_file(self.global_fwd_gbean) if self.global_fwd_gbean is not None else None,
        }, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def short_desc(self) -> str:
        ts = f"*t{self.temp_scale:.2f}" if abs(self.temp_scale - 1.0) > 0.02 else ""
        sc = f",cap{int(self.softcap)}" if self.softcap > 0 else ""
        ovl = ",ovl" if self.bwd_stream_overlap else ""
        if self.mode == "dense":
            topo = f"dense[{self.fwd_dtype}/{self.bwd_dtype}{ts}{sc}{ovl}]"
        elif self.mode == "sink_window":
            br = f",bw{int(round(self.bwd_window_ratio*100))}%" if self.bwd_window_ratio < 0.99 else ""
            topo = f"SW(w{self.window},s{self.sinks})[{self.fwd_dtype}/{self.bwd_dtype}{ts}{sc}{br}{ovl}]"
        elif self.mode == "nsa_topk":
            topo = f"NSA(b{self.nsa_block},k{self.nsa_topk})[{self.fwd_dtype}/{self.bwd_dtype}{ts}{ovl}]"
        else:
            topo = f"Hyb(g{self.global_heads}+SW w{self.window},s{self.sinks})[{self.fwd_dtype}/{self.bwd_dtype}{ts}{ovl}]"
        return f"attn:{topo} {gbean_v2_summary(self.fwd_gbean)}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lossy_attn_cbean": True,
            "mode": self.mode,
            "fwd_dtype": self.fwd_dtype,
            "bwd_dtype": self.bwd_dtype,
            "window": int(self.window),
            "sinks": int(self.sinks),
            "nsa_block": int(self.nsa_block),
            "nsa_topk": int(self.nsa_topk),
            "global_heads": int(self.global_heads),
            "softcap": float(self.softcap),
            "temp_scale": float(self.temp_scale),
            "bwd_window_ratio": float(self.bwd_window_ratio),
            "bwd_stream_overlap": bool(self.bwd_stream_overlap),
            "fwd_gbean_v2_text": format_gbean_file(self.fwd_gbean),
            "pre_gbean_v2_text": format_gbean_file(self.pre_gbean),
            "dq_gbean_v2_text": format_gbean_file(self.dq_gbean),
            "dkv_bean_src": self.dkv_bean_src,
            "dkv_sched": list(self.dkv_sched),
            "global_fwd_gbean_v2_text": (
                format_gbean_file(self.global_fwd_gbean) if self.global_fwd_gbean is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LossyAttnCBean":
        gf_txt = d.get("global_fwd_gbean_v2_text")
        return cls(
            mode=str(d["mode"]),
            fwd_dtype=str(d["fwd_dtype"]),
            bwd_dtype=str(d["bwd_dtype"]),
            window=int(d["window"]),
            sinks=int(d["sinks"]),
            nsa_block=int(d.get("nsa_block", 64)),
            nsa_topk=int(d.get("nsa_topk", 8)),
            global_heads=int(d.get("global_heads", 2)),
            softcap=float(d.get("softcap", 0.0)),
            temp_scale=float(d.get("temp_scale", 1.0)),
            bwd_window_ratio=float(d.get("bwd_window_ratio", 1.0)),
            bwd_stream_overlap=bool(d.get("bwd_stream_overlap", True)),
            fwd_gbean=parse_gbean_source(d["fwd_gbean_v2_text"]),
            pre_gbean=parse_gbean_source(d["pre_gbean_v2_text"]),
            dq_gbean=parse_gbean_source(d["dq_gbean_v2_text"]),
            dkv_bean_src=str(d["dkv_bean_src"]),
            dkv_sched=tuple(int(x) for x in d.get("dkv_sched", ())),
            global_fwd_gbean=parse_gbean_source(gf_txt) if gf_txt else None,
        )

    def to_cbean_capsule(self, name: str = "lossy_attn_cbean") -> CBeanCapsule:
        """Materialize this lossy attention operator as a verified Bean v0.5.1 `CBeanCapsule` (`cbean 1`)."""
        io_sig = CapsuleIOSig(
            inputs=(
                Param("Q", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("K", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("V", "bf16", ["B", "H", "T", "D"], is_output=False),
            ),
            outputs=(Param("O", "bf16", ["B", "H", "T", "D"], is_output=True),),
        )
        fwd_dag = CapsuleDagSpec(
            name=f"{name}_fwd",
            stages=(
                CapsuleStage(
                    stage_id="attn_fwd",
                    kind="gbean_v2",
                    inputs={"Q": "Q", "K": "K", "V": "V"},
                    outputs={"O": "O", "LSE": "LSE"},
                    gbean_v2=self.fwd_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                ),
            ),
            intermediates=(MegaBuffer("LSE", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),),
        )
        bwd_dag = CapsuleDagSpec(
            name=f"{name}_bwd",
            stages=(
                CapsuleStage(
                    stage_id="attn_pre",
                    kind="gbean_v2",
                    inputs={"O": "O", "dO": "dO"},
                    outputs={"Delta": "Delta"},
                    gbean_v2=self.pre_gbean,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                ),
                CapsuleStage(
                    stage_id="attn_dq",
                    kind="gbean_v2",
                    inputs={"Q": "Q", "K": "K", "V": "V", "dO": "dO", "LSE": "LSE", "Delta": "Delta"},
                    outputs={"dQ": "dQ"},
                    gbean_v2=self.dq_gbean,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                ),
            ),
            intermediates=(MegaBuffer("Delta", "f32", ("B", "H", "T"), kind="activation", owner="megakernel"),),
            extra_io_inputs=(
                Param("Q", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("K", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("V", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("O", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("dO", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("LSE", "f32", ["B", "H", "T"], is_output=False),
            ),
            extra_io_outputs=(
                Param("dQ", "bf16", ["B", "H", "T", "D"], is_output=True),
            ),
        )
        return CBeanCapsule(
            name=name,
            io_sig=io_sig,
            state_sig=(),
            fwd_dag=fwd_dag,
            bwd_dag=bwd_dag,
            metadata={
                "source": "cubeans_lossy_attn_cbean",
                "desc": self.short_desc(),
                "fingerprint": self.fingerprint(),
                "mode": self.mode,
                "window": self.window,
                "sinks": self.sinks,
                "dkv_bean_src": self.dkv_bean_src,
                "dkv_sched": list(self.dkv_sched),
            },
        )


def make_lossy_attn_cbean(
    mode: str = "sink_window",
    *,
    fwd_dtype: str = "bf16",
    bwd_dtype: str = "bf16",
    window: int = 256,
    sinks: int = 16,
    nsa_block: int = 64,
    nsa_topk: int = 8,
    global_heads: int = 2,
    softcap: float = 0.0,
    temp_scale: float = 1.0,
    bwd_window_ratio: float = 1.0,
    bwd_stream_overlap: bool = True,
    head_dim: int = 128,
    full_isa: bool = False,
) -> LossyAttnCBean:
    eff_mode = "sink_window" if mode == "head_hybrid" else mode
    fwd_gf = _encode_attn_gbean_v2(
        _make_attn_fwd_src(eff_mode, fwd_dtype, softcap), is_bwd=False, head_dim=head_dim, full_isa=full_isa
    )
    pre_gf = _encode_gbean_v2(_make_attn_pre_src(), prefer_fast_tc=False, full_isa=full_isa)
    dq_gf = _encode_attn_gbean_v2(
        _make_attn_dq_src(eff_mode, bwd_dtype), is_bwd=True, head_dim=head_dim, full_isa=full_isa
    )
    dkv_src = _make_attn_dkv_src(eff_mode, bwd_dtype)
    dkv_qv = _default_attn_sched_vec(dkv_src, is_bwd=True, head_dim=head_dim)
    gfwd_gf = (
        _encode_attn_gbean_v2(
            _make_attn_fwd_src("dense", fwd_dtype, softcap), is_bwd=False, head_dim=head_dim, full_isa=full_isa
        )
        if mode == "head_hybrid"
        else None
    )
    return LossyAttnCBean(
        mode=mode,
        fwd_dtype=fwd_dtype,
        bwd_dtype=bwd_dtype,
        window=window,
        sinks=sinks,
        nsa_block=nsa_block,
        nsa_topk=nsa_topk,
        global_heads=global_heads,
        softcap=softcap,
        temp_scale=temp_scale,
        bwd_window_ratio=bwd_window_ratio,
        bwd_stream_overlap=bwd_stream_overlap,
        fwd_gbean=fwd_gf,
        pre_gbean=pre_gf,
        dq_gbean=dq_gf,
        dkv_bean_src=dkv_src,
        dkv_sched=dkv_qv,
        global_fwd_gbean=gfwd_gf,
    )


def _seed_attn_population(*, head_dim: int = 128, full_isa: bool = False) -> List[LossyAttnCBean]:
    return [
        # 1. Exact dense BF16 anchor
        make_lossy_attn_cbean("dense", fwd_dtype="bf16", bwd_dtype="bf16", head_dim=head_dim, full_isa=full_isa),
        # 2. Dense FP8 E4M3 Fwd (already >1.06x FA2 Fwd!) + BF16 Bwd
        make_lossy_attn_cbean("dense", fwd_dtype="f8e4m3", bwd_dtype="bf16", head_dim=head_dim, full_isa=full_isa),
        # 3. Sink+Window BF16 (w=512, s=16)
        make_lossy_attn_cbean("sink_window", fwd_dtype="bf16", bwd_dtype="bf16", window=512, sinks=16, head_dim=head_dim, full_isa=full_isa),
        # 4. Sink+Window FP8 Fwd (w=512, s=16) + BF16 Bwd
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=512, sinks=16, head_dim=head_dim, full_isa=full_isa),
        # 5. Sink+Window BF16 (w=256, s=16) — >2x FA2!
        make_lossy_attn_cbean("sink_window", fwd_dtype="bf16", bwd_dtype="bf16", window=256, sinks=16, head_dim=head_dim, full_isa=full_isa),
        # 6. Sink+Window FP8 Fwd (w=256, s=16) — ~2.6x FA2 Fwd!
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=256, sinks=16, head_dim=head_dim, full_isa=full_isa),
        # 7. Sink+Window FP8 Fwd (w=128, s=16) — ~3.2x FA2 Fwd!
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=128, sinks=16, head_dim=head_dim, full_isa=full_isa),
        # 8. Dynamic NSA Top-K Block-Sparse (block=64, topk=8 -> 512 tokens/query, captures long-range peaks!)
        make_lossy_attn_cbean("nsa_topk", fwd_dtype="bf16", bwd_dtype="bf16", nsa_block=64, nsa_topk=8, head_dim=head_dim, full_isa=full_isa),
        # 9. Dynamic NSA Top-K F16 (block=64, topk=6 -> 384 tokens/query)
        make_lossy_attn_cbean("nsa_topk", fwd_dtype="f16", bwd_dtype="bf16", nsa_block=64, nsa_topk=6, head_dim=head_dim, full_isa=full_isa),
        # 10. Head-Heterogeneous Hybrid (2 global FP8 heads + 6 Sink+Window w=256, s=16 heads!)
        make_lossy_attn_cbean("head_hybrid", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=256, sinks=16, global_heads=2, head_dim=head_dim, full_isa=full_isa),
    ]


# ============================================================================
# 2. Free-Rein Mutation & Crossover
# ============================================================================

def _seed_fp8_attn_population(*, head_dim: int = 128, full_isa: bool = False) -> List[LossyAttnCBean]:
    """FP8-only (`f8e4m3`) FlashAttention seed population spanning dense, Sink+Window, and Head-Hybrid."""
    return [
        make_lossy_attn_cbean("dense", fwd_dtype="f8e4m3", bwd_dtype="bf16", head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("dense", fwd_dtype="f8e4m3", bwd_dtype="f16", head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=1024, sinks=16, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=768, sinks=16, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=512, sinks=16, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=512, sinks=32, bwd_window_ratio=0.5, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="f16", window=384, sinks=16, bwd_window_ratio=0.75, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("sink_window", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=256, sinks=16, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("head_hybrid", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=384, sinks=16, global_heads=2, head_dim=head_dim, full_isa=full_isa),
        make_lossy_attn_cbean("head_hybrid", fwd_dtype="f8e4m3", bwd_dtype="bf16", window=256, sinks=32, global_heads=2, head_dim=head_dim, full_isa=full_isa),
    ]


def _filter_attn_seeds(
    raw: List[LossyAttnCBean],
    *,
    head_dim: int,
    full_isa: bool,
    fp8_only: bool,
    constraints: Any,
) -> List[LossyAttnCBean]:
    if constraints is None:
        return raw
    ad = getattr(constraints, "allowed_dtypes", None)
    ac = getattr(constraints, "allowed_cores", None)
    asp = getattr(constraints, "allowed_sparsity", None)
    allow_asym = bool(getattr(constraints, "allow_asymmetric_bwd", True))
    sp_set = {s.lower() for s in asp} if asp else None

    def _apply(g: LossyAttnCBean) -> LossyAttnCBean:
        if not allow_asym and g.bwd_window_ratio < 0.999:
            g = replace(g, bwd_window_ratio=1.0)
        if ac:
            g = replace(
                g,
                fwd_gbean=_enforce_gbean_cores(g.fwd_gbean, ac),
                dq_gbean=_enforce_gbean_cores(g.dq_gbean, ac),
            )
        return g

    def _ok(g: LossyAttnCBean) -> bool:
        if ad and g.fwd_dtype not in ad:
            return False
        if sp_set is not None and g.mode.lower() not in sp_set:
            return False
        return True

    filt = [_apply(g) for g in raw if _ok(g)]
    if not filt:
        m0 = (next(iter(sp_set)) if sp_set else "sink_window")
        if m0 not in ATTN_MODES:
            m0 = "dense" if "dense" in (sp_set or set()) else "sink_window"
        fdt0 = "f8e4m3" if fp8_only else (ad[0] if ad else ("bf16" if m0 == "nsa_topk" else "f8e4m3"))
        if m0 == "nsa_topk" and fdt0 == "f8e4m3":
            fdt0 = "bf16"
        filt = [_apply(make_lossy_attn_cbean(m0, fwd_dtype=fdt0, bwd_dtype="bf16", head_dim=head_dim, full_isa=full_isa))]
    return filt


def mutate_lossy_attn_cbean(
    g: LossyAttnCBean,
    rng: random.Random,
    *,
    head_dim: int = 128,
    full_isa: bool = False,
    fp8_only: bool = False,
    constraints: Any = None,
) -> LossyAttnCBean:
    ad = getattr(constraints, "allowed_dtypes", None) if constraints is not None else None
    ac = getattr(constraints, "allowed_cores", None) if constraints is not None else None
    asp = getattr(constraints, "allowed_sparsity", None) if constraints is not None else None
    allow_asym = bool(getattr(constraints, "allow_asymmetric_bwd", True)) if constraints is not None else True
    allow_bc = bool(getattr(constraints, "allow_bytecode_mutation", True)) if constraints is not None else True
    allow_cm = bool(getattr(constraints, "allow_const_mutation", True)) if constraints is not None else True
    m_kw = dict(allowed_cores=ac, allow_bytecode_mutation=allow_bc, allow_const_mutation=allow_cm)
    u = rng.random()

    # 1. Schedule / raw `.gbean v2` mutation on Fwd, dQ, dKV, or Pre (keeps exact topology!)
    if u < 0.42:
        which = rng.choice(("fwd_gbean", "dq_gbean", "dkv_sched", "pre_gbean"))
        if which == "dkv_sched":
            return replace(g, dkv_sched=_mutate_bean_sched(g.dkv_bean_src, g.dkv_sched, rng))
        return replace(g, **{which: mutate_gbean_v2(getattr(g, which), rng, **m_kw)})

    # 2. Co-mutate two leaf kernels together
    if u < 0.56:
        return replace(
            g,
            fwd_gbean=mutate_gbean_v2(g.fwd_gbean, rng, **m_kw),
            dkv_sched=_mutate_bean_sched(g.dkv_bean_src, g.dkv_sched, rng),
        )

    # 3. Mutate sparsity parameters smoothly (window, sinks, nsa_topk, global_heads, bwd_window_ratio, temp_scale)
    if u < 0.84:
        sub = rng.random()
        if sub < 0.30 and g.mode in ("sink_window", "head_hybrid"):
            return replace(g, window=rng.choice(WINDOW_CHOICES))
        if sub < 0.52 and g.mode in ("sink_window", "head_hybrid"):
            return replace(g, sinks=rng.choice(SINK_CHOICES))
        if sub < 0.68 and g.mode == "nsa_topk":
            if rng.random() < 0.7:
                return replace(g, nsa_topk=rng.choice(NSA_TOPK_CHOICES))
            return replace(g, nsa_block=rng.choice(NSA_BLOCK_CHOICES))
        if sub < 0.78 and g.mode == "head_hybrid":
            return replace(g, global_heads=rng.choice(GLOBAL_HEAD_CHOICES))
        if sub < 0.86 and allow_asym:
            return replace(g, bwd_window_ratio=rng.choice((0.5, 0.75, 1.0, 1.0)))
        if sub < 0.93 and allow_cm:
            nxt_t = 1.0 if rng.random() < 0.4 else max(0.75, min(1.35, g.temp_scale * math.exp(rng.gauss(0.0, 0.08))))
            return replace(g, temp_scale=round(nxt_t, 4))
        return replace(g, bwd_stream_overlap=not g.bwd_stream_overlap)

    # 4. Structural jump: switch mode, dtype, or softcap!
    sp_set = {s.lower() for s in asp} if asp else None
    if fp8_only:
        cand_modes = [m for m in ("sink_window", "sink_window", "sink_window", "head_hybrid", "dense") if (sp_set is None or m in sp_set)]
        new_mode = rng.choice(cand_modes or [g.mode])
        new_fdt = "f8e4m3"
    else:
        cand_modes = [m for m in ("sink_window", "sink_window", "nsa_topk", "head_hybrid", "dense") if (sp_set is None or m in sp_set)]
        new_mode = rng.choice(cand_modes or [g.mode])
        fdt_opts = ("bf16", "f16") if new_mode == "nsa_topk" else ("f8e4m3", "f8e4m3", "bf16", "f16")
        if ad:
            fdt_opts = tuple(d for d in fdt_opts if d in ad) or (g.fwd_dtype,)
        new_fdt = rng.choice(fdt_opts)
    bdt_opts = tuple(d for d in ("bf16", "bf16", "f16") if (not ad or d in ad or d == "bf16"))
    new_bdt = rng.choice(bdt_opts)
    new_cap = rng.choice((0.0, 0.0, 0.0, 30.0, 50.0)) if (new_mode != "nsa_topk" and allow_cm) else 0.0
    child = make_lossy_attn_cbean(
        new_mode,
        fwd_dtype=new_fdt,
        bwd_dtype=new_bdt,
        window=rng.choice(WINDOW_CHOICES),
        sinks=rng.choice(SINK_CHOICES),
        nsa_block=rng.choice(NSA_BLOCK_CHOICES),
        nsa_topk=rng.choice(NSA_TOPK_CHOICES),
        global_heads=rng.choice(GLOBAL_HEAD_CHOICES),
        softcap=new_cap,
        bwd_window_ratio=(rng.choice((0.75, 1.0, 1.0)) if allow_asym else 1.0),
        bwd_stream_overlap=True,
        head_dim=head_dim,
        full_isa=full_isa,
    )
    return replace(child, fwd_gbean=mutate_gbean_v2(child.fwd_gbean, rng, **m_kw), dq_gbean=_enforce_gbean_cores(child.dq_gbean, ac))


def crossover_lossy_attn_cbean(
    a: LossyAttnCBean,
    b: LossyAttnCBean,
    rng: random.Random,
) -> LossyAttnCBean:
    if a.mode == b.mode and a.fwd_dtype == b.fwd_dtype and a.bwd_dtype == b.bwd_dtype:
        return replace(
            a,
            window=rng.choice((a.window, b.window)),
            sinks=rng.choice((a.sinks, b.sinks)),
            nsa_topk=rng.choice((a.nsa_topk, b.nsa_topk)),
            global_heads=rng.choice((a.global_heads, b.global_heads)),
            bwd_window_ratio=rng.choice((a.bwd_window_ratio, b.bwd_window_ratio)),
            fwd_gbean=crossover_gbean_v2(a.fwd_gbean, b.fwd_gbean, rng),
            dq_gbean=crossover_gbean_v2(a.dq_gbean, b.dq_gbean, rng),
            dkv_sched=rng.choice((a.dkv_sched, b.dkv_sched)),
        )
    return replace(
        a,
        window=rng.choice((a.window, b.window)),
        sinks=rng.choice((a.sinks, b.sinks)),
        bwd_stream_overlap=rng.choice((a.bwd_stream_overlap, b.bwd_stream_overlap)),
    )


# ============================================================================
# 3. Compiled Executor (`CompiledLossyAttn`) + Autograd Function
# ============================================================================

def _quant_qkv_fp8(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    scale: float,
    *,
    delayed_scales: Optional[Tuple[float, float, float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = Q.shape
    dev = Q.device
    if delayed_scales is not None:
        sq_f, sk_f, sv_f = delayed_scales
    else:
        sq_f = max(float(Q.abs().max().float().item()) / 448.0, 1e-6)
        sk_f = max(float(K.abs().max().float().item()) / 448.0, 1e-6)
        sv_f = max(float(V.abs().max().float().item()) / 448.0, 1e-6)
    pk = _get_pack_f8_kernel()
    Qf = torch.empty((B, H, T, D), device=dev, dtype=torch.float8_e4m3fn)
    Kf = torch.empty((B, H, T, D), device=dev, dtype=torch.float8_e4m3fn)
    Vf = torch.empty((B, H, T, D), device=dev, dtype=torch.float8_e4m3fn)
    _launch_bean(
        pk,
        (
            Q.contiguous().data_ptr(), K.contiguous().data_ptr(), V.contiguous().data_ptr(),
            float(1.0 / sq_f), float(1.0 / sk_f), float(1.0 / sv_f),
            Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(),
        ),
        {"N": int(Q.numel())},
    )
    qk_sc = torch.full((H,), sq_f * sk_f * scale, device=dev, dtype=torch.float32)
    v_sc = torch.full((H,), sv_f, device=dev, dtype=torch.float32)
    return Qf, Kf, Vf, qk_sc, v_sc


@dataclass
class CompiledLossyAttn:
    genome: LossyAttnCBean
    fwd_kern: Any
    pre_kern: Any
    dq_kern: Any
    dkv_kern: Any
    global_fwd_kern: Optional[Any] = None

    def _select_nsa_blocks(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Dynamic causal Top-K KV block selection (pure tensor ops, always keeps local block!)."""
        B, H, T, D = Q.shape
        bs = min(self.genome.nsa_block, T)
        while bs > 16 and T % bs != 0:
            bs //= 2
        S = T // bs
        tk_blks = min(S, max(1, self.genome.nsa_topk))
        # Reshape into blocks [B, H, S, bs, D]
        Qb = Q.view(B, H, S, bs, D)
        Kb = K.view(B, H, S, bs, D)
        Vb = V.view(B, H, S, bs, D)
        # Coarse block summaries [B, H, S, D]
        Qm = Qb.mean(dim=3)
        Km = Kb.mean(dim=3)
        # Coarse block affinity [B, H, S, S] with strict causal mask + boost self-block & sink block 0
        scores = torch.matmul(Qm.float(), Km.float().transpose(-2, -1)) * (1.0 / math.sqrt(D))
        idx_s = torch.arange(S, device=Q.device)
        causal_bad = idx_s.unsqueeze(0) > idx_s.unsqueeze(1)  # [S, S]: kv_blk > q_blk
        scores = scores.masked_fill(causal_bad, -1e9)
        # Guarantee each query block always attends to itself (diag) and sink block 0
        diag = idx_s.unsqueeze(0) == idx_s.unsqueeze(1)
        scores = scores.masked_fill(diag, 1e6)
        if self.genome.sinks > 0:
            scores[..., 0] = scores[..., 0] + 1e4
        top_idx = torch.topk(scores, tk_blks, dim=-1, largest=True, sorted=False).indices  # [B, H, S, tk_blks]
        # Gather selected KV blocks -> [B, H, S, tk_blks * bs, D]
        flat_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(B, H, S, tk_blks, bs, D)
        Kb_exp = Kb.unsqueeze(2).expand(B, H, S, S, bs, D)
        Vb_exp = Vb.unsqueeze(2).expand(B, H, S, S, bs, D)
        K_sel = torch.gather(Kb_exp, 3, flat_idx).reshape(B, H, S, tk_blks * bs, D).contiguous()
        V_sel = torch.gather(Vb_exp, 3, flat_idx).reshape(B, H, S, tk_blks * bs, D).contiguous()
        return Qb.contiguous(), K_sel, V_sel, top_idx, S, bs

    def _fwd_sw_or_dense(
        self,
        kern: Any,
        mode: str,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        scale: float,
        *,
        delayed_scales: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, T, D = Q.shape
        O = torch.empty((B, H, T, D), device=Q.device, dtype=torch.bfloat16)
        LSE = torch.empty((B, H, T), device=Q.device, dtype=torch.float32)
        dims = {"B": B, "H": H, "T": T, "D": D}
        if self.genome.fwd_dtype == "f8e4m3":
            Qf, Kf, Vf, qk_sc, v_sc = _quant_qkv_fp8(Q, K, V, scale, delayed_scales=delayed_scales)
            if mode == "dense":
                args = (Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(), qk_sc.data_ptr(), v_sc.data_ptr(), O.data_ptr(), LSE.data_ptr())
            else:
                args = (Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(), qk_sc.data_ptr(), v_sc.data_ptr(), int(self.genome.window), int(self.genome.sinks), O.data_ptr(), LSE.data_ptr())
        else:
            dt = _TORCH_DTYPE[self.genome.fwd_dtype]
            Qc = Q.to(dt).contiguous() if Q.dtype != dt else Q.contiguous()
            Kc = K.to(dt).contiguous() if K.dtype != dt else K.contiguous()
            Vc = V.to(dt).contiguous() if V.dtype != dt else V.contiguous()
            if mode == "dense":
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), float(scale), O.data_ptr(), LSE.data_ptr())
            else:
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), float(scale), int(self.genome.window), int(self.genome.sinks), O.data_ptr(), LSE.data_ptr())
        _launch_bean(kern, args, dims)
        return O, LSE

    def forward_native_fp8(
        self,
        Qf: torch.Tensor,
        Kf: torch.Tensor,
        Vf: torch.Tensor,
        qk_sc: torch.Tensor,
        v_sc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute pure-Bean FP8 FlashAttention directly on pre-quantized `(Qf, Kf, Vf)` (zero pack overhead)."""
        B, H, T, D = Qf.shape
        O = torch.empty((B, H, T, D), device=Qf.device, dtype=torch.bfloat16)
        LSE = torch.empty((B, H, T), device=Qf.device, dtype=torch.float32)
        if self.genome.mode == "head_hybrid" and self.global_fwd_kern is not None and 0 < self.genome.global_heads < H:
            gh = self.genome.global_heads
            O_g = torch.empty((B, gh, T, D), device=Qf.device, dtype=torch.bfloat16)
            LSE_g = torch.empty((B, gh, T), device=Qf.device, dtype=torch.float32)
            O_w = torch.empty((B, H - gh, T, D), device=Qf.device, dtype=torch.bfloat16)
            LSE_w = torch.empty((B, H - gh, T), device=Qf.device, dtype=torch.float32)
            Qg, Kg, Vg = Qf[:, :gh].contiguous(), Kf[:, :gh].contiguous(), Vf[:, :gh].contiguous()
            Qw, Kw, Vw = Qf[:, gh:].contiguous(), Kf[:, gh:].contiguous(), Vf[:, gh:].contiguous()
            _launch_bean(
                self.global_fwd_kern,
                (Qg.data_ptr(), Kg.data_ptr(), Vg.data_ptr(), qk_sc[:gh].contiguous().data_ptr(), v_sc[:gh].contiguous().data_ptr(), O_g.data_ptr(), LSE_g.data_ptr()),
                {"B": B, "H": gh, "T": T, "D": D},
            )
            _launch_bean(
                self.fwd_kern,
                (Qw.data_ptr(), Kw.data_ptr(), Vw.data_ptr(), qk_sc[gh:].contiguous().data_ptr(), v_sc[gh:].contiguous().data_ptr(), int(self.genome.window), int(self.genome.sinks), O_w.data_ptr(), LSE_w.data_ptr()),
                {"B": B, "H": H - gh, "T": T, "D": D},
            )
            return torch.cat([O_g, O_w], dim=1), torch.cat([LSE_g, LSE_w], dim=1)
        dims = {"B": B, "H": H, "T": T, "D": D}
        if self.genome.mode == "dense":
            args = (Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(), qk_sc.data_ptr(), v_sc.data_ptr(), O.data_ptr(), LSE.data_ptr())
        else:
            args = (Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(), qk_sc.data_ptr(), v_sc.data_ptr(), int(self.genome.window), int(self.genome.sinks), O.data_ptr(), LSE.data_ptr())
        _launch_bean(self.fwd_kern, args, dims)
        return O, LSE

    def forward_with_ctx(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        *,
        delayed_scales: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, H, T, D = Q.shape
        scale = (1.0 / math.sqrt(D)) * self.genome.temp_scale

        if self.genome.mode == "nsa_topk":
            Qb, K_sel, V_sel, top_idx, S, bs = self._select_nsa_blocks(Q, K, V)
            TK = int(K_sel.shape[3])
            BS = B * H * S
            O = torch.empty((BS, bs, D), device=Q.device, dtype=torch.bfloat16)
            LSE = torch.empty((BS, bs), device=Q.device, dtype=torch.float32)
            dims = {"BS": BS, "QB": bs, "TK": TK, "D": D}
            if self.genome.fwd_dtype == "f8e4m3":
                sq = _per_head_fp8_scale(Q)
                sk = _per_head_fp8_scale(K)
                sv = _per_head_fp8_scale(V)
                Qf = (Qb.float() / sq.view(1, H, 1, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(BS, bs, D).contiguous()
                Kf = (K_sel.float() / sk.view(1, H, 1, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(BS, TK, D).contiguous()
                Vf = (V_sel.float() / sv.view(1, H, 1, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(BS, TK, D).contiguous()
                qk_sc = (sq * sk * scale).view(1, H, 1).expand(B, H, S).reshape(BS).contiguous()
                v_sc = sv.view(1, H, 1).expand(B, H, S).reshape(BS).contiguous()
                args = (Qf.data_ptr(), Kf.data_ptr(), Vf.data_ptr(), qk_sc.data_ptr(), v_sc.data_ptr(), O.data_ptr(), LSE.data_ptr())
            else:
                dt = _TORCH_DTYPE[self.genome.fwd_dtype]
                Qc = Qb.to(dt).reshape(BS, bs, D).contiguous()
                Kc = K_sel.to(dt).reshape(BS, TK, D).contiguous()
                Vc = V_sel.to(dt).reshape(BS, TK, D).contiguous()
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), float(scale), O.data_ptr(), LSE.data_ptr())
            _launch_bean(self.fwd_kern, args, dims)
            return O.view(B, H, T, D), {"LSE": LSE, "Qb": Qb, "K_sel": K_sel, "V_sel": V_sel, "top_idx": top_idx, "S": S, "bs": bs}

        if self.genome.mode == "head_hybrid" and self.global_fwd_kern is not None and 0 < self.genome.global_heads < H:
            gh = self.genome.global_heads
            O_g, LSE_g = self._fwd_sw_or_dense(
                self.global_fwd_kern, "dense", Q[:, :gh].contiguous(), K[:, :gh].contiguous(), V[:, :gh].contiguous(), scale,
                delayed_scales=delayed_scales,
            )
            O_w, LSE_w = self._fwd_sw_or_dense(
                self.fwd_kern, "sink_window", Q[:, gh:].contiguous(), K[:, gh:].contiguous(), V[:, gh:].contiguous(), scale,
                delayed_scales=delayed_scales,
            )
            O = torch.cat([O_g, O_w], dim=1).contiguous()
            LSE = torch.cat([LSE_g, LSE_w], dim=1).contiguous()
            return O, {"LSE": LSE}

        O, LSE = self._fwd_sw_or_dense(self.fwd_kern, self.genome.mode, Q, K, V, scale, delayed_scales=delayed_scales)
        return O, {"LSE": LSE}

    def backward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        O: torch.Tensor,
        dO: torch.Tensor,
        saved: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, T, D = Q.shape
        scale = (1.0 / math.sqrt(D)) * self.genome.temp_scale
        dev = Q.device
        LSE = saved["LSE"]

        # Step 1: Delta[b, h, q] = <O, dO>
        Delta = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        _launch_bean(self.pre_kern, (O.contiguous().data_ptr(), dO.contiguous().data_ptr(), Delta.data_ptr()), {"B": B, "H": H, "T": T, "D": D})

        bdt = _TORCH_DTYPE[self.genome.bwd_dtype]
        if self.genome.mode == "nsa_topk":
            S, bs = saved["S"], saved["bs"]
            BS = B * H * S
            TK = int(saved["K_sel"].shape[3])
            Qb = saved["Qb"].to(bdt).reshape(BS, bs, D).contiguous()
            K_sel = saved["K_sel"].to(bdt).reshape(BS, TK, D).contiguous()
            V_sel = saved["V_sel"].to(bdt).reshape(BS, TK, D).contiguous()
            dOb = dO.view(BS, bs, D).to(bdt).contiguous()
            Delta_b = Delta.view(BS, bs).contiguous()
            tk_blks = TK // bs
            dims = {"BS": BS, "QB": bs, "TK": TK, "D": D}
            dQ = torch.empty((BS, bs, D), device=dev, dtype=torch.bfloat16)
            dK_sel = torch.empty((BS, TK, D), device=dev, dtype=torch.bfloat16)
            dV_sel = torch.empty((BS, TK, D), device=dev, dtype=torch.bfloat16)
            _launch_bean(self.dq_kern, (Qb.data_ptr(), K_sel.data_ptr(), V_sel.data_ptr(), dOb.data_ptr(), LSE.data_ptr(), Delta_b.data_ptr(), float(scale), dQ.data_ptr()), dims)
            _launch_bean(self.dkv_kern, (Qb.data_ptr(), K_sel.data_ptr(), V_sel.data_ptr(), dOb.data_ptr(), LSE.data_ptr(), Delta_b.data_ptr(), float(scale), dK_sel.data_ptr(), dV_sel.data_ptr()), dims)
            # Scatter-add selected block gradients back to [B, H, S, bs, D] -> [B, H, T, D]
            dK = torch.zeros((B, H, S, bs, D), device=dev, dtype=torch.float32)
            dV = torch.zeros((B, H, S, bs, D), device=dev, dtype=torch.float32)
            top_idx = saved["top_idx"]  # [B, H, S, tk_blks]
            dK_blks = dK_sel.view(B, H, S, tk_blks, bs, D).float()
            dV_blks = dV_sel.view(B, H, S, tk_blks, bs, D).float()
            for bi in range(tk_blks):
                idx_bi = top_idx[:, :, :, bi].unsqueeze(-1).unsqueeze(-1).expand(B, H, S, bs, D)
                dK.scatter_add_(2, idx_bi, dK_blks[:, :, :, bi])
                dV.scatter_add_(2, idx_bi, dV_blks[:, :, :, bi])
            return dQ.view(B, H, T, D), dK.to(torch.bfloat16).view(B, H, T, D), dV.to(torch.bfloat16).view(B, H, T, D)

        Qc = Q.to(bdt).contiguous() if Q.dtype != bdt else Q.contiguous()
        Kc = K.to(bdt).contiguous() if K.dtype != bdt else K.contiguous()
        Vc = V.to(bdt).contiguous() if V.dtype != bdt else V.contiguous()
        dOc = dO.to(bdt).contiguous() if dO.dtype != bdt else dO.contiguous()
        dQ = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dK = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dV = torch.empty((B, H, T, D), device=dev, dtype=torch.bfloat16)
        dims = {"B": B, "H": H, "T": T, "D": D}
        bwd_win = max(64, int(round(self.genome.window * self.genome.bwd_window_ratio)))
        sinks = int(self.genome.sinks)

        def _launch_dq() -> None:
            if self.genome.mode == "dense":
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), dOc.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), float(scale), dQ.data_ptr())
            else:
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), dOc.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), float(scale), bwd_win, sinks, dQ.data_ptr())
            _launch_bean(self.dq_kern, args, dims)

        def _launch_dkv() -> None:
            if self.genome.mode == "dense":
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), dOc.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), float(scale), dK.data_ptr(), dV.data_ptr())
                _launch_bean(self.dkv_kern, args, dims)
            else:
                args = (Qc.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), dOc.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), float(scale), bwd_win, dK.data_ptr(), dV.data_ptr())
                _launch_bean(self.dkv_kern, args, dims)
                if sinks > 0:
                    sk_eff = min(sinks, T)
                    k_snk = _get_dkv_sinks_kernel(self.genome.bwd_dtype, head_dim=D)
                    Ks = Kc[:, :, :sk_eff, :].contiguous()
                    Vs = Vc[:, :, :sk_eff, :].contiguous()
                    dKs = torch.empty((B, H, sk_eff, D), device=dev, dtype=torch.bfloat16)
                    dVs = torch.empty((B, H, sk_eff, D), device=dev, dtype=torch.bfloat16)
                    _launch_bean(
                        k_snk,
                        (Qc.data_ptr(), Ks.data_ptr(), Vs.data_ptr(), dOc.data_ptr(), LSE.data_ptr(), Delta.data_ptr(), float(scale), dKs.data_ptr(), dVs.data_ptr()),
                        {"B": B, "H": H, "T": T, "SK": sk_eff, "D": D},
                    )
                    dK[:, :, :sk_eff, :].copy_(dKs)
                    dV[:, :, :sk_eff, :].copy_(dVs)

        if self.genome.bwd_stream_overlap:
            s0 = torch.cuda.current_stream(dev)
            if not hasattr(self, "_bwd_s") or self._bwd_s is None or self._bwd_s.device != dev:
                self._bwd_s = torch.cuda.Stream(device=dev)
            s1 = self._bwd_s
            s1.wait_stream(s0)
            _launch_dq()
            with torch.cuda.stream(s1):
                _launch_dkv()
            s0.wait_stream(s1)
        else:
            _launch_dq()
            _launch_dkv()
        return dQ, dK, dV


def compile_lossy_attn_cbean(
    g: LossyAttnCBean,
    *,
    require_zero_spill: bool = False,
    max_regs_per_thread: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
) -> CompiledLossyAttn:
    rkw = dict(require_zero_spill=require_zero_spill, max_regs_per_thread=max_regs_per_thread, max_smem_bytes=max_smem_bytes)
    fwd_k = _compile_single_gbean(g.fwd_gbean, **rkw)
    pre_k = _compile_single_gbean(g.pre_gbean, require_zero_spill=False)
    dq_k = _compile_single_gbean(g.dq_gbean, **rkw)
    dkv_k = _compile_bean_src_with_sched(g.dkv_bean_src, g.dkv_sched, require_zero_spill=require_zero_spill)
    if max_regs_per_thread is not None and int(getattr(dkv_k, "regs", 0)) > int(max_regs_per_thread):
        raise RuntimeError(f"Register cap exceeded on dkv ({dkv_k.regs} > {max_regs_per_thread})")
    if max_smem_bytes is not None and int(getattr(dkv_k, "smem_bytes", 0)) > int(max_smem_bytes):
        raise RuntimeError(f"SMEM cap exceeded on dkv ({dkv_k.smem_bytes} > {max_smem_bytes})")
    gf_k = _compile_single_gbean(g.global_fwd_gbean, **rkw) if g.global_fwd_gbean is not None else None
    return CompiledLossyAttn(genome=g, fwd_kern=fwd_k, pre_kern=pre_k, dq_kern=dq_k, dkv_kern=dkv_k, global_fwd_kern=gf_k)


class _LossyAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, compiled: CompiledLossyAttn):
        Qc, Kc, Vc = Q.contiguous(), K.contiguous(), V.contiguous()
        O, saved = compiled.forward_with_ctx(Qc, Kc, Vc)
        ctx.compiled = compiled
        ctx.saved_attn = saved
        ctx.save_for_backward(Qc, Kc, Vc, O)
        return O

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Qc, Kc, Vc, O = ctx.saved_tensors
        dQ, dK, dV = ctx.compiled.backward(Qc, Kc, Vc, O, dO.contiguous(), ctx.saved_attn)
        return dQ, dK, dV, None


def run_lossy_attn(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, compiled: CompiledLossyAttn) -> torch.Tensor:
    return _LossyAttnFn.apply(Q, K, V, compiled)


# ============================================================================
# 4. Realistic LLM Attention Data + Live Micro-Training Probe
# ============================================================================

def make_realistic_attn_inputs(
    B: int, H: int, T: int, D: int, device: torch.device, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic LLM causal attention `(Q, K, V, dO)` with RoPE-like locality, sinks, and semantic peaks."""
    g = torch.Generator(device=device).manual_seed(seed * 997 + B * 31 + T)
    # Base low-rank smooth positional basis (mimics RoPE local affinity!)
    pos = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.linspace(0.015, 0.25, D // 2, device=device)
    ang = pos.unsqueeze(1) * freqs.unsqueeze(0)  # [T, D/2]
    pos_emb = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)  # [T, D]

    Q_f = torch.randn(B, H, T, D, generator=g, device=device) * 0.55 + 0.65 * pos_emb.view(1, 1, T, D)
    K_f = torch.randn(B, H, T, D, generator=g, device=device) * 0.55 + 0.65 * pos_emb.view(1, 1, T, D)
    V_f = torch.randn(B, H, T, D, generator=g, device=device) * 0.5

    # Strong attention sink tokens in positions 0..4 (ubiquitous in trained LLMs!)
    sink_dir = torch.randn(B, H, 1, D, generator=g, device=device) * 0.7
    Q_f = Q_f + 0.45 * sink_dir
    K_f[:, :, :4, :] = K_f[:, :, :4, :] + 1.4 * sink_dir

    # Sparse long-range retrieval keys (8 semantic anchor keys per head)
    anchor_pos = torch.linspace(16, T - 32, 8, device=device).long()
    K_f[:, :, anchor_pos, :] = K_f[:, :, anchor_pos, :] * 1.4

    dO_f = torch.randn(B, H, T, D, generator=g, device=device) * 0.5
    return (
        Q_f.to(torch.bfloat16).contiguous(),
        K_f.to(torch.bfloat16).contiguous(),
        V_f.to(torch.bfloat16).contiguous(),
        dO_f.to(torch.bfloat16).contiguous(),
    )


class _AttnProbeBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.qkv = nn.Linear(dim, 3 * dim, bias=False, dtype=torch.bfloat16)
        self.o = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.gu = nn.Linear(dim, 2 * mlp_dim, bias=False, dtype=torch.bfloat16)
        self.dn = nn.Linear(mlp_dim, dim, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor, compiled_attn: Optional[CompiledLossyAttn]) -> torch.Tensor:
        B, T, D = x.shape
        xf = x.float()
        h = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n1.float()).to(x.dtype)
        q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if compiled_attn is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = run_lossy_attn(q, k, v, compiled_attn)
        x = x + self.o(a.transpose(1, 2).contiguous().view(B, T, D))
        xf2 = x.float()
        h2 = (xf2 * torch.rsqrt(xf2.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.n2.float()).to(x.dtype)
        g, u = self.gu(h2).chunk(2, dim=-1)
        return x + self.dn(F.silu(g) * u)


class _AttnProbeTransformer(nn.Module):
    def __init__(self, vocab: int = 512, dim: int = 512, n_heads: int = 4, layers: int = 2, mlp: int = 1024) -> None:
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(vocab, dim, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList([_AttnProbeBlock(dim, n_heads, mlp) for _ in range(layers)])
        self.nf = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.lm = nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor, compiled_attn: Optional[CompiledLossyAttn]) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, compiled_attn)
        xf = x.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.nf.float()).to(x.dtype)
        return F.cross_entropy(self.lm(x).reshape(-1, self.vocab).float(), targets.reshape(-1))


class AttnMicroTrainProbe:
    """Live 20-step Transformer probe (`T=512`, `HD=128`) verifying evolved lossy attention trains cleanly!"""

    def __init__(self, device: torch.device, *, steps: int = 20, seed: int = 999) -> None:
        self.device = device
        self.steps = steps
        self.vocab = 512
        self.bs = 4
        self.seq = 512  # Long enough for window=128/256 & NSA blocks to exercise real sparsity!

        g = torch.Generator(device="cpu").manual_seed(seed)
        nxt = torch.randint(0, self.vocab, (self.vocab, 8), generator=g)
        motifs = torch.randint(0, self.vocab, (32, 16), generator=g)

        def _gen(n_seq: int) -> torch.Tensor:
            out = torch.empty((n_seq, self.seq + 1), dtype=torch.long)
            cur = torch.randint(0, self.vocab, (n_seq,), generator=g)
            out[:, 0] = cur
            t = 1
            while t < self.seq + 1:
                if t + 16 <= self.seq + 1 and (t % 32 == 1):
                    out[:, t : t + 16] = motifs[torch.randint(0, 32, (n_seq,), generator=g)]
                    cur = out[:, t + 15]
                    t += 16
                else:
                    cur = nxt[cur, torch.randint(0, 8, (n_seq,), generator=g)]
                    out[:, t] = cur
                    t += 1
            return out.to(device)

        self.train_data = _gen(80)
        self.val_data = _gen(12)
        torch.manual_seed(seed)
        m = _AttnProbeTransformer(vocab=self.vocab, dim=512, n_heads=4, layers=2, mlp=1024).to(device)
        self.init_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        self.init_val_loss, self.base_val_loss, self.base_ms = self._run(None)

    def _run(self, compiled_attn: Optional[CompiledLossyAttn]) -> Tuple[float, float, float]:
        model = _AttnProbeTransformer(vocab=self.vocab, dim=512, n_heads=4, layers=2, mlp=1024).to(self.device)
        model.load_state_dict({k: v.clone() for k, v in self.init_sd.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.02, fused=True)

        def _val() -> float:
            with torch.no_grad():
                return float(model(self.val_data[:, :-1], self.val_data[:, 1:], None).item())

        v0 = _val()
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        for s in range(self.steps):
            off = (s * self.bs) % (self.train_data.shape[0] - self.bs + 1)
            xb = self.train_data[off : off + self.bs, :-1]
            yb = self.train_data[off : off + self.bs, 1:]
            opt.zero_grad(set_to_none=True)
            loss = model(xb, yb, compiled_attn)
            if not torch.isfinite(loss).item():
                return v0, float("inf"), (time.perf_counter() - t0) * 1000.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        v1 = _val()
        return v0, v1, elapsed_ms

    def probe(self, compiled_attn: CompiledLossyAttn) -> Tuple[float, float, bool]:
        v0, v1, _ = self._run(compiled_attn)
        if not math.isfinite(v1):
            return float("inf"), float("inf"), False
        delta = v1 - self.base_val_loss
        trainable = (v1 < v0 - 0.10) and (delta <= 0.50)
        return round(v1, 4), round(delta, 4), bool(trainable)


# ============================================================================
# 5. Evaluator & Evolution Loop vs PyTorch FlashAttention-2
# ============================================================================

@dataclass
class LossyAttnRecord:
    fingerprint: str
    desc: str
    genome: Dict[str, Any]
    fwd_speedup: float              # Geomean(FA2 fwd ms / pure-Bean e2e bf16->bf16 fwd ms)
    fb_speedup: float               # Geomean(FA2 fwd+bwd ms / pure-Bean fwd+bwd ms)
    fwd_rel_rmse: float
    fwd_cosine: float
    bwd_max_rmse: float
    bwd_min_cosine: float
    max_all_rmse: float
    min_all_cosine: float
    feasible: bool                  # max_all_rmse <= max_error AND min_all_cosine >= min_cosine
    fwd_feasible: bool              # fwd_rel_rmse <= max_error AND fwd_cosine >= min_cosine
    micro_val_loss: Optional[float]
    micro_loss_delta: Optional[float]
    trainable: bool
    mean_bean_fwd_ms: float
    mean_fa2_fwd_ms: float
    mean_bean_fb_ms: float
    mean_fa2_fb_ms: float
    compile_s: float
    tag: str = ""
    native_fwd_speedup: float = 0.0 # Geomean(FA2 fwd ms / pure-Bean native FP8 fwd ms, 0 pack overhead)


def evaluate_lossy_attn_cbean(
    g: LossyAttnCBean,
    *,
    shape_data: Dict[str, Any],
    flush_buf: torch.Tensor,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    probe: Optional[AttnMicroTrainProbe] = None,
    bench_iters: int = 8,
    require_zero_spill: bool = False,
    constraints: Any = None,
    precompiled: Optional[Tuple[CompiledLossyAttn, float]] = None,
    multi_fidelity: bool = True,
    tag: str = "",
) -> LossyAttnRecord:
    if precompiled is not None:
        compiled, compile_s = precompiled
    else:
        t0 = time.perf_counter()
        compiled = compile_lossy_attn_cbean(
            g,
            require_zero_spill=require_zero_spill,
            max_regs_per_thread=getattr(constraints, "max_regs_per_thread", None) if constraints is not None else None,
            max_smem_bytes=getattr(constraints, "max_smem_bytes", None) if constraints is not None else None,
        )
        compile_s = time.perf_counter() - t0

    fwd_spds: List[float] = []
    nat_fwd_spds: List[float] = []
    fb_spds: List[float] = []
    b_f_ms: List[float] = []
    fa_f_ms: List[float] = []
    b_fb_ms: List[float] = []
    fa_fb_ms: List[float] = []

    o_rmses, o_coss = [], []
    bwd_rmses, bwd_coss = [], []
    all_finite = True

    for s_idx, (role, (B, H, T, D, Q, K, V, dO, O_ref, dQ_ref, dK_ref, dV_ref, fa_fwd, fa_fb)) in enumerate(shape_data.items()):
        d_sc = (
            max(float(Q.abs().max().float().item()) / 448.0, 1e-6),
            max(float(K.abs().max().float().item()) / 448.0, 1e-6),
            max(float(V.abs().max().float().item()) / 448.0, 1e-6),
        )
        O, sv = compiled.forward_with_ctx(Q, K, V, delayed_scales=d_sc)
        dQ, dK, dV = compiled.backward(Q, K, V, O, dO, sv)
        torch.cuda.synchronize(Q.device)

        if not (torch.isfinite(O).all().item() and torch.isfinite(dQ).all().item() and torch.isfinite(dK).all().item() and torch.isfinite(dV).all().item()):
            all_finite = False
            o_rmses.append(99.0); o_coss.append(0.0)
            bwd_rmses.append(99.0); bwd_coss.append(0.0)
            break

        ro, co = _error_metrics(O, O_ref)
        rdq, cdq = _error_metrics(dQ, dQ_ref)
        rdk, cdk = _error_metrics(dK, dK_ref)
        rdv, cdv = _error_metrics(dV, dV_ref)
        o_rmses.append(ro); o_coss.append(co)
        bwd_rmses.append(max(rdq, rdk, rdv))
        bwd_coss.append(min(cdq, cdk, cdv))

        def _fb_call() -> None:
            o_, sv_ = compiled.forward_with_ctx(Q, K, V, delayed_scales=d_sc)
            compiled.backward(Q, K, V, o_, dO, sv_)

        # Tier-1 Multi-Fidelity ASHA early screen: skip full multi-shape L2-flushed timing when
        # forward accuracy is far outside gate (still give fast 3-iter speed feedback to surrogate!)
        if multi_fidelity and s_idx == 0 and (ro > max_error * 1.45 or co < min_cosine - 0.15):
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            _fb_call()
            ev0.record()
            for _ in range(3):
                _fb_call()
            ev1.record()
            torch.cuda.synchronize(Q.device)
            fb_ms = max(ev0.elapsed_time(ev1) / 3.0, 1e-4)
            f_ms = fb_ms * 0.35
            fwd_spds.append(fa_fwd / max(f_ms, 1e-6))
            nat_fwd_spds.append(fa_fwd / max(f_ms, 1e-6))
            fb_spds.append(fa_fb / max(fb_ms, 1e-6))
            b_f_ms.append(f_ms); fa_f_ms.append(fa_fwd)
            b_fb_ms.append(fb_ms); fa_fb_ms.append(fa_fb)
            break

        f_ms = _bench_l2_flushed_ms(lambda: compiled.forward_with_ctx(Q, K, V, delayed_scales=d_sc), flush_buf, warmup=2, iters=bench_iters)
        if g.fwd_dtype == "f8e4m3" and g.mode != "nsa_topk":
            Qf, Kf, Vf, qk_sc, v_sc = _quant_qkv_fp8(Q, K, V, (1.0 / math.sqrt(D)) * g.temp_scale, delayed_scales=d_sc)
            nf_ms = _bench_l2_flushed_ms(lambda: compiled.forward_native_fp8(Qf, Kf, Vf, qk_sc, v_sc), flush_buf, warmup=2, iters=bench_iters)
        else:
            nf_ms = f_ms

        fb_ms = _bench_l2_flushed_ms(_fb_call, flush_buf, warmup=2, iters=bench_iters)
        fwd_spds.append(fa_fwd / max(f_ms, 1e-6))
        nat_fwd_spds.append(fa_fwd / max(nf_ms, 1e-6))
        fb_spds.append(fa_fb / max(fb_ms, 1e-6))
        b_f_ms.append(f_ms); fa_f_ms.append(fa_fwd)
        b_fb_ms.append(fb_ms); fa_fb_ms.append(fa_fb)

    mean_ro = sum(o_rmses) / len(o_rmses)
    mean_co = sum(o_coss) / len(o_coss)
    mean_rb = sum(bwd_rmses) / len(bwd_rmses)
    mean_cb = sum(bwd_coss) / len(bwd_coss)
    max_all_r = max(mean_ro, mean_rb)
    min_all_c = min(mean_co, mean_cb)

    fwd_feas = bool(all_finite and mean_ro <= max_error and mean_co >= min_cosine)
    feasible = bool(all_finite and max_all_r <= max_error and min_all_c >= min_cosine)

    def _gm(xs: List[float]) -> float:
        return math.exp(sum(math.log(max(x, 1e-6)) for x in xs) / max(1, len(xs))) if xs else 0.0

    micro_vl: Optional[float] = None
    micro_dl: Optional[float] = None
    trainable = False
    # Probe every candidate that passes Fwd gate (even if bwd is slightly looser, real trainability decides!)
    if fwd_feas and probe is not None:
        try:
            micro_vl, micro_dl, trainable = probe.probe(compiled)
        except Exception:
            micro_vl, micro_dl, trainable = float("inf"), float("inf"), False

    return LossyAttnRecord(
        fingerprint=g.fingerprint(),
        desc=g.short_desc(),
        genome=g.to_dict(),
        fwd_speedup=round(_gm(fwd_spds), 4),
        fb_speedup=round(_gm(fb_spds), 4),
        fwd_rel_rmse=round(mean_ro, 4),
        fwd_cosine=round(mean_co, 4),
        bwd_max_rmse=round(mean_rb, 4),
        bwd_min_cosine=round(mean_cb, 4),
        max_all_rmse=round(max_all_r, 4),
        min_all_cosine=round(min_all_c, 4),
        feasible=feasible,
        fwd_feasible=fwd_feas,
        micro_val_loss=micro_vl,
        micro_loss_delta=micro_dl,
        trainable=trainable,
        mean_bean_fwd_ms=round(sum(b_f_ms) / max(1, len(b_f_ms)), 3),
        mean_fa2_fwd_ms=round(sum(fa_f_ms) / max(1, len(fa_f_ms)), 3),
        mean_bean_fb_ms=round(sum(b_fb_ms) / max(1, len(b_fb_ms)), 3),
        mean_fa2_fb_ms=round(sum(fa_fb_ms) / max(1, len(fa_fb_ms)), 3),
        compile_s=round(compile_s, 3),
        tag=tag,
        native_fwd_speedup=round(_gm(nat_fwd_spds), 4),
    )


def compute_attn_pareto(records: Sequence[LossyAttnRecord]) -> List[LossyAttnRecord]:
    pool = [r for r in records if r.fwd_feasible]
    if not pool:
        pool = list(records)
    by_fp: Dict[str, LossyAttnRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.fb_speedup > prev.fb_speedup:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[LossyAttnRecord] = []
    for a in uniq:
        dominated = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            if (
                b.fb_speedup >= a.fb_speedup
                and b.fwd_rel_rmse <= a.fwd_rel_rmse
                and (b.fb_speedup > a.fb_speedup or b.fwd_rel_rmse < a.fwd_rel_rmse)
                and (b.trainable or not a.trainable)
            ):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda r: (r.fwd_rel_rmse, -r.fb_speedup))
    return front


def export_attn_cbean_winners(records: Sequence[LossyAttnRecord], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []
    for i, r in enumerate(records[:8]):
        g = LossyAttnCBean.from_dict(r.genome)
        cap = g.to_cbean_capsule(name=f"attn_pareto_{i:02d}_{r.fingerprint[:8]}")
        txt = format_cbean(cap)
        parse_cbean_text(txt)
        p = out_dir / f"attn_pareto_{i:02d}_{r.fingerprint[:8]}.cbean"
        p.write_text(txt, encoding="utf-8")
        exported.append(p)
    return exported


def _attn_mechanism(g: LossyAttnCBean) -> str:
    return f"{g.mode}_{g.fwd_dtype}_{g.bwd_dtype}"


def _attn_features(g: LossyAttnCBean) -> List[float]:
    from gemm.sparse_evo.free_rein import _pad_qvec, gbean_bytecode_features
    m_oh = [1.0 if g.mode == m else 0.0 for m in ATTN_MODES]
    fdt_oh = [1.0 if g.fwd_dtype == d else 0.0 for d in ("bf16", "f16", "f8e4m3")]
    bdt_oh = [1.0 if g.bwd_dtype == d else 0.0 for d in ("bf16", "f16")]
    dkv_q = [float(g.dkv_sched[i]) if i < len(g.dkv_sched) else 0.0 for i in range(10)]
    return (
        m_oh
        + fdt_oh
        + bdt_oh
        + [
            float(g.window),
            float(g.sinks),
            float(g.nsa_block),
            float(g.nsa_topk),
            float(g.global_heads),
            float(g.softcap),
            float(g.temp_scale),
            float(g.bwd_window_ratio),
            1.0 if g.bwd_stream_overlap else 0.0,
        ]
        + _pad_qvec(g.fwd_gbean, 10)
        + dkv_q
        + gbean_bytecode_features(g.fwd_gbean)
    )


def _mutate_attn_schedule_only(
    g: LossyAttnCBean,
    rng: random.Random,
    *,
    constraints: Any = None,
) -> LossyAttnCBean:
    ac = getattr(constraints, "allowed_cores", None) if constraints is not None else None
    m_kw = dict(allowed_cores=ac, allow_bytecode_mutation=False, allow_const_mutation=False)
    which = rng.choice(("fwd_gbean", "dq_gbean", "dkv_sched"))
    if which == "dkv_sched":
        return replace(g, dkv_sched=_mutate_bean_sched(g.dkv_bean_src, g.dkv_sched, rng))
    return replace(g, **{which: mutate_gbean_v2(getattr(g, which), rng, **m_kw)})


def run_lossy_attn_evolution(
    *,
    budget: int = 80,
    time_budget_s: Optional[float] = None,
    max_error: float = 0.50,
    min_cosine: float = 0.90,
    full_isa: bool = False,
    fp8_only: bool = False,
    constraints: Any = None,
    optimizer: Any = None,
    compile_workers: int = 4,
    multi_fidelity: bool = True,
    shapes: Sequence[Tuple[str, int, int, int, int]] = DEFAULT_ATTN_SHAPES,
    device: str = "cuda:0",
    seed: int = 20261223,
    require_zero_spill: bool = False,
    bench_iters: int = 8,
    run_micro_probe: bool = True,
    out_json: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evolve joint trainable `(Fwd, dQ, dK, dV)` pure-Bean `.cbean` lossy attention vs PyTorch FlashAttention-2."""
    t_start = time.perf_counter()
    dev = torch.device(device)
    rng = random.Random(seed)
    head_dim = int(shapes[0][4])

    with torch.cuda.device(dev):
        cap_cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cap_cc[0]}{cap_cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)

        shape_data: Dict[str, Any] = {}
        for idx_s, (role, B, H, T, D) in enumerate(shapes):
            Q, K, V, dO = make_realistic_attn_inputs(B, H, T, D, dev, seed + idx_s * 73)
            Qr = Q.detach().clone().requires_grad_(True)
            Kr = K.detach().clone().requires_grad_(True)
            Vr = V.detach().clone().requires_grad_(True)
            O_ref = F.scaled_dot_product_attention(Qr, Kr, Vr, is_causal=True)
            O_ref.backward(dO)
            dQ_ref, dK_ref, dV_ref = Qr.grad.detach().float(), Kr.grad.detach().float(), Vr.grad.detach().float()
            O_ref_f = O_ref.detach().float()

            fa_fwd = _bench_l2_flushed_ms(
                lambda Q=Q, K=K, V=V: F.scaled_dot_product_attention(Q, K, V, is_causal=True),
                flush_buf, warmup=3, iters=max(bench_iters, 10),
            )

            def _fa_fb(Q=Q, K=K, V=V, dO=dO) -> None:
                with torch.enable_grad():
                    q_ = Q.detach().requires_grad_(True)
                    k_ = K.detach().requires_grad_(True)
                    v_ = V.detach().requires_grad_(True)
                    o_ = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
                    o_.backward(dO)

            fa_fb = _bench_l2_flushed_ms(_fa_fb, flush_buf, warmup=3, iters=max(bench_iters, 10))
            shape_data[role] = (B, H, T, D, Q, K, V, dO, O_ref_f, dQ_ref, dK_ref, dV_ref, fa_fwd, fa_fb)

        probe = AttnMicroTrainProbe(dev, steps=20, seed=seed + 17) if run_micro_probe else None

        if verbose:
            lim_s = f"{time_budget_s:.0f}s wall-clock" if time_budget_s is not None else f"{budget} evals"
            print(f"[lossy-attn] GPU={gpu_name} ({arch}) | budget={lim_s} | gate: rmse<={max_error:.2f} & cos>={min_cosine:.2f}")
            for role, tup in shape_data.items():
                B, H, T, D = tup[:4]
                print(f"[lossy-attn]   {role:10s} (B={B},H={H},T={T},D={D}): FA2 fwd={tup[12]:.3f} ms | fwd+bwd={tup[13]:.3f} ms")
            if probe is not None:
                print(
                    f"[lossy-attn]   Micro-train probe (20 steps, T=512): init={probe.init_val_loss:.4f} -> "
                    f"FA2={probe.base_val_loss:.4f} ({probe.base_ms:.0f} ms)"
                )

        records: List[LossyAttnRecord] = []
        archive: Dict[Tuple[int, int, int], Tuple[LossyAttnCBean, LossyAttnRecord]] = {}
        seen: set[str] = set()
        n_failed = 0

        def _niche(rec: LossyAttnRecord) -> Tuple[int, int, int]:
            c_bin = min(20, max(0, int(round(rec.fwd_cosine * 20.0))))
            r_bin = min(10, max(0, int(rec.fwd_rel_rmse / 0.05)))
            t_bin = 2 if rec.trainable else (1 if rec.fwd_feasible else 0)
            return (t_bin, c_bin, r_bin)

        def _register(cand: LossyAttnCBean, rec: LossyAttnRecord) -> None:
            records.append(rec)
            nk = _niche(rec)
            prev = archive.get(nk)
            if prev is None or rec.fb_speedup > prev[1].fb_speedup:
                archive[nk] = (cand, rec)

        if out_json is not None and out_json.exists():
            try:
                prev_d = json.loads(out_json.read_text(encoding="utf-8"))
                for rd in prev_d.get("all_records", []):
                    c_r = LossyAttnCBean.from_dict(rd["genome"])
                    r_r = LossyAttnRecord(**rd)
                    seen.add(r_r.fingerprint)
                    _register(c_r, r_r)
                n_failed = int(prev_d.get("n_failed", 0))
                if verbose and records:
                    print(f"[lossy-attn] Resumed {len(records)} prior evals from {out_json}")
            except Exception:
                pass

        eff_fp8 = bool(
            fp8_only or (
                constraints is not None
                and getattr(constraints, "allowed_dtypes", None) is not None
                and tuple(constraints.allowed_dtypes) == ("f8e4m3",)
            )
        )
        raw_seeds = (
            _seed_fp8_attn_population(head_dim=head_dim, full_isa=full_isa)
            if eff_fp8
            else _seed_attn_population(head_dim=head_dim, full_isa=full_isa)
        )
        seeds = _filter_attn_seeds(raw_seeds, head_dim=head_dim, full_isa=full_isa, fp8_only=eff_fp8, constraints=constraints)
        eff_zero_spill = bool(require_zero_spill or (getattr(constraints, "require_zero_spill", False) if constraints is not None else False))

        from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

        allow_asym_c = bool(getattr(constraints, "allow_asymmetric_bwd", True)) if constraints is not None else True
        allow_cm_c = bool(getattr(constraints, "allow_const_mutation", True)) if constraints is not None else True

        def _attn_cget(g: LossyAttnCBean) -> List[float]:
            return [float(g.temp_scale), float(g.bwd_window_ratio)]

        def _attn_cset(g: LossyAttnCBean, v: Sequence[float]) -> LossyAttnCBean:
            ts = round(max(0.75, min(1.35, float(v[0]))), 4)
            bw = round(max(0.50, min(1.0, float(v[1]))), 3) if allow_asym_c else 1.0
            return replace(g, temp_scale=ts, bwd_window_ratio=bw)

        space = EvolutionSpace(
            seeds=seeds,
            fingerprint_fn=lambda g: g.fingerprint(),
            mutate_fn=lambda g, r: mutate_lossy_attn_cbean(
                g, r, head_dim=head_dim, full_isa=full_isa, fp8_only=eff_fp8, constraints=constraints
            ),
            crossover_fn=crossover_lossy_attn_cbean,
            schedule_mutate_fn=lambda g, r: _mutate_attn_schedule_only(g, r, constraints=constraints),
            mechanism_fn=_attn_mechanism,
            features_fn=_attn_features,
            continuous_get_fn=(_attn_cget if allow_cm_c else None),
            continuous_set_fn=(_attn_cset if allow_cm_c else None),
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)
        for c_r, r_r in archive.values():
            opt.seed_existing(
                c_r,
                CandidateOutcome(
                    fingerprint=r_r.fingerprint,
                    fitness=float(r_r.fb_speedup),
                    error=float(r_r.fwd_rel_rmse),
                    cosine=float(r_r.fwd_cosine),
                    feasible=bool(r_r.fwd_feasible),
                    trainable=bool(r_r.trainable),
                    mechanism=_attn_mechanism(c_r),
                    payload=r_r,
                ),
            )

        def _save_ckpt() -> Dict[str, Any]:
            from cubeans.evolve.api import describe_evolution_boundaries
            pareto = compute_attn_pareto(records)
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "lossy_attn_cbean",
                "cbean_version": 1,
                "search_space_transparency": describe_evolution_boundaries(
                    "lossy_sdpa", full_isa=full_isa, max_error=max_error,
                    min_cosine=min_cosine, require_zero_spill=eff_zero_spill, constraints=constraints,
                ),
                "optimizer_stats": opt.stats(),
                "max_error": max_error,
                "min_cosine": min_cosine,
                "time_budget_s": time_budget_s,
                "shapes": [list(s) for s in shapes],
                "n_evaluated": len(records),
                "n_fwd_feasible": sum(1 for r in records if r.fwd_feasible),
                "n_full_feasible": sum(1 for r in records if r.feasible),
                "n_trainable": sum(1 for r in records if r.trainable),
                "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "micro_baseline_val_loss": probe.base_val_loss if probe is not None else None,
                "pareto_front": [asdict(r) for r in pareto],
                "all_records": [asdict(r) for r in records],
            }
            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                try:
                    export_attn_cbean_winners(pareto, out_json.parent / f"lossy_attn_winners_{arch}")
                except Exception:
                    pass
            return payload

        def _budget_ok() -> bool:
            if time_budget_s is not None:
                return (time.perf_counter() - t_start) < time_budget_s
            return len(records) < budget

        max_regs_c = getattr(constraints, "max_regs_per_thread", None) if constraints is not None else None
        max_smem_c = getattr(constraints, "max_smem_bytes", None) if constraints is not None else None

        def _compile_attn_task(cand: LossyAttnCBean) -> Tuple[Optional[CompiledLossyAttn], float, Optional[Exception]]:
            try:
                t0 = time.perf_counter()
                comp = compile_lossy_attn_cbean(
                    cand,
                    require_zero_spill=eff_zero_spill,
                    max_regs_per_thread=max_regs_c,
                    max_smem_bytes=max_smem_c,
                )
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            while _budget_ok():
                rem = n_workers if time_budget_s is not None else max(1, min(n_workers, budget - len(records)))
                batch = opt.ask_batch(rem)
                if not batch:
                    break
                if len(batch) > 1 and n_workers > 1:
                    comp_res = list(pool.map(lambda it: _compile_attn_task(it[0]), batch))
                else:
                    comp_res = [_compile_attn_task(it[0]) for it in batch]

                for (cand, tag), (comp, c_s, c_err) in zip(batch, comp_res):
                    if not _budget_ok():
                        break
                    fp = cand.fingerprint()
                    seen.add(fp)
                    if c_err is not None or comp is None:
                        n_failed += 1
                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0,
                                feasible=False, trainable=False, mechanism=_attn_mechanism(cand), failed=True,
                            ),
                        )
                        continue

                    try:
                        rec = evaluate_lossy_attn_cbean(
                            cand,
                            shape_data=shape_data,
                            flush_buf=flush_buf,
                            max_error=max_error,
                            min_cosine=min_cosine,
                            probe=probe,
                            bench_iters=bench_iters,
                            require_zero_spill=eff_zero_spill,
                            constraints=constraints,
                            precompiled=(comp, c_s),
                            multi_fidelity=multi_fidelity,
                            tag=tag,
                        )
                    except Exception:
                        n_failed += 1
                        opt.tell(
                            cand,
                            CandidateOutcome(
                                fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0,
                                feasible=False, trainable=False, mechanism=_attn_mechanism(cand), failed=True,
                            ),
                        )
                        continue

                    _register(cand, rec)
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=rec.fingerprint,
                            fitness=float(rec.fb_speedup),
                            error=float(rec.fwd_rel_rmse),
                            cosine=float(rec.fwd_cosine),
                            feasible=bool(rec.fwd_feasible),
                            trainable=bool(rec.trainable),
                            mechanism=_attn_mechanism(cand),
                            payload=rec,
                        ),
                    )

                    if verbose and (
                        len(records) <= 10
                        or rec.trainable
                        or (rec.fwd_feasible and rec.fb_speedup >= 1.25)
                        or len(records) % 10 == 0
                    ):
                        elapsed = time.perf_counter() - t_start
                        flag = "TRAIN" if rec.trainable else ("FEAS " if rec.fwd_feasible else "skip ")
                        dl = f"dL={rec.micro_loss_delta:+.3f}" if rec.micro_loss_delta is not None else "dL=--"
                        print(
                            f"[lossy-attn] #{len(records):03d} ({elapsed:6.1f}s) [{flag}] "
                            f"nat={rec.native_fwd_speedup:4.2f}x fwd={rec.fwd_speedup:4.2f}x fb={rec.fb_speedup:4.2f}x FA2 | "
                            f"O(r={rec.fwd_rel_rmse:.3f},c={rec.fwd_cosine:.4f}) "
                            f"B(r={rec.bwd_max_rmse:.3f},c={rec.bwd_min_cosine:.4f}) {dl} | {rec.desc}",
                            flush=True,
                        )

                    if out_json is not None and len(records) % 15 == 0:
                        _save_ckpt()
                    if len(records) % 30 == 0:
                        torch.cuda.empty_cache()

        payload = _save_ckpt()
        if verbose:
            pf = payload["pareto_front"]
            print(
                f"\n[lossy-attn] Done in {payload['elapsed_s']:.1f}s: "
                f"{payload['n_evaluated']} evals, {payload['n_fwd_feasible']} fwd-feas, "
                f"{payload['n_full_feasible']} full-feas, {payload['n_trainable']} trainable, "
                f"{len(pf)} Pareto points, {n_failed} failed"
            )
            for i, p in enumerate(pf):
                tr = "TRAIN" if p["trainable"] else "FEAS"
                dl = f"dL={p['micro_loss_delta']:+.3f}" if p["micro_loss_delta"] is not None else ""
                print(
                    f"  P{i:02d} [{tr}] nat={p.get('native_fwd_speedup', 0):4.2f}x fwd={p['fwd_speedup']:4.2f}x fb={p['fb_speedup']:4.2f}x FA2 "
                    f"O(r={p['fwd_rel_rmse']:.3f},c={p['fwd_cosine']:.4f}) "
                    f"B(r={p['bwd_max_rmse']:.3f},c={p['bwd_min_cosine']:.4f}) {dl:10s} | {p['desc']}"
                )
        return payload
