#!/usr/bin/env python3
"""3-Minute Falsification Test on Real Out-of-Sample WikiText-103 (Llama-609M, T=8192):
100% Pure-Bean **Exact Dense Forward + Unbiased Rotating (dQ || dK || dV) Backward** SDPA
(`pers_bias = 0.003`, 100% exact 1-token forward softmax!) — isolated with cuBLAS AND combined
with our Pure-Bean Unbiased GEMM (`P08` U50/U50 and `P10` U25/U12) for a **100% Pure-Bean
GEMM + SDPA Llama-609M (T=8192)** training benchmark vs `PyTorch torch.compile(fullgraph) + FA2`!
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.cbean_dag import _encode_v2_cached
from cubeans.evolve.global_sdpa_fb import (
    _seed_sdpa_bwd_tc_sched,
    compile_global_sdpa_fb,
    make_blank_slate_global_sdpa_fb_cbean,
)
from cubeans.evolve.unbiased_gemm_fb import compile_unbiased_gemm_fb
from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import _compile_single_gbean

ensure_bean_on_path()
from bean_cbean import parse_cbean_text
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_llama_gemm_only_fa2 import _precompute_rope
from bench_llama_wikitext_wallclock import eval_val_loss, load_wikitext103_bytes
from bench_native_unbiased_wikitext import NativeUGemmLinear, _PHASE, _UGEMM_REG, register_ugemm


# ============================================================================
# 1. Pure-Bean Exact-Fwd + Unbiased Rotating (dQ || dK || dV) SDPA Custom Op
# ============================================================================

class PureBeanUnbiasedSDPA:
    """100% Pure-Bean Exact Dense Forward (`O, LSE`) + Unbiased Rotating `1/R x R` Backward (`dQ || dK || dV`)."""

    def __init__(self, dev: torch.device):
        self.dense = compile_global_sdpa_fb(make_blank_slate_global_sdpa_fb_cbean())
        src_dq = """bean usdpa_dq(Q: bf16[B, H, T, D], K: bf16[B, H, TK, D], V: bf16[B, H, TK, D], dO: bf16[B, H, T, D], LSE: f32[B, H, T], Delta: f32[B, H, T], scale: f32, stride_k: i32, phase: i32, gain: f32) -> (dQ: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par q in 0..T {
    let dq_vec = tile_fold kr in 0..TK using SumVec(D) {
      let s = contract(Q[b, h, q, :], K[b, h, kr, :]^T) * scale
      let dp = contract(dO[b, h, q, :], V[b, h, kr, :]^T)
      let p = exp(s - LSE[b, h, q])
      let ds = p * (dp - Delta[b, h, q]) * scale * gain
      mask(kr * stride_k + phase <= q, ds * K[b, h, kr, :], absent)
    }
    par d in 0..D { dQ[b, h, q, d] := bf16(dq_vec[d]) }
  } } }
}"""
        src_dk = """bean usdpa_dk(Q: bf16[B, H, TQ, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], dO: bf16[B, H, TQ, D], LSE: f32[B, H, TQ], Delta: f32[B, H, TQ], scale: f32, stride_q: i32, phase: i32, gain: f32) -> (dK: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dk_vec = tile_fold qr in 0..TQ using SumVec(D) {
      let s = contract(K[b, h, kv, :], Q[b, h, qr, :]^T) * scale
      let dp = contract(V[b, h, kv, :], dO[b, h, qr, :]^T)
      let p = exp(s - LSE[b, h, qr])
      let ds = p * (dp - Delta[b, h, qr]) * scale * gain
      mask(qr * stride_q + phase >= kv, ds * Q[b, h, qr, :], absent)
    }
    par d in 0..D { dK[b, h, kv, d] := bf16(dk_vec[d]) }
  } } }
}"""
        src_dv = """bean usdpa_dv(Q: bf16[B, H, TQ, D], K: bf16[B, H, T, D], dO: bf16[B, H, TQ, D], LSE: f32[B, H, TQ], scale: f32, stride_q: i32, phase: i32, gain: f32) -> (dV: bf16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par kv in 0..T {
    let dv_vec = tile_fold qr in 0..TQ using SumVec(D) {
      let s = contract(K[b, h, kv, :], Q[b, h, qr, :]^T) * scale
      let p = exp(s - LSE[b, h, qr]) * gain
      mask(qr * stride_q + phase >= kv, p * dO[b, h, qr, :], absent)
    }
    par d in 0..D { dV[b, h, kv, d] := bf16(dv_vec[d]) }
  } } }
}"""
        self.k_dq = _compile_single_gbean(_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dq, prefer_fast_tc=True, full_isa=True)))
        self.k_dk = _compile_single_gbean(_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dk, prefer_fast_tc=True, full_isa=True)))
        self.k_dv = _compile_single_gbean(_seed_sdpa_bwd_tc_sched(_encode_v2_cached(src_dv, prefer_fast_tc=True, full_isa=True)))
        self.k_pre = self.dense.kernels["bwd_pre"]
        self.s_dk = torch.cuda.Stream(dev)
        self.s_dv = torch.cuda.Stream(dev)
        self.ev_p = torch.cuda.Event()
        self.ev_k = torch.cuda.Event()
        self.ev_v = torch.cuda.Event()
        self.phase = 0

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sc = 1.0 / math.sqrt(float(Q.shape[-1]))
        O, LSE, _, _ = self.dense.forward(Q.contiguous(), K.contiguous(), V.contiguous(), sc)
        return O.clone(), LSE.clone()

    def backward(
        self, dO: torch.Tensor, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, O: torch.Tensor, LSE: torch.Tensor, R: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = Q.device
        B, H, T, D = (int(x) for x in Q.shape)
        sc = 1.0 / math.sqrt(float(D))
        ph = self.phase % R
        self.phase += 1

        dOc, Qc, Kc, Vc, Oc, LSEc = dO.contiguous(), Q.contiguous(), K.contiguous(), V.contiguous(), O.contiguous(), LSE.contiguous()
        Delta = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        dQ = torch.empty_like(Qc)
        dK = torch.empty_like(Kc)
        dV = torch.empty_like(Vc)

        s0 = torch.cuda.current_stream(dev)
        # Delta via pure-Bean bwd_pre
        dims_base = {"B": B, "H": H, "T": T, "D": D}
        dvp = tuple(dims_base[d] for d in self.k_pre.dim_names)
        grp = tuple(int(f(*dvp)) for f in self.k_pre._grid_fns)
        self.k_pre._fn(Oc.data_ptr(), dOc.data_ptr(), Delta.data_ptr(), *dvp, *grp, s0.cuda_stream)

        TS = T // R
        Qs = Qc[:, :, ph::R, :].contiguous()
        Ks = Kc[:, :, ph::R, :].contiguous()
        Vs = Vc[:, :, ph::R, :].contiguous()
        dOs = dOc[:, :, ph::R, :].contiguous()
        LSEs = LSEc[:, :, ph::R].contiguous()
        Dels = Delta[:, :, ph::R].contiguous()

        dq_dims = {"B": B, "H": H, "T": T, "TK": TS, "D": D}
        dk_dims = {"B": B, "H": H, "T": T, "TQ": TS, "D": D}

        self.ev_p.record(s0)
        self.s_dk.wait_event(self.ev_p)
        self.s_dv.wait_event(self.ev_p)

        # dQ || dK || dV concurrently across 3 streams!
        dvq = tuple(dq_dims[d] for d in self.k_dq.dim_names)
        grq = tuple(int(f(*dvq)) for f in self.k_dq._grid_fns)
        self.k_dq._fn(Qc.data_ptr(), Ks.data_ptr(), Vs.data_ptr(), dOc.data_ptr(), LSEc.data_ptr(), Delta.data_ptr(), float(sc), int(R), int(ph), float(R), dQ.data_ptr(), *dvq, *grq, s0.cuda_stream)

        dvk = tuple(dk_dims[d] for d in self.k_dk.dim_names)
        grk = tuple(int(f(*dvk)) for f in self.k_dk._grid_fns)
        self.k_dk._fn(Qs.data_ptr(), Kc.data_ptr(), Vc.data_ptr(), dOs.data_ptr(), LSEs.data_ptr(), Dels.data_ptr(), float(sc), int(R), int(ph), float(R), dK.data_ptr(), *dvk, *grk, self.s_dk.cuda_stream)
        self.ev_k.record(self.s_dk)

        dvv = tuple(dk_dims[d] for d in self.k_dv.dim_names)
        grv = tuple(int(f(*dvv)) for f in self.k_dv._grid_fns)
        self.k_dv._fn(Qs.data_ptr(), Kc.data_ptr(), dOs.data_ptr(), LSEs.data_ptr(), float(sc), int(R), int(ph), float(R), dV.data_ptr(), *dvv, *grv, self.s_dv.cuda_stream)
        self.ev_v.record(self.s_dv)

        s0.wait_event(self.ev_k)
        s0.wait_event(self.ev_v)
        return dQ, dK, dV


_USDPA: Optional[PureBeanUnbiasedSDPA] = None


@torch.library.custom_op("cubeans::usdpa_fwd", mutates_args=())
def _usdpa_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, R: int) -> Tuple[torch.Tensor, torch.Tensor]:
    assert _USDPA is not None
    return _USDPA.forward(q, k, v)


@_usdpa_fwd.register_fake
def _usdpa_fwd_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, R: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("cubeans::usdpa_bwd", mutates_args=())
def _usdpa_bwd(
    dO: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, R: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert _USDPA is not None
    return _USDPA.backward(dO, q, k, v, o, lse, R)


@_usdpa_bwd.register_fake
def _usdpa_bwd_fake(
    dO: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor, lse: torch.Tensor, R: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(v.shape, device=v.device, dtype=v.dtype),
    )


def _usdpa_setup(ctx, inputs, output):
    q, k, v, R = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse)
    ctx.R = R


def _usdpa_bwd_wrap(ctx, grad_o, grad_lse):
    q, k, v, o, lse = ctx.saved_tensors
    dq, dk, dv = torch.ops.cubeans.usdpa_bwd(grad_o, q, k, v, o, lse, ctx.R)
    return dq, dk, dv, None


_usdpa_fwd.register_autograd(_usdpa_bwd_wrap, setup_context=_usdpa_setup)


# ============================================================================
# 2. Full-Graph Llama-609M Model (Supports Any Mix of FA2 / Pure-Bean SDPA + cuBLAS / Pure-Bean GEMM)
# ============================================================================

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class LlamaBlockFull(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, gid: Optional[int], sdpa_R: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.sdpa_R = int(sdpa_R)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

        def _mk(i: int, o: int) -> nn.Module:
            if gid is not None:
                return NativeUGemmLinear(i, o, gid)
            l = nn.Linear(i, o, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(l.weight, mean=0.0, std=0.02)
            return l

        self.q_proj, self.k_proj, self.v_proj, self.o_proj = _mk(dim, dim), _mk(dim, dim), _mk(dim, dim), _mk(dim, dim)
        self.gate_proj, self.up_proj, self.down_proj = _mk(dim, mlp_dim), _mk(dim, mlp_dim), _mk(mlp_dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = _apply_rope(self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.sdpa_R > 0 and self.training:
            a, _ = torch.ops.cubeans.usdpa_fwd(q, k, v, self.sdpa_R)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class LlamaModelFull(nn.Module):
    def __init__(self, *, vocab_size: int = 256, dim: int = 4096, n_layers: int = 3, n_heads: int = 32, mlp_dim: int = 11008, gid: Optional[int] = None, sdpa_R: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([LlamaBlockFull(dim, n_heads, mlp_dim, gid, sdpa_R) for _ in range(n_layers)])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1))


def run_trial(
    label: str,
    base_state_cpu: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    *,
    dev: torch.device,
    ref_steps: int = 80,
    wall_budget_s: Optional[float] = None,
    lr: float = 2.5e-4,
    gid: Optional[int] = None,
    sdpa_R: int = 0,
) -> Dict[str, Any]:
    if gid is not None:
        _UGEMM_REG[gid]._bufs.clear()
    if _USDPA is not None:
        _USDPA.dense._bufs.clear()
        _USDPA.phase = 0
    _PHASE[0] = 0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=gid, sdpa_R=sdpa_R).to(dev)
    model.load_state_dict(base_state_cpu, strict=True)
    cos, sin = _precompute_rope(8192, 128, dev)

    train_fn = torch.compile(model, fullgraph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        train_fn(train_data[0:1, :-1], cos, sin, train_data[0:1, 1:]).backward()
    opt.zero_grad(set_to_none=True)
    _PHASE[0] = 0
    if _USDPA is not None:
        _USDPA.phase = 0
    torch.cuda.synchronize(dev)

    t_start = time.perf_counter()
    max_steps = min(train_data.shape[0], 200) if wall_budget_s is not None else ref_steps
    val_at_ref: Optional[float] = None
    val_pause_s = 0.0
    step_done = 0
    last_gn = 0.0

    for st in range(max_steps):
        el_now = time.perf_counter() - t_start - val_pause_s
        if wall_budget_s is not None and el_now >= wall_budget_s:
            break

        if st < 6:
            cur_lr = lr * (st + 1) / 6.0
        else:
            prog = min(1.0, max(0.0, el_now / max(wall_budget_s, 1e-3))) if wall_budget_s is not None else min(1.0, (st - 6) / max(1, ref_steps - 6))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x = train_data[st : st + 1, :-1]
        y = train_data[st : st + 1, 1:]
        opt.zero_grad(set_to_none=True)
        loss = train_fn(x, cos, sin, y)
        loss.backward()
        last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        step_done = st + 1

        if step_done == ref_steps:
            torch.cuda.synchronize(dev)
            tp0 = time.perf_counter()
            val_at_ref = eval_val_loss(model, val_data, cos, sin)
            torch.cuda.synchronize(dev)
            val_pause_s += time.perf_counter() - tp0
            print(f"  [{label}] step {step_done:3d} (equal-step): val={val_at_ref:.4f} (bpb={val_at_ref/math.log(2):.3f}) gn={last_gn:.3f}", flush=True)
        elif step_done in (1, 30, 60, 100, 130):
            print(f"  [{label}] step {step_done:3d}: train={float(loss.item()):.4f} gn={last_gn:.3f}", flush=True)

        if wall_budget_s is not None:
            torch.cuda.synchronize(dev)
            if (time.perf_counter() - t_start - val_pause_s) >= wall_budget_s:
                break

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start - val_pause_s
    ms_st = (train_wall_s / max(1, step_done)) * 1000.0
    final_val = val_at_ref if (step_done == ref_steps and val_at_ref is not None) else eval_val_loss(model, val_data, cos, sin)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    res = {
        "label": label,
        "steps_done": step_done,
        "train_wall_s": round(train_wall_s, 2),
        "ms_per_step": round(ms_st, 2),
        "tok_per_s": round((8192.0 * step_done) / max(train_wall_s, 1e-6), 1),
        "val_at_ref": round(val_at_ref, 4) if val_at_ref is not None else None,
        "val_at_wall": round(final_val, 4),
        "bpb_at_wall": round(final_val / math.log(2.0), 4),
        "final_gn": round(last_gn, 3),
        "peak_vram_gb": round(peak_gb, 2),
    }
    print(
        f"==> {label}: {step_done} steps in {train_wall_s:.2f}s ({ms_st:.1f} ms/st, {res['tok_per_s']:,.0f} tok/s) | "
        f"val@{ref_steps}={res['val_at_ref']} | val@wall={final_val:.4f} (bpb={final_val/math.log(2):.3f}) | peak={peak_gb:.2f}G\n",
        flush=True,
    )
    del model, train_fn, opt
    if gid is not None:
        _UGEMM_REG[gid]._bufs.clear()
    if _USDPA is not None:
        _USDPA.dense._bufs.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    global _USDPA
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    gname = torch.cuda.get_device_name(dev)
    print(f"=== UNBIASED SDPA + 100% PURE-BEAN STACK ON REAL WIKITEXT-103 (Llama-609M, T=8192, {gname}) ===\n", flush=True)

    train_data, val_data = load_wikitext103_bytes(seq_len=8192, n_train=200, n_val=12, device=dev)
    torch.manual_seed(42)
    ref_m = LlamaModelFull(vocab_size=256, dim=4096, n_layers=3, n_heads=32, mlp_dim=11008, gid=None, sdpa_R=0)
    base_state_cpu = {k: v.detach().clone().cpu() for k, v in ref_m.state_dict().items()}
    del ref_m; gc.collect()

    _USDPA = PureBeanUnbiasedSDPA(dev)
    # Load our verified v1 P08 (U50/U50) and v2 P10 (U25/U12) unbiased GEMMs!
    pf_v1 = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_gemm_fb_sm_89_v1_backup.json").read_text())["pareto_front"]
    pf_v2 = json.loads((PORTFOLIOS_DIR / "unbiased_bf16_gemm_fb_sm_89.json").read_text())["pareto_front"]
    gid_u50 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf_v1[8]["cbean_text"])))
    gid_u2512 = register_ugemm(compile_unbiased_gemm_fb(parse_cbean_text(pf_v2[10]["cbean_text"])))

    ref_steps = 80
    r_base = run_trial("PyTorch torch.compile(fullgraph) + FA2", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=None, gid=None, sdpa_R=0)
    wall_s = r_base["train_wall_s"]
    print(f"--- Wall-clock budget locked to PyTorch 80 steps (T=8192) = {wall_s:.2f}s ---\n", flush=True)

    results = [
        r_base,
        # Isolated SDPA checks (cuBLAS GEMM + Pure-Bean Exact-Fwd + Unbiased Rotating SDPA Bwd!)
        run_trial("cuBLAS GEMM + Pure-Bean Unbiased-SDPA 1/4", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=None, sdpa_R=4),
        run_trial("cuBLAS GEMM + Pure-Bean Unbiased-SDPA 1/8", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=None, sdpa_R=8),
        # 100% Pure-Bean FULL STACK (GEMM + SDPA, ZERO megakernels!)
        run_trial("100% Pure-Bean (GEMM U50/U50 + SDPA 1/8)", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=gid_u50, sdpa_R=8),
        run_trial("100% Pure-Bean (GEMM U25/U12 + SDPA 1/8)", base_state_cpu, train_data, val_data, dev=dev, ref_steps=ref_steps, wall_budget_s=wall_s, gid=gid_u2512, sdpa_R=8),
    ]

    b_ms, b_val = r_base["ms_per_step"], r_base["val_at_wall"]
    print(f"\n=== REAL WIKITEXT-103 (T=8192) EQUAL-WALL-CLOCK VERDICT ({wall_s:.1f}s) ===")
    print(f"{'Configuration':46s} | {'Steps':>5s} | {'ms/st':>6s} | {'Speed':>6s} | {'Val@80':>7s} | {'Val@Wall':>8s} | {'Δ vs PT':>8s} | {'BPB':>5s}")
    print("-" * 116)
    for r in results:
        spd = b_ms / max(r["ms_per_step"], 1e-6)
        v80 = f"{r['val_at_ref']:.4f}" if r["val_at_ref"] is not None else "  n/a  "
        dv = r["val_at_wall"] - b_val
        print(
            f"{r['label']:46s} | {r['steps_done']:5d} | {r['ms_per_step']:6.1f} | {spd:5.2f}x | "
            f"{v80:>7s} | {r['val_at_wall']:8.4f} | {dv:+8.4f} | {r['bpb_at_wall']:5.3f}"
        )

    out_p = PORTFOLIOS_DIR / "unbiased_sdpa_fullstack_wikitext_8k_sm_89.json"
    out_p.write_text(json.dumps({"gpu": gname, "wall_budget_s": wall_s, "results": results}, indent=2))
    print(f"\nSaved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
