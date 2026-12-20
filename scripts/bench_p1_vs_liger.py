#!/usr/bin/env python3
"""Comprehensive P1 L2-Flushed Benchmark & Independent PyTorch/Liger/FP64-Autograd Suite.

Benchmarks every evolved CuBean × Bean P1 champion (forward + backward) against:
  - PyTorch eager
  - PyTorch `torch.compile` (Inductor)
  - Liger Kernel 0.8.7 (exact matching Triton kernels, 100% fair zero-clone timing!)

Reports:
  - Latency (median ms, 51 interleaved A/B/B/A iterations with 256 MB >=4x L2 flush)
  - Effective throughput (GB/s memory bandwidth)
  - Peak GPU memory delta (MB)
  - Compilation cost (Bean + NVCC ms vs torch.compile JIT ms)
  - Independent FP64 PyTorch forward reference error & autograd gradient verification
    across aligned, irregular (prime), and unseen shapes.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR
from cubean.bean_engine import compile_bean_cuda, load_bean_program
from cubean.bench import BeanCudaLauncher, l2_flushed_paired_bench, tensor_error_metrics

import liger_kernel.ops as lops


def _load_best_q(prefix: str) -> Optional[List[int]]:
    p = CHECKPOINTS_DIR / f"{prefix}_report.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("evolved_best", {}).get("passed"):
        return d["evolved_best"]["q_vec"]
    return None


def _build_launcher(
    spec_rel: str,
    prefix: str,
    *,
    dtype: str,
    mode_consts: Optional[Dict[str, int]] = None,
    arch: str = "sm_89",
) -> Tuple[BeanCudaLauncher, float, Optional[List[int]]]:
    prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
    q_vec = _load_best_q(prefix)
    cv = compile_bean_cuda(prog, dtype=dtype, mode_consts=mode_consts, q_vec=q_vec, optimize=True, verify_strict=False)
    launcher = BeanCudaLauncher(cv, arch=arch)
    return launcher, round(cv.compile_ms + launcher.nvcc_compile_ms, 2), q_vec


def _torch_dtype(dt: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dt]


def _elem_bytes(dt: str) -> int:
    return 4 if dt == "f32" else 2


def bench_rmsnorm_fwd(dt: str = "bf16", add_residual: int = 0, arch: str = "sm_89") -> Dict[str, Any]:
    spec = "specs/norm/residual_rmsnorm_fwd.bean" if add_residual else "specs/norm/rmsnorm_fwd.bean"
    prefix = "p1_res_rmsnorm_fwd_bf16" if add_residual else "p1_rmsnorm_fwd_bf16"
    launcher, comp_ms, q_vec = _build_launcher(spec, prefix, dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5

    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, D, device="cuda", dtype=tdt)
        Res = torch.randn(R, D, device="cuda", dtype=tdt)
        W = torch.randn(D, device="cuda", dtype=tdt)
        Y = torch.empty_like(X)
        H = torch.empty_like(X)
        args = {"X": X, "W": W, "eps": eps, "weight_offset": 0.0, "Y": Y}
        if add_residual:
            args["Res"] = Res; args["H"] = H
        launcher.launch(args, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        X64, Res64, W64 = X.double(), Res.double(), W.double()
        H64 = (X64 + Res64) if add_residual else X64
        Y64 = H64 * torch.rsqrt(H64.pow(2).mean(dim=-1, keepdim=True) + eps) * W64
        shape_checks[tag] = tensor_error_metrics(Y, Y64)

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    Res = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    Y = torch.empty_like(X)
    H = torch.empty_like(X)
    sp = torch.cuda.current_stream().cuda_stream
    l_args = {"X": X, "W": W, "eps": eps, "weight_offset": 0.0, "Y": Y}
    if add_residual:
        l_args["Res"] = Res; l_args["H"] = H

    def run_cubean():
        launcher.launch(l_args, {"R": R, "D": D}, sp)

    def run_eager():
        h = (X + Res) if add_residual else X
        xf = h.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(tdt) * W
        return (y, h) if add_residual else y

    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if add_residual:
        def run_liger():
            return lops.LigerFusedAddRMSNormFunction.apply(X, Res, W, eps, 0.0, "llama", False)
    else:
        def run_liger():
            return lops.LigerRMSNormFunction.apply(X, W, eps, 0.0, "llama", False)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    n_bytes = (4 if add_residual else 2) * R * D * _elem_bytes(dt) + D * _elem_bytes(dt)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "residual_rmsnorm_fwd" if add_residual else "rmsnorm_fwd",
        "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_rmsnorm_bwd(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher("specs/norm/rmsnorm_bwd.bean", "p1_rmsnorm_bwd_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5
    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, D, device="cuda", dtype=tdt)
        W = torch.randn(D, device="cuda", dtype=tdt)
        dY = torch.randn(R, D, device="cuda", dtype=tdt)
        dX = torch.empty_like(X)
        dW = torch.empty(D, device="cuda", dtype=torch.float32)
        launcher.launch({"X": X, "W": W, "dY": dY, "eps": eps, "weight_offset": 0.0, "dX": dX, "dW": dW}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        X64 = X.double().requires_grad_(True); W64 = W.double().requires_grad_(True)
        Y64 = X64 * torch.rsqrt(X64.pow(2).mean(dim=-1, keepdim=True) + eps) * W64
        gX64, gW64 = torch.autograd.grad(Y64, (X64, W64), dY.double())
        shape_checks[tag] = {"dX": tensor_error_metrics(dX, gX64), "dW": tensor_error_metrics(dW, gW64)}

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    dY = torch.randn(R, D, device="cuda", dtype=tdt)
    dX = torch.empty_like(X); dW = torch.empty(D, device="cuda", dtype=torch.float32)
    sp = torch.cuda.current_stream().cuda_stream
    _, _, rstd, bsz, nw, cm = lops.rms_norm_forward(X, W, eps, 0.0, "llama", None)
    rm = None

    def run_cubean():
        launcher.launch({"X": X, "W": W, "dY": dY, "eps": eps, "weight_offset": 0.0, "dX": dX, "dW": dW}, {"R": R, "D": D}, sp)

    def run_eager():
        xf, wf, dyf = X.float(), W.float(), dY.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        xhat = xf * inv_rms
        dw = (dyf * xhat).sum(dim=0)
        dyw = dyf * wf
        dx = (dyw * inv_rms - xf * (dyw * xf).sum(dim=-1, keepdim=True) * (inv_rms ** 3) / D).to(tdt)
        return dx, dw

    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def run_liger():
        return lops.rms_norm_backward(dY, X, W, rstd, 0.0, cm, bsz, nw, False, rm)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    n_bytes = 3 * R * D * _elem_bytes(dt) + D * (_elem_bytes(dt) + 4)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "rmsnorm_bwd", "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_mod_rmsnorm_fwd(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher("specs/norm/modulated_rmsnorm_fwd.bean", "p1_mod_rmsnorm_fwd_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5
    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, D, device="cuda", dtype=tdt)
        W = torch.randn(D, device="cuda", dtype=tdt)
        Sc = torch.randn(R, D, device="cuda", dtype=tdt)
        Sh = torch.randn(R, D, device="cuda", dtype=tdt)
        Y = torch.empty_like(X)
        launcher.launch({"X": X, "W": W, "Scale": Sc, "Shift": Sh, "eps": eps, "weight_offset": 0.0, "Y": Y}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        X64 = X.double()
        Y64 = (X64 * torch.rsqrt(X64.pow(2).mean(dim=-1, keepdim=True) + eps) * W.double()) * (1.0 + Sc.double()) + Sh.double()
        shape_checks[tag] = tensor_error_metrics(Y, Y64)

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    Sc = torch.randn(R, D, device="cuda", dtype=tdt)
    Sh = torch.randn(R, D, device="cuda", dtype=tdt)
    Y = torch.empty_like(X)
    sp = torch.cuda.current_stream().cuda_stream

    def run_cubean():
        launcher.launch({"X": X, "W": W, "Scale": Sc, "Shift": Sh, "eps": eps, "weight_offset": 0.0, "Y": Y}, {"R": R, "D": D}, sp)
    def run_eager():
        xf = X.float()
        return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * W.float()) * (1.0 + Sc.float()) + Sh.float()).to(tdt)
    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    def run_liger():
        return lops.LigerModulatedRMSNormFunction.apply(X, W, Sc, Sh, eps, 0.0, "llama", False)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    n_bytes = 4 * R * D * _elem_bytes(dt) + D * _elem_bytes(dt)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "modulated_rmsnorm_fwd", "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_layernorm_fwd(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher("specs/norm/layernorm_fwd.bean", "p1_layernorm_fwd_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5
    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, D, device="cuda", dtype=tdt)
        W = torch.randn(D, device="cuda", dtype=tdt)
        B = torch.randn(D, device="cuda", dtype=tdt)
        Y = torch.empty_like(X)
        launcher.launch({"X": X, "W": W, "B": B, "eps": eps, "Y": Y}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        Y64 = F.layer_norm(X.double(), (D,), W.double(), B.double(), eps)
        shape_checks[tag] = tensor_error_metrics(Y, Y64)

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    B = torch.randn(D, device="cuda", dtype=tdt)
    Y = torch.empty_like(X)
    sp = torch.cuda.current_stream().cuda_stream

    def run_cubean():
        launcher.launch({"X": X, "W": W, "B": B, "eps": eps, "Y": Y}, {"R": R, "D": D}, sp)
    def run_eager():
        return F.layer_norm(X, (D,), W, B, eps)
    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    def run_liger():
        return lops.LigerLayerNormFunction.apply(X, W, B, eps)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    n_bytes = 2 * R * D * _elem_bytes(dt) + 2 * D * _elem_bytes(dt)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "layernorm_fwd", "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_layernorm_bwd(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher("specs/norm/layernorm_bwd.bean", "p1_layernorm_bwd_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5
    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, D, device="cuda", dtype=tdt)
        W = torch.randn(D, device="cuda", dtype=tdt)
        dY = torch.randn(R, D, device="cuda", dtype=tdt)
        dX = torch.empty_like(X)
        dW = torch.empty(D, device="cuda", dtype=torch.float32)
        dB = torch.empty(D, device="cuda", dtype=torch.float32)
        launcher.launch({"X": X, "W": W, "dY": dY, "eps": eps, "dX": dX, "dW": dW, "dB": dB}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        X64 = X.double().requires_grad_(True); W64 = W.double().requires_grad_(True); B64 = torch.zeros(D, device="cuda", dtype=torch.float64, requires_grad=True)
        Y64 = F.layer_norm(X64, (D,), W64, B64, eps)
        gX64, gW64, gB64 = torch.autograd.grad(Y64, (X64, W64, B64), dY.double())
        shape_checks[tag] = {"dX": tensor_error_metrics(dX, gX64), "dW": tensor_error_metrics(dW, gW64), "dB": tensor_error_metrics(dB, gB64)}

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    B = torch.zeros(D, device="cuda", dtype=tdt)
    dY = torch.randn(R, D, device="cuda", dtype=tdt)
    dX = torch.empty_like(X); dW = torch.empty(D, device="cuda", dtype=torch.float32); dB = torch.empty(D, device="cuda", dtype=torch.float32)
    sp = torch.cuda.current_stream().cuda_stream
    _, _, mean, rstd, _, _ = lops.layer_norm_forward(X, W, B, eps)

    def run_cubean():
        launcher.launch({"X": X, "W": W, "dY": dY, "eps": eps, "dX": dX, "dW": dW, "dB": dB}, {"R": R, "D": D}, sp)
    def run_eager():
        xreq = X.detach().requires_grad_(True); wreq = W.detach().requires_grad_(True); breq = B.detach().requires_grad_(True)
        y = F.layer_norm(xreq, (D,), wreq, breq, eps)
        return torch.autograd.grad(y, (xreq, wreq, breq), dY)
    def run_liger():
        return lops.layer_norm_backward(dY, X, W, B, mean, rstd)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "liger": run_liger})
    n_bytes = 3 * R * D * _elem_bytes(dt) + D * (_elem_bytes(dt) + 8)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "layernorm_bwd", "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_gated_act(kind: str, direction: str, dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher(f"specs/act/{kind}_{direction}.bean", f"p1_{kind}_{direction}_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)

    def ref_fwd64(g64, u64):
        return (F.silu(g64) * u64) if kind == "swiglu" else (F.gelu(g64, approximate="tanh") * u64)

    shape_checks = {}
    for tag, (R, D) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        G = torch.randn(R, D, device="cuda", dtype=tdt); U = torch.randn(R, D, device="cuda", dtype=tdt)
        if direction == "fwd":
            Y = torch.empty_like(G)
            launcher.launch({"G": G, "U": U, "Y": Y}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            shape_checks[tag] = tensor_error_metrics(Y, ref_fwd64(G.double(), U.double()))
        else:
            dY = torch.randn(R, D, device="cuda", dtype=tdt)
            dG = torch.empty_like(G); dU = torch.empty_like(U)
            launcher.launch({"G": G, "U": U, "dY": dY, "dG": dG, "dU": dU}, {"R": R, "D": D}, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            G64 = G.double().requires_grad_(True); U64 = U.double().requires_grad_(True)
            gG64, gU64 = torch.autograd.grad(ref_fwd64(G64, U64), (G64, U64), dY.double())
            shape_checks[tag] = {"dG": tensor_error_metrics(dG, gG64), "dU": tensor_error_metrics(dU, gU64)}

    R, D = 4096, 11008
    G = torch.randn(R, D, device="cuda", dtype=tdt); U = torch.randn(R, D, device="cuda", dtype=tdt)
    dY = torch.randn(R, D, device="cuda", dtype=tdt)
    Y = torch.empty_like(G); dG = torch.empty_like(G); dU = torch.empty_like(U)
    # Pre-allocated scratch for Liger in-place backward (100% fair zero-clone timing!)
    G_lig = G.clone(); U_lig = U.clone()
    sp = torch.cuda.current_stream().cuda_stream

    if direction == "fwd":
        def run_cubean():
            launcher.launch({"G": G, "U": U, "Y": Y}, {"R": R, "D": D}, sp)
        def run_eager():
            return (F.silu(G) * U) if kind == "swiglu" else (F.gelu(G, approximate="tanh") * U)
        def run_liger():
            return lops.LigerSiLUMulFunction.apply(G, U) if kind == "swiglu" else lops.LigerGELUMulFunction.apply(G, U)
        n_bytes = 3 * R * D * _elem_bytes(dt)
    else:
        def run_cubean():
            launcher.launch({"G": G, "U": U, "dY": dY, "dG": dG, "dU": dU}, {"R": R, "D": D}, sp)
        def run_eager():
            gf, uf, dyf = G.float(), U.float(), dY.float()
            if kind == "swiglu":
                sig = torch.sigmoid(gf); silu = gf * sig
                return (dyf * uf * sig * (1.0 + gf * (1.0 - sig))).to(tdt), (dyf * silu).to(tdt)
            k = 0.7978845608; t = torch.tanh(k * (gf + 0.044715 * gf ** 3))
            gelu = 0.5 * gf * (1.0 + t)
            dgelu = 0.5 * (1.0 + t) + 0.5 * gf * (1.0 - t * t) * k * (1.0 + 0.134145 * gf * gf)
            return (dyf * uf * dgelu).to(tdt), (dyf * gelu).to(tdt)
        def run_liger():
            return lops.swiglu_backward(G_lig, U_lig, dY) if kind == "swiglu" else lops.geglu_backward(G_lig, U_lig, dY)
        n_bytes = 5 * R * D * _elem_bytes(dt)

    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": f"{kind}_{direction}", "dtype": dt, "shape": [R, D], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_rope(direction: str, dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher(f"specs/pos/rope_{direction}.bean", f"p1_rope_{direction}_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    in_name = "Q" if direction == "fwd" else "dOut"
    out_name = "Out" if direction == "fwd" else "dQ"

    shape_checks = {}
    for tag, (BH, T, Dh) in [("aligned", (8, 64, 32)), ("irregular", (5, 29, 37)), ("unseen", (7, 43, 48))]:
        Q = torch.randn(BH, T, 2, Dh, device="cuda", dtype=tdt)
        Cos = torch.randn(T, Dh, device="cuda", dtype=tdt); Sin = torch.randn(T, Dh, device="cuda", dtype=tdt)
        Out = torch.empty_like(Q)
        launcher.launch({in_name: Q, "Cos": Cos, "Sin": Sin, out_name: Out}, {"BH": BH, "T": T, "Dh": Dh}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        q0, q1 = Q[:, :, 0, :].double(), Q[:, :, 1, :].double()
        c, s = Cos.double().unsqueeze(0), Sin.double().unsqueeze(0)
        ref = torch.stack([q0 * c - q1 * s, q1 * c + q0 * s], dim=2) if direction == "fwd" else torch.stack([q0 * c + q1 * s, q1 * c - q0 * s], dim=2)
        shape_checks[tag] = tensor_error_metrics(Out, ref)

    BH, T, Dh = 64, 2048, 64
    Q = torch.randn(BH, T, 2, Dh, device="cuda", dtype=tdt)
    Cos = torch.randn(T, Dh, device="cuda", dtype=tdt); Sin = torch.randn(T, Dh, device="cuda", dtype=tdt)
    Out = torch.empty_like(Q)
    Q_4d = Q.view(2, BH // 2, T, 2 * Dh).contiguous(); K_4d = Q_4d.clone()
    Cos_l = torch.cat([Cos, Cos], dim=-1).unsqueeze(0).contiguous()
    Sin_l = torch.cat([Sin, Sin], dim=-1).unsqueeze(0).contiguous()
    sp = torch.cuda.current_stream().cuda_stream

    def run_cubean():
        launcher.launch({in_name: Q, "Cos": Cos, "Sin": Sin, out_name: Out}, {"BH": BH, "T": T, "Dh": Dh}, sp)
    def run_eager():
        q0, q1 = Q[:, :, 0, :], Q[:, :, 1, :]; c, s = Cos.unsqueeze(0), Sin.unsqueeze(0)
        return torch.stack([q0 * c - q1 * s, q1 * c + q0 * s], dim=2) if direction == "fwd" else torch.stack([q0 * c + q1 * s, q1 * c - q0 * s], dim=2)
    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    def run_liger():
        return lops.rope_forward(Q_4d, K_4d, Cos_l, Sin_l)[0] if direction == "fwd" else lops.rope_backward(Q_4d, K_4d, Cos_l, Sin_l)[0]

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger_qk": run_liger})
    n_bytes = 2 * BH * T * 2 * Dh * _elem_bytes(dt) + 2 * T * Dh * _elem_bytes(dt)
    for k, v in res.items():
        v["gb_s"] = round((n_bytes * (2 if k == "liger_qk" else 1)) / (v["median_ms"] * 1e6), 1)
    return {
        "op": f"rope_{direction}", "dtype": dt, "shape": [BH, T, 2, Dh], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_bw_ratio": round(res["cubean"]["gb_s"] / max(res["liger_qk"]["gb_s"], 1e-6), 3),
    }


def bench_qknorm_rope(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher("specs/pos/qknorm_rope_fwd.bean", "p1_qknorm_rope_fwd_bf16", dtype=dt, arch=arch)
    tdt = _torch_dtype(dt)
    eps = 1e-5
    shape_checks = {}
    for tag, (BH, T, Dh) in [("aligned", (8, 64, 32)), ("irregular", (5, 29, 37)), ("unseen", (7, 43, 48))]:
        Q = torch.randn(BH, T, 2, Dh, device="cuda", dtype=tdt)
        W = torch.randn(2, Dh, device="cuda", dtype=tdt)
        Cos = torch.randn(T, Dh, device="cuda", dtype=tdt); Sin = torch.randn(T, Dh, device="cuda", dtype=tdt)
        Out = torch.empty_like(Q)
        launcher.launch({"Q": Q, "W": W, "Cos": Cos, "Sin": Sin, "eps": eps, "weight_offset": 0.0, "Out": Out},
                        {"BH": BH, "T": T, "Dh": Dh}, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        Q64 = Q.double(); W64 = W.double()
        inv_rms = torch.rsqrt(Q64.pow(2).mean(dim=(-2, -1), keepdim=True) + eps)
        Qn = Q64 * inv_rms * W64
        c, s = Cos.double().unsqueeze(0), Sin.double().unsqueeze(0)
        ref = torch.stack([Qn[:, :, 0, :] * c - Qn[:, :, 1, :] * s, Qn[:, :, 1, :] * c + Qn[:, :, 0, :] * s], dim=2)
        shape_checks[tag] = tensor_error_metrics(Out, ref)

    BH, T, Dh = 64, 2048, 64
    Q = torch.randn(BH, T, 2, Dh, device="cuda", dtype=tdt)
    W = torch.randn(2, Dh, device="cuda", dtype=tdt)
    Cos = torch.randn(T, Dh, device="cuda", dtype=tdt); Sin = torch.randn(T, Dh, device="cuda", dtype=tdt)
    Out = torch.empty_like(Q)
    sp = torch.cuda.current_stream().cuda_stream

    def run_cubean():
        launcher.launch({"Q": Q, "W": W, "Cos": Cos, "Sin": Sin, "eps": eps, "weight_offset": 0.0, "Out": Out}, {"BH": BH, "T": T, "Dh": Dh}, sp)
    def run_eager():
        qf = Q.float()
        qn = (qf * torch.rsqrt(qf.pow(2).mean(dim=(-2, -1), keepdim=True) + eps) * W.float()).to(tdt)
        c, s = Cos.unsqueeze(0), Sin.unsqueeze(0)
        return torch.stack([qn[:, :, 0, :] * c - qn[:, :, 1, :] * s, qn[:, :, 1, :] * c + qn[:, :, 0, :] * s], dim=2)
    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn})
    n_bytes = 2 * BH * T * 2 * Dh * _elem_bytes(dt) + (2 * T * Dh + 2 * Dh) * _elem_bytes(dt)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "qknorm_rope_fwd", "dtype": dt, "shape": [BH, T, 2, Dh], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_softmax(direction: str, dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    launcher, comp_ms, q_vec = _build_launcher(
        f"specs/softmax/softmax_{direction}.bean", f"p1_softmax_{direction}_bf16",
        dtype=dt, mode_consts={"log_mode": 0}, arch=arch,
    )
    tdt = _torch_dtype(dt)
    shape_checks = {}
    for tag, (R, C) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        X = torch.randn(R, C, device="cuda", dtype=tdt)
        if direction == "fwd":
            Y = torch.empty_like(X)
            launcher.launch({"X": X, "scale": 1.0, "log_mode": 0, "Y": Y}, {"R": R, "C": C}, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            shape_checks[tag] = tensor_error_metrics(Y, F.softmax(X.double(), dim=-1))
        else:
            Y = F.softmax(X.float(), dim=-1).to(tdt); dY = torch.randn(R, C, device="cuda", dtype=tdt)
            dX = torch.empty_like(X)
            launcher.launch({"Y": Y, "dY": dY, "scale": 1.0, "log_mode": 0, "dX": dX}, {"R": R, "C": C}, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            Y64 = Y.double()
            shape_checks[tag] = tensor_error_metrics(dX, Y64 * (dY.double() - (dY.double() * Y64).sum(dim=-1, keepdim=True)))

    R, C = 4096, 4096
    X = torch.randn(R, C, device="cuda", dtype=tdt)
    Y_l, sm_bsz, sm_nw, sm_mb = lops.softmax._softmax_forward(X)
    Y = Y_l.contiguous()
    dY = torch.randn(R, C, device="cuda", dtype=tdt)
    dX = torch.empty_like(X)
    sp = torch.cuda.current_stream().cuda_stream

    if direction == "fwd":
        def run_cubean():
            launcher.launch({"X": X, "scale": 1.0, "log_mode": 0, "Y": Y}, {"R": R, "C": C}, sp)
        def run_eager():
            return F.softmax(X, dim=-1)
        def run_liger():
            return lops.LigerSoftmaxFunction.apply(X)
        n_bytes = 2 * R * C * _elem_bytes(dt)
    else:
        def run_cubean():
            launcher.launch({"Y": Y, "dY": dY, "scale": 1.0, "log_mode": 0, "dX": dX}, {"R": R, "C": C}, sp)
        def run_eager():
            return torch._softmax_backward_data(dY, Y, -1, Y.dtype)
        def run_liger():
            return lops.softmax._softmax_backward(dY, Y, sm_bsz, sm_nw, sm_mb)
        n_bytes = 3 * R * C * _elem_bytes(dt)

    t0 = time.perf_counter()
    compiled_fn = torch.compile(run_eager)
    compiled_fn(); torch.cuda.synchronize()
    inductor_compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "torch_compile": compiled_fn, "liger": run_liger})
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": f"softmax_{direction}", "dtype": dt, "shape": [R, C], "q_vec": q_vec,
        "cubean_compile_ms": comp_ms, "inductor_compile_ms": inductor_compile_ms,
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_compile_x": round(res["torch_compile"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def bench_cross_entropy(dt: str = "bf16", arch: str = "sm_89") -> Dict[str, Any]:
    l_fwd, comp_f, q_f = _build_launcher("specs/loss/cross_entropy_fwd.bean", "p1_ce_fwd_bf16", dtype=dt, mode_consts={"use_softcap": 0}, arch=arch)
    l_bwd, comp_b, q_b = _build_launcher("specs/loss/cross_entropy_bwd.bean", "p1_ce_bwd_bf16", dtype=dt, mode_consts={"use_softcap": 0}, arch=arch)
    tdt = _torch_dtype(dt)
    shape_checks = {}
    for tag, (R, V) in [("aligned", (64, 256)), ("irregular", (37, 131)), ("unseen", (53, 389))]:
        Z = torch.randn(R, V, device="cuda", dtype=tdt); tgt = torch.randint(0, V, (R,), device="cuda", dtype=torch.int32)
        loss = torch.empty(R, device="cuda", dtype=tdt); lse = torch.empty(R, device="cuda", dtype=tdt)
        dloss = torch.ones(R, device="cuda", dtype=tdt) / R; dZ = torch.empty_like(Z)
        sp = torch.cuda.current_stream().cuda_stream
        l_fwd.launch({"Z": Z, "target": tgt, "label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0, "loss": loss, "lse": lse}, {"R": R, "V": V}, sp)
        l_bwd.launch({"Z": Z, "lse": lse, "dloss": dloss, "target": tgt, "label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0, "dZ": dZ}, {"R": R, "V": V}, sp)
        torch.cuda.synchronize()
        Z64 = Z.double().requires_grad_(True)
        loss64 = F.cross_entropy(Z64, tgt.long(), reduction="none")
        (gZ64,) = torch.autograd.grad(loss64.mean(), (Z64,))
        shape_checks[tag] = {"loss": tensor_error_metrics(loss, loss64), "dZ": tensor_error_metrics(dZ, gZ64)}

    R, V = 2048, 32768
    Z = torch.randn(R, V, device="cuda", dtype=tdt)
    tgt_i32 = torch.randint(0, V, (R,), device="cuda", dtype=torch.int32); tgt_i64 = tgt_i32.long()
    loss = torch.empty(R, device="cuda", dtype=tdt); lse = torch.empty(R, device="cuda", dtype=tdt)
    dloss = torch.ones(R, device="cuda", dtype=tdt) / R; dZ = torch.empty_like(Z)
    sp = torch.cuda.current_stream().cuda_stream

    def run_cubean():
        l_fwd.launch({"Z": Z, "target": tgt_i32, "label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0, "loss": loss, "lse": lse}, {"R": R, "V": V}, sp)
        l_bwd.launch({"Z": Z, "lse": lse, "dloss": dloss, "target": tgt_i32, "label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0, "dZ": dZ}, {"R": R, "V": V}, sp)

    def run_eager():
        z_req = Z.detach().requires_grad_(True)
        l = F.cross_entropy(z_req, tgt_i64, reduction="mean")
        l.backward()
        return z_req.grad

    def run_liger():
        z_req = Z.detach().requires_grad_(True)
        l = lops.LigerCrossEntropyFunction.apply(z_req, tgt_i64, None, -100, 0.0, 0.0, "mean", None, False, False, False, None, False)[0]
        l.backward()
        return z_req.grad

    res = l2_flushed_paired_bench({"cubean": run_cubean, "pytorch_eager": run_eager, "liger": run_liger})
    n_bytes = 3 * R * V * _elem_bytes(dt)
    for v in res.values():
        v["gb_s"] = round(n_bytes / (v["median_ms"] * 1e6), 1)
    return {
        "op": "cross_entropy_fwd_bwd", "dtype": dt, "shape": [R, V], "q_vec": {"fwd": q_f, "bwd": q_b},
        "cubean_compile_ms": round(comp_f + comp_b, 2),
        "accuracy": shape_checks, "bench": res,
        "vs_eager_x": round(res["pytorch_eager"]["median_ms"] / res["cubean"]["median_ms"], 3),
        "vs_liger_x": round(res["liger"]["median_ms"] / res["cubean"]["median_ms"], 3),
    }


def main() -> int:
    gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    torch.cuda.set_device(gpu_id)
    gpu_name = torch.cuda.get_device_name(gpu_id)
    cap = torch.cuda.get_device_capability(gpu_id)
    arch = f"sm_{cap[0]}{cap[1]}"
    print("=" * 104)
    print(f" CuBean P1 Suite Benchmark vs PyTorch Eager / torch.compile / Liger 0.8.7 | GPU {gpu_id}: {gpu_name} ({arch})")
    print("=" * 104)

    results = []
    runners: List[Tuple[str, Callable[[], Dict[str, Any]]]] = [
        ("rmsnorm_fwd",       lambda: bench_rmsnorm_fwd("bf16", 0, arch)),
        ("res_rmsnorm_fwd",   lambda: bench_rmsnorm_fwd("bf16", 1, arch)),
        ("rmsnorm_bwd",       lambda: bench_rmsnorm_bwd("bf16", arch)),
        ("mod_rmsnorm_fwd",   lambda: bench_mod_rmsnorm_fwd("bf16", arch)),
        ("layernorm_fwd",     lambda: bench_layernorm_fwd("bf16", arch)),
        ("layernorm_bwd",     lambda: bench_layernorm_bwd("bf16", arch)),
        ("swiglu_fwd",        lambda: bench_gated_act("swiglu", "fwd", "bf16", arch)),
        ("swiglu_bwd",        lambda: bench_gated_act("swiglu", "bwd", "bf16", arch)),
        ("geglu_fwd",         lambda: bench_gated_act("geglu", "fwd", "bf16", arch)),
        ("geglu_bwd",         lambda: bench_gated_act("geglu", "bwd", "bf16", arch)),
        ("rope_fwd",          lambda: bench_rope("fwd", "bf16", arch)),
        ("rope_bwd",          lambda: bench_rope("bwd", "bf16", arch)),
        ("qknorm_rope_fwd",   lambda: bench_qknorm_rope("bf16", arch)),
        ("softmax_fwd",       lambda: bench_softmax("fwd", "bf16", arch)),
        ("softmax_bwd",       lambda: bench_softmax("bwd", "bf16", arch)),
        ("cross_entropy_fb",  lambda: bench_cross_entropy("bf16", arch)),
    ]

    for name, fn in runners:
        try:
            r = fn()
            r["gpu"] = gpu_name
            results.append(r)
            b = r["bench"]
            cb = b["cubean"]["median_ms"]
            bw = b["cubean"]["gb_s"]
            ve = r.get("vs_eager_x", 0)
            vc = r.get("vs_compile_x", "-")
            vl = r.get("vs_liger_x", r.get("vs_liger_bw_ratio", "-"))
            print(f"  {r['op']:22s} | CuBean={cb:7.4f}ms ({bw:6.1f} GB/s) | vs Eager={ve:5.2f}x | vs Compile={str(vc):>6s} | vs Liger={str(vl):>6s}")
        except Exception as ex:
            import traceback
            print(f"  [ERR] {name}: {ex}")
            traceback.print_exc()

    out_path = CHECKPOINTS_DIR / f"p1_bench_gpu{gpu_id}.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(results)}/16 benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
