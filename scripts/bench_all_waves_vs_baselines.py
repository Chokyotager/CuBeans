#!/usr/bin/env python3
"""Comprehensive L2-Flushed Benchmark Suite for Evolved Wave 1 + Wave 2 + Wave 3 Champions
(on Bean `feat/bf16-vec128`) against Liger 0.8.7, GRN-v3 Triton, torch.compile, and PyTorch Eager.

Uses 256 MB (>=4x L2) flush and 51 interleaved A/B/B/A iterations.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR
from cubean.bean_engine import compile_bean_cuda, load_bean_program
from cubean.bench import BeanCudaLauncher, l2_flushed_paired_bench

try:
    import liger_kernel.ops as lops
except Exception:
    lops = None


def _load_best_q(prefixes: List[str]) -> Optional[List[int]]:
    for pref in prefixes:
        p = CHECKPOINTS_DIR / f"{pref}_report.json"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("evolved_best", {}).get("passed"):
                    return d["evolved_best"]["q_vec"]
            except Exception:
                pass
    return None


def _build(spec_rel: str, prefixes: List[str], dtype: Optional[str], arch: str = "sm_89") -> BeanCudaLauncher:
    prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
    q = _load_best_q(prefixes)
    cv = compile_bean_cuda(prog, dtype=dtype, q_vec=q, optimize=True, verify_strict=False)
    return BeanCudaLauncher(cv, arch=arch)


def main() -> int:
    sp = torch.cuda.current_stream().cuda_stream
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    gpu_name = torch.cuda.get_device_name(0)
    tdt = torch.bfloat16
    results: List[Dict[str, Any]] = []

    def record(name: str, shape_s: str, res: Dict[str, Dict[str, float]], base_key: str, base_label: str) -> None:
        cb = res["cubean"]["median_ms"]
        bs = res[base_key]["median_ms"]
        ea = res["eager"]["median_ms"] if "eager" in res else None
        row = {
            "op": name,
            "shape": shape_s,
            "cubean_ms": round(cb, 5),
            f"{base_label}_ms": round(bs, 5),
            f"vs_{base_label}_x": round(bs / max(cb, 1e-9), 3),
        }
        if ea is not None:
            row["eager_ms"] = round(ea, 5)
            row["vs_eager_x"] = round(ea / max(cb, 1e-9), 3)
        results.append(row)
        ea_s = f" | vs eager={row['vs_eager_x']:.2f}x" if ea is not None else ""
        print(
            f"  {name:34s} [{shape_s:14s}] | CuBean={cb:.4f}ms vs {base_label}={bs:.4f}ms "
            f"({row[f'vs_{base_label}_x']:.3f}x){ea_s}",
            flush=True,
        )

    print("=" * 100)
    print(f" CuBean (feat/bf16-vec128) Comprehensive L2-Flushed Benchmark on {gpu_name} ({arch})")
    print("=" * 100)

    R, D = 4096, 4096
    X = torch.randn(R, D, device="cuda", dtype=tdt)
    Res = torch.randn(R, D, device="cuda", dtype=tdt)
    W = torch.randn(D, device="cuda", dtype=tdt)
    B = torch.randn(D, device="cuda", dtype=tdt)
    dY = torch.randn(R, D, device="cuda", dtype=tdt)
    Y = torch.empty_like(X)
    dX = torch.empty_like(X)
    dW = torch.zeros(D, device="cuda", dtype=torch.float32)
    dB = torch.zeros(D, device="cuda", dtype=torch.float32)

    # 1. RMSNorm fwd & bwd (saved Rstd vs Liger 0.8.7!)
    if lops is not None:
        la = _build("specs/norm/rmsnorm_fwd.bean", ["suite54_p1_rmsnorm_fwd_bf16"], "bf16", arch)
        _, _, rstd_l, bsz_l, nw_l, cm_l = lops.rms_norm_forward(X, W, 1e-5, 0.0, "llama", None)
        res = l2_flushed_paired_bench({
            "cubean": lambda: la.launch({"X": X, "W": W, "eps": 1e-5, "weight_offset": 0.0, "Y": Y}, {"R": R, "D": D}, sp),
            "liger": lambda: lops.rms_norm_forward(X, W, 1e-5, 0.0, "llama", None),
            "eager": lambda: (X.float() * torch.rsqrt(X.float().pow(2).mean(-1, keepdim=True) + 1e-5)).to(tdt) * W,
        })
        record("rmsnorm_fwd_bf16", "4096x4096", res, "liger", "liger")

        la_rb = _build("specs/norm/rmsnorm_bwd_saved.bean", ["wave3_w3_rmsnorm_bwd_saved_bf16"], "bf16", arch)
        rstd_1d = rstd_l.reshape(-1).contiguous().float()
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_rb.launch({"X": X, "W": W, "dY": dY, "Rstd": rstd_1d, "weight_offset": 0.0, "dX": dX, "dW": dW}, {"R": R, "D": D}, sp),
            "liger": lambda: lops.rms_norm_backward(dY, X, W, rstd_l, 0.0, cm_l, bsz_l, nw_l, False, None),
        })
        record("rmsnorm_bwd_saved_bf16", "4096x4096", res, "liger", "liger")

        # LayerNorm fwd & bwd (saved Mean/Rstd vs Liger 0.8.7!)
        la_lf = _build("specs/norm/layernorm_fwd.bean", ["suite54_p1_layernorm_fwd_bf16"], "bf16", arch)
        _, _, mn_l, rs_l, _, _ = lops.layer_norm_forward(X, W, B, 1e-5)
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_lf.launch({"X": X, "W": W, "B": B, "eps": 1e-5, "Y": Y}, {"R": R, "D": D}, sp),
            "liger": lambda: lops.layer_norm_forward(X, W, B, 1e-5),
            "eager": lambda: F.layer_norm(X, (D,), W, B, 1e-5),
        })
        record("layernorm_fwd_bf16", "4096x4096", res, "liger", "liger")

        la_lb = _build("specs/norm/layernorm_bwd_saved.bean", ["wave3_w3_layernorm_bwd_saved_bf16"], "bf16", arch)
        mn_1d = mn_l.reshape(-1).contiguous().float()
        rs_1d = rs_l.reshape(-1).contiguous().float()
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_lb.launch({"X": X, "W": W, "dY": dY, "Mean": mn_1d, "Rstd": rs_1d, "dX": dX, "dW": dW, "dB": dB}, {"R": R, "D": D}, sp),
            "liger": lambda: lops.layer_norm_backward(dY, X, W, B, mn_l, rs_l),
        })
        record("layernorm_bwd_saved_bf16", "4096x4096", res, "liger", "liger")

        # SwiGLU fwd & bwd vs Liger 0.8.7
        Da = 11008
        Ga = torch.randn(R, Da, device="cuda", dtype=tdt)
        Ua = torch.randn(R, Da, device="cuda", dtype=tdt)
        Ya = torch.empty_like(Ga)
        dYa = torch.randn_like(Ga)
        dGa = torch.empty_like(Ga)
        dUa = torch.empty_like(Ga)
        la_sf = _build("specs/act/swiglu_fwd.bean", ["suite54_p1_swiglu_fwd_bf16"], "bf16", arch)
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_sf.launch({"G": Ga, "U": Ua, "Y": Ya}, {"R": R, "D": Da}, sp),
            "liger": lambda: lops.swiglu.swiglu_forward(Ga, Ua),
            "eager": lambda: F.silu(Ga) * Ua,
        })
        record("swiglu_fwd_bf16", "4096x11008", res, "liger", "liger")

        la_sb = _build("specs/act/swiglu_bwd.bean", ["suite54_p1_swiglu_bwd_bf16"], "bf16", arch)
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_sb.launch({"G": Ga, "U": Ua, "dY": dYa, "dG": dGa, "dU": dUa}, {"R": R, "D": Da}, sp),
            "liger": lambda: lops.swiglu.swiglu_backward(Ga, Ua, dYa),
        })
        record("swiglu_bwd_bf16", "4096x11008", res, "liger", "liger")

        # GeGLU fwd vs Liger 0.8.7
        la_gf = _build("specs/act/geglu_fwd.bean", ["suite54_p1_geglu_fwd_bf16"], "bf16", arch)
        res = l2_flushed_paired_bench({
            "cubean": lambda: la_gf.launch({"G": Ga, "U": Ua, "Y": Ya}, {"R": R, "D": Da}, sp),
            "liger": lambda: lops.geglu.geglu_forward(Ga, Ua),
            "eager": lambda: F.gelu(Ga, approximate="tanh") * Ua,
        })
        record("geglu_fwd_bf16", "4096x11008", res, "liger", "liger")

    # 2. Wave-3 AdaLN-Zero fwd, Gated RMSNorm fwd, Selective LogSoftmax, AdEMAMix vs torch.compile
    Scale = torch.randn(R, D, device="cuda", dtype=tdt)
    Shift = torch.randn(R, D, device="cuda", dtype=tdt)
    Gate = torch.randn(R, D, device="cuda", dtype=tdt)
    Mn_o = torch.empty(R, device="cuda", dtype=torch.float32)
    Rs_o = torch.empty(R, device="cuda", dtype=torch.float32)
    la_ada = _build("specs/norm/adaln_zero_fwd.bean", ["wave3_w3_adaln_zero_fwd_bf16"], "bf16", arch)
    def ada_eager():
        xf = X.float()
        xh = (xf - xf.mean(-1, keepdim=True)) * torch.rsqrt(xf.var(-1, unbiased=False, keepdim=True) + 1e-5)
        return (Res.float() + Gate.float() * (xh * (1.0 + Scale.float()) + Shift.float())).to(tdt)
    ada_ind = torch.compile(ada_eager); ada_ind(); torch.cuda.synchronize()
    res = l2_flushed_paired_bench({
        "cubean": lambda: la_ada.launch({"X": X, "Res": Res, "Scale": Scale, "Shift": Shift, "Gate": Gate, "eps": 1e-5, "Y": Y, "Mean": Mn_o, "Rstd": Rs_o}, {"R": R, "D": D}, sp),
        "inductor": ada_ind,
        "eager": ada_eager,
    })
    record("adaln_zero_fwd_bf16", "4096x4096", res, "inductor", "inductor")

    la_grm = _build("specs/norm/gated_rmsnorm_fwd.bean", ["wave3_w3_gated_rmsnorm_fwd_bf16"], "bf16", arch)
    def grm_eager():
        xf = X.float()
        return ((xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)) * W.float() * F.silu(Gate.float())).to(tdt)
    grm_ind = torch.compile(grm_eager); grm_ind(); torch.cuda.synchronize()
    res = l2_flushed_paired_bench({
        "cubean": lambda: la_grm.launch({"X": X, "Z": Gate, "W": W, "eps": 1e-5, "Y": Y}, {"R": R, "D": D}, sp),
        "inductor": grm_ind,
        "eager": grm_eager,
    })
    record("gated_rmsnorm_fwd_bf16", "4096x4096", res, "inductor", "inductor")

    # Selective LogSoftmax (2048 x 32768)
    Rs, Vs = 2048, 32768
    Lg = torch.randn(Rs, Vs, device="cuda", dtype=tdt)
    Tg = torch.randint(0, Vs, (Rs,), device="cuda", dtype=torch.int32)
    LP_o = torch.empty(Rs, device="cuda", dtype=torch.float32)
    LSE_o = torch.empty(Rs, device="cuda", dtype=torch.float32)
    la_sl = _build("specs/softmax/selective_log_softmax_fwd.bean", ["wave3_w3_selective_log_softmax_fwd_bf16"], "bf16", arch)
    def sl_eager():
        lse = torch.logsumexp(Lg.float(), dim=-1)
        return Lg.float().gather(-1, Tg.long()[:, None]).squeeze(-1) - lse
    sl_ind = torch.compile(sl_eager); sl_ind(); torch.cuda.synchronize()
    res = l2_flushed_paired_bench({
        "cubean": lambda: la_sl.launch({"Logits": Lg, "Targets": Tg, "inv_temp": 1.0, "LogProb": LP_o, "Lse": LSE_o}, {"R": Rs, "V": Vs}, sp),
        "inductor": sl_ind,
        "eager": sl_eager,
    })
    record("selective_log_softmax_bf16", "2048x32768", res, "inductor", "inductor")

    # Fused AdEMAMix (4M params)
    Nop = 4194304
    P0 = torch.randn(Nop, device="cuda")
    G0 = torch.randn(Nop, device="cuda")
    M1 = torch.randn(Nop, device="cuda")
    M2 = torch.randn(Nop, device="cuda")
    V0 = torch.rand(Nop, device="cuda") + 0.1
    Po, M1o, M2o, Vo = [torch.empty_like(P0) for _ in range(4)]
    la_am = _build("specs/optim/fused_ademamix_step.bean", ["wave3_w3_fused_ademamix_step_f32"], "f32", arch)
    def am_eager():
        m1n = 0.9 * M1 + 0.1 * G0
        m2n = 0.9999 * M2 + 0.0001 * G0
        vn = 0.999 * V0 + 0.001 * G0 * G0
        pn = P0 * (1.0 - 1e-5) - 1e-3 * (m1n * 1.1 + 5.0 * m2n) / (torch.sqrt(vn * 1.01) + 1e-8)
        return pn, m1n, m2n, vn
    am_ind = torch.compile(am_eager); am_ind(); torch.cuda.synchronize()
    res = l2_flushed_paired_bench({
        "cubean": lambda: la_am.launch({"P": P0, "G": G0, "M1": M1, "M2": M2, "V": V0, "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "beta3": 0.9999, "alpha": 5.0, "wd": 0.01, "eps": 1e-8, "inv_bc1": 1.1, "inv_bc2": 1.01, "P_out": Po, "M1_out": M1o, "M2_out": M2o, "V_out": Vo}, {"N": Nop}, sp),
        "inductor": am_ind,
        "eager": am_eager,
    })
    record("fused_ademamix_step_f32", "4194304", res, "inductor", "inductor")

    # 3. GRN-v3 recurrent step vs triton_grn_step (if available)
    grn_dir = Path("/home/hilbert/.gemini/antigravity-cli/brain/7a129ddf-5059-4343-8e8d-f939de568164/scratch/GatedRelayNet")
    if (grn_dir / "grn_triton.py").exists():
        sys.path.insert(0, str(grn_dir))
        try:
            from grn_triton import triton_grn_step
            BH, Ek, Ev = 256, 64, 64
            S_st = torch.randn(BH, Ek, Ev, device="cuda")
            R_v = torch.randn(BH, Ek, device="cuda")
            K_v = torch.randn(BH, Ek, device="cuda")
            V_v = torch.randn(BH, Ev, device="cuda")
            al_v = torch.sigmoid(torch.randn(BH, device="cuda")) * 0.9 + 0.05
            be_v = torch.sigmoid(torch.randn(BH, device="cuda")) * 0.9 + 0.05
            gw_v = torch.randn(BH, Ev, device="cuda")
            S_out = torch.empty_like(S_st)
            O_out = torch.empty(BH, Ev, device="cuda")
            la_grn = _build("specs/grn/grn_recurrent_step_fwd.bean", ["suite54_p3_grn_recurrent_step_fwd_f32"], "f32", arch)
            # Check triton_grn_step signature shapes [B, H, E] -> B=16, H=16
            B_g, H_g = 16, 16
            S4 = S_st.view(B_g, H_g, Ek, Ev)
            R3, K3, V3, gw3 = R_v.view(B_g, H_g, Ek), K_v.view(B_g, H_g, Ek), V_v.view(B_g, H_g, Ev), gw_v.view(B_g, H_g, Ev)
            al2, be2 = al_v.view(B_g, H_g), be_v.view(B_g, H_g)
            res = l2_flushed_paired_bench({
                "cubean": lambda: la_grn.launch({"S": S_st, "R": R_v, "Kw": K_v, "V": V_v, "Alpha": al_v, "Beta": be_v, "Gw": gw_v, "S_out": S_out, "O": O_out}, {"BH": BH, "Ek": Ek, "Ev": Ev}, sp),
                "grn_triton": lambda: triton_grn_step(R3, K3, V3, al2, be2, gw3, S4),
            })
            record("grn_recurrent_step_f32", "256x64x64", res, "grn_triton", "grn_triton")
        except Exception as e:
            print(f"  [WARN] GRN-v3 Triton baseline skipped: {e}", flush=True)

    out_p = CHECKPOINTS_DIR / "bench_all_waves_report.json"
    out_p.write_text(json.dumps({"gpu": gpu_name, "arch": arch, "results": results}, indent=2) + "\n")
    print("=" * 100)
    print(f" Saved full report -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
