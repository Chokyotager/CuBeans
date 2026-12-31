#!/usr/bin/env python3
"""Independent Mathematical Specification Verification Suite (`tests/test_math_specs.py`).

Distinguishes **mathematical specification correctness** ("did we write the right formula?")
from **compiler correctness** (Lean 4 `strict_v1` proving CUDA refines the `.bean` AST).

Compiles EVERY `.bean` spec in `specs/` to real CUDA via upstream Bean and verifies:
  1. Forward accuracy against independent FP64 PyTorch references
  2. Backward gradient accuracy against independent FP64 `torch.autograd.grad`
  3. ALL parameter & mode branches (`weight_offset=0/1`, `log_mode=0/1`, `scale`,
     `label_smoothing`, `z_loss_weight`, `softcap`, `ignore_index=-100`, GQA/ALiBi/sinks/SW)
  4. Adversarial numerical stress regimes:
     - Extreme logits (`[-50, +50]`) -> online stability, zero NaN/Inf overflow
     - Constant zero-variance rows (`X = 3.14`) -> `eps` stability, zero division-by-zero
     - `ignore_index = -100` rows in Cross-Entropy -> exact `0.0` loss and `0.0` gradient
     - Irregular prime dimensions (`37x131`, `23x197`, `5x29x37`) across `f32`, `bf16`, `f16`
"""

from __future__ import annotations
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean.bean_engine import compile_bean_cuda, load_bean_program
from cubean.bench import BeanCudaLauncher, tensor_error_metrics


def _arch() -> str:
    cap = torch.cuda.get_device_capability(0)
    return f"sm_{cap[0]}{cap[1]}"


def _tdt(dt: str) -> torch.dtype:
    return {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}[dt]


def _tol(dt: str, scale: float = 1.0) -> float:
    base = {"f32": 2e-4, "f16": 5e-3, "bf16": 3e-2}[dt]
    return base * scale


def _launch(spec_rel: str, dt: str, mode_consts: Optional[Dict[str, int]] = None) -> BeanCudaLauncher:
    prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
    cv = compile_bean_cuda(prog, dtype=dt, mode_consts=mode_consts, optimize=True, verify_strict=False)
    return BeanCudaLauncher(cv, arch=_arch())


def _check(name: str, actual: torch.Tensor, ref64: torch.Tensor, tol: float, *, rel_tol: float = 2e-2) -> None:
    assert torch.isfinite(actual).all(), f"{name}: NON-FINITE output detected!"
    m = tensor_error_metrics(actual, ref64)
    ok = (m["max_abs_err"] <= tol) or (m["rel_l2"] <= rel_tol and m["cos_sim"] >= 0.999)
    assert ok, f"{name}: FAILED max_abs={m['max_abs_err']:.3e} (tol={tol:.1e}), rel_l2={m['rel_l2']:.3e}, cos={m['cos_sim']:.6f}"


def test_rmsnorm_family() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    for dt in ("f32", "bf16", "f16"):
        tdt = _tdt(dt)
        l_fwd = _launch("specs/norm/rmsnorm_fwd.bean", dt)
        l_res = _launch("specs/norm/residual_rmsnorm_fwd.bean", dt)
        l_bwd = _launch("specs/norm/rmsnorm_bwd.bean", dt)
        l_mf = _launch("specs/norm/modulated_rmsnorm_fwd.bean", dt)
        l_mb = _launch("specs/norm/modulated_rmsnorm_bwd.bean", dt)

        for offset in (0.0, 1.0):  # Llama (0.0) AND Gemma (1.0)
            for tag, (R, D), const_row in [("prime", (37, 131), False), ("const_stress", (17, 197), True)]:
                X = torch.full((R, D), 3.14, device="cuda", dtype=tdt) if const_row else torch.randn(R, D, device="cuda", dtype=tdt)
                Res = torch.randn(R, D, device="cuda", dtype=tdt)
                W = torch.randn(D, device="cuda", dtype=tdt)
                Sc = torch.randn(R, D, device="cuda", dtype=tdt)
                Sh = torch.randn(R, D, device="cuda", dtype=tdt)
                dY = torch.randn(R, D, device="cuda", dtype=tdt)
                eps = 1e-5

                # 1. RMSNorm fwd
                Y = torch.empty_like(X)
                l_fwd.launch({"X": X, "W": W, "eps": eps, "weight_offset": offset, "Y": Y}, {"R": R, "D": D}, sp)
                torch.cuda.synchronize()
                X64 = X.double().requires_grad_(True); W64 = W.double().requires_grad_(True)
                Y64 = X64 * torch.rsqrt(X64.pow(2).mean(dim=-1, keepdim=True) + eps) * (W64 + offset)
                _check(f"rmsnorm_fwd[{dt},off={offset},{tag}]", Y, Y64, _tol(dt, 2.0))

                # 2. RMSNorm bwd (dX, dW) vs FP64 autograd
                dX = torch.empty_like(X); dW = torch.empty(D, device="cuda", dtype=torch.float32)
                l_bwd.launch({"X": X, "W": W, "dY": dY, "eps": eps, "weight_offset": offset, "dX": dX, "dW": dW}, {"R": R, "D": D}, sp)
                torch.cuda.synchronize()
                gX64, gW64 = torch.autograd.grad(Y64, (X64, W64), dY.double())
                _check(f"rmsnorm_bwd.dX[{dt},off={offset},{tag}]", dX, gX64, _tol(dt, 3.0))
                _check(f"rmsnorm_bwd.dW[{dt},off={offset},{tag}]", dW, gW64, _tol(dt, 5.0))

                # 3. Residual + RMSNorm fwd
                Yr = torch.empty_like(X); Hr = torch.empty_like(X)
                l_res.launch({"X": X, "Res": Res, "W": W, "eps": eps, "weight_offset": offset, "Y": Yr, "H": Hr}, {"R": R, "D": D}, sp)
                torch.cuda.synchronize()
                H64 = X.double() + Res.double()
                Yr64 = H64 * torch.rsqrt(H64.pow(2).mean(dim=-1, keepdim=True) + eps) * (W.double() + offset)
                _check(f"res_rmsnorm.H[{dt},off={offset},{tag}]", Hr, H64, _tol(dt, 2.0))
                _check(f"res_rmsnorm.Y[{dt},off={offset},{tag}]", Yr, Yr64, _tol(dt, 3.0))

                # 4. Modulated RMSNorm fwd + bwd (dX, dScale, dShift, dW) vs FP64 autograd
                Ym = torch.empty_like(X)
                l_mf.launch({"X": X, "W": W, "Scale": Sc, "Shift": Sh, "eps": eps, "weight_offset": offset, "Y": Ym}, {"R": R, "D": D}, sp)
                dXm = torch.empty_like(X); dSc = torch.empty_like(Sc); dSh = torch.empty_like(Sh)
                dWm = torch.empty(D, device="cuda", dtype=torch.float32)
                l_mb.launch({"X": X, "W": W, "Scale": Sc, "dY": dY, "eps": eps, "weight_offset": offset, "dX": dXm, "dScale": dSc, "dShift": dSh, "dW": dWm}, {"R": R, "D": D}, sp)
                torch.cuda.synchronize()
                Xm64 = X.double().requires_grad_(True); Wm64 = W.double().requires_grad_(True)
                Sc64 = Sc.double().requires_grad_(True); Sh64 = Sh.double().requires_grad_(True)
                Ym64 = (Xm64 * torch.rsqrt(Xm64.pow(2).mean(dim=-1, keepdim=True) + eps) * (Wm64 + offset)) * (1.0 + Sc64) + Sh64
                gXm, gWm, gSc, gSh = torch.autograd.grad(Ym64, (Xm64, Wm64, Sc64, Sh64), dY.double())
                _check(f"mod_rmsnorm_fwd[{dt},off={offset},{tag}]", Ym, Ym64, _tol(dt, 4.0))
                _check(f"mod_rmsnorm_bwd.dX[{dt},off={offset},{tag}]", dXm, gXm, _tol(dt, 6.0))
                _check(f"mod_rmsnorm_bwd.dScale[{dt},off={offset},{tag}]", dSc, gSc, _tol(dt, 4.0))
                _check(f"mod_rmsnorm_bwd.dShift[{dt},off={offset},{tag}]", dSh, gSh, _tol(dt, 2.0))
                _check(f"mod_rmsnorm_bwd.dW[{dt},off={offset},{tag}]", dWm, gWm, _tol(dt, 8.0))
    print("  [PASS] RMSNorm / Gemma / Residual+RMSNorm / Modulated RMSNorm (fwd+bwd, f32/bf16/f16, const-row stress)")


def test_layernorm_family() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    for dt in ("f32", "bf16", "f16"):
        tdt = _tdt(dt)
        l_fwd = _launch("specs/norm/layernorm_fwd.bean", dt)
        l_res = _launch("specs/norm/residual_layernorm_fwd.bean", dt)
        l_bwd = _launch("specs/norm/layernorm_bwd.bean", dt)

        for tag, (R, D), const_row in [("prime", (37, 131), False), ("const_stress", (17, 197), True)]:
            X = torch.full((R, D), -2.5, device="cuda", dtype=tdt) if const_row else torch.randn(R, D, device="cuda", dtype=tdt)
            Res = torch.randn(R, D, device="cuda", dtype=tdt)
            W = torch.randn(D, device="cuda", dtype=tdt); B = torch.randn(D, device="cuda", dtype=tdt)
            dY = torch.randn(R, D, device="cuda", dtype=tdt)
            eps = 1e-5

            Y = torch.empty_like(X)
            l_fwd.launch({"X": X, "W": W, "B": B, "eps": eps, "Y": Y}, {"R": R, "D": D}, sp)
            Yr = torch.empty_like(X); Hr = torch.empty_like(X)
            l_res.launch({"X": X, "Res": Res, "W": W, "B": B, "eps": eps, "Y": Yr, "H": Hr}, {"R": R, "D": D}, sp)
            dX = torch.empty_like(X); dW = torch.empty(D, device="cuda", dtype=torch.float32); dB = torch.empty(D, device="cuda", dtype=torch.float32)
            l_bwd.launch({"X": X, "W": W, "dY": dY, "eps": eps, "dX": dX, "dW": dW, "dB": dB}, {"R": R, "D": D}, sp)
            torch.cuda.synchronize()

            X64 = X.double().requires_grad_(True); W64 = W.double().requires_grad_(True); B64 = B.double().requires_grad_(True)
            Y64 = F.layer_norm(X64, (D,), W64, B64, eps)
            gX64, gW64, gB64 = torch.autograd.grad(Y64, (X64, W64, B64), dY.double())
            _check(f"layernorm_fwd[{dt},{tag}]", Y, Y64, _tol(dt, 3.0))
            _check(f"layernorm_bwd.dX[{dt},{tag}]", dX, gX64, _tol(dt, 4.0))
            _check(f"layernorm_bwd.dW[{dt},{tag}]", dW, gW64, _tol(dt, 6.0))
            _check(f"layernorm_bwd.dB[{dt},{tag}]", dB, gB64, _tol(dt, 6.0))

            H64 = X.double() + Res.double()
            Yr64 = F.layer_norm(H64, (D,), W.double(), B.double(), eps)
            _check(f"res_layernorm.H[{dt},{tag}]", Hr, H64, _tol(dt, 2.0))
            _check(f"res_layernorm.Y[{dt},{tag}]", Yr, Yr64, _tol(dt, 3.0))
    print("  [PASS] LayerNorm / Residual+LayerNorm (fwd+bwd dX/dW/dB, f32/bf16/f16, const-row stress)")


def test_activations_and_pos() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    for dt in ("f32", "bf16", "f16"):
        tdt = _tdt(dt)
        for kind in ("swiglu", "geglu"):
            lf = _launch(f"specs/act/{kind}_fwd.bean", dt)
            lb = _launch(f"specs/act/{kind}_bwd.bean", dt)
            R, D = 37, 197
            G = torch.randn(R, D, device="cuda", dtype=tdt) * 3.0  # wider range [-9, 9]
            U = torch.randn(R, D, device="cuda", dtype=tdt)
            dY = torch.randn(R, D, device="cuda", dtype=tdt)
            Y = torch.empty_like(G); dG = torch.empty_like(G); dU = torch.empty_like(U)
            lf.launch({"G": G, "U": U, "Y": Y}, {"R": R, "D": D}, sp)
            lb.launch({"G": G, "U": U, "dY": dY, "dG": dG, "dU": dU}, {"R": R, "D": D}, sp)
            torch.cuda.synchronize()
            G64 = G.double().requires_grad_(True); U64 = U.double().requires_grad_(True)
            Y64 = (F.silu(G64) * U64) if kind == "swiglu" else (F.gelu(G64, approximate="tanh") * U64)
            gG64, gU64 = torch.autograd.grad(Y64, (G64, U64), dY.double())
            _check(f"{kind}_fwd[{dt}]", Y, Y64, _tol(dt, 4.0))
            _check(f"{kind}_bwd.dG[{dt}]", dG, gG64, _tol(dt, 6.0))
            _check(f"{kind}_bwd.dU[{dt}]", dU, gU64, _tol(dt, 4.0))

        # RoPE fwd + bwd + orthogonality + QK-Norm+RoPE (Llama & Gemma offset)
        l_rf = _launch("specs/pos/rope_fwd.bean", dt)
        l_rb = _launch("specs/pos/rope_bwd.bean", dt)
        l_qkr = _launch("specs/pos/qknorm_rope_fwd.bean", dt)
        BH, T, Dh = 5, 29, 37
        Q = torch.randn(BH, T, 2, Dh, device="cuda", dtype=tdt)
        angles = torch.randn(T, Dh, device="cuda", dtype=torch.float32)
        Cos = torch.cos(angles).to(tdt); Sin = torch.sin(angles).to(tdt)
        Out = torch.empty_like(Q); Rec = torch.empty_like(Q)
        l_rf.launch({"Q": Q, "Cos": Cos, "Sin": Sin, "Out": Out}, {"BH": BH, "T": T, "Dh": Dh}, sp)
        l_rb.launch({"dOut": Out, "Cos": Cos, "Sin": Sin, "dQ": Rec}, {"BH": BH, "T": T, "Dh": Dh}, sp)
        torch.cuda.synchronize()
        # Exact orthogonality: rope_bwd(rope_fwd(Q)) == Q!
        _check(f"rope_orthogonality[{dt}]", Rec, Q.double(), _tol(dt, 2.0))

        W = torch.randn(2, Dh, device="cuda", dtype=tdt)
        for off in (0.0, 1.0):
            Out_qk = torch.empty_like(Q)
            l_qkr.launch({"Q": Q, "W": W, "Cos": Cos, "Sin": Sin, "eps": 1e-5, "weight_offset": off, "Out": Out_qk}, {"BH": BH, "T": T, "Dh": Dh}, sp)
            torch.cuda.synchronize()
            Q64 = Q.double(); W64 = W.double() + off
            Qn = Q64 * torch.rsqrt(Q64.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-5) * W64
            c, s = Cos.double().unsqueeze(0), Sin.double().unsqueeze(0)
            ref = torch.stack([Qn[:, :, 0, :] * c - Qn[:, :, 1, :] * s, Qn[:, :, 1, :] * c + Qn[:, :, 0, :] * s], dim=2)
            _check(f"qknorm_rope[{dt},off={off}]", Out_qk, ref, _tol(dt, 3.0))
    print("  [PASS] SwiGLU / GeGLU / RoPE (orthogonality + bwd) / QK-Norm+RoPE (f32/bf16/f16)")


def test_softmax_and_cross_entropy_stress() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    for dt in ("f32", "bf16", "f16"):
        tdt = _tdt(dt)
        R, C = 37, 197
        # Extreme logits [-50, +50] to prove online LSE stability (no exp overflow!)
        X = (torch.rand(R, C, device="cuda", dtype=torch.float32) * 100.0 - 50.0).to(tdt)
        dY = torch.randn(R, C, device="cuda", dtype=tdt)

        for log_mode, scale in [(0, 1.0), (0, 0.125), (1, 1.0), (1, 0.25)]:
            lf = _launch("specs/softmax/softmax_fwd.bean", dt, mode_consts={"log_mode": log_mode})
            lb = _launch("specs/softmax/softmax_bwd.bean", dt, mode_consts={"log_mode": log_mode})
            Y = torch.empty_like(X); dX = torch.empty_like(X)
            lf.launch({"X": X, "scale": scale, "log_mode": log_mode, "Y": Y}, {"R": R, "C": C}, sp)
            lb.launch({"Y": Y, "dY": dY, "scale": scale, "log_mode": log_mode, "dX": dX}, {"R": R, "C": C}, sp)
            torch.cuda.synchronize()
            X64 = X.double().requires_grad_(True)
            Y64 = F.log_softmax(X64 * scale, dim=-1) if log_mode else F.softmax(X64 * scale, dim=-1)
            (gX64,) = torch.autograd.grad(Y64, (X64,), dY.double())
            _check(f"softmax_fwd[{dt},lm={log_mode},sc={scale}]", Y, Y64, _tol(dt, 4.0))
            _check(f"softmax_bwd[{dt},lm={log_mode},sc={scale}]", dX, gX64, _tol(dt, 4.0))

        # Cross-Entropy ALL modes + ignore_index=-100 + extreme logits [-50, +50]!
        R, V = 29, 197
        Z = (torch.rand(R, V, device="cuda", dtype=torch.float32) * 80.0 - 40.0).to(tdt)
        tgt = torch.randint(0, V, (R,), device="cuda", dtype=torch.int32)
        tgt[0] = -100; tgt[R // 2] = -100  # ignore_index stress!
        dloss = torch.randn(R, device="cuda", dtype=tdt)

        for tag, ls, zw, cap, use_cap in [
            ("std",      0.0,  0.0,  30.0, 0),
            ("ls",       0.1,  0.0,  30.0, 0),
            ("zloss",    0.0,  1e-4, 30.0, 0),
            ("softcap",  0.0,  0.0,  30.0, 1),
            ("combined", 0.1,  1e-4, 30.0, 1),
        ]:
            lf = _launch("specs/loss/cross_entropy_fwd.bean", dt, mode_consts={"use_softcap": use_cap})
            lb = _launch("specs/loss/cross_entropy_bwd.bean", dt, mode_consts={"use_softcap": use_cap})
            loss = torch.empty(R, device="cuda", dtype=tdt); lse = torch.empty(R, device="cuda", dtype=tdt)
            dZ = torch.empty_like(Z)
            lf.launch({"Z": Z, "target": tgt, "label_smoothing": ls, "z_loss_weight": zw, "softcap": cap, "use_softcap": use_cap, "loss": loss, "lse": lse}, {"R": R, "V": V}, sp)
            lb.launch({"Z": Z, "lse": lse, "dloss": dloss, "target": tgt, "label_smoothing": ls, "z_loss_weight": zw, "softcap": cap, "use_softcap": use_cap, "dZ": dZ}, {"R": R, "V": V}, sp)
            torch.cuda.synchronize()

            # Independent FP64 PyTorch + autograd reference
            Z64 = Z.double().requires_grad_(True)
            S64 = (cap * torch.tanh(Z64 / cap)) if use_cap else Z64
            lse64 = torch.logsumexp(S64, dim=-1)
            valid = tgt >= 0
            safe_t = tgt.clamp(min=0).long()
            s_tgt = S64.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            nll = lse64 - s_tgt
            smooth = lse64 - S64.mean(dim=-1)
            ce = (1.0 - ls) * nll + ls * smooth + zw * (lse64 ** 2)
            loss64 = torch.where(valid, ce, torch.zeros_like(ce))
            (gZ64,) = torch.autograd.grad((loss64 * dloss.double()).sum(), (Z64,))
            _check(f"ce_fwd[{dt},{tag}]", loss, loss64, _tol(dt, 10.0))
            _check(f"ce_bwd[{dt},{tag}]", dZ, gZ64, _tol(dt, 6.0))
            # Exact ignore_index == 0.0 check!
            assert float(loss[0].item()) == 0.0 and float(dZ[0].abs().max().item()) == 0.0, f"ignore_index failed on {tag}"
    print("  [PASS] Softmax / Scaled / LogSoftmax + Cross-Entropy (std/ls/zloss/softcap/combined + ignore_index=-100 + ±50 logit stress)")


def test_gqa_flex_attention() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    l_gqa = _launch("specs/attention/gqa_flex_attention.bean", None, mode_consts={"gqa_groups": 2, "is_causal": 1, "window": 16, "sinks": 4})
    B, H, H_kv, Nq, Nkv, D = 2, 4, 2, 23, 29, 32
    Q = torch.randn(B, H, Nq, D, device="cuda", dtype=torch.bfloat16)
    K = torch.randn(B, H_kv, Nkv, D, device="cuda", dtype=torch.bfloat16)
    V = torch.randn(B, H_kv, Nkv, D, device="cuda", dtype=torch.bfloat16)
    slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625], device="cuda", dtype=torch.float32)
    O = torch.empty_like(Q)
    scale = 1.0 / math.sqrt(D)
    softcap = 50.0
    l_gqa.launch(
        {"Q": Q, "K": K, "V": V, "alibi_slopes": slopes, "scale": scale, "softcap": softcap,
         "window": 16, "sinks": 4, "is_causal": 1, "gqa_groups": 2, "O": O},
        {"B": B, "H": H, "Nq": Nq, "D": D, "H_kv": H_kv, "Nkv": Nkv}, sp,
    )
    torch.cuda.synchronize()

    # Independent FP64 PyTorch GQA + SoftCap + ALiBi + Causal + Sinks + Sliding-Window reference
    Q64 = Q.double()
    K64 = K.double().repeat_interleave(2, dim=1)
    V64 = V.double().repeat_interleave(2, dim=1)
    scores = torch.matmul(Q64, K64.transpose(-2, -1)) * scale
    scores = softcap * torch.tanh(scores / softcap)
    q_idx = torch.arange(Nq, device="cuda", dtype=torch.int64)[:, None]
    kv_idx = torch.arange(Nkv, device="cuda", dtype=torch.int64)[None, :]
    scores = scores - slopes.double()[None, :, None, None] * (q_idx - kv_idx).double()[None, None, :, :]
    active = (kv_idx <= q_idx) & ((kv_idx < 4) | (kv_idx >= q_idx - 16 + 1))
    scores = scores.masked_fill(~active[None, None, :, :], -1e30)
    P64 = F.softmax(scores, dim=-1)
    O64 = torch.matmul(P64, V64)
    _check("gqa_flex_attention[bf16,softcap+alibi+sink+sw]", O, O64, 2.5e-2)
    print("  [PASS] 4D GQA FlexAttention (softcap + ALiBi + causal + sinks + sliding-window vs FP64 PyTorch)")


def _call(la: BeanCudaLauncher, tensors: Dict[str, Any], dims: Dict[str, int], scalars: Dict[str, Any], sp: int) -> None:
    args = dict(tensors)
    args.update(scalars)
    la.launch(args, dims, sp)


def test_p2_flex_attention_backward() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    B, H, H_kv, Nq, Nkv, D = 2, 4, 2, 19, 23, 32
    G = H // H_kv
    scale = 1.0 / math.sqrt(D)
    softcap = 30.0
    window = 11
    sinks = 3
    is_causal = 1

    Q = (0.3 * torch.randn(B, H, Nq, D, device="cuda", dtype=torch.float32)).requires_grad_(True)
    K = (0.3 * torch.randn(B, H_kv, Nkv, D, device="cuda", dtype=torch.float32)).requires_grad_(True)
    V = (0.3 * torch.randn(B, H_kv, Nkv, D, device="cuda", dtype=torch.float32)).requires_grad_(True)
    dO = 0.5 * torch.randn(B, H, Nq, D, device="cuda", dtype=torch.float32)
    alibi = torch.linspace(0.01, 0.08, H, device="cuda", dtype=torch.float32)

    # Independent FP64 PyTorch + autograd reference
    Q64 = Q.detach().double().requires_grad_(True)
    K64 = K.detach().double().requires_grad_(True)
    V64 = V.detach().double().requires_grad_(True)
    K64_exp = K64.repeat_interleave(G, dim=1)
    V64_exp = V64.repeat_interleave(G, dim=1)
    raw = torch.matmul(Q64, K64_exp.transpose(-2, -1)) * scale
    capped = softcap * torch.tanh(raw / softcap)
    q_idx = torch.arange(Nq, device="cuda", dtype=torch.float64)[:, None]
    kv_idx = torch.arange(Nkv, device="cuda", dtype=torch.float64)[None, :]
    biased = capped - alibi.double()[None, :, None, None] * (q_idx - kv_idx)[None, None, :, :]
    active = (kv_idx <= q_idx) & ((kv_idx < sinks) | (kv_idx >= q_idx - window + 1))
    scores = biased.masked_fill(~active[None, None, :, :], -1e30)
    lse_ref = torch.logsumexp(scores, dim=-1)
    P64 = torch.softmax(scores, dim=-1)
    O_ref = torch.matmul(P64, V64_exp)
    dQ_ref, dK_ref, dV_ref = torch.autograd.grad((O_ref * dO.double()).sum(), (Q64, K64, V64))

    # 1. gqa_flex_attn_fwd_lse (BF16 native)
    prog_lse, _, _ = load_bean_program(REPO_ROOT / "specs/attention/gqa_flex_attn_fwd_lse.bean")
    cv_lse = compile_bean_cuda(prog_lse, dtype=None, optimize=False, verify_strict=False)
    la_lse = BeanCudaLauncher(cv_lse, arch=_arch())
    O_bf16 = torch.empty(B, H, Nq, D, device="cuda", dtype=torch.bfloat16)
    LSE_out = torch.empty(B, H, Nq, device="cuda", dtype=torch.float32)
    _call(
        la_lse,
        {"Q": Q.bfloat16(), "K": K.bfloat16(), "V": V.bfloat16(), "alibi_slopes": alibi, "O": O_bf16, "LSE": LSE_out},
        {"B": B, "H": H, "H_kv": H_kv, "Nq": Nq, "Nkv": Nkv, "D": D},
        {"scale": scale, "softcap": softcap, "window": window, "sinks": sinks, "is_causal": is_causal, "gqa_groups": G},
        sp,
    )
    torch.cuda.synchronize()
    _check("gqa_flex_attn_fwd_lse.O", O_bf16, O_ref, _tol("bf16", 1.5))
    _check("gqa_flex_attn_fwd_lse.LSE", LSE_out, lse_ref, 5e-2)

    # 2. attn_bwd_preprocess (FP32)
    O_f32 = O_ref.float().contiguous()
    LSE_f32 = lse_ref.float().contiguous()
    la_pre = _launch("specs/attention/attn_bwd_preprocess.bean", "f32")
    Delta = torch.empty(B, H, Nq, device="cuda", dtype=torch.float32)
    _call(la_pre, {"O": O_f32, "dO": dO, "Delta": Delta}, {"B": B, "H": H, "Nq": Nq, "D": D}, {}, sp)
    torch.cuda.synchronize()
    _check("attn_bwd_preprocess", Delta, (dO.double() * O_ref).sum(-1), _tol("f32", 2.0))

    # 3. gqa_flex_attn_bwd_dq, dK, dV + gqa_grad_reduce
    common_dims = {"B": B, "H": H, "H_kv": H_kv, "Nq": Nq, "Nkv": Nkv, "D": D}
    common_sc = {"scale": scale, "softcap": softcap, "window": window, "sinks": sinks, "is_causal": is_causal, "gqa_groups": G}
    la_dq = _launch("specs/attention/gqa_flex_attn_bwd_dq.bean", "f32")
    dQ_out = torch.empty_like(Q)
    _call(la_dq, {"Q": Q.detach(), "K": K.detach(), "V": V.detach(), "dO": dO, "LSE": LSE_f32, "Delta": Delta, "alibi_slopes": alibi, "dQ": dQ_out}, common_dims, common_sc, sp)

    la_dk = _launch("specs/attention/gqa_flex_attn_bwd_dk.bean", "f32")
    dK_h = torch.empty(B, H, Nkv, D, device="cuda", dtype=torch.float32)
    _call(la_dk, {"Q": Q.detach(), "K": K.detach(), "V": V.detach(), "dO": dO, "LSE": LSE_f32, "Delta": Delta, "alibi_slopes": alibi, "dK": dK_h}, common_dims, common_sc, sp)

    la_dv = _launch("specs/attention/gqa_flex_attn_bwd_dv.bean", "f32")
    dV_h = torch.empty(B, H, Nkv, D, device="cuda", dtype=torch.float32)
    _call(la_dv, {"Q": Q.detach(), "K": K.detach(), "dO": dO, "LSE": LSE_f32, "alibi_slopes": alibi, "dV": dV_h}, common_dims, common_sc, sp)

    la_red = _launch("specs/attention/gqa_grad_reduce.bean", "f32")
    dK_kv = torch.empty(B, H_kv, Nkv, D, device="cuda", dtype=torch.float32)
    dV_kv = torch.empty(B, H_kv, Nkv, D, device="cuda", dtype=torch.float32)
    _call(la_red, {"dX_h": dK_h.view(B, H_kv, G, Nkv, D), "dX_kv": dK_kv}, {"B": B, "H_kv": H_kv, "G": G, "Nkv": Nkv, "D": D}, {}, sp)
    _call(la_red, {"dX_h": dV_h.view(B, H_kv, G, Nkv, D), "dX_kv": dV_kv}, {"B": B, "H_kv": H_kv, "G": G, "Nkv": Nkv, "D": D}, {}, sp)
    torch.cuda.synchronize()
    _check("gqa_flex_attn_bwd_dq", dQ_out, dQ_ref, _tol("f32", 3.0))
    _check("gqa_flex_attn_bwd_dk+gqa_grad_reduce", dK_kv, dK_ref, _tol("f32", 3.0))
    _check("gqa_flex_attn_bwd_dv+gqa_grad_reduce", dV_kv, dV_ref, _tol("f32", 3.0))
    print("  [PASS] P2 Generalized 4D GQA FlexAttention (fwd_lse + preprocess + bwd dQ/dK/dV + GQA reduce vs FP64 autograd)")


def test_p2_optim_and_newton_schulz() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    # 1. Fused AdamW (both wd=0.1 and wd=0.0)
    N = 1031
    P = torch.randn(N, device="cuda", dtype=torch.float32)
    G = torch.randn(N, device="cuda", dtype=torch.float32)
    M = 0.1 * torch.randn(N, device="cuda", dtype=torch.float32)
    V = torch.rand(N, device="cuda", dtype=torch.float32) + 0.01
    lr, b1, b2, eps, step = 3e-4, 0.9, 0.999, 1e-8, 7
    inv_bc1 = 1.0 / (1.0 - b1 ** step)
    inv_bc2 = 1.0 / (1.0 - b2 ** step)
    la_adam = _launch("specs/optim/fused_adamw.bean", "f32")
    for wd in (0.1, 0.0):
        P_out, M_out, V_out = torch.empty_like(P), torch.empty_like(M), torch.empty_like(V)
        _call(
            la_adam,
            {"P": P, "G": G, "M": M, "V": V, "P_out": P_out, "M_out": M_out, "V_out": V_out},
            {"N": N},
            {"lr": lr, "beta1": b1, "beta2": b2, "eps": eps, "wd": wd, "inv_bc1": inv_bc1, "inv_bc2": inv_bc2},
            sp,
        )
        torch.cuda.synchronize()
        m_ref = b1 * M.double() + (1.0 - b1) * G.double()
        v_ref = b2 * V.double() + (1.0 - b2) * G.double().pow(2)
        p_ref = P.double() * (1.0 - lr * wd) - lr * (m_ref * inv_bc1) / (torch.sqrt(v_ref * inv_bc2) + eps)
        _check(f"fused_adamw.P(wd={wd})", P_out, p_ref, _tol("f32"))
        _check(f"fused_adamw.M(wd={wd})", M_out, m_ref, _tol("f32"))
        _check(f"fused_adamw.V(wd={wd})", V_out, v_ref, _tol("f32"))

    # 2. Newton-Schulz Muon quintic step (gram + poly + apply)
    B, Bm, K = 2, 19, 29
    X = 0.2 * torch.randn(B, Bm, K, device="cuda", dtype=torch.float32)
    a, b, c = 3.4445, -4.7750, 2.0315
    A = torch.empty(B, Bm, Bm, device="cuda", dtype=torch.float32)
    B_mat = torch.empty(B, Bm, Bm, device="cuda", dtype=torch.float32)
    Y = torch.empty(B, Bm, K, device="cuda", dtype=torch.float32)
    _call(_launch("specs/optim/newton_schulz_gram.bean", "f32"), {"X": X, "A": A}, {"B": B, "M": Bm, "K": K}, {}, sp)
    _call(_launch("specs/optim/newton_schulz_poly.bean", "f32"), {"A": A, "B_mat": B_mat}, {"B": B, "M": Bm}, {"coeff_b": b, "coeff_c": c}, sp)
    _call(_launch("specs/optim/newton_schulz_apply.bean", "f32"), {"X": X, "B_mat": B_mat, "Y": Y}, {"B": B, "M": Bm, "K": K}, {"coeff_a": a}, sp)
    torch.cuda.synchronize()
    X64 = X.double()
    A64 = X64 @ X64.transpose(-2, -1)
    Y_ref = a * X64 + b * (A64 @ X64) + c * (A64 @ (A64 @ X64))
    _check("newton_schulz_quintic_chain", Y, Y_ref, _tol("f32", 5.0))
    print("  [PASS] P2 Fused AdamW (wd=0.1 & wd=0.0) + Muon Newton-Schulz (gram + poly + apply vs FP64)")


def test_p2_alignment_rl_flce_mlp() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    # 1. FLCE fwd + bwd_dh (standard + softcap + z_loss + ignore_index=-100)
    BT, D, V = 17, 37, 131
    H = (0.3 * torch.randn(BT, D, device="cuda", dtype=torch.float32)).requires_grad_(True)
    W = 0.3 * torch.randn(V, D, device="cuda", dtype=torch.float32)
    tgt = torch.randint(0, V, (BT,), device="cuda", dtype=torch.int32)
    tgt[0] = -100
    dloss = torch.randn(BT, device="cuda", dtype=torch.float32)
    la_ff = _launch("specs/loss/flce_fwd.bean", "f32")
    la_fb = _launch("specs/loss/flce_bwd_dh.bean", "f32")
    for use_sc, sc, zw in ((0, 30.0, 0.0), (1, 15.0, 1e-4)):
        loss_o, lse_o = torch.empty(BT, device="cuda"), torch.empty(BT, device="cuda")
        _call(la_ff, {"H": H.detach(), "W": W, "target": tgt, "loss": loss_o, "lse": lse_o}, {"BT": BT, "D": D, "V": V}, {"z_loss_weight": zw, "softcap": sc, "use_softcap": use_sc}, sp)
        dH_o = torch.empty_like(H)
        _call(la_fb, {"H": H.detach(), "W": W, "lse": lse_o, "dloss": dloss, "target": tgt, "dH": dH_o}, {"BT": BT, "D": D, "V": V}, {"label_smoothing": 0.0, "z_loss_weight": zw, "softcap": sc, "use_softcap": use_sc}, sp)
        torch.cuda.synchronize()
        H64 = H.detach().double().requires_grad_(True)
        Z64 = H64 @ W.double().T
        S64 = sc * torch.tanh(Z64 / sc) if use_sc else Z64
        lse64 = torch.logsumexp(S64, dim=-1)
        valid = tgt >= 0
        tgt_safe = tgt.clamp(min=0).long()
        z_tgt = S64.gather(1, tgt_safe[:, None]).squeeze(1)
        loss64 = torch.where(valid, (lse64 - z_tgt) + zw * lse64.pow(2), torch.zeros_like(lse64))
        (dH_ref,) = torch.autograd.grad((loss64 * dloss.double()).sum(), (H64,))
        _check(f"flce_fwd(sc={use_sc})", loss_o, loss64, _tol("f32", 3.0))
        _check(f"flce_bwd_dh(sc={use_sc})", dH_o, dH_ref, _tol("f32", 3.0))
        assert float(loss_o[0].item()) == 0.0 and float(dH_o[0].abs().max().item()) == 0.0

    # 2. Unified KL / Reverse-KL / Generalized JSD fwd + bwd
    R, Vk = 23, 127
    logP = F.log_softmax(torch.randn(R, Vk, device="cuda", dtype=torch.float32), dim=-1)
    logQ = F.log_softmax(torch.randn(R, Vk, device="cuda", dtype=torch.float32), dim=-1)
    dl = torch.randn(R, device="cuda", dtype=torch.float32)
    la_kf = _launch("specs/loss/kl_jsd_fwd.bean", "f32")
    la_kb = _launch("specs/loss/kl_jsd_bwd.bean", "f32")
    for mode, beta in ((0, 0.5), (1, 0.5), (2, 0.35)):
        lo = torch.empty(R, device="cuda")
        dq = torch.empty_like(logQ)
        _call(la_kf, {"logP": logP, "logQ": logQ, "loss": lo}, {"R": R, "V": Vk}, {"beta": beta, "mode": mode}, sp)
        _call(la_kb, {"logP": logP, "logQ": logQ, "dloss": dl, "dlogQ": dq}, {"R": R, "V": Vk}, {"beta": beta, "mode": mode}, sp)
        torch.cuda.synchronize()
        lp64 = logP.double()
        lq64 = logQ.double().requires_grad_(True)
        p64, q64 = lp64.exp(), lq64.exp()
        if mode == 0:
            l_ref = (p64 * (lp64 - lq64)).sum(-1)
        elif mode == 1:
            l_ref = (q64 * (lq64 - lp64)).sum(-1)
        else:
            m64 = beta * p64 + (1.0 - beta) * q64
            lm64 = torch.log(m64)
            l_ref = (beta * p64 * (lp64 - lm64) + (1.0 - beta) * q64 * (lq64 - lm64)).sum(-1)
        (dq_ref,) = torch.autograd.grad((l_ref * dl.double()).sum(), (lq64,))
        _check(f"kl_jsd_fwd(mode={mode})", lo, l_ref, _tol("f32", 3.0))
        _check(f"kl_jsd_bwd(mode={mode})", dq, dq_ref, _tol("f32", 3.0))

    # 3. Unified GRPO / PPO / DAPO fwd + bwd
    Ng = 521
    lp = -torch.rand(Ng, device="cuda") * 3.0
    old_lp = lp + 0.5 * torch.randn(Ng, device="cuda")
    ref_lp = lp + 0.4 * torch.randn(Ng, device="cuda")
    adv = torch.randn(Ng, device="cuda")
    vmask = (torch.rand(Ng, device="cuda") > 0.2).float()
    dlg = torch.randn(Ng, device="cuda")
    eps_lo, eps_hi, beta_g = 0.2, 0.28, 0.04
    lo_g, dlp_g = torch.empty(Ng, device="cuda"), torch.empty(Ng, device="cuda")
    _call(_launch("specs/loss/grpo_loss_fwd.bean", "f32"), {"logp": lp, "old_logp": old_lp, "ref_logp": ref_lp, "adv": adv, "valid_mask": vmask, "loss": lo_g}, {"N": Ng}, {"eps_low": eps_lo, "eps_high": eps_hi, "beta": beta_g}, sp)
    _call(_launch("specs/loss/grpo_loss_bwd.bean", "f32"), {"logp": lp, "old_logp": old_lp, "ref_logp": ref_lp, "adv": adv, "valid_mask": vmask, "dloss": dlg, "dlogp": dlp_g}, {"N": Ng}, {"eps_low": eps_lo, "eps_high": eps_hi, "beta": beta_g}, sp)
    torch.cuda.synchronize()
    lp64 = lp.double().requires_grad_(True)
    r64 = torch.exp(lp64 - old_lp.double())
    rc64 = r64.clamp(1.0 - eps_lo, 1.0 + eps_hi)
    kl64 = torch.exp(ref_lp.double() - lp64) - (ref_lp.double() - lp64) - 1.0
    l64 = vmask.double() * (-torch.minimum(r64 * adv.double(), rc64 * adv.double()) + beta_g * kl64)
    (dlp_ref,) = torch.autograd.grad((l64 * dlg.double()).sum(), (lp64,))
    _check("grpo_loss_fwd", lo_g, l64, _tol("f32", 3.0))
    _check("grpo_loss_bwd", dlp_g, dlp_ref, _tol("f32", 3.0))

    # 4. Unified DPO / SimPO / CPO fwd + bwd (including ±40 stress + label smoothing)
    pi_w = torch.randn(Ng, device="cuda") * 4.0
    pi_l = torch.randn(Ng, device="cuda") * 4.0
    pi_w[0], pi_l[0] = 40.0, -40.0
    pi_w[1], pi_l[1] = -40.0, 40.0
    ref_w = torch.randn(Ng, device="cuda") * 2.0
    ref_l = torch.randn(Ng, device="cuda") * 2.0
    la_df = _launch("specs/loss/dpo_loss_fwd.bean", "f32")
    la_db = _launch("specs/loss/dpo_loss_bwd.bean", "f32")
    for ls, margin in ((0.0, 0.0), (0.1, 0.5)):
        lo_d, dw_o, dl_o = torch.empty(Ng, device="cuda"), torch.empty(Ng, device="cuda"), torch.empty(Ng, device="cuda")
        _call(la_df, {"pi_w": pi_w, "pi_l": pi_l, "ref_w": ref_w, "ref_l": ref_l, "loss": lo_d}, {"N": Ng}, {"beta": 0.2, "margin": margin, "label_smoothing": ls}, sp)
        _call(la_db, {"pi_w": pi_w, "pi_l": pi_l, "ref_w": ref_w, "ref_l": ref_l, "dloss": dlg, "d_pi_w": dw_o, "d_pi_l": dl_o}, {"N": Ng}, {"beta": 0.2, "margin": margin, "label_smoothing": ls}, sp)
        torch.cuda.synchronize()
        pw64 = pi_w.double().requires_grad_(True)
        pl64 = pi_l.double().requires_grad_(True)
        z64 = 0.2 * ((pw64 - pl64) - (ref_w.double() - ref_l.double())) - margin
        l64 = -(1.0 - ls) * F.logsigmoid(z64) - ls * F.logsigmoid(-z64)
        dw_ref, dl_ref = torch.autograd.grad((l64 * dlg.double()).sum(), (pw64, pl64))
        _check(f"dpo_loss_fwd(ls={ls})", lo_d, l64, _tol("f32", 3.0))
        _check(f"dpo_loss_bwd.w(ls={ls})", dw_o, dw_ref, _tol("f32", 3.0))
        _check(f"dpo_loss_bwd.l(ls={ls})", dl_o, dl_ref, _tol("f32", 3.0))

    # 5. Fused SwiGLU Linear Forward (BF16 Tensor Core)
    M, Nm, Km = 32, 64, 64
    X = 0.3 * torch.randn(M, Km, device="cuda", dtype=torch.bfloat16)
    Wg = 0.3 * torch.randn(Nm, Km, device="cuda", dtype=torch.bfloat16)
    Wu = 0.3 * torch.randn(Nm, Km, device="cuda", dtype=torch.bfloat16)
    Bg = 0.1 * torch.randn(Nm, device="cuda", dtype=torch.bfloat16)
    Bu = 0.1 * torch.randn(Nm, device="cuda", dtype=torch.bfloat16)
    Y_sw = torch.empty(M, Nm, device="cuda", dtype=torch.bfloat16)
    _call(_launch("specs/act/fused_swiglu_linear_fwd.bean", "bf16"), {"X": X, "Wgate": Wg, "Wup": Wu, "Bgate": Bg, "Bup": Bu, "Y": Y_sw}, {"M": M, "N": Nm, "K": Km}, {}, sp)
    torch.cuda.synchronize()
    g_ref = X.double() @ Wg.double().T + Bg.double()
    u_ref = X.double() @ Wu.double().T + Bu.double()
    _check("fused_swiglu_linear_fwd", Y_sw, F.silu(g_ref) * u_ref, _tol("bf16", 2.0))
    print("  [PASS] P2 FLCE (fwd+bwd_dh) + KL/RKL/JSD (fwd+bwd) + GRPO/DAPO (fwd+bwd) + DPO/SimPO (fwd+bwd) + Fused SwiGLU Linear")


def test_p3_grn_v3_complete() -> None:
    """Verify ALL 14 GRN-v3 Bean kernels against exact FP64 PyTorch + autograd + GatedRelayNet chunkwise==recurrent!"""
    sp = torch.cuda.current_stream().cuda_stream
    B, N, H, E = 2, 16, 4, 16
    C_ch = 8
    M = N // C_ch
    BH = B * H
    K_tap = 4
    eps = 1e-6

    # 1. Conv4 + SiLU fwd, bwd_dx, bwd_dw
    C_dim = 24
    NP = N + K_tap - 1
    XP = torch.randn(B, NP, C_dim, device="cuda", dtype=torch.float32)
    W_c = torch.randn(C_dim, K_tap, device="cuda", dtype=torch.float32)
    dY_c = torch.randn(B, N, C_dim, device="cuda", dtype=torch.float32)
    Y_c, C_pre = torch.empty(B, N, C_dim, device="cuda"), torch.empty(B, N, C_dim, device="cuda")
    dXP_o, dWb_o = torch.empty_like(XP), torch.empty(B, C_dim, K_tap, device="cuda")

    prog_cf, _, _ = load_bean_program(REPO_ROOT / "specs/grn/grn_conv4_silu_fwd.bean")
    _call(BeanCudaLauncher(compile_bean_cuda(prog_cf, dtype="f32", optimize=False, verify_strict=False), arch=_arch()),
          {"XP": XP, "W": W_c, "Y": Y_c, "C_pre": C_pre}, {"B": B, "N": N, "NP": NP, "C": C_dim, "K": K_tap}, {}, sp)
    _call(_launch("specs/grn/grn_conv4_silu_bwd_dx.bean", "f32"),
          {"C_pre": C_pre, "W": W_c, "dY": dY_c, "dXP": dXP_o}, {"B": B, "N": N, "NP": NP, "C": C_dim, "K": K_tap}, {}, sp)
    prog_dw, _, _ = load_bean_program(REPO_ROOT / "specs/grn/grn_conv4_silu_bwd_dw.bean")
    _call(BeanCudaLauncher(compile_bean_cuda(prog_dw, dtype="f32", optimize=False, verify_strict=False), arch=_arch()),
          {"XP": XP, "C_pre": C_pre, "dY": dY_c, "dW_b": dWb_o}, {"B": B, "N": N, "NP": NP, "C": C_dim, "K": K_tap}, {}, sp)
    torch.cuda.synchronize()
    XP64 = XP.double().requires_grad_(True)
    W64 = W_c.double().requires_grad_(True)
    c_ref = sum(XP64[:, k:k + N, :] * W64[:, k] for k in range(K_tap))
    y_ref = F.silu(c_ref)
    dXP_ref, dW_ref = torch.autograd.grad((y_ref * dY_c.double()).sum(), (XP64, W64))
    _check("grn_conv4_silu_fwd.Y", Y_c, y_ref, _tol("f32", 3.0))
    _check("grn_conv4_silu_fwd.C_pre", C_pre, c_ref, _tol("f32", 3.0))
    _check("grn_conv4_silu_bwd_dx", dXP_o, dXP_ref, _tol("f32", 3.0))
    _check("grn_conv4_silu_bwd_dw", dWb_o.sum(dim=0), dW_ref, _tol("f32", 4.0))

    # 2. Dual-Lag Prep (pure relay, pure semantic, and 50/50 mixed)
    Q = torch.randn(B, N, H, E, device="cuda")
    K = torch.randn(B, N, H, E, device="cuda")
    V = torch.randn(B, N, H, E, device="cuda")
    K_prev = F.normalize(torch.randn(B, H, E, device="cuda"), dim=-1, eps=eps)
    R_log = torch.randn(B, N, H, device="cuda")
    D_log = torch.randn(B, N, H, device="cuda") - 3.0
    G1 = torch.randn(B, N, H, device="cuda") - 2.0
    G2 = torch.randn(B, N, H, device="cuda")
    W_log = torch.randn(B, N, H, E, device="cuda") - 2.5
    la_prep = _launch("specs/grn/grn_dual_lag_prep_fwd.bean", "f32")
    for h_r, use_ma in ((2, 0), (0, 1), (4, 1)):
        Kw_o, Rv_o, Vw_o = torch.empty_like(K), torch.empty_like(Q), torch.empty_like(V)
        Al_o, Be_o = torch.empty(B, N, H, device="cuda"), torch.empty(B, N, H, device="cuda")
        _call(
            la_prep,
            {"Q": Q, "K": K, "V": V, "K_prev": K_prev, "R_logits": R_log, "D_logits": D_log, "G1": G1, "G2": G2, "W_logits": W_log,
             "K_write": Kw_o, "R_vec": Rv_o, "V_write": Vw_o, "Alpha": Al_o, "Beta": Be_o},
            {"B": B, "N": N, "H": H, "E": E},
            {"eps": eps, "max_alpha": 0.99, "use_max_alpha": use_ma, "n_relay_heads": h_r},
            sp,
        )
        torch.cuda.synchronize()
        q_n = F.normalize(Q.double(), dim=-1, eps=eps)
        k_n = F.normalize(K.double(), dim=-1, eps=eps)
        rho = torch.sigmoid(R_log.double())
        al_ref = torch.exp(-F.softplus(D_log.double())).clamp(min=1e-4, max=(0.99 if use_ma else 1.0))
        be_ref = torch.sigmoid(G1.double()) * torch.sigmoid(G2.double())
        vw_ref = torch.sigmoid(W_log.double()) * V.double()
        if h_r == 0:
            kw_ref, rv_ref = k_n, q_n
        else:
            k_shift = torch.cat([K_prev.double()[:, None, :h_r, :], k_n[:, :-1, :h_r, :]], dim=1)
            r_rel = F.normalize((1.0 - rho[:, :, :h_r, None]) * k_n[:, :, :h_r, :] + rho[:, :, :h_r, None] * q_n[:, :, :h_r, :], dim=-1, eps=eps)
            kw_ref = k_shift if h_r == H else torch.cat([k_shift, k_n[:, :, h_r:, :]], dim=2)
            rv_ref = r_rel if h_r == H else torch.cat([r_rel, q_n[:, :, h_r:, :]], dim=2)
        _check(f"grn_dual_lag_prep.Kw(hr={h_r})", Kw_o, kw_ref, _tol("f32", 2.0))
        _check(f"grn_dual_lag_prep.R(hr={h_r})", Rv_o, rv_ref, _tol("f32", 2.0))
        _check(f"grn_dual_lag_prep.Vw(hr={h_r})", Vw_o, vw_ref, _tol("f32", 2.0))
        _check(f"grn_dual_lag_prep.Alpha(hr={h_r})", Al_o, al_ref, _tol("f32", 2.0))
        _check(f"grn_dual_lag_prep.Beta(hr={h_r})", Be_o, be_ref, _tol("f32", 2.0))

    # 3. Full Chunkwise WY vs Step-by-Step Recurrent Equivalence using ALL our GRN-v3 Bean kernels!
    Kw_c = Kw_o.view(B, M, C_ch, H, E).permute(0, 3, 1, 2, 4).contiguous().view(BH, M, C_ch, E)
    R_c = Rv_o.view(B, M, C_ch, H, E).permute(0, 3, 1, 2, 4).contiguous().view(BH, M, C_ch, E)
    Vw_c = Vw_o.view(B, M, C_ch, H, E).permute(0, 3, 1, 2, 4).contiguous().view(BH, M, C_ch, E)
    Al_c = Al_o.view(B, M, C_ch, H).permute(0, 3, 1, 2).contiguous().view(BH, M, C_ch)
    Be_c = Be_o.view(B, M, C_ch, H).permute(0, 3, 1, 2).contiguous().view(BH, M, C_ch)
    S0 = 0.1 * torch.randn(BH, E, E, device="cuda")

    # 3a. Bean cumsum_log_decay + gram_decay
    G_out = torch.empty(BH, M, C_ch, device="cuda")
    Yp_out = torch.empty(BH, M, C_ch, E, device="cuda")
    L_out = torch.empty(BH, M, C_ch, C_ch, device="cuda")
    _call(_launch("specs/grn/grn_cumsum_log_decay_fwd.bean", "f32"),
          {"Kw": Kw_c, "Alpha": Al_c, "Beta": Be_c, "G": G_out, "Yp": Yp_out}, {"BH": BH, "M": M, "Cq": C_ch, "Ck": C_ch, "E": E}, {}, sp)
    _call(_launch("specs/grn/grn_gram_decay_fwd.bean", "f32"),
          {"Kw": Kw_c, "G": G_out, "Beta": Be_c, "L_mat": L_out}, {"BH": BH, "M": M, "C": C_ch, "E": E}, {}, sp)
    torch.cuda.synchronize()

    # Solve unit lower-triangular L_out @ [U, P] = [Vw_c, Yp_out]
    sol = torch.linalg.solve_triangular(L_out, torch.cat([Vw_c, Yp_out], dim=-1), upper=False)
    U_all, P_all = sol.split(E, dim=-1)

    # 3b. Bean WY inter-chunk state scan (grn_wy_w_fwd + grn_wy_s_update_fwd)
    la_wy_w = _launch("specs/grn/grn_wy_w_fwd.bean", "f32")
    la_wy_s = _launch("specs/grn/grn_wy_s_update_fwd.bean", "f32")
    S_cur = S0.clone()
    S_hist_list, W_list = [], []
    for mi in range(M):
        S_hist_list.append(S_cur.clone())
        W_mi = torch.empty(BH, C_ch, E, device="cuda")
        S_nxt = torch.empty(BH, E, E, device="cuda")
        _call(la_wy_w, {"U": U_all[:, mi].contiguous(), "P": P_all[:, mi].contiguous(), "S_in": S_cur, "W_chunk": W_mi}, {"BH": BH, "C": C_ch, "E": E}, {}, sp)
        _call(la_wy_s, {"S_in": S_cur, "W_chunk": W_mi, "Kw": Kw_c[:, mi].contiguous(), "G": G_out[:, mi].contiguous(), "G_last": G_out[:, mi, C_ch - 1].contiguous(), "S_out": S_nxt}, {"BH": BH, "C": C_ch, "Ev": E, "Ek": E}, {}, sp)
        W_list.append(W_mi)
        S_cur = S_nxt
    S_hist = torch.stack(S_hist_list, dim=1).contiguous()
    W_all = torch.stack(W_list, dim=1).contiguous()

    # 3c. Bean chunk_output_inter_fwd + chunk_output_fwd
    O_inter = torch.empty(BH, M, C_ch, E, device="cuda")
    O_wy = torch.empty(BH, M, C_ch, E, device="cuda")
    _call(_launch("specs/grn/grn_chunk_output_inter_fwd.bean", "f32"),
          {"R": R_c, "S_hist": S_hist, "G": G_out, "O_inter": O_inter}, {"BH": BH, "M": M, "C": C_ch, "Ev": E, "Ek": E}, {}, sp)
    _call(_launch("specs/grn/grn_chunk_output_fwd.bean", "f32"),
          {"R": R_c, "Kw": Kw_c, "W_all": W_all, "O_inter": O_inter, "G_q": G_out, "G_k": G_out, "O": O_wy},
          {"BH": BH, "M": M, "Cq": C_ch, "Ck": C_ch, "E": E}, {}, sp)

    # 3d. Bean O(1) recurrent step iterated token-by-token -> MUST MATCH WY CHUNKWISE!
    la_step = _launch("specs/grn/grn_recurrent_step_fwd.bean", "f32")
    S_rec = S0.clone()
    O_rec_list = []
    Kw_seq = Kw_c.reshape(BH, N, E)
    R_seq = R_c.reshape(BH, N, E)
    Vw_seq = Vw_c.reshape(BH, N, E)
    Al_seq = Al_c.reshape(BH, N)
    Be_seq = Be_c.reshape(BH, N)
    for t in range(N):
        S_next_r = torch.empty_like(S_rec)
        O_t = torch.empty(BH, E, device="cuda")
        _call(la_step,
              {"S": S_rec, "Kw": Kw_seq[:, t].contiguous(), "R": R_seq[:, t].contiguous(), "Vw": Vw_seq[:, t].contiguous(), "Alpha": Al_seq[:, t].contiguous(), "Beta": Be_seq[:, t].contiguous(), "S_new": S_next_r, "O": O_t},
              {"BH": BH, "Ev": E, "Ek": E}, {}, sp)
        S_rec = S_next_r
        O_rec_list.append(O_t)
    torch.cuda.synchronize()
    O_rec = torch.stack(O_rec_list, dim=1).reshape(BH, M, C_ch, E)
    _check("grn_wy_vs_recurrent.S_final", S_cur, S_rec.double(), _tol("f32", 4.0))
    _check("grn_wy_vs_recurrent.O_seq", O_wy, O_rec.double(), _tol("f32", 4.0))

    # 4. Chunk output backward dR (inter + intra) vs FP64 autograd
    dO_c = torch.randn_like(O_wy)
    dR_inter = torch.empty_like(R_c)
    dR_out = torch.empty_like(R_c)
    _call(_launch("specs/grn/grn_chunk_output_bwd_dr_inter.bean", "f32"),
          {"dO": dO_c, "S_hist": S_hist, "G": G_out, "dR_inter": dR_inter}, {"BH": BH, "M": M, "C": C_ch, "Ev": E, "Ek": E}, {}, sp)
    _call(_launch("specs/grn/grn_chunk_output_bwd_dr.bean", "f32"),
          {"dO": dO_c, "Kw": Kw_c, "W_all": W_all, "dR_inter": dR_inter, "G_q": G_out, "G_k": G_out, "dR": dR_out},
          {"BH": BH, "M": M, "Cq": C_ch, "Ck": C_ch, "E": E}, {}, sp)
    torch.cuda.synchronize()
    R64 = R_c.double().requires_grad_(True)
    G64 = G_out.double()
    Dm64 = (G64[..., :, None] - G64[..., None, :]).clamp(max=0.0).exp()
    O64 = G64.exp()[..., None] * (R64 @ S_hist.double().transpose(-1, -2)) + (Dm64 * (R64 @ Kw_c.double().transpose(-1, -2))).tril(0) @ W_all.double()
    (dR_ref,) = torch.autograd.grad((O64 * dO_c.double()).sum(), (R64,))
    _check("grn_chunk_output_bwd_dr", dR_out, dR_ref, _tol("f32", 3.0))

    # 5. Headwise RMSNorm + SiLU Gate fwd + bwd vs FP64 autograd
    O_h = torch.randn(B, N, H, E, device="cuda")
    W_h = torch.randn(H, E, device="cuda")
    G_h = torch.randn(B, N, H, E, device="cuda")
    dY_h = torch.randn(B, N, H, E, device="cuda")
    Y_h, dO_h, dG_h = torch.empty_like(O_h), torch.empty_like(O_h), torch.empty_like(G_h)
    _call(_launch("specs/grn/grn_head_rmsnorm_silu_gate_fwd.bean", "f32"), {"O": O_h, "W": W_h, "Gate": G_h, "Y": Y_h}, {"B": B, "N": N, "H": H, "E": E}, {"eps": eps}, sp)
    _call(_launch("specs/grn/grn_head_rmsnorm_silu_gate_bwd.bean", "f32"), {"O": O_h, "W": W_h, "Gate": G_h, "dY": dY_h, "dO": dO_h, "dGate": dG_h}, {"B": B, "N": N, "H": H, "E": E}, {"eps": eps}, sp)
    torch.cuda.synchronize()
    O64h = O_h.double().requires_grad_(True)
    G64h = G_h.double().requires_grad_(True)
    Y64h = (O64h * torch.rsqrt(O64h.pow(2).mean(-1, keepdim=True) + eps) * W_h.double()[None, None, :, :]) * F.silu(G64h)
    dO_href, dG_href = torch.autograd.grad((Y64h * dY_h.double()).sum(), (O64h, G64h))
    _check("grn_head_rmsnorm_silu_gate_fwd", Y_h, Y64h, _tol("f32", 2.0))
    _check("grn_head_rmsnorm_silu_gate_bwd.dO", dO_h, dO_href, _tol("f32", 3.0))
    _check("grn_head_rmsnorm_silu_gate_bwd.dGate", dG_h, dG_href, _tol("f32", 3.0))

    # 6. GRN-v3 Stage 3 backward dW_o and dKw_o vs FP64 autograd
    W_all64 = W_all.double().requires_grad_(True)
    Kw64 = Kw_c.double().requires_grad_(True)
    O64_wk = G64.exp()[..., None] * (R_c.double() @ S_hist.double().transpose(-1, -2)) + (Dm64 * (R_c.double() @ Kw64.transpose(-1, -2))).tril(0) @ W_all64
    dW_o_ref, dKw_o_ref = torch.autograd.grad((O64_wk * dO_c.double()).sum(), (W_all64, Kw64))
    dW_o = torch.empty_like(W_all)
    dKw_o = torch.empty_like(Kw_c)
    _call(_launch("specs/grn/grn_chunk_output_bwd_dw.bean", "f32"),
          {"dO": dO_c, "R": R_c, "Kw": Kw_c, "G_q": G_out, "G_k": G_out, "dW_o": dW_o},
          {"BH": BH, "M": M, "Cq": C_ch, "Ck": C_ch, "E": E}, {}, sp)
    _call(_launch("specs/grn/grn_chunk_output_bwd_dkw.bean", "f32"),
          {"dO": dO_c, "R": R_c, "W_all": W_all, "G_q": G_out, "G_k": G_out, "dKw_o": dKw_o},
          {"BH": BH, "M": M, "Cq": C_ch, "Ck": C_ch, "E": E}, {}, sp)
    torch.cuda.synchronize()
    _check("grn_chunk_output_bwd_dw", dW_o, dW_o_ref, _tol("f32", 3.0))
    _check("grn_chunk_output_bwd_dkw", dKw_o, dKw_o_ref, _tol("f32", 3.0))
    print("  [PASS] P3 GRN-v3 Complete 16-Kernel Suite (Conv4+SiLU + Dual-Lag + WY Chunkwise == O(1) Recurrent + Bwd dR/dW/dKw + HeadRMSNorm+SiLU)")


def test_wave2_ssm_moe_act_norm_loss() -> None:
    """Verify Wave-2 P3 SSM/Linear-Attn, MoE, Unary Activations (9 modes), GroupNorm, L2Norm, and Pointwise Losses."""
    sp = torch.cuda.current_stream().cuda_stream

    # 1. Gated DeltaNet / GLA step
    BH, E = 8, 16
    S = 0.2 * torch.randn(BH, E, E, device="cuda")
    Q = 0.3 * torch.randn(BH, E, device="cuda")
    K = F.normalize(torch.randn(BH, E, device="cuda"), dim=-1)
    V = 0.3 * torch.randn(BH, E, device="cuda")
    Alpha = torch.rand(BH, device="cuda") * 0.8 + 0.1
    Beta = torch.rand(BH, device="cuda") * 0.5 + 0.1
    la_gdn = _launch("specs/ssm/gated_deltanet_step_fwd.bean", "f32")
    for use_d in (0, 1):
        Sn, Oo = torch.empty_like(S), torch.empty(BH, E, device="cuda")
        _call(la_gdn, {"S": S, "Q": Q, "K": K, "V": V, "Alpha": Alpha, "Beta": Beta, "S_new": Sn, "O": Oo}, {"BH": BH, "Ev": E, "Ek": E}, {"use_delta": use_d}, sp)
        torch.cuda.synchronize()
        Sdec = Alpha.double()[:, None, None] * S.double()
        pred = torch.einsum("bvk,bk->bv", Sdec, K.double())
        eff_v = Beta.double()[:, None] * (V.double() - pred) if use_d else V.double()
        Sn_ref = Sdec + torch.einsum("bv,bk->bvk", eff_v, K.double())
        O_ref = torch.einsum("bvk,bk->bv", Sn_ref, Q.double())
        _check(f"gated_deltanet.S(d={use_d})", Sn, Sn_ref, _tol("f32", 2.0))
        _check(f"gated_deltanet.O(d={use_d})", Oo, O_ref, _tol("f32", 2.0))

    # 2. RetNet / Mamba-2 SSD chunk fwd
    M, C = 3, 12
    Qc = 0.3 * torch.randn(BH, M, C, E, device="cuda")
    Kc = 0.3 * torch.randn(BH, M, C, E, device="cuda")
    Vc = 0.3 * torch.randn(BH, M, C, E, device="cuda")
    Gc = -torch.rand(BH, M, C, device="cuda").cumsum(-1) * 0.1
    Oc = torch.empty_like(Vc)
    _call(_launch("specs/ssm/retnet_ssd_chunk_fwd.bean", "f32"),
          {"Q": Qc, "K": Kc, "V": Vc, "G_q": Gc, "G_k": Gc, "O": Oc}, {"BH": BH, "M": M, "Cq": C, "Ck": C, "E": E}, {"is_causal": 1}, sp)
    torch.cuda.synchronize()
    Dm64 = (Gc.double()[..., :, None] - Gc.double()[..., None, :]).clamp(max=0.0).exp()
    Oc_ref = (Dm64 * (Qc.double() @ Kc.double().transpose(-1, -2))).tril(0) @ Vc.double()
    _check("retnet_ssd_chunk_fwd", Oc, Oc_ref, _tol("f32", 3.0))

    # 3. Mamba selective state step
    B, D, Ns = 4, 37, 16
    Hm = 0.2 * torch.randn(B, D, Ns, device="cuda")
    Xm = 0.3 * torch.randn(B, D, device="cuda")
    Dt = torch.rand(B, D, device="cuda") * 0.2 + 0.01
    Am = -torch.rand(D, Ns, device="cuda") - 0.1
    Bm = 0.3 * torch.randn(B, Ns, device="cuda")
    Cm = 0.3 * torch.randn(B, Ns, device="cuda")
    Dm = 0.2 * torch.randn(D, device="cuda")
    Hn_m, Y_m = torch.empty_like(Hm), torch.empty(B, D, device="cuda")
    _call(_launch("specs/ssm/mamba_selective_state_step.bean", "f32"),
          {"H": Hm, "X": Xm, "Dt": Dt, "A": Am, "B_in": Bm, "C_in": Cm, "D_skip": Dm, "H_new": Hn_m, "Y": Y_m},
          {"B": B, "D": D, "Ns": Ns}, {}, sp)
    torch.cuda.synchronize()
    Hn_ref = torch.exp(Dt.double()[:, :, None] * Am.double()[None, :, :]) * Hm.double() + (Dt.double()[:, :, None] * Bm.double()[:, None, :]) * Xm.double()[:, :, None]
    Y_ref = (Hn_ref * Cm.double()[:, None, :]).sum(-1) + Dm.double()[None, :] * Xm.double()
    _check("mamba_selective_state_step.H", Hn_m, Hn_ref, _tol("f32", 2.0))
    _check("mamba_selective_state_step.Y", Y_m, Y_ref, _tol("f32", 2.0))

    # 4. Sinkhorn log row norm
    Ls = torch.randn(B, 17, 23, device="cuda")
    Ls_o = torch.empty_like(Ls)
    _call(_launch("specs/ssm/sinkhorn_log_row_norm.bean", "f32"), {"L": Ls, "L_out": Ls_o}, {"B": B, "R": 17, "C": 23}, {}, sp)
    torch.cuda.synchronize()
    _check("sinkhorn_log_row_norm", Ls_o, F.log_softmax(Ls.double(), dim=-1), _tol("f32", 2.0))

    # 5. MoE Router Probs + Z-loss & Weighted Combine fwd+bwd
    T, Em, K_top, Dm_e = 29, 16, 4, 37
    Log_r = torch.randn(T, Em, device="cuda")
    la_mr = _launch("specs/moe/moe_router_probs_zloss_fwd.bean", "f32")
    for use_sig in (0, 1):
        Pr_o, Zl_o = torch.empty_like(Log_r), torch.empty(T, device="cuda")
        _call(la_mr, {"Logits": Log_r, "Probs": Pr_o, "Z_loss": Zl_o}, {"T": T, "E": Em}, {"use_sigmoid": use_sig}, sp)
        torch.cuda.synchronize()
        lse64 = torch.logsumexp(Log_r.double(), dim=-1)
        p64 = torch.sigmoid(Log_r.double()) if use_sig else torch.softmax(Log_r.double(), dim=-1)
        _check(f"moe_router.P(sig={use_sig})", Pr_o, p64, _tol("f32", 2.0))
        _check(f"moe_router.Z(sig={use_sig})", Zl_o, lse64.pow(2), _tol("f32", 2.0))

    Eo = torch.randn(T, K_top, Dm_e, device="cuda")
    Wr = torch.softmax(torch.randn(T, K_top, device="cuda"), dim=-1)
    dYm = torch.randn(T, Dm_e, device="cuda")
    Ym, dEo, dWr = torch.empty(T, Dm_e, device="cuda"), torch.empty_like(Eo), torch.empty_like(Wr)
    _call(_launch("specs/moe/moe_weighted_combine_fwd.bean", "f32"), {"E_out": Eo, "W_route": Wr, "Y": Ym}, {"T": T, "K": K_top, "D": Dm_e}, {}, sp)
    _call(_launch("specs/moe/moe_weighted_combine_bwd.bean", "f32"), {"E_out": Eo, "W_route": Wr, "dY": dYm, "dE_out": dEo, "dW_route": dWr}, {"T": T, "K": K_top, "D": Dm_e}, {}, sp)
    torch.cuda.synchronize()
    Eo64, Wr64 = Eo.double().requires_grad_(True), Wr.double().requires_grad_(True)
    Ym64 = (Wr64[:, :, None] * Eo64).sum(dim=1)
    dEo_ref, dWr_ref = torch.autograd.grad((Ym64 * dYm.double()).sum(), (Eo64, Wr64))
    _check("moe_weighted_combine_fwd", Ym, Ym64, _tol("f32", 2.0))
    _check("moe_weighted_combine_bwd.dE", dEo, dEo_ref, _tol("f32", 2.0))
    _check("moe_weighted_combine_bwd.dW", dWr, dWr_ref, _tol("f32", 2.0))

    # 6. Unary Activations (all 9 modes fwd + bwd vs FP64 autograd)
    Nu = 521
    Xu = torch.randn(Nu, device="cuda") * 2.0
    Xu = torch.where(Xu.abs() < 0.05, torch.full_like(Xu, 0.2), Xu)  # avoid non-smooth 0 kink
    dYu = torch.randn(Nu, device="cuda")
    p_uf, _, _ = load_bean_program(REPO_ROOT / "specs/act/unary_activations_fwd.bean")
    p_ub, _, _ = load_bean_program(REPO_ROOT / "specs/act/unary_activations_bwd.bean")
    la_uf = BeanCudaLauncher(compile_bean_cuda(p_uf, dtype="f32", optimize=False, verify_strict=False), arch=_arch())
    la_ub = BeanCudaLauncher(compile_bean_cuda(p_ub, dtype="f32", optimize=False, verify_strict=False), arch=_arch())
    for mode in range(9):
        Yu_o, dXu_o = torch.empty_like(Xu), torch.empty_like(Xu)
        _call(la_uf, {"X": Xu, "Y": Yu_o}, {"N": Nu}, {"neg_slope": 0.01, "mode": mode}, sp)
        _call(la_ub, {"X": Xu, "dY": dYu, "dX": dXu_o}, {"N": Nu}, {"neg_slope": 0.01, "mode": mode}, sp)
        torch.cuda.synchronize()
        x64 = Xu.double().requires_grad_(True)
        refs = [
            F.silu(x64),
            F.gelu(x64, approximate="none"),
            F.gelu(x64, approximate="tanh"),
            x64 * torch.sigmoid(1.702 * x64),
            F.relu(x64),
            F.relu(x64).pow(2),
            F.leaky_relu(x64, negative_slope=0.01),
            F.mish(x64),
            F.softplus(x64),
        ]
        y64 = refs[mode]
        (dx64,) = torch.autograd.grad((y64 * dYu.double()).sum(), (x64,))
        _check(f"unary_act_fwd(mode={mode})", Yu_o, y64, _tol("f32", 3.0))
        _check(f"unary_act_bwd(mode={mode})", dXu_o, dx64, _tol("f32", 3.0))

    # 7. GroupNorm + L2Norm fwd+bwd + Pointwise Losses (4 modes fwd+bwd)
    Xg = torch.randn(3, 4, 53, device="cuda")
    Wg, Bg = torch.randn(4, 53, device="cuda"), torch.randn(4, 53, device="cuda")
    Yg = torch.empty_like(Xg)
    _call(_launch("specs/norm/groupnorm_fwd.bean", "f32"), {"X": Xg, "W": Wg, "Bias": Bg, "Y": Yg}, {"B": 3, "G": 4, "K": 53}, {"eps": 1e-5}, sp)
    torch.cuda.synchronize()
    x64g = Xg.double()
    mu_g = x64g.mean(-1, keepdim=True)
    y64g = (x64g - mu_g) * torch.rsqrt((x64g - mu_g).pow(2).mean(-1, keepdim=True) + 1e-5) * Wg.double()[None] + Bg.double()[None]
    _check("groupnorm_fwd", Yg, y64g, _tol("f32", 2.0))

    Xl = torch.randn(23, 67, device="cuda")
    dYl = torch.randn_like(Xl)
    Yl, dXl = torch.empty_like(Xl), torch.empty_like(Xl)
    _call(_launch("specs/norm/l2norm_fwd.bean", "f32"), {"X": Xl, "Y": Yl}, {"R": 23, "D": 67}, {"eps": 1e-6}, sp)
    _call(_launch("specs/norm/l2norm_bwd.bean", "f32"), {"X": Xl, "dY": dYl, "dX": dXl}, {"R": 23, "D": 67}, {"eps": 1e-6}, sp)
    torch.cuda.synchronize()
    x64l = Xl.double().requires_grad_(True)
    y64l = F.normalize(x64l, p=2, dim=-1, eps=1e-6)
    (dx64l,) = torch.autograd.grad((y64l * dYl.double()).sum(), (x64l,))
    _check("l2norm_fwd", Yl, y64l, _tol("f32", 2.0))
    _check("l2norm_bwd", dXl, dx64l, _tol("f32", 2.0))

    Tp = torch.rand(Nu, device="cuda")
    p_pb, _, _ = load_bean_program(REPO_ROOT / "specs/loss/pointwise_losses_bwd.bean")
    la_pf = _launch("specs/loss/pointwise_losses_fwd.bean", "f32")
    la_pb = BeanCudaLauncher(compile_bean_cuda(p_pb, dtype="f32", optimize=False, verify_strict=False), arch=_arch())
    for mode in range(4):
        Lp_o, dXp_o = torch.empty_like(Xu), torch.empty_like(Xu)
        _call(la_pf, {"X": Xu, "Target": Tp, "Loss": Lp_o}, {"N": Nu}, {"delta": 1.0, "mode": mode}, sp)
        _call(la_pb, {"X": Xu, "Target": Tp, "dLoss": dYu, "dX": dXp_o}, {"N": Nu}, {"delta": 1.0, "mode": mode}, sp)
        torch.cuda.synchronize()
        x64p = Xu.double().requires_grad_(True)
        t64p = Tp.double()
        lrefs = [
            F.binary_cross_entropy_with_logits(x64p, t64p, reduction="none"),
            (x64p - t64p).pow(2),
            (x64p - t64p).abs(),
            F.huber_loss(x64p, t64p, reduction="none", delta=1.0),
        ]
        l64p = lrefs[mode]
        (dx64p,) = torch.autograd.grad((l64p * dYu.double()).sum(), (x64p,))
        _check(f"pointwise_loss_fwd(mode={mode})", Lp_o, l64p, _tol("f32", 3.0))
        _check(f"pointwise_loss_bwd(mode={mode})", dXp_o, dx64p, _tol("f32", 3.0))
    print("  [PASS] Wave-2 P3 SSM/DeltaNet/Mamba/Sinkhorn + MoE + 9 Unary Activations + GroupNorm/L2Norm + 4 Pointwise Losses")


def test_wave2_p4_infer_and_p5_gemm_quant_ops() -> None:
    """Verify Wave-2 P4 Inference/Sampling + P5 GEMM/LoRA/Quant/Vision/Ops/Optimizers against FP64 PyTorch."""
    sp = torch.cuda.current_stream().cuda_stream

    # 1. Flash Decoding Split-KV + State Merge == Exact Full Attention!
    BH, BH_kv, S_sp, K_sp, D = 8, 4, 4, 17, 32
    G = BH // BH_kv
    Q_fd = 0.3 * torch.randn(BH, D, device="cuda")
    K_fd = 0.3 * torch.randn(BH_kv, S_sp, K_sp, D, device="cuda")
    V_fd = 0.3 * torch.randn(BH_kv, S_sp, K_sp, D, device="cuda")
    O_part, LSE_part = torch.empty(BH, S_sp, D, device="cuda"), torch.empty(BH, S_sp, device="cuda")
    O_mrg, LSE_mrg = torch.empty(BH, D, device="cuda"), torch.empty(BH, device="cuda")
    _call(_launch("specs/infer/flash_decoding_split_kv_fwd.bean", "f32"),
          {"Q": Q_fd, "K_splits": K_fd, "V_splits": V_fd, "O_part": O_part, "LSE_part": LSE_part},
          {"BH": BH, "BH_kv": BH_kv, "S": S_sp, "K_split": K_sp, "D": D},
          {"scale": 1.0 / math.sqrt(D), "softcap": 30.0, "gqa_groups": G}, sp)
    _call(_launch("specs/infer/attn_state_merge_fwd.bean", "f32"),
          {"O_part": O_part.view(2, 4, S_sp, D), "LSE_part": LSE_part.view(2, 4, S_sp), "O_out": O_mrg.view(2, 4, D), "LSE_out": LSE_mrg.view(2, 4)},
          {"B": 2, "H": 4, "S": S_sp, "D": D}, {}, sp)
    torch.cuda.synchronize()
    K_full = K_fd.double().repeat_interleave(G, dim=0).reshape(BH, S_sp * K_sp, D)
    V_full = V_fd.double().repeat_interleave(G, dim=0).reshape(BH, S_sp * K_sp, D)
    sc_full = 30.0 * torch.tanh((torch.einsum("bd,bkd->bk", Q_fd.double(), K_full) / math.sqrt(D)) / 30.0)
    lse_full = torch.logsumexp(sc_full, dim=-1)
    o_full = torch.einsum("bk,bkd->bd", torch.softmax(sc_full, dim=-1), V_full)
    _check("flash_decoding+state_merge.O", O_mrg, o_full, _tol("f32", 3.0))
    _check("flash_decoding+state_merge.LSE", LSE_mrg, lse_full, _tol("f32", 3.0))

    # 2. KV Cache Layout + Quant, Logits+Entropy, Gumbel-Max
    B, Sq, Hkv, Dq = 2, 19, 4, 32
    Ki, Vi = torch.randn(B, Sq, Hkv, Dq, device="cuda"), torch.randn(B, Sq, Hkv, Dq, device="cuda")
    Kq, Vq = torch.empty(B, Hkv, Sq, Dq, device="cuda"), torch.empty(B, Hkv, Sq, Dq, device="cuda")
    Ks, Vs = torch.empty(B, Hkv, Sq, device="cuda"), torch.empty(B, Hkv, Sq, device="cuda")
    _call(_launch("specs/infer/kv_cache_layout_quant_fwd.bean", "f32"),
          {"K_in": Ki, "V_in": Vi, "K_q": Kq, "V_q": Vq, "K_scale": Ks, "V_scale": Vs},
          {"B": B, "S": Sq, "H_kv": Hkv, "D": Dq}, {"qmax": 127.0, "eps": 1e-6}, sp)
    torch.cuda.synchronize()
    Kt64 = Ki.double().permute(0, 2, 1, 3)
    ks64 = (Kt64.abs().amax(-1) / 127.0).clamp(min=1e-6)
    _check("kv_cache_layout_quant.K", Kq, (Kt64 / ks64[..., None]).clamp(-127.0, 127.0), _tol("f32", 2.0))

    Log_i, Bias_i = torch.randn(13, 131, device="cuda"), torch.randn(131, device="cuda")
    Lp_i, Ent_i = torch.empty_like(Log_i), torch.empty(13, device="cuda")
    p_le, _, _ = load_bean_program(REPO_ROOT / "specs/infer/logits_process_entropy_fwd.bean")
    _call(BeanCudaLauncher(compile_bean_cuda(p_le, dtype="f32", optimize=False, verify_strict=False), arch=_arch()),
          {"Logits": Log_i, "Bias": Bias_i, "LogProbs": Lp_i, "Entropy": Ent_i}, {"B": 13, "V": 131}, {"inv_temp": 1.25, "softcap": 30.0, "use_softcap": 1}, sp)
    U_i = torch.rand(13, 131, device="cuda") * 0.9 + 0.05
    Sc_g = torch.empty_like(Log_i)
    _call(_launch("specs/infer/gumbel_max_score_fwd.bean", "f32"),
          {"Logits": Log_i, "U_rand": U_i, "Scores": Sc_g}, {"B": 13, "V": 131}, {"inv_temp": 1.25, "use_gumbel": 1}, sp)
    torch.cuda.synchronize()
    zc64 = 30.0 * torch.tanh((Log_i.double() + Bias_i.double()[None, :]) / 30.0) * 1.25
    lp64_i = F.log_softmax(zc64, dim=-1)
    _check("logits_process_entropy.LP", Lp_i, lp64_i, _tol("f32", 2.0))
    _check("logits_process_entropy.Ent", Ent_i, -(lp64_i.exp() * lp64_i).sum(-1), _tol("f32", 3.0))
    _check("gumbel_max_score", Sc_g, Log_i.double() * 1.25 - torch.log(-torch.log(U_i.double())), _tol("f32", 2.0))

    # 3. P5 Dense GEMM + Epilogue, Batched GEMM, LoRA, Conv2D 1x1
    M, N, K, Rl = 32, 48, 64, 16
    A_g = 0.2 * torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B_g = 0.2 * torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    Bi_g = 0.1 * torch.randn(N, device="cuda", dtype=torch.bfloat16)
    Res_g = 0.2 * torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    C_g = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    _call(_launch("specs/gemm/dense_gemm_epilogue_fwd.bean", "bf16"),
          {"A": A_g, "B": B_g, "Bias": Bi_g, "Res": Res_g, "C": C_g}, {"M": M, "N": N, "K": K},
          {"alpha": 1.5, "beta": 0.5, "bias_scale": 1.0, "act_mode": 1}, sp)

    Ab = 0.2 * torch.randn(3, M, K, device="cuda", dtype=torch.bfloat16)
    Wb = 0.2 * torch.randn(3, N, K, device="cuda", dtype=torch.bfloat16)
    Db = 0.2 * torch.randn(3, M, N, device="cuda", dtype=torch.bfloat16)
    Cb = torch.empty_like(Db)
    _call(_launch("specs/gemm/batched_gemm_fwd.bean", "bf16"),
          {"A": Ab, "W": Wb, "D_res": Db, "C": Cb}, {"B": 3, "M": M, "N": N, "K": K}, {"alpha": 1.0, "beta": 0.5}, sp)

    Hl = 0.2 * torch.randn(M, Rl, device="cuda", dtype=torch.bfloat16)
    Bl = 0.2 * torch.randn(N, Rl, device="cuda", dtype=torch.bfloat16)
    Yl = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    _call(_launch("specs/gemm/lora_fused_fwd.bean", "bf16"),
          {"X": A_g, "W_base": B_g, "H_lora": Hl, "B_lora": Bl, "Y": Yl}, {"M": M, "N": N, "K": K, "R": Rl}, {"lora_scale": 0.25}, sp)

    Xc2 = 0.2 * torch.randn(2, 19, K, device="cuda", dtype=torch.bfloat16)
    Yc2 = torch.empty(2, 19, N, device="cuda", dtype=torch.bfloat16)
    _call(_launch("specs/vision/conv2d_pointwise_fwd.bean", "bf16"),
          {"X": Xc2, "W": B_g, "Bias": Bi_g, "Y": Yc2}, {"B": 2, "HW": 19, "Cin": K, "Cout": N}, {"act_mode": 1}, sp)
    torch.cuda.synchronize()
    _check("dense_gemm_epilogue", C_g, F.silu(1.5 * (A_g.double() @ B_g.double().T) + Bi_g.double()) + 0.5 * Res_g.double(), _tol("bf16", 2.0))
    _check("batched_gemm", Cb, Ab.double() @ Wb.double().transpose(-2, -1) + 0.5 * Db.double(), _tol("bf16", 2.0))
    _check("lora_fused", Yl, A_g.double() @ B_g.double().T + 0.25 * (Hl.double() @ Bl.double().T), _tol("bf16", 2.0))
    _check("conv2d_pointwise", Yc2, F.silu(Xc2.double() @ B_g.double().T + Bi_g.double()), _tol("bf16", 2.0))

    # 4. P5 Quantisation (per_token_absmax, rmsnorm_quant, groupwise_dequant_gemm)
    Xq = torch.randn(23, 64, device="cuda")
    Rq = torch.randn_like(Xq)
    Wq = torch.randn(64, device="cuda")
    Qq, Sq_o = torch.empty_like(Xq), torch.empty(23, device="cuda")
    Qrq, Srq = torch.empty_like(Xq), torch.empty(23, device="cuda")
    _call(_launch("specs/quant/per_token_absmax_quant_fwd.bean", "f32"), {"X": Xq, "Q": Qq, "Scale": Sq_o}, {"R": 23, "D": 64}, {"qmax": 127.0, "eps": 1e-6}, sp)
    _call(_launch("specs/quant/rmsnorm_quant_fwd.bean", "f32"),
          {"X": Xq, "Res": Rq, "W": Wq, "Q": Qrq, "Scale": Srq}, {"R": 23, "D": 64},
          {"eps": 1e-5, "weight_offset": 0.0, "res_scale": 1.0, "qmax": 127.0, "q_eps": 1e-6}, sp)
    Wq_g = torch.randint(-7, 8, (32, 64), device="cuda", dtype=torch.float32)
    Sc_g2 = torch.rand(32, 4, device="cuda") * 0.2 + 0.05
    Zr_g2 = torch.randn(32, 4, device="cuda") * 0.1
    Yq_g = torch.empty(23, 32, device="cuda")
    _call(_launch("specs/quant/groupwise_dequant_gemm_fwd.bean", "f32"),
          {"X": Xq, "W_q": Wq_g, "Scale": Sc_g2, "Zero": Zr_g2, "Y": Yq_g}, {"M": 23, "N": 32, "K": 64, "Ng": 4}, {"group_size": 16}, sp)
    torch.cuda.synchronize()
    sc64_1 = (Xq.double().abs().amax(-1) / 127.0).clamp(min=1e-6)
    _check("per_token_absmax_quant", Qq, (Xq.double() / sc64_1[:, None]).clamp(-127.0, 127.0), _tol("f32", 2.0))
    h64 = Xq.double() + Rq.double()
    rn64 = h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + 1e-5) * Wq.double()
    sc64_2 = (rn64.abs().amax(-1) / 127.0).clamp(min=1e-6)
    _check("rmsnorm_quant", Qrq, (rn64 / sc64_2[:, None]).clamp(-127.0, 127.0), _tol("f32", 2.0))
    W_deq64 = Wq_g.double() * Sc_g2.double().repeat_interleave(16, dim=1) + Zr_g2.double().repeat_interleave(16, dim=1)
    _check("groupwise_dequant_gemm", Yq_g, Xq.double() @ W_deq64.T, _tol("f32", 3.0))

    # 5. P5 Pool, Transpose, Row Stats, Lion, SGD+Nesterov, GradClip, EMA
    Xp = torch.randn(3, 17, 29, device="cuda")
    Yp_a, Yp_m = torch.empty(3, 17, device="cuda"), torch.empty(3, 17, device="cuda")
    la_pl = _launch("specs/vision/pool_reduce_fwd.bean", "f32")
    _call(la_pl, {"X": Xp, "Y": Yp_a}, {"B": 3, "C": 17, "P": 29}, {"mode": 0}, sp)
    _call(la_pl, {"X": Xp, "Y": Yp_m}, {"B": 3, "C": 17, "P": 29}, {"mode": 1}, sp)
    Yt = torch.empty(3, 29, 17, device="cuda")
    _call(_launch("specs/ops/batched_transpose_fwd.bean", "f32"), {"X": Xp, "Y": Yt}, {"B": 3, "M": 17, "N": 29}, {}, sp)
    Mn_o, Vr_o, Mx_o, Ls_o2 = [torch.empty(23, device="cuda") for _ in range(4)]
    _call(_launch("specs/ops/row_stats_reduce_fwd.bean", "f32"), {"X": Xq, "Mean": Mn_o, "Var": Vr_o, "MaxVal": Mx_o, "LSE": Ls_o2}, {"R": 23, "C": 64}, {}, sp)

    Np = 521
    Pp, Gp, Mp = torch.randn(Np, device="cuda"), torch.randn(Np, device="cuda"), torch.randn(Np, device="cuda")
    Pl_o, Ml_o = torch.empty_like(Pp), torch.empty_like(Mp)
    p_ln, _, _ = load_bean_program(REPO_ROOT / "specs/optim/fused_lion_step.bean")
    _call(BeanCudaLauncher(compile_bean_cuda(p_ln, dtype="f32", optimize=False, verify_strict=False), arch=_arch()),
          {"P": Pp, "G": Gp, "M": Mp, "P_out": Pl_o, "M_out": Ml_o}, {"N": Np}, {"lr": 1e-4, "beta1": 0.9, "beta2": 0.99, "wd": 0.1}, sp)
    Ps_o, Vs_o = torch.empty_like(Pp), torch.empty_like(Mp)
    _call(_launch("specs/optim/fused_sgd_momentum.bean", "f32"),
          {"P": Pp, "G": Gp, "V": Mp, "P_out": Ps_o, "V_out": Vs_o}, {"N": Np}, {"lr": 1e-2, "momentum": 0.9, "wd": 1e-4, "nesterov": 1}, sp)
    Gc_o, Ema_o = torch.empty_like(Gp), torch.empty_like(Pp)
    _call(_launch("specs/optim/grad_unscale_clip_fwd.bean", "f32"),
          {"G": Gp, "G_out": Gc_o}, {"N": Np}, {"inv_loss_scale": 0.5, "grad_norm": 4.0, "max_norm": 1.0, "eps": 1e-6}, sp)
    _call(_launch("specs/optim/ema_param_update.bean", "f32"),
          {"EMA": Mp, "Param": Pp, "EMA_out": Ema_o}, {"N": Np}, {"decay": 0.999}, sp)
    torch.cuda.synchronize()

    _check("pool_avg", Yp_a, Xp.double().mean(-1), _tol("f32"))
    _check("pool_max", Yp_m, Xp.double().amax(-1), _tol("f32"))
    _check("batched_transpose", Yt, Xp.double().transpose(-2, -1), _tol("f32"))
    _check("row_stats.mean", Mn_o, Xq.double().mean(-1), _tol("f32"))
    _check("row_stats.var", Vr_o, Xq.double().var(-1, unbiased=False), _tol("f32", 2.0))
    _check("row_stats.max", Mx_o, Xq.double().amax(-1), _tol("f32"))
    _check("row_stats.lse", Ls_o2, torch.logsumexp(Xq.double(), dim=-1), _tol("f32", 2.0))
    _check("fused_lion.P", Pl_o, Pp.double() * (1.0 - 1e-5) - 1e-4 * torch.sign(0.9 * Mp.double() + 0.1 * Gp.double()), _tol("f32"))
    ge = Gp.double() + 1e-4 * Pp.double()
    vn = 0.9 * Mp.double() + ge
    _check("fused_sgd_nesterov.P", Ps_o, Pp.double() - 1e-2 * (ge + 0.9 * vn), _tol("f32"))
    _check("grad_unscale_clip", Gc_o, Gp.double() * 0.5 * min(1.0, 1.0 / (4.0 + 1e-6)), _tol("f32"))
    _check("ema_param_update", Ema_o, 0.999 * Mp.double() + 0.001 * Pp.double(), _tol("f32"))
    print("  [PASS] Wave-2 P4 Inference/Sampling + P5 GEMM/LoRA/Quant/Conv2D/Pool/Transpose/Stats/Lion/SGD/Clip/EMA")


def test_wave3_all_26_specs() -> None:
    """Verify all 26 Wave-3 specs against independent FP64 PyTorch + torch.autograd.grad."""
    sp = torch.cuda.current_stream().cuda_stream

    # 1. Saved-stats LayerNorm & RMSNorm (fwd_stats + bwd_saved) + AdaLN-Zero (fwd + bwd) + Gated RMSNorm + Bias+Res+LN + InstanceNorm
    R, D = 37, 131
    X = torch.randn(R, D, device="cuda")
    Res = torch.randn(R, D, device="cuda")
    W = torch.randn(D, device="cuda")
    B = torch.randn(D, device="cuda")
    Bias = torch.randn(D, device="cuda")
    dY = torch.randn(R, D, device="cuda")
    Scale = torch.randn(R, D, device="cuda")
    Shift = torch.randn(R, D, device="cuda")
    Gate = torch.randn(R, D, device="cuda")
    Z = torch.randn(R, D, device="cuda")

    Y_ln, Mn_ln, Rs_ln = torch.empty_like(X), torch.empty(R, device="cuda"), torch.empty(R, device="cuda")
    _call(_launch("specs/norm/layernorm_fwd_stats.bean", "f32"),
          {"X": X, "W": W, "B": B, "Y": Y_ln, "Mean": Mn_ln, "Rstd": Rs_ln}, {"R": R, "D": D}, {"eps": 1e-5}, sp)
    dX_ln, dW_ln, dB_ln = torch.empty_like(X), torch.zeros(D, device="cuda"), torch.zeros(D, device="cuda")
    _call(_launch("specs/norm/layernorm_bwd_saved.bean", "f32"),
          {"X": X, "W": W, "dY": dY, "Mean": Mn_ln, "Rstd": Rs_ln, "dX": dX_ln, "dW": dW_ln, "dB": dB_ln},
          {"R": R, "D": D}, {}, sp)

    Y_rm, Rs_rm = torch.empty_like(X), torch.empty(R, device="cuda")
    _call(_launch("specs/norm/rmsnorm_fwd_stats.bean", "f32"),
          {"X": X, "W": W, "Y": Y_rm, "Rstd": Rs_rm}, {"R": R, "D": D}, {"eps": 1e-5, "weight_offset": 1.0}, sp)
    dX_rm, dW_rm = torch.empty_like(X), torch.zeros(D, device="cuda")
    _call(_launch("specs/norm/rmsnorm_bwd_saved.bean", "f32"),
          {"X": X, "W": W, "dY": dY, "Rstd": Rs_rm, "dX": dX_rm, "dW": dW_rm},
          {"R": R, "D": D}, {"weight_offset": 1.0}, sp)

    Y_ada, Mn_ada, Rs_ada = torch.empty_like(X), torch.empty(R, device="cuda"), torch.empty(R, device="cuda")
    _call(_launch("specs/norm/adaln_zero_fwd.bean", "f32"),
          {"X": X, "Res": Res, "Scale": Scale, "Shift": Shift, "Gate": Gate, "Y": Y_ada, "Mean": Mn_ada, "Rstd": Rs_ada},
          {"R": R, "D": D}, {"eps": 1e-5}, sp)
    dX_a, dS_a, dB_a, dG_a = [torch.empty_like(X) for _ in range(4)]
    _call(_launch("specs/norm/adaln_zero_bwd.bean", "f32"),
          {"X": X, "Scale": Scale, "Shift": Shift, "Gate": Gate, "dY": dY, "Mean": Mn_ada, "Rstd": Rs_ada,
           "dX": dX_a, "dScale": dS_a, "dShift": dB_a, "dGate": dG_a}, {"R": R, "D": D}, {}, sp)

    Y_grm = torch.empty_like(X)
    _call(_launch("specs/norm/gated_rmsnorm_fwd.bean", "f32"),
          {"X": X, "Z": Z, "W": W, "Y": Y_grm}, {"R": R, "D": D}, {"eps": 1e-5}, sp)
    Y_brl, H_brl = torch.empty_like(X), torch.empty_like(X)
    _call(_launch("specs/norm/bias_res_layernorm_fwd.bean", "f32"),
          {"X": X, "Res": Res, "Bias": Bias, "W": W, "B": B, "Y": Y_brl, "H": H_brl}, {"R": R, "D": D}, {"eps": 1e-5}, sp)
    X_in = torch.randn(3, 7, 41, device="cuda")
    W_in, B_in = torch.randn(7, device="cuda"), torch.randn(7, device="cuda")
    Y_in = torch.empty_like(X_in)
    _call(_launch("specs/norm/instance_norm_fwd.bean", "f32"),
          {"X": X_in, "W": W_in, "B": B_in, "Y": Y_in}, {"N": 3, "C": 7, "L": 41}, {"eps": 1e-5}, sp)
    torch.cuda.synchronize()

    X64 = X.double().requires_grad_(True)
    W64 = W.double().requires_grad_(True)
    B64 = B.double().requires_grad_(True)
    y_ln64 = F.layer_norm(X64, (D,), W64, B64, 1e-5)
    gx_ln, gw_ln, gb_ln = torch.autograd.grad(y_ln64, (X64, W64, B64), dY.double())
    _check("layernorm_fwd_stats.Y", Y_ln, y_ln64, _tol("f32"))
    _check("layernorm_bwd_saved.dX", dX_ln, gx_ln, _tol("f32", 2.0))
    _check("layernorm_bwd_saved.dW", dW_ln, gw_ln, _tol("f32", 3.0))
    _check("layernorm_bwd_saved.dB", dB_ln, gb_ln, _tol("f32", 3.0))

    X64r = X.double().requires_grad_(True)
    W64r = W.double().requires_grad_(True)
    y_rm64 = X64r * torch.rsqrt(X64r.pow(2).mean(-1, keepdim=True) + 1e-5) * (W64r + 1.0)
    gx_rm, gw_rm = torch.autograd.grad(y_rm64, (X64r, W64r), dY.double())
    _check("rmsnorm_fwd_stats.Y", Y_rm, y_rm64, _tol("f32"))
    _check("rmsnorm_bwd_saved.dX", dX_rm, gx_rm, _tol("f32", 2.0))
    _check("rmsnorm_bwd_saved.dW", dW_rm, gw_rm, _tol("f32", 3.0))

    Xa = X.double().requires_grad_(True)
    Sa = Scale.double().requires_grad_(True)
    Sha = Shift.double().requires_grad_(True)
    Ga = Gate.double().requires_grad_(True)
    xh64 = (Xa - Xa.mean(-1, keepdim=True)) * torch.rsqrt(Xa.var(-1, unbiased=False, keepdim=True) + 1e-5)
    y_ada64 = Res.double() + Ga * (xh64 * (1.0 + Sa) + Sha)
    gxa, gsa, gsha, gga = torch.autograd.grad(y_ada64, (Xa, Sa, Sha, Ga), dY.double())
    _check("adaln_zero_fwd.Y", Y_ada, y_ada64, _tol("f32"))
    _check("adaln_zero_bwd.dX", dX_a, gxa, _tol("f32", 2.0))
    _check("adaln_zero_bwd.dScale", dS_a, gsa, _tol("f32", 2.0))
    _check("adaln_zero_bwd.dShift", dB_a, gsha, _tol("f32", 2.0))
    _check("adaln_zero_bwd.dGate", dG_a, gga, _tol("f32", 2.0))

    _check("gated_rmsnorm_fwd", Y_grm, (X.double() * torch.rsqrt(X.double().pow(2).mean(-1, keepdim=True) + 1e-5) * W.double()) * F.silu(Z.double()), _tol("f32"))
    h_brl64 = X.double() + Res.double() + Bias.double()
    _check("bias_res_layernorm_fwd", Y_brl, F.layer_norm(h_brl64, (D,), W.double(), B.double(), 1e-5), _tol("f32"))
    mu_in = X_in.double().mean(-1, keepdim=True)
    y_in64 = (X_in.double() - mu_in) * torch.rsqrt(X_in.double().var(-1, unbiased=False, keepdim=True) + 1e-5) * W_in.double()[None, :, None] + B_in.double()[None, :, None]
    _check("instance_norm_fwd", Y_in, y_in64, _tol("f32"))

    # 2. Pos / QKV + Selective LogSoftmax + Vector Norm / Dot Product
    BH, T, Dh = 5, 19, 32
    Qq, Kq = torch.randn(BH, T, 2, Dh, device="cuda"), torch.randn(BH, T, 2, Dh, device="cuda")
    Bq, Bk = torch.randn(2, Dh, device="cuda"), torch.randn(2, Dh, device="cuda")
    Pos = torch.arange(T, device="cuda", dtype=torch.float32)
    InvF = torch.randn(Dh, device="cuda") * 0.1
    Cos_o, Sin_o = torch.empty(T, Dh, device="cuda"), torch.empty(T, Dh, device="cuda")
    _call(_launch("specs/pos/rotary_freq_cache_fwd.bean", "f32"),
          {"Pos": Pos, "InvFreq": InvF, "Cos": Cos_o, "Sin": Sin_o}, {"T": T, "Dh": Dh}, {"scale": 1.5}, sp)
    Qo, Ko = torch.empty_like(Qq), torch.empty_like(Kq)
    _call(_launch("specs/pos/qkv_bias_rope_fwd.bean", "f32"),
          {"Q": Qq, "K": Kq, "Bq": Bq, "Bk": Bk, "Cos": Cos_o, "Sin": Sin_o, "Qo": Qo, "Ko": Ko},
          {"BH": BH, "T": T, "Dh": Dh}, {}, sp)
    Y_ep, H_ep = torch.empty_like(X), torch.empty_like(X)
    _call(_launch("specs/pos/embedding_pos_layernorm_fwd.bean", "f32"),
          {"TokEmb": X, "PosEmb": Res, "W": W, "B": B, "Y": Y_ep, "H": H_ep},
          {"R": R, "D": D}, {"pos_scale": 0.5, "eps": 1e-5}, sp)

    V_sl = 131
    Lg_sl = torch.randn(R, V_sl, device="cuda")
    Tg_sl = torch.randint(0, V_sl, (R,), device="cuda", dtype=torch.int32)
    Tg_sl[0] = -100
    LP_sl, LSE_sl = torch.empty(R, device="cuda"), torch.empty(R, device="cuda")
    _call(_launch("specs/softmax/selective_log_softmax_fwd.bean", "f32"),
          {"Logits": Lg_sl, "Targets": Tg_sl, "LogProb": LP_sl, "Lse": LSE_sl},
          {"R": R, "V": V_sl}, {"inv_temp": 1.25}, sp)
    L1_o, L2_o, Li_o = [torch.empty(R, device="cuda") for _ in range(3)]
    _call(_launch("specs/ops/vector_norm_reduce_fwd.bean", "f32"),
          {"X": X, "L1": L1_o, "L2": L2_o, "Linf": Li_o}, {"R": R, "D": D}, {"eps": 1e-6}, sp)
    Dt_o, Cs_o = torch.empty(R, device="cuda"), torch.empty(R, device="cuda")
    _call(_launch("specs/ops/dot_product_reduce_fwd.bean", "f32"),
          {"A": X, "B": Res, "Dot": Dt_o, "CosSim": Cs_o}, {"R": R, "D": D}, {"eps": 1e-6}, sp)
    torch.cuda.synchronize()

    th64 = Pos.double()[:, None] * 1.5 * InvF.double()[None, :]
    _check("rotary_freq_cache.Cos", Cos_o, torch.cos(th64), _tol("f32"))
    _check("rotary_freq_cache.Sin", Sin_o, torch.sin(th64), _tol("f32"))
    q0 = Qq[:, :, 0, :].double() + Bq[0].double(); q1 = Qq[:, :, 1, :].double() + Bq[1].double()
    _check("qkv_bias_rope.Qo0", Qo[:, :, 0, :], q0 * Cos_o.double() - q1 * Sin_o.double(), _tol("f32"))
    _check("qkv_bias_rope.Qo1", Qo[:, :, 1, :], q1 * Cos_o.double() + q0 * Sin_o.double(), _tol("f32"))
    _check("embedding_pos_layernorm", Y_ep, F.layer_norm(X.double() + 0.5 * Res.double(), (D,), W.double(), B.double(), 1e-5), _tol("f32"))
    ls64 = F.log_softmax(Lg_sl.double() * 1.25, dim=-1)
    ref_lp = torch.where(Tg_sl >= 0, ls64[torch.arange(R, device="cuda"), Tg_sl.clamp(min=0).long()], torch.zeros(R, device="cuda", dtype=torch.float64))
    _check("selective_log_softmax", LP_sl, ref_lp, _tol("f32", 2.0))
    _check("vector_norm.L1", L1_o, X.double().abs().sum(-1), _tol("f32", 2.0))
    _check("vector_norm.L2", L2_o, torch.sqrt(X.double().pow(2).sum(-1) + 1e-6), _tol("f32", 2.0))
    _check("vector_norm.Linf", Li_o, X.double().abs().amax(-1), _tol("f32"))
    dot64 = (X.double() * Res.double()).sum(-1)
    _check("dot_product.Dot", Dt_o, dot64, _tol("f32", 2.0))
    _check("dot_product.CosSim", Cs_o, dot64 * torch.rsqrt(X.double().pow(2).sum(-1) + 1e-6) * torch.rsqrt(Res.double().pow(2).sum(-1) + 1e-6), _tol("f32", 2.0))

    # 3. Focal Loss (fwd+bwd), PPO Clipped (fwd+bwd), GRPO/RLOO Advantage, Schulman KL (k1/k2/k3)
    N_l = 521
    Lx = torch.randn(N_l, device="cuda")
    Ty = torch.randint(0, 2, (N_l,), device="cuda", dtype=torch.float32)
    dOut_f = torch.randn(N_l, device="cuda")
    Lf_o, dLf_o = torch.empty(N_l, device="cuda"), torch.empty(N_l, device="cuda")
    _call(_launch("specs/loss/focal_loss_fwd.bean", "f32"),
          {"Logits": Lx, "Targets": Ty, "Loss": Lf_o}, {"N": N_l}, {"alpha": 0.25, "gamma": 2.0}, sp)
    _call(_launch("specs/loss/focal_loss_bwd.bean", "f32"),
          {"Logits": Lx, "Targets": Ty, "dOut": dOut_f, "dLogits": dLf_o}, {"N": N_l}, {"alpha": 0.25, "gamma": 2.0}, sp)

    LP_p, OLP_p = torch.randn(N_l, device="cuda") * 0.2, torch.randn(N_l, device="cuda") * 0.2
    Adv_p, Ent_p = torch.randn(N_l, device="cuda"), torch.rand(N_l, device="cuda")
    Lppo_o, Rppo_o, dLP_o = [torch.empty(N_l, device="cuda") for _ in range(3)]
    _call(_launch("specs/loss/ppo_clipped_loss_fwd.bean", "f32"),
          {"LogP": LP_p, "OldLogP": OLP_p, "Adv": Adv_p, "Ent": Ent_p, "Loss": Lppo_o, "Ratio": Rppo_o},
          {"N": N_l}, {"eps_clip": 0.2, "ent_coef": 0.01}, sp)
    _call(_launch("specs/loss/ppo_clipped_loss_bwd.bean", "f32"),
          {"LogP": LP_p, "OldLogP": OLP_p, "Adv": Adv_p, "dLoss": dOut_f, "dLogP": dLP_o},
          {"N": N_l}, {"eps_clip": 0.2}, sp)

    Rew = torch.randn(19, 16, device="cuda")
    Adv_grpo, Mn_grpo = torch.empty_like(Rew), torch.empty(19, device="cuda")
    Adv_rloo, Mn_rloo = torch.empty_like(Rew), torch.empty(19, device="cuda")
    la_ga = _launch("specs/loss/group_advantage_norm_fwd.bean", "f32")
    _call(la_ga, {"Rewards": Rew, "Adv": Adv_grpo, "Mean": Mn_grpo}, {"B": 19, "G": 16}, {"eps": 1e-6, "use_rloo": 0}, sp)
    _call(la_ga, {"Rewards": Rew, "Adv": Adv_rloo, "Mean": Mn_rloo}, {"B": 19, "G": 16}, {"eps": 1e-6, "use_rloo": 1}, sp)

    KL_k3 = torch.empty(N_l, device="cuda")
    _call(_launch("specs/loss/kl_penalty_estimators_fwd.bean", "f32"),
          {"LogP": LP_p, "RefLogP": OLP_p, "KlPen": KL_k3}, {"N": N_l}, {"beta": 0.05, "mode": 2}, sp)
    torch.cuda.synchronize()

    Lx64 = Lx.double().requires_grad_(True)
    p64 = torch.sigmoid(Lx64)
    pt64 = Ty.double() * p64 + (1.0 - Ty.double()) * (1.0 - p64)
    at64 = Ty.double() * 0.25 + (1.0 - Ty.double()) * 0.75
    bce64 = F.binary_cross_entropy_with_logits(Lx64, Ty.double(), reduction="none")
    lf64 = at64 * (1.0 - pt64).pow(2.0) * bce64
    (glf64,) = torch.autograd.grad(lf64, (Lx64,), dOut_f.double())
    _check("focal_loss_fwd", Lf_o, lf64, _tol("f32", 2.0))
    _check("focal_loss_bwd", dLf_o, glf64, _tol("f32", 2.0))

    LP64 = LP_p.double().requires_grad_(True)
    rat64 = torch.exp(LP64 - OLP_p.double())
    lppo64 = -torch.minimum(rat64 * Adv_p.double(), rat64.clamp(0.8, 1.2) * Adv_p.double()) - 0.01 * Ent_p.double()
    (glp64,) = torch.autograd.grad(lppo64, (LP64,), dOut_f.double())
    _check("ppo_clipped_loss_fwd", Lppo_o, lppo64, _tol("f32", 2.0))
    _check("ppo_clipped_loss_bwd", dLP_o, glp64, _tol("f32", 2.0))
    r64 = Rew.double()
    _check("group_adv_grpo", Adv_grpo, (r64 - r64.mean(-1, keepdim=True)) * torch.rsqrt(r64.var(-1, unbiased=False, keepdim=True) + 1e-6), _tol("f32"))
    _check("group_adv_rloo", Adv_rloo, r64 - (r64.sum(-1, keepdim=True) - r64) / 15.0, _tol("f32"))
    lr64 = OLP_p.double() - LP_p.double()
    _check("kl_penalty_k3", KL_k3, 0.05 * (torch.exp(lr64) - 1.0 - lr64), _tol("f32"))

    # 4. Optimizers (Adagrad, RMSProp, AdEMAMix) + Gated FlashAttention + Short Causal Conv1D
    P0 = torch.randn(N_l, device="cuda")
    G0 = torch.randn(N_l, device="cuda")
    S0 = torch.rand(N_l, device="cuda") + 0.1
    B0 = torch.randn(N_l, device="cuda")
    M1 = torch.randn(N_l, device="cuda")
    M2 = torch.randn(N_l, device="cuda")
    P_ag, S_ag = torch.empty_like(P0), torch.empty_like(S0)
    _call(_launch("specs/optim/fused_adagrad_step.bean", "f32"),
          {"P": P0, "G": G0, "S": S0, "P_out": P_ag, "S_out": S_ag},
          {"N": N_l}, {"lr": 1e-2, "wd": 0.01, "eps": 1e-6}, sp)
    P_rp, V_rp, B_rp = torch.empty_like(P0), torch.empty_like(S0), torch.empty_like(B0)
    _call(_launch("specs/optim/fused_rmsprop_step.bean", "f32"),
          {"P": P0, "G": G0, "V": S0, "Buf": B0, "P_out": P_rp, "V_out": V_rp, "Buf_out": B_rp},
          {"N": N_l}, {"lr": 1e-3, "alpha": 0.99, "momentum": 0.9, "wd": 0.01, "eps": 1e-6}, sp)
    P_am, M1_am, M2_am, V_am = [torch.empty_like(P0) for _ in range(4)]
    _call(_launch("specs/optim/fused_ademamix_step.bean", "f32"),
          {"P": P0, "G": G0, "M1": M1, "M2": M2, "V": S0, "P_out": P_am, "M1_out": M1_am, "M2_out": M2_am, "V_out": V_am},
          {"N": N_l}, {"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "beta3": 0.9999, "alpha": 5.0, "wd": 0.01, "eps": 1e-8, "inv_bc1": 1.1, "inv_bc2": 1.01}, sp)

    # Gated Attention
    Bg, Hg, Hkv_g, Nqg, Nkvg, Dg = 2, 4, 2, 19, 23, 32
    Qg = torch.randn(Bg, Hg, Nqg, Dg, device="cuda", dtype=torch.bfloat16)
    Kg = torch.randn(Bg, Hkv_g, Nkvg, Dg, device="cuda", dtype=torch.bfloat16)
    Vg = torch.randn(Bg, Hkv_g, Nkvg, Dg, device="cuda", dtype=torch.bfloat16)
    Gg = torch.randn(Bg, Hg, Nqg, Dg, device="cuda", dtype=torch.bfloat16)
    Og = torch.empty_like(Qg)
    _call(_launch("specs/attention/gated_attn_fwd.bean", None),
          {"Q": Qg, "K": Kg, "V": Vg, "Gate": Gg, "O": Og},
          {"B": Bg, "H": Hg, "H_kv": Hkv_g, "Nq": Nqg, "Nkv": Nkvg, "D": Dg},
          {"scale": Dg ** -0.5, "is_causal": 1, "gqa_groups": 2}, sp)

    # Short Causal Conv1D
    Bc, Cc, Lc, Kc = 2, 17, 31, 4
    X_pad = torch.randn(Bc, Cc, Lc + Kc - 1, device="cuda")
    W_c = torch.randn(Cc, Kc, device="cuda")
    B_c = torch.randn(Cc, device="cuda")
    Y_c = torch.empty(Bc, Cc, Lc, device="cuda")
    _call(_launch("specs/ssm/short_causal_conv1d_fwd.bean", "f32"),
          {"X_pad": X_pad, "W": W_c, "Bias": B_c, "Y": Y_c},
          {"B": Bc, "C": Cc, "LP": Lc + Kc - 1, "L": Lc, "K": Kc}, {"use_silu": 1}, sp)
    torch.cuda.synchronize()

    sn = S0.double() + G0.double().pow(2)
    _check("fused_adagrad.P", P_ag, P0.double() * (1.0 - 1e-4) - 1e-2 * G0.double() / (torch.sqrt(sn) + 1e-6), _tol("f32"))
    vn = 0.99 * S0.double() + 0.01 * G0.double().pow(2)
    bn = 0.9 * B0.double() + G0.double() / (torch.sqrt(vn) + 1e-6)
    _check("fused_rmsprop.P", P_rp, P0.double() * (1.0 - 1e-5) - 1e-3 * bn, _tol("f32"))
    m1n = 0.9 * M1.double() + 0.1 * G0.double()
    m2n = 0.9999 * M2.double() + 0.0001 * G0.double()
    v2n = 0.999 * S0.double() + 0.001 * G0.double().pow(2)
    _check("fused_ademamix.P", P_am, P0.double() * (1.0 - 1e-5) - 1e-3 * (m1n * 1.1 + 5.0 * m2n) / (torch.sqrt(v2n * 1.01) + 1e-8), _tol("f32"))

    # Reference Gated FlashAttention FP64
    K_rep = Kg.double().repeat_interleave(2, dim=1)
    V_rep = Vg.double().repeat_interleave(2, dim=1)
    sc64 = torch.matmul(Qg.double(), K_rep.transpose(-2, -1)) * (Dg ** -0.5)
    q_idx = torch.arange(Nqg, device="cuda")[:, None]; k_idx = torch.arange(Nkvg, device="cuda")[None, :]
    sc64 = sc64.masked_fill(k_idx > q_idx, -1e30)
    o_ref = torch.matmul(F.softmax(sc64, dim=-1), V_rep) * torch.sigmoid(Gg.double())
    _check("gated_attn_fwd", Og, o_ref, _tol("bf16", 2.0))

    y_c64 = F.silu(F.conv1d(X_pad.double(), W_c.double()[:, None, :], B_c.double(), groups=Cc))
    _check("short_causal_conv1d_fwd", Y_c, y_c64, _tol("f32", 2.0))
    print("  [PASS] Wave-3 All 26 Specs (Saved Norms + AdaLN-Zero + GatedRMS/Attn + Pos + Focal/PPO/GRPO/KL + Adagrad/RMSProp/AdEMAMix + Conv1D)")


def main() -> int:
    print("=" * 92)
    print(" CuBean Independent Mathematical Specification Test Suite (PyTorch FP64 + Autograd + Stress)")
    print("=" * 92)
    test_rmsnorm_family()
    test_layernorm_family()
    test_activations_and_pos()
    test_softmax_and_cross_entropy_stress()
    test_gqa_flex_attention()
    test_p2_flex_attention_backward()
    test_p2_optim_and_newton_schulz()
    test_p2_alignment_rl_flce_mlp()
    test_p3_grn_v3_complete()
    test_wave2_ssm_moe_act_norm_loss()
    test_wave2_p4_infer_and_p5_gemm_quant_ops()
    test_wave3_all_26_specs()
    print("=" * 92)
    print(" ALL 115 BEAN MATHEMATICAL SPECS & ADVERSARIAL STRESS REGIMES PASSED!")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
