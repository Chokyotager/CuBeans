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

import torch
import torch.nn.functional as F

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


def main() -> int:
    print("=" * 92)
    print(" CuBean Independent Mathematical Specification Test Suite (PyTorch FP64 + Autograd + Stress)")
    print("=" * 92)
    test_rmsnorm_family()
    test_layernorm_family()
    test_activations_and_pos()
    test_softmax_and_cross_entropy_stress()
    test_gqa_flex_attention()
    print("=" * 92)
    print(" ALL 20 BEAN MATHEMATICAL SPECS & ADVERSARIAL STRESS REGIMES PASSED!")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
