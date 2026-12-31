#!/usr/bin/env python3
"""Independent GPU CUDA + FP64 PyTorch + `torch.autograd.grad` Verification Suite
for the 26 New Bean v0.3 Primitives (`tests/test_new_primitives_v03.py`).

Covers:
  1. Missing Training Backwards (8):
     residual_rmsnorm_bwd, residual_layernorm_bwd, gated_rmsnorm_bwd, qknorm_rope_bwd,
     flce_bwd_dw, embedding_fwd, embedding_bwd, lora_fused_bwd
  2. Low-Precision Compute & Decode GEMV (7):
     fp8_gemm_fwd, fp8_gemm_bwd_mixed, int8_w8a8_gemm_fwd, mxfp4_gemv_fwd,
     nvfp4_gemv_fwd, bf16_decode_gemv_fwd, residual_rmsnorm_fp8_quant_fwd
  3. vLLM Inference, FP8 Attention, MoE, `tile_scan` SSMs, RLVR & Vision (11):
     paged_attention_fwd, mla_absorbed_decode_fwd, rope_kv_fp8_quant_fwd,
     fp8_gqa_flash_attn_fwd, moe_token_permute_fwd, moe_grouped_gemm_fwd,
     mamba2_linear_recurrence_scan_fwd, grn_decay_scan_fwd,
     chunked_grpo_kl_entropy_fwd, mrope_3d_fwd, depthwise_conv2d_3x3_silu_fwd
"""

from __future__ import annotations
import math
from pathlib import Path
import random
import sys
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BEAN_SRC = REPO_ROOT / "external/Bean/src"
if str(BEAN_SRC) not in sys.path:
    sys.path.insert(0, str(BEAN_SRC))

from cubean.bean_engine import compile_bean_cuda, load_bean_program
from cubean.bench import BeanCudaLauncher, tensor_error_metrics
from bean_fp4 import decode_f8e4m3, quantize_mxfp4_matrix, quantize_nvfp4_matrix
from bean_interp import f32_to_f8e4m3_u8, f8e4m3_u8_to_f32, f32_to_f8e5m2_u8, f8e5m2_u8_to_f32


def _arch() -> str:
    cap = torch.cuda.get_device_capability(0)
    return f"sm_{cap[0]}{cap[1]}"


def _launch(spec_rel: str, dtype: Optional[str] = None) -> BeanCudaLauncher:
    prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
    cv = compile_bean_cuda(prog, dtype=dtype, optimize=False, verify_strict=False)
    return BeanCudaLauncher(cv, arch=_arch())


def _check(name: str, actual: torch.Tensor, ref64: torch.Tensor, tol: float) -> None:
    assert torch.isfinite(actual).all(), f"{name}: NON-FINITE output detected!"
    m = tensor_error_metrics(actual, ref64)
    assert m["max_abs_err"] <= tol or (m["rel_l2"] <= 2e-2 and m["cos_sim"] >= 0.999), (
        f"{name}: FAILED max_abs={m['max_abs_err']:.3e} (tol={tol:.1e}), rel_l2={m['rel_l2']:.3e}, cos={m['cos_sim']:.6f}"
    )


def _pack_fp8_e4m3(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raw = [f32_to_f8e4m3_u8(float(v)) for v in t.cpu().reshape(-1).tolist()]
    deq = [f8e4m3_u8_to_f32(b) for b in raw]
    return (
        torch.tensor(raw, dtype=torch.uint8, device="cuda").reshape(t.shape),
        torch.tensor(deq, dtype=torch.float64, device="cuda").reshape(t.shape),
    )


def _pack_fp8_e5m2(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    raw = [f32_to_f8e5m2_u8(float(v)) for v in t.cpu().reshape(-1).tolist()]
    deq = [f8e5m2_u8_to_f32(b) for b in raw]
    return (
        torch.tensor(raw, dtype=torch.uint8, device="cuda").reshape(t.shape),
        torch.tensor(deq, dtype=torch.float64, device="cuda").reshape(t.shape),
    )


def _unpack_fp8_e4m3(u8_t: torch.Tensor) -> torch.Tensor:
    deq = [f8e4m3_u8_to_f32(int(b)) for b in u8_t.cpu().reshape(-1).tolist()]
    return torch.tensor(deq, dtype=torch.float32, device="cuda").reshape(u8_t.shape)


def test_batch1_training_backwards() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(101)

    # 1. residual_rmsnorm_bwd (Llama offset=0 and Gemma offset=1)
    l_rrms = _launch("specs/norm/residual_rmsnorm_bwd.bean")
    R, D, eps = 37, 131, 1e-5
    for off in (0.0, 1.0):
        X = torch.randn(R, D, device="cuda")
        Res = torch.randn(R, D, device="cuda")
        W = torch.randn(D, device="cuda")
        dY = torch.randn(R, D, device="cuda")
        dHn = torch.randn(R, D, device="cuda")
        X64 = X.double().requires_grad_(True)
        Res64 = Res.double().requires_grad_(True)
        W64 = W.double().requires_grad_(True)
        H64 = X64 + Res64
        rstd64 = torch.rsqrt(H64.pow(2).mean(dim=-1, keepdim=True) + eps)
        Y64 = H64 * rstd64 * (W64 + off)
        gX64, gRes64, gW64 = torch.autograd.grad((Y64, H64), (X64, Res64, W64), (dY.double(), dHn.double()))
        dX = torch.empty_like(X); dRes = torch.empty_like(Res); dW = torch.empty(D, device="cuda")
        l_rrms.launch(
            {"H": H64.detach().float(), "W": W, "dY": dY, "dH_next": dHn,
             "Rstd": rstd64.detach().squeeze(-1).float(), "weight_offset": off,
             "dX": dX, "dRes": dRes, "dW": dW},
            {"R": R, "D": D}, sp,
        )
        torch.cuda.synchronize()
        _check(f"residual_rmsnorm_bwd.dX[off={off}]", dX, gX64, 5e-4)
        _check(f"residual_rmsnorm_bwd.dRes[off={off}]", dRes, gRes64, 5e-4)
        _check(f"residual_rmsnorm_bwd.dW[off={off}]", dW, gW64, 5e-4)

    # 2. residual_layernorm_bwd
    l_rln = _launch("specs/norm/residual_layernorm_bwd.bean")
    X = torch.randn(R, D, device="cuda"); Res = torch.randn(R, D, device="cuda")
    W = torch.randn(D, device="cuda"); B_ln = torch.randn(D, device="cuda")
    dY = torch.randn(R, D, device="cuda"); dHn = torch.randn(R, D, device="cuda")
    X64 = X.double().requires_grad_(True); Res64 = Res.double().requires_grad_(True)
    W64 = W.double().requires_grad_(True); B64 = B_ln.double().requires_grad_(True)
    H64 = X64 + Res64
    mu64 = H64.mean(dim=-1, keepdim=True)
    rstd64 = torch.rsqrt((H64 - mu64).pow(2).mean(dim=-1, keepdim=True) + eps)
    Y64 = (H64 - mu64) * rstd64 * W64 + B64
    gX64, gRes64, gW64, gB64 = torch.autograd.grad((Y64, H64), (X64, Res64, W64, B64), (dY.double(), dHn.double()))
    dX = torch.empty_like(X); dRes = torch.empty_like(Res); dW = torch.empty(D, device="cuda"); dB = torch.empty(D, device="cuda")
    l_rln.launch(
        {"H": H64.detach().float(), "W": W, "dY": dY, "dH_next": dHn,
         "Mean": mu64.detach().squeeze(-1).float(), "Rstd": rstd64.detach().squeeze(-1).float(),
         "dX": dX, "dRes": dRes, "dW": dW, "dB": dB},
        {"R": R, "D": D}, sp,
    )
    torch.cuda.synchronize()
    _check("residual_layernorm_bwd.dX", dX, gX64, 5e-4)
    _check("residual_layernorm_bwd.dRes", dRes, gRes64, 5e-4)
    _check("residual_layernorm_bwd.dW", dW, gW64, 5e-4)
    _check("residual_layernorm_bwd.dB", dB, gB64, 5e-4)

    # 3. gated_rmsnorm_bwd
    l_grms = _launch("specs/norm/gated_rmsnorm_bwd.bean")
    Z = torch.randn(R, D, device="cuda")
    X64 = X.double().requires_grad_(True); Z64 = Z.double().requires_grad_(True); W64 = W.double().requires_grad_(True)
    Y64 = X64 * torch.rsqrt(X64.pow(2).mean(dim=-1, keepdim=True) + eps) * W64 * F.silu(Z64)
    gX64, gZ64, gW64 = torch.autograd.grad(Y64, (X64, Z64, W64), dY.double())
    dX = torch.empty_like(X); dZ = torch.empty_like(Z); dW = torch.empty(D, device="cuda")
    l_grms.launch({"X": X, "Z": Z, "W": W, "dY": dY, "eps": eps, "dX": dX, "dZ": dZ, "dW": dW}, {"R": R, "D": D}, sp)
    torch.cuda.synchronize()
    _check("gated_rmsnorm_bwd.dX", dX, gX64, 5e-4)
    _check("gated_rmsnorm_bwd.dZ", dZ, gZ64, 5e-4)
    _check("gated_rmsnorm_bwd.dW", dW, gW64, 5e-4)

    # 4. qknorm_rope_bwd
    l_qkr = _launch("specs/pos/qknorm_rope_bwd.bean")
    BH, T, Dh = 7, 29, 37
    Q = torch.randn(BH, T, 2, Dh, device="cuda")
    Wq = torch.randn(2, Dh, device="cuda")
    ang = torch.randn(T, Dh, device="cuda")
    Cos = torch.cos(ang); Sin = torch.sin(ang)
    dOut = torch.randn_like(Q)
    Q64 = Q.double().requires_grad_(True); Wq64 = Wq.double().requires_grad_(True)
    flat = Q64.reshape(BH, T, 2 * Dh)
    inv_rms64 = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + eps).unsqueeze(-1)
    q0 = Q64[:, :, 0, :] * inv_rms64.squeeze(-1) * (Wq64[0] + 1.0)
    q1 = Q64[:, :, 1, :] * inv_rms64.squeeze(-1) * (Wq64[1] + 1.0)
    Out64 = torch.stack([q0 * Cos.double() - q1 * Sin.double(), q1 * Cos.double() + q0 * Sin.double()], dim=2)
    gQ64, gWq64 = torch.autograd.grad(Out64, (Q64, Wq64), dOut.double())
    dQ = torch.empty_like(Q); dWq = torch.empty_like(Wq)
    l_qkr.launch({"Q": Q, "W": Wq, "Cos": Cos, "Sin": Sin, "dOut": dOut, "eps": eps, "weight_offset": 1.0, "dQ": dQ, "dW": dWq}, {"BH": BH, "T": T, "Dh": Dh}, sp)
    torch.cuda.synchronize()
    _check("qknorm_rope_bwd.dQ", dQ, gQ64, 5e-4)
    _check("qknorm_rope_bwd.dW", dWq, gWq64, 1e-3)

    # 5. flce_bwd_dw (with softcap + label smoothing + Z-loss + ignore_index=-100)
    l_flce_dw = _launch("specs/loss/flce_bwd_dw.bean")
    BT, Df, V = 23, 37, 53
    H = torch.randn(BT, Df, device="cuda") * 0.3
    W_lm = torch.randn(V, Df, device="cuda") * 0.3
    dloss = torch.randn(BT, device="cuda")
    tgt = torch.randint(0, V, (BT,), device="cuda", dtype=torch.int32)
    tgt[::5] = -100
    ls, zw, cap = 0.1, 1e-3, 15.0
    H64 = H.double(); W64 = W_lm.double().requires_grad_(True)
    logits = cap * torch.tanh((H64 @ W64.T) / cap)
    lse64 = torch.logsumexp(logits, dim=-1)
    valid = (tgt >= 0)
    safe_tgt = tgt.clamp(min=0).long()
    z_tgt = logits.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
    nll = lse64 - (1.0 - ls) * z_tgt - ls * logits.mean(dim=-1) + zw * lse64.pow(2)
    loss_vec = torch.where(valid, nll, torch.zeros_like(nll))
    (gW64,) = torch.autograd.grad((loss_vec * dloss.double()).sum(), (W64,))
    dW = torch.empty_like(W_lm)
    l_flce_dw.launch(
        {"H": H, "W": W_lm, "lse": lse64.detach().float(), "dloss": dloss, "target": tgt,
         "label_smoothing": ls, "z_loss_weight": zw, "softcap": cap, "use_softcap": 1, "dW": dW},
        {"BT": BT, "D": Df, "V": V}, sp,
    )
    torch.cuda.synchronize()
    _check("flce_bwd_dw.dW", dW, gW64, 5e-4)

    # 6 & 7. embedding_fwd & embedding_bwd (with padding_idx=0)
    l_ef = _launch("specs/ops/embedding_fwd.bean")
    l_eb = _launch("specs/ops/embedding_bwd.bean")
    N_tok, Ve, De = 41, 29, 37
    We = torch.randn(Ve, De, device="cuda")
    idx = torch.randint(0, Ve, (N_tok,), device="cuda", dtype=torch.int32)
    idx[::7] = 0  # padding_idx
    dYe = torch.randn(N_tok, De, device="cuda")
    Ye = torch.empty(N_tok, De, device="cuda"); dWe = torch.empty(Ve, De, device="cuda")
    l_ef.launch({"W": We, "Indices": idx, "padding_idx": 0, "Y": Ye}, {"V": Ve, "D": De, "N": N_tok}, sp)
    l_eb.launch({"dY": dYe, "Indices": idx, "padding_idx": 0, "dW": dWe}, {"N": N_tok, "D": De, "V": Ve}, sp)
    torch.cuda.synchronize()
    We64 = We.double().requires_grad_(True)
    mask_v = (idx != 0).unsqueeze(-1)
    Ye64 = torch.where(mask_v, We64[idx.long()], torch.zeros_like(We64[idx.long()]))
    (gWe64,) = torch.autograd.grad(Ye64, (We64,), dYe.double())
    _check("embedding_fwd.Y", Ye, Ye64, 1e-5)
    _check("embedding_bwd.dW", dWe, gWe64, 1e-4)

    # 8. lora_fused_bwd
    l_lora = _launch("specs/gemm/lora_fused_bwd.bean")
    Ml, Kl, Nl, Rl = 37, 41, 29, 13
    dYl = torch.randn(Ml, Nl, device="cuda", dtype=torch.bfloat16) * 0.3
    W_base = torch.randn(Nl, Kl, device="cuda", dtype=torch.bfloat16) * 0.3
    A_lora = torch.randn(Rl, Kl, device="cuda", dtype=torch.bfloat16) * 0.3
    B_lora = torch.randn(Nl, Rl, device="cuda", dtype=torch.bfloat16) * 0.3
    dH_lora = (dYl.float() @ B_lora.float()).to(torch.bfloat16)
    dXl = torch.empty(Ml, Kl, device="cuda", dtype=torch.bfloat16)
    l_lora.launch(
        {"dY": dYl, "W_base_T": W_base.T.contiguous(), "dH_lora": dH_lora,
         "A_lora_T": A_lora.T.contiguous(), "lora_scale": 0.25, "dX": dXl},
        {"M": Ml, "N": Nl, "K": Kl, "R": Rl}, sp,
    )
    torch.cuda.synchronize()
    X_ref = torch.randn(Ml, Kl, device="cuda", dtype=torch.float64, requires_grad=True)
    Y_ref = X_ref @ W_base.double().T + 0.25 * (X_ref @ A_lora.double().T) @ B_lora.double().T
    (gXl64,) = torch.autograd.grad(Y_ref, (X_ref,), dYl.double())
    _check("lora_fused_bwd.dX", dXl, gXl64, 3e-2)
    print("  [PASS] Batch 1: All 8 training backward specs verified vs FP64 autograd!", flush=True)


def test_batch2_quantized_and_gemv() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(202)
    M, N, K = 37, 53, 64

    # 9. fp8_gemm_fwd
    l_fp8 = _launch("specs/quant/fp8_gemm_fwd.bean")
    A_u8, A64 = _pack_fp8_e4m3(torch.randn(M, K) * 0.5)
    B_u8, B64 = _pack_fp8_e4m3(torch.randn(N, K) * 0.5)
    sA = torch.rand(M, device="cuda") + 0.2; sB = torch.rand(N, device="cuda") + 0.2
    Bias = torch.randn(N, device="cuda") * 0.2
    C_bf16 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    l_fp8.launch({"A": A_u8, "B": B_u8, "ScaleA": sA, "ScaleB": sB, "Bias": Bias, "bias_scale": 1.0, "C": C_bf16}, {"M": M, "K": K, "N": N}, sp)
    torch.cuda.synchronize()
    ref64 = (A64 @ B64.T) * sA.double().unsqueeze(1) * sB.double().unsqueeze(0) + Bias.double().unsqueeze(0)
    _check("fp8_gemm_fwd.C", C_bf16, ref64, 5e-2)

    # 10. fp8_gemm_bwd_mixed (E4M3 x E5M2)
    l_fp8m = _launch("specs/quant/fp8_gemm_bwd_mixed.bean")
    Bm_u8, Bm64 = _pack_fp8_e5m2(torch.randn(N, K) * 0.5)
    Cm = torch.empty(M, N, device="cuda", dtype=torch.float32)
    l_fp8m.launch({"A": A_u8, "B": Bm_u8, "ScaleA": sA, "ScaleB": sB, "C": Cm}, {"M": M, "K": K, "N": N}, sp)
    torch.cuda.synchronize()
    ref64m = (A64 @ Bm64.T) * sA.double().unsqueeze(1) * sB.double().unsqueeze(0)
    _check("fp8_gemm_bwd_mixed.C", Cm, ref64m, 2e-3)

    # 11. int8_w8a8_gemm_fwd
    l_i8 = _launch("specs/quant/int8_w8a8_gemm_fwd.bean")
    Ai8 = torch.randint(-30, 30, (M, K), device="cuda", dtype=torch.int8)
    Bi8 = torch.randint(-30, 30, (N, K), device="cuda", dtype=torch.int8)
    Ci8 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    l_i8.launch({"A": Ai8, "B": Bi8, "ScaleA": sA * 0.01, "ScaleB": sB * 0.01, "Bias": Bias, "bias_scale": 1.0, "C": Ci8}, {"M": M, "K": K, "N": N}, sp)
    torch.cuda.synchronize()
    ref_i8 = (Ai8.double() @ Bi8.double().T) * (sA.double() * 0.01).unsqueeze(1) * (sB.double() * 0.01).unsqueeze(0) + Bias.double().unsqueeze(0)
    _check("int8_w8a8_gemm_fwd.C", Ci8, ref_i8, 5e-2)

    # 12 & 13. mxfp4_gemv_fwd & nvfp4_gemv_fwd
    l_mx = _launch("specs/quant/mxfp4_gemv_fwd.bean")
    l_nv = _launch("specs/quant/nvfp4_gemv_fwd.bean")
    Md, Nd, Kd = 3, 29, 64
    rng = random.Random(77)
    W_f32_list = [[rng.uniform(-2.0, 2.0) for _ in range(Kd)] for _ in range(Nd)]
    X_d = torch.randn(Md, Kd, device="cuda")
    Bias_d = torch.randn(Nd, device="cuda") * 0.2

    W_mx_p, W_mx_s = quantize_mxfp4_matrix(W_f32_list)
    W_mx_pt = torch.tensor(W_mx_p, dtype=torch.uint8, device="cuda")
    W_mx_st = torch.tensor(W_mx_s, dtype=torch.uint8, device="cuda")
    Y_mx = torch.empty(Md, Nd, device="cuda")
    l_mx.launch({"X": X_d, "W": W_mx_pt, "Ws": W_mx_st, "Bias": Bias_d, "bias_scale": 1.0, "Y": Y_mx},
                {"M": Md, "K": Kd, "N": Nd, "Kp": Kd // 2, "Kb": Kd // 32}, sp)
    torch.cuda.synchronize()
    # Exact MXFP4 FP64 reference via LUT
    from bean_fp4 import E2M1_LUT
    W_mx_deq = torch.zeros(Nd, Kd, dtype=torch.float64, device="cuda")
    for ni in range(Nd):
        for kp in range(Kd // 2):
            pk = W_mx_p[ni][kp]
            sc = float(2.0 ** (W_mx_s[ni][kp // 16] - 127))
            W_mx_deq[ni, kp * 2] = E2M1_LUT[pk & 0xF] * sc
            W_mx_deq[ni, kp * 2 + 1] = E2M1_LUT[(pk >> 4) & 0xF] * sc
    _check("mxfp4_gemv_fwd.Y", Y_mx, X_d.double() @ W_mx_deq.T + Bias_d.double(), 2e-4)

    W_nv_p, W_nv_s, g_sc = quantize_nvfp4_matrix(W_f32_list)
    W_nv_pt = torch.tensor(W_nv_p, dtype=torch.uint8, device="cuda")
    W_nv_st = torch.tensor(W_nv_s, dtype=torch.uint8, device="cuda")
    Y_nv = torch.empty(Md, Nd, device="cuda")
    l_nv.launch({"X": X_d, "W": W_nv_pt, "Ws": W_nv_st, "g_scale": float(g_sc), "Bias": Bias_d, "bias_scale": 1.0, "Y": Y_nv},
                {"M": Md, "K": Kd, "N": Nd, "Kp": Kd // 2, "Kb": Kd // 16}, sp)
    torch.cuda.synchronize()
    W_nv_deq = torch.zeros(Nd, Kd, dtype=torch.float64, device="cuda")
    for ni in range(Nd):
        for kp in range(Kd // 2):
            pk = W_nv_p[ni][kp]
            sc = decode_f8e4m3(W_nv_s[ni][kp // 8]) * float(g_sc)
            W_nv_deq[ni, kp * 2] = E2M1_LUT[pk & 0xF] * sc
            W_nv_deq[ni, kp * 2 + 1] = E2M1_LUT[(pk >> 4) & 0xF] * sc
    _check("nvfp4_gemv_fwd.Y", Y_nv, X_d.double() @ W_nv_deq.T + Bias_d.double(), 2e-4)

    # 14. bf16_decode_gemv_fwd
    l_bfg = _launch("specs/quant/bf16_decode_gemv_fwd.bean")
    Xb = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    Wb = torch.randn(73, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    Bb = torch.randn(73, device="cuda") * 0.2
    Yb = torch.empty(4, 73, device="cuda", dtype=torch.bfloat16)
    l_bfg.launch({"X": Xb, "W": Wb, "Bias": Bb, "bias_scale": 1.0, "Y": Yb}, {"M": 4, "K": 128, "N": 73}, sp)
    torch.cuda.synchronize()
    _check("bf16_decode_gemv_fwd.Y", Yb, Xb.double() @ Wb.double().T + Bb.double(), 3e-2)

    # 15. residual_rmsnorm_fp8_quant_fwd
    l_rfp8 = _launch("specs/quant/residual_rmsnorm_fp8_quant_fwd.bean")
    Rr, Dr = 29, 97
    Xr = torch.randn(Rr, Dr, device="cuda", dtype=torch.bfloat16)
    Resr = torch.randn(Rr, Dr, device="cuda", dtype=torch.bfloat16)
    Wr = torch.randn(Dr, device="cuda", dtype=torch.bfloat16)
    Hr = torch.empty_like(Xr); Q_fp8 = torch.empty(Rr, Dr, device="cuda", dtype=torch.uint8); Sc_r = torch.empty(Rr, device="cuda")
    l_rfp8.launch({"X": Xr, "Res": Resr, "W": Wr, "eps": 1e-5, "weight_offset": 0.0, "res_scale": 1.0, "q_eps": 1e-6,
                   "H": Hr, "Q": Q_fp8, "Scale": Sc_r}, {"R": Rr, "D": Dr}, sp)
    torch.cuda.synchronize()
    H64 = Xr.double() + Resr.double()
    Y64 = H64 * torch.rsqrt(H64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * Wr.double()
    sc64 = (Y64.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
    Q_deq = _unpack_fp8_e4m3(Q_fp8) * Sc_r.unsqueeze(-1)
    _check("residual_rmsnorm_fp8_quant.H", Hr, H64, 3e-2)
    _check("residual_rmsnorm_fp8_quant.Scale", Sc_r, sc64, 2e-3)
    _check("residual_rmsnorm_fp8_quant.Q_deq", Q_deq, Y64, 0.25)
    print("  [PASS] Batch 2: All 7 FP8/INT8/MXFP4/NVFP4/GEMV specs verified vs FP64!", flush=True)


def test_batch3_infer_moe_ssm_vision() -> None:
    sp = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(303)

    # 16. paged_attention_fwd
    l_pa = _launch("specs/infer/paged_attention_fwd.bean")
    B, Hq, Hkv, D, NumBlocks, BlkSize, MaxSeq = 3, 8, 2, 32, 16, 8, 29
    Q = torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16) * 0.4
    Kc = torch.randn(NumBlocks, Hkv, BlkSize, D, device="cuda", dtype=torch.bfloat16) * 0.4
    Vc = torch.randn(NumBlocks, Hkv, BlkSize, D, device="cuda", dtype=torch.bfloat16) * 0.4
    slots = torch.randint(0, NumBlocks * BlkSize, (B, MaxSeq), device="cuda", dtype=torch.int32)
    clens = torch.tensor([17, 29, 11], device="cuda", dtype=torch.int32)
    O_pa = torch.empty_like(Q); LSE_pa = torch.empty(B, Hq, device="cuda")
    sc = 1.0 / math.sqrt(D)
    l_pa.launch({"Q": Q, "K_cache": Kc, "V_cache": Vc, "SlotTable": slots, "ContextLens": clens,
                 "scale": sc, "gqa_groups": Hq // Hkv, "O": O_pa, "LSE": LSE_pa},
                {"B": B, "H": Hq, "D": D, "NumBlocks": NumBlocks, "H_kv": Hkv, "BlkSize": BlkSize, "MaxSeq": MaxSeq}, sp)
    torch.cuda.synchronize()
    O_ref = torch.zeros(B, Hq, D, dtype=torch.float64, device="cuda")
    LSE_ref = torch.zeros(B, Hq, dtype=torch.float64, device="cuda")
    for b in range(B):
        sl = int(clens[b].item())
        sb = slots[b, :sl]
        pb = (sb // BlkSize).long(); bo = (sb % BlkSize).long()
        for h in range(Hq):
            kvh = h // (Hq // Hkv)
            K_g = Kc[pb, kvh, bo, :].double()
            V_g = Vc[pb, kvh, bo, :].double()
            s = (Q[b, h].double() @ K_g.T) * sc
            LSE_ref[b, h] = torch.logsumexp(s, dim=-1)
            O_ref[b, h] = torch.softmax(s, dim=-1) @ V_g
    _check("paged_attention_fwd.O", O_pa, O_ref, 3e-2)
    _check("paged_attention_fwd.LSE", LSE_pa, LSE_ref, 1e-2)

    # 17. mla_absorbed_decode_fwd
    l_mla = _launch("specs/infer/mla_absorbed_decode_fwd.bean")
    B, H, Dc, Dr, Nkv = 2, 8, 32, 16, 37
    Qn = torch.randn(B, H, Dc, device="cuda", dtype=torch.bfloat16) * 0.4
    Qp = torch.randn(B, H, Dr, device="cuda", dtype=torch.bfloat16) * 0.4
    Ckv = torch.randn(B, Nkv, Dc, device="cuda", dtype=torch.bfloat16) * 0.4
    Kpe = torch.randn(B, Nkv, Dr, device="cuda", dtype=torch.bfloat16) * 0.4
    clens_m = torch.tensor([23, 37], device="cuda", dtype=torch.int32)
    O_m = torch.empty_like(Qn); LSE_m = torch.empty(B, H, device="cuda")
    scm = 1.0 / math.sqrt(Dc + Dr)
    l_mla.launch({"Q_nope": Qn, "Q_pe": Qp, "C_kv": Ckv, "K_pe": Kpe, "ContextLens": clens_m, "scale": scm,
                  "O": O_m, "LSE": LSE_m}, {"B": B, "H": H, "Dc": Dc, "Dr": Dr, "Nkv": Nkv}, sp)
    torch.cuda.synchronize()
    O_mref = torch.zeros(B, H, Dc, dtype=torch.float64, device="cuda")
    for b in range(B):
        sl = int(clens_m[b].item())
        s = (Qn[b].double() @ Ckv[b, :sl].double().T + Qp[b].double() @ Kpe[b, :sl].double().T) * scm
        O_mref[b] = torch.softmax(s, dim=-1) @ Ckv[b, :sl].double()
    _check("mla_absorbed_decode_fwd.O", O_m, O_mref, 3e-2)

    # 18. rope_kv_fp8_quant_fwd
    l_rkv = _launch("specs/infer/rope_kv_fp8_quant_fwd.bean")
    BH, T, Dh = 6, 19, 24
    K_r = torch.randn(BH, T, 2, Dh, device="cuda", dtype=torch.bfloat16)
    V_r = torch.randn(BH, T, 2, Dh, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(T, Dh, device="cuda"); Cos = torch.cos(ang); Sin = torch.sin(ang)
    Ks = torch.full((BH,), 0.05, device="cuda"); Vs = torch.full((BH,), 0.05, device="cuda")
    K_fp8 = torch.empty(BH, T, 2, Dh, device="cuda", dtype=torch.uint8)
    V_fp8 = torch.empty(BH, T, 2, Dh, device="cuda", dtype=torch.uint8)
    l_rkv.launch({"K": K_r, "V": V_r, "Cos": Cos, "Sin": Sin, "K_scale": Ks, "V_scale": Vs,
                  "K_fp8": K_fp8, "V_fp8": V_fp8}, {"BH": BH, "T": T, "Dh": Dh}, sp)
    torch.cuda.synchronize()
    K_rot = torch.stack([K_r[:, :, 0].double() * Cos.double() - K_r[:, :, 1].double() * Sin.double(),
                         K_r[:, :, 1].double() * Cos.double() + K_r[:, :, 0].double() * Sin.double()], dim=2)
    _check("rope_kv_fp8_quant.K", _unpack_fp8_e4m3(K_fp8) * 0.05, K_rot, 0.35)
    _check("rope_kv_fp8_quant.V", _unpack_fp8_e4m3(V_fp8) * 0.05, V_r.double(), 0.35)

    # 19. fp8_gqa_flash_attn_fwd
    l_fa8 = _launch("specs/attention/fp8_gqa_flash_attn_fwd.bean")
    Bf, Hqf, Hkvf, Nf, Mf, Df = 2, 4, 2, 23, 29, 32
    Qf8, Qf64 = _pack_fp8_e4m3(torch.randn(Bf, Hqf, Nf, Df) * 0.4)
    Kf8, Kf64 = _pack_fp8_e4m3(torch.randn(Bf, Hkvf, Mf, Df) * 0.4)
    Vf8, Vf64 = _pack_fp8_e4m3(torch.randn(Bf, Hkvf, Mf, Df) * 0.4)
    qks = torch.full((Hqf,), 1.0 / math.sqrt(Df), device="cuda")
    vs = torch.full((Hkvf,), 0.5, device="cuda")
    O_f8 = torch.empty(Bf, Hqf, Nf, Df, device="cuda", dtype=torch.bfloat16)
    LSE_f8 = torch.empty(Bf, Hqf, Nf, device="cuda")
    l_fa8.launch({"Q": Qf8, "K": Kf8, "V": Vf8, "qk_scale": qks, "v_scale": vs, "causal": 1, "gqa_groups": 2,
                  "O": O_f8, "LSE": LSE_f8}, {"B": Bf, "H": Hqf, "N": Nf, "D": Df, "H_kv": Hkvf, "M": Mf}, sp)
    torch.cuda.synchronize()
    K_e = Kf64.repeat_interleave(2, dim=1); V_e = Vf64.repeat_interleave(2, dim=1)
    scores = torch.matmul(Qf64, K_e.transpose(-2, -1)) * (1.0 / math.sqrt(Df))
    q_i = torch.arange(Nf, device="cuda").unsqueeze(1); k_i = torch.arange(Mf, device="cuda").unsqueeze(0)
    scores = scores.masked_fill(k_i > q_i, float("-inf"))
    O_f8ref = torch.matmul(torch.softmax(scores, dim=-1), V_e) * 0.5
    _check("fp8_gqa_flash_attn_fwd.O", O_f8, O_f8ref, 3e-2)

    # 20. moe_token_permute_fwd
    l_mp = _launch("specs/moe/moe_token_permute_fwd.bean")
    Tm, Dm, Pm = 31, 41, 47
    Xm = torch.randn(Tm, Dm, device="cuda", dtype=torch.bfloat16)
    perm = torch.randint(0, Tm, (Pm,), device="cuda", dtype=torch.int32)
    perm[::9] = -1
    Om = torch.empty(Pm, Dm, device="cuda", dtype=torch.bfloat16)
    l_mp.launch({"X": Xm, "PermIdx": perm, "Out": Om}, {"T": Tm, "D": Dm, "P": Pm}, sp)
    torch.cuda.synchronize()
    Om_ref = torch.where((perm >= 0).unsqueeze(-1), Xm.double()[perm.clamp(min=0).long()], torch.zeros(Pm, Dm, dtype=torch.float64, device="cuda"))
    _check("moe_token_permute_fwd.Out", Om, Om_ref, 1e-4)

    # 21. moe_grouped_gemm_fwd
    l_mg = _launch("specs/moe/moe_grouped_gemm_fwd.bean")
    Ee, Me, Ke, Ne = 5, 29, 37, 41
    Xe = torch.randn(Ee, Me, Ke, device="cuda", dtype=torch.bfloat16) * 0.3
    We = torch.randn(Ee, Ne, Ke, device="cuda", dtype=torch.bfloat16) * 0.3
    Ye = torch.empty(Ee, Me, Ne, device="cuda", dtype=torch.bfloat16)
    l_mg.launch({"X": Xe, "W": We, "Y": Ye}, {"E": Ee, "M": Me, "K": Ke, "N": Ne}, sp)
    torch.cuda.synchronize()
    _check("moe_grouped_gemm_fwd.Y", Ye, torch.bmm(Xe.double(), We.double().transpose(1, 2)), 3e-2)

    # 22 & 23. mamba2_linear_recurrence_scan_fwd & grn_decay_scan_fwd
    l_m2 = _launch("specs/ssm/mamba2_linear_recurrence_scan_fwd.bean")
    l_gd = _launch("specs/ssm/grn_decay_scan_fwd.bean")
    Bs, Hs, Ts = 3, 4, 53
    A_s = torch.rand(Bs, Hs, Ts, device="cuda") * 0.8 + 0.1
    X_s = torch.randn(Bs, Hs, Ts, device="cuda") * 0.5
    Y_m2 = torch.empty_like(X_s); Y_gd = torch.empty_like(X_s)
    l_m2.launch({"A": A_s, "X": X_s, "Y": Y_m2}, {"B": Bs, "H": Hs, "T": Ts}, sp)
    l_gd.launch({"G": A_s, "X": X_s, "Y": Y_gd}, {"B": Bs, "H": Hs, "T": Ts}, sp)
    torch.cuda.synchronize()
    ref_m2 = torch.zeros_like(X_s, dtype=torch.float64)
    ref_gd = torch.zeros_like(X_s, dtype=torch.float64)
    for t in range(Ts):
        a_t = A_s[:, :, t].double(); x_t = X_s[:, :, t].double()
        ref_m2[:, :, t] = x_t if t == 0 else a_t * ref_m2[:, :, t - 1] + x_t
        ref_gd[:, :, t] = (1.0 - a_t) * x_t if t == 0 else a_t * ref_gd[:, :, t - 1] + (1.0 - a_t) * x_t
    _check("mamba2_linear_recurrence_scan_fwd.Y", Y_m2, ref_m2, 1e-4)
    _check("grn_decay_scan_fwd.Y", Y_gd, ref_gd, 1e-4)

    # 24. chunked_grpo_kl_entropy_fwd
    l_grpo = _launch("specs/loss/chunked_grpo_kl_entropy_fwd.bean")
    BTg, Dg, Vg = 19, 32, 53
    Hg = torch.randn(BTg, Dg, device="cuda", dtype=torch.bfloat16) * 0.3
    Wg = torch.randn(Vg, Dg, device="cuda", dtype=torch.bfloat16) * 0.3
    tg = torch.randint(0, Vg, (BTg,), device="cuda", dtype=torch.int32)
    tg[::6] = -100
    ref_lp = torch.randn(BTg, device="cuda") * 0.5 - 3.0
    LogP = torch.empty(BTg, device="cuda"); Ent = torch.empty(BTg, device="cuda"); KL = torch.empty(BTg, device="cuda")
    l_grpo.launch({"H": Hg, "W": Wg, "Target": tg, "RefLogP": ref_lp, "inv_temp": 0.8,
                   "LogP": LogP, "Entropy": Ent, "KL": KL}, {"BT": BTg, "D": Dg, "V": Vg}, sp)
    torch.cuda.synchronize()
    zg = (Hg.double() @ Wg.double().T) * 0.8
    lse_g = torch.logsumexp(zg, dim=-1)
    lps = zg - lse_g.unsqueeze(-1)
    vg = tg >= 0
    lp_ref = torch.where(vg, lps.gather(1, tg.clamp(min=0).long().unsqueeze(1)).squeeze(1), torch.zeros(BTg, dtype=torch.float64, device="cuda"))
    ent_ref = torch.where(vg, -(torch.exp(lps) * lps).sum(dim=-1), torch.zeros(BTg, dtype=torch.float64, device="cuda"))
    dlp = ref_lp.double() - lp_ref
    kl_ref = torch.where(vg, torch.exp(dlp) - dlp - 1.0, torch.zeros(BTg, dtype=torch.float64, device="cuda"))
    _check("chunked_grpo.LogP", LogP, lp_ref, 5e-3)
    _check("chunked_grpo.Entropy", Ent, ent_ref, 5e-3)
    _check("chunked_grpo.KL", KL, kl_ref, 5e-2)

    # 25. mrope_3d_fwd
    l_mr = _launch("specs/pos/mrope_3d_fwd.bean")
    Bm, Hm, Tm, Dhm, MaxP = 2, 4, 17, 24, 64
    Qm = torch.randn(Bm, Hm, Tm, 2, Dhm, device="cuda", dtype=torch.bfloat16)
    angm = torch.randn(MaxP, Dhm, device="cuda"); CosT = torch.cos(angm); SinT = torch.sin(angm)
    Pos = torch.randint(0, MaxP, (Bm, Tm, 3), device="cuda", dtype=torch.int32)
    Outm = torch.empty_like(Qm)
    l_mr.launch({"Q": Qm, "CosTable": CosT, "SinTable": SinT, "Pos": Pos, "dt_end": 8, "dh_end": 16, "Out": Outm},
                {"B": Bm, "H": Hm, "T": Tm, "Dhalf": Dhm, "MaxPos": MaxP}, sp)
    torch.cuda.synchronize()
    Outm_ref = torch.zeros_like(Qm, dtype=torch.float64)
    for d in range(Dhm):
        ax = 0 if d < 8 else (1 if d < 16 else 2)
        p_idx = Pos[:, :, ax].long()
        c = CosT.double()[p_idx, d].unsqueeze(1)
        s = SinT.double()[p_idx, d].unsqueeze(1)
        q0 = Qm[:, :, :, 0, d].double(); q1 = Qm[:, :, :, 1, d].double()
        Outm_ref[:, :, :, 0, d] = q0 * c - q1 * s
        Outm_ref[:, :, :, 1, d] = q1 * c + q0 * s
    _check("mrope_3d_fwd.Out", Outm, Outm_ref, 3e-2)

    # 26. depthwise_conv2d_3x3_silu_fwd (both linear and SiLU)
    l_dw = _launch("specs/vision/depthwise_conv2d_3x3_silu_fwd.bean")
    Nc, Cc, Hc, Wc = 2, 11, 17, 19
    Xc = torch.randn(Nc, Cc, Hc, Wc, device="cuda", dtype=torch.bfloat16) * 0.5
    Kc_w = torch.randn(Cc, 3, 3, device="cuda", dtype=torch.bfloat16) * 0.5
    Bc_w = torch.randn(Cc, device="cuda") * 0.2
    Yc = torch.empty_like(Xc)
    for use_silu in (0, 1):
        l_dw.launch({"X": Xc, "Kernel": Kc_w, "Bias": Bc_w, "use_silu": use_silu, "Y": Yc},
                    {"N": Nc, "C": Cc, "H": Hc, "W": Wc}, sp)
        torch.cuda.synchronize()
        ref_c = F.conv2d(Xc.double(), Kc_w.double().unsqueeze(1), Bc_w.double(), padding=1, groups=Cc)
        if use_silu:
            ref_c = F.silu(ref_c)
        _check(f"depthwise_conv2d_3x3[silu={use_silu}]", Yc, ref_c, 3e-2)

    print("  [PASS] Batch 3: All 11 vLLM/FP8-Attn/MoE/tile_scan/GRPO/mRoPE/Conv2D specs verified vs FP64!", flush=True)


if __name__ == "__main__":
    test_batch1_training_backwards()
    test_batch2_quantized_and_gemv()
    test_batch3_infer_moe_ssm_vision()
    print("\nALL 26 NEW BEAN v0.3 PRIMITIVE SPECS PASSED GPU + FP64 PYTORCH/AUTOGRAD VERIFICATION!", flush=True)
