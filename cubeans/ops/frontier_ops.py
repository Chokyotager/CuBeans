"""Frontier LLM Serving, MoE, Parallel SSM, and Video/Image DiT GPU Ops (`cubeans.ops.*`).

Backed by evolved, zero-spill Bean CUDA kernels:
  - `moe_grouped_gemm_fp8`: FP8 E4M3 grouped expert GEMM (`moe/moe_grouped_gemm_fp8_fwd`)
  - `moe_grouped_gemm_bwd_dx`: BF16 grouped expert GEMM backward w.r.t. input (`moe/moe_grouped_gemm_bwd_dx`)
  - `moe_topk_renorm`: fused Top-K expert softmax + renormalization (`moe/moe_topk_renorm_fwd`)
  - `paged_attention_fp8`: FP8 E4M3 KV-cache PagedAttention decode (`infer/paged_attention_fp8_fwd`)
  - `nsa_block_sparse_attn`: DeepSeek Native Sparse Attention / MoBA (`attention/nsa_block_sparse_attn_fwd`)
  - `block_sparse_3d_video_attn`: Video DiT Sliding-Tile Attention via IntervalSkip (`attention/block_sparse_3d_video_attn_fwd`)
  - `gated_deltanet_chunk`: chunkwise parallel Gated DeltaNet / GLA (`ssm/gated_deltanet_chunk_fwd`)
  - `adaln_gate_residual`: fused DiT residual-gate + AdaLN-Zero boundary (`norm/adaln_gate_residual_fwd`)
  - `rope_3d_axial`: 3D axial `(T, H, W)` video RoPE (`pos/rope_3d_axial_fwd`)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from cubeans.ops.torch_ops import _try_get_kernel, fp8_quant_rowwise, run_fallback


def moe_grouped_gemm_fp8(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_x: Optional[torch.Tensor] = None,
    scale_w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grouped FP8 E4M3 MoE Expert GEMM `Y[e, m, n] = (X[e, m] @ W[e, n]^T) * scale_x * scale_w`."""
    E, M, K = [int(v) for v in x.shape]
    N = int(w.shape[1])
    if x.is_cuda:
        if x.dtype == torch.float8_e4m3fn and w.dtype == torch.float8_e4m3fn:
            xq, wq = x.contiguous(), w.contiguous()
            sx = torch.ones((E, M), dtype=torch.float32, device=x.device) if scale_x is None else scale_x.float().contiguous()
            sw = torch.ones((E, N), dtype=torch.float32, device=x.device) if scale_w is None else scale_w.float().contiguous()
        else:
            xq, sx = fp8_quant_rowwise(x.contiguous().reshape(E * M, K))
            wq, sw = fp8_quant_rowwise(w.contiguous().reshape(E * N, K))
            xq, wq = xq.reshape(E, M, K), wq.reshape(E, N, K)
            sx, sw = sx.reshape(E, M).contiguous(), sw.reshape(E, N).contiguous()
        kern = _try_get_kernel(
            "moe/moe_grouped_gemm_fp8_fwd",
            dtype="native",
            dims={"E": E, "M": M, "N": N, "K": K},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((E, M, N), dtype=torch.bfloat16, device=x.device)
            kern.launch({"X": xq, "W": wq, "ScaleX": sx, "ScaleW": sw, "Y": out}, {"E": E, "M": M, "N": N, "K": K})
            return out
    xf = x.float() * (1.0 if scale_x is None else scale_x.float().unsqueeze(-1))
    wf = w.float() * (1.0 if scale_w is None else scale_w.float().unsqueeze(-1))
    return torch.bmm(xf, wf.transpose(1, 2)).to(torch.bfloat16)


def moe_grouped_gemm_bwd_dx(dy: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
    """Grouped MoE Expert GEMM backward w.r.t. input `dX[e, m, k] = sum_n dY[e, m, n] * W_t[e, k, n]`."""
    E, M, N = [int(v) for v in dy.shape]
    K = int(w_t.shape[1])
    dyc, wtc = dy.contiguous(), w_t.contiguous()
    if dyc.is_cuda and dyc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "moe/moe_grouped_gemm_bwd_dx",
            dtype="native",
            dims={"E": E, "M": M, "N": N, "K": K},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((E, M, K), dtype=torch.bfloat16, device=dyc.device)
            kern.launch({"dY": dyc, "W_t": wtc, "dX": out}, {"E": E, "M": M, "N": N, "K": K})
            return out
    return torch.bmm(dyc.float(), wtc.float().transpose(1, 2)).to(dyc.dtype)


def moe_topk_renorm(topk_logits: torch.Tensor, *, inv_temp: float = 1.0) -> torch.Tensor:
    """Fused MoE Top-K expert weight softmax + renormalization (`moe/moe_topk_renorm_fwd`)."""
    T, K = [int(v) for v in topk_logits.shape]
    lc = topk_logits.contiguous()
    if lc.is_cuda and lc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "moe/moe_topk_renorm_fwd",
            dtype="native",
            dims={"T": T, "K": K},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty_like(lc)
            kern.launch({"TopKLogits": lc, "inv_temp": float(inv_temp), "TopKWeights": out}, {"T": T, "K": K})
            return out
    return torch.softmax(lc.float() * float(inv_temp), dim=-1).to(lc.dtype)


def paged_attention_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    slot_table: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP8 E4M3 KV-cache PagedAttention decode (`infer/paged_attention_fp8_fwd`)."""
    B, H, D = [int(v) for v in q.shape]
    NumBlocks, H_kv, BlkSize, _ = [int(v) for v in k_cache.shape]
    MaxSeq = int(slot_table.shape[1])
    gqa_groups = max(1, H // H_kv)
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc = q.contiguous()
    kc, vc = k_cache.contiguous(), v_cache.contiguous()
    ks, vs = k_scale.float().contiguous(), v_scale.float().contiguous()
    st, cl = slot_table.to(torch.int32).contiguous(), context_lens.to(torch.int32).contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16 and kc.dtype == torch.float8_e4m3fn:
        dims = {"B": B, "H": H, "H_kv": H_kv, "NumBlocks": NumBlocks, "BlkSize": BlkSize, "MaxSeq": MaxSeq, "D": D}
        kern = _try_get_kernel("infer/paged_attention_fp8_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((B, H, D), dtype=torch.bfloat16, device=qc.device)
            lse = torch.empty((B, H), dtype=torch.float32, device=qc.device)
            kern.launch(
                {
                    "Q": qc, "K_cache": kc, "V_cache": vc, "K_scale": ks, "V_scale": vs,
                    "SlotTable": st, "ContextLens": cl, "scale": eff_scale, "gqa_groups": gqa_groups,
                    "O": out, "LSE": lse,
                },
                dims,
            )
            return out, lse
    # Exact FP32 reference fallback
    kf_all, vf_all = kc.float(), vc.float()
    out = torch.zeros((B, H, D), dtype=torch.float32, device=qc.device)
    lse = torch.full((B, H), -1e30, dtype=torch.float32, device=qc.device)
    for b in range(B):
        sl = int(cl[b].item())
        if sl <= 0:
            continue
        slots = st[b, :sl].long()
        valid = slots >= 0
        slots = slots[valid]
        if slots.numel() == 0:
            continue
        pblk, boff = slots // BlkSize, slots % BlkSize
        for h in range(H):
            kvh = h // gqa_groups
            kv_k = kf_all[pblk, kvh, boff] * ks[pblk, kvh, boff].unsqueeze(-1)
            kv_v = vf_all[pblk, kvh, boff] * vs[pblk, kvh, boff].unsqueeze(-1)
            scores = (qc[b, h].float() @ kv_k.T) * eff_scale
            m = scores.max()
            p = torch.exp(scores - m)
            l = p.sum()
            lse[b, h] = m + torch.log(l)
            out[b, h] = (p @ kv_v) / l
    return out.to(qc.dtype), lse


def nsa_block_sparse_attn(
    q: torch.Tensor,
    k_sel: torch.Tensor,
    v_sel: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """DeepSeek Native Sparse Attention (NSA) / MoBA block-selected FlashAttention (`attention/nsa_block_sparse_attn_fwd`)."""
    B, H, S, QB, D = [int(v) for v in q.shape]
    TopK_KV = int(k_sel.shape[3])
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k_sel.contiguous(), v_sel.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "H": H, "S": S, "QB": QB, "TopK_KV": TopK_KV, "D": D}
        kern = _try_get_kernel("attention/nsa_block_sparse_attn_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty_like(qc)
            kern.launch({"Q": qc, "K_sel": kc, "V_sel": vc, "scale": eff_scale, "O": out}, dims)
            return out
    def _fb(q_, k_, v_, s_):
        sc = torch.matmul(q_.float(), k_.float().transpose(-1, -2)) * s_
        return torch.matmul(torch.softmax(sc, dim=-1), v_.float()).to(q_.dtype)
    return run_fallback("attention/nsa_block_sparse_attn", _fb, qc, kc, vc, eff_scale)


def block_sparse_3d_video_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    half_win: int = 128,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Video DiT Sliding-Tile / Windowed 3D Attention via Bean `IntervalSkip` (`attention/block_sparse_3d_video_attn_fwd`)."""
    B, H, N, D = [int(v) for v in q.shape]
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "H": H, "N": N, "D": D}
        kern = _try_get_kernel("attention/block_sparse_3d_video_attn_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty_like(qc)
            kern.launch({"Q": qc, "K": kc, "V": vc, "scale": eff_scale, "half_win": int(half_win), "O": out}, dims)
            return out
    idx = torch.arange(N, device=qc.device)
    valid = (idx[None, :] - idx[:, None]).abs() <= half_win
    s = (torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * eff_scale).masked_fill(~valid[None, None], float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vc.float()).to(qc.dtype)


def gated_deltanet_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_g: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Chunkwise parallel Gated DeltaNet / GLA intra-chunk attention (`ssm/gated_deltanet_chunk_fwd`)."""
    B, H, C, L, D = [int(v) for v in q.shape]
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc, gc = q.contiguous(), k.contiguous(), v.contiguous(), log_g.float().contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "H": H, "C": C, "L": L, "D": D}
        kern = _try_get_kernel("ssm/gated_deltanet_chunk_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty_like(qc)
            kern.launch({"Q": qc, "K": kc, "V": vc, "LogG": gc, "scale": eff_scale, "O": out}, dims)
            return out
    scores = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * eff_scale
    decay = torch.exp((gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp(max=0.0))
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=qc.device))
    w = (scores * decay).masked_fill(~causal, 0.0)
    return torch.matmul(w, vc.float()).to(qc.dtype)


def adaln_gate_residual(
    x: torch.Tensor,
    sub_out: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused DiT `Out = X + Gate * SubOut` + `NormY = (1 + Scale) * LN(Out) + Shift` (`norm/adaln_gate_residual_fwd`)."""
    orig_shape = x.shape
    D = int(orig_shape[-1])
    R = int(x.numel() // D)
    xc, sc, gc = x.contiguous().view(R, D), sub_out.contiguous().view(R, D), gate.contiguous().view(R, D)
    scc, shc = scale.contiguous().view(R, D), shift.contiguous().view(R, D)
    if xc.is_cuda and xc.dtype == torch.bfloat16:
        kern = _try_get_kernel("norm/adaln_gate_residual_fwd", dtype="native", dims={"R": R, "D": D}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((R, D), dtype=torch.bfloat16, device=xc.device)
            ny = torch.empty((R, D), dtype=torch.bfloat16, device=xc.device)
            kern.launch({"X": xc, "SubOut": sc, "Gate": gc, "Scale": scc, "Shift": shc, "eps": float(eps), "Out": out, "NormY": ny}, {"R": R, "D": D})
            return out.view(orig_shape), ny.view(orig_shape)
    def _fb(x_, s_, g_, sc_, sh_, e_):
        o = x_.float() + g_.float() * s_.float()
        xn = F.layer_norm(o, (o.shape[-1],), eps=e_)
        ny = xn * (1.0 + sc_.float()) + sh_.float()
        return o.to(x_.dtype), ny.to(x_.dtype)
    o, ny = run_fallback("norm/adaln_gate_residual", _fb, xc, sc, gc, scc, shc, float(eps))
    return o.view(orig_shape), ny.view(orig_shape)


def rope_3d_axial(
    q: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_h: torch.Tensor,
    sin_h: torch.Tensor,
    cos_w: torch.Tensor,
    sin_w: torch.Tensor,
    *,
    dt_end: int,
    dh_end: int,
) -> torch.Tensor:
    """3D Axial Video RoPE for `(T, H, W)` DiT latents (`pos/rope_3d_axial_fwd`)."""
    B, Heads, T, H, W, _, Dhalf = [int(v) for v in q.shape]
    qc = q.contiguous()
    ct, st = cos_t.float().contiguous(), sin_t.float().contiguous()
    ch, sh = cos_h.float().contiguous(), sin_h.float().contiguous()
    cw, sw = cos_w.float().contiguous(), sin_w.float().contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "Heads": Heads, "T": T, "H": H, "W": W, "Dhalf": Dhalf}
        kern = _try_get_kernel("pos/rope_3d_axial_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty_like(qc)
            kern.launch(
                {
                    "Q": qc, "CosT": ct, "SinT": st, "CosH": ch, "SinH": sh, "CosW": cw, "SinW": sw,
                    "dt_end": int(dt_end), "dh_end": int(dh_end), "Out": out,
                },
                dims,
            )
            return out
    d = torch.arange(Dhalf, device=qc.device)
    c = torch.where(d < dt_end, ct.view(1, 1, T, 1, 1, Dhalf), torch.where(d < dh_end, ch.view(1, 1, 1, H, 1, Dhalf), cw.view(1, 1, 1, 1, W, Dhalf)))
    s = torch.where(d < dt_end, st.view(1, 1, T, 1, 1, Dhalf), torch.where(d < dh_end, sh.view(1, 1, 1, H, 1, Dhalf), sw.view(1, 1, 1, 1, W, Dhalf)))
    x0, x1 = qc[..., 0, :].float(), qc[..., 1, :].float()
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-2).to(qc.dtype)


def dsa_lightning_indexer(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    w_i: torch.Tensor,
    *,
    causal: bool = True,
) -> torch.Tensor:
    """DeepSeek-V3.2 / V4 DSA Lightning Indexer (`attention/dsa_lightning_indexer_fwd`).

    Computes `Scores[b, q, k] = sum_h W_I[b, q, h] * ReLU(Q_I[b, q, h] . K_I[b, k])`
    with zero `[B, HI, Nq, Nkv]` intermediate materialization.
    """
    B, Nq, HI, DI = [int(v) for v in q_i.shape]
    Nkv = int(k_i.shape[1])
    qc, kc, wc = q_i.contiguous(), k_i.contiguous(), w_i.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "Nq": Nq, "Nkv": Nkv, "HI": HI, "DI": DI}
        kern = _try_get_kernel(
            "attention/dsa_lightning_indexer_fwd",
            dtype="bf16",
            dtype_map={"Q_I": "bf16", "K_I": "bf16", "W_I": "bf16", "Scores": "f32"},
            dims=dims,
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((B, Nq, Nkv), dtype=torch.float32, device=qc.device)
            kern.launch({"Q_I": qc, "K_I": kc, "W_I": wc, "is_causal": int(causal), "Scores": out}, dims)
            return out
    dots = torch.einsum("bqhd,bkd->bqhk", qc.float(), kc.float())
    scores = (wc.float().unsqueeze(-1) * F.relu(dots)).sum(dim=2)
    if causal:
        mask = torch.triu(torch.ones((Nq, Nkv), dtype=torch.bool, device=qc.device), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e30)
    return scores


def engram_ngram_gate(
    x: torch.Tensor,
    k_e: torch.Tensor,
    v_e: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """DeepSeek-V4 Engram & Qwen4 PLE fused context-conditioned N-gram gate (`memory/engram_ngram_gate_fwd`).

    Single-pass algebraic fusion: `Out = X + sigmoid(dot(RMSNorm(X), RMSNorm(K_e)) / sqrt(D)) * V_e`.
    """
    orig_shape = x.shape
    D = int(orig_shape[-1])
    R = int(x.numel() // D)
    xc = x.contiguous().view(R, D)
    kc = k_e.contiguous().view(R, D)
    vc = v_e.contiguous().view(R, D)
    if xc.is_cuda and xc.dtype == torch.bfloat16 and not torch.is_grad_enabled():
        kern = _try_get_kernel(
            "memory/engram_ngram_gate_fwd",
            dtype="bf16",
            dtype_map={"X": "bf16", "K_e": "bf16", "V_e": "bf16", "Out": "bf16"},
            dims={"R": R, "D": D},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty_like(xc)
            kern.launch({"X": xc, "K_e": kc, "V_e": vc, "eps": float(eps), "Out": out}, {"R": R, "D": D})
            return out.view(orig_shape)
    xf, kf = xc.float(), kc.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    kn = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    alpha = torch.sigmoid((xn * kn).sum(dim=-1, keepdim=True) * (D ** -0.5))
    return (xf + alpha * vc.float()).to(xc.dtype).view(orig_shape)


def sinkhorn_birkhoff(logits: torch.Tensor, *, iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Project `logits: [..., S, S]` onto the Birkhoff polytope (doubly-stochastic matrices) via Sinkhorn-Knopp."""
    x = logits.float()
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    m = torch.exp(x).clamp_min(eps)
    for _ in range(int(iters)):
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
    return m


def mhc_sinkhorn_mix(
    h_in: torch.Tensor,
    h_res: torch.Tensor,
    h_post: torch.Tensor,
    layer_out: torch.Tensor,
) -> torch.Tensor:
    """DeepSeek-V4 mHC multi-stream residual mixing (`ssm/mhc_sinkhorn_mix_fwd`).

    `h_in: [..., S, D]`, `h_res: [..., S, S]` (doubly-stochastic), `h_post: [..., S]`, `layer_out: [..., D]`.
    """
    orig_shape = h_in.shape
    S, D = int(orig_shape[-2]), int(orig_shape[-1])
    R = int(h_in.numel() // (S * D))
    hc = h_in.contiguous().view(R, S, D)
    hrc = h_res.float().contiguous().view(R, S, S)
    hpc = h_post.float().contiguous().view(R, S)
    lc = layer_out.contiguous().view(R, D)
    if hc.is_cuda and hc.dtype == torch.bfloat16 and S <= 8 and not torch.is_grad_enabled():
        kern = _try_get_kernel(
            "ssm/mhc_sinkhorn_mix_fwd",
            dtype="bf16",
            dtype_map={"H_in": "bf16", "H_res": "f32", "H_post": "f32", "LayerOut": "bf16", "H_out": "bf16"},
            dims={"R": R, "S": S, "D": D},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty_like(hc)
            kern.launch({"H_in": hc, "H_res": hrc, "H_post": hpc, "LayerOut": lc, "H_out": out}, {"R": R, "S": S, "D": D})
            return out.view(orig_shape)
    mixed = torch.einsum("rsj,rjd->rsd", hrc, hc.float())
    out = mixed + hpc.unsqueeze(-1) * lc.float().unsqueeze(1)
    return out.to(hc.dtype).view(orig_shape)


def fp8_blockwise_quant(
    x: torch.Tensor,
    *,
    block_size: int = 128,
    q_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V3 / V4 1x128 blockwise FP8 E4M3 quantization (`quant/fp8_blockwise_quant_fwd`).

    Returns `(q: f8e4m3[...], scale: f32[..., K // block_size])`.
    """
    orig_shape = x.shape
    K = int(orig_shape[-1])
    assert K % block_size == 0, f"Last dim {K} must be divisible by block_size={block_size}"
    Nb = K // block_size
    R = int(x.numel() // K)
    Rb = R * Nb
    xb = x.contiguous().view(Rb, block_size)
    if xb.is_cuda and xb.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "quant/fp8_blockwise_quant_fwd",
            dtype="bf16",
            dtype_map={"X": "bf16", "Q": "f8e4m3", "Scale": "f32"},
            dims={"Rb": Rb, "BS": block_size},
            fp_contract="fast_math",
        )
        if kern is not None:
            q_out = torch.empty((Rb, block_size), dtype=torch.float8_e4m3fn, device=xb.device)
            s_out = torch.empty((Rb,), dtype=torch.float32, device=xb.device)
            kern.launch({"X": xb, "q_eps": float(q_eps), "Q": q_out, "Scale": s_out}, {"Rb": Rb, "BS": block_size})
            return q_out.view(orig_shape), s_out.view(*orig_shape[:-1], Nb)
    sc = (xb.float().abs().amax(dim=-1) / 448.0).clamp_min(q_eps)
    q = (xb.float() / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(orig_shape), sc.view(*orig_shape[:-1], Nb)


def fp8_blockwise_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    block_size: int = 128,
) -> torch.Tensor:
    """DeepSeek-V3/V4 1x128 activation × 128x128 weight blockwise FP8 linear (`DeepGEMM`-style).

    On Ada/Hopper (`sm_89+`), dispatches to Bean v0.4 native 1-launch `QMMA.16832` `block_1x128`
    Tensor Core FP8 GEMM (`0 B` spills, zero Python block loop!).
    """
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(weight.shape[0])
    M = int(x.numel() // K)
    x2 = x.contiguous().view(M, K)
    if K % block_size != 0 or N % block_size != 0:
        return F.linear(x, weight, bias)
    Nb = K // block_size
    Nn = N // block_size
    xq, sx = fp8_blockwise_quant(x2, block_size=block_size)  # [M, K], [M, Nb]
    # 128x128 weight block scaling
    wb = weight.contiguous().view(Nn, block_size, Nb, block_size).permute(0, 2, 1, 3).contiguous()
    w_sc = (wb.float().abs().amax(dim=(-2, -1)) / 448.0).clamp_min(1e-6)  # [Nn, Nb]
    wq = (wb.float() / w_sc.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    wq_2d = wq.permute(0, 2, 1, 3).contiguous().view(N, K)

    # Fast path: Bean v0.4 native 1-launch QMMA.16832 block_1x128 Tensor Core GEMM on sm_89+!
    if x2.is_cuda and block_size == 128:
        from cubeans.ops.torch_ops import _get_bean_fp8_tc_gemm

        if _get_bean_fp8_tc_gemm(scale_granularity="block_1x128") not in (None, False):
            w_sc_row = w_sc.repeat_interleave(block_size, dim=0).contiguous()  # [N, Nb]
            out = torch.ops.cubeans.fp8_tc_gemm_fwd(xq, wq_2d, sx.contiguous(), w_sc_row, "block_1x128")
            if bias is not None:
                out = out + bias.to(out.dtype)
            return out.to(x.dtype).view(*orig_shape[:-1], N)

    # Portable fallback: exact block-accumulated matmul
    acc = torch.zeros((M, N), dtype=torch.float32, device=x.device)
    for b in range(Nb):
        xb_f = xq[:, b * block_size : (b + 1) * block_size].to(x.dtype) * sx[:, b : b + 1].to(x.dtype)
        wb_f = wq_2d[:, b * block_size : (b + 1) * block_size].to(x.dtype) * w_sc[:, b].repeat_interleave(block_size).unsqueeze(1).to(x.dtype)
        acc = acc + F.linear(xb_f, wb_f).float()
    if bias is not None:
        acc = acc + bias.float()
    return acc.to(x.dtype).view(*orig_shape[:-1], N)


def gated_deltanet_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    use_delta: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(1) Recurrent Step for Qwen3-Next / Qwen3.5 / Qwen4 Gated DeltaNet (`ssm/gated_deltanet_step_fwd`).

    `state: [B, H, Ev, Ek]`, `q, k: [B, H, Ek]`, `v: [B, H, Ev]`, `alpha, beta: [B, H]`.
    Returns `(new_state, out)` where `out: [B, H, Ev]`.
    """
    B, H, Ev, Ek = [int(x) for x in state.shape]
    BH = B * H
    sc = state.float().contiguous().view(BH, Ev, Ek)
    qc = q.float().contiguous().view(BH, Ek)
    kc = k.float().contiguous().view(BH, Ek)
    vc = v.float().contiguous().view(BH, Ev)
    ac = alpha.float().contiguous().view(BH)
    bc = beta.float().contiguous().view(BH)
    if sc.is_cuda:
        dims = {"BH": BH, "Ev": Ev, "Ek": Ek}
        kern = _try_get_kernel("ssm/gated_deltanet_step_fwd", dtype="f32", dims=dims, fp_contract="fast_math")
        if kern is not None:
            s_new = torch.empty_like(sc)
            out = torch.empty((BH, Ev), dtype=torch.float32, device=sc.device)
            kern.launch(
                {"S": sc, "Q": qc, "K": kc, "V": vc, "Alpha": ac, "Beta": bc, "use_delta": int(use_delta), "S_new": s_new, "O": out},
                dims,
            )
            return s_new.view(B, H, Ev, Ek), out.view(B, H, Ev).to(q.dtype)
    s_dec = sc * ac.view(BH, 1, 1)
    if use_delta:
        pred = torch.bmm(s_dec, kc.unsqueeze(-1)).squeeze(-1)
        eff_v = bc.unsqueeze(-1) * (vc - pred)
    else:
        eff_v = vc
    s_new = s_dec + eff_v.unsqueeze(-1) * kc.unsqueeze(1)
    out = torch.bmm(s_new, qc.unsqueeze(-1)).squeeze(-1)
    return s_new.view(B, H, Ev, Ek), out.view(B, H, Ev).to(q.dtype)


def short_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    use_silu: bool = True,
) -> torch.Tensor:
    """Short Causal Depthwise Conv1D (`ssm/short_causal_conv1d_fwd`) for Qwen3.5/Qwen4 Gated DeltaNet & Mamba.

    `x: [B, C, L]`, `weight: [C, K]`, optional `bias: [C]`.
    """
    B, C, L = [int(v) for v in x.shape]
    K = int(weight.shape[1])
    x_pad = F.pad(x.float(), (K - 1, 0)).contiguous()
    wc = weight.float().contiguous()
    bc = torch.zeros((C,), dtype=torch.float32, device=x.device) if bias is None else bias.float().contiguous()
    if x.is_cuda and not torch.is_grad_enabled():
        dims = {"B": B, "C": C, "L": L, "LP": L + K - 1, "K": K}
        kern = _try_get_kernel("ssm/short_causal_conv1d_fwd", dtype="f32", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((B, C, L), dtype=torch.float32, device=x.device)
            kern.launch({"X_pad": x_pad, "W": wc, "Bias": bc, "use_silu": int(use_silu), "Y": out}, dims)
            return out.to(x.dtype)
    y = F.conv1d(x_pad, wc.unsqueeze(1), bc, groups=C)
    if use_silu:
        y = F.silu(y)
    return y.to(x.dtype)


def gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Gated RMSNorm `RMSNorm(X, W) * SiLU(Z)` (`norm/gated_rmsnorm_fwd`) for Qwen3.5/Qwen4 & Mamba-2."""
    orig_shape = x.shape
    D = int(orig_shape[-1])
    R = int(x.numel() // D)
    xc = x.float().contiguous().view(R, D)
    zc = z.float().contiguous().view(R, D)
    wc = weight.float().contiguous().view(D)
    if x.is_cuda and not torch.is_grad_enabled():
        kern = _try_get_kernel("norm/gated_rmsnorm_fwd", dtype="f32", dims={"R": R, "D": D}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((R, D), dtype=torch.float32, device=x.device)
            kern.launch({"X": xc, "Z": zc, "W": wc, "eps": float(eps), "Y": out}, {"R": R, "D": D})
            return out.to(x.dtype).view(orig_shape)
    inv_rms = torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xc * inv_rms * wc * F.silu(zc)).to(x.dtype).view(orig_shape)


def gated_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    causal: bool = True,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Output-Gated 4D GQA FlashAttention `sigmoid(Gate) * FlashAttn(Q, K, V)` (`attention/gated_attn_fwd`)."""
    B, H, Nq, D = [int(x) for x in q.shape]
    _, H_kv, Nkv, _ = [int(x) for x in k.shape]
    gqa_groups = max(1, H // H_kv)
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc, gc = q.contiguous(), k.contiguous(), v.contiguous(), gate.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16 and not torch.is_grad_enabled():
        dims = {"B": B, "H": H, "H_kv": H_kv, "Nq": Nq, "Nkv": Nkv, "D": D}
        kern = _try_get_kernel("attention/gated_attn_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty_like(qc)
            kern.launch(
                {
                    "Q": qc, "K": kc, "V": vc, "Gate": gc,
                    "scale": eff_scale, "is_causal": int(causal), "gqa_groups": gqa_groups, "O": out,
                },
                dims,
            )
            return out
    ke = kc.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else kc
    ve = vc.repeat_interleave(gqa_groups, dim=1) if gqa_groups > 1 else vc
    attn = F.scaled_dot_product_attention(qc, ke, ve, is_causal=causal, scale=eff_scale)
    return (attn.float() * torch.sigmoid(gc.float())).to(qc.dtype)


__all__ = [
    "adaln_gate_residual",
    "block_sparse_3d_video_attn",
    "dsa_lightning_indexer",
    "engram_ngram_gate",
    "fp8_blockwise_linear",
    "fp8_blockwise_quant",
    "gated_attention",
    "gated_deltanet_chunk",
    "gated_deltanet_step",
    "gated_rmsnorm",
    "mhc_sinkhorn_mix",
    "moe_grouped_gemm_bwd_dx",
    "moe_grouped_gemm_fp8",
    "moe_topk_renorm",
    "nsa_block_sparse_attn",
    "paged_attention_fp8",
    "rope_3d_axial",
    "short_causal_conv1d",
    "sinkhorn_birkhoff",
]
