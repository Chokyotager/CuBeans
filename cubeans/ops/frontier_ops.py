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


__all__ = [
    "adaln_gate_residual",
    "block_sparse_3d_video_attn",
    "gated_deltanet_chunk",
    "moe_grouped_gemm_bwd_dx",
    "moe_grouped_gemm_fp8",
    "moe_topk_renorm",
    "nsa_block_sparse_attn",
    "paged_attention_fp8",
    "rope_3d_axial",
]
