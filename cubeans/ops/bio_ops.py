"""Structural Biology / AlphaFold3 / Boltz-2 / OpenBind-0 GPU Ops (`cubeans.ops.*`).

Backed by evolved, zero-spill Bean CUDA kernels in `specs/bio/`:
  - `triangle_attention`: 2D pair-biased gated Triangle Attention (zero `[N, H, N, N]` matrix!)
  - `tri_in_gate_transpose`: fused sigmoid gating + mask + channel-major transpose (`triInK`)
  - `triangle_mult_contract`: `O(N^3 * C)` BF16 & FP8 batched triangle contraction (`tricontract` / `fp8pair`)
  - `msa_pair_weighted_avg`: zero-`[S, H, N, N]` gated MSA pair-weighted averaging
  - `atom_window_pair_attn`: `IntervalSkip` local-windowed pair-biased diffusion atom attention
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from cubeans.ops.torch_ops import _try_get_kernel, fp8_quant_rowwise


def triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Fused 2D pair-biased gated Triangle Attention (`bio/triangle_attention_fwd`, zero `[B, H, N, N]` buffer!)."""
    B, H, N, D = [int(x) for x in q.shape]
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    pb, gc = pair_bias.contiguous(), gate.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        ov = None
        if D == 32:
            ov = {
                "p0.tile_q": 128, "f0.tile_chunk": 32, "f0.head_dim_tile": 32,
                "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.q_resident": "reg",
                "f0.kv_buf_mode": "sync_2slab", "f0.math_mode": "fast",
            }
        kern = _try_get_kernel(
            "bio/triangle_attention_fwd",
            dtype="native",
            dims={"B": B, "H": H, "N": N, "D": D},
            schedule_overrides=ov,
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((B, H, N, D), dtype=torch.bfloat16, device=qc.device)
            kern.launch(
                {"Q": qc, "K": kc, "V": vc, "PairBias": pb, "Gate": gc, "scale": eff_scale, "O": out},
                {"B": B, "H": H, "N": N, "D": D},
            )
            return out
    s = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * eff_scale + pb.float().unsqueeze(0)
    o = torch.matmul(torch.softmax(s, dim=-1), vc.float()) * torch.sigmoid(gc.float())
    return o.to(qc.dtype)


def tri_in_gate_transpose(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused `A = a_proj * sig(a_gate) * mask`, `B = b_proj * sig(b_gate) * mask` -> channel-major `[C, N, N]`."""
    N, _, C = [int(x) for x in a_proj.shape]
    ap, ag = a_proj.contiguous(), a_gate.contiguous()
    bp, bg = b_proj.contiguous(), b_gate.contiguous()
    mc = mask.contiguous()
    if ap.is_cuda and ap.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/tri_in_gate_transpose_fwd",
            dtype="native",
            dims={"N": N, "C": C},
            fp_contract="fast_math",
        )
        if kern is not None:
            a_ch = torch.empty((C, N, N), dtype=torch.bfloat16, device=ap.device)
            b_ch = torch.empty((C, N, N), dtype=torch.bfloat16, device=ap.device)
            kern.launch(
                {"A_proj": ap, "A_gate": ag, "B_proj": bp, "B_gate": bg, "Mask": mc, "A_ch": a_ch, "B_ch": b_ch},
                {"N": N, "C": C},
            )
            return a_ch, b_ch
    m3 = mc.unsqueeze(-1)
    a = (ap.float() * torch.sigmoid(ag.float()) * m3.float()).to(ap.dtype).permute(2, 0, 1).contiguous()
    b = (bp.float() * torch.sigmoid(bg.float()) * m3.float()).to(bp.dtype).permute(2, 0, 1).contiguous()
    return a, b


def triangle_mult_contract(
    a_ch: torch.Tensor,
    b_ch: torch.Tensor,
    *,
    fp8: bool = False,
) -> torch.Tensor:
    """`O(N^3 * C)` Triangle Contraction `T[c, i, j] = sum_k A[c, i, k] * B[c, j, k]` (BF16 or FP8 E4M3)."""
    C, N, _ = [int(x) for x in a_ch.shape]
    ac, bc = a_ch.contiguous(), b_ch.contiguous()
    if fp8 and ac.is_cuda and ac.dtype == torch.bfloat16:
        aq, sa = fp8_quant_rowwise(ac.reshape(C * N, N))
        bq, sb = fp8_quant_rowwise(bc.reshape(C * N, N))
        kern = _try_get_kernel(
            "bio/triangle_mult_contract_fp8_fwd",
            dtype="native",
            dims={"C": C, "N": N},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((C, N, N), dtype=torch.bfloat16, device=ac.device)
            kern.launch(
                {
                    "A": aq.reshape(C, N, N),
                    "B": bq.reshape(C, N, N),
                    "ScaleA": sa.reshape(C, N).contiguous(),
                    "ScaleB": sb.reshape(C, N).contiguous(),
                    "T": out,
                },
                {"C": C, "N": N},
            )
            return out
    if ac.is_cuda and ac.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/triangle_mult_contract_fwd",
            dtype="native",
            dims={"C": C, "N": N},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((C, N, N), dtype=torch.bfloat16, device=ac.device)
            kern.launch({"A": ac, "B": bc, "T": out}, {"C": C, "N": N})
            return out
    return torch.bmm(ac, bc.transpose(1, 2))


def msa_pair_weighted_avg(
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Zero-`[S, H, N, N]` MSA Pair-Weighted Averaging (`bio/msa_pair_weighted_avg_fwd`)."""
    S, H, N, D = [int(x) for x in v.shape]
    vc, pb, gc = v.contiguous(), pair_bias.contiguous(), gate.contiguous()
    if vc.is_cuda and vc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/msa_pair_weighted_avg_fwd",
            dtype="native",
            dims={"S": S, "H": H, "N": N, "D": D},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((S, H, N, D), dtype=torch.bfloat16, device=vc.device)
            kern.launch({"V": vc, "PairBias": pb, "Gate": gc, "O": out}, {"S": S, "H": H, "N": N, "D": D})
            return out
    w = torch.softmax(pb.float(), dim=-1)  # [H, N, N]
    o = torch.einsum("hqk,shkd->shqd", w, vc.float()) * torch.sigmoid(gc.float())
    return o.to(vc.dtype)


def atom_window_pair_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    atom_bias: torch.Tensor,
    gate: torch.Tensor,
    *,
    half_win: int = 64,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Diffusion local-windowed pair-biased atom attention via Bean `IntervalSkip` (`bio/atom_window_pair_attn_fwd`)."""
    B, H, N, D = [int(x) for x in q.shape]
    W = int(atom_bias.shape[-1])
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    ab, gc = atom_bias.contiguous(), gate.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/atom_window_pair_attn_fwd",
            dtype="native",
            dims={"B": B, "H": H, "N": N, "D": D, "W": W},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((B, H, N, D), dtype=torch.bfloat16, device=qc.device)
            kern.launch(
                {
                    "Q": qc, "K": kc, "V": vc, "AtomBias": ab, "Gate": gc,
                    "scale": eff_scale, "half_win": int(half_win), "O": out,
                },
                {"B": B, "H": H, "N": N, "D": D, "W": W},
            )
            return out
    idx = torch.arange(N, device=qc.device)
    diff = idx[None, :] - idx[:, None]  # kv - q
    valid = (diff >= -half_win) & (diff <= half_win)
    w_idx = (diff + half_win).clamp(0, W - 1)
    bias_full = ab.gather(-1, w_idx[None, None, :, :].expand(B, H, N, N))
    s = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * eff_scale + bias_full.float()
    s = s.masked_fill(~valid[None, None, :, :], float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vc.float()) * torch.sigmoid(gc.float())
    return o.to(qc.dtype)


__all__ = [
    "atom_window_pair_attn",
    "msa_pair_weighted_avg",
    "tri_in_gate_transpose",
    "triangle_attention",
    "triangle_mult_contract",
]
