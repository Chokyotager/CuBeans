"""Structural Biology / AlphaFold3 / Boltz-2 / OpenBind-0 GPU Ops (`cubeans.ops.*`).

Backed by evolved, zero-spill Bean CUDA kernels in `specs/bio/`:
  - `triangle_attention`: 2D pair-biased gated Triangle Attention (zero `[N, H, N, N]` matrix!)
  - `tri_in_gate_coalesced`: 100% coalesced fused `A_proj * sig(A_gate) * Mask` & `B_proj * sig(B_gate) * Mask`
  - `tri_in_gate_transpose`: fused gating + mask + channel-major `[C, N, N]` layout (`triInK`)
  - `triangle_mult_contract`: `O(N^3 * C)` BF16 & FP8 TC-MMA batched triangle contraction (`tricontract` / `fp8pair`)
  - `msa_pair_weighted_avg`: 2-stage `softmax(PairBias)` once + cuBLAS GEMM + fused Bean 1D sigmoid gate
  - `atom_block_pair_attn`: AF3 exact block-sparse `32 Q x 128 K` diffusion atom attention (shared `PairBias` across samples!)
  - `atom_window_pair_attn`: `IntervalSkip` sliding-window pair-biased diffusion atom attention
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from cubeans.ops.torch_ops import _try_get_kernel, fp8_quant_rowwise, run_fallback, softmax as _bean_softmax


_TRI_ATTN_D32_OV = {
    "p0.tile_q": 128,
    "f0.tile_chunk": 64,
    "f0.head_dim_tile": 32,
    "f0.mma_mode": "tc_mma",
    "f0.smem_prec": "native",
    "f0.q_resident": "reg",
    "f0.kv_buf_mode": "dbl_4slab",
    "f0.math_mode": "fast",
}

_ATOM_BLK_D32_OV = {
    "p0.tile_q": 32,
    "f0.tile_chunk": 32,
    "f0.head_dim_tile": 32,
    "f0.mma_mode": "tc_mma",
    "f0.smem_prec": "native",
    "f0.q_resident": "reg",
    "f0.kv_buf_mode": "sync_2slab",
    "f0.math_mode": "fast",
}

_TRI_MULT_BF16_OV = {
    "p1.tile_m": 128,
    "p2.tile_n": 128,
    "c0.mma_mode": "tc_mma",
    "c0.smem_prec": "native",
    "c0.tile_k": 32,
    "c0.swz_B": 3,
    "c0.unroll": 2,
    "p1.warps_m": 4,
    "p2.warps_n": 2,
    "c0.pipe_stages": 3,
    "c0.frag_reuse": "mn",
    "p1.cta_order": "swizzle8",
}

_TRI_MULT_FP8_OV = {
    "p1.tile_m": 128,
    "p2.tile_n": 128,
    "c0.mma_mode": "tc_mma",
    "c0.tile_k": 64,
    "c0.swz_B": 4,
    "c0.unroll": 2,
    "p1.warps_m": 2,
    "p2.warps_n": 4,
    "c0.pipe_stages": 3,
    "c0.frag_reuse": "mn",
    "p1.cta_order": "swizzle4",
    "c0.skinny_gemv": 0,
}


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
        ov = _TRI_ATTN_D32_OV if D == 32 else None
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
    def _fb(q_, k_, v_, pb_, g_, s_):
        sc = torch.matmul(q_.float(), k_.float().transpose(-1, -2)) * s_ + pb_.float().unsqueeze(0)
        return (torch.matmul(torch.softmax(sc, dim=-1), v_.float()) * torch.sigmoid(g_.float())).to(q_.dtype)
    return run_fallback("bio/triangle_attention", _fb, qc, kc, vc, pb, gc, eff_scale)


def tri_in_gate_coalesced(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100% coalesced fused `A = a_proj * sig(a_gate) * mask`, `B = b_proj * sig(b_gate) * mask` in `[N, N, C]`."""
    N, _, C = [int(x) for x in a_proj.shape]
    ap, ag = a_proj.contiguous(), a_gate.contiguous()
    bp, bg = b_proj.contiguous(), b_gate.contiguous()
    mc = mask.contiguous()
    if ap.is_cuda and ap.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/tri_in_gate_coalesced_fwd",
            dtype="native",
            dims={"N": N, "C": C},
            fp_contract="fast_math",
        )
        if kern is not None:
            a_out = torch.empty((N, N, C), dtype=torch.bfloat16, device=ap.device)
            b_out = torch.empty((N, N, C), dtype=torch.bfloat16, device=ap.device)
            kern.launch(
                {"A_proj": ap, "A_gate": ag, "B_proj": bp, "B_gate": bg, "Mask": mc, "A_out": a_out, "B_out": b_out},
                {"N": N, "C": C},
            )
            return a_out, b_out
    def _fb(ap_, ag_, bp_, bg_, mc_):
        m3 = mc_.unsqueeze(-1).float()
        return (ap_.float() * torch.sigmoid(ag_.float()) * m3).to(ap_.dtype), (bp_.float() * torch.sigmoid(bg_.float()) * m3).to(bp_.dtype)
    return run_fallback("bio/tri_in_gate_coalesced", _fb, ap, ag, bp, bg, mc)


def tri_in_gate_transpose(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused `A = a_proj * sig(a_gate) * mask`, `B = b_proj * sig(b_gate) * mask` -> channel-major `[C, N, N]`."""
    a_out, b_out = tri_in_gate_coalesced(a_proj, a_gate, b_proj, b_gate, mask)
    return a_out.permute(2, 0, 1).contiguous(), b_out.permute(2, 0, 1).contiguous()


_UNIT_SCALE_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _get_unit_scales(C: int, N: int, device: torch.device) -> torch.Tensor:
    key = (C, N, device)
    t = _UNIT_SCALE_CACHE.get(key)
    if t is None:
        t = torch.ones((C, N), dtype=torch.float32, device=device)
        _UNIT_SCALE_CACHE[key] = t
    return t


def triangle_mult_contract(
    a_ch: torch.Tensor,
    b_ch: torch.Tensor,
    *,
    fp8: bool = False,
) -> torch.Tensor:
    """`O(N^3 * C)` Triangle Contraction `T[c, i, j] = sum_k A[c, i, k] * B[c, j, k]` (BF16 or FP8 E4M3 TC-MMA)."""
    C, N, _ = [int(x) for x in a_ch.shape]
    ac = a_ch if a_ch.is_contiguous() else a_ch.contiguous()
    bc = b_ch if b_ch.is_contiguous() else b_ch.contiguous()
    if fp8 and ac.is_cuda and ac.dtype in (torch.bfloat16, torch.float8_e4m3fn):
        if ac.dtype == torch.float8_e4m3fn:
            aq, bq = ac, bc
            sa = sb = _get_unit_scales(C, N, ac.device)
        else:
            aq, sa = fp8_quant_rowwise(ac.reshape(C * N, N))
            bq, sb = fp8_quant_rowwise(bc.reshape(C * N, N))
            aq, bq = aq.reshape(C, N, N), bq.reshape(C, N, N)
            sa, sb = sa.reshape(C, N).contiguous(), sb.reshape(C, N).contiguous()
        kern = _try_get_kernel(
            "bio/triangle_mult_contract_fp8_fwd",
            dtype="native",
            dims={"C": C, "N": N},
            schedule_overrides=_TRI_MULT_FP8_OV,
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((C, N, N), dtype=torch.bfloat16, device=ac.device)
            kern.launch({"A": aq, "B": bq, "ScaleA": sa, "ScaleB": sb, "T": out}, {"C": C, "N": N})
            return out
    if ac.is_cuda and ac.dtype == torch.bfloat16:
        kern = _try_get_kernel(
            "bio/triangle_mult_contract_fwd",
            dtype="native",
            dims={"C": C, "N": N},
            schedule_overrides=_TRI_MULT_BF16_OV,
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((C, N, N), dtype=torch.bfloat16, device=ac.device)
            kern.launch({"A": ac, "B": bc, "T": out}, {"C": C, "N": N})
            return out
    return torch.bmm(ac, bc.transpose(1, 2))


def sigmoid_gate_mul(y: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Vectorized 1D fused `y * sigmoid(gate)` (`bio/sigmoid_gate_mul_fwd`)."""
    yc, gc = y.contiguous(), gate.contiguous()
    if yc.is_cuda and yc.dtype == torch.bfloat16 and yc.numel() > 0:
        M = int(yc.numel())
        kern = _try_get_kernel(
            "bio/sigmoid_gate_mul_fwd",
            dtype="native",
            dims={"M": M},
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty_like(yc)
            kern.launch({"Y": yc.view(-1), "Gate": gc.view(-1), "O": out.view(-1)}, {"M": M})
            return out
    return (yc.float() * torch.sigmoid(gc.float())).to(yc.dtype)


def msa_pair_weighted_avg(
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    *,
    layout: str = "shnd",
) -> torch.Tensor:
    """Fast 2-stage MSA Pair-Weighted Averaging: Bean `softmax(PairBias)` once + batched GEMM + Bean `sigmoid_gate_mul`.

    Args:
        v: `[S, H, N, D]` when `layout="shnd"` (default) or `[H, N, S, D]` when `layout="hnsd"`.
        pair_bias: `[H, N, N]` pair logits (shared across all `S` MSA rows).
        gate: Same shape as `v`.
    """
    pb = pair_bias.contiguous()
    H, N, _ = [int(x) for x in pb.shape]
    if pb.is_cuda and pb.dtype == torch.bfloat16:
        w = _bean_softmax(pb.reshape(H * N, N)).view(H, N, N)
    else:
        w = torch.softmax(pb.float(), dim=-1).to(v.dtype)

    if layout == "hnsd":
        _, _, S, D = [int(x) for x in v.shape]
        vh = v.contiguous().view(H, N, S * D)
        y = torch.bmm(w, vh).view(H, N, S, D)
        return sigmoid_gate_mul(y, gate)

    S, _, _, D = [int(x) for x in v.shape]
    vh = v.permute(1, 2, 0, 3).contiguous().view(H, N, S * D)
    y = torch.bmm(w, vh).view(H, N, S, D).permute(2, 0, 1, 3).contiguous()
    return sigmoid_gate_mul(y, gate)


def atom_block_pair_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    gate: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """AF3/OpenBind-0 exact block-sparse `32 Q x 128 K` diffusion atom attention (`bio/atom_block_pair_attn_fwd`).

    Shapes:
        q, gate, out: `[S, H, B, QB, D]` (e.g. `S = N_atoms // 32`, `H = 4`, `B = 5`, `QB = 32`, `D = 32`)
        k, v: `[S, H, B, KB, D]` (`KB = 128`)
        pair_bias: `[S, H, QB, KB]` (shared across all `B` diffusion samples for 5x L2 reuse!)
    """
    S, H, B, QB, D = [int(x) for x in q.shape]
    KB = int(k.shape[3])
    eff_scale = (D ** -0.5) if scale is None else float(scale)
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    pb, gc = pair_bias.contiguous(), gate.contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        ov = _ATOM_BLK_D32_OV if D == 32 else None
        kern = _try_get_kernel(
            "bio/atom_block_pair_attn_fwd",
            dtype="native",
            dims={"S": S, "H": H, "B": B, "QB": QB, "KB": KB, "D": D},
            schedule_overrides=ov,
            fp_contract="fast_math",
        )
        if kern is not None:
            out = torch.empty((S, H, B, QB, D), dtype=torch.bfloat16, device=qc.device)
            kern.launch(
                {"Q": qc, "K": kc, "V": vc, "PairBias": pb, "Gate": gc, "scale": eff_scale, "O": out},
                {"S": S, "H": H, "B": B, "QB": QB, "KB": KB, "D": D},
            )
            return out
    def _fb(q_, k_, v_, pb_, g_, s_):
        sc = torch.matmul(q_.float(), k_.float().transpose(-1, -2)) * s_ + pb_.float().unsqueeze(2)
        return (torch.matmul(torch.softmax(sc, dim=-1), v_.float()) * torch.sigmoid(g_.float())).to(q_.dtype)
    return run_fallback("bio/atom_block_pair_attn", _fb, qc, kc, vc, pb, gc, eff_scale)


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
    """Diffusion sliding-window pair-biased atom attention via Bean `IntervalSkip` (`bio/atom_window_pair_attn_fwd`)."""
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
    diff = idx[None, :] - idx[:, None]
    valid = (diff >= -half_win) & (diff <= half_win)
    w_idx = (diff + half_win).clamp(0, W - 1)
    bias_full = ab.gather(-1, w_idx[None, None, :, :].expand(B, H, N, N))
    s = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) * eff_scale + bias_full.float()
    s = s.masked_fill(~valid[None, None, :, :], float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vc.float()) * torch.sigmoid(gc.float())
    return o.to(qc.dtype)


def outer_product_mean(a_t: torch.Tensor, b_t: torch.Tensor, *, inv_s: Optional[float] = None) -> torch.Tensor:
    """AF2/AF3/Boltz-2 Outer Product Mean TC-MMA contraction `O[m, n] = inv_s * (A_t[m] . B_t[n])` (`bio/outer_product_mean_fwd`)."""
    MCa, S = [int(v) for v in a_t.shape]
    NCb = int(b_t.shape[0])
    eff_inv_s = (1.0 / max(S, 1)) if inv_s is None else float(inv_s)
    ac, bc = a_t.contiguous(), b_t.contiguous()
    if ac.is_cuda and ac.dtype == torch.bfloat16:
        kern = _try_get_kernel("bio/outer_product_mean_fwd", dtype="native", dims={"MCa": MCa, "NCb": NCb, "S": S}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((MCa, NCb), dtype=torch.bfloat16, device=ac.device)
            kern.launch({"A_t": ac, "B_t": bc, "inv_s": eff_inv_s, "O": out}, {"MCa": MCa, "NCb": NCb, "S": S})
            return out
    return (torch.matmul(ac.float(), bc.float().T) * eff_inv_s).to(ac.dtype)


def pair_distogram_rbf(coords: torch.Tensor, centers: torch.Tensor, *, inv_2sigma2: float = 0.5) -> torch.Tensor:
    """Fused 3D pairwise Euclidean distance + Gaussian RBF encoding (`bio/pair_distogram_rbf_fwd`, zero `[B, N, N, 3]` buffer!)."""
    B, N, _ = [int(v) for v in coords.shape]
    K = int(centers.shape[0])
    cc, ct = coords.contiguous(), centers.float().contiguous()
    if cc.is_cuda and cc.dtype == torch.bfloat16:
        kern = _try_get_kernel("bio/pair_distogram_rbf_fwd", dtype="native", dims={"B": B, "N": N, "K": K}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((B, N, N, K), dtype=torch.bfloat16, device=cc.device)
            kern.launch({"Coords": cc, "Centers": ct, "inv_2sigma2": float(inv_2sigma2), "RBF": out}, {"B": B, "N": N, "K": K})
            return out
    diff = cc.float().unsqueeze(2) - cc.float().unsqueeze(1)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
    return torch.exp(-((dist.unsqueeze(-1) - ct.view(1, 1, 1, K)) ** 2) * float(inv_2sigma2)).to(cc.dtype)


def bio_adaln_sigmoid(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """AF3 / OpenBind-0 Diffusion AdaLN `sigmoid(Scale) * LN(X) + Shift` (`bio/bio_adaln_sigmoid_fwd`)."""
    orig_shape = x.shape
    D = int(orig_shape[-1])
    R = int(x.numel() // D)
    xc, scc, shc = x.contiguous().view(R, D), scale.contiguous().view(R, D), shift.contiguous().view(R, D)
    if xc.is_cuda and xc.dtype == torch.bfloat16:
        kern = _try_get_kernel("bio/bio_adaln_sigmoid_fwd", dtype="native", dims={"R": R, "D": D}, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((R, D), dtype=torch.bfloat16, device=xc.device)
            kern.launch({"X": xc, "Scale": scc, "Shift": shc, "eps": float(eps), "Y": out}, {"R": R, "D": D})
            return out.view(orig_shape)
    mu = xc.float().mean(dim=-1, keepdim=True)
    var = ((xc.float() - mu) ** 2).mean(dim=-1, keepdim=True)
    xn = (xc.float() - mu) * torch.rsqrt(var + float(eps))
    return (xn * torch.sigmoid(scc.float()) + shc.float()).to(x.dtype).view(orig_shape)


def ipa_point_attn(
    q_aug: torch.Tensor,
    k_aug: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    q_pt_norm2: torch.Tensor,
    k_pt_norm2: torch.Tensor,
    *,
    w_pt: float = 0.1,
) -> torch.Tensor:
    """Fused Invariant Point Attention (IPA) on Tensor Cores (`bio/ipa_point_attn_fwd`, zero `[B, H, N, N]` matrix!)."""
    B, H, N, D = [int(v) for v in q_aug.shape]
    qc, kc, vc, pbc = q_aug.contiguous(), k_aug.contiguous(), v.contiguous(), pair_bias.contiguous()
    qn, kn = q_pt_norm2.float().contiguous(), k_pt_norm2.float().contiguous()
    if qc.is_cuda and qc.dtype == torch.bfloat16:
        dims = {"B": B, "H": H, "N": N, "D": D}
        kern = _try_get_kernel("bio/ipa_point_attn_fwd", dtype="native", dims=dims, fp_contract="fast_math")
        if kern is not None:
            out = torch.empty((B, H, N, D), dtype=torch.bfloat16, device=qc.device)
            kern.launch(
                {
                    "Q_aug": qc, "K_aug": kc, "V": vc, "PairBias": pbc,
                    "Q_pt_norm2": qn, "K_pt_norm2": kn, "w_pt": float(w_pt), "O": out,
                },
                dims,
            )
            return out
    s = torch.matmul(qc.float(), kc.float().transpose(-1, -2)) + pbc.float() - float(w_pt) * (qn.unsqueeze(-1) + kn.unsqueeze(-2))
    return torch.matmul(torch.softmax(s, dim=-1), vc.float()).to(qc.dtype)


__all__ = [
    "atom_block_pair_attn",
    "atom_window_pair_attn",
    "bio_adaln_sigmoid",
    "ipa_point_attn",
    "msa_pair_weighted_avg",
    "outer_product_mean",
    "pair_distogram_rbf",
    "sigmoid_gate_mul",
    "tri_in_gate_coalesced",
    "tri_in_gate_transpose",
    "triangle_attention",
    "triangle_mult_contract",
]
