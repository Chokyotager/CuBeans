"""CuBeans `.cbean` Operator Capsule Integration (`gemm/capsule_v3.py`).

Wires Bean v0.5.2's `.cbean` Operator Capsule stack (`bean_cbean`, `CBean.lean`,
`CuTeLayout.lean`, `bean_sched_ir`) directly into CuBeans's Bitter-Lesson GEMM stack:
  1. **Host `prepare_hook` (Strictly Outside Lean TCB)**:
     All ML-specific weight/state preparation — Wanda 2:4 pruning & ordered metadata packing
     (`pack_sp24_weight`), activation-weighted SVD low-rank initialization (`_fit_asvd`),
     FP8 (`f8e4m3`/`f8e5m2`) & INT8 row/block quantization, bit-packed 4-bit `u32` (`bfe.u32`)
     + 16-entry codebook packing (`pack_w4_lut_u32`), and Adam + STE gradient calibration
     (`argmin_P ||fwd(A_cal, P) - A_cal @ W^T||_2^2`) — executes inside CuBeans's host
     `prepare_hook` passed to `bean_cbean.prepare_capsule_state(...)`.
  2. **Pure-Bean v0.5.2 Fused Views, `contract_sp24`, & Multi-Branch Capsules**:
     Translates any evolved `BeanProgramGenome` into a `CBeanCapsule` with fixed `io_sig`
     (`A -> C`), evolvable mixed-dtype `state_sig`, multi-stage `fwd_dag` (single-stage
     fused global->SMEM views, native `contract_sp24` across `bf16`/`f16`/`i8`/`f8e4m3`/`f8e5m2`,
     fused single-CTA multi-branch bulk+outlier kernels, `.gbean v2` leaves + `cublaslt_gemm`/
     `cusparselt_matmul` externs), `CuTeLayout`s, physically legal `ScheduleIR`, 256B-aligned
     arena planning, and formal Lean 4 `Bean.Verified.CBean` verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from cubeans.runtime.jit import ensure_bean_on_path

# Canonical NF4-like 16-level codebook spanning [-1, 1] (initial seed before STE calibration)
_NF4_BASE: Tuple[float, ...] = (
    -1.0, -0.6961928, -0.52507305, -0.39491749,
    -0.28444138, -0.18477343, -0.09105004, 0.0,
    0.0795803, 0.1609302, 0.2461123, 0.33791524,
    0.44070983, 0.562617, 0.72295684, 1.0,
)

W4_LUT_BEAN_SOURCES: Dict[str, str] = {
    "gp_u32_bfe_1d_lut_f8": (
        "bean gp_u32_bfe_1d_lut_f8(W_pack: u32[NW], Codebook: f32[C]) -> (W_q: f8e4m3[L]) {\n"
        "  par i in 0..L {\n"
        "    let raw = W_pack[clamp_idx(floordiv(i, 8), NW)]\n"
        "    let nib = bfe(raw, mod(i, 8) * 4, 4)\n"
        "    W_q[i] := f8e4m3(Codebook[clamp_idx(i32(nib), C)])\n"
        "  }\n"
        "}\n"
    ),
    "gp_u32_bfe_1d_lut_i8": (
        "bean gp_u32_bfe_1d_lut_i8(W_pack: u32[NW], Codebook: f32[C]) -> (W_q: i8[L]) {\n"
        "  par i in 0..L {\n"
        "    let raw = W_pack[clamp_idx(floordiv(i, 8), NW)]\n"
        "    let nib = bfe(raw, mod(i, 8) * 4, 4)\n"
        "    W_q[i] := i8(clamp(Codebook[clamp_idx(i32(nib), C)], -127.0, 127.0))\n"
        "  }\n"
        "}\n"
    ),
}


def pack_w4_lut_u32(
    W: torch.Tensor,
    *,
    target_qmax: float = 448.0,
    A_cal: Optional[torch.Tensor] = None,
    calib_steps: int = 0,
    calib_lr: float = 2e-2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[N, K]` weight `W` into `(W_pack_u32 [NW], Codebook [16], ScaleB [N])`.

    - `Codebook` holds values scaled by `target_qmax` (`448.0` for FP8, `127.0` for INT8),
      so `dequant_f8(W_pack, Codebook) * ScaleB[n]` reconstructs `W[n, k]` directly!
    - When `A_cal` is provided with `calib_steps > 0`, runs host-side STE gradient calibration
      (`argmin ||A_cal @ W_hat^T - A_cal @ W^T||_2^2`, outside Lean TCB) to tune `Codebook`
      and per-row `ScaleB`.
    """
    N, K = int(W.shape[0]), int(W.shape[1])
    if (N * K) % 8 != 0:
        raise ValueError(f"4-bit u32 packing requires (N*K) % 8 == 0, got ({N}, {K})")
    dev = W.device

    with torch.no_grad():
        wf = W.detach().float()
        row_amax = wf.abs().amax(dim=-1).clamp_min(1e-6)
        w_norm = wf / row_amax.unsqueeze(-1)
        cb_unit = torch.tensor(_NF4_BASE, device=dev, dtype=torch.float32)  # [16] in [-1, 1]
        idx_flat = torch.empty((N * K,), device=dev, dtype=torch.int64)
        wn_flat = w_norm.reshape(-1)
        chunk = 1 << 20
        for s in range(0, wn_flat.numel(), chunk):
            e = min(s + chunk, wn_flat.numel())
            dists = (wn_flat[s:e].unsqueeze(-1) - cb_unit.unsqueeze(0)).abs()
            idx_flat[s:e] = dists.argmin(dim=-1)

        cb_opt = cb_unit.clone()
        for ci in range(16):
            mask = idx_flat == ci
            if bool(mask.any()):
                cb_opt[ci] = wn_flat[mask].mean()
        cb_max = float(cb_opt.abs().amax().clamp_min(1e-6).item())
        cb_opt = cb_opt / cb_max
        scale_b = (row_amax * cb_max) / float(target_qmax)

    # Optional host-side STE / activation-aware gradient calibration (outside Lean TCB!)
    if A_cal is not None and calib_steps > 0:
        idx_2d = idx_flat.view(N, K)
        A_f = A_cal.detach().float()
        if A_f.shape[0] > 256:
            A_f = A_f[:256]
        with torch.no_grad():
            Y_ref = A_f @ wf.t()
        cb_p = torch.nn.Parameter(cb_opt.clone())
        sc_p = torch.nn.Parameter((scale_b * float(target_qmax)).clone())
        opt = torch.optim.Adam([cb_p, sc_p], lr=calib_lr)
        for _ in range(int(calib_steps)):
            opt.zero_grad()
            w_hat = cb_p[idx_2d] * sc_p.unsqueeze(-1)
            y_hat = A_f @ w_hat.t()
            loss = (y_hat - Y_ref).pow(2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            cb_final = cb_p.detach()
            cmax = float(cb_final.abs().amax().clamp_min(1e-6).item())
            cb_opt = cb_final / cmax
            scale_b = (sc_p.detach() * cmax) / float(target_qmax)

    with torch.no_grad():
        nib8 = idx_flat.view(-1, 8)
        packed = torch.zeros((nib8.shape[0],), device=dev, dtype=torch.int64)
        for slot in range(8):
            packed |= (nib8[:, slot] & 0xF) << (slot * 4)
        w_pack_u32 = packed.to(torch.int32).contiguous()
        codebook_scaled = (cb_opt * float(target_qmax)).to(torch.float32).contiguous()
        scale_b = scale_b.to(torch.float32).contiguous()

    return w_pack_u32, codebook_scaled, scale_b


def _quantize_weight_rowwise(
    W: torch.Tensor,
    dtype: str,
    *,
    A_cal: Optional[torch.Tensor] = None,
    calib_steps: int = 0,
    calib_lr: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rowwise quantize `[N, K]` weight into `(W_q, ScaleB)` with optional host STE scale calibration."""
    if dtype == "f8e4m3":
        qmax, tdt = 448.0, torch.float8_e4m3fn
    elif dtype == "f8e5m2":
        qmax, tdt = 57344.0, torch.float8_e5m2
    elif dtype == "i8":
        qmax, tdt = 127.0, torch.int8
    else:
        raise ValueError(f"Unsupported quantized weight dtype {dtype!r}")

    wf = W.detach().float()
    sc = wf.abs().amax(dim=-1).clamp_min(1e-6) / qmax

    if A_cal is not None and calib_steps > 0:
        A_f = A_cal.detach().float()
        if A_f.shape[0] > 256:
            A_f = A_f[:256]
        with torch.no_grad():
            Y_ref = A_f @ wf.t()
        sc_p = torch.nn.Parameter(sc.clone())
        opt = torch.optim.Adam([sc_p], lr=calib_lr)
        for _ in range(int(calib_steps)):
            opt.zero_grad()
            s_pos = sc_p.abs().clamp_min(1e-6)
            scaled = (wf / s_pos.unsqueeze(-1)).clamp(-qmax, qmax)
            # Straight-Through Estimator (STE) for quantized reconstruction
            q_hard = scaled.round() if dtype == "i8" else scaled.to(tdt).float()
            q_ste = scaled + (q_hard - scaled).detach()
            w_hat = q_ste * s_pos.unsqueeze(-1)
            loss = (A_f @ w_hat.t() - Y_ref).pow(2).mean()
            loss.backward()
            opt.step()
        sc = sc_p.detach().abs().clamp_min(1e-6)

    with torch.no_grad():
        scaled = (wf / sc.unsqueeze(-1)).clamp(-qmax, qmax)
        wq = (scaled.round() if dtype == "i8" else scaled).to(tdt).contiguous()
    return wq, sc.to(torch.float32).contiguous()


def _quantize_weight_blockwise(
    W: torch.Tensor,
    dtype: str,
    block_k: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """1xBK blockwise quantize `[N, K]` weight into `(W_q [N, K], ScaleB [N, K // block_k])`."""
    N, K = int(W.shape[0]), int(W.shape[1])
    if K % block_k != 0:
        raise ValueError(f"block_k={block_k} must divide K={K}")
    if dtype == "f8e4m3":
        qmax, tdt = 448.0, torch.float8_e4m3fn
    elif dtype == "f8e5m2":
        qmax, tdt = 57344.0, torch.float8_e5m2
    elif dtype == "i8":
        qmax, tdt = 127.0, torch.int8
    else:
        raise ValueError(f"Unsupported block-quantized dtype {dtype!r}")

    kb = K // block_k
    with torch.no_grad():
        wb = W.detach().float().view(N, kb, block_k)
        sb = wb.abs().amax(dim=-1).clamp_min(1e-6) / qmax  # [N, kb]
        scaled = (wb / sb.unsqueeze(-1)).clamp(-qmax, qmax)
        wq = (scaled.round() if dtype == "i8" else scaled).to(tdt).reshape(N, K).contiguous()
    return wq, sb.to(torch.float32).contiguous()


def make_cubeans_prepare_hook(
    W: torch.Tensor,
    *,
    A_cal: Optional[torch.Tensor] = None,
    calib_steps: int = 0,
    calib_lr: float = 2e-2,
    extra_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[
    Dict[str, Callable[[Optional[Any], Dict[str, int]], Any]],
    Callable[[Any, Any, Dict[str, int]], Any],
]:
    """Build `(custom_inits, prepare_hook)` for `bean_cbean.prepare_capsule_state(...)`.

    Keeps ALL ML-domain preparation (Wanda 2:4 pruning + ordered metadata packing,
    activation-weighted SVD low-rank initialization, FP8/INT8 row & 1xBK block quantization,
    4-bit `u32` LUT packing, and `argmin_P` STE calibration) cleanly inside CuBeans's host
    hook, strictly outside Bean's Lean 4 TCB.
    """
    from cubeans.nn.sparse import pack_sp24_weight, prune_24_wanda
    from gemm.approx import _fit_asvd

    dev = W.device
    col_rms = (
        A_cal.detach().float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        if A_cal is not None and A_cal.ndim == 2 and int(A_cal.shape[1]) == int(W.shape[1])
        else None
    )
    extra = dict(extra_tensors or {})

    # Lazily populated caches shared across paired state_sig params (e.g. W_nz/W_meta/ScaleW)
    memo: Dict[str, Any] = {}

    def _get_w4(qmax: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = f"w4_{qmax}"
        if key not in memo:
            memo[key] = pack_w4_lut_u32(W, target_qmax=qmax, A_cal=A_cal, calib_steps=calib_steps, calib_lr=calib_lr)
        return memo[key]

    def _get_sp24(dt: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = f"sp24_{dt}"
        if key not in memo:
            memo[key] = pack_sp24_weight(W, col_rms, dtype=dt)
        return memo[key]

    def _get_rowq(dt: str) -> Tuple[torch.Tensor, torch.Tensor]:
        key = f"rowq_{dt}"
        if key not in memo:
            memo[key] = _quantize_weight_rowwise(W, dt, A_cal=A_cal, calib_steps=calib_steps, calib_lr=calib_lr)
        return memo[key]

    def _get_blkq(dt: str, blk: int) -> Tuple[torch.Tensor, torch.Tensor]:
        key = f"blkq_{dt}_{blk}"
        if key not in memo:
            memo[key] = _quantize_weight_blockwise(W, dt, block_k=blk)
        return memo[key]

    def _get_svd(rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
        key = f"svd_{rank}"
        if key not in memo:
            A_ref = A_cal if A_cal is not None else torch.randn((min(256, max(16, int(W.shape[1]))), int(W.shape[1])), device=dev, dtype=W.dtype)
            memo[key] = _fit_asvd(A_ref, W, rank)
        return memo[key]

    def _prepare_hook(capsule: Any, state: Any, dims: Dict[str, int]) -> Any:
        for sp in capsule.state_sig:
            role = str(sp.init_meta.get("cubeans_init", ""))
            if sp.name in extra:
                state.state_tensors[sp.name] = extra[sp.name].to(device=dev).contiguous()
                continue
            if role == "w4_pack":
                qmax = float(sp.init_meta.get("qmax", 448.0))
                wp, cb, sb = _get_w4(qmax)
                state.state_tensors[sp.name] = wp
            elif role == "w4_codebook":
                qmax = float(sp.init_meta.get("qmax", 448.0))
                _, cb, _ = _get_w4(qmax)
                state.state_tensors[sp.name] = cb
            elif role == "w4_scale":
                qmax = float(sp.init_meta.get("qmax", 448.0))
                _, _, sb = _get_w4(qmax)
                state.state_tensors[sp.name] = sb
            elif role == "sp24_nz":
                dt = str(sp.init_meta.get("sp24_dtype", sp.dtype))
                w_nz, _, _ = _get_sp24(dt)
                state.state_tensors[sp.name] = w_nz
            elif role == "sp24_meta":
                dt = str(sp.init_meta.get("sp24_dtype", "bf16"))
                _, w_meta, _ = _get_sp24(dt)
                state.state_tensors[sp.name] = w_meta
            elif role == "sp24_scale":
                dt = str(sp.init_meta.get("sp24_dtype", "bf16"))
                _, _, w_sc = _get_sp24(dt)
                state.state_tensors[sp.name] = w_sc
            elif role == "sp24_dense_pruned":
                state.state_tensors[sp.name] = prune_24_wanda(W, col_rms).to(
                    dtype=torch.float16 if sp.dtype == "f16" else torch.bfloat16
                ).contiguous()
            elif role == "row_quant_w":
                wq, _ = _get_rowq(sp.dtype)
                state.state_tensors[sp.name] = wq
            elif role == "row_quant_scale":
                dt = str(sp.init_meta.get("quant_dtype", "f8e4m3"))
                _, sc = _get_rowq(dt)
                state.state_tensors[sp.name] = sc
            elif role == "blk_quant_w":
                blk = int(sp.init_meta.get("block_k", 64))
                wq, _ = _get_blkq(sp.dtype, blk)
                state.state_tensors[sp.name] = wq
            elif role == "blk_quant_scale":
                dt = str(sp.init_meta.get("quant_dtype", "i8"))
                blk = int(sp.init_meta.get("block_k", 64))
                _, sb = _get_blkq(dt, blk)
                state.state_tensors[sp.name] = sb
            elif role == "svd_v":
                r = int(sp.init_meta.get("rank", dims.get("R", 64)))
                V, _ = _get_svd(r)
                state.state_tensors[sp.name] = V
            elif role == "svd_u":
                r = int(sp.init_meta.get("rank", dims.get("R", 64)))
                _, U = _get_svd(r)
                state.state_tensors[sp.name] = U
            elif role == "bwd_transpose":
                state.state_tensors[sp.name] = W.detach().t().to(torch.bfloat16).contiguous()
        state.meta["cubeans_prepared"] = True
        state.meta["calib_steps"] = int(calib_steps)
        state.outside_lean_tcb = True
        return state

    # Provide placeholder custom_inits for any `init_kind="custom"` state params; `_prepare_hook` populates exact tensors
    custom_inits: Dict[str, Callable[[Optional[Any], Dict[str, int]], Any]] = {}
    for k, v in extra.items():
        custom_inits[k] = lambda _src, _dims, _v=v: _v
    return custom_inits, _prepare_hook


def prepare_gemm_capsule_state(
    capsule: Any,
    W: torch.Tensor,
    *,
    A_cal: Optional[torch.Tensor] = None,
    dims: Optional[Dict[str, int]] = None,
    calib_steps: int = 0,
    calib_lr: float = 2e-2,
    extra_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Any:
    """Prepare all `state_sig` and `mut_state` tensors for a `.cbean` GEMM capsule via Bean's `prepare_capsule_state`."""
    ensure_bean_on_path()
    from bean_cbean import prepare_capsule_state

    N, K = int(W.shape[0]), int(W.shape[1])
    eff_dims = dict(dims or {})
    eff_dims.setdefault("N", N)
    eff_dims.setdefault("K", K)
    eff_dims.setdefault("KH", K // 2)
    eff_dims.setdefault("KM", (K + 31) // 32)
    eff_dims.setdefault("CB", 16)
    eff_dims.setdefault("NW", (N * K) // 8 if (N * K) % 8 == 0 else max(1, (N * K) // 8))
    if A_cal is not None and A_cal.ndim == 2:
        eff_dims.setdefault("M", int(A_cal.shape[0]))

    custom_inits, hook = make_cubeans_prepare_hook(
        W, A_cal=A_cal, calib_steps=calib_steps, calib_lr=calib_lr, extra_tensors=extra_tensors
    )
    # Register safe zero-placeholder custom_inits for any `init_kind="custom"` param so `prepare_capsule_state`
    # validates every custom entry before delegating exact ML packing/calibration to `_prepare_hook`.
    for sp in capsule.state_sig:
        if sp.init_kind == "custom" and sp.name not in custom_inits:
            def _placeholder(_src, d_map, _sp=sp):
                shp = tuple(int(s) if str(s).isdigit() else int(d_map.get(str(s), 1)) for s in _sp.shape)
                return torch.zeros(shp, device=W.device, dtype=torch.float32)
            custom_inits[sp.name] = _placeholder

    return prepare_capsule_state(
        capsule,
        W,
        dims=eff_dims,
        custom_inits=custom_inits,
        prepare_hook=hook,
    )


@dataclass
class CBeanExportSummary:
    capsule_name: str
    cbean_path: str
    lean_verified: bool
    lean_tier: str
    lean_ms: float
    num_stages: int
    state_tensors: List[str]
    persistent_bytes: int
    scratch_bytes: int
    errors: List[str]

    @property
    def gbean3_path(self) -> str:
        """Backward-compatible alias for `cbean_path`."""
        return self.cbean_path


# Backward-compatible class alias
V3CapsuleExportSummary = CBeanExportSummary


def _make_gbean_v2_from_source(src: str) -> Any:
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_gbean import GBeanFile

    return GBeanFile.from_program_v2(parse_bean_source(src))


def _resolve_capsule_hw() -> Any:
    """Discover CUDA HardwareSpec for `.cbean` envelope checks, falling back to `sm_86` on CPU-only hosts."""
    ensure_bean_on_path()
    from bean_sched_ir import discover_hardware_spec

    hw = discover_hardware_spec()
    if getattr(hw, "max_smem_per_cta_bytes", 0) <= 0 or not str(getattr(hw, "arch", "")).startswith("sm_"):
        return discover_hardware_spec("sm_86")
    return hw


def build_gemm_cbean(
    genome: Any,
    shape: Tuple[int, int, int],
    *,
    name: str,
    kcache: Any = None,
    include_bwd_dag: bool = False,
) -> Any:
    """Translate an evolved `BeanProgramGenome` into a Bean v0.5.2 `CBeanCapsule` (`.cbean`).

    Preserves fixed external `io_sig` (`A: bf16[M, K] -> C: bf16[M, N]`), synthesizes
    evolvable mixed-dtype `state_sig`, multi-stage `fwd_dag` (single-stage fused global->SMEM
    operand views, native `contract_sp24`, fused multi-branch bulk+outlier CTAs, `.gbean v2`
    leaves + `cublaslt_gemm`/`cusparselt_matmul` externs), `CuTeLayout`s, and physically legal
    `ScheduleIR`.
    """
    ensure_bean_on_path()
    from bean_ast import Param
    from bean_cbean import (
        CBeanCapsule,
        CapsuleDagSpec,
        CapsuleIOSig,
        CapsuleStage,
        CapsuleStateParam,
        tile_control_noop,
        tile_control_smem,
    )
    from bean_emit_cute import CuteLayoutSpec
    from bean_mega_ir import MegaBuffer
    from bean_sched_ir import discover_hardware_spec, enumerate_physically_legal_schedules
    from cubeans.nn.sparse import build_bean_sp24_source
    from gemm.gp_bean import (
        _PREP_BEAN_SOURCES,
        synthesize_bean_stage_source,
        synthesize_fused_view_stage_source,
    )

    M, N, K = (int(shape[0]), int(shape[1]), int(shape[2]))
    hw = _resolve_capsule_hw()
    legal_gemm = enumerate_physically_legal_schedules(hw, "gemm", max_results=4)
    legal_ew = enumerate_physically_legal_schedules(hw, "elementwise", max_results=4)
    sir_gemm = legal_gemm[0] if legal_gemm else None
    sir_ew = legal_ew[0] if legal_ew else None

    io_sig = CapsuleIOSig(
        inputs=(Param("A", "bf16", ["M", "K"], is_output=False),),
        outputs=(Param("C", "bf16", ["M", "N"], is_output=True),),
    )

    state_params: List[CapsuleStateParam] = []
    stages: List[CapsuleStage] = []
    intermediates: List[MegaBuffer] = []

    br = genome.branches[0]
    st1 = br.stage1
    dt = st1.dtype
    static_a = (st1.quant_mode in ("static_tensor", "fused_view", "fused_block_scale", "fused_kfold")) and (
        dt in ("f8e4m3", "f8e5m2", "i8", "w4lut_f8", "w4lut_i8")
    )
    k_eff = K
    if br.k_transform != "identity" and br.k_frac < 0.99:
        k_eff = max(64, (int(K * br.k_frac) // 64) * 64)
        k_eff = min(k_eff, K)
    use_gather = k_eff < K
    k_sym = "KE" if use_gather else "K"
    if use_gather:
        state_params.append(
            CapsuleStateParam("Idx", "i32", ("KE",), init_kind="custom", init_meta={"cubeans_init": "k_gather_idx"})
        )

    # Case 1: Bit-packed 4-bit u32 (`bfe`) + 16-entry LUT codebook -> FP8/INT8 GEMM
    if dt in ("w4lut_f8", "w4lut_i8"):
        mm_dt = "f8e4m3" if dt == "w4lut_f8" else "i8"
        qmax = 448.0 if mm_dt == "f8e4m3" else 127.0
        lut_name = "gp_u32_bfe_1d_lut_f8" if mm_dt == "f8e4m3" else "gp_u32_bfe_1d_lut_i8"
        state_params.extend([
            CapsuleStateParam("W_pack", "u32", ("NW",), init_kind="custom", init_meta={"cubeans_init": "w4_pack", "bits": 4, "qmax": qmax}),
            CapsuleStateParam("Codebook", "f32", ("CB",), init_kind="custom", init_meta={"cubeans_init": "w4_codebook", "qmax": qmax}),
            CapsuleStateParam("ScaleB", "f32", ("N",), init_kind="ones", init_meta={"cubeans_init": "w4_scale", "qmax": qmax}),
        ])
        intermediates.append(MegaBuffer("W_deq", mm_dt, ("L",), kind="activation", owner="megakernel"))
        stages.append(
            CapsuleStage(
                stage_id="dequant_w4_lut",
                kind="gbean_v2",
                inputs={"W_pack": "W_pack", "Codebook": "Codebook"},
                outputs={"W_q": "W_deq"},
                gbean_v2=_make_gbean_v2_from_source(W4_LUT_BEAN_SOURCES[lut_name]),
                schedule_ir=sir_ew,
                cute_layouts=(CuteLayoutSpec("W_pack_1d", ((N * k_eff) // 8,), (1,), (N * k_eff) // 8),),
                control=tile_control_noop(),
                regs_per_thread_est=24,
            )
        )
        q_prep = (
            ("gp_gather_k_quant_f8" if mm_dt == "f8e4m3" else "gp_gather_k_quant_i8")
            if use_gather
            else ("gp_row_quant_f8" if mm_dt == "f8e4m3" else "gp_row_quant_i8")
        )
        intermediates.append(MegaBuffer("A_q", mm_dt, ("M", k_sym), kind="activation", owner="megakernel"))
        intermediates.append(MegaBuffer("ScaleA", "f32", ("M",), kind="activation", owner="megakernel"))
        q_in = {"X": "A", "Idx": "Idx"} if use_gather else {"X": "A"}
        stages.append(
            CapsuleStage(
                stage_id="quant_act",
                kind="gbean_v2",
                inputs=q_in,
                outputs={"Q": "A_q", "Scale": "ScaleA"},
                gbean_v2=_make_gbean_v2_from_source(_PREP_BEAN_SOURCES[q_prep]),
                schedule_ir=sir_ew,
                control=tile_control_noop(),
                regs_per_thread_est=32,
            )
        )
        mm_src = synthesize_bean_stage_source(f"cb_mm_{mm_dt}", mm_dt, with_scale=True, static_a_scale=False)
        stages.append(
            CapsuleStage(
                stage_id="gemm_tc",
                kind="gbean_v2" if st1.use_bean else "extern",
                inputs={"A": "A_q", "B": "W_deq", "ScaleA": "ScaleA", "ScaleB": "ScaleB"} if st1.use_bean else {"A": "A_q", "B": "W_deq"},
                outputs={"C": "C"},
                gbean_v2=_make_gbean_v2_from_source(mm_src) if st1.use_bean else None,
                schedule_ir=sir_gemm if st1.use_bean else None,
                extern_kind=None if st1.use_bean else "cublaslt_gemm",
                extern_desc={} if st1.use_bean else {"dtype": mm_dt, "transB": "T"},
                cute_layouts=(CuteLayoutSpec("A_q_2d", (M, k_eff), (k_eff, 1), M * k_eff),),
                control=tile_control_smem(32768) if st1.use_bean else tile_control_noop(),
                regs_per_thread_est=96 if st1.use_bean else 32,
            )
        )

    # Case 2: Bean v0.5.2 Single-Stage Fused Global->SMEM Operand Views (ZERO HBM round-trip!)
    elif dt in ("f8e4m3", "f8e5m2", "i8") and st1.use_bean and st1.quant_mode in ("fused_view", "fused_block_scale", "fused_kfold"):
        view_mode = (
            "block_scale"
            if st1.quant_mode == "fused_block_scale"
            else ("kfold" if st1.quant_mode == "fused_kfold" else "static")
        )
        blk_k = int(getattr(st1, "block_k", 64))
        if view_mode == "block_scale":
            state_params.extend([
                CapsuleStateParam("B_q", dt, ("N", "K"), init_kind="custom", init_meta={"cubeans_init": "blk_quant_w", "block_k": blk_k}),
                CapsuleStateParam("SA", "f32", ("M", "KB"), init_kind="ones", init_meta={"cubeans_init": "act_blk_scale", "block_k": blk_k}),
                CapsuleStateParam("SB", "f32", ("N", "KB"), init_kind="ones", init_meta={"cubeans_init": "blk_quant_scale", "quant_dtype": dt, "block_k": blk_k}),
            ])
            mm_src = synthesize_fused_view_stage_source(
                f"cb_fv_{dt}_blk", dt, view_mode="block_scale", block_k=blk_k, use_kgather=False
            )
            mm_in = {"A": "A", "B": "B_q", "SA": "SA", "SB": "SB"}
        else:
            b_k_sym = "K" if view_mode == "kfold" else k_sym
            state_params.extend([
                CapsuleStateParam("B_q", dt, ("N", b_k_sym), init_kind="custom", init_meta={"cubeans_init": "row_quant_w", "bits": 8}),
                CapsuleStateParam("ScaleB", "f32", ("N",), init_kind="ones", init_meta={"cubeans_init": "row_quant_scale", "quant_dtype": dt}),
            ])
            mm_src = synthesize_fused_view_stage_source(
                f"cb_fv_{dt}_{view_mode}",
                dt,
                view_mode=view_mode,
                use_kgather=bool(use_gather and view_mode != "kfold"),
            )
            mm_in = {"A": "A", "B": "B_q", "ScaleB": "ScaleB"}
            if use_gather and view_mode != "kfold":
                mm_in["Idx"] = "Idx"

        stages.append(
            CapsuleStage(
                stage_id="gemm_fused_view",
                kind="gbean_v2",
                inputs=mm_in,
                outputs={"C": "C"},
                gbean_v2=_make_gbean_v2_from_source(mm_src),
                schedule_ir=sir_gemm,
                cute_layouts=(CuteLayoutSpec("A_2d", (M, K), (K, 1), M * K),),
                control=tile_control_smem(32768),
                regs_per_thread_est=96,
            )
        )

    # Case 3: Dynamic-row or vendor cuBLASLt FP8 / INT8 stage
    elif dt in ("f8e4m3", "f8e5m2", "i8"):
        state_params.extend([
            CapsuleStateParam("B_q", dt, ("N", k_sym), init_kind="custom", init_meta={"cubeans_init": "row_quant_w", "bits": 8}),
            CapsuleStateParam("ScaleB", "f32", ("N",), init_kind="ones", init_meta={"cubeans_init": "row_quant_scale", "quant_dtype": dt}),
        ])
        is_f8 = dt in ("f8e4m3", "f8e5m2")
        if static_a:
            q_prep = (
                ("gp_gather_static_quant_f8" if is_f8 else "gp_gather_static_quant_i8")
                if use_gather
                else ("gp_static_quant_f8_1d" if is_f8 else "gp_static_quant_i8_1d")
            )
            intermediates.append(MegaBuffer("A_q", dt, ("M", k_sym), kind="activation", owner="megakernel"))
            q_in = {"X": "A", "Idx": "Idx"} if use_gather else {"X": "A"}
            stages.append(
                CapsuleStage(
                    stage_id="quant_act",
                    kind="gbean_v2",
                    inputs=q_in,
                    outputs={"Q": "A_q"},
                    gbean_v2=_make_gbean_v2_from_source(_PREP_BEAN_SOURCES[q_prep]),
                    schedule_ir=sir_ew,
                    control=tile_control_noop(),
                    regs_per_thread_est=24,
                )
            )
            mm_in = {"A": "A_q", "B": "B_q", "ScaleB": "ScaleB"} if st1.use_bean else {"A": "A_q", "B": "B_q"}
        else:
            q_prep = (
                ("gp_gather_k_quant_f8" if is_f8 else "gp_gather_k_quant_i8")
                if use_gather
                else ("gp_row_quant_f8" if is_f8 else "gp_row_quant_i8")
            )
            intermediates.append(MegaBuffer("A_q", dt, ("M", k_sym), kind="activation", owner="megakernel"))
            intermediates.append(MegaBuffer("ScaleA", "f32", ("M",), kind="activation", owner="megakernel"))
            q_in = {"X": "A", "Idx": "Idx"} if use_gather else {"X": "A"}
            stages.append(
                CapsuleStage(
                    stage_id="quant_act",
                    kind="gbean_v2",
                    inputs=q_in,
                    outputs={"Q": "A_q", "Scale": "ScaleA"},
                    gbean_v2=_make_gbean_v2_from_source(_PREP_BEAN_SOURCES[q_prep]),
                    schedule_ir=sir_ew,
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
            mm_in = {"A": "A_q", "B": "B_q", "ScaleA": "ScaleA", "ScaleB": "ScaleB"} if st1.use_bean else {"A": "A_q", "B": "B_q"}

        mm_src = synthesize_bean_stage_source(f"cb_mm_{dt}", dt, with_scale=True, static_a_scale=static_a)
        stages.append(
            CapsuleStage(
                stage_id="gemm_tc",
                kind="gbean_v2" if st1.use_bean else "extern",
                inputs=mm_in,
                outputs={"C": "C"},
                gbean_v2=_make_gbean_v2_from_source(mm_src) if st1.use_bean else None,
                schedule_ir=sir_gemm if st1.use_bean else None,
                extern_kind=None if st1.use_bean else "cublaslt_gemm",
                extern_desc={} if st1.use_bean else {"dtype": dt, "transB": "T"},
                cute_layouts=(CuteLayoutSpec("A_q_2d", (M, k_eff), (k_eff, 1), M * k_eff),),
                control=tile_control_smem(32768) if st1.use_bean else tile_control_noop(),
                regs_per_thread_est=96 if st1.use_bean else 32,
            )
        )

    # Case 4: Native Bean v0.5.2 `contract_sp24` (pure-Bean) OR `cusparselt_matmul` extern
    elif dt.startswith("sp24_"):
        base_dt = dt[len("sp24_"):]
        if st1.use_bean:
            state_params.extend([
                CapsuleStateParam("W_nz", base_dt, ("N", "KH"), init_kind="custom", init_meta={"cubeans_init": "sp24_nz", "sp24_dtype": base_dt}),
                CapsuleStateParam("W_meta", "u32", ("N", "KM"), init_kind="custom", init_meta={"cubeans_init": "sp24_meta", "sp24_dtype": base_dt}),
            ])
            uses_q = base_dt in ("i8", "f8e4m3", "f8e5m2")
            if uses_q:
                state_params.append(
                    CapsuleStateParam("ScaleW", "f32", ("N",), init_kind="ones", init_meta={"cubeans_init": "sp24_scale", "sp24_dtype": base_dt})
                )
            a_inp_name = "A"
            if uses_q:
                q_prep = "gp_static_quant_i8_1d" if base_dt == "i8" else "gp_static_quant_f8_1d"
                intermediates.append(MegaBuffer("A_q", base_dt, ("M", "K"), kind="activation", owner="megakernel"))
                q_src = _PREP_BEAN_SOURCES[q_prep]
                if base_dt == "f8e5m2":
                    q_src = q_src.replace("f8e4m3", "f8e5m2").replace("448.0", "57344.0").replace("f8_1d", "f8e5m2_1d")
                stages.append(
                    CapsuleStage(
                        stage_id="quant_act_sp24",
                        kind="gbean_v2",
                        inputs={"X": "A"},
                        outputs={"Q": "A_q"},
                        gbean_v2=_make_gbean_v2_from_source(q_src),
                        schedule_ir=sir_ew,
                        control=tile_control_noop(),
                        regs_per_thread_est=24,
                    )
                )
                a_inp_name = "A_q"
            sp_src = build_bean_sp24_source(f"cb_sp24_{base_dt}", base_dt, with_scale=uses_q, static_a_scale=True)
            sp_in = {"A": a_inp_name, "W_nz": "W_nz", "W_meta": "W_meta"}
            if uses_q:
                sp_in["ScaleW"] = "ScaleW"
            stages.append(
                CapsuleStage(
                    stage_id="gemm_sp24_bean",
                    kind="gbean_v2",
                    inputs=sp_in,
                    outputs={"C": "C"},
                    gbean_v2=_make_gbean_v2_from_source(sp_src),
                    schedule_ir=sir_gemm,
                    cute_layouts=(CuteLayoutSpec("W_nz_2d", (N, k_eff // 2), (k_eff // 2, 1), N * (k_eff // 2)),),
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                )
            )
        else:
            ext_dt = base_dt if base_dt in ("bf16", "f16", "f8e4m3", "i8") else "bf16"
            state_params.append(
                CapsuleStateParam(
                    "B_sp24", ext_dt, ("N", k_sym), init_kind="copy",
                    init_meta={"cubeans_init": "sp24_dense_pruned", "n": 2, "m": 4},
                )
            )
            stages.append(
                CapsuleStage(
                    stage_id="gemm_sp24",
                    kind="extern",
                    inputs={"A": "A", "B": "B_sp24"},
                    outputs={"C": "C"},
                    extern_kind="cusparselt_matmul",
                    extern_desc={"dtype": ext_dt, "transB": "T", "sparsity": "2:4"},
                    cute_layouts=(CuteLayoutSpec("B_sp24_2d", (N, k_eff), (k_eff, 1), N * k_eff),),
                    control=tile_control_noop(),
                    regs_per_thread_est=32,
                )
            )
    else:
        base_dt = "f16" if dt == "f16" else "bf16"
        state_params.append(CapsuleStateParam("B_w", base_dt, ("N", k_sym), init_kind="copy"))
        mm_src = synthesize_bean_stage_source(f"cb_mm_{base_dt}", base_dt, with_scale=True)
        stages.append(
            CapsuleStage(
                stage_id="gemm_flt",
                kind="gbean_v2" if st1.use_bean else "extern",
                inputs={"A": "A", "B": "B_w"},
                outputs={"C": "C"},
                gbean_v2=_make_gbean_v2_from_source(mm_src) if st1.use_bean else None,
                schedule_ir=sir_gemm if st1.use_bean else None,
                extern_kind=None if st1.use_bean else "cublaslt_gemm",
                extern_desc={} if st1.use_bean else {"dtype": base_dt, "transB": "T"},
                cute_layouts=(CuteLayoutSpec("A_2d", (M, k_eff), (k_eff, 1), M * k_eff),),
                control=tile_control_smem(32768) if st1.use_bean else tile_control_noop(),
                regs_per_thread_est=96 if st1.use_bean else 32,
            )
        )

    fwd_dag = CapsuleDagSpec(name=f"{name}_fwd", stages=tuple(stages), intermediates=tuple(intermediates))

    bwd_dag = None
    if include_bwd_dag:
        bwd_src = (
            f"bean {name}_bwd_da(dC: bf16[M, N], B_bwd: bf16[K, N]) -> (dA: bf16[M, K]) {{\n"
            f"  par m in 0..M {{\n"
            f"    par k in 0..K {{\n"
            f"      dA[m, k] := bf16(contract(dC[m, :], B_bwd[k, :]^T))\n"
            f"    }}\n"
            f"  }}\n"
            f"}}\n"
        )
        state_params.append(
            CapsuleStateParam("B_bwd", "bf16", ("K", "N"), init_kind="custom", init_meta={"cubeans_init": "bwd_transpose"})
        )
        bwd_dag = CapsuleDagSpec(
            name=f"{name}_bwd",
            stages=(
                CapsuleStage(
                    stage_id="bwd_da",
                    kind="gbean_v2",
                    inputs={"dC": "dC", "B_bwd": "B_bwd"},
                    outputs={"dA": "dA"},
                    gbean_v2=_make_gbean_v2_from_source(bwd_src),
                    schedule_ir=sir_gemm,
                    cute_layouts=(CuteLayoutSpec("dC_2d", (M, N), (N, 1), M * N),),
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                ),
            ),
            extra_io_inputs=(Param("dC", "bf16", ["M", "N"], is_output=False),),
            extra_io_outputs=(Param("dA", "bf16", ["M", "K"], is_output=True),),
        )

    return CBeanCapsule(
        name=name,
        io_sig=io_sig,
        state_sig=tuple(state_params),
        fwd_dag=fwd_dag,
        bwd_dag=bwd_dag,
        metadata={
            "source": "cubeans_gp_bean",
            "bean_version": "0.5.2",
            "program_name": genome.short_name(),
            "shape": [M, N, K],
            "k_eff": k_eff,
        },
    )


# Backward-compatible function alias
build_gemm_capsule_v3 = build_gemm_cbean


def export_and_verify_cbean(
    capsule: Any,
    out_path: Path,
    *,
    shape: Tuple[int, int, int],
    k_eff: Optional[int] = None,
    block_k: int = 64,
    verify_lean: bool = True,
    verify_hybrid_plan: bool = False,
) -> CBeanExportSummary:
    """Serialize a `CBeanCapsule` to `.cbean`, plan 256B arenas, and verify via `Bean.Verified.CBean`."""
    ensure_bean_on_path()
    from bean_cbean import format_cbean, parse_cbean_text, verify_cbean_strict
    from bean_sched_ir import discover_hardware_spec

    M, N, K = (int(shape[0]), int(shape[1]), int(shape[2]))
    ke = int(k_eff if k_eff is not None else K)
    dims = {
        "M": M,
        "N": N,
        "K": K,
        "KE": ke,
        "KH": ke // 2,
        "KM": max(1, (ke + 31) // 32),
        "KB": max(1, K // max(1, int(block_k))),
        "L": N * ke,
        "NW": max(1, (N * ke) // 8),
        "CB": 16,
    }

    txt = format_cbean(capsule)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    rt = parse_cbean_text(txt)
    arena = rt.plan_arenas(dims, direction="fwd")

    lean_ok = False
    lean_tier = "unchecked"
    lean_ms = 0.0
    errs: List[str] = []
    if verify_lean:
        hw = _resolve_capsule_hw()
        rep = verify_cbean_strict(
            rt,
            dims,
            hw=hw,
            verify_lean=True,
            verify_hybrid_plan=verify_hybrid_plan,
        )
        lean_ok = bool(rep.passed and rep.lean_verified)
        lean_tier = str(rep.cert_tier)
        lean_ms = round(float(rep.lean_elapsed_s or 0.0) * 1000.0, 1)
        errs = list(rep.errors)

    return CBeanExportSummary(
        capsule_name=capsule.name,
        cbean_path=str(out_path),
        lean_verified=lean_ok,
        lean_tier=lean_tier,
        lean_ms=lean_ms,
        num_stages=len(capsule.fwd_dag.stages),
        state_tensors=[sp.name for sp in capsule.state_sig],
        persistent_bytes=int(arena.persistent_total_bytes),
        scratch_bytes=int(arena.scratch_total_bytes),
        errors=errs,
    )


# Backward-compatible function alias
export_and_verify_capsule_v3 = export_and_verify_cbean
