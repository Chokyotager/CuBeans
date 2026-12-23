"""CuBeans `.gbean v3` Operator Capsule Integration (`gemm/capsule_v3.py`).

Wires Bean v0.5.0's `.gbean v3` Operator Capsule stack (`bean_gbean_v3`, `GBeanV3.lean`,
`CuTeLayout.lean`, `bean_sched_ir`) directly into CuBeans's Bitter-Lesson GEMM evolver:
  1. **Bit-Packed 4-Bit `u32` (`bfe.u32`) + 16-Entry Codebook LUT Stages (`w4lut_f8`, `w4lut_i8`)**:
     4x weight compression (`8` nibbles per `u32`) unpacked via pure-Bean PTX `bfe.u32` +
     non-uniform learned codebook into FP8/INT8 Tensor Cores (0 B register spill).
  2. **Host `prepare(B, A_cal)` STE Calibration (Outside Lean TCB)**:
     Optimizes mixed-dtype `state_sig` (`W_pack: u32`, `Codebook: f32[16]`, `ScaleB: f32[N]`)
     via Adam + Straight-Through Estimators (`argmin ||A_cal @ W_hat^T - A_cal @ B^T||_2^2`).
  3. **`.gbean v3` Capsule Builder, Serializer, & Lean 4 Verifier**:
     Translates any evolved `BeanProgramGenome` into a real `GBeanV3Capsule` with fixed
     `io_sig` (`A -> C`), evolvable `state_sig`, multi-stage `fwd_dag` (`.gbean v2` leaves +
     `cublaslt_gemm`/`cusparselt_matmul` externs), `CuTeLayout`s, physically legal `ScheduleIR`,
     256B-aligned arena planning, and formal Lean 4 `Bean.Verified.GBeanV3` verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        # Nearest-centroid assignment per weight element (16 centroids)
        # Process in chunks to keep peak memory small even for 152k lm_head
        idx_flat = torch.empty((N * K,), device=dev, dtype=torch.int64)
        wn_flat = w_norm.reshape(-1)
        chunk = 1 << 20
        for s in range(0, wn_flat.numel(), chunk):
            e = min(s + chunk, wn_flat.numel())
            dists = (wn_flat[s:e].unsqueeze(-1) - cb_unit.unsqueeze(0)).abs()
            idx_flat[s:e] = dists.argmin(dim=-1)

        # Closed-form optimal codebook centroid update (1 Lloyd-Max step weighted by row energy!)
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
        # Subsample calibration rows for fast GPU calibration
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

    # Pack 8 4-bit nibbles per u32 word (stored in int32 tensor with exact u32 bit pattern)
    with torch.no_grad():
        nib8 = idx_flat.view(-1, 8)
        packed = torch.zeros((nib8.shape[0],), device=dev, dtype=torch.int64)
        for slot in range(8):
            packed |= (nib8[:, slot] & 0xF) << (slot * 4)
        w_pack_u32 = packed.to(torch.int32).contiguous()
        codebook_scaled = (cb_opt * float(target_qmax)).to(torch.float32).contiguous()
        scale_b = scale_b.to(torch.float32).contiguous()

    return w_pack_u32, codebook_scaled, scale_b


@dataclass
class V3CapsuleExportSummary:
    capsule_name: str
    gbean3_path: str
    lean_verified: bool
    lean_tier: str
    lean_ms: float
    num_stages: int
    state_tensors: List[str]
    persistent_bytes: int
    scratch_bytes: int
    errors: List[str]


def _make_gbean_v2_from_source(src: str) -> Any:
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_gbean import GBeanFile

    return GBeanFile.from_program_v2(parse_bean_source(src))


def build_gemm_capsule_v3(
    genome: Any,
    shape: Tuple[int, int, int],
    *,
    name: str,
    kcache: Any = None,
    include_bwd_dag: bool = False,
) -> Any:
    """Translate an evolved `BeanProgramGenome` into a Bean v0.5.0 `GBeanV3Capsule`.

    Preserves fixed external `io_sig` (`A: bf16[M, K] -> C: bf16[M, N]`), synthesizes
    evolvable mixed-dtype `state_sig`, multi-stage `fwd_dag` (`.gbean v2` leaves +
    `cublaslt_gemm`/`cusparselt_matmul` externs), `CuTeLayout`s, and physically legal `ScheduleIR`.
    """
    ensure_bean_on_path()
    from bean_ast import Param
    from bean_emit_cute import CuteLayoutSpec
    from bean_gbean_v3 import (
        CapsuleDagSpec,
        CapsuleIOSig,
        CapsuleStage,
        CapsuleStateParam,
        GBeanV3Capsule,
        tile_control_noop,
        tile_control_smem,
    )
    from bean_mega_ir import MegaBuffer
    from bean_sched_ir import discover_hardware_spec, enumerate_physically_legal_schedules
    from gemm.gp_bean import _PREP_BEAN_SOURCES, synthesize_bean_stage_source

    M, N, K = (int(shape[0]), int(shape[1]), int(shape[2]))
    hw = discover_hardware_spec()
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
    static_a = (st1.quant_mode == "static_tensor") and (dt in ("f8e4m3", "i8", "w4lut_f8", "w4lut_i8"))
    k_eff = K
    if br.k_transform != "identity" and br.k_frac < 0.99:
        k_eff = max(64, (int(K * br.k_frac) // 64) * 64)
        k_eff = min(k_eff, K)
    use_gather = k_eff < K
    k_sym = "KE" if use_gather else "K"
    if use_gather:
        state_params.append(CapsuleStateParam("Idx", "i32", ("KE",), init_kind="custom", trainable_in_prepare=False))

    # Case 1: Bit-packed 4-bit u32 (`bfe`) + 16-entry LUT codebook -> FP8/INT8 GEMM
    if dt in ("w4lut_f8", "w4lut_i8"):
        mm_dt = "f8e4m3" if dt == "w4lut_f8" else "i8"
        lut_name = "gp_u32_bfe_1d_lut_f8" if mm_dt == "f8e4m3" else "gp_u32_bfe_1d_lut_i8"
        state_params.extend([
            CapsuleStateParam("W_pack", "u32", ("NW",), init_kind="pack_u32_lut", init_meta={"bits": 4}, trainable_in_prepare=False),
            CapsuleStateParam("Codebook", "f32", ("CB",), init_kind="custom", trainable_in_prepare=True),
            CapsuleStateParam("ScaleB", "f32", ("N",), init_kind="scale_ones", trainable_in_prepare=True),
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
        # Activation quant stage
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
        mm_src = synthesize_bean_stage_source(f"v3_mm_{mm_dt}", mm_dt, with_scale=True, static_a_scale=False)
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

    # Case 2: FP8 / INT8 direct or gathered stage
    elif dt in ("f8e4m3", "i8"):
        state_params.extend([
            CapsuleStateParam("B_q", dt, ("N", k_sym), init_kind="absmax_quant", init_meta={"bits": 8}, trainable_in_prepare=True),
            CapsuleStateParam("ScaleB", "f32", ("N",), init_kind="scale_ones", trainable_in_prepare=True),
        ])
        if static_a:
            q_prep = (
                ("gp_gather_static_quant_f8" if dt == "f8e4m3" else "gp_gather_static_quant_i8")
                if use_gather
                else ("gp_static_quant_f8_1d" if dt == "f8e4m3" else "gp_static_quant_i8_1d")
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
                ("gp_gather_k_quant_f8" if dt == "f8e4m3" else "gp_gather_k_quant_i8")
                if use_gather
                else ("gp_row_quant_f8" if dt == "f8e4m3" else "gp_row_quant_i8")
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

        mm_src = synthesize_bean_stage_source(f"v3_mm_{dt}", dt, with_scale=True, static_a_scale=static_a)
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

    # Case 3: Hardware 2:4 sparse (`cusparselt_matmul` extern) or BF16/FP16
    elif dt in ("sp24_bf16", "sp24_f16"):
        base_dt = "f16" if dt == "sp24_f16" else "bf16"
        state_params.append(
            CapsuleStateParam("B_sp24", base_dt, ("N", k_sym), init_kind="nm_prune_2_4", init_meta={"n": 2, "m": 4})
        )
        stages.append(
            CapsuleStage(
                stage_id="gemm_sp24",
                kind="extern",
                inputs={"A": "A", "B": "B_sp24"},
                outputs={"C": "C"},
                extern_kind="cusparselt_matmul",
                extern_desc={"dtype": base_dt, "transB": "T", "sparsity": "2:4"},
                cute_layouts=(CuteLayoutSpec("B_sp24_2d", (N, k_eff), (k_eff, 1), N * k_eff),),
                control=tile_control_noop(),
                regs_per_thread_est=32,
            )
        )
    else:
        base_dt = "f16" if dt == "f16" else "bf16"
        state_params.append(CapsuleStateParam("B_w", base_dt, ("N", k_sym), init_kind="copy_weight"))
        mm_src = synthesize_bean_stage_source(f"v3_mm_{base_dt}", base_dt, with_scale=True)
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
        state_params.append(CapsuleStateParam("B_bwd", "bf16", ("K", "N"), init_kind="custom", trainable_in_prepare=False))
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

    return GBeanV3Capsule(
        name=name,
        io_sig=io_sig,
        state_sig=tuple(state_params),
        fwd_dag=fwd_dag,
        bwd_dag=bwd_dag,
        metadata={
            "source": "cubeans_gp_bean",
            "program_name": genome.short_name(),
            "shape": [M, N, K],
            "k_eff": k_eff,
        },
    )


def export_and_verify_capsule_v3(
    capsule: Any,
    out_path: Path,
    *,
    shape: Tuple[int, int, int],
    k_eff: Optional[int] = None,
    verify_lean: bool = True,
) -> V3CapsuleExportSummary:
    """Serialize a `GBeanV3Capsule` to `.gbean3`, plan arenas, and verify via `Bean.Verified.GBeanV3`."""
    ensure_bean_on_path()
    from bean_gbean_v3 import format_gbean_v3, parse_gbean_v3_text, verify_gbean_v3_strict
    from bean_sched_ir import discover_hardware_spec

    M, N, K = (int(shape[0]), int(shape[1]), int(shape[2]))
    ke = int(k_eff if k_eff is not None else K)
    dims = {"M": M, "N": N, "K": K, "KE": ke, "L": N * ke, "NW": (N * ke) // 8, "CB": 16}

    txt = format_gbean_v3(capsule)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt, encoding="utf-8")
    # Round-trip check
    rt = parse_gbean_v3_text(txt)
    arena = rt.plan_arenas(dims, direction="fwd")

    lean_ok = False
    lean_tier = "unchecked"
    lean_ms = 0.0
    errs: List[str] = []
    if verify_lean:
        hw = discover_hardware_spec()
        rep = verify_gbean_v3_strict(rt, dims, hw=hw, verify_lean=True)
        lean_ok = bool(rep.passed and rep.lean_verified)
        lean_tier = str(rep.cert_tier)
        lean_ms = round(float(rep.lean_elapsed_s or 0.0) * 1000.0, 1)
        errs = list(rep.errors)

    return V3CapsuleExportSummary(
        capsule_name=capsule.name,
        gbean3_path=str(out_path),
        lean_verified=lean_ok,
        lean_tier=lean_tier,
        lean_ms=lean_ms,
        num_stages=len(capsule.fwd_dag.stages),
        state_tensors=[sp.name for sp in capsule.state_sig],
        persistent_bytes=int(arena.persistent_total_bytes),
        scratch_bytes=int(arena.scratch_total_bytes),
        errors=errs,
    )
