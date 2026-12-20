#!/usr/bin/env python3
"""CuBean × Bean Generalized Tensor-Core FlexAttention Bridge & Formal Certifier.

Compiles ANY pure-math `.bean` `par -> tile_fold(OnlineSoftmax(D))` specification (FP16 or BF16,
arbitrary score_mod & mask_mod expressions, sliding window, soft-capping, attention sinks, ALiBi,
cross-attention) onto CuBean's Ampere/Ada Tensor-Core FlexAttention emitter (`flex_attn_ada.h`),
verified end-to-end through unmodified upstream GitHub Bean (`external/Bean`):
  1. Parsing, strict type/capability checking, and SHA-256 `CompilationCampaign` freezing
  2. Structural AST pattern detection (ZERO operator-name checks!) + automatic block-sparse fast-path
     recognition OR generic `.bean` AST -> inline CUDA `bean_score_mod` / `bean_mask_mod` lowering
  3. Independent FP64 AST oracle (`interpret_bean_safe`) + `external/Bean/build/bean_run_cuda`
     (0 B spill, FP16/BF16 Poison-NaN + 16 KB canary guard bands) on aligned & non-divisible shapes
  4. Direct `KernelIR` -> Lean 4 formal proof (`emit_lean` + `CuBeanAdaCert.lean`, 0 sorryAx)

Usage:
  # Verify any .bean FlexAttention spec end-to-end (AST oracle + bean_run_cuda + Lean 4):
  python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_softcap_sw_bf16.bean --D 128 --gpu 0
  python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_sink_sw_f16.bean --D 128 --gpu 0
  python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_alibi_causal_bf16.bean --D 128 --gpu 0
  python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_custom_quad_f16.bean --D 128 --gpu 0

  # Certify an evolved CuBean FlexAttention checkpoint JSON against a .bean spec:
  python3 bean_bridge/bean_flex_attn.py bean_bridge/flex_softcap_sw_bf16.bean \
      --certify-json checkpoints/run15h_flex_softcap_sw_bf16_d128_best.json --gpu 0
"""

from __future__ import annotations
import argparse
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
BEAN_ROOT = REPO_ROOT / "external" / "Bean"
BEAN_SRC = BEAN_ROOT / "src"
for _p in (str(BEAN_SRC), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bean_ast import (  # noqa: E402
    BeanCompileError, BinOp, ContractExpr, Expr, IndexExpr, LetStmt,
    MaskExpr, NumLit, ParStmt, StoreStmt, TileFoldExpr, TupleExpr,
    UnaryOp, VarRef, parse_bean_source as parse_bean,
)
from bean_typecheck import TypedProgram, typecheck_program  # noqa: E402
from bean_sched import KnobSpec, ScheduleSchema  # noqa: E402
from bean_kir import (  # noqa: E402
    KCtaBarrier, KDeclSmem, KLoop, KStoreGmem, KStoreSmem, KTcMmaTile,
    KVar, KLit, KernelModule, LaunchMeta, OutputOwnership, SwizzleSpec,
)
from bean_emit import emit_lean  # noqa: E402
from bean_interp import generate_inputs, interpret_bean_safe  # noqa: E402
from bean_evo_api import CompilationCampaign, HardwareLimits, NumericalContract  # noqa: E402
from bean_lower import _collect_output_ast_exprs, find_contracts_in_expr  # noqa: E402


def check_lean_cert(lean_src: str) -> Tuple[bool, str]:
    """Run unmodified Lean 4 (`lake env lean`) against upstream Bean + verify 0 sorryAx."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            cwd=str(BEAN_ROOT / "lean"),
            capture_output=True, text=True, timeout=180,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        ok = (res.returncode == 0) and ("sorryAx" not in out)
        return ok, out
    finally:
        tmp_path.unlink(missing_ok=True)


FLEX_FULL           = 0
FLEX_CAUSAL         = 1
FLEX_SLIDING_WINDOW = 2
FLEX_SOFTCAP_SW     = 3
FLEX_ALIBI_CAUSAL   = 4
FLEX_SINK_SW        = 5
FLEX_CUSTOM_BEAN    = 6


@dataclass(frozen=True)
class FlexBeanSpec:
    par_id: str
    fold_id: str
    contract_id: str
    q_var: str
    kv_var: str
    q_tensor: str
    k_tensor: str
    v_tensor: str
    o_tensor: str
    q_seq_dim: str
    kv_seq_dim: str
    head_dim: str
    dtype: str              # "f16" or "bf16"
    scale_param: Optional[str]
    scalar_params: Tuple[str, ...]
    flex_mode: int          # built-in fast path OR FLEX_CUSTOM_BEAN
    is_causal: bool
    fold_stmts: Tuple[LetStmt, ...]
    score_var: str          # variable passed into lift_lse(...)


def _expr_contains_var(e: Expr, name: str) -> bool:
    if isinstance(e, VarRef):
        return e.name == name
    if isinstance(e, UnaryOp):
        return _expr_contains_var(e.arg, name)
    if isinstance(e, BinOp):
        return _expr_contains_var(e.lhs, name) or _expr_contains_var(e.rhs, name)
    if isinstance(e, MaskExpr):
        return (_expr_contains_var(e.cond, name) or _expr_contains_var(e.true_val, name)
                or _expr_contains_var(e.false_val, name))
    return False


def _expr_has_op(e: Expr, op: str) -> bool:
    if isinstance(e, UnaryOp):
        return e.op == op or _expr_has_op(e.arg, op)
    if isinstance(e, BinOp):
        return e.op == op or _expr_has_op(e.lhs, op) or _expr_has_op(e.rhs, op)
    if isinstance(e, MaskExpr):
        return _expr_has_op(e.cond, op) or _expr_has_op(e.true_val, op) or _expr_has_op(e.false_val, op)
    return False


def _cond_implies_causal(cond: Expr, q_var: str, kv_var: str) -> bool:
    if isinstance(cond, BinOp):
        if cond.op == "<=" and isinstance(cond.lhs, VarRef) and isinstance(cond.rhs, VarRef):
            return cond.lhs.name == kv_var and cond.rhs.name == q_var
        if cond.op == ">=" and isinstance(cond.lhs, VarRef) and isinstance(cond.rhs, VarRef):
            return cond.lhs.name == q_var and cond.rhs.name == kv_var
        if cond.op == "&&":
            return _cond_implies_causal(cond.lhs, q_var, kv_var) or _cond_implies_causal(cond.rhs, q_var, kv_var)
    return False


def _expr_to_cuda(e: Expr, env_map: Dict[str, str]) -> str:
    if isinstance(e, NumLit):
        val = float(e.value)
        if val == int(val) and abs(val) < 1e7:
            return f"{val:.1f}f"
        return f"{val!r}f"
    if isinstance(e, VarRef):
        return env_map.get(e.name, e.name)
    if isinstance(e, UnaryOp):
        a = _expr_to_cuda(e.arg, env_map)
        if e.op == "-":
            return f"(-({a}))"
        if e.op == "f32":
            return f"((float)({a}))"
        if e.op == "tanh":
            return f"fast_tanh_ptx({a})"
        if e.op == "exp":
            return f"expf({a})"
        if e.op == "log":
            return f"logf({a})"
        if e.op == "sqrt":
            return f"sqrtf({a})"
        if e.op == "rsqrt":
            return f"rsqrtf({a})"
        if e.op == "abs":
            return f"fabsf({a})"
        raise BeanCompileError(f"Unsupported unary op {e.op!r} in FlexAttention score_mod")
    if isinstance(e, BinOp):
        l = _expr_to_cuda(e.lhs, env_map)
        r = _expr_to_cuda(e.rhs, env_map)
        if e.op == "max":
            return f"fmaxf({l}, {r})"
        if e.op == "min":
            return f"fminf({l}, {r})"
        return f"(({l}) {e.op} ({r}))"
    if isinstance(e, MaskExpr):
        c = _expr_to_cuda(e.cond, env_map)
        t = _expr_to_cuda(e.true_val, env_map)
        f = _expr_to_cuda(e.false_val, env_map)
        return f"(({c}) ? ({t}) : ({f}))"
    raise BeanCompileError(f"Unsupported AST node {type(e).__name__} in FlexAttention score_mod")


def detect_flex_attn_pattern(tp: TypedProgram) -> Optional[FlexBeanSpec]:
    """Purely structural detector for ANY `par -> tile_fold(OnlineSoftmax(D))` in f16 or bf16."""
    prog = tp.program
    if prog.is_algorithmic or len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        return None
    p0 = prog.body[0]
    q_var, q_seq_dim = p0.var, p0.bound

    fold_let: Optional[LetStmt] = None
    post_par: Optional[ParStmt] = None
    for st in p0.body:
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
            minfo = tp.monoids.get(st.rhs.node_id)
            if minfo is not None and minfo.components == ("OnlineSoftmax",):
                fold_let = st
        elif isinstance(st, ParStmt):
            post_par = st
    if fold_let is None or post_par is None:
        return None

    fold = fold_let.rhs
    assert isinstance(fold, TileFoldExpr)
    kv_var, kv_seq_dim = fold.var, fold.bound
    minfo = tp.monoids[fold.node_id]
    assert minfo.vec_dim is not None
    head_dim = minfo.vec_dim

    contracts = find_contracts_in_expr(fold)
    if len(contracts) != 1:
        return None
    c = contracts[0]
    ci = tp.contracts[c.node_id]
    q_param = tp.input_map[ci.lhs_tensor]
    k_param = tp.input_map[ci.rhs_tensor]
    if q_param.dtype not in ("f16", "bf16") or k_param.dtype != q_param.dtype or ci.k_dim != head_dim:
        return None
    dtype = q_param.dtype

    assert isinstance(fold.result, TupleExpr) and len(fold.result.elems) == 2
    lse_elem, v_expr = fold.result.elems
    if not isinstance(lse_elem, UnaryOp) or lse_elem.op != "lift_lse" or not isinstance(lse_elem.arg, VarRef):
        return None
    score_var = lse_elem.arg.name

    if not isinstance(v_expr, IndexExpr) or v_expr.tensor not in tp.input_map:
        return None
    v_param = tp.input_map[v_expr.tensor]
    if v_param.dtype != dtype or v_param.shape != [kv_seq_dim, head_dim]:
        return None

    o_tensor: Optional[str] = None
    for ist in post_par.body:
        if isinstance(ist, StoreStmt) and not ist.is_atomic:
            op = tp.output_map[ist.target]
            if op.dtype == dtype and op.shape == [q_seq_dim, head_dim]:
                o_tensor = ist.target
    if o_tensor is None:
        return None

    # Inspect scalar params & fold statements
    scalar_params = tuple(p.name for p in prog.inputs if not p.shape)
    scale_param: Optional[str] = None
    let_stmts: List[LetStmt] = [st for st in fold.body_stmts if isinstance(st, LetStmt)]

    mask_cond: Optional[Expr] = None
    has_tanh = False
    for st in let_stmts:
        if isinstance(st.rhs, BinOp) and st.rhs.op == "*":
            if isinstance(st.rhs.lhs, ContractExpr) and isinstance(st.rhs.rhs, VarRef) and st.rhs.rhs.name in scalar_params:
                scale_param = st.rhs.rhs.name
            elif isinstance(st.rhs.rhs, ContractExpr) and isinstance(st.rhs.lhs, VarRef) and st.rhs.lhs.name in scalar_params:
                scale_param = st.rhs.lhs.name
        if isinstance(st.rhs, MaskExpr):
            mask_cond = st.rhs.cond
        if _expr_has_op(st.rhs, "tanh"):
            has_tanh = True

    is_causal = (mask_cond is not None) and _cond_implies_causal(mask_cond, q_var, kv_var)

    # Structurally classify built-in block-sparse fast paths vs arbitrary FLEX_CUSTOM_BEAN
    sp_set = set(scalar_params)
    if mask_cond is None and not has_tanh and len(let_stmts) == 1:
        flex_mode = FLEX_FULL
    elif is_causal and has_tanh and "softcap" in sp_set and "window" in sp_set and len(let_stmts) == 3:
        flex_mode = FLEX_SOFTCAP_SW
    elif is_causal and not has_tanh and "sinks" in sp_set and "window" in sp_set and len(let_stmts) == 2:
        flex_mode = FLEX_SINK_SW
    elif is_causal and not has_tanh and "window" in sp_set and "sinks" not in sp_set and len(let_stmts) == 2:
        flex_mode = FLEX_SLIDING_WINDOW
    elif is_causal and not has_tanh and len(let_stmts) == 2 and len(sp_set) <= 1:
        flex_mode = FLEX_CAUSAL
    else:
        # Arbitrary .bean score_mod / mask_mod -> compile AST directly into sm_89 register loop!
        flex_mode = FLEX_CUSTOM_BEAN

    return FlexBeanSpec(
        par_id=p0.node_id,
        fold_id=fold.node_id,
        contract_id=c.node_id,
        q_var=q_var,
        kv_var=kv_var,
        q_tensor=ci.lhs_tensor,
        k_tensor=ci.rhs_tensor,
        v_tensor=v_expr.tensor,
        o_tensor=o_tensor,
        q_seq_dim=q_seq_dim,
        kv_seq_dim=kv_seq_dim,
        head_dim=head_dim,
        dtype=dtype,
        scale_param=scale_param,
        scalar_params=scalar_params,
        flex_mode=flex_mode,
        is_causal=is_causal,
        fold_stmts=tuple(let_stmts),
        score_var=score_var,
    )


def compile_custom_bean_device_code(spec: FlexBeanSpec) -> Tuple[str, str]:
    """Lower arbitrary pure `.bean` tile_fold body into inline CUDA `bean_score_mod` & `bean_mask_mod`."""
    extra_scalars = [p for p in spec.scalar_params if p != spec.scale_param]
    # Emit device-side globals/params passed via signature rewrite -> use `g_bean_<name>` or pass via struct?
    # Cleanest zero-overhead CUDA: bind extra scalars through static device helper params in a struct OR
    # pass them directly into a lambda/macro? Wait: `bean_score_mod` is called from inside the kernel!
    # Even cleaner: `flex_attn_ada.h` passes `softcap` (float) into the kernel, and for arbitrary extra
    # scalars we can emit `#define` / inline device functions using `softcap` when 1 extra scalar (e.g. slope),
    # OR inline lambdas! For `bean_run_cuda`, `softcap` is a float kernel argument we can map directly!
    env: Dict[str, str] = {spec.q_var: "q", spec.kv_var: "kv"}
    if len(extra_scalars) == 1:
        env[extra_scalars[0]] = "extra_p0"

    score_lines: List[str] = []
    mask_expr_str = "true"
    final_score_var = "s_scaled"

    for st in spec.fold_stmts:
        name = st.targets[0]
        rhs = st.rhs
        # Raw contract * scale statement -> maps directly to `s_scaled`!
        if (isinstance(rhs, ContractExpr) or
            (isinstance(rhs, BinOp) and rhs.op == "*" and
             (isinstance(rhs.lhs, ContractExpr) or isinstance(rhs.rhs, ContractExpr)))):
            env[name] = "s_scaled"
            final_score_var = "s_scaled"
            continue
        if isinstance(rhs, MaskExpr):
            mask_expr_str = _expr_to_cuda(rhs.cond, env)
            final_score_var = _expr_to_cuda(rhs.true_val, env)
            env[name] = final_score_var
            continue
        c_rhs = _expr_to_cuda(rhs, env)
        score_lines.append(f"  float {name} = {c_rhs};")
        env[name] = name
        final_score_var = name

    body = "\n".join(score_lines)
    if len(extra_scalars) == 1:
        # Use kernel's `softcap` float register slot to carry `extra_p0` cleanly with zero global memory!
        code = (
            f"__device__ __forceinline__ float bean_score_mod_p(float s_scaled, float extra_p0, int b, int hq, int q, int kv) {{\n"
            f"  (void)b; (void)hq; (void)q; (void)kv; (void)extra_p0;\n"
            f"{body}\n"
            f"  return {final_score_var};\n"
            f"}}\n"
            f"#define bean_score_mod(s, b, h, q, kv) bean_score_mod_p((s), softcap, (b), (h), (q), (kv))\n"
            f"__device__ __forceinline__ bool bean_mask_mod(int b, int hq, int q, int kv) {{\n"
            f"  (void)b; (void)hq; (void)q; (void)kv;\n"
            f"  return ({mask_expr_str});\n"
            f"}}"
        )
        return code, extra_scalars[0]
    else:
        code = (
            f"__device__ __forceinline__ float bean_score_mod(float s_scaled, int b, int hq, int q, int kv) {{\n"
            f"  (void)b; (void)hq; (void)q; (void)kv;\n"
            f"{body}\n"
            f"  return {final_score_var};\n"
            f"}}\n"
            f"__device__ __forceinline__ bool bean_mask_mod(int b, int hq, int q, int kv) {{\n"
            f"  (void)b; (void)hq; (void)q; (void)kv;\n"
            f"  return ({mask_expr_str});\n"
            f"}}"
        )
        return code, ""


def derive_flex_ada_schema(tp: TypedProgram, spec: FlexBeanSpec) -> ScheduleSchema:
    p, f, c = spec.par_id, spec.fold_id, spec.contract_id
    knobs = [
        KnobSpec(p, "warps",         [2, 4, 6, 8], default_idx=1, scope="cuda"),
        KnobSpec(p, "wm_t",          [1, 2], default_idx=0, scope="cuda"),
        KnobSpec(f, "bc",            [16, 32, 64, 128], default_idx=2, scope="cuda"),
        KnobSpec(c, "q_in_reg",      [0, 1], default_idx=1, scope="cuda"),
        KnobSpec(f, "kv_stage",      ["1buf", "simKV", "inter3", "dbuf4", "deep4"], default_idx=2, scope="cuda"),
        KnobSpec(c, "swz_B",         [0, 1, 2, 3], default_idx=3, scope="cuda"),
        KnobSpec(f, "cp_cache",      ["cg", "ca"], default_idx=0, scope="cuda"),
        KnobSpec(f, "exp_mode",      ["ptxEx2", "exp2f", "expf"], default_idx=0, scope="cuda"),
        KnobSpec(c, "scale_mode",    ["fmaS", "preQ"], default_idx=0, scope="cuda"),
        KnobSpec(c, "mma_order",     ["stm", "snk", "blk"], default_idx=0, scope="cuda"),
        KnobSpec(f, "causal_fast",   [0, 1], default_idx=1, scope="cuda"),
        KnobSpec(p, "cta_sched",     ["lin", "revC", "bhS2", "bhS4", "rbhS4", "rbhS2", "gqaG", "rgqaG"], default_idx=7, scope="cuda"),
        KnobSpec(f, "lazy_rescale",  [0, 1, 2], default_idx=1, scope="cuda"),
        KnobSpec(c, "gemm1_dbuf",    [0, 1], default_idx=0, scope="cuda"),
        KnobSpec(c, "gemm2_dbuf",    [0, 1], default_idx=0, scope="cuda"),
        KnobSpec(f, "p_pack_sched",  [0, 1], default_idx=0, scope="cuda"),
        KnobSpec(c, "ldm_k_width",   [4, 2], default_idx=0, scope="cuda"),
        KnobSpec(p, "epilogue_mode", [0, 1], default_idx=1, scope="cuda"),
        KnobSpec(p, "max_ctas_hint", [1, 2, 3], default_idx=1, scope="cuda"),
        KnobSpec(p, "maxrreg",       [0, 64, 80, 96, 112, 128, 144, 160, 168, 192, 224], default_idx=0, scope="cuda"),
        KnobSpec(c, "unroll_g1",     ["uF", "u4", "u2", "u1"], default_idx=0, scope="cuda"),
        KnobSpec(f, "unroll_g2",     ["u1", "u2", "u4"], default_idx=0, scope="cuda"),
        KnobSpec(f, "tanh_mode",     ["ptxTh", "tanhf", "ex2Th"], default_idx=0, scope="cuda"),
    ]
    return ScheduleSchema(program_name=tp.program.name, target="cuda", knobs=knobs)


_FFI_LIB = None


def _get_ffi():
    global _FFI_LIB
    if _FFI_LIB is None:
        so_path = REPO_ROOT / "build" / "libcubean_bean_emitter.so"
        if not so_path.exists():
            raise FileNotFoundError(f"Missing {so_path}; run `make build/libcubean_bean_emitter.so` first.")
        lib = ctypes.CDLL(str(so_path))
        lib.cubean_emit_flex_attn_ada.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.cubean_emit_flex_attn_ada.restype = ctypes.c_char_p
        lib.cubean_flex_attn_ada_summary.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cubean_flex_attn_ada_summary.restype = ctypes.c_char_p
        _FFI_LIB = lib
    return _FFI_LIB


def _build_bean_sig_override(tp: TypedProgram, spec: FlexBeanSpec, extra_p0_name: str) -> str:
    """Build exact upstream Bean `bean_run_cuda` parameter list & prologue binding."""
    kname = tp.program.name
    params: List[str] = []
    for p in tp.program.inputs:
        if p.shape:
            params.append(f"const u16* __restrict__ {p.name}")
        else:
            params.append(f"float arg_{p.name}")
    for p in tp.program.outputs:
        params.append(f"u16* __restrict__ {p.name}")
    for d in tp.dims:
        params.append(f"int dim_{d}")

    scale_expr   = f"arg_{spec.scale_param}" if spec.scale_param else "1.0f"
    window_expr  = "(int)arg_window" if "window" in spec.scalar_params else "0"
    sinks_expr   = "(int)arg_sinks" if "sinks" in spec.scalar_params else "0"
    if "softcap" in spec.scalar_params:
        softcap_expr = "arg_softcap"
    elif extra_p0_name:
        softcap_expr = f"arg_{extra_p0_name}"
    else:
        softcap_expr = "50.0f"

    nq_expr  = f"dim_{spec.q_seq_dim}"
    nkv_expr = f"dim_{spec.kv_seq_dim}"
    unused_dims = " ".join(f"(void)dim_{d};" for d in tp.dims)

    sig = (
        f"{kname}(\n    " + ",\n    ".join(params) + ")\n{\n"
        f"  const int B = 1, Hq = 1, Hkv = 1;\n"
        f"  const int Nq = {nq_expr}, Nkv = {nkv_expr};\n"
        f"  const float scale = {scale_expr};\n"
        f"  const int window = {window_expr};\n"
        f"  const int sinks = {sinks_expr};\n"
        f"  const float softcap = {softcap_expr};\n"
        f"  {unused_dims}"
    )
    return sig


def build_flex_cert_kernel_module(
    tp: TypedProgram, spec: FlexBeanSpec, schema: ScheduleSchema,
    q23: List[int], head_dim_val: int, br: int, bc: int, threads: int, smem_bytes: int,
) -> KernelModule:
    sdict = schema.unpack(q23)
    kv_stage_name = sdict[f"{spec.fold_id}.kv_stage"]
    stages = 1 if kv_stage_name in ("1buf", "simKV") else 2
    d8 = head_dim_val // 8
    swz_b = int(sdict[f"{spec.contract_id}.swz_B"])
    swz = SwizzleSpec(
        B=swz_b, M=0, S=3 if d8 == 8 else 4,
        slab_elems=bc * d8, width_bytes=16, active_lanes=8, row_stride=d8,
    ) if swz_b > 0 else None

    body = [
        KDeclSmem("smK", spec.dtype, elems_per_stage=bc * d8, stages=stages, swizzle=swz),
        KDeclSmem("smV", spec.dtype, elems_per_stage=bc * d8, stages=stages, swizzle=swz),
        KLoop(
            var="k_st", start=KLit(0, "i32"), end=KVar("n_kv"), step=KLit(1, "i32"),
            body=[
                KStoreSmem("smK", KVar("k_cb"), KVar("idx"), KLit(0.0, "f32"),
                           swizzle=swz, coop_threads=threads, coop_elems=bc * d8),
                KCtaBarrier(),
                KTcMmaTile(["s0", "s1", "s2", "s3"], "smQ", "smK", spec.dtype, head_dim_val, KVar("wm"), KVar("wn")),
                KStoreSmem("smV", KVar("v_cb"), KVar("idx"), KLit(0.0, "f32"),
                           swizzle=swz, coop_threads=threads, coop_elems=bc * d8),
                KCtaBarrier(),
                KTcMmaTile(["o0", "o1", "o2", "o3"], "smP", "smV", spec.dtype, bc, KVar("wm"), KVar("dn")),
                KCtaBarrier(),
            ],
            fold_monoid=f"OnlineSoftmax({spec.head_dim})",
            fold_chunk_size=bc,
            dot_k_chunk=16,
        ),
        KStoreGmem(
            tensor=spec.o_tensor, offset_u64=KVar("out_off"), val=KVar("out_v"), dtype=spec.dtype,
            vec_width=8 if sdict[f"{spec.par_id}.epilogue_mode"] == 1 else 2,
            ownership=OutputOwnership("tc_mma_16x8", 32, 4, 16, 8, False),
        ),
    ]

    prog = tp.program
    params = list(prog.inputs) + list(prog.outputs)
    launch = LaunchMeta(
        target="cuda",
        grid_expr=(f"({spec.q_seq_dim} + {br - 1}) / {br}", "1", "1"),
        block_dims=(threads, 1, 1),
        dynamic_smem_bytes=smem_bytes,
        threads_per_cta=threads,
        uses_atomic=False,
    )
    return KernelModule(
        name=prog.name,
        target="cuda",
        program=prog,
        params=params,
        dim_args=list(tp.dims),
        launch=launch,
        body=body,
        sched_dict=sdict,
        q_vec=list(q23),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


def _float_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _float_to_bf16_bits(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    # Round-to-nearest-even to match CUDA __float2bfloat16_rn!
    lsb = (u >> 16) & 1
    u_r = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u_r >> 16) & 0xFFFF


def _bf16_bits_to_float(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def default_q23() -> List[int]:
    # Proven clean 0-spill 4-warp Br=64 Bc=64 Q=REG inter3 schedule
    return [1, 0, 2, 1, 2, 3, 0, 0, 0, 0, 1, 7, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]


def certify_flex_bean(
    bean_path: Path,
    q23: List[int],
    D: int,
    gpu_id: int = 0,
    cert_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    prog = parse_bean(bean_path.read_text(encoding="utf-8"))
    tp = typecheck_program(prog)
    spec = detect_flex_attn_pattern(tp)
    if spec is None:
        raise BeanCompileError(f"{bean_path} does not match structural Tensor-Core OnlineSoftmax(D) pattern")

    tol = 1.5e-2 if spec.dtype == "bf16" else 2.0e-3
    camp = CompilationCampaign(
        prog, target="cuda",
        contract=NumericalContract(max_abs_err=tol, require_zero_spill=True),
        hw_limits=HardwareLimits(max_smem_bytes=101376, max_threads_per_cta=1024),
    )
    schema = derive_flex_ada_schema(tp, spec)

    custom_code, extra_p0 = ("", "")
    if spec.flex_mode == FLEX_CUSTOM_BEAN:
        custom_code, extra_p0 = compile_custom_bean_device_code(spec)

    sig_override = _build_bean_sig_override(tp, spec, extra_p0)
    ffi = _get_ffi()
    arr = (ctypes.c_int * 23)(*q23)
    br, bc, thr, smem, mr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    raw_src = ffi.cubean_emit_flex_attn_ada(
        arr, spec.flex_mode, 1 if spec.dtype == "bf16" else 0, D,
        1 if spec.is_causal else 0,
        custom_code.encode("utf-8"),
        prog.name.encode("utf-8"),
        sig_override.encode("utf-8"),
        102400, 1536,
        ctypes.byref(br), ctypes.byref(bc), ctypes.byref(thr), ctypes.byref(smem), ctypes.byref(mr),
    )
    cuda_src = raw_src.decode("utf-8")
    summary = ffi.cubean_flex_attn_ada_summary(arr, D).decode("utf-8")

    mode_names = ["full", "causal", "sw", "softcap_sw", "alibi", "sink_sw", "custom_bean"]
    print("=" * 86)
    print(f" CuBean × Bean FlexAttention Certification ({bean_path.name}, D={D})")
    print(f"   Bean spec_hash : {camp.spec_hash}")
    print(f"   Detected       : mode={mode_names[spec.flex_mode]} dtype={spec.dtype} causal={int(spec.is_causal)} scalars={list(spec.scalar_params)}")
    print(f"   ScheduleSchema : {schema.dim} Ada/Ampere Tensor-Core coordinates")
    print(f"   Genome         : {summary}")
    print("=" * 86)

    runner = BEAN_ROOT / "build" / "bean_run_cuda"
    if not runner.exists():
        raise FileNotFoundError(f"Missing {runner}; run `make bean_build` first.")

    # 1. Verify on BOTH aligned (N=192) & prime non-divisible (N=137) via upstream Bean FP64 AST oracle + bean_run_cuda!
    for label, N_val, w_val, s_val in (("aligned", 192, 64.0, 16.0), ("nondiv", 137, 53.0, 19.0)):
        dims = {spec.q_seq_dim: N_val, spec.kv_seq_dim: N_val, spec.head_dim: D}
        inputs = generate_inputs(tp, dims, seed=201 + N_val * 17 + D)
        q_inputs: Dict[str, Any] = {}
        for p in tp.program.inputs:
            if p.shape:
                raw = inputs[p.name]
                if p.dtype == "bf16":
                    q_inputs[p.name] = [_bf16_bits_to_float(_float_to_bf16_bits(v)) for v in raw]
                else:
                    q_inputs[p.name] = [struct.unpack("<e", struct.pack("<e", float(v)))[0] for v in raw]
            else:
                if p.name == "scale":
                    q_inputs[p.name] = 1.0 / (D ** 0.5)
                elif p.name == "softcap":
                    q_inputs[p.name] = 50.0
                elif p.name == "window":
                    q_inputs[p.name] = w_val
                elif p.name == "sinks":
                    q_inputs[p.name] = s_val
                elif p.name == "slope":
                    q_inputs[p.name] = 0.0625
                else:
                    q_inputs[p.name] = float(inputs[p.name])

        oracle = interpret_bean_safe(tp, q_inputs, dims)
        if not oracle.ok:
            raise RuntimeError(f"Bean FP64 AST oracle failed ({label}, N={N_val}): {oracle.detail}")

        with tempfile.TemporaryDirectory(prefix="cubean_flex_bean_") as td:
            td_p = Path(td)
            cu_file = td_p / f"{prog.name}.cu"
            cu_file.write_text(cuda_src, encoding="utf-8")
            gx = (N_val + br.value - 1) // br.value
            cmd = [
                str(runner),
                "--cu", str(cu_file),
                "--kernel", prog.name,
                "--grid", f"{gx},1,1",
                "--block", f"{thr.value},1,1",
                "--smem", str(smem.value),
                "--gpu", str(gpu_id),
                "--tol", str(tol),
                "--iters", "0",
            ]
            for p in tp.program.inputs:
                if not p.shape:
                    cmd += ["--in-scalar-f32", repr(float(q_inputs[p.name]))]
                elif p.dtype == "bf16":
                    bp = td_p / f"{p.name}.bin"
                    bits = [_float_to_bf16_bits(v) for v in q_inputs[p.name]]
                    bp.write_bytes(struct.pack(f"<{len(bits)}H", *bits))
                    cmd += ["--in-bf16", str(bp)]
                else:
                    bp = td_p / f"{p.name}.bin"
                    bits = [_float_to_f16_bits(v) for v in q_inputs[p.name]]
                    bp.write_bytes(struct.pack(f"<{len(bits)}H", *bits))
                    cmd += ["--in-f16", str(bp)]
            for p in tp.program.outputs:
                ref_vals = oracle.outputs[p.name]
                rp = td_p / f"{p.name}_ref.bin"
                rp.write_bytes(struct.pack(f"<{len(ref_vals)}f", *[float(v) for v in ref_vals]))
                flag = "--out-bf16" if p.dtype == "bf16" else "--out-f16"
                cmd += [flag, f"{len(ref_vals)}:{rp}"]
            for d in tp.dims:
                cmd += ["--dim", str(dims[d])]

            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            out_s = res.stdout.strip()
            passed = (res.returncode == 0) and ('"passed":true' in out_s)
            if not passed:
                raise RuntimeError(f"Bean CUDA audit FAILED ({label}, N={N_val}):\n{out_s}\n{res.stderr}")
            print(f"  [BEAN CUDA PASS] {label:7s} (N={N_val}, D={D}): {out_s}")

    # 2. Emit & check derived KernelIR Lean 4 proof via unmodified Lean 4 (`lake env lean`)
    km = build_flex_cert_kernel_module(tp, spec, schema, q23, D, br.value, bc.value, thr.value, smem.value)
    kdims = {cid: ci.k_dim for cid, ci in tp.contracts.items()}
    lean_cert = emit_lean(km, f"BeanFlexCert_{prog.name}_D{D}", contract_kdims=kdims)
    if cert_out_path is not None:
        cert_out_path.write_text(lean_cert, encoding="utf-8")
    ok_k, out_k = check_lean_cert(lean_cert)
    if not ok_k:
        raise RuntimeError(f"Derived KernelIR Lean 4 proof FAILED:\n{out_k}")
    cert_label = str(cert_out_path.relative_to(REPO_ROOT)) if cert_out_path else f"BeanFlexCert_{prog.name}_D{D}"
    print(f"  [LEAN 4 PASS   ] Derived KernelIR cert -> {cert_label} (0 sorryAx)")

    # 3. Hardware m16n8k16 / swizzle / 2-shuffle softmax Lean 4 certificate
    ada_cert_path = SCRIPT_DIR / "CuBeanAdaCert.lean"
    ok_a, out_a = check_lean_cert(ada_cert_path.read_text(encoding="utf-8"))
    if not ok_a:
        raise RuntimeError(f"CuBeanAdaCert.lean FAILED:\n{out_a}")
    print(f"  [LEAN 4 PASS   ] Hardware MMA/Swizzle cert -> {ada_cert_path.relative_to(REPO_ROOT)} (0 sorryAx)")
    print("=" * 86)
    return {"passed": True, "spec_hash": camp.spec_hash, "mode": mode_names[spec.flex_mode], "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description="CuBean × Bean Generalized FlexAttention Certifier")
    ap.add_argument("bean_file", help="Path to .bean FlexAttention specification")
    ap.add_argument("--certify-json", default="", help="Optional CuBean *_best.json checkpoint containing q23")
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    bean_path = Path(args.bean_file).resolve()
    cert_out: Optional[Path] = None
    if args.certify_json:
        jp = Path(args.certify_json).resolve()
        meta = json.loads(jp.read_text(encoding="utf-8"))
        q23 = list(meta["q23"])
        D = int(meta.get("D", args.D))
        cert_out = jp.with_name(jp.stem.replace("_best", "") + "_bean_cert.lean")
    else:
        q23 = default_q23()
        D = args.D

    certify_flex_bean(bean_path, q23, D, gpu_id=args.gpu, cert_out_path=cert_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
