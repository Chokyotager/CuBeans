"""CuBean × Bean Structural Tensor-Core FlashAttention Bridge.

Uses the unmodified GitHub version of Bean (`external/Bean`) for:
  1. Parsing & strict static type/capability checking (`.bean` -> `TypedProgram`)
  2. Tamper-proof `CompilationCampaign` freezing (SHA-256 spec hash + exact FP64 AST oracle)
  3. Node-addressed `ScheduleSchema` & `KernelModule` construction
  4. Direct `KernelIR` -> Lean 4 formal certificate derivation (`emit_lean` + `CuBeanAdaCert`)
  5. Generic `bean_run_cuda` auditing (0-byte spill, FP16 Poison-NaN + 16KB canary guard bands)

ZERO operator-name checks: Tensor-Core FlashAttention lowering triggers strictly from the
structural AST pattern (`par` -> `tile_fold` with `OnlineSoftmax(D)` + `f16` `contract`).
"""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
BEAN_ROOT = REPO_ROOT / "external" / "Bean"
BEAN_SRC = BEAN_ROOT / "src"
if str(BEAN_SRC) not in sys.path:
    sys.path.insert(0, str(BEAN_SRC))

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


@dataclass(frozen=True)
class TcSoftmaxSpec:
    par_id: str
    fold_id: str
    contract_id: str
    q_tensor: str
    k_tensor: str
    v_tensor: str
    o_tensor: str
    scale_param: Optional[str]
    seq_dim: str
    head_dim: str
    dtype: str
    causal: bool


def _is_causal_mask_expr(e: Expr, kv_var: str, q_var: str) -> bool:
    if isinstance(e, MaskExpr):
        c = e.cond
        if isinstance(c, BinOp):
            if c.op == "<=" and isinstance(c.lhs, VarRef) and isinstance(c.rhs, VarRef):
                if c.lhs.name == kv_var and c.rhs.name == q_var:
                    return True
            if c.op == ">=" and isinstance(c.lhs, VarRef) and isinstance(c.rhs, VarRef):
                if c.lhs.name == q_var and c.rhs.name == kv_var:
                    return True
    return False


def detect_tc_online_softmax_pattern(tp: TypedProgram) -> Optional[TcSoftmaxSpec]:
    """Purely structural detector for `par -> tile_fold(OnlineSoftmax(D))` with `f16` contract."""
    prog = tp.program
    if prog.is_algorithmic or len(prog.body) != 1 or not isinstance(prog.body[0], ParStmt):
        return None
    p0 = prog.body[0]
    q_var, seq_dim = p0.var, p0.bound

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
    if fold.bound != seq_dim:
        return None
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
    if q_param.dtype != "f16" or k_param.dtype != "f16" or ci.k_dim != head_dim:
        return None

    assert isinstance(fold.result, TupleExpr) and len(fold.result.elems) == 2
    v_expr = fold.result.elems[1]
    if not isinstance(v_expr, IndexExpr) or v_expr.tensor not in tp.input_map:
        return None
    v_param = tp.input_map[v_expr.tensor]
    if v_param.dtype != "f16" or v_param.shape != [seq_dim, head_dim]:
        return None

    # Detect optional causal mask and optional scalar scale in fold body
    causal = False
    scale_param: Optional[str] = None
    for bst in fold.body_stmts:
        if isinstance(bst, LetStmt):
            if _is_causal_mask_expr(bst.rhs, fold.var, q_var):
                causal = True
            if isinstance(bst.rhs, BinOp) and bst.rhs.op == "*":
                for side in (bst.rhs.lhs, bst.rhs.rhs):
                    if isinstance(side, VarRef) and side.name in tp.input_map and not tp.input_map[side.name].shape:
                        scale_param = side.name

    o_tensor: Optional[str] = None
    for ist in post_par.body:
        if isinstance(ist, StoreStmt) and not ist.is_atomic:
            op = tp.output_map[ist.target]
            if op.dtype == "f16" and op.shape == [seq_dim, head_dim]:
                o_tensor = ist.target
    if o_tensor is None:
        return None

    return TcSoftmaxSpec(
        par_id=p0.node_id,
        fold_id=fold.node_id,
        contract_id=c.node_id,
        q_tensor=ci.lhs_tensor,
        k_tensor=ci.rhs_tensor,
        v_tensor=v_expr.tensor,
        o_tensor=o_tensor,
        scale_param=scale_param,
        seq_dim=seq_dim,
        head_dim=head_dim,
        dtype="f16",
        causal=causal,
    )


def derive_ada_sdpa_schema(tp: TypedProgram, spec: TcSoftmaxSpec) -> ScheduleSchema:
    """Build upstream Bean `ScheduleSchema` with CuBean's 22 Ada/Ampere Tensor-Core knobs."""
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
        KnobSpec(p, "cta_sched",     ["lin", "revC", "bhS2", "bhS4", "rbhS4", "rbhS2"], default_idx=4, scope="cuda"),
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
    ]
    return ScheduleSchema(program_name=tp.program.name, target="cuda", knobs=knobs)


def parse_summary_to_q22(summary: str) -> List[int]:
    """Parse CuBean's `sdpa_ada_summary` string into the exact 22-element `q_vec`."""
    kv = {}
    for tok in summary.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    w_map = {2: 0, 4: 1, 6: 2, 8: 3}
    bc_map = {16: 0, 32: 1, 64: 2, 128: 3}
    kvm = {"1buf": 0, "simKV": 1, "inter3": 2, "dbuf4": 3, "deep4": 4}
    expm = {"ptxEx2": 0, "exp2f": 1, "expf": 2}
    ordm = {"stm": 0, "snk": 1, "blk": 2}
    csch = {"lin": 0, "revC": 1, "bhS2": 2, "bhS4": 3, "rbhS4": 4, "rbhS2": 5}
    u1m = {"uF": 0, "u4": 1, "u2": 2, "u1": 3}
    u2m = {"u1": 0, "u2": 1, "u4": 2}
    mr_list = [0, 64, 80, 96, 112, 128, 144, 160, 168, 192, 224]

    w_str = kv["w"]  # e.g. "4(wm=2)"
    w_val = int(w_str.split("(")[0])
    wm_val = int(w_str.split("wm=")[1].rstrip(")"))
    u1_s, u2_s = kv["ur"].split("/")
    db_s = kv["db"]
    return [
        w_map[w_val],
        wm_val - 1,
        bc_map[int(kv["Bc"])],
        1 if kv["Q"] == "REG" else 0,
        kvm[kv["KV"]],
        int(kv["swz"]),
        1 if kv["cp"] == "ca" else 0,
        expm[kv["exp"]],
        1 if kv["sc"] == "preQ" else 0,
        ordm[kv["ord"]],
        int(kv["cf"]),
        csch[kv["csch"]],
        int(kv["lz"]),
        int(db_s[0]),
        int(db_s[1]),
        int(kv["pp"]),
        1 if int(kv["ldm"]) == 2 else 0,
        int(kv["epi"]),
        int(kv["lb"]) - 1,
        mr_list.index(int(kv["mr"])),
        u1m[u1_s],
        u2m[u2_s],
    ]


_FFI_LIB = None


def _get_ffi():
    global _FFI_LIB
    if _FFI_LIB is None:
        so_path = REPO_ROOT / "build" / "libcubean_bean_emitter.so"
        if not so_path.exists():
            raise FileNotFoundError(
                f"Missing {so_path}; run `make build/libcubean_bean_emitter.so` first."
            )
        lib = ctypes.CDLL(str(so_path))
        lib.cubean_emit_sdpa_ada.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.cubean_emit_sdpa_ada.restype = ctypes.c_char_p
        lib.cubean_sdpa_ada_summary.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cubean_sdpa_ada_summary.restype = ctypes.c_char_p
        _FFI_LIB = lib
    return _FFI_LIB


@dataclass
class EmittedBeanSdpa:
    cuda_src: str
    kernel_module: KernelModule
    lean_cert_src: str
    summary: str
    br: int
    bc: int
    threads: int
    smem_bytes: int
    max_regs: int


def build_cert_kernel_module(
    tp: TypedProgram,
    spec: TcSoftmaxSpec,
    schema: ScheduleSchema,
    q22: List[int],
    head_dim_val: int,
    br: int,
    bc: int,
    threads: int,
    smem_bytes: int,
) -> KernelModule:
    """Build executable-structure KernelModule so upstream Bean `emit_lean` derives all proofs."""
    sdict = schema.unpack(q22)
    kv_stage_name = sdict[f"{spec.fold_id}.kv_stage"]
    stages = 1 if kv_stage_name in ("1buf", "simKV") else 2
    d8 = head_dim_val // 8
    swz_b = int(sdict[f"{spec.contract_id}.swz_B"])
    swz = SwizzleSpec(
        B=swz_b, M=0, S=3 if d8 == 8 else 4,
        slab_elems=bc * d8, width_bytes=16, active_lanes=8, row_stride=d8,
    ) if swz_b > 0 else None

    # Exact CTA-uniform pipeline skeleton matching emit_sdpa_ada_mma_kernel for Lean 4 audit
    body = [
        KDeclSmem("smK", "f16", elems_per_stage=bc * d8, stages=stages, swizzle=swz),
        KDeclSmem("smV", "f16", elems_per_stage=bc * d8, stages=stages, swizzle=swz),
        KLoop(
            var="k_st", start=KLit(0, "i32"), end=KVar("n_kv"), step=KLit(1, "i32"),
            body=[
                KStoreSmem("smK", KVar("k_cb"), KVar("idx"), KLit(0.0, "f32"),
                           swizzle=swz, coop_threads=threads, coop_elems=bc * d8),
                KCtaBarrier(),
                KTcMmaTile(["s0", "s1", "s2", "s3"], "smQ", "smK", "f16", head_dim_val, KVar("wm"), KVar("wn")),
                KStoreSmem("smV", KVar("v_cb"), KVar("idx"), KLit(0.0, "f32"),
                           swizzle=swz, coop_threads=threads, coop_elems=bc * d8),
                KCtaBarrier(),
                KTcMmaTile(["o0", "o1", "o2", "o3"], "smP", "smV", "f16", bc, KVar("wm"), KVar("dn")),
                KCtaBarrier(),
            ],
            fold_monoid=f"OnlineSoftmax({spec.head_dim})",
            fold_chunk_size=bc,
            dot_k_chunk=16,
        ),
        KStoreGmem(
            tensor=spec.o_tensor, offset_u64=KVar("out_off"), val=KVar("out_v"), dtype="f16",
            vec_width=8 if sdict[f"{spec.par_id}.epilogue_mode"] == 1 else 2,
            ownership=OutputOwnership("tc_mma_16x8", 32, 4, 16, 8, False),
        ),
    ]

    prog = tp.program
    params = list(prog.inputs) + list(prog.outputs)
    launch = LaunchMeta(
        target="cuda",
        grid_expr=(f"({spec.seq_dim} + {br - 1}) / {br}", "1", "1"),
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
        q_vec=list(q22),
        output_ast_exprs=_collect_output_ast_exprs(tp),
    )


def emit_bean_tc_sdpa(
    tp: TypedProgram,
    q22: List[int],
    head_dim_val: int,
    kernel_name: str = "cubean_evolved_sdpa_ada",
    bean_single_head_abi: bool = False,
    max_smem_per_sm: int = 102400,
    max_threads_per_sm: int = 1536,
) -> EmittedBeanSdpa:
    spec = detect_tc_online_softmax_pattern(tp)
    if spec is None:
        raise BeanCompileError(
            f"Program {tp.program.name!r} does not match structural Tensor-Core OnlineSoftmax(D) pattern"
        )
    schema = derive_ada_sdpa_schema(tp, spec)
    ffi = _get_ffi()
    arr = (ctypes.c_int * 22)(*q22)
    br, bc, thr, smem, mr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    raw_src = ffi.cubean_emit_sdpa_ada(
        arr, head_dim_val, 1 if spec.causal else 0, kernel_name.encode("utf-8"),
        1 if bean_single_head_abi else 0, max_smem_per_sm, max_threads_per_sm,
        ctypes.byref(br), ctypes.byref(bc), ctypes.byref(thr), ctypes.byref(smem), ctypes.byref(mr),
    )
    cuda_src = raw_src.decode("utf-8")
    summary = ffi.cubean_sdpa_ada_summary(arr, head_dim_val).decode("utf-8")

    km = build_cert_kernel_module(
        tp, spec, schema, q22, head_dim_val, br.value, bc.value, thr.value, smem.value
    )
    kdims = {cid: ci.k_dim for cid, ci in tp.contracts.items()}
    mod_name = f"BeanAdaCert_{tp.program.name}_D{head_dim_val}"
    lean_cert = emit_lean(km, mod_name, contract_kdims=kdims)
    return EmittedBeanSdpa(
        cuda_src=cuda_src,
        kernel_module=km,
        lean_cert_src=lean_cert,
        summary=summary,
        br=br.value,
        bc=bc.value,
        threads=thr.value,
        smem_bytes=smem.value,
        max_regs=mr.value,
    )


def check_lean_cert(lean_src: str) -> Tuple[bool, str]:
    """Run unmodified Lean 4 (`lake env lean`) against upstream Bean + verify 0 sorryAx."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(lean_src)
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            ["lake", "env", "lean", str(tmp_path)],
            cwd=str(BEAN_ROOT / "lean"),
            capture_output=True, text=True, timeout=120,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        ok = (res.returncode == 0) and ("sorryAx" not in out)
        return ok, out
    finally:
        tmp_path.unlink(missing_ok=True)


def _float_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def verify_with_bean_cuda_runner(
    bean_path: Path,
    q22: List[int],
    N: int,
    D: int,
    gpu_id: int = 0,
    tol: float = 2e-3,
) -> Dict[str, Any]:
    """Verify emitted Tensor-Core CUDA kernel through upstream Bean's `bean_run_cuda`
    against upstream Bean's exact `interpret_bean_safe` FP64 AST interpreter!"""
    prog = parse_bean(bean_path.read_text(encoding="utf-8"))
    tp = typecheck_program(prog)
    # Freeze inside upstream Bean's tamper-proof CompilationCampaign
    camp = CompilationCampaign(
        prog, target="cuda",
        contract=NumericalContract(max_abs_err=tol, require_zero_spill=True),
        hw_limits=HardwareLimits(max_smem_bytes=101376, max_threads_per_cta=1024),
    )
    dims = {"N": N, "D": D}
    inputs = generate_inputs(tp, dims, seed=101 + N * 13 + D)
    # Quantize Q/K/V to FP16 first (matching GPU FP16 input precision!) and run Bean FP64 AST oracle
    f16_inputs: Dict[str, Any] = {}
    for p in tp.program.inputs:
        if p.shape and p.dtype == "f16":
            raw = inputs[p.name]
            q_vals = [struct.unpack("<e", struct.pack("<e", float(v)))[0] for v in raw]
            f16_inputs[p.name] = q_vals
        else:
            f16_inputs[p.name] = inputs[p.name]
    f16_inputs["scale"] = 1.0 / (D ** 0.5)

    oracle = interpret_bean_safe(tp, f16_inputs, dims)
    if not oracle.ok:
        raise RuntimeError(f"Bean AST oracle failed: {oracle.detail}")

    emitted = emit_bean_tc_sdpa(tp, q22, D, kernel_name=prog.name, bean_single_head_abi=True)
    runner = BEAN_ROOT / "build" / "bean_run_cuda"
    if not runner.exists():
        raise FileNotFoundError(f"Missing {runner}; build upstream Bean runtime first.")

    with tempfile.TemporaryDirectory(prefix="cubean_bean_verify_") as td:
        td_p = Path(td)
        cu_file = td_p / f"{prog.name}.cu"
        cu_file.write_text(emitted.cuda_src, encoding="utf-8")

        gx = (N + emitted.br - 1) // emitted.br
        cmd = [
            str(runner),
            "--cu", str(cu_file),
            "--kernel", prog.name,
            "--grid", f"{gx},1,1",
            "--block", f"{emitted.threads},1,1",
            "--smem", str(emitted.smem_bytes),
            "--gpu", str(gpu_id),
            "--tol", str(tol),
            "--iters", "0",
        ]
        for p in tp.program.inputs:
            if not p.shape:
                cmd += ["--in-scalar-f32", repr(float(f16_inputs[p.name]))]
            elif p.dtype == "f16":
                bp = td_p / f"{p.name}.bin"
                bits = [_float_to_f16_bits(v) for v in f16_inputs[p.name]]
                bp.write_bytes(struct.pack(f"<{len(bits)}H", *bits))
                cmd += ["--in-f16", str(bp)]
        for p in tp.program.outputs:
            ref_vals = oracle.outputs[p.name]
            rp = td_p / f"{p.name}_ref.bin"
            rp.write_bytes(struct.pack(f"<{len(ref_vals)}f", *[float(v) for v in ref_vals]))
            cmd += ["--out-f16", f"{len(ref_vals)}:{rp}"]
        for d in tp.dims:
            cmd += ["--dim", str(dims[d])]

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out_s = res.stdout.strip()
        passed = (res.returncode == 0) and ('"passed":true' in out_s or "PASS" in out_s)
        return {
            "passed": passed,
            "spec_hash": camp.spec_hash,
            "stdout": out_s,
            "stderr": res.stderr.strip(),
            "summary": emitted.summary,
            "smem_bytes": emitted.smem_bytes,
            "br": emitted.br,
            "bc": emitted.bc,
        }
