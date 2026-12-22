"""Unified Upstream Bean (`a973631`) Compilation, Strict Lean 4 Verification,
CUDA Auditing, `.gbean` v2 Encoding, and Pareto Bundle Export Engine.

Cleanly separates:
  - **Compiler correctness**: Lean 4 `strict_v1` translation validation (`verify_ml_strict`
    + `verify_interval_skip_strict`, 0 sorryAx) proving emitted CUDA/KernelIR refines the
    frozen `.bean` AST.
  - **Mathematical specification correctness**: Independent FP64 AST oracle (`interpret_bean_safe`)
    plus independent PyTorch/Liger reference & gradient checks in `cubean/bench.py`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import importlib.util
import os

from cubean import BEAN_ROOT, BEAN_SRC, REPO_ROOT

_PREFER_SUBMODULE_BEAN = os.environ.get("CUBEANS_USE_SUBMODULE_BEAN", "").strip().lower() in ("1", "true", "yes")
if _PREFER_SUBMODULE_BEAN or importlib.util.find_spec("bean_ast") is None:
    if BEAN_SRC.exists() and str(BEAN_SRC) not in sys.path:
        sys.path.insert(0, str(BEAN_SRC))

from bean_ast import BeanCompileError, BeanProgram, parse_bean_source  # noqa: E402
from bean_typecheck import TypedProgram, typecheck_program  # noqa: E402
from bean_opt import OptConfig, optimize_program  # noqa: E402
from bean_sched import ScheduleSchema, derive_schedule_schema  # noqa: E402
from bean_lower import lower_typed_program  # noqa: E402
from bean_emit import emit_cpu, emit_cuda, emit_rocm  # noqa: E402
from bean_interval import collect_program_skip_plans  # noqa: E402
from bean_interp import generate_inputs, interpret_bean_safe  # noqa: E402
from bean_evo_api import CompilationCampaign, HardwareLimits, NumericalContract  # noqa: E402
from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source  # noqa: E402
from bean_gbean_v2 import encode_bean_to_gbean_v2  # noqa: E402
from bean_verify_strict import verify_interval_skip_strict, verify_ml_strict  # noqa: E402
from bean_bundle import (  # noqa: E402
    ParetoArchive,
    ParetoVariant,
    WorkloadRule,
    build_pareto_variant,
    export_cuh_bundle,
    export_pytorch_bundle,
    specialize_program,
)


def load_bean_program(path: Path) -> Tuple[BeanProgram, TypedProgram, str]:
    """Load any `.bean` or `.gbean` (v1/v2) spec, typecheck, and return frozen SHA-256 spec_hash."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".gbean":
        gf = parse_gbean_source(text)
        prog = gf.program
    else:
        prog = parse_bean_source(text)
    tp = typecheck_program(prog)
    camp = CompilationCampaign(
        prog, target="cuda",
        contract=NumericalContract(max_abs_err=1e-3, require_zero_spill=True),
        hw_limits=HardwareLimits(max_smem_bytes=101376, max_threads_per_cta=1024),
    )
    return prog, tp, camp.spec_hash


def encode_to_gbean_v2(
    prog: BeanProgram,
    schedules: Optional[Dict[str, List[int]]] = None,
) -> str:
    """Losslessly encode any `.bean` program into a `.gbean` v2 file with optional `@cuda`/`@rocm`/`@cpu` schedules."""
    d = encode_bean_to_gbean_v2(prog)
    gf = GBeanFile(
        name=prog.name,
        inputs=prog.inputs,
        outputs=prog.outputs,
        genes=d["genes"],
        schedules=dict(schedules or {}),
        states=prog.states,
        oracles=prog.oracles,
        version=2,
        isa_dict=d["isa_dict"],
        const_pool=d["const_pool"],
        int_const_pool=d["int_const_pool"],
        reg_banks=d["reg_banks"],
    )
    return format_gbean_file(gf)


def _float_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _float_to_bf16_bits(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    lsb = (u >> 16) & 1
    u_r = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u_r >> 16) & 0xFFFF


def _bf16_bits_to_float(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _eval_grid_expr(expr: str, dims: Dict[str, int]) -> int:
    # Safe arithmetic evaluation of Bean LaunchMeta grid expressions (e.g. "(R + 63) / 64", "B * H")
    env = {k: int(v) for k, v in dims.items()}
    s = expr.replace("/", "//")
    return max(1, int(eval(s, {"__builtins__": {}}, env)))


@dataclass
class CompiledVariant:
    prog: BeanProgram
    orig_prog: BeanProgram
    tp: TypedProgram
    schema: ScheduleSchema
    q_vec: List[int]
    km: Any
    cuda_src: str
    compile_ms: float
    strict_v1_ok: Optional[bool] = None
    strict_v1_detail: str = ""
    skip_plans_count: int = 0


def _find_atomic_outputs(prog: BeanProgram) -> List[str]:
    return sorted({
        getattr(st, "target", "")
        for st in _walk_stmts(prog.body)
        if getattr(st, "is_atomic", False) and getattr(st, "target", "")
    })


def compile_schedule_only(base_cv: CompiledVariant, q_vec: List[int]) -> CompiledVariant:
    """Fast-path schedule lowering reusing frozen `base_cv.tp` & `base_cv.schema` (skips redundant opt/typecheck)."""
    t0 = time.perf_counter()
    schema = base_cv.schema
    q = [int(x) % k.limit for x, k in zip(q_vec, schema.knobs)]
    sdict = schema.unpack(q)
    km = lower_typed_program(base_cv.tp, "cuda", sdict, q)
    cuda_src = emit_cuda(km, km.name)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    return CompiledVariant(
        prog=base_cv.prog,
        orig_prog=base_cv.orig_prog,
        tp=base_cv.tp,
        schema=schema,
        q_vec=q,
        km=km,
        cuda_src=cuda_src,
        compile_ms=compile_ms,
        skip_plans_count=base_cv.skip_plans_count,
    )


def compile_bean_cuda(
    prog: BeanProgram,
    *,
    dtype: Optional[str] = None,
    dtype_map: Optional[Dict[str, str]] = None,
    mode_consts: Optional[Dict[str, int]] = None,
    q_vec: Optional[List[int]] = None,
    optimize: bool = True,
    verify_strict: bool = False,
    strict_timeout_s: int = 120,
) -> CompiledVariant:
    """Compile any `.bean` program (optionally dtype/mode specialized) to CUDA via upstream Bean."""
    t0 = time.perf_counter()
    orig = prog
    if dtype is not None or dtype_map or mode_consts:
        eff_dmap = dict(dtype_map or {})
        if dtype in ("f16", "bf16"):
            # CUDA atomicAdd requires float* for scatter_add parameter gradients (also matches Liger FP32 grad accum)
            for ao in _find_atomic_outputs(prog):
                eff_dmap.setdefault(ao, "f32")
        sp = specialize_program(
            prog,
            uniform_float_dtype=dtype,
            dtype_map=eff_dmap or None,
            mode_consts=mode_consts,
            optimize=bool(mode_consts),
        )
        orig = sp.specialized_program
    work = orig
    if optimize and not mode_consts:
        opt_res = optimize_program(orig, OptConfig())
        work = opt_res.optimized_program
    tp = typecheck_program(work)
    schema = derive_schedule_schema(tp, "cuda")
    q = list(schema.default_vector()) if q_vec is None else [int(x) % k.limit for x, k in zip(q_vec, schema.knobs)]
    sdict = schema.unpack(q)
    km = lower_typed_program(tp, "cuda", sdict, q)
    cuda_src = emit_cuda(km, km.name)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    plans = collect_program_skip_plans(tp)

    cv = CompiledVariant(
        prog=work,
        orig_prog=orig,
        tp=tp,
        schema=schema,
        q_vec=q,
        km=km,
        cuda_src=cuda_src,
        compile_ms=compile_ms,
        skip_plans_count=len(plans),
    )
    if verify_strict:
        hw_c = "cuda_ampere" if km.launch.dynamic_smem_bytes > 49152 else "auto"
        sv = verify_ml_strict(
            work, km, cuda_src,
            kernel_name=km.name,
            orig_prog=orig if (optimize and not mode_consts) else None,
            hw_contract=hw_c,
            timeout_s=strict_timeout_s,
        )
        cv.strict_v1_ok = bool(sv.ok)
        cv.strict_v1_detail = sv.theorem_name if sv.ok else (sv.error or str(sv))
        if cv.strict_v1_ok and plans:
            bc = int(next((val for k, val in sdict.items() if k.endswith(".tile_chunk")), 1))
            certs = [pl.to_lean_cert(tile_size=bc) for pl in plans]
            iv_res = verify_interval_skip_strict(certs, timeout_s=strict_timeout_s)
            if not iv_res.ok:
                cv.strict_v1_ok = False
                cv.strict_v1_detail = f"interval_skip_fail: {iv_res.error or iv_res}"
    return cv


@dataclass
class CudaAuditResult:
    passed: bool
    regs: int = 0
    spill_bytes: int = 0
    max_abs_err: float = float("inf")
    cand_ms: float = 0.0
    smem_bytes: int = 0
    gpu: str = ""
    raw_stdout: str = ""
    raw_stderr: str = ""
    fail_reason: str = ""


def default_tol_for_tp(tp: TypedProgram) -> float:
    in_dts = {p.dtype for p in tp.program.inputs if p.shape}
    out_dts = {p.dtype for p in tp.program.outputs}
    if out_dts & {"f8e4m3", "f8e5m2"}:
        return 0.25
    if in_dts & {"f8e4m3", "f8e5m2", "i4x2", "f4e2m1x2"}:
        return 0.15
    if "bf16" in out_dts:
        return 2.0e-2
    if "f16" in out_dts:
        return 3.0e-3
    return 1.0e-3


def _f8e4m3_bits_to_float(b: int) -> float:
    b &= 0xFF
    s = -1.0 if (b & 0x80) else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0:
        return s * (m / 512.0)
    if e == 15 and m == 7:
        return float("nan")
    return s * (1.0 + m / 8.0) * (2.0 ** (e - 7))


def _f8e5m2_bits_to_float(b: int) -> float:
    return struct.unpack("<e", struct.pack("<H", (b & 0xFF) << 8))[0]


_F8E4M3_POS = sorted(
    ((_f8e4m3_bits_to_float(i), i) for i in range(127)),
    key=lambda x: x[0],
)
_F8E5M2_POS = sorted(
    ((_f8e5m2_bits_to_float(i), i) for i in range(124)),
    key=lambda x: x[0],
)


def _float_to_f8e4m3_bits(v: float) -> int:
    fv = float(v)
    if math.isnan(fv):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, fv) < 0.0 else 0
    av = min(abs(fv), 448.0)
    best_i, best_d = 0, float("inf")
    for val, idx in _F8E4M3_POS:
        d = abs(val - av)
        if d < best_d:
            best_d, best_i = d, idx
    return sign | best_i


def _float_to_f8e5m2_bits(v: float) -> int:
    fv = float(v)
    if math.isnan(fv):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, fv) < 0.0 else 0
    av = min(abs(fv), 57344.0)
    best_i, best_d = 0, float("inf")
    for val, idx in _F8E5M2_POS:
        d = abs(val - av)
        if d < best_d:
            best_d, best_i = d, idx
    return sign | best_i


@dataclass
class AuditFixture:
    """Precomputed binary input + FP64 AST oracle fixture reused across all candidate schedules.

    Eliminates redundant pure-Python input packing and FP64 oracle recomputation (100x-500x speedup
    during evolution on large benchmark shapes like 4096x11008).
    """
    dims: Dict[str, int]
    tempdir: tempfile.TemporaryDirectory
    in_args: List[str]
    out_args: List[str]
    dim_args: List[str]
    tol: float

    def cleanup(self) -> None:
        self.tempdir.cleanup()


def _pack_fast_bench_bytes(dtype: str, n_el: int, seed: int, max_i32: int = 64) -> bytes:
    """Generate deterministic valid binary tensor bytes in ~5ms even for 50M+ elements (pure stdlib)."""
    import random as _rnd
    tile_n = min(n_el, 4096)
    r = _rnd.Random(seed)
    if dtype == "bf16":
        tile = struct.pack(f"<{tile_n}H", *[_float_to_bf16_bits(r.uniform(-1.0, 1.0)) for _ in range(tile_n)])
        es = 2
    elif dtype == "f16":
        tile = struct.pack(f"<{tile_n}H", *[_float_to_f16_bits(r.uniform(-1.0, 1.0)) for _ in range(tile_n)])
        es = 2
    elif dtype == "i32":
        hi = max(1, int(max_i32))
        tile = struct.pack(f"<{tile_n}i", *[r.randrange(hi) for _ in range(tile_n)])
        es = 4
    elif dtype == "f8e4m3":
        tile = bytes(_float_to_f8e4m3_bits(r.uniform(-1.0, 1.0)) for _ in range(tile_n))
        es = 1
    elif dtype == "f8e5m2":
        tile = bytes(_float_to_f8e5m2_bits(r.uniform(-1.0, 1.0)) for _ in range(tile_n))
        es = 1
    elif dtype == "i8":
        tile = struct.pack(f"<{tile_n}b", *[r.randint(-16, 16) for _ in range(tile_n)])
        es = 1
    elif dtype in ("u8", "i4x2", "f4e2m1x2"):
        tile = bytes(r.randint(0, 63) for _ in range(tile_n))
        es = 1
    else:
        tile = struct.pack(f"<{tile_n}f", *[r.uniform(-1.0, 1.0) for _ in range(tile_n)])
        es = 4
    if n_el == tile_n:
        return tile
    reps, rem = divmod(n_el, tile_n)
    return tile * reps + tile[: rem * es]


def prepare_audit_fixture(
    cv: CompiledVariant,
    dims: Dict[str, int],
    *,
    scalar_overrides: Optional[Dict[str, Any]] = None,
    tol: Optional[float] = None,
    seed: int = 101,
    skip_oracle: bool = False,
) -> AuditFixture:
    """Build reusable binary input + optional FP64 oracle fixture ONCE per shape."""
    tp = cv.tp
    use_tol = default_tol_for_tp(tp) if tol is None else float(tol)
    td = tempfile.TemporaryDirectory(prefix="cubean_fix_")
    td_p = Path(td.name)

    in_args: List[str] = []
    out_args: List[str] = []
    oracle_out: Optional[Dict[str, List[float]]] = None

    if not skip_oracle:
        inputs = generate_inputs(tp, dims, seed=seed)
        q_inputs: Dict[str, Any] = {}
        for p in tp.program.inputs:
            if not p.shape:
                if scalar_overrides and p.name in scalar_overrides:
                    q_inputs[p.name] = scalar_overrides[p.name]
                elif p.dtype == "i32":
                    q_inputs[p.name] = int(inputs[p.name])
                else:
                    q_inputs[p.name] = float(inputs[p.name])
            else:
                raw = inputs[p.name]
                if p.dtype == "bf16":
                    q_inputs[p.name] = [_bf16_bits_to_float(_float_to_bf16_bits(v)) for v in raw]
                elif p.dtype == "f16":
                    q_inputs[p.name] = [struct.unpack("<e", struct.pack("<e", float(v)))[0] for v in raw]
                elif p.dtype == "i32":
                    q_inputs[p.name] = [int(v) for v in raw]
                else:
                    q_inputs[p.name] = [float(v) for v in raw]
        res_o = interpret_bean_safe(tp, q_inputs, dims)
        if not res_o.ok:
            td.cleanup()
            raise RuntimeError(f"ORACLE_FAIL:{res_o.detail}")
        oracle_out = res_o.outputs

        for p in tp.program.inputs:
            if not p.shape:
                if p.dtype == "i32":
                    in_args += ["--in-scalar-i32", str(int(q_inputs[p.name]))]
                else:
                    in_args += ["--in-scalar-f32", repr(float(q_inputs[p.name]))]
            else:
                bp = td_p / f"{p.name}.bin"
                vals = q_inputs[p.name]
                if p.dtype == "bf16":
                    bp.write_bytes(struct.pack(f"<{len(vals)}H", *[_float_to_bf16_bits(v) for v in vals]))
                    in_args += ["--in-bf16", str(bp)]
                elif p.dtype == "f16":
                    bp.write_bytes(struct.pack(f"<{len(vals)}H", *[_float_to_f16_bits(v) for v in vals]))
                    in_args += ["--in-f16", str(bp)]
                elif p.dtype == "i32":
                    bp.write_bytes(struct.pack(f"<{len(vals)}i", *[int(v) for v in vals]))
                    in_args += ["--in-i32", str(bp)]
                else:
                    bp.write_bytes(struct.pack(f"<{len(vals)}f", *[float(v) for v in vals]))
                    in_args += ["--in-f32", str(bp)]
    else:
        # Fast bench fixture: pack tiled deterministic bytes in ~5ms even for 50M+ elements!
        max_dim = max((int(v) for v in dims.values()), default=64)
        for idx_p, p in enumerate(tp.program.inputs):
            if not p.shape:
                if scalar_overrides and p.name in scalar_overrides:
                    val = scalar_overrides[p.name]
                else:
                    val = 1 if p.dtype == "i32" else 1e-5
                if p.dtype == "i32":
                    in_args += ["--in-scalar-i32", str(int(val))]
                else:
                    in_args += ["--in-scalar-f32", repr(float(val))]
            else:
                n_el = 1
                for dsym in p.shape:
                    n_el *= int(dsym) if dsym.isdigit() else int(dims[dsym])
                bp = td_p / f"{p.name}.bin"
                bp.write_bytes(_pack_fast_bench_bytes(p.dtype, n_el, seed + idx_p * 17, max_i32=min(max_dim, 128)))
                flag = {"bf16": "--in-bf16", "f16": "--in-f16", "i32": "--in-i32"}.get(p.dtype, "--in-f32")
                in_args += [flag, str(bp)]

    atomic_set = set(_find_atomic_outputs(tp.program))
    for p in tp.program.outputs:
        n_el = 1
        for dsym in p.shape:
            n_el *= int(dsym) if dsym.isdigit() else int(dims[dsym])
        is_atomic = p.name in atomic_set
        if oracle_out is not None:
            ref_vals = oracle_out[p.name]
            rp = td_p / f"{p.name}_ref.bin"
            rp.write_bytes(struct.pack(f"<{len(ref_vals)}f", *[float(v) for v in ref_vals]))
            ref_spec = f"{n_el}:{rp}"
        else:
            ref_spec = f"{n_el}:-"
        if p.dtype == "bf16":
            out_args += ["--out-bf16", ref_spec]
        elif p.dtype == "f16":
            out_args += ["--out-f16", ref_spec]
        elif is_atomic:
            out_args += ["--out-f32-atomic", ref_spec]
        else:
            out_args += ["--out-f32", ref_spec]

    dim_args: List[str] = []
    for d in tp.dims:
        dim_args += ["--dim", str(int(dims[d]))]

    return AuditFixture(dims=dict(dims), tempdir=td, in_args=in_args, out_args=out_args, dim_args=dim_args, tol=use_tol)


def audit_cuda_with_fixture(
    cv: CompiledVariant,
    fixture: AuditFixture,
    *,
    gpu_id: int = 0,
    iters: int = 0,
) -> CudaAuditResult:
    """Fast GPU audit reusing a precomputed `AuditFixture` (zero Python packing/oracle overhead)."""
    runner = BEAN_ROOT / "build" / "bean_run_cuda"
    dims = fixture.dims
    gx = _eval_grid_expr(cv.km.launch.grid_expr[0], dims)
    gy = _eval_grid_expr(cv.km.launch.grid_expr[1], dims)
    gz = _eval_grid_expr(cv.km.launch.grid_expr[2], dims)
    bx, by, bz = cv.km.launch.block_dims
    smem = int(cv.km.launch.dynamic_smem_bytes)

    with tempfile.TemporaryDirectory(prefix="cubean_cu_") as td:
        cu_file = Path(td) / f"{cv.km.name}.cu"
        cu_file.write_text(cv.cuda_src, encoding="utf-8")
        cmd = [
            str(runner),
            "--cu", str(cu_file),
            "--kernel", cv.km.name,
            "--grid", f"{gx},{gy},{gz}",
            "--block", f"{bx},{by},{bz}",
            "--smem", str(smem),
            "--gpu", str(gpu_id),
            "--tol", str(fixture.tol),
            "--iters", str(iters),
        ] + fixture.in_args + fixture.out_args + fixture.dim_args

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        out_s = proc.stdout.strip()
        err_s = proc.stderr.strip()
        parsed: Dict[str, Any] = {}
        for line in reversed(out_s.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except Exception:
                    pass
        passed = (proc.returncode == 0) and bool(parsed.get("passed", False))
        spill = int(parsed.get("spill_bytes", 0))
        if spill > 0:
            passed = False
        return CudaAuditResult(
            passed=passed,
            regs=int(parsed.get("regs", 0)),
            spill_bytes=spill,
            max_abs_err=float(parsed.get("max_abs_err", float("inf"))),
            cand_ms=float(parsed.get("cand_ms", 0.0)),
            smem_bytes=smem,
            gpu=str(parsed.get("gpu", "")),
            raw_stdout=out_s,
            raw_stderr=err_s,
            fail_reason="" if passed else (str(parsed.get("fail_reason", "")) or err_s or out_s or f"rc={proc.returncode}"),
        )


def audit_cuda_variant(
    cv: CompiledVariant,
    dims: Dict[str, int],
    *,
    scalar_overrides: Optional[Dict[str, Any]] = None,
    gpu_id: int = 0,
    iters: int = 0,
    tol: Optional[float] = None,
    seed: int = 101,
    skip_oracle: bool = False,
) -> CudaAuditResult:
    """Run upstream `external/Bean/build/bean_run_cuda` with hard 0-spill gate, Poison-NaN + 16KB canaries,
    exact FP64 AST oracle verification, and optional >=2.5x L2-flushed timing."""
    try:
        fix = prepare_audit_fixture(
            cv, dims, scalar_overrides=scalar_overrides, tol=tol, seed=seed, skip_oracle=skip_oracle,
        )
    except Exception as ex:
        return CudaAuditResult(passed=False, fail_reason=str(ex))
    try:
        return audit_cuda_with_fixture(cv, fix, gpu_id=gpu_id, iters=iters)
    finally:
        fix.cleanup()


def _walk_stmts(stmts: Sequence[Any]) -> List[Any]:
    out: List[Any] = []
    for st in stmts:
        out.append(st)
        for attr in ("body", "then_body", "else_body"):
            sub = getattr(st, attr, None)
            if sub:
                out.extend(_walk_stmts(sub))
    return out


def export_pareto_bundle(
    prog: BeanProgram,
    variants_spec: List[Dict[str, Any]],
    out_cuh: Path,
    *,
    out_py_dir: Optional[Path] = None,
    require_strict: bool = True,
) -> Dict[str, Any]:
    """Build & export a verified multi-schedule Pareto bundle (`.cuh` + optional PyTorch wrapper)."""
    p_variants: List[ParetoVariant] = []
    dtypes_seen: List[str] = []
    for vs in variants_spec:
        dt = vs.get("dtype", "f32")
        if dt not in dtypes_seen:
            dtypes_seen.append(dt)
        mc = vs.get("mode_consts") or {}
        db = vs.get("dim_bounds") or {}
        rule = vs.get("rule") or WorkloadRule(
            dtype=dt,
            mode_eq=mc,
            dim_bounds=db,
            is_default=(not mc and not db),
        )
        eff_dmap = dict(vs.get("dtype_map") or {})
        if dt in ("f16", "bf16"):
            for ao in _find_atomic_outputs(prog):
                eff_dmap.setdefault(ao, "f32")
        pv = build_pareto_variant(
            prog,
            variant_id=vs["variant_id"],
            target="cuda",
            dtype=dt,
            dtype_map=eff_dmap or None,
            mode_consts=mc,
            schedule_q=vs.get("schedule_q"),
            rule=rule,
            metrics=vs.get("metrics"),
            optimize=vs.get("optimize", True),
        )
        p_variants.append(pv)
    archive = ParetoArchive(
        base_program=prog,
        target="cuda",
        variants=p_variants,
    )
    strict_rep = archive.verify_all_strict(timeout_s=120)
    out_cuh.parent.mkdir(parents=True, exist_ok=True)
    export_cuh_bundle(archive, out_cuh, require_strict=require_strict, required_dtypes=dtypes_seen)
    py_path_str = None
    if out_py_dir is not None:
        py_p = export_pytorch_bundle(archive, out_py_dir, cuh_path=out_cuh)
        py_path_str = str(py_p)
    return {
        "cuh": str(out_cuh),
        "py": py_path_str,
        "dtypes": dtypes_seen,
        "variants": len(p_variants),
        "all_strict_verified": bool(strict_rep.get("all_strict_verified", False)),
    }


def export_regime_pareto_bundle(
    prog: BeanProgram,
    *,
    dtype_schedules: Dict[str, Dict[str, Any]],
    out_cuh: Path,
    out_py_dir: Optional[Path] = None,
    require_strict: bool = True,
) -> Dict[str, Any]:
    """Export a multi-dtype, regime-routed Pareto `.cuh` + PyTorch bundle with Lean-verified total dispatch.

    `dtype_schedules[dt]` holds:
      - `"default_q"`: geomean general champion schedule (always emitted as `is_default=True` fallback!)
      - `"mode_consts"`: optional compile-time mode dict (automatically paired with an unspecialized fallback!)
      - `"regimes"`: optional list of `{"name": str, "dim_bounds": Dict[str, Tuple[Opt[int], Opt[int]]], "q_vec": List[int]}`
                     (deduplicated automatically if `q_vec == default_q`!).
    """
    variants_spec: List[Dict[str, Any]] = []
    for dt, cfg in dtype_schedules.items():
        def_q = cfg.get("default_q")
        mc = cfg.get("mode_consts") or {}
        # Always include the geomean general champion as total fallback
        if mc:
            variants_spec.append({
                "variant_id": f"{dt}_mode_default",
                "dtype": dt,
                "mode_consts": mc,
                "schedule_q": def_q,
                "optimize": True,
            })
            variants_spec.append({
                "variant_id": f"{dt}_generic_fallback",
                "dtype": dt,
                "mode_consts": {},
                "schedule_q": None,
                "optimize": True,
            })
        else:
            variants_spec.append({
                "variant_id": f"{dt}_geomean_default",
                "dtype": dt,
                "mode_consts": {},
                "schedule_q": def_q,
                "optimize": True,
            })
        # Add distinct regime-specific variants (e.g., decode vs prefill, small-D vs large-D)
        for reg in cfg.get("regimes", []):
            rq = reg.get("q_vec")
            if rq is None or rq == def_q:
                continue
            variants_spec.append({
                "variant_id": f"{dt}_{reg['name']}",
                "dtype": dt,
                "mode_consts": mc,
                "dim_bounds": reg["dim_bounds"],
                "schedule_q": rq,
                "optimize": True,
            })
    return export_pareto_bundle(
        prog, variants_spec, out_cuh, out_py_dir=out_py_dir, require_strict=require_strict,
    )
