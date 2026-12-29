"""Modular Automated PT-DHMC + MAP-Elites Kernel Schedule Evolver for Upstream Bean.

Ultra-high-throughput multi-GPU architecture (~150-250+ real Tier-1 GPU evals/s):
  - Fat-CUBIN multi-kernel NVRTC batching (`k_per_tu=6` -> ~178 CUBIN compiles/s, 6x fewer module loads)
  - Persistent in-process CUDA context + VRAM-resident fixtures + GPU-side canary/oracle reduction
  - Two-stage adaptive >=2.6x L2-flushed timing (5-iter screen -> auto 25-iter confirmation near best)
  - GIL-free forked ProcessPoolExecutor prefetch + batch compilation + async Lean 4 `strict_v1` pool
  - Automatic exhaustive evaluation when `total_space <= budget` (provable global optimum, zero duplicate work)
  - Default fixed budget `4,096` PT-DHMC + `4,096` matched-random (`8,192` total) per large-space kernel
"""

from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait as _cf_wait
import ctypes as ct
from dataclasses import dataclass, asdict
import itertools
import json
import math
import os
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cubean import CHECKPOINTS_DIR, REPO_ROOT
from cubean.bean_engine import (
    CompiledVariant,
    compile_bean_cuda,
    compile_schedule_only,
    encode_to_gbean_v2,
    load_bean_program,
)
from cubean.gpu_worker import (
    GpuFixture,
    HostFixtureData,
    PersistentGpuContext,
    compile_batch_nvrtc_ptx,
    eval_fat_cubin_group,
    eval_ptx_candidate,
    free_batch_ptx,
    load_worker_lib,
)


@dataclass
class ScheduleEval:
    q_vec: List[int]
    source: str                 # "seed" | "exhaustive" | "random" | "dhmc" | "mut" | "xover"
    passed: bool
    cand_ms: float = float("inf")          # Geometric mean latency across all bench_shapes
    shape_ms: Optional[List[float]] = None # Per-shape median latencies (ms)
    regs: int = 0
    spill_bytes: int = 0
    smem_bytes: int = 0
    max_err_aligned: float = float("inf")
    max_err_irregular: float = float("inf")
    max_err_unseen: float = float("inf")
    compile_ms: float = 0.0
    strict_v1_ok: Optional[bool] = None
    fail_reason: str = ""
    schedule_dict: Dict[str, Any] = None


def _compute_pareto(evals: List[ScheduleEval]) -> List[ScheduleEval]:
    """Compute non-dominated Pareto front minimizing (cand_ms, smem_bytes, max_err_irregular)."""
    valid = [e for e in evals if e.passed and math.isfinite(e.cand_ms) and e.cand_ms > 0]
    front: List[ScheduleEval] = []
    for a in valid:
        dominated = False
        for b in valid:
            if b is a:
                continue
            if (b.cand_ms <= a.cand_ms and b.smem_bytes <= a.smem_bytes and b.max_err_irregular <= a.max_err_irregular and
                    (b.cand_ms < a.cand_ms or b.smem_bytes < a.smem_bytes or b.max_err_irregular < a.max_err_irregular)):
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda e: e.cand_ms)
    return front


@dataclass
class _FatCubinGroup:
    cubin_bytes: Optional[bytes]
    # Each entry: (orig_idx, q_vec, tag, kname, cv, err)
    members: List[Tuple[int, List[int], str, str, Optional[CompiledVariant], str]]


@dataclass
class _CompiledBatch:
    n_total: int
    groups: List[_FatCubinGroup]
    failed_items: List[Tuple[int, List[int], str, Optional[CompiledVariant], str]]


@dataclass
class _PreparedCampaign:
    prog: Any
    spec_hash: str
    cv0: CompiledVariant
    dims_vec: List[int]
    default_q: List[int]
    total_space: int
    exhaustive: bool
    bench_shapes: List[Dict[str, int]]
    hd_al: HostFixtureData
    hd_ir: HostFixtureData
    hd_un: HostFixtureData
    hd_bns: List[HostFixtureData]
    cb_initial: _CompiledBatch
    remaining_initial: List[Tuple[List[int], str]]


def _split_bean_cuda(src: str, orig_kname: str, new_kname: str) -> Tuple[str, str]:
    idx = src.find('extern "C" __global__')
    if idx < 0:
        return "", src
    hdr = src[:idx]
    body = src[idx:].replace(f"\n{orig_kname}(\n", f"\n{new_kname}(\n", 1)
    if new_kname not in body:
        body = src[idx:].replace(f"{orig_kname}(", f"{new_kname}(", 1)
    return hdr, body


def _lower_and_compile_batch(
    base_cv: CompiledVariant,
    arch_cc: int,
    batch: List[Tuple[List[int], str]],
    nvrtc_threads: int,
    k_per_tu: int = 6,
) -> _CompiledBatch:
    """CPU stage (GIL-free in ProcessPoolExecutor): Bean lowering + Fat-CUBIN multi-kernel NVRTC (`k_per_tu=6`)."""
    valid: List[Tuple[int, List[int], str, str, CompiledVariant]] = []
    failed_items: List[Tuple[int, List[int], str, Optional[CompiledVariant], str]] = []
    orig_kname = base_cv.km.name

    for idx, (q_vec, tag) in enumerate(batch):
        try:
            cv = compile_schedule_only(base_cv, q_vec)
            if cv.km.launch.dynamic_smem_bytes > 101376:
                failed_items.append((idx, list(cv.q_vec), tag, cv, f"SMEM_LIMIT:{cv.km.launch.dynamic_smem_bytes}B"))
                continue
            kname = f"{orig_kname}__v{idx}"
            valid.append((idx, list(cv.q_vec), tag, kname, cv))
        except Exception as ex:
            failed_items.append((idx, list(q_vec), tag, None, f"LOWER:{ex}"))

    if not valid:
        return _CompiledBatch(n_total=len(batch), groups=[], failed_items=failed_items)

    # Pack into fat translation units (k_per_tu kernels per NVRTC call -> ~2.7x faster compile, 6x fewer module loads!)
    eff_k = max(1, min(k_per_tu, max(1, len(valid) // max(1, min(nvrtc_threads, len(valid)))) if len(valid) < nvrtc_threads * 2 else k_per_tu))
    if len(valid) >= 12:
        eff_k = min(k_per_tu, max(2, len(valid) // 8))

    tu_srcs: List[str] = []
    tu_names: List[str] = []
    tu_members: List[List[Tuple[int, List[int], str, str, Optional[CompiledVariant], str]]] = []

    for g0 in range(0, len(valid), eff_k):
        chunk = valid[g0:g0 + eff_k]
        hdr, _ = _split_bean_cuda(chunk[0][4].cuda_src, orig_kname, chunk[0][3])
        bodies = [_split_bean_cuda(cv.cuda_src, orig_kname, kn)[1] for _, _, _, kn, cv in chunk]
        tu_srcs.append(hdr + "\n" + "\n".join(bodies))
        tu_names.append(f"fat_{g0}")
        tu_members.append([(idx, q, tag, kn, cv, "") for idx, q, tag, kn, cv in chunk])

    bin_arr, bin_sizes, ok_tu = compile_batch_nvrtc_ptx(arch_cc, tu_srcs, tu_names, n_threads=nvrtc_threads)
    groups: List[_FatCubinGroup] = []
    retry_singles: List[Tuple[int, List[int], str, str, CompiledVariant]] = []
    try:
        for gi, ok in enumerate(ok_tu):
            if ok and bin_sizes[gi] > 0:
                cb_bytes = ct.string_at(bin_arr[gi], bin_sizes[gi])
                groups.append(_FatCubinGroup(cubin_bytes=cb_bytes, members=tu_members[gi]))
            else:
                if len(tu_members[gi]) == 1:
                    idx, q, tag, _kn, cv, _ = tu_members[gi][0]
                    failed_items.append((idx, q, tag, cv, "NVRTC_FAIL"))
                else:
                    for idx, q, tag, kn, cv, _ in tu_members[gi]:
                        if cv is not None:
                            retry_singles.append((idx, q, tag, kn, cv))
    finally:
        free_batch_ptx(bin_arr)

    # Isolate any failed fat TU so 1 bad schedule never drops its healthy neighbors
    if retry_singles:
        r_srcs = [_split_bean_cuda(cv.cuda_src, orig_kname, kn)[0] + "\n" + _split_bean_cuda(cv.cuda_src, orig_kname, kn)[1]
                  for _, _, _, kn, cv in retry_singles]
        r_names = [f"solo_{i}" for i in range(len(retry_singles))]
        rb_arr, rb_sz, rb_ok = compile_batch_nvrtc_ptx(arch_cc, r_srcs, r_names, n_threads=nvrtc_threads)
        try:
            for si, (idx, q, tag, kn, cv) in enumerate(retry_singles):
                if rb_ok[si] and rb_sz[si] > 0:
                    groups.append(_FatCubinGroup(
                        cubin_bytes=ct.string_at(rb_arr[si], rb_sz[si]),
                        members=[(idx, q, tag, kn, cv, "")],
                    ))
                else:
                    failed_items.append((idx, q, tag, cv, "NVRTC_FAIL"))
        finally:
            free_batch_ptx(rb_arr)

    return _CompiledBatch(n_total=len(batch), groups=groups, failed_items=failed_items)


def _prepare_campaign_on_cpu(
    spec_path: Path,
    *,
    arch_cc: int,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    verify_dims_aligned: Dict[str, int],
    verify_dims_irregular: Dict[str, int],
    verify_dims_unseen: Dict[str, int],
    bench_shapes: Sequence[Dict[str, int]],
    scalar_overrides: Optional[Dict[str, Any]],
    budget: int,
    seed: int,
    optimize: bool,
    verify_strict: bool,
    allow_fast_math: bool,
    nvrtc_threads: int,
    run_random_baseline: bool = True,
) -> _PreparedCampaign:
    """Runs 100% on CPU worker processes (zero GPU interaction, zero GIL contention)."""
    prog, _, spec_hash = load_bean_program(spec_path)
    cv0 = compile_bean_cuda(prog, dtype=dtype, mode_consts=mode_consts, optimize=optimize, verify_strict=False)
    schema = cv0.schema
    dims_vec = [
        1 if (verify_strict and not allow_fast_math and k.field == "math_mode") else k.limit
        for k in schema.knobs
    ]
    default_q = list(schema.default_vector())
    total_space = 1
    for sz in dims_vec:
        total_space *= sz

    b_shapes = [dict(s) for s in bench_shapes]
    hd_al = HostFixtureData(cv0, verify_dims_aligned, scalar_overrides=scalar_overrides, seed=101, skip_oracle=False)
    hd_ir = HostFixtureData(cv0, verify_dims_irregular, scalar_overrides=scalar_overrides, seed=202, skip_oracle=False)
    hd_un = HostFixtureData(cv0, verify_dims_unseen, scalar_overrides=scalar_overrides, seed=404, skip_oracle=False)
    hd_bns = [
        HostFixtureData(cv0, sh, scalar_overrides=scalar_overrides, seed=303 + si * 31, skip_oracle=True)
        for si, sh in enumerate(b_shapes)
    ]

    exhaustive_cap = (2 * budget) if run_random_baseline else budget
    exhaustive = (total_space <= exhaustive_cap)
    canon_fn = getattr(schema, "canonicalize", None)
    def _canon(qv: List[int]) -> List[int]:
        if canon_fn is not None:
            cq = list(canon_fn(qv))
            return [cq[i] % dims_vec[i] for i in range(len(dims_vec))]
        return list(qv)

    initial_list: List[Tuple[List[int], str]] = [(default_q, "seed")]
    init_seen = {tuple(_canon(default_q))}
    # Also seed Bean v0.3 hardware-aware high-perf preset when distinct from v0.2 default_q!
    if hasattr(schema, "recommended_high_perf_vector"):
        try:
            hp_q = _canon(list(schema.recommended_high_perf_vector()))
            if tuple(hp_q) not in init_seen:
                init_seen.add(tuple(hp_q))
                initial_list.append((hp_q, "seed_hp"))
        except Exception:
            pass
    if exhaustive:
        # Exhaustive cap: evaluate every unique canonical valid schedule ONCE (guaranteed global optimum!)
        for tup in itertools.product(*(range(sz) for sz in dims_vec)):
            cand = _canon(list(tup))
            tk = tuple(cand)
            if tk not in init_seen:
                init_seen.add(tk)
                initial_list.append((cand, "exhaustive"))
    elif run_random_baseline:
        rand_rng = random.Random(seed ^ 0x5A5A5A5A)
        rand_seen = set(init_seen)
        for _ in range(max(0, min(budget - 1, total_space - 1))):
            q_r = None
            for _try in range(200):
                cand = _canon([rand_rng.randrange(sz) for sz in dims_vec])
                if tuple(cand) not in rand_seen:
                    q_r = cand
                    rand_seen.add(tuple(cand))
                    break
            if q_r is None:
                break
            initial_list.append((q_r, "random"))

    # Compile only the first 256 upfront so GPUs start evaluating in <2s; stream the rest double-buffered!
    first_chunk = initial_list[:256]
    rem_initial = initial_list[256:]
    cb_initial = _lower_and_compile_batch(cv0, arch_cc, first_chunk, nvrtc_threads)
    return _PreparedCampaign(
        prog=prog, spec_hash=spec_hash, cv0=cv0, dims_vec=dims_vec, default_q=default_q,
        total_space=total_space, exhaustive=exhaustive, bench_shapes=b_shapes,
        hd_al=hd_al, hd_ir=hd_ir, hd_un=hd_un, hd_bns=hd_bns, cb_initial=cb_initial,
        remaining_initial=rem_initial,
    )


def _compile_batch_parallel(
    compile_pool: Optional[Any],
    base_cv: CompiledVariant,
    arch_cc: int,
    batch: List[Tuple[List[int], str]],
    nvrtc_threads: int,
    n_shards: int = 4,
) -> _CompiledBatch:
    """Split a large batch across multiple GIL-free worker processes so Python lowering + fat-CUBIN NVRTC scale linearly!"""
    if compile_pool is None or len(batch) < 24:
        return _lower_and_compile_batch(base_cv, arch_cc, batch, nvrtc_threads)
    shards = min(n_shards, max(1, len(batch) // 12))
    chunk = (len(batch) + shards - 1) // shards
    sub_thr = max(2, nvrtc_threads // shards)
    futs: List[Tuple[int, Future]] = []
    for s0 in range(0, len(batch), chunk):
        sub = batch[s0:s0 + chunk]
        futs.append((s0, compile_pool.submit(_lower_and_compile_batch, base_cv, arch_cc, sub, sub_thr)))

    all_groups: List[_FatCubinGroup] = []
    all_failed: List[Tuple[int, List[int], str, Optional[CompiledVariant], str]] = []
    for offset, fut in futs:
        cb = fut.result()
        for grp in cb.groups:
            shifted = [(idx + offset, q, tag, kn, cv, err) for idx, q, tag, kn, cv, err in grp.members]
            all_groups.append(_FatCubinGroup(cubin_bytes=grp.cubin_bytes, members=shifted))
        for idx, q, tag, cv, err in cb.failed_items:
            all_failed.append((idx + offset, q, tag, cv, err))
    return _CompiledBatch(n_total=len(batch), groups=all_groups, failed_items=all_failed)


def _execute_compiled_batch_on_gpu(
    ctx: PersistentGpuContext,
    cb: _CompiledBatch,
    fix_al: GpuFixture,
    fix_ir: GpuFixture,
    fix_bns: Sequence[GpuFixture],
    screen_iters: int,
    confirm_iters: int,
    cur_best_ms: float,
) -> List[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes], str]]:
    """GPU stage: fat-CUBIN module loads + GPU-side audits + two-stage adaptive multi-shape geomean timing."""
    slot_out: List[Optional[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes], str]]] = [None] * cb.n_total
    stage_names = {1: "CUBIN", 2: "SPILL", 3: "ALIGNED", 4: "IRREGULAR", 5: "BENCH"}

    for idx, q, tag, cv, err in cb.failed_items:
        slot_out[idx] = (ScheduleEval(
            q_vec=q, source=tag, passed=False, fail_reason=err,
            schedule_dict=cv.schema.unpack(q) if cv else None,
        ), None, None, "")

    running_best = cur_best_ms
    for grp in cb.groups:
        if grp.cubin_bytes is None or not grp.members:
            continue
        knames = [m[3] for m in grp.members]
        cvs = [m[4] for m in grp.members]
        res_list = eval_fat_cubin_group(
            ctx, grp.cubin_bytes, knames, cvs,
            fix_aligned=fix_al, fix_irregular=fix_ir, fix_benches=fix_bns,
            tol=fix_al.tol, screen_iters=screen_iters, confirm_iters=confirm_iters,
            cur_best_ms=running_best,
        )
        for (idx, q, tag, kn, cv, _err), res in zip(grp.members, res_list):
            detail = res.detail.decode("utf-8", errors="replace").strip()
            nb = int(res.n_bench)
            per_shape = [round(float(res.shape_ms[bi]), 5) for bi in range(nb)] if res.passed else None
            ev = ScheduleEval(
                q_vec=list(cv.q_vec),
                source=tag,
                passed=bool(res.passed),
                cand_ms=float(res.cand_ms) if res.passed else float("inf"),
                shape_ms=per_shape,
                regs=int(res.regs),
                spill_bytes=int(res.spill_bytes),
                smem_bytes=int(cv.km.launch.dynamic_smem_bytes),
                max_err_aligned=float(res.max_err_aligned),
                max_err_irregular=float(res.max_err_irregular),
                compile_ms=cv.compile_ms,
                fail_reason="" if res.passed else f"{stage_names.get(res.fail_stage, 'ERR')}:{detail}",
                schedule_dict=cv.schema.unpack(cv.q_vec),
            )
            if res.passed and ev.cand_ms < running_best:
                running_best = ev.cand_ms
            slot_out[idx] = (ev, cv if res.passed else None, grp.cubin_bytes if res.passed else None, kn)

    return [x for x in slot_out if x is not None]


def _finalize_and_verify_strict(
    *,
    prog: Any,
    spec_path: Path,
    spec_hash: str,
    out_prefix: str,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    n_coords: int,
    total_space: int,
    budget: int,
    exhaustive: bool,
    verify_dims_aligned: Dict[str, int],
    verify_dims_irregular: Dict[str, int],
    verify_dims_unseen: Dict[str, int],
    bench_shapes: List[Dict[str, int]],
    seed_ev: ScheduleEval,
    rand_best: ScheduleEval,
    best_ev: ScheduleEval,
    best_cv: Optional[CompiledVariant],
    evo_evals: List[ScheduleEval],
    total_tier1_evals: int,
    gpu_wall_s: float,
    t_gpu_active: float,
    optimize: bool,
    verify_strict: bool,
    sampler: str = "pt_emc",
) -> Dict[str, Any]:
    """Runs off the GPU thread (on async Lean 4 pool): proves strict_v1 and writes artifacts & JSON report."""
    if best_ev.passed and best_cv is not None and verify_strict:
        cv_strict = compile_bean_cuda(
            prog, dtype=dtype, mode_consts=mode_consts, q_vec=best_ev.q_vec,
            optimize=optimize, verify_strict=True,
        )
        best_ev.strict_v1_ok = cv_strict.strict_v1_ok
        best_cv = cv_strict

    pareto = _compute_pareto(evo_evals)
    # Extract per-shape regime champions (for optional WorkloadRule regime-routed Pareto bundle export!)
    regime_champions: List[Dict[str, Any]] = []
    valid_evs = [e for e in evo_evals if e.passed and e.shape_ms]
    for si, sh in enumerate(bench_shapes):
        if not valid_evs:
            continue
        best_si = min(valid_evs, key=lambda e: e.shape_ms[si])
        regime_champions.append({
            "shape": sh,
            "best_ms": best_si.shape_ms[si],
            "q_vec": best_si.q_vec,
            "schedule_dict": best_si.schedule_dict,
            "geomean_ms": round(best_si.cand_ms, 5),
        })

    evals_per_sec = total_tier1_evals / max(gpu_wall_s, 1e-6)
    gpu_duty_pct = 100.0 * t_gpu_active / max(gpu_wall_s, 1e-6)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    cu_out = CHECKPOINTS_DIR / f"{out_prefix}_best.cu"
    gbean_out = CHECKPOINTS_DIR / f"{out_prefix}_best.gbean"
    json_out = CHECKPOINTS_DIR / f"{out_prefix}_report.json"

    gbean_written = False
    if best_cv is not None:
        cu_out.write_text(best_cv.cuda_src, encoding="utf-8")
        try:
            gbean_out.write_text(
                encode_to_gbean_v2(best_cv.orig_prog, schedules={"cuda": best_ev.q_vec}),
                encoding="utf-8",
            )
            gbean_written = True
        except Exception:
            # Some newer Bean v0.4 ops (e.g., unpack_f4_lo in FP4 GEMV) are not yet in bean_gbean_v2 opcode tables.
            gbean_written = False

    speedup_vs_seed = (seed_ev.cand_ms / best_ev.cand_ms) if (seed_ev.passed and best_ev.passed and best_ev.cand_ms > 0) else 0.0
    speedup_vs_rand = (rand_best.cand_ms / best_ev.cand_ms) if (rand_best.passed and best_ev.passed and best_ev.cand_ms > 0) else 0.0

    report = {
        "out_prefix": out_prefix,
        "spec_path": str(spec_path.relative_to(REPO_ROOT)) if spec_path.is_relative_to(REPO_ROOT) else str(spec_path),
        "spec_hash": spec_hash,
        "dtype": dtype or "native",
        "mode_consts": mode_consts or {},
        "schema_dim": n_coords,
        "total_space": total_space,
        "budget": budget,
        "sampler": "exhaustive" if exhaustive else sampler,
        "exhaustive_global_opt": exhaustive,
        "gpu_wall_s": round(gpu_wall_s, 3),
        "tier1_evals": total_tier1_evals,
        "evals_per_sec": round(evals_per_sec, 2),
        "gpu_duty_pct": round(gpu_duty_pct, 1),
        "dims": {
            "aligned": verify_dims_aligned,
            "irregular": verify_dims_irregular,
            "unseen": verify_dims_unseen,
            "bench_shapes": bench_shapes,
        },
        "seed": asdict(seed_ev),
        "matched_random_best": asdict(rand_best),
        "evolved_best": asdict(best_ev),
        "regime_champions": regime_champions,
        "speedup_vs_seed": round(speedup_vs_seed, 4),
        "speedup_vs_matched_random": round(speedup_vs_rand, 4),
        "pareto_front": [asdict(p) for p in pareto[:10]],
        "artifacts": {
            "cu": str(cu_out.relative_to(REPO_ROOT)),
            "gbean": str(gbean_out.relative_to(REPO_ROOT)) if gbean_written else None,
        },
    }
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mode_tag = "EXHAUST" if exhaustive else f"{sampler.upper()}:{budget}"
    nsh_tag = f"{len(bench_shapes)}sh"
    print(f"  [DONE {out_prefix:26s} {mode_tag:7s} {nsh_tag}] Seed={seed_ev.cand_ms:.4f}ms | Best={best_ev.cand_ms:.4f}ms "
          f"({speedup_vs_seed:.3f}x seed) | strict_v1={best_ev.strict_v1_ok} | "
          f"{total_tier1_evals:4d} evals in {gpu_wall_s:4.2f}s ({evals_per_sec:5.1f} evals/s, GPU duty={gpu_duty_pct:.0f}%)")
    return report


def evolve_bean_kernel(
    spec_path: Path,
    out_prefix: str,
    *,
    dtype: Optional[str] = None,
    mode_consts: Optional[Dict[str, int]] = None,
    verify_dims_aligned: Dict[str, int],
    verify_dims_irregular: Dict[str, int],
    verify_dims_unseen: Dict[str, int],
    bench_dims: Optional[Dict[str, int]] = None,
    bench_shapes: Optional[Sequence[Dict[str, int]]] = None,
    scalar_overrides: Optional[Dict[str, Any]] = None,
    budget: int = 4096,
    bench_iters: int = 25,
    screen_iters: int = 5,
    gpu_id: int = 0,
    seed: int = 20261220,
    optimize: bool = True,
    verify_strict: bool = True,
    allow_fast_math: bool = False,
    batch_size: int = 64,
    run_random_baseline: bool = True,
    sampler: str = "pt_emc",
    nvrtc_threads: Optional[int] = None,
    persistent_ctx: Optional[PersistentGpuContext] = None,
    prepared: Optional[_PreparedCampaign] = None,
    lean_pool: Optional[ThreadPoolExecutor] = None,
    compile_pool: Optional[Any] = None,
    warm_start_schedules: Optional[Sequence[Dict[str, Any]]] = None,
) -> Any:
    """Run fat-CUBIN multi-shape geomean PT-EMC (or PT-DHMC) + MAP-Elites evolution on ANY `.bean`/`.gbean` spec."""
    if load_worker_lib() is None:
        raise RuntimeError("Missing build/libcubean_evo_worker.so — run `make build/libcubean_evo_worker.so`.")

    eff_shapes = list(bench_shapes) if bench_shapes else ([bench_dims] if bench_dims else [])
    if not eff_shapes:
        raise ValueError("Must supply either `bench_shapes` or `bench_dims`.")

    eff_threads = nvrtc_threads if nvrtc_threads is not None else max(4, min((os.cpu_count() or 8) // 2, 16))
    owns_ctx = persistent_ctx is None
    ctx = persistent_ctx if persistent_ctx is not None else PersistentGpuContext(gpu_id)

    prep = prepared if prepared is not None else _prepare_campaign_on_cpu(
        spec_path, arch_cc=ctx.arch_cc, dtype=dtype, mode_consts=mode_consts,
        verify_dims_aligned=verify_dims_aligned, verify_dims_irregular=verify_dims_irregular,
        verify_dims_unseen=verify_dims_unseen, bench_shapes=eff_shapes,
        scalar_overrides=scalar_overrides, budget=budget, seed=seed,
        optimize=optimize, verify_strict=verify_strict, allow_fast_math=allow_fast_math,
        nvrtc_threads=eff_threads, run_random_baseline=run_random_baseline,
    )

    t_gpu_wall_start = time.perf_counter()
    dims_vec = prep.dims_vec
    n_coords = len(dims_vec)
    default_q = prep.default_q
    rng = random.Random(seed)
    eff_screen = min(screen_iters, bench_iters)

    fix_al = GpuFixture(ctx, None, host_data=prep.hd_al)
    fix_ir = GpuFixture(ctx, None, host_data=prep.hd_ir)
    fix_un = GpuFixture(ctx, None, host_data=prep.hd_un)
    fix_bns = [GpuFixture(ctx, None, host_data=hd) for hd in prep.hd_bns]

    t_gpu_active = 0.0
    total_tier1_evals = 0

    try:
        # 1. Execute prefetched initial batch + stream any remaining initial schedules double-buffered!
        rem_q = list(prep.remaining_initial)
        with ThreadPoolExecutor(max_workers=1) as init_bg:
            next_init_fut: Optional[Future] = None
            if rem_q and compile_pool is not None:
                nxt_chunk = rem_q[:256]
                rem_q = rem_q[256:]
                next_init_fut = init_bg.submit(
                    _compile_batch_parallel, compile_pool, prep.cv0, ctx.arch_cc, nxt_chunk, eff_threads, 4
                )

            tg0 = time.perf_counter()
            res_init = _execute_compiled_batch_on_gpu(
                ctx, prep.cb_initial, fix_al, fix_ir, fix_bns, eff_screen, bench_iters, float("inf"),
            )
            t_gpu_active += time.perf_counter() - tg0
            total_tier1_evals += len(res_init)

            seed_ev, seed_cv, seed_cubin, seed_kname = res_init[0]
            rand_best = seed_ev
            best_ev, best_cv, best_cubin, best_kname = seed_ev, seed_cv, seed_cubin, seed_kname
            hp_seed_ev: Optional[ScheduleEval] = None
            evo_evals: List[ScheduleEval] = [seed_ev]

            def _ingest_init_results(batch_res: List[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes], str]]) -> None:
                nonlocal rand_best, best_ev, best_cv, best_cubin, best_kname, hp_seed_ev
                if prep.exhaustive:
                    for ev_x, cv_x, cb_x, kn_x in batch_res:
                        evo_evals.append(ev_x)
                        if ev_x.passed and (not best_ev.passed or ev_x.cand_ms < best_ev.cand_ms):
                            best_ev, best_cv, best_cubin, best_kname = ev_x, cv_x, cb_x, kn_x
                    rand_best = best_ev
                else:
                    for ev_r, cv_r, cb_r, kn_r in batch_res:
                        if ev_r.source == "seed_hp":
                            hp_seed_ev = ev_r
                            if ev_r.passed and (not best_ev.passed or ev_r.cand_ms < best_ev.cand_ms):
                                best_ev, best_cv, best_cubin, best_kname = ev_r, cv_r, cb_r, kn_r
                        elif ev_r.passed and (not rand_best.passed or ev_r.cand_ms < rand_best.cand_ms):
                            rand_best = ev_r

            _ingest_init_results(res_init[1:])

            while next_init_fut is not None or rem_q:
                if next_init_fut is not None:
                    cb_chunk = next_init_fut.result()
                    next_init_fut = None
                else:
                    nxt_chunk = rem_q[:256]
                    rem_q = rem_q[256:]
                    cb_chunk = _compile_batch_parallel(compile_pool, prep.cv0, ctx.arch_cc, nxt_chunk, eff_threads, 4)
                if rem_q:
                    nxt_chunk = rem_q[:256]
                    rem_q = rem_q[256:]
                    next_init_fut = init_bg.submit(
                        _compile_batch_parallel, compile_pool, prep.cv0, ctx.arch_cc, nxt_chunk, eff_threads, 4
                    )
                cur_ref_ms = best_ev.cand_ms if (prep.exhaustive and best_ev.passed) else (rand_best.cand_ms if rand_best.passed else float("inf"))
                tg_c = time.perf_counter()
                chunk_res = _execute_compiled_batch_on_gpu(
                    ctx, cb_chunk, fix_al, fix_ir, fix_bns, eff_screen, bench_iters, cur_ref_ms,
                )
                t_gpu_active += time.perf_counter() - tg_c
                total_tier1_evals += len(chunk_res)
                _ingest_init_results(chunk_res)

        if not prep.exhaustive:

            # 2. Double-Buffered PT-EMC (Liang & Wong Evolutionary Monte Carlo) / PT-DHMC + MAP-Elites Evolution
            evo_seen = {tuple(default_q)}
            niches: Dict[Tuple[int, int], ScheduleEval] = {}
            top_elites: List[ScheduleEval] = []
            coord_sum: List[List[float]] = [[0.0] * sz for sz in dims_vec]
            coord_cnt: List[List[int]] = [[0] * sz for sz in dims_vec]
            coord_fail: List[List[int]] = [[0] * sz for sz in dims_vec]
            coord_tot: List[List[int]] = [[0] * sz for sz in dims_vec]
            passed_cnt = 0
            passed_lm_sum = 0.0

            # Precompute AST-node blocks, categorical flags, and interacting coordinate pairs for PT-EMC
            knobs = prep.cv0.schema.knobs
            node_to_coords: Dict[str, List[int]] = {}
            is_categorical: List[bool] = []
            for ci, kn in enumerate(knobs):
                node_to_coords.setdefault(kn.node_id, []).append(ci)
                is_cat = (
                    (len(kn.values) > 0 and isinstance(kn.values[0], str))
                    or kn.field in ("reduce_mode", "mma_mode", "mma_order", "math_mode")
                )
                is_categorical.append(is_cat)
            node_blocks: List[List[int]] = list(node_to_coords.values())
            active_coords: List[int] = [d for d in range(n_coords) if dims_vec[d] > 1]

            # Pairwise interaction table: same-node pairs + p0 cross-node pairs (capped at 48 for O(1) speed!)
            inter_pairs: List[Tuple[int, int]] = []
            p0_coords = node_to_coords.get(knobs[0].node_id, []) if knobs else []
            for blk_cs in node_blocks:
                for i_a in range(len(blk_cs)):
                    for i_b in range(i_a + 1, len(blk_cs)):
                        ca, cb = blk_cs[i_a], blk_cs[i_b]
                        if dims_vec[ca] > 1 and dims_vec[cb] > 1:
                            inter_pairs.append((ca, cb))
            for ca in p0_coords:
                if dims_vec[ca] <= 1:
                    continue
                for cb in active_coords:
                    if cb > ca and (ca, cb) not in inter_pairs and len(inter_pairs) < 48:
                        inter_pairs.append((ca, cb))
            pair_sum: List[Dict[Tuple[int, int], float]] = [{} for _ in inter_pairs]
            pair_cnt: List[Dict[Tuple[int, int], int]] = [{} for _ in inter_pairs]

            def _record_evo(ev: ScheduleEval) -> None:
                nonlocal passed_cnt, passed_lm_sum
                evo_evals.append(ev)
                for d, v in enumerate(ev.q_vec):
                    coord_tot[d][v] += 1
                    if not ev.passed:
                        coord_fail[d][v] += 1
                if not ev.passed:
                    return
                n_key = (int(ev.regs // 32), int(ev.smem_bytes // 4096))
                if n_key not in niches or ev.cand_ms < niches[n_key].cand_ms:
                    niches[n_key] = ev
                top_elites.append(ev)
                if len(top_elites) > 32:
                    top_elites.sort(key=lambda x: x.cand_ms)
                    del top_elites[24:]
                lm = math.log(max(ev.cand_ms, 1e-6))
                passed_cnt += 1
                passed_lm_sum += lm
                mean_lm = passed_lm_sum / passed_cnt
                for d, v in enumerate(ev.q_vec):
                    coord_sum[d][v] += lm
                    coord_cnt[d][v] += 1
                for pi, (da, db) in enumerate(inter_pairs):
                    key = (ev.q_vec[da], ev.q_vec[db])
                    ca_n = coord_cnt[da][key[0]]
                    cb_n = coord_cnt[db][key[1]]
                    pred_add = (
                        mean_lm
                        + 0.45 * (coord_sum[da][key[0]] / ca_n - mean_lm)
                        + 0.45 * (coord_sum[db][key[1]] / cb_n - mean_lm)
                    )
                    resid = lm - pred_add
                    pair_sum[pi][key] = pair_sum[pi].get(key, 0.0) + resid
                    pair_cnt[pi][key] = pair_cnt[pi].get(key, 0) + 1

            def _surrogate_energy(q: List[int]) -> float:
                mean_lm = passed_lm_sum / passed_cnt if passed_cnt > 0 else 0.0
                e = mean_lm
                for d, v in enumerate(q):
                    c = coord_cnt[d][v]
                    tot = coord_tot[d][v]
                    if c > 0:
                        e += 0.45 * (coord_sum[d][v] / c - mean_lm)
                    else:
                        e -= 0.06
                    if tot >= 3:
                        fail_rate = coord_fail[d][v] / tot
                        if fail_rate > 0.25:
                            e += 1.5 * fail_rate
                    e -= 0.03 / math.sqrt(1.0 + tot)
                if passed_cnt >= 16 and inter_pairs:
                    for pi, (da, db) in enumerate(inter_pairs):
                        key = (q[da], q[db])
                        pc = pair_cnt[pi].get(key, 0)
                        if pc >= 2:
                            e += 0.25 * (pair_sum[pi][key] / pc)
                return e

            if seed_ev.passed:
                _record_evo(seed_ev)
                evo_evals.pop()
            # Also fold Bean v0.3 high-perf preset seed (`seed_hp`) into the evolved pool so PT-EMC starts from the v0.3 TC-MMA basin!
            if hp_seed_ev is not None:
                evo_seen.add(tuple(hp_seed_ev.q_vec))
                if hp_seed_ev.passed:
                    _record_evo(hp_seed_ev)

            remaining = min(budget, prep.total_space) - 1

            if sampler == "pt_emc":
                # --- Persistent Multi-Temperature Parallel Tempering + Evolutionary Monte Carlo (Liang & Wong) ---
                n_rep = 12
                emc_temps = [0.015 * ((1.50 / 0.015) ** (r / max(1, n_rep - 1))) for r in range(n_rep)]
                emc_betas = [1.0 / t for t in emc_temps]
                init_anchor = best_ev if best_ev.passed else seed_ev
                anchor_q = list(init_anchor.q_vec) if init_anchor.passed else list(default_q)
                rep_q: List[List[int]] = [list(anchor_q) for _ in range(n_rep)]
                init_e = math.log(max(init_anchor.cand_ms, 1e-6)) if init_anchor.passed else 6.0
                rep_e: List[float] = [init_e] * n_rep

                warm_qs: List[List[int]] = []
                if warm_start_schedules:
                    for ov in warm_start_schedules:
                        q_w = list(default_q)
                        for ci, kn in enumerate(knobs):
                            k_full = f"{kn.node_id}.{kn.field}"
                            val = ov.get(k_full, ov.get(kn.field))
                            if val is not None and val in kn.values:
                                q_w[ci] = kn.values.index(val)
                        if q_w != anchor_q and q_w not in warm_qs:
                            warm_qs.append(q_w)

                # Seed cold/mid replicas from warm-starts + local kicks, and upper replicas uniformly across the whole space
                # so PT-EMC escapes local seed basins on large (>10k) schedule spaces (e.g., TC GEMM)!
                for ri in range(1, n_rep):
                    if ri - 1 < len(warm_qs):
                        rep_q[ri] = list(warm_qs[ri - 1])
                    elif prep.total_space > 5000 and ri >= n_rep // 2:
                        rep_q[ri] = [rng.randrange(sz) for sz in dims_vec]
                    else:
                        n_kick = max(1, min(len(active_coords), 1 + ri // 2))
                        for d in (rng.sample(active_coords, n_kick) if active_coords else []):
                            rep_q[ri][d] = rng.randrange(dims_vec[d])
                    rep_e[ri] = 6.0

                # Starts are installed before validation. Replace rejected copies as
                # soon as there is a measured alternative, regardless of batch order.
                failed_starts: set[Tuple[int, ...]] = set()

                def _retire_failed_starts(evals: Iterable[Optional[ScheduleEval]]) -> None:
                    for ev in evals:
                        if ev is not None and not ev.passed and ev.q_vec in rep_q:
                            failed_starts.add(tuple(ev.q_vec))
                    if failed_starts and best_ev.passed:
                        for idx, q in enumerate(rep_q):
                            if tuple(q) in failed_starts:
                                rep_q[idx] = list(best_ev.q_vec)
                                rep_e[idx] = math.log(max(best_ev.cand_ms, 1e-6))
                        failed_starts.clear()

                _retire_failed_starts((seed_ev, hp_seed_ev))
                batch_meta_map: Dict[Tuple[int, ...], Tuple[str, int, int, int]] = {}
                next_pair_id = 0

                def _emc_crossover_pair(qa: List[int], qb: List[int]) -> Tuple[List[int], List[int]]:
                    """Symmetric AST-node-block exchange crossover (or 1-point / uniform if < 2 node blocks)."""
                    c1, c2 = list(qa), list(qb)
                    if len(node_blocks) >= 2 and rng.random() < 0.70:
                        k_swap = rng.randint(1, len(node_blocks) - 1)
                        chosen_blks = rng.sample(node_blocks, k_swap)
                        for blk_cs in chosen_blks:
                            for d in blk_cs:
                                c1[d], c2[d] = c2[d], c1[d]
                    elif n_coords >= 2:
                        if rng.random() < 0.5:
                            cut = rng.randint(1, n_coords - 1)
                            c1[cut:], c2[cut:] = qb[cut:], qa[cut:]
                        else:
                            for d in range(n_coords):
                                if rng.random() < 0.5:
                                    c1[d], c2[d] = c2[d], c1[d]
                    return c1, c2

                def _emc_snooker(qi: List[int], anchor: List[int], temp: float) -> List[int]:
                    """Discrete Liang-Wong snooker move along line through (qi, anchor)."""
                    cand = list(qi)
                    stretch = rng.choice((-1, 1, 2)) if temp > 0.15 else rng.choice((1, 2))
                    for d in active_coords:
                        if qi[d] == anchor[d]:
                            if rng.random() < (0.08 if temp < 0.2 else 0.18):
                                cand[d] = rng.randrange(dims_vec[d])
                        elif is_categorical[d]:
                            if rng.random() < 0.55:
                                cand[d] = anchor[d]
                            elif rng.random() < 0.2:
                                cand[d] = rng.randrange(dims_vec[d])
                        else:
                            nv = qi[d] + stretch * (anchor[d] - qi[d])
                            cand[d] = max(0, min(dims_vec[d] - 1, nv))
                    return cand

                def _emc_gibbs_mutate(qi: List[int], temp: float) -> List[int]:
                    """Surrogate-guided Boltzmann-Gibbs mutation across 1..3 coordinates (categorical + ordinal safe)."""
                    cand = list(qi)
                    if not active_coords:
                        return cand
                    n_mut = 1 if (temp < 0.1 and rng.random() < 0.65) else rng.randint(1, min(3, len(active_coords)))
                    for d in rng.sample(active_coords, n_mut):
                        sz = dims_vec[d]
                        if passed_cnt >= 8 and rng.random() < 0.75:
                            es = []
                            orig_v = cand[d]
                            for v in range(sz):
                                cand[d] = v
                                es.append(_surrogate_energy(cand))
                            cand[d] = orig_v
                            emin = min(es)
                            eff_t = max(temp, 0.03)
                            ws = [math.exp(max(-40.0, -(ev_i - emin) / eff_t)) for ev_i in es]
                            tot_w = sum(ws)
                            r_u = rng.random() * tot_w
                            acc_w = 0.0
                            chosen = sz - 1
                            for v, w in enumerate(ws):
                                acc_w += w
                                if acc_w >= r_u:
                                    chosen = v
                                    break
                            cand[d] = chosen
                        else:
                            cand[d] = rng.randrange(sz)
                    return cand

                def _make_batch_emc(n_take: int) -> List[Tuple[List[int], str]]:
                    nonlocal next_pair_id
                    pool_cands: List[Tuple[float, List[int], str, Tuple[str, int, int, int]]] = []
                    pure_cands: List[Tuple[List[int], str, Tuple[str, int, int, int]]] = []
                    local_seen = set(evo_seen)
                    n_pure_target = max(1, n_take // 4)
                    n_screen_target = max(n_take * 3, n_take + 32)

                    if passed_cnt < 8:
                        for q_w in warm_qs:
                            t_w = tuple(q_w)
                            if t_w not in local_seen:
                                local_seen.add(t_w)
                                pure_cands.append((list(q_w), "emc_warm", ("mut", rng.randrange(n_rep), -1, -1)))
                        for ri in range(n_rep):
                            t_q = tuple(rep_q[ri])
                            if t_q not in local_seen:
                                local_seen.add(t_q)
                                pure_cands.append((list(rep_q[ri]), "emc_init", ("mut", ri, -1, -1)))
                        # On huge schedule spaces, inject stratified global explorers upfront so PT-EMC discovers global basins!
                        if prep.total_space > 5000 and len(evo_evals) <= 2:
                            n_glob = min(max(12, n_take // 2), max(1, n_take - len(pure_cands)))
                            for gi in range(n_glob):
                                q_g = [rng.randrange(sz) for sz in dims_vec]
                                t_g = tuple(q_g)
                                if t_g not in local_seen:
                                    local_seen.add(t_g)
                                    pure_cands.append((q_g, "emc_global", ("mut", n_rep // 2 + (gi % max(1, n_rep // 2)), -1, -1)))
                            n_pure_target = max(n_pure_target, len(pure_cands))

                    attempts = 0
                    max_attempts = max(n_screen_target * 6, 400)
                    elites_sorted = sorted(top_elites, key=lambda x: x.cand_ms) if top_elites else []
                    niche_list = sorted(niches.values(), key=lambda x: x.cand_ms) if niches else []

                    while (len(pool_cands) < n_screen_target or len(pure_cands) < n_pure_target) and attempts < max_attempts:
                        attempts += 1
                        mv = rng.random()
                        ri = rng.randrange(n_rep)
                        T_i = emc_temps[ri]

                        if mv < 0.40:
                            if niche_list and rng.random() < 0.35:
                                parent_b = list(niche_list[rng.randrange(len(niche_list))].q_vec)
                                rj = -1
                            elif elites_sorted and rng.random() < 0.35:
                                parent_b = list(elites_sorted[rng.randrange(min(len(elites_sorted), 8))].q_vec)
                                rj = -1
                            else:
                                rj = (ri + 1 + rng.randrange(n_rep - 1)) % n_rep
                                parent_b = rep_q[rj]
                            c1, c2 = _emc_crossover_pair(rep_q[ri], parent_b)
                            pid = next_pair_id if rj >= 0 else -1
                            if rj >= 0:
                                next_pair_id += 1
                            for child, tgt_r, oth_r in ((c1, ri, rj), (c2, rj if rj >= 0 else ri, ri)):
                                tc = tuple(child)
                                if tc not in local_seen:
                                    local_seen.add(tc)
                                    if len(pure_cands) < n_pure_target and tgt_r >= n_rep // 2:
                                        pure_cands.append((child, "emc_xover", ("xover", tgt_r, oth_r, pid)))
                                    else:
                                        pool_cands.append((_surrogate_energy(child), child, "emc_xover", ("xover", tgt_r, oth_r, pid)))
                        elif mv < 0.65:
                            if elites_sorted and rng.random() < 0.50:
                                anchor = list(elites_sorted[rng.randrange(min(len(elites_sorted), 6))].q_vec)
                            else:
                                rj = (ri + 1 + rng.randrange(n_rep - 1)) % n_rep
                                anchor = rep_q[rj]
                            child = _emc_snooker(rep_q[ri], anchor, T_i)
                            tc = tuple(child)
                            if tc not in local_seen:
                                local_seen.add(tc)
                                if len(pure_cands) < n_pure_target and ri >= n_rep // 2:
                                    pure_cands.append((child, "emc_snooker", ("snooker", ri, -1, -1)))
                                else:
                                    pool_cands.append((_surrogate_energy(child), child, "emc_snooker", ("snooker", ri, -1, -1)))
                        else:
                            base_q = rep_q[ri]
                            if niche_list and rng.random() < 0.25:
                                base_q = list(niche_list[rng.randrange(len(niche_list))].q_vec)
                            child = _emc_gibbs_mutate(base_q, T_i)
                            tc = tuple(child)
                            if tc not in local_seen:
                                local_seen.add(tc)
                                if len(pure_cands) < n_pure_target and ri >= n_rep // 2:
                                    pure_cands.append((child, "emc_mut", ("mut", ri, -1, -1)))
                                else:
                                    pool_cands.append((_surrogate_energy(child), child, "emc_mut", ("mut", ri, -1, -1)))

                    out_b: List[Tuple[List[int], str]] = []
                    for cand, tag, meta in pure_cands[:n_pure_target]:
                        if len(out_b) >= n_take:
                            break
                        tc = tuple(cand)
                        evo_seen.add(tc)
                        batch_meta_map[tc] = meta
                        out_b.append((cand, tag))
                    pool_cands.sort(key=lambda x: x[0])
                    for _se, cand, tag, meta in pool_cands:
                        if len(out_b) >= n_take:
                            break
                        tc = tuple(cand)
                        if tc in evo_seen:
                            continue
                        evo_seen.add(tc)
                        batch_meta_map[tc] = meta
                        out_b.append((cand, tag))
                    for _ in range(200):
                        if len(out_b) >= n_take:
                            break
                        cand = [rng.randrange(sz) for sz in dims_vec]
                        tc = tuple(cand)
                        if tc not in evo_seen:
                            evo_seen.add(tc)
                            batch_meta_map[tc] = ("mut", n_rep - 1, -1, -1)
                            out_b.append((cand, "explore"))
                    return out_b

                emc_round = 0

                def _update_emc_after_batch(batch_res: List[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes], str]]) -> None:
                    nonlocal emc_round
                    emc_round += 1
                    paired: Dict[int, List[Tuple[int, ScheduleEval, float]]] = {}
                    singles: List[Tuple[int, ScheduleEval, float]] = []
                    for ev, _, _, _ in batch_res:
                        tc = tuple(ev.q_vec)
                        mv, ri, rj, pid = batch_meta_map.pop(tc, ("mut", 0, -1, -1))
                        cand_e = math.log(max(ev.cand_ms, 1e-6)) if ev.passed else 6.0
                        if ev.passed and cand_e < rep_e[0]:
                            rep_q[0] = list(ev.q_vec)
                            rep_e[0] = cand_e
                        if mv == "xover" and pid >= 0 and 0 <= ri < n_rep and 0 <= rj < n_rep:
                            paired.setdefault(pid, []).append((ri, ev, cand_e))
                        elif 0 <= ri < n_rep:
                            singles.append((ri, ev, cand_e))

                    # Exact joint Liang-Wong pair MH acceptance for symmetric AST-node-block exchange pairs
                    for pid, items in paired.items():
                        if len(items) == 2 and items[0][0] != items[1][0]:
                            (r1, ev1, e1), (r2, ev2, e2) = items[0], items[1]
                            la = -emc_betas[r1] * (e1 - rep_e[r1]) - emc_betas[r2] * (e2 - rep_e[r2])
                            if ev1.passed and ev2.passed and (la >= 0.0 or math.log(max(rng.random(), 1e-12)) < la):
                                rep_q[r1], rep_e[r1] = list(ev1.q_vec), e1
                                rep_q[r2], rep_e[r2] = list(ev2.q_vec), e2
                        else:
                            singles.extend(items)

                    # Exact single-replica MH updates (snooker, Gibbs mutation, elite crossover)
                    for ri, ev, cand_e in singles:
                        de = cand_e - rep_e[ri]
                        if ev.passed and (de <= 0.0 or math.log(max(rng.random(), 1e-12)) < -emc_betas[ri] * de):
                            rep_q[ri] = list(ev.q_vec)
                            rep_e[ri] = cand_e

                    _retire_failed_starts(ev for ev, _, _, _ in batch_res)

                    # Exact Parallel Tempering replica exchange (2 even/odd sweeps on TRUE GPU energies)
                    for sw in range(2):
                        for ri in range((emc_round + sw) % 2, n_rep - 1, 2):
                            la = (emc_betas[ri] - emc_betas[ri + 1]) * (rep_e[ri] - rep_e[ri + 1])
                            if la >= 0.0 or math.log(max(rng.random(), 1e-12)) < la:
                                rep_q[ri], rep_q[ri + 1] = rep_q[ri + 1], rep_q[ri]
                                rep_e[ri], rep_e[ri + 1] = rep_e[ri + 1], rep_e[ri]

                _make_batch = _make_batch_emc
                _post_batch_hook = _update_emc_after_batch

            else:
                # --- Legacy PT-DHMC Sampler (retained for controlled A/B benchmarking against PT-EMC) ---
                def _propose_pt_dhmc(cur_best_q: List[int]) -> Tuple[List[int], str]:
                    temps = [0.02, 0.05, 0.12, 0.25, 0.5, 0.9, 1.5, 2.5]
                    replicas = [list(cur_best_q) for _ in temps]
                    for ri in range(1, len(replicas)):
                        for _ in range(ri):
                            d = rng.randrange(n_coords)
                            replicas[ri][d] = rng.randrange(dims_vec[d])
                    energies = [_surrogate_energy(q) for q in replicas]
                    best_prop: Optional[List[int]] = None
                    best_e = float("inf")
                    for step in range(4):
                        for ri, T in enumerate(temps):
                            q = replicas[ri]
                            e = energies[ri]
                            order = list(range(n_coords))
                            rng.shuffle(order)
                            for d in order:
                                if dims_vec[d] <= 1:
                                    continue
                                mom = -math.log(max(rng.random(), 1e-9))
                                direction = 1 if rng.random() < 0.5 else -1
                                ov = q[d]
                                nv = ov + direction
                                if nv < 0 or nv >= dims_vec[d]:
                                    continue
                                q[d] = nv
                                pe = _surrogate_energy(q)
                                du = (pe - e) / T
                                if mom > du:
                                    e = pe
                                    if tuple(q) not in evo_seen and pe < best_e:
                                        best_e = pe
                                        best_prop = list(q)
                                else:
                                    q[d] = ov
                            energies[ri] = e
                        for ri in range(step % 2, len(temps) - 1, 2):
                            la = (energies[ri] - energies[ri + 1]) * (1.0 / temps[ri] - 1.0 / temps[ri + 1])
                            if la >= 0.0 or math.log(max(rng.random(), 1e-9)) < la:
                                replicas[ri], replicas[ri + 1] = replicas[ri + 1], replicas[ri]
                                energies[ri], energies[ri + 1] = energies[ri + 1], energies[ri]
                    if best_prop is not None:
                        return best_prop, "dhmc"
                    if niches:
                        elites = sorted(niches.values(), key=lambda x: x.cand_ms)
                        base = list(elites[rng.randrange(min(len(elites), 3))].q_vec)
                        for _ in range(100):
                            cand = list(base)
                            d = rng.randrange(n_coords)
                            if dims_vec[d] > 1:
                                cand[d] = (cand[d] + 1 + rng.randrange(dims_vec[d] - 1)) % dims_vec[d]
                            if tuple(cand) not in evo_seen:
                                return cand, "mut"
                    for _ in range(200):
                        cand = [rng.randrange(sz) for sz in dims_vec]
                        if tuple(cand) not in evo_seen:
                            return cand, "explore"
                    return [], "exhausted"

                step_i = 0

                def _make_batch_dhmc(n_take: int) -> List[Tuple[List[int], str]]:
                    nonlocal step_i
                    out_b: List[Tuple[List[int], str]] = []
                    for _ in range(n_take):
                        step_i += 1
                        if step_i % 4 == 3 and len(niches) >= 2:
                            elites = sorted(niches.values(), key=lambda x: x.cand_ms)
                            qa = elites[rng.randrange(min(len(elites), 4))].q_vec
                            qb = elites[rng.randrange(len(elites))].q_vec
                            cand = [qa[d] if rng.random() < 0.5 else qb[d] for d in range(n_coords)]
                            if tuple(cand) in evo_seen:
                                cand, tag = _propose_pt_dhmc(best_ev.q_vec)
                            else:
                                tag = "xover"
                        else:
                            cand, tag = _propose_pt_dhmc(best_ev.q_vec)
                        if not cand or tuple(cand) in evo_seen:
                            break
                        evo_seen.add(tuple(cand))
                        out_b.append((cand, tag))
                    return out_b

                _make_batch = _make_batch_dhmc
                _post_batch_hook = None

            with ThreadPoolExecutor(max_workers=1) as bg_coord:
                cur_batch = _make_batch(min(batch_size, remaining))
                remaining -= len(cur_batch)
                cur_fut: Optional[Future] = (
                    bg_coord.submit(_compile_batch_parallel, compile_pool, prep.cv0, ctx.arch_cc, cur_batch, eff_threads, 4)
                    if cur_batch else None
                )
                while cur_fut is not None:
                    cb = cur_fut.result()
                    next_batch = _make_batch(min(batch_size, remaining)) if remaining > 0 else []
                    remaining -= len(next_batch)
                    next_fut = (
                        bg_coord.submit(_compile_batch_parallel, compile_pool, prep.cv0, ctx.arch_cc, next_batch, eff_threads, 4)
                        if next_batch else None
                    )

                    tg0 = time.perf_counter()
                    batch_res = _execute_compiled_batch_on_gpu(
                        ctx, cb, fix_al, fix_ir, fix_bns, eff_screen, bench_iters, best_ev.cand_ms,
                    )
                    t_gpu_active += time.perf_counter() - tg0
                    total_tier1_evals += len(batch_res)

                    for (ev, cv, cubin_b, kn_b) in batch_res:
                        _record_evo(ev)
                        if ev.passed and (not best_ev.passed or ev.cand_ms < best_ev.cand_ms):
                            best_ev, best_cv, best_cubin, best_kname = ev, cv, cubin_b, kn_b
                    if _post_batch_hook is not None:
                        _post_batch_hook(batch_res)
                    cur_fut = next_fut

        # 3. Held-out Unseen Shape Confirmation on GPU (reuses ALREADY-COMPILED fat CUBIN — 0 ms recompile!)
        if best_ev.passed and best_cv is not None and best_cubin is not None:
            tg0 = time.perf_counter()
            res_un = eval_fat_cubin_group(
                ctx, best_cubin, [best_kname], [best_cv],
                fix_aligned=fix_un, fix_irregular=None, fix_benches=(),
                tol=fix_un.tol, screen_iters=0, confirm_iters=0, cur_best_ms=float("inf"),
            )[0]
            t_gpu_active += time.perf_counter() - tg0
            best_ev.max_err_unseen = float(res_un.max_err_aligned)
            if not res_un.passed:
                best_ev.passed = False
                best_ev.fail_reason = f"UNSEEN_FAIL:{res_un.detail.decode('utf-8', errors='replace')}"
    finally:
        fix_al.close()
        fix_ir.close()
        fix_un.close()
        for fb in fix_bns:
            fb.close()
        if owns_ctx:
            ctx.close()

    gpu_wall_s = time.perf_counter() - t_gpu_wall_start
    fin_kwargs = dict(
        prog=prep.prog, spec_path=spec_path, spec_hash=prep.spec_hash, out_prefix=out_prefix,
        dtype=dtype, mode_consts=mode_consts, n_coords=n_coords, total_space=prep.total_space,
        budget=budget, exhaustive=prep.exhaustive,
        verify_dims_aligned=verify_dims_aligned, verify_dims_irregular=verify_dims_irregular,
        verify_dims_unseen=verify_dims_unseen, bench_shapes=prep.bench_shapes,
        seed_ev=seed_ev, rand_best=rand_best, best_ev=best_ev, best_cv=best_cv,
        evo_evals=evo_evals, total_tier1_evals=total_tier1_evals,
        gpu_wall_s=gpu_wall_s, t_gpu_active=t_gpu_active, optimize=optimize,
        verify_strict=verify_strict, sampler=sampler,
    )
    if lean_pool is not None:
        return lean_pool.submit(_finalize_and_verify_strict, **fin_kwargs)
    return _finalize_and_verify_strict(**fin_kwargs)


def evolve_campaigns_multi_gpu(
    campaigns: Sequence[Dict[str, Any]],
    *,
    gpu_ids: Sequence[int] = (0, 1),
    nvrtc_threads_per_gpu: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Ultra-high-throughput multi-GPU runner with fat-CUBIN GIL-free prefetch + async Lean 4 verification."""
    n_gpus = max(1, len(gpu_ids))
    per_gpu_thr = nvrtc_threads_per_gpu or max(4, (os.cpu_count() or 8) // (n_gpus + 1))

    import multiprocessing as _mp
    mp_ctx = _mp.get_context("fork")
    n_cpu_procs = min(8, max(4, (os.cpu_count() or 8) // 4))
    per_gpu_thr = nvrtc_threads_per_gpu or max(8, (os.cpu_count() or 8) // n_gpus)
    compile_proc_pool = ProcessPoolExecutor(max_workers=n_cpu_procs, mp_context=mp_ctx)
    list(compile_proc_pool.map(int, range(n_cpu_procs)))

    ctxs = [PersistentGpuContext(gid) for gid in gpu_ids]
    arch_cc = ctxs[0].arch_cc

    ready_q: "queue.Queue[Optional[Tuple[int, Dict[str, Any], _PreparedCampaign]]]" = queue.Queue(maxsize=n_gpus * 2 + 2)
    stop_ev = threading.Event()
    lean_futs: List[Tuple[int, Future]] = []
    lean_pool = ThreadPoolExecutor(max_workers=4)

    def _put_q(item: Optional[Tuple[int, Dict[str, Any], _PreparedCampaign]]) -> bool:
        while not stop_ev.is_set():
            try:
                ready_q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    prefetch_done = threading.Event()
    def _prefetch_all() -> None:
        # Bounded sliding-window prefetch (max_inflight = n_gpus + 2): zero RAM blowup, zero NVRTC thread thrashing!
        max_inflight = n_gpus + 2
        inflight: Dict[Future, Tuple[int, Dict[str, Any]]] = {}
        it = iter(enumerate(campaigns))
        exhausted = False
        try:
            while (not exhausted or inflight) and not stop_ev.is_set():
                while not exhausted and len(inflight) < max_inflight and not stop_ev.is_set():
                    try:
                        idx, raw_c = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    c = dict(raw_c)
                    sp = Path(c["spec_path"])
                    b_sh = c.get("bench_shapes") or ([c["bench_dims"]] if "bench_dims" in c else [])
                    fut = compile_proc_pool.submit(
                        _prepare_campaign_on_cpu,
                        sp,
                        arch_cc=arch_cc,
                        dtype=c.get("dtype"),
                        mode_consts=c.get("mode_consts"),
                        verify_dims_aligned=c["verify_dims_aligned"],
                        verify_dims_irregular=c["verify_dims_irregular"],
                        verify_dims_unseen=c["verify_dims_unseen"],
                        bench_shapes=b_sh,
                        scalar_overrides=c.get("scalar_overrides"),
                        budget=c.get("budget", 4096),
                        seed=c.get("seed", 20261220),
                        optimize=c.get("optimize", True),
                        verify_strict=c.get("verify_strict", True),
                        allow_fast_math=c.get("allow_fast_math", False),
                        nvrtc_threads=per_gpu_thr,
                        run_random_baseline=c.get("run_random_baseline", True),
                    )
                    inflight[fut] = (idx, c)
                if inflight:
                    done, _ = _cf_wait(list(inflight.keys()), timeout=0.5, return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx, c = inflight.pop(fut)
                        if not _put_q((idx, c, fut.result())):
                            return
        except Exception:
            stop_ev.set()
            raise
        finally:
            prefetch_done.set()
            for _ in range(n_gpus):
                _put_q(None)

    def _gpu_worker(ctx: PersistentGpuContext) -> None:
        try:
            while not stop_ev.is_set():
                try:
                    item = ready_q.get(timeout=0.5)
                except queue.Empty:
                    if prefetch_done.is_set():
                        return
                    continue
                if item is None:
                    return
                idx, cfg, prep = item
                sp = Path(cfg.pop("spec_path"))
                prefix = cfg.pop("out_prefix")
                cfg["gpu_id"] = ctx.gpu_id
                cfg["persistent_ctx"] = ctx
                cfg["prepared"] = prep
                cfg["lean_pool"] = lean_pool
                cfg["compile_pool"] = compile_proc_pool
                cfg.setdefault("nvrtc_threads", per_gpu_thr)
                fut = evolve_bean_kernel(sp, prefix, **cfg)
                lean_futs.append((idx, fut))
        except Exception:
            stop_ev.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=1 + n_gpus) as pool:
            pf_fut = pool.submit(_prefetch_all)
            gpu_futs = [pool.submit(_gpu_worker, ctx) for ctx in ctxs]
            pf_fut.result()
            for gf in gpu_futs:
                gf.result()
        results: List[Optional[Dict[str, Any]]] = [None] * len(campaigns)
        for idx, fut in lean_futs:
            results[idx] = fut.result()
    finally:
        compile_proc_pool.shutdown(wait=True)
        lean_pool.shutdown(wait=True)
        for ctx in ctxs:
            ctx.close()

    return [r for r in results if r is not None]
