"""Modular Automated PT-DHMC + MAP-Elites Kernel Schedule Evolver for Upstream Bean.

Near-100% GPU-utilization architecture:
  - Direct parallel `sm_XX` SASS CUBIN compilation across CPU cores (`nvrtcGetCUBIN`) — zero serial `ptxas` JIT stalls
  - Persistent in-process CUDA context + VRAM-resident fixtures + GPU-side canary/oracle reduction
  - Pipelined event-array `bench_iters` submission (single sync per candidate — zero command-queue bubbles)
  - Double-buffered CPU compile <-> GPU execute within each campaign
  - Background CPU campaign prefetching (AST + FP64 oracles + initial CUBIN batch) + async Lean 4 `strict_v1` verifier pool
  - Dynamic multi-GPU work-stealing across all GPUs (`evolve_campaigns_multi_gpu`)
"""

from __future__ import annotations
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import queue
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    eval_ptx_candidate,
    free_batch_ptx,
    load_worker_lib,
)


@dataclass
class ScheduleEval:
    q_vec: List[int]
    source: str                 # "seed" | "random" | "dhmc" | "mut" | "xover"
    passed: bool
    cand_ms: float = float("inf")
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
class _CompiledBatch:
    items: List[Tuple[List[int], str, Optional[CompiledVariant], str, Optional[bytes]]]  # (q, tag, cv, err, cubin_bytes)


@dataclass
class _PreparedCampaign:
    prog: Any
    spec_hash: str
    cv0: CompiledVariant
    dims_vec: List[int]
    default_q: List[int]
    total_space: int
    hd_al: HostFixtureData
    hd_ir: HostFixtureData
    hd_un: HostFixtureData
    hd_bn: HostFixtureData
    cb_sr: _CompiledBatch


def _lower_and_compile_batch(
    base_cv: CompiledVariant,
    arch_cc: int,
    batch: List[Tuple[List[int], str]],
    nvrtc_threads: int,
) -> _CompiledBatch:
    """CPU stage (100% pickleable, GIL-free in ProcessPoolExecutor!): Bean lowering + parallel C++ NVRTC -> CUBIN."""
    raw_items: List[Tuple[List[int], str, Optional[CompiledVariant], str]] = []
    srcs: List[str] = []
    names: List[str] = []
    valid_indices: List[int] = []

    for idx, (q_vec, tag) in enumerate(batch):
        try:
            cv = compile_schedule_only(base_cv, q_vec)
            raw_items.append((list(cv.q_vec), tag, cv, ""))
            srcs.append(cv.cuda_src)
            names.append(f"{cv.km.name}_{idx}")
            valid_indices.append(idx)
        except Exception as ex:
            raw_items.append((list(q_vec), tag, None, f"LOWER:{ex}"))

    cubin_map: Dict[int, Optional[bytes]] = {}
    if srcs:
        bin_arr, bin_sizes, ok_sub = compile_batch_nvrtc_ptx(arch_cc, srcs, names, n_threads=nvrtc_threads)
        try:
            for sub_i, item_i in enumerate(valid_indices):
                if ok_sub[sub_i] and bin_sizes[sub_i] > 0:
                    cubin_map[item_i] = ct.string_at(bin_arr[sub_i], bin_sizes[sub_i])
                else:
                    cubin_map[item_i] = None
        finally:
            free_batch_ptx(bin_arr)

    items = [
        (q, tag, cv, err, cubin_map.get(i))
        for i, (q, tag, cv, err) in enumerate(raw_items)
    ]
    return _CompiledBatch(items=items)


def _prepare_campaign_on_cpu(
    spec_path: Path,
    *,
    arch_cc: int,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    verify_dims_aligned: Dict[str, int],
    verify_dims_irregular: Dict[str, int],
    verify_dims_unseen: Dict[str, int],
    bench_dims: Dict[str, int],
    scalar_overrides: Optional[Dict[str, Any]],
    budget: int,
    seed: int,
    optimize: bool,
    verify_strict: bool,
    allow_fast_math: bool,
    nvrtc_threads: int,
) -> _PreparedCampaign:
    """Runs 100% on CPU threads (zero GPU interaction): parses spec, runs FP64 oracles, compiles seed+random CUBINs."""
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

    hd_al = HostFixtureData(cv0, verify_dims_aligned, scalar_overrides=scalar_overrides, seed=101, skip_oracle=False)
    hd_ir = HostFixtureData(cv0, verify_dims_irregular, scalar_overrides=scalar_overrides, seed=202, skip_oracle=False)
    hd_un = HostFixtureData(cv0, verify_dims_unseen, scalar_overrides=scalar_overrides, seed=404, skip_oracle=False)
    hd_bn = HostFixtureData(cv0, bench_dims, scalar_overrides=scalar_overrides, seed=303, skip_oracle=True)

    rand_rng = random.Random(seed ^ 0x5A5A5A5A)
    rand_seen = {tuple(default_q)}
    seed_and_rand: List[Tuple[List[int], str]] = [(default_q, "seed")]
    for _ in range(max(0, min(budget - 1, total_space - 1))):
        q_r = None
        for _try in range(200):
            cand = [rand_rng.randrange(sz) for sz in dims_vec]
            if tuple(cand) not in rand_seen:
                q_r = cand
                rand_seen.add(tuple(cand))
                break
        if q_r is None:
            break
        seed_and_rand.append((q_r, "random"))

    cb_sr = _lower_and_compile_batch(cv0, arch_cc, seed_and_rand, nvrtc_threads)
    return _PreparedCampaign(
        prog=prog, spec_hash=spec_hash, cv0=cv0, dims_vec=dims_vec, default_q=default_q,
        total_space=total_space, hd_al=hd_al, hd_ir=hd_ir, hd_un=hd_un, hd_bn=hd_bn, cb_sr=cb_sr,
    )


def _execute_compiled_batch_on_gpu(
    ctx: PersistentGpuContext,
    cb: _CompiledBatch,
    fix_al: GpuFixture,
    fix_ir: GpuFixture,
    fix_bn: GpuFixture,
    bench_iters: int,
) -> List[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes]]]:
    """GPU stage: strictly serialized direct CUBIN load + GPU-side audit + pipelined 3x L2 timing."""
    out: List[Tuple[ScheduleEval, Optional[CompiledVariant], Optional[bytes]]] = []
    for q, tag, cv, err, cubin_b in cb.items:
        if cv is None or cubin_b is None:
            out.append((ScheduleEval(
                q_vec=q, source=tag, passed=False, fail_reason=err or "NVRTC_FAIL",
                schedule_dict=cv.schema.unpack(q) if cv else None,
            ), None, None))
            continue
        res = eval_ptx_candidate(
            ctx, ct.cast(ct.c_char_p(cubin_b), ct.c_void_p), cv,
            fix_aligned=fix_al, fix_irregular=fix_ir, fix_bench=fix_bn,
            tol=fix_al.tol, bench_iters=bench_iters,
        )
        detail = res.detail.decode("utf-8", errors="replace").strip()
        stage_names = {1: "CUBIN", 2: "SPILL", 3: "ALIGNED", 4: "IRREGULAR", 5: "BENCH"}
        ev = ScheduleEval(
            q_vec=list(cv.q_vec),
            source=tag,
            passed=bool(res.passed),
            cand_ms=float(res.cand_ms) if res.passed else float("inf"),
            regs=int(res.regs),
            spill_bytes=int(res.spill_bytes),
            smem_bytes=int(cv.km.launch.dynamic_smem_bytes),
            max_err_aligned=float(res.max_err_aligned),
            max_err_irregular=float(res.max_err_irregular),
            compile_ms=cv.compile_ms,
            fail_reason="" if res.passed else f"{stage_names.get(res.fail_stage, 'ERR')}:{detail}",
            schedule_dict=cv.schema.unpack(cv.q_vec),
        )
        out.append((ev, cv if res.passed else None, cubin_b if res.passed else None))
    return out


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
    verify_dims_aligned: Dict[str, int],
    verify_dims_irregular: Dict[str, int],
    verify_dims_unseen: Dict[str, int],
    bench_dims: Dict[str, int],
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
) -> Dict[str, Any]:
    """Runs off the GPU thread (on async Lean 4 pool!): proves strict_v1 and writes artifacts & JSON report."""
    if best_ev.passed and best_cv is not None and verify_strict:
        cv_strict = compile_bean_cuda(
            prog, dtype=dtype, mode_consts=mode_consts, q_vec=best_ev.q_vec,
            optimize=optimize, verify_strict=True,
        )
        best_ev.strict_v1_ok = cv_strict.strict_v1_ok
        best_cv = cv_strict

    pareto = _compute_pareto(evo_evals)
    evals_per_sec = total_tier1_evals / max(gpu_wall_s, 1e-6)
    gpu_duty_pct = 100.0 * t_gpu_active / max(gpu_wall_s, 1e-6)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    cu_out = CHECKPOINTS_DIR / f"{out_prefix}_best.cu"
    gbean_out = CHECKPOINTS_DIR / f"{out_prefix}_best.gbean"
    json_out = CHECKPOINTS_DIR / f"{out_prefix}_report.json"

    if best_cv is not None:
        cu_out.write_text(best_cv.cuda_src, encoding="utf-8")
        gbean_out.write_text(encode_to_gbean_v2(best_cv.orig_prog, schedules={"cuda": best_ev.q_vec}), encoding="utf-8")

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
        "gpu_wall_s": round(gpu_wall_s, 3),
        "tier1_evals": total_tier1_evals,
        "evals_per_sec": round(evals_per_sec, 2),
        "gpu_duty_pct": round(gpu_duty_pct, 1),
        "dims": {
            "aligned": verify_dims_aligned,
            "irregular": verify_dims_irregular,
            "unseen": verify_dims_unseen,
            "bench": bench_dims,
        },
        "seed": asdict(seed_ev),
        "matched_random_best": asdict(rand_best),
        "evolved_best": asdict(best_ev),
        "speedup_vs_seed": round(speedup_vs_seed, 4),
        "speedup_vs_matched_random": round(speedup_vs_rand, 4),
        "pareto_front": [asdict(p) for p in pareto[:10]],
        "artifacts": {
            "cu": str(cu_out.relative_to(REPO_ROOT)),
            "gbean": str(gbean_out.relative_to(REPO_ROOT)),
        },
    }
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  [DONE {out_prefix:26s}] Seed={seed_ev.cand_ms:.4f}ms | Rand={rand_best.cand_ms:.4f}ms | "
          f"Evo={best_ev.cand_ms:.4f}ms ({speedup_vs_seed:.3f}x seed) | strict_v1={best_ev.strict_v1_ok} | "
          f"{total_tier1_evals} evals in {gpu_wall_s:.2f}s ({evals_per_sec:.1f} evals/s, GPU duty={gpu_duty_pct:.0f}%)")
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
    bench_dims: Dict[str, int],
    scalar_overrides: Optional[Dict[str, Any]] = None,
    budget: int = 32,
    bench_iters: int = 25,
    gpu_id: int = 0,
    seed: int = 20261220,
    optimize: bool = True,
    verify_strict: bool = True,
    allow_fast_math: bool = False,
    batch_size: int = 16,
    nvrtc_threads: Optional[int] = None,
    persistent_ctx: Optional[PersistentGpuContext] = None,
    prepared: Optional[_PreparedCampaign] = None,
    lean_pool: Optional[ThreadPoolExecutor] = None,
    compile_pool: Optional[Any] = None,
) -> Any:
    """Run high-utilization CUBIN-pipelined PT-DHMC + MAP-Elites evolution on ANY `.bean`/`.gbean` spec.

    When `lean_pool` is provided, returns a `Future[Dict]` immediately after GPU work completes so the
    GPU worker can launch the next campaign with < 1 ms gap while Lean 4 proves `strict_v1` in background.
    """
    if load_worker_lib() is None:
        raise RuntimeError("Missing build/libcubean_evo_worker.so — run `make build/libcubean_evo_worker.so`.")

    eff_threads = nvrtc_threads if nvrtc_threads is not None else max(4, min((os.cpu_count() or 8) // 2, 16))
    owns_ctx = persistent_ctx is None
    ctx = persistent_ctx if persistent_ctx is not None else PersistentGpuContext(gpu_id)

    prep = prepared if prepared is not None else _prepare_campaign_on_cpu(
        spec_path, arch_cc=ctx.arch_cc, dtype=dtype, mode_consts=mode_consts,
        verify_dims_aligned=verify_dims_aligned, verify_dims_irregular=verify_dims_irregular,
        verify_dims_unseen=verify_dims_unseen, bench_dims=bench_dims,
        scalar_overrides=scalar_overrides, budget=budget, seed=seed,
        optimize=optimize, verify_strict=verify_strict, allow_fast_math=allow_fast_math,
        nvrtc_threads=eff_threads,
    )

    t_gpu_wall_start = time.perf_counter()
    dims_vec = prep.dims_vec
    n_coords = len(dims_vec)
    default_q = prep.default_q
    rng = random.Random(seed)

    fix_al = GpuFixture(ctx, None, host_data=prep.hd_al)
    fix_ir = GpuFixture(ctx, None, host_data=prep.hd_ir)
    fix_un = GpuFixture(ctx, None, host_data=prep.hd_un)
    fix_bn = GpuFixture(ctx, None, host_data=prep.hd_bn)

    t_gpu_active = 0.0
    total_tier1_evals = 0

    try:
        # 1. Immediately run prefetched Seed + Matched-Random CUBIN batch on GPU!
        tg0 = time.perf_counter()
        res_sr = _execute_compiled_batch_on_gpu(ctx, prep.cb_sr, fix_al, fix_ir, fix_bn, bench_iters)
        t_gpu_active += time.perf_counter() - tg0
        total_tier1_evals += len(res_sr)

        seed_ev, seed_cv, seed_cubin = res_sr[0]
        rand_evals = [ev for ev, _, _ in res_sr]
        rand_best = seed_ev
        for ev_r in rand_evals[1:]:
            if ev_r.passed and (not rand_best.passed or ev_r.cand_ms < rand_best.cand_ms):
                rand_best = ev_r

        # 2. Double-Buffered PT-DHMC + MAP-Elites QD Evolution
        evo_seen = {tuple(default_q)}
        evo_evals: List[ScheduleEval] = [seed_ev]
        niches: Dict[Tuple[int, int], ScheduleEval] = {}
        coord_sum: List[List[float]] = [[0.0] * sz for sz in dims_vec]
        coord_cnt: List[List[int]] = [[0] * sz for sz in dims_vec]

        def _record_evo(ev: ScheduleEval) -> None:
            evo_evals.append(ev)
            if not ev.passed:
                return
            n_key = (int(ev.regs // 32), int(ev.smem_bytes // 4096))
            if n_key not in niches or ev.cand_ms < niches[n_key].cand_ms:
                niches[n_key] = ev
            lm = math.log(max(ev.cand_ms, 1e-6))
            for d, v in enumerate(ev.q_vec):
                coord_sum[d][v] += lm
                coord_cnt[d][v] += 1

        def _surrogate_energy(q: List[int]) -> float:
            passed_ev = [e for e in evo_evals if e.passed]
            mean_lm = sum(math.log(max(e.cand_ms, 1e-6)) for e in passed_ev) / max(len(passed_ev), 1)
            e = mean_lm
            for d, v in enumerate(q):
                c = coord_cnt[d][v]
                if c > 0:
                    e += 0.45 * (coord_sum[d][v] / c - mean_lm)
                else:
                    e -= 0.08
            return e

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

        if seed_ev.passed:
            _record_evo(seed_ev)
            evo_evals.pop()

        best_ev = seed_ev
        best_cv = seed_cv
        best_cubin = seed_cubin
        remaining = min(budget, prep.total_space) - 1
        step_i = 0

        def _make_batch(n_take: int) -> List[Tuple[List[int], str]]:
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

        own_cp = compile_pool is None
        bg_compile = compile_pool if compile_pool is not None else ThreadPoolExecutor(max_workers=1)
        try:
            cur_batch = _make_batch(min(batch_size, remaining))
            remaining -= len(cur_batch)
            cur_fut: Optional[Future] = (
                bg_compile.submit(_lower_and_compile_batch, prep.cv0, ctx.arch_cc, cur_batch, eff_threads)
                if cur_batch else None
            )
            while cur_fut is not None:
                cb = cur_fut.result()
                next_batch = _make_batch(min(batch_size, remaining)) if remaining > 0 else []
                remaining -= len(next_batch)
                next_fut = (
                    bg_compile.submit(_lower_and_compile_batch, prep.cv0, ctx.arch_cc, next_batch, eff_threads)
                    if next_batch else None
                )

                tg0 = time.perf_counter()
                batch_res = _execute_compiled_batch_on_gpu(ctx, cb, fix_al, fix_ir, fix_bn, bench_iters)
                t_gpu_active += time.perf_counter() - tg0
                total_tier1_evals += len(batch_res)

                for (ev, cv, cubin_b) in batch_res:
                    _record_evo(ev)
                    if ev.passed and (not best_ev.passed or ev.cand_ms < best_ev.cand_ms):
                        best_ev = ev
                        best_cv = cv
                        best_cubin = cubin_b
                cur_fut = next_fut
        finally:
            if own_cp:
                bg_compile.shutdown(wait=True)

        # 3. Held-out Unseen Shape Confirmation on GPU (reuses ALREADY-COMPILED winning CUBIN — 0 ms recompile!)
        if best_ev.passed and best_cv is not None and best_cubin is not None:
            import ctypes as _ct
            tg0 = time.perf_counter()
            res_un = eval_ptx_candidate(
                ctx, _ct.cast(_ct.c_char_p(best_cubin), _ct.c_void_p), best_cv,
                fix_aligned=fix_un, fix_irregular=None, fix_bench=None,
                tol=fix_un.tol, bench_iters=0,
            )
            t_gpu_active += time.perf_counter() - tg0
            best_ev.max_err_unseen = float(res_un.max_err_aligned)
            if not res_un.passed:
                best_ev.passed = False
                best_ev.fail_reason = f"UNSEEN_FAIL:{res_un.detail.decode('utf-8', errors='replace')}"
    finally:
        fix_al.close()
        fix_ir.close()
        fix_un.close()
        fix_bn.close()
        if owns_ctx:
            ctx.close()

    gpu_wall_s = time.perf_counter() - t_gpu_wall_start
    fin_kwargs = dict(
        prog=prep.prog, spec_path=spec_path, spec_hash=prep.spec_hash, out_prefix=out_prefix,
        dtype=dtype, mode_consts=mode_consts, n_coords=n_coords, total_space=prep.total_space,
        budget=budget, verify_dims_aligned=verify_dims_aligned,
        verify_dims_irregular=verify_dims_irregular, verify_dims_unseen=verify_dims_unseen,
        bench_dims=bench_dims, seed_ev=seed_ev, rand_best=rand_best, best_ev=best_ev,
        best_cv=best_cv, evo_evals=evo_evals, total_tier1_evals=total_tier1_evals,
        gpu_wall_s=gpu_wall_s, t_gpu_active=t_gpu_active, optimize=optimize,
        verify_strict=verify_strict,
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
    """Near-100% GPU-utilization multi-GPU runner:
    - Prefetches upcoming campaigns on CPU (AST + FP64 oracles + initial CUBIN batch) ahead of GPUs
    - Offloads Lean 4 `strict_v1` verification to an async CPU thread pool so GPUs NEVER wait for Lean
    - Uses persistent CUDA contexts + dynamic work-stealing across all GPUs
    """
    n_gpus = max(1, len(gpu_ids))
    per_gpu_thr = nvrtc_threads_per_gpu or max(4, (os.cpu_count() or 8) // (n_gpus + 1))

    # Fork GIL-free CPU worker processes BEFORE initializing any CUDA context (100% CUDA-safe & instant startup!)
    import multiprocessing as _mp
    mp_ctx = _mp.get_context("fork")
    n_cpu_procs = min(6, max(2, (os.cpu_count() or 8) // 4))
    compile_proc_pool = ProcessPoolExecutor(max_workers=n_cpu_procs, mp_context=mp_ctx)
    # Warm up worker processes before cuInit() is ever called in the parent!
    list(compile_proc_pool.map(int, range(n_cpu_procs)))

    ctxs = [PersistentGpuContext(gid) for gid in gpu_ids]
    arch_cc = ctxs[0].arch_cc

    ready_q: "queue.Queue[Optional[Tuple[int, Dict[str, Any], _PreparedCampaign]]]" = queue.Queue(maxsize=n_gpus * 2 + 2)
    lean_futs: List[Tuple[int, Future]] = []
    lean_pool = ThreadPoolExecutor(max_workers=4)

    def _prefetch_all() -> None:
        try:
            futs = []
            for idx, raw_c in enumerate(campaigns):
                c = dict(raw_c)
                sp = Path(c["spec_path"])
                fut = compile_proc_pool.submit(
                    _prepare_campaign_on_cpu,
                    sp,
                    arch_cc=arch_cc,
                    dtype=c.get("dtype"),
                    mode_consts=c.get("mode_consts"),
                    verify_dims_aligned=c["verify_dims_aligned"],
                    verify_dims_irregular=c["verify_dims_irregular"],
                    verify_dims_unseen=c["verify_dims_unseen"],
                    bench_dims=c["bench_dims"],
                    scalar_overrides=c.get("scalar_overrides"),
                    budget=c.get("budget", 32),
                    seed=c.get("seed", 20261220),
                    optimize=c.get("optimize", True),
                    verify_strict=c.get("verify_strict", True),
                    allow_fast_math=c.get("allow_fast_math", False),
                    nvrtc_threads=per_gpu_thr,
                )
                futs.append((idx, c, fut))
            for idx, c, fut in futs:
                ready_q.put((idx, c, fut.result()))
        finally:
            for _ in range(n_gpus):
                ready_q.put(None)

    def _gpu_worker(ctx: PersistentGpuContext) -> None:
        while True:
            item = ready_q.get()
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
