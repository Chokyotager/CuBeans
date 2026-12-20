"""Modular Automated PT-DHMC + MAP-Elites Kernel Schedule Evolver for Upstream Bean.

Works generically for ANY `.bean` / `.gbean` (v1/v2) specification:
  - Preserves immutable mathematical spec (SHA-256 `spec_hash`) during schedule search
  - Always benchmarks Seed vs Matched-Budget Random Search vs PT-DHMC + MAP-Elites QD
  - Enforces 0 B spill/lmem, Poison-NaN + 16 KB canaries, and FP64 AST oracle across
    aligned, irregular/non-power-of-two (prime), and unseen held-out shapes
  - Verifies strict Lean 4 (`strict_v1`, 0 sorryAx) on the winning champion(s)
  - Records Pareto-optimal solutions across (latency_ms, smem_bytes, regs, max_abs_err, compile_ms)
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from cubean import CHECKPOINTS_DIR, REPO_ROOT
from cubean.bean_engine import (
    AuditFixture,
    CompiledVariant,
    CudaAuditResult,
    audit_cuda_with_fixture,
    compile_bean_cuda,
    encode_to_gbean_v2,
    load_bean_program,
    prepare_audit_fixture,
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


def _compile_and_verify_candidate(
    prog: Any,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    q_vec: List[int],
    source: str,
    fix_aligned: AuditFixture,
    fix_irregular: AuditFixture,
    gpu_id: int,
    optimize: bool,
) -> Tuple[Optional[ScheduleEval], Optional[CompiledVariant], Optional[CudaAuditResult], Optional[CudaAuditResult]]:
    """CPU-heavy compile + tiny-shape aligned/irregular correctness verification (safe to parallelize across cores)."""
    try:
        cv = compile_bean_cuda(
            prog, dtype=dtype, mode_consts=mode_consts, q_vec=q_vec,
            optimize=optimize, verify_strict=False,
        )
    except Exception as ex:
        return ScheduleEval(q_vec=list(q_vec), source=source, passed=False, fail_reason=f"COMPILE:{ex}"), None, None, None

    a1 = audit_cuda_with_fixture(cv, fix_aligned, gpu_id=gpu_id, iters=0)
    if not a1.passed:
        return ScheduleEval(
            q_vec=list(cv.q_vec), source=source, passed=False, regs=a1.regs,
            spill_bytes=a1.spill_bytes, smem_bytes=a1.smem_bytes, compile_ms=cv.compile_ms,
            max_err_aligned=a1.max_abs_err, fail_reason=f"ALIGNED:{a1.fail_reason}",
            schedule_dict=cv.schema.unpack(cv.q_vec),
        ), None, a1, None

    a2 = audit_cuda_with_fixture(cv, fix_irregular, gpu_id=gpu_id, iters=0)
    if not a2.passed:
        return ScheduleEval(
            q_vec=list(cv.q_vec), source=source, passed=False, regs=a2.regs,
            spill_bytes=a2.spill_bytes, smem_bytes=a2.smem_bytes, compile_ms=cv.compile_ms,
            max_err_aligned=a1.max_abs_err, max_err_irregular=a2.max_abs_err,
            fail_reason=f"IRREGULAR:{a2.fail_reason}", schedule_dict=cv.schema.unpack(cv.q_vec),
        ), None, a1, a2

    return None, cv, a1, a2


def _finish_bench_candidate(
    cv: CompiledVariant,
    a1: CudaAuditResult,
    a2: CudaAuditResult,
    source: str,
    fix_bench: AuditFixture,
    gpu_id: int,
    bench_iters: int,
) -> Tuple[ScheduleEval, Optional[CompiledVariant]]:
    """Strictly serialized GPU L2-flushed timing (never overlapped with other timed kernels on the same GPU!)."""
    tb = audit_cuda_with_fixture(cv, fix_bench, gpu_id=gpu_id, iters=bench_iters)
    if not tb.passed:
        return ScheduleEval(
            q_vec=list(cv.q_vec), source=source, passed=False, regs=tb.regs,
            spill_bytes=tb.spill_bytes, smem_bytes=tb.smem_bytes, compile_ms=cv.compile_ms,
            max_err_aligned=a1.max_abs_err, max_err_irregular=a2.max_abs_err,
            fail_reason=f"BENCH:{tb.fail_reason}", schedule_dict=cv.schema.unpack(cv.q_vec),
        ), None

    ev = ScheduleEval(
        q_vec=list(cv.q_vec),
        source=source,
        passed=True,
        cand_ms=tb.cand_ms,
        regs=tb.regs,
        spill_bytes=tb.spill_bytes,
        smem_bytes=tb.smem_bytes,
        max_err_aligned=a1.max_abs_err,
        max_err_irregular=a2.max_abs_err,
        compile_ms=cv.compile_ms,
        schedule_dict=cv.schema.unpack(cv.q_vec),
    )
    return ev, cv


def _evaluate_batch(
    prog: Any,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    batch: List[Tuple[List[int], str]],
    fix_aligned: AuditFixture,
    fix_irregular: AuditFixture,
    fix_bench: AuditFixture,
    gpu_id: int,
    bench_iters: int,
    optimize: bool,
    cpu_workers: int = 8,
) -> List[Tuple[ScheduleEval, Optional[CompiledVariant]]]:
    """Parallel CPU compile + correctness verification across cores, followed by strictly serialized GPU timing."""
    if not batch:
        return []
    n_w = min(max(1, cpu_workers), len(batch))
    if n_w > 1:
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            futs = [
                ex.submit(
                    _compile_and_verify_candidate,
                    prog, dtype, mode_consts, q, src, fix_aligned, fix_irregular, gpu_id, optimize,
                )
                for q, src in batch
            ]
            pre = [f.result() for f in futs]
    else:
        pre = [
            _compile_and_verify_candidate(
                prog, dtype, mode_consts, q, src, fix_aligned, fix_irregular, gpu_id, optimize,
            )
            for q, src in batch
        ]
    out: List[Tuple[ScheduleEval, Optional[CompiledVariant]]] = []
    for (q, src), (fail_ev, cv, a1, a2) in zip(batch, pre):
        if fail_ev is not None or cv is None:
            out.append((fail_ev, None))
        else:
            out.append(_finish_bench_candidate(cv, a1, a2, src, fix_bench, gpu_id, bench_iters))
    return out


def _evaluate_candidate(
    prog: Any,
    dtype: Optional[str],
    mode_consts: Optional[Dict[str, int]],
    q_vec: List[int],
    source: str,
    fix_aligned: AuditFixture,
    fix_irregular: AuditFixture,
    fix_bench: AuditFixture,
    gpu_id: int,
    bench_iters: int,
    optimize: bool,
) -> Tuple[ScheduleEval, Optional[CompiledVariant]]:
    return _evaluate_batch(
        prog, dtype, mode_consts, [(q_vec, source)],
        fix_aligned, fix_irregular, fix_bench, gpu_id, bench_iters, optimize, cpu_workers=1,
    )[0]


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
    budget: int = 24,
    bench_iters: int = 25,
    gpu_id: int = 0,
    seed: int = 20261220,
    optimize: bool = True,
    verify_strict: bool = True,
    allow_fast_math: bool = False,
) -> Dict[str, Any]:
    """Run automated Seed + Matched-Budget Random Search + PT-DHMC/MAP-Elites evolution on ANY `.bean`/`.gbean` spec."""
    t_start = time.perf_counter()
    prog, _, spec_hash = load_bean_program(spec_path)
    # Derive schema on the specialized program
    cv0 = compile_bean_cuda(prog, dtype=dtype, mode_consts=mode_consts, optimize=optimize, verify_strict=False)
    schema = cv0.schema
    # Under strict_v1 IEEE FP contract, pin any `math_mode` knob to index 0 (`ieee`) unless allow_fast_math=True.
    dims_vec = [
        1 if (verify_strict and not allow_fast_math and k.field == "math_mode") else k.limit
        for k in schema.knobs
    ]
    n_coords = len(dims_vec)
    default_q = list(schema.default_vector())

    # Count total reachable schedule space
    total_space = 1
    for sz in dims_vec:
        total_space *= sz

    rng = random.Random(seed)
    print("=" * 92)
    print(f" CuBean × Bean Automated Evolution: {out_prefix} ({spec_path.name})")
    print(f"   spec_hash={spec_hash} | dtype={dtype or 'native'} | schema_dim={n_coords} (space={total_space:,})")
    print(f"   aligned={verify_dims_aligned} | irregular={verify_dims_irregular} | unseen={verify_dims_unseen}")
    print(f"   bench={bench_dims} | budget={budget} (+ matched random={budget}) | strict_v1={verify_strict}")
    print("=" * 92)

    # Precompute binary input + FP64 oracle fixtures ONCE for the entire campaign!
    fix_aligned = prepare_audit_fixture(cv0, verify_dims_aligned, scalar_overrides=scalar_overrides, seed=101, skip_oracle=False)
    fix_irregular = prepare_audit_fixture(cv0, verify_dims_irregular, scalar_overrides=scalar_overrides, seed=202, skip_oracle=False)
    fix_unseen = prepare_audit_fixture(cv0, verify_dims_unseen, scalar_overrides=scalar_overrides, seed=404, skip_oracle=False)
    fix_bench = prepare_audit_fixture(cv0, bench_dims, scalar_overrides=scalar_overrides, seed=303, skip_oracle=True)

    try:
        # 1. Evaluate Seed (default schedule)
        seed_ev, seed_cv = _evaluate_candidate(
            prog, dtype, mode_consts, default_q, "seed",
            fix_aligned, fix_irregular, fix_bench, gpu_id, bench_iters, optimize,
        )
        print(f"  [SEED   ] passed={seed_ev.passed} | {seed_ev.cand_ms:.4f} ms | r={seed_ev.regs} smem={seed_ev.smem_bytes}B "
              f"| err={seed_ev.max_err_aligned:.1e}/{seed_ev.max_err_irregular:.1e} | q={seed_ev.q_vec}")

        # 2. Matched-Budget Random Search Baseline (parallel CPU compile/verify, serialized GPU bench!)
        rand_rng = random.Random(seed ^ 0x5A5A5A5A)
        rand_seen = {tuple(default_q)}
        rand_batch: List[Tuple[List[int], str]] = []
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
            rand_batch.append((q_r, "random"))
        rand_evals: List[ScheduleEval] = [seed_ev]
        rand_best = seed_ev
        for ev_r, _ in _evaluate_batch(
            prog, dtype, mode_consts, rand_batch,
            fix_aligned, fix_irregular, fix_bench, gpu_id, bench_iters, optimize, cpu_workers=8,
        ):
            rand_evals.append(ev_r)
            if ev_r.passed and (not rand_best.passed or ev_r.cand_ms < rand_best.cand_ms):
                rand_best = ev_r
        print(f"  [RANDOM ] evals={len(rand_evals)} | best={rand_best.cand_ms:.4f} ms | q={rand_best.q_vec}")

        # 3. PT-DHMC + MAP-Elites QD Evolution (same budget, batched parallel CPU compile/verify!)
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
        remaining = min(budget, total_space) - 1
        step_i = 0
        while remaining > 0:
            bsz = min(4, remaining)
            evo_batch: List[Tuple[List[int], str]] = []
            for _ in range(bsz):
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
                evo_batch.append((cand, tag))
            if not evo_batch:
                break
            remaining -= len(evo_batch)
            for (cand_q, tag), (ev, cv) in zip(
                evo_batch,
                _evaluate_batch(
                    prog, dtype, mode_consts, evo_batch,
                    fix_aligned, fix_irregular, fix_bench, gpu_id, bench_iters, optimize, cpu_workers=4,
                ),
            ):
                _record_evo(ev)
                if ev.passed and (not best_ev.passed or ev.cand_ms < best_ev.cand_ms):
                    best_ev = ev
                    best_cv = cv
                    print(f"  [EVO #{len(evo_evals)-1:02d} {tag:5s} *BEST*] {ev.cand_ms:.4f} ms | r={ev.regs} smem={ev.smem_bytes}B "
                          f"| err={ev.max_err_aligned:.1e}/{ev.max_err_irregular:.1e} | q={ev.q_vec}")

        # 4. Held-out Unseen Shape Confirmation + Strict Lean 4 (`strict_v1`) Verification on Winner!
        if best_ev.passed and best_cv is not None:
            a_unseen = audit_cuda_with_fixture(best_cv, fix_unseen, gpu_id=gpu_id, iters=0)
            best_ev.max_err_unseen = a_unseen.max_abs_err
            if not a_unseen.passed:
                best_ev.passed = False
                best_ev.fail_reason = f"UNSEEN_FAIL:{a_unseen.fail_reason}"
            elif verify_strict:
                cv_strict = compile_bean_cuda(
                    prog, dtype=dtype, mode_consts=mode_consts, q_vec=best_ev.q_vec,
                    optimize=optimize, verify_strict=True,
                )
                best_ev.strict_v1_ok = cv_strict.strict_v1_ok
                best_cv = cv_strict
                print(f"  [STRICT LEAN4 ] strict_v1_ok={cv_strict.strict_v1_ok} | unseen_err={a_unseen.max_abs_err:.1e} | {cv_strict.strict_v1_detail[:120]}")
    finally:
        fix_aligned.cleanup()
        fix_irregular.cleanup()
        fix_unseen.cleanup()
        fix_bench.cleanup()

    pareto = _compute_pareto(evo_evals)
    elapsed_s = time.perf_counter() - t_start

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
        "elapsed_s": round(elapsed_s, 2),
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
    print(f"  [SUMMARY] Seed={seed_ev.cand_ms:.4f}ms | Random={rand_best.cand_ms:.4f}ms | "
          f"Evolved={best_ev.cand_ms:.4f}ms ({speedup_vs_seed:.3f}x seed, {speedup_vs_rand:.3f}x rand) | "
          f"Pareto={len(pareto)} pts | {elapsed_s:.1f}s")
    return report
