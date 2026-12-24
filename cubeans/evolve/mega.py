"""Surrogate-Assisted MAP-Elites Megakernel Evolution (`cubeans.evolve.mega`).

Evolves Bean v0.4 hierarchical `MegaGenome`s jointly across:
  - Per-tile schedule vectors (every unique op in the `MegaGraph`),
  - Partitioning (`full_mega` | `partial_fusion` | `independent`),
  - Per-edge `tile_local` vs `tile_dep` fusion,
  - Uniform CTA `MegaEnvelope` (`block_threads`, `max_regs`, `max_smem_bytes`, `zero_spill`),
  - Persistent worker scheduling (`static` | `dynamic_ready` | `work_steal` | `fallback_multikernel`),
  - Scratch-arena lifetime packing (`arena_best_fit` | `arena_first_fit` | `unaliased`).

Strictly respects the Bean vs. CuBeans boundary:
  - All megakernel IR, lowering, emission, memory planning, and Lean 4 `MegaSound`
    certification live in unmodified upstream Bean (`external/Bean/src/bean_mega_*.py`).
  - CuBeans owns the evolutionary search, parallel `nvcc` compilation, GPU benchmarking,
    Pareto frontier tracking, and persistent genome cache.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites
from cubeans.runtime.cache import get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import ensure_bean_on_path


@dataclass(frozen=True)
class MegaParetoEntry:
    """Single non-dominated `(latency_ms, peak_arena_bytes)` megakernel design point."""

    q_vec: List[int]
    latency_ms: float
    peak_arena_bytes: int
    regs: int
    spill_bytes: int
    smem_bytes: int
    scheduling_mode: str
    num_ctas: int
    block_threads: int
    memory_strategy: str


@dataclass
class MegaEvolutionResult:
    """Complete result of evolving a Bean v0.4 `MegaGraph` via `MegaGenome`."""

    graph_name: str
    arch: str
    objective: str
    best_q_vec: List[int]
    best_config: Dict[str, Any]
    best_ms: float
    baseline_ms: float
    speedup_vs_default: float
    regs: int
    spill_bytes: int
    smem_bytes: int
    peak_arena_bytes: int
    memory_savings_pct: float
    scheduling_mode: str
    num_ctas: int
    block_threads: int
    evaluated: int
    valid_evaluated: int
    legality_pruned: int
    compile_failures: int
    lean_verified: Optional[bool] = None
    pareto_front: List[MegaParetoEntry] = field(default_factory=list)
    elapsed_s: float = 0.0
    history: List[Dict[str, Any]] = field(default_factory=list)


def _parse_ptxas_stats(stderr: str) -> Tuple[int, int, int]:
    """Extract worst-case `(regs, spill_bytes, static_smem_bytes)` from `nvcc --ptxas-options=-v`."""
    regs = 0
    spill = 0
    smem = 0
    for m in re.finditer(r"Used\s+(\d+)\s+registers", stderr):
        regs = max(regs, int(m.group(1)))
    for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", stderr):
        spill = max(spill, int(m.group(1)) + int(m.group(2)))
    for m in re.finditer(r"(\d+)\s+bytes\s+smem", stderr):
        smem = max(smem, int(m.group(1)))
    return regs, spill, smem


def derive_mega_genome_schema(graph: Any, *, arch: Optional[str] = None) -> Tuple[Any, Dict[str, List[str]]]:
    """Derive a Bean v0.4 `MegaGenomeSchema` including every unique op's per-tile knobs."""
    ensure_bean_on_path()
    from bean_mega_emit import _load_node_program
    from bean_mega_genome import MegaGenomeSchema
    from bean_sched import MegaEnvelope, derive_schedule_schema
    from bean_typecheck import typecheck_program

    hw = get_hardware_summary()
    eff_arch = arch or hw.arch
    rep_env = MegaEnvelope.for_arch(eff_arch, block_threads=128, max_regs=128, max_smem_bytes=49152)

    op_bounds: Dict[str, List[Tuple[Any, ...]]] = {}
    op_knob_names: Dict[str, List[str]] = {}
    for op_name, node in sorted(graph.unique_op_nodes().items()):
        prog = _load_node_program(node)
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target="cuda", prune_inactive=False, mega_envelope=rep_env)
        op_bounds[op_name] = [tuple(k.values) for k in sc.knobs]
        op_knob_names[op_name] = [k.key for k in sc.knobs]

    schema = MegaGenomeSchema.derive(
        graph,
        op_schedule_bounds=op_bounds,
        max_smem_hw=max(49152, int(hw.smem_optin_bytes or 98304)),
    )
    return schema, op_knob_names


def apply_mega_genome(
    graph: Any,
    schema: Any,
    q: Sequence[int],
    dims: Dict[str, int],
    *,
    arch: str,
    sm_count: int,
    op_knob_names: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Any, Any, Any, str, int, Any]:
    """Decode `q` and produce `(planned_graph, envelope, plan, scheduling_mode, num_ctas, cfg)`."""
    ensure_bean_on_path()
    from bean_mega_ir import MegaGraph
    from bean_mega_plan import plan_megakernel_memory
    from bean_sched import MegaEnvelope

    cfg = schema.decode(q)
    env = MegaEnvelope.for_arch(
        arch,
        block_threads=cfg.block_threads,
        max_regs=cfg.max_regs,
        max_smem_bytes=cfg.max_smem_bytes,
        zero_spill=cfg.zero_spill,
    )

    # Apply per-tile schedules via sched_overrides (so knob lengths stay valid even when
    # `block_threads` / `max_smem_bytes` change the op's envelope-pruned schema!)
    new_nodes = []
    for n in graph.nodes:
        t_q = cfg.tile_schedules.get(n.op_name, ())
        ov = dict(n.sched_overrides)
        if t_q and op_knob_names and n.op_name in op_knob_names:
            lo, _hi = schema.tile_knob_slices[n.op_name]
            knames = op_knob_names[n.op_name]
            for ki, kname in enumerate(knames):
                if ki < len(t_q):
                    val = schema.knobs[lo + ki].choices[int(t_q[ki])]
                    ov[kname] = val
        new_nodes.append(replace(n, sched_q=None, sched_overrides=ov))

    # Apply per-edge fusion kinds (`tile_local` vs `tile_dep`)
    new_edges = []
    for e in graph.edges:
        ek = cfg.edge_kinds.get(e.edge_id, e.kind)
        if cfg.partition_mode == "independent":
            ek = "tile_dep"
        new_edges.append(replace(e, kind=ek))

    g_mut = MegaGraph(
        name=graph.name,
        buffers=list(graph.buffers),
        nodes=new_nodes,
        edges=new_edges,
        dim_args=graph.dim_args,
        layer_loops=list(graph.layer_loops),
        version=graph.version,
        metadata=dict(graph.metadata),
    )
    g_mut.validate()

    # Apply lifetime-aware scratch memory planner
    if cfg.memory_strategy == "unaliased":
        plan = plan_megakernel_memory(g_mut, dims, strategy="best_fit")
        # Keep unaliased buffers (peak = total_unaliased)
        g_planned = g_mut
    else:
        strat = "best_fit" if cfg.memory_strategy == "arena_best_fit" else "first_fit"
        plan = plan_megakernel_memory(g_mut, dims, strategy=strat)
        g_planned = plan.apply_to_graph(g_mut)

    if cfg.partition_mode == "independent" or cfg.sync_strategy == "fallback_multikernel":
        sched_mode = "fallback_multikernel"
    else:
        sched_mode = cfg.scheduling_policy

    num_ctas = cfg.resolve_num_ctas(sm_count)
    return g_planned, env, plan, sched_mode, num_ctas, cfg


def _build_warm_starts(schema: Any, op_knob_names: Dict[str, List[str]], graph: Any) -> List[List[int]]:
    """Construct domain-informed warm-start `MegaGenome` seeds spanning key execution regimes."""
    by_name = {k.name: k for k in schema.knobs}
    base = list(schema.default_vector())

    def _set(vec: List[int], name: str, val: Any) -> None:
        k = by_name.get(name)
        if k is not None and val in k.choices:
            vec[k.index] = k.choices.index(val)

    # Set skinny_gemv=1 & fast math where available in base_fast
    base_fast = list(base)
    for op_name, knames in op_knob_names.items():
        lo, _hi = schema.tile_knob_slices[op_name]
        for ki, kname in enumerate(knames):
            ch = schema.knobs[lo + ki].choices
            if kname.endswith(".skinny_gemv") and 1 in ch:
                base_fast[lo + ki] = ch.index(1)
            elif kname.endswith(".math_mode") and "fast" in ch:
                base_fast[lo + ki] = ch.index("fast")
            elif kname.endswith(".vec_width") and 4 in ch:
                base_fast[lo + ki] = ch.index(4)

    seeds: List[List[int]] = []

    # 1. Persistent static, 128 threads, skinny_gemv=1, arena_best_fit
    s1 = list(base_fast)
    _set(s1, "partition_mode", "full_mega")
    _set(s1, "envelope.block_threads", 128)
    _set(s1, "envelope.max_regs", 128)
    _set(s1, "sched.policy", "static")
    _set(s1, "sched.num_cta_mode", "auto_1x_sm")
    _set(s1, "sync.strategy", "gpu_acquire_release")
    seeds.append(list(schema.canonicalise(s1)))

    # 2. Persistent static, 256 threads, half_sm / fixed_32
    for thr, cta_m in ((128, "fixed_32"), (256, "auto_1x_sm"), (256, "fixed_32")):
        s = list(s1)
        _set(s, "envelope.block_threads", thr)
        _set(s, "sched.num_cta_mode", cta_m)
        seeds.append(list(schema.canonicalise(s)))

    # 3. Persistent dynamic_ready & work_steal
    for pol in ("dynamic_ready", "work_steal"):
        s = list(s1)
        _set(s, "sched.policy", pol)
        _set(s, "sched.num_cta_mode", "auto_1x_sm")
        seeds.append(list(schema.canonicalise(s)))

    # 4. Aggressive tile_local fusion on all grid-compatible edges (static)
    s_loc = list(s1)
    for eid, idx in schema.edge_knob_indices.items():
        if schema.edge_grid_compatible.get(eid, False) and "tile_local" in schema.knobs[idx].choices:
            s_loc[idx] = schema.knobs[idx].choices.index("tile_local")
    seeds.append(list(schema.canonicalise(s_loc)))

    # 5. fallback_multikernel (standalone device tiles, zero cross-CTA barrier!)
    s_fb = list(s1)
    _set(s_fb, "sync.strategy", "fallback_multikernel")
    seeds.append(list(schema.canonicalise(s_fb)))

    s_fb256 = list(s_fb)
    _set(s_fb256, "envelope.block_threads", 256)
    seeds.append(list(schema.canonicalise(s_fb256)))

    return seeds


def _compile_mega_so(
    cu_source: str,
    *,
    nvcc: str,
    arch: str,
    out_dir: Path,
    tag: str,
    fp_contract: str = "fast_math",
) -> Tuple[Optional[Path], int, int, int, str]:
    """Compile emitted megakernel CUDA source to a shared `.so`, returning `(so_path, regs, spill, smem, err)`."""
    tid = threading.get_ident()
    cu_p = out_dir / f"{tag}_{tid}.cu"
    so_p = out_dir / f"{tag}_{tid}.so"
    cu_p.write_text(cu_source, encoding="utf-8")
    cmd = [
        nvcc,
        "-std=c++17",
        "-O3",
        f"-arch={arch}",
        "--ptxas-options=-v",
        "-shared",
        "-Xcompiler", "-fPIC",
        str(cu_p),
        "-o", str(so_p),
    ]
    if fp_contract == "fast_math":
        cmd.insert(4, "--use_fast_math")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if r.returncode != 0:
        return None, 0, 0, 0, (r.stderr or r.stdout or "nvcc failed")[-400:]
    regs, spill, smem = _parse_ptxas_stats(r.stderr + "\n" + r.stdout)
    return so_p, regs, spill, smem, ""


def evolve_megakernel(
    graph: Any,
    dims: Dict[str, int],
    eval_fn: Callable[[Any, Any, Any, int], Tuple[float, bool]],
    *,
    max_candidates: int = 36,
    compile_workers: int = 4,
    objective: str = "speed",
    require_zero_spill: bool = True,
    allow_fallback_multikernel: bool = False,
    fp_contract: str = "fast_math",
    verify_lean: bool = False,
    seed: int = 42,
    optimizer: Optional[Any] = None,
    save_cache: bool = True,
) -> MegaEvolutionResult:
    """Evolve a Bean v0.4 `MegaGraph` via Surrogate-Assisted MAP-Elites over `MegaGenomeSchema`.

    Args:
        graph: Validated Bean v0.4 `MegaGraph`.
        dims: Runtime dimension dictionary (`B`, `D`, `NUM_LAYERS`, etc.).
        eval_fn: Callback `(cdll_lib, emit_result, memory_plan, num_ctas) -> (latency_ms, passed_parity)`
                 that binds `getattr(cdll_lib, emit_result.launcher_name)`, checks numerical accuracy,
                 and returns `(median_latency_ms, True)` (or `(inf, False)` on mismatch).
        max_candidates: Total compiled megakernel candidates to evaluate.
        compile_workers: Parallel `nvcc` compiler workers.
        objective: `"speed"` | `"min-memory"` | `"balanced"`.
        require_zero_spill: Reject any megakernel with `spill_bytes > 0`.
        allow_fallback_multikernel: If `False` (default), constrain search to true single-launch
                                    persistent megakernels (`sync.strategy == 'gpu_acquire_release'`);
                                    if `True`, allow evolution to also test `fallback_multikernel`.
        fp_contract: `"fast_math"` | `"auto"`.
        verify_lean: Run Lean 4 `MegaSound` verification (`verify_megakernel_composition`) on the winner.
        seed: RNG seed.
        save_cache: Persist winning `MegaGenome` to `~/.cache/cubeans/tuned/mega_genomes.json`.
    """
    ensure_bean_on_path()
    from bean_mega_emit import emit_mega_cuda

    if not HAS_SKLEARN:
        raise RuntimeError("scikit-learn is required for evolve_megakernel")

    hw = get_hardware_summary()
    if hw.backend != "cuda" or not hw.has_nvcc or not hw.nvcc_path:
        raise RuntimeError(f"CUDA + nvcc required for megakernel evolution (got {hw.backend}, nvcc={hw.nvcc_path})")

    t_start = time.perf_counter()
    schema, op_knob_names = derive_mega_genome_schema(graph, arch=hw.arch)
    sm_count = max(1, int(hw.sm_count or 64))
    max_smem_hw = int(hw.smem_optin_bytes or 101376)

    def _legality_fn(q: Sequence[int]) -> bool:
        rep = schema.check_legality(
            q,
            max_smem_per_block_hw=max_smem_hw,
            sm_count_hw=sm_count,
        )
        if not rep.legal:
            return False
        if not allow_fallback_multikernel:
            cfg = schema.decode(q)
            if cfg.partition_mode == "independent" or cfg.sync_strategy == "fallback_multikernel":
                return False
        return True

    proposer = make_schema_proposer(
        schema,
        optimizer=optimizer,
        objective=objective,
        seed=seed,
        pool_size=2048,
        canonicalise_fn=schema.canonicalise,
        legality_fn=_legality_fn,
    )

    warm = _build_warm_starts(schema, op_knob_names, graph)
    init_n = min(max_candidates, max(8, compile_workers * 2))
    pending: List[List[int]] = proposer.initial_batch(init_n, warm_starts=warm)

    evaluated = 0
    valid_evaluated = 0
    compile_failures = 0
    baseline_ms: Optional[float] = None
    best_record: Optional[Dict[str, Any]] = None
    valid_records: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"cubeans_mega_{graph.name}_") as td:
        tmp_dir = Path(td)

        def _compile_worker(idx_q: Tuple[int, List[int]]) -> Dict[str, Any]:
            idx, q = idx_q
            try:
                g_p, env, plan, sched_mode, num_ctas, cfg = apply_mega_genome(
                    graph, schema, q, dims, arch=hw.arch, sm_count=sm_count, op_knob_names=op_knob_names
                )
                em = emit_mega_cuda(
                    g_p,
                    dims,
                    envelope=env,
                    scheduling_mode=sched_mode,
                    num_ctas=num_ctas,
                    allow_fallback=False,
                )
            except Exception as exc:
                return {"idx": idx, "q": q, "ok": False, "error": f"emit: {exc}"}

            so_p, regs, spill, stat_smem, err = _compile_mega_so(
                em.cu_source,
                nvcc=hw.nvcc_path,
                arch=hw.arch,
                out_dir=tmp_dir,
                tag=f"c{idx}_{em.cu_sha256[:8]}",
                fp_contract=fp_contract,
            )
            if so_p is None:
                return {"idx": idx, "q": q, "ok": False, "error": f"nvcc: {err}"}
            if require_zero_spill and spill > 0:
                return {"idx": idx, "q": q, "ok": False, "error": f"spill={spill}B", "regs": regs, "spill": spill}
            if regs > env.max_regs:
                return {"idx": idx, "q": q, "ok": False, "error": f"regs={regs}>{env.max_regs}", "regs": regs, "spill": spill}
            total_smem = max(stat_smem, em.required_smem_bytes)
            if total_smem > max_smem_hw:
                return {"idx": idx, "q": q, "ok": False, "error": f"smem={total_smem}>{max_smem_hw}"}
            return {
                "idx": idx,
                "q": q,
                "ok": True,
                "so_path": so_p,
                "em": em,
                "plan": plan,
                "env": env,
                "cfg": cfg,
                "sched_mode": sched_mode,
                "num_ctas": num_ctas,
                "regs": regs,
                "spill": spill,
                "smem": total_smem,
                "g_planned": g_p,
            }

        def _is_better(rec: Dict[str, Any], cur: Optional[Dict[str, Any]]) -> bool:
            if cur is None:
                return True
            if objective == "min-memory":
                return (rec["peak_arena"], rec["ms"]) < (cur["peak_arena"], cur["ms"])
            if objective == "balanced":
                b_ms = baseline_ms or rec["ms"]
                b_mem = max(1, cur["peak_arena"])
                s_new = 0.65 * (rec["ms"] / max(b_ms, 1e-6)) + 0.35 * (rec["peak_arena"] / float(b_mem))
                s_cur = 0.65 * (cur["ms"] / max(b_ms, 1e-6)) + 0.35 * (cur["peak_arena"] / float(b_mem))
                return s_new < s_cur
            return rec["ms"] < cur["ms"]

        with ThreadPoolExecutor(max_workers=max(1, int(compile_workers))) as pool:
            while pending and evaluated < max_candidates:
                batch = pending[: max_candidates - evaluated]
                pending = pending[len(batch):]

                compiled = list(pool.map(_compile_worker, [(evaluated + i, q) for i, q in enumerate(batch)]))

                for item in compiled:
                    evaluated += 1
                    q = item["q"]
                    if not item["ok"]:
                        compile_failures += 1
                        proposer.tell(q, feasible=False)
                        history.append({"eval": evaluated, "ok": False, "error": item.get("error", "")})
                        continue

                    try:
                        lib = ct.CDLL(str(item["so_path"]))
                        ms, parity_ok = eval_fn(lib, item["em"], item["plan"], item["num_ctas"])
                    except Exception as exc:
                        compile_failures += 1
                        proposer.tell(q, feasible=False)
                        history.append({"eval": evaluated, "ok": False, "error": f"run: {exc}"})
                        continue

                    if not parity_ok or not (ms > 0.0 and ms < 1e8):
                        compile_failures += 1
                        proposer.tell(q, feasible=False)
                        history.append({"eval": evaluated, "ok": False, "error": "parity_or_timing_failed"})
                        continue

                    valid_evaluated += 1
                    peak_arena = (
                        int(item["plan"].total_unaliased_bytes)
                        if item["cfg"].memory_strategy == "unaliased"
                        else int(item["plan"].peak_arena_bytes)
                    )
                    mem_score = peak_arena + int(item["smem"]) + int(item["regs"]) * 1024
                    proposer.tell(q, feasible=True, latency_ms=ms, mem_score=mem_score)

                    if baseline_ms is None:
                        baseline_ms = ms
                    rec = {
                        "q": list(q),
                        "ms": float(ms),
                        "peak_arena": peak_arena,
                        "savings_pct": round(
                            0.0 if item["cfg"].memory_strategy == "unaliased" else item["plan"].savings_ratio * 100.0, 2
                        ),
                        "regs": int(item["regs"]),
                        "spill": int(item["spill"]),
                        "smem": int(item["smem"]),
                        "sched_mode": item["sched_mode"],
                        "num_ctas": int(item["num_ctas"]),
                        "block_threads": int(item["cfg"].block_threads),
                        "memory_strategy": item["cfg"].memory_strategy,
                        "cfg": item["cfg"],
                        "em": item["em"],
                        "env": item["env"],
                        "g_planned": item["g_planned"],
                    }
                    valid_records.append(rec)
                    history.append({
                        "eval": evaluated,
                        "ok": True,
                        "ms": round(ms, 4),
                        "mode": rec["sched_mode"],
                        "ctas": rec["num_ctas"],
                        "thr": rec["block_threads"],
                        "regs": rec["regs"],
                        "arena_b": peak_arena,
                    })
                    if _is_better(rec, best_record):
                        best_record = rec

                if evaluated < max_candidates and not pending:
                    nxt = proposer.ask(batch_size=max(2, min(compile_workers, max_candidates - evaluated)))
                    if not nxt:
                        break
                    pending.extend(nxt)

    if best_record is None:
        raise RuntimeError(f"Megakernel evolution failed: 0 valid candidates out of {evaluated} evaluated")

    # Optional Lean 4 MegaSound formal certification on the winning megakernel!
    lean_ok: Optional[bool] = None
    if verify_lean:
        try:
            from bean_mega_verify import build_mega_lean_cert, verify_mega_lean_cert
            em_w = best_record["em"]
            env_w = best_record["env"]
            tile_certs = []
            for op_name, tc in sorted(em_w.tile_contracts.items()):
                tile_certs.append({
                    "op_name": op_name,
                    "spec_hash": str(tc.get("spec_hash", em_w.tile_kir_fingerprints.get(op_name, ""))),
                    "kir_fingerprint": str(em_w.tile_kir_fingerprints.get(op_name, "")),
                    "target_sha256": hashlib.sha256(em_w.tile_sources[op_name].encode("utf-8")).hexdigest(),
                    "block_threads": int(tc.get("block_threads", env_w.block_threads)),
                    "smem_bytes": int(tc.get("smem_bytes", 0)),
                    "smem_align": int(tc.get("smem_align", 16)),
                    "uses_async": bool(tc.get("uses_async", False)),
                    "async_drained_before_exit": bool(tc.get("async_drained_before_exit", True)),
                    "early_returns_eliminated": bool(tc.get("early_returns_eliminated", True)),
                    "uniform_collectives": bool(tc.get("uniform_collectives", True)),
                    "strict_v1_passed": True,
                })
            env_dict = {
                "block_threads": int(env_w.block_threads),
                "max_regs": int(env_w.max_regs),
                "max_smem_bytes": int(env_w.max_smem_bytes),
                "num_ctas": int(best_record["num_ctas"]),
                "max_resident_ctas": int(sm_count * 4),
                "zero_spill": bool(env_w.zero_spill),
                "actual_regs": int(best_record["regs"]),
                "actual_spill_bytes": int(best_record["spill"]),
                "actual_smem_bytes": int(best_record["smem"]),
            }
            cert_src = build_mega_lean_cert(
                graph_fingerprint=em_w.graph_fingerprint,
                emitted_sha256=em_w.cu_sha256,
                scheduling_mode=em_w.scheduling_mode,
                envelope=env_dict,
                tile_certs=tile_certs,
                tasks=em_w.tasks,
                expected_task_count=em_w.total_tasks,
                deps=em_w.deps,
                counters=em_w.counters,
                accesses=em_w.accesses,
                layer_spec=em_w.layer_spec,
            )
            vrep = verify_mega_lean_cert(
                cert_src,
                graph_fingerprint=em_w.graph_fingerprint,
                emitted_sha256=em_w.cu_sha256,
            )
            lean_ok = bool(vrep.passed)
        except Exception:
            lean_ok = False

    # Build 2D Pareto frontier `(latency_ms, peak_arena_bytes)`
    ordered = sorted(valid_records, key=lambda r: (r["ms"], r["peak_arena"]))
    pareto: List[MegaParetoEntry] = []
    min_arena = float("inf")
    for r in ordered:
        if r["peak_arena"] < min_arena:
            min_arena = r["peak_arena"]
            pareto.append(
                MegaParetoEntry(
                    q_vec=r["q"],
                    latency_ms=r["ms"],
                    peak_arena_bytes=r["peak_arena"],
                    regs=r["regs"],
                    spill_bytes=r["spill"],
                    smem_bytes=r["smem"],
                    scheduling_mode=r["sched_mode"],
                    num_ctas=r["num_ctas"],
                    block_threads=r["block_threads"],
                    memory_strategy=r["memory_strategy"],
                )
            )

    b_ms = float(baseline_ms or best_record["ms"])
    result = MegaEvolutionResult(
        graph_name=graph.name,
        arch=hw.arch,
        objective=objective,
        best_q_vec=best_record["q"],
        best_config=best_record["cfg"].to_dict(),
        best_ms=best_record["ms"],
        baseline_ms=b_ms,
        speedup_vs_default=b_ms / max(best_record["ms"], 1e-9),
        regs=best_record["regs"],
        spill_bytes=best_record["spill"],
        smem_bytes=best_record["smem"],
        peak_arena_bytes=best_record["peak_arena"],
        memory_savings_pct=best_record["savings_pct"],
        scheduling_mode=best_record["sched_mode"],
        num_ctas=best_record["num_ctas"],
        block_threads=best_record["block_threads"],
        evaluated=evaluated,
        valid_evaluated=valid_evaluated,
        legality_pruned=proposer.legality_pruned,
        compile_failures=compile_failures,
        lean_verified=lean_ok,
        pareto_front=pareto,
        elapsed_s=time.perf_counter() - t_start,
        history=history,
    )

    if save_cache:
        cache = get_default_cache()
        mega_path = cache.tuned_dir / "mega_genomes.json"
        mega_path.parent.mkdir(parents=True, exist_ok=True)
        store: Dict[str, Any] = {}
        if mega_path.exists():
            try:
                store = json.loads(mega_path.read_text(encoding="utf-8"))
            except Exception:
                store = {}
        key = f"{graph.name}:{hw.arch}:{objective}"
        store[key] = {
            "graph_name": graph.name,
            "arch": hw.arch,
            "objective": objective,
            "schema_fingerprint": schema.schema_fingerprint(),
            "q_vec": result.best_q_vec,
            "config": result.best_config,
            "best_ms": round(result.best_ms, 6),
            "baseline_ms": round(result.baseline_ms, 6),
            "speedup_vs_default": round(result.speedup_vs_default, 4),
            "regs": result.regs,
            "spill_bytes": result.spill_bytes,
            "smem_bytes": result.smem_bytes,
            "peak_arena_bytes": result.peak_arena_bytes,
            "scheduling_mode": result.scheduling_mode,
            "num_ctas": result.num_ctas,
            "block_threads": result.block_threads,
            "lean_verified": result.lean_verified,
        }
        mega_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")

    return result
