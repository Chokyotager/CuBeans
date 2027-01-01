"""Public host-machine `autotune(...)` and PT-EMC + MAP-Elites `evolve(...)` APIs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import itertools
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites
from cubeans.library import resolve_spec
from cubeans.runtime.cache import DiskCache, get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path


@dataclass(frozen=True)
class ParetoEntry:
    q_vec: List[int]
    latency_ms: float
    regs: int
    smem_bytes: int
    spill_bytes: int
    mem_score: int


@dataclass
class AutotuneResult:
    spec_id: str
    arch: str
    dtype: str
    best_q_vec: List[int]
    best_ms: float
    default_ms: float
    speedup: float
    evaluated: int
    regs: int
    spill_bytes: int
    saved_to_cache: bool
    elapsed_s: float
    smem_bytes: int = 0
    objective: str = "speed"
    strategy: str = "random"
    pareto_front: List[ParetoEntry] = field(default_factory=list)


@dataclass
class EvolutionResult:
    spec_id: str
    arch: str
    dtype: str
    passed: bool
    best_q_vec: List[int]
    best_ms: float
    regs: int
    spill_bytes: int
    strict_v1_ok: Optional[bool]
    gbean_path: Optional[str] = None
    report: Dict[str, Any] = field(default_factory=dict)


def _bean_to_torch_dtype(bdt: str):
    import torch
    return {
        "bf16": torch.bfloat16,
        "f16": torch.float16,
        "f32": torch.float32,
        "i32": torch.int32,
        "i8": torch.int8,
        "u8": torch.uint8,
    }.get(bdt, torch.float32)


def _make_dummy_tensors(prog: Any, dims: Dict[str, int], dtype: str, scalars: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import torch
    scalars = dict(scalars or {})
    args: Dict[str, Any] = {}
    tdt = _bean_to_torch_dtype(dtype)
    for p in prog.inputs:
        if not p.shape:
            if p.name in scalars:
                args[p.name] = scalars[p.name]
            elif p.dtype == "i32":
                args[p.name] = 1 if "group" in p.name or "causal" in p.name else 0
            else:
                args[p.name] = 1e-5 if "eps" in p.name else (1.0 if "scale" in p.name else 0.0)
        else:
            shape = [int(d) if str(d).isdigit() else int(dims[str(d)]) for d in p.shape]
            if p.dtype == "i32":
                hi = max(1, dims.get("V", dims.get("M", 64)))
                args[p.name] = torch.randint(0, hi, shape, device="cuda", dtype=torch.int32)
            elif p.dtype in ("f32", "f16", "bf16"):
                dt = tdt if dtype not in ("native", "auto", "") else _bean_to_torch_dtype(p.dtype)
                if p.name in ("head_scale", "alibi_slopes"):
                    dt = torch.float32
                args[p.name] = torch.randn(shape, device="cuda", dtype=dt) * 0.25
            else:
                args[p.name] = torch.zeros(shape, device="cuda", dtype=_bean_to_torch_dtype(p.dtype))
    for p in prog.outputs:
        shape = [int(d) if str(d).isdigit() else int(dims[str(d)]) for d in p.shape]
        dt = tdt if dtype not in ("native", "auto", "") else _bean_to_torch_dtype(p.dtype)
        if p.name in ("LSE", "dW", "dB") and dtype in ("bf16", "f16"):
            dt = torch.float32
        args[p.name] = torch.empty(shape, device="cuda", dtype=dt)
    return args


def _sample_candidate_vectors(schema: Any, max_candidates: int, seed: int = 42) -> List[List[int]]:
    if max_candidates <= 0:
        return []
    default_q = list(schema.default_vector())
    if max_candidates == 1:
        return [default_q]
    limits = [int(k.limit) for k in schema.knobs]
    total = 1
    for lim in limits:
        total *= max(1, lim)
    if total <= max_candidates:
        cands = [list(tup) for tup in itertools.product(*(range(lim) for lim in limits))]
        if default_q in cands:
            cands.remove(default_q)
        return [default_q] + cands

    rng = random.Random(seed)
    seen = {tuple(default_q)}
    out = [default_q]
    # Coordinate 1-step neighbors of default first
    for idx, lim in enumerate(limits):
        for val in range(lim):
            q = list(default_q)
            q[idx] = val
            t = tuple(q)
            if t not in seen:
                seen.add(t)
                out.append(q)
                if len(out) >= max_candidates:
                    return out
    # Random diverse fill
    for _ in range(max_candidates * 8):
        if len(out) >= max_candidates:
            break
        q = [rng.randrange(lim) for lim in limits]
        t = tuple(q)
        if t not in seen:
            seen.add(t)
            out.append(q)
    return out


def _time_kernel_ms(kern: Any, args: Dict[str, Any], dims: Dict[str, int], *, warmup: int = 5, iters: int = 15) -> float:
    import torch
    flush = torch.empty((128 * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        kern.launch(args, dims)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts: List[float] = []
    for _ in range(iters):
        flush.zero_()
        ev0.record()
        kern.launch(args, dims)
        ev1.record()
        torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    return float(statistics.median(ts))


def _compute_pareto_front(entries: Sequence[ParetoEntry]) -> List[ParetoEntry]:
    """Return non-dominated 2D Pareto frontier minimizing `(latency_ms, mem_score)`."""
    if not entries:
        return []
    ordered = sorted(entries, key=lambda e: (e.latency_ms, e.mem_score))
    front: List[ParetoEntry] = []
    best_mem = float("inf")
    for e in ordered:
        if e.mem_score < best_mem:
            front.append(e)
            best_mem = e.mem_score
    return front


def _pick_by_objective(front: Sequence[ParetoEntry], objective: str) -> ParetoEntry:
    if objective == "speed":
        return min(front, key=lambda e: (e.latency_ms, e.mem_score))
    if objective == "min-memory":
        # Strictly minimize (smem_bytes, regs, latency_ms) among reasonable-speed Pareto points
        min_ms = min(e.latency_ms for e in front)
        reasonable = [e for e in front if e.latency_ms <= min_ms * 2.5] or list(front)
        return min(reasonable, key=lambda e: (e.smem_bytes, e.regs, e.latency_ms))
    if objective == "balanced":
        min_ms = max(1e-9, min(e.latency_ms for e in front))
        min_mem = max(1, min(e.mem_score for e in front))
        return min(front, key=lambda e: 0.5 * (e.latency_ms / min_ms) + 0.5 * (e.mem_score / min_mem))
    raise ValueError(f"Unsupported objective {objective!r}; expected 'speed' | 'min-memory' | 'balanced'")


def _autotune_single_spec(
    spec_or_path: Union[str, Path],
    *,
    shapes: Dict[str, int],
    dtype: str = "bf16",
    scalars: Optional[Dict[str, Any]] = None,
    max_candidates: int = 12,
    iters: int = 15,
    cache: bool = True,
    regime: str = "default",
    verify_strict: bool = False,
    objective: str = "speed",
    max_regs: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
    strategy: str = "auto",
    optimizer: Optional[Any] = None,
    compile_workers: int = 4,
    seed: int = 42,
    warm_starts: Optional[Sequence[Sequence[int]]] = None,
    disk_cache: Optional[DiskCache] = None,
) -> AutotuneResult:
    import torch

    if objective not in ("speed", "min-memory", "balanced"):
        raise ValueError(f"Unsupported objective {objective!r}; expected 'speed' | 'min-memory' | 'balanced'")
    if strategy not in ("auto", "surrogate", "random"):
        raise ValueError(f"Unsupported strategy {strategy!r}; expected 'auto' | 'surrogate' | 'random'")

    t0 = time.perf_counter()
    spec_info = resolve_spec(spec_or_path)
    hw = get_hardware_summary()
    if hw.backend != "cuda" or not hw.has_nvcc:
        raise RuntimeError(f"autotune requires CUDA + nvcc (detected backend={hw.backend}, nvcc={hw.nvcc_path})")

    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_bundle import specialize_program
    from bean_gbean import parse_gbean_source
    from bean_opt import OptConfig, optimize_program
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    text = spec_info.read_source()
    prog = parse_gbean_source(text).program if spec_info.abs_path.suffix == ".gbean" else parse_bean_source(text)
    eff_dt = None if dtype in ("native", "auto", "") else dtype
    if eff_dt is not None:
        prog = specialize_program(prog, uniform_float_dtype=eff_dt).specialized_program
    prog = optimize_program(prog, OptConfig()).optimized_program
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, "cuda")

    total_space = 1
    for k in schema.knobs:
        total_space *= max(1, int(k.limit))

    use_surrogate = (
        (strategy == "surrogate" and HAS_SKLEARN and total_space > max_candidates)
        or (strategy == "auto" and HAS_SKLEARN and max_candidates >= 10 and total_space > max_candidates)
    )
    eff_strategy = "exhaustive" if total_space <= max_candidates else ("surrogate" if use_surrogate else "random")

    args = _make_dummy_tensors(prog, shapes, dtype, scalars=scalars)
    default_q = list(schema.default_vector())
    default_ms = float("inf")
    evaluated_entries: List[ParetoEntry] = []
    dc = disk_cache or get_default_cache()
    n_workers = max(1, min(int(compile_workers), max_candidates))

    def _compile_one(q: List[int]):
        try:
            kern = compile_kernel(
                spec_info.abs_path,
                dtype=dtype,
                dims=shapes,
                q_vec=q,
                verify_strict=verify_strict,
                require_zero_spill=True,
                hw=hw,
                cache=dc,
            )
            if max_regs is not None and kern.regs > max_regs:
                return (q, None)
            if max_smem_bytes is not None and kern.smem_bytes > max_smem_bytes:
                return (q, None)
            return (q, kern)
        except Exception:
            return (q, None)

    def _eval_batch(batch_qs: List[List[int]], proposer: Optional[SurrogateMAPElites] = None) -> None:
        nonlocal default_ms
        if n_workers > 1 and len(batch_qs) > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(batch_qs))) as ex:
                compiled = list(ex.map(_compile_one, batch_qs))
        else:
            compiled = [_compile_one(q) for q in batch_qs]

        for q, kern in compiled:
            if kern is None:
                if proposer is not None:
                    proposer.tell(q, feasible=False)
                continue
            try:
                ms = _time_kernel_ms(kern, args, shapes, iters=iters)
                out_ok = all(torch.isfinite(args[p.name].float()).all().item() for p in prog.outputs)
                if not out_ok:
                    if proposer is not None:
                        proposer.tell(q, feasible=False)
                    continue
                if q == default_q and default_ms == float("inf"):
                    default_ms = ms
                mem_score = int(kern.smem_bytes) + int(kern.regs) * 128
                evaluated_entries.append(
                    ParetoEntry(
                        q_vec=list(q),
                        latency_ms=round(ms, 5),
                        regs=int(kern.regs),
                        smem_bytes=int(kern.smem_bytes),
                        spill_bytes=int(kern.spill_bytes),
                        mem_score=mem_score,
                    )
                )
                if proposer is not None:
                    proposer.tell(q, feasible=True, latency_ms=ms, mem_score=mem_score)
            except Exception:
                if proposer is not None:
                    proposer.tell(q, feasible=False)

    if use_surrogate or optimizer is not None:
        proposer = make_schema_proposer(schema, optimizer=optimizer, objective=objective, seed=seed)
        # Collect warm starts from explicit args + existing catalog/cache
        ws_list: List[List[int]] = [list(w) for w in (warm_starts or []) if len(w) == len(schema.knobs)]
        existing = dc.get_tuned_schedule(spec_info.spec_id, hw.arch, dtype, regime=regime)
        if existing and isinstance(existing.get("q_vec"), list) and len(existing["q_vec"]) == len(schema.knobs):
            ws_list.append(list(existing["q_vec"]))
        init_n = min(max_candidates, max(6, min(12, max_candidates // 3)))
        init_batch = proposer.initial_batch(init_n, warm_starts=ws_list)
        _eval_batch(init_batch, proposer=proposer)
        spent = len(init_batch)
        batch_sz = max(2, min(n_workers, 6))
        while spent < max_candidates:
            k_ask = min(batch_sz, max_candidates - spent)
            nxt = proposer.ask(batch_size=k_ask)
            if not nxt:
                break
            _eval_batch(nxt, proposer=proposer)
            spent += len(nxt)
    else:
        candidates = _sample_candidate_vectors(schema, max_candidates=max_candidates, seed=seed)
        batch_sz = max(1, min(n_workers, 8))
        for s in range(0, len(candidates), batch_sz):
            _eval_batch(candidates[s : s + batch_sz], proposer=None)

    if not evaluated_entries:
        raise RuntimeError(
            f"No valid 0-spill schedule succeeded during autotune for {spec_info.spec_id} "
            f"(max_regs={max_regs}, max_smem_bytes={max_smem_bytes})"
        )

    front = _compute_pareto_front(evaluated_entries)
    winner = _pick_by_objective(front, objective)
    if default_ms == float("inf"):
        default_ms = winner.latency_ms

    eff_regime = "min_memory" if (objective == "min-memory" and regime == "default") else regime
    if cache:
        from cubeans.ops.torch_ops import clear_fast_kernel_cache
        clear_fast_kernel_cache()
        dc.save_tuned_schedule(
            spec_info.spec_id,
            hw.arch,
            dtype,
            {
                "arch": hw.arch,
                "dtype": dtype,
                "q_vec": list(winner.q_vec),
                "cand_ms": winner.latency_ms,
                "regs": winner.regs,
                "smem_bytes": winner.smem_bytes,
                "spill_bytes": winner.spill_bytes,
                "objective": objective,
                "strategy": eff_strategy,
                "shapes": dict(shapes),
                "pareto_front": [
                    {
                        "q_vec": e.q_vec,
                        "latency_ms": e.latency_ms,
                        "regs": e.regs,
                        "smem_bytes": e.smem_bytes,
                        "mem_score": e.mem_score,
                    }
                    for e in front
                ],
                "source": f"cubeans.autotune.{eff_strategy}",
            },
            regime=eff_regime,
        )

    return AutotuneResult(
        spec_id=spec_info.spec_id,
        arch=hw.arch,
        dtype=dtype,
        best_q_vec=list(winner.q_vec),
        best_ms=winner.latency_ms,
        default_ms=round(default_ms, 5),
        speedup=round(default_ms / max(winner.latency_ms, 1e-9), 4),
        evaluated=len(evaluated_entries),
        regs=winner.regs,
        spill_bytes=winner.spill_bytes,
        saved_to_cache=bool(cache),
        elapsed_s=round(time.perf_counter() - t0, 2),
        smem_bytes=winner.smem_bytes,
        objective=objective,
        strategy=eff_strategy,
        pareto_front=front,
    )


def autotune(
    target: Any,
    *,
    example_inputs: Optional[Tuple[Any, ...]] = None,
    shapes: Optional[Dict[str, int]] = None,
    dtype: str = "bf16",
    scalars: Optional[Dict[str, Any]] = None,
    max_candidates: int = 12,
    iters: int = 15,
    cache: bool = True,
    regime: str = "default",
    verify_strict: bool = False,
    objective: str = "speed",
    max_regs: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
    strategy: str = "auto",
    optimizer: Optional[Any] = None,
    compile_workers: int = 4,
    seed: int = 42,
    warm_starts: Optional[Sequence[Sequence[int]]] = None,
) -> Union[AutotuneResult, Dict[str, AutotuneResult]]:
    """Fast host-machine autotuning for either a single kernel spec or an `nn.Module`.

    Supports multi-objective Pareto tuning via `objective="speed" | "min-memory" | "balanced"`,
    hard resource caps (`max_regs`, `max_smem_bytes`), and `scikit-learn` Surrogate-Assisted
    MAP-Elites (`strategy="auto" | "surrogate" | "random"`) with parallel `nvcc` compilation.
    """
    import torch
    import torch.nn as nn

    if isinstance(target, (str, Path)):
        if not shapes:
            raise ValueError("shapes dict is required when autotuning a single kernel spec (e.g. shapes={'R': 4096, 'D': 4096})")
        return _autotune_single_spec(
            target,
            shapes=shapes,
            dtype=dtype,
            scalars=scalars,
            max_candidates=max_candidates,
            iters=iters,
            cache=cache,
            regime=regime,
            verify_strict=verify_strict,
            objective=objective,
            max_regs=max_regs,
            max_smem_bytes=max_smem_bytes,
            strategy=strategy,
            optimizer=optimizer,
            compile_workers=compile_workers,
            seed=seed,
            warm_starts=warm_starts,
        )

    if isinstance(target, nn.Module):
        if example_inputs is None:
            raise ValueError("example_inputs tuple is required when autotuning an nn.Module")
        from cubeans.nn import GeGLU, GeGLUMLP, LayerNorm, RMSNorm, SwiGLU, SwiGLUMLP

        discovered: Dict[Tuple[str, Tuple[Tuple[str, int], ...], str], Tuple[str, Dict[str, int], str]] = {}
        hooks = []

        def _reg(spec_id: str, dims: Dict[str, int], dt_tensor: torch.Tensor):
            dt_str = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dt_tensor.dtype, dtype)
            key = (spec_id, tuple(sorted(dims.items())), dt_str)
            discovered[key] = (spec_id, dims, dt_str)

        for mod in target.modules():
            if isinstance(mod, RMSNorm):
                def _h_rms(_m, inp, _out):
                    x = inp[0]
                    D = x.shape[-1]
                    _reg("norm/rmsnorm_fwd", {"R": x.numel() // D, "D": D}, x)
                hooks.append(mod.register_forward_hook(_h_rms))
            elif isinstance(mod, LayerNorm):
                def _h_ln(_m, inp, _out):
                    x = inp[0]
                    D = x.shape[-1]
                    _reg("norm/layernorm_fwd", {"R": x.numel() // D, "D": D}, x)
                hooks.append(mod.register_forward_hook(_h_ln))
            elif isinstance(mod, SwiGLUMLP):
                def _h_swi(m, inp, _out):
                    x = inp[0]
                    R = x.numel() // x.shape[-1]
                    _reg("act/swiglu_fwd", {"R": R, "D": m.intermediate_size}, x)
                hooks.append(mod.register_forward_hook(_h_swi))
            elif isinstance(mod, GeGLUMLP):
                def _h_ge(m, inp, _out):
                    x = inp[0]
                    R = x.numel() // x.shape[-1]
                    _reg("act/geglu_fwd", {"R": R, "D": m.intermediate_size}, x)
                hooks.append(mod.register_forward_hook(_h_ge))
            elif isinstance(mod, (SwiGLU, GeGLU)):
                sid = "act/swiglu_fwd" if isinstance(mod, SwiGLU) else "act/geglu_fwd"
                def _h_act(_m, inp, _out, _sid=sid):
                    g = inp[0]
                    D = g.shape[-1]
                    _reg(_sid, {"R": g.numel() // D, "D": D}, g)
                hooks.append(mod.register_forward_hook(_h_act))

        try:
            with torch.no_grad():
                args_t = example_inputs if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
                target(*args_t)
        finally:
            for h in hooks:
                h.remove()

        results: Dict[str, AutotuneResult] = {}
        for _k, (sid, dims, dt_str) in discovered.items():
            results[f"{sid}:{dt_str}"] = _autotune_single_spec(
                sid,
                shapes=dims,
                dtype=dt_str,
                max_candidates=max_candidates,
                iters=iters,
                cache=cache,
                regime=regime,
                verify_strict=verify_strict,
                objective=objective,
                max_regs=max_regs,
                max_smem_bytes=max_smem_bytes,
                strategy=strategy,
                optimizer=optimizer,
                compile_workers=compile_workers,
                seed=seed,
            )
        return results

    raise TypeError(f"Unsupported autotune target {type(target).__name__}; pass a spec ID/path or torch.nn.Module")


def _derive_verify_shapes(base_shape: Dict[str, int]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    """Derive aligned, irregular (prime/odd), and unseen held-out verification shapes."""
    aligned = {k: max(16, min(v, 64)) for k, v in base_shape.items()}
    irregular = {k: max(13, (min(v, 53) | 1)) for k, v in base_shape.items()}
    unseen = {k: max(19, min(v, 72)) for k, v in base_shape.items()}
    return aligned, irregular, unseen


def evolve(
    spec_or_path: Union[str, Path],
    *,
    shapes: Sequence[Dict[str, int]],
    dtype: str = "bf16",
    budget: int = 2048,
    verify_strict: bool = True,
    scalars: Optional[Dict[str, Any]] = None,
    mode_consts: Optional[Dict[str, int]] = None,
    export_gbean: Optional[Union[str, Path]] = None,
    out_prefix: Optional[str] = None,
    gpu_id: int = 0,
    seed: int = 20261220,
    bench_iters: int = 25,
    save_to_cache: bool = True,
) -> EvolutionResult:
    """Run full hardware-in-the-loop PT-EMC + MAP-Elites evolution with anti-hack gates."""
    from cubean.evolver import evolve_bean_kernel

    spec_info = resolve_spec(spec_or_path)
    hw = get_hardware_summary(gpu_id)
    bench_shapes = [dict(s) for s in shapes]
    if not bench_shapes:
        raise ValueError("shapes must contain at least one dimension dictionary")

    aligned, irregular, unseen = _derive_verify_shapes(bench_shapes[0])
    prefix = out_prefix or f"evo_{spec_info.name}_{dtype}"

    rep = evolve_bean_kernel(
        spec_info.abs_path,
        prefix,
        dtype=None if dtype in ("native", "auto", "") else dtype,
        mode_consts=mode_consts,
        verify_dims_aligned=aligned,
        verify_dims_irregular=irregular,
        verify_dims_unseen=unseen,
        bench_shapes=bench_shapes,
        scalar_overrides=scalars,
        budget=int(budget),
        bench_iters=int(bench_iters),
        gpu_id=int(gpu_id),
        seed=int(seed),
        verify_strict=bool(verify_strict),
    )

    eb = rep.get("evolved_best", {})
    passed = bool(eb.get("passed", False))
    best_q = list(eb.get("q_vec", []))
    best_ms = float(eb.get("cand_ms", 0.0) or 0.0)
    regs = int(eb.get("regs", 0) or 0)
    spill = int(eb.get("spill_bytes", 0) or 0)
    strict_ok = eb.get("strict_v1_ok")

    gbean_out: Optional[str] = None
    if export_gbean is not None and passed:
        from cubean.bean_engine import encode_to_gbean_v2, load_bean_program
        prog, _, _ = load_bean_program(spec_info.abs_path)
        gtext = encode_to_gbean_v2(prog, schedules={"cuda": best_q})
        gp = Path(export_gbean)
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text(gtext, encoding="utf-8")
        gbean_out = str(gp)

    if save_to_cache and passed and spill == 0 and best_q:
        get_default_cache().save_tuned_schedule(
            spec_info.spec_id,
            hw.arch,
            dtype,
            {
                "arch": hw.arch,
                "dtype": dtype,
                "q_vec": best_q,
                "cand_ms": round(best_ms, 5),
                "regs": regs,
                "spill_bytes": spill,
                "strict_v1_ok": strict_ok,
                "source": "cubeans.evolve",
            },
        )

    return EvolutionResult(
        spec_id=spec_info.spec_id,
        arch=hw.arch,
        dtype=dtype,
        passed=passed,
        best_q_vec=best_q,
        best_ms=best_ms,
        regs=regs,
        spill_bytes=spill,
        strict_v1_ok=strict_ok,
        gbean_path=gbean_out,
        report=rep,
    )
