"""Public host-machine `autotune(...)` and PT-EMC + MAP-Elites `evolve(...)` APIs."""

from __future__ import annotations

import itertools
import math
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites
from cubeans.library import resolve_spec
from cubeans.runtime.abi import _operator_dtype_map
from cubeans.runtime.cache import DiskCache, get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import (
    _lower_schedule,
    _prepare_program,
    compile_kernel,
    ensure_bean_on_path,
    get_bean_version,
)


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
    default_ms: float | None
    speedup: float | None
    evaluated: int
    regs: int
    spill_bytes: int
    saved_to_cache: bool
    elapsed_s: float
    smem_bytes: int = 0
    objective: str = "speed"
    strategy: str = "random"
    pareto_front: List[ParetoEntry] = field(default_factory=list)
    skipped_duplicates: int = 0
    failures: dict[str, int] = field(default_factory=dict)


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
        "u32": getattr(torch, "uint32", torch.int32),
        "i8": torch.int8,
        "u8": torch.uint8,
        "f8e4m3": torch.float8_e4m3fn,
        "f8e5m2": torch.float8_e5m2,
        "i4x2": torch.uint8,
        "f4e2m1x2": torch.uint8,
    }[bdt]


def _sample_scalars(prog: Any, dims: dict[str, int]) -> dict[str, int | float]:
    """Choose nondegenerate examples for the scalar conventions in the catalog."""
    # An f16 causal indexer cannot represent its masked score sentinel (-1e30).
    # Time the full score matrix by default. Explicit mode choices always win.
    kv_heads = dims.get("H_kv", 1)
    groups = dims.get("Ng", 1)
    context = max(dims.get("Nq", 1), dims.get("Nkv", 1))
    return {
        "gqa_groups": (dims.get("H", 1) + kv_heads - 1) // kv_heads,
        "group_size": (dims.get("K", 1) + groups - 1) // groups,
        "causal": 1, "is_causal": int(prog.name != "dsa_lightning_indexer_fwd"),
        "window": context, "half_win": context // 2, "padding_idx": -1,
        "prefix_len": max(0, dims.get("Nkv", 1) - dims.get("K_draft", 1)),
        "qmax": 127.0, "eps": 1e-5, "q_eps": 1e-5,
        "eps_clip": 0.2, "eps_low": 0.2, "eps_high": 0.2,
        "alpha": 1.0, "beta": 0.1, "coeff_a": 3.4445, "coeff_b": -4.775, "coeff_c": 2.0315,
        "max_norm": 1.0, "grad_norm": 1.0, "lr": 0.001,
    }


def _make_dummy_tensors(
    prog: Any, dims: dict[str, int], scalars: dict[str, Any] | None = None,
    *, device: str = "cuda", seed: int = 42,
) -> dict[str, Any]:
    """Use the specialized ABI and a private RNG, independent of model training."""
    import torch

    if any(value <= 0 for value in dims.values()):
        raise ValueError("Autotune dimensions must be positive")
    defaults = _sample_scalars(prog, dims)
    defaults.update(scalars or {})
    generator = torch.Generator(device=device).manual_seed(seed)
    args: dict[str, Any] = {}
    limits = {
        "AdapterIds": dims.get("NumAdapters", 1), "PermIdx": dims.get("T", 1),
        "Pos": dims.get("MaxPos", 1), "SlotTable": dims.get("NumBlocks", 1) * dims.get("BlkSize", 1),
    }

    def shape_of(param):
        return tuple(int(d) if str(d).isdigit() else int(dims[str(d)]) for d in param.shape)

    for p in prog.inputs:
        name = p.name
        if not p.shape:
            fallback = 1.0 if name.startswith("inv_") or "scale" in name else 0
            args[name] = defaults.get(name, fallback)
            continue
        shape = shape_of(p)
        dt = _bean_to_torch_dtype(p.dtype)
        if p.dtype == "i32":
            if name == "DocStart":
                value = torch.zeros(shape, device=device, dtype=dt)
            elif name == "ContextLens":
                length = dims.get("MaxSeq", dims.get("Nkv", 1))
                value = torch.full(shape, length, device=device, dtype=dt)
            elif name == "TreeMask":
                value = torch.ones(shape, device=device, dtype=dt).tril_()
            else:
                hi = limits.get(name, dims.get("V", 1))
                value = torch.randint(0, hi, shape, device=device, dtype=dt, generator=generator)
        elif p.dtype in ("f32", "f16", "bf16", "f8e4m3", "f8e5m2"):
            kind = torch.float32 if p.dtype.startswith("f8") else dt
            value = torch.empty(shape, device=device, dtype=kind)
            # Decays feed log, optimizer accumulators feed sqrt and quantizers
            # divide by scales. Gaussian samples violate all three contracts.
            if (name in ("Alpha", "U_rand", "rstd", "Rstd") or "scale" in name.lower()
                    or (name in ("S", "V") and len(shape) == 1)):
                value.uniform_(0.1, 0.9, generator=generator)
            else:
                value.normal_(std=0.25, generator=generator)
            value = value.to(dt)
        elif p.dtype in ("i4x2", "f4e2m1x2"):
            value = torch.randint(256, shape, device=device, dtype=dt, generator=generator)
        elif p.dtype == "u8" and name == "Ws":
            value = torch.full(shape, 127, device=device, dtype=dt)  # E8M0 unit scale
        else:
            value = torch.zeros(shape, device=device, dtype=dt)
        args[name] = value
    for p in prog.outputs:
        args[p.name] = torch.empty(shape_of(p), device=device, dtype=_bean_to_torch_dtype(p.dtype))
    return args


def _sample_candidate_vectors(schema: Any, max_candidates: int, seed: int = 42) -> List[List[int]]:
    default_q = list(schema.default_vector())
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


def _time_kernel_ms(
    kern: Any, args: dict[str, Any], dims: dict[str, int], *, warmup: int = 5, iters: int = 15,
) -> float:
    import torch

    flush = torch.empty((128 * 1024 * 1024) // 4, dtype=torch.int32, device="cuda")
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    # CUDA events are created lazily. Materialize both ends before measuring.
    for start, end in events:
        start.record()
        end.record()
    for _ in range(warmup):
        kern.launch(args, dims)
    for start, end in events:
        flush.zero_()
        start.record()
        kern.launch(args, dims)
        end.record()
    # Every launch uses the current stream. One wait covers all measurements
    # without synchronizing unrelated streams or idling the GPU between trials.
    events[-1][1].synchronize()
    return float(statistics.median(start.elapsed_time(end) for start, end in events))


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


@lru_cache(maxsize=32)
def _schedule_identities(
    spec_hash: str, dtype: str, bean_version: str, arch: str, hw_profile: str, dtype_map: tuple = (),
) -> dict[tuple[int, ...], tuple]:
    """Keep small code fingerprints only. A warm tune still measures the real kernel."""
    return {}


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

    if max_candidates <= 0 or iters <= 0:
        raise ValueError("max_candidates and iters must be positive")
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
    from bean_sched import derive_schedule_schema
    from bean_typecheck import typecheck_program

    dtype_map = _operator_dtype_map(spec_info.spec_id, dtype)
    original, prog = _prepare_program(spec_info, dtype=dtype, dtype_map=dtype_map)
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

    args = _make_dummy_tensors(prog, shapes, scalars=scalars, seed=seed)
    default_q = list(schema.default_vector())
    default_ms = None
    evaluated_entries: List[ParetoEntry] = []
    dc = disk_cache or get_default_cache()
    if objective == "min-memory" and regime == "default":
        regime = "min_memory"
    n_workers = max(1, min(int(compile_workers), max_candidates))

    identities = _schedule_identities(
        spec_info.spec_hash, dtype, get_bean_version(), hw.arch, repr(hw.raw_hw_info),
        tuple(sorted((dtype_map or {}).items())),
    )
    observations: dict[tuple, ParetoEntry | None] = {}
    skipped_duplicates = 0
    failures: Counter[str] = Counter()
    first_error = ""

    def _reject(stage, detail):
        nonlocal first_error
        failures[stage] += 1
        if not first_error:
            first_error = f"{stage}: {detail}"[:800]

    def _compile_one(candidate):
        q, key, lowered = candidate
        try:
            kern = compile_kernel(
                spec_info,
                dtype=dtype,
                dtype_map=dtype_map,
                dims=shapes,
                q_vec=q,
                verify_strict=verify_strict,
                require_zero_spill=True,
                hw=hw,
                cache=dc,
                _lowered=lowered,
            )
            return q, key, kern, None
        except Exception as exc:
            return q, key, None, str(exc)

    def _eval_batch(batch_qs: List[List[int]], proposer: Optional[SurrogateMAPElites] = None) -> None:
        nonlocal default_ms, skipped_duplicates
        # Different vectors can emit the same CUDA. Retain the first one in
        # proposal order, independent of compilation order, across all batches.
        unique = []
        keys = []
        for q in batch_qs:
            lowered = None
            key = identities.get(tuple(q))
            if key is None:
                try:
                    lowered = _lower_schedule(original, prog, tp, schema, hw, q, {})
                    key = lowered.identity()
                except Exception as exc:
                    _reject("lowering", exc)
                    keys.append(None)
                    continue
                if len(identities) < 2048:
                    identities[tuple(q)] = key
            keys.append(key)
            if key in observations:
                skipped_duplicates += 1
                continue
            observations[key] = None
            unique.append((q, key, lowered))

        if n_workers > 1 and len(unique) > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(unique))) as ex:
                compiled = list(ex.map(_compile_one, unique))
        else:
            compiled = [_compile_one(candidate) for candidate in unique]

        for q, key, kern, error in compiled:
            if kern is None:
                _reject("compilation", error)
                continue
            if (kern.spill_bytes or (max_regs is not None and kern.regs > max_regs)
                    or (max_smem_bytes is not None and kern.smem_bytes > max_smem_bytes)):
                _reject("resources", f"{kern.regs} registers, {kern.smem_bytes} B shared, {kern.spill_bytes} B spills")
                continue
            try:
                ms = _time_kernel_ms(kern, args, shapes, iters=iters)
                out_ok = all(torch.isfinite(args[p.name].float()).all().item() for p in prog.outputs)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                _reject("execution", exc)
                continue
            if not out_ok or not math.isfinite(ms) or ms <= 0.0:
                _reject("measurement", "non-finite outputs or invalid latency")
                continue
            if q == default_q:
                default_ms = ms
            entry = ParetoEntry(
                q_vec=list(q), latency_ms=ms, regs=int(kern.regs),
                smem_bytes=int(kern.smem_bytes), spill_bytes=int(kern.spill_bytes),
                mem_score=int(kern.smem_bytes) + int(kern.regs) * 128,
            )
            evaluated_entries.append(entry)
            observations[key] = entry

        # Each ask needs a matching tell, including aliases of previous builds.
        if proposer is not None:
            for q, key in zip(batch_qs, keys):
                outcome = observations.get(key)
                if outcome is None:
                    proposer.tell(q, feasible=False)
                else:
                    proposer.tell(q, feasible=True, latency_ms=outcome.latency_ms, mem_score=outcome.mem_score)

    if use_surrogate or optimizer is not None:
        proposer = make_schema_proposer(schema, optimizer=optimizer, objective=objective, seed=seed)
        if optimizer is not None:
            eff_strategy = proposer.stats()["optimizer"]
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
            f"(max_regs={max_regs}, max_smem_bytes={max_smem_bytes}). "
            f"First failure: {first_error or 'the optimizer proposed no schedules'}"
        )

    front = _compute_pareto_front(evaluated_entries)
    winner = _pick_by_objective(front, objective)
    if cache:
        from cubeans.ops.torch_ops import clear_fast_kernel_cache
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
            regime=regime,
        )
        clear_fast_kernel_cache()

    return AutotuneResult(
        spec_id=spec_info.spec_id,
        arch=hw.arch,
        dtype=dtype,
        best_q_vec=list(winner.q_vec),
        best_ms=winner.latency_ms,
        default_ms=default_ms,
        speedup=round(default_ms / winner.latency_ms, 4) if default_ms is not None else None,
        evaluated=len(evaluated_entries),
        regs=winner.regs,
        spill_bytes=winner.spill_bytes,
        saved_to_cache=bool(cache),
        elapsed_s=round(time.perf_counter() - t0, 2),
        smem_bytes=winner.smem_bytes,
        objective=objective,
        strategy=eff_strategy,
        pareto_front=front,
        skipped_duplicates=skipped_duplicates,
        failures=dict(failures),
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

    The budget counts proposals. Each distinct emitted kernel is measured
    once. Results report valid measurements, duplicates and failures by stage.
    `default_ms` and `speedup` are None when the default could not be measured.

    Module results use `spec_id:dtype` keys. If a kernel occurs at multiple
    shapes, each key also includes its dimensions (e.g. `:D=128,R=16`).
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
        from cubeans.nn import (
            GeGLU,
            GeGLUMLP,
            LayerNorm,
            ResidualRMSNorm,
            RMSNorm,
            SwiGLU,
            SwiGLUMLP,
        )

        discovered: Dict[Tuple[str, Tuple[Tuple[str, int], ...], str], Tuple[str, Dict[str, int], str]] = {}
        specs = {
            RMSNorm: "norm/rmsnorm_fwd_stats",
            ResidualRMSNorm: "norm/residual_rmsnorm_fwd_stats",
            LayerNorm: "norm/layernorm_fwd",
            SwiGLU: "act/swiglu_fwd",
            SwiGLUMLP: "act/swiglu_fwd",
            GeGLU: "act/geglu_fwd",
            GeGLUMLP: "act/geglu_fwd",
        }

        def _collect(mod, inputs, kwargs, output):
            x = inputs[0] if inputs else kwargs["gate" if isinstance(mod, (SwiGLU, GeGLU)) else "x"]
            spec_id = next(sid for cls, sid in specs.items() if isinstance(mod, cls))
            rows = x.numel() // x.shape[-1]
            is_mlp = isinstance(mod, (SwiGLUMLP, GeGLUMLP))
            dims = {"R": rows, "D": mod.intermediate_size if is_mlp else x.shape[-1]}
            dt = output.dtype if is_mlp else x.dtype
            dt_str = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dt, dtype)
            key = (spec_id, tuple(sorted(dims.items())), dt_str)
            discovered[key] = (spec_id, dims, dt_str)

        hooks = [
            mod.register_forward_hook(_collect, with_kwargs=True)
            for mod in target.modules() if isinstance(mod, tuple(specs))
        ]
        try:
            with torch.no_grad():
                args_t = example_inputs if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
                target(*args_t)
        finally:
            for h in hooks:
                h.remove()

        results: Dict[str, AutotuneResult] = {}
        counts = Counter((sid, dt) for sid, _, dt in discovered.values())
        for sid, dims, dt_str in discovered.values():
            result_key = f"{sid}:{dt_str}"
            if counts[sid, dt_str] > 1:
                result_key += ":" + ",".join(f"{k}={v}" for k, v in sorted(dims.items()))
            results[result_key] = _autotune_single_spec(
                sid,
                shapes=dims,
                dtype=dt_str,
                scalars=scalars,
                warm_starts=warm_starts,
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
