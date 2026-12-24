"""Automated Activation Lifetime & Selective Recomputation Pareto Search (`cubeans.evolve_memory_policy`).

Uses `SurrogateMAPElites` (2D Expected Hypervolume Improvement) to search the Pareto frontier of
`(step_ms, peak_vram_mb)` across:
  - Per-layer selective activation checkpointing (`stash` vs `recompute` via `use_reentrant=False`)
  - CuBeans kernel memory mode (`default` vs `min-memory` Pareto schedules)

Avoids PyTorch's all-or-nothing gradient checkpointing penalty: finds the exact minimum subset of
layers to recompute to stay under `max_vram_mb` (or maximize tokens/sec at larger batch sizes!).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites
from cubeans.ops.torch_ops import get_runtime_config, set_runtime_config


class _CheckpointWrapper(nn.Module):
    """Lightweight toggleable activation-checkpoint wrapper around any layer `nn.Module`."""

    def __init__(self, inner: nn.Module, recompute: bool = False) -> None:
        super().__init__()
        self.inner = inner
        self.recompute = bool(recompute)

    def forward(self, *args, **kwargs):
        if self.recompute and torch.is_grad_enabled():
            if kwargs:
                return _torch_checkpoint(lambda *a: self.inner(*a, **kwargs), *args, use_reentrant=False)
            return _torch_checkpoint(self.inner, *args, use_reentrant=False)
        return self.inner(*args, **kwargs)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


@dataclass
class _MemKnob:
    name: str
    choices: Tuple[str, ...]

    @property
    def limit(self) -> int:
        return len(self.choices)

    @property
    def cardinality(self) -> int:
        return len(self.choices)

    @property
    def values(self) -> Tuple[str, ...]:
        return self.choices


@dataclass
class _MemSchema:
    knobs: List[_MemKnob]

    def default_vector(self) -> List[int]:
        return [0 for _ in self.knobs]


@dataclass
class MemoryParetoEntry:
    policy: Dict[str, str]
    step_ms: float
    peak_vram_mb: float
    vram_savings_pct: float
    speedup_vs_full_ckpt: float
    recomputed_layers: int
    total_layers: int
    q_vec: List[int] = field(default_factory=list)


@dataclass
class MemoryPolicyResult:
    """Result of automated activation recomputation & VRAM-budget Pareto search."""

    baseline_ms: float
    baseline_vram_mb: float
    full_ckpt_ms: float
    full_ckpt_vram_mb: float
    best_ms: float
    best_vram_mb: float
    vram_savings_pct: float
    max_vram_mb: Optional[float]
    best_policy: Dict[str, str]
    pareto_front: List[MemoryParetoEntry]
    evaluated: int
    elapsed_sec: float
    applied: bool = False


def _find_layer_containers(model: nn.Module) -> List[Tuple[str, nn.ModuleList]]:
    """Find transformer block `nn.ModuleList` containers (`layers`, `blocks`, `h`, or any ModuleList)."""
    found: List[Tuple[str, nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
            found.append((name or "layers", mod))
    return found


def _wrap_checkpoint_layers(model: nn.Module) -> List[Tuple[str, _CheckpointWrapper]]:
    wrapped: List[Tuple[str, _CheckpointWrapper]] = []
    for cname, mlist in _find_layer_containers(model):
        for i in range(len(mlist)):
            layer = mlist[i]
            if not isinstance(layer, _CheckpointWrapper):
                cw = _CheckpointWrapper(layer, recompute=False)
                mlist[i] = cw
            else:
                cw = layer
            wrapped.append((f"{cname}.{i}", cw))
    return wrapped


def apply_memory_policy(model: nn.Module, policy: Dict[str, str]) -> int:
    """Apply a selective recomputation + kernel memory-mode policy onto `model`."""
    wrapped = _wrap_checkpoint_layers(model)
    n_recomp = 0
    for lname, cw in wrapped:
        mode = policy.get(lname, "stash")
        cw.recompute = (mode == "recompute")
        if cw.recompute:
            n_recomp += 1
    if "kernel_memory_mode" in policy:
        set_runtime_config(memory_mode=policy["kernel_memory_mode"])
    return n_recomp


def _call_model(model: nn.Module, sample_inputs: Any) -> Any:
    if isinstance(sample_inputs, torch.Tensor):
        return model(sample_inputs)
    if isinstance(sample_inputs, dict):
        return model(**sample_inputs)
    if isinstance(sample_inputs, (tuple, list)):
        return model(*sample_inputs)
    return model(sample_inputs)


def _extract_loss(out: Any, loss_fn: Optional[Callable[[Any], torch.Tensor]]) -> torch.Tensor:
    if loss_fn is not None:
        return loss_fn(out)
    if isinstance(out, torch.Tensor):
        return out.float().pow(2).mean()
    if hasattr(out, "loss") and out.loss is not None:
        return out.loss
    if hasattr(out, "logits"):
        return out.logits.float().pow(2).mean()
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0].float().pow(2).mean()
    raise TypeError(f"Cannot derive loss from output of type {type(out).__name__}")


def _pareto_front_mem(entries: Sequence[MemoryParetoEntry]) -> List[MemoryParetoEntry]:
    ordered = sorted(entries, key=lambda e: (e.step_ms, e.peak_vram_mb))
    front: List[MemoryParetoEntry] = []
    best_vram = float("inf")
    for e in ordered:
        if e.peak_vram_mb < best_vram - 1e-6:
            front.append(e)
            best_vram = e.peak_vram_mb
    return front


def evolve_memory_policy(
    model: nn.Module,
    sample_inputs: Any,
    *,
    loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    max_vram_mb: Optional[float] = None,
    max_candidates: int = 18,
    include_kernel_mem_mode: bool = True,
    warmup: int = 1,
    iters: int = 4,
    seed: int = 42,
    optimizer: Optional[Any] = None,
    apply_best: bool = True,
) -> MemoryPolicyResult:
    """Evolve selective per-layer activation recomputation + kernel memory mode under a VRAM budget."""
    t0 = time.perf_counter()
    wrapped = _wrap_checkpoint_layers(model)
    prev_cfg = get_runtime_config()

    knobs: List[_MemKnob] = [_MemKnob(name=lname, choices=("stash", "recompute")) for lname, _ in wrapped]
    if include_kernel_mem_mode:
        knobs.append(_MemKnob(name="kernel_memory_mode", choices=("default", "min-memory")))
    schema = _MemSchema(knobs=knobs)
    n_layers = len(wrapped)

    def _apply_q(q: Sequence[int]) -> Dict[str, str]:
        pol: Dict[str, str] = {}
        for idx, kb in enumerate(schema.knobs):
            val = kb.choices[int(q[idx]) % kb.limit]
            pol[kb.name] = val
        apply_memory_policy(model, pol)
        return pol

    def _measure() -> Tuple[float, float, bool]:
        is_cuda = next(model.parameters()).is_cuda
        model.train()
        try:
            for _ in range(max(1, warmup)):
                model.zero_grad(set_to_none=True)
                out = _call_model(model, sample_inputs)
                loss = _extract_loss(out, loss_fn)
                loss.backward()
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                for _ in range(max(1, iters)):
                    model.zero_grad(set_to_none=True)
                    out = _call_model(model, sample_inputs)
                    loss = _extract_loss(out, loss_fn)
                    loss.backward()
                e.record()
                torch.cuda.synchronize()
                ms = s.elapsed_time(e) / max(1, iters)
                vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            else:
                ts = time.perf_counter()
                for _ in range(max(1, iters)):
                    model.zero_grad(set_to_none=True)
                    out = _call_model(model, sample_inputs)
                    loss = _extract_loss(out, loss_fn)
                    loss.backward()
                ms = (time.perf_counter() - ts) * 1000.0 / max(1, iters)
                vram_mb = 0.0
            model.zero_grad(set_to_none=True)
            return float(ms), float(vram_mb), True
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if is_cuda:
                    torch.cuda.empty_cache()
                return float("inf"), float("inf"), False
            raise

    # 1. Measure baseline (all stash) and full-checkpoint anchor (all recompute)
    q_stash = [0] * len(knobs)
    q_full = [1 if kb.name != "kernel_memory_mode" else (1 if include_kernel_mem_mode else 0) for kb in knobs]

    pol_stash = _apply_q(q_stash)
    base_ms, base_vram, base_ok = _measure()

    pol_full = _apply_q(q_full)
    full_ms, full_vram, full_ok = _measure()

    # Build structured warm starts (every-other layer, first-k layers, last-k layers, min-memory only)
    warm_starts: List[List[int]] = [q_stash, q_full]
    if n_layers >= 2:
        for frac in (0.25, 0.5, 0.75):
            k_rec = max(1, min(n_layers - 1, int(round(n_layers * frac))))
            # First k layers recomputed (saves early activations longest in backward!)
            q_first = [1 if i < k_rec else 0 for i in range(n_layers)]
            # Alternating strided recompute
            stride = max(2, int(round(n_layers / max(1, k_rec))))
            q_alt = [1 if (i % stride == 0) else 0 for i in range(n_layers)]
            for q_base in (q_first, q_alt):
                if include_kernel_mem_mode:
                    warm_starts.append(q_base + [0])
                    warm_starts.append(q_base + [1])
                else:
                    warm_starts.append(q_base)
        if include_kernel_mem_mode:
            warm_starts.append([0] * n_layers + [1])
            warm_starts.append([1] * n_layers + [0])

    entries: List[MemoryParetoEntry] = []

    def _record(q: Sequence[int], pol: Dict[str, str], ms: float, vram: float, ok: bool) -> None:
        if not ok or not math.isfinite(ms):
            return
        n_rec = sum(1 for i in range(n_layers) if q[i] == 1)
        sav = ((base_vram - vram) / max(base_vram, 1e-6) * 100.0) if (base_ok and base_vram > 0) else 0.0
        spd_fc = (full_ms / max(ms, 1e-9)) if (full_ok and math.isfinite(full_ms)) else 1.0
        entries.append(
            MemoryParetoEntry(
                policy=dict(pol),
                step_ms=ms,
                peak_vram_mb=vram,
                vram_savings_pct=sav,
                speedup_vs_full_ckpt=spd_fc,
                recomputed_layers=n_rec,
                total_layers=n_layers,
                q_vec=list(q),
            )
        )

    _record(q_stash, pol_stash, base_ms, base_vram, base_ok)
    _record(q_full, pol_full, full_ms, full_vram, full_ok)

    if (HAS_SKLEARN or optimizer is not None) and len(knobs) >= 2:
        proposer = make_schema_proposer(
            schema, optimizer=optimizer, objective="pareto", seed=seed, beta=1.25, pool_size=1024
        )
        proposer.seen.add(tuple(q_stash))
        proposer.seen.add(tuple(q_full))
        proposer.tell(q_stash, feasible=base_ok, latency_ms=base_ms if base_ok else None, mem_score=int(round(base_vram * 10.0)) if base_ok else None)
        proposer.tell(q_full, feasible=full_ok, latency_ms=full_ms if full_ok else None, mem_score=int(round(full_vram * 10.0)) if full_ok else None)
        rem = max(0, int(max_candidates) - 2)
        batch = proposer.initial_batch(min(rem, max(4, min(10, len(warm_starts)))), warm_starts=warm_starts)
    else:
        proposer = None
        seen = {tuple(q_stash), tuple(q_full)}
        batch = []
        for ws in warm_starts:
            t = tuple(ws)
            if t not in seen and len(batch) < max(0, int(max_candidates) - 2):
                seen.add(t)
                batch.append(list(ws))

    def _eval_batch(qs: Sequence[Sequence[int]]) -> None:
        for q in qs:
            pol = _apply_q(q)
            ms, vram, ok = _measure()
            if proposer is not None:
                proposer.tell(q, feasible=ok, latency_ms=ms if ok else None, mem_score=int(round(vram * 10.0)) if ok else None)
            _record(q, pol, ms, vram, ok)

    _eval_batch(batch)
    while proposer is not None and len(proposer.all_q) < max_candidates:
        rem = max_candidates - len(proposer.all_q)
        nxt = proposer.ask(min(4, rem))
        if not nxt:
            break
        _eval_batch(nxt)

    pareto = _pareto_front_mem(entries)
    if max_vram_mb is not None:
        feas = [e for e in entries if e.peak_vram_mb <= max_vram_mb]
        best = min(feas, key=lambda e: e.step_ms) if feas else min(entries, key=lambda e: e.peak_vram_mb)
    else:
        # Pick knee point minimizing normalized (ms + vram)
        if len(pareto) >= 2:
            ms_min, ms_max = min(e.step_ms for e in pareto), max(e.step_ms for e in pareto)
            vm_min, vm_max = min(e.peak_vram_mb for e in pareto), max(e.peak_vram_mb for e in pareto)
            best = min(
                pareto,
                key=lambda e: (e.step_ms - ms_min) / max(ms_max - ms_min, 1e-6)
                + (e.peak_vram_mb - vm_min) / max(vm_max - vm_min, 1e-6),
            )
        else:
            best = pareto[0] if pareto else entries[0]

    if apply_best:
        apply_memory_policy(model, best.policy)
    else:
        apply_memory_policy(model, pol_stash)
        set_runtime_config(memory_mode=prev_cfg["memory_mode"])

    return MemoryPolicyResult(
        baseline_ms=base_ms,
        baseline_vram_mb=base_vram,
        full_ckpt_ms=full_ms,
        full_ckpt_vram_mb=full_vram,
        best_ms=best.step_ms,
        best_vram_mb=best.peak_vram_mb,
        vram_savings_pct=best.vram_savings_pct,
        max_vram_mb=max_vram_mb,
        best_policy=best.policy,
        pareto_front=pareto,
        evaluated=len(entries),
        elapsed_sec=time.perf_counter() - t0,
        applied=apply_best,
    )


__all__ = [
    "MemoryParetoEntry",
    "MemoryPolicyResult",
    "apply_memory_policy",
    "evolve_memory_policy",
]
