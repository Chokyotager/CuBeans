"""Automated Mixed-Precision & Sparsity Pareto Search (`cubeans.evolve_precision`, `cubeans.evolve_sparsity`, `cubeans.evolve_model_policy`).

Uses `SurrogateMAPElites` (ExtraTrees + 2D Expected Hypervolume Improvement) to evolve per-layer /
per-module precision (`bf16`, `fp8_cached`, `fp8_fwd`, `fp8_all`) and sparsity (`sparse_24` hardware
`mma.sp`, Bean `IntervalSkip` sliding-window + sink attention) policies on any PyTorch model,
returning the full non-dominated `(latency_ms, quality_error)` Pareto frontier and auto-selecting
the fastest policy within the caller's accuracy budget `max_error`.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites
from cubeans.nn.sparse import (
    ATTN_SPARSITY_MODES,
    AdaptiveLinear,
    AdaptiveMLP,
    AdaptiveSparseAttention,
    BLOCK_MODES,
    LM_HEAD_MODES,
    MLP_MODES,
    MoDBlock,
    ShortlistLMHead,
    calibrate_model_salience,
    supports_lowrank,
    supports_mxfp4,
    supports_sparse_24,
)


@dataclass
class _PolicyKnob:
    name: str
    choices: Tuple[str, ...]
    group_kind: str  # "linear" | "attention"
    module_names: Tuple[str, ...]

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
class _PolicySchema:
    knobs: List[_PolicyKnob]

    def default_vector(self) -> List[int]:
        return [0 for _ in self.knobs]


@dataclass
class PolicyParetoEntry:
    policy: Dict[str, str]
    latency_ms: float
    speedup_vs_bf16: float
    quality_error: float
    peak_mem_mb: float
    q_vec: List[int] = field(default_factory=list)


@dataclass
class PolicySearchResult:
    """Result of automated mixed-precision and/or sparsity Pareto search."""

    baseline_ms: float
    baseline_mem_mb: float
    best_ms: float
    best_error: float
    best_mem_mb: float
    speedup_vs_bf16: float
    best_policy: Dict[str, str]
    max_error: float
    pareto_front: List[PolicyParetoEntry]
    evaluated: int
    elapsed_sec: float
    mode_counts: Dict[str, int] = field(default_factory=dict)
    applied: bool = False


def _policy_cache_path() -> Path:
    base = Path(os.environ.get("CUBEANS_CACHE_DIR", str(Path.home() / ".cache" / "cubeans")))
    return base / "tuned" / "model_policies.json"


def _set_submodule(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _is_swiglu_mlp_module(mod: nn.Module) -> bool:
    if isinstance(mod, AdaptiveMLP):
        return True
    # Some decoder blocks own the three projections directly. Replacing the
    # entire block with an MLP would also discard its attention and residuals.
    if any(hasattr(mod, attr) for attr in ("attn", "self_attn", "q_proj", "qkv_proj")):
        return False
    gp = getattr(mod, "gate_proj", None)
    up = getattr(mod, "up_proj", None)
    dp = getattr(mod, "down_proj", None)
    return (
        isinstance(gp, (nn.Linear, AdaptiveLinear))
        and isinstance(up, (nn.Linear, AdaptiveLinear))
        and isinstance(dp, (nn.Linear, AdaptiveLinear))
        and gp.out_features == up.out_features == dp.in_features
        and gp.in_features == up.in_features == dp.out_features
    )


def prepare_adaptive_model(
    model: nn.Module,
    *,
    min_features: int = 64,
    include_linear: bool = True,
    include_attention: bool = True,
    include_mlp: bool = False,
) -> Tuple[Dict[str, AdaptiveLinear], Dict[str, AdaptiveSparseAttention]]:
    """Wrap eligible `nn.Linear` submodules with zero-copy `AdaptiveLinear` and discover `AdaptiveSparseAttention`.

    When `include_mlp=True` (opt-in lossy path), SwiGLU MLP submodules are wrapped with `AdaptiveMLP`
    (accessible via `prepare_adaptive_model_full`) and their inner projections are excluded from
    standalone `AdaptiveLinear` wrapping.
    """
    linears, attns, _mlps = prepare_adaptive_model_full(
        model,
        min_features=min_features,
        include_linear=include_linear,
        include_attention=include_attention,
        include_mlp=include_mlp,
    )
    return linears, attns


def prepare_adaptive_model_full(
    model: nn.Module,
    *,
    min_features: int = 64,
    include_linear: bool = True,
    include_attention: bool = True,
    include_mlp: bool = False,
    mlp_targets: Optional[set[str]] = None,
) -> Tuple[Dict[str, AdaptiveLinear], Dict[str, AdaptiveSparseAttention], Dict[str, AdaptiveMLP]]:
    """Wrap eligible `nn.Linear`, `AdaptiveSparseAttention`, and (optionally) SwiGLU `AdaptiveMLP` modules."""
    linears: Dict[str, AdaptiveLinear] = {}
    attns: Dict[str, AdaptiveSparseAttention] = {}
    mlps: Dict[str, AdaptiveMLP] = {}
    mlp_child_prefixes: List[str] = []

    if include_mlp:
        for name, mod in list(model.named_modules()):
            if not name:
                continue
            if isinstance(mod, AdaptiveMLP):
                mlps[name] = mod
                mlp_child_prefixes.append(name + ".")
            elif (
                (mlp_targets is None or name in mlp_targets)
                and _is_swiglu_mlp_module(mod)
                and mod.gate_proj.in_features >= min_features
            ):
                wrapped_mlp = AdaptiveMLP.from_swiglu_mlp(mod, mode="dense")
                _set_submodule(model, name, wrapped_mlp)
                mlps[name] = wrapped_mlp
                mlp_child_prefixes.append(name + ".")

    lm_head_prefixes: List[str] = [
        name + "." for name, mod in model.named_modules() if name and isinstance(mod, ShortlistLMHead)
    ]

    for name, mod in list(model.named_modules()):
        if not name:
            continue
        if include_linear:
            if any(name.startswith(pref) for pref in mlp_child_prefixes):
                continue
            if any(name.startswith(pref) for pref in lm_head_prefixes):
                continue
            if isinstance(mod, AdaptiveLinear):
                linears[name] = mod
            elif (
                isinstance(mod, nn.Linear)
                and mod.in_features >= min_features
                and mod.out_features >= min_features
                and mod.in_features % 16 == 0
                and mod.out_features % 16 == 0
            ):
                wrapped = AdaptiveLinear.from_linear(mod, mode="bf16")
                _set_submodule(model, name, wrapped)
                linears[name] = wrapped
        if include_attention and isinstance(mod, AdaptiveSparseAttention):
            attns[name] = mod

    return linears, attns, mlps


def _is_transformer_decoder_block(mod: nn.Module) -> bool:
    if isinstance(mod, MoDBlock):
        return True
    has_attn = hasattr(mod, "self_attn") or hasattr(mod, "attn")
    has_mlp = hasattr(mod, "mlp") or hasattr(mod, "feed_forward")
    return has_attn and has_mlp


def prepare_adaptive_lm_head(model: nn.Module, *, min_vocab: int = 16384) -> Dict[str, ShortlistLMHead]:
    """Wrap eligible large-vocabulary `lm_head` (`nn.Linear` with `out_features >= min_vocab`) with `ShortlistLMHead`."""
    heads: Dict[str, ShortlistLMHead] = {}
    for name, mod in list(model.named_modules()):
        if not name:
            continue
        if isinstance(mod, ShortlistLMHead):
            heads[name] = mod
        elif (
            isinstance(mod, nn.Linear)
            and any(k in name.lower() for k in ("lm_head", "output_head", "vocab_head"))
            and int(mod.out_features) >= min_vocab
        ):
            wrapped = ShortlistLMHead(mod, mode="full")
            _set_submodule(model, name, wrapped)
            heads[name] = wrapped
    return heads


def prepare_adaptive_blocks(model: nn.Module) -> Dict[str, MoDBlock]:
    """Wrap eligible Transformer decoder layers inside `nn.ModuleList` with zero-copy `MoDBlock`."""
    blocks: Dict[str, MoDBlock] = {}
    for parent_name, parent_mod in list(model.named_modules()):
        if isinstance(parent_mod, nn.ModuleList) and len(parent_mod) >= 4:
            for idx in range(len(parent_mod)):
                child = parent_mod[idx]
                qname = f"{parent_name}.{idx}" if parent_name else str(idx)
                if isinstance(child, MoDBlock):
                    blocks[qname] = child
                elif _is_transformer_decoder_block(child):
                    wrapped = MoDBlock(child, mode="dense")
                    parent_mod[idx] = wrapped
                    blocks[qname] = wrapped
    return blocks


def _extract_layer_index(mod_name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)", mod_name)
    return int(m.group(1)) if m else None


def _band_for_layer(layer_idx: int, num_layers: int) -> str:
    """Group layers into 3 high-leverage depth bands (`bookend`, `early_mid`, `deep_mid`)."""
    if num_layers <= 4:
        return f"L{layer_idx}"
    edge = 2 if num_layers >= 8 else 1
    if layer_idx < edge or layer_idx >= num_layers - edge:
        return "band_bookend"
    mid_lo = edge
    mid_hi = num_layers - edge
    mid_split = mid_lo + (mid_hi - mid_lo) // 2
    return "band_early_mid" if layer_idx < mid_split else "band_deep_mid"


def _infer_group_key(mod_name: str, group_by: str, num_layers: int = 0) -> str:
    """Group module names into clean, interpretable policy knobs (`module`, `layer`, `role`, or `band`)."""
    if group_by == "module":
        return mod_name
    low = mod_name.lower()
    if any(k in low for k in ("lm_head", "head", "classifier", "embed")):
        return mod_name
    # Strip `.layer.` introduced by `MoDBlock` wrapper so group keys stay clean & stable
    clean_name = mod_name.replace(".layer.", ".")
    m = re.match(r"^((?:[a-zA-Z0-9_]+\.)*(?:layers|blocks|h)\.\d+)(?:\.(.*))?$", clean_name)
    if m:
        layer_prefix = m.group(1)
        tail = (m.group(2) or "").lower()
        if group_by == "band" and num_layers > 0:
            lidx = _extract_layer_index(layer_prefix)
            btag = _band_for_layer(lidx, num_layers) if lidx is not None else layer_prefix
            if any(k in tail for k in ("k_proj", "v_proj", "q_proj", "qkv", "o_proj", "out_proj", "c_proj")):
                return f"{btag}.attn"
            if "mlp" in tail or any(k in tail for k in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")):
                return f"{btag}.mlp"
            return btag
        if group_by == "layer":
            return layer_prefix
        # group_by == "role": separate Q vs KV vs O vs MLP gate/up vs MLP down per layer
        if any(k in tail for k in ("k_proj", "v_proj")):
            return f"{layer_prefix}.attn_kv"
        if any(k in tail for k in ("q_proj", "qkv")):
            return f"{layer_prefix}.attn_q"
        if any(k in tail for k in ("o_proj", "out_proj", "c_proj")):
            return f"{layer_prefix}.attn_out"
        if any(k in tail for k in ("gate_proj", "up_proj", "w1", "w3", "fc1")):
            return f"{layer_prefix}.mlp_up"
        if any(k in tail for k in ("down_proj", "w2", "fc2")):
            return f"{layer_prefix}.mlp_down"
        return f"{layer_prefix}.{tail}" if tail else layer_prefix
    return clean_name


def _build_policy_schema(
    linears: Dict[str, AdaptiveLinear],
    attns: Dict[str, AdaptiveSparseAttention],
    *,
    linear_modes: Sequence[str],
    attn_modes: Sequence[str],
    mlps: Optional[Dict[str, AdaptiveMLP]] = None,
    mlp_modes: Sequence[str] = (),
    blocks: Optional[Dict[str, MoDBlock]] = None,
    block_modes: Sequence[str] = (),
    lm_heads: Optional[Dict[str, ShortlistLMHead]] = None,
    lm_head_modes: Sequence[str] = (),
    group_by: str = "role",
) -> Tuple[
    _PolicySchema,
    Dict[str, List[AdaptiveLinear]],
    Dict[str, List[AdaptiveSparseAttention]],
    Dict[str, List[AdaptiveMLP]],
    Dict[str, List[MoDBlock]],
    Dict[str, List[ShortlistLMHead]],
]:
    all_names = list(linears) + list(attns) + list(mlps or ()) + list(blocks or ())
    l_indices = [idx for n in all_names if (idx := _extract_layer_index(n)) is not None]
    num_layers = (max(l_indices) + 1) if l_indices else 0

    lin_groups: Dict[str, List[Tuple[str, AdaptiveLinear]]] = {}
    for name, mod in linears.items():
        gk = _infer_group_key(name, group_by, num_layers=num_layers)
        lin_groups.setdefault(gk, []).append((name, mod))

    knobs: List[_PolicyKnob] = []
    lin_map: Dict[str, List[AdaptiveLinear]] = {}
    attn_map: Dict[str, List[AdaptiveSparseAttention]] = {}
    mlp_map: Dict[str, List[AdaptiveMLP]] = {}
    block_map: Dict[str, List[MoDBlock]] = {}
    lm_head_map: Dict[str, List[ShortlistLMHead]] = {}

    for gk, items in lin_groups.items():
        mods = [m for _, m in items]
        names = tuple(n for n, _ in items)
        valid_choices: List[str] = []
        for mode in linear_modes:
            if mode == "sparse_24":
                if all(supports_sparse_24(m.in_features, m.out_features, m.weight.dtype, m.weight.device) for m in mods):
                    valid_choices.append(mode)
            elif mode == "mxfp4":
                if all(supports_mxfp4(m.in_features, m.out_features, m.weight.dtype, m.weight.device) for m in mods):
                    valid_choices.append(mode)
            elif mode in ("lowrank_50", "lowrank_50_fp8"):
                if all(supports_lowrank(m.in_features, m.out_features, 0.5) for m in mods):
                    valid_choices.append(mode)
            elif mode in ("lowrank_25", "lowrank_25_fp8"):
                if all(supports_lowrank(m.in_features, m.out_features, 0.25) for m in mods):
                    valid_choices.append(mode)
            else:
                valid_choices.append(mode)
        if not valid_choices:
            valid_choices = ["bf16"]
        if "bf16" not in valid_choices:
            valid_choices.insert(0, "bf16")
        if len(valid_choices) >= 2:
            knobs.append(_PolicyKnob(name=gk, choices=tuple(valid_choices), group_kind="linear", module_names=names))
            lin_map[gk] = mods

    if mlps and len(mlp_modes) >= 2:
        mlp_groups: Dict[str, List[Tuple[str, AdaptiveMLP]]] = {}
        for name, mod in mlps.items():
            gk = _infer_group_key(name, group_by, num_layers=num_layers) if group_by == "band" else name
            mlp_groups.setdefault(gk, []).append((name, mod))
        choices = tuple(m for m in mlp_modes if m in MLP_MODES)
        if "dense" not in choices:
            choices = ("dense",) + choices
        if len(choices) >= 2:
            for gk, items in mlp_groups.items():
                knobs.append(_PolicyKnob(name=gk, choices=choices, group_kind="mlp", module_names=tuple(n for n, _ in items)))
                mlp_map[gk] = [m for _, m in items]

    if blocks and len(block_modes) >= 2:
        blk_groups: Dict[str, List[Tuple[str, MoDBlock]]] = {}
        for name, mod in blocks.items():
            gk = f"{_infer_group_key(name, group_by, num_layers=num_layers)}.block" if group_by == "band" else f"{name}.block"
            blk_groups.setdefault(gk, []).append((name, mod))
        choices = tuple(m for m in block_modes if m in BLOCK_MODES)
        if "dense" not in choices:
            choices = ("dense",) + choices
        if len(choices) >= 2:
            for gk, items in blk_groups.items():
                # Never allow full "skip" on bookend band (L0..1 / last 2 layers) by default
                eff_choices = tuple(c for c in choices if not ("bookend" in gk and c == "skip"))
                if len(eff_choices) >= 2:
                    knobs.append(_PolicyKnob(name=gk, choices=eff_choices, group_kind="block", module_names=tuple(n for n, _ in items)))
                    block_map[gk] = [m for _, m in items]

    if lm_heads and len(lm_head_modes) >= 2:
        for name, mod in lm_heads.items():
            V = int(mod.lm_head.weight.shape[0])
            valid = []
            for m in lm_head_modes:
                if m not in LM_HEAD_MODES:
                    continue
                if m == "shortlist_32k" and V <= 32768:
                    continue
                if m == "shortlist_16k" and V <= 16384:
                    continue
                valid.append(m)
            if "full" not in valid:
                valid.insert(0, "full")
            if len(valid) >= 2:
                knobs.append(_PolicyKnob(name=name, choices=tuple(valid), group_kind="lm_head", module_names=(name,)))
                lm_head_map[name] = [mod]

    if len(attn_modes) >= 2:
        for name, mod in attns.items():
            choices = tuple(m for m in attn_modes if m in ATTN_SPARSITY_MODES)
            if "dense" not in choices:
                choices = ("dense",) + choices
            if len(choices) >= 2:
                knobs.append(_PolicyKnob(name=name, choices=choices, group_kind="attention", module_names=(name,)))
                attn_map[name] = [mod]

    return _PolicySchema(knobs=knobs), lin_map, attn_map, mlp_map, block_map, lm_head_map


def apply_model_policy(
    model: nn.Module,
    policy: Dict[str, str],
    *,
    group_by: str = "role",
    include_mlp: bool = False,
    include_blocks: bool = False,
    include_lm_head: bool = False,
) -> Dict[str, int]:
    """Apply a named precision/sparsity policy dictionary onto `model` (wrapping linears/MLPs/blocks/lm_head if needed)."""
    wants_blocks = include_blocks or any(k.endswith(".block") or v in ("mod_75", "mod_50", "mod_25") for k, v in policy.items())
    wants_lmh = include_lm_head or any(v in ("last_token", "shortlist_32k", "shortlist_16k") for v in policy.values())
    lm_heads = prepare_adaptive_lm_head(model) if wants_lmh else {}
    blocks = prepare_adaptive_blocks(model) if wants_blocks else {}
    # Attention, linear and MLP knobs share values such as "dense" and
    # "sparse_24". Only a matching module or band key should opt an MLP in.
    targets = None
    if not include_mlp:
        targets = {key for key, mode in policy.items() if mode in MLP_MODES}
        if group_by == "band":
            names = [name for name, _ in model.named_modules()]
            depth = max((i for n in names if (i := _extract_layer_index(n)) is not None), default=-1) + 1
            targets |= {n for n in names if _infer_group_key(n, group_by, depth) in targets}
    linears, attns, mlps = prepare_adaptive_model_full(model, include_mlp=True, mlp_targets=targets)
    all_names = list(linears) + list(attns) + list(mlps) + list(blocks)
    l_indices = [idx for n in all_names if (idx := _extract_layer_index(n)) is not None]
    num_layers = (max(l_indices) + 1) if l_indices else 0
    counts: Dict[str, int] = {}
    for name, mod in linears.items():
        gk = _infer_group_key(name, group_by, num_layers=num_layers)
        mode = policy.get(name, policy.get(gk))
        if mode is not None:
            mod.set_mode(mode)
            counts[mode] = counts.get(mode, 0) + 1
    for name, mod in mlps.items():
        # Match _build_policy_schema, which groups MLPs only in band mode.
        gk = _infer_group_key(name, group_by, num_layers=num_layers) if group_by == "band" else name
        mode = policy.get(name, policy.get(gk))
        if mode is not None:
            mod.set_mode(mode)
            counts[mode] = counts.get(mode, 0) + 1
    for name, mod in blocks.items():
        gk = f"{_infer_group_key(name, group_by, num_layers=num_layers)}.block"
        mode = policy.get(f"{name}.block", policy.get(name, policy.get(gk)))
        if mode is not None:
            mod.set_mode(mode)
            counts[mode] = counts.get(mode, 0) + 1
    for name, mod in lm_heads.items():
        mode = policy.get(name)
        if mode is not None:
            mod.set_mode(mode)
            counts[mode] = counts.get(mode, 0) + 1
    for name, mod in attns.items():
        mode = policy.get(name)
        if mode is not None:
            mod.set_mode(mode)
            counts[mode] = counts.get(mode, 0) + 1
    return counts


def _extract_primary_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
        return out.logits
    if isinstance(out, dict):
        for k in ("logits", "loss", "last_hidden_state"):
            if k in out and isinstance(out[k], torch.Tensor):
                return out[k]
    raise TypeError(f"Cannot extract primary tensor from model output of type {type(out).__name__}")


def kl_divergence_error(
    out: Any,
    ref: Any,
    *,
    active_vocab_idx: Optional[torch.Tensor] = None,
) -> float:
    """Mean token-level KL divergence `KL(softmax(ref) || softmax(out))` for vocabulary logits.

    Handles `ShortlistLMHead` modes seamlessly:
      - `last_token` (`t.shape[1] == 1 < r.shape[1]`): compares `t[:, -1:, :]` against `r[:, -1:, :]`
      - `shortlist_*` (`t.shape[-1] < r.shape[-1]` with `active_vocab_idx`): computes exact
        KL over the active subset plus the dropped tail probability mass penalty.
    """
    t = _extract_primary_tensor(out).detach().float()
    r = _extract_primary_tensor(ref).detach().float()
    if not torch.isfinite(t).all():
        return float("inf")
    if t.dim() == 3 and r.dim() == 3 and t.shape[1] == 1 and r.shape[1] > 1:
        r = r[:, -1:, :]
    if t.shape[-1] < r.shape[-1] and active_vocab_idx is not None and int(active_vocab_idx.numel()) == int(t.shape[-1]):
        idx = active_vocab_idx.to(device=r.device, dtype=torch.long)
        log_p_ref_full = F.log_softmax(r, dim=-1)
        p_ref_full = log_p_ref_full.exp()
        p_ref_sub = p_ref_full.index_select(-1, idx)
        log_p_ref_sub = log_p_ref_full.index_select(-1, idx)
        log_p_cand = F.log_softmax(t, dim=-1)
        mass_sub = p_ref_sub.sum(dim=-1).clamp(1e-7, 1.0)
        kl_sub = (p_ref_sub * (log_p_ref_sub - log_p_cand)).sum(dim=-1)
        mass_drop = (1.0 - mass_sub).clamp_min(0.0)
        kl_drop = mass_drop * (16.11809565 - (-mass_drop.clamp_min(1e-7).log()))
        kl = (kl_sub + kl_drop.clamp_min(0.0)).mean()
        return float(max(0.0, kl.item()))
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_cand = F.log_softmax(t, dim=-1)
    p_ref = log_p_ref.exp()
    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean()
    return float(max(0.0, kl.item()))


def _default_quality_error(out: Any, ref: Any, *, active_vocab_idx: Optional[torch.Tensor] = None) -> float:
    """Relative L2 error (or token-level KL divergence when outputs look like vocabulary logits `[B, T, V>=1024]`)."""
    t = _extract_primary_tensor(out).detach().float()
    r = _extract_primary_tensor(ref).detach().float()
    if not torch.isfinite(t).all():
        return float("inf")
    if (t.dim() == 3 and t.shape[-1] >= 1024) or (r.dim() == 3 and r.shape[-1] >= 1024):
        return kl_divergence_error(t, r, active_vocab_idx=active_vocab_idx)
    rel_l2 = float((t - r).norm() / (r.norm() + 1e-6))
    return rel_l2


def _call_model(model: nn.Module, sample_inputs: Any) -> Any:
    if isinstance(sample_inputs, torch.Tensor):
        return model(sample_inputs)
    if isinstance(sample_inputs, dict):
        return model(**sample_inputs)
    if isinstance(sample_inputs, (tuple, list)):
        return model(*sample_inputs)
    return model(sample_inputs)


def _pareto_front_entries(entries: Sequence[PolicyParetoEntry]) -> List[PolicyParetoEntry]:
    """Compute non-dominated 2D frontier minimizing `(latency_ms, quality_error)`."""
    ordered = sorted(entries, key=lambda e: (e.latency_ms, e.quality_error))
    front: List[PolicyParetoEntry] = []
    best_err = float("inf")
    for e in ordered:
        if e.quality_error < best_err - 1e-12:
            front.append(e)
            best_err = e.quality_error
    return front


def evolve_model_policy(
    model: nn.Module,
    sample_inputs: Any,
    *,
    linear_modes: Optional[Sequence[str]] = None,
    attn_modes: Optional[Sequence[str]] = None,
    mlp_modes: Optional[Sequence[str]] = None,
    block_modes: Optional[Sequence[str]] = None,
    lm_head_modes: Optional[Sequence[str]] = None,
    allow_lossy: bool = False,
    calibrate: Optional[bool] = None,
    training: bool = False,
    loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    error_fn: Optional[Callable[[Any, Any], float]] = None,
    max_error: float = 0.08,
    max_candidates: int = 24,
    group_by: str = "auto",
    warmup: int = 2,
    iters: int = 8,
    seed: int = 42,
    optimizer: Optional[Any] = None,
    apply_best: bool = True,
    save_name: Optional[str] = None,
) -> PolicySearchResult:
    """Run `SurrogateMAPElites` 2D Pareto search over mixed-precision & sparsity policies on `model`.

    Minimizes `(latency_ms, quality_error)` directly on the host GPU, returning the full
    non-dominated Pareto frontier and applying the fastest policy satisfying `quality_error <= max_error`.

    Aggressive lossy modes (`mxfp4`, `lowrank_50/25`, activation-calibrated `AdaptiveMLP` neuron
    pruning/`mod50_*`/`skip`, full-block `MoDBlock` token-routing/`skip`, `sink4_win64/32`, and
    dynamic `nsa_top*`) are **strictly opt-in** via `allow_lossy=True` (default `False`).
    """
    t0 = time.perf_counter()
    if linear_modes is None:
        if training:
            linear_modes = ("bf16", "fp8_fwd", "fp8_all")
        elif allow_lossy:
            linear_modes = ("bf16", "sparse_24", "fp8_cached", "mxfp4", "lowrank_75", "lowrank_50", "lowrank_50_fp8", "lowrank_25_fp8")
        else:
            linear_modes = ("bf16", "fp8_cached", "sparse_24")
    if attn_modes is None:
        if training:
            attn_modes = ("dense",)
        elif allow_lossy:
            attn_modes = ("dense", "window_512", "sink4_win128", "sink4_win64", "sink4_win32", "nsa_top4", "skip")
        else:
            attn_modes = ("dense", "window_512", "sink4_win256", "sink4_win128")
    if mlp_modes is None:
        if (not training) and allow_lossy:
            mlp_modes = (
                "dense", "sparse_24", "fp8",
                "keep_75", "keep_50", "keep_37", "keep_25", "keep_18",
                "sparse24_keep75", "sparse24_keep50", "sparse24_keep37", "sparse24_keep25",
                "mod50_sparse24_keep50",
                "fp8_keep_75", "fp8_keep_50", "fp8_keep_37", "fp8_keep_25",
                "mod50_keep50", "mod50_keep25", "skip",
            )
        else:
            mlp_modes = ()
    if block_modes is None:
        if (not training) and allow_lossy:
            block_modes = ("dense", "mod_75", "mod_50", "mod_25", "skip")
        else:
            block_modes = ()
    if lm_head_modes is None:
        if (not training) and allow_lossy:
            lm_head_modes = ("full", "shortlist_32k", "shortlist_16k")
        else:
            lm_head_modes = ()

    use_blocks = len(block_modes) >= 2
    use_mlp = len(mlp_modes) >= 2
    use_lm_head = len(lm_head_modes) >= 2
    lm_heads = prepare_adaptive_lm_head(model) if use_lm_head else {}
    blocks = prepare_adaptive_blocks(model) if use_blocks else {}
    linears, attns, mlps = prepare_adaptive_model_full(
        model,
        include_linear=len(linear_modes) >= 1,
        include_attention=len(attn_modes) >= 1,
        include_mlp=use_mlp,
    )
    eff_group_by = group_by
    if eff_group_by == "auto":
        all_n = list(linears) + list(mlps) + list(blocks)
        l_idx = [i for n in all_n if (i := _extract_layer_index(n)) is not None]
        eff_group_by = "band" if (allow_lossy and len(set(l_idx)) >= 6) else "role"

    schema, lin_map, attn_map, mlp_map, block_map, lm_head_map = _build_policy_schema(
        linears, attns,
        linear_modes=linear_modes, attn_modes=attn_modes,
        mlps=mlps, mlp_modes=mlp_modes,
        blocks=blocks, block_modes=block_modes,
        lm_heads=lm_heads, lm_head_modes=lm_head_modes,
        group_by=eff_group_by,
    )

    def _apply_q(q: Sequence[int]) -> Dict[str, str]:
        pol: Dict[str, str] = {}
        for knob, idx in zip(schema.knobs, q):
            choice = knob.choices[int(idx) % knob.limit]
            pol[knob.name] = choice
            if knob.group_kind == "linear":
                for m in lin_map[knob.name]:
                    m.set_mode(choice)
            elif knob.group_kind == "mlp":
                for m in mlp_map[knob.name]:
                    m.set_mode(choice)
            elif knob.group_kind == "block":
                for m in block_map[knob.name]:
                    m.set_mode(choice)
            elif knob.group_kind == "lm_head":
                for m in lm_head_map[knob.name]:
                    m.set_mode(choice)
            else:
                for m in attn_map[knob.name]:
                    m.set_mode(choice)
        return pol

    def _measure_step() -> Tuple[Any, float, float]:
        is_cuda = next(model.parameters()).is_cuda
        if training:
            model.train()
            # Warmup
            for _ in range(max(1, warmup)):
                model.zero_grad(set_to_none=True)
                out = _call_model(model, sample_inputs)
                loss = loss_fn(out) if loss_fn is not None else _extract_primary_tensor(out).float().pow(2).mean()
                loss.backward()
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                for _ in range(max(1, iters)):
                    model.zero_grad(set_to_none=True)
                    out = _call_model(model, sample_inputs)
                    loss = loss_fn(out) if loss_fn is not None else _extract_primary_tensor(out).float().pow(2).mean()
                    loss.backward()
                e.record()
                torch.cuda.synchronize()
                ms = s.elapsed_time(e) / max(1, iters)
                mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            else:
                ts = time.perf_counter()
                for _ in range(max(1, iters)):
                    model.zero_grad(set_to_none=True)
                    out = _call_model(model, sample_inputs)
                    loss = loss_fn(out) if loss_fn is not None else _extract_primary_tensor(out).float().pow(2).mean()
                    loss.backward()
                ms = (time.perf_counter() - ts) * 1000.0 / max(1, iters)
                mem_mb = 0.0
            return out, float(ms), float(mem_mb)

        model.eval()
        with torch.no_grad():
            for _ in range(max(1, warmup)):
                out = _call_model(model, sample_inputs)
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                for _ in range(max(1, iters)):
                    out = _call_model(model, sample_inputs)
                e.record()
                torch.cuda.synchronize()
                ms = s.elapsed_time(e) / max(1, iters)
                mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            else:
                ts = time.perf_counter()
                for _ in range(max(1, iters)):
                    out = _call_model(model, sample_inputs)
                ms = (time.perf_counter() - ts) * 1000.0 / max(1, iters)
                mem_mb = 0.0
        return out, float(ms), float(mem_mb)

    # 1. Exact BF16/FP16 dense baseline (+ activation calibration for Wanda-2:4, ASVD, AdaptiveMLP & MoDBlock!)
    default_q = schema.default_vector()
    base_policy = _apply_q(default_q)
    wants_calib = (not training) and (
        bool(allow_lossy)
        or ("sparse_24" in linear_modes)
        or any("sparse" in m for m in mlp_modes)
    )
    do_calib = wants_calib if calibrate is None else bool(calibrate)
    if do_calib:
        calibrate_model_salience(model, sample_inputs)
    ref_out, baseline_ms, baseline_mem_mb = _measure_step()
    ref_tensor = _extract_primary_tensor(ref_out).detach().clone()

    if not schema.knobs:
        entry = PolicyParetoEntry(base_policy, baseline_ms, 1.0, 0.0, baseline_mem_mb, [])
        return PolicySearchResult(
            baseline_ms=baseline_ms, baseline_mem_mb=baseline_mem_mb,
            best_ms=baseline_ms, best_error=0.0, best_mem_mb=baseline_mem_mb,
            speedup_vs_bf16=1.0, best_policy=base_policy, max_error=max_error,
            pareto_front=[entry], evaluated=1, elapsed_sec=time.perf_counter() - t0,
            mode_counts={}, applied=apply_best,
        )

    # 2. Construct high-signal warm-start anchor policies (covering precision, MLP sparsity, MoD, & hybrid bands!)
    warm_starts: List[List[int]] = [list(default_q)]

    def _uniform_q(
        target_lin: Optional[str] = None,
        target_attn: Optional[str] = None,
        target_mlp: Optional[str] = None,
        target_block: Optional[str] = None,
        target_lm_head: Optional[str] = None,
        keep_head_bf16: bool = False,
        keep_bookend_dense: bool = False,
        bookend_mlp: Optional[str] = None,
        early_mid_mlp: Optional[str] = None,
        deep_mid_mlp: Optional[str] = None,
        deep_mid_block: Optional[str] = None,
    ) -> List[int]:
        q = list(default_q)
        for i, kb in enumerate(schema.knobs):
            nm = kb.name.lower()
            is_bookend = "bookend" in nm
            is_early = "early_mid" in nm
            is_deep = "deep_mid" in nm
            if kb.group_kind == "linear" and target_lin is not None:
                if keep_head_bf16 and any(h in nm for h in ("lm_head", "head", "classifier")):
                    q[i] = 0
                elif keep_bookend_dense and is_bookend:
                    q[i] = 0
                elif target_lin in kb.choices:
                    q[i] = kb.choices.index(target_lin)
            elif kb.group_kind == "mlp":
                c = None
                if is_bookend and bookend_mlp is not None:
                    c = bookend_mlp
                elif is_early and early_mid_mlp is not None:
                    c = early_mid_mlp
                elif is_deep and deep_mid_mlp is not None:
                    c = deep_mid_mlp
                elif not (keep_bookend_dense and is_bookend):
                    c = target_mlp
                if c is not None and c in kb.choices:
                    q[i] = kb.choices.index(c)
            elif kb.group_kind == "block":
                c = deep_mid_block if (is_deep and deep_mid_block is not None) else (
                    None if (keep_bookend_dense and is_bookend) else target_block
                )
                if c is not None and c in kb.choices:
                    q[i] = kb.choices.index(c)
            elif kb.group_kind == "lm_head" and target_lm_head is not None:
                if target_lm_head in kb.choices:
                    q[i] = kb.choices.index(target_lm_head)
            elif kb.group_kind == "attention" and target_attn is not None:
                if target_attn in kb.choices:
                    q[i] = kb.choices.index(target_attn)
        return q

    # Order warm-starts by Pareto spread (interleaving gentle, medium, aggressive, MoD, & LM-head anchors!)
    for lhm in lm_head_modes:
        if lhm != "full":
            warm_starts.append(_uniform_q(target_lm_head=lhm))
    for lm in linear_modes:
        if lm != "bf16":
            warm_starts.append(_uniform_q(target_lin=lm, keep_head_bf16=True))
    if use_mlp:
        # First pass: key spanning anchors across the entire speed-accuracy spectrum
        warm_starts.append(_uniform_q(target_mlp="keep_50", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(target_mlp="keep_25", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(target_lin="sparse_24", target_mlp="sparse24_keep50", keep_head_bf16=True))
    if use_blocks:
        warm_starts.append(_uniform_q(target_mlp="keep_50", deep_mid_block="mod_50", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(bookend_mlp="keep_50", early_mid_mlp="keep_25", deep_mid_mlp="keep_25", target_block="mod_25", deep_mid_block="skip", keep_bookend_dense=True))
    if use_mlp:
        # Second pass: finer intermediate bands & hybrid BF16/FP16 Wanda-2:4 / FP8 anchors
        for m_mid in ("sparse_24", "keep_75", "keep_37", "sparse24_keep75", "sparse24_keep37", "sparse24_keep25", "fp8_keep_50", "fp8_keep_25"):
            warm_starts.append(_uniform_q(target_mlp=m_mid, keep_bookend_dense=True))
        warm_starts.append(_uniform_q(target_lin="sparse_24", target_mlp="sparse_24", keep_head_bf16=True))
        warm_starts.append(_uniform_q(target_lin="sparse_24", bookend_mlp="sparse24_keep75", early_mid_mlp="sparse24_keep50", deep_mid_mlp="sparse24_keep37", keep_head_bf16=True))
        warm_starts.append(_uniform_q(target_lin="sparse_24", bookend_mlp="sparse24_keep50", early_mid_mlp="sparse24_keep37", deep_mid_mlp="sparse24_keep25", keep_head_bf16=True))
        warm_starts.append(_uniform_q(bookend_mlp="keep_75", early_mid_mlp="keep_50", deep_mid_mlp="keep_37"))
        warm_starts.append(_uniform_q(bookend_mlp="keep_50", early_mid_mlp="keep_37", deep_mid_mlp="keep_25"))
        warm_starts.append(_uniform_q(target_mlp="mod50_sparse24_keep50", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(target_mlp="mod50_keep50", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(target_mlp="mod50_keep25", bookend_mlp="keep_50"))
    if use_blocks:
        warm_starts.append(_uniform_q(target_mlp="keep_50", deep_mid_block="mod_75", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(bookend_mlp="keep_50", early_mid_mlp="keep_37", deep_mid_mlp="keep_25", target_block="mod_50", keep_bookend_dense=True))
        warm_starts.append(_uniform_q(bookend_mlp="keep_50", early_mid_mlp="keep_25", deep_mid_mlp="keep_25", target_block="mod_50", deep_mid_block="mod_25", keep_bookend_dense=True))
    for am in attn_modes:
        if am != "dense":
            warm_starts.append(_uniform_q(target_attn=am))
            if "fp8_cached" in linear_modes:
                warm_starts.append(_uniform_q(target_lin="fp8_cached", target_attn=am, keep_head_bf16=True))
            elif "fp8_fwd" in linear_modes:
                warm_starts.append(_uniform_q(target_lin="fp8_fwd", target_attn=am, keep_head_bf16=True))
    attn_indices = [i for i, kb in enumerate(schema.knobs) if kb.group_kind == "attention"]
    if len(attn_indices) >= 3:
        for am in ("sink4_win256", "window_512"):
            q_hyb = _uniform_q(target_lin="fp8_cached" if "fp8_cached" in linear_modes else None, keep_head_bf16=True)
            for idx_pos, ki in enumerate(attn_indices):
                if 0 < idx_pos < len(attn_indices) - 1 and am in schema.knobs[ki].choices:
                    q_hyb[ki] = schema.knobs[ki].choices.index(am)
            warm_starts.append(q_hyb)

    # 3. Run SurrogateMAPElites minimizing (latency_ms, error_score)
    def _default_err_with_shortlist(cand_out: Any, ref_t: Any) -> float:
        active_idx = None
        for mods in lm_head_map.values():
            for hm in mods:
                if hm._last_active_idx is not None:
                    active_idx = hm._last_active_idx
                    break
        return _default_quality_error(cand_out, ref_t, active_vocab_idx=active_idx)

    err_eval = error_fn if error_fn is not None else _default_err_with_shortlist
    evaluated_entries: List[PolicyParetoEntry] = [
        PolicyParetoEntry(
            policy=dict(base_policy),
            latency_ms=baseline_ms,
            speedup_vs_bf16=1.0,
            quality_error=0.0,
            peak_mem_mb=baseline_mem_mb,
            q_vec=list(default_q),
        )
    ]

    if HAS_SKLEARN or optimizer is not None:
        proposer = make_schema_proposer(
            schema, optimizer=optimizer, objective="pareto", seed=seed, beta=1.25, pool_size=1024
        )
        proposer.seen.add(tuple(default_q))
        proposer.tell(default_q, feasible=True, latency_ms=baseline_ms, mem_score=0)
        budget_rem = max(0, int(max_candidates) - 1)
        init_n = min(budget_rem, max(6, min(12, len(warm_starts))))
        batch = proposer.initial_batch(init_n, warm_starts=warm_starts)
    else:
        proposer = None
        seen = {tuple(default_q)}
        batch = []
        for ws in warm_starts:
            t = tuple(ws)
            if t not in seen and len(batch) < max(0, int(max_candidates) - 1):
                seen.add(t)
                batch.append(list(ws))

    def _eval_batch(qs: Sequence[Sequence[int]]) -> None:
        for q in qs:
            pol = _apply_q(q)
            try:
                out, ms, mem_mb = _measure_step()
                err = float(err_eval(out, ref_tensor))
                ok = math.isfinite(ms) and ms > 0.0 and math.isfinite(err)
            except Exception:
                ms, mem_mb, err, ok = float("inf"), 0.0, float("inf"), False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if proposer is not None:
                # Scale error by 1000 so log1p(err*1000) resolves 0.001..1.0 cleanly in 2D EHVI!
                proposer.tell(
                    q,
                    feasible=ok,
                    latency_ms=ms if ok else None,
                    mem_score=int(round(min(err, 1e6) * 1000.0)) if ok else None,
                )
            if ok:
                evaluated_entries.append(
                    PolicyParetoEntry(
                        policy=dict(pol),
                        latency_ms=ms,
                        speedup_vs_bf16=baseline_ms / max(ms, 1e-9),
                        quality_error=err,
                        peak_mem_mb=mem_mb,
                        q_vec=list(q),
                    )
                )

    _eval_batch(batch)
    while proposer is not None and len(proposer.all_q) < max_candidates:
        rem = max_candidates - len(proposer.all_q)
        nxt = proposer.ask(min(4, rem))
        if not nxt:
            break
        _eval_batch(nxt)

    pareto_front = _pareto_front_entries(evaluated_entries)
    feasible = [e for e in evaluated_entries if e.quality_error <= max_error]
    best = min(feasible, key=lambda e: e.latency_ms) if feasible else evaluated_entries[0]

    mode_counts: Dict[str, int] = {}
    if apply_best:
        _apply_q(best.q_vec)
        for v in best.policy.values():
            mode_counts[v] = mode_counts.get(v, 0) + 1
    else:
        _apply_q(default_q)

    if save_name:
        try:
            cp = _policy_cache_path()
            cp.parent.mkdir(parents=True, exist_ok=True)
            data = json.loads(cp.read_text()) if cp.exists() else {}
            data[save_name] = {
                "best_policy": best.policy,
                "baseline_ms": baseline_ms,
                "best_ms": best.latency_ms,
                "speedup_vs_bf16": best.speedup_vs_bf16,
                "best_error": best.quality_error,
                "max_error": max_error,
                "pareto_front": [
                    {
                        "latency_ms": e.latency_ms,
                        "speedup_vs_bf16": e.speedup_vs_bf16,
                        "quality_error": e.quality_error,
                        "policy": e.policy,
                    }
                    for e in pareto_front
                ],
            }
            cp.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    return PolicySearchResult(
        baseline_ms=baseline_ms,
        baseline_mem_mb=baseline_mem_mb,
        best_ms=best.latency_ms,
        best_error=best.quality_error,
        best_mem_mb=best.peak_mem_mb,
        speedup_vs_bf16=best.speedup_vs_bf16,
        best_policy=best.policy,
        max_error=max_error,
        pareto_front=pareto_front,
        evaluated=len(evaluated_entries),
        elapsed_sec=time.perf_counter() - t0,
        mode_counts=mode_counts,
        applied=apply_best,
    )


def evolve_precision(
    model: nn.Module,
    sample_inputs: Any,
    *,
    training: bool = False,
    include_sparse_24: bool = False,
    allow_lossy: bool = False,
    loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    error_fn: Optional[Callable[[Any, Any], float]] = None,
    max_error: float = 0.05,
    max_candidates: int = 20,
    group_by: str = "role",
    warmup: int = 2,
    iters: int = 8,
    seed: int = 42,
    optimizer: Optional[Any] = None,
    apply_best: bool = True,
    save_name: Optional[str] = None,
) -> PolicySearchResult:
    """Automated Mixed-Precision Pareto Search (`BF16` vs Bean `FP8`, plus opt-in `mxfp4` when `allow_lossy=True`)."""
    if training:
        l_modes: Tuple[str, ...] = ("bf16", "fp8_fwd", "fp8_all")
    elif allow_lossy:
        l_modes = ("bf16", "fp8_cached", "mxfp4", "sparse_24") if include_sparse_24 else ("bf16", "fp8_cached", "mxfp4")
    else:
        l_modes = ("bf16", "fp8_cached", "sparse_24") if include_sparse_24 else ("bf16", "fp8_cached")
    return evolve_model_policy(
        model,
        sample_inputs,
        linear_modes=l_modes,
        attn_modes=("dense",),
        mlp_modes=(),
        allow_lossy=allow_lossy,
        training=training,
        loss_fn=loss_fn,
        error_fn=error_fn,
        max_error=max_error,
        max_candidates=max_candidates,
        group_by=group_by,
        warmup=warmup,
        iters=iters,
        seed=seed,
        optimizer=optimizer,
        apply_best=apply_best,
        save_name=save_name,
    )


def evolve_sparsity(
    model: nn.Module,
    sample_inputs: Any,
    *,
    include_sparse_24: bool = True,
    allow_lossy: bool = False,
    attn_modes: Optional[Sequence[str]] = None,
    mlp_modes: Optional[Sequence[str]] = None,
    error_fn: Optional[Callable[[Any, Any], float]] = None,
    max_error: float = 0.15,
    max_candidates: int = 20,
    group_by: str = "role",
    warmup: int = 2,
    iters: int = 8,
    seed: int = 42,
    optimizer: Optional[Any] = None,
    apply_best: bool = True,
    save_name: Optional[str] = None,
) -> PolicySearchResult:
    """Automated Sparsity Pareto Search (Bean `IntervalSkip` + 2:4 `mma.sp`, plus opt-in aggressive lossy modes)."""
    if allow_lossy:
        l_modes: Tuple[str, ...] = ("bf16", "sparse_24", "lowrank_75", "lowrank_50", "lowrank_25") if include_sparse_24 else ("bf16", "lowrank_75", "lowrank_50", "lowrank_25")
        eff_attn = attn_modes if attn_modes is not None else ("dense", "window_512", "sink4_win128", "sink4_win64", "sink4_win32", "nsa_top4", "skip")
        eff_mlp = mlp_modes if mlp_modes is not None else (
            "dense", "sparse_24", "keep_75", "keep_50", "keep_37", "keep_25",
            "sparse24_keep75", "sparse24_keep50", "sparse24_keep37", "sparse24_keep25",
            "mod50_sparse24_keep50", "skip",
        )
    else:
        l_modes = ("bf16", "sparse_24") if include_sparse_24 else ("bf16",)
        eff_attn = attn_modes if attn_modes is not None else ("dense", "window_512", "sink4_win256", "sink4_win128")
        eff_mlp = mlp_modes if mlp_modes is not None else (("dense", "sparse_24") if include_sparse_24 else ())
    return evolve_model_policy(
        model,
        sample_inputs,
        linear_modes=l_modes,
        attn_modes=eff_attn,
        mlp_modes=eff_mlp,
        allow_lossy=allow_lossy,
        training=False,
        error_fn=error_fn,
        max_error=max_error,
        max_candidates=max_candidates,
        group_by=group_by,
        warmup=warmup,
        iters=iters,
        seed=seed,
        optimizer=optimizer,
        apply_best=apply_best,
        save_name=save_name,
    )


def materialize_sparse_model(model: nn.Module) -> Dict[str, int]:
    """Permanently materialize `AdaptiveMLP` sliced weights & `MoDBlock` skips into trainable `nn.Linear`s for recovery distillation."""
    stats = {"pruned_mlps": 0, "skipped_blocks": 0}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, AdaptiveMLP) and mod.mode not in ("dense", "fp8", "sparse_24", "skip"):
            keep_frac = 0.1875 if "18" in mod.mode else (0.25 if "25" in mod.mode else (0.375 if "37" in mod.mode else (0.50 if "50" in mod.mode else (0.75 if "75" in mod.mode else 1.0))))
            if keep_frac < 1.0:
                wg_s, wu_s, wd_s, bg_s, bu_s, bd, *_ = mod._get_sliced_weights(keep_frac, False)
                ik = int(wg_s.shape[0])
                g = nn.Linear(mod.hidden_size, ik, bias=bg_s is not None, device=wg_s.device, dtype=wg_s.dtype)
                u = nn.Linear(mod.hidden_size, ik, bias=bu_s is not None, device=wu_s.device, dtype=wu_s.dtype)
                d = nn.Linear(ik, mod.hidden_size, bias=bd is not None, device=wd_s.device, dtype=wd_s.dtype)
                with torch.no_grad():
                    g.weight.copy_(wg_s); u.weight.copy_(wu_s); d.weight.copy_(wd_s)
                    if bg_s is not None: g.bias.copy_(bg_s)
                    if bu_s is not None: u.bias.copy_(bu_s)
                    if bd is not None: d.bias.copy_(bd)
                mod.gate_proj, mod.up_proj, mod.down_proj = g, u, d
                mod.intermediate_size = ik
                mod._calib_salience = None
                mod._slice_cache.clear()
                mod.set_mode("dense")
                stats["pruned_mlps"] += 1
    for parent_name, parent_mod in list(model.named_modules()):
        if isinstance(parent_mod, nn.ModuleList):
            kept = []
            for child in parent_mod:
                if isinstance(child, MoDBlock) and child.mode == "skip":
                    stats["skipped_blocks"] += 1
                    continue
                kept.append(child)
            if len(kept) < len(parent_mod):
                parent_mod[:] = kept
    return stats


def distill_sparse_recovery(
    student: nn.Module,
    teacher_logits: torch.Tensor,
    sample_inputs: Any,
    *,
    steps: int = 30,
    lr: float = 2e-4,
    temperature: float = 2.0,
    ce_weight: float = 0.2,
    targets: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Fast KL-divergence recovery distillation healing a pruned/sparse student toward the BF16 teacher."""
    student.train()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=next(iter(params)).is_cuda)
    t_log_probs = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    t_probs = t_log_probs.exp()
    losses: List[float] = []
    for _ in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        out = _call_model(student, sample_inputs)
        s_logits = _extract_primary_tensor(out).float()
        s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
        kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1).mean() * (temperature * temperature)
        loss = kl
        if targets is not None and ce_weight > 0.0:
            ce = F.cross_entropy(s_logits[:, :-1].reshape(-1, s_logits.size(-1)), targets[:, 1:].reshape(-1))
            loss = (1.0 - ce_weight) * kl + ce_weight * ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))
    student.eval()
    return {"initial_loss": losses[0], "final_loss": losses[-1], "steps": len(losses)}


__all__ = [
    "PolicyParetoEntry",
    "PolicySearchResult",
    "apply_model_policy",
    "distill_sparse_recovery",
    "evolve_model_policy",
    "evolve_precision",
    "evolve_sparsity",
    "kl_divergence_error",
    "materialize_sparse_model",
    "prepare_adaptive_blocks",
    "prepare_adaptive_lm_head",
    "prepare_adaptive_model",
]
