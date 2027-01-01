"""Live hardware probing and 4-tier graceful schedule dispatch for CuBeans.

Four-tier dispatch hierarchy:
  Tier 1 (HOST_MATCHED):   Exact (arch, dtype, regime) schedule from `~/.cache/cubeans/tuned/`
                           or packaged `cubeans/library/catalog.json`.
  Tier 2 (CERTIFIED_OPT):  Nearest cross-arch portfolio entry or live upstream Bean
                           `CertifiedOpt` (`1.01x`) schedule over host `HardwareSpec`.
  Tier 3 (BEAN_PORTABLE):  Safe conservative upstream Bean default lowering (`schema.default_vector()`).
  Tier 4 (PYTORCH_EAGER):  Reference PyTorch fallback (with one-time warning unless `fallback="raise"`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings

from cubeans.library import KernelSpecInfo
from cubeans.runtime.cache import DiskCache, get_default_cache


class DispatchTier(str, Enum):
    HOST_MATCHED = "tier1_host_matched"
    CERTIFIED_OPT = "tier2_certified_opt_or_portfolio"
    BEAN_PORTABLE = "tier3_bean_portable"
    PYTORCH_EAGER = "tier4_pytorch_eager"


@dataclass(frozen=True)
class HardwareSummary:
    backend: str               # "cuda" | "rocm" | "cpu"
    arch: str                  # e.g. "sm_89", "sm_90a", "sm_120a", "cpu"
    device_name: str
    sm_count: int
    smem_optin_bytes: int
    has_nvcc: bool
    nvcc_path: Optional[str]
    raw_hw_info: Any = None


@dataclass(frozen=True)
class DispatchDecision:
    tier: DispatchTier
    arch: str
    dtype: str
    q_vec: Optional[List[int]] = None
    schedule_overrides: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    source: str = ""


_HW_CACHE: Dict[int, HardwareSummary] = {}
_WARNED_ONCE: set[str] = set()


def warn_once(key: str, msg: str) -> None:
    if key not in _WARNED_ONCE:
        _WARNED_ONCE.add(key)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def find_nvcc() -> Optional[str]:
    import os
    env_nvcc = os.environ.get("CUBEANS_NVCC", "").strip()
    if env_nvcc and shutil.which(env_nvcc):
        return env_nvcc
    for cand in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if cand and shutil.which(cand):
            return cand
    return None


def _ensure_bean_path() -> None:
    import importlib.util
    import os
    from pathlib import Path

    prefer_sub = os.environ.get("CUBEANS_USE_SUBMODULE_BEAN", "").strip().lower() in ("1", "true", "yes")
    if not prefer_sub and importlib.util.find_spec("bean_ast") is not None:
        return
    bean_src = Path(__file__).resolve().parent.parent.parent / "external" / "Bean" / "src"
    if bean_src.exists() and str(bean_src) not in sys.path:
        sys.path.insert(0, str(bean_src))


def get_hardware_summary(device_index: Optional[int] = None, *, refresh: bool = False) -> HardwareSummary:
    """Probe the active CUDA/CPU device via PyTorch + upstream Bean `bean_hw`."""
    idx = 0 if device_index is None else int(device_index)
    try:
        import torch
        if torch.cuda.is_available():
            if device_index is None:
                idx = int(torch.cuda.current_device())
        else:
            idx = -1
    except Exception:
        idx = -1

    if not refresh and idx in _HW_CACHE:
        return _HW_CACHE[idx]

    nvcc_path = find_nvcc()
    if idx < 0:
        hw = HardwareSummary(
            backend="cpu",
            arch="cpu",
            device_name="CPU",
            sm_count=0,
            smem_optin_bytes=0,
            has_nvcc=bool(nvcc_path),
            nvcc_path=nvcc_path,
        )
        _HW_CACHE[idx] = hw
        return hw

    _ensure_bean_path()
    raw_info = None
    dev_name = "CUDA GPU"
    arch = "sm_80"
    sm_count = 0
    smem_optin = 49152

    try:
        import torch
        props = torch.cuda.get_device_properties(idx)
        dev_name = props.name
        arch = f"sm_{props.major}{props.minor}"
        sm_count = int(props.multi_processor_count)
        smem_optin = int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))
    except Exception:
        pass

    try:
        import bean_hw
        devs = bean_hw.detect_all_cuda_devices()
        # Match by exact device_name (PyTorch order vs PCI_BUS_ID order can differ on multi-GPU hosts)
        for d in devs:
            if d.device_name == dev_name:
                raw_info = d
                break
        if raw_info is None and devs:
            raw_info = devs[min(idx, len(devs) - 1)]
        if raw_info is not None:
            sm_count = int(getattr(raw_info, "sm_count", sm_count) or sm_count)
            smem_optin = int(getattr(raw_info, "smem_optin_bytes", smem_optin) or smem_optin)
    except Exception:
        pass

    hw = HardwareSummary(
        backend="cuda",
        arch=arch,
        device_name=dev_name,
        sm_count=sm_count,
        smem_optin_bytes=smem_optin,
        has_nvcc=bool(nvcc_path),
        nvcc_path=nvcc_path,
        raw_hw_info=raw_info,
    )
    _HW_CACHE[idx] = hw
    return hw


def _nearest_arch_entry(
    schedules: Dict[str, Dict[str, Any]],
    target_arch: str,
    target_dtype: str,
    target_regime: str = "default",
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Find nearest compatible schedule in catalog for cross-arch transfer (Tier 2)."""
    if not schedules:
        return None
    # Prefer matching regime first, then same dtype across nearest SM generation
    same_reg = [
        (k, v) for k, v in schedules.items()
        if (target_regime != "default" and k.endswith(f":{target_regime}"))
    ]
    same_dt = [(k, v) for k, v in schedules.items() if v.get("dtype") == target_dtype]
    pool = same_reg or same_dt or list(schedules.items())
    if not pool:
        return None

    def _sm_num(arch_str: str) -> int:
        digits = "".join(ch for ch in str(arch_str) if ch.isdigit())
        return int(digits) if digits else 80

    t_sm = _sm_num(target_arch)
    pool.sort(key=lambda kv: (abs(_sm_num(kv[1].get("arch", "sm_80")) - t_sm), float(kv[1].get("cand_ms", 1e9))))
    return pool[0]


def _try_certified_opt_overrides(
    spec_info: KernelSpecInfo,
    hw: HardwareSummary,
    dims: Optional[Dict[str, int]],
) -> Optional[Dict[str, Any]]:
    """Query upstream Bean `CertifiedOpt` (`1.01x`) for attention/GEMM/reduction when applicable."""
    if hw.backend != "cuda" or hw.raw_hw_info is None:
        return None
    if spec_info.category not in ("attention",):
        return None
    try:
        _ensure_bean_path()
        import bean_cert_opt
        hw_contract = bean_cert_opt.hw_from_gpu_info(hw.raw_hw_info)
        d = dims or {}
        hd = int(d.get("D", 64))
        if hd not in (64, 128):
            return None
        wl = bean_cert_opt.attention_workload(
            batch_heads=int(d.get("B", 1)) * int(d.get("H", 16)),
            seq_q=int(d.get("N", 2048)),
            seq_kv=int(d.get("M", d.get("N", 2048))),
            head_dim=hd,
        )
        dom = bean_cert_opt.default_attention_domain(head_dim=hd)
        res = bean_cert_opt.certify_near_optimal(hw_contract, wl, dom, timeout_s=1.0)
        if res.certified and res.best_schedule is not None:
            pt = res.best_schedule
            kv_buf = {0: "sync_2slab", 1: "pipe_3slab", 2: "dbl_4slab"}.get(int(pt.p5), "pipe_3slab")
            return {
                "p0.tile_q": int(pt.p0),
                "f0.tile_chunk": int(pt.p1),
                "f0.head_dim_tile": hd,
                "f0.mma_mode": "tc_mma",
                "f0.smem_prec": "native",
                "f0.q_resident": "reg",
                "f0.kv_buf_mode": kv_buf,
                "f0.math_mode": "fast",
            }
    except Exception:
        return None
    return None


def select_schedule(
    spec_info: KernelSpecInfo,
    *,
    dtype: str,
    hw: Optional[HardwareSummary] = None,
    dims: Optional[Dict[str, int]] = None,
    regime: str = "default",
    cache: Optional[DiskCache] = None,
    schedule_overrides: Optional[Dict[str, Any]] = None,
) -> DispatchDecision:
    """Select the highest-tier legal schedule for `(spec_info, hw, dtype, regime)`."""
    hw = hw or get_hardware_summary()
    cache = cache or get_default_cache()

    if hw.backend != "cuda" or not hw.has_nvcc:
        return DispatchDecision(
            tier=DispatchTier.PYTORCH_EAGER,
            arch=hw.arch,
            dtype=dtype,
            reason="CUDA device or nvcc compiler unavailable on host",
            source="pytorch_fallback",
        )

    if schedule_overrides:
        return DispatchDecision(
            tier=DispatchTier.HOST_MATCHED,
            arch=hw.arch,
            dtype=dtype,
            schedule_overrides=dict(schedule_overrides),
            reason="Explicit user schedule overrides",
            source="explicit",
        )

    # Tier 1a: Host-local autotuned schedule (~/.cache/cubeans/tuned/schedules.json)
    tuned = cache.get_tuned_schedule(spec_info.spec_id, hw.arch, dtype, regime=regime, shapes=dims)
    if tuned is not None:
        return DispatchDecision(
            tier=DispatchTier.HOST_MATCHED,
            arch=hw.arch,
            dtype=dtype,
            q_vec=tuned.get("q_vec"),
            schedule_overrides=dict(tuned.get("schedule_overrides", {})),
            reason=f"Host-local tuned schedule ({hw.arch}, {dtype}, {regime})",
            source="local_tuned_cache",
        )

    # Tier 1b: Packaged exact (arch, dtype, regime) evolved schedule from catalog.json
    cand_keys: List[str] = []
    if regime and regime != "default":
        cand_keys.append(f"{hw.arch}:{dtype}:{regime}")
        if regime.endswith("_f16"):
            cand_keys.append(f"{hw.arch}:{dtype}:{regime[:-4]}_bf16")
    cand_keys.append(f"{hw.arch}:{dtype}")
    for exact_key in cand_keys:
        if exact_key in spec_info.schedules:
            ent = spec_info.schedules[exact_key]
            return DispatchDecision(
                tier=DispatchTier.HOST_MATCHED,
                arch=hw.arch,
                dtype=dtype,
                q_vec=ent.get("q_vec"),
                schedule_overrides=dict(ent.get("schedule_overrides", {})),
                reason=f"Packaged evolved schedule ({exact_key})",
                source=str(ent.get("source_report", "catalog.json")),
            )

    # Tier 2a: Live upstream Bean CertifiedOpt (`1.01x`) for attention workloads
    cert_ov = _try_certified_opt_overrides(spec_info, hw, dims)
    if cert_ov is not None:
        return DispatchDecision(
            tier=DispatchTier.CERTIFIED_OPT,
            arch=hw.arch,
            dtype=dtype,
            schedule_overrides=cert_ov,
            reason=f"Live Bean CertifiedOpt (1.01x) for {hw.arch}",
            source="bean_cert_opt",
        )

    # Tier 2b: Nearest cross-architecture portfolio schedule from catalog.json
    nearest = _nearest_arch_entry(spec_info.schedules, hw.arch, dtype, target_regime=regime)
    if nearest is not None:
        k, ent = nearest
        return DispatchDecision(
            tier=DispatchTier.CERTIFIED_OPT,
            arch=hw.arch,
            dtype=dtype,
            q_vec=ent.get("q_vec"),
            schedule_overrides=dict(ent.get("schedule_overrides", {})),
            reason=f"Cross-architecture portfolio transfer ({k} -> {hw.arch}:{dtype})",
            source=str(ent.get("source_report", "catalog.json")),
        )

    # Tier 3: Conservative upstream Bean default schedule
    return DispatchDecision(
        tier=DispatchTier.BEAN_PORTABLE,
        arch=hw.arch,
        dtype=dtype,
        reason=f"Upstream Bean portable default schedule ({hw.arch}:{dtype})",
        source="bean_default",
    )
