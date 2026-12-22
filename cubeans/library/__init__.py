"""Prepackaged `.bean` / `.gbean` kernel library and schedule catalog for CuBeans."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_ROOT.parent
_BUNDLED_SPECS_ROOT = Path(__file__).resolve().parent / "specs"
SPECS_ROOT = (REPO_ROOT / "specs") if (REPO_ROOT / "specs").exists() else _BUNDLED_SPECS_ROOT
CATALOG_PATH = Path(__file__).resolve().parent / "catalog.json"


@dataclass(frozen=True)
class KernelSpecInfo:
    spec_id: str
    category: str
    name: str
    rel_path: str
    abs_path: Path
    spec_hash: str
    schedules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def read_source(self) -> str:
        return self.abs_path.read_text(encoding="utf-8")


_CATALOG_CACHE: Optional[Dict[str, KernelSpecInfo]] = None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def discover_specs(specs_root: Path = SPECS_ROOT) -> Dict[str, KernelSpecInfo]:
    """Scan all `.bean` and `.gbean` files in `specs/` when catalog.json is absent or stale."""
    out: Dict[str, KernelSpecInfo] = {}
    if not specs_root.exists():
        return out
    for ext in ("*.bean", "*.gbean"):
        for p in sorted(specs_root.rglob(ext)):
            rel = p.relative_to(specs_root)
            category = rel.parts[0] if len(rel.parts) > 1 else "misc"
            spec_id = f"{category}/{p.stem}" if len(rel.parts) > 1 else p.stem
            # Prefer .bean as canonical spec_id if both .bean and .gbean exist
            if spec_id in out and p.suffix == ".gbean":
                continue
            out[spec_id] = KernelSpecInfo(
                spec_id=spec_id,
                category=category,
                name=p.stem,
                rel_path=f"specs/{rel.as_posix()}",
                abs_path=p,
                spec_hash=_sha256_file(p),
            )
    return out


def load_catalog(*, reload: bool = False) -> Dict[str, KernelSpecInfo]:
    """Load the packaged kernel catalog (merging `catalog.json` schedules with live `specs/`)."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None and not reload:
        return _CATALOG_CACHE

    specs = discover_specs()
    if CATALOG_PATH.exists():
        try:
            raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            entries = raw.get("kernels", {})
            for spec_id, entry in entries.items():
                rel_path = entry.get("rel_path", "")
                abs_path = (REPO_ROOT / rel_path) if rel_path else None
                if spec_id in specs:
                    base = specs[spec_id]
                    specs[spec_id] = KernelSpecInfo(
                        spec_id=base.spec_id,
                        category=base.category,
                        name=base.name,
                        rel_path=base.rel_path,
                        abs_path=base.abs_path,
                        spec_hash=base.spec_hash,
                        schedules=dict(entry.get("schedules", {})),
                        metadata=dict(entry.get("metadata", {})),
                    )
                elif abs_path and abs_path.exists():
                    specs[spec_id] = KernelSpecInfo(
                        spec_id=spec_id,
                        category=entry.get("category", spec_id.split("/")[0]),
                        name=entry.get("name", abs_path.stem),
                        rel_path=rel_path,
                        abs_path=abs_path,
                        spec_hash=entry.get("spec_hash", _sha256_file(abs_path)),
                        schedules=dict(entry.get("schedules", {})),
                        metadata=dict(entry.get("metadata", {})),
                    )
        except Exception:
            pass

    _CATALOG_CACHE = specs
    return specs


def list_kernels(category: Optional[str] = None) -> List[str]:
    """Return sorted kernel spec IDs (e.g. `'norm/rmsnorm_fwd'`), optionally filtered by category."""
    cat = load_catalog()
    ids = sorted(cat.keys())
    if category is not None:
        ids = [k for k in ids if cat[k].category == category]
    return ids


def resolve_spec(spec_or_path: str | Path) -> KernelSpecInfo:
    """Resolve a catalog ID (`'norm/rmsnorm_fwd'`), short name (`'rmsnorm_fwd'`), or filesystem path."""
    p = Path(spec_or_path)
    if p.exists() and p.is_file():
        abs_p = p.resolve()
        try:
            rel_p = str(abs_p.relative_to(REPO_ROOT))
        except ValueError:
            rel_p = str(abs_p)
        category = abs_p.parent.name
        return KernelSpecInfo(
            spec_id=f"{category}/{abs_p.stem}",
            category=category,
            name=abs_p.stem,
            rel_path=rel_p,
            abs_path=abs_p,
            spec_hash=_sha256_file(abs_p),
        )

    cat = load_catalog()
    key = str(spec_or_path).strip()
    if key in cat:
        return cat[key]

    # Friendly aliases (e.g. attn/ -> attention/)
    alias_map = {
        "attn/": "attention/",
        "act/": "activation/",
    }
    for src_pre, dst_pre in alias_map.items():
        if key.startswith(src_pre):
            mapped = dst_pre + key[len(src_pre):]
            if mapped in cat:
                return cat[mapped]

    # Match by basename if unambiguous
    matches = [v for v in cat.values() if v.name == key]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous kernel name {key!r}; matches: {[m.spec_id for m in matches]}")

    # Check relative to REPO_ROOT or external/Bean/examples
    for base in (REPO_ROOT, REPO_ROOT / "external" / "Bean" / "examples"):
        cand = base / key
        if cand.exists() and cand.is_file():
            return resolve_spec(cand)

    raise FileNotFoundError(f"Unknown CuBeans kernel spec {spec_or_path!r}. Call cubeans.list_kernels() to inspect available specs.")


def build_catalog_from_checkpoints(
    output_path: Path = CATALOG_PATH,
    checkpoints_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan all `specs/` and harvest verified 0-spill evolved schedules from `checkpoints/*_report.json`."""
    specs = discover_specs()
    cp_dir = checkpoints_dir or (REPO_ROOT / "checkpoints")

    harvested: Dict[str, Dict[str, Dict[str, Any]]] = {}  # spec_id -> { "sm_89:bf16": {...} }

    if cp_dir.exists():
        for rep_path in sorted(cp_dir.glob("*_report.json")):
            try:
                data = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            eb = data.get("evolved_best")
            if not isinstance(eb, dict) or not eb.get("passed"):
                continue
            if int(eb.get("spill_bytes", 0) or 0) != 0:
                continue
            q_vec = eb.get("q_vec")
            spec_path_str = data.get("spec_path", "")
            if not isinstance(q_vec, list) or not spec_path_str:
                continue

            # Map spec_path to canonical spec_id
            sp = Path(spec_path_str)
            try:
                rel = sp.relative_to(SPECS_ROOT)
                spec_id = f"{rel.parts[0]}/{sp.stem}" if len(rel.parts) > 1 else sp.stem
            except ValueError:
                # Match by category/stem if absolute path came from another mount
                matches = [sid for sid, info in specs.items() if info.name == sp.stem]
                if not matches:
                    continue
                spec_id = matches[0]
            if spec_id not in specs:
                continue

            dtype = str(data.get("dtype") or "native")
            arch = str(data.get("arch") or "sm_89")
            sched_key = f"{arch}:{dtype}"
            cand_ms = float(eb.get("cand_ms", 1e9) or 1e9)
            entry = {
                "arch": arch,
                "dtype": dtype,
                "q_vec": [int(x) for x in q_vec],
                "cand_ms": round(cand_ms, 5),
                "regs": int(eb.get("regs", 0) or 0),
                "spill_bytes": 0,
                "smem_bytes": int(eb.get("smem_bytes", 0) or 0),
                "strict_v1_ok": bool(eb.get("strict_v1_ok", False)),
                "source_report": rep_path.name,
            }
            prev = harvested.setdefault(spec_id, {}).get(sched_key)
            # Keep fastest verified 0-spill schedule for each (spec_id, arch, dtype)
            if prev is None or (entry["cand_ms"] > 0 and entry["cand_ms"] < prev["cand_ms"]):
                harvested[spec_id][sched_key] = entry

    # Seed flagship Bean v0.3 Pattern-4 GQA attention schedule (128r/0B on sm_89/sm_86)
    gqa_defaults = {
        "sm_89:bf16": {
            "arch": "sm_89",
            "dtype": "bf16",
            "schedule_overrides": {
                "p0.tile_q": 64,
                "f0.tile_chunk": 64,
                "f0.mma_mode": "tc_mma",
                "f0.smem_prec": "native",
                "f0.q_resident": "reg",
                "f0.head_dim_tile": 64,
                "f0.kv_buf_mode": "pipe_3slab",
                "f0.math_mode": "fast",
                "p0.cta_order": "gqa_swizzle",
                "p0.launch_min_ctas": 3,
            },
            "spill_bytes": 0,
            "strict_v1_ok": True,
            "source_report": "bean_v03_pattern4_preset",
        }
    }
    if "attention/gqa_flex_attention" in specs:
        for k, v in gqa_defaults.items():
            harvested.setdefault("attention/gqa_flex_attention", {}).setdefault(k, v)

    payload = {
        "schema_version": 1,
        "total_specs": len(specs),
        "specs_with_evolved_schedules": len(harvested),
        "kernels": {
            sid: {
                "category": info.category,
                "name": info.name,
                "rel_path": info.rel_path,
                "spec_hash": info.spec_hash,
                "schedules": harvested.get(sid, {}),
            }
            for sid, info in sorted(specs.items())
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    load_catalog(reload=True)
    return payload
