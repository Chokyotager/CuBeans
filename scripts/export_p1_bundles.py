#!/usr/bin/env python3
"""Export Strict-Lean4-Verified Multi-Dtype (f32/f16/bf16) Pareto `.cuh` + PyTorch Bundles for P1 Suite."""

from __future__ import annotations
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR, EXPORT_DIR
from cubean.bean_engine import export_pareto_bundle, load_bean_program

P1_EXPORT_TARGETS = [
    ("specs/norm/rmsnorm_fwd.bean",           "p1_rmsnorm_fwd",           "p1_rmsnorm_fwd_bf16",     None),
    ("specs/norm/residual_rmsnorm_fwd.bean",  "p1_residual_rmsnorm_fwd",  "p1_res_rmsnorm_fwd_bf16", None),
    ("specs/norm/modulated_rmsnorm_fwd.bean", "p1_modulated_rmsnorm_fwd", "p1_mod_rmsnorm_fwd_bf16", None),
    ("specs/norm/layernorm_fwd.bean",         "p1_layernorm_fwd",         "p1_layernorm_fwd_bf16",   None),
    ("specs/norm/residual_layernorm_fwd.bean","p1_residual_layernorm_fwd","p1_res_layernorm_fwd_bf16", None),
    ("specs/act/swiglu_fwd.bean",             "p1_swiglu_fwd",            "p1_swiglu_fwd_bf16",      None),
    ("specs/act/swiglu_bwd.bean",             "p1_swiglu_bwd",            "p1_swiglu_bwd_bf16",      None),
    ("specs/act/geglu_fwd.bean",              "p1_geglu_fwd",             "p1_geglu_fwd_bf16",       None),
    ("specs/act/geglu_bwd.bean",              "p1_geglu_bwd",             "p1_geglu_bwd_bf16",       None),
    ("specs/pos/rope_fwd.bean",               "p1_rope_fwd",              "p1_rope_fwd_bf16",        None),
    ("specs/pos/rope_bwd.bean",               "p1_rope_bwd",              "p1_rope_bwd_bf16",        None),
    ("specs/pos/qknorm_rope_fwd.bean",        "p1_qknorm_rope_fwd",       "p1_qknorm_rope_fwd_bf16", None),
    ("specs/softmax/softmax_fwd.bean",        "p1_softmax_fwd",           "p1_softmax_fwd_bf16",     {"log_mode": 0}),
    ("specs/softmax/softmax_bwd.bean",        "p1_softmax_bwd",           "p1_softmax_bwd_bf16",     {"log_mode": 0}),
    ("specs/loss/cross_entropy_fwd.bean",     "p1_cross_entropy_fwd",     "p1_ce_fwd_bf16",          {"use_softcap": 0}),
    ("specs/loss/cross_entropy_bwd.bean",     "p1_cross_entropy_bwd",     "p1_ce_bwd_bf16",          {"use_softcap": 0}),
]


def _load_best_q(prefix: str) -> Optional[List[int]]:
    p = CHECKPOINTS_DIR / f"{prefix}_report.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("evolved_best", {}).get("passed"):
        return d["evolved_best"]["q_vec"]
    return None


def main() -> int:
    out_dir = EXPORT_DIR / "p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}
    ok = 0
    for spec_rel, bundle_name, ckpt_prefix, mc in P1_EXPORT_TARGETS:
        prog, _, sh = load_bean_program(REPO_ROOT / spec_rel)
        q_best = _load_best_q(ckpt_prefix)
        variants = []
        for dt in ("bf16", "f16", "f32"):
            variants.append({
                "variant_id": f"{dt}_default",
                "dtype": dt,
                "mode_consts": mc or {},
                "schedule_q": q_best if dt == "bf16" else None,
                "optimize": True,
            })
            # If mode_consts was specialized (e.g. add_residual=0), also provide an unspecialized fallback rule
            # so dispatch totality holds for ALL i32 scalar inputs!
            if mc:
                variants.append({
                    "variant_id": f"{dt}_generic_fallback",
                    "dtype": dt,
                    "mode_consts": {},
                    "schedule_q": None,
                    "optimize": True,
                })
        cuh_path = out_dir / f"{bundle_name}.cuh"
        try:
            rep = export_pareto_bundle(
                prog, variants, cuh_path, out_py_dir=out_dir, require_strict=True,
            )
            rep["spec_hash"] = sh
            summary[bundle_name] = rep
            if rep["all_strict_verified"]:
                ok += 1
            print(f"[EXPORT OK  ] {bundle_name:26s} | dtypes={rep['dtypes']} | variants={rep['variants']} | strict={rep['all_strict_verified']}")
        except Exception as ex:
            summary[bundle_name] = {"error": str(ex)}
            print(f"[EXPORT WARN] {bundle_name:26s} | {ex}")

    (out_dir / "bundles_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported strict_v1 multi-dtype Pareto bundles: {ok}/{len(P1_EXPORT_TARGETS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
