#!/usr/bin/env python3
"""Dual-GPU Tensor-Core FlashAttention / SDPA + FlexAttention Evolution Runner.

Runs CuBean's Ampere/Ada Tensor-Core MMA (`mma.sync.aligned.m16n8k16`) evolver
(`./build/evolve_flex_attn_ada`) across standard FlashAttention SDPA modes
(Causal, Bidirectional/Full, GQA 4:1, GQA 8:1, D=64 & D=128, BF16 & FP16)
plus Gemma-2 Softcap+SW and StreamingLLM Sink+SW GQA modes.

Each campaign uses both GPUs (`--t0-gpu 0` for Tier-0 surrogate PT-DHMC/MAP-Elites
at ~2.3B evals/s, `--t1-gpu 1` for real NVRTC 0-spill Poison-NaN FP64-verified
>=2.5x L2-flushed GPU timing), exports `checkpoints/<prefix>_best.{cu,json}`,
and writes `checkpoints/flash_sdpa_summary.json`.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
EVOLVER_BIN = REPO_ROOT / "build" / "evolve_flex_attn_ada"


def _build_sdpa_campaigns(scale: float = 1.0) -> List[Dict[str, Any]]:
    """10 high-impact FlashAttention / SDPA + FlexAttention campaigns (~6.50 hr at scale=1.0)."""
    base = [
        # --- Standard FlashAttention / SDPA (Causal, MHA) ---
        dict(name="sdpa12h_causal_bf16_d128", mode="causal", dtype="bf16",
             B=4, Hq=32, Hkv=32, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2520, seed=1001),
        dict(name="sdpa12h_causal_fp16_d128", mode="causal", dtype="fp16",
             B=4, Hq=32, Hkv=32, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2520, seed=1002),
        dict(name="sdpa12h_causal_bf16_d64", mode="causal", dtype="bf16",
             B=4, Hq=32, Hkv=32, N=4096, D=64, window=4096, sinks=0, softcap=0.0, dur=2160, seed=1003),
        dict(name="sdpa12h_causal_fp16_d64", mode="causal", dtype="fp16",
             B=4, Hq=32, Hkv=32, N=4096, D=64, window=4096, sinks=0, softcap=0.0, dur=2160, seed=1004),

        # --- Standard FlashAttention / SDPA (Bidirectional / Full, MHA) ---
        dict(name="sdpa12h_full_bf16_d128", mode="full", dtype="bf16",
             B=4, Hq=32, Hkv=32, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2160, seed=1005),
        dict(name="sdpa12h_full_fp16_d128", mode="full", dtype="fp16",
             B=4, Hq=32, Hkv=32, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2160, seed=1006),

        # --- Modern LLM GQA FlashAttention / SDPA (Llama-3 / Qwen / Mistral) ---
        dict(name="sdpa12h_gqa4_causal_bf16_d128", mode="causal", dtype="bf16",
             B=4, Hq=32, Hkv=8, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2520, seed=1007),
        dict(name="sdpa12h_gqa8_causal_bf16_d128", mode="causal", dtype="bf16",
             B=4, Hq=32, Hkv=4, N=4096, D=128, window=4096, sinks=0, softcap=0.0, dur=2520, seed=1008),

        # --- Generalized FlexAttention GQA (Gemma-2 Softcap+SW & StreamingLLM Sink+SW) ---
        dict(name="sdpa12h_softcap_sw_gqa4_bf16_d128", mode="softcap_sw", dtype="bf16",
             B=4, Hq=32, Hkv=8, N=4096, D=128, window=1024, sinks=0, softcap=50.0, dur=2340, seed=1009),
        dict(name="sdpa12h_sink_sw_gqa4_bf16_d128", mode="sink_sw", dtype="bf16",
             B=4, Hq=32, Hkv=8, N=4096, D=128, window=1024, sinks=64, softcap=0.0, dur=2340, seed=1010),
    ]
    for c in base:
        c["dur"] = max(30, int(round(c["dur"] * scale)))
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="Duration scale factor (1.0 = 6.50 hr)")
    ap.add_argument("--t0-gpu", type=int, default=0)
    ap.add_argument("--t1-gpu", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not EVOLVER_BIN.exists():
        raise FileNotFoundError(f"Missing Tensor-Core evolver binary: {EVOLVER_BIN}")

    campaigns = _build_sdpa_campaigns(args.scale)
    tot_s = sum(c["dur"] for c in campaigns)
    print(
        f"[flash_sdpa] Launching {len(campaigns)} Tensor-Core FlashAttention/SDPA campaigns "
        f"| target_duration={tot_s / 3600.0:.2f} hr | T0=GPU{args.t0_gpu} T1=GPU{args.t1_gpu}",
        flush=True,
    )

    t0_all = time.perf_counter()
    summary: List[Dict[str, Any]] = []
    for idx, c in enumerate(campaigns, 1):
        best_json = CHECKPOINTS_DIR / f"{c['name']}_best.json"
        if args.resume and best_json.exists():
            meta = json.loads(best_json.read_text(encoding="utf-8"))
            print(f"[{idx}/{len(campaigns)}] RESUMED {c['name']} -> {meta.get('best_tf', 0):.2f} TF", flush=True)
            summary.append({"name": c["name"], "status": "resumed", "meta": meta})
            continue

        cmd = [
            str(EVOLVER_BIN),
            "--mode", c["mode"],
            "--dtype", c["dtype"],
            "--B", str(c["B"]),
            "--Hq", str(c["Hq"]),
            "--Hkv", str(c["Hkv"]),
            "--N", str(c["N"]),
            "--D", str(c["D"]),
            "--window", str(c["window"]),
            "--sinks", str(c["sinks"]),
            "--softcap", str(c["softcap"]),
            "--rounds", "9999",
            "--duration-sec", str(c["dur"]),
            "--batch", str(args.batch),
            "--t0-gpu", str(args.t0_gpu),
            "--t1-gpu", str(args.t1_gpu),
            "--seed", str(c["seed"]),
            "--out-prefix", c["name"],
        ]
        print(
            f"\n[{idx}/{len(campaigns)}] START {c['name']} "
            f"({c['mode']} {c['dtype']} B={c['B']} Hq={c['Hq']} Hkv={c['Hkv']} N={c['N']} D={c['D']}) "
            f"for {c['dur']}s ({c['dur']/60:.1f} min)...",
            flush=True,
        )
        ts = time.perf_counter()
        log_path = CHECKPOINTS_DIR / f"{c['name']}.log"
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT)
        el = time.perf_counter() - ts
        meta = json.loads(best_json.read_text(encoding="utf-8")) if best_json.exists() else {}
        ok = (proc.returncode == 0) and bool(meta)
        print(
            f"[{idx}/{len(campaigns)}] {'DONE' if ok else 'FAIL'} {c['name']} in {el/60:.1f}m | "
            f"best={meta.get('best_ms', 0):.3f}ms ({meta.get('best_tf', 0):.2f} TF, "
            f"{meta.get('speedup_vs_ref', 0):.3f}x ref) | spill={meta.get('spill_bytes', -1)}B",
            flush=True,
        )
        summary.append({
            "name": c["name"],
            "ok": ok,
            "returncode": proc.returncode,
            "elapsed_s": el,
            "best_json": str(best_json),
            "meta": meta,
        })

    out_path = CHECKPOINTS_DIR / "flash_sdpa_summary.json"
    out_path.write_text(
        json.dumps({"total_wall_s": time.perf_counter() - t0_all, "campaigns": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[flash_sdpa] ALL {len(campaigns)} campaigns finished in {(time.perf_counter()-t0_all)/3600:.2f} hr -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
