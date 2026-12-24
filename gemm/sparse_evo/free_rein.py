"""Co-Evolved Pure `.gbean v2` Pair Free-Rein GEMM Evolver (`gemm/sparse_evo/free_rein.py`).

Powered directly by PyPI `bean-lang>=0.5.0` (`bean_gbean`, `bean_gbean_v2`, `bean_sched`).
ZERO `.gbean v3`, ZERO handwritten CUDA, ZERO cuBLAS/cuBLASLt inside candidate execution.

You specify ONLY:
  1. External contract: `(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N])`
  2. Accuracy budget `max_error` (optional) + 2D Pareto `(cold_l2_ms, rel_rmse)`

Every individual (`GBeanV2Pair`) is a **co-evolved pair of genuine `version 2` `.gbean` files**:
  - `pack.gbean` (`Optional[GBeanFile]`): transforms `bf16[M, K] -> Q: (bf16|f16|f8e4m3|f8e5m2|i8)[M, KE]`
    (plus optional per-row `Scale: f32[M]`). Dropped completely (`None`) when `dtype == bf16` & `KE == K`!
    At runtime, `pack(A)` (Stream 0) and `pack(B)` (Stream 1) execute **concurrently**.
  - `mm.gbean` (`GBeanFile`): contracts `(Aq, Bq) -> C: bf16[M, N]` via Bean TC-MMA or SIMT.

Both `.gbean v2` files co-evolve **simultaneously** across:
  1. Raw 120-op `.gbean v2` byte-genome mutation (`mutate_v2_genome` + `p_dict_expand=0.20`) on `pack` and/or `mm`
  2. Active-use-gated, anchor-safe multi-scale `consts` AND `iconsts` mutation & growth on `pack` and/or `mm`
  3. Full unclamped `@cuda` schedule mutation (`derive_schedule_schema(tp, "cuda")`) on `pack` and/or `mm`
  4. Joint interface mutation (`dtype ∈ {bf16, f16, f8e4m3, f8e5m2, i8}`, `k_frac ∈ (0.125..1.0]`,
     `scale_mode ∈ {"row", "tensor"}`, `fold_k ∈ {1, 2, 4}`)
  5. Joint crossover (swapping `pack`/`mm` or splicing `.gbean v2` words & `@cuda` schedules)

Every Pareto winner exports directly as standalone `version 2` `.gbean` files (`pack.gbean` + `mm.gbean`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path
from gemm.sparse_evo.stage1_pareto import (
    DEFAULT_TRAINING_SHAPES,
    PORTFOLIOS_DIR,
    Stage1CandidateRecord,
    Stage1ParetoResult,
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
    compute_pareto_front,
    make_realistic_training_pair,
)

ensure_bean_on_path()
import bean_gbean_v2 as gv2
from bean_ast import parse_bean_source
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_source
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


ALL_UNIVERSAL_OPS: Tuple[str, ...] = tuple(gv2.UNIVERSAL_ISA_V2.keys())
ALL_BEAN_DTYPES: Tuple[str, ...] = (
    "bf16", "f16", "f32", "f8e4m3", "f8e5m2", "i8", "u8", "i32", "u32", "i4x2", "f4e2m1x2"
)
PAIR_DTYPES: Tuple[str, ...] = ("bf16", "f16", "f8e4m3", "f8e5m2", "i8")
K_FRAC_CHOICES: Tuple[float, ...] = (0.125, 0.1875, 0.25, 0.3125, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
K_BLOCK_CHOICES: Tuple[int, ...] = (1, 8, 16, 32, 64)

_TORCH_DTYPE = {
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "f32": torch.float32,
    "f8e4m3": torch.float8_e4m3fn,
    "f8e5m2": torch.float8_e5m2,
    "i8": torch.int8,
    "u8": torch.uint8,
    "i32": torch.int32,
    "u32": torch.int32,
}

_FREE_REIN_MUT_CFG = gv2.DictMutationConfig(
    p_instr_op_mut=0.32,
    p_operand_mut=0.40,
    p_instr_insert=0.16,
    p_instr_delete=0.10,
    p_const_mut=0.14,        # Bean 0.5.2 native multi-scale log/additive float const evolution
    p_int_const_mut=0.14,    # Bean 0.5.2 native anchor-safe int_const_pool (iconsts) evolution
    const_log_sigma=0.30,
    p_const_log_scale=0.65,
    p_dict_expand=0.20,      # rapid expansion into all universal ops
    p_dict_contract=0.03,
    p_dict_toggle=0.04,
    p_dict_reweight=0.08,
    p_dataflow_mut=0.55,
    dataflow_aware=True,
    max_words=128,
    allow_dict_mutation=True,
)
_FREE_REIN_MUT_CFG_NO_CONST = gv2.DictMutationConfig(
    p_instr_op_mut=0.32,
    p_operand_mut=0.40,
    p_instr_insert=0.16,
    p_instr_delete=0.10,
    p_const_mut=0.0,
    p_int_const_mut=0.0,
    p_dict_expand=0.20,
    p_dict_contract=0.03,
    p_dict_toggle=0.04,
    p_dict_reweight=0.08,
    p_dataflow_mut=0.55,
    dataflow_aware=True,
    max_words=128,
    allow_dict_mutation=True,
)

_COMPILE_CACHE: Dict[str, Any] = {}
_SIGN_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_SAMP_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_WORK_DIR: Optional[Path] = None


def _work_dir() -> Path:
    global _WORK_DIR
    if _WORK_DIR is None:
        _WORK_DIR = Path(tempfile.mkdtemp(prefix="cubeans_v2_pair_evo_"))
    return _WORK_DIR


def _get_signs(K: int, step: int, device: torch.device) -> torch.Tensor:
    key = (K, step % 8, str(device))
    t = _SIGN_CACHE.get(key)
    if t is None:
        g = torch.Generator(device="cpu").manual_seed(1337 + (step % 8) * 31 + K)
        t = (torch.randint(0, 2, (K,), generator=g) * 2 - 1).to(torch.bfloat16).to(device).contiguous()
        _SIGN_CACHE[key] = t
    return t


def _get_samp_idx(N_rows: int, S: int, device: torch.device) -> torch.Tensor:
    S_eff = max(1, min(S, N_rows))
    key = (N_rows, S_eff, str(device))
    t = _SAMP_CACHE.get(key)
    if t is None:
        t = torch.linspace(0, N_rows - 1, steps=S_eff, device=device).round().to(torch.int32).contiguous()
        _SAMP_CACHE[key] = t
    return t


# ============================================================================
# 1. Pure `.gbean v2` Byte / Constant / Schedule Mutation Helpers
# ============================================================================

def _gene_uses_op(gf: GBeanFile, op_name: str) -> bool:
    if gf.isa_dict is None:
        return False
    lids = {e.local_id for e in gf.isa_dict.entries.values() if e.active and e.op_name == op_name}
    if not lids:
        return False
    w = gv2.V2_WORD_BYTES
    for off in range(0, len(gf.genes) - (len(gf.genes) % w), w):
        if gf.genes[off] in lids:
            return True
    return False


def _mutate_float_consts(const_pool: Sequence[float], rng: random.Random) -> List[float]:
    """Multi-scale float constant mutation preserving core anchors `[0.0, 1.0, -1.0]`."""
    cp = [float(x) for x in const_pool] if const_pool else list(gv2.DEFAULT_V2_F_CONSTS)
    anchor_n = min(3, len(cp))
    if len(cp) <= anchor_n or (len(cp) < 32 and rng.random() < 0.20):
        val = (10.0 ** rng.uniform(-5.0, 3.0)) * rng.choice((-1.0, 1.0))
        cp.append(round(val, 8))
        return cp
    idx = rng.randrange(anchor_n, len(cp))
    cur = cp[idx]
    mode = rng.random()
    if mode < 0.35:
        cp[idx] = float(cur + rng.gauss(0.0, 0.15 * max(abs(cur), 0.05)))
    elif mode < 0.75:
        base = cur if abs(cur) > 1e-8 else rng.choice((-1.0, 1.0)) * (10.0 ** rng.uniform(-4.0, 2.0))
        cp[idx] = float(max(-1e6, min(1e6, base * math.exp(rng.gauss(0.0, 0.55)))))
    elif mode < 0.88:
        cp[idx] = -cur
    else:
        cp[idx] = float((10.0 ** rng.uniform(-5.0, 3.0)) * rng.choice((-1.0, 1.0)))
    return cp


def _mutate_int_consts(int_const_pool: Sequence[int], rng: random.Random) -> List[int]:
    """Integer constant mutation preserving core anchors `[0, 1, 2, -1]`."""
    icp = [int(x) for x in int_const_pool] if int_const_pool else list(gv2.DEFAULT_V2_I_CONSTS)
    anchor_n = min(4, len(icp))

    def _sample_fresh_int() -> int:
        r = rng.random()
        if r < 0.35:
            return 1 << rng.randint(2, 10)
        if r < 0.65:
            return (1 << rng.randint(1, 10)) - 1
        if r < 0.85:
            return rng.choice((3, 5, 6, 7, 12, 15, 24, 48, 64, 96, 128, 256, 512, 1024))
        return rng.randint(-64, 512)

    if len(icp) <= anchor_n or (len(icp) < 24 and rng.random() < 0.25):
        icp.append(_sample_fresh_int())
        return icp
    idx = rng.randrange(anchor_n, len(icp))
    if rng.random() < 0.45:
        icp[idx] = int(icp[idx] + rng.choice((-8, -4, -2, -1, 1, 2, 4, 8)))
    else:
        icp[idx] = _sample_fresh_int()
    return icp


def _unlock_full_isa(gf: GBeanFile) -> GBeanFile:
    if gf.isa_dict is None:
        return gf
    d = gf.isa_dict.copy()
    present = {e.op_name for e in d.entries.values()}
    for op_name in ALL_UNIVERSAL_OPS:
        if op_name not in present and d.next_unused_local_id() is not None:
            d.add_entry(op_name, active=True)
    return replace(gf, isa_dict=d)


def _encode_gbean_v2(src: str, *, prefer_fast_tc: bool = True, full_isa: bool = False) -> GBeanFile:
    prog = parse_bean_source(src)
    sc = cached_derive_schedule_schema(prog, "cuda")
    qv = list(sc.default_vector())
    if prefer_fast_tc and sc.knobs:
        sd = dict(sc.unpack(qv))
        is_8b = any(p.dtype in ("f8e4m3", "f8e5m2", "i8") for p in prog.inputs)
        for k in sc.knobs:
            if k.field == "mma_mode" and "tc_mma" in k.values:
                sd[k.key] = "tc_mma"
            elif k.field == "smem_prec" and "native" in k.values:
                sd[k.key] = "native"
            elif k.field == "mma_shape" and "m16n8k16" in k.values:
                sd[k.key] = "m16n8k16"
            elif k.field == "tile_m" and 128 in k.values:
                sd[k.key] = 128
            elif k.field == "tile_n" and (128 if is_8b else 64) in k.values:
                sd[k.key] = 128 if is_8b else 64
            elif k.field == "tile_k":
                tk_t = 64 if is_8b else 32
                if tk_t in k.values:
                    sd[k.key] = tk_t
            elif k.field == "warps_m" and (2 if is_8b else 1) in k.values:
                sd[k.key] = 2 if is_8b else 1
            elif k.field == "warps_n" and (2 if is_8b else 4) in k.values:
                sd[k.key] = 2 if is_8b else 4
            elif k.field == "pipe_stages" and (3 if is_8b else 2) in k.values:
                sd[k.key] = 3 if is_8b else 2
            elif k.field == "swz_B" and 3 in k.values:
                sd[k.key] = 3
            elif k.field == "cta_order" and "swizzle8" in k.values:
                sd[k.key] = "swizzle8"
            elif k.field == "unroll" and (2 if is_8b else 4) in k.values:
                sd[k.key] = 2 if is_8b else 4
            elif k.field == "warps" and 4 in k.values:
                sd[k.key] = 4
        qv = list(sc.pack(sd))
    gf = GBeanFile.from_program_v2(prog, schedules={"cuda": qv})
    return _unlock_full_isa(gf) if full_isa else gf


def _core_value_allowed(val: Any, allowed_cores: Optional[Sequence[str]]) -> bool:
    if not allowed_cores:
        return True
    s = str(val).lower()
    ac = {c.lower() for c in allowed_cores}
    if s in ("tc_mma", "wmma", "mma", "mfma"):
        return bool(ac & {"tc_mma", "tc", "tensor_core", "tensor_cores", "mma"})
    if s in ("simt", "fma", "scalar", "cuda_core", "cuda_cores"):
        return bool(ac & {"simt", "fma", "cuda_core", "cuda_cores"})
    if "sp" in s:
        return bool(ac & {"mma_sp", "sp24", "sparse_tc"})
    return True


_SCHEMA_CACHE: Dict[str, Any] = {}
_SCHEMA_LOCK = threading.Lock()


def cached_derive_schedule_schema(prog: Any, target: str = "cuda") -> Any:
    """Thread-safe memoized `derive_schedule_schema` (avoids 500ms+ repeated pruning passes)."""
    key = f"{target}::{format_bean(prog)}"
    with _SCHEMA_LOCK:
        sc = _SCHEMA_CACHE.get(key)
    if sc is None:
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target)
        with _SCHEMA_LOCK:
            _SCHEMA_CACHE[key] = sc
    return sc


def _enforce_gbean_cores(gf: GBeanFile, allowed_cores: Optional[Sequence[str]]) -> GBeanFile:
    """Snap any `mma_mode` schedule knob to a legal value under `allowed_cores`."""
    if not allowed_cores:
        return gf
    try:
        sc = cached_derive_schedule_schema(gf.program, "cuda")
    except Exception:
        return gf
    if not sc.knobs:
        return gf
    cur_q = gf.schedules.get("cuda")
    qv = list(cur_q) if (cur_q is not None and len(cur_q) == len(sc.knobs)) else list(sc.default_vector())
    changed = False
    for ki, k in enumerate(sc.knobs):
        if k.field == "mma_mode":
            if not _core_value_allowed(k.values[qv[ki]], allowed_cores):
                ok = [vi for vi, v in enumerate(k.values) if _core_value_allowed(v, allowed_cores)]
                if ok:
                    qv[ki] = ok[0]
                    changed = True
    return replace(gf, schedules={**gf.schedules, "cuda": qv}) if changed else gf


def mutate_gbean_v2(
    gf: GBeanFile,
    rng: random.Random,
    *,
    allowed_cores: Optional[Sequence[str]] = None,
    allow_bytecode_mutation: bool = True,
    allow_const_mutation: bool = True,
) -> GBeanFile:
    """Mutate a single `.gbean v2` file (bytes + 120-op ISA + multi-scale consts/iconsts OR `@cuda` schedule)."""
    uses_f = _gene_uses_op(gf, "const_f")
    uses_i = _gene_uses_op(gf, "const_i")
    u = rng.random()

    if allow_const_mutation and uses_f and u < 0.14:
        return _enforce_gbean_cores(replace(gf, const_pool=_mutate_float_consts(gf.const_pool or [], rng)), allowed_cores)
    if allow_const_mutation and uses_i and u < (0.24 if uses_f else 0.12):
        return _enforce_gbean_cores(replace(gf, int_const_pool=_mutate_int_consts(gf.int_const_pool or [], rng)), allowed_cores)

    if allow_bytecode_mutation and u < 0.56:
        assert gf.isa_dict is not None
        mut_cfg = _FREE_REIN_MUT_CFG if allow_const_mutation else _FREE_REIN_MUT_CFG_NO_CONST
        res_m = gv2.mutate_v2_genome(
            gf.genes, gf.isa_dict, gf.const_pool or [], rng,
            cfg=mut_cfg,
            allowed_expand_ops=ALL_UNIVERSAL_OPS,
            int_const_pool=list(gf.int_const_pool or gv2.DEFAULT_V2_I_CONSTS),
        )
        if len(res_m) == 4:
            mut_g, mut_d, mut_fc, mut_ic = res_m
        else:
            mut_g, mut_d, mut_fc = res_m
            mut_ic = list(gf.int_const_pool or gv2.DEFAULT_V2_I_CONSTS)
        child = replace(gf, genes=list(mut_g), isa_dict=mut_d, const_pool=list(mut_fc), int_const_pool=list(mut_ic))
        # Do NOT eagerly run 500ms+ `derive_schedule_schema` during mutation!
        # `_compile_single_gbean` validates/adapts `schedules['cuda']` lazily only for compiled candidates.
        return _enforce_gbean_cores(child, allowed_cores) if allowed_cores else child

    try:
        sc = cached_derive_schedule_schema(gf.program, "cuda")
    except Exception:
        return gf
    if not sc.knobs:
        return gf
    cur_q = gf.schedules.get("cuda")
    qv = list(cur_q) if (cur_q is not None and len(cur_q) == len(sc.knobs)) else list(sc.default_vector())
    for _ in range(rng.choice((1, 1, 2, 3))):
        ki = rng.randrange(len(sc.knobs))
        k = sc.knobs[ki]
        if k.field == "mma_mode" and allowed_cores:
            ok = [vi for vi, v in enumerate(k.values) if _core_value_allowed(v, allowed_cores)]
            if ok:
                qv[ki] = rng.choice(ok)
        elif len(k.values) > 1:
            qv[ki] = rng.randrange(len(k.values))
    return _enforce_gbean_cores(replace(gf, schedules={**gf.schedules, "cuda": qv}), allowed_cores)


def crossover_gbean_v2(a: GBeanFile, b: GBeanFile, rng: random.Random) -> GBeanFile:
    if rng.random() < 0.5:
        qb = b.schedules.get("cuda")
        if qb is not None:
            try:
                sc = derive_schedule_schema(typecheck_program(a.program), "cuda")
                if len(qb) == len(sc.knobs):
                    return replace(a, schedules={**a.schedules, "cuda": list(qb)})
            except Exception:
                pass
    w = gv2.V2_WORD_BYTES
    na, nb = len(a.genes) // w, len(b.genes) // w
    if na >= 2 and nb >= 2:
        spliced = list(a.genes[: rng.randrange(1, na) * w]) + list(b.genes[rng.randrange(1, nb) * w :])
        child = replace(a, genes=spliced)
        try:
            sc = derive_schedule_schema(typecheck_program(child.program), "cuda")
            cur_q = child.schedules.get("cuda")
            if cur_q is None or len(cur_q) != len(sc.knobs):
                child = replace(child, schedules={**child.schedules, "cuda": list(sc.default_vector())})
        except Exception:
            pass
        return child
    return a


def gbean_v2_fingerprint(gf: GBeanFile) -> str:
    return hashlib.sha256(format_gbean_file(gf).encode("utf-8")).hexdigest()[:16]


def gbean_v2_summary(gf: GBeanFile) -> str:
    n_bytes = len(gf.genes)
    n_ops = sum(1 for e in gf.isa_dict.entries.values() if e.active) if gf.isa_dict else 0
    mode = "def"
    tile_s = ""
    try:
        tp = typecheck_program(gf.program)
        sc = derive_schedule_schema(tp, "cuda")
        qv = gf.schedules.get("cuda")
        if qv is not None and len(qv) == len(sc.knobs):
            sd = sc.unpack(qv)
            tm = tn = tk = None
            for k, v in sd.items():
                if k.endswith(".mma_mode"):
                    mode = "tc" if v == "tc_mma" else "simt"
                elif k.endswith(".tile_m"):
                    tm = v
                elif k.endswith(".tile_n"):
                    tn = v
                elif k.endswith(".tile_k"):
                    tk = v
            if tm is not None and tn is not None:
                tile_s = f" t{tm}x{tn}" + (f"x{tk}" if tk is not None else "")
    except Exception:
        pass
    return f"v2({n_bytes}B,{n_ops}ops)[{mode}{tile_s}]"


# ============================================================================
# 2. Co-Evolved `.gbean v2` Pair (`pack.gbean` + `mm.gbean`)
# ============================================================================

@dataclass(frozen=True)
class GBeanV2Pair:
    """Co-evolved bundle of native `.gbean v2` kernels (`pack.gbean` + `mm.gbean` + optional `score.gbean`)."""

    dtype: str                              # "bf16" | "f16" | "f8e4m3" | "f8e5m2" | "i8"
    k_frac: float                           # KE / K in (0.125 .. 1.0]
    scale_mode: str                         # "none" | "row" | "tensor"
    fold_k: int                             # 1 (slice/energy) | 2 | 4 (CountSketch fold)
    pack_gbean: Optional[GBeanFile]         # None iff single-kernel (bf16, k_frac=1.0, fold_k=1)
    mm_gbean: GBeanFile
    concurrent_pack: bool = True
    k_selector: str = "slice"               # "slice" | "energy" (dynamic top-K energy via score_gbean!)
    k_block: int = 16                       # block granularity when k_selector == "energy"
    sample_rows: int = 32                   # sampled rows for score_gbean
    score_gbean: Optional[GBeanFile] = None # pure `.gbean v2` column-energy scorer when k_selector == "energy"

    def fingerprint(self) -> str:
        raw = json.dumps({
            "dtype": self.dtype,
            "k_frac": round(self.k_frac, 4),
            "scale_mode": self.scale_mode,
            "fold_k": self.fold_k,
            "concurrent_pack": self.concurrent_pack,
            "k_selector": self.k_selector,
            "k_block": self.k_block if self.k_selector == "energy" else 1,
            "sample_rows": self.sample_rows if self.k_selector == "energy" else 0,
            "score": format_gbean_file(self.score_gbean) if self.score_gbean is not None else None,
            "pack": format_gbean_file(self.pack_gbean) if self.pack_gbean is not None else None,
            "mm": format_gbean_file(self.mm_gbean),
        }, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def summary(self) -> str:
        mm_s = gbean_v2_summary(self.mm_gbean)
        if self.pack_gbean is None and self.k_selector != "sp24":
            return f"1k[{self.dtype}] {mm_s}"
        pk_s = f"pk({len(self.pack_gbean.genes)}B)" if self.pack_gbean is not None else "pk24"
        if self.k_selector == "sp24":
            kf = "sp24"
        elif self.k_selector == "mixed_mc":
            kf = "mixMC"
        elif self.fold_k > 1:
            kf = f"fold{self.fold_k}x"
        elif self.k_selector == "energy":
            kf = f"topE{int(round(self.k_frac*100))}%(b{self.k_block},s{self.sample_rows})"
        else:
            kf = f"k{int(round(self.k_frac*100))}%"
        sm = f",{self.scale_mode}" if self.scale_mode != "none" else ""
        n_k = "3k" if (self.score_gbean is not None or self.k_selector == "sp24") else "2k"
        return f"{n_k}[{self.dtype},{kf}{sm}] {pk_s}+{mm_s}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gbean_v2_pair": True,
            "dtype": self.dtype,
            "k_frac": float(self.k_frac),
            "scale_mode": self.scale_mode,
            "fold_k": int(self.fold_k),
            "concurrent_pack": bool(self.concurrent_pack),
            "k_selector": self.k_selector,
            "k_block": int(self.k_block),
            "sample_rows": int(self.sample_rows),
            "score_gbean_v2_text": format_gbean_file(self.score_gbean) if self.score_gbean is not None else None,
            "pack_gbean_v2_text": format_gbean_file(self.pack_gbean) if self.pack_gbean is not None else None,
            "mm_gbean_v2_text": format_gbean_file(self.mm_gbean),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GBeanV2Pair":
        pk_txt = d.get("pack_gbean_v2_text")
        sc_txt = d.get("score_gbean_v2_text")
        return cls(
            dtype=str(d["dtype"]),
            k_frac=float(d["k_frac"]),
            scale_mode=str(d["scale_mode"]),
            fold_k=int(d.get("fold_k", 1)),
            pack_gbean=parse_gbean_source(pk_txt) if pk_txt else None,
            mm_gbean=parse_gbean_source(d["mm_gbean_v2_text"]),
            concurrent_pack=bool(d.get("concurrent_pack", True)),
            k_selector=str(d.get("k_selector", "slice")),
            k_block=int(d.get("k_block", 16)),
            sample_rows=int(d.get("sample_rows", 32)),
            score_gbean=parse_gbean_source(sc_txt) if sc_txt else None,
        )

    def format_full_spec(self) -> str:
        lines = [
            "======================================================================",
            f"CO-EVOLVED .gbean v2 PAIR: {self.summary()} (fp={self.fingerprint()})",
            f"External I/O: (A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N])",
            "======================================================================",
        ]
        if self.score_gbean is not None:
            lines.append("\n--- Kernel 0: score.gbean (version 2) ---")
            lines.append(format_gbean_file(self.score_gbean).rstrip())
        if self.pack_gbean is not None:
            lines.append("\n--- Kernel 1: pack.gbean (version 2) ---")
            lines.append(format_gbean_file(self.pack_gbean).rstrip())
            lines.append("\n# Expanded pack .bean:")
            lines.append(format_bean(self.pack_gbean.program).rstrip())
        lines.append("\n--- Kernel 2: mm.gbean (version 2) ---")
        lines.append(format_gbean_file(self.mm_gbean).rstrip())
        lines.append("\n# Expanded mm .bean:")
        lines.append(format_bean(self.mm_gbean.program).rstrip())
        return "\n".join(lines)


def make_gbean_v2_pair(
    dtype: str = "bf16",
    *,
    k_frac: float = 1.0,
    scale_mode: Optional[str] = None,
    fold_k: int = 1,
    k_selector: str = "slice",
    k_block: int = 16,
    sample_rows: int = 32,
    full_isa: bool = False,
) -> GBeanV2Pair:
    """Build a clean minimal `.gbean v2` pair (1 kernel when bf16 & k_frac=1 & fold_k=1; 2–3 kernels otherwise)."""
    is_8b = dtype in ("f8e4m3", "f8e5m2", "i8")
    if k_selector not in ("sp24", "mixed_mc"):
        if fold_k > 1:
            k_frac = 1.0 / float(fold_k)
            k_selector = "slice"
        if k_frac >= 0.999:
            k_selector = "slice"
    eff_scale = scale_mode if scale_mode is not None else ("row" if is_8b else "none")
    if not is_8b:
        eff_scale = "none"

    # Bean 0.5.2 native 2:4 structured-sparse contraction (`contract_sp24`, `mma.sp.sync`)
    if k_selector == "sp24":
        sp_dt = dtype if dtype in ("f8e4m3", "i8", "bf16") else "f8e4m3"
        sp_8b = sp_dt in ("f8e4m3", "i8")
        sp_sm = "tensor" if sp_8b else "none"
        qmax = 448.0 if sp_dt == "f8e4m3" else 127.0
        cast_c = "f32(" if sp_dt == "i8" else "("
        if sp_8b:
            src_pk = f"""bean evo_pk1_{sp_dt}(X: bf16[M, K], Scale: f32[1]) -> (Q: {sp_dt}[M, K]) {{
  par m in 0..M {{
    let inv_sc = 1.0 / Scale[0]
    par k in 0..K {{
      Q[m, k] := {sp_dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
            src_mm = f"""bean evo_sp24_{sp_dt}(A_nz: {sp_dt}[M, KH], A_meta: u32[M, KM], B: {sp_dt}[N, K], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: bf16[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := bf16({cast_c}contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale)
    }}
  }}
}}"""
            pk_gf = _encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa)
        else:
            src_mm = """bean evo_sp24_bf16(A_nz: bf16[M, KH], A_meta: u32[M, KM], B: bf16[N, K], out_scale: f32) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) * out_scale)
    }
  }
}"""
            pk_gf = None
        mm_gf = _encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa)
        # Seed optimal occupancy schedule (tile_k=32 for bf16 -> 1.05x cuBLAS; tile_k=64 for 8-bit -> 2.4-2.8x cuBLAS!)
        try:
            tp_m = typecheck_program(mm_gf.program)
            sc_m = derive_schedule_schema(tp_m, "cuda")
            sd = dict(sc_m.unpack(list(mm_gf.schedules.get("cuda") or sc_m.default_vector())))
            want_tk = 64 if sp_8b else 32
            for k in sc_m.knobs:
                if k.field == "tile_m" and 128 in k.values:
                    sd[k.key] = 128
                elif k.field == "tile_n" and 128 in k.values:
                    sd[k.key] = 128
                elif k.field == "tile_k" and want_tk in k.values:
                    sd[k.key] = want_tk
                elif k.field == "pipe_stages" and 3 in k.values:
                    sd[k.key] = 3
                elif k.field == "cta_order" and "swizzle8" in k.values:
                    sd[k.key] = "swizzle8"
            mm_gf = replace(mm_gf, schedules={**mm_gf.schedules, "cuda": list(sc_m.pack(sd))})
        except Exception:
            pass
        return GBeanV2Pair(
            dtype=sp_dt, k_frac=0.5, scale_mode=sp_sm, fold_k=1,
            pack_gbean=pk_gf, mm_gbean=mm_gf, k_selector="sp24",
        )

    # Bean 0.5.2 native Mixed-Dtype Multi-Contract (`i8`/`f8e4m3` main + `bf16` high-precision channels in ONE kernel!)
    if k_selector == "mixed_mc":
        mc_dt = dtype if dtype in ("i8", "f8e4m3") else "i8"
        qmax = 448.0 if mc_dt == "f8e4m3" else 127.0
        cast_c = "f32(" if mc_dt == "i8" else "("
        src_pk = f"""bean evo_pk1_{mc_dt}(X: bf16[M, K], Scale: f32[1]) -> (Q: {mc_dt}[M, K]) {{
  par m in 0..M {{
    let inv_sc = 1.0 / Scale[0]
    par k in 0..K {{
      Q[m, k] := {mc_dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
        src_mm = f"""bean evo_mm_mc_{mc_dt}(A8: {mc_dt}[M, KM], B8: {mc_dt}[N, KM], Ah: bf16[M, R], Bh: bf16[N, R], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: bf16[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let c_main = {cast_c}contract(A8[m, :], B8[n, :]^T)) * SA[0] * SB[0]
      let c_hi = contract(Ah[m, :], Bh[n, :]^T)
      C[m, n] := bf16((c_main + c_hi) * out_scale)
    }}
  }}
}}"""
        mm_gf = _encode_gbean_v2(src_mm, prefer_fast_tc=True, full_isa=full_isa)
        # Multi-contract holds 2 accumulators simultaneously -> use 64x128 tile (0 B spill, 2 CTAs/SM!)
        try:
            tp_m = typecheck_program(mm_gf.program)
            sc_m = derive_schedule_schema(tp_m, "cuda")
            sd = dict(sc_m.unpack(list(mm_gf.schedules.get("cuda") or sc_m.default_vector())))
            for k in sc_m.knobs:
                if k.field == "tile_m" and 64 in k.values:
                    sd[k.key] = 64
                elif k.field == "tile_n" and 128 in k.values:
                    sd[k.key] = 128
                elif k.field == "warps_m" and 2 in k.values:
                    sd[k.key] = 2
                elif k.field == "warps_n" and 2 in k.values:
                    sd[k.key] = 2
                elif k.field == "pipe_stages" and 2 in k.values:
                    sd[k.key] = 2
            mm_gf = replace(mm_gf, schedules={**mm_gf.schedules, "cuda": list(sc_m.pack(sd))})
        except Exception:
            pass
        return GBeanV2Pair(
            dtype=mc_dt, k_frac=1.0, scale_mode="tensor", fold_k=1,
            pack_gbean=_encode_gbean_v2(src_pk, prefer_fast_tc=False, full_isa=full_isa),
            mm_gbean=mm_gf,
            k_selector="mixed_mc",
        )

    # Single-kernel dense BF16 (42 bytes!)
    if dtype == "bf16" and k_frac >= 0.999 and fold_k == 1:
        src_mm = """bean evo_mm_bf16(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(contract(A[m, :], B[n, :]^T))
    }
  }
}"""
        return GBeanV2Pair(
            dtype="bf16", k_frac=1.0, scale_mode="none", fold_k=1,
            pack_gbean=None, mm_gbean=_encode_gbean_v2(src_mm, full_isa=full_isa),
        )

    score_gf: Optional[GBeanFile] = None
    if k_selector == "energy":
        src_sc = """bean evo_score_k(A: bf16[M, K], B: bf16[N, K], SampM: i32[S], SampN: i32[S]) -> (Score: f32[K]) {
  par k in 0..K {
    let ea = tile_fold i in 0..S using Sum { abs(f32(A[clamp_idx(SampM[i], M), k])) }
    let eb = tile_fold j in 0..S using Sum { abs(f32(B[clamp_idx(SampN[j], N), k])) }
    Score[k] := ea * eb
  }
}"""
        score_gf = _encode_gbean_v2(src_sc, full_isa=full_isa)
        val_expr = "f32(X[m, clamp_idx(Idx[k], K)])"
        extra_sig = ", Idx: i32[KE]"
    elif fold_k > 1:
        terms = [
            f"f32(X[m, clamp_idx(k + {f} * KE, K)]) * f32(Signs[clamp_idx(k + {f} * KE, K)])"
            if f > 0 else "f32(X[m, clamp_idx(k, K)]) * f32(Signs[clamp_idx(k, K)])"
            for f in range(fold_k)
        ]
        val_expr = " + ".join(terms)
        extra_sig = ", Signs: bf16[K]"
    else:
        val_expr = "f32(X[m, clamp_idx(k, K)])"
        extra_sig = ""

    if not is_8b:
        cast_e = f"f16({val_expr})" if dtype == "f16" else f"bf16({val_expr})"
        src_pk = f"""bean evo_pk_{dtype}(X: bf16[M, K]{extra_sig}) -> (Q: {dtype}[M, KE]) {{
  par m in 0..M {{
    par k in 0..KE {{
      Q[m, k] := {cast_e}
    }}
  }}
}}"""
        src_mm = f"""bean evo_mm_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], out_scale: f32) -> (C: bf16[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := bf16(contract(A[m, :], B[n, :]^T) * out_scale)
    }}
  }}
}}"""
        return GBeanV2Pair(
            dtype=dtype, k_frac=k_frac, scale_mode="none", fold_k=fold_k,
            pack_gbean=_encode_gbean_v2(src_pk, full_isa=full_isa),
            mm_gbean=_encode_gbean_v2(src_mm, full_isa=full_isa),
            k_selector=k_selector, k_block=k_block, sample_rows=sample_rows, score_gbean=score_gf,
        )

    qmax = 448.0 if dtype == "f8e4m3" else (57344.0 if dtype == "f8e5m2" else 127.0)
    cast_c = "f32(" if dtype == "i8" else "("
    if eff_scale == "tensor":
        src_pk = f"""bean evo_pk1_{dtype}(X: bf16[M, K]{extra_sig}, Scale: f32[1]) -> (Q: {dtype}[M, KE]) {{
  par m in 0..M {{
    let inv_sc = 1.0 / Scale[0]
    par k in 0..KE {{
      Q[m, k] := {dtype}(clamp(({val_expr}) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
        src_mm = f"""bean evo_mm1_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: bf16[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale)
    }}
  }}
}}"""
    else:
        src_pk = f"""bean evo_pkr_{dtype}(X: bf16[M, K]{extra_sig}) -> (Q: {dtype}[M, KE], Scale: f32[M]) {{
  par m in 0..M {{
    let amax = tile_fold k in 0..KE using Max {{ abs({val_expr}) }}
    let sc = max(amax / {qmax:.1f}, 1e-6)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..KE {{
      Q[m, k] := {dtype}(clamp(({val_expr}) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
        src_mm = f"""bean evo_mmr_{dtype}(A: {dtype}[M, KE], B: {dtype}[N, KE], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: bf16[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := bf16({cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * out_scale)
    }}
  }}
}}"""
    return GBeanV2Pair(
        dtype=dtype, k_frac=k_frac, scale_mode=eff_scale, fold_k=fold_k,
        pack_gbean=_encode_gbean_v2(src_pk, full_isa=full_isa),
        mm_gbean=_encode_gbean_v2(src_mm, full_isa=full_isa),
        k_selector=k_selector, k_block=k_block, sample_rows=sample_rows, score_gbean=score_gf,
    )


def make_minimal_gbean_v2(*, seed_tc_mma: bool = True, full_isa: bool = False) -> GBeanFile:
    """Backward-compatible single 42-byte `.gbean v2` BF16 seed."""
    src = """bean evo_gemm_v2(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := bf16(contract(A[m, :], B[n, :]^T))
    }
  }
}"""
    return _encode_gbean_v2(src, prefer_fast_tc=seed_tc_mma, full_isa=full_isa)


def mutate_gbean_v2_pair(
    pair: GBeanV2Pair,
    rng: random.Random,
    *,
    full_isa: bool = False,
    allowed_dtypes: Optional[Sequence[str]] = None,
    allowed_cores: Optional[Sequence[str]] = None,
    allowed_sparsity: Optional[Sequence[str]] = None,
    allow_bytecode_mutation: bool = True,
    allow_const_mutation: bool = True,
) -> GBeanV2Pair:
    """Jointly mutate `(score.gbean, pack.gbean, mm.gbean)` bytes, constants, `@cuda` schedules, or interface!"""
    m_kw = dict(
        allowed_cores=allowed_cores,
        allow_bytecode_mutation=allow_bytecode_mutation,
        allow_const_mutation=allow_const_mutation,
    )
    sp_set = {s.lower() for s in allowed_sparsity} if allowed_sparsity else None
    allow_dense = sp_set is None or ("dense" in sp_set)
    allow_energy = sp_set is None or bool(sp_set & {"top_energy", "energy", "tope", "k_energy"})
    allow_fold = sp_set is None or bool(sp_set & {"fold", "k_fold", "countsketch"})
    allow_slice = sp_set is None or bool(sp_set & {"slice", "k_slice", "k_stride"})
    allow_sp24 = sp_set is None or bool(sp_set & {"sp24", "2:4", "sparse_24", "mma_sp"})
    allow_mixed_mc = sp_set is None or bool(sp_set & {"mixed_mc", "mixed", "multi_contract"})
    dt_pool = tuple(d for d in ("i8", "i8", "f8e4m3", "f8e4m3", "bf16", "f16", "f8e5m2") if (not allowed_dtypes or d in allowed_dtypes))
    if not dt_pool:
        dt_pool = (pair.dtype,)

    u = rng.random()

    # 1. Mutate `mm.gbean` (bytes + consts + iconsts OR `@cuda` schedule)
    if u < 0.30:
        return replace(pair, mm_gbean=mutate_gbean_v2(pair.mm_gbean, rng, **m_kw))

    # 2. Mutate `pack.gbean` (bytes + consts + iconsts OR `@cuda` schedule)
    if u < 0.52 and pair.pack_gbean is not None:
        return replace(pair, pack_gbean=mutate_gbean_v2(pair.pack_gbean, rng, **m_kw))

    # 3. Mutate `score.gbean` (when energy-selecting) or co-mutate BOTH `pack.gbean` + `mm.gbean`!
    if u < 0.66 and pair.pack_gbean is not None:
        if pair.score_gbean is not None and rng.random() < 0.35:
            return replace(pair, score_gbean=mutate_gbean_v2(pair.score_gbean, rng, **m_kw))
        return replace(
            pair,
            pack_gbean=mutate_gbean_v2(pair.pack_gbean, rng, **m_kw),
            mm_gbean=mutate_gbean_v2(pair.mm_gbean, rng, **m_kw),
        )

    # 4. Mutate K-compression / block / sample_rows cleanly without losing evolved `pack`/`mm` bytes!
    if u < 0.82 and pair.pack_gbean is not None and pair.fold_k == 1 and pair.k_selector not in ("sp24", "mixed_mc") and (allow_energy or allow_slice):
        sub = rng.random()
        if pair.k_selector == "energy" and sub < 0.45:
            if rng.random() < 0.5:
                return replace(pair, k_block=rng.choice(K_BLOCK_CHOICES))
            return replace(pair, sample_rows=rng.choice((8, 16, 32, 64)))
        kf_choices = K_FRAC_CHOICES if (allow_energy or allow_slice) else (1.0,)
        if not allow_dense:
            kf_choices = tuple(x for x in kf_choices if x < 0.999) or (0.5,)
        new_kf = rng.choice(kf_choices)
        if pair.dtype == "bf16" and new_kf >= 0.999:
            c0 = make_gbean_v2_pair("bf16", k_frac=1.0, full_isa=full_isa)
            return replace(c0, mm_gbean=_enforce_gbean_cores(c0.mm_gbean, allowed_cores))
        if new_kf >= 0.999 and pair.k_selector == "energy":
            c0 = make_gbean_v2_pair(pair.dtype, k_frac=1.0, scale_mode=pair.scale_mode, full_isa=full_isa)
            return replace(c0, mm_gbean=_enforce_gbean_cores(c0.mm_gbean, allowed_cores))
        return replace(pair, k_frac=new_kf)

    # 5. Structural interface jump: switch dtype / selector / fold_k / scale_mode!
    new_dt = rng.choice(dt_pool)
    modes = []
    if allow_sp24:
        modes.extend(["sp24", "sp24"])
    if allow_mixed_mc:
        modes.append("mixed_mc")
    if allow_energy:
        modes.extend(["energy", "energy"])
    if allow_fold:
        modes.append("fold")
    if allow_dense:
        modes.extend(["dense", "dense"])
    if allow_slice:
        modes.append("slice")
    pick = rng.choice(modes or ["dense"])
    if pick == "sp24":
        sp_dts = tuple(d for d in ("i8", "f8e4m3", "bf16") if (not allowed_dtypes or d in allowed_dtypes)) or ("f8e4m3",)
        child = make_gbean_v2_pair(rng.choice(sp_dts), k_selector="sp24", full_isa=full_isa)
        return replace(child, mm_gbean=mutate_gbean_v2(child.mm_gbean, rng, **m_kw))
    if pick == "mixed_mc":
        mc_dts = tuple(d for d in ("i8", "f8e4m3") if (not allowed_dtypes or d in allowed_dtypes)) or ("i8",)
        child = make_gbean_v2_pair(rng.choice(mc_dts), k_selector="mixed_mc", full_isa=full_isa)
        return replace(child, mm_gbean=mutate_gbean_v2(child.mm_gbean, rng, **m_kw))
    if pick == "energy":
        new_sel, new_fold, new_kf = "energy", 1, rng.choice((0.1875, 0.25, 0.3125, 0.375, 0.5, 0.625, 0.75))
    elif pick == "fold":
        new_sel, new_fold = "slice", rng.choice((2, 4))
        new_kf = 1.0 / new_fold
    elif pick == "slice":
        new_sel, new_fold, new_kf = "slice", 1, rng.choice((0.5, 0.75))
    else:
        new_sel, new_fold, new_kf = "slice", 1, 1.0
    new_sm = rng.choice(("row", "row", "tensor")) if new_dt in ("f8e4m3", "f8e5m2", "i8") else "none"
    child = make_gbean_v2_pair(
        new_dt, k_frac=new_kf, scale_mode=new_sm, fold_k=new_fold,
        k_selector=new_sel, k_block=rng.choice(K_BLOCK_CHOICES), sample_rows=rng.choice((8, 16, 32)),
        full_isa=full_isa,
    )
    return replace(child, mm_gbean=mutate_gbean_v2(child.mm_gbean, rng, **m_kw))


def crossover_gbean_v2_pairs(a: GBeanV2Pair, b: GBeanV2Pair, rng: random.Random) -> GBeanV2Pair:
    """Recombine two `GBeanV2Pair` elites: swap `pack.gbean`/`mm.gbean` or splice their `.gbean v2` bytes."""
    same_iface = (
        a.dtype == b.dtype and a.scale_mode == b.scale_mode
        and a.fold_k == b.fold_k and a.k_selector == b.k_selector
    )
    if same_iface and a.pack_gbean is not None and b.pack_gbean is not None:
        if rng.random() < 0.5:
            return replace(a, pack_gbean=b.pack_gbean, k_frac=b.k_frac, k_block=b.k_block, sample_rows=b.sample_rows)
        return replace(
            a,
            pack_gbean=crossover_gbean_v2(a.pack_gbean, b.pack_gbean, rng),
            mm_gbean=crossover_gbean_v2(a.mm_gbean, b.mm_gbean, rng),
        )
    if a.dtype == b.dtype and a.scale_mode == b.scale_mode:
        return replace(a, mm_gbean=crossover_gbean_v2(a.mm_gbean, b.mm_gbean, rng))
    return a


# ============================================================================
# 3. Compiler & Concurrent-Stream Executor for `GBeanV2Pair` (and single `GBeanFile`)
# ============================================================================

_COMPILE_LOCK = threading.Lock()


def _validate_gbean_safety(prog: Any) -> bool:
    """Static complexity & hang guard for evolved `.gbean v2` programs.

    Returns `has_contract: bool` and raises `RuntimeError` if a byte-genome mutation
    created an `O(N^{rank+1})` over-nested `par` (e.g., `par m { par n { par p2 { contract } } }`),
    an unbounded `while_tile`, or a `for` loop multiplying a `contract`.
    """
    from bean_ast import ContractExpr, ContractSp24Expr, ForStmt, IfStmt, LetStmt, ParStmt, StoreStmt, WhileTileStmt

    max_out_rank = max((len(getattr(p, "shape", ())) for p in getattr(prog, "outputs", ())), default=2)
    max_par_depth = 0
    has_contract = False

    def _expr_has_contract(e: Any) -> bool:
        if e is None:
            return False
        if isinstance(e, (ContractExpr, ContractSp24Expr)):
            return True
        if isinstance(e, (list, tuple)):
            return any(_expr_has_contract(x) for x in e)
        d = getattr(e, "__dict__", None)
        if d:
            return any(_expr_has_contract(v) for v in d.values())
        return False

    def _walk(stmts: Sequence[Any], par_d: int, for_d: int) -> None:
        nonlocal max_par_depth, has_contract
        for s in stmts:
            if isinstance(s, WhileTileStmt):
                raise RuntimeError("Rejected unbounded while_tile mutant (GPU hang guard)")
            if isinstance(s, ParStmt):
                nd = par_d + 1
                if nd > max_par_depth:
                    max_par_depth = nd
                if nd > max_out_rank:
                    raise RuntimeError(f"Rejected over-nested par mutant (depth={nd} > out_rank={max_out_rank})")
                _walk(s.body, nd, for_d)
            elif isinstance(s, ForStmt):
                _walk(s.body, par_d, for_d + 1)
            elif isinstance(s, IfStmt):
                _walk(s.then_body, par_d, for_d)
                if getattr(s, "else_body", None):
                    _walk(s.else_body, par_d, for_d)
            elif isinstance(s, (LetStmt, StoreStmt)):
                if _expr_has_contract(s):
                    has_contract = True
                    if for_d > 0:
                        raise RuntimeError("Rejected for-over-contract O(N^4) mutant")

    _walk(prog.body, 0, 0)
    return has_contract


def _compile_single_gbean(
    gf: GBeanFile,
    *,
    require_zero_spill: bool = False,
    max_regs_per_thread: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
) -> Any:
    prog = gf.program
    has_contract = _validate_gbean_safety(prog)
    src = format_bean(prog)
    sc = cached_derive_schedule_schema(prog, "cuda")
    qv = gf.schedules.get("cuda")
    sched_ov = dict(sc.unpack(qv)) if (qv is not None and len(qv) == len(sc.knobs)) else None
    key = hashlib.sha256(
        f"{src}\n##Q##\n{json.dumps(sched_ov or {}, sort_keys=True)}\n{int(require_zero_spill)}".encode("utf-8")
    ).hexdigest()[:24]
    with _COMPILE_LOCK:
        kern = _COMPILE_CACHE.get(key)
    if kern is None:
        p = _work_dir() / f"{gf.name}_{key}.bean"
        with _COMPILE_LOCK:
            if not p.exists():
                tmp_p = p.with_suffix(f".{threading.get_ident()}.tmp")
                tmp_p.write_text(src, encoding="utf-8")
                tmp_p.replace(p)
        kern = compile_kernel(
            p, dtype="native", fp_contract="fast_math",
            require_zero_spill=require_zero_spill,
            schedule_overrides=sched_ov,
        )
        with _COMPILE_LOCK:
            _COMPILE_CACHE[key] = kern
    if has_contract and any(str(g).replace(" ", "") in ("M*N", "N*M") for g in getattr(kern, "grid_expr", ())):
        raise RuntimeError(f"Rejected untiled M*N-grid contract kernel ({kern.grid_expr})")
    if max_regs_per_thread is not None and int(getattr(kern, "regs", 0)) > int(max_regs_per_thread):
        raise RuntimeError(f"Register cap exceeded ({kern.regs} > {max_regs_per_thread})")
    if max_smem_bytes is not None and int(getattr(kern, "smem_bytes", 0)) > int(max_smem_bytes):
        raise RuntimeError(f"SMEM cap exceeded ({kern.smem_bytes} > {max_smem_bytes})")
    return kern


def _gpu_tensor_scale(X: torch.Tensor, qmax: float) -> torch.Tensor:
    with torch.no_grad():
        return (X.detach().abs().amax().to(torch.float32) / float(qmax)).clamp(min=1e-6).view(1)


_SP24_PACK_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _get_sp24_pack_kernels(dtype: str) -> Tuple[Any, Any]:
    """Cached 2-stage compact 100% pure-Bean 2:4 compressor (`0.093 ms` on 4096^2, `0 B` spill, 100% bit-exact meta)."""
    with _COMPILE_LOCK:
        got = _SP24_PACK_CACHE.get(dtype)
    if got is not None:
        return got
    qmax = 448.0 if dtype == "f8e4m3" else (127.0 if dtype == "i8" else 0.0)
    is_8b = dtype in ("f8e4m3", "i8")
    sig_s = ", Scale: f32[1]" if is_8b else ""
    inv_l = "    let inv_sc = 1.0 / Scale[0]" if is_8b else "    let _d = 0"
    q_lo = f"{dtype}(clamp(vlo * inv_sc, -{qmax:.1f}, {qmax:.1f}))" if is_8b else "bf16(vlo)"
    q_hi = f"{dtype}(clamp(vhi * inv_sc, -{qmax:.1f}, {qmax:.1f}))" if is_8b else "bf16(vhi)"
    src_a = f"""bean evo_pk24a_{dtype}(X: bf16[M, K]{sig_s}) -> (Nz: {dtype}[M, KH], Nib: u8[M, KG]) {{
  par m in 0..M {{
{inv_l}
    par g in 0..KG {{
      let x0 = f32(X[m, clamp_idx(g * 4, K)])
      let x1 = f32(X[m, clamp_idx(g * 4 + 1, K)])
      let x2 = f32(X[m, clamp_idx(g * 4 + 2, K)])
      let x3 = f32(X[m, clamp_idx(g * 4 + 3, K)])
      let a0 = abs(x0)
      let a1 = abs(x1)
      let a2 = abs(x2)
      let a3 = abs(x3)
      let p0a = mask(a1 > a0, 1, 0)
      let b0a = max(a0, a1)
      let p0b = mask(a2 > b0a, 2, p0a)
      let b0b = max(b0a, a2)
      let p0 = mask(a3 > b0b, 3, p0b)
      let u0 = mask(p0 == 0, -1.0, a0)
      let u1 = mask(p0 == 1, -1.0, a1)
      let u2 = mask(p0 == 2, -1.0, a2)
      let u3 = mask(p0 == 3, -1.0, a3)
      let p1a = mask(u1 > u0, 1, 0)
      let c0a = max(u0, u1)
      let p1b = mask(u2 > c0a, 2, p1a)
      let c0b = max(c0a, u2)
      let p1 = mask(u3 > c0b, 3, p1b)
      let lo = min(p0, p1)
      let hi = max(p0, p1)
      let vlo = mask(lo == 0, x0, mask(lo == 1, x1, x2))
      let vhi = mask(hi == 1, x1, mask(hi == 2, x2, x3))
      Nz[m, clamp_idx(g * 2, KH)] := {q_lo}
      Nz[m, clamp_idx(g * 2 + 1, KH)] := {q_hi}
      Nib[m, g] := u8(lo + hi * 4)
    }}
  }}
}}"""
    src_b = """bean evo_pk24b_meta(Nib: u8[M, KG]) -> (Meta: u32[M, KM]) {
  par m in 0..M {
    par g in 0..KM {
      let n0 = u32(Nib[m, clamp_idx(g * 8, KG)])
      let n1 = shl(u32(Nib[m, clamp_idx(g * 8 + 1, KG)]), u32(4))
      let n2 = shl(u32(Nib[m, clamp_idx(g * 8 + 2, KG)]), u32(8))
      let n3 = shl(u32(Nib[m, clamp_idx(g * 8 + 3, KG)]), u32(12))
      let n4 = shl(u32(Nib[m, clamp_idx(g * 8 + 4, KG)]), u32(16))
      let n5 = shl(u32(Nib[m, clamp_idx(g * 8 + 5, KG)]), u32(20))
      let n6 = shl(u32(Nib[m, clamp_idx(g * 8 + 6, KG)]), u32(24))
      let n7 = shl(u32(Nib[m, clamp_idx(g * 8 + 7, KG)]), u32(28))
      Meta[m, g] := bit_or(bit_or(bit_or(n0, n1), bit_or(n2, n3)), bit_or(bit_or(n4, n5), bit_or(n6, n7)))
    }
  }
}"""
    ka = _compile_single_gbean(_encode_gbean_v2(src_a, prefer_fast_tc=False))
    kb = _compile_single_gbean(_encode_gbean_v2(src_b, prefer_fast_tc=False))
    with _COMPILE_LOCK:
        _SP24_PACK_CACHE[dtype] = (ka, kb)
    return ka, kb


@dataclass
class CompiledGBeanV2Pair:
    pair: GBeanV2Pair
    score_kernel: Optional[Any]
    pack_kernel: Optional[Any]
    mm_kernel: Any
    aux_stream: Optional[torch.cuda.Stream] = None

    def __call__(self, A: torch.Tensor, B: torch.Tensor, step: int = 0) -> torch.Tensor:
        M, K = int(A.shape[0]), int(A.shape[1])
        N = int(B.shape[0])
        dev = A.device
        main_s = torch.cuda.current_stream(dev)
        C = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        pr = self.pair

        # Fast path A: Bean 0.5.2 native 2:4 Structured-Sparse `contract_sp24` (pure-Bean 2:4 pack + mma.sp!)
        if pr.k_selector == "sp24":
            if K % 32 != 0:
                raise RuntimeError(f"sp24 requires K % 32 == 0, got K={K}")
            ka, kb = _get_sp24_pack_kernels(pr.dtype)
            tdt = _TORCH_DTYPE[pr.dtype]
            KH, KG, KM = K // 2, K // 4, K // 32
            A_nz = torch.empty((M, KH), device=dev, dtype=tdt)
            A_nib = torch.empty((M, KG), device=dev, dtype=torch.uint8)
            A_meta = torch.empty((M, KM), device=dev, dtype=torch.int32)
            is_8b = pr.dtype in ("f8e4m3", "i8")
            SA = SB = None
            if is_8b:
                qmax = 448.0 if pr.dtype == "f8e4m3" else 127.0
                SA = _gpu_tensor_scale(A, qmax)
                SB = _gpu_tensor_scale(B, qmax)
                Bq = torch.empty((N, K), device=dev, dtype=tdt)
            else:
                Bq = B

            if pr.concurrent_pack and is_8b and self.pack_kernel is not None:
                if self.aux_stream is None:
                    self.aux_stream = torch.cuda.Stream(device=dev)
                aux_s = self.aux_stream
                ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()
                ev_fork.record(main_s)
                aux_s.wait_event(ev_fork)
            else:
                aux_s = main_s
                ev_join = None

            da = {"M": M, "K": K, "KH": KH, "KG": KG}
            dva = tuple(int(da[d]) for d in ka.dim_names)
            gra = tuple(int(f(*dva)) for f in ka._grid_fns)
            if is_8b:
                assert SA is not None
                rc_a = ka._fn(A.data_ptr(), SA.data_ptr(), A_nz.data_ptr(), A_nib.data_ptr(), *dva, *gra, main_s.cuda_stream)
            else:
                rc_a = ka._fn(A.data_ptr(), A_nz.data_ptr(), A_nib.data_ptr(), *dva, *gra, main_s.cuda_stream)
            if rc_a != 0:
                raise RuntimeError(f"sp24 packA failed rc={rc_a}")
            db = {"M": M, "KG": KG, "KM": KM}
            dvb = tuple(int(db[d]) for d in kb.dim_names)
            grb = tuple(int(f(*dvb)) for f in kb._grid_fns)
            rc_b = kb._fn(A_nib.data_ptr(), A_meta.data_ptr(), *dvb, *grb, main_s.cuda_stream)
            if rc_b != 0:
                raise RuntimeError(f"sp24 meta failed rc={rc_b}")

            if is_8b and self.pack_kernel is not None:
                assert SB is not None
                dp = {"M": N, "K": K, "KE": K}
                dvp = tuple(int(dp[d]) for d in self.pack_kernel.dim_names)
                grp = tuple(int(f(*dvp)) for f in self.pack_kernel._grid_fns)
                rc_p = self.pack_kernel._fn(B.data_ptr(), SB.data_ptr(), Bq.data_ptr(), *dvp, *grp, aux_s.cuda_stream)
                if rc_p != 0:
                    raise RuntimeError(f"sp24 packB failed rc={rc_p}")
                if ev_join is not None:
                    ev_join.record(aux_s)
                    main_s.wait_event(ev_join)

            dims_m = {"M": M, "N": N, "K": K, "KH": KH, "KM": KM}
            dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
            gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
            if is_8b:
                assert SA is not None and SB is not None
                mm_ptrs = (A_nz.data_ptr(), A_meta.data_ptr(), Bq.data_ptr(), SA.data_ptr(), SB.data_ptr(), 1.0, C.data_ptr())
            else:
                mm_ptrs = (A_nz.data_ptr(), A_meta.data_ptr(), Bq.data_ptr(), 1.0, C.data_ptr())
            rc_m = self.mm_kernel._fn(*mm_ptrs, *dv_m, *gr_m, main_s.cuda_stream)
            if rc_m != 0:
                raise RuntimeError(f"sp24 mm failed rc={rc_m}")
            return C

        # Fast path B: Bean 0.5.2 native Mixed-Dtype Multi-Contract (`i8`/`f8` main + `bf16` residual in ONE kernel!)
        if pr.k_selector == "mixed_mc":
            R = min(64, max(32, ((K // 8) // 32) * 32))
            KM = K - R
            if KM < 32 or self.pack_kernel is None:
                raise RuntimeError(f"mixed_mc requires K >= 96, got K={K}")
            tdt = _TORCH_DTYPE[pr.dtype]
            qmax = 448.0 if pr.dtype == "f8e4m3" else 127.0
            A_main = A[:, :KM].contiguous()
            B_main = B[:, :KM].contiguous()
            A_hi = A[:, KM:].contiguous()
            B_hi = B[:, KM:].contiguous()
            SA = _gpu_tensor_scale(A_main, qmax)
            SB = _gpu_tensor_scale(B_main, qmax)
            Aq = torch.empty((M, KM), device=dev, dtype=tdt)
            Bq = torch.empty((N, KM), device=dev, dtype=tdt)
            dp_a = {"M": M, "K": KM, "KE": KM}
            dp_b = {"M": N, "K": KM, "KE": KM}
            dva = tuple(int(dp_a[d]) for d in self.pack_kernel.dim_names)
            gra = tuple(int(f(*dva)) for f in self.pack_kernel._grid_fns)
            dvb = tuple(int(dp_b[d]) for d in self.pack_kernel.dim_names)
            grb = tuple(int(f(*dvb)) for f in self.pack_kernel._grid_fns)
            self.pack_kernel._fn(A_main.data_ptr(), SA.data_ptr(), Aq.data_ptr(), *dva, *gra, main_s.cuda_stream)
            self.pack_kernel._fn(B_main.data_ptr(), SB.data_ptr(), Bq.data_ptr(), *dvb, *grb, main_s.cuda_stream)
            dims_m = {"M": M, "N": N, "KM": KM, "R": R}
            dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
            gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
            rc_m = self.mm_kernel._fn(
                Aq.data_ptr(), Bq.data_ptr(), A_hi.data_ptr(), B_hi.data_ptr(),
                SA.data_ptr(), SB.data_ptr(), 1.0, C.data_ptr(), *dv_m, *gr_m, main_s.cuda_stream,
            )
            if rc_m != 0:
                raise RuntimeError(f"mixed_mc mm failed rc={rc_m}")
            return C

        if self.pack_kernel is None:
            dims = {"M": M, "N": N, "K": K}
            dv = tuple(int(dims[d]) for d in self.mm_kernel.dim_names)
            gr = tuple(int(f(*dv)) for f in self.mm_kernel._grid_fns)
            rc = self.mm_kernel._fn(A.data_ptr(), B.data_ptr(), C.data_ptr(), *dv, *gr, main_s.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"mm kernel failed rc={rc}")
            return C

        idx_k: Optional[torch.Tensor] = None
        if pr.fold_k > 1:
            KE = max(32, ((K // pr.fold_k) // 32) * 32)
            out_scale = float(K) / float(max(1, pr.fold_k * KE))
        elif pr.k_selector == "energy" and self.score_kernel is not None:
            KE = max(32, min(K, int(round(K * pr.k_frac / 32.0)) * 32))
            S = max(8, min(pr.sample_rows, M, N))
            sm = _get_samp_idx(M, S, dev)
            sn = _get_samp_idx(N, S, dev)
            scores = torch.empty((K,), device=dev, dtype=torch.float32)
            dims_s = {"M": M, "N": N, "K": K, "S": S}
            dv_s = tuple(int(dims_s[d]) for d in self.score_kernel.dim_names)
            gr_s = tuple(int(f(*dv_s)) for f in self.score_kernel._grid_fns)
            rc_s = self.score_kernel._fn(A.data_ptr(), B.data_ptr(), sm.data_ptr(), sn.data_ptr(), scores.data_ptr(), *dv_s, *gr_s, main_s.cuda_stream)
            if rc_s != 0:
                raise RuntimeError(f"score kernel failed rc={rc_s}")
            blk = max(1, min(pr.k_block, KE))
            if blk > 1 and K % blk == 0 and KE % blk == 0:
                b_sc = scores.view(K // blk, blk).sum(dim=1)
                top_b = torch.topk(b_sc, k=KE // blk, sorted=False).indices.to(torch.int32)
                offs = torch.arange(blk, device=dev, dtype=torch.int32)
                idx_k = (top_b.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).contiguous()
            else:
                idx_k = torch.topk(scores, k=KE, sorted=False).indices.to(torch.int32).contiguous()
            # Top-energy channels already capture the bulk of norm -> scale = 1.0 (uninflated!)
            out_scale = 1.0
        else:
            KE = max(32, min(K, int(round(K * pr.k_frac / 32.0)) * 32))
            out_scale = float(K) / float(max(1, KE))

        tdt = _TORCH_DTYPE[pr.dtype]
        Aq = torch.empty((M, KE), device=dev, dtype=tdt)
        Bq = torch.empty((N, KE), device=dev, dtype=tdt)
        signs = _get_signs(K, step, dev) if pr.fold_k > 1 else None

        qmax = 448.0 if pr.dtype == "f8e4m3" else (57344.0 if pr.dtype == "f8e5m2" else 127.0)
        fold_scale_est = math.sqrt(float(pr.fold_k)) if pr.fold_k > 1 else 1.0
        SA = SB = None
        if pr.scale_mode == "tensor":
            SA = _gpu_tensor_scale(A, qmax / fold_scale_est)
            SB = _gpu_tensor_scale(B, qmax / fold_scale_est)
        elif pr.scale_mode == "row":
            SA = torch.empty((M,), device=dev, dtype=torch.float32)
            SB = torch.empty((N,), device=dev, dtype=torch.float32)

        if pr.concurrent_pack:
            if self.aux_stream is None:
                self.aux_stream = torch.cuda.Stream(device=dev)
            aux_s = self.aux_stream
            ev_fork, ev_join = torch.cuda.Event(), torch.cuda.Event()
            ev_fork.record(main_s)
            aux_s.wait_event(ev_fork)
        else:
            aux_s = main_s
            ev_join = None

        def _launch_pack(X: torch.Tensor, Q: torch.Tensor, S: Optional[torch.Tensor], rows: int, stream_obj: torch.cuda.Stream) -> None:
            ptrs: List[Any] = [X.data_ptr()]
            if idx_k is not None:
                ptrs.append(idx_k.data_ptr())
            elif signs is not None:
                ptrs.append(signs.data_ptr())
            if pr.scale_mode == "tensor":
                assert S is not None
                ptrs.append(S.data_ptr())
            ptrs.append(Q.data_ptr())
            if pr.scale_mode == "row":
                assert S is not None
                ptrs.append(S.data_ptr())
            dims_p = {"M": rows, "K": K, "KE": KE}
            dv = tuple(int(dims_p[d]) for d in self.pack_kernel.dim_names)
            gr = tuple(int(f(*dv)) for f in self.pack_kernel._grid_fns)
            rc = self.pack_kernel._fn(*ptrs, *dv, *gr, stream_obj.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"pack kernel failed rc={rc}")

        _launch_pack(A, Aq, SA, M, main_s)
        _launch_pack(B, Bq, SB, N, aux_s)
        if pr.concurrent_pack:
            ev_join.record(aux_s)
            main_s.wait_event(ev_join)

        mm_ptrs: List[Any] = [Aq.data_ptr(), Bq.data_ptr()]
        if pr.scale_mode in ("tensor", "row"):
            assert SA is not None and SB is not None
            mm_ptrs.extend([SA.data_ptr(), SB.data_ptr()])
        mm_ptrs.extend([float(out_scale), C.data_ptr()])
        dims_m = {"M": M, "N": N, "KE": KE, "K": KE}
        dv_m = tuple(int(dims_m[d]) for d in self.mm_kernel.dim_names)
        gr_m = tuple(int(f(*dv_m)) for f in self.mm_kernel._grid_fns)
        rc_m = self.mm_kernel._fn(*mm_ptrs, *dv_m, *gr_m, main_s.cuda_stream)
        if rc_m != 0:
            raise RuntimeError(f"mm kernel failed rc={rc_m}")
        return C


def compile_gbean_v2_pair(
    pair: GBeanV2Pair,
    *,
    require_zero_spill: bool = False,
    max_regs_per_thread: Optional[int] = None,
    max_smem_bytes: Optional[int] = None,
) -> CompiledGBeanV2Pair:
    rkw = dict(require_zero_spill=require_zero_spill, max_regs_per_thread=max_regs_per_thread, max_smem_bytes=max_smem_bytes)
    sc_k = _compile_single_gbean(pair.score_gbean, **rkw) if pair.score_gbean is not None else None
    pk_k = _compile_single_gbean(pair.pack_gbean, **rkw) if pair.pack_gbean is not None else None
    mm_k = _compile_single_gbean(pair.mm_gbean, **rkw)
    return CompiledGBeanV2Pair(pair=pair, score_kernel=sc_k, pack_kernel=pk_k, mm_kernel=mm_k)


def compile_gbean_v2(gf: GBeanFile, *, require_zero_spill: bool = False) -> CompiledGBeanV2Pair:
    """Compile a single standalone `GBeanFile` via the same unified runner."""
    pair = GBeanV2Pair(dtype="bf16", k_frac=1.0, scale_mode="none", fold_k=1, pack_gbean=None, mm_gbean=gf)
    return compile_gbean_v2_pair(pair, require_zero_spill=require_zero_spill)


def format_gbean_v2_spec(gf_or_pair: Any) -> str:
    if isinstance(gf_or_pair, GBeanV2Pair):
        return gf_or_pair.format_full_spec()
    return "\n".join([
        "======================================================================",
        f"NATIVE .gbean v2 GENOME: {gf_or_pair.name} (fp={gbean_v2_fingerprint(gf_or_pair)}, {gbean_v2_summary(gf_or_pair)})",
        "======================================================================",
        format_gbean_file(gf_or_pair).rstrip(),
        "\n--- Expanded .bean AST ---",
        format_bean(gf_or_pair.program).rstrip(),
    ])


# ============================================================================
# 4. Co-Evolution Pareto + Accuracy-Budget Loop
# ============================================================================

def _seed_pairs(*, full_isa: bool = False) -> List[GBeanV2Pair]:
    """Minimal clean starting pairs across dense, 2:4 sp24, mixed multi-contract, top-energy K-sparsity, and K-folding."""
    return [
        make_gbean_v2_pair("bf16", k_frac=1.0, full_isa=full_isa),
        make_gbean_v2_pair("i8", k_frac=1.0, scale_mode="row", full_isa=full_isa),
        make_gbean_v2_pair("f8e4m3", k_frac=1.0, scale_mode="row", full_isa=full_isa),
        make_gbean_v2_pair("i8", k_selector="sp24", full_isa=full_isa),
        make_gbean_v2_pair("f8e4m3", k_selector="sp24", full_isa=full_isa),
        make_gbean_v2_pair("bf16", k_selector="sp24", full_isa=full_isa),
        make_gbean_v2_pair("i8", k_selector="mixed_mc", full_isa=full_isa),
        make_gbean_v2_pair("i8", k_frac=0.5, scale_mode="row", k_selector="energy", k_block=16, sample_rows=16, full_isa=full_isa),
        make_gbean_v2_pair("i8", k_frac=0.25, scale_mode="row", k_selector="energy", k_block=16, sample_rows=16, full_isa=full_isa),
        make_gbean_v2_pair("f8e4m3", k_frac=0.5, scale_mode="row", k_selector="energy", k_block=16, sample_rows=16, full_isa=full_isa),
        make_gbean_v2_pair("i8", fold_k=2, scale_mode="row", full_isa=full_isa),
        make_gbean_v2_pair("f8e4m3", fold_k=2, scale_mode="row", full_isa=full_isa),
    ]


def _pair_mechanism(pr: GBeanV2Pair) -> str:
    if pr.k_selector in ("sp24", "mixed_mc"):
        sp_tag = pr.k_selector
    else:
        sp_tag = f"fold{pr.fold_k}" if pr.fold_k > 1 else ("dense" if pr.k_frac >= 0.999 else pr.k_selector)
    return f"{pr.dtype}_{sp_tag}_{pr.scale_mode}"


def _pad_qvec(gf: Optional[GBeanFile], width: int = 12) -> List[float]:
    if gf is None:
        return [0.0] * width
    qv = gf.schedules.get("cuda") or ()
    out = [float(qv[i]) if i < len(qv) else 0.0 for i in range(width)]
    return out


def gbean_bytecode_features(gf: Optional[GBeanFile], *, hist_bins: int = 12) -> List[float]:
    """Fixed-length numeric feature summary of a `.gbean v2` bytecode stream & constant pools."""
    if gf is None:
        return [0.0] * (5 + hist_bins)
    code = getattr(gf, "code", b"") or b""
    cp = list(getattr(gf, "const_pool", ()) or ())
    icp = list(getattr(gf, "int_const_pool", ()) or ())
    abs_cp = [abs(float(x)) for x in cp if math.isfinite(float(x))]
    mean_c = (sum(abs_cp) / len(abs_cp)) if abs_cp else 0.0
    max_c = max(abs_cp) if abs_cp else 0.0
    hist = [0.0] * hist_bins
    for b in code:
        hist[int(b) % hist_bins] += 1.0
    inv_len = 1.0 / max(1.0, float(len(code)))
    hist = [h * inv_len for h in hist]
    return [
        float(len(code)),
        float(len(cp)),
        float(len(icp)),
        math.log1p(mean_c),
        math.log1p(max_c),
    ] + hist


def _pair_features(pr: GBeanV2Pair) -> List[float]:
    dts = ("bf16", "f16", "i8", "f8e4m3", "f8e5m2")
    dt_oh = [1.0 if pr.dtype == d else 0.0 for d in dts]
    sm_oh = [1.0 if pr.scale_mode == s else 0.0 for s in ("none", "tensor", "row")]
    sel_oh = [1.0 if pr.k_selector == s else 0.0 for s in ("slice", "energy", "sp24", "mixed_mc")]
    return (
        dt_oh
        + sm_oh
        + sel_oh
        + [
            float(pr.k_frac),
            float(pr.fold_k),
            float(pr.k_block),
            float(pr.sample_rows),
            1.0 if pr.concurrent_pack else 0.0,
        ]
        + _pad_qvec(pr.mm_gbean, 12)
        + gbean_bytecode_features(pr.mm_gbean)
    )


def _mutate_pair_schedule_only(
    pr: GBeanV2Pair,
    rng: random.Random,
    *,
    allowed_cores: Optional[Sequence[str]] = None,
) -> GBeanV2Pair:
    m_kw = dict(allowed_cores=allowed_cores, allow_bytecode_mutation=False, allow_const_mutation=False)
    if pr.pack_gbean is not None and rng.random() < 0.30:
        return replace(pr, pack_gbean=mutate_gbean_v2(pr.pack_gbean, rng, **m_kw))
    return replace(pr, mm_gbean=mutate_gbean_v2(pr.mm_gbean, rng, **m_kw))


def run_free_rein_evolution(
    *,
    budget: int = 64,
    time_budget_s: Optional[float] = None,
    max_error: Optional[float] = None,
    min_cosine: Optional[float] = None,
    full_isa: bool = False,
    constraints: Any = None,
    optimizer: Any = None,
    compile_workers: int = 4,
    shapes: Sequence[Tuple[str, int, int, int]] = DEFAULT_TRAINING_SHAPES,
    device: str = "cuda:0",
    seed: int = 20261223,
    require_zero_spill: bool = False,
    bench_iters: int = 10,
    out_json: Optional[Path] = None,
    export_v2_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Stage1ParetoResult:
    """Co-evolve `(score.gbean, pack.gbean, mm.gbean)` pure `.gbean v2` bundles on GPU.

    Stops when either `time_budget_s` wall-clock seconds elapse (if set) OR `budget` valid
    candidates are evaluated (when `time_budget_s` is None). Periodically checkpoints JSON +
    `.gbean v2` winners to disk every 20 evaluations.
    """
    t_start = time.perf_counter()
    dev = torch.device(device)
    cap_cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cap_cc[0]}{cap_cc[1]}"
    gpu_name = torch.cuda.get_device_name(dev)
    flush_buf = _make_l2_flush_buffer(dev, size_mb=80)

    report_p = out_json or (PORTFOLIOS_DIR / f"free_rein_v2_pair_stage1_{arch}.json")
    v2_dir = export_v2_dir or (PORTFOLIOS_DIR / f"free_rein_v2_pair_{arch}")

    norm_scales = (0.5, 1.0, 2.0)
    workloads: List[Dict[str, Any]] = []
    with torch.cuda.device(dev):
        for idx, (role, M, N, K) in enumerate(shapes):
            A, B = make_realistic_training_pair(M, N, K, role=role, seed=seed + idx, device=dev)
            sc_m = norm_scales[idx % len(norm_scales)]
            if sc_m != 1.0:
                A = (A.float() * sc_m).to(torch.bfloat16).contiguous()
            with torch.no_grad():
                ref_f32 = (A.float() @ B.float().t()).contiguous()
            cublas_ms = _bench_l2_flushed_ms(lambda A=A, B=B: torch.mm(A, B.t()), flush_buf, warmup=4, iters=max(12, bench_iters))
            workloads.append({"role": role, "shape": (M, N, K), "A": A, "B": B, "ref_f32": ref_f32, "cublas_ms": cublas_ms})

    def _is_feasible(r: Stage1CandidateRecord) -> bool:
        if max_error is not None and r.mean_rel_rmse > max_error:
            return False
        if min_cosine is not None and r.mean_cosine_sim < min_cosine:
            return False
        return True

    if verbose:
        cons = []
        if min_cosine is not None:
            cons.append(f"min_cosine>={min_cosine:.2f}")
        if max_error is not None:
            cons.append(f"max_error<={max_error:.2f}")
        if time_budget_s is not None:
            cons.append(f"time={time_budget_s:.0f}s")
        else:
            cons.append(f"budget={budget}")
        print(f"=== Co-Evolved `.gbean v2` Pair Evolution ({gpu_name}, {arch} | {', '.join(cons)}) ===", flush=True)
        print(f"  Contract: (A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) | ISA: {len(ALL_UNIVERSAL_OPS)} ops", flush=True)
        for wl in workloads:
            print(f"  Baseline cuBLAS BF16 [{wl['role']:10s}] {wl['shape']}: {wl['cublas_ms']:.4f} ms", flush=True)

    records: List[Stage1CandidateRecord] = []
    pair_by_fp: Dict[str, GBeanV2Pair] = {}
    n_failed = 0
    best_feasible: Optional[Stage1CandidateRecord] = None

    def _save_checkpoint() -> None:
        from cubeans.evolve.api import describe_evolution_boundaries
        pareto_now = compute_pareto_front(records)
        feas_now = [r for r in records if _is_feasible(r)]
        feas_now.sort(key=lambda r: -r.geomean_speedup)
        report_p.parent.mkdir(parents=True, exist_ok=True)
        report_p.write_text(
            json.dumps({
                "arch": arch, "gpu_name": gpu_name, "gbean_version": 2, "co_evolved_pair": True,
                "search_space_transparency": describe_evolution_boundaries(
                    "single_gemm_pair", full_isa=full_isa, max_error=max_error,
                    min_cosine=min_cosine, require_zero_spill=eff_zero_spill, constraints=constraints,
                ),
                "max_error": max_error, "min_cosine": min_cosine, "time_budget_s": time_budget_s,
                "shapes": [list(s) for s in shapes],
                "n_evaluated": len(records), "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "best_feasible": asdict(feas_now[0]) if feas_now else None,
                "top_feasible": [asdict(r) for r in feas_now[:15]],
                "pareto_front": [asdict(r) for r in pareto_now],
                "all_records": [asdict(r) for r in records],
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        v2_dir.mkdir(parents=True, exist_ok=True)
        to_export = (feas_now[:5] + pareto_now[:5])
        exported_fps: set[str] = set()
        for i, r in enumerate(to_export):
            if r.fingerprint in exported_fps:
                continue
            exported_fps.add(r.fingerprint)
            pr_obj = pair_by_fp.get(r.fingerprint)
            if pr_obj is not None:
                d_i = v2_dir / f"winner_{i:02d}_{r.fingerprint}"
                d_i.mkdir(parents=True, exist_ok=True)
                if pr_obj.score_gbean is not None:
                    (d_i / "score.gbean").write_text(format_gbean_file(pr_obj.score_gbean), encoding="utf-8")
                if pr_obj.pack_gbean is not None:
                    (d_i / "pack.gbean").write_text(format_gbean_file(pr_obj.pack_gbean), encoding="utf-8")
                (d_i / "mm.gbean").write_text(format_gbean_file(pr_obj.mm_gbean), encoding="utf-8")

    eff_zero_spill = bool(require_zero_spill or (getattr(constraints, "require_zero_spill", False) if constraints is not None else False))
    max_regs_c = getattr(constraints, "max_regs_per_thread", None) if constraints is not None else None
    max_smem_c = getattr(constraints, "max_smem_bytes", None) if constraints is not None else None
    ad_c = getattr(constraints, "allowed_dtypes", None) if constraints is not None else None
    ac_c = getattr(constraints, "allowed_cores", None) if constraints is not None else None
    asp_c = getattr(constraints, "allowed_sparsity", None) if constraints is not None else None
    allow_bc_c = bool(getattr(constraints, "allow_bytecode_mutation", True)) if constraints is not None else True
    allow_cm_c = bool(getattr(constraints, "allow_const_mutation", True)) if constraints is not None else True
    mut_c_kw = dict(
        full_isa=full_isa,
        allowed_dtypes=ad_c,
        allowed_cores=ac_c,
        allowed_sparsity=asp_c,
        allow_bytecode_mutation=allow_bc_c,
        allow_const_mutation=allow_cm_c,
    )

    def _eval_one(
        pr: GBeanV2Pair,
        tag: str,
        *,
        precompiled: Optional[Tuple[CompiledGBeanV2Pair, float]] = None,
    ) -> Optional[Stage1CandidateRecord]:
        nonlocal n_failed, best_feasible
        fp = pr.fingerprint()
        try:
            with torch.cuda.device(dev):
                if precompiled is not None:
                    prog, compile_s = precompiled
                else:
                    t0 = time.perf_counter()
                    prog = compile_gbean_v2_pair(
                        pr,
                        require_zero_spill=eff_zero_spill,
                        max_regs_per_thread=max_regs_c,
                        max_smem_bytes=max_smem_c,
                    )
                    compile_s = time.perf_counter() - t0
                per_shape = []
                for s_idx, wl in enumerate(workloads):
                    M, N, K = wl["shape"]
                    A, B, ref_f32, cublas_ms = wl["A"], wl["B"], wl["ref_f32"], wl["cublas_ms"]
                    with torch.no_grad():
                        out = prog(A, B, step=s_idx)
                        if out.dtype != torch.bfloat16 or tuple(out.shape) != (M, N):
                            raise RuntimeError(f"Bad output {out.dtype}{tuple(out.shape)}")
                        rel_rmse, cos = _error_metrics(out, ref_f32)
                        if not math.isfinite(rel_rmse):
                            raise RuntimeError("Non-finite output")
                    bms = _bench_l2_flushed_ms(lambda A=A, B=B, s_idx=s_idx: prog(A, B, step=s_idx), flush_buf, warmup=2, iters=bench_iters)
                    sp = cublas_ms / max(bms, 1e-6)
                    per_shape.append({
                        "role": wl["role"], "shape": [M, N, K],
                        "cublas_ms": round(cublas_ms, 4), "bean_ms": round(bms, 4),
                        "speedup": round(sp, 3), "rel_rmse": round(rel_rmse, 5),
                        "cosine_sim": round(cos, 5),
                        "effective_tflops": round((2.0 * M * N * K) / (max(bms, 1e-6) * 1e9), 2),
                    })
                geomean_sp = math.exp(sum(math.log(max(m["speedup"], 1e-6)) for m in per_shape) / len(per_shape))
                mean_err = sum(m["rel_rmse"] for m in per_shape) / len(per_shape)
                mean_cos = sum(m["cosine_sim"] for m in per_shape) / len(per_shape)
                mean_bms = sum(m["bean_ms"] for m in per_shape) / len(per_shape)
                mean_cms = sum(m["cublas_ms"] for m in per_shape) / len(per_shape)
                mean_tf = sum(m["effective_tflops"] for m in per_shape) / len(per_shape)
                rec = Stage1CandidateRecord(
                    fingerprint=fp, desc=pr.summary(), genome=pr.to_dict(),
                    geomean_speedup=round(geomean_sp, 3), mean_rel_rmse=round(mean_err, 5),
                    mean_cosine_sim=round(mean_cos, 5), mean_bean_ms=round(mean_bms, 4),
                    mean_cublas_ms=round(mean_cms, 4), ops_per_bf16_flop=0.0,
                    effective_tflops=round(mean_tf, 2), per_shape=per_shape,
                    compile_s=round(compile_s, 3), tag=tag,
                )
                records.append(rec)
                pair_by_fp[fp] = pr
                is_best_new = False
                if _is_feasible(rec) and (best_feasible is None or rec.geomean_speedup > best_feasible.geomean_speedup):
                    best_feasible = rec
                    is_best_new = True
                if verbose:
                    el = time.perf_counter() - t_start
                    prog_s = f"{el:5.0f}/{time_budget_s:.0f}s" if time_budget_s is not None else f"{len(records):2d}/{budget}"
                    flag = " ★NEW_BEST" if is_best_new else ("" if _is_feasible(rec) else " [x]")
                    print(
                        f"[{tag:4s} #{len(records):3d} {prog_s}] sp={rec.geomean_speedup:5.2f}x ({rec.mean_bean_ms:6.4f}ms) | "
                        f"cos={rec.mean_cosine_sim:6.4f} rmse={rec.mean_rel_rmse:6.4f} | {rec.desc}{flag}",
                        flush=True,
                    )
                if len(records) % 20 == 0:
                    _save_checkpoint()
                return rec
        except Exception as exc:
            n_failed += 1
            if verbose and n_failed <= 30:
                print(f"[FAIL {n_failed:2d}] {pr.summary()} -> {str(exc).splitlines()[0][:85]}", flush=True)
            return None

    def _keep_going() -> bool:
        if time_budget_s is not None:
            return (time.perf_counter() - t_start) < time_budget_s
        return len(records) < budget

    # Resume seamlessly from an existing checkpoint JSON if present and matching shapes!
    if report_p.exists() and time_budget_s is not None:
        try:
            prev = json.loads(report_p.read_text(encoding="utf-8"))
            if prev.get("shapes") == [list(s) for s in shapes] and prev.get("all_records"):
                for rd in prev["all_records"]:
                    rec = Stage1CandidateRecord(**rd)
                    pr_obj = GBeanV2Pair.from_dict(rec.genome)
                    records.append(rec)
                    pair_by_fp[rec.fingerprint] = pr_obj
                    if _is_feasible(rec) and (best_feasible is None or rec.geomean_speedup > best_feasible.geomean_speedup):
                        best_feasible = rec
                if verbose:
                    bf_s = f"{best_feasible.geomean_speedup:.2f}x (cos={best_feasible.mean_cosine_sim:.4f})" if best_feasible else "none"
                    print(f"  Resumed {len(records)} prior candidates from {report_p} (best feasible: {bf_s})", flush=True)
        except Exception:
            pass

    raw_seeds = _seed_pairs(full_isa=full_isa)
    if constraints is not None:
        sp_set = {s.lower() for s in asp_c} if asp_c else None

        def _pair_ok(p: GBeanV2Pair) -> bool:
            if ad_c and p.dtype not in ad_c:
                return False
            if sp_set is not None:
                if p.k_selector == "sp24":
                    return bool(sp_set & {"sp24", "2:4", "sparse_24", "mma_sp"})
                if p.k_selector == "mixed_mc":
                    return bool(sp_set & {"mixed_mc", "mixed", "multi_contract"})
                if p.k_frac >= 0.999 and p.fold_k == 1 and "dense" not in sp_set:
                    return False
                if p.k_selector == "energy" and not (sp_set & {"top_energy", "energy", "tope", "k_energy"}):
                    return False
                if p.fold_k > 1 and not (sp_set & {"fold", "k_fold", "countsketch"}):
                    return False
            return True

        seeds_eff = [
            (replace(p, mm_gbean=_enforce_gbean_cores(p.mm_gbean, ac_c)) if ac_c else p)
            for p in raw_seeds if _pair_ok(p)
        ]
        if not seeds_eff:
            dt0 = ad_c[0] if ad_c else "bf16"
            if sp_set is not None and (sp_set & {"sp24", "2:4", "sparse_24", "mma_sp"}):
                p0 = make_gbean_v2_pair(dt0, k_selector="sp24", full_isa=full_isa)
            elif sp_set is not None and (sp_set & {"mixed_mc", "mixed", "multi_contract"}):
                p0 = make_gbean_v2_pair(dt0, k_selector="mixed_mc", full_isa=full_isa)
            else:
                sm0 = "row" if dt0 in ("i8", "f8e4m3", "f8e5m2") else "none"
                kf0 = 0.5 if (sp_set is not None and "dense" not in sp_set) else 1.0
                sel0 = "energy" if kf0 < 0.999 else "slice"
                p0 = make_gbean_v2_pair(dt0, k_frac=kf0, scale_mode=sm0, k_selector=sel0, full_isa=full_isa)
            if ac_c:
                p0 = replace(p0, mm_gbean=_enforce_gbean_cores(p0.mm_gbean, ac_c))
            seeds_eff = [p0]
    else:
        seeds_eff = raw_seeds

    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

    space = EvolutionSpace(
        seeds=seeds_eff,
        fingerprint_fn=lambda p: p.fingerprint(),
        mutate_fn=lambda p, r: mutate_gbean_v2_pair(p, r, **mut_c_kw),
        crossover_fn=crossover_gbean_v2_pairs,
        schedule_mutate_fn=lambda p, r: _mutate_pair_schedule_only(p, r, allowed_cores=ac_c),
        mechanism_fn=_pair_mechanism,
        features_fn=_pair_features,
    )
    opt = resolve_optimizer(optimizer).bind(space, seed=seed)
    for rec in records:
        pr_r = pair_by_fp.get(rec.fingerprint)
        if pr_r is not None:
            opt.seed_existing(
                pr_r,
                CandidateOutcome(
                    fingerprint=rec.fingerprint,
                    fitness=float(rec.geomean_speedup),
                    error=float(rec.mean_rel_rmse),
                    cosine=float(rec.mean_cosine_sim),
                    feasible=_is_feasible(rec),
                    trainable=False,
                    mechanism=_pair_mechanism(pr_r),
                    payload=rec,
                ),
            )

    def _compile_task(cand: GBeanV2Pair) -> Tuple[Optional[CompiledGBeanV2Pair], float, Optional[Exception]]:
        try:
            t0 = time.perf_counter()
            prog = compile_gbean_v2_pair(
                cand,
                require_zero_spill=eff_zero_spill,
                max_regs_per_thread=max_regs_c,
                max_smem_bytes=max_smem_c,
            )
            return prog, time.perf_counter() - t0, None
        except Exception as exc:
            return None, 0.0, exc

    attempts = 0
    max_attempts = 50000 if time_budget_s is not None else budget * 12
    n_workers = max(1, int(compile_workers))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        while _keep_going() and attempts < max_attempts:
            rem = n_workers if time_budget_s is not None else max(1, min(n_workers, budget - len(records)))
            batch = opt.ask_batch(rem)
            if not batch:
                break
            attempts += len(batch)
            if len(batch) > 1 and n_workers > 1:
                comp_res = list(pool.map(lambda it: _compile_task(it[0]), batch))
            else:
                comp_res = [_compile_task(it[0]) for it in batch]

            for (cand, tag), (prog, c_s, c_err) in zip(batch, comp_res):
                if not _keep_going():
                    break
                if c_err is not None or prog is None:
                    n_failed += 1
                    if verbose and n_failed <= 30:
                        print(f"[FAIL {n_failed:2d}] {cand.summary()} -> {str(c_err).splitlines()[0][:85]}", flush=True)
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=cand.fingerprint(),
                            fitness=0.0, error=99.0, cosine=0.0, feasible=False,
                            mechanism=_pair_mechanism(cand), failed=True,
                        ),
                    )
                    continue
                rec = _eval_one(cand, tag.upper()[:4], precompiled=(prog, c_s))
                if rec is None:
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=cand.fingerprint(),
                            fitness=0.0, error=99.0, cosine=0.0, feasible=False,
                            mechanism=_pair_mechanism(cand), failed=True,
                        ),
                    )
                else:
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=rec.fingerprint,
                            fitness=float(rec.geomean_speedup),
                            error=float(rec.mean_rel_rmse),
                            cosine=float(rec.mean_cosine_sim),
                            feasible=_is_feasible(rec),
                            mechanism=_pair_mechanism(cand),
                            payload=rec,
                        ),
                    )

    _save_checkpoint()
    pareto = compute_pareto_front(records)
    feas_ranked = sorted([r for r in records if _is_feasible(r)], key=lambda r: -r.geomean_speedup)
    elapsed_s = time.perf_counter() - t_start

    if verbose:
        print(f"\n=== Co-Evolved `.gbean v2` Evolution Summary ({len(records)} evals, {n_failed} fails in {elapsed_s:.1f}s) ===")
        if min_cosine is not None or max_error is not None:
            print(f"--- TOP FEASIBLE KERNELS (cos>={min_cosine}, err<={max_error}): {len(feas_ranked)} found ---")
            for i, r in enumerate(feas_ranked[:10]):
                print(f"  #{i+1:2d} sp={r.geomean_speedup:5.2f}x ({r.effective_tflops:6.1f} eff-TF) | cos={r.mean_cosine_sim:6.4f} rmse={r.mean_rel_rmse:6.4f} | {r.desc}")
        print(f"--- FULL 2D PARETO FRONTIER ({len(pareto)} non-dominated) ---")
        for i, r in enumerate(pareto):
            mark = " ★" if _is_feasible(r) else ""
            print(f"  #{i+1:2d} sp={r.geomean_speedup:5.2f}x ({r.effective_tflops:6.1f} eff-TF) | cos={r.mean_cosine_sim:6.4f} rmse={r.mean_rel_rmse:6.4f} | {r.desc}{mark}")
        print(f"Saved JSON -> {report_p}")
        print(f"Exported standalone .gbean v2 bundles -> {v2_dir}")

    # Return feasible Pareto points first when a constraint is active so Stage 2 validates feasible winners!
    stage2_front = compute_pareto_front(feas_ranked) if (feas_ranked and (min_cosine is not None or max_error is not None)) else pareto
    return Stage1ParetoResult(
        arch=arch, gpu_name=gpu_name, shapes=list(shapes),
        n_evaluated=len(records), n_failed=n_failed, elapsed_s=round(elapsed_s, 2),
        pareto_front=stage2_front, all_records=records, report_path=str(report_p), export_dir=str(v2_dir),
    )


__all__ = [
    "ALL_BEAN_DTYPES",
    "ALL_UNIVERSAL_OPS",
    "CompiledGBeanV2Pair",
    "GBeanFile",
    "GBeanV2Pair",
    "compile_gbean_v2",
    "compile_gbean_v2_pair",
    "crossover_gbean_v2",
    "crossover_gbean_v2_pairs",
    "format_gbean_file",
    "format_gbean_v2_spec",
    "gbean_v2_fingerprint",
    "gbean_v2_summary",
    "make_gbean_v2_pair",
    "make_minimal_gbean_v2",
    "mutate_gbean_v2",
    "mutate_gbean_v2_pair",
    "parse_gbean_source",
    "run_free_rein_evolution",
]
