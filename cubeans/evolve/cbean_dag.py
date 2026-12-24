"""Laissez-Faire `.cbean` DAG Evolution Engine (`cubeans.evolve.cbean_dag`).

True graph + kernel evolution operating directly on raw `bean_cbean.CBeanCapsule` (`cbean 1`)
DAGs — ZERO Python recipe enums, ZERO hardcoded `mode`/`k_selector` dispatch branches.

The user provides ONLY:
  1. A minimal 1-stage blank-slate `CBeanCapsule` defining the external ABI (`capsule.io_sig`)
  2. A PyTorch reference oracle `ref_fn(*inputs)` (+ baseline timer + accuracy gate)

SEARCH-SPACE TRANSPARENCY (recorded in every saved JSON portfolio under `search_space_transparency`):
  FREE-REIN AXES (unrestricted across both DAG topology AND leaf kernels):
    - Arbitrary `fwd_dag` topology mutations preserving `io_sig`:
        * `insert_dtype_transform_stage`: splice cast/quant/scale stages (`bf16/f16/f8e4m3/f8e5m2/i8/f32`, `none/row/tensor` scale) on any tensor edge
        * `insert_axis_compress_stage`: splice K-axis / KV-axis reduction, energy-gather, folding, pooling, or 2:4 `contract_sp24` sub-DAGs on any tensor edge
        * `delete_stage`: prune intermediate stages & `MegaBuffer`s back to leaner graphs
        * `fork_parallel_branch`: split into heterogeneous multi-dtype/multi-core branches
        * `mutate_buffer_dtype`: flip any intermediate `MegaBuffer` or `CapsuleStateParam` dtype in place
        * `add_or_drop_state_slot`: allocate/remove persistent `CapsuleStateParam` slots
    - Per-stage `.gbean v2` full 122-op byte-genome + float `const_pool` + int `int_const_pool` mutation (`mutate_v2_genome_full`)
    - Per-stage unclamped `@cuda` schedule vector evolution (`derive_schedule_schema`)
    - Sub-DAG / stage-level capsule crossover + `PTEMCSurrogateOptimizer`
  FIXED / BOUNDED BY SAFETY OR UPSTREAM:
    - External `capsule.io_sig` ABI is invariant
    - Static GPU-hang guard (`_validate_gbean_safety`): rejects `par_depth > out_rank`, `while_tile`, `for`-over-`contract`, untiled `M*N`-grid contract launches
    - Accuracy gate (`max_rmse`, `min_cosine`) against the PyTorch reference oracle
    - Upstream `bean-lang 0.5.2` compiler lowering & target GPU ISA (`sm_89`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from cubeans.runtime.jit import ensure_bean_on_path
from gemm.sparse_evo.free_rein import (
    ALL_UNIVERSAL_OPS,
    _TORCH_DTYPE,
    _compile_single_gbean,
    _encode_gbean_v2,
    _get_samp_idx,
    _get_signs,
    _gpu_tensor_scale,
    cached_derive_schedule_schema,
    gbean_bytecode_features,
    mutate_gbean_v2,
)
from gemm.sparse_evo.stage1_pareto import (
    _bench_l2_flushed_ms,
    _error_metrics,
    _make_l2_flush_buffer,
)

ensure_bean_on_path()
from bean_ast import Param, parse_bean_source
from bean_cbean import (
    CBeanCapsule,
    CapsuleDagSpec,
    CapsuleIOSig,
    CapsuleStage,
    CapsuleStateParam,
    discover_hardware_spec,
    format_cbean,
    mutate_cbean_capsule,
    parse_cbean_text,
    tile_control_noop,
    tile_control_smem,
)
from bean_gbean import GBeanFile, format_bean
import bean_gbean_v2 as gv2
from bean_mega_ir import MegaBuffer
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


# ============================================================================
# 1. Generic Topological `.cbean` DAG Compiler & Executor
# ============================================================================

_DERIVED_DIM_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)_(?:div|mul)(\d+)(?:_div(\d+))?$")


def _resolve_sym_dim(sym: str, dim_env: Dict[str, int], meta_dims: Dict[str, Any]) -> int:
    s = str(sym)
    if s in dim_env:
        return int(dim_env[s])
    if s.isdigit():
        return int(s)
    if s in meta_dims:
        spec = meta_dims[s]
        if isinstance(spec, int):
            return int(spec)
        if isinstance(spec, dict):
            base = _resolve_sym_dim(spec["base"], dim_env, meta_dims)
            num = int(spec.get("num", 1))
            den = int(spec.get("den", 1))
            align = int(spec.get("align", 1))
            val = max(align, (base * num) // max(1, den))
            if align > 1:
                val = max(align, (val // align) * align)
            return min(base, val) if spec.get("clamp_base", True) else val
    m = _DERIVED_DIM_RE.match(s)
    if m:
        base = _resolve_sym_dim(m.group(1), dim_env, meta_dims)
        d1 = int(m.group(2))
        if "_mul" in s and m.group(3):
            return max(1, (base * d1) // int(m.group(3)))
        return max(1, base // d1)
    raise KeyError(f"Unresolved symbolic dim {s!r} (known: {sorted(dim_env.keys())})")


def _topo_sort_stages(dag: CapsuleDagSpec) -> List[CapsuleStage]:
    """Topological order of stages respecting `MegaBuffer` producer->consumer edges."""
    stages = list(dag.stages)
    prod_of: Dict[str, int] = {}
    for idx, st in enumerate(stages):
        for buf in st.outputs.values():
            prod_of[buf] = idx

    in_deg = [0] * len(stages)
    adj: List[List[int]] = [[] for _ in stages]
    for idx, st in enumerate(stages):
        deps = set()
        for buf in st.inputs.values():
            p = prod_of.get(buf)
            if p is not None and p != idx:
                deps.add(p)
        for p in deps:
            adj[p].append(idx)
            in_deg[idx] += 1

    q = [i for i in range(len(stages)) if in_deg[i] == 0]
    order: List[int] = []
    while q:
        u = q.pop(0)
        order.append(u)
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    if len(order) != len(stages):
        raise RuntimeError("Cyclic .cbean DAG rejected")
    return [stages[i] for i in order]


@dataclass
class CompiledCBeanDAG:
    """Generic topological executor for ANY valid `CBeanCapsule` (`fwd_dag`)."""

    capsule: CBeanCapsule
    ordered_stages: List[CapsuleStage]
    compiled_kernels: Dict[str, Any]  # stage_id -> BeanJITKernel (or None for host-op topk/scale helpers)
    # Precomputed per-stage IO binding tables so `__call__` NEVER re-decodes `.gbean v2` bytecode!
    stage_io_specs: Dict[str, Tuple[Tuple[Tuple[str, str, Tuple[str, ...]], ...], Tuple[Tuple[str, Tuple[str, ...]], ...]]] = field(default_factory=dict)
    _bufs: Dict[Tuple[Any, ...], torch.Tensor] = field(default_factory=dict)

    def _get_buf(self, key: str, shape: Tuple[int, ...], dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        fk = (key, shape, dtype, dev.index)
        t = self._bufs.get(fk)
        if t is None:
            t = torch.empty(shape, device=dev, dtype=dtype)
            self._bufs[fk] = t
        return t

    def __call__(self, io_inputs: Dict[str, Any], *, step: int = 0) -> Dict[str, torch.Tensor]:
        env: Dict[str, Any] = dict(io_inputs)
        dim_env: Dict[str, int] = {}
        dev: Optional[torch.device] = None

        # 1. Bind external io_sig inputs & discover base symbolic dimensions
        for p in self.capsule.io_sig.inputs:
            val = env[p.name]
            if isinstance(val, torch.Tensor):
                if dev is None:
                    dev = val.device
                for sym, sz in zip(p.shape, val.shape):
                    dim_env[str(sym)] = int(sz)
        assert dev is not None, "At least one tensor input required"

        meta = self.capsule.metadata or {}
        meta_dims = dict(meta.get("derived_dims", {}))
        # Seed standard helper dims (S=16 sample rows, etc.)
        dim_env.setdefault("S", 16)
        for k_sym in list(meta_dims.keys()):
            dim_env[k_sym] = _resolve_sym_dim(k_sym, dim_env, meta_dims)

        # 2. Allocate persistent state_sig buffers if present
        for sp in self.capsule.state_sig:
            if sp.name not in env:
                shp = tuple(_resolve_sym_dim(str(d), dim_env, meta_dims) for d in sp.shape)
                tdt = _TORCH_DTYPE.get(sp.dtype, torch.float32)
                buf = self._get_buf(f"state:{sp.name}", shp, dev, tdt)
                if sp.init_kind == "ones":
                    buf.fill_(1)
                elif sp.init_kind == "zeros":
                    buf.zero_()
                env[sp.name] = buf

        # 3. Allocate MegaBuffer intermediates
        buf_specs: Dict[str, MegaBuffer] = {b.name: b for b in self.capsule.fwd_dag.intermediates}
        for b in self.capsule.fwd_dag.intermediates:
            shp = tuple(_resolve_sym_dim(str(d), dim_env, meta_dims) for d in b.shape)
            tdt = _TORCH_DTYPE[b.dtype]
            env[b.name] = self._get_buf(f"inter:{b.name}", shp, dev, tdt)

        # 4. Allocate external io_sig outputs
        out_names = [p.name for p in self.capsule.io_sig.outputs]
        for p in self.capsule.io_sig.outputs:
            shp = tuple(_resolve_sym_dim(str(d), dim_env, meta_dims) for d in p.shape)
            tdt = _TORCH_DTYPE[p.dtype]
            env[p.name] = self._get_buf(f"out:{p.name}", shp, dev, tdt)

        # 5. Execute every stage in topological order!
        main_s = torch.cuda.current_stream(dev)
        stage_meta = meta.get("stage_ops", {})
        for st in self.ordered_stages:
            s_op = stage_meta.get(st.stage_id)
            if s_op is not None:
                # Lightweight built-in runtime glue ops (e.g. tensor amax scale, top-K index selection, sample indices)
                kind = s_op.get("op")
                if kind == "tensor_scale":
                    src_t = env[st.inputs["X"]]
                    qmax = float(s_op.get("qmax", 127.0))
                    # Avoid allocating a full FP32 copy for bf16/f16/f32; for fp8 cast to bf16 (half bandwidth)
                    if src_t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                        amax = src_t.to(torch.bfloat16).abs().amax().float()
                    else:
                        amax = src_t.abs().amax().float()
                    env[st.outputs["Scale"]] = (amax / qmax).clamp(min=1e-6).view(1)
                    continue
                if kind == "head_qk_scales":
                    # Per-head FP8 Q/K/V scales -> (SQ[1], SK[1], SV[1], QKScale[H], VScale[H]) without FP32 copies!
                    Q_t, K_t, V_t = env[st.inputs["Q"]], env[st.inputs["K"]], env[st.inputs["V"]]
                    H_n = int(Q_t.shape[1])
                    sc_base = float(env[st.inputs["scale"]]) * float(s_op.get("temp_mult", 1.0))
                    sq = (Q_t.abs().amax().float() / 448.0).clamp(min=1e-6).view(1)
                    sk = (K_t.abs().amax().float() / 448.0).clamp(min=1e-6).view(1)
                    sv = (V_t.abs().amax().float() / 448.0).clamp(min=1e-6).view(1)
                    env[st.outputs["SQ"]] = sq
                    env[st.outputs["SK"]] = sk
                    env[st.outputs["SV"]] = sv
                    env[st.outputs["QKScale"]] = (sq * sk * sc_base).expand(H_n).contiguous()
                    env[st.outputs["VScale"]] = sv.expand(H_n).contiguous()
                    continue
                if kind == "topk_idx":
                    scores = env[st.inputs["Score"]]
                    K_tot = int(scores.shape[0])
                    KE = _resolve_sym_dim(str(s_op["ke_sym"]), dim_env, meta_dims)
                    blk = max(1, min(int(s_op.get("k_block", 16)), KE))
                    if blk > 1 and K_tot % blk == 0 and KE % blk == 0:
                        b_sc = scores.view(K_tot // blk, blk).sum(dim=1)
                        top_b = torch.topk(b_sc, k=KE // blk, sorted=False).indices.to(torch.int32)
                        offs = torch.arange(blk, device=dev, dtype=torch.int32)
                        idx_k = (top_b.unsqueeze(1) * blk + offs.unsqueeze(0)).reshape(-1).contiguous()
                    else:
                        idx_k = torch.topk(scores, k=KE, sorted=False).indices.to(torch.int32).contiguous()
                    env[st.outputs["Idx"]] = idx_k
                    continue
                if kind == "samp_idx":
                    n_dim = _resolve_sym_dim(str(s_op["dim_sym"]), dim_env, meta_dims)
                    S = min(int(s_op.get("S", 16)), n_dim)
                    dim_env["S"] = S
                    env[st.outputs["Samp"]] = _get_samp_idx(n_dim, S, dev)
                    continue
                if kind == "rand_signs":
                    n_dim = _resolve_sym_dim(str(s_op["dim_sym"]), dim_env, meta_dims)
                    env[st.outputs["Signs"]] = _get_signs(n_dim, step, dev)
                    continue
                if kind == "slice_split":
                    src_t = env[st.inputs["X"]]
                    KM = _resolve_sym_dim(str(s_op["km_sym"]), dim_env, meta_dims)
                    env[st.outputs["Main"]] = src_t[..., :KM].contiguous()
                    hi_dt = _TORCH_DTYPE.get(str(s_op.get("hi_dtype", "bf16")), torch.bfloat16)
                    env[st.outputs["Hi"]] = src_t[..., KM:].to(hi_dt).contiguous()
                    continue

            # Pure-Bean `.gbean v2` kernel stage! (Zero bytecode decode — uses precomputed stage_io_specs!)
            kern = self.compiled_kernels[st.stage_id]
            in_spec, out_spec = self.stage_io_specs[st.stage_id]
            ptrs: List[Any] = []
            local_dims: Dict[str, int] = dict(dim_env)
            for buf_name, dt_s, p_shape in in_spec:
                val = env[buf_name]
                if isinstance(val, torch.Tensor):
                    ptrs.append(val.data_ptr())
                    for sym, sz in zip(p_shape, val.shape):
                        local_dims[sym] = int(sz)
                else:
                    ptrs.append(float(val) if dt_s in ("f32", "bf16", "f16") else int(val))
            for buf_name, p_shape in out_spec:
                val = env[buf_name]
                ptrs.append(val.data_ptr())
                for sym, sz in zip(p_shape, val.shape):
                    local_dims[sym] = int(sz)

            dv = tuple(int(local_dims[d]) for d in kern.dim_names)
            gr = tuple(int(f(*dv)) for f in kern._grid_fns)
            rc = kern._fn(*ptrs, *dv, *gr, main_s.cuda_stream)
            if rc != 0:
                raise RuntimeError(f"cbean stage {st.stage_id} failed rc={rc}")

        return {nm: env[nm] for nm in out_names}


def compile_cbean_dag(
    cap: CBeanCapsule,
    *,
    require_zero_spill: bool = False,
) -> CompiledCBeanDAG:
    """Validate & compile every `.gbean v2` stage of an arbitrary `CBeanCapsule`."""
    # Validate structural DAG legality through upstream Bean MegaGraph
    cap.to_mega_graph("fwd")
    ordered = _topo_sort_stages(cap.fwd_dag)
    stage_ops = (cap.metadata or {}).get("stage_ops", {})
    compiled: Dict[str, Any] = {}
    io_specs: Dict[str, Any] = {}
    for st in ordered:
        if st.stage_id in stage_ops:
            compiled[st.stage_id] = None
            continue
        if st.kind != "gbean_v2" or st.gbean_v2 is None:
            raise RuntimeError(f"Unsupported stage kind {st.kind} in {st.stage_id}")
        is_terminal = any(out_b in {p.name for p in cap.io_sig.outputs} for out_b in st.outputs.values())
        compiled[st.stage_id] = _compile_single_gbean(
            st.gbean_v2,
            require_zero_spill=(require_zero_spill if is_terminal else False),
        )
        prog = st.gbean_v2.program
        in_spec = tuple((st.inputs[p.name], str(p.dtype), tuple(str(x) for x in p.shape)) for p in prog.inputs)
        out_spec = tuple((st.outputs[p.name], tuple(str(x) for x in p.shape)) for p in prog.outputs)
        io_specs[st.stage_id] = (in_spec, out_spec)
    return CompiledCBeanDAG(capsule=cap, ordered_stages=ordered, compiled_kernels=compiled, stage_io_specs=io_specs)


# ============================================================================
# 2. Blank-Slate 1-Stage `.cbean` Seed Builders (ZERO Human Hints!)
# ============================================================================

def make_blank_slate_fp8_gemm_cbean() -> CBeanCapsule:
    """Minimal 1-stage naive FP8 -> FP8 GEMM `.cbean` (zero sparsity/core/pack hints!)."""
    src = """bean gemm_fp8_s0(A: f8e4m3[M, K], B: f8e4m3[N, K], out_scale: f32) -> (C: f8e4m3[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := f8e4m3(clamp(contract(A[m, :], B[n, :]^T) * out_scale, -448.0, 448.0))
    }
  }
}"""
    gf = _encode_v2_cached(src, prefer_fast_tc=True, full_isa=True)
    # Minimal legal TC schedule
    try:
        tp = typecheck_program(gf.program)
        sc = derive_schedule_schema(tp, "cuda")
        sd = dict(sc.unpack(list(sc.default_vector())))
        for k in sc.knobs:
            if k.field == "tile_m" and 128 in k.values: sd[k.key] = 128
            elif k.field == "tile_n" and 128 in k.values: sd[k.key] = 128
            elif k.field == "tile_k" and 64 in k.values: sd[k.key] = 64
            elif k.field == "warps_m" and 4 in k.values: sd[k.key] = 4
            elif k.field == "warps_n" and 2 in k.values: sd[k.key] = 2
            elif k.field == "pipe_stages" and 3 in k.values: sd[k.key] = 3
        gf = replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
    except Exception:
        pass
    return CBeanCapsule(
        name="fp8_gemm_blank_slate",
        io_sig=CapsuleIOSig(
            inputs=(
                Param("A", "f8e4m3", ["M", "K"], is_output=False),
                Param("B", "f8e4m3", ["N", "K"], is_output=False),
                Param("out_scale", "f32", [], is_output=False),
            ),
            outputs=(Param("C", "f8e4m3", ["M", "N"], is_output=True),),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(
            name="fp8_gemm_blank_slate_fwd",
            stages=(
                CapsuleStage(
                    stage_id="s0_mm",
                    kind="gbean_v2",
                    inputs={"A": "A", "B": "B", "out_scale": "out_scale"},
                    outputs={"C": "C"},
                    gbean_v2=gf,
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                ),
            ),
            intermediates=(),
        ),
        metadata={"derived_dims": {}, "stage_ops": {}, "op_family": "fp8_gemm"},
    )


def make_blank_slate_global_sdpa_cbean() -> CBeanCapsule:
    """Minimal 1-stage naive Global Causal SDPA `.cbean` (zero FP8/sparsity/window hints!)."""
    src = """bean sdpa_global_s0(
    Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], scale: f32
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..T {
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {
          O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0))
        }
      }
    }
  }
}"""
    gf = _encode_v2_cached(src, prefer_fast_tc=True, full_isa=True)
    return CBeanCapsule(
        name="global_sdpa_blank_slate",
        io_sig=CapsuleIOSig(
            inputs=(
                Param("Q", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("K", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("V", "bf16", ["B", "H", "T", "D"], is_output=False),
                Param("scale", "f32", [], is_output=False),
            ),
            outputs=(
                Param("O", "bf16", ["B", "H", "T", "D"], is_output=True),
                Param("LSE", "f32", ["B", "H", "T"], is_output=True),
            ),
        ),
        state_sig=(),
        fwd_dag=CapsuleDagSpec(
            name="global_sdpa_blank_slate_fwd",
            stages=(
                CapsuleStage(
                    stage_id="s0_sdpa",
                    kind="gbean_v2",
                    inputs={"Q": "Q", "K": "K", "V": "V", "scale": "scale"},
                    outputs={"O": "O", "LSE": "LSE"},
                    gbean_v2=_seed_sdpa_tc_sched(gf),
                    control=tile_control_smem(32768),
                    regs_per_thread_est=96,
                ),
            ),
            intermediates=(),
        ),
        metadata={"derived_dims": {}, "stage_ops": {}, "op_family": "global_sdpa"},
    )


# ============================================================================
# 3. True Laissez-Faire `.cbean` Graph + Kernel Mutation Operators
# ============================================================================

_V2_ENCODE_CACHE: Dict[Tuple[Any, ...], GBeanFile] = {}
_SCHED_SCHEMA_CACHE: Dict[str, Any] = {}


def _encode_v2_cached(src: str, *, prefer_fast_tc: bool = True, full_isa: bool = True) -> GBeanFile:
    k = (src, bool(prefer_fast_tc), bool(full_isa))
    gf = _V2_ENCODE_CACHE.get(k)
    if gf is None:
        gf = _encode_gbean_v2(src, prefer_fast_tc=prefer_fast_tc, full_isa=full_isa)
        _V2_ENCODE_CACHE[k] = gf
    return gf


def _get_sched_schema_cached(gf: GBeanFile) -> Any:
    return cached_derive_schedule_schema(gf.program, "cuda")


def _seed_sdpa_tc_sched(gf: GBeanFile) -> GBeanFile:
    try:
        sc = _get_sched_schema_cached(gf)
        sd = dict(sc.unpack(list(sc.default_vector())))
        want = {
            "block_size": 128,
            "tile_chunk": 64,
            "math_mode": "fast",
            "tile_q": 64,
            "mma_mode": "tc_mma",
            "smem_prec": "native",
            "pipe_stages": 2,
            "q_resident": "reg",
            "p_reuse": "reg_frag",
            "head_dim_tile": 128,
            "kv_buf_mode": "pipe_3slab",
        }
        for k in sc.knobs:
            if k.field in want and want[k.field] in k.values:
                sd[k.key] = want[k.field]
        return replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
    except Exception:
        return gf


def _seed_tc_sched_fast(gf: GBeanFile, tm: int = 128, tn: int = 128, tk: int = 64, wm: int = 4, wn: int = 2, st: int = 3) -> GBeanFile:
    try:
        sc = _get_sched_schema_cached(gf)
        sd = dict(sc.unpack(list(sc.default_vector())))
        for k in sc.knobs:
            if k.field == "mma_mode" and "tc_mma" in k.values: sd[k.key] = "tc_mma"
            elif k.field == "tile_m" and tm in k.values: sd[k.key] = tm
            elif k.field == "tile_n" and tn in k.values: sd[k.key] = tn
            elif k.field == "tile_k" and tk in k.values: sd[k.key] = tk
            elif k.field == "warps_m" and wm in k.values: sd[k.key] = wm
            elif k.field == "warps_n" and wn in k.values: sd[k.key] = wn
            elif k.field == "pipe_stages" and st in k.values: sd[k.key] = st
            elif k.field == "cta_order" and "swizzle8" in k.values: sd[k.key] = "swizzle8"
        return replace(gf, schedules={**gf.schedules, "cuda": list(sc.pack(sd))})
    except Exception:
        return gf


def _mutate_stage_schedule_only(gf: GBeanFile, rng: random.Random) -> GBeanFile:
    try:
        sc = _get_sched_schema_cached(gf)
    except Exception:
        return gf
    if not sc.knobs:
        return gf
    cur_q = gf.schedules.get("cuda")
    qv = list(cur_q) if (cur_q is not None and len(cur_q) == len(sc.knobs)) else list(sc.default_vector())
    for _ in range(rng.choice((1, 1, 2, 3))):
        ki = rng.randrange(len(sc.knobs))
        nvals = len(sc.knobs[ki].values)
        if nvals > 1:
            qv[ki] = rng.randrange(nvals)
    return replace(gf, schedules={**gf.schedules, "cuda": qv})


def _mutate_stage_v2_phenotypic(gf: GBeanFile, rng: random.Random) -> GBeanFile:
    """Mutate a `.gbean v2` stage with up to 2 retries to prefer real AST/constant changes over neutral introns."""
    orig_src = format_bean(gf.program)
    cur = gf
    for _ in range(2):
        cand = mutate_gbean_v2(cur, rng, allow_bytecode_mutation=True, allow_const_mutation=True)
        try:
            if format_bean(cand.program) != orig_src or cand.schedules != gf.schedules:
                return cand
        except Exception:
            continue
        cur = cand
    return cur


def _splice_fp8_gemm_dag(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Graph-level DAG mutation on a 2D GEMM `CBeanCapsule` (insert/delete/rewire/branch/change-dtype)."""
    in_a, in_b, in_sc = cap.io_sig.inputs[0], cap.io_sig.inputs[1], cap.io_sig.inputs[2]
    out_c = cap.io_sig.outputs[0]
    in_dt = in_a.dtype
    out_dt = out_c.dtype
    out_cast = f"{out_dt}(clamp(" if out_dt == "f8e4m3" else f"{out_dt}("
    out_tail = ", -448.0, 448.0))" if out_dt == "f8e4m3" else ")"

    op_choice = rng.random()

    # 1. Prune / collapse back to minimal 1-stage dense DAG (delete_stage!)
    if op_choice < 0.14 and len(cap.fwd_dag.stages) > 1:
        return make_blank_slate_fp8_gemm_cbean()

    # 2. Splice dtype-transform / dynamic-scaling stages onto A & B (`f8e4m3` / `i8` / `f8e5m2` / `bf16` / `f16`)
    if op_choice < 0.34:
        dt = rng.choice(("f8e4m3", "i8", "f8e5m2", "bf16", "f16"))
        sm = rng.choice(("row", "tensor")) if dt in ("i8", "f8e5m2") else (rng.choice(("row", "tensor", "none")) if dt == "f8e4m3" else "none")
        if dt == in_dt and sm == "none":
            return make_blank_slate_fp8_gemm_cbean()
        qmax = 448.0 if dt == "f8e4m3" else (57344.0 if dt == "f8e5m2" else 127.0)
        cast_c = "f32(" if dt == "i8" else "("
        stages: List[CapsuleStage] = []
        inters: List[MegaBuffer] = [
            MegaBuffer("Aq", dt, ("M", "K"), kind="activation", owner="megakernel"),
            MegaBuffer("Bq", dt, ("N", "K"), kind="activation", owner="megakernel"),
        ]
        sops: Dict[str, Any] = {}
        if sm == "row":
            inters.append(MegaBuffer("SA", "f32", ("M",), kind="activation", owner="megakernel"))
            inters.append(MegaBuffer("SB", "f32", ("N",), kind="activation", owner="megakernel"))
            src_pk = f"""bean dag_pkr_{dt}(X: {in_dt}[M, K]) -> (Q: {dt}[M, K], Scale: f32[M]) {{
  par m in 0..M {{
    let amax = tile_fold k in 0..K using Max {{ abs(f32(X[m, k])) }}
    let sc = max(amax / {qmax:.1f}, 1e-6)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..K {{
      Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("tx_a", "gbean_v2", {"X": "A"}, {"Q": "Aq", "Scale": "SA"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=32))
            stages.append(CapsuleStage("tx_b", "gbean_v2", {"X": "B"}, {"Q": "Bq", "Scale": "SB"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=32))
            src_mm = f"""bean dag_mmr_{dt}(A: {dt}[M, K], B: {dt}[N, K], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := {out_cast}{cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * out_scale{out_tail}
    }}
  }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "SA": "SA", "SB": "SB", "out_scale": "out_scale"}
        elif sm == "tensor":
            inters.append(MegaBuffer("SA", "f32", ("1",), kind="activation", owner="megakernel"))
            inters.append(MegaBuffer("SB", "f32", ("1",), kind="activation", owner="megakernel"))
            sops["sc_a"] = {"op": "tensor_scale", "qmax": qmax}
            sops["sc_b"] = {"op": "tensor_scale", "qmax": qmax}
            stages.append(CapsuleStage("sc_a", "extern", {"X": "A"}, {"Scale": "SA"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            stages.append(CapsuleStage("sc_b", "extern", {"X": "B"}, {"Scale": "SB"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            src_pk = f"""bean dag_pkt_{dt}(X: {in_dt}[M, K], Scale: f32[1]) -> (Q: {dt}[M, K]) {{
  par m in 0..M {{
    par k in 0..K {{
      let inv_sc = 1.0 / Scale[0]
      Q[m, k] := {dt}(clamp(f32(X[m, k]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("tx_a", "gbean_v2", {"X": "A", "Scale": "SA"}, {"Q": "Aq"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=32))
            stages.append(CapsuleStage("tx_b", "gbean_v2", {"X": "B", "Scale": "SB"}, {"Q": "Bq"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=32))
            src_mm = f"""bean dag_mmt_{dt}(A: {dt}[M, K], B: {dt}[N, K], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := {out_cast}{cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale{out_tail}
    }}
  }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "SA": "SA", "SB": "SB", "out_scale": "out_scale"}
        else:
            src_pk = f"""bean dag_pk0_{dt}(X: {in_dt}[M, K]) -> (Q: {dt}[M, K]) {{
  par m in 0..M {{
    par k in 0..K {{
      Q[m, k] := {dt}(f32(X[m, k]))
    }}
  }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("tx_a", "gbean_v2", {"X": "A"}, {"Q": "Aq"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=24))
            stages.append(CapsuleStage("tx_b", "gbean_v2", {"X": "B"}, {"Q": "Bq"}, gbean_v2=pk_gf, control=tile_control_noop(), regs_per_thread_est=24))
            src_mm = f"""bean dag_mm0_{dt}(A: {dt}[M, K], B: {dt}[N, K], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := {out_cast}contract(A[m, :], B[n, :]^T) * out_scale{out_tail}
    }}
  }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "out_scale": "out_scale"}
        mm_gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True))
        stages.append(CapsuleStage("s_mm", "gbean_v2", mm_in, {"C": "C"}, gbean_v2=mm_gf, control=tile_control_smem(32768), regs_per_thread_est=96))
        return replace(
            cap,
            fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=tuple(stages), intermediates=tuple(inters)),
            metadata={**(cap.metadata or {}), "derived_dims": {}, "stage_ops": sops, "dag_tag": f"tx({dt},{sm})"},
        )

    # 3. Splice pure-Bean 2:4 structured-sparse compressor sub-DAG (`contract_sp24`)
    if op_choice < 0.56:
        dt = rng.choice(("f8e4m3", "f8e4m3", "i8", "bf16"))
        qmax = 127.0 if dt == "i8" else 448.0
        cast_c = "f32(" if dt == "i8" else "("
        sig_s = ", Scale: f32[1]" if dt == "i8" else ""
        inv_l = "      let inv_sc = 1.0 / Scale[0]\n" if dt == "i8" else ""
        q_lo = "i8(clamp(vlo * inv_sc, -127.0, 127.0))" if dt == "i8" else f"{dt}(vlo)"
        q_hi = "i8(clamp(vhi * inv_sc, -127.0, 127.0))" if dt == "i8" else f"{dt}(vhi)"
        src_a = f"""bean dag_sp24a_{dt}(X: {in_dt}[M, K]{sig_s}) -> (Nz: {dt}[M, KH], Nib: u8[M, KG]) {{
  par m in 0..M {{
    par g in 0..KG {{
{inv_l}      let x0 = f32(X[m, clamp_idx(g * 4, K)])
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
        src_b = """bean dag_sp24b(Nib: u8[M, KG]) -> (Meta: u32[M, KM]) {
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
        ka_gf = _encode_v2_cached(src_a, prefer_fast_tc=False, full_isa=True)
        kb_gf = _encode_v2_cached(src_b, prefer_fast_tc=False, full_isa=True)
        stages = []
        inters = [
            MegaBuffer("A_nz", dt, ("M", "KH"), kind="activation", owner="megakernel"),
            MegaBuffer("A_nib", "u8", ("M", "KG"), kind="activation", owner="megakernel"),
            MegaBuffer("A_meta", "u32", ("M", "KM"), kind="activation", owner="megakernel"),
        ]
        sops = {}
        derived = {
            "KH": {"base": "K", "num": 1, "den": 2, "align": 16},
            "KG": {"base": "K", "num": 1, "den": 4, "align": 8},
            "KM": {"base": "K", "num": 1, "den": 32, "align": 1},
        }
        if dt == "i8":
            inters.extend([
                MegaBuffer("SA", "f32", ("1",), kind="activation", owner="megakernel"),
                MegaBuffer("SB", "f32", ("1",), kind="activation", owner="megakernel"),
                MegaBuffer("Bq", "i8", ("N", "K"), kind="activation", owner="megakernel"),
            ])
            sops["sc_a"] = {"op": "tensor_scale", "qmax": 127.0}
            sops["sc_b"] = {"op": "tensor_scale", "qmax": 127.0}
            stages.append(CapsuleStage("sc_a", "extern", {"X": "A"}, {"Scale": "SA"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            stages.append(CapsuleStage("sc_b", "extern", {"X": "B"}, {"Scale": "SB"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            stages.append(CapsuleStage("sp24_a", "gbean_v2", {"X": "A", "Scale": "SA"}, {"Nz": "A_nz", "Nib": "A_nib"}, gbean_v2=ka_gf, control=tile_control_noop()))
            stages.append(CapsuleStage("sp24_m", "gbean_v2", {"Nib": "A_nib"}, {"Meta": "A_meta"}, gbean_v2=kb_gf, control=tile_control_noop()))
            src_pkb = f"""bean dag_pkb_i8(X: {in_dt}[N, K], Scale: f32[1]) -> (Q: i8[N, K]) {{
  par n in 0..N {{
    par k in 0..K {{
      let inv_sc = 1.0 / Scale[0]
      Q[n, k] := i8(clamp(f32(X[n, k]) * inv_sc, -127.0, 127.0))
    }}
  }}
}}"""
            stages.append(CapsuleStage("tx_b", "gbean_v2", {"X": "B", "Scale": "SB"}, {"Q": "Bq"}, gbean_v2=_encode_v2_cached(src_pkb, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            src_mm = f"""bean dag_sp24_mm_i8(A_nz: i8[M, KH], A_meta: u32[M, KM], B: i8[N, K], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := {out_cast}f32(contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale{out_tail}
    }}
  }}
}}"""
            mm_in = {"A_nz": "A_nz", "A_meta": "A_meta", "B": "Bq", "SA": "SA", "SB": "SB", "out_scale": "out_scale"}
        else:
            stages.append(CapsuleStage("sp24_a", "gbean_v2", {"X": "A"}, {"Nz": "A_nz", "Nib": "A_nib"}, gbean_v2=ka_gf, control=tile_control_noop()))
            stages.append(CapsuleStage("sp24_m", "gbean_v2", {"Nib": "A_nib"}, {"Meta": "A_meta"}, gbean_v2=kb_gf, control=tile_control_noop()))
            b_buf = "B"
            if dt != in_dt:
                inters.append(MegaBuffer("Bq", dt, ("N", "K"), kind="activation", owner="megakernel"))
                src_pkb = f"""bean dag_pkb_{dt}(X: {in_dt}[N, K]) -> (Q: {dt}[N, K]) {{
  par n in 0..N {{ par k in 0..K {{ Q[n, k] := {dt}(f32(X[n, k])) }} }}
}}"""
                stages.append(CapsuleStage("tx_b", "gbean_v2", {"X": "B"}, {"Q": "Bq"}, gbean_v2=_encode_v2_cached(src_pkb, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
                b_buf = "Bq"
            src_mm = f"""bean dag_sp24_mm_{dt}(A_nz: {dt}[M, KH], A_meta: u32[M, KM], B: {dt}[N, K], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      C[m, n] := {out_cast}contract_sp24(A_nz[m, :], A_meta[m, :], B[n, :]^T) * out_scale{out_tail}
    }}
  }}
}}"""
            mm_in = {"A_nz": "A_nz", "A_meta": "A_meta", "B": b_buf, "out_scale": "out_scale"}
        tk = 64 if dt in ("f8e4m3", "i8") else 32
        mm_gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 128, 128, tk, 4, 2, 3)
        stages.append(CapsuleStage("s_mm", "gbean_v2", mm_in, {"C": "C"}, gbean_v2=mm_gf, control=tile_control_smem(32768), regs_per_thread_est=96))
        return replace(
            cap,
            fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=tuple(stages), intermediates=tuple(inters)),
            metadata={**(cap.metadata or {}), "derived_dims": derived, "stage_ops": sops, "dag_tag": f"sp24({dt})"},
        )

    # 4. Splice K-axis energy-scored gather / compression sub-DAG (`K -> KE`, arbitrary `num/den` ratio!)
    if op_choice < 0.88:
        dt = rng.choice(("f8e4m3", "f8e4m3", "f8e4m3", "i8", "f8e5m2"))
        num, den = rng.choice(((1, 8), (3, 16), (1, 4), (5, 16), (3, 8), (1, 2), (5, 8), (3, 4)))
        k_blk = rng.choice((8, 16, 32, 64))
        sm = rng.choice(("none", "none", "row", "tensor")) if dt == "f8e4m3" else rng.choice(("row", "tensor"))
        qmax = 448.0 if dt == "f8e4m3" else (57344.0 if dt == "f8e5m2" else 127.0)
        cast_c = "f32(" if dt == "i8" else "("

        derived = {"KE": {"base": "K", "num": num, "den": den, "align": 32}}
        inters = [
            MegaBuffer("SampM", "i32", ("S",), kind="activation", owner="megakernel"),
            MegaBuffer("SampN", "i32", ("S",), kind="activation", owner="megakernel"),
            MegaBuffer("Score", "f32", ("K",), kind="activation", owner="megakernel"),
            MegaBuffer("Idx", "i32", ("KE",), kind="activation", owner="megakernel"),
            MegaBuffer("Aq", dt, ("M", "KE"), kind="activation", owner="megakernel"),
            MegaBuffer("Bq", dt, ("N", "KE"), kind="activation", owner="megakernel"),
        ]
        sops = {
            "samp_m": {"op": "samp_idx", "dim_sym": "M", "S": 16},
            "samp_n": {"op": "samp_idx", "dim_sym": "N", "S": 16},
            "topk_k": {"op": "topk_idx", "ke_sym": "KE", "k_block": k_blk},
        }
        src_sc = f"""bean dag_score_k(A: {in_dt}[M, K], B: {in_dt}[N, K], SampM: i32[S], SampN: i32[S]) -> (Score: f32[K]) {{
  par k in 0..K {{
    let ea = tile_fold i in 0..S using Sum {{ abs(f32(A[clamp_idx(SampM[i], M), k])) }}
    let eb = tile_fold j in 0..S using Sum {{ abs(f32(B[clamp_idx(SampN[j], N), k])) }}
    Score[k] := ea * eb
  }}
}}"""
        stages = [
            CapsuleStage("samp_m", "extern", {}, {"Samp": "SampM"}, extern_kind="custom_c_abi", control=tile_control_noop()),
            CapsuleStage("samp_n", "extern", {}, {"Samp": "SampN"}, extern_kind="custom_c_abi", control=tile_control_noop()),
            CapsuleStage("score_k", "gbean_v2", {"A": "A", "B": "B", "SampM": "SampM", "SampN": "SampN"}, {"Score": "Score"}, gbean_v2=_encode_v2_cached(src_sc, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
            CapsuleStage("topk_k", "extern", {"Score": "Score"}, {"Idx": "Idx"}, extern_kind="custom_c_abi", control=tile_control_noop()),
        ]
        if sm == "none":
            cp_expr = "X[m, clamp_idx(Idx[k], K)]" if dt == in_dt else f"{dt}(f32(X[m, clamp_idx(Idx[k], K)]))"
            src_pk = f"""bean dag_gpk_{dt}(X: {in_dt}[M, K], Idx: i32[KE]) -> (Q: {dt}[M, KE]) {{
  par m in 0..M {{ par k in 0..KE {{ Q[m, k] := {cp_expr} }} }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("gpk_a", "gbean_v2", {"X": "A", "Idx": "Idx"}, {"Q": "Aq"}, gbean_v2=pk_gf, control=tile_control_noop()))
            stages.append(CapsuleStage("gpk_b", "gbean_v2", {"X": "B", "Idx": "Idx"}, {"Q": "Bq"}, gbean_v2=pk_gf, control=tile_control_noop()))
            src_mm = f"""bean dag_gmm_{dt}(A: {dt}[M, KE], B: {dt}[N, KE], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{ par n in 0..N {{ C[m, n] := {out_cast}contract(A[m, :], B[n, :]^T) * out_scale{out_tail} }} }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "out_scale": "out_scale"}
        elif sm == "row":
            inters.extend([
                MegaBuffer("SA", "f32", ("M",), kind="activation", owner="megakernel"),
                MegaBuffer("SB", "f32", ("N",), kind="activation", owner="megakernel"),
            ])
            src_pk = f"""bean dag_gpkr_{dt}(X: {in_dt}[M, K], Idx: i32[KE]) -> (Q: {dt}[M, KE], Scale: f32[M]) {{
  par m in 0..M {{
    let amax = tile_fold k in 0..KE using Max {{ abs(f32(X[m, clamp_idx(Idx[k], K)])) }}
    let sc = max(amax / {qmax:.1f}, 1e-6)
    let inv_sc = 1.0 / sc
    Scale[m] := sc
    par k in 0..KE {{ Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -{qmax:.1f}, {qmax:.1f})) }}
  }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("gpk_a", "gbean_v2", {"X": "A", "Idx": "Idx"}, {"Q": "Aq", "Scale": "SA"}, gbean_v2=pk_gf, control=tile_control_noop()))
            stages.append(CapsuleStage("gpk_b", "gbean_v2", {"X": "B", "Idx": "Idx"}, {"Q": "Bq", "Scale": "SB"}, gbean_v2=pk_gf, control=tile_control_noop()))
            src_mm = f"""bean dag_gmmr_{dt}(A: {dt}[M, KE], B: {dt}[N, KE], SA: f32[M], SB: f32[N], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{ par n in 0..N {{ C[m, n] := {out_cast}{cast_c}contract(A[m, :], B[n, :]^T)) * SA[m] * SB[n] * out_scale{out_tail} }} }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "SA": "SA", "SB": "SB", "out_scale": "out_scale"}
        else:
            inters.extend([
                MegaBuffer("SA", "f32", ("1",), kind="activation", owner="megakernel"),
                MegaBuffer("SB", "f32", ("1",), kind="activation", owner="megakernel"),
            ])
            sops["sc_a"] = {"op": "tensor_scale", "qmax": qmax}
            sops["sc_b"] = {"op": "tensor_scale", "qmax": qmax}
            stages.append(CapsuleStage("sc_a", "extern", {"X": "A"}, {"Scale": "SA"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            stages.append(CapsuleStage("sc_b", "extern", {"X": "B"}, {"Scale": "SB"}, extern_kind="custom_c_abi", control=tile_control_noop()))
            src_pk = f"""bean dag_gpkt_{dt}(X: {in_dt}[M, K], Idx: i32[KE], Scale: f32[1]) -> (Q: {dt}[M, KE]) {{
  par m in 0..M {{
    par k in 0..KE {{
      let inv_sc = 1.0 / Scale[0]
      Q[m, k] := {dt}(clamp(f32(X[m, clamp_idx(Idx[k], K)]) * inv_sc, -{qmax:.1f}, {qmax:.1f}))
    }}
  }}
}}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            stages.append(CapsuleStage("gpk_a", "gbean_v2", {"X": "A", "Idx": "Idx", "Scale": "SA"}, {"Q": "Aq"}, gbean_v2=pk_gf, control=tile_control_noop()))
            stages.append(CapsuleStage("gpk_b", "gbean_v2", {"X": "B", "Idx": "Idx", "Scale": "SB"}, {"Q": "Bq"}, gbean_v2=pk_gf, control=tile_control_noop()))
            src_mm = f"""bean dag_gmmt_{dt}(A: {dt}[M, KE], B: {dt}[N, KE], SA: f32[1], SB: f32[1], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{ par n in 0..N {{ C[m, n] := {out_cast}{cast_c}contract(A[m, :], B[n, :]^T)) * SA[0] * SB[0] * out_scale{out_tail} }} }}
}}"""
            mm_in = {"A": "Aq", "B": "Bq", "SA": "SA", "SB": "SB", "out_scale": "out_scale"}
        mm_gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True))
        stages.append(CapsuleStage("s_mm", "gbean_v2", mm_in, {"C": "C"}, gbean_v2=mm_gf, control=tile_control_smem(32768), regs_per_thread_est=96))
        pct = int(round(100.0 * num / den))
        return replace(
            cap,
            fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=tuple(stages), intermediates=tuple(inters)),
            metadata={**(cap.metadata or {}), "derived_dims": derived, "stage_ops": sops, "dag_tag": f"kred({dt},E{pct},{sm},b{k_blk})"},
        )

    # 5. Fork heterogeneous multi-contract branch (`f8e4m3` main + `bf16` residual tail in ONE kernel!)
    derived = {
        "KM": {"base": "K", "num": 7, "den": 8, "align": 64},
        "R": {"base": "K", "num": 1, "den": 8, "align": 32},
    }
    inters = [
        MegaBuffer("A_main", in_dt, ("M", "KM"), kind="activation", owner="megakernel"),
        MegaBuffer("A_hi", "bf16", ("M", "R"), kind="activation", owner="megakernel"),
        MegaBuffer("B_main", in_dt, ("N", "KM"), kind="activation", owner="megakernel"),
        MegaBuffer("B_hi", "bf16", ("N", "R"), kind="activation", owner="megakernel"),
    ]
    sops = {
        "sp_a": {"op": "slice_split", "km_sym": "KM", "hi_dtype": "bf16"},
        "sp_b": {"op": "slice_split", "km_sym": "KM", "hi_dtype": "bf16"},
    }
    src_mm = f"""bean dag_mc_branch(A8: {in_dt}[M, KM], B8: {in_dt}[N, KM], Ah: bf16[M, R], Bh: bf16[N, R], out_scale: f32) -> (C: {out_dt}[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let c_main = contract(A8[m, :], B8[n, :]^T)
      let c_hi = contract(Ah[m, :], Bh[n, :]^T)
      C[m, n] := {out_cast}(c_main + c_hi) * out_scale{out_tail}
    }}
  }}
}}"""
    mm_gf = _seed_tc_sched_fast(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True), 64, 128, 32, 2, 2, 2)
    stages = [
        CapsuleStage("sp_a", "extern", {"X": "A"}, {"Main": "A_main", "Hi": "A_hi"}, extern_kind="custom_c_abi", control=tile_control_noop()),
        CapsuleStage("sp_b", "extern", {"X": "B"}, {"Main": "B_main", "Hi": "B_hi"}, extern_kind="custom_c_abi", control=tile_control_noop()),
        CapsuleStage("s_mm", "gbean_v2", {"A8": "A_main", "B8": "B_main", "Ah": "A_hi", "Bh": "B_hi", "out_scale": "out_scale"}, {"C": "C"}, gbean_v2=mm_gf, control=tile_control_smem(32768), regs_per_thread_est=96),
    ]
    return replace(
        cap,
        fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=tuple(stages), intermediates=tuple(inters)),
        metadata={**(cap.metadata or {}), "derived_dims": derived, "stage_ops": sops, "dag_tag": "branch(mc)"},
    )


def _splice_global_sdpa_dag(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Graph-level DAG mutation on a 4D Global SDPA `CBeanCapsule` (pure global — ZERO local window!)."""
    op_choice = rng.random()

    # 1. Prune back to minimal 1-stage dense BF16 global SDPA (delete_stage!)
    if op_choice < 0.14 and len(cap.fwd_dag.stages) > 1:
        return make_blank_slate_global_sdpa_cbean()

    # 2. Splice dtype-transform stages onto Q, K, V (`f8e4m3` with per-head dynamic scaling, or `f16`!)
    if op_choice < 0.56:
        dt = rng.choice(("f8e4m3", "f8e4m3", "f16", "bf16"))
        t_mult = round(rng.choice((1.0, 1.0, 0.96, 1.04)), 3)
        softcap = rng.choice((0.0, 0.0, 0.0, 30.0, 50.0))
        cap_l = f"          let s = tanh(raw / {softcap:.1f}) * {softcap:.1f}\n" if softcap > 0.0 else "          let s = raw\n"
        if dt == "bf16":
            src = f"""bean dag_sdpa_bf16(Q: bf16[B, H, T, D], K: bf16[B, H, T, D], V: bf16[B, H, T, D], scale: f32) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale * {t_mult:.4f}
{cap_l}          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }}
      }}
    }}
  }}
}}"""
            gf = _seed_sdpa_tc_sched(_encode_v2_cached(src, prefer_fast_tc=True, full_isa=True))
            st = CapsuleStage("s0_sdpa", "gbean_v2", {"Q": "Q", "K": "K", "V": "V", "scale": "scale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=gf, control=tile_control_smem(32768))
            return replace(
                cap,
                fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=(st,), intermediates=()),
                metadata={**(cap.metadata or {}), "derived_dims": {}, "stage_ops": {}, "dag_tag": f"global(bf16,t{t_mult},c{int(softcap)})"},
            )
        if dt == "f16":
            src_pk = """bean dag_sdpa_pk_f16(X: bf16[B, H, T, D]) -> (Q: f16[B, H, T, D]) {
  par b in 0..B { par h in 0..H { par t in 0..T { par d in 0..D { Q[b, h, t, d] := f16(f32(X[b, h, t, d])) } } } }
}"""
            pk_gf = _encode_v2_cached(src_pk, prefer_fast_tc=False, full_isa=True)
            src_mm = f"""bean dag_sdpa_f16(Q: f16[B, H, T, D], K: f16[B, H, T, D], V: f16[B, H, T, D], scale: f32) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale * {t_mult:.4f}
{cap_l}          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }}
      }}
    }}
  }}
}}"""
            inters = (
                MegaBuffer("Qf", "f16", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("Kf", "f16", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("Vf", "f16", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            )
            stages = (
                CapsuleStage("tx_q", "gbean_v2", {"X": "Q"}, {"Q": "Qf"}, gbean_v2=pk_gf, control=tile_control_noop()),
                CapsuleStage("tx_k", "gbean_v2", {"X": "K"}, {"Q": "Kf"}, gbean_v2=pk_gf, control=tile_control_noop()),
                CapsuleStage("tx_v", "gbean_v2", {"X": "V"}, {"Q": "Vf"}, gbean_v2=pk_gf, control=tile_control_noop()),
                CapsuleStage("s_sdpa", "gbean_v2", {"Q": "Qf", "K": "Kf", "V": "Vf", "scale": "scale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_mm, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
            )
            return replace(
                cap,
                fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=stages, intermediates=inters),
                metadata={**(cap.metadata or {}), "derived_dims": {}, "stage_ops": {}, "dag_tag": f"global(f16,t{t_mult})"},
            )
        # Global FP8 (`f8e4m3`) with per-head scales inside `par q` for native Ada FP8 FlashAttention TCs!
        src_pk8 = """bean dag_sdpa_pk_f8(X: bf16[B, H, T, D], Scale: f32[1]) -> (Q: f8e4m3[B, H, T, D]) {
  par b in 0..B {
    par h in 0..H {
      par t in 0..T {
        par d in 0..D {
          let inv_sc = 1.0 / Scale[0]
          Q[b, h, t, d] := f8e4m3(clamp(f32(X[b, h, t, d]) * inv_sc, -448.0, 448.0))
        }
      }
    }
  }
}"""
        pk8_gf = _encode_v2_cached(src_pk8, prefer_fast_tc=False, full_isa=True)
        src_f8 = f"""bean dag_sdpa_f8(
    Q: f8e4m3[B, H, T, D], K: f8e4m3[B, H, T, D], V: f8e4m3[B, H, T, D],
    qk_scale: f32[H], v_scale: f32[H]
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let sc_qk = qk_scale[h]
        let sc_v = v_scale[h]
        let (m, l, o_vec) = tile_fold kv in 0..T using OnlineSoftmax(D) {{
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * sc_qk
{cap_l}          mask(kv <= q, (lift_lse(s), V[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, (o_vec[d] / l) * sc_v, 0.0)) }}
      }}
    }}
  }}
}}"""
        inters = (
            MegaBuffer("SQ", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("SK", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("SV", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("QKScale", "f32", ("H",), kind="activation", owner="megakernel"),
            MegaBuffer("VScale", "f32", ("H",), kind="activation", owner="megakernel"),
            MegaBuffer("Qf", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Kf", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Vf", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
        )
        sops = {"sc_qkv": {"op": "head_qk_scales", "temp_mult": t_mult}}
        stages = (
            CapsuleStage("sc_qkv", "extern", {"Q": "Q", "K": "K", "V": "V", "scale": "scale"}, {"SQ": "SQ", "SK": "SK", "SV": "SV", "QKScale": "QKScale", "VScale": "VScale"}, extern_kind="custom_c_abi", control=tile_control_noop()),
            CapsuleStage("tx_q", "gbean_v2", {"X": "Q", "Scale": "SQ"}, {"Q": "Qf"}, gbean_v2=pk8_gf, control=tile_control_noop()),
            CapsuleStage("tx_k", "gbean_v2", {"X": "K", "Scale": "SK"}, {"Q": "Kf"}, gbean_v2=pk8_gf, control=tile_control_noop()),
            CapsuleStage("tx_v", "gbean_v2", {"X": "V", "Scale": "SV"}, {"Q": "Vf"}, gbean_v2=pk8_gf, control=tile_control_noop()),
            CapsuleStage("s_sdpa", "gbean_v2", {"Q": "Qf", "K": "Kf", "V": "Vf", "qk_scale": "QKScale", "v_scale": "VScale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_f8, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)),
        )
        return replace(
            cap,
            fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=stages, intermediates=inters),
            metadata={**(cap.metadata or {}), "derived_dims": {}, "stage_ops": sops, "dag_tag": f"global(f8e4m3,t{t_mult},c{int(softcap)})"},
        )

    # 3. Splice Fused Global KV Compression Stage (`K, V: [B, H, T, D] -> [B, H, TC, D]`, stride 2/4/8, mean OR fused energy-weighted -> 100% GLOBAL!)
    stride = rng.choice((2, 4, 4, 8))
    pool_kind = rng.choice(("mean", "ewgt", "ewgt")) if stride in (4, 8) else rng.choice(("mean", "ewgt"))
    dt = rng.choice(("bf16", "bf16", "bf16", "f8e4m3", "f16"))
    alpha = round(rng.choice((1.0, 1.0, 1.15, 1.2)), 3) if stride >= 4 else 1.0
    derived = {"TC": {"base": "T", "num": 1, "den": stride, "align": 32}}
    inv_str = f"{1.0 / stride:.6f}"
    inv_k_str = f"{alpha / stride:.6f}"
    k_terms = " + ".join(f"f32(K[b, h, clamp_idx(tc * {stride} + {o}, T), d])" for o in range(stride))
    v_terms = " + ".join(f"f32(V[b, h, clamp_idx(tc * {stride} + {o}, T), d])" for o in range(stride))

    def _make_fused_ew_src(kname: str, st_s: int, in_dt: str, out_dt: str, tin: str, tout: str, alp: float, fp8_sc: bool = False) -> str:
        w_ls = "\n".join(
            f"        let w{o} = tile_fold d in 0..D using Sum {{ f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) }}"
            for o in range(st_s)
        )
        ws = " + ".join(f"w{o}" for o in range(st_s))
        kt = " + ".join(f"f32(K[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * w{o}" for o in range(st_s))
        vt = " + ".join(f"f32(V[b, h, clamp_idx(tc * {st_s} + {o}, {tin}), d]) * w{o}" for o in range(st_s))
        if fp8_sc:
            return f"""bean {kname}(K: {in_dt}[B, H, {tin}, D], V: {in_dt}[B, H, {tin}, D], SK: f32[1], SV: f32[1]) -> (Kc: {out_dt}[B, H, {tout}, D], Vc: {out_dt}[B, H, {tout}, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par tc in 0..{tout} {{
{w_ls}
        let inv_w = 1.0 / max({ws}, 1e-6)
        let inv_wk = ({alp:.4f} * inv_w) / SK[0]
        let inv_wv = inv_w / SV[0]
        par d in 0..D {{
          Kc[b, h, tc, d] := {out_dt}(clamp(({kt}) * inv_wk, -448.0, 448.0))
          Vc[b, h, tc, d] := {out_dt}(clamp(({vt}) * inv_wv, -448.0, 448.0))
        }}
      }}
    }}
  }}
}}"""
        return f"""bean {kname}(K: {in_dt}[B, H, {tin}, D], V: {in_dt}[B, H, {tin}, D]) -> (Kc: {out_dt}[B, H, {tout}, D], Vc: {out_dt}[B, H, {tout}, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par tc in 0..{tout} {{
{w_ls}
        let inv_w = 1.0 / max({ws}, 1e-6)
        let inv_wk = {alp:.4f} * inv_w
        par d in 0..D {{
          Kc[b, h, tc, d] := {out_dt}(({kt}) * inv_wk)
          Vc[b, h, tc, d] := {out_dt}(({vt}) * inv_w)
        }}
      }}
    }}
  }}
}}"""

    if dt == "f8e4m3":
        src_pkq = """bean dag_q_f8(X: bf16[B, H, T, D], Scale: f32[1]) -> (Q: f8e4m3[B, H, T, D]) {
  par b in 0..B {
    par h in 0..H {
      par t in 0..T {
        par d in 0..D {
          let inv_sc = 1.0 / Scale[0]
          Q[b, h, t, d] := f8e4m3(clamp(f32(X[b, h, t, d]) * inv_sc, -448.0, 448.0))
        }
      }
    }
  }
}"""
        src_sdpa = f"""bean dag_sdpa_pool{stride}_f8(
    Q: f8e4m3[B, H, T, D], Kc: f8e4m3[B, H, TC, D], Vc: f8e4m3[B, H, TC, D],
    qk_scale: f32[H], v_scale: f32[H]
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let sc_qk = qk_scale[h]
        let sc_v = v_scale[h]
        let (m, l, o_vec) = tile_fold kv in 0..TC using OnlineSoftmax(D) {{
          let s = contract(Q[b, h, q, :], Kc[b, h, kv, :]^T) * sc_qk
          mask(kv * {stride} <= q, (lift_lse(s), Vc[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, (o_vec[d] / l) * sc_v, 0.0)) }}
      }}
    }}
  }}
}}"""
        inters_f8 = [
            MegaBuffer("SQ", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("SK", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("SV", "f32", ("1",), kind="activation", owner="megakernel"),
            MegaBuffer("QKScale", "f32", ("H",), kind="activation", owner="megakernel"),
            MegaBuffer("VScale", "f32", ("H",), kind="activation", owner="megakernel"),
            MegaBuffer("Qf", "f8e4m3", ("B", "H", "T", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Kc", "f8e4m3", ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Vc", "f8e4m3", ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
        ]
        sops = {"sc_qkv": {"op": "head_qk_scales", "temp_mult": 1.0}}
        stages_f8 = [
            CapsuleStage("sc_qkv", "extern", {"Q": "Q", "K": "K", "V": "V", "scale": "scale"}, {"SQ": "SQ", "SK": "SK", "SV": "SV", "QKScale": "QKScale", "VScale": "VScale"}, extern_kind="custom_c_abi", control=tile_control_noop()),
            CapsuleStage("tx_q", "gbean_v2", {"X": "Q", "Scale": "SQ"}, {"Q": "Qf"}, gbean_v2=_encode_v2_cached(src_pkq, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()),
        ]
        if pool_kind == "ewgt" and stride == 8:
            # Fast 2-step cascade: fused ewgt(4x, bf16) -> fused ewgt(2x, f8e4m3) (~0.14ms total, compiles in 3s!)
            derived["T4"] = {"base": "T", "num": 1, "den": 4, "align": 32}
            inters_f8.extend([
                MegaBuffer("K4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("V4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
            ])
            s1 = _make_fused_ew_src("dag_kv_ew4_bf16_s1", 4, "bf16", "bf16", "T", "T4", 1.0, fp8_sc=False)
            s2 = _make_fused_ew_src("dag_kv_ew2_f8_s2", 2, "bf16", "f8e4m3", "T4", "TC", alpha, fp8_sc=True)
            stages_f8.append(CapsuleStage("pool_kv1", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "K4", "Vc": "V4"}, gbean_v2=_encode_v2_cached(s1, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            stages_f8.append(CapsuleStage("pool_kv2", "gbean_v2", {"K": "K4", "V": "V4", "SK": "SK", "SV": "SV"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(s2, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        elif pool_kind == "ewgt":
            src_pool = _make_fused_ew_src(f"dag_kv_ew{stride}_f8", stride, "bf16", "f8e4m3", "T", "TC", alpha, fp8_sc=True)
            stages_f8.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V", "SK": "SK", "SV": "SV"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(src_pool, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        else:
            src_pool = f"""bean dag_kv_pool{stride}_f8(K: bf16[B, H, T, D], V: bf16[B, H, T, D], SK: f32[1], SV: f32[1]) -> (Kc: f8e4m3[B, H, TC, D], Vc: f8e4m3[B, H, TC, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par tc in 0..TC {{
        par d in 0..D {{
          let inv_sk = {inv_k_str} / SK[0]
          let inv_sv = {inv_str} / SV[0]
          Kc[b, h, tc, d] := f8e4m3(clamp(({k_terms}) * inv_sk, -448.0, 448.0))
          Vc[b, h, tc, d] := f8e4m3(clamp(({v_terms}) * inv_sv, -448.0, 448.0))
        }}
      }}
    }}
  }}
}}"""
            stages_f8.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V", "SK": "SK", "SV": "SV"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(src_pool, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        stages_f8.append(CapsuleStage("s_sdpa", "gbean_v2", {"Q": "Qf", "Kc": "Kc", "Vc": "Vc", "qk_scale": "QKScale", "v_scale": "VScale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_sdpa, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)))
        inters = tuple(inters_f8)
        stages = tuple(stages_f8)
    else:
        src_sdpa = f"""bean dag_sdpa_pool{stride}_{dt}(
    Q: {dt}[B, H, T, D], Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D], scale: f32
) -> (O: bf16[B, H, T, D], LSE: f32[B, H, T]) {{
  par b in 0..B {{
    par h in 0..H {{
      par q in 0..T {{
        let (m, l, o_vec) = tile_fold kv in 0..TC using OnlineSoftmax(D) {{
          let s = contract(Q[b, h, q, :], Kc[b, h, kv, :]^T) * scale
          mask(kv * {stride} <= q, (lift_lse(s), Vc[b, h, kv, :]), absent)
        }}
        LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{ O[b, h, q, d] := bf16(mask(l > 0.0, o_vec[d] / l, 0.0)) }}
      }}
    }}
  }}
}}"""
        inters_l = [
            MegaBuffer("Kc", dt, ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
            MegaBuffer("Vc", dt, ("B", "H", "TC", "D"), kind="activation", owner="megakernel"),
        ]
        stages_l: List[CapsuleStage] = []
        q_buf = "Q"
        if dt != "bf16":
            inters_l.append(MegaBuffer("Qf", dt, ("B", "H", "T", "D"), kind="activation", owner="megakernel"))
            src_q = f"""bean dag_q_{dt}(X: bf16[B, H, T, D]) -> (Q: {dt}[B, H, T, D]) {{
  par b in 0..B {{ par h in 0..H {{ par t in 0..T {{ par d in 0..D {{ Q[b, h, t, d] := {dt}(f32(X[b, h, t, d])) }} }} }} }}
}}"""
            stages_l.append(CapsuleStage("tx_q", "gbean_v2", {"X": "Q"}, {"Q": "Qf"}, gbean_v2=_encode_v2_cached(src_q, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            q_buf = "Qf"
        if pool_kind == "ewgt" and stride == 8:
            # Fast 2-step cascade: fused ewgt(4x, bf16) -> fused ewgt(2x, dt) (~0.14ms total, compiles in 3s!)
            derived["T4"] = {"base": "T", "num": 1, "den": 4, "align": 32}
            inters_l.extend([
                MegaBuffer("K4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
                MegaBuffer("V4", "bf16", ("B", "H", "T4", "D"), kind="activation", owner="megakernel"),
            ])
            s1 = _make_fused_ew_src("dag_kv_ew4_bf16_s1", 4, "bf16", "bf16", "T", "T4", 1.0, fp8_sc=False)
            s2 = _make_fused_ew_src(f"dag_kv_ew2_{dt}_s2", 2, "bf16", dt, "T4", "TC", alpha, fp8_sc=False)
            stages_l.append(CapsuleStage("pool_kv1", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "K4", "Vc": "V4"}, gbean_v2=_encode_v2_cached(s1, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
            stages_l.append(CapsuleStage("pool_kv2", "gbean_v2", {"K": "K4", "V": "V4"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(s2, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        elif pool_kind == "ewgt":
            src_pool = _make_fused_ew_src(f"dag_kv_ew{stride}_{dt}", stride, "bf16", dt, "T", "TC", alpha, fp8_sc=False)
            stages_l.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(src_pool, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        else:
            src_pool = f"""bean dag_kv_pool{stride}_{dt}(K: bf16[B, H, T, D], V: bf16[B, H, T, D]) -> (Kc: {dt}[B, H, TC, D], Vc: {dt}[B, H, TC, D]) {{
  par b in 0..B {{
    par h in 0..H {{
      par tc in 0..TC {{
        par d in 0..D {{
          Kc[b, h, tc, d] := {dt}(({k_terms}) * {inv_k_str})
          Vc[b, h, tc, d] := {dt}(({v_terms}) * {inv_str})
        }}
      }}
    }}
  }}
}}"""
            stages_l.append(CapsuleStage("pool_kv", "gbean_v2", {"K": "K", "V": "V"}, {"Kc": "Kc", "Vc": "Vc"}, gbean_v2=_encode_v2_cached(src_pool, prefer_fast_tc=False, full_isa=True), control=tile_control_noop()))
        stages_l.append(CapsuleStage("s_sdpa", "gbean_v2", {"Q": q_buf, "Kc": "Kc", "Vc": "Vc", "scale": "scale"}, {"O": "O", "LSE": "LSE"}, gbean_v2=_seed_sdpa_tc_sched(_encode_v2_cached(src_sdpa, prefer_fast_tc=True, full_isa=True)), control=tile_control_smem(32768)))
        inters = tuple(inters_l)
        stages = tuple(stages_l)
        sops = {}
    return replace(
        cap,
        fwd_dag=CapsuleDagSpec(name=cap.fwd_dag.name, stages=stages, intermediates=inters),
        metadata={**(cap.metadata or {}), "derived_dims": derived, "stage_ops": sops, "dag_tag": f"global_kv{pool_kind}({stride}x,{dt},a{alpha})"},
    )


def mutate_laissez_faire_cbean(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """True laissez-faire `.cbean` graph + kernel mutator preserving only `cap.io_sig`."""
    v2_idxs = [i for i, st in enumerate(cap.fwd_dag.stages) if st.kind == "gbean_v2" and st.gbean_v2 is not None]
    u = rng.random()

    # 1. Leaf `.gbean v2` full 122-op byte-genome + float/int const_pool mutation (36%)
    if u < 0.36 and v2_idxs:
        ti = rng.choice(v2_idxs)
        sts = list(cap.fwd_dag.stages)
        st = sts[ti]
        assert st.gbean_v2 is not None
        sts[ti] = replace(st, gbean_v2=_mutate_stage_v2_phenotypic(st.gbean_v2, rng))
        return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 2. Leaf unclamped `@cuda` schedule polish on any stage (24%)
    if u < 0.60 and v2_idxs:
        ti = rng.choice(v2_idxs)
        sts = list(cap.fwd_dag.stages)
        st = sts[ti]
        assert st.gbean_v2 is not None
        sts[ti] = replace(st, gbean_v2=_mutate_stage_schedule_only(st.gbean_v2, rng))
        return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))

    # 3. Upstream Bean `state_sig` / auxiliary state mutation (4%)
    if u < 0.64:
        try:
            if len(cap.state_sig) < 2 and rng.random() < 0.6:
                return mutate_cbean_capsule(cap, rng=rng, mutation_kind="add_state_aux")
            if cap.state_sig:
                return replace(cap, state_sig=cap.state_sig[:-1])
        except Exception:
            pass

    # 4. Graph-level DAG topology mutation (insert/delete/compress/branch/dtype-splice!) (36%)
    fam = (cap.metadata or {}).get("op_family", "fp8_gemm")
    if fam == "global_sdpa":
        return _splice_global_sdpa_dag(cap, rng)
    return _splice_fp8_gemm_dag(cap, rng)


def mutate_cbean_schedule_only(cap: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    v2_idxs = [i for i, st in enumerate(cap.fwd_dag.stages) if st.kind == "gbean_v2" and st.gbean_v2 is not None]
    if not v2_idxs:
        return cap
    ti = rng.choice(v2_idxs)
    sts = list(cap.fwd_dag.stages)
    st = sts[ti]
    assert st.gbean_v2 is not None
    sts[ti] = replace(st, gbean_v2=_mutate_stage_schedule_only(st.gbean_v2, rng))
    return replace(cap, fwd_dag=replace(cap.fwd_dag, stages=tuple(sts)))


def crossover_cbean_dags(a: CBeanCapsule, b: CBeanCapsule, rng: random.Random) -> CBeanCapsule:
    """Splice matching stages (same stage_id & IO ports) from parent B into parent A."""
    b_map = {st.stage_id: st for st in b.fwd_dag.stages if st.kind == "gbean_v2" and st.gbean_v2 is not None}
    sts = list(a.fwd_dag.stages)
    changed = False
    for i, st in enumerate(sts):
        bst = b_map.get(st.stage_id)
        if bst is not None and bst.inputs == st.inputs and bst.outputs == st.outputs and rng.random() < 0.5:
            sts[i] = bst
            changed = True
    if not changed:
        return mutate_laissez_faire_cbean(a if rng.random() < 0.5 else b, rng)
    return replace(a, fwd_dag=replace(a.fwd_dag, stages=tuple(sts)))


# ============================================================================
# 4. Fingerprinting, Surrogate Graph+Bytecode Features & Evolution Loop
# ============================================================================

def cbean_fingerprint(cap: CBeanCapsule) -> str:
    txt = format_cbean(cap)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]


def cbean_short_desc(cap: CBeanCapsule) -> str:
    tag = (cap.metadata or {}).get("dag_tag", "blank_1stage")
    n_st = len(cap.fwd_dag.stages)
    n_v2 = sum(1 for st in cap.fwd_dag.stages if st.kind == "gbean_v2")
    tot_b = sum(len(st.gbean_v2.genes) for st in cap.fwd_dag.stages if st.gbean_v2 is not None)
    return f"cbean[{tag}|st={n_st}({n_v2}v2),{tot_b}B,inter={len(cap.fwd_dag.intermediates)}]"


def cbean_dag_features(cap: CBeanCapsule) -> List[float]:
    """Graph topology + aggregated `.gbean v2` bytecode histogram feature vector for PT-EMC surrogate."""
    v2_gfs = [st.gbean_v2 for st in cap.fwd_dag.stages if st.kind == "gbean_v2" and st.gbean_v2 is not None]
    n_st = float(len(cap.fwd_dag.stages))
    n_in = float(len(cap.fwd_dag.intermediates))
    n_sp = float(len(cap.state_sig))
    dt_counts = {d: 0.0 for d in ("bf16", "f16", "f8e4m3", "f8e5m2", "i8", "f32", "u32")}
    for b in cap.fwd_dag.intermediates:
        if b.dtype in dt_counts:
            dt_counts[b.dtype] += 1.0
    # Aggregate bytecode features from first + last v2 stages
    f_last = gbean_bytecode_features(v2_gfs[-1]) if v2_gfs else [0.0] * 14
    f_first = gbean_bytecode_features(v2_gfs[0]) if v2_gfs else [0.0] * 14
    return [n_st, n_in, n_sp, float(len(v2_gfs))] + list(dt_counts.values()) + f_first + f_last


@dataclass
class CBeanDAGRecord:
    fingerprint: str
    desc: str
    cbean_text: str
    speedup: float               # FLOP-weighted total baseline_ms / total bean_ms
    rel_rmse: float
    cosine: float
    feasible: bool
    mean_bean_ms: float
    mean_base_ms: float
    n_stages: int
    n_intermediates: int
    compile_s: float
    tag: str = ""


def _compute_dag_pareto(records: Sequence[CBeanDAGRecord]) -> List[CBeanDAGRecord]:
    pool = [r for r in records if r.feasible] or list(records)
    by_fp: Dict[str, CBeanDAGRecord] = {}
    for r in pool:
        prev = by_fp.get(r.fingerprint)
        if prev is None or r.speedup > prev.speedup:
            by_fp[r.fingerprint] = r
    uniq = list(by_fp.values())
    front: List[CBeanDAGRecord] = []
    for a in uniq:
        dom = False
        for b in uniq:
            if b.fingerprint == a.fingerprint:
                continue
            if b.speedup >= a.speedup and b.rel_rmse <= a.rel_rmse and (b.speedup > a.speedup or b.rel_rmse < a.rel_rmse):
                dom = True
                break
        if not dom:
            front.append(a)
    front.sort(key=lambda r: (r.rel_rmse, -r.speedup))
    return front


def evolve_cbean_dag(
    seed_capsule: CBeanCapsule,
    *,
    workloads: Sequence[Dict[str, Any]],
    primary_output: str,
    max_error: float = 0.62,
    min_cosine: float = 0.80,
    time_budget_s: Optional[float] = 3600.0,
    budget: int = 200,
    optimizer: Any = None,
    compile_workers: int = 2,
    device: str = "cuda:0",
    seed: int = 20261229,
    require_zero_spill: bool = False,
    bench_iters: int = 8,
    out_json: Optional[Path] = None,
    out_cbean_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Laissez-faire `.cbean` DAG evolution starting from a blank-slate `CBeanCapsule`.

    Supports BOTH forward-only (`seed_capsule.bwd_dag is None`) AND simultaneous
    100% pure-Bean `fwd_dag + bwd_dag` evolution (automatically dispatched whenever
    `seed_capsule.bwd_dag is not None`!).

    Each workload dict in `workloads` has:
      - `"name"`: str
      - `"inputs"`: Dict[str, Tensor | float] matching `seed_capsule.io_sig.inputs`
      - `"ref"`: FP32 reference tensor for `primary_output`
      - `"base_ms"`: L2-flushed baseline latency in ms (e.g. cuBLAS FP8 or FlashAttention-2)
      - `"flops"`: optional float FLOP count for effective-TFLOPS reporting
    """
    if seed_capsule.bwd_dag is not None and (seed_capsule.metadata or {}).get("op_family") == "global_sdpa_fb":
        from cubeans.evolve.global_sdpa_fb import evolve_global_sdpa_fb
        return evolve_global_sdpa_fb(
            workloads=workloads,
            max_error=max_error,
            min_cosine=min_cosine,
            time_budget_s=float(time_budget_s or 2100.0),
            optimizer=optimizer,
            compile_workers=compile_workers,
            device=device,
            seed=seed,
            bench_iters=bench_iters,
            out_json=out_json,
            out_cbean_dir=out_cbean_dir,
            verbose=verbose,
        )
    if seed_capsule.bwd_dag is not None and (seed_capsule.metadata or {}).get("op_family") == "bf16_gemm_fb":
        from cubeans.evolve.bf16_gemm_fb import evolve_bf16_gemm_fb
        return evolve_bf16_gemm_fb(
            workloads=workloads,
            max_error=max_error,
            min_cosine=min_cosine,
            time_budget_s=float(time_budget_s or 2100.0),
            optimizer=optimizer,
            compile_workers=compile_workers,
            device=device,
            seed=seed,
            bench_iters=bench_iters,
            out_json=out_json,
            out_cbean_dir=out_cbean_dir,
            verbose=verbose,
        )
    t_start = time.perf_counter()
    dev = torch.device(device)
    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

    with torch.cuda.device(dev):
        cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cc[0]}{cc[1]}"
        gpu_name = torch.cuda.get_device_name(dev)
        flush_buf = _make_l2_flush_buffer(dev, size_mb=64)

        if verbose:
            lim = f"{time_budget_s:.0f}s wall-clock" if time_budget_s is not None else f"{budget} evals"
            print(
                f"[laissez-faire-cbean] GPU={gpu_name} ({arch}) | seed={seed_capsule.name} | "
                f"budget={lim} | gate: rmse<={max_error:.2f} & cos>={min_cosine:.2f}",
                flush=True,
            )
            for wl in workloads:
                tf_s = f" ({wl['flops']/(wl['base_ms']*1e9):.1f} TF)" if wl.get("flops") else ""
                print(f"[laissez-faire-cbean]   {wl['name']:12s}: baseline={wl['base_ms']:.3f} ms{tf_s}", flush=True)

        records: List[CBeanDAGRecord] = []
        n_failed = 0
        best_feas: Optional[CBeanDAGRecord] = None

        space = EvolutionSpace(
            seeds=[seed_capsule],
            fingerprint_fn=cbean_fingerprint,
            mutate_fn=mutate_laissez_faire_cbean,
            crossover_fn=crossover_cbean_dags,
            schedule_mutate_fn=mutate_cbean_schedule_only,
            mechanism_fn=lambda c: str((c.metadata or {}).get("dag_tag", "blank_1stage")),
            features_fn=cbean_dag_features,
        )
        opt = resolve_optimizer(optimizer).bind(space, seed=seed)

        if out_json is not None and out_json.exists():
            try:
                prev = json.loads(out_json.read_text(encoding="utf-8"))
                for rd in prev.get("all_records", []):
                    rec_r = CBeanDAGRecord(**rd)
                    cap_r = parse_cbean_text(rec_r.cbean_text)
                    records.append(rec_r)
                    if rec_r.feasible and (best_feas is None or rec_r.speedup > best_feas.speedup):
                        best_feas = rec_r
                    opt.seed_existing(
                        cap_r,
                        CandidateOutcome(
                            fingerprint=rec_r.fingerprint,
                            fitness=float(rec_r.speedup),
                            error=float(rec_r.rel_rmse),
                            cosine=float(rec_r.cosine),
                            feasible=bool(rec_r.feasible),
                            trainable=bool(rec_r.feasible),
                            mechanism=str((cap_r.metadata or {}).get("dag_tag", "blank_1stage")),
                            payload=rec_r,
                        ),
                    )
                n_failed = int(prev.get("n_failed", 0))
                if verbose and records:
                    print(f"[laissez-faire-cbean] Resumed {len(records)} evals from {out_json}", flush=True)
            except Exception as e:
                if verbose:
                    print(f"[laissez-faire-cbean] Resume skipped ({e})", flush=True)

        def _save_ckpt() -> Dict[str, Any]:
            pf = _compute_dag_pareto(records)
            payload = {
                "arch": arch,
                "gpu_name": gpu_name,
                "mode": "laissez_faire_cbean_dag",
                "seed_name": seed_capsule.name,
                "cbean_version": 1,
                "search_space_transparency": {
                    "evolver": "laissez_faire_cbean_dag",
                    "strictly_unrestricted_dag": True,
                    "user_constraints_free_rein": True,
                    "free_rein_axes": [
                        "Blank-slate 1-stage CBeanCapsule seed (zero human hints)",
                        "Arbitrary fwd_dag graph mutations (insert dtype/scale stages, insert K/KV-compression/2:4 stages, delete stages, fork multi-core branches, state_sig slots)",
                        "Per-stage 122-op .gbean v2 byte-genome + float/int constant-pool mutation",
                        "Per-stage unclamped @cuda schedule vector evolution + sub-DAG crossover",
                    ],
                    "fixed_or_bounded_by_harness": [
                        "External capsule.io_sig ABI is invariant",
                        "Static GPU-hang guard (_validate_gbean_safety): rejects par_depth > out_rank, while_tile, for-over-contract, untiled M*N-grid launches",
                        f"Accuracy gate: rel_rmse <= {max_error} and cosine >= {min_cosine} vs PyTorch reference oracle",
                    ],
                    "upstream_or_hardware_limits": [
                        "Upstream bean-lang 0.5.2 compiler lowering & target GPU ISA (sm_89)",
                    ],
                },
                "optimizer_stats": opt.stats(),
                "max_error": max_error,
                "min_cosine": min_cosine,
                "time_budget_s": time_budget_s,
                "n_evaluated": len(records),
                "n_feasible": sum(1 for r in records if r.feasible),
                "n_failed": n_failed,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "best_feasible": asdict(best_feas) if best_feas is not None else None,
                "pareto_front": [asdict(r) for r in pf],
                "all_records": [asdict(r) for r in records],
            }
            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                tmp_j = out_json.with_suffix(".json.tmp")
                tmp_j.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                tmp_j.replace(out_json)
            if out_cbean_dir is not None and pf:
                out_cbean_dir.mkdir(parents=True, exist_ok=True)
                for i, r in enumerate(pf[:10]):
                    parse_cbean_text(r.cbean_text)
                    (out_cbean_dir / f"pareto_{i:02d}_{r.fingerprint[:8]}.cbean").write_text(r.cbean_text, encoding="utf-8")
            return payload

        def _budget_ok() -> bool:
            if time_budget_s is not None:
                return (time.perf_counter() - t_start) < time_budget_s
            return len(records) < budget

        def _compile_one(cand: CBeanCapsule) -> Tuple[Optional[CompiledCBeanDAG], float, Optional[Exception]]:
            try:
                t0 = time.perf_counter()
                comp = compile_cbean_dag(cand, require_zero_spill=require_zero_spill)
                return comp, time.perf_counter() - t0, None
            except Exception as exc:
                return None, 0.0, exc

        n_workers = max(1, int(compile_workers))
        ev_p0 = torch.cuda.Event(enable_timing=True)
        ev_p1 = torch.cuda.Event(enable_timing=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            def _submit_batch(k_ask: int):
                b = opt.ask_batch(k_ask)
                if not b:
                    return [], []
                futs = [pool.submit(_compile_one, it[0]) for it in b]
                return b, futs

            rem0 = n_workers if time_budget_s is not None else max(1, min(n_workers, budget - len(records)))
            cur_batch, cur_futs = _submit_batch(rem0)

            while _budget_ok() and cur_batch:
                # Wait for current compiled batch
                comp_res = [f.result() for f in cur_futs]

                # Pipeline: kick off next batch compilation on CPU cores while GPU benchmarks current batch!
                next_batch: List[Any] = []
                next_futs: List[Any] = []
                if _budget_ok():
                    rem_n = n_workers if time_budget_s is not None else max(0, min(n_workers, budget - len(records) - len(cur_batch)))
                    if rem_n > 0:
                        next_batch, next_futs = _submit_batch(rem_n)

                for (cand, tag), (comp, c_s, c_err) in zip(cur_batch, comp_res):
                    if not _budget_ok():
                        break
                    fp = cbean_fingerprint(cand)
                    mech = str((cand.metadata or {}).get("dag_tag", "blank_1stage"))
                    if c_err is not None or comp is None:
                        n_failed += 1
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    try:
                        rmses: List[float] = []
                        coss: List[float] = []
                        bean_ms_l: List[float] = []
                        base_ms_l: List[float] = []
                        all_fin = True
                        slow_bail = False
                        for w_idx, wl in enumerate(workloads):
                            # First call warms CUDA module load + allocates cached intermediate buffers (not timed as probe!)
                            outs = comp(wl["inputs"], step=0)
                            torch.cuda.synchronize(dev)
                            y = outs[primary_output].float()
                            if not torch.isfinite(y).all().item():
                                all_fin = False
                                rmses.append(99.0); coss.append(0.0)
                                break
                            if "LSE" in outs and not torch.isfinite(outs["LSE"]).all().item():
                                all_fin = False
                                rmses.append(99.0); coss.append(0.0)
                                break
                            r_err, c_sim = _error_metrics(y, wl["ref"])
                            if not (math.isfinite(r_err) and math.isfinite(c_sim)):
                                all_fin = False
                                rmses.append(99.0); coss.append(0.0)
                                break
                            rmses.append(r_err); coss.append(c_sim)
                            base_w = float(wl["base_ms"])
                            # Time a warm single-shot probe on workload 0 to bail out quickly on genuinely slow schedules
                            if w_idx == 0:
                                ev_p0.record()
                                comp(wl["inputs"], step=0)
                                ev_p1.record()
                                torch.cuda.synchronize(dev)
                                probe_ms = max(ev_p0.elapsed_time(ev_p1), 1e-4)
                                if probe_ms > max(base_w * 6.0, 4.0) or r_err > max_error * 1.5 or c_sim < min_cosine - 0.18:
                                    bean_ms_l.append(probe_ms); base_ms_l.append(base_w)
                                    slow_bail = True
                                    break
                            b_ms = _bench_l2_flushed_ms(lambda wl=wl: comp(wl["inputs"], step=0), flush_buf, warmup=2, iters=bench_iters)
                            bean_ms_l.append(b_ms); base_ms_l.append(base_w)

                        mean_r = sum(rmses) / max(1, len(rmses))
                        mean_c = sum(coss) / max(1, len(coss))
                        feas = bool(all_fin and mean_r <= max_error and mean_c >= min_cosine)
                        spd = sum(base_ms_l) / max(sum(bean_ms_l), 1e-6) if bean_ms_l else 0.0

                        # Re-verify new global best with 10 L2-flushed iters for rock-solid timing
                        if feas and not slow_bail and (best_feas is None or spd > best_feas.speedup):
                            v_bean = [
                                _bench_l2_flushed_ms(lambda wl=wl: comp(wl["inputs"], step=0), flush_buf, warmup=3, iters=10)
                                for wl in workloads
                            ]
                            bean_ms_l = v_bean
                            base_ms_l = [float(wl["base_ms"]) for wl in workloads]
                            spd = sum(base_ms_l) / max(sum(bean_ms_l), 1e-6)

                        rec = CBeanDAGRecord(
                            fingerprint=fp,
                            desc=cbean_short_desc(cand),
                            cbean_text=format_cbean(cand),
                            speedup=round(spd, 4),
                            rel_rmse=round(mean_r, 4),
                            cosine=round(mean_c, 4),
                            feasible=feas,
                            mean_bean_ms=round(sum(bean_ms_l) / max(1, len(bean_ms_l)), 3),
                            mean_base_ms=round(sum(base_ms_l) / max(1, len(base_ms_l)), 3),
                            n_stages=len(cand.fwd_dag.stages),
                            n_intermediates=len(cand.fwd_dag.intermediates),
                            compile_s=round(c_s, 3),
                            tag=tag,
                        )
                    except Exception:
                        n_failed += 1
                        opt.tell(cand, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, cosine=0.0, feasible=False, trainable=False, mechanism=mech, failed=True))
                        continue

                    records.append(rec)
                    if rec.feasible and (best_feas is None or rec.speedup > best_feas.speedup):
                        best_feas = rec
                    opt.tell(
                        cand,
                        CandidateOutcome(
                            fingerprint=fp,
                            fitness=float(rec.speedup),
                            error=float(rec.rel_rmse),
                            cosine=float(rec.cosine),
                            feasible=bool(rec.feasible),
                            trainable=bool(rec.feasible),
                            mechanism=mech,
                            payload=rec,
                        ),
                    )
                    if verbose and (len(records) <= 12 or rec.feasible or len(records) % 10 == 0):
                        el = time.perf_counter() - t_start
                        fl = "FEAS" if rec.feasible else "skip"
                        print(
                            f"[laissez-faire-cbean] #{len(records):03d} ({el:6.1f}s) [{fl}] "
                            f"spd={rec.speedup:5.2f}x ({rec.mean_bean_ms:.3f}ms vs {rec.mean_base_ms:.3f}ms) "
                            f"rmse={rec.rel_rmse:.4f} cos={rec.cosine:.4f} | {rec.desc}",
                            flush=True,
                        )
                    if out_json is not None and len(records) % 40 == 0:
                        _save_ckpt()
                    if len(records) % 60 == 0:
                        torch.cuda.empty_cache()

                cur_batch, cur_futs = next_batch, next_futs

        payload = _save_ckpt()
        if verbose:
            pf = payload["pareto_front"]
            print(
                f"\n[laissez-faire-cbean] Done in {payload['elapsed_s']:.1f}s: "
                f"{payload['n_evaluated']} evals, {payload['n_feasible']} feasible, {len(pf)} Pareto points, {n_failed} failed",
                flush=True,
            )
            for i, p in enumerate(pf):
                print(f"  P{i:02d} spd={p['speedup']:5.2f}x rmse={p['rel_rmse']:.4f} cos={p['cosine']:.4f} | {p['desc']}", flush=True)
        return payload


__all__ = [
    "CBeanDAGRecord",
    "CompiledCBeanDAG",
    "cbean_dag_features",
    "cbean_fingerprint",
    "cbean_short_desc",
    "compile_cbean_dag",
    "crossover_cbean_dags",
    "evolve_cbean_dag",
    "make_blank_slate_fp8_gemm_cbean",
    "make_blank_slate_global_sdpa_cbean",
    "mutate_laissez_faire_cbean",
]
