"""Native `.gbean v2` Constant-Pool & ISA-Expanded Sparse GEMM Evolver (`gemm/sparse_evo/gbean_evolve.py`).

Wires Bean v0.5.2's native `.gbean v2` evolutionary primitives directly into CuBeans:
  - Uses `bean_gbean_v2.mutate_v2_genome_full` (mutating `int_const_pool` with `0, 1` anchors
    alongside multi-scale log/additive `const_pool` perturbations) — zero local constant shims.
  - Unlocks `contract_view` and `contract_sp24` in `allowed_expand_ops` via
    `ISADictionary.full_universal(include_families=("operand_views", "sparse_24"))`.
  - Evaluates decoded `.gbean v2` candidates strictly on activation-calibrated `rel_l2_error`
    vs. end-to-end CUDA-Graph microseconds (`bench_cuda_graph_us`) against dense `cuBLASLt`
    and `torch.compile()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from cubeans.runtime.jit import compile_kernel, ensure_bean_on_path
from gemm.approx import _error_metrics
from gemm.gp_bean import bench_cuda_graph_us


V052_EXPAND_OPS: Tuple[str, ...] = (
    "contract",
    "contract_view",
    "contract_sp24",
    "cast_f8e4m3",
    "cast_f8e5m2",
    "cast_i8",
    "cast_bf16",
    "cast_f16",
    "cast_f32",
    "clamp_f",
    "mul_f",
    "add_f",
    "sub_f",
    "safe_idx",
)


@dataclass
class GBeanV2Candidate:
    name: str
    genes: List[int]
    isa_dict: Any
    const_pool: List[float]
    int_const_pool: List[int]
    bean_source: str
    gbean_text: str
    latency_us: float = float("inf")
    rel_l2_error: float = float("inf")
    cosine_sim: float = 0.0
    speedup_vs_cublas: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GBeanV2EvoResult:
    shape: Tuple[int, int, int]
    cublas_us: float
    torch_compile_us: Optional[float]
    evaluated: int
    wall_s: float
    pareto_front: List[GBeanV2Candidate]
    best_within_budget: Optional[GBeanV2Candidate]


def make_v052_mutation_config(
    *,
    p_const_mut: float = 0.25,
    p_int_const_mut: float = 0.20,
    const_log_sigma: float = 0.22,
    p_const_log_scale: float = 0.70,
    p_dict_expand: float = 0.08,
    allow_dict_mutation: bool = True,
) -> Any:
    """Create a Bean v0.5.2 `DictMutationConfig` tuned for smooth constant + ISA evolution."""
    ensure_bean_on_path()
    from bean_gbean_v2 import DictMutationConfig

    return DictMutationConfig(
        p_const_mut=p_const_mut,
        p_int_const_mut=p_int_const_mut,
        const_log_sigma=const_log_sigma,
        p_const_log_scale=p_const_log_scale,
        p_dict_expand=p_dict_expand,
        allow_dict_mutation=allow_dict_mutation,
    )


def mutate_v052_gbean_genome(
    genes: Sequence[int],
    isa_dict: Any,
    const_pool: Sequence[float],
    int_const_pool: Sequence[int],
    rng: random.Random,
    *,
    cfg: Optional[Any] = None,
    allowed_expand_ops: Sequence[str] = V052_EXPAND_OPS,
) -> Tuple[List[int], Any, List[float], List[int]]:
    """Apply one native Bean v0.5.2 `.gbean v2` mutation via `mutate_v2_genome_full`."""
    ensure_bean_on_path()
    from bean_gbean_v2 import mutate_v2_genome_full

    eff_cfg = cfg if cfg is not None else make_v052_mutation_config()
    return mutate_v2_genome_full(
        genes,
        isa_dict,
        const_pool,
        int_const_pool,
        rng,
        cfg=eff_cfg,
        allowed_expand_ops=allowed_expand_ops,
    )


def seed_gbean_v2_from_source(
    src: str,
    *,
    unlock_v052_families: bool = True,
) -> Dict[str, Any]:
    """Encode a `.bean` seed into a `.gbean v2` genome dict with optional v0.5.2 ISA families."""
    ensure_bean_on_path()
    from bean_ast import parse_bean_source
    from bean_gbean_v2 import encode_bean_to_gbean_v2

    prog = parse_bean_source(src)
    enc = encode_bean_to_gbean_v2(prog)
    if unlock_v052_families:
        d = enc["isa_dict"].copy()
        for op in ("contract_view", "contract_sp24"):
            if op not in d.active_op_names() and d.next_unused_local_id() is not None:
                d.add_entry(op, active=True)
        enc["isa_dict"] = d
    enc["program"] = prog
    return enc


def evolve_gbean_v2_sparse_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    seed_sources: Sequence[str],
    *,
    extra_tensors: Optional[Dict[str, torch.Tensor]] = None,
    extra_scalars: Optional[Dict[str, Any]] = None,
    extra_dims: Optional[Dict[str, int]] = None,
    budget: int = 24,
    max_rel_l2: float = 0.25,
    seed: int = 20261223,
    warmup: int = 5,
    iters: int = 25,
    use_cuda_graph: bool = True,
    benchmark_torch_compile: bool = False,
    cfg: Optional[Any] = None,
) -> GBeanV2EvoResult:
    """Evolve `.gbean v2` GEMM kernels directly using native `mutate_v2_genome_full` + CUDA-Graph Pareto eval."""
    ensure_bean_on_path()
    from bean_gbean import GBeanFile, format_bean, format_gbean_file
    from bean_gbean_v2 import decode_gbean_v2
    from bean_typecheck import typecheck_program

    t0 = time.perf_counter()
    rng = random.Random(seed)
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    extra_t = dict(extra_tensors or {})
    extra_s = dict(extra_scalars or {})
    extra_d = dict(extra_dims or {})

    with torch.no_grad():
        ref = F.linear(A, B)

    def _measure_us(fn):
        if use_cuda_graph:
            return bench_cuda_graph_us(fn, warmup=warmup, iters=iters)
        from gemm.approx import _bench_ms
        return _bench_ms(fn, warmup=warmup, iters=iters) * 1000.0

    cublas_us = _measure_us(lambda: F.linear(A, B))
    compile_us: Optional[float] = None
    if benchmark_torch_compile and hasattr(torch, "compile"):
        try:
            comp_fn = torch.compile(lambda x, w: F.linear(x, w), mode="default")
            compile_us = _measure_us(lambda: comp_fn(A, B))
        except Exception:
            compile_us = None

    eff_cfg = cfg if cfg is not None else make_v052_mutation_config()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cubeans_gbean_evo_"))

    # Seed population from provided v0.5.2 `.bean` templates
    seeds = [seed_gbean_v2_from_source(s, unlock_v052_families=True) for s in seed_sources]
    archive: List[GBeanV2Candidate] = []
    seen_srcs: set[str] = set()
    evaluated = 0

    def _eval_encoded(
        enc_prog: Any,
        genes: List[int],
        isa_dict: Any,
        cp: List[float],
        icp: List[int],
        tag: str,
    ) -> Optional[GBeanV2Candidate]:
        nonlocal evaluated
        try:
            dec = decode_gbean_v2(
                enc_prog.name,
                enc_prog.inputs,
                enc_prog.outputs,
                genes,
                isa_dict=isa_dict,
                const_pool=cp,
                int_const_pool=icp,
            )
            typecheck_program(dec)
            bsrc = format_bean(dec)
        except Exception:
            return None
        if bsrc in seen_srcs:
            return None
        seen_srcs.add(bsrc)

        sp = tmp_dir / f"{tag}_{evaluated}.bean"
        sp.write_text(bsrc, encoding="utf-8")
        try:
            kern = compile_kernel(sp, dtype="native", fp_contract="fast_math", require_zero_spill=False)
        except Exception:
            return None

        out_buf = torch.empty((M, N), device=A.device, dtype=torch.bfloat16)
        dims_map = {"M": M, "N": N, "K": K, **extra_d}
        tensor_map: Dict[str, Any] = {"A": A, "B": B, "C": out_buf, **extra_t, **extra_s}
        # Verify all required kernel params and dims are bound
        for pname, _pdt, _is_t, _is_out in kern.param_specs:
            if pname not in tensor_map:
                return None
        for dname in kern.dim_names:
            if dname not in dims_map:
                return None

        try:
            with torch.no_grad():
                kern.launch(tensor_map, dims_map)
            torch.cuda.synchronize()
            rl2, cos = _error_metrics(out_buf, ref)
            if not math.isfinite(rl2):
                return None
            lat_us = _measure_us(lambda _k=kern, _tm=tensor_map, _dm=dims_map: _k.launch(_tm, _dm))
        except Exception:
            return None

        evaluated += 1
        gf = GBeanFile(
            name=dec.name,
            inputs=dec.inputs,
            outputs=dec.outputs,
            genes=list(genes),
            schedules={},
            states=dec.states,
            oracles=dec.oracles,
            version=2,
            isa_dict=isa_dict,
            const_pool=list(cp),
            int_const_pool=list(icp),
        )
        return GBeanV2Candidate(
            name=f"{dec.name}_{evaluated}",
            genes=list(genes),
            isa_dict=isa_dict.copy(),
            const_pool=list(cp),
            int_const_pool=list(icp),
            bean_source=bsrc,
            gbean_text=format_gbean_file(gf),
            latency_us=round(lat_us, 2),
            rel_l2_error=round(rl2, 5),
            cosine_sim=round(cos, 5),
            speedup_vs_cublas=round(cublas_us / max(lat_us, 1e-3), 3),
        )

    # 1. Evaluate initial seeds
    for si, s in enumerate(seeds):
        if evaluated >= budget:
            break
        cand = _eval_encoded(s["program"], list(s["genes"]), s["isa_dict"], list(s["const_pool"]), list(s["int_const_pool"]), f"seed{si}")
        if cand is not None:
            archive.append(cand)

    # 2. Mutate using native Bean v0.5.2 `mutate_v2_genome_full`
    attempts = 0
    while evaluated < budget and attempts < budget * 6 and seeds:
        attempts += 1
        parent_seed = rng.choice(seeds)
        if archive and rng.random() < 0.7:
            par = rng.choice(archive)
            # Match parent signature to its seed program
            sig_match = [s for s in seeds if s["program"].name == par.name.rsplit("_", 1)[0]]
            p_prog = sig_match[0]["program"] if sig_match else parent_seed["program"]
            mg, md, mcp, micp = mutate_v052_gbean_genome(
                par.genes, par.isa_dict, par.const_pool, par.int_const_pool, rng, cfg=eff_cfg
            )
        else:
            p_prog = parent_seed["program"]
            mg, md, mcp, micp = mutate_v052_gbean_genome(
                parent_seed["genes"], parent_seed["isa_dict"], parent_seed["const_pool"], parent_seed["int_const_pool"], rng, cfg=eff_cfg
            )
        cand = _eval_encoded(p_prog, mg, md, mcp, micp, f"mut{attempts}")
        if cand is not None:
            archive.append(cand)

    # Extract strict 2D Pareto frontier on (latency_us, rel_l2_error)
    ordered = sorted(archive, key=lambda c: (c.latency_us, c.rel_l2_error))
    front: List[GBeanV2Candidate] = []
    best_err = float("inf")
    for c in ordered:
        if c.rel_l2_error < best_err - 1e-9:
            front.append(c)
            best_err = c.rel_l2_error

    eligible = [c for c in front if c.rel_l2_error <= max_rel_l2]
    best = min(eligible, key=lambda c: c.latency_us) if eligible else (front[-1] if front else None)

    return GBeanV2EvoResult(
        shape=(M, N, K),
        cublas_us=round(cublas_us, 2),
        torch_compile_us=round(compile_us, 2) if compile_us is not None else None,
        evaluated=evaluated,
        wall_s=round(time.perf_counter() - t0, 2),
        pareto_front=front,
        best_within_budget=best,
    )


__all__ = [
    "GBeanV2Candidate",
    "GBeanV2EvoResult",
    "V052_EXPAND_OPS",
    "evolve_gbean_v2_sparse_gemm",
    "make_v052_mutation_config",
    "mutate_v052_gbean_genome",
    "seed_gbean_v2_from_source",
]
