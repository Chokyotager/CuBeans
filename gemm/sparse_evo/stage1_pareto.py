"""Stage 1: Standalone Dynamic BF16 -> BF16 Sparse GEMM Pareto Evolver (`gemm/sparse_evo/stage1_pareto.py`).

Evolves 100% pure-Bean sparse & compute-packed `bf16 -> bf16` GEMM kernels directly on GPU
across dynamic `(Fwd, dX, dW)` training shapes and realistic heavy-tailed training tensor
distributions, minimizing BOTH:
  1. End-to-end cold-L2 GPU latency (`ms`, paired A/B against `cuBLAS BF16`), AND
  2. Approximation error (`rel_rmse` and `1 - cosine_sim`) relative to FP32-accumulated exact `A @ B^T`.

Maintains a non-dominated 2D Pareto archive `(speedup_vs_bf16, rel_rmse)` plus diversity-preserving
MAP-Elites niches across error buckets so evolution simultaneously discovers:
  - Ultra-accurate fast kernels (`rel_rmse < 0.05`..`0.15`, e.g. for `Fwd` / `dX`), and
  - Aggressive high-multiplier sparse kernels (`rel_rmse ~ 0.25`..`0.65`, e.g. for `dW` or noisy steps).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from gemm.sparse_evo.genome import SparseGEMMGenome, seed_population
from gemm.sparse_evo.synthesizer import CompiledSparseGEMM, compile_sparse_genome

PORTFOLIOS_DIR = Path(__file__).resolve().parent.parent / "portfolios"

# Default canonical Transformer training GEMM trio: (role, M, N, K)
DEFAULT_TRAINING_SHAPES: Tuple[Tuple[str, int, int, int], ...] = (
    ("fwd_mlp_up", 2048, 4096, 1536),
    ("fwd_sq",     2048, 2048, 2048),
    ("bwd_dw",     1536, 4096, 2048),
)


@dataclass
class ShapeMetrics:
    role: str
    shape: Tuple[int, int, int]
    cublas_ms: float
    bean_ms: float
    speedup: float
    rel_rmse: float
    cosine_sim: float
    effective_tflops: float


@dataclass
class Stage1CandidateRecord:
    fingerprint: str
    desc: str
    genome: Dict[str, Any]
    geomean_speedup: float
    mean_rel_rmse: float
    mean_cosine_sim: float
    mean_bean_ms: float
    mean_cublas_ms: float
    ops_per_bf16_flop: float
    effective_tflops: float
    per_shape: List[Dict[str, Any]]
    compile_s: float
    tag: str = "EVO"


@dataclass
class Stage1ParetoResult:
    arch: str
    gpu_name: str
    shapes: List[Tuple[str, int, int, int]]
    n_evaluated: int
    n_failed: int
    elapsed_s: float
    pareto_front: List[Stage1CandidateRecord]
    all_records: List[Stage1CandidateRecord]
    report_path: Optional[str] = None
    export_dir: Optional[str] = None


def _make_l2_flush_buffer(device: torch.device, size_mb: int = 80) -> torch.Tensor:
    return torch.empty((size_mb * 1024 * 1024 // 4,), device=device, dtype=torch.int32)


def _bench_l2_flushed_ms(
    fn: Callable[[], Any],
    flush_buf: torch.Tensor,
    *,
    warmup: int = 3,
    iters: int = 12,
) -> float:
    """Measure GPU latency with L2 flushed before every timed call (cold-L2 honest timing)."""
    with torch.no_grad():
        for _ in range(warmup):
            flush_buf.zero_()
            fn()
        torch.cuda.synchronize()
        total_ms = 0.0
        for _ in range(iters):
            flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            total_ms += float(s.elapsed_time(e))
    return total_ms / float(iters)


def make_realistic_training_pair(
    M: int,
    N: int,
    K: int,
    *,
    role: str = "fwd",
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic dynamic BF16 training matrices `(A[M,K], B[N,K])`.

    Real Transformer training activations/weights/gradients are NOT uniform i.i.d. Gaussians:
      - Activations (`A`) exhibit structured channel-magnitude skew (heavy-tailed channels + token norm variance).
      - Weights (`B`) exhibit moderate row/col spectrum decay + heavy tails.
      - Gradients (`dY` in `bwd_*`) exhibit sparse high-energy tokens and structured channel skew.
    """
    g = torch.Generator(device=device).manual_seed(seed * 997 + M * 13 + N * 7 + K)
    # Power-law channel spectrum (mimics real LLM RMSNorm/SwiGLU hidden states!)
    k_ranks = torch.arange(1, K + 1, device=device, dtype=torch.float32)
    perm_k = torch.randperm(K, generator=g, device=device)
    # Channel scale: 20% heavy channels carry ~65-75% of energy (realistic Transformer activations)
    ch_scale = (k_ranks.pow(-0.45))[perm_k]
    ch_scale = ch_scale / ch_scale.pow(2).mean().sqrt()

    row_scale_a = torch.exp(0.35 * torch.randn((M, 1), generator=g, device=device))
    A = (torch.randn((M, K), generator=g, device=device) * (0.04 * ch_scale.unsqueeze(0)) * row_scale_a).to(torch.bfloat16)

    if role.startswith("bwd"):
        # Gradients have stronger token/channel sparsity
        tok_mask = (torch.rand((M, 1), generator=g, device=device) < 0.75).to(torch.float32) * 0.85 + 0.15
        A = (A.float() * tok_mask).to(torch.bfloat16)

    # Weights have milder spectral skew correlated with channels
    w_ch = (0.65 + 0.35 * ch_scale).unsqueeze(0)
    B = (torch.randn((N, K), generator=g, device=device) * (0.035 * w_ch)).to(torch.bfloat16)
    return A.contiguous(), B.contiguous()


def _error_metrics(cand: torch.Tensor, ref_f32: torch.Tensor) -> Tuple[float, float]:
    cf = cand.detach().float()
    if not torch.isfinite(cf).all():
        return float("inf"), 0.0
    ref_norm = float(ref_f32.norm().item()) + 1e-8
    rel_rmse = float((cf - ref_f32).norm().item() / ref_norm)
    cos = float(F.cosine_similarity(cf.reshape(-1), ref_f32.reshape(-1), dim=0).item())
    return rel_rmse, cos


def compute_pareto_front(records: Sequence[Stage1CandidateRecord]) -> List[Stage1CandidateRecord]:
    """Return non-dominated 2D Pareto frontier: maximize `geomean_speedup`, minimize `mean_rel_rmse`."""
    valid = [r for r in records if math.isfinite(r.mean_rel_rmse) and r.geomean_speedup > 0]
    # Sort by ascending error, then descending speedup
    valid.sort(key=lambda r: (r.mean_rel_rmse, -r.geomean_speedup))
    front: List[Stage1CandidateRecord] = []
    best_speedup = -1.0
    for r in valid:
        if r.geomean_speedup > best_speedup + 1e-4:
            front.append(r)
            best_speedup = r.geomean_speedup
    return front


class Stage1Evaluator:
    """Evaluates any `SparseGEMMGenome` on GPU across canonical training shapes vs cuBLAS BF16."""

    def __init__(
        self,
        shapes: Sequence[Tuple[str, int, int, int]] = DEFAULT_TRAINING_SHAPES,
        *,
        device: str = "cuda:0",
        seed: int = 2026,
        require_zero_spill: bool = False,
        bench_iters: int = 10,
    ) -> None:
        self.device = torch.device(device)
        self.shapes = list(shapes)
        self.require_zero_spill = require_zero_spill
        self.bench_iters = bench_iters
        self.flush_buf = _make_l2_flush_buffer(self.device, size_mb=80)

        self.workloads: List[Dict[str, Any]] = []
        with torch.cuda.device(self.device):
            for idx, (role, M, N, K) in enumerate(self.shapes):
                A, B = make_realistic_training_pair(M, N, K, role=role, seed=seed + idx, device=self.device)
                with torch.no_grad():
                    ref_f32 = (A.float() @ B.float().t()).contiguous()
                cublas_ms = _bench_l2_flushed_ms(
                    lambda A=A, B=B: torch.mm(A, B.t()),
                    self.flush_buf,
                    warmup=4,
                    iters=max(12, bench_iters),
                )
                self.workloads.append({
                    "role": role,
                    "shape": (M, N, K),
                    "A": A,
                    "B": B,
                    "ref_f32": ref_f32,
                    "cublas_ms": cublas_ms,
                })

    def evaluate(self, genome: SparseGEMMGenome, *, tag: str = "EVO") -> Stage1CandidateRecord:
        with torch.cuda.device(self.device):
            t0 = time.perf_counter()
            compiled = compile_sparse_genome(genome, require_zero_spill=self.require_zero_spill)
            compile_s = time.perf_counter() - t0

            per_shape: List[ShapeMetrics] = []
            for s_idx, wl in enumerate(self.workloads):
                M, N, K = wl["shape"]
                A, B, ref_f32 = wl["A"], wl["B"], wl["ref_f32"]
                cublas_ms = wl["cublas_ms"]

                with torch.no_grad():
                    out = compiled(A, B, step=s_idx)
                    if out.dtype != torch.bfloat16 or tuple(out.shape) != (M, N):
                        raise RuntimeError(f"Contract violation: expected bf16[{(M, N)}], got {out.dtype}{tuple(out.shape)}")
                    rel_rmse, cos = _error_metrics(out, ref_f32)
                    if not math.isfinite(rel_rmse):
                        raise RuntimeError("Non-finite output produced")

                bean_ms = _bench_l2_flushed_ms(
                    lambda A=A, B=B, s_idx=s_idx: compiled(A, B, step=s_idx),
                    self.flush_buf,
                    warmup=2,
                    iters=self.bench_iters,
                )
                speedup = cublas_ms / max(bean_ms, 1e-6)
                eff_tflops = (2.0 * M * N * K) / (max(bean_ms, 1e-6) * 1e9)
                per_shape.append(ShapeMetrics(
                    role=wl["role"],
                    shape=(M, N, K),
                    cublas_ms=round(cublas_ms, 4),
                    bean_ms=round(bean_ms, 4),
                    speedup=round(speedup, 3),
                    rel_rmse=round(rel_rmse, 5),
                    cosine_sim=round(cos, 5),
                    effective_tflops=round(eff_tflops, 2),
                ))

            log_sp = sum(math.log(max(m.speedup, 1e-6)) for m in per_shape) / len(per_shape)
            geomean_sp = math.exp(log_sp)
            mean_err = sum(m.rel_rmse for m in per_shape) / len(per_shape)
            mean_cos = sum(m.cosine_sim for m in per_shape) / len(per_shape)
            mean_bms = sum(m.bean_ms for m in per_shape) / len(per_shape)
            mean_cms = sum(m.cublas_ms for m in per_shape) / len(per_shape)
            mean_tf = sum(m.effective_tflops for m in per_shape) / len(per_shape)

            return Stage1CandidateRecord(
                fingerprint=genome.fingerprint(),
                desc=genome.short_desc(),
                genome=genome.to_dict(),
                geomean_speedup=round(geomean_sp, 3),
                mean_rel_rmse=round(mean_err, 5),
                mean_cosine_sim=round(mean_cos, 5),
                mean_bean_ms=round(mean_bms, 4),
                mean_cublas_ms=round(mean_cms, 4),
                ops_per_bf16_flop=round(genome.ops_per_bf16_flop(), 2),
                effective_tflops=round(mean_tf, 2),
                per_shape=[asdict(m) for m in per_shape],
                compile_s=round(compile_s, 3),
                tag=tag,
            )


def _sparse_genome_mechanism(g: SparseGEMMGenome) -> str:
    return f"{len(g.branches)}b_" + "+".join(sorted({f"{b.mechanism}_{b.compute_dtype}" for b in g.branches}))


def _sparse_genome_features(g: SparseGEMMGenome) -> List[float]:
    b0 = g.branches[0]
    mechs = ("dense", "k_fold", "k_energy", "k_stride", "block_diag", "m_gather")
    dts = ("bf16", "f16", "i8", "f8e4m3")
    return (
        [float(len(g.branches)), float(g.ops_per_bf16_flop())]
        + [1.0 if b0.mechanism == m else 0.0 for m in mechs]
        + [1.0 if b0.compute_dtype == d else 0.0 for d in dts]
        + [
            float(b0.k_keep),
            float(b0.fold_factor),
            float(b0.groups),
            float(b0.m_keep),
            float(b0.quant_clip),
            float(b0.schedule.tile_m),
            float(b0.schedule.tile_n),
            float(b0.schedule.tile_k),
            float(b0.schedule.pipe_stages),
        ]
    )


def run_stage1_pareto_evolution(
    *,
    budget: int = 36,
    optimizer: Any = None,
    shapes: Sequence[Tuple[str, int, int, int]] = DEFAULT_TRAINING_SHAPES,
    device: str = "cuda:0",
    seed: int = 20261223,
    require_zero_spill: bool = False,
    bench_iters: int = 10,
    out_json: Optional[Path] = None,
    export_gbean_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Stage1ParetoResult:
    """Run Stage 1 Pure-Bean Sparse GEMM 2D Pareto evolution powered by `EvolutionaryOptimizer`."""
    from cubeans.evolve.optimizers import CandidateOutcome, EvolutionSpace, resolve_optimizer

    t_start = time.perf_counter()
    evaluator = Stage1Evaluator(
        shapes=shapes,
        device=device,
        seed=seed,
        require_zero_spill=require_zero_spill,
        bench_iters=bench_iters,
    )
    cap = torch.cuda.get_device_capability(evaluator.device)
    arch = f"sm_{cap[0]}{cap[1]}"
    gpu_name = torch.cuda.get_device_name(evaluator.device)

    if verbose:
        print(f"=== Stage 1: Pure-Bean Evolved Sparse BF16->BF16 GEMM ({gpu_name}, {arch}) ===", flush=True)
        for wl in evaluator.workloads:
            print(f"  Baseline cuBLAS BF16 [{wl['role']:10s}] {wl['shape']}: {wl['cublas_ms']:.4f} ms", flush=True)

    space = EvolutionSpace(
        seeds=list(seed_population()),
        fingerprint_fn=lambda g: g.fingerprint(),
        mutate_fn=lambda g, r: (SparseGEMMGenome.random(r) if r.random() < 0.15 else g.mutate(r)),
        crossover_fn=lambda a, b, r: SparseGEMMGenome.crossover(a, b, r),
        mechanism_fn=_sparse_genome_mechanism,
        features_fn=_sparse_genome_features,
    )
    opt = resolve_optimizer(optimizer).bind(space, seed=seed)

    records: List[Stage1CandidateRecord] = []
    n_failed = 0
    attempts = 0
    max_attempts = budget * 6

    while len(records) < budget and attempts < max_attempts:
        attempts += 1
        prop = opt.ask()
        if prop is None:
            break
        cand, tag = prop
        fp = cand.fingerprint()
        try:
            rec = evaluator.evaluate(cand, tag=tag.upper()[:4])
            records.append(rec)
            opt.tell(
                cand,
                CandidateOutcome(
                    fingerprint=fp,
                    fitness=float(rec.geomean_speedup),
                    error=float(rec.mean_rel_rmse),
                    cosine=float(rec.mean_cosine_sim),
                    feasible=(rec.mean_rel_rmse <= 0.50),
                    mechanism=_sparse_genome_mechanism(cand),
                    payload=rec,
                ),
            )
            if verbose:
                print(
                    f"[{rec.tag:4s} {len(records):2d}/{budget}] "
                    f"sp={rec.geomean_speedup:5.2f}x ({rec.mean_bean_ms:6.4f}ms) | "
                    f"rmse={rec.mean_rel_rmse:6.4f} cos={rec.mean_cosine_sim:6.4f} | "
                    f"pack={rec.ops_per_bf16_flop:5.1f}x | {rec.desc}",
                    flush=True,
                )
        except Exception as exc:
            n_failed += 1
            opt.tell(
                cand,
                CandidateOutcome(
                    fingerprint=fp,
                    fitness=0.0,
                    error=99.0,
                    cosine=0.0,
                    feasible=False,
                    mechanism=_sparse_genome_mechanism(cand),
                    failed=True,
                ),
            )
            if verbose:
                msg = str(exc).splitlines()[0][:90]
                print(f"[FAIL {n_failed:2d}] {cand.short_desc()} -> {msg}", flush=True)

    pareto_front = compute_pareto_front(records)
    elapsed_s = time.perf_counter() - t_start

    if verbose:
        print(f"\n=== Stage 1 Pareto Frontier ({len(pareto_front)} non-dominated pure-Bean kernels in {elapsed_s:.1f}s) ===")
        for i, r in enumerate(pareto_front):
            print(
                f"  #{i+1:2d} sp={r.geomean_speedup:5.2f}x ({r.effective_tflops:6.1f} eff-TFLOPS) | "
                f"rmse={r.mean_rel_rmse:6.4f} cos={r.mean_cosine_sim:6.4f} | "
                f"pack={r.ops_per_bf16_flop:5.1f}x | {r.desc}"
            )

    # Export JSON portfolio
    report_p = out_json or (PORTFOLIOS_DIR / f"sparse_evo_stage1_{arch}.json")
    report_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "gpu_name": gpu_name,
        "optimizer_stats": opt.stats(),
        "shapes": [list(s) for s in shapes],
        "n_evaluated": len(records),
        "n_failed": n_failed,
        "elapsed_s": round(elapsed_s, 2),
        "pareto_front": [asdict(r) for r in pareto_front],
        "all_records": [asdict(r) for r in records],
    }
    report_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Export top Pareto kernels to `.bean` + `.gbean` v2 artifacts
    exp_dir = export_gbean_dir or (PORTFOLIOS_DIR / f"sparse_evo_gbean_{arch}")
    for i, r in enumerate(pareto_front[:8]):
        try:
            comp = compile_sparse_genome(SparseGEMMGenome.from_dict(r.genome), require_zero_spill=require_zero_spill)
            comp.export_gbean_v2(exp_dir / f"pareto_{i:02d}_{r.fingerprint}")
        except Exception:
            pass

    if verbose:
        print(f"Saved Stage 1 portfolio -> {report_p}")
        print(f"Exported Pareto .bean/.gbean v2 artifacts -> {exp_dir}")

    return Stage1ParetoResult(
        arch=arch,
        gpu_name=gpu_name,
        shapes=list(shapes),
        n_evaluated=len(records),
        n_failed=n_failed,
        elapsed_s=round(elapsed_s, 2),
        pareto_front=pareto_front,
        all_records=records,
        report_path=str(report_p),
        export_dir=str(exp_dir),
    )
