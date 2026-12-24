"""Stage 2: End-to-End Transformer Training Validation Harness (`gemm/sparse_evo/stage2_train.py`).

Validates Stage 1 evolved pure-Bean sparse `bf16 -> bf16` GEMM genomes inside a real,
honest, GEMM-dominated Transformer training loop:
  - Drop-in `EvolvedSparseLinear(nn.Module)` backed by `torch.autograd.Function` calling
    100% pure-Bean compiled kernels for `(Fwd, dX, dW)` (with optional asymmetric triples
    so `Fwd`, `dX`, and `dW` can each use distinct Pareto points — e.g. high-accuracy `Fwd`,
    more aggressive sparse `dW` — or a single unified genome!).
  - Pure-Bean 2D transpose kernel for `W^T`, `dY^T`, `X^T` in backward (zero handwritten CUDA!).
  - Non-GEMM ops (`RMSNorm`, `RoPE`, `SwiGLU`) are `@torch.compile`-fused and `AdamW(fused=True)`
    is identical for BOTH the `cuBLAS BF16` baseline and evolved pure-Bean candidates.
  - Measures **held-out validation loss (`val_loss` / `val_bpb`) at a fixed wall-clock GPU
    budget** AND **wall-clock compute multiplier** (`baseline_budget / time_to_reach_baseline_val_loss`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gemm.sparse_evo.genome import SparseGEMMGenome
from gemm.sparse_evo.free_rein import (
    GBeanFile,
    GBeanV2Pair,
    compile_gbean_v2,
    compile_gbean_v2_pair,
    gbean_v2_summary,
    parse_gbean_source,
)
from gemm.sparse_evo.joint_cbean import (
    CompiledJointCBean,
    JointTrainableCBean,
    compile_joint_cbean,
)
from gemm.sparse_evo.synthesizer import (
    CompiledSparseGEMM,
    _compile_bean_src,
    _launch_bean,
    compile_sparse_genome,
)


def _deserialize_any_genome(d: Dict[str, Any]) -> Any:
    if d.get("joint_trainable_cbean"):
        return JointTrainableCBean.from_dict(d)
    if d.get("gbean_v2_pair"):
        return GBeanV2Pair.from_dict(d)
    if "gbean_v2_text" in d:
        return parse_gbean_source(d["gbean_v2_text"])
    return SparseGEMMGenome.from_dict(d)


def _compile_any_genome(g: Any) -> Any:
    if g is None:
        return None
    if isinstance(g, JointTrainableCBean):
        return compile_joint_cbean(g)
    if isinstance(g, GBeanV2Pair):
        return compile_gbean_v2_pair(g)
    if isinstance(g, GBeanFile):
        return compile_gbean_v2(g)
    return compile_sparse_genome(g)


def _describe_any_genome(g: Any) -> str:
    if g is None:
        return "cuBLAS_bf16"
    if isinstance(g, JointTrainableCBean):
        return g.short_desc()
    if isinstance(g, GBeanV2Pair):
        return g.summary()
    if isinstance(g, GBeanFile):
        return f"{g.name}:{gbean_v2_summary(g)}"
    return g.short_desc()

PORTFOLIOS_DIR = Path(__file__).resolve().parent.parent / "portfolios"

_TRANSPOSE_KERNEL: Optional[Any] = None


def _get_bean_transpose() -> Any:
    global _TRANSPOSE_KERNEL
    if _TRANSPOSE_KERNEL is None:
        src = (
            "bean se_tr_bf16(X: bf16[R, C]) -> (Y: bf16[C, R]) {\n"
            "  par c in 0..C {\n"
            "    par r in 0..R {\n"
            "      Y[c, r] := X[r, c]\n"
            "    }\n"
            "  }\n"
            "}\n"
        )
        _TRANSPOSE_KERNEL = _compile_bean_src("se_tr_bf16", src, require_zero_spill=False)
    return _TRANSPOSE_KERNEL


def bean_transpose_bf16(X: torch.Tensor) -> torch.Tensor:
    """100% pure-Bean BF16 2D transpose `[R, C] -> [C, R]`."""
    Xc = X.contiguous()
    R, C = int(Xc.shape[0]), int(Xc.shape[1])
    Y = torch.empty((C, R), device=Xc.device, dtype=torch.bfloat16)
    _launch_bean(_get_bean_transpose(), (Xc.data_ptr(), Y.data_ptr()), {"R": R, "C": C})
    return Y


# ============================================================================
# 1. Pure-Bean Autograd Linear Layer (`Fwd`, `dX`, `dW` all pure-Bean!)
# ============================================================================

class SparseTrainingContext:
    """Holds compiled pure-Bean kernels for `(fwd, dx, dw)` + live training step counter."""

    def __init__(
        self,
        fwd_prog: Optional[CompiledSparseGEMM],
        dx_prog: Optional[CompiledSparseGEMM] = None,
        dw_prog: Optional[CompiledSparseGEMM] = None,
    ) -> None:
        self.fwd_prog = fwd_prog
        self.dx_prog = dx_prog if dx_prog is not None else fwd_prog
        self.dw_prog = dw_prog if dw_prog is not None else fwd_prog
        self.step: int = 0


class _PureBeanSparseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, tctx: SparseTrainingContext):
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        w2 = weight.contiguous()
        ctx.orig_shape = x.shape[:-1]
        ctx.tctx = tctx
        ctx.saved_q = {}
        if tctx.fwd_prog is None:
            y2 = torch.mm(x2, w2.t())
        elif isinstance(tctx.fwd_prog, CompiledJointCBean):
            y2, saved_q = tctx.fwd_prog.forward_with_ctx(x2, w2, step=tctx.step)
            ctx.saved_q = saved_q
        else:
            y2 = tctx.fwd_prog(x2, w2, step=tctx.step)
        ctx.save_for_backward(x2, w2)
        return y2.view(*ctx.orig_shape, w2.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w2 = ctx.saved_tensors
        tctx: SparseTrainingContext = ctx.tctx
        dy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        step = tctx.step

        if isinstance(tctx.fwd_prog, CompiledJointCBean):
            dx2, dw = tctx.fwd_prog.backward(x2, w2, dy2, ctx.saved_q, step=step)
            return dx2.view(*ctx.orig_shape, x2.shape[1]), dw, None

        # 1. dX = dY @ W  (in A @ B^T form: A = dY [M, N], B = W^T [K, N])
        if tctx.dx_prog is None:
            dx2 = torch.mm(dy2, w2)
        else:
            wt = bean_transpose_bf16(w2)
            dx2 = tctx.dx_prog(dy2, wt, step=step + 1)

        # 2. dW = dY^T @ X  (in A @ B^T form: A = dY^T [N, M], B = X^T [K, M])
        if tctx.dw_prog is None:
            dw = torch.mm(dy2.t(), x2)
        else:
            dyt = bean_transpose_bf16(dy2)
            xt = bean_transpose_bf16(x2)
            dw = tctx.dw_prog(dyt, xt, step=step + 2)

        return dx2.view(*ctx.orig_shape, x2.shape[1]), dw, None


class EvolvedSparseLinear(nn.Module):
    """Drop-in `nn.Linear(bias=False)` powered by evolved pure-Bean sparse GEMM kernels."""

    def __init__(self, in_features: int, out_features: int, tctx: SparseTrainingContext) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.tctx = tctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _PureBeanSparseLinearFn.apply(x, self.weight, self.tctx)


# ============================================================================
# 2. Honest GEMM-Dominated Transformer Training Benchmark
# ============================================================================

@torch.compile
def _fused_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


@torch.compile
def _fused_swiglu(gu: torch.Tensor) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


class _Block(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, tctx: SparseTrainingContext) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.n2 = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.qkv = EvolvedSparseLinear(dim, 3 * dim, tctx)
        self.o_proj = EvolvedSparseLinear(dim, dim, tctx)
        self.gu_proj = EvolvedSparseLinear(dim, 2 * mlp_dim, tctx)
        self.down_proj = EvolvedSparseLinear(mlp_dim, dim, tctx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = _fused_rmsnorm(x, self.n1)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        ).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(a)
        h2 = _fused_rmsnorm(x, self.n2)
        x = x + self.down_proj(_fused_swiglu(self.gu_proj(h2)))
        return x


class MiniSparseTransformer(nn.Module):
    """GEMM-dominated decoder-only Transformer (BF16) for Stage 2 wall-clock validation."""

    def __init__(
        self,
        *,
        vocab_size: int = 2048,
        dim: int = 1024,
        n_layers: int = 6,
        n_heads: int = 8,
        mlp_dim: int = 2560,
        tctx: SparseTrainingContext,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, dim, dtype=torch.bfloat16)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([_Block(dim, n_heads, mlp_dim, tctx) for _ in range(n_layers)])
        self.norm_f = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.lm_head = nn.Linear(dim, vocab_size, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        x = _fused_rmsnorm(x, self.norm_f)
        logits = self.lm_head(x)
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1))


def make_structured_lm_dataset(
    *,
    vocab_size: int = 2048,
    seq_len: int = 256,
    n_train: int = 256,
    n_val: int = 32,
    device: torch.device = torch.device("cuda"),
    seed: int = 1234,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a learnable structured Markov + phrase synthetic language dataset on GPU.

    Unlike random noise (where loss can't drop), a hierarchical bigram+trigram+motif corpus
    has rich structure so real gradient quality differences show up sharply in held-out `val_loss`.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Build deterministic phrase/Markov transition tables with enough entropy to drop smoothly
    next_tok = torch.randint(0, vocab_size, (vocab_size, 16), generator=g)
    motifs = torch.randint(0, vocab_size, (128, 16), generator=g)

    def _gen_split(n_seqs: int) -> torch.Tensor:
        out = torch.empty((n_seqs, seq_len + 1), dtype=torch.long)
        cur = torch.randint(0, vocab_size, (n_seqs,), generator=g)
        out[:, 0] = cur
        t = 1
        while t < seq_len + 1:
            if t + 16 <= seq_len + 1 and (t % 32 == 1):
                m_ids = torch.randint(0, 128, (n_seqs,), generator=g)
                out[:, t : t + 16] = motifs[m_ids]
                cur = out[:, t + 15]
                t += 16
            else:
                choice = torch.randint(0, 16, (n_seqs,), generator=g)
                nxt = next_tok[cur, choice]
                jump = torch.rand((n_seqs,), generator=g) < 0.15
                rand_t = torch.randint(0, vocab_size, (n_seqs,), generator=g)
                cur = torch.where(jump, rand_t, nxt)
                out[:, t] = cur
                t += 1
        return out.to(device=device)

    return _gen_split(n_train), _gen_split(n_val)


@dataclass
class Stage2RunResult:
    name: str
    fwd_desc: str
    dx_desc: str
    dw_desc: str
    val_loss: float
    val_loss_delta: float
    steps: int
    train_s: float
    ms_per_step: float
    step_speedup: float
    tok_per_s: float
    time_to_baseline_s: Optional[float]
    compute_multiplier: Optional[float]
    nan: bool
    curve: List[Tuple[float, int, float]]


def evaluate_training_candidate(
    name: str,
    *,
    fwd_genome: Optional[SparseGEMMGenome],
    dx_genome: Optional[SparseGEMMGenome],
    dw_genome: Optional[SparseGEMMGenome],
    init_state_dict: Dict[str, torch.Tensor],
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    model_cfg: Dict[str, Any],
    batch_size: int = 8,
    wall_budget_s: float = 10.0,
    lr: float = 6e-4,
    target_val_loss: Optional[float] = None,
    eval_every_steps: int = 15,
    device: str = "cuda:0",
) -> Stage2RunResult:
    """Train `MiniSparseTransformer` from identical `init_state_dict` for `wall_budget_s` seconds."""
    dev = torch.device(device)
    with torch.cuda.device(dev):
        fwd_prog = _compile_any_genome(fwd_genome)
        dx_prog = _compile_any_genome(dx_genome) if dx_genome is not None else fwd_prog
        dw_prog = _compile_any_genome(dw_genome) if dw_genome is not None else fwd_prog
        tctx = SparseTrainingContext(fwd_prog=fwd_prog, dx_prog=dx_prog, dw_prog=dw_prog)

        model = MiniSparseTransformer(tctx=tctx, **model_cfg).to(dev)
        model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)

        seq_len = int(train_data.shape[1]) - 1
        n_train = int(train_data.shape[0])
        n_val = int(val_data.shape[0])

        def _eval_val_loss() -> float:
            # Always evaluate held-out validation loss using EXACT dense forward so loss is 100% honest!
            saved_fwd = tctx.fwd_prog
            tctx.fwd_prog = None
            tot = 0.0
            cnt = 0
            with torch.no_grad():
                for i in range(0, n_val, batch_size):
                    xb = val_data[i : i + batch_size, :-1]
                    yb = val_data[i : i + batch_size, 1:]
                    loss = model(xb, yb)
                    tot += float(loss.item()) * xb.shape[0]
                    cnt += int(xb.shape[0])
            tctx.fwd_prog = saved_fwd
            return tot / max(1, cnt)

        # Warmup 2 untimed steps so torch.compile & CUDA caches are warm for BOTH baseline & candidates
        for w in range(2):
            tctx.step = w
            xb = train_data[:batch_size, :-1]
            yb = train_data[:batch_size, 1:]
            opt.zero_grad(set_to_none=True)
            loss = model(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Reload exact initial weights after warmup so step 0 starts identically!
        model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
        torch.cuda.synchronize()

        curve: List[Tuple[float, int, float]] = []
        time_to_target: Optional[float] = None
        train_elapsed = 0.0
        step = 0
        hit_nan = False

        while train_elapsed < wall_budget_s:
            tctx.step = step
            off = (step * batch_size) % max(1, n_train - batch_size + 1)
            xb = train_data[off : off + batch_size, :-1]
            yb = train_data[off : off + batch_size, 1:]

            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = model(xb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            train_elapsed += time.perf_counter() - t0
            step += 1

            if not torch.isfinite(loss).item():
                hit_nan = True
                break

            if step % eval_every_steps == 0 or train_elapsed >= wall_budget_s:
                vl = _eval_val_loss()
                if not math.isfinite(vl):
                    hit_nan = True
                    break
                curve.append((round(train_elapsed, 3), step, round(vl, 4)))
                if target_val_loss is not None and time_to_target is None and vl <= target_val_loss:
                    # Linear interpolation with previous curve point for exact time-to-target
                    if len(curve) >= 2:
                        t_prev, _, v_prev = curve[-2]
                        t_cur, _, v_cur = curve[-1]
                        frac = (v_prev - target_val_loss) / max(v_prev - v_cur, 1e-8)
                        time_to_target = t_prev + max(0.0, min(1.0, frac)) * (t_cur - t_prev)
                    else:
                        time_to_target = train_elapsed

        final_vl = curve[-1][2] if curve else float("inf")
        ms_per_step = (train_elapsed * 1000.0) / max(1, step)
        tok_per_s = (step * batch_size * seq_len) / max(train_elapsed, 1e-6)
        cm = (wall_budget_s / time_to_target) if (time_to_target is not None and time_to_target > 0) else None

        return Stage2RunResult(
            name=name,
            fwd_desc=_describe_any_genome(fwd_genome),
            dx_desc=_describe_any_genome(dx_genome),
            dw_desc=_describe_any_genome(dw_genome),
            val_loss=round(final_vl, 4) if math.isfinite(final_vl) else float("inf"),
            val_loss_delta=0.0,
            steps=step,
            train_s=round(train_elapsed, 3),
            ms_per_step=round(ms_per_step, 2),
            step_speedup=1.0,
            tok_per_s=round(tok_per_s, 1),
            time_to_baseline_s=round(time_to_target, 3) if time_to_target is not None else None,
            compute_multiplier=round(cm, 3) if cm is not None else None,
            nan=hit_nan,
            curve=curve,
        )


def run_stage2_training_validation(
    stage1_pareto: Sequence[Dict[str, Any]],
    *,
    top_k: int = 5,
    wall_budget_s: float = 12.0,
    dim: int = 1024,
    n_layers: int = 6,
    n_heads: int = 8,
    mlp_dim: int = 2560,
    batch_size: int = 8,
    seq_len: int = 256,
    lr: float = 6e-4,
    device: str = "cuda:0",
    out_json: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Validate top Stage 1 pure-Bean Pareto genomes in end-to-end Transformer pretraining.

    Evaluates:
      1. Exact `cuBLAS BF16` baseline (`Fwd + dX + dW` exact cuBLAS).
      2. Each selected Stage 1 Pareto candidate uniformly across `(Fwd, dX, dW)`.
      3. An automatically composed **asymmetric Pareto combo**: cleanest fast Pareto kernel
         for `Fwd + dX`, paired with the fastest bounded-error Pareto kernel for `dW`!
    """
    dev = torch.device(device)
    cap = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cap[0]}{cap[1]}"
    model_cfg = {
        "vocab_size": 2048,
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "mlp_dim": mlp_dim,
    }
    train_data, val_data = make_structured_lm_dataset(
        vocab_size=model_cfg["vocab_size"], seq_len=seq_len, n_train=1024, n_val=32, device=dev
    )
    torch.manual_seed(42)
    ref_model = MiniSparseTransformer(tctx=SparseTrainingContext(None), **model_cfg).to(dev)
    init_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    n_params = sum(p.numel() for p in ref_model.parameters())

    if verbose:
        print(f"\n=== Stage 2: End-to-End Transformer Pretraining Validation ({n_params/1e6:.1f}M params, {wall_budget_s:.1f}s budget) ===", flush=True)

    # 1. Exact cuBLAS BF16 baseline
    base_res = evaluate_training_candidate(
        "baseline_cublas_bf16",
        fwd_genome=None,
        dx_genome=None,
        dw_genome=None,
        init_state_dict=init_sd,
        train_data=train_data,
        val_data=val_data,
        model_cfg=model_cfg,
        batch_size=batch_size,
        wall_budget_s=wall_budget_s,
        lr=lr,
        device=device,
    )
    if verbose:
        print(
            f"[BASE] val_loss={base_res.val_loss:.4f} | {base_res.steps:3d} steps | "
            f"{base_res.ms_per_step:5.1f} ms/step | {base_res.tok_per_s:7.0f} tok/s",
            flush=True,
        )

    # Pick diverse top-K candidates from Stage 1 Pareto (always including fastest low-error sp > 1.0 point!)
    def _rec_err(r: Dict[str, Any]) -> float:
        return float(r.get("max_leg_rel_rmse", r.get("mean_rel_rmse", 9.0)))

    def _rec_spd(r: Dict[str, Any]) -> float:
        return float(r.get("joint_speedup", r.get("geomean_speedup", 0.0)))

    sorted_p = sorted(stage1_pareto, key=_rec_err)
    chosen: List[Dict[str, Any]] = []
    if len(sorted_p) <= top_k:
        chosen = list(sorted_p)
    else:
        # Prefer trainable candidates with sp > 1.0 first, plus evenly sampled across the error range
        tr_pool = [r for r in sorted_p if r.get("trainable", False) and _rec_spd(r) > 1.0]
        fast_pool = [r for r in sorted_p if _rec_spd(r) > 1.0]
        pool = tr_pool if len(tr_pool) >= top_k else (fast_pool if len(fast_pool) >= top_k else sorted_p)
        idxs = sorted({int(round(i * (len(pool) - 1) / max(1, top_k - 1))) for i in range(top_k)})
        chosen = [pool[i] for i in idxs]

    results: List[Stage2RunResult] = [base_res]

    def _run_one(label: str, fg: Any, dxg: Any, dwg: Any) -> None:
        r = evaluate_training_candidate(
            label,
            fwd_genome=fg,
            dx_genome=dxg,
            dw_genome=dwg,
            init_state_dict=init_sd,
            train_data=train_data,
            val_data=val_data,
            model_cfg=model_cfg,
            batch_size=batch_size,
            wall_budget_s=wall_budget_s,
            lr=lr,
            target_val_loss=base_res.val_loss,
            device=device,
        )
        r.val_loss_delta = round(r.val_loss - base_res.val_loss, 4) if math.isfinite(r.val_loss) else float("inf")
        r.step_speedup = round(base_res.ms_per_step / max(r.ms_per_step, 1e-6), 3)
        results.append(r)
        cm_s = f"{r.compute_multiplier:.2f}x" if r.compute_multiplier else "  -  "
        if verbose:
            print(
                f"[{label:12s}] val_loss={r.val_loss:.4f} ({r.val_loss_delta:+.4f}) | "
                f"step={r.step_speedup:4.2f}x ({r.ms_per_step:5.1f}ms, {r.steps:3d}st) | "
                f"mult={cm_s} | {r.fwd_desc}"
                + ("" if r.dw_desc == r.fwd_desc else f" / dW={r.dw_desc}"),
                flush=True,
            )

    is_joint_mode = False
    for i, rec in enumerate(chosen):
        g = _deserialize_any_genome(rec["genome"])
        if isinstance(g, JointTrainableCBean):
            is_joint_mode = True
            _run_one(f"cbean_{i:02d}", g, None, None)
        else:
            _run_one(f"pareto_{i:02d}", g, g, g)

    # Also test an asymmetric Pareto combination for single-GEMM modes
    if len(chosen) >= 2 and not is_joint_mode:
        g_clean = _deserialize_any_genome(chosen[0]["genome"])
        g_fast = _deserialize_any_genome(chosen[-1]["genome"])
        _run_one("asym_pareto", g_clean, g_clean, g_fast)

    ranked = sorted(results, key=lambda r: r.val_loss)
    report_p = out_json or (PORTFOLIOS_DIR / f"sparse_evo_stage2_{arch}.json")
    report_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": arch,
        "model_params": n_params,
        "wall_budget_s": wall_budget_s,
        "baseline": asdict(base_res),
        "ranked": [asdict(r) for r in ranked],
    }
    report_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(f"Saved Stage 2 validation results -> {report_p}", flush=True)
    return payload
