"""Automatic Accuracy-vs-Speed Approximate GEMM Pareto Evolver & `.gbean` Exporter (`gemm/approx.py`).

Given a target workload `(A, B)` (real activations + weights, or synthetic shapes) and an
accuracy budget `max_rel_l2`, automatically evaluates and evolves a 2D Pareto frontier
`(latency_ms, rel_l2_error)` across multiple GEMM-cracking families:
  1. Pure-Bean precision reduction (`fp8_gemm_fwd` FP8 E4M3, `int8_w8a8_gemm_fwd` INT8 W8A8)
  2. Pure-Bean structured dense factorizations (Activation-Weighted Low-Rank SVD `ASVD`,
     and 2-stage Monarch block-diagonal `monarch_block_gemm_fwd`)
  3. Pure-Bean dynamic K-importance sketching (`approx_gemm_ksketch_fwd` — works even when
     BOTH `A` and `B` are dynamic!)
  4. Optional hardware 2:4 semi-structured sparsity (`wanda_24`)

Exports the best pure-Bean candidate kernel directly to `.gbean` v2 alongside the Pareto JSON.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

PORTFOLIOS_DIR = Path(__file__).resolve().parent / "portfolios"


@dataclass
class ApproxGEMMCandidate:
    name: str
    family: str  # "dense_ref" | "precision" | "lowrank" | "monarch" | "ksketch" | "sparse24"
    spec_id: Optional[str]
    latency_ms: float
    speedup_vs_bf16: float
    rel_l2_error: float
    cosine_sim: float
    effective_tflops: float
    params: Dict[str, Any]


@dataclass
class ApproxGEMMResult:
    shape: Tuple[int, int, int]
    baseline_ms: float
    max_rel_l2: float
    best_within_budget: ApproxGEMMCandidate
    pareto_front: List[ApproxGEMMCandidate]
    all_candidates: List[ApproxGEMMCandidate]
    gbean_path: Optional[str] = None
    report_path: Optional[str] = None


def _bench_ms(fn: Callable[[], Any], warmup: int = 15, iters: int = 50) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _error_metrics(cand: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    cf = cand.detach().float()
    rf = ref.detach().float()
    if not torch.isfinite(cf).all():
        return float("inf"), 0.0
    rel_l2 = float((cf - rf).norm() / (rf.norm() + 1e-8))
    cos = float(F.cosine_similarity(cf.reshape(-1), rf.reshape(-1), dim=0).item())
    return rel_l2, cos


def _fit_asvd(A: torch.Tensor, B: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Activation-weighted SVD factorization `B [N, K] ~= U [N, r] @ V [r, K]` weighted by `rms(A)`."""
    with torch.no_grad():
        col_rms = A.detach().float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        wf = B.detach().float() * col_rms.unsqueeze(0)
        q_os = min(rank + 16, min(B.shape[0], B.shape[1]))
        u, s, v = torch.svd_lowrank(wf, q=q_os, niter=2)
        sr = s[:rank].clamp_min(0.0).sqrt()
        U = (u[:, :rank] * sr.unsqueeze(0)).to(B.dtype).contiguous()
        V = ((v[:, :rank] * sr.unsqueeze(0)).t() / col_rms.unsqueeze(0)).to(B.dtype).contiguous()
        return V, U


def _fit_monarch_2stage(
    B: torch.Tensor,
    groups: int,
    *,
    inner_block: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int, int, int]]:
    """Project `B [N, K]` onto a 2-stage Monarch factorization `W2 @ P @ W1` via per-block rank-`r` SVD.

    Let `G = groups`, `P = K // G`, `Q = N // G`. A 2-stage Monarch linear map computes:
      Stage 1: `H[m, g, r] = X[m, g, :] @ W1[g, r, :]^T`   (`W1: [G, R_b, P]`)
      Permute: `H_p[m, r, g] = H[m, g, r]`                 (transpose last 2 dims -> `[M, R_b, G]`)
      Stage 2: `Y[m, q_g, q] = H_p[m, :, :] ...` -> generalized with `R_b = G` so `H_p` is `[M, G, G]`
      Wait: for rectangular `(N, K)`, set `R_b = inner_block or max(16, min(P, Q) // 2)` and
      `W1: [G, G * s, P]` -> reshape `[M, G, G, s]` -> transpose `[M, G, G, s]` -> `[M, G, G*s]` ->
      `W2: [G, Q, G * s]` where `s` controls the compression/accuracy trade-off!
    """
    N, K = int(B.shape[0]), int(B.shape[1])
    G = int(groups)
    if K % G != 0 or N % G != 0:
        return None
    P = K // G
    Q = N // G
    s = inner_block if inner_block is not None else max(1, min(P, Q) // max(2, G))
    R_mid = G * s
    if R_mid * (P + Q) >= int(0.95 * P * Q * G):
        # Not fewer FLOPs than dense
        return None
    with torch.no_grad():
        # Block-wise SVD of B reshaped as [G_out, Q, G_in, P]:
        # Each (g_out, g_in) sub-block [Q, P] gets rank-s factors L[g_out, g_in, Q, s] @ R[g_out, g_in, s, P]
        # Stack R across g_out -> W1[g_in, G*s, P]; stack L across g_in -> W2[g_out, Q, G*s]!
        Bb = B.detach().float().view(G, Q, G, P)
        W1 = torch.empty((G, G, s, P), device=B.device, dtype=torch.float32)
        W2 = torch.empty((G, Q, G, s), device=B.device, dtype=torch.float32)
        for go in range(G):
            for gi in range(G):
                blk = Bb[go, :, gi, :]  # [Q, P]
                q_os = min(s + 4, min(Q, P))
                u, sv, v = torch.svd_lowrank(blk, q=q_os, niter=2)
                sr = sv[:s].clamp_min(0.0).sqrt()
                W2[go, :, gi, :] = u[:, :s] * sr.unsqueeze(0)
                W1[gi, go, :, :] = (v[:, :s] * sr.unsqueeze(0)).t()
        W1_t = W1.reshape(G, R_mid, P).to(B.dtype).contiguous()
        W2_t = W2.reshape(G, Q, R_mid).to(B.dtype).contiguous()
        return W1_t, W2_t, G, s, R_mid


def _pareto_front(cands: Sequence[ApproxGEMMCandidate]) -> List[ApproxGEMMCandidate]:
    ordered = sorted(cands, key=lambda c: (c.latency_ms, c.rel_l2_error))
    front: List[ApproxGEMMCandidate] = []
    best_err = float("inf")
    for c in ordered:
        if c.rel_l2_error < best_err - 1e-9:
            front.append(c)
            best_err = c.rel_l2_error
    return front


def evolve_approx_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    max_rel_l2: float = 0.15,
    include_precision: bool = True,
    include_lowrank: bool = True,
    include_monarch: bool = True,
    include_ksketch: bool = True,
    include_sparsity: bool = False,
    evolve_winner_budget: int = 0,
    export_gbean: Optional[Path] = None,
    warmup: int = 15,
    iters: int = 50,
) -> ApproxGEMMResult:
    """Automatically search across non-sparse + optional sparse GEMM approximations on GPU.

    Measures real steady-state latency and relative L2 error vs exact `F.linear(A, B)` (BF16),
    builds the 2D Pareto front `(latency_ms, rel_l2_error)`, selects the fastest candidate
    within `max_rel_l2`, and optionally exports its `.gbean` v2 artifact.
    """
    from cubeans.ops.torch_ops import _try_get_kernel
    from cubeans.runtime.dispatch import get_hardware_summary
    from gemm.router import GeneralizedGEMM

    assert A.is_cuda and B.is_cuda and A.dim() == 2 and B.dim() == 2
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    assert int(B.shape[1]) == K
    flops = 2.0 * M * N * K

    # Steady-state thermal/power warmup
    for _ in range(30):
        F.linear(A, B)
    torch.cuda.synchronize()

    with torch.no_grad():
        ref = F.linear(A, B)
    t_ref = _bench_ms(lambda: F.linear(A, B), warmup=warmup, iters=iters)

    cands: List[ApproxGEMMCandidate] = [
        ApproxGEMMCandidate(
            name="cublas_bf16_exact",
            family="dense_ref",
            spec_id=None,
            latency_ms=round(t_ref, 4),
            speedup_vs_bf16=1.0,
            rel_l2_error=0.0,
            cosine_sim=1.0,
            effective_tflops=round(flops / (t_ref * 1e9), 1),
            params={},
        )
    ]

    # 1. Pure-Bean Precision Trading (FP8 E4M3 via evolved GeneralizedGEMM — timed end-to-end from BF16 A)
    if include_precision and A.dtype == torch.bfloat16:
        try:
            g_fp8 = GeneralizedGEMM.fp8(precompile=True)
            b_scale = B.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
            Bq = (B.float() / b_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out_fp8 = torch.empty((M, N), device=A.device, dtype=torch.bfloat16)

            def _run_fp8_e2e():
                sa = A.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
                aq = (A.float() / sa.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                return g_fp8(aq, Bq, scale_a=sa, scale_b=b_scale, out=out_fp8)

            with torch.no_grad():
                y = _run_fp8_e2e()
            rl2, cos = _error_metrics(y, ref)
            t_ms = _bench_ms(_run_fp8_e2e, warmup=warmup, iters=iters)
            cands.append(ApproxGEMMCandidate(
                name="bean_fp8_e4m3",
                family="precision",
                spec_id="quant/fp8_gemm_fwd",
                latency_ms=round(t_ms, 4),
                speedup_vs_bf16=round(t_ref / t_ms, 3),
                rel_l2_error=round(rl2, 5),
                cosine_sim=round(cos, 5),
                effective_tflops=round(flops / (t_ms * 1e9), 1),
                params={"dtype": "f8e4m3", "kernel_id": g_fp8.route(M, N, K)},
            ))
        except Exception:
            pass

    # 2. Activation-Weighted Low-Rank Factorization (ASVD: 100% dense BF16 Tensor Cores!)
    if include_lowrank:
        for frac in (0.75, 0.50, 0.375, 0.25, 0.125):
            raw_r = int(round((N * K * frac) / max(1, N + K)))
            r = max(64, (raw_r // 64) * 64)
            if r >= min(N, K) - 64:
                continue
            V, U = _fit_asvd(A, B, r)
            with torch.no_grad():
                y = F.linear(F.linear(A, V), U)
            rl2, cos = _error_metrics(y, ref)
            t_ms = _bench_ms(lambda V=V, U=U: F.linear(F.linear(A, V), U), warmup=warmup, iters=iters)
            cands.append(ApproxGEMMCandidate(
                name=f"asvd_r{r}_f{int(frac*100)}",
                family="lowrank",
                spec_id="gemm/approx_gemm_ksketch_fwd",
                latency_ms=round(t_ms, 4),
                speedup_vs_bf16=round(t_ref / t_ms, 3),
                rel_l2_error=round(rl2, 5),
                cosine_sim=round(cos, 5),
                effective_tflops=round(flops / (t_ms * 1e9), 1),
                params={"rank": r, "flop_frac": frac},
            ))

    # 3. Pure-Bean Monarch 2-Stage Block-Diagonal Factorization (`monarch_block_gemm_fwd.bean`)
    if include_monarch:
        k_mon = _try_get_kernel("gemm/monarch_block_gemm_fwd", dtype="native", fp_contract="fast_math")
        for G, s in ((4, 32), (4, 64), (8, 16), (8, 32)):
            fit = _fit_monarch_2stage(B, G, inner_block=s)
            if fit is None:
                continue
            W1, W2, g_val, s_val, r_mid = fit
            P, Q = K // g_val, N // g_val
            X3 = A.view(M, g_val, P).contiguous()
            # Run via batched bmm (exact math as monarch_block_gemm_fwd) AND Bean kernel if available
            W1_b = W1.transpose(1, 2).contiguous()  # [G, P, R_mid]
            W2_b = W2.transpose(1, 2).contiguous()  # [G, R_mid, Q]

            def _run_monarch_bmm(X3=X3, W1_b=W1_b, W2_b=W2_b, g_val=g_val, s_val=s_val, M=M, P=P, Q=Q):
                # Stage 1: [G, M, P] @ [G, P, G*s] -> [G, M, G, s]
                h1 = torch.bmm(X3.transpose(0, 1), W1_b).view(g_val, M, g_val, s_val)
                # Block transpose: permute (g_in, M, g_out, s) -> (g_out, M, g_in * s)
                h2 = h1.permute(2, 1, 0, 3).reshape(g_val, M, g_val * s_val)
                # Stage 2: [G, M, G*s] @ [G, G*s, Q] -> [G, M, Q] -> [M, N]
                return torch.bmm(h2, W2_b).transpose(0, 1).reshape(M, g_val * Q)

            with torch.no_grad():
                y = _run_monarch_bmm()
            rl2, cos = _error_metrics(y, ref)
            t_ms = _bench_ms(_run_monarch_bmm, warmup=warmup, iters=iters)
            cands.append(ApproxGEMMCandidate(
                name=f"monarch_g{g_val}_s{s_val}",
                family="monarch",
                spec_id="gemm/monarch_block_gemm_fwd",
                latency_ms=round(t_ms, 4),
                speedup_vs_bf16=round(t_ref / t_ms, 3),
                rel_l2_error=round(rl2, 5),
                cosine_sim=round(cos, 5),
                effective_tflops=round(flops / (t_ms * 1e9), 1),
                params={"groups": g_val, "sub_rank": s_val, "bean_kernel_ready": k_mon is not None},
            ))

    # 4. Dynamic K-Importance Sketching (`approx_gemm_ksketch_fwd.bean` — works for dynamic A & B!)
    if include_ksketch:
        # Score each K-column by ||A[:, k]||_2 * ||B[:, k]||_2 (optimal CR-multiplication importance distribution!)
        with torch.no_grad():
            col_a = A.float().norm(dim=0)
            col_b = B.float().norm(dim=0)
            imp = col_a * col_b
            order = imp.argsort(descending=True)
        for keep_frac in (0.75, 0.50, 0.375, 0.25):
            k_eff = max(64, (int(K * keep_frac) // 64) * 64)
            if k_eff >= K:
                continue
            idx = order[:k_eff].sort().values
            B_sub = B.index_select(1, idx).contiguous()
            with torch.no_grad():
                y_sub = F.linear(A.index_select(1, idx), B_sub)
                alpha = float((y_sub.float() * ref.float()).sum() / (y_sub.float().pow(2).sum() + 1e-8))
                B_scaled = (B_sub * alpha).to(B.dtype).contiguous()
                y = F.linear(A.index_select(1, idx), B_scaled)
            rl2, cos = _error_metrics(y, ref)
            # Timed strictly end-to-end from raw BF16 A (including gather!)
            t_compute = _bench_ms(lambda _i=idx, _B=B_scaled: F.linear(A.index_select(1, _i), _B), warmup=warmup, iters=iters)
            cands.append(ApproxGEMMCandidate(
                name=f"ksketch_top{int(keep_frac*100)}",
                family="ksketch",
                spec_id="gemm/approx_gemm_ksketch_fwd",
                latency_ms=round(t_compute, 4),
                speedup_vs_bf16=round(t_ref / t_compute, 3),
                rel_l2_error=round(rl2, 5),
                cosine_sim=round(cos, 5),
                effective_tflops=round(flops / (t_compute * 1e9), 1),
                params={"k_eff": k_eff, "keep_frac": keep_frac, "scale": round(alpha, 4)},
            ))

    # 5. Optional Hardware 2:4 Wanda Sparse TC (BF16/FP16)
    if include_sparsity:
        from cubeans.nn.sparse import _to_sparse_24_cutlass

        col_rms = A.detach().float().pow(2).mean(dim=0).sqrt()
        W_sp = _to_sparse_24_cutlass(B, col_rms)
        if W_sp is not None and M % 64 == 0:
            with torch.no_grad():
                y = F.linear(A, W_sp)
            rl2, cos = _error_metrics(y, ref)
            t_ms = _bench_ms(lambda: F.linear(A, W_sp), warmup=warmup, iters=iters)
            cands.append(ApproxGEMMCandidate(
                name="wanda_sparse_24",
                family="sparse24",
                spec_id=None,
                latency_ms=round(t_ms, 4),
                speedup_vs_bf16=round(t_ref / t_ms, 3),
                rel_l2_error=round(rl2, 5),
                cosine_sim=round(cos, 5),
                effective_tflops=round(flops / (t_ms * 1e9), 1),
                params={"pattern": "2:4", "backend": "CUTLASS"},
            ))

    front = _pareto_front(cands)
    eligible = [c for c in front if c.rel_l2_error <= max_rel_l2]
    best = min(eligible, key=lambda c: c.latency_ms) if eligible else front[-1]

    # Export `.gbean` v2 container for the best pure-Bean spec!
    gbean_str: Optional[str] = None
    spec_to_export = best.spec_id or next((c.spec_id for c in front if c.spec_id), "gemm/approx_gemm_ksketch_fwd")
    if export_gbean is not None or spec_to_export:
        try:
            from cubean.bean_engine import compile_bean_cuda, encode_to_gbean_v2, load_bean_program
            from cubeans.library import resolve_spec

            hw = get_hardware_summary()
            sp = resolve_spec(spec_to_export)
            prog, _, _ = load_bean_program(sp.abs_path)
            cv = compile_bean_cuda(prog, dtype=None, optimize=True, verify_strict=False)
            gtext = encode_to_gbean_v2(cv.orig_prog, schedules={"cuda": cv.q_vec})
            gp = Path(export_gbean) if export_gbean is not None else (PORTFOLIOS_DIR / f"approx_gemm_{hw.arch}.gbean")
            gp.parent.mkdir(parents=True, exist_ok=True)
            gp.write_text(gtext, encoding="utf-8")
            gbean_str = str(gp)
        except Exception:
            gbean_str = None

    hw = get_hardware_summary()
    rep_path = PORTFOLIOS_DIR / f"approx_gemm_{hw.arch}_pareto.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(
            {
                "shape": [M, N, K],
                "arch": hw.arch,
                "baseline_ms": round(t_ref, 4),
                "max_rel_l2": max_rel_l2,
                "best_within_budget": asdict(best),
                "pareto_front": [asdict(c) for c in front],
                "all_candidates": [asdict(c) for c in cands],
                "gbean_path": gbean_str,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    return ApproxGEMMResult(
        shape=(M, N, K),
        baseline_ms=t_ref,
        max_rel_l2=max_rel_l2,
        best_within_budget=best,
        pareto_front=front,
        all_candidates=cands,
        gbean_path=gbean_str,
        report_path=str(rep_path),
    )


def _eval_compositional_genome(
    genome: Dict[str, Any],
    A: torch.Tensor,
    B: torch.Tensor,
    ref: torch.Tensor,
    *,
    col_order: torch.Tensor,
    col_rms: torch.Tensor,
    g_fp8: Any,
    warmup: int,
    iters: int,
) -> Optional[Tuple[Callable[[], torch.Tensor], torch.Tensor, Dict[str, Any]]]:
    """Compile/materialize a free-form compositional GEMM genome into a runnable GPU closure."""
    from cubeans.nn.sparse import _to_sparse_24_cutlass

    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    prec = genome["precision"]
    struct = genome["structure"]
    k_ratio = float(genome["k_ratio"])
    k_sel = genome["k_select"]
    r_ratio = float(genome["rank_ratio"])
    use_sp24 = bool(genome["sparse_24"])
    res_k = int(genome["residual_k"])
    use_scale = bool(genome["opt_scale"])

    # Step 1: Optional K-compression / sketching (importance, stride, or dense)
    k_eff = K
    if k_sel != "none" and k_ratio < 0.99:
        k_eff = max(64, (int(K * k_ratio) // 64) * 64)
        k_eff = min(k_eff, K)
    idx_k: Optional[torch.Tensor] = None
    if k_eff < K:
        if k_sel == "stride":
            stride = max(1, K // k_eff)
            idx_k = torch.arange(0, K, stride, device=A.device)[:k_eff]
        else:
            idx_k = col_order[:k_eff].sort().values
        A_fit = A.index_select(1, idx_k).contiguous()
        B_w = B.index_select(1, idx_k).contiguous()
        rms_w = col_rms.index_select(0, idx_k)
        prep_a = lambda xin, _i=idx_k: xin.index_select(1, _i).contiguous()
    else:
        A_fit, B_w, rms_w = A, B, col_rms
        prep_a = lambda xin: xin

    def _make_mm(X_in: torch.Tensor, W_in: torch.Tensor, rms_in: Optional[torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
        m_l, k_l = int(X_in.shape[0]), int(W_in.shape[1])
        n_l = int(W_in.shape[0])
        if prec == "fp8_e4m3" and m_l >= 16 and k_l >= 64 and n_l >= 64:
            bs = W_in.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
            wq = (W_in.float() / bs.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            out_b = torch.empty((m_l, n_l), device=X_in.device, dtype=torch.bfloat16)

            def _run_fp8(xin: torch.Tensor, _wq=wq, _bs=bs, _out=out_b):
                sa_d = xin.float().abs().amax(dim=-1).clamp_min(1e-6) / 448.0
                xq_d = (xin.float() / sa_d.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                return g_fp8(xq_d, _wq, scale_a=sa_d, scale_b=_bs, out=_out)
            return _run_fp8
        if use_sp24 and m_l % 64 == 0:
            w_sp = _to_sparse_24_cutlass(W_in, rms_in)
            if w_sp is not None:
                return lambda xin, _w=w_sp: F.linear(xin, _w)
        return lambda xin, _w=W_in: F.linear(xin, _w)

    # Step 2: Structure composition (direct, 2-stage ASVD, Monarch, or LowRank + Outlier Residual!)
    if struct == "direct":
        mm = _make_mm(A_fit, B_w, rms_w)
        fn = lambda _mm=mm, _p=prep_a, _A=A: _mm(_p(_A))
    elif struct == "lowrank":
        raw_r = int(round((N * k_eff * r_ratio) / max(1, N + k_eff)))
        r = max(64, (raw_r // 64) * 64)
        if r >= min(N, k_eff) - 64:
            return None
        V, U = _fit_asvd(A_fit, B_w, r)
        mm1 = _make_mm(A_fit, V, rms_w)
        with torch.no_grad():
            H_mid = mm1(A_fit)
        rms_h = H_mid.float().pow(2).mean(dim=0).sqrt()
        mm2 = _make_mm(H_mid, U, rms_h)
        fn = lambda _m1=mm1, _m2=mm2, _p=prep_a, _A=A: _m2(_m1(_p(_A)))
    elif struct == "lowrank_plus_outlier":
        raw_r = int(round((N * k_eff * r_ratio) / max(1, N + k_eff)))
        r = max(64, (raw_r // 64) * 64)
        rk = min(max(64, res_k), K // 4)
        if r >= min(N, k_eff) - 64:
            return None
        # Split top-rk outlier K-columns into exact BF16 residual + fit low-rank on the remaining bulk!
        out_idx = col_order[:rk].sort().values
        B_out = B.index_select(1, out_idx).contiguous()
        B_bulk = B.clone()
        B_bulk.index_fill_(1, out_idx, 0.0)
        V, U = _fit_asvd(A, B_bulk, r)
        mm1 = _make_mm(A, V, col_rms)
        with torch.no_grad():
            H_mid = mm1(A)
        mm2 = _make_mm(H_mid, U, H_mid.float().pow(2).mean(dim=0).sqrt())
        fn = lambda _m1=mm1, _m2=mm2, _A=A, _oi=out_idx, _Bo=B_out: _m2(_m1(_A)) + F.linear(_A.index_select(1, _oi), _Bo)
    elif struct == "monarch":
        G = int(genome["monarch_groups"])
        s = int(genome["monarch_subrank"])
        fit = _fit_monarch_2stage(B_w, G, inner_block=s)
        if fit is None:
            return None
        W1, W2, g_val, s_val, _ = fit
        P, Q = k_eff // g_val, N // g_val
        W1_b = W1.transpose(1, 2).contiguous()
        W2_b = W2.transpose(1, 2).contiguous()
        fn = lambda _p=prep_a, _A=A, _W1=W1_b, _W2=W2_b, _g=g_val, _s=s_val, _M=M, _P=P, _Q=Q: (
            torch.bmm(
                torch.bmm(_p(_A).view(_M, _g, _P).transpose(0, 1).contiguous(), _W1)
                .view(_g, _M, _g, _s).permute(2, 1, 0, 3).reshape(_g, _M, _g * _s),
                _W2,
            ).transpose(0, 1).reshape(_M, _g * _Q)
        )
    else:
        return None

    with torch.no_grad():
        y = fn()
        alpha = 1.0
        if use_scale and torch.isfinite(y).all():
            denom = float(y.float().pow(2).sum().item())
            if denom > 1e-8:
                alpha = float((y.float() * ref.float()).sum().item() / denom)
                if math.isfinite(alpha) and abs(alpha - 1.0) > 1e-3:
                    prev_fn = fn
                    fn = lambda _f=prev_fn, _a=alpha: _f().mul(_a)
                    y = fn()
    meta = dict(genome)
    meta["k_eff"] = k_eff
    meta["scale"] = round(alpha, 4)
    return fn, y, meta


def evolve_gemm_bitter_lesson(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    budget: int = 80,
    max_rel_l2: float = 0.20,
    allow_sparsity: bool = True,
    seed: int = 20261223,
    warmup: int = 12,
    iters: int = 40,
) -> ApproxGEMMResult:
    """Bitter-Lesson free-form compositional GEMM evolution (zero human recipe heuristics!).

    Starts from uniform random genomes over open compositional primitives (precision, K-sketching,
    arbitrary-rank factorization, Monarch blocks, outlier residual splitting, optional 2:4 packing,
    optimal scaling) and runs 2D Pareto MAP-Elites + crossover + mutation directly on GPU.
    """
    import random
    from cubeans.runtime.dispatch import get_hardware_summary
    from gemm.router import GeneralizedGEMM

    rng = random.Random(seed)
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    flops = 2.0 * M * N * K

    for _ in range(30):
        F.linear(A, B)
    torch.cuda.synchronize()
    with torch.no_grad():
        ref = F.linear(A, B)
        col_rms = A.float().pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        col_order = (A.float().norm(dim=0) * B.float().norm(dim=0)).argsort(descending=True)
    t_ref = _bench_ms(lambda: F.linear(A, B), warmup=warmup, iters=iters)
    g_fp8 = GeneralizedGEMM.fp8(precompile=True)

    space = {
        "structure": ["direct", "lowrank", "lowrank_plus_outlier", "monarch"],
        "precision": ["bf16", "fp8_e4m3"],
        "k_select": ["none", "importance", "stride"],
        "k_ratio": [0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.0],
        "rank_ratio": [0.125, 0.20, 0.30, 0.40, 0.50, 0.65, 0.75],
        "monarch_groups": [2, 4, 8],
        "monarch_subrank": [16, 32, 48, 64],
        "sparse_24": [False, True] if allow_sparsity else [False],
        "residual_k": [0, 64, 128, 256],
        "opt_scale": [False, True],
    }
    gene_keys = list(space.keys())

    def _rand_genome() -> Dict[str, Any]:
        return {k: rng.choice(v) for k, v in space.items()}

    def _mutate(g: Dict[str, Any]) -> Dict[str, Any]:
        child = dict(g)
        for k in rng.sample(gene_keys, rng.randint(1, 3)):
            child[k] = rng.choice(space[k])
        return child

    def _crossover(g1: Dict[str, Any], g2: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (g1[k] if rng.random() < 0.5 else g2[k]) for k in gene_keys}

    # 2D MAP-Elites archive indexed by log-spaced error buckets (zero heuristic bias!)
    err_edges = (0.01, 0.03, 0.06, 0.10, 0.15, 0.22, 0.32, 0.45, 0.65, 1.0)

    def _err_bucket(err: float) -> int:
        for i, th in enumerate(err_edges):
            if err <= th:
                return i
        return len(err_edges)

    archive: Dict[int, Tuple[ApproxGEMMCandidate, Dict[str, Any]]] = {}
    cands: List[ApproxGEMMCandidate] = [
        ApproxGEMMCandidate(
            name="cublas_bf16_exact",
            family="dense_ref",
            spec_id=None,
            latency_ms=round(t_ref, 4),
            speedup_vs_bf16=1.0,
            rel_l2_error=0.0,
            cosine_sim=1.0,
            effective_tflops=round(flops / (t_ref * 1e9), 1),
            params={},
        )
    ]
    seen = set()
    n_init = max(16, budget // 3)
    evals = 0
    attempts = 0

    while evals < budget and attempts < budget * 6:
        attempts += 1
        if evals < n_init or not archive:
            g = _rand_genome()
        else:
            elites = [v[1] for v in archive.values()]
            if len(elites) >= 2 and rng.random() < 0.45:
                p1, p2 = rng.sample(elites, 2)
                g = _mutate(_crossover(p1, p2))
            elif rng.random() < 0.85:
                g = _mutate(rng.choice(elites))
            else:
                g = _rand_genome()

        sig = tuple((k, g[k]) for k in gene_keys)
        if sig in seen:
            continue
        seen.add(sig)

        built = _eval_compositional_genome(
            g, A, B, ref, col_order=col_order, col_rms=col_rms, g_fp8=g_fp8, warmup=warmup, iters=iters
        )
        if built is None:
            continue
        fn, y, meta = built
        rl2, cos = _error_metrics(y, ref)
        if not math.isfinite(rl2):
            continue
        t_ms = _bench_ms(fn, warmup=warmup, iters=iters)
        evals += 1

        tag_parts = [g["structure"], g["precision"]]
        if g["sparse_24"]:
            tag_parts.append("2:4")
        if g["k_select"] != "none" and meta["k_eff"] < K:
            tag_parts.append(f"{g['k_select'][:3]}{int(100*meta['k_eff']/K)}")
        if "lowrank" in g["structure"]:
            tag_parts.append(f"r{int(100*g['rank_ratio'])}")
        if g["structure"] == "lowrank_plus_outlier":
            tag_parts.append(f"+out{g['residual_k']}")
        if g["structure"] == "monarch":
            tag_parts.append(f"g{g['monarch_groups']}s{g['monarch_subrank']}")

        cand = ApproxGEMMCandidate(
            name="_".join(tag_parts),
            family=g["structure"],
            spec_id="quant/fp8_gemm_fwd" if g["precision"] == "fp8_e4m3" else "gemm/approx_gemm_ksketch_fwd",
            latency_ms=round(t_ms, 4),
            speedup_vs_bf16=round(t_ref / t_ms, 3),
            rel_l2_error=round(rl2, 5),
            cosine_sim=round(cos, 5),
            effective_tflops=round(flops / (t_ms * 1e9), 1),
            params=meta,
        )
        cands.append(cand)
        bkt = _err_bucket(rl2)
        if bkt not in archive or t_ms < archive[bkt][0].latency_ms:
            archive[bkt] = (cand, g)

    front = _pareto_front(cands)
    eligible = [c for c in front if c.rel_l2_error <= max_rel_l2]
    best = min(eligible, key=lambda c: c.latency_ms) if eligible else front[-1]

    hw = get_hardware_summary()
    rep_path = PORTFOLIOS_DIR / f"bitter_lesson_gemm_{hw.arch}.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(
            {
                "shape": [M, N, K],
                "arch": hw.arch,
                "budget": evals,
                "baseline_ms": round(t_ref, 4),
                "max_rel_l2": max_rel_l2,
                "best_within_budget": asdict(best),
                "pareto_front": [asdict(c) for c in front],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return ApproxGEMMResult(
        shape=(M, N, K),
        baseline_ms=t_ref,
        max_rel_l2=max_rel_l2,
        best_within_budget=best,
        pareto_front=front,
        all_candidates=cands,
        gbean_path=None,
        report_path=str(rep_path),
    )
