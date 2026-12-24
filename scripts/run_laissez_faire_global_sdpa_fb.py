#!/usr/bin/env python3
"""100% Pure-Bean Joint `Fwd + Bwd` Global Causal SDPA `.cbean` Evolution on cuda:0 (RTX 4080 SUPER)."""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

import cubeans
from cubeans.evolve.cbean_dag import evolve_cbean_dag
from cubeans.evolve.global_sdpa_fb import make_blank_slate_global_sdpa_fb_cbean
from gemm.sparse_evo.attn_cbean import make_realistic_attn_inputs
from gemm.sparse_evo.stage1_pareto import PORTFOLIOS_DIR, _bench_l2_flushed_ms, _make_l2_flush_buffer


BUDGET_S = 35.0 * 60.0  # 35m focused joint fwd+bwd run on RTX 4080 SUPER


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cc[0]}{cc[1]}"

    out_json = PORTFOLIOS_DIR / f"global_sdpa_fb_{arch}.json"
    out_dir = PORTFOLIOS_DIR / f"global_sdpa_fb_cbeans_{arch}"

    with torch.cuda.device(dev):
        flush = _make_l2_flush_buffer(dev, size_mb=64)
        workloads = []
        for idx, (nm, B, H, T, D) in enumerate((
            ("sdpa_2k", 4, 8, 2048, 128),
            ("sdpa_4k", 2, 8, 4096, 128),
            ("sdpa_8k", 1, 8, 8192, 128),
        )):
            Q, K, V, dO = make_realistic_attn_inputs(B, H, T, D, device=dev, seed=20261231 + idx * 97)
            sc = 1.0 / math.sqrt(float(D))

            # Exact FA2 reference forward + backward gradients
            qr = Q.detach().clone().requires_grad_(True)
            kr = K.detach().clone().requires_grad_(True)
            vr = V.detach().clone().requires_grad_(True)
            or_t = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
            or_t.backward(dO)
            ref_O = or_t.detach().float()
            ref_dQ, ref_dK, ref_dV = qr.grad.detach().float(), kr.grad.detach().float(), vr.grad.detach().float()

            # Realistic achievable teacher target for live 5-step Adam trainability verification
            g_t = torch.Generator(device=dev).manual_seed(777 + idx)
            q_t = (Q.float() + 0.1 * torch.randn(Q.shape, generator=g_t, device=dev)).to(torch.bfloat16)
            v_t = (V.float() + 0.2 * torch.randn(V.shape, generator=g_t, device=dev)).to(torch.bfloat16)
            sgd_target = F.scaled_dot_product_attention(q_t, K, v_t, is_causal=True).detach().float()

            base_fwd_ms = _bench_l2_flushed_ms(
                lambda Q=Q, K=K, V=V: F.scaled_dot_product_attention(Q, K, V, is_causal=True),
                flush, warmup=5, iters=10,
            )

            def _fa2_fb(Q=Q, K=K, V=V, dO=dO):
                with torch.enable_grad():
                    q = Q.detach().requires_grad_(True)
                    k = K.detach().requires_grad_(True)
                    v = V.detach().requires_grad_(True)
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    o.backward(dO)

            base_fb_ms = _bench_l2_flushed_ms(_fa2_fb, flush, warmup=5, iters=10)
            workloads.append({
                "name": nm,
                "Q": Q, "K": K, "V": V, "dO": dO, "scale": sc,
                "ref_O": ref_O, "ref_dQ": ref_dQ, "ref_dK": ref_dK, "ref_dV": ref_dV,
                "sgd_target": sgd_target,
                "base_fwd_ms": base_fwd_ms,
                "base_fb_ms": base_fb_ms,
            })

    opt = cubeans.PTEMCSurrogateOptimizer(
        n_replicas=10,
        t_min=0.02,
        t_max=1.60,
        adapt_temps=True,
        ehvi_weight=1.50,
        inner_schedule_steps=2,
        pool_size=6,
        warmup_evals=10,
    )
    evolve_cbean_dag(
        make_blank_slate_global_sdpa_fb_cbean(),
        workloads=workloads,
        primary_output="O",
        max_error=0.55,
        min_cosine=0.82,
        time_budget_s=BUDGET_S,
        optimizer=opt,
        compile_workers=6,
        device="cuda:0",
        seed=20261231,
        bench_iters=5,
        out_json=out_json,
        out_cbean_dir=out_dir,
        verbose=True,
    )
    print(f"\n=== 100% PURE-BEAN GLOBAL SDPA FWD+BWD COMPLETE in {(time.perf_counter()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
