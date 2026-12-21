#!/usr/bin/env python3
"""Dual-GPU Evolution Campaign for All 54 Lean-Verified P0/P1/P2/P3 (GRN-v3) Specs.

Runs `evolve_campaigns_multi_gpu` across GPUs (0, 1) with:
  - Fixed budget = 4,096 PT-DHMC + 4,096 matched-random (= 8,192 evals on large spaces)
  - Automatic single-pass exhaustive global optimum whenever `total_space <= 4,096`
  - 3 multi-shape regimes (`bench_shapes`: small / medium / large) for geometric-mean fitness
  - Multi-dtype coverage (`bf16`, `f16`, `f32`; native mixed-precision preserved for 4D FlexAttn)
  - Strict Lean 4 `strict_v1` verification on every evolved champion + summary JSON report
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR
from cubean.evolver import evolve_campaigns_multi_gpu


def _build_54_specs(budget: int) -> List[Dict[str, Any]]:
    """Return campaign definitions (all 54 specs with aligned/irregular/unseen + 3 bench_shapes)."""
    # Common shape templates
    norm_3 = [{"R": 512, "D": 1024}, {"R": 2048, "D": 4096}, {"R": 4096, "D": 4096}]
    act_3 = [{"R": 512, "D": 2048}, {"R": 2048, "D": 8192}, {"R": 4096, "D": 11008}]
    ce_3 = [{"R": 256, "V": 8192}, {"R": 1024, "V": 32768}, {"R": 2048, "V": 32768}]
    rope_3 = [{"BH": 16, "T": 512, "Dh": 64}, {"BH": 32, "T": 1024, "Dh": 64}, {"BH": 64, "T": 2048, "Dh": 64}]
    vec1d_3 = [{"N": 65536}, {"N": 1048576}, {"N": 4194304}]
    attn_3 = [
        {"B": 2, "H": 8, "H_kv": 2, "Nq": 256, "Nkv": 256, "D": 64},
        {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
        {"B": 2, "H": 16, "H_kv": 4, "Nq": 1024, "Nkv": 1024, "D": 64},
    ]
    attn_bwd_3 = [
        {"B": 1, "H": 8, "H_kv": 2, "Nq": 128, "Nkv": 128, "D": 64},
        {"B": 2, "H": 8, "H_kv": 2, "Nq": 256, "Nkv": 256, "D": 64},
        {"B": 2, "H": 16, "H_kv": 4, "Nq": 512, "Nkv": 512, "D": 64},
    ]

    specs: List[Dict[str, Any]] = [
        # --- P1 NORMALISATION (7) ---
        dict(name="rmsnorm_fwd", spec="specs/norm/rmsnorm_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="rmsnorm_bwd", spec="specs/norm/rmsnorm_bwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="residual_rmsnorm_fwd", spec="specs/norm/residual_rmsnorm_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="modulated_rmsnorm_fwd", spec="specs/norm/modulated_rmsnorm_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="modulated_rmsnorm_bwd", spec="specs/norm/modulated_rmsnorm_bwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5, "weight_offset": 0.0}),
        dict(name="layernorm_fwd", spec="specs/norm/layernorm_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="layernorm_bwd", spec="specs/norm/layernorm_bwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5}),
        dict(name="residual_layernorm_fwd", spec="specs/norm/residual_layernorm_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192},
             bsh=norm_3, sc={"eps": 1e-5}),

        # --- P1 ACTIVATIONS (4) ---
        dict(name="swiglu_fwd", spec="specs/act/swiglu_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=act_3),
        dict(name="swiglu_bwd", spec="specs/act/swiglu_bwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=act_3),
        dict(name="geglu_fwd", spec="specs/act/geglu_fwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=act_3),
        dict(name="geglu_bwd", spec="specs/act/geglu_bwd.bean", tier="p1",
             al={"R": 32, "D": 64}, ir={"R": 37, "D": 131}, un={"R": 41, "D": 192}, bsh=act_3),

        # --- P1 POSITIONAL & QKV (3) ---
        dict(name="rope_fwd", spec="specs/pos/rope_fwd.bean", tier="p1",
             al={"BH": 4, "T": 32, "Dh": 32}, ir={"BH": 5, "T": 29, "Dh": 37}, un={"BH": 3, "T": 41, "Dh": 48}, bsh=rope_3),
        dict(name="rope_bwd", spec="specs/pos/rope_bwd.bean", tier="p1",
             al={"BH": 4, "T": 32, "Dh": 32}, ir={"BH": 5, "T": 29, "Dh": 37}, un={"BH": 3, "T": 41, "Dh": 48}, bsh=rope_3),
        dict(name="qknorm_rope_fwd", spec="specs/pos/qknorm_rope_fwd.bean", tier="p1",
             al={"BH": 4, "T": 32, "Dh": 32}, ir={"BH": 5, "T": 29, "Dh": 37}, un={"BH": 3, "T": 41, "Dh": 48},
             bsh=rope_3, sc={"eps": 1e-5, "weight_offset": 0.0}),

        # --- P1 SOFTMAX & CE (4) ---
        dict(name="softmax_fwd", spec="specs/softmax/softmax_fwd.bean", tier="p1",
             al={"R": 32, "C": 64}, ir={"R": 37, "C": 131}, un={"R": 41, "C": 192},
             bsh=[{"R": 512, "C": 1024}, {"R": 2048, "C": 4096}, {"R": 4096, "C": 4096}],
             sc={"scale": 1.0, "log_mode": 0}),
        dict(name="softmax_bwd", spec="specs/softmax/softmax_bwd.bean", tier="p1",
             al={"R": 32, "C": 64}, ir={"R": 37, "C": 131}, un={"R": 41, "C": 192},
             bsh=[{"R": 512, "C": 1024}, {"R": 2048, "C": 4096}, {"R": 4096, "C": 4096}],
             sc={"scale": 1.0, "log_mode": 0}),
        dict(name="cross_entropy_fwd", spec="specs/loss/cross_entropy_fwd.bean", tier="p1",
             al={"R": 16, "V": 128}, ir={"R": 23, "V": 197}, un={"R": 19, "V": 256},
             bsh=ce_3, sc={"label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0}),
        dict(name="cross_entropy_bwd", spec="specs/loss/cross_entropy_bwd.bean", tier="p1",
             al={"R": 16, "V": 128}, ir={"R": 23, "V": 197}, un={"R": 19, "V": 256},
             bsh=ce_3, sc={"label_smoothing": 0.0, "z_loss_weight": 0.0, "softcap": 30.0, "use_softcap": 0}),

        # --- P0/P2 ATTENTION FWD + BWD (6) ---
        dict(name="gqa_flex_attention", spec="specs/attention/gqa_flex_attention.bean", tier="p0",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 19, "Nkv": 23, "D": 32},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 32},
             bsh=attn_3, sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flex_attn_fwd_lse", spec="specs/attention/gqa_flex_attn_fwd_lse.bean", tier="p2",
             dtypes=[None], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 19, "Nkv": 23, "D": 32},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 32},
             bsh=attn_3, sc={"scale": 0.125, "softcap": 50.0, "window": 1024, "sinks": 64, "is_causal": 1, "gqa_groups": 4}),
        dict(name="attn_bwd_preprocess", spec="specs/attention/attn_bwd_preprocess.bean", tier="p2",
             al={"B": 1, "H": 4, "Nq": 32, "D": 32}, ir={"B": 1, "H": 5, "Nq": 29, "D": 37}, un={"B": 2, "H": 4, "Nq": 41, "D": 64},
             bsh=[{"B": 2, "H": 16, "Nq": 512, "D": 64}, {"B": 2, "H": 16, "Nq": 2048, "D": 128}, {"B": 4, "H": 32, "Nq": 2048, "D": 128}]),
        dict(name="gqa_flex_attn_bwd_dq", spec="specs/attention/gqa_flex_attn_bwd_dq.bean", tier="p2",
             dtypes=["f32"], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 19, "Nkv": 23, "D": 32},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 32},
             bsh=attn_bwd_3, sc={"scale": 0.125, "softcap": 50.0, "window": 512, "sinks": 16, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flex_attn_bwd_dk", spec="specs/attention/gqa_flex_attn_bwd_dk.bean", tier="p2",
             dtypes=["f32"], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 19, "Nkv": 23, "D": 32},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 32},
             bsh=attn_bwd_3, sc={"scale": 0.125, "softcap": 50.0, "window": 512, "sinks": 16, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_flex_attn_bwd_dv", spec="specs/attention/gqa_flex_attn_bwd_dv.bean", tier="p2",
             dtypes=["f32"], optimize=False,
             al={"B": 1, "H": 4, "H_kv": 2, "Nq": 32, "Nkv": 32, "D": 32},
             ir={"B": 1, "H": 4, "H_kv": 2, "Nq": 19, "Nkv": 23, "D": 32},
             un={"B": 2, "H": 4, "H_kv": 2, "Nq": 29, "Nkv": 31, "D": 32},
             bsh=attn_bwd_3, sc={"scale": 0.125, "softcap": 50.0, "window": 512, "sinks": 16, "is_causal": 1, "gqa_groups": 4}),
        dict(name="gqa_grad_reduce", spec="specs/attention/gqa_grad_reduce.bean", tier="p2",
             al={"B": 2, "H_kv": 4, "G": 4, "Nkv": 32, "D": 32},
             ir={"B": 1, "H_kv": 3, "G": 5, "Nkv": 29, "D": 37},
             un={"B": 2, "H_kv": 4, "G": 4, "Nkv": 41, "D": 64},
             bsh=[{"B": 2, "H_kv": 4, "G": 4, "Nkv": 512, "D": 128}, {"B": 4, "H_kv": 8, "G": 4, "Nkv": 1024, "D": 128}, {"B": 4, "H_kv": 8, "G": 8, "Nkv": 2048, "D": 128}]),

        # --- P2 OPTIMISERS & MUON NEWTON-SCHULZ (4) ---
        dict(name="fused_adamw", spec="specs/optim/fused_adamw.bean", tier="p2",
             dtypes=["f32"],
             al={"N": 256}, ir={"N": 1031}, un={"N": 2053}, bsh=vec1d_3,
             sc={"lr": 3e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "wd": 0.1, "inv_bc1": 1.1111, "inv_bc2": 1.001}),
        dict(name="newton_schulz_gram", spec="specs/optim/newton_schulz_gram.bean", tier="p2",
             al={"B": 2, "M": 32, "K": 64}, ir={"B": 2, "M": 19, "K": 29}, un={"B": 3, "M": 24, "K": 48},
             bsh=[{"B": 4, "M": 128, "K": 256}, {"B": 4, "M": 256, "K": 512}, {"B": 4, "M": 512, "K": 1024}]),
        dict(name="newton_schulz_poly", spec="specs/optim/newton_schulz_poly.bean", tier="p2",
             al={"B": 2, "M": 32}, ir={"B": 2, "M": 19}, un={"B": 3, "M": 24},
             bsh=[{"B": 4, "M": 128}, {"B": 4, "M": 256}, {"B": 4, "M": 512}],
             sc={"coeff_b": -4.775, "coeff_c": 2.0315}),
        dict(name="newton_schulz_apply", spec="specs/optim/newton_schulz_apply.bean", tier="p2",
             al={"B": 2, "M": 32, "K": 64}, ir={"B": 2, "M": 19, "K": 29}, un={"B": 3, "M": 24, "K": 48},
             bsh=[{"B": 4, "M": 128, "K": 256}, {"B": 4, "M": 256, "K": 512}, {"B": 4, "M": 512, "K": 1024}],
             sc={"coeff_a": 3.4445}),

        # --- P2 FLCE, ALIGNMENT/RL & FUSED MLP (9) ---
        dict(name="flce_fwd", spec="specs/loss/flce_fwd.bean", tier="p2",
             al={"BT": 16, "D": 32, "V": 128}, ir={"BT": 17, "D": 37, "V": 131}, un={"BT": 19, "D": 48, "V": 192},
             bsh=[{"BT": 256, "D": 512, "V": 4096}, {"BT": 512, "D": 1024, "V": 8192}, {"BT": 1024, "D": 1024, "V": 16384}],
             sc={"z_loss_weight": 1e-4, "softcap": 30.0, "use_softcap": 0}),
        dict(name="flce_bwd_dh", spec="specs/loss/flce_bwd_dh.bean", tier="p2",
             dtypes=["f32"],
             al={"BT": 16, "D": 32, "V": 128}, ir={"BT": 17, "D": 37, "V": 131}, un={"BT": 19, "D": 48, "V": 192},
             bsh=[{"BT": 128, "D": 256, "V": 4096}, {"BT": 256, "D": 512, "V": 8192}, {"BT": 512, "D": 512, "V": 8192}],
             sc={"label_smoothing": 0.0, "z_loss_weight": 1e-4, "softcap": 30.0, "use_softcap": 0}),
        dict(name="kl_jsd_fwd", spec="specs/loss/kl_jsd_fwd.bean", tier="p2",
             al={"R": 16, "V": 128}, ir={"R": 23, "V": 127}, un={"R": 19, "V": 192},
             bsh=ce_3, sc={"beta": 0.5, "mode": 2}),
        dict(name="kl_jsd_bwd", spec="specs/loss/kl_jsd_bwd.bean", tier="p2",
             al={"R": 16, "V": 128}, ir={"R": 23, "V": 127}, un={"R": 19, "V": 192},
             bsh=ce_3, sc={"beta": 0.5, "mode": 2}),
        dict(name="grpo_loss_fwd", spec="specs/loss/grpo_loss_fwd.bean", tier="p2",
             al={"N": 256}, ir={"N": 521}, un={"N": 1031}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.28, "beta": 0.04}),
        dict(name="grpo_loss_bwd", spec="specs/loss/grpo_loss_bwd.bean", tier="p2",
             al={"N": 256}, ir={"N": 521}, un={"N": 1031}, bsh=vec1d_3,
             sc={"eps_low": 0.2, "eps_high": 0.28, "beta": 0.04}),
        dict(name="dpo_loss_fwd", spec="specs/loss/dpo_loss_fwd.bean", tier="p2",
             al={"N": 256}, ir={"N": 521}, un={"N": 1031}, bsh=vec1d_3,
             sc={"beta": 0.2, "margin": 0.0, "label_smoothing": 0.0}),
        dict(name="dpo_loss_bwd", spec="specs/loss/dpo_loss_bwd.bean", tier="p2",
             al={"N": 256}, ir={"N": 521}, un={"N": 1031}, bsh=vec1d_3,
             sc={"beta": 0.2, "margin": 0.0, "label_smoothing": 0.0}),
        dict(name="fused_swiglu_linear_fwd", spec="specs/act/fused_swiglu_linear_fwd.bean", tier="p2",
             dtypes=["bf16", "f16", "f32"],
             al={"M": 32, "N": 64, "K": 64}, ir={"M": 37, "N": 67, "K": 64}, un={"M": 48, "N": 96, "K": 64},
             bsh=[{"M": 256, "N": 1024, "K": 512}, {"M": 512, "N": 2048, "K": 1024}, {"M": 1024, "N": 4096, "K": 1024}]),

        # --- P3 GRN-v3 COMPLETE 15-KERNEL SUITE (exact match to GatedRelayNet) ---
        dict(name="grn_conv4_silu_fwd", spec="specs/grn/grn_conv4_silu_fwd.bean", tier="p3",
             optimize=False,
             al={"B": 2, "N": 16, "NP": 19, "C": 32, "K": 4}, ir={"B": 2, "N": 19, "NP": 22, "C": 37, "K": 4}, un={"B": 3, "N": 24, "NP": 27, "C": 48, "K": 4},
             bsh=[{"B": 4, "N": 512, "NP": 515, "C": 1536, "K": 4}, {"B": 4, "N": 2048, "NP": 2051, "C": 3072, "K": 4}, {"B": 8, "N": 2048, "NP": 2051, "C": 3072, "K": 4}]),
        dict(name="grn_conv4_silu_bwd_dx", spec="specs/grn/grn_conv4_silu_bwd_dx.bean", tier="p3",
             optimize=False,
             al={"B": 2, "N": 16, "NP": 19, "C": 32, "K": 4}, ir={"B": 2, "N": 19, "NP": 22, "C": 37, "K": 4}, un={"B": 3, "N": 24, "NP": 27, "C": 48, "K": 4},
             bsh=[{"B": 4, "N": 512, "NP": 515, "C": 1536, "K": 4}, {"B": 4, "N": 2048, "NP": 2051, "C": 3072, "K": 4}, {"B": 8, "N": 2048, "NP": 2051, "C": 3072, "K": 4}]),
        dict(name="grn_conv4_silu_bwd_dw", spec="specs/grn/grn_conv4_silu_bwd_dw.bean", tier="p3",
             optimize=False,
             al={"B": 2, "N": 16, "NP": 19, "C": 32, "K": 4}, ir={"B": 2, "N": 19, "NP": 22, "C": 37, "K": 4}, un={"B": 3, "N": 24, "NP": 27, "C": 48, "K": 4},
             bsh=[{"B": 4, "N": 512, "NP": 515, "C": 1536, "K": 4}, {"B": 4, "N": 2048, "NP": 2051, "C": 3072, "K": 4}, {"B": 8, "N": 2048, "NP": 2051, "C": 3072, "K": 4}]),
        dict(name="grn_dual_lag_prep_fwd", spec="specs/grn/grn_dual_lag_prep_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"B": 2, "N": 16, "H": 4, "E": 32}, ir={"B": 2, "N": 19, "H": 4, "E": 37}, un={"B": 3, "N": 24, "H": 6, "E": 48},
             bsh=[{"B": 4, "N": 512, "H": 16, "E": 64}, {"B": 4, "N": 2048, "H": 16, "E": 64}, {"B": 8, "N": 2048, "H": 16, "E": 64}],
             sc={"eps": 1e-6, "max_alpha": 0.999, "use_max_alpha": 0, "n_relay_heads": 8}),
        dict(name="grn_cumsum_log_decay_fwd", spec="specs/grn/grn_cumsum_log_decay_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}]),
        dict(name="grn_gram_decay_fwd", spec="specs/grn/grn_gram_decay_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "C": 16, "E": 32}, ir={"BH": 7, "M": 3, "C": 19, "E": 37}, un={"BH": 8, "M": 5, "C": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "C": 64, "E": 64}, {"BH": 64, "M": 32, "C": 64, "E": 64}, {"BH": 128, "M": 32, "C": 64, "E": 64}]),
        dict(name="grn_wy_w_fwd", spec="specs/grn/grn_wy_w_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "C": 16, "E": 32}, ir={"BH": 7, "C": 19, "E": 37}, un={"BH": 12, "C": 32, "E": 64},
             bsh=[{"BH": 64, "C": 64, "E": 64}, {"BH": 128, "C": 64, "E": 64}, {"BH": 256, "C": 64, "E": 128}]),
        dict(name="grn_wy_s_update_fwd", spec="specs/grn/grn_wy_s_update_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "C": 16, "Ev": 32, "Ek": 32}, ir={"BH": 7, "C": 19, "Ev": 37, "Ek": 37}, un={"BH": 12, "C": 32, "Ev": 64, "Ek": 64},
             bsh=[{"BH": 64, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 128, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 256, "C": 64, "Ev": 128, "Ek": 128}]),
        dict(name="grn_chunk_output_inter_fwd", spec="specs/grn/grn_chunk_output_inter_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "C": 16, "Ev": 32, "Ek": 32}, ir={"BH": 7, "M": 3, "C": 19, "Ev": 37, "Ek": 37}, un={"BH": 8, "M": 5, "C": 32, "Ev": 64, "Ek": 64},
             bsh=[{"BH": 32, "M": 16, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 64, "M": 32, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 128, "M": 32, "C": 64, "Ev": 64, "Ek": 64}]),
        dict(name="grn_chunk_output_fwd", spec="specs/grn/grn_chunk_output_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}]),
        dict(name="grn_chunk_output_bwd_dr_inter", spec="specs/grn/grn_chunk_output_bwd_dr_inter.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "C": 16, "Ev": 32, "Ek": 32}, ir={"BH": 7, "M": 3, "C": 19, "Ev": 37, "Ek": 37}, un={"BH": 8, "M": 5, "C": 32, "Ev": 64, "Ek": 64},
             bsh=[{"BH": 32, "M": 16, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 64, "M": 32, "C": 64, "Ev": 64, "Ek": 64}, {"BH": 128, "M": 32, "C": 64, "Ev": 64, "Ek": 64}]),
        dict(name="grn_chunk_output_bwd_dr", spec="specs/grn/grn_chunk_output_bwd_dr.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 8, "M": 4, "Cq": 16, "Ck": 16, "E": 32}, ir={"BH": 7, "M": 3, "Cq": 19, "Ck": 19, "E": 37}, un={"BH": 8, "M": 5, "Cq": 32, "Ck": 32, "E": 64},
             bsh=[{"BH": 32, "M": 16, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 64, "M": 32, "Cq": 64, "Ck": 64, "E": 64}, {"BH": 128, "M": 32, "Cq": 64, "Ck": 64, "E": 64}]),
        dict(name="grn_head_rmsnorm_silu_gate_fwd", spec="specs/grn/grn_head_rmsnorm_silu_gate_fwd.bean", tier="p3",
             al={"B": 2, "N": 16, "H": 4, "E": 32}, ir={"B": 2, "N": 19, "H": 5, "E": 37}, un={"B": 3, "N": 24, "H": 4, "E": 64},
             bsh=[{"B": 4, "N": 512, "H": 16, "E": 64}, {"B": 4, "N": 2048, "H": 16, "E": 64}, {"B": 8, "N": 2048, "H": 16, "E": 64}],
             sc={"eps": 1e-6}),
        dict(name="grn_head_rmsnorm_silu_gate_bwd", spec="specs/grn/grn_head_rmsnorm_silu_gate_bwd.bean", tier="p3",
             al={"B": 2, "N": 16, "H": 4, "E": 32}, ir={"B": 2, "N": 19, "H": 5, "E": 37}, un={"B": 3, "N": 24, "H": 4, "E": 64},
             bsh=[{"B": 4, "N": 512, "H": 16, "E": 64}, {"B": 4, "N": 2048, "H": 16, "E": 64}, {"B": 8, "N": 2048, "H": 16, "E": 64}],
             sc={"eps": 1e-6}),
        dict(name="grn_recurrent_step_fwd", spec="specs/grn/grn_recurrent_step_fwd.bean", tier="p3",
             dtypes=["f32"],
             al={"BH": 16, "Ev": 32, "Ek": 32}, ir={"BH": 19, "Ev": 37, "Ek": 37}, un={"BH": 24, "Ev": 64, "Ek": 64},
             bsh=[{"BH": 64, "Ev": 64, "Ek": 64}, {"BH": 256, "Ev": 64, "Ek": 64}, {"BH": 512, "Ev": 128, "Ek": 128}]),
    ]

    campaigns: List[Dict[str, Any]] = []
    for s in specs:
        dtypes = s.get("dtypes", ["bf16", "f16", "f32"])
        for dt in dtypes:
            dt_tag = dt if dt is not None else "native"
            campaigns.append({
                "spec_path": str(REPO_ROOT / s["spec"]),
                "out_prefix": f"suite54_{s['tier']}_{s['name']}_{dt_tag}",
                "dtype": dt,
                "verify_dims_aligned": s["al"],
                "verify_dims_irregular": s["ir"],
                "verify_dims_unseen": s["un"],
                "bench_shapes": s["bsh"],
                "scalar_overrides": s.get("sc"),
                "budget": budget,
                "optimize": s.get("optimize", True),
                "verify_strict": True,
                "run_random_baseline": True,
            })
    return campaigns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--nvrtc-threads", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-exhaustive", action="store_true",
                    help="Reuse already-completed provable exhaustive (total_space <= budget) checkpoints and re-evolve all large-space campaigns.")
    args = ap.parse_args()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_campaigns = _build_54_specs(args.budget)
    cached_results: List[Dict[str, Any]] = []
    campaigns: List[Dict[str, Any]] = []
    for c in all_campaigns:
        rp = CHECKPOINTS_DIR / f"{c['out_prefix']}_report.json"
        if (args.resume or args.resume_exhaustive) and rp.exists():
            try:
                rep = json.loads(rp.read_text())
                if rep.get("evolved_best", {}).get("passed"):
                    if args.resume or (args.resume_exhaustive and rep.get("exhaustive_global_opt")):
                        cached_results.append(rep)
                        continue
            except Exception:
                pass
        campaigns.append(c)

    print(f"[suite54] Launching {len(campaigns)} campaigns ({len(cached_results)} resumed from checkpoints) across GPUs {gpu_ids} | budget={args.budget} | 3 multi-shape regimes", flush=True)
    t0 = time.perf_counter()
    new_results = evolve_campaigns_multi_gpu(
        campaigns,
        gpu_ids=gpu_ids,
        nvrtc_threads_per_gpu=args.nvrtc_threads,
    ) if campaigns else []
    results = cached_results + new_results
    wall = time.perf_counter() - t0
    passed = sum(1 for r in results if r["evolved_best"]["passed"])
    strict_ok = sum(1 for r in results if r["evolved_best"].get("strict_v1_ok") is True)
    tot_evals = sum(r["tier1_evals"] for r in results)
    summary = {
        "campaigns": len(results),
        "passed": passed,
        "strict_v1_ok": strict_ok,
        "total_tier1_evals": tot_evals,
        "wall_s": round(wall, 2),
        "agg_evals_per_sec": round(tot_evals / max(wall, 1e-6), 2),
        "results": [
            {
                "out_prefix": r["out_prefix"],
                "total_space": r["total_space"],
                "exhaustive": r["exhaustive_global_opt"],
                "seed_ms": r["seed"]["cand_ms"],
                "rand_ms": r["matched_random_best"]["cand_ms"],
                "best_ms": r["evolved_best"]["cand_ms"],
                "speedup_vs_seed": r["speedup_vs_seed"],
                "speedup_vs_rand": r["speedup_vs_matched_random"],
                "strict_v1_ok": r["evolved_best"].get("strict_v1_ok"),
                "tier1_evals": r["tier1_evals"],
            }
            for r in results
        ],
    }
    out_path = CHECKPOINTS_DIR / "suite54_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("=" * 96, flush=True)
    print(f"[suite54] COMPLETE in {wall/60:.2f} min | {passed}/{len(results)} passed | strict_v1={strict_ok}/{len(results)} | {tot_evals:,} evals ({tot_evals/max(wall,1e-6):.1f} evals/s)", flush=True)
    print(f"[suite54] Report written to {out_path}", flush=True)
    print("=" * 96, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
