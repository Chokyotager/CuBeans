#!/usr/bin/env python3
"""L2-Flushed Paired A/B Shootout: Bean 580fd93 Upgraded Kernels vs torch.compile, PyTorch Eager & SDPA (RTX 4080 SUPER)."""

from __future__ import annotations
import ctypes as ct
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubean import CHECKPOINTS_DIR
from cubean.bean_engine import _eval_grid_expr, compile_bean_cuda, load_bean_program
from cubean.gpu_worker import compile_batch_nvrtc_ptx

_libcuda = ct.CDLL("libcuda.so.1")
_libcuda.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
_libcuda.cuModuleLoadData.restype = ct.c_int
_libcuda.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
_libcuda.cuModuleGetFunction.restype = ct.c_int
_libcuda.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
_libcuda.cuFuncSetAttribute.restype = ct.c_int
_libcuda.cuLaunchKernel.argtypes = [
    ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
    ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
    ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p,
]
_libcuda.cuLaunchKernel.restype = ct.c_int


class Launcher:
    def __init__(self, spec_rel: str, dtype: str | None, ckpt_prefix: str, mc: Dict[str, int] | None = None):
        rep = json.loads((CHECKPOINTS_DIR / f"{ckpt_prefix}_report.json").read_text(encoding="utf-8"))
        eb = rep["evolved_best"]
        self.q_vec = eb["q_vec"]
        self.strict = eb.get("strict_v1_ok")
        self.regs = eb.get("regs", 0)
        self.spill = eb.get("spill_bytes", 0)
        self.sched = eb.get("schedule_dict", {})
        prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
        self.cv = compile_bean_cuda(prog, dtype=dtype, mode_consts=mc, q_vec=self.q_vec, optimize=True, verify_strict=False)
        props = torch.cuda.get_device_properties(0)
        arch_cc = props.major * 10 + props.minor
        bin_arr, bin_sizes, ok = compile_batch_nvrtc_ptx(arch_cc, [self.cv.cuda_src], [self.cv.km.name], n_threads=1)
        if not ok[0]:
            raise RuntimeError(f"NVRTC failed for {ckpt_prefix}")
        self._cubin = ct.string_at(bin_arr[0], bin_sizes[0])
        self._mod = ct.c_void_p()
        self._fn = ct.c_void_p()
        assert _libcuda.cuModuleLoadData(ct.byref(self._mod), self._cubin) == 0
        assert _libcuda.cuModuleGetFunction(ct.byref(self._fn), self._mod, self.cv.km.name.encode()) == 0
        self.smem = int(self.cv.km.launch.dynamic_smem_bytes)
        if self.smem > 49152:
            _libcuda.cuFuncSetAttribute(self._fn, 8, self.smem)
        self.bdims = tuple(int(x) for x in self.cv.km.launch.block_dims)

    def launch(self, dims: Dict[str, int], args: List[Any]):
        gx = _eval_grid_expr(self.cv.km.launch.grid_expr[0], dims)
        gy = _eval_grid_expr(self.cv.km.launch.grid_expr[1], dims)
        gz = _eval_grid_expr(self.cv.km.launch.grid_expr[2], dims)
        vals = []
        for x in args:
            if isinstance(x, torch.Tensor):
                vals.append(ct.c_void_p(x.data_ptr()))
            elif isinstance(x, float):
                vals.append(ct.c_float(x))
            else:
                vals.append(ct.c_int(int(x)))
        for d in self.cv.tp.dims:
            vals.append(ct.c_int(int(dims[d])))
        ptrs = (ct.c_void_p * len(vals))(*[ct.cast(ct.byref(v), ct.c_void_p) for v in vals])
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert _libcuda.cuLaunchKernel(
            self._fn, gx, gy, gz, self.bdims[0], self.bdims[1], self.bdims[2],
            self.smem, stream, ptrs, None,
        ) == 0


def paired_ms(fn_a: Callable[[], Any], fn_b: Callable[[], Any], flusher: torch.Tensor, iters: int = 51) -> Tuple[float, float]:
    for _ in range(8):
        fn_a(); fn_b()
    torch.cuda.synchronize()
    ta, tb = [], []
    for i in range(iters):
        for w in ((0, 1) if i % 2 == 0 else (1, 0)):
            flusher.bitwise_xor_(i + 1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            (fn_a if w == 0 else fn_b)()
            e1.record()
            e1.synchronize()
            (ta if w == 0 else tb).append(e0.elapsed_time(e1))
    return statistics.median(ta), statistics.median(tb)


def main() -> int:
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_properties(0).name
    flusher = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    print(f"=== Bean 580fd93 Upgraded Kernels vs torch.compile / Eager / SDPA ({gpu_name}) ===\n", flush=True)
    rows: List[Dict[str, Any]] = []

    # 1. AdEMAMix (N = 4,194,304 f32 — previously 2.061 ms / 0.124x compile!)
    N = 4_194_304
    P = torch.randn(N, device=dev); G = torch.randn(N, device=dev)
    M1 = torch.randn(N, device=dev); M2 = torch.randn(N, device=dev); V = torch.rand(N, device=dev) + 0.1
    Po, M1o, M2o, Vo = torch.empty_like(P), torch.empty_like(M1), torch.empty_like(M2), torch.empty_like(V)
    def ademamix_pt(P, G, M1, M2, V):
        m1 = 0.9 * M1 + 0.1 * G
        m2 = 0.9999 * M2 + 0.0001 * G
        v = 0.999 * V + 0.001 * G * G
        p = P * (1.0 - 1e-3 * 0.01) - 1e-3 * (m1 * 1.1 + 5.0 * m2) / (torch.sqrt(v * 1.01) + 1e-8)
        return p, m1, m2, v
    ademamix_comp = torch.compile(ademamix_pt)
    L_ade = Launcher("specs/optim/fused_ademamix_step.bean", "f32", "v03_580_fused_ademamix_step_f32")
    cb_ms, co_ms = paired_ms(
        lambda: L_ade.launch({"N": N}, [P, G, M1, M2, V, 1e-3, 0.9, 0.999, 0.9999, 5.0, 0.01, 1e-8, 1.1, 1.01, Po, M1o, M2o, Vo]),
        lambda: ademamix_comp(P, G, M1, M2, V), flusher,
    )
    _, ea_ms = paired_ms(
        lambda: L_ade.launch({"N": N}, [P, G, M1, M2, V, 1e-3, 0.9, 0.999, 0.9999, 5.0, 0.01, 1e-8, 1.1, 1.01, Po, M1o, M2o, Vo]),
        lambda: ademamix_pt(P, G, M1, M2, V), flusher,
    )
    bw = (9 * N * 4) / (cb_ms * 1e6)
    print(f"  AdEMAMix 1D vec4 (4M f32)    | Bean {cb_ms:.4f}ms ({bw:5.1f} GB/s) | Compile {co_ms:.4f}ms ({co_ms/cb_ms:.3f}x) | Eager {ea_ms:.4f}ms ({ea_ms/cb_ms:.2f}x) | strict={L_ade.strict}", flush=True)
    rows.append({"op": "fused_ademamix_step_f32", "bean_ms": cb_ms, "bw_gbs": bw, "compile_ms": co_ms, "vs_compile": co_ms/cb_ms, "eager_ms": ea_ms, "vs_eager": ea_ms/cb_ms, "strict": L_ade.strict, "old_ms": 2.0612})

    # 2. Fused AdamW (N = 4,194,304 f32)
    def adamw_pt(P, G, M1, V):
        m = 0.9 * M1 + 0.1 * G
        v = 0.999 * V + 0.001 * G * G
        p = P * (1.0 - 3e-4 * 0.1) - 3e-4 * (m * 1.1111) / (torch.sqrt(v * 1.001) + 1e-8)
        return p, m, v
    adamw_comp = torch.compile(adamw_pt)
    L_adw = Launcher("specs/optim/fused_adamw.bean", "f32", "v03_580_fused_adamw_f32")
    cb_ms, co_ms = paired_ms(
        lambda: L_adw.launch({"N": N}, [P, G, M1, V, 3e-4, 0.9, 0.999, 1e-8, 0.1, 1.1111, 1.001, Po, M1o, Vo]),
        lambda: adamw_comp(P, G, M1, V), flusher,
    )
    bw = (7 * N * 4) / (cb_ms * 1e6)
    print(f"  Fused AdamW 1D vec4 (4M f32) | Bean {cb_ms:.4f}ms ({bw:5.1f} GB/s) | Compile {co_ms:.4f}ms ({co_ms/cb_ms:.3f}x) | strict={L_adw.strict}", flush=True)
    rows.append({"op": "fused_adamw_f32", "bean_ms": cb_ms, "bw_gbs": bw, "compile_ms": co_ms, "vs_compile": co_ms/cb_ms, "strict": L_adw.strict})

    # 3. GRPO Loss Fwd (N = 4,194,304 f32)
    VM = torch.ones(N, device=dev)
    def grpo_pt(lp, old, ref, adv, vm):
        r = torch.exp(torch.clamp(lp - old, -10.0, 10.0))
        c = torch.clamp(r, 0.8, 1.28)
        d = torch.clamp(ref - lp, -10.0, 10.0)
        return (-torch.minimum(r * adv, c * adv) + 0.04 * (torch.exp(d) - d - 1.0)) * vm
    grpo_comp = torch.compile(grpo_pt)
    L_grpo = Launcher("specs/loss/grpo_loss_fwd.bean", "f32", "v03_580_grpo_loss_fwd_f32")
    cb_ms, co_ms = paired_ms(
        lambda: L_grpo.launch({"N": N}, [P, G, M1, M2, VM, 0.2, 0.28, 0.04, Po]),
        lambda: grpo_comp(P, G, M1, M2, VM), flusher,
    )
    bw = (6 * N * 4) / (cb_ms * 1e6)
    print(f"  GRPO Loss Fwd 1D vec4 (4M)   | Bean {cb_ms:.4f}ms ({bw:5.1f} GB/s) | Compile {co_ms:.4f}ms ({co_ms/cb_ms:.3f}x) | strict={L_grpo.strict}", flush=True)
    rows.append({"op": "grpo_loss_fwd_f32", "bean_ms": cb_ms, "bw_gbs": bw, "compile_ms": co_ms, "vs_compile": co_ms/cb_ms, "strict": L_grpo.strict})
    del P, G, M1, M2, V, VM, Po, M1o, M2o, Vo

    # 4. Pattern-4 Bean Native GQA FlashAttention (`absent` + `causal=1` + `reg_frag`) vs PyTorch SDPA!
    B, H, Hkv, Nq, D = 4, 32, 8, 2048, 64
    Q = torch.randn(B, H, Nq, D, dtype=torch.bfloat16, device=dev) * 0.2
    K = torch.randn(B, Hkv, Nq, D, dtype=torch.bfloat16, device=dev) * 0.2
    V = torch.randn(B, Hkv, Nq, D, dtype=torch.bfloat16, device=dev) * 0.2
    hs = torch.full((H,), 1.0 / math.sqrt(D), dtype=torch.float32, device=dev)
    O = torch.empty_like(Q)
    LSE = torch.empty(B, H, Nq, dtype=torch.float32, device=dev)
    L_attn = Launcher("external/Bean/examples/gqa_flash_attn_absent.bean", None, "v03_580_gqa_flash_attn_absent_causal_native", mc={"causal": 1})
    flops_a = 4.0 * B * H * (Nq * (Nq + 1) // 2) * D
    cb_ms, sdpa_ms = paired_ms(
        lambda: L_attn.launch({"B": B, "H": H, "H_kv": Hkv, "N": Nq, "M": Nq, "D": D}, [Q, K, V, hs, 1, 4, O, LSE]),
        lambda: F.scaled_dot_product_attention(Q, K, V, is_causal=True, enable_gqa=True), flusher,
    )
    print(f"  GQA FlashAttn absent (N=2048)| Bean {cb_ms:.3f}ms ({flops_a/(cb_ms*1e9):5.2f} TF) | PyTorch SDPA {sdpa_ms:.3f}ms ({flops_a/(sdpa_ms*1e9):5.2f} TF) | {sdpa_ms/cb_ms:.3f}x | strict={L_attn.strict}", flush=True)
    rows.append({"op": "gqa_flash_attn_absent_causal", "bean_ms": cb_ms, "bean_tf": flops_a/(cb_ms*1e9), "sdpa_ms": sdpa_ms, "vs_sdpa": sdpa_ms/cb_ms, "strict": L_attn.strict})

    # 5. Pattern-2 TC-MMA Generalized FLCE (`BT=1024, D=1024, V=16384`, BF16) vs PyTorch Eager (materializing logits)
    BT, Df, Vf = 1024, 1024, 16384
    H_in = torch.randn(BT, Df, dtype=torch.bfloat16, device=dev) * 0.1
    W_in = torch.randn(Vf, Df, dtype=torch.bfloat16, device=dev) * 0.1
    T_in = torch.randint(0, Vf, (BT,), dtype=torch.int32, device=dev)
    T_long = T_in.long()
    Loss = torch.empty(BT, dtype=torch.float32, device=dev)
    Lse_f = torch.empty(BT, dtype=torch.float32, device=dev)
    L_flce = Launcher("specs/loss/flce_fwd.bean", "bf16", "v03_580_flce_fwd_bf16")
    flops_f = 2.0 * BT * Df * Vf
    cb_ms, pt_ms = paired_ms(
        lambda: L_flce.launch({"BT": BT, "D": Df, "V": Vf}, [H_in, W_in, T_in, 1e-4, 30.0, 0, Loss, Lse_f]),
        lambda: F.cross_entropy(F.linear(H_in, W_in).float(), T_long, reduction="none"), flusher,
    )
    print(f"  FLCE Fwd TC-MMA (1024x16k)   | Bean {cb_ms:.3f}ms ({flops_f/(cb_ms*1e9):5.2f} TF, 0MB) | PyTorch {pt_ms:.3f}ms (67MB) | {pt_ms/cb_ms:.3f}x | strict={L_flce.strict}", flush=True)
    rows.append({"op": "flce_fwd_bf16", "bean_ms": cb_ms, "bean_tf": flops_f/(cb_ms*1e9), "pytorch_ms": pt_ms, "vs_pytorch": pt_ms/cb_ms, "strict": L_flce.strict, "old_ms": 11.6009})

    out_p = CHECKPOINTS_DIR / "bench_v03_580_upgrades_report.json"
    out_p.write_text(json.dumps({"gpu": gpu_name, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
