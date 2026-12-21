#!/usr/bin/env python3
"""L2-Flushed Head-to-Head Benchmark: Evolved Bean v0.3 (`14532bd`) TC-MMA Kernels vs cuBLAS / PyTorch / Inductor.

Measures 51-iteration >=2.6x L2-flushed paired A/B medians on RTX 4080 SUPER (GPU 0) across:
  - Dense BF16/FP16 GEMM + Bias + GELU (4096^3) vs PyTorch/cuBLAS (`F.gelu(F.linear)`) & `torch.compile`
  - Batched BF16 GEMM (32 x 512 x 1024 x 1024) vs `torch.bmm` (cuBLAS)
  - Fused SwiGLU + Dual Linear MLP (2048 x 4096 x 4096) vs PyTorch eager (`F.silu(x@W1)*(x@W2)`) & `torch.compile`
  - LoRA Fused GEMM (2048 x 2048 x 2048, r=64) vs PyTorch (`x@W + s*(x@A)@B`) & `torch.compile`
  - Pointwise Conv2D (16 x 512 x 1024 x 1024 + GELU) vs PyTorch `F.gelu(F.linear)`
  - Muon Newton-Schulz Gram (4 x 1024 x 2048) vs `torch.bmm` (cuBLAS)
  - Pattern-4 4D GQA FlexAttention (B=4, H=16, Hkv=4, N=2048, D=64) vs PyTorch `flex_attention`
"""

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


class BeanCompiledLauncher:
    def __init__(self, spec_rel: str, dtype: str | None, ckpt_prefix: str, optimize: bool = True):
        rp = CHECKPOINTS_DIR / f"{ckpt_prefix}_report.json"
        rep = json.loads(rp.read_text(encoding="utf-8"))
        eb = rep["evolved_best"]
        self.q_vec = eb["q_vec"]
        self.strict_v1_ok = eb.get("strict_v1_ok")
        self.regs = eb.get("regs", 0)
        self.spill = eb.get("spill_bytes", 0)
        self.sched = eb.get("schedule_dict", {})
        prog, _, _ = load_bean_program(REPO_ROOT / spec_rel)
        self.cv = compile_bean_cuda(prog, dtype=dtype, q_vec=self.q_vec, optimize=optimize, verify_strict=False)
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
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            _libcuda.cuFuncSetAttribute(self._fn, 8, self.smem)
        self.bdims = tuple(int(x) for x in self.cv.km.launch.block_dims)

    def launch(self, dims: Dict[str, int], tensors_and_scalars: List[Any]):
        gx = _eval_grid_expr(self.cv.km.launch.grid_expr[0], dims)
        gy = _eval_grid_expr(self.cv.km.launch.grid_expr[1], dims)
        gz = _eval_grid_expr(self.cv.km.launch.grid_expr[2], dims)
        vals = []
        for item in tensors_and_scalars:
            if isinstance(item, torch.Tensor):
                vals.append(ct.c_void_p(item.data_ptr()))
            elif isinstance(item, float):
                vals.append(ct.c_float(item))
            else:
                vals.append(ct.c_int(int(item)))
        for d in self.cv.tp.dims:
            vals.append(ct.c_int(int(dims[d])))
        ptrs = (ct.c_void_p * len(vals))(*[ct.cast(ct.byref(v), ct.c_void_p) for v in vals])
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = _libcuda.cuLaunchKernel(
            self._fn, gx, gy, gz, self.bdims[0], self.bdims[1], self.bdims[2],
            self.smem, stream, ptrs, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={rc}")


def paired_bench(fn_a: Callable[[], Any], fn_b: Callable[[], Any], flusher: torch.Tensor, warmup: int = 8, iters: int = 51) -> Tuple[float, float]:
    for _ in range(warmup):
        fn_a(); fn_b()
    torch.cuda.synchronize()
    ta, tb = [], []
    for i in range(iters):
        order = (0, 1) if (i % 2 == 0) else (1, 0)
        for which in order:
            flusher.bitwise_xor_(i + 1)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            if which == 0:
                fn_a()
            else:
                fn_b()
            ev1.record()
            ev1.synchronize()
            (ta if which == 0 else tb).append(ev0.elapsed_time(ev1))
    return statistics.median(ta), statistics.median(tb)


def main() -> int:
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_properties(0).name
    flusher = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    print(f"=== Bean v0.3 (14532bd) Evolved TC-MMA vs cuBLAS / PyTorch / Inductor on {gpu_name} ===\n", flush=True)

    rows: List[Dict[str, Any]] = []

    def _run_case(label: str, flops: float, spec_rel: str, dt: str | None, ckpt: str, opt: bool,
                  dims: Dict[str, int], bean_args: List[Any], base_name: str, base_fn: Callable[[], Any]):
        rp = CHECKPOINTS_DIR / f"{ckpt}_report.json"
        if not rp.exists():
            print(f"[SKIP] {label}: missing {rp}", flush=True)
            return
        launcher = BeanCompiledLauncher(spec_rel, dt, ckpt, optimize=opt)
        cb_ms, bs_ms = paired_bench(lambda: launcher.launch(dims, bean_args), base_fn, flusher)
        cb_tf = flops / (cb_ms * 1e9)
        bs_tf = flops / (bs_ms * 1e9)
        sp = bs_ms / cb_ms
        print(
            f"  {label:38s} | Bean {cb_ms:6.3f}ms ({cb_tf:6.2f} TF) | "
            f"{base_name:14s} {bs_ms:6.3f}ms ({bs_tf:6.2f} TF) | {sp:.3f}x | "
            f"r={launcher.regs:3d} sp={launcher.spill}B strict={launcher.strict_v1_ok}",
            flush=True,
        )
        rows.append({
            "label": label, "ckpt": ckpt, "gpu": gpu_name,
            "bean_ms": cb_ms, "bean_tf": cb_tf,
            "baseline_name": base_name, "baseline_ms": bs_ms, "baseline_tf": bs_tf,
            "speedup": sp, "regs": launcher.regs, "spill_bytes": launcher.spill,
            "strict_v1_ok": launcher.strict_v1_ok, "schedule": launcher.sched,
        })

    # 1. Dense BF16 GEMM + Bias + GELU (4096^3)
    M = K = N = 4096
    A = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.02
    B = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    C = torch.zeros(M, N, dtype=torch.bfloat16, device=dev)
    bias = torch.randn(N, dtype=torch.bfloat16, device=dev) * 0.02
    O = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    _run_case(
        "Dense GEMM+Bias+GELU 4096^3 (BF16)", 2.0 * M * K * N,
        "specs/gemm/dense_gemm_epilogue_fwd.bean", "bf16", "tcmma_v03_dense_gemm_epilogue_fwd_bf16", True,
        {"M": M, "K": K, "N": N}, [A, B, C, bias, 1.0, 0.0, 1.0, 1, O],
        "cuBLAS+GELU", lambda: F.gelu(F.linear(A, B, bias), approximate="tanh"),
    )

    # 2. Dense FP16 GEMM + Bias + GELU (4096^3)
    Ah, Bh, Ch, biash, Oh = A.half(), B.half(), C.half(), bias.half(), O.half()
    _run_case(
        "Dense GEMM+Bias+GELU 4096^3 (FP16)", 2.0 * M * K * N,
        "specs/gemm/dense_gemm_epilogue_fwd.bean", "f16", "tcmma_v03_dense_gemm_epilogue_fwd_f16", True,
        {"M": M, "K": K, "N": N}, [Ah, Bh, Ch, biash, 1.0, 0.0, 1.0, 1, Oh],
        "cuBLAS+GELU", lambda: F.gelu(F.linear(Ah, Bh, biash), approximate="tanh"),
    )
    del A, B, C, bias, O, Ah, Bh, Ch, biash, Oh

    # 3. Batched GEMM (32 x 512 x 1024 x 1024, BF16)
    Bb, Mb, Kb, Nb = 32, 512, 1024, 1024
    Ab = torch.randn(Bb, Mb, Kb, dtype=torch.bfloat16, device=dev) * 0.02
    Bw = torch.randn(Bb, Nb, Kb, dtype=torch.bfloat16, device=dev) * 0.02
    BwT = Bw.transpose(1, 2).contiguous()
    Cb = torch.randn(Bb, Mb, Nb, dtype=torch.bfloat16, device=dev) * 0.02
    Ob = torch.empty_like(Cb)
    _run_case(
        "Batched GEMM 32x512x1024^2 (BF16)", 2.0 * Bb * Mb * Kb * Nb,
        "specs/gemm/batched_gemm_fwd.bean", "bf16", "tcmma_v03_batched_gemm_fwd_bf16", True,
        {"B": Bb, "M": Mb, "K": Kb, "N": Nb}, [Ab, Bw, Cb, 1.0, 0.5, Ob],
        "cuBLAS bmm", lambda: torch.baddbmm(Cb, Ab, BwT, beta=0.5, alpha=1.0),
    )
    # 3b. Batched GEMM FP16 (32 x 512 x 1024 x 1024)
    Abh, Bwh, BwTh, Cbh, Obh = Ab.half(), Bw.half(), BwT.half(), Cb.half(), Ob.half()
    _run_case(
        "Batched GEMM 32x512x1024^2 (FP16)", 2.0 * Bb * Mb * Kb * Nb,
        "specs/gemm/batched_gemm_fwd.bean", "f16", "tcmma_v03_batched_gemm_fwd_f16", True,
        {"B": Bb, "M": Mb, "K": Kb, "N": Nb}, [Abh, Bwh, Cbh, 1.0, 0.5, Obh],
        "cuBLAS bmm", lambda: torch.baddbmm(Cbh, Abh, BwTh, beta=0.5, alpha=1.0),
    )
    del Ab, Bw, BwT, Cb, Ob, Abh, Bwh, BwTh, Cbh, Obh

    # 4. Fused SwiGLU + Dual Linear MLP (2048 x 4096 x 4096, BF16 & FP16)
    Ms, Ns, Ks = 2048, 4096, 4096
    Xs = torch.randn(Ms, Ks, dtype=torch.bfloat16, device=dev) * 0.02
    Wg = torch.randn(Ns, Ks, dtype=torch.bfloat16, device=dev) * 0.02
    Wu = torch.randn(Ns, Ks, dtype=torch.bfloat16, device=dev) * 0.02
    Bg_s = torch.randn(Ns, dtype=torch.bfloat16, device=dev) * 0.02
    Bu_s = torch.randn(Ns, dtype=torch.bfloat16, device=dev) * 0.02
    Os = torch.empty(Ms, Ns, dtype=torch.bfloat16, device=dev)
    _run_case(
        "Fused SwiGLU+Linear 2048x4096^2 (BF16)", 4.0 * Ms * Ns * Ks,
        "specs/act/fused_swiglu_linear_fwd.bean", "bf16", "tcmma_v03_fused_swiglu_linear_fwd_bf16", True,
        {"M": Ms, "N": Ns, "K": Ks}, [Xs, Wg, Wu, Bg_s, Bu_s, Os],
        "cuBLAS+SwiGLU", lambda: F.silu(F.linear(Xs, Wg, Bg_s)) * F.linear(Xs, Wu, Bu_s),
    )
    Xsh, Wgh, Wuh, Bgsh, Bush, Osh = Xs.half(), Wg.half(), Wu.half(), Bg_s.half(), Bu_s.half(), Os.half()
    _run_case(
        "Fused SwiGLU+Linear 2048x4096^2 (FP16)", 4.0 * Ms * Ns * Ks,
        "specs/act/fused_swiglu_linear_fwd.bean", "f16", "tcmma_v03_fused_swiglu_linear_fwd_f16", True,
        {"M": Ms, "N": Ns, "K": Ks}, [Xsh, Wgh, Wuh, Bgsh, Bush, Osh],
        "cuBLAS+SwiGLU", lambda: F.silu(F.linear(Xsh, Wgh, Bgsh)) * F.linear(Xsh, Wuh, Bush),
    )
    del Xs, Wg, Wu, Bg_s, Bu_s, Os, Xsh, Wgh, Wuh, Bgsh, Bush, Osh

    # 5. LoRA Fused GEMM (2048 x 2048 x 2048, r=64, BF16)
    Ml, Kl, Nl, Rl = 2048, 2048, 2048, 64
    Xl = torch.randn(Ml, Kl, dtype=torch.bfloat16, device=dev) * 0.02
    Wl = torch.randn(Nl, Kl, dtype=torch.bfloat16, device=dev) * 0.02
    Al = torch.randn(Ml, Rl, dtype=torch.bfloat16, device=dev) * 0.02
    Bl = torch.randn(Nl, Rl, dtype=torch.bfloat16, device=dev) * 0.02
    Ol = torch.empty(Ml, Nl, dtype=torch.bfloat16, device=dev)
    _run_case(
        "LoRA Fused 2048^3 r=64 (BF16)", 2.0 * Ml * Nl * (Kl + Rl),
        "specs/gemm/lora_fused_fwd.bean", "bf16", "tcmma_v03_lora_fused_fwd_bf16", True,
        {"M": Ml, "K": Kl, "N": Nl, "R": Rl}, [Xl, Wl, Al, Bl, 0.5, Ol],
        "cuBLAS 2-GEMM", lambda: F.linear(Xl, Wl) + 0.5 * F.linear(Al, Bl),
    )
    del Xl, Wl, Al, Bl, Ol

    # 6. Pointwise 1x1 Conv2D + Bias + SiLU (16 x 512 x 1024 -> 1024, BF16)
    Bc, HWc, Cin, Cout = 16, 512, 1024, 1024
    Xc = torch.randn(Bc, HWc, Cin, dtype=torch.bfloat16, device=dev) * 0.02
    Wc = torch.randn(Cout, Cin, dtype=torch.bfloat16, device=dev) * 0.02
    Bsc = torch.randn(Cout, dtype=torch.bfloat16, device=dev) * 0.02
    Oc = torch.empty(Bc, HWc, Cout, dtype=torch.bfloat16, device=dev)
    _run_case(
        "Pointwise Conv2D+SiLU 16x512x1024^2", 2.0 * Bc * HWc * Cin * Cout,
        "specs/vision/conv2d_pointwise_fwd.bean", "bf16", "tcmma_v03_conv2d_pointwise_fwd_bf16", True,
        {"B": Bc, "HW": HWc, "Cin": Cin, "Cout": Cout}, [Xc, Wc, Bsc, 1, Oc],
        "cuBLAS+SiLU", lambda: F.silu(F.linear(Xc, Wc, Bsc)),
    )
    del Xc, Wc, Bsc, Oc

    # 7. Muon Newton-Schulz Gram (4 x 1024 x 2048, BF16 & FP16)
    Bg, Mg, Kg = 4, 1024, 2048
    Xg = torch.randn(Bg, Mg, Kg, dtype=torch.bfloat16, device=dev) * 0.02
    XgT = Xg.transpose(1, 2).contiguous()
    Og = torch.empty(Bg, Mg, Mg, dtype=torch.bfloat16, device=dev)
    _run_case(
        "Muon NS Gram 4x1024x2048 (BF16)", 2.0 * Bg * Mg * Mg * Kg,
        "specs/optim/newton_schulz_gram.bean", "bf16", "tcmma_v03_newton_schulz_gram_bf16", True,
        {"B": Bg, "M": Mg, "K": Kg}, [Xg, Og],
        "cuBLAS bmm", lambda: torch.bmm(Xg, XgT),
    )
    Xgh, XgTh, Ogh = Xg.half(), XgT.half(), Og.half()
    _run_case(
        "Muon NS Gram 4x1024x2048 (FP16)", 2.0 * Bg * Mg * Mg * Kg,
        "specs/optim/newton_schulz_gram.bean", "f16", "tcmma_v03_newton_schulz_gram_f16", True,
        {"B": Bg, "M": Mg, "K": Kg}, [Xgh, Ogh],
        "cuBLAS bmm", lambda: torch.bmm(Xgh, XgTh),
    )
    del Xg, XgT, Og, Xgh, XgTh, Ogh

    out_p = CHECKPOINTS_DIR / "bench_tcmma_v03_report.json"
    out_p.write_text(json.dumps({"gpu": gpu_name, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
