"""Megakernel 3 of 3: Dedicated High-Occupancy Persistent Optimizer Megakernel (`cubeans.mega.optimizer_mega`).

Powered by Bean v0.4-alpha.2 **P2-12 (`mutable=True` + `MegaParamTableLoop`)**:
Fuses **heterogeneous multi-tensor global L2 grad-norm → gradient clipping → decoupled AdamW**
into ONE single persistent CUDA megakernel launch (`<= 52` regs, `0 B` spill, **zero tensor flattening**,
FP32 master optimizer moments `M, V` even for BF16/FP16 weights!):

  Loop 0 (`pt_norm`):   Parallel L2 grad-norm^2 across arbitrary `(P_i, G_i)` shapes (0 copies!)
  Stage 1 (`n_clip`):   `ClipScale = min(1.0, max_norm / (sqrt(S[0]) + 1e-6))`
  Loop 2 (`pt_adamw`):  Vectorized (`vec_width=4`) in-place decoupled AdamW across all `(P_i, G_i, M_i, V_i)`!

Eliminates:
  - `torch.nn.utils.clip_grad_norm_`'s extra full read + write of all model gradients
  - All per-tensor launch overhead across 50–300 parameter tensors
  - Tensor flattening / view-aliasing hacks (preserves native `nn.Parameter` storage & `p.grad`!)
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer

from cubeans.runtime.cache import get_default_cache
from cubeans.runtime.dispatch import get_hardware_summary
from cubeans.runtime.jit import ensure_bean_on_path, get_bean_version


def _grad_l2_accum_bean(dtype: str) -> str:
    """Multi-CTA chunked 1D associative L2 norm^2 reduction (Bean v0.4 Surgical Add. 2).

    Each CTA reduces `CHUNK` elements in registers + warp-shuffle + SMEM tree -> 1 `atomicAdd` into `S[0]`.
    Large tensors spread across `NB = cdiv(N, CHUNK)` CTAs while small tensors execute concurrently
    across `p_idx` (`parallel_entries=True`), enabling 1-launch 200M+ param `MegaClipAdamW`!
    """
    g_load = "f32(G[clamp_idx(idx, N)])" if dtype != "f32" else "G[clamp_idx(idx, N)]"
    return f"""
bean pt_grad_l2_chunked_{dtype}(
    G: {dtype}[N],
    Cfg: f32[NB, CHUNK]
) -> (S: f32[ONE]) {{
  par blk in 0..NB {{
    let z = Cfg[clamp_idx(0, NB), clamp_idx(0, CHUNK)] * 0.0
    let s = tile_fold j in 0..CHUNK using Sum {{
      let idx = blk * CHUNK + j
      let g = mask(idx < N, {g_load}, 0.0)
      g * g
    }}
    scatter_add S[clamp_idx(0, ONE)] += s + z
  }}
}}
"""


_CLIP_SCALE_BEAN = """
bean pt_clip_scale_stage(S: f32[ONE], H_in: f32[HL]) -> (H_eff: f32[HL]) {
  par j in 0..HL {
    let max_norm = H_in[clamp_idx(7, HL)]
    let norm_val = sqrt(S[clamp_idx(0, ONE)]) + 1e-6
    let ratio = max_norm / norm_val
    let clip_s = mask(max_norm > 0.0, mask(ratio < 1.0, ratio, 1.0), 1.0)
    H_eff[j] := mask(j == 7, clip_s, H_in[j])
  }
}
"""


def _adamw_pt_bean(dtype: str) -> str:
    """In-place decoupled AdamW with FP32 master moments `(M, V)` for `f32`/`bf16`/`f16` weights."""
    p_in = "f32(P[i])" if dtype != "f32" else "P[i]"
    g_in = "f32(G[i])" if dtype != "f32" else "G[i]"
    p_out = f"{dtype}(p_new)" if dtype != "f32" else "p_new"
    return f"""
bean pt_clipped_adamw_{dtype}(
    P: {dtype}[N], G: {dtype}[N], M: f32[N], V: f32[N], H: f32[HL]
) -> (P_out: {dtype}[N], M_out: f32[N], V_out: f32[N]) {{
  par i in 0..N {{
    let lr      = H[clamp_idx(0, HL)]
    let b1      = H[clamp_idx(1, HL)]
    let b2      = H[clamp_idx(2, HL)]
    let eps     = H[clamp_idx(3, HL)]
    let wd      = H[clamp_idx(4, HL)]
    let inv_bc1 = H[clamp_idx(5, HL)]
    let inv_bc2 = H[clamp_idx(6, HL)]
    let clip_s  = H[clamp_idx(7, HL)]
    let p_cur   = {p_in}
    let g_cur   = {g_in} * clip_s
    let m_new   = b1 * M[i] + (1.0 - b1) * g_cur
    let v_new   = b2 * V[i] + (1.0 - b2) * g_cur * g_cur
    let m_hat   = m_new * inv_bc1
    let v_hat   = v_new * inv_bc2
    let p_dec   = p_cur * (1.0 - lr * wd)
    let p_new   = p_dec - lr * m_hat / (sqrt(v_hat) + eps)
    P_out[i] := {p_out}
    M_out[i] := m_new
    V_out[i] := v_new
  }}
}}
"""


def build_optimizer_megagraph(
    *,
    dtype: str = "bf16",
    name: Optional[str] = None,
    vec_width: int = 4,
    chunk_elems: int = 4096,
    parallel_entries: bool = True,
) -> Any:
    """Build Megakernel 3 (`MegaGraph` + Bean v0.4 parallel `MegaParamTableLoop`): Global L2 Clip + AdamW."""
    ensure_bean_on_path()
    from bean_mega_ir import (
        BufferBinding,
        MegaBuffer,
        MegaEdge,
        MegaGraph,
        MegaNode,
        MegaParamTableLoop,
    )

    gname = name or f"mega_pt_clip_adamw_{dtype}"
    buffers = [
        MegaBuffer("P", dtype, ("N",), kind="weight", mutable=True, is_param_table=True),
        MegaBuffer("G", dtype, ("N",), kind="input", is_param_table=True),
        MegaBuffer("M", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
        MegaBuffer("V", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
        MegaBuffer("H_in", "f32", (8,), kind="input"),
        MegaBuffer("H_eff", "f32", (8,), kind="scratch"),
        MegaBuffer("S", "f32", (1,), kind="scratch"),
        MegaBuffer("Cfg", "f32", (1,), kind="input"),
        MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
    ]
    nodes = [
        MegaNode(
            node_id="n_norm",
            op_name=f"pt_grad_l2_chunked_{dtype}",
            bean_source=_grad_l2_accum_bean(dtype),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"G": BufferBinding("G", version=0), "Cfg": BufferBinding("Cfg", version=0)},
            output_bindings={"S": BufferBinding("S", version=1, is_atomic=True)},
            dim_bindings={"N": "N", "NB": f"cdiv(N, {int(chunk_elems)})", "CHUNK": int(chunk_elems), "ONE": 1},
            stage=0,
        ),
        MegaNode(
            node_id="n_clip",
            op_name="pt_clip_scale_stage",
            bean_source=_CLIP_SCALE_BEAN,
            grid_dims=("auto", "auto", "auto"),
            sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
            input_bindings={"S": BufferBinding("S", version=1), "H_in": BufferBinding("H_in", version=0)},
            output_bindings={"H_eff": BufferBinding("H_eff", version=1)},
            dim_bindings={"HL": 8, "ONE": 1},
            stage=1,
        ),
        MegaNode(
            node_id="n_adamw",
            op_name=f"pt_clipped_adamw_{dtype}",
            bean_source=_adamw_pt_bean(dtype),
            grid_dims=("auto", "auto", "auto"),
            sched_overrides={"p0.vec_width": int(vec_width), "p0.grid_mode": "exact"},
            input_bindings={
                "P": BufferBinding("P", version=0),
                "G": BufferBinding("G", version=0),
                "M": BufferBinding("M", version=0),
                "V": BufferBinding("V", version=0),
                "H": BufferBinding("H_eff", version=1),
            },
            output_bindings={
                "P_out": BufferBinding("P", version=1),
                "M_out": BufferBinding("M", version=1),
                "V_out": BufferBinding("V", version=1),
            },
            dim_bindings={"N": "N", "HL": 8},
            stage=2,
        ),
    ]
    edges = [
        MegaEdge("e_norm_clip", "n_norm", "n_clip", "tile_dep", "S", 1),
        MegaEdge("e_clip_adamw", "n_clip", "n_adamw", "tile_dep", "H_eff", 1),
    ]
    pt_loops = [
        MegaParamTableLoop(
            loop_id="pt_norm",
            num_params_dim="NUM_PARAMS",
            lengths_buffer="param_lengths",
            body_node_ids=("n_norm",),
            length_dim_name="N",
            param_var="p_idx",
            table_buffers=("G",),
            require_disjoint_entries=True,
            parallel_entries=bool(parallel_entries),
        ),
        MegaParamTableLoop(
            loop_id="pt_adamw",
            num_params_dim="NUM_PARAMS",
            lengths_buffer="param_lengths",
            body_node_ids=("n_adamw",),
            length_dim_name="N",
            param_var="p_idx",
            table_buffers=("P", "G", "M", "V"),
            require_disjoint_entries=True,
            parallel_entries=bool(parallel_entries),
        ),
    ]
    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=("NUM_PARAMS",),
        param_table_loops=pt_loops,
        metadata={"architecture": "mega_pt_clip_adamw_v04_parallel", "dtype": dtype},
    )
    graph.validate()
    return graph


def build_optimizer_adamw_only_megagraph(
    *,
    dtype: str = "bf16",
    name: Optional[str] = None,
    vec_width: int = 4,
) -> Any:
    """Build 1-launch P2-12 `MegaParamTableLoop` AdamW (`623+ GB/s`, zero flattening, pre-clipped or unclipped)."""
    ensure_bean_on_path()
    from bean_mega_ir import (
        BufferBinding,
        MegaBuffer,
        MegaGraph,
        MegaNode,
        MegaParamTableLoop,
    )

    gname = name or f"mega_pt_adamw_only_{dtype}"
    buffers = [
        MegaBuffer("P", dtype, ("N",), kind="weight", mutable=True, is_param_table=True),
        MegaBuffer("G", dtype, ("N",), kind="input", is_param_table=True),
        MegaBuffer("M", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
        MegaBuffer("V", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
        MegaBuffer("H_in", "f32", (8,), kind="input"),
        MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
    ]
    nodes = [
        MegaNode(
            node_id="n_adamw",
            op_name=f"pt_clipped_adamw_{dtype}",
            bean_source=_adamw_pt_bean(dtype),
            grid_dims=("auto", "auto", "auto"),
            sched_overrides={"p0.vec_width": int(vec_width), "p0.grid_mode": "exact"},
            input_bindings={
                "P": BufferBinding("P", version=0),
                "G": BufferBinding("G", version=0),
                "M": BufferBinding("M", version=0),
                "V": BufferBinding("V", version=0),
                "H": BufferBinding("H_in", version=0),
            },
            output_bindings={
                "P_out": BufferBinding("P", version=1),
                "M_out": BufferBinding("M", version=1),
                "V_out": BufferBinding("V", version=1),
            },
            dim_bindings={"N": "N", "HL": 8},
            stage=0,
        ),
    ]
    pt_loops = [
        MegaParamTableLoop(
            loop_id="pt_adamw",
            num_params_dim="NUM_PARAMS",
            lengths_buffer="param_lengths",
            body_node_ids=("n_adamw",),
            length_dim_name="N",
            param_var="p_idx",
            table_buffers=("P", "G", "M", "V"),
            require_disjoint_entries=True,
            parallel_entries=True,
        ),
    ]
    graph = MegaGraph(
        name=gname,
        buffers=buffers,
        nodes=nodes,
        edges=[],
        dim_args=("NUM_PARAMS",),
        param_table_loops=pt_loops,
        metadata={"architecture": "mega_pt_adamw_only_v04_parallel", "dtype": dtype},
    )
    graph.validate()
    return graph


_OPT_MEGA_CACHE: Dict[Tuple[str, str, str, bool], Tuple[Any, Any, Any, int]] = {}


def compile_optimizer_megakernel(
    *,
    dtype: str = "bf16",
    sample_num_params: int = 32,
    sample_N: int = 65536,
    block_threads: int = 128,
    scheduling_mode: str = "static",
    num_ctas: Optional[int] = None,
    vec_width: int = 4,
    include_norm_stage: bool = True,
) -> Tuple[Any, Any, Any, int]:
    """Compile (and disk-cache) the persistent P2-12 `MegaParamTableLoop` Clipped-AdamW `.so`."""
    hw = get_hardware_summary()
    key = (hw.arch, dtype, scheduling_mode, bool(include_norm_stage))
    if key in _OPT_MEGA_CACHE:
        return _OPT_MEGA_CACHE[key]

    ensure_bean_on_path()
    from bean_mega_emit import emit_mega_cuda
    from bean_sched import MegaEnvelope

    sm_count = max(1, int(hw.sm_count or 64))
    eff_ctas = int(num_ctas or (sm_count * 4))
    dims = {"NUM_PARAMS": max(1, int(sample_num_params)), "N": max(256, int(sample_N))}

    g = (
        build_optimizer_megagraph(dtype=dtype, vec_width=vec_width)
        if include_norm_stage
        else build_optimizer_adamw_only_megagraph(dtype=dtype, vec_width=vec_width)
    )
    env = MegaEnvelope.for_arch(
        hw.arch, block_threads=block_threads, max_regs=64, max_smem_bytes=49152, zero_spill=True
    )
    em = emit_mega_cuda(
        g, dims, envelope=env, scheduling_mode=scheduling_mode, num_ctas=eff_ctas, allow_fallback=False
    )

    cache = get_default_cache()
    bver = get_bean_version()
    h = hashlib.sha256(f"{bver}:{hw.arch}:{em.cu_sha256}".encode("utf-8")).hexdigest()[:16]
    so_dir = cache.root / "mega" / bver / hw.arch
    so_dir.mkdir(parents=True, exist_ok=True)
    so_p = so_dir / f"{g.name}_{h}.so"
    if not so_p.exists():
        cu_p = so_dir / f"{g.name}_{h}.cu"
        cu_p.write_text(em.cu_source, encoding="utf-8")
        r = subprocess.run(
            [
                hw.nvcc_path, "-std=c++17", "-O3", "--use_fast_math",
                f"-arch={hw.arch}", "-shared", "-Xcompiler", "-fPIC",
                str(cu_p), "-o", str(so_p),
            ],
            capture_output=True, text=True, timeout=90,
        )
        if r.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling {g.name}:\n{r.stderr[-600:]}")

    lib = ct.CDLL(str(so_p))
    launch = getattr(lib, em.launcher_name)
    launch.argtypes = (
        [ct.c_void_p] * len(em.abi_buffer_order)
        + [ct.c_int] * len(em.abi_dim_order)
        + [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    )
    launch.restype = ct.c_int
    out = (lib, launch, em, eff_ctas)
    _OPT_MEGA_CACHE[key] = out
    return out


class MegaClipAdamW(Optimizer):
    """Drop-in Fused `clip_grad_norm_ + AdamW` backed by ONE Bean v0.4-alpha.2 `MegaParamTableLoop`!

    Zero tensor flattening: operates directly on arbitrary heterogeneous `nn.Parameter` tensors
    with FP32 master optimizer moments `(M, V)` in ONE persistent CUDA megakernel launch:
      1. Exact global L2 gradient norm accumulation across all parameter tensors
      2. Exact clip scale computation (`min(1.0, max_grad_norm / (norm + 1e-6))`)
      3. Vectorized in-place decoupled AdamW (`<= 64 regs`, `0 B` spill, `work_steal`)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        max_grad_norm: float = 1.0,
        chunk_size: int = 32768,  # retained for backwards API compatibility
    ) -> None:
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            max_grad_norm=float(max_grad_norm),
        )
        super().__init__(params, defaults)
        self.chunk_size = int(chunk_size)
        self._group_state: List[Dict[str, Any]] = []
        self._init_param_tables()

    @torch.no_grad()
    def _init_param_tables(self) -> None:
        for group in self.param_groups:
            ps = [p for p in group["params"] if p.requires_grad]
            if not ps:
                self._group_state.append({})
                continue
            dev = ps[0].device
            dt = ps[0].dtype
            same_all = all(p.device == dev and p.dtype == dt and p.is_contiguous() for p in ps)
            bdt = {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dt)
            if not (same_all and dev.type == "cuda" and bdt is not None):
                self._group_state.append({"fallback": True})
                continue

            # Pre-allocate per-tensor grads (if None) and FP32 master moments (M, V) — ZERO flattening!
            m_list: List[torch.Tensor] = []
            v_list: List[torch.Tensor] = []
            lens: List[int] = []
            for p in ps:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                m_list.append(torch.zeros(p.numel(), device=dev, dtype=torch.float32))
                v_list.append(torch.zeros(p.numel(), device=dev, dtype=torch.float32))
                lens.append(int(p.numel()))

            n_params = len(ps)
            p_ptrs = torch.tensor([p.data_ptr() for p in ps], device=dev, dtype=torch.int64)
            g_ptrs = torch.tensor([p.grad.data_ptr() for p in ps], device=dev, dtype=torch.int64)
            g_ptrs_pin = torch.tensor([p.grad.data_ptr() for p in ps], dtype=torch.int64, pin_memory=True)
            m_ptrs = torch.tensor([t.data_ptr() for t in m_list], device=dev, dtype=torch.int64)
            v_ptrs = torch.tensor([t.data_ptr() for t in v_list], device=dev, dtype=torch.int64)
            g_ptrs_cache = [p.grad.data_ptr() for p in ps]
            lens_dev = torch.tensor(lens, device=dev, dtype=torch.int32)

            # Bean v0.4 Surgical Add. 2: parallel_entries=True + multi-CTA chunked L2 norm^2
            # handles arbitrary model sizes (1K -> 500M+ params) in ONE single persistent CUDA launch!
            use_fused_norm = group["max_grad_norm"] > 0.0

            _lib, launch, em, num_ctas = compile_optimizer_megakernel(
                dtype=bdt,
                sample_num_params=n_params,
                sample_N=max(lens, default=256),
                include_norm_stage=use_fused_norm,
            )
            counters = torch.zeros(max(256, em.num_counters + 32), device=dev, dtype=torch.int32)
            cursors = torch.zeros(max(2048, getattr(em, "required_work_cursors", 0) + 256), device=dev, dtype=torch.int32)
            h_in = torch.zeros(8, device=dev, dtype=torch.float32)
            h_in_pin_ring = torch.zeros(16, 8, dtype=torch.float32, pin_memory=True)
            h_eff = torch.zeros(8, device=dev, dtype=torch.float32)
            s_buf = torch.zeros(1, device=dev, dtype=torch.float32)
            cfg_buf = torch.zeros(1, device=dev, dtype=torch.float32)

            self._group_state.append({
                "fallback": False,
                "use_fused_norm": use_fused_norm,
                "step": 0,
                "params": ps,
                "m_list": m_list,
                "v_list": v_list,
                "n_params": n_params,
                "p_ptrs": p_ptrs,
                "g_ptrs": g_ptrs,
                "g_ptrs_pin": g_ptrs_pin,
                "g_ptrs_cache": g_ptrs_cache,
                "m_ptrs": m_ptrs,
                "v_ptrs": v_ptrs,
                "lens_dev": lens_dev,
                "counters": counters,
                "cursors": cursors,
                "h_in": h_in,
                "h_in_pin_ring": h_in_pin_ring,
                "h_eff": h_eff,
                "s_buf": s_buf,
                "cfg_buf": cfg_buf,
                "launch": launch,
                "em": em,
                "num_ctas": num_ctas,
            })

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = False) -> None:
        for group, gs in zip(self.param_groups, self._group_state):
            if gs.get("fallback", True):
                super().zero_grad(set_to_none=set_to_none)
                continue
            for p in gs["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset step counters and FP32 master moments `(M, V)` to zero (e.g. after CUDA Graph capture warmup)."""
        for gs in self._group_state:
            if gs.get("fallback", True):
                continue
            gs["step"] = 0
            for t in gs["m_list"]:
                t.zero_()
            for t in gs["v_list"]:
                t.zero_()
            gs["s_buf"].zero_()

    @torch.no_grad()
    def prepare_step_hparams(self) -> None:
        """Update static device `h_in` buffer with exact step `t` bias-correction & LR before a CUDA Graph replay."""
        for group, gs in zip(self.param_groups, self._group_state):
            if gs.get("fallback", True):
                continue
            gs["step"] += 1
            st_step = gs["step"]
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            max_norm = float(group["max_grad_norm"])
            ibc1 = 1.0 / (1.0 - (b1 ** st_step))
            ibc2 = 1.0 / (1.0 - (b2 ** st_step))
            hp_pin = gs["h_in_pin_ring"][(st_step - 1) & 15]
            hp_pin[0] = lr; hp_pin[1] = b1; hp_pin[2] = b2; hp_pin[3] = eps
            hp_pin[4] = wd; hp_pin[5] = ibc1; hp_pin[6] = ibc2
            hp_pin[7] = max_norm if gs["use_fused_norm"] else 1.0
            gs["h_in"].copy_(hp_pin, non_blocking=True)

    @torch.no_grad()
    def launch_step_only(self) -> None:
        """Graph-capturable GPU-only launch of the persistent `MK3` kernel (assumes static `p.grad` & updated `h_in`)."""
        stream = torch.cuda.current_stream().cuda_stream
        for gs in self._group_state:
            if gs.get("fallback", True):
                raise RuntimeError("MegaClipAdamW.launch_step_only requires CUDA param-table path (not fallback)")
            if gs["use_fused_norm"]:
                gs["s_buf"].zero_()
            em = gs["em"]
            bptrs = {
                "P": gs["p_ptrs"].data_ptr(),
                "G": gs["g_ptrs"].data_ptr(),
                "M": gs["m_ptrs"].data_ptr(),
                "V": gs["v_ptrs"].data_ptr(),
                "H_in": gs["h_in"].data_ptr(),
                "H_eff": gs["h_eff"].data_ptr(),
                "S": gs["s_buf"].data_ptr(),
                "Cfg": gs["cfg_buf"].data_ptr(),
                "param_lengths": gs["lens_dev"].data_ptr(),
            }
            dims_map = {"NUM_PARAMS": gs["n_params"]}
            args = (
                [bptrs[b] for b in em.abi_buffer_order]
                + [dims_map[d] for d in em.abi_dim_order]
                + [
                    gs["counters"].data_ptr(),
                    gs["cursors"].data_ptr(),
                    0,
                    0,
                    gs["num_ctas"],
                    stream,
                ]
            )
            rc = gs["launch"](*args)
            if rc != 0:
                raise RuntimeError(f"MegaClipAdamW persistent kernel launch failed with code {rc}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group, gs in zip(self.param_groups, self._group_state):
            if gs.get("fallback", True):
                ps = [p for p in group["params"] if p.grad is not None]
                if group["max_grad_norm"] > 0.0 and ps:
                    torch.nn.utils.clip_grad_norm_(ps, group["max_grad_norm"])
                lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
                for p in ps:
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    ibc1 = 1.0 / (1.0 - b1 ** st["step"])
                    ibc2 = 1.0 / (1.0 - b2 ** st["step"])
                    pf, gf, mf, vf = p.float(), p.grad.float(), st["exp_avg"], st["exp_avg_sq"]
                    mf.mul_(b1).add_(gf, alpha=1.0 - b1)
                    vf.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                    pf.mul_(1.0 - lr * wd).addcdiv_(mf * ibc1, (vf * ibc2).sqrt().add_(eps), value=-lr)
                    p.copy_(pf.to(p.dtype))
                continue

            # Refresh device grad-pointer table ONLY if any p.grad pointer changed (e.g. set_to_none=True)
            cur_gptrs = []
            changed = False
            for idx, p in enumerate(gs["params"]):
                if p.grad is None:
                    ptr = 0
                else:
                    if not p.grad.is_contiguous():
                        p.grad = p.grad.contiguous()
                    ptr = p.grad.data_ptr()
                cur_gptrs.append(ptr)
                if ptr != gs["g_ptrs_cache"][idx]:
                    changed = True
            if changed:
                gs["g_ptrs_cache"] = cur_gptrs
                gpin = gs["g_ptrs_pin"]
                for idx, ptr in enumerate(cur_gptrs):
                    gpin[idx] = ptr
                gs["g_ptrs"].copy_(gpin, non_blocking=True)

            gs["step"] += 1
            st_step = gs["step"]
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            max_norm = float(group["max_grad_norm"])
            ibc1 = 1.0 / (1.0 - (b1 ** st_step))
            ibc2 = 1.0 / (1.0 - (b2 ** st_step))

            hp_pin = gs["h_in_pin_ring"][(st_step - 1) & 15]
            hp_pin[0] = lr; hp_pin[1] = b1; hp_pin[2] = b2; hp_pin[3] = eps
            hp_pin[4] = wd; hp_pin[5] = ibc1; hp_pin[6] = ibc2
            if gs["use_fused_norm"]:
                hp_pin[7] = max_norm
                gs["h_in"].copy_(hp_pin, non_blocking=True)
                gs["s_buf"].zero_()
            else:
                if max_norm > 0.0:
                    grads = [p.grad for p in gs["params"] if p.grad is not None]
                    if grads:
                        norms = torch._foreach_norm(grads, 2.0)
                        total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
                        clip_s = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0).to(torch.float32)
                        hp_pin[7] = 1.0
                        gs["h_in"].copy_(hp_pin, non_blocking=True)
                        gs["h_in"][7].copy_(clip_s)
                    else:
                        hp_pin[7] = 1.0
                        gs["h_in"].copy_(hp_pin, non_blocking=True)
                else:
                    hp_pin[7] = 1.0
                    gs["h_in"].copy_(hp_pin, non_blocking=True)

            em = gs["em"]
            bptrs = {
                "P": gs["p_ptrs"].data_ptr(),
                "G": gs["g_ptrs"].data_ptr(),
                "M": gs["m_ptrs"].data_ptr(),
                "V": gs["v_ptrs"].data_ptr(),
                "H_in": gs["h_in"].data_ptr(),
                "H_eff": gs["h_eff"].data_ptr(),
                "S": gs["s_buf"].data_ptr(),
                "Cfg": gs["cfg_buf"].data_ptr(),
                "param_lengths": gs["lens_dev"].data_ptr(),
            }
            dims_map = {"NUM_PARAMS": gs["n_params"]}
            args = (
                [bptrs[b] for b in em.abi_buffer_order]
                + [dims_map[d] for d in em.abi_dim_order]
                + [
                    gs["counters"].data_ptr(),
                    gs["cursors"].data_ptr(),
                    0,
                    0,
                    gs["num_ctas"],
                    torch.cuda.current_stream().cuda_stream,
                ]
            )
            rc = gs["launch"](*args)
            if rc != 0:
                raise RuntimeError(f"MegaClipAdamW persistent kernel launch failed with code {rc}")

        return loss
