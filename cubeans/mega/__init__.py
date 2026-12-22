"""3-Megakernel Split for End-to-End Transformer Training (`cubeans.mega.*`).

  - **Megakernel 1** (`build_llama_fwd_loss_megagraph`): Forward + Final Norm + LM Head + CrossEntropy Loss.
  - **Megakernel 2** (`build_llama_bwd_megagraph`): Reverse-Layer Backward writing `dW` straight into MK3.
  - **Megakernel 3** (`build_optimizer_megagraph`, `MegaClipAdamW`): Dedicated high-occupancy
    persistent `Global L2 Grad-Norm -> Clip -> Decoupled AdamW` optimizer (`~608 GB/s`, `2.19x` vs PyTorch).
"""

from cubeans.mega.optimizer_mega import (
    MegaClipAdamW,
    build_optimizer_megagraph,
    compile_optimizer_megakernel,
)
from cubeans.mega.splitmuon_mega import (
    MUON_NS,
    POLAR_EXPRESS_5,
    MegaNorMuon,
    MegaSplitMuonD,
    MegaSplitMuonP,
    build_splitmuon_post_megagraph,
    build_splitmuon_pre_megagraph,
    compile_splitmuon_post_megakernel,
    compile_splitmuon_pre_megakernel,
    nsfunc,
)
from cubeans.mega.training import (
    ThreeMegaLlamaTrainer,
    build_llama_bwd_megagraph,
    build_llama_fwd_loss_megagraph,
)

__all__ = [
    "MUON_NS",
    "POLAR_EXPRESS_5",
    "MegaClipAdamW",
    "MegaNorMuon",
    "MegaSplitMuonD",
    "MegaSplitMuonP",
    "ThreeMegaLlamaTrainer",
    "build_llama_bwd_megagraph",
    "build_llama_fwd_loss_megagraph",
    "build_optimizer_megagraph",
    "build_splitmuon_post_megagraph",
    "build_splitmuon_pre_megagraph",
    "compile_optimizer_megakernel",
    "compile_splitmuon_post_megakernel",
    "compile_splitmuon_pre_megakernel",
    "nsfunc",
]
