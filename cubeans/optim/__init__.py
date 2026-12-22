"""CuBeans GPU-accelerated optimizers (`cubeans.optim.*`)."""

from cubeans.mega.optimizer_mega import MegaClipAdamW
from cubeans.mega.splitmuon_mega import (
    MegaNorMuon,
    MegaNorMuon as NorMuon,
    MegaSplitMuonD,
    MegaSplitMuonD as SplitMuonD,
    MegaSplitMuonP,
    MegaSplitMuonP as SplitMuonP,
)
from cubeans.optim.adamw import AdamW

__all__ = [
    "AdamW",
    "MegaClipAdamW",
    "MegaNorMuon",
    "MegaSplitMuonD",
    "MegaSplitMuonP",
    "NorMuon",
    "SplitMuonD",
    "SplitMuonP",
]
