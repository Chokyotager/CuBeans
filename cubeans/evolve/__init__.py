"""Evolutionary optimization & host autotuning (`cubeans.autotune`, `cubeans.evolve`)."""

from cubeans.evolve.engine import AutotuneResult, EvolutionResult, ParetoEntry, autotune, evolve
from cubeans.evolve.mega import (
    MegaEvolutionResult,
    MegaParetoEntry,
    apply_mega_genome,
    derive_mega_genome_schema,
    evolve_megakernel,
)
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites

__all__ = [
    "AutotuneResult",
    "EvolutionResult",
    "HAS_SKLEARN",
    "MegaEvolutionResult",
    "MegaParetoEntry",
    "ParetoEntry",
    "SurrogateMAPElites",
    "apply_mega_genome",
    "autotune",
    "derive_mega_genome_schema",
    "evolve",
    "evolve_megakernel",
]
