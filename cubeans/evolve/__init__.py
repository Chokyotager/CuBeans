"""Evolutionary optimization & host autotuning (`cubeans.autotune`, `cubeans.evolve`)."""

from cubeans.evolve.engine import AutotuneResult, EvolutionResult, ParetoEntry, autotune, evolve
from cubeans.evolve.mega import (
    MegaEvolutionResult,
    MegaParetoEntry,
    apply_mega_genome,
    derive_mega_genome_schema,
    evolve_megakernel,
)
from cubeans.evolve.memory import (
    MemoryParetoEntry,
    MemoryPolicyResult,
    apply_memory_policy,
    evolve_memory_policy,
)
from cubeans.evolve.policy import (
    PolicyParetoEntry,
    PolicySearchResult,
    apply_model_policy,
    distill_sparse_recovery,
    evolve_model_policy,
    evolve_precision,
    evolve_sparsity,
    kl_divergence_error,
    materialize_sparse_model,
    prepare_adaptive_blocks,
    prepare_adaptive_lm_head,
    prepare_adaptive_model,
)
from cubeans.evolve.surrogate import HAS_SKLEARN, SurrogateMAPElites

__all__ = [
    "AutotuneResult",
    "EvolutionResult",
    "HAS_SKLEARN",
    "MegaEvolutionResult",
    "MegaParetoEntry",
    "MemoryParetoEntry",
    "MemoryPolicyResult",
    "ParetoEntry",
    "PolicyParetoEntry",
    "PolicySearchResult",
    "SurrogateMAPElites",
    "apply_mega_genome",
    "apply_memory_policy",
    "apply_model_policy",
    "autotune",
    "derive_mega_genome_schema",
    "distill_sparse_recovery",
    "evolve",
    "evolve_megakernel",
    "evolve_memory_policy",
    "evolve_model_policy",
    "evolve_precision",
    "evolve_sparsity",
    "kl_divergence_error",
    "materialize_sparse_model",
    "prepare_adaptive_blocks",
    "prepare_adaptive_lm_head",
    "prepare_adaptive_model",
]
