"""Reusable Evolutionary Optimizers (`cubeans.evolve.optimizers`).

Provides a clean, domain-agnostic Ask-Tell optimizer hierarchy shared across all
CuBeans evolution backends (joint trainable GEMM `.cbean`, lossy Attention `.cbean`,
free-rein `.gbean v2` pairs, generic FX-transpiled ops, and custom user search spaces):

  - `EvolutionaryOptimizer`: abstract Ask-Tell base class (`bind`, `ask`, `tell`, `pareto_front`, `stats`).
  - `MAPElitesOptimizer`: mechanism-aware MAP-Elites with adaptive UCB operator selection.
  - `SurrogateMAPElitesOptimizer`: `ExtraTrees` feasibility + `(fitness, error)` surrogate pre-filtering
    before paying `nvcc` compilation cost (with seamless fallback when `scikit-learn` is absent).
  - `BilevelSurrogateOptimizer`: outer `SurrogateMAPElitesOptimizer` for structural/algorithmic search
    coupled with an inner memetic `@cuda` schedule-tuning burst for promising new structures.
  - `PTEMCSurrogateOptimizer` *(default)*: Liang & Wong Parallel Tempering + Evolutionary Monte Carlo
    (multi-temperature replica ladder, surrogate-guided Boltzmann proposals, cross-replica crossover,
    exact Metropolis-Hastings acceptance & even/odd replica exchange on true GPU energies) backed by
    mechanism-aware MAP-Elites and bi-level `@cuda` schedule polish.
  - `RandomSearchOptimizer`: uniform random mutation baseline for ablations.

All spelling consistently uses US English (`optimizer` / `optimizers`).
"""

from __future__ import annotations

import itertools
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from cubeans.evolve._acquisition import (
    feasibility_probabilities,
    hypervolume_gains,
    tree_predictions,
)

try:
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    HAS_SKLEARN = True
except Exception:
    ExtraTreesClassifier = None  # type: ignore[assignment]
    ExtraTreesRegressor = None  # type: ignore[assignment]
    HAS_SKLEARN = False


# ============================================================================
# 1. Domain-Agnostic Ask-Tell Data Structures
# ============================================================================

@dataclass
class CandidateOutcome:
    """Standardized evaluation feedback reported to `EvolutionaryOptimizer.tell(...)`."""

    fingerprint: str
    fitness: float                  # Primary objective to MAXIMIZE (e.g., speedup vs baseline)
    error: float                    # Secondary objective to MINIMIZE (e.g., relative RMSE)
    cosine: float = 1.0
    feasible: bool = True
    trainable: bool = False
    mechanism: str = "default"      # Structural/hardware family tag (for mechanism-aware niches)
    failed: bool = False            # Compile failure / resource cap / NaN
    fidelity: str = "full"          # "full" | "screen" (for multi-fidelity ASHA)
    payload: Any = None             # Optional backend-specific record


@dataclass
class EvolutionSpace:
    """Domain hooks binding a genome family to any `EvolutionaryOptimizer`."""

    seeds: Sequence[Any]
    fingerprint_fn: Callable[[Any], str]
    mutate_fn: Callable[[Any, random.Random], Any]
    crossover_fn: Optional[Callable[[Any, Any, random.Random], Any]] = None
    schedule_mutate_fn: Optional[Callable[[Any, random.Random], Any]] = None
    mechanism_fn: Optional[Callable[[Any], str]] = None
    features_fn: Optional[Callable[[Any], Sequence[float]]] = None
    continuous_get_fn: Optional[Callable[[Any], Sequence[float]]] = None
    continuous_set_fn: Optional[Callable[[Any, Sequence[float]], Any]] = None


# ============================================================================
# 2. Abstract Base Optimizer
# ============================================================================

class EvolutionaryOptimizer(ABC):
    """Abstract Ask-Tell evolutionary optimizer reusable across all CuBeans APIs."""

    name: str = "base"

    def __init__(self, *, max_dup_streak: int = 200) -> None:
        self.max_dup_streak = int(max_dup_streak)
        self._space: Optional[EvolutionSpace] = None
        self._rng: random.Random = random.Random(20261223)
        self._seen: set[str] = set()
        self._outcomes: List[CandidateOutcome] = []
        self._n_failed: int = 0
        self._seed_idx: int = 0
        self._dup_streak: int = 0
        self._last_op_by_fp: Dict[str, str] = {}

    @abstractmethod
    def clone(self) -> "EvolutionaryOptimizer":
        """Return a fresh, unbound copy with the same hyperparameters."""

    def bind(self, space: EvolutionSpace, *, seed: int = 20261223) -> "EvolutionaryOptimizer":
        """Bind this optimizer to a search space and reset runtime state."""
        if not space.seeds:
            raise ValueError("EvolutionSpace requires at least one seed candidate")
        self._space = space
        self._rng = random.Random(seed)
        self._seen = set()
        self._outcomes = []
        self._n_failed = 0
        self._seed_idx = 0
        self._dup_streak = 0
        self._last_op_by_fp = {}
        self._on_bind()
        return self

    def _on_bind(self) -> None:
        """Hook for subclasses to reset internal archives/surrogates on `bind()`."""

    def seed_existing(self, candidate: Any, outcome: CandidateOutcome) -> None:
        """Warm-start the optimizer from resumed checkpoint records."""
        self._seen.add(outcome.fingerprint)
        self.tell(candidate, outcome)

    def _require_space(self) -> EvolutionSpace:
        if self._space is None:
            raise RuntimeError(f"{self.__class__.__name__} must be bound via .bind(space) before use")
        return self._space

    @abstractmethod
    def _propose(self) -> Optional[Tuple[Any, str]]:
        """Generate one candidate `(genome, operator_tag)` after initial seeds are exhausted."""

    def ask(self) -> Optional[Tuple[Any, str]]:
        """Propose the next unseen `(candidate, tag)` or `None` if search space is exhausted."""
        space = self._require_space()
        while self._seed_idx < len(space.seeds):
            cand = space.seeds[self._seed_idx]
            self._seed_idx += 1
            fp = space.fingerprint_fn(cand)
            if fp not in self._seen:
                self._seen.add(fp)
                self._last_op_by_fp[fp] = "seed"
                self._dup_streak = 0
                return cand, "seed"

        while self._dup_streak < self.max_dup_streak:
            prop = self._propose()
            if prop is None:
                self._dup_streak += 1
                continue
            cand, tag = prop
            fp = space.fingerprint_fn(cand)
            if fp in self._seen:
                self._dup_streak += 1
                continue
            self._seen.add(fp)
            self._last_op_by_fp[fp] = tag
            self._dup_streak = 0
            return cand, tag
        return None

    def ask_batch(self, batch_size: int = 4) -> List[Tuple[Any, str]]:
        """Propose up to `batch_size` distinct unseen `(candidate, tag)` pairs for parallel evaluation."""
        out: List[Tuple[Any, str]] = []
        for _ in range(int(batch_size)):
            prop = self.ask()
            if prop is None:
                break
            out.append(prop)
        return out

    def tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        """Record evaluation outcome (including failures) to update internal state."""
        # A bad measurement must not enter the archive, surrogate targets, or
        # PT energy ladder. Preserve the caller's record for diagnostics.
        if not outcome.failed and not (math.isfinite(outcome.fitness) and math.isfinite(outcome.error)):
            outcome = replace(outcome, failed=True, feasible=False, trainable=False)
        self._seen.add(outcome.fingerprint)
        if outcome.failed:
            self._n_failed += 1
        else:
            self._outcomes.append(outcome)
        self._on_tell(candidate, outcome)

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        """Subclass hook called on every `tell()`."""

    def pareto_front(self, *, fidelity: Optional[str] = None) -> List[CandidateOutcome]:
        """Return the non-dominated frontier, maximizing fitness and minimizing error.

        Pass `fidelity="full"` to exclude screening scores before comparing
        candidates or repeated measurements. By default all levels compete.
        Within the selected level, fall back to infeasible results only when
        none are feasible. An unobserved level returns an empty list.
        """
        outcomes = self._outcomes
        if fidelity is not None:
            outcomes = [o for o in outcomes if o.fidelity == fidelity]
        pool = [o for o in outcomes if o.feasible] or outcomes
        by_fp: Dict[str, CandidateOutcome] = {}
        for o in pool:
            prev = by_fp.get(o.fingerprint)
            if prev is None or o.fitness > prev.fitness:
                by_fp[o.fingerprint] = o
        # Sweep from smallest error to largest. Within an error level, faster
        # points come first. Only a trainable point can dominate a trainable
        # one, hence the two best-so-far records. Exact ties survive.
        front: List[CandidateOutcome] = []
        best = best_trainable = None
        for row in sorted(by_fp.values(), key=lambda o: (o.error, -o.fitness)):
            leader = best_trainable if row.trainable else best
            if (leader is None or row.fitness > leader.fitness
                    or (row.fitness == leader.fitness and row.error == leader.error)):
                front.append(row)
            if best is None or row.fitness > best.fitness:
                best = row
            if row.trainable and (best_trainable is None or row.fitness > best_trainable.fitness):
                best_trainable = row
        return front

    def stats(self) -> Dict[str, Any]:
        return {
            "optimizer": self.name,
            "n_evaluated": len(self._outcomes),
            "n_failed": self._n_failed,
            "n_seen": len(self._seen),
        }


# ============================================================================
# 3. Random Search Baseline
# ============================================================================

class RandomSearchOptimizer(EvolutionaryOptimizer):
    """Uniform random mutation baseline (evaluates seeds then mutates uniformly)."""

    name: str = "random"

    def clone(self) -> "RandomSearchOptimizer":
        return RandomSearchOptimizer(max_dup_streak=self.max_dup_streak)

    def _on_bind(self) -> None:
        self._valid_cands: List[Any] = []

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        if not outcome.failed:
            self._valid_cands.append(candidate)

    def _propose(self) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        pool = self._valid_cands if self._valid_cands else list(space.seeds)
        parent = self._rng.choice(pool)
        try:
            return space.mutate_fn(parent, self._rng), "rand"
        except Exception:
            return None


# ============================================================================
# 4. Mechanism-Aware MAP-Elites + Adaptive Operator Bandit
# ============================================================================

class MAPElitesOptimizer(EvolutionaryOptimizer):
    """Mechanism-aware MAP-Elites with adaptive UCB operator selection.

    Key upgrades over vanilla outcome-only MAP-Elites:
      - Indexes niches by `(tier, mechanism, cos_bin, err_bin)` when `mechanism_niches=True`
        so distinct hardware/sparsity families (e.g., `i8` vs `f8e4m3`, `sink_window` vs `nsa_topk`)
        never prematurely evict each other before their schedules are tuned.
      - Tracks per-operator success rates via a UCB1 bandit over `("mut", "xover", "sched")`
        to automatically steer budget away from high-failure operators.
    """

    name: str = "map_elites"

    def __init__(
        self,
        *,
        mechanism_niches: bool = True,
        crossover_prob: float = 0.25,
        schedule_prob: float = 0.20,
        exploit_prob: float = 0.75,
        adaptive_operators: bool = True,
        max_dup_streak: int = 200,
    ) -> None:
        super().__init__(max_dup_streak=max_dup_streak)
        self.mechanism_niches = bool(mechanism_niches)
        self.crossover_prob = float(crossover_prob)
        self.schedule_prob = float(schedule_prob)
        self.exploit_prob = float(exploit_prob)
        self.adaptive_operators = bool(adaptive_operators)

    def clone(self) -> "MAPElitesOptimizer":
        return MAPElitesOptimizer(
            mechanism_niches=self.mechanism_niches,
            crossover_prob=self.crossover_prob,
            schedule_prob=self.schedule_prob,
            exploit_prob=self.exploit_prob,
            adaptive_operators=self.adaptive_operators,
            max_dup_streak=self.max_dup_streak,
        )

    def _on_bind(self) -> None:
        self._archive: Dict[Tuple[Any, ...], Tuple[Any, CandidateOutcome]] = {}
        self._op_pulls: Dict[str, int] = {"mut": 1, "xover": 1, "sched": 1}
        self._op_rewards: Dict[str, float] = {"mut": 0.6, "xover": 0.5, "sched": 0.6}
        self._best_feasible_fitness: float = 0.0

    def _niche_key(self, outcome: CandidateOutcome) -> Tuple[Any, ...]:
        tier = 2 if outcome.trainable else (1 if outcome.feasible else 0)
        cos_v = outcome.cosine if math.isfinite(outcome.cosine) else 0.0
        err_v = outcome.error if math.isfinite(outcome.error) else 99.0
        c_bin = min(20, max(0, int(round(cos_v * 20.0))))
        r_bin = min(10, max(0, int(min(err_v, 10.0) / 0.05)))
        mech = outcome.mechanism if self.mechanism_niches else ""
        return (tier, mech, c_bin, r_bin)

    def _register_archive(self, candidate: Any, outcome: CandidateOutcome) -> bool:
        """Insert into archive if niche is empty or fitness improved. Returns True iff elite updated."""
        nk = self._niche_key(outcome)
        prev = self._archive.get(nk)
        if prev is None or outcome.fitness > prev[1].fitness:
            self._archive[nk] = (candidate, outcome)
            return True
        return False

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        op_tag = self._last_op_by_fp.get(outcome.fingerprint, "mut")
        op = op_tag.removeprefix("pt_").removeprefix("inner_").split("_", 1)[0]
        op_bucket = op if op in ("sched", "xover") else "mut"

        if outcome.failed:
            reward = 0.0
        else:
            improved_niche = self._register_archive(candidate, outcome)
            if outcome.feasible and outcome.fitness > self._best_feasible_fitness:
                self._best_feasible_fitness = outcome.fitness
                reward = 1.0
            elif improved_niche and outcome.feasible:
                reward = 0.85
            elif improved_niche:
                reward = 0.45
            elif outcome.feasible:
                reward = 0.30
            else:
                reward = 0.10

        if op_tag != "seed":
            self._op_pulls[op_bucket] = self._op_pulls.get(op_bucket, 1) + 1
            self._op_rewards[op_bucket] = self._op_rewards.get(op_bucket, 0.5) + reward

    def _select_parent_pool(self) -> List[Tuple[Any, CandidateOutcome]]:
        elites = list(self._archive.values())
        if not elites:
            return []
        tr_e = [e for e in elites if e[1].trainable]
        fe_e = [e for e in elites if e[1].feasible]
        r = self._rng.random()
        if tr_e and r < self.exploit_prob * 0.72:
            return sorted(tr_e, key=lambda x: x[1].fitness, reverse=True)[:12]
        if fe_e and r < self.exploit_prob:
            return sorted(fe_e, key=lambda x: x[1].fitness, reverse=True)[:16]
        return elites

    def _choose_operator(self, pool_len: int) -> str:
        space = self._require_space()
        ops = ["mut"]
        if space.crossover_fn is not None and pool_len >= 2 and self.crossover_prob > 0.0:
            ops.append("xover")
        if space.schedule_mutate_fn is not None and self.schedule_prob > 0.0:
            ops.append("sched")
        if len(ops) == 1:
            return "mut"
        if not self.adaptive_operators:
            u = self._rng.random()
            crossover = self.crossover_prob if "xover" in ops else 0.0
            if u < crossover:
                return "xover"
            if "sched" in ops and u < crossover + self.schedule_prob:
                return "sched"
            return "mut"

        total = sum(self._op_pulls.get(k, 1) for k in ops)
        ucbs = {}
        for k in ops:
            n_k = max(1, self._op_pulls.get(k, 1))
            mean_k = self._op_rewards.get(k, 0.5) / n_k
            ucbs[k] = mean_k + 0.65 * math.sqrt(math.log(total + 1.0) / n_k)
        # Epsilon-greedy UCB pick
        if self._rng.random() < 0.25:
            return self._rng.choice(ops)
        return max(ops, key=lambda k: ucbs[k])

    def _sample_one_candidate(self) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        pool = self._select_parent_pool()
        if not pool:
            try:
                return space.mutate_fn(self._rng.choice(space.seeds), self._rng), "reseed"
            except Exception:
                return None

        op = self._choose_operator(len(pool))
        try:
            if op == "xover" and space.crossover_fn is not None and len(pool) >= 2:
                p1, p2 = self._rng.sample(pool, 2)
                cand = space.crossover_fn(p1[0], p2[0], self._rng)
                if self._rng.random() < 0.50:
                    cand = space.mutate_fn(cand, self._rng)
                return cand, "xover"
            if op == "sched" and space.schedule_mutate_fn is not None:
                parent = self._rng.choice(pool)[0]
                return space.schedule_mutate_fn(parent, self._rng), "sched"
            parent = self._rng.choice(pool)[0]
            return space.mutate_fn(parent, self._rng), "mut"
        except Exception:
            return None

    def _propose(self) -> Optional[Tuple[Any, str]]:
        return self._sample_one_candidate()

    def stats(self) -> Dict[str, Any]:
        d = super().stats()
        d.update({
            "n_niches": len(self._archive),
            "operator_means": {
                k: round(self._op_rewards[k] / max(1, self._op_pulls[k]), 3)
                for k in self._op_pulls
            },
        })
        return d


# ============================================================================
# 5. Surrogate-Assisted MAP-Elites (`ExtraTrees` Feasibility + UCB Acquisition)
# ============================================================================

class SurrogateMAPElitesOptimizer(MAPElitesOptimizer):
    """Surrogate-Assisted MAP-Elites: pre-filters a CPU mutation pool before compiling on GPU.

    Uses `ExtraTreesClassifier` (`P(valid & feasible)`) + `ExtraTreesRegressor` ensembles
    predicting `(mean, std)` of `fitness` and `error` from `space.features_fn(candidate)`.
    Falls back cleanly to `MAPElitesOptimizer` if `features_fn` is `None`, `scikit-learn`
    is unavailable, or fewer than `warmup_evals` observations have been collected.
    """

    name: str = "surrogate_map_elites"

    def __init__(
        self,
        *,
        pool_size: int = 32,
        warmup_evals: int = 12,
        refit_every: int = 4,
        beta: float = 0.85,
        mechanism_niches: bool = True,
        crossover_prob: float = 0.25,
        schedule_prob: float = 0.20,
        exploit_prob: float = 0.75,
        adaptive_operators: bool = True,
        max_dup_streak: int = 200,
    ) -> None:
        super().__init__(
            mechanism_niches=mechanism_niches,
            crossover_prob=crossover_prob,
            schedule_prob=schedule_prob,
            exploit_prob=exploit_prob,
            adaptive_operators=adaptive_operators,
            max_dup_streak=max_dup_streak,
        )
        self.pool_size = max(4, int(pool_size))
        self.warmup_evals = max(4, int(warmup_evals))
        self.refit_every = max(1, int(refit_every))
        self.beta = float(beta)

    def clone(self) -> "SurrogateMAPElitesOptimizer":
        return SurrogateMAPElitesOptimizer(
            pool_size=self.pool_size,
            warmup_evals=self.warmup_evals,
            refit_every=self.refit_every,
            beta=self.beta,
            mechanism_niches=self.mechanism_niches,
            crossover_prob=self.crossover_prob,
            schedule_prob=self.schedule_prob,
            exploit_prob=self.exploit_prob,
            adaptive_operators=self.adaptive_operators,
            max_dup_streak=self.max_dup_streak,
        )

    def _on_bind(self) -> None:
        super()._on_bind()
        self._X_all: List[List[float]] = []
        self._y_ok: List[int] = []
        self._X_ok: List[List[float]] = []
        self._y_fit: List[float] = []
        self._y_err: List[float] = []
        self._clf: Any = None
        self._reg_fit: Any = None
        self._reg_err: Any = None
        self._since_fit: int = 0
        self._surrogate_picks: int = 0

    def _extract_features(self, candidate: Any) -> Optional[List[float]]:
        space = self._require_space()
        if space.features_fn is None:
            return None
        try:
            vec = [float(v) for v in space.features_fn(candidate)]
            if not vec or not all(math.isfinite(v) for v in vec):
                return None
            return vec
        except Exception:
            return None

    def _maybe_refit(self) -> None:
        if not HAS_SKLEARN or len(self._X_ok) < self.warmup_evals:
            return
        eff_refit = max(self.refit_every, len(self._X_ok) // 100)
        if self._reg_fit is not None and self._since_fit < eff_refit:
            return
        self._since_fit = 0
        rs = self._rng.randint(0, 1_000_000)
        try:
            # Cap training window for multi-hour runs so refits stay <40 ms even after 5,000+ evals
            X_ok = np.asarray(self._X_ok[-1600:], dtype=np.float32)
            y_fit = np.asarray(self._y_fit[-1600:], dtype=np.float32)
            y_err = np.asarray(self._y_err[-1600:], dtype=np.float32)
            self._reg_fit = ExtraTreesRegressor(n_estimators=24, max_depth=10, random_state=rs).fit(X_ok, y_fit)
            self._reg_err = ExtraTreesRegressor(n_estimators=24, max_depth=10, random_state=rs + 1).fit(X_ok, y_err)

            y_ok_sub = self._y_ok[-2000:]
            if len(set(y_ok_sub)) >= 2:
                X_all = np.asarray(self._X_all[-2000:], dtype=np.float32)
                self._clf = ExtraTreesClassifier(n_estimators=24, max_depth=10, random_state=rs + 2).fit(
                    X_all, np.asarray(y_ok_sub, dtype=np.int32)
                )
            else:
                self._clf = None
        except Exception:
            self._reg_fit = None
            self._reg_err = None
            self._clf = None

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        super()._on_tell(candidate, outcome)
        feat = self._extract_features(candidate)
        if feat is None:
            return
        # Ensure consistent feature dimensionality
        if self._X_all and len(feat) != len(self._X_all[0]):
            return
        self._X_all.append(feat)
        is_good = int((not outcome.failed) and outcome.feasible)
        self._y_ok.append(is_good)
        if not outcome.failed:
            self._X_ok.append(feat)
            self._y_fit.append(float(outcome.fitness))
            self._y_err.append(float(outcome.error))
        self._since_fit += 1
        self._maybe_refit()

    def _score_pool(self, candidates: Sequence[Tuple[Any, str]]) -> int:
        """Return index of best candidate under feasibility-weighted UCB acquisition."""
        if self._reg_fit is None or self._reg_err is None:
            return 0
        feats: List[List[float]] = []
        valid_idx: List[int] = []
        dim = len(self._X_ok[0])
        for i, (cand, _tag) in enumerate(candidates):
            f = self._extract_features(cand)
            if f is not None and len(f) == dim:
                feats.append(f)
                valid_idx.append(i)
        if not feats:
            return 0
        X = np.asarray(feats, dtype=np.float32)
        fit_preds = tree_predictions(self._reg_fit, X)
        fit_mu = fit_preds.mean(axis=0)
        fit_sd = fit_preds.std(axis=0)

        err_preds = tree_predictions(self._reg_err, X)
        err_mu = err_preds.mean(axis=0)

        p_ok = feasibility_probabilities(self._clf, X)

        # Feasibility-weighted UCB favoring high predicted speedup + exploration, penalizing high predicted error
        acq = (0.15 + 0.85 * p_ok) * (fit_mu + self.beta * fit_sd) / (1.0 + np.maximum(0.0, err_mu - 0.15))
        best_local = int(np.argmax(acq))
        self._surrogate_picks += 1
        return valid_idx[best_local]

    def _propose(self) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        if self._reg_fit is None or space.features_fn is None:
            return self._sample_one_candidate()

        pool: List[Tuple[Any, str]] = []
        local_seen: set[str] = set()
        for _ in range(self.pool_size * 2):
            if len(pool) >= self.pool_size:
                break
            prop = self._sample_one_candidate()
            if prop is None:
                continue
            cand, tag = prop
            fp = space.fingerprint_fn(cand)
            if fp in self._seen or fp in local_seen:
                continue
            local_seen.add(fp)
            pool.append((cand, tag))

        if not pool:
            return self._sample_one_candidate()
        best_i = self._score_pool(pool)
        cand, tag = pool[best_i]
        return cand, f"{tag}_surr"

    def stats(self) -> Dict[str, Any]:
        d = super().stats()
        d.update({
            "surrogate_active": self._reg_fit is not None,
            "surrogate_picks": self._surrogate_picks,
        })
        return d


# ============================================================================
# 6. Bi-Level Memetic Surrogate MAP-Elites (Default Recommended Optimizer!)
# ============================================================================

class BilevelSurrogateOptimizer(SurrogateMAPElitesOptimizer):
    """Bi-level Memetic Surrogate MAP-Elites: separates algorithmic evolution from `@cuda` schedule tuning.

    Outer loop (`SurrogateMAPElitesOptimizer`):
      Evolves structural/algorithmic genomes (precision, sparsity, `.gbean v2` IR, constants)
      with mechanism-aware niches, adaptive operator bandits, and `ExtraTrees` surrogate pre-filtering.

    Inner loop (memetic schedule polish):
      Whenever a *new structural champion* enters a niche or improves a feasible mechanism elite,
      queues `inner_schedule_steps` targeted `@cuda` schedule-only mutations (`space.schedule_mutate_fn`)
      on that exact structure—so strong algorithms are never discarded due to an untuned tile schedule!
    """

    name: str = "bilevel_surrogate"

    def __init__(
        self,
        *,
        inner_schedule_steps: int = 3,
        pool_size: int = 32,
        warmup_evals: int = 12,
        refit_every: int = 4,
        beta: float = 0.85,
        mechanism_niches: bool = True,
        crossover_prob: float = 0.25,
        schedule_prob: float = 0.15,
        exploit_prob: float = 0.75,
        adaptive_operators: bool = True,
        max_dup_streak: int = 200,
    ) -> None:
        super().__init__(
            pool_size=pool_size,
            warmup_evals=warmup_evals,
            refit_every=refit_every,
            beta=beta,
            mechanism_niches=mechanism_niches,
            crossover_prob=crossover_prob,
            schedule_prob=schedule_prob,
            exploit_prob=exploit_prob,
            adaptive_operators=adaptive_operators,
            max_dup_streak=max_dup_streak,
        )
        self.inner_schedule_steps = max(0, int(inner_schedule_steps))

    def clone(self) -> "BilevelSurrogateOptimizer":
        return BilevelSurrogateOptimizer(
            inner_schedule_steps=self.inner_schedule_steps,
            pool_size=self.pool_size,
            warmup_evals=self.warmup_evals,
            refit_every=self.refit_every,
            beta=self.beta,
            mechanism_niches=self.mechanism_niches,
            crossover_prob=self.crossover_prob,
            schedule_prob=self.schedule_prob,
            exploit_prob=self.exploit_prob,
            adaptive_operators=self.adaptive_operators,
            max_dup_streak=self.max_dup_streak,
        )

    def _on_bind(self) -> None:
        super()._on_bind()
        self._inner_queue: List[Tuple[Any, int]] = []  # (base_candidate, remaining_steps)
        self._inner_tuned_mechs: Dict[str, float] = {}
        self._inner_evals: int = 0

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        space = self._require_space()
        op_tag = self._last_op_by_fp.get(outcome.fingerprint, "mut")
        prev_best_mech = self._inner_tuned_mechs.get(outcome.mechanism, -1.0)
        super()._on_tell(candidate, outcome)

        # Trigger a short inner schedule-tuning burst when a promising feasible structure breaks through!
        if (
            self.inner_schedule_steps > 0
            and space.schedule_mutate_fn is not None
            and not outcome.failed
            and outcome.feasible
            and not op_tag.startswith("inner_sched")
            and outcome.fitness > prev_best_mech * 1.01
        ):
            self._inner_tuned_mechs[outcome.mechanism] = outcome.fitness
            # Keep queue bounded so inner tuning never starves outer exploration
            if len(self._inner_queue) < 4:
                self._inner_queue.append((candidate, self.inner_schedule_steps))

    def _propose(self) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        # Drain pending inner-loop schedule polish bursts first!
        while self._inner_queue and space.schedule_mutate_fn is not None:
            base_cand, rem = self._inner_queue[0]
            if rem <= 1:
                self._inner_queue.pop(0)
            else:
                self._inner_queue[0] = (base_cand, rem - 1)

            # Generate a mini-pool of schedule mutations on this exact structure & surrogate-rank if ready
            mini: List[Tuple[Any, str]] = []
            local_seen: set[str] = set()
            n_try = 8 if self._reg_fit is not None else 2
            for _ in range(n_try * 2):
                if len(mini) >= n_try:
                    break
                try:
                    c = space.schedule_mutate_fn(base_cand, self._rng)
                except Exception:
                    continue
                fp = space.fingerprint_fn(c)
                if fp not in self._seen and fp not in local_seen:
                    local_seen.add(fp)
                    mini.append((c, "inner_sched"))
            if mini:
                self._inner_evals += 1
                best_i = self._score_pool(mini) if (self._reg_fit is not None and len(mini) > 1) else 0
                return mini[best_i]

        return super()._propose()

    def stats(self) -> Dict[str, Any]:
        d = super().stats()
        d["inner_schedule_evals"] = self._inner_evals
        return d


# ============================================================================
# 7. Parallel Tempering + Evolutionary Monte Carlo + 2D EHVI + CMA-ME
# ============================================================================

def _pareto_front_min_2d(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not pts:
        return []
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    front: List[Tuple[float, float]] = []
    best_y = float("inf")
    for x, y in ordered:
        if y < best_y - 1e-12:
            front.append((x, y))
            best_y = y
    return front


def _hypervolume_min_2d(front: Sequence[Tuple[float, float]], ref_x: float, ref_y: float) -> float:
    hv = 0.0
    prev_y = ref_y
    for x, y in front:
        if x < ref_x and y < prev_y:
            hv += (ref_x - x) * (prev_y - y)
            prev_y = y
    return hv


class _CMAEmitter:
    """Compact Covariance Matrix Adaptation emitter (CMA-ME) for correlated continuous knobs."""

    def __init__(self, dim: int, *, sigma: float = 0.12) -> None:
        self.dim = max(1, int(dim))
        self.sigma = float(sigma)
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self._buf: List[Tuple[np.ndarray, float]] = []
        self.updates: int = 0
        self._initialized: bool = False

    def sample(self, base_vec: Sequence[float], rng: random.Random) -> List[float]:
        bv = np.asarray(base_vec, dtype=np.float64)
        if not self._initialized:
            self.mean = bv.copy()
            self._initialized = True
        # Blend elite base with learned covariance direction
        center = 0.65 * bv + 0.35 * self.mean
        try:
            L = np.linalg.cholesky(self.C + 1e-6 * np.eye(self.dim))
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.maximum(np.diag(self.C), 1e-4)))
        z = np.asarray([rng.gauss(0.0, 1.0) for _ in range(self.dim)], dtype=np.float64)
        step = self.sigma * (L @ z)
        return (center + step).tolist()

    def tell(self, vec: Sequence[float], reward: float) -> None:
        v = np.asarray(vec, dtype=np.float64)
        if len(v) != self.dim or not np.all(np.isfinite(v)):
            return
        if not self._initialized:
            self.mean = v.copy()
            self._initialized = True
        self._buf.append((v, float(reward)))
        # Rank-mu covariance update every `batch_n` continuous observations
        batch_n = max(4, min(8, self.dim + 2))
        if len(self._buf) < batch_n:
            return
        ranked = sorted(self._buf, key=lambda x: x[1], reverse=True)
        self._buf.clear()
        mu = max(2, len(ranked) // 2)
        top = ranked[:mu]
        if top[0][1] <= 0.0:
            self.sigma = max(0.02, self.sigma * 0.85)
            return
        ws = np.asarray([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=np.float64)
        ws /= ws.sum()
        old_mean = self.mean.copy()
        new_mean = sum(w * x for w, (x, _) in zip(ws, top))
        diff = (new_mean - old_mean) / max(self.sigma, 1e-6)
        c_c = 4.0 / (self.dim + 4.0)
        c_1 = 2.0 / ((self.dim + 1.3) ** 2)
        c_mu = min(1.0 - c_1, 2.0 * (mu - 1.0) / ((self.dim + 2.0) ** 2 + mu))
        self.p_c = (1.0 - c_c) * self.p_c + math.sqrt(c_c * (2.0 - c_c)) * diff
        rank_mu = sum(w * np.outer((x - old_mean) / max(self.sigma, 1e-6), (x - old_mean) / max(self.sigma, 1e-6)) for w, (x, _) in zip(ws, top))
        self.C = (1.0 - c_1 - c_mu) * self.C + c_1 * np.outer(self.p_c, self.p_c) + c_mu * rank_mu
        # Keep eigenvalues well-conditioned
        diag_max = float(np.max(np.diag(self.C)))
        if diag_max > 9.0:
            self.C *= 9.0 / diag_max
        self.mean = new_mean
        # Step-size adaptation via improvement ratio
        imp = top[0][1] - ranked[-1][1]
        self.sigma = float(np.clip(self.sigma * (1.08 if imp > 0.05 else 0.92), 0.02, 0.45))
        self.updates += 1


class PTEMCSurrogateOptimizer(BilevelSurrogateOptimizer):
    """Adaptive Parallel Tempering EMC + 2D EHVI Surrogate + CMA-ME + Bi-Level Schedule Polish (default).

    Combines five synergistic mechanisms in one domain-agnostic Ask-Tell optimizer:
      1. **Adaptive Parallel Tempering (Vousden et al.)**: persistent geometric temperature ladder
         whose log-spacings adapt online to maintain healthy ~25–40% replica exchange rates.
      2. **Exact Metropolis-Hastings + Even/Odd Replica Exchange** on true GPU energies
         (`E = -log(speedup) + feasibility_penalty`) + cross-temperature EMC crossover.
      3. **2D Expected Hypervolume Improvement (`EHVI`) Surrogate**: `ExtraTrees` feasibility +
         `(fitness, error)` ensembles directly target sparse gaps across the *entire* accuracy-speed
         Pareto frontier on cold replicas while sampling Boltzmann energies on hot replicas.
      4. **CMA-ME Continuous Emitter**: learns correlated covariance across continuous parameters
         (`const_pool`, scales, thresholds) whenever `space.continuous_get_fn/set_fn` are provided.
      5. **Diverse Batched `ask_batch(k)` + Bi-Level `@cuda` Schedule Polish**: spreads parallel
         `nvcc` workers across replicas with feature-space diversity and polishes promising structures!
    """

    name: str = "pt_emc"

    def __init__(
        self,
        *,
        n_replicas: int = 8,
        t_min: float = 0.02,
        t_max: float = 1.50,
        adapt_temps: bool = True,
        ehvi_weight: float = 1.50,
        cma_prob: float = 0.22,
        inner_schedule_steps: int = 2,
        pool_size: int = 32,
        warmup_evals: int = 10,
        refit_every: int = 4,
        beta: float = 0.85,
        mechanism_niches: bool = True,
        crossover_prob: float = 0.30,
        schedule_prob: float = 0.15,
        exploit_prob: float = 0.75,
        adaptive_operators: bool = True,
        max_dup_streak: int = 200,
    ) -> None:
        super().__init__(
            inner_schedule_steps=inner_schedule_steps,
            pool_size=pool_size,
            warmup_evals=warmup_evals,
            refit_every=refit_every,
            beta=beta,
            mechanism_niches=mechanism_niches,
            crossover_prob=crossover_prob,
            schedule_prob=schedule_prob,
            exploit_prob=exploit_prob,
            adaptive_operators=adaptive_operators,
            max_dup_streak=max_dup_streak,
        )
        self.n_replicas = max(2, int(n_replicas))
        self.t_min = max(1e-4, float(t_min))
        self.t_max = max(self.t_min * 2.0, float(t_max))
        self.adapt_temps = bool(adapt_temps)
        self.ehvi_weight = float(ehvi_weight)
        self.cma_prob = float(cma_prob)

    def clone(self) -> "PTEMCSurrogateOptimizer":
        return PTEMCSurrogateOptimizer(
            n_replicas=self.n_replicas,
            t_min=self.t_min,
            t_max=self.t_max,
            adapt_temps=self.adapt_temps,
            ehvi_weight=self.ehvi_weight,
            cma_prob=self.cma_prob,
            inner_schedule_steps=self.inner_schedule_steps,
            pool_size=self.pool_size,
            warmup_evals=self.warmup_evals,
            refit_every=self.refit_every,
            beta=self.beta,
            mechanism_niches=self.mechanism_niches,
            crossover_prob=self.crossover_prob,
            schedule_prob=self.schedule_prob,
            exploit_prob=self.exploit_prob,
            adaptive_operators=self.adaptive_operators,
            max_dup_streak=self.max_dup_streak,
        )

    def _on_bind(self) -> None:
        super()._on_bind()
        space = self._require_space()
        self._temps: List[float] = [
            self.t_min * ((self.t_max / self.t_min) ** (r / max(1, self.n_replicas - 1)))
            for r in range(self.n_replicas)
        ]
        self._betas: List[float] = [1.0 / t for t in self._temps]
        self._rep_cands: List[Any] = [space.seeds[r % len(space.seeds)] for r in range(self.n_replicas)]
        self._rep_e: List[float] = [8.0] * self.n_replicas
        self._failed_seeds: set[str] = set()
        self._fp_to_replica: Dict[str, int] = {}
        self._swap_ema: List[float] = [0.30] * max(1, self.n_replicas - 1)
        self._pt_round: int = 0
        self._mh_accepts: int = 0
        self._pt_swaps: int = 0
        self._pareto_pts_2d: List[Tuple[float, float]] = []
        self._last_hv: float = 0.0
        self._cma: Optional[_CMAEmitter] = None
        if space.continuous_get_fn is not None and space.continuous_set_fn is not None:
            try:
                v0 = list(space.continuous_get_fn(space.seeds[0]))
                if v0:
                    self._cma = _CMAEmitter(len(v0))
            except Exception:
                self._cma = None

    @staticmethod
    def _energy(outcome: CandidateOutcome) -> float:
        """True GPU energy to MINIMIZE (`-log(speedup)` for feasible+trainable, smooth penalty otherwise)."""
        if outcome.failed:
            return 8.0
        base = -math.log(max(float(outcome.fitness), 1e-3))
        if not outcome.feasible:
            return base + 2.5 + 2.0 * min(max(float(outcome.error), 0.0), 5.0)
        return base + (0.0 if outcome.trainable else 0.15)

    def _current_hv_front(self) -> Tuple[List[Tuple[float, float]], float, float, float]:
        if not self._pareto_pts_2d:
            return [], 1.0, 1.0, 0.0
        # The tracker is already pruned and ordered when tell() updates it.
        front = self._pareto_pts_2d
        ref_x = max(1.0, max(p[0] for p in front) + 0.5)
        ref_y = max(0.6, max(p[1] for p in front) + 0.25)
        return front, ref_x, ref_y, _hypervolume_min_2d(front, ref_x, ref_y)

    def _surrogate_energies(
        self,
        candidates: Sequence[Tuple[Any, str]],
        *,
        include_ehvi: bool = True,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return `(surrogate_energies, feature_matrix)` for `candidates`."""
        if self._reg_fit is None or self._reg_err is None:
            return None, None
        dim = len(self._X_ok[0])
        feats: List[List[float]] = []
        valid_mask: List[bool] = []
        for cand, _tag in candidates:
            f = self._extract_features(cand)
            if f is not None and len(f) == dim:
                feats.append(f)
                valid_mask.append(True)
            else:
                valid_mask.append(False)
        if not feats:
            return None, None
        X = np.asarray(feats, dtype=np.float32)
        fit_preds = tree_predictions(self._reg_fit, X)
        fit_mu = fit_preds.mean(axis=0)
        fit_sd = fit_preds.std(axis=0)
        err_preds = tree_predictions(self._reg_err, X)
        err_mu = err_preds.mean(axis=0)
        err_sd = err_preds.std(axis=0)
        p_ok = feasibility_probabilities(self._clf, X)

        lcb_neg_log_fit = -np.log(np.maximum(fit_mu + 0.65 * self.beta * fit_sd, 1e-3))
        lcb_err = np.maximum(0.0, err_mu - 0.35 * self.beta * err_sd)
        e_valid = lcb_neg_log_fit + 2.5 * (1.0 - p_ok) + np.maximum(0.0, err_mu - 0.15)

        if include_ehvi and self.ehvi_weight > 0.0 and len(self._pareto_pts_2d) >= 2:
            front, ref_x, ref_y, _ = self._current_hv_front()
            hv_bonus = hypervolume_gains(front, ref_x, ref_y, lcb_neg_log_fit, lcb_err)
            hv_bonus *= 0.15 + 0.85 * p_ok
            # Lower energy = higher expected hypervolume improvement!
            e_valid = e_valid - self.ehvi_weight * hv_bonus

        out_e = np.full(len(candidates), float(np.max(e_valid) + 1.0), dtype=np.float64)
        out_f = np.zeros((len(candidates), dim), dtype=np.float32)
        vi = 0
        for i, ok in enumerate(valid_mask):
            if ok:
                out_e[i] = float(e_valid[vi])
                out_f[i] = X[vi]
                vi += 1
        return out_e, out_f

    def _adapt_temperature_ladder(self) -> None:
        """Vousden et al. adaptive Parallel Tempering log-spacing update for balanced swap rates."""
        if not self.adapt_temps or self.n_replicas < 3:
            return
        kappa = 0.25 / (10.0 + self._pt_round)
        log_d = [
            math.log(max(self._temps[i + 1] - self._temps[i], 1e-5))
            for i in range(self.n_replicas - 1)
        ]
        for i in range(self.n_replicas - 2):
            log_d[i] += kappa * (self._swap_ema[i] - self._swap_ema[i + 1])
            log_d[i] = max(math.log(1e-4), min(math.log(4.0), log_d[i]))
        new_t = [self.t_min]
        for ld in log_d:
            new_t.append(new_t[-1] + math.exp(ld))
        # Rescale to keep top anchor near t_max
        span = max(new_t[-1] - new_t[0], 1e-5)
        scale = (self.t_max - self.t_min) / span
        self._temps = [self.t_min + (t - new_t[0]) * scale for t in new_t]
        self._betas = [1.0 / max(t, 1e-5) for t in self._temps]

    def _on_tell(self, candidate: Any, outcome: CandidateOutcome) -> None:
        space = self._require_space()
        super()._on_tell(candidate, outcome)
        cand_e = self._energy(outcome)
        ri = self._fp_to_replica.pop(outcome.fingerprint, None)

        # Seeds can already occupy several replicas before their evaluation returns.
        # Keep searching if none passed yet, then retire all copies of a failed seed.
        if ri is None and outcome.failed and self._last_op_by_fp.get(outcome.fingerprint, "seed") == "seed":
            self._failed_seeds.add(outcome.fingerprint)
        if self._failed_seeds and self._archive:
            replacement, record = min(self._archive.values(), key=lambda row: self._energy(row[1]))
            for idx, current in enumerate(self._rep_cands):
                if space.fingerprint_fn(current) in self._failed_seeds:
                    self._rep_cands[idx] = replacement
                    self._rep_e[idx] = self._energy(record)
            self._failed_seeds.clear()

        # Keep only the feasible frontier for subsequent hypervolume queries.
        if not outcome.failed and outcome.feasible:
            self._pareto_pts_2d.append((-math.log(max(float(outcome.fitness), 1e-3)), float(outcome.error)))
            self._pareto_pts_2d = _pareto_front_min_2d(self._pareto_pts_2d)
            _, _, _, self._last_hv = self._current_hv_front()

        # Update CMA-ME continuous emitter if continuous coordinates are available
        if self._cma is not None and space.continuous_get_fn is not None:
            try:
                cv = space.continuous_get_fn(candidate)
                c_rew = (float(outcome.fitness) / (1.0 + float(outcome.error))) if (not outcome.failed and outcome.feasible) else 0.0
                self._cma.tell(cv, c_rew)
            except Exception:
                pass

        # Anchor elitism: replica 0 always tracks the global lowest-energy state seen so far
        if not outcome.failed and cand_e < self._rep_e[0]:
            self._rep_cands[0] = candidate
            self._rep_e[0] = cand_e

        # Fill uninitialized slots from early seed evaluations
        if ri is None:
            worst_i = max(range(self.n_replicas), key=lambda k: self._rep_e[k])
            if not outcome.failed and cand_e < self._rep_e[worst_i]:
                self._rep_cands[worst_i] = candidate
                self._rep_e[worst_i] = cand_e
            return

        # 1. Exact single-replica Metropolis-Hastings acceptance on true GPU energy
        de = cand_e - self._rep_e[ri]
        if not outcome.failed and (de <= 0.0 or math.log(max(self._rng.random(), 1e-12)) < -self._betas[ri] * de):
            self._rep_cands[ri] = candidate
            self._rep_e[ri] = cand_e
            self._mh_accepts += 1

        # 2. Exact Parallel Tempering replica exchange (2 even/odd sweeps on true GPU energies)
        self._pt_round += 1
        for sw in range(2):
            for idx in range((self._pt_round + sw) % 2, self.n_replicas - 1, 2):
                la = (self._betas[idx] - self._betas[idx + 1]) * (self._rep_e[idx] - self._rep_e[idx + 1])
                swapped = (la >= 0.0) or (math.log(max(self._rng.random(), 1e-12)) < la)
                self._swap_ema[idx] = 0.85 * self._swap_ema[idx] + 0.15 * (1.0 if swapped else 0.0)
                if swapped:
                    self._rep_cands[idx], self._rep_cands[idx + 1] = self._rep_cands[idx + 1], self._rep_cands[idx]
                    self._rep_e[idx], self._rep_e[idx + 1] = self._rep_e[idx + 1], self._rep_e[idx]
                    self._pt_swaps += 1

        if self._pt_round % 4 == 0:
            self._adapt_temperature_ladder()

    def _sample_for_replica(self, ri: int) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        base = self._rep_cands[ri]
        temp = self._temps[ri]
        u = self._rng.random()
        # Missing operators donate their probability to ordinary mutation,
        # never to a later crossover or schedule branch (even if disabled).
        cma = self.cma_prob if self._cma is not None else 0.0
        crossover = self.crossover_prob if space.crossover_fn is not None else 0.0
        try:
            # 1. CMA-ME correlated continuous move on elite / cold-mid replicas
            if (
                self._cma is not None
                and space.continuous_get_fn is not None
                and space.continuous_set_fn is not None
                and u < cma
            ):
                src = self._rng.choice(list(self._archive.values()))[0] if (self._archive and ri == 0) else base
                vec = space.continuous_get_fn(src)
                new_vec = self._cma.sample(vec, self._rng)
                cand = space.continuous_set_fn(src, new_vec)
                return cand, f"pt_cma_r{ri}"

            # 2. Cross-temperature EMC crossover (adjacent replica or MAP-Elites elite)
            if space.crossover_fn is not None and u < cma + crossover:
                if self._archive and self._rng.random() < 0.45:
                    partner = self._rng.choice(list(self._archive.values()))[0]
                else:
                    rj = self._rng.choice([k for k in range(self.n_replicas) if k != ri])
                    partner = self._rep_cands[rj]
                cand = space.crossover_fn(base, partner, self._rng)
                if self._rng.random() < 0.50:
                    cand = space.mutate_fn(cand, self._rng)
                return cand, f"pt_xover_r{ri}"

            # 3. Cold-replica focused schedule polish
            if (
                space.schedule_mutate_fn is not None
                and ri < max(2, self.n_replicas // 3)
                and u < cma + crossover + self.schedule_prob
            ):
                return space.schedule_mutate_fn(base, self._rng), f"pt_sched_r{ri}"

            # 4. Temperature-scaled mutation (hot replicas occasionally chain 2 mutations to jump basins!)
            cand = space.mutate_fn(base, self._rng)
            if temp > 0.35 and self._rng.random() < 0.45:
                cand = space.mutate_fn(cand, self._rng)
            return cand, f"pt_mut_r{ri}"
        except Exception:
            return None

    def _propose_for_replica(
        self,
        ri: int,
        avoid_feats: Optional[List[np.ndarray]] = None,
    ) -> Optional[Tuple[Any, str, Optional[np.ndarray]]]:
        space = self._require_space()
        temp = self._temps[ri]
        n_pool = self.pool_size if (self._reg_fit is not None and space.features_fn is not None) else 4
        pool: List[Tuple[Any, str]] = []
        local_seen: set[str] = set()
        for _ in range(n_pool * 2):
            if len(pool) >= n_pool:
                break
            prop = self._sample_for_replica(ri)
            if prop is None:
                continue
            cand, tag = prop
            fp = space.fingerprint_fn(cand)
            if fp in self._seen or fp in local_seen:
                continue
            local_seen.add(fp)
            pool.append((cand, tag))

        if not pool:
            return None

        surr_e, feat_mat = self._surrogate_energies(pool, include_ehvi=(ri <= max(1, self.n_replicas // 2)))
        if surr_e is not None and feat_mat is not None and len(pool) > 1:
            self._surrogate_picks += 1
            adj_e = surr_e.copy()
            # Feature-space diversity repulsion for parallel batches so workers explore distinct basins
            if avoid_feats:
                scale = np.maximum(np.std(feat_mat, axis=0), 1e-3)
                for af in avoid_feats:
                    if af.shape == feat_mat[0].shape:
                        d = np.linalg.norm((feat_mat - af) / scale, axis=1) / math.sqrt(len(scale))
                        adj_e += np.where(d < 0.35, (0.35 - d) * 1.5, 0.0)
            if ri == 0:
                best_i = int(np.argmin(adj_e))
            else:
                emin = float(np.min(adj_e))
                eff_t = max(temp, 0.04)
                ws = [math.exp(max(-40.0, -(float(e) - emin) / eff_t)) for e in adj_e]
                tot = sum(ws)
                r_u = self._rng.random() * tot
                acc = 0.0
                best_i = len(pool) - 1
                for idx, w in enumerate(ws):
                    acc += w
                    if acc >= r_u:
                        best_i = idx
                        break
            cand, tag = pool[best_i]
            chosen_f = feat_mat[best_i]
        else:
            cand, tag = pool[0]
            chosen_f = None

        self._fp_to_replica[space.fingerprint_fn(cand)] = ri
        return cand, tag, chosen_f

    def _propose(self) -> Optional[Tuple[Any, str]]:
        space = self._require_space()
        if self._inner_queue and space.schedule_mutate_fn is not None:
            res = super()._propose()
            if res is not None:
                return res
        ri = (self._pt_round % self.n_replicas) if (self._rng.random() < 0.65) else self._rng.randrange(self.n_replicas)
        got = self._propose_for_replica(ri)
        if got is None:
            return super()._propose()
        return got[0], got[1]

    def ask_batch(self, batch_size: int = 4) -> List[Tuple[Any, str]]:
        """Propose a feature-diverse batch spread across the PT temperature ladder for parallel `nvcc`!"""
        space = self._require_space()
        out: List[Tuple[Any, str]] = []
        avoid_feats: List[np.ndarray] = []

        # 1. Drain initial seeds first
        while len(out) < batch_size and self._seed_idx < len(space.seeds):
            cand = space.seeds[self._seed_idx]
            self._seed_idx += 1
            fp = space.fingerprint_fn(cand)
            if fp not in self._seen:
                self._seen.add(fp)
                self._last_op_by_fp[fp] = "seed"
                out.append((cand, "seed"))
                f = self._extract_features(cand)
                if f is not None:
                    avoid_feats.append(np.asarray(f, dtype=np.float32))

        if len(out) >= batch_size:
            return out

        # 2. Spread remaining slots across distinct cold / mid / hot temperature replicas!
        #    Split `pool_size` across slots so parallel `ask_batch(k)` stays fast even when `mutate_fn` is heavy.
        reps = [0] + [
            int(round((slot * (self.n_replicas - 1)) / max(1, batch_size - 1)))
            for slot in range(1, batch_size)
        ]
        orig_pool = self.pool_size
        self.pool_size = max(4, orig_pool // max(1, batch_size))
        did_inner = False
        try:
            for slot_i in range(len(out), batch_size):
                # Dedicate at most 1 slot per batch to bi-level inner schedule polish so PT replicas run concurrently!
                if (not did_inner) and self._inner_queue and space.schedule_mutate_fn is not None:
                    prop = super().ask()
                    if prop is not None:
                        did_inner = True
                        out.append(prop)
                        continue
                ri = reps[slot_i % len(reps)]
                got = self._propose_for_replica(ri, avoid_feats=avoid_feats)
                if got is None:
                    prop = super().ask()
                    if prop is None:
                        break
                    out.append(prop)
                    continue
                cand, tag, cf = got
                fp = space.fingerprint_fn(cand)
                if fp in self._seen:
                    continue
                self._seen.add(fp)
                self._last_op_by_fp[fp] = tag
                out.append((cand, tag))
                if cf is not None:
                    avoid_feats.append(cf)
        finally:
            self.pool_size = orig_pool
        return out

    def stats(self) -> Dict[str, Any]:
        d = super().stats()
        d.update({
            "n_replicas": self.n_replicas,
            "mh_accepts": self._mh_accepts,
            "pt_swaps": self._pt_swaps,
            "temps": [round(t, 4) for t in self._temps],
            "cold_energy": round(self._rep_e[0], 4),
            "pareto_hv": round(self._last_hv, 4),
            "cma_updates": self._cma.updates if self._cma is not None else 0,
        })
        return d


# ============================================================================
# 8. Discrete-Schema Adapter (unifies autotune / policy / memory / mega!)
# ============================================================================

class SchemaOptimizerAdapter:
    """Adapts any `EvolutionaryOptimizer` to the discrete-vector `(initial_batch, ask, tell)` protocol
    used by `cubeans.autotune`, `evolve_model_policy`, `evolve_memory_policy`, and `evolve_megakernel`.
    """

    def __init__(
        self,
        schema: Any,
        optimizer: Union[str, EvolutionaryOptimizer],
        *,
        objective: str = "speed",
        seed: int = 42,
        canonicalise_fn: Optional[Callable[[Sequence[int]], Sequence[int]]] = None,
        legality_fn: Optional[Callable[[Sequence[int]], bool]] = None,
    ) -> None:
        from cubeans.evolve.surrogate import KnobEncoder

        self.schema = schema
        self.objective = objective
        self.encoder = KnobEncoder(schema)
        self.limits = self.encoder.limits
        self.canonicalise_fn = canonicalise_fn
        self.legality_fn = legality_fn
        self.rng = random.Random(seed)
        self.default_q = self._canon([int(x) for x in schema.default_vector()])
        self.seen: set[Tuple[int, ...]] = set()
        self.all_q: List[List[int]] = []
        self.legality_pruned: int = 0
        self._seed = int(seed)
        self._base_opt = resolve_optimizer(optimizer)
        self._opt: Optional[EvolutionaryOptimizer] = None

    def _canon(self, q: Sequence[int]) -> List[int]:
        clamped = [int(x) % lim for x, lim in zip(q, self.limits)]
        if self.canonicalise_fn is not None:
            return [int(x) for x in self.canonicalise_fn(clamped)]
        return clamped

    def _is_legal(self, q: Sequence[int]) -> bool:
        if self.legality_fn is None:
            return True
        ok = bool(self.legality_fn(q))
        if not ok:
            self.legality_pruned += 1
        return ok

    def _ensure_bound(self, warm_starts: Sequence[Sequence[int]] | None = None) -> EvolutionaryOptimizer | None:
        if self._opt is not None:
            return self._opt
        n_dims = len(self.limits)
        seeds: List[List[int]] = []
        if self._is_legal(self.default_q):
            seeds.append(list(self.default_q))
        if warm_starts:
            for ws in warm_starts:
                if len(ws) == n_dims:
                    c = self._canon(ws)
                    if self._is_legal(c) and c not in seeds:
                        seeds.append(c)
        if not seeds:
            # Some problems rule out the default. Search small domains exactly
            # and bound the cost of finding a legal seed in large domains.
            if math.prod(self.limits) <= 1024:
                candidates = itertools.product(*(range(lim) for lim in self.limits))
            else:
                candidates = (tuple(self.rng.randrange(lim) for lim in self.limits) for _ in range(1024))
            for raw in candidates:
                c = self._canon(raw)
                if self._is_legal(c):
                    seeds.append(c)
                    break
            if not seeds:
                return None

        def _mut(q: List[int], r: random.Random) -> List[int]:
            for _ in range(24):
                cand = list(q)
                k_m = 1 if r.random() < 0.55 else min(3, max(1, n_dims))
                for d in r.sample(range(n_dims), k=min(k_m, n_dims)):
                    cand[d] = r.randrange(self.limits[d])
                cand = self._canon(cand)
                if self._is_legal(cand):
                    return cand
            return list(q)

        def _sched_mut(q: List[int], r: random.Random) -> List[int]:
            for _ in range(16):
                cand = list(q)
                d = r.randrange(n_dims)
                cand[d] = r.randrange(self.limits[d])
                cand = self._canon(cand)
                if self._is_legal(cand):
                    return cand
            return list(q)

        def _xover(a: List[int], b: List[int], r: random.Random) -> List[int]:
            cand = [a[d] if r.random() < 0.5 else b[d] for d in range(n_dims)]
            cand = self._canon(cand)
            return cand if self._is_legal(cand) else list(a)

        space = EvolutionSpace(
            seeds=seeds,
            fingerprint_fn=lambda q: ",".join(str(x) for x in q),
            mutate_fn=_mut,
            crossover_fn=(_xover if n_dims >= 2 else None),
            schedule_mutate_fn=_sched_mut,
            mechanism_fn=lambda q: f"k0_{q[0]}" if q else "default",
            features_fn=self.encoder.encode_one,
        )
        self._opt = self._base_opt.clone().bind(space, seed=self._seed)
        return self._opt

    def initial_batch(
        self, batch_size: int, warm_starts: Optional[Sequence[Sequence[int]]] = None
    ) -> List[List[int]]:
        batch_size = min(batch_size, math.prod(self.limits) - len(self.seen))
        if batch_size <= 0:
            return []
        opt = self._ensure_bound(warm_starts=warm_starts)
        if opt is None:
            return []
        # Sync any already-seen seeds before asking
        for t in self.seen:
            opt._seen.add(",".join(str(x) for x in t))
        props = opt.ask_batch(batch_size)
        out = [list(c) for c, _ in props]
        for q in out:
            self.seen.add(tuple(q))
        return out

    def ask(self, batch_size: int = 4) -> List[List[int]]:
        return self.initial_batch(batch_size)

    def tell(
        self,
        q: Sequence[int],
        *,
        feasible: bool,
        latency_ms: Optional[float] = None,
        mem_score: Optional[int] = None,
    ) -> None:
        opt = self._ensure_bound(warm_starts=[q])
        if opt is None:
            raise ValueError("Cannot record an outcome without a legal schedule")
        qc = self._canon(q)
        self.seen.add(tuple(qc))
        self.all_q.append(qc)
        fp = ",".join(str(x) for x in qc)
        if (
            not feasible or latency_ms is None or not math.isfinite(latency_ms) or latency_ms <= 0.0
            or (mem_score is not None and not math.isfinite(mem_score))
        ):
            opt.tell(qc, CandidateOutcome(fingerprint=fp, fitness=0.0, error=99.0, feasible=False, failed=True))
            return
        # Map latency/memory objective onto (maximize fitness, minimize error)
        if self.objective == "min-memory":
            fit = 1e6 / max(float(mem_score or 1), 1.0)
            err = float(latency_ms)
        else:
            fit = 1000.0 / max(float(latency_ms), 1e-6)
            err = float(mem_score or 0) / 1000.0 if self.objective == "pareto" else math.log1p(max(float(mem_score or 0), 0.0)) * 0.01
        opt.tell(
            qc,
            CandidateOutcome(
                fingerprint=fp,
                fitness=fit,
                error=err,
                cosine=max(0.0, 1.0 - min(err, 1.0)),
                feasible=True,
                trainable=True,
                mechanism=f"k0_{qc[0]}" if qc else "default",
            ),
        )

    def stats(self) -> Dict[str, Any]:
        return self._opt.stats() if self._opt is not None else {"optimizer": self._base_opt.name}


# ============================================================================
# 9. Factory / Resolver
# ============================================================================

_OPTIMIZER_REGISTRY: Dict[str, Callable[[], EvolutionaryOptimizer]] = {
    "default": PTEMCSurrogateOptimizer,
    "pt_emc": PTEMCSurrogateOptimizer,
    "pt_emc_surrogate": PTEMCSurrogateOptimizer,
    "bilevel_surrogate": BilevelSurrogateOptimizer,
    "bilevel": BilevelSurrogateOptimizer,
    "surrogate_map_elites": SurrogateMAPElitesOptimizer,
    "surrogate": SurrogateMAPElitesOptimizer,
    "map_elites": MAPElitesOptimizer,
    "random": RandomSearchOptimizer,
}


def resolve_optimizer(
    optimizer: Optional[Union[str, EvolutionaryOptimizer]] = None,
) -> EvolutionaryOptimizer:
    """Resolve an optimizer name (`'pt_emc'`, `'bilevel_surrogate'`, `'surrogate_map_elites'`,
    `'map_elites'`, `'random'`) or clone an `EvolutionaryOptimizer` instance for stateless reuse.
    """
    if optimizer is None:
        return PTEMCSurrogateOptimizer()
    if isinstance(optimizer, EvolutionaryOptimizer):
        return optimizer.clone()
    key = str(optimizer).strip().lower()
    if key not in _OPTIMIZER_REGISTRY:
        raise ValueError(
            f"Unknown optimizer {optimizer!r}; expected one of {sorted(_OPTIMIZER_REGISTRY.keys())} "
            f"or an EvolutionaryOptimizer instance"
        )
    return _OPTIMIZER_REGISTRY[key]()


def make_schema_proposer(
    schema: Any,
    *,
    optimizer: Optional[Union[str, EvolutionaryOptimizer]] = None,
    objective: str = "speed",
    seed: int = 42,
    beta: float = 1.25,
    pool_size: int = 1024,
    canonicalise_fn: Optional[Callable[[Sequence[int]], Sequence[int]]] = None,
    legality_fn: Optional[Callable[[Sequence[int]], bool]] = None,
) -> Any:
    """Create a schema-level batch proposer: uses `SurrogateMAPElites` (2D EHVI + 1-knob neighbors)
    by default when `optimizer is None`, or wraps any `EvolutionaryOptimizer` via `SchemaOptimizerAdapter`!
    """
    if optimizer is not None:
        return SchemaOptimizerAdapter(
            schema,
            optimizer,
            objective=objective,
            seed=seed,
            canonicalise_fn=canonicalise_fn,
            legality_fn=legality_fn,
        )
    from cubeans.evolve.surrogate import SurrogateMAPElites
    return SurrogateMAPElites(
        schema,
        objective=objective,
        seed=seed,
        beta=beta,
        pool_size=pool_size,
        canonicalise_fn=canonicalise_fn,
        legality_fn=legality_fn,
    )


__all__ = [
    "BilevelSurrogateOptimizer",
    "CandidateOutcome",
    "EvolutionSpace",
    "EvolutionaryOptimizer",
    "HAS_SKLEARN",
    "MAPElitesOptimizer",
    "PTEMCSurrogateOptimizer",
    "RandomSearchOptimizer",
    "SchemaOptimizerAdapter",
    "SurrogateMAPElitesOptimizer",
    "make_schema_proposer",
    "resolve_optimizer",
]
