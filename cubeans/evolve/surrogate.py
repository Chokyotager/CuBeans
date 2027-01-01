"""Surrogate-Assisted MAP-Elites (`scikit-learn` ExtraTrees + Feasibility Classifier + Pareto LCB/EHVI).

Designed specifically for Bean's 10–15D discrete schedule spaces (`q_vec`) under realistic
budgets (~24–400 expensive `nvcc` compilations):
  1. Schema-aware feature encoding (ordinal rank + log2 for numeric knobs; one-hot for categoricals).
  2. `ExtraTreesClassifier` predicting `P(compiles & 0 B spill & respects reg/smem caps)` to prune dead builds.
  3. `ExtraTreesRegressor` ensembles predicting `(mean, std)` of `log(latency_ms)` and `log1p(mem_score)`.
  4. An inner evolutionary pool of candidate schedules selecting a diverse
     batch of `K` schedules via feasibility-weighted LCB / 2D Pareto Hypervolume Improvement.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


class KnobEncoder:
    """Encodes discrete Bean `q_vec` or `MegaGenome` vectors into numeric/one-hot feature matrices."""

    def __init__(self, schema: Any) -> None:
        self.knobs = list(schema.knobs)
        self.limits = [max(1, int(getattr(k, "limit", getattr(k, "cardinality", 1)))) for k in self.knobs]
        self.is_numeric: List[bool] = []
        self.num_values: List[List[float]] = []
        for k, lim in zip(self.knobs, self.limits):
            vals = list(getattr(k, "values", getattr(k, "choices", range(lim))))
            if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                self.is_numeric.append(True)
                self.num_values.append([float(v) for v in vals])
            else:
                self.is_numeric.append(False)
                self.num_values.append([])

    def encode_one(self, q: Sequence[int]) -> List[float]:
        feats: List[float] = []
        for i, lim in enumerate(self.limits):
            idx = int(q[i]) % lim
            if self.is_numeric[i]:
                v = self.num_values[i][idx]
                rank = float(idx) / max(1.0, float(lim - 1))
                logv = math.log2(max(v, 1.0)) if v > 0 else -1.0
                feats.append(rank)
                feats.append(logv)
            else:
                for c in range(lim):
                    feats.append(1.0 if idx == c else 0.0)
        return feats

    def encode_batch(self, qs: Sequence[Sequence[int]]) -> np.ndarray:
        # Encode columns in bulk. Keep the scalar encoding for one-off PT
        # mutations, where setting up a matrix would cost more than the loop.
        indices = np.asarray(qs, dtype=np.intp).reshape(len(qs), len(self.limits))
        columns = []
        for i, lim in enumerate(self.limits):
            idx = indices[:, i] % lim
            if self.is_numeric[i]:
                values = np.asarray(self.num_values[i])[idx]
                columns.append(idx / max(1, lim - 1))
                columns.append(np.where(values > 0, np.log2(np.maximum(values, 1.0)), -1.0))
            else:
                columns.append(idx[:, None] == np.arange(lim))
        if not columns:
            return np.empty((len(qs), 0), dtype=np.float32)
        return np.column_stack(columns).astype(np.float32, copy=False)


def _pareto_front_2d(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Non-dominated frontier minimizing `(x, y)`."""
    if not pts:
        return []
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    front: List[Tuple[float, float]] = []
    best_y = float("inf")
    for x, y in ordered:
        if y < best_y:
            front.append((x, y))
            best_y = y
    return front


def _hypervolume_2d(front: Sequence[Tuple[float, float]], ref_x: float, ref_y: float) -> float:
    """Exact 2D hypervolume dominated by `front` bounded above by `(ref_x, ref_y)`."""
    hv = 0.0
    prev_y = ref_y
    for x, y in front:
        if x < ref_x and y < prev_y:
            hv += (ref_x - x) * (prev_y - y)
            prev_y = y
    return hv


def _ensemble_mean_std(model: Any, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    preds = tree_predictions(model, X)
    return preds.mean(axis=0), preds.std(axis=0)


from cubeans.evolve.optimizers import EvolutionaryOptimizer


class SurrogateMAPElites(EvolutionaryOptimizer):
    """Surrogate-Assisted MAP-Elites proposer for discrete Bean schedule vectors."""

    name: str = "surrogate_ehvi"

    def __init__(
        self,
        schema: Any,
        *,
        objective: str = "speed",
        seed: int = 42,
        beta: float = 1.25,
        pool_size: int = 2048,
        canonicalise_fn: Optional[Any] = None,
        legality_fn: Optional[Any] = None,
    ) -> None:
        if not HAS_SKLEARN:
            raise RuntimeError("scikit-learn is required for SurrogateMAPElites")
        super().__init__()
        self.schema = schema
        self.encoder = KnobEncoder(schema)
        self.limits = self.encoder.limits
        self.canonicalise_fn = canonicalise_fn
        self.legality_fn = legality_fn
        self.default_q = self._canon([int(x) for x in schema.default_vector()])
        self.objective = objective
        self._seed = int(seed)
        self.rng = random.Random(seed)
        self.beta = float(beta)
        self.pool_size = int(pool_size)
        self._space_size = math.prod(self.limits)
        self.legality_pruned: int = 0

        self.seen: set[Tuple[int, ...]] = set()
        self.all_q: List[List[int]] = []
        self.all_feasible: List[int] = []
        self.valid_q: List[List[int]] = []
        self.valid_log_ms: List[float] = []
        self.valid_log_mem: List[float] = []
        self.elites: List[Tuple[List[int], float, float]] = []  # (q, log_ms, log_mem)

        self._clf: Optional[Any] = None
        self._reg_lat: Optional[Any] = None
        self._reg_mem: Optional[Any] = None
        self._dirty: bool = False

    def clone(self) -> "SurrogateMAPElites":
        return SurrogateMAPElites(
            self.schema,
            objective=self.objective,
            seed=self._seed,
            beta=self.beta,
            pool_size=self.pool_size,
            canonicalise_fn=self.canonicalise_fn,
            legality_fn=self.legality_fn,
        )

    def _propose(self) -> Optional[Tuple[Any, str]]:
        nxt = self.ask(batch_size=1)
        return (nxt[0], "surr_ehvi") if nxt else None

    def stats(self) -> Dict[str, Any]:
        return {
            "optimizer": self.name,
            "n_evaluated": len(self.all_q),
            "n_valid": len(self.valid_q),
            "n_elites": len(self.elites),
            "legality_pruned": self.legality_pruned,
            "surrogate_active": self._reg_lat is not None,
        }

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

    def initial_batch(self, batch_size: int, warm_starts: Optional[Sequence[Sequence[int]]] = None) -> List[List[int]]:
        """Generate a diverse initial design (default + warm starts + stratified random)."""
        batch_size = min(batch_size, self._space_size - len(self.seen))
        if batch_size <= 0:
            return []
        batch: List[List[int]] = []

        def _add(q: Sequence[int]) -> bool:
            c = self._canon(q)
            t = tuple(c)
            if t in self.seen or not self._is_legal(c):
                return False
            self.seen.add(t)
            batch.append(c)
            return True

        _add(self.default_q)
        if len(batch) == batch_size:
            return batch
        if warm_starts:
            for ws in warm_starts:
                if len(ws) == len(self.limits):
                    _add(ws)
                    if len(batch) >= batch_size:
                        return batch

        # Stratified random Latin-like sampling across each knob's domain
        n_rem = max(0, batch_size - len(batch))
        if n_rem > 0:
            perms: List[List[int]] = []
            for lim in self.limits:
                vals = [i % lim for i in range(n_rem)]
                self.rng.shuffle(vals)
                perms.append(vals)
            for row in range(n_rem):
                _add([perms[d][row] for d in range(len(self.limits))])

        # Fill any duplicate/illegal collisions randomly
        tries = 0
        while len(batch) < batch_size and tries < batch_size * 40:
            tries += 1
            _add([self.rng.randrange(lim) for lim in self.limits])
        return batch

    def tell(
        self,
        q: Sequence[int],
        *,
        feasible: bool,
        latency_ms: Optional[float] = None,
        mem_score: Optional[int] = None,
    ) -> None:
        """Record an evaluation outcome (both valid 0-spill points and infeasible/spill failures)."""
        q_clean = self._canon(q)
        self.seen.add(tuple(q_clean))
        self.all_q.append(q_clean)
        valid = (
            feasible and latency_ms is not None and math.isfinite(latency_ms) and latency_ms > 0.0
            and (mem_score is None or math.isfinite(mem_score))
        )
        self.all_feasible.append(int(valid))
        if valid:
            lm = math.log(max(float(latency_ms), 1e-9))
            lmem = math.log1p(max(float(mem_score or 1), 1.0))
            self.valid_q.append(q_clean)
            self.valid_log_ms.append(lm)
            self.valid_log_mem.append(lmem)
            self._update_elites(q_clean, lm, lmem)
        self._dirty = True

    def _update_elites(self, q: List[int], lm: float, lmem: float) -> None:
        self.elites.append((q, lm, lmem))
        # Keep Pareto frontier + top-8 fastest + top-4 lowest-memory for diverse crossover parents
        pts = [(e[1], e[2]) for e in self.elites]
        front_set = set(_pareto_front_2d(pts))
        by_lat = sorted(self.elites, key=lambda e: e[1])[:8]
        by_mem = sorted(self.elites, key=lambda e: e[2])[:4]
        kept: Dict[Tuple[int, ...], Tuple[List[int], float, float]] = {}
        for e in self.elites:
            if (e[1], e[2]) in front_set:
                kept[tuple(e[0])] = e
        for e in by_lat + by_mem:
            kept[tuple(e[0])] = e
        self.elites = list(kept.values())

    def _fit_surrogates(self) -> None:
        needs_memory = self.objective != "speed"
        if not self._dirty and not (needs_memory and self._reg_lat is not None and self._reg_mem is None):
            return
        self._dirty = False
        seed = self.rng.randrange(1_000_000)

        # 1. Feasibility classifier (only needed if both classes observed)
        if len(self.all_feasible) >= 6 and len(set(self.all_feasible)) == 2:
            X_all = self.encoder.encode_batch(self.all_q)
            y_all = np.asarray(self.all_feasible, dtype=np.int32)
            self._clf = ExtraTreesClassifier(
                n_estimators=48, max_features="sqrt", min_samples_leaf=1, random_state=seed, n_jobs=1
            )
            self._clf.fit(X_all, y_all)
        else:
            self._clf = None

        # 2. Latency & memory regressors
        if len(self.valid_q) >= 4:
            X_v = self.encoder.encode_batch(self.valid_q)
            y_lat = np.asarray(self.valid_log_ms, dtype=np.float32)
            self._reg_lat = ExtraTreesRegressor(
                n_estimators=64, max_features=0.8, min_samples_leaf=1, random_state=seed + 1, n_jobs=1
            )
            self._reg_lat.fit(X_v, y_lat)
            self._reg_mem = None
            if needs_memory:
                y_mem = np.asarray(self.valid_log_mem, dtype=np.float32)
                self._reg_mem = ExtraTreesRegressor(
                    n_estimators=32, max_features=0.8, min_samples_leaf=1, random_state=seed + 2, n_jobs=1
                )
                self._reg_mem.fit(X_v, y_mem)
        else:
            self._reg_lat = None
            self._reg_mem = None

    def _generate_candidate_pool(self) -> List[List[int]]:
        """Generate unseen candidate vectors via elite 1/2-step mutations, crossover, and random exploration."""
        pool: List[List[int]] = []
        local_seen: set[Tuple[int, ...]] = set()
        n_dims = len(self.limits)

        def _try_add(q: Sequence[int]) -> None:
            c = self._canon(q)
            t = tuple(c)
            if t not in self.seen and t not in local_seen and self._is_legal(c):
                local_seen.add(t)
                pool.append(c)

        parents = [e[0] for e in self.elites] if self.elites else [self.default_q]

        # 1. Exhaustive 1-knob neighbors of top elites (high-value local exploitation!)
        for p in parents[:10]:
            for d, lim in enumerate(self.limits):
                for v in range(lim):
                    if v != p[d]:
                        q = list(p)
                        q[d] = v
                        _try_add(q)

        # 2. 2-knob & 3-knob mutations + crossover between Pareto elites
        target_mut = int(self.pool_size * 0.70)
        attempts = 0
        while len(pool) < target_mut and attempts < self.pool_size * 4:
            attempts += 1
            if len(parents) >= 2 and self.rng.random() < 0.35:
                p1, p2 = self.rng.sample(parents, 2)
                q = [p1[d] if self.rng.random() < 0.5 else p2[d] for d in range(n_dims)]
                # Optional 1-knob mutation after crossover
                if self.rng.random() < 0.5:
                    d = self.rng.randrange(n_dims)
                    q[d] = self.rng.randrange(self.limits[d])
                _try_add(q)
            else:
                p = self.rng.choice(parents)
                q = list(p)
                k_mut = 2 if self.rng.random() < 0.7 else min(3, n_dims)
                for d in self.rng.sample(range(n_dims), k=min(k_mut, n_dims)):
                    q[d] = self.rng.randrange(self.limits[d])
                _try_add(q)

        # 3. Pure global exploration (escapes distant basins)
        attempts = 0
        while len(pool) < self.pool_size and attempts < self.pool_size * 3:
            attempts += 1
            _try_add([self.rng.randrange(lim) for lim in self.limits])

        return pool

    def ask(self, batch_size: int = 4) -> List[List[int]]:
        """Propose a diverse batch of `batch_size` unseen schedules maximizing surrogate acquisition."""
        if batch_size <= 0 or len(self.seen) >= self._space_size:
            return []
        self._fit_surrogates()
        pool = self._generate_candidate_pool()
        if not pool:
            return []
        if self._reg_lat is None:
            chosen = pool[:batch_size]
            for q in chosen:
                self.seen.add(tuple(q))
            return chosen

        X = self.encoder.encode_batch(pool)
        # Keep a nonzero exploration floor even for pessimistic predictions.
        p_feas = np.clip(feasibility_probabilities(self._clf, X), 0.05, 1.0)

        mu_lat, std_lat = _ensemble_mean_std(self._reg_lat, X)

        # Multi-beta portfolio across batch slots: slot 0 = pure exploitation (beta=0.0),
        # middle slots = balanced LCB, final slot = high exploration (prevents tree-ensemble
        # variance bias from starving local exploitation around the best elite!).
        beta_schedule = [0.0, 0.25, 0.65, max(1.0, self.beta)]

        if self.objective == "speed":
            def _score_for_beta(b: float) -> np.ndarray:
                # Lower predicted log-latency is better -> higher score = -(mu - b * std)
                raw = -(mu_lat - b * std_lat)
                # Shift positive before multiplying by feasibility probability
                shifted = raw - float(raw.min()) + 1e-6
                return p_feas * shifted
        else:
            # 2D Pareto Hypervolume Improvement (EHVI proxy) + scalarized multi-beta portfolio
            mu_mem, std_mem = _ensemble_mean_std(self._reg_mem, X)
            lcb_lat = mu_lat - self.beta * std_lat
            lcb_mem = mu_mem - 0.5 * self.beta * std_mem
            cur_pts = list(zip(self.valid_log_ms, self.valid_log_mem))
            front = _pareto_front_2d(cur_pts)
            ref_x = max(self.valid_log_ms) + 0.5
            ref_y = max(self.valid_log_mem) + 0.5
            hv_gain = hypervolume_gains(front, ref_x, ref_y, lcb_lat, lcb_mem)

            def _score_for_beta(b: float) -> np.ndarray:
                w_mem = 0.70 if self.objective == "min-memory" else 0.45
                scal = -((1.0 - w_mem) * (mu_lat - b * std_lat) + w_mem * (mu_mem - 0.5 * b * std_mem))
                shifted = scal - float(scal.min()) + 1e-6
                return p_feas * (hv_gain * 4.0 + shifted)

        # Greedy diverse batch selection with multi-beta portfolio + Hamming diversity penalty
        chosen: List[List[int]] = []
        chosen_mask = np.zeros(len(pool), dtype=bool)
        pool_array = np.asarray(pool, dtype=np.intp)
        penalties: list[np.ndarray] = []
        for slot in range(min(batch_size, len(pool))):
            b = beta_schedule[slot % len(beta_schedule)]
            scores = _score_for_beta(b)
            for penalty in penalties:
                scores *= penalty
            scores[chosen_mask] = -1e19
            best_i = int(np.argmax(scores))
            if scores[best_i] <= -1e18:
                break
            q_best = pool[best_i]
            chosen.append(q_best)
            chosen_mask[best_i] = True
            self.seen.add(tuple(q_best))
            # Each selected row contributes the same Hamming penalty to every
            # later slot. Reuse it in selection order to retain tie behavior.
            if slot + 1 < min(batch_size, len(pool)):
                hd = np.count_nonzero(pool_array != pool_array[best_i], axis=1) / max(1, len(self.limits))
                penalties.append(np.where(hd < 0.25, 0.35 + 2.6 * hd, 1.0))

        return chosen
