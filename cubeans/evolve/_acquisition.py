"""Numerical routines shared by CuBeans' schedule and genome searches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _check_features(model: Any, features: np.ndarray) -> np.ndarray:
    # Every tree in a fitted forest expects the same dense float32 features.
    # Keep each prediction for uncertainty estimation, but check the input once.
    x = np.ascontiguousarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != model.n_features_in_ or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix matching the fitted forest's feature count")
    return x


def tree_predictions(model: Any, features: np.ndarray) -> np.ndarray:
    """Evaluate individual ExtraTrees regressors on one validated matrix."""
    x = _check_features(model, features)
    return np.stack([tree.predict(x, check_input=False) for tree in model.estimators_])


def feasibility_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    """Average binary feasibility probabilities without scheduling one job per tree."""
    if model is None:
        return np.ones(len(features), dtype=np.float64)
    x = _check_features(model, features)
    column = list(model.classes_).index(1)
    scores = np.zeros(len(x), dtype=np.float64)
    for tree in model.estimators_:
        scores += tree.predict_proba(x, check_input=False)[:, column]
    return scores / len(model.estimators_)


def hypervolume_gains(
    front: Sequence[tuple[float, float]],
    ref_x: float,
    ref_y: float,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Independent gains from adding each (x, y) to a sorted 2D minimization front.

    The frontier splits the reference rectangle into vertical strips. For a
    candidate, integrate the gap between its y and the top of each strip, from
    its x to the first strip with top <= y. Two binary searches and a prefix
    sum avoid rebuilding a Pareto front for every member of the proposal pool.
    """
    points = [(a, b) for a, b in front if a < ref_x and b < ref_y]
    right = np.array([a for a, _ in points] + [ref_x], dtype=np.float64)
    top = np.array([ref_y] + [b for _, b in points], dtype=np.float64)
    # prefix[i] covers complete strips between right[0] and right[i].
    # Subtract the same baseline from all heights to limit cancellation.
    heights = top - top[-1]
    prefix = np.cumsum(np.diff(right, prepend=right[0]) * heights)
    first = np.searchsorted(right, x, side="right")
    last = np.searchsorted(-top, -y, side="left") - 1
    active = (first <= last) & np.isfinite(x) & np.isfinite(y)
    i, j = first[active], last[active]
    partial = (right[i] - x[active]) * (top[i] - y[active])
    full = (prefix[j] - prefix[i]) - (right[j] - right[i]) * (y[active] - top[-1])
    gains = np.zeros_like(x, dtype=np.float64)
    gains[active] = np.maximum(0.0, partial + full)
    return gains
