"""Regression and reference checks for CuBeans' CPU search algorithms."""

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

import cubeans
from cubeans.evolve.engine import _sample_candidate_vectors
from cubeans.evolve.optimizers import make_schema_proposer
from cubeans.evolve.surrogate import HAS_SKLEARN, KnobEncoder


def _space(**options):
    return cubeans.EvolutionSpace(seeds=[0, 1], fingerprint_fn=str, mutate_fn=lambda x, rng: x + 1, **options)


def _schema():
    return SimpleNamespace(
        knobs=[
            SimpleNamespace(limit=3, values=(0, 2, 16)),
            SimpleNamespace(limit=2, values=("a", "b")),
            SimpleNamespace(limit=1, values=(True,)),
        ],
        default_vector=lambda: [0, 0, 0],
    )


def _reference_front(rows, fidelity):
    selected = [r for r in rows if not r.failed and (fidelity is None or r.fidelity == fidelity)]
    feasible = [r for r in selected if r.feasible]
    measurements = {}
    for r in feasible or selected:
        if r.fingerprint not in measurements or r.fitness > measurements[r.fingerprint].fitness:
            measurements[r.fingerprint] = r

    def dominates(a, b):
        return (
            (a.trainable or not b.trainable)
            and a.error <= b.error
            and a.fitness >= b.fitness
            and (a.error < b.error or a.fitness > b.fitness)
        )

    front = [r for r in measurements.values() if not any(dominates(other, r) for other in measurements.values())]
    return sorted(front, key=lambda r: (r.error, -r.fitness))


def test_pareto_matches_pairwise_oracle_with_ties_repeats_and_fidelities():
    rng = random.Random(3244)
    for trial in range(100):
        opt = cubeans.RandomSearchOptimizer().bind(_space())
        rows = [
            cubeans.CandidateOutcome(
                str(rng.randrange(40)),
                fitness=rng.randrange(-3, 5),
                error=rng.randrange(5) / 10,
                feasible=trial % 3 != 0 and rng.random() < 0.5,
                trainable=rng.random() < 0.5,
                failed=rng.random() < 0.1,
                fidelity=rng.choice(["screen", "full"]),
                payload=i,
            )
            for i in range(rng.randrange(100))
        ]
        for row in rows:
            opt.tell(row.fingerprint, row)
        for fidelity in (None, "screen", "full"):
            assert opt.pareto_front(fidelity=fidelity) == _reference_front(rows, fidelity)


@pytest.mark.parametrize("name", ["random", "map_elites", "surrogate", "bilevel", "pt_emc"])
def test_invalid_measurements_are_failures_and_never_enter_search(name):
    opt = cubeans.resolve_optimizer(name).bind(_space(features_fn=lambda x: [x]))
    clean = cubeans.CandidateOutcome("0", fitness=1.0, error=0.3)
    opt.tell(0, clean)
    for i, (field, value) in enumerate([("fitness", math.nan), ("error", math.inf), ("fitness", -math.inf)], 1):
        row = cubeans.CandidateOutcome(str(i), fitness=3.0, error=0.1)
        setattr(row, field, value)
        opt.tell(i, row)
        assert not row.failed  # The caller's record is unchanged.
    assert opt.pareto_front() == [clean]
    assert opt.stats()["n_failed"] == 3
    assert opt.stats()["n_evaluated"] == 1
    if hasattr(opt, "_X_ok"):
        assert opt._X_ok == [[0.0]]
        assert opt._y_ok == [1, 0, 0, 0]
    if name == "pt_emc":
        assert all(x == 0 for x in opt._rep_cands)
        assert math.isfinite(opt.stats()["pareto_hv"])


def test_pt_emc_zero_probability_disables_crossover_and_schedule_even_without_cma():
    space = _space(crossover_fn=lambda a, b, rng: 7, schedule_mutate_fn=lambda a, rng: 8)
    opt = cubeans.PTEMCSurrogateOptimizer(crossover_prob=0, schedule_prob=0, inner_schedule_steps=0).bind(space)
    for _ in range(100):
        _, tag = opt._sample_for_replica(0)
        assert tag == "pt_mut_r0"


@pytest.mark.parametrize("pt", [False, True])
def test_missing_crossover_does_not_inflate_schedule_probability(monkeypatch, pt):
    space = _space(schedule_mutate_fn=lambda a, rng: 8)
    cls = cubeans.PTEMCSurrogateOptimizer if pt else cubeans.MAPElitesOptimizer
    opt = cls(crossover_prob=0.4, schedule_prob=0.1, adaptive_operators=False).bind(space)
    for draw, expected in ((0.05, "sched"), (0.25, "mut"), (0.7, "mut")):
        monkeypatch.setattr(opt._rng, "random", lambda draw=draw: draw)
        if pt:
            assert opt._sample_for_replica(0)[1] == f"pt_{expected}_r0"
        else:
            assert opt._choose_operator(2) == expected


@pytest.mark.parametrize(
    "tag,expected",
    [("pt_sched_r1", "sched"), ("pt_xover_r5", "xover"), ("inner_sched", "sched"), ("mut_surr", "mut")],
)
def test_operator_rewards_go_to_proposing_operator(tag, expected):
    opt = cubeans.PTEMCSurrogateOptimizer().bind(_space())
    opt._last_op_by_fp["3"] = tag
    opt.tell(3, cubeans.CandidateOutcome("3", fitness=1.0, error=0.3))
    assert opt._op_pulls == {name: 1 + (name == expected) for name in ("mut", "xover", "sched")}


@pytest.mark.parametrize("name", ["random", "map_elites", "surrogate", "bilevel", "pt_emc"])
def test_empty_batch_does_not_consume_a_seed(name):
    opt = cubeans.resolve_optimizer(name).bind(_space())
    assert opt.ask_batch(0) == []
    assert opt.ask() == (0, "seed")


@pytest.mark.parametrize("optimizer", [None, "random", "pt_emc"])
def test_respect_schedule_budget_including_default_and_warm_starts(optimizer):
    if optimizer is None and not HAS_SKLEARN:
        pytest.skip("scikit-learn unavailable")
    schema = _schema()
    proposer = make_schema_proposer(schema, optimizer=optimizer)
    assert proposer.initial_batch(0) == []
    assert proposer.initial_batch(1, warm_starts=[[1, 1, 0]]) == [[0, 0, 0]]
    assert proposer.ask(0) == []
    assert _sample_candidate_vectors(schema, max_candidates=1) == [[0, 0, 0]]


@pytest.mark.parametrize("optimizer", [None, "pt_emc"])
def test_nonfinite_schedule_timing_cannot_train_the_regressors(optimizer):
    if optimizer is None and not HAS_SKLEARN:
        pytest.skip("scikit-learn unavailable")
    p = make_schema_proposer(_schema(), optimizer=optimizer)
    for i, timing in enumerate([math.inf, math.nan, -1.0, 0.0, None]):
        p.tell([i % 3, i // 3, 0], feasible=True, latency_ms=timing, mem_score=10)
    if optimizer is None:
        assert not p.valid_q and not any(p.all_feasible)
    else:
        assert p.stats()["n_failed"] == 5


def test_knob_batch_encoding_agrees_with_individual_encoding():
    rng = random.Random(14)
    encoder = KnobEncoder(_schema())
    qs = [[rng.randrange(-5, 10) for _ in range(3)] for _ in range(100)]
    expected = np.array([encoder.encode_one(q) for q in qs], dtype=np.float32)
    np.testing.assert_array_equal(encoder.encode_batch(qs), expected)


def test_batched_hypervolume_matches_independent_full_rebuilds():
    from cubeans.evolve._acquisition import hypervolume_gains
    from cubeans.evolve.surrogate import _hypervolume_2d, _pareto_front_2d

    rng = np.random.default_rng(749)
    for n in (0, 1, 2, 7, 32, 128):
        for _ in range(8):
            points = list(map(tuple, rng.integers(-10, 10, (n, 2)).astype(float)))
            front = _pareto_front_2d(points)
            ref = tuple(rng.uniform(-1, 5, 2))
            candidates = np.asarray(list(rng.uniform(-12, 10, (50, 2))) + front + [ref])
            expected = []
            base = _hypervolume_2d(front, *ref)
            for point in candidates:
                extended = _pareto_front_2d(front + [tuple(point)])
                expected.append(max(0.0, _hypervolume_2d(extended, *ref) - base))
            np.testing.assert_allclose(hypervolume_gains(front, *ref, *candidates.T), expected, atol=1e-12)


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn unavailable")
def test_tree_predictions_match_checked_estimators():
    from sklearn.ensemble import ExtraTreesRegressor

    from cubeans.evolve._acquisition import tree_predictions

    x = np.random.default_rng(22).normal(size=(57, 10))[:, ::2]
    forest = ExtraTreesRegressor(n_estimators=6, random_state=18).fit(x, x[:, 0] - x[:, 1])
    expected = np.stack([t.predict(x) for t in forest.estimators_])
    np.testing.assert_array_equal(tree_predictions(forest, x), expected)
    with pytest.raises(ValueError):
        tree_predictions(forest, x[:, :-1])
    with pytest.raises(ValueError):
        tree_predictions(forest, np.full_like(x, np.nan))


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn unavailable")
def test_fast_feasibility_matches_binary_classifier():
    from sklearn.ensemble import ExtraTreesClassifier

    from cubeans.evolve._acquisition import feasibility_probabilities

    x = np.random.default_rng(3377).normal(size=(100, 12))
    labels = np.array([i % 3 != 0 for i in range(len(x))], dtype=np.int32)
    clf = ExtraTreesClassifier(n_estimators=24, max_depth=4, random_state=7).fit(x[:80], labels[:80])
    np.testing.assert_array_equal(feasibility_probabilities(clf, x), clf.predict_proba(x)[:, 1])
    np.testing.assert_array_equal(feasibility_probabilities(None, x), np.ones(len(x)))


@pytest.mark.parametrize("optimizer", ["random", "map_elites", "pt_emc"])
def test_adapter_never_seeds_from_an_illegal_schedule(optimizer):
    schema = _schema()
    only = [2, 1, 0]
    p = make_schema_proposer(schema, optimizer=optimizer, legality_fn=lambda q: q == only)
    assert p.initial_batch(1, warm_starts=[[1, 0, 0]]) == [only]
    empty = make_schema_proposer(schema, optimizer=optimizer, legality_fn=lambda q: False)
    assert empty.initial_batch(3) == []


@pytest.mark.parametrize("optimizer", [None, "random", "pt_emc"])
def test_trivial_schema_returns_only_the_default(optimizer):
    if optimizer is None and not HAS_SKLEARN:
        pytest.skip("scikit-learn unavailable")
    schema = SimpleNamespace(knobs=[], default_vector=list)
    p = make_schema_proposer(schema, optimizer=optimizer)
    assert p.initial_batch(99) == [[]]
    p.tell([], feasible=True, latency_ms=0.1)
    assert p.ask(4) == []


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn unavailable")
def test_speed_objective_avoids_training_a_memory_model():
    p = make_schema_proposer(_schema(), objective="speed", pool_size=8)
    for i, q in enumerate(p.initial_batch(4)):
        p.tell(q, feasible=True, latency_ms=1 / (i + 1), mem_score=100 * (i + 1))
    assert len(p.ask(1)) == 1 and p._reg_lat is not None and p._reg_mem is None
    p.objective = "balanced"
    assert len(p.ask(1)) == 1 and p._reg_mem is not None
    assert p.ask(1) == []


@pytest.mark.parametrize("linear_mode", ["bf16", "sparse_24"])
def test_layer_policy_keeps_attention_and_all_decoder_projections(linear_mode):
    from torch import nn

    from cubeans.nn import AdaptiveLinear, AdaptiveSparseAttention, SwiGLUMLP

    model = nn.Module()
    block = SwiGLUMLP(64, 128)
    block.q_proj = nn.Linear(64, 64, bias=False)
    block.attn = AdaptiveSparseAttention()
    model.layers = nn.ModuleList([block])
    attn = block.attn
    policy = {"layers.0": linear_mode, "layers.0.attn": "dense"}
    for _ in range(2):
        counts = cubeans.apply_model_policy(model, policy, group_by="layer")
        assert counts == {linear_mode: 4, "dense": 1}
        assert model.layers[0] is block and block.attn is attn
        assert all(
            isinstance(getattr(block, name), AdaptiveLinear)
            for name in ("q_proj", "gate_proj", "up_proj", "down_proj")
        )


def test_dense_attention_policy_preserves_separate_mlp_projection_choices():
    from torch import nn

    from cubeans.nn import AdaptiveMLP, AdaptiveSparseAttention, SwiGLUMLP

    model = nn.Module()
    model.attn = AdaptiveSparseAttention()
    model.mlp = SwiGLUMLP(64, 128)
    policy = {"attn": "dense", "mlp.gate_proj": "bf16", "mlp.up_proj": "fp8_cached"}
    counts = cubeans.apply_model_policy(model, policy, group_by="module")
    assert counts == {"dense": 1, "bf16": 1, "fp8_cached": 1}
    assert isinstance(model.mlp, SwiGLUMLP)
    assert model.mlp.up_proj.mode == "fp8_cached"
    cubeans.apply_model_policy(model, {"mlp": "dense"}, group_by="module")
    assert isinstance(model.mlp, AdaptiveMLP)


def test_band_policy_only_wraps_mlps_in_the_selected_band():
    from torch import nn

    from cubeans.nn import AdaptiveMLP, SwiGLUMLP

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for block in model.layers:
        block.mlp = SwiGLUMLP(64, 128)
    counts = cubeans.apply_model_policy(model, {"L1.mlp": "keep_50"}, group_by="band")
    assert counts == {"keep_50": 1}
    assert isinstance(model.layers[0].mlp, SwiGLUMLP)
    assert isinstance(model.layers[1].mlp, AdaptiveMLP)
    assert model.layers[1].mlp.mode == "keep_50"
    # A later layer-wide linear policy must leave the MLP choice unchanged.
    cubeans.apply_model_policy(model, {"layers.1": "bf16"}, group_by="layer")
    assert model.layers[1].mlp.mode == "keep_50"
