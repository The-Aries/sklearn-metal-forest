"""Bit-for-bit equivalence with scikit-learn's own CPU builder."""

import warnings

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor as SkForest
from sklearn.tree import DecisionTreeRegressor as SkTree

import sklearn_metal_forest as smf
from sklearn_metal_forest import _metal

from compare import tree_differences

pytestmark = pytest.mark.skipif(not _metal.available(), reason="Metal is not available")


def make_data(kind, n=1500, p=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    if kind in ("ties", "mixed"):
        X[:, : p // 2] = np.round(X[:, : p // 2] * 2)
    if kind == "discrete":
        X = rng.integers(0, 4, size=(n, p)).astype(np.float32)
    if kind == "mixed":
        X[:, -1] = X[:, 0]                       # duplicate column: exact proxy ties
        X[:, -2] = 3.0                           # constant feature
        X[:, -3] = 1.0 + rng.integers(0, 2, n) * 5e-8  # constant within FEATURE_THRESHOLD
        X[::7, 1] = -0.0                         # signed zeros tie with +0
    y = X[:, :3].astype(np.float64) @ rng.normal(size=(3, k)) + rng.normal(size=(n, k))
    if kind == "scaled":
        y *= np.resize([1e-6, 1.0, 1e9], k)
    return X, y


def weights(kind, n, seed=1):
    rng = np.random.default_rng(seed)
    if kind is None:
        return None
    if kind == "counts":
        return rng.integers(0, 4, size=n).astype(np.float64)
    return rng.gamma(2.0, 13.0, size=n) * (rng.random(n) > 0.1)


def assert_same_trees(sk_trees, gpu_trees):
    assert len(sk_trees) == len(gpu_trees)
    for i, (a, b) in enumerate(zip(sk_trees, gpu_trees)):
        diff = tree_differences(a.tree_, b.tree_)
        assert not diff, f"tree {i}: {diff}"


TREE_CASES = [
    dict(data="continuous", w=None, params=dict(max_depth=8, random_state=0)),
    dict(data="ties", w="counts", params=dict(max_depth=10, min_samples_leaf=5, random_state=1)),
    dict(data="discrete", w="gamma", params=dict(max_depth=None, random_state=2)),
    dict(data="mixed", w="gamma", params=dict(max_depth=12, min_samples_leaf=3, random_state=3)),
    dict(data="mixed", w=None, params=dict(max_features=0.5, random_state=4)),
    dict(data="ties", w="gamma", params=dict(max_features=2, min_samples_split=20, random_state=5)),
    dict(data="continuous", w="gamma", params=dict(min_weight_fraction_leaf=0.02, random_state=6)),
    dict(data="ties", w=None, params=dict(min_impurity_decrease=0.01, random_state=7)),
    dict(data="scaled", w="gamma", params=dict(max_depth=9, random_state=8)),
    dict(data="mixed", w="counts", params=dict(ccp_alpha=0.002, random_state=9)),
]


@pytest.mark.parametrize("case", TREE_CASES, ids=lambda c: f"{c['data']}-{c['w']}-{sorted(c['params'])}")
@pytest.mark.parametrize("outputs", [1, 5])
def test_decision_tree_bit_identical(case, outputs):
    X, y = make_data(case["data"], k=outputs if case["data"] != "scaled" else 3)
    if outputs == 1:
        y = y[:, 0]
    w = weights(case["w"], len(X))
    sk = SkTree(**case["params"]).fit(X, y, sample_weight=w)
    gpu = smf.DecisionTreeRegressor(**case["params"])
    gpu.metal_options = {"rows_per_chunk": 97}  # exercise the resumable kernels
    gpu.fit(X, y, sample_weight=w)
    assert gpu.metal_backend_ == "metal"
    assert_same_trees([sk], [gpu])


FOREST_CASES = [
    dict(data="ties", w="gamma", params=dict(n_estimators=6, max_depth=10, min_samples_leaf=5,
                                             max_features=1.0, random_state=1000000007)),
    dict(data="mixed", w=None, params=dict(n_estimators=5, max_samples=0.5, max_features="sqrt",
                                           random_state=11, oob_score=True)),
    dict(data="continuous", w="counts", params=dict(n_estimators=4, bootstrap=False, max_features=0.7,
                                                    random_state=12)),
]


@pytest.mark.parametrize("case", FOREST_CASES, ids=lambda c: f"{c['data']}-{c['w']}")
def test_random_forest_bit_identical(case):
    X, y = make_data(case["data"], n=2000, k=34 if case["data"] == "ties" else 3)
    w = weights(case["w"], len(X))
    sk = SkForest(**case["params"]).fit(X, y, sample_weight=w)
    gpu = smf.RandomForestRegressor(**case["params"]).fit(X, y, sample_weight=w)
    assert gpu.metal_backend_ == "metal"
    assert_same_trees(sk.estimators_, gpu.estimators_)
    Xt = make_data(case["data"], n=500, seed=99)[0]
    assert np.array_equal(sk.predict(Xt).view(np.uint64), gpu.predict(Xt).view(np.uint64))
    assert np.array_equal(sk.feature_importances_.view(np.uint64), gpu.feature_importances_.view(np.uint64))
    if case["params"].get("oob_score"):
        assert sk.oob_score_ == gpu.oob_score_
        assert np.array_equal(sk.oob_prediction_.view(np.uint64), gpu.oob_prediction_.view(np.uint64))


def test_warm_start_matches():
    X, y = make_data("ties", n=1200, k=4)
    w = weights("gamma", len(X))
    params = dict(n_estimators=2, warm_start=True, max_depth=8, random_state=5)
    sk = SkForest(**params).fit(X, y, sample_weight=w)
    gpu = smf.RandomForestRegressor(**params).fit(X, y, sample_weight=w)
    for est in (sk, gpu):
        est.set_params(n_estimators=5)
        est.fit(X, y, sample_weight=w)
    assert_same_trees(sk.estimators_, gpu.estimators_)


def test_unsupported_falls_back_to_cpu():
    X, y = make_data("continuous", n=300, k=1)
    gpu = smf.RandomForestRegressor(n_estimators=2, criterion="absolute_error", random_state=0)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        gpu.fit(X, y[:, 0])
    assert gpu.metal_backend_ == "cpu"
    sk = SkForest(n_estimators=2, criterion="absolute_error", random_state=0).fit(X, y[:, 0])
    assert_same_trees(sk.estimators_, gpu.estimators_)


@pytest.mark.parametrize("outputs", [2, 4, 7, 8, 9, 16, 34])
@pytest.mark.parametrize("w", [None, "gamma"])
def test_output_count_boundaries(outputs, w):
    # The compiled criterion switches between fused and unfused multiply-add at
    # multiples of 4 (proxy) and 8 (children impurity with weights).
    X, y = make_data("ties", n=800, k=outputs, seed=outputs)
    sw = weights(w, len(X))
    params = dict(max_depth=7, min_samples_leaf=2, random_state=outputs)
    sk = SkTree(**params).fit(X, y, sample_weight=sw)
    gpu = smf.DecisionTreeRegressor(**params).fit(X, y, sample_weight=sw)
    assert_same_trees([sk], [gpu])


def test_pure_nodes_trigger_exact_fallback():
    # Large pure regions give nodes with impurity <= EPSILON, which scikit-learn
    # turns into leaves. The speculative build must detect and rebuild them.
    X, y = make_data("discrete", n=1500, k=3, seed=4)
    y[X[:, 0] == 0] = 1.0
    y[X[:, 1] == 3] = -2.5
    w = weights("counts", len(X))
    params = dict(max_depth=None, random_state=0)
    sk = SkTree(**params).fit(X, y, sample_weight=w)
    gpu = smf.DecisionTreeRegressor(**params).fit(X, y, sample_weight=w)
    assert_same_trees([sk], [gpu])


@pytest.mark.parametrize("case", TREE_CASES[:4], ids=lambda c: c["data"])
def test_synchronous_mode(case):
    X, y = make_data(case["data"], k=9)
    w = weights(case["w"], len(X))
    sk = SkTree(**case["params"]).fit(X, y, sample_weight=w)
    gpu = smf.DecisionTreeRegressor(**case["params"])
    gpu.metal_options = {"speculative": False, "rows_per_chunk": 211}
    gpu.fit(X, y, sample_weight=w)
    assert_same_trees([sk], [gpu])
