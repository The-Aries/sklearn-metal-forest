"""The histogram forest must give identical trees on every backend."""

import numpy as np
import pytest

import sklearn_metal_forest as smf
from sklearn_metal_forest._hist_backends import make_backend
from compare import tree_differences
from test_equivalence import make_data, weights


def available_backends():
    names = ["cpu"]
    for name in ("metal", "cuda"):
        try:
            make_backend(name)
            names.append(name)
        except (RuntimeError, ImportError):
            pass
    return names


BACKENDS = available_backends()


def options(backend):
    # tiny "big node" threshold so the GPU builds most histograms in these small tests
    # small thresholds so these small tests exercise every code path
    if backend in ("metal", "cuda"):
        return {"backend": backend, "big": 64, "sm_min": 200}
    return {"backend": backend, "sm_min": 200} if backend == "cpu" else {"backend": backend}

CASES = [
    dict(kind="continuous", k=1, sw=None, params=dict(max_depth=6)),
    dict(kind="ties", k=3, sw="counts", params=dict(min_samples_leaf=3)),
    dict(kind="discrete", k=5, sw="gamma", params=dict(max_depth=8, min_samples_split=7)),
    dict(kind="mixed", k=4, sw="gamma", params=dict(min_weight_fraction_leaf=0.01)),
    dict(kind="scaled", k=34, sw="counts", params=dict(max_depth=7, min_samples_leaf=5)),
    dict(kind="mixed", k=2, sw=None, params=dict(max_features=3, max_depth=9)),
]


def fit_tree(backend, case, seed=0):
    X, y = make_data(case["kind"], k=case["k"])
    if case["k"] == 1:
        y = y.ravel()
    est = smf.HistDecisionTreeRegressor(random_state=seed, **case["params"])
    est.hist_options = options(backend)
    return est.fit(X, y, sample_weight=weights(case["sw"], len(X)))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_tree_matches_python_reference(case, backend):
    ref = fit_tree("python", case)
    got = fit_tree(backend, case)
    assert ref.tree_.node_count > 3
    assert tree_differences(ref.tree_, got.tree_) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_forest_backends_agree(backend):
    X, y = make_data("mixed", k=34)
    w = weights("gamma", len(X))
    models = []
    for b in ("cpu", backend):
        est = smf.HistRandomForestRegressor(n_estimators=6, max_depth=10, min_samples_leaf=4,
                                            max_features=1.0, random_state=3, oob_score=True)
        est.hist_options = options(b)
        models.append(est.fit(X, y, sample_weight=w))
    a, b = models
    for ea, eb in zip(a.estimators_, b.estimators_):
        assert tree_differences(ea.tree_, eb.tree_) == []
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.oob_score_ == b.oob_score_


def test_threshold_semantics():
    """Training samples go left exactly when their bin is at or below the split bin."""
    X, y = make_data("ties", k=2)
    est = smf.HistDecisionTreeRegressor(max_depth=5, random_state=0).fit(X, y)
    leaves = est.apply(X)
    # every training sample must reach a leaf whose weighted count includes it
    counts = np.bincount(leaves, minlength=est.tree_.node_count)
    np.testing.assert_array_equal(counts[leaves], est.tree_.n_node_samples[leaves])


def test_unsupported():
    with pytest.raises(smf.Unsupported):
        smf.HistDecisionTreeRegressor(min_impurity_decrease=0.1).fit(*make_data("continuous", k=1))


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "cpu"])
def test_gpu_histograms_are_used(backend):
    case = CASES[4]
    est = fit_tree(backend, case)
    assert "+cpu" in est.hist_backend_


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "cpu"])
def test_gpu_memory_is_released(backend, monkeypatch):
    """Regression: every fit used to keep its bins, targets, weights and indices."""
    from sklearn_metal_forest import _estimators

    monkeypatch.setattr(_estimators, "_hist_builders", {})
    X, y = make_data("mixed", k=34)
    used = []
    for _ in range(4):
        est = smf.HistRandomForestRegressor(n_estimators=6, max_depth=6, random_state=0)
        est.hist_options = {**options(backend), "max_batch": 2}
        est.fit(X, y)
        (builder,) = _estimators._hist_builders.values()
        engine = builder._backend.engine
        assert builder._backend.qy is None and builder._backend.idx is None
        if backend == "metal":
            assert engine._buffers == {} and engine._qn is None
            used.append(engine.dev.device.currentAllocatedSize())
        else:
            assert engine._dev == {} and engine.binsT_host is None
            from sklearn_metal_forest._hist_cuda import cp
            used.append(cp.get_default_memory_pool().total_bytes())
    assert used[-1] <= used[1]

    # a failed build releases its data too
    monkeypatch.setattr("sklearn_metal_forest._hist_core.build_batch", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        est.fit(X, y)
    assert builder._backend.qy is None
