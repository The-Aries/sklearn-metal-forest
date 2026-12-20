"""scikit-learn compatible estimators whose trees are built on the Apple GPU.

The estimators subclass scikit-learn's own classes. scikit-learn performs all
input validation, bootstrap sampling and random seeding exactly as usual; only
the Cython ``DepthFirstTreeBuilder`` call is intercepted and replaced by the
Metal builder, which fills the same ``Tree`` objects.
"""

from __future__ import annotations

import threading
import warnings
from contextlib import contextmanager

import numpy as np
import sklearn
import sklearn.tree._classes as _tree_classes
from sklearn.ensemble import RandomForestRegressor as _SkRandomForestRegressor
from sklearn.tree import DecisionTreeRegressor as _SkDecisionTreeRegressor
from sklearn.tree._criterion import MSE
from sklearn.tree._splitter import BestSplitter

from . import _metal
from ._builder import MetalTreeBuilder, TreeJob

SUPPORTED_SKLEARN = "1.10.0"
RAND_R_MAX = 2147483647

_capture_lock = threading.Lock()
_builder_cache: dict = {}


class Unsupported(Exception):
    """Raised when a configuration must fall back to scikit-learn's CPU builder."""


class _Capture:
    def __init__(self):
        self.lock = threading.Lock()
        self.items = []  # (X, y, TreeJob)


_active_capture: _Capture | None = None


class _CapturingBuilder:
    """Stand-in for DepthFirstTreeBuilder that records the build request."""

    def __init__(self, splitter, min_samples_split, min_samples_leaf, min_weight_leaf,
                 max_depth, min_impurity_decrease):
        self.splitter = splitter
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_leaf = min_weight_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease

    def build(self, tree, X, y, sample_weight=None, missing_values_in_feature_mask=None):
        if type(self.splitter) is not BestSplitter:
            raise Unsupported("only the dense 'best' splitter is supported")
        _, args, _ = self.splitter.__reduce__()
        criterion, max_features, _, _, random_state, monotonic_cst = args
        if type(criterion) is not MSE:
            raise Unsupported("only criterion='squared_error' is supported")
        if monotonic_cst is not None:
            raise Unsupported("monotonic_cst is not supported")
        if missing_values_in_feature_mask is not None and np.any(missing_values_in_feature_mask):
            raise Unsupported("missing values are not supported")
        if not isinstance(X, np.ndarray):
            raise Unsupported("sparse input is not supported")
        # Splitter.init draws the per-tree xorshift seed from the RandomState.
        rand_r_state = int(random_state.randint(0, RAND_R_MAX))
        sw = None if sample_weight is None else np.array(sample_weight, dtype=np.float64, copy=True)
        job = TreeJob(tree, sw, int(max_features), int(self.min_samples_split),
                      int(self.min_samples_leaf), float(self.min_weight_leaf), int(self.max_depth),
                      float(self.min_impurity_decrease), rand_r_state)
        cap = _active_capture
        with cap.lock:
            cap.items.append((X, y, job))


@contextmanager
def _capture():
    global _active_capture
    with _capture_lock:
        original = _tree_classes.DepthFirstTreeBuilder
        cap = _Capture()
        _active_capture = cap
        _tree_classes.DepthFirstTreeBuilder = _CapturingBuilder
        try:
            yield cap
        finally:
            _tree_classes.DepthFirstTreeBuilder = original
            _active_capture = None


def _get_builder(**options) -> MetalTreeBuilder:
    key = repr(sorted(options.items()))
    b = _builder_cache.get(key)
    if b is None:
        b = MetalTreeBuilder(**options)
        _builder_cache[key] = b
    return b


def _check_environment(est):
    if not _metal.available():
        raise Unsupported("Metal is not available")
    if sklearn.__version__ != SUPPORTED_SKLEARN:
        raise Unsupported(f"scikit-learn {sklearn.__version__} is not supported "
                          f"(bit-exact replay targets {SUPPORTED_SKLEARN})")
    if getattr(est, "max_leaf_nodes", None) is not None:
        raise Unsupported("max_leaf_nodes is not supported")
    if getattr(est, "monotonic_cst", None) is not None:
        raise Unsupported("monotonic_cst is not supported")
    if getattr(est, "splitter", "best") != "best":
        raise Unsupported("only splitter='best' is supported")
    if getattr(est, "categorical_features", None) is not None:
        raise Unsupported("categorical features are not supported")
    if est.criterion not in ("squared_error", "friedman_mse"):
        raise Unsupported(f"criterion={est.criterion!r} is not supported")


def _run_builder(est, items):
    if not items:
        return
    groups = {}
    for X, y, job in items:
        groups.setdefault((id(X), id(y)), (X, y, []))[2].append(job)
    stats = []
    for X, y, jobs in groups.values():
        builder = _get_builder(**est.metal_options) if getattr(est, "metal_options", None) else _get_builder()
        stats.append(builder.build(X, y, jobs))
    est.metal_stats_ = stats


class _MetalMixin:
    """Fit through scikit-learn while building the trees on the GPU."""

    def _metal_fit(self, sk_fit, X, y, sample_weight, *, after):
        self.metal_backend_ = "cpu"
        if not getattr(self, "use_metal", True):
            return sk_fit(X, y, sample_weight=sample_weight)
        try:
            _check_environment(self)
        except Unsupported as exc:
            self.metal_fallback_reason_ = str(exc)
            warnings.warn(f"sklearn-metal-forest: falling back to scikit-learn ({exc})", RuntimeWarning)
            return sk_fit(X, y, sample_weight=sample_weight)
        saved = {"ccp_alpha": self.ccp_alpha}
        if hasattr(self, "oob_score"):
            saved["oob_score"] = self.oob_score
        try:
            with _capture() as cap:
                for k in saved:
                    setattr(self, k, 0.0 if k == "ccp_alpha" else False)
                try:
                    sk_fit(X, y, sample_weight=sample_weight)
                finally:
                    for k, v in saved.items():
                        setattr(self, k, v)
        except Unsupported as exc:
            self.metal_fallback_reason_ = str(exc)
            warnings.warn(f"sklearn-metal-forest: falling back to scikit-learn ({exc})", RuntimeWarning)
            return sk_fit(X, y, sample_weight=sample_weight)
        _run_builder(self, cap.items)
        after(cap.items, saved)
        self.metal_backend_ = "metal"
        return self


class DecisionTreeRegressor(_MetalMixin, _SkDecisionTreeRegressor):
    """``sklearn.tree.DecisionTreeRegressor`` with GPU tree building."""

    def fit(self, X, y, sample_weight=None, check_input=True):
        def after(items, saved):
            self._prune_tree()

        return self._metal_fit(lambda X, y, sample_weight: _SkDecisionTreeRegressor.fit(
            self, X, y, sample_weight=sample_weight, check_input=check_input), X, y, sample_weight,
            after=after)


class RandomForestRegressor(_MetalMixin, _SkRandomForestRegressor):
    """``sklearn.ensemble.RandomForestRegressor`` with GPU tree building.

    Fitted forests are bit-identical to scikit-learn 1.10.0 on macOS arm64
    (structure, thresholds, node values and impurities) for the supported
    configurations; other configurations fall back to scikit-learn.
    """

    def fit(self, X, y, sample_weight=None):
        def after(items, saved):
            built = {id(job.tree) for _, _, job in items}
            for est in self.estimators_:
                if id(est.tree_) in built:
                    est.ccp_alpha = saved["ccp_alpha"]
                    est._prune_tree()
            if saved.get("oob_score"):
                X_v, y_v = items[0][0], items[0][1]
                if callable(saved["oob_score"]):
                    self._set_oob_score_and_attributes(X_v, y_v, scoring_function=saved["oob_score"])
                else:
                    self._set_oob_score_and_attributes(X_v, y_v)

        return self._metal_fit(lambda X, y, sample_weight: _SkRandomForestRegressor.fit(
            self, X, y, sample_weight=sample_weight), X, y, sample_weight, after=after)


# ---------------------------------------------------------------------------
# Deterministic histogram forests (identical results on every device)
# ---------------------------------------------------------------------------

_hist_builders: dict = {}


def _check_hist_environment(est):
    if sklearn.__version__ != SUPPORTED_SKLEARN:
        raise Unsupported(f"scikit-learn {sklearn.__version__} is not supported ({SUPPORTED_SKLEARN} required)")
    for name in ("max_leaf_nodes", "monotonic_cst", "categorical_features"):
        if getattr(est, name, None) is not None:
            raise Unsupported(f"{name} is not supported")
    if getattr(est, "splitter", "best") != "best":
        raise Unsupported("only splitter='best' is supported")
    if est.criterion not in ("squared_error", "friedman_mse"):
        raise Unsupported(f"criterion={est.criterion!r} is not supported")
    if est.min_impurity_decrease > 0:
        raise Unsupported("min_impurity_decrease > 0 is not supported")


class _HistMixin:
    """Fit through scikit-learn (validation, bootstrap, seeds) while growing the
    trees with the deterministic histogram algorithm."""

    hist_options: dict | None = None

    def _hist_fit(self, sk_fit, X, y, sample_weight, *, after):
        from ._hist_core import HistForestBuilder
        _check_hist_environment(self)
        saved = {"ccp_alpha": self.ccp_alpha}
        if hasattr(self, "oob_score"):
            saved["oob_score"] = self.oob_score
        with _capture() as cap:
            for k in saved:
                setattr(self, k, 0.0 if k == "ccp_alpha" else False)
            try:
                sk_fit(X, y, sample_weight=sample_weight)
            finally:
                for k, v in saved.items():
                    setattr(self, k, v)
        options = dict(self.hist_options or {})
        key = repr(sorted(options.items()))
        builder = _hist_builders.get(key)
        if builder is None:
            builder = _hist_builders[key] = HistForestBuilder(**options)
        groups = {}
        for Xc, yc, job in cap.items:
            groups.setdefault((id(Xc), id(yc)), (Xc, yc, []))[2].append(job)
        self.hist_stats_ = [builder.build(Xc, yc, jobs) for Xc, yc, jobs in groups.values()]
        after(cap.items, saved)
        self.hist_backend_ = self.hist_stats_[0].backend if self.hist_stats_ else None
        return self


class HistDecisionTreeRegressor(_HistMixin, _SkDecisionTreeRegressor):
    """Decision tree grown with the deterministic integer-histogram algorithm."""

    def fit(self, X, y, sample_weight=None, check_input=True):
        return self._hist_fit(lambda X, y, sample_weight: _SkDecisionTreeRegressor.fit(
            self, X, y, sample_weight=sample_weight, check_input=check_input), X, y, sample_weight,
            after=lambda items, saved: self._prune_tree())


class HistRandomForestRegressor(_HistMixin, _SkRandomForestRegressor):
    """Random forest whose trees are grown with the deterministic integer-histogram
    algorithm: the same fitted model on every CPU and GPU backend."""

    def fit(self, X, y, sample_weight=None):
        def after(items, saved):
            built = {id(job.tree) for _, _, job in items}
            for est in self.estimators_:
                if id(est.tree_) in built and saved["ccp_alpha"] > 0:
                    est.ccp_alpha = saved["ccp_alpha"]
                    est._prune_tree()
            if saved.get("oob_score"):
                X_v, y_v = items[0][0], items[0][1]
                if callable(saved["oob_score"]):
                    self._set_oob_score_and_attributes(X_v, y_v, scoring_function=saved["oob_score"])
                else:
                    self._set_oob_score_and_attributes(X_v, y_v)

        return self._hist_fit(lambda X, y, sample_weight: _SkRandomForestRegressor.fit(
            self, X, y, sample_weight=sample_weight), X, y, sample_weight, after=after)
