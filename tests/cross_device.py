"""Cross-device check of the histogram forest.

  python tests/cross_device.py save <backend> <out.pkl>   # on each machine
  python tests/cross_device.py compare a.pkl b.pkl ...    # anywhere

Saves the fitted trees (and predictions) of fixed synthetic cases.
"""

import pickle
import sys

import numpy as np

import sklearn_metal_forest as smf
from compare import tree_differences
from test_equivalence import make_data, weights

CASES = {
    "forest_mixed_34": dict(kind="mixed", k=34, sw="gamma", n=6000,
                            params=dict(n_estimators=6, max_depth=12, min_samples_leaf=10, max_features=1.0)),
    "forest_ties_5": dict(kind="ties", k=5, sw="counts", n=6000,
                          params=dict(n_estimators=6, max_depth=10, min_samples_leaf=3, max_features=0.5)),
    "forest_scaled_1": dict(kind="scaled", k=1, sw=None, n=20000,
                            params=dict(n_estimators=4, max_depth=14, min_samples_leaf=5, bootstrap=False,
                                        max_features=1.0)),
}


def portable_data(kind, n, k):
    """make_data, but with targets built by elementwise operations in a fixed
    order: a matrix product goes through BLAS, which rounds differently on
    different platforms and would make the *inputs* differ between machines."""
    X, _ = make_data(kind, n=n, k=k)
    rng = np.random.default_rng(1)
    coef = rng.normal(size=(3, k))
    y = rng.normal(size=(n, k))
    for j in range(3):
        y = y + X[:, j:j + 1].astype(np.float64) * coef[j]
    if kind == "scaled":
        y = y * np.resize([1e-6, 1.0, 1e9], k)
    return X, y


def save(backend, out):
    res = {}
    for name, c in CASES.items():
        X, y = portable_data(c["kind"], c["n"], c["k"])
        if c["k"] == 1:
            y = y.ravel()
        est = smf.HistRandomForestRegressor(random_state=7, **c["params"])
        est.hist_options = {"backend": backend, "big": 512} if backend in ("metal", "cuda") else {"backend": backend}
        est.fit(X, y, sample_weight=weights(c["sw"], len(X)))
        res[name] = dict(trees=[e.tree_ for e in est.estimators_], pred=est.predict(X), backend=est.hist_backend_)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)


def compare(paths):
    runs = {p: pickle.load(open(p, "rb")) for p in paths}
    ref_path = paths[0]
    ok = True
    for p in paths[1:]:
        for name in CASES:
            a, b = runs[ref_path][name], runs[p][name]
            diffs = [tree_differences(x, y) for x, y in zip(a["trees"], b["trees"])]
            same_pred = np.array_equal(a["pred"], b["pred"])
            n_nodes = sum(t.node_count for t in a["trees"])
            status = "IDENTICAL" if not any(diffs) and same_pred else f"DIFFERENT {next(d for d in diffs if d) if any(diffs) else 'predictions'}"
            ok &= status == "IDENTICAL"
            print(f"{name:18} {a['backend']:>10} vs {b['backend']:<10} ({p.split('/')[-1]}): {status}  [{n_nodes} nodes]")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "save":
        save(sys.argv[2], sys.argv[3])
    else:
        sys.exit(0 if compare(sys.argv[2:]) else 1)
