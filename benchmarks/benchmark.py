"""Benchmark GPU vs scikit-learn on synthetic data shaped like a weighted 34-output problem.

Usage: python benchmarks/benchmark.py --rows 770293 --features 63 --outputs 34 --trees 4
Prints JSON with timings, peak memory and a bitwise tree comparison.
"""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))


def make(rows, features, outputs, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, features)).astype(np.float32)
    X[:, : features // 3] = np.round(X[:, : features // 3] * 3)  # discrete features with ties
    Y = X[:, :5].astype(np.float64) @ rng.normal(size=(5, outputs)) + rng.normal(size=(rows, outputs))
    w = rng.gamma(2.0, 13.0, size=rows)
    return X, Y, w


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # macOS reports bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--features", type=int, default=63)
    ap.add_argument("--outputs", type=int, default=34)
    ap.add_argument("--trees", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=12)
    ap.add_argument("--min-samples-leaf", type=int, default=10)
    ap.add_argument("--backend", choices=["gpu", "sklearn", "both"], default="both")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--save", help="pickle the fitted trees of the (single) backend to this path")
    ap.add_argument("--compare", help="compare the GPU trees against trees pickled by --save")
    args = ap.parse_args()
    X, Y, w = make(args.rows, args.features, args.outputs)
    params = dict(n_estimators=args.trees, max_depth=args.max_depth, min_samples_leaf=args.min_samples_leaf,
                  max_features=1.0, random_state=1000000007)
    out = {"args": vars(args), "machine": platform.machine(),
           "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()}
    models = {}
    if args.backend in ("sklearn", "both"):
        from sklearn.ensemble import RandomForestRegressor
        t = time.perf_counter()
        models["sklearn"] = RandomForestRegressor(**params, n_jobs=args.n_jobs).fit(X, Y, sample_weight=w)
        out["sklearn_seconds"] = time.perf_counter() - t
        out["peak_rss_mb_after_sklearn"] = peak_rss_mb()
    if args.backend in ("gpu", "both"):
        import sklearn_metal_forest as smf
        t = time.perf_counter()
        models["gpu"] = smf.RandomForestRegressor(**params).fit(X, Y, sample_weight=w)
        out["gpu_seconds"] = time.perf_counter() - t
        st = models["gpu"].metal_stats_[0]
        out["gpu_busy_seconds"] = st.gpu_seconds
        out["gpu_prepare_seconds"] = st.prepare_seconds
        out["gpu_steps"] = st.steps
        out["gpu_batch_size"] = st.batch_size
        out["gpu_resynced_trees"] = st.resynced_trees
        out["peak_rss_mb_after_gpu"] = peak_rss_mb()
    if args.save:
        import pickle
        (model,) = models.values()
        with open(args.save, "wb") as fh:
            pickle.dump([e.tree_ for e in model.estimators_], fh)
    if args.compare and "gpu" in models:
        import pickle
        from compare import tree_differences
        with open(args.compare, "rb") as fh:
            ref = pickle.load(fh)
        diffs = [tree_differences(a, b.tree_) for a, b in zip(ref, models["gpu"].estimators_)]
        out["trees_bit_identical"] = sum(not d for d in diffs)
        out["trees_compared"] = len(diffs)
        out["first_difference"] = next((d for d in diffs if d), None)
    if len(models) == 2:
        from compare import tree_differences
        diffs = [tree_differences(a.tree_, b.tree_)
                 for a, b in zip(models["sklearn"].estimators_, models["gpu"].estimators_)]
        out["trees_bit_identical"] = sum(not d for d in diffs)
        out["first_difference"] = next((d for d in diffs if d), None)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
