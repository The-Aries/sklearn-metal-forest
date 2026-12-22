"""Deterministic histogram random forest with exact integer accumulation.

Every device (CPU on macOS or Linux, Apple GPU, NVIDIA GPU) produces the same
trees bit for bit. The design removes every source of floating-point
disagreement:

* Features are binned into at most 256 bins whose edges are chosen by
  selecting values from the sorted column, without arithmetic.
* Targets and weights are converted to 64-bit fixed-point integers once,
  on the host. All node and bin sums are integer sums, so the order of
  accumulation (threads, atomics, devices) cannot change them.
* The split score of a candidate is evaluated in binary64 by one fixed
  sequence of correctly rounded operations (see ``SPEC`` below), which every
  backend implements exactly (natively, or in software on the Apple GPU).
* Node values and impurities are computed on the host from the integer sums.

The result is a deterministic algorithm that differs from scikit-learn's
exact splitter (bins instead of all thresholds) but is reproducible
everywhere.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.tree._tree import NODE_DTYPE, TREE_LEAF, TREE_UNDEFINED

MAX_BINS = 256
EPSILON = float(np.finfo(np.float64).eps)
NO_SPLIT = -1

SPEC = """
For a node with totals (N, W, S_k) and a candidate bin b of feature f, with
left sums (NL, WL, SL_k) over bins <= b and right sums NR = N - NL,
WR = W - WL, SR_k = S_k - SL_k (all integers):
  valid  <=> bin b is non-empty in the node, NL >= msl, NR >= msl,
             WL >= mwl_q, WR >= mwl_q        (mwl_q >= 1)
  A = 0.0; for k in 0..K-1: s = double(SL_k); A = A + s*s
  B = 0.0; for k in 0..K-1: r = double(SR_k); B = B + r*r
  P = A / double(WL) + B / double(WR)
each operation rounded to nearest even, never fused. Within a feature the
first bin with the strictly largest P wins; across features the first
feature (in the given candidate order) with the strictly largest P wins.
"""


@dataclass
class HistStats:
    backend: str = ""
    wall_seconds: float = 0.0
    binning_seconds: float = 0.0
    trees: int = 0
    nodes: int = 0
    levels: int = 0
    seconds: dict = field(default_factory=dict)

    def add(self, key, seconds):
        self.seconds[key] = self.seconds.get(key, 0.0) + seconds


def make_bins(X: np.ndarray):
    """Bin every column into at most 256 bins.

    Returns ``bins`` (F, n) uint8, column-major, and the per-feature upper bin
    edges (float32). A sample is in bin b when edges[b-1] < x <= edges[b].
    Edges are values of the column picked by integer positions in the sorted
    column, so they are identical on every platform.
    """
    X = np.ascontiguousarray(X, dtype=np.float32) + np.float32(0.0)  # -0.0 -> +0.0
    n, F = X.shape
    bins = np.empty((F, n), dtype=np.uint8)
    edges = []
    for f in range(F):
        col = X[:, f]
        u = np.unique(col)
        if len(u) > MAX_BINS:
            s = np.sort(col)
            pos = (np.arange(1, MAX_BINS + 1, dtype=np.int64) * n) // MAX_BINS - 1
            u = np.unique(s[pos])  # pos[-1] = n - 1 keeps the maximum
        bins[f] = np.searchsorted(u, col, side="left")
        edges.append(u.astype(np.float32))
    return bins, edges


def _exponent(x: float) -> int:
    """e such that 0 < x < 2**e (x > 0)."""
    return math.frexp(x)[1]


def quantize_weights(w: np.ndarray):
    """Integer weights (uint32) and their binary scale sw (weight = wq * 2**-sw)."""
    w = np.asarray(w, dtype=np.float64)
    total = math.fsum(w)
    if np.all(w == np.floor(w)) and total < 2.0 ** 31:
        return w.astype(np.uint32), 0
    sw = 30 - _exponent(total)
    wq = np.rint(np.ldexp(w, sw))
    return wq.astype(np.uint32), sw


def target_scales(y_absmax: float, y2_max: float, wsum: int):
    sy = 62 - _exponent(y_absmax * float(wsum)) if y_absmax > 0 else 0
    syy = 62 - _exponent(y2_max * float(wsum)) if y2_max > 0 else 0
    return sy, syy


@dataclass
class TreeTask:
    job: object               # TreeJob (tree, sample_weight, limits, rand_r_state)
    wq: np.ndarray            # uint32 (n,)
    sw: int
    sy: int
    syy: int
    idx: np.ndarray           # int32 participating samples
    mwl_q: int


def prepare_task(job, n: int, y_absmax: float, y2_max: float) -> TreeTask:
    w = np.ones(n) if job.sample_weight is None else job.sample_weight
    wq, sw = quantize_weights(w)
    idx = np.flatnonzero(np.asarray(w) > 0).astype(np.int32)
    wsum = int(wq.sum(dtype=np.uint64))
    sy, syy = target_scales(y_absmax, y2_max, wsum)
    mwl_q = max(1, math.ceil(math.ldexp(job.min_weight_leaf, sw))) if job.min_weight_leaf > 0 else 1
    return TreeTask(job, wq, sw, sy, syy, idx, mwl_q)


def node_outputs(S, Q, W, sy, syy, sw):
    """Values (m, K) and impurities (m,) from integer sums, fixed operation order."""
    Wr = np.ldexp(W.astype(np.float64), -sw)
    m, K = S.shape
    values = np.empty((m, K))
    imp = np.zeros(m)
    for k in range(K):
        # S = sum(y * 2**sy * w * 2**sw): undo both scales
        mean = np.ldexp(S[:, k].astype(np.float64), -(sy + sw)) / Wr
        values[:, k] = mean
        imp = imp + (np.ldexp(Q[:, k].astype(np.float64), -(syy + sw)) / Wr - mean * mean)
    return values, imp / K, Wr


def choose_features(rng, F, max_features):
    if max_features >= F:
        return np.arange(F, dtype=np.int32)
    return rng.choice(F, max_features, replace=False).astype(np.int32)


def build_batch(backend, tasks: list[TreeTask], edges, stats: HistStats):
    """Grow all trees of one batch level by level on ``backend``."""
    T = len(tasks)
    F = len(edges)
    rngs = [np.random.RandomState(t.job.rand_r_state) for t in tasks]
    offsets = backend.load_trees(tasks)  # start of each tree's region in the index buffer
    # current level
    nt = np.arange(T, dtype=np.int32)
    ns = np.asarray(offsets, dtype=np.int64)
    nc = np.asarray([len(t.idx) for t in tasks], dtype=np.int64)
    depth = 0
    parent = np.full(T, -1, dtype=np.int64)
    is_left = np.zeros(T, dtype=bool)
    nodes = [[] for _ in range(T)]
    values = [[] for _ in range(T)]
    max_depth_seen = [0] * T
    while len(nt):
        t0 = time.perf_counter()
        S, Q, W = backend.node_stats(nt, ns, nc)
        stats.add("node_stats", time.perf_counter() - t0)
        m = len(nt)
        ids = np.empty(m, dtype=np.int64)
        leaf = np.zeros(m, dtype=bool)
        imp_all = np.empty(m)
        for t in range(T):
            sel = np.flatnonzero(nt == t)
            if not len(sel):
                continue
            task = tasks[t]
            job = task.job
            vals, imp, Wr = node_outputs(S[sel], Q[sel], W[sel], task.sy, task.syy, task.sw)
            imp_all[sel] = imp
            n_here = nc[sel]
            lf = ((depth >= job.max_depth) | (n_here < job.min_samples_split) |
                  (n_here < 2 * job.min_samples_leaf) | (Wr < 2 * job.min_weight_leaf) |
                  (imp <= EPSILON))
            leaf[sel] = lf
            max_depth_seen[t] = max(max_depth_seen[t], depth)
            for j, i in enumerate(sel):
                nid = len(nodes[t])
                ids[i] = nid
                if parent[i] >= 0:
                    nodes[t][parent[i]][0 if is_left[i] else 1] = nid
                nodes[t].append([TREE_LEAF, TREE_LEAF, TREE_UNDEFINED, float(TREE_UNDEFINED),
                                 float(imp[j]), int(n_here[j]), float(Wr[j])])
                values[t].append(vals[j])
        split = np.flatnonzero(~leaf)
        if not len(split):
            break
        feats = np.full((len(split), max(tasks[t].job.max_features for t in range(T))), -1, np.int32)
        for r, i in enumerate(split):
            fs = choose_features(rngs[nt[i]], F, tasks[nt[i]].job.max_features)
            feats[r, :len(fs)] = fs
        msl = np.asarray([tasks[nt[i]].job.min_samples_leaf for i in split], dtype=np.int64)
        mwl = np.asarray([tasks[nt[i]].mwl_q for i in split], dtype=np.int64)
        t0 = time.perf_counter()
        found, P, bb, NL = backend.best_splits(nt[split], ns[split], nc[split], S[split], W[split],
                                               feats, msl, mwl)
        stats.add("best_splits", time.perf_counter() - t0)
        # choose the feature: first strictly largest P in candidate order
        Pm = np.where(found, P, -np.inf)
        best_c = np.full(len(split), -1, dtype=np.int64)
        best_p = np.full(len(split), -np.inf)
        for c in range(feats.shape[1]):
            better = found[:, c] & ((best_c < 0) | (Pm[:, c] > best_p))
            best_c[better] = c
            best_p[better] = Pm[better, c]
        ok = best_c >= 0
        sp = split[ok]
        rows = np.flatnonzero(ok)
        bf = feats[rows, best_c[ok]]
        bbin = bb[rows, best_c[ok]]
        bnl = NL[rows, best_c[ok]]
        t0 = time.perf_counter()
        backend.partition(nt[sp], ns[sp], nc[sp], bf, bbin)
        stats.add("partition", time.perf_counter() - t0)
        for i, f, b in zip(sp, bf, bbin):
            rec = nodes[nt[i]][ids[i]]
            rec[2] = int(f)
            rec[3] = float(edges[f][b])
        # children: left then right
        k = len(sp)
        nt2 = np.repeat(nt[sp], 2)
        ns2 = np.empty(2 * k, dtype=np.int64)
        nc2 = np.empty(2 * k, dtype=np.int64)
        ns2[0::2] = ns[sp]
        nc2[0::2] = bnl
        ns2[1::2] = ns[sp] + bnl
        nc2[1::2] = nc[sp] - bnl
        parent = np.repeat(ids[sp], 2)
        is_left = np.tile([True, False], k)
        nt, ns, nc = nt2, ns2, nc2
        depth += 1
        stats.levels += 1
    for t, task in enumerate(tasks):
        arr = nodes[t]
        nd = np.zeros(len(arr), dtype=NODE_DTYPE)
        nd["left_child"] = [r[0] for r in arr]
        nd["right_child"] = [r[1] for r in arr]
        nd["feature"] = [r[2] for r in arr]
        nd["threshold"] = [r[3] for r in arr]
        nd["impurity"] = [r[4] for r in arr]
        nd["n_node_samples"] = [r[5] for r in arr]
        nd["weighted_n_node_samples"] = [r[6] for r in arr]
        nd["missing_go_to_left"] = 0
        nd["split_kind"] = [-1 if r[0] == TREE_LEAF else 0 for r in arr]
        vals = np.asarray(values[t], dtype=np.float64)[:, :, None]
        task.job.tree.__setstate__({"max_depth": max_depth_seen[t], "node_count": len(arr),
                                    "nodes": nd, "values": vals})
        stats.nodes += len(arr)
    stats.trees += T


class HistForestBuilder:
    """Build captured scikit-learn trees with the deterministic histogram algorithm."""

    def __init__(self, backend: str = "auto", max_batch: int = 16, threads: int | None = None,
                 big: int | None = None, sm_min: int | None = None):
        self.backend_name = backend
        self.max_batch = max_batch
        self.threads = threads
        self.big = big
        self.sm_min = sm_min
        self._backend = None
        self._bins = None  # (X, bins, edges) of the last input, reused by warm-start refits

    def _get_backend(self):
        if self._backend is None:
            from ._hist_backends import make_backend
            kw = {k: v for k, v in (("big", self.big), ("sm_min", self.sm_min)) if v is not None}
            self._backend = make_backend(self.backend_name, threads=self.threads, **kw)
        return self._backend

    def build(self, X, y, jobs) -> HistStats:
        t_all = time.perf_counter()
        backend = self._get_backend()
        stats = HistStats(backend=backend.name)
        t0 = time.perf_counter()
        if self._bins is not None and self._bins[0] is X:
            bins, edges = self._bins[1], self._bins[2]   # the reference keeps X alive, so `is` is safe
        else:
            bins, edges = make_bins(X)
            self._bins = (X, bins, edges)
        stats.binning_seconds = time.perf_counter() - t0
        y = np.ascontiguousarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        n = len(y)
        y_absmax = float(np.max(np.abs(y))) if y.size else 0.0
        y2 = y * y
        y2_max = float(np.max(y2)) if y.size else 0.0
        tasks = [prepare_task(job, n, y_absmax, y2_max) for job in jobs]
        groups = {}
        for task in tasks:
            groups.setdefault((task.sy, task.syy), []).append(task)
        try:
            backend.set_data(bins)
            for (sy, syy), group in groups.items():
                qy = np.rint(np.ldexp(y, sy)).astype(np.int64)
                qyy = np.rint(np.ldexp(y2, syy)).astype(np.int64)
                backend.set_targets(qy, qyy)
                for i in range(0, len(group), self.max_batch):
                    build_batch(backend, group[i:i + self.max_batch], edges, stats)
        finally:
            backend.release()  # builders are cached; an idle one must not hold the data
        stats.wall_seconds = time.perf_counter() - t_all
        return stats
