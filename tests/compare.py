"""Bitwise comparison of fitted scikit-learn trees."""

import numpy as np

FIELDS = ["left_child", "right_child", "feature", "threshold", "impurity", "n_node_samples",
          "weighted_n_node_samples", "missing_go_to_left", "split_kind"]


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint64) if a.dtype == np.float64 else a


def tree_differences(a, b):
    """Return a list of human-readable differences between two sklearn Tree objects."""
    sa, sb = a.__getstate__(), b.__getstate__()
    out = []
    if sa["node_count"] != sb["node_count"]:
        out.append(f"node_count {sa['node_count']} != {sb['node_count']}")
    if sa["max_depth"] != sb["max_depth"]:
        out.append(f"max_depth {sa['max_depth']} != {sb['max_depth']}")
    m = min(sa["node_count"], sb["node_count"])
    for f in FIELDS:
        x, y = _bits(sa["nodes"][f][:m]), _bits(sb["nodes"][f][:m])
        bad = np.flatnonzero(x != y)
        if bad.size:
            i = bad[0]
            out.append(f"{f}: {bad.size} nodes differ, first node {i}: {sa['nodes'][f][i]!r} vs {sb['nodes'][f][i]!r}")
    va, vb = _bits(sa["values"][:m]), _bits(sb["values"][:m])
    bad = np.flatnonzero((va != vb).any(axis=(1, 2)))
    if bad.size:
        out.append(f"values: {bad.size} nodes differ, first node {bad[0]}")
    return out
