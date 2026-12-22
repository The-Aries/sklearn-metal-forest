"""Backends of the deterministic histogram forest.

A backend owns the device copies of the binned features, the fixed-point
targets, the per-tree weights and the per-tree sample index regions, and
implements three level operations:

* ``node_stats``   integer totals (S_k, Q_k, W) of each node,
* ``best_splits``  best bin per (node, candidate feature) following ``SPEC``,
* ``partition``    reorder each split node's samples, left child first.

All backends must return identical results; ``tests/test_hist.py`` checks it.
"""

from __future__ import annotations

import os

import numpy as np


class PythonBackend:
    """Slow, obviously-correct reference (Python ints and floats)."""

    name = "python"

    def release(self):
        self.bins = self.qy = self.qyy = self.w = self.idx = None

    def set_data(self, bins):
        self.bins = bins

    def set_targets(self, qy, qyy):
        self.qy, self.qyy = qy, qyy

    def load_trees(self, tasks):
        self.w = [t.wq.astype(np.int64) for t in tasks]
        offsets, parts, off = [], [], 0
        for t in tasks:
            offsets.append(off)
            parts.append(t.idx)
            off += len(t.idx)
        self.tree_of = np.repeat(np.arange(len(tasks)), [len(t.idx) for t in tasks])
        self.idx = np.concatenate(parts) if parts else np.empty(0, np.int32)
        return offsets

    def node_stats(self, nt, ns, nc):
        m, K = len(nt), self.qy.shape[1]
        S = np.zeros((m, K), np.int64)
        Q = np.zeros((m, K), np.int64)
        W = np.zeros(m, np.int64)
        for j in range(m):
            ii = self.idx[ns[j]:ns[j] + nc[j]]
            w = self.w[nt[j]][ii]
            W[j] = int(w.sum())
            S[j] = (self.qy[ii] * w[:, None]).sum(0)
            Q[j] = (self.qyy[ii] * w[:, None]).sum(0)
        return S, Q, W

    def best_splits(self, nt, ns, nc, S, W, feats, msl, mwl):
        m, C = feats.shape
        K = self.qy.shape[1]
        found = np.zeros((m, C), bool)
        P = np.zeros((m, C))
        bb = np.zeros((m, C), np.int64)
        NL = np.zeros((m, C), np.int64)
        for j in range(m):
            ii = self.idx[ns[j]:ns[j] + nc[j]]
            w = self.w[nt[j]][ii]
            q = self.qy[ii] * w[:, None]
            for c in range(C):
                f = feats[j, c]
                if f < 0:
                    continue
                b_of = self.bins[f, ii]
                hn = np.bincount(b_of, minlength=256)
                hw = np.zeros(256, np.int64)
                np.add.at(hw, b_of, w)
                hs = np.zeros((256, K), np.int64)
                np.add.at(hs, b_of, q)
                nl = wl = 0
                sl = [0] * K
                best = None
                for b in range(256):
                    if hn[b] == 0:
                        continue
                    nl += int(hn[b])
                    wl += int(hw[b])
                    sl = [a + int(v) for a, v in zip(sl, hs[b])]
                    nr, wr = int(nc[j]) - nl, int(W[j]) - wl
                    if nl < msl[j] or nr < msl[j] or wl < mwl[j] or wr < mwl[j]:
                        continue
                    A = 0.0
                    B = 0.0
                    for k in range(K):
                        s = float(sl[k])
                        A = A + s * s
                        r = float(int(S[j, k]) - sl[k])
                        B = B + r * r
                    p = A / float(wl) + B / float(wr)
                    if best is None or p > best:
                        best = p
                        found[j, c], P[j, c], bb[j, c], NL[j, c] = True, p, b, nl
        return found, P, bb, NL

    def partition(self, nt, ns, nc, feat, thrbin):
        for j in range(len(nt)):
            seg = self.idx[ns[j]:ns[j] + nc[j]]
            left = self.bins[feat[j], seg] <= thrbin[j]
            self.idx[ns[j]:ns[j] + nc[j]] = np.concatenate((seg[left], seg[~left]))


def make_backend(name: str = "auto", threads: int | None = None, **kw):
    if name == "python":
        return PythonBackend()
    from ._hist_cpu import CpuBackend
    # "auto" uses a discrete NVIDIA GPU when present, else the CPU. The Apple GPU
    # shares the CPU's memory bandwidth and is opt-in ("metal"): it helps on
    # recent chips when the CPU is busy, and is slower than the CPU on the M1.
    if name == "metal":
        from . import _metal
        if _metal.available():
            from ._hist_metal import MetalHistEngine
            return CpuBackend(threads=threads, engine=MetalHistEngine(), **kw)
        raise RuntimeError("Metal is not available")
    if name in ("auto", "cuda"):
        try:
            from ._hist_cuda import CudaHistEngine, cuda_available
            if cuda_available():
                return CpuBackend(threads=threads, engine=CudaHistEngine(), **kw)
        except ImportError:
            pass
        if name == "cuda":
            raise RuntimeError("CUDA (cupy) is not available")
    if name in ("auto", "cpu"):
        kw.pop("big", None)
        return CpuBackend(threads=threads, **kw)
    raise ValueError(f"unknown backend {name!r}")


def default_threads():
    return os.cpu_count() or 1
