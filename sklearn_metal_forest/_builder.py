"""Batched GPU tree builder that reproduces scikit-learn's DepthFirstTreeBuilder."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.tree._tree import NODE_DTYPE, TREE_LEAF, TREE_UNDEFINED

from . import _metal

# Field indices mirrored from kernels/forest.metal.
NI_N, ND_N = 32, 16
NI_ACTIVE, NI_START, NI_END, NI_PAR, NI_DEPTH, NI_FIRST, NI_NKNOWN, NI_SPLIT = range(8)
NI_NTOTAL, NI_NSEQ, NI_NVISIT, NI_FOUND, NI_BFEAT, NI_BPOS, NI_BPPREV, NI_MAXFEAT = range(8, 16)
NI_MAXDEPTH, NI_MSS, NI_MSL, NI_RAND = 18, 19, 20, 21
ND_WN, ND_SQ, ND_IMP, ND_MWL, ND_WNS = 0, 1, 2, 3, 4
ND_IMPL, ND_IMPR, ND_IMPROVE, ND_THR = 8, 9, 10, 11
FT_N, SI_N, SI_DONE = 8, 8, 5
EPSILON = float(np.finfo(np.float64).eps)


@dataclass
class TreeJob:
    """Everything scikit-learn's builder would receive for one tree."""

    tree: object                   # sklearn.tree._tree.Tree to fill
    sample_weight: np.ndarray | None
    max_features: int
    min_samples_split: int
    min_samples_leaf: int
    min_weight_leaf: float
    max_depth: int
    min_impurity_decrease: float
    rand_r_state: int


@dataclass
class BuildStats:
    gpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    prepare_seconds: float = 0.0
    steps: int = 0
    batches: int = 0
    batch_size: int = 0
    nodes: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class _Rec:
    start: int
    end: int
    depth: int
    parent: int
    is_left: bool
    impurity: float
    n_constant: int
    parity: int


def _bits(x: float) -> np.uint64:
    return np.float64(x).view(np.uint64)


class MetalTreeBuilder:
    def __init__(self, rows_per_chunk: int = 32768, chunks_per_command_buffer: int = 4,
                 max_batch: int | None = None, memory_fraction: float = 0.6,
                 defines: dict | None = None):
        self.rows = int(rows_per_chunk)
        self.chunks_per_cb = int(chunks_per_command_buffer)
        self.max_batch = max_batch
        self.memory_fraction = memory_fraction
        self.dev = _metal.Device(["softfloat.metal", "forest.metal"], {"DISABLE_FILTER": 0, **(defines or {})})
        self.stats = BuildStats()

    # ------------------------------------------------------------------
    def build(self, X: np.ndarray, y: np.ndarray, jobs: list[TreeJob]) -> BuildStats:
        t0 = time.perf_counter()
        stats = BuildStats()
        X = np.asarray(X, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        n, F = X.shape
        K = y.shape[1]
        dev = self.dev
        self._Xbuf = dev.buffer(4 * n * F)
        self._Xbuf.view(np.float32, n * F)[:] = np.asfortranarray(X).ravel(order="F")
        self._Ybuf = dev.buffer(8 * n * K)
        self._Ybuf.view(np.uint64, n * K)[:] = y.view(np.uint64).ravel()
        order = np.argsort(X, axis=0, kind="stable").T.astype(np.int32)  # (F, n)
        stats.prepare_seconds = time.perf_counter() - t0
        masks = [(np.ones(n, bool) if j.sample_weight is None else j.sample_weight != 0) for j in jobs]
        M = max(int(m.sum()) for m in masks)
        per_tree = 4 * F * M * 3 + 4 * M + 8 * n + 64 * F + 16 * F * (K + 2)
        shared = 4 * n * F + 8 * n * K
        budget = int(dev.max_working_set * self.memory_fraction) - shared
        B = max(1, min(len(jobs), budget // per_tree))
        if self.max_batch:
            B = min(B, self.max_batch)
        stats.batch_size = B
        for s in range(0, len(jobs), B):
            self._build_batch(n, F, K, M, order, jobs[s:s + B], masks[s:s + B], stats)
            stats.batches += 1
        stats.wall_seconds = time.perf_counter() - t0
        self.stats = stats
        return stats

    # ------------------------------------------------------------------
    def _alloc(self, n, F, K, B, M):
        dev = self.dev
        key = (n, F, K, B, M)
        if getattr(self, "_key", None) == key:
            return
        self._key = key
        self.bufs = {
            "W": dev.buffer(8 * B * n),
            "L": dev.buffer(4 * 2 * B * F * M),
            "S": dev.buffer(4 * B * M),
            "NI": dev.buffer(4 * B * NI_N),
            "ND": dev.buffer(8 * B * ND_N),
            "SUM": dev.buffer(8 * B * 3 * K),
            "FT": dev.buffer(4 * B * FT_N * F),
            "SC": dev.buffer(8 * B * F * (K + 2)),
            "SI": dev.buffer(4 * B * F * SI_N),
            "V": dev.buffer(4 * B * F * M),
            "AB": dev.buffer(4 * B * K),
        }

    def _buffers(self):
        b = self.bufs
        return [self._Xbuf, self._Ybuf, b["W"], b["L"], b["S"], b["NI"], b["ND"], b["SUM"],
                b["FT"], b["SC"], b["SI"], b["V"], b["AB"]]

    def _build_batch(self, n, F, K, M, order, jobs, masks, stats):
        B = len(jobs)
        self._alloc(n, F, K, B, M)
        b = self.bufs
        W = b["W"].view(np.uint64, B * n).reshape(B, n)
        L = b["L"].view(np.int32, 2 * B * F * M).reshape(2, B, F, M)
        S = b["S"].view(np.int32, B * M).reshape(B, M)
        NI = b["NI"].view(np.int32, B * NI_N).reshape(B, NI_N)
        ND = b["ND"].view(np.uint64, B * ND_N).reshape(B, ND_N)
        NDf = ND.view(np.float64)
        SUM = b["SUM"].view(np.uint64, B * 3 * K).reshape(B, 3 * K).view(np.float64)
        FT = b["FT"].view(np.int32, B * FT_N * F).reshape(B, FT_N, F)
        SI = b["SI"].view(np.int32, B * F * SI_N).reshape(B, F, SI_N)
        NI[:] = 0
        ND[:] = 0
        FT[:] = 0
        stacks, nodes, values, depth_seen = [], [], [], []
        for t, (job, mask) in enumerate(zip(jobs, masks)):
            sw = np.ones(n) if job.sample_weight is None else np.asarray(job.sample_weight, np.float64)
            W[t] = sw.view(np.uint64)
            m = int(mask.sum())
            S[t, :m] = np.flatnonzero(mask)
            L[0, t, :, :m] = order[mask[order]].reshape(F, m)
            FT[t, 0] = np.arange(F)
            NI[t, NI_MAXFEAT] = job.max_features
            NI[t, NI_MAXDEPTH] = min(job.max_depth, 2**31 - 1)
            NI[t, NI_MSS] = job.min_samples_split
            NI[t, NI_MSL] = job.min_samples_leaf
            NI[t, 26] = 1 if job.sample_weight is None else 0  # NI_SWNONE
            NI[t, NI_RAND] = np.uint32(job.rand_r_state).view(np.int32)
            ND[t, ND_MWL] = _bits(job.min_weight_leaf)
            # Splitter.init: sequential sum of all weights in index order
            wns = float(np.cumsum(sw)[-1]) if job.sample_weight is not None else float(n)
            ND[t, ND_WNS] = _bits(wns)
            stacks.append([_Rec(0, m, 0, -1, False, math.inf, 0, 0)])
            nodes.append([])
            values.append([])
            depth_seen.append(-1)
        buffers = self._buffers()
        R = self.rows
        while any(stacks):
            recs = [st.pop() if st else None for st in stacks]
            max_m = 0
            for t, rec in enumerate(recs):
                if rec is None:
                    NI[t, NI_ACTIVE] = 0
                    continue
                NI[t, NI_ACTIVE] = 1
                NI[t, NI_START], NI[t, NI_END] = rec.start, rec.end
                NI[t, NI_PAR], NI[t, NI_DEPTH] = rec.parity, rec.depth
                NI[t, NI_FIRST] = 1 if rec.parent == -1 else 0
                NI[t, NI_NKNOWN] = rec.n_constant
                NDf[t, ND_IMP] = rec.impurity
                max_m = max(max_m, rec.end - rec.start)
            nchunk = max(1, -(-max_m // R))
            cbs = []
            cbs += self._chunked("node_init", B * (K + 2), nchunk, n, F, K, B, M, buffers)
            last = _metal.Batch(self.dev)
            p0 = self._params(n, F, K, B, M, 0)
            last.dispatch("node_eval", B, buffers, p0)
            last.dispatch("feat_stats", B * F, buffers, p0)
            last.dispatch("draw", B, buffers, p0)
            last.dispatch("chain_sort", B * F, buffers, p0, tg=32)
            cbs.append(last.commit())
            scan_chunks = max(1, -(-2 * max_m // R))
            cbs += self._chunked("scan", B * F, scan_chunks, n, F, K, B, M, buffers)
            stats.gpu_seconds += sum(cb.wait() for cb in cbs)
            extra = scan_chunks
            while True:
                active = (NI[:, NI_ACTIVE] == 1) & (NI[:, NI_SPLIT] == 1)
                nv = NI[:, NI_NVISIT]
                pending = any(active[t] and not SI[t, :nv[t], SI_DONE].all() for t in range(B))
                if not pending:
                    break
                cbs = self._chunked("scan", B * F, scan_chunks, n, F, K, B, M, buffers, first=extra)
                extra += scan_chunks
                stats.gpu_seconds += sum(cb.wait() for cb in cbs)
            cbs = []
            mid = _metal.Batch(self.dev)
            mid.dispatch("decide", B, buffers, p0)
            mid.dispatch("partition", B, buffers, p0)
            cbs.append(mid.commit())
            cbs += self._chunked("children_init", B * (K + 2), nchunk, n, F, K, B, M, buffers)
            end_b = _metal.Batch(self.dev)
            end_b.dispatch("children_eval", B, buffers, p0)
            end_b.dispatch("split_lists", B * F, buffers, p0, tg=32)
            cbs.append(end_b.commit())
            stats.gpu_seconds += sum(cb.wait() for cb in cbs)
            stats.steps += 1
            for t, rec in enumerate(recs):
                if rec is None:
                    continue
                n_node = rec.end - rec.start
                wn = float(NDf[t, ND_WN])
                impurity = float(NDf[t, ND_IMP])
                is_leaf = NI[t, NI_SPLIT] == 0
                if not is_leaf:
                    found = NI[t, NI_FOUND] == 1
                    is_leaf = (not found) or (float(NDf[t, ND_IMPROVE]) + EPSILON < jobs[t].min_impurity_decrease)
                node_id = len(nodes[t])
                if rec.parent >= 0:
                    nodes[t][rec.parent][0 if rec.is_left else 1] = node_id
                if is_leaf:
                    nodes[t].append([TREE_LEAF, TREE_LEAF, TREE_UNDEFINED, float(TREE_UNDEFINED),
                                     impurity, n_node, wn, 0, -1])
                else:
                    pos = int(NI[t, NI_BPOS])
                    n_left, n_right = pos - rec.start, rec.end - pos
                    nodes[t].append([0, 0, int(NI[t, NI_BFEAT]), float(NDf[t, ND_THR]),
                                     impurity, n_node, wn, 1 if n_left > n_right else 0, 0])
                values[t].append(SUM[t, 2 * K:3 * K].copy())
                depth_seen[t] = max(depth_seen[t], rec.depth)
                if not is_leaf:
                    n_const = int(NI[t, NI_NTOTAL])
                    child_par = 1 - rec.parity
                    stacks[t].append(_Rec(pos, rec.end, rec.depth + 1, node_id, False,
                                          float(NDf[t, ND_IMPR]), n_const, child_par))
                    stacks[t].append(_Rec(rec.start, pos, rec.depth + 1, node_id, True,
                                          float(NDf[t, ND_IMPL]), n_const, child_par))
        for t, job in enumerate(jobs):
            nd = np.zeros(len(nodes[t]), dtype=NODE_DTYPE)
            arr = nodes[t]
            nd["left_child"] = [r[0] for r in arr]
            nd["right_child"] = [r[1] for r in arr]
            nd["feature"] = [r[2] for r in arr]
            nd["threshold"] = [r[3] for r in arr]
            nd["impurity"] = [r[4] for r in arr]
            nd["n_node_samples"] = [r[5] for r in arr]
            nd["weighted_n_node_samples"] = [r[6] for r in arr]
            nd["missing_go_to_left"] = [r[7] for r in arr]
            nd["split_kind"] = [r[8] for r in arr]
            vals = np.asarray(values[t], dtype=np.float64).reshape(len(arr), K, 1)
            job.tree.__setstate__({"max_depth": depth_seen[t], "node_count": len(arr),
                                   "nodes": nd, "values": vals})
            stats.nodes += len(arr)

    def _params(self, n, F, K, B, M, chunk):
        return _metal.pack("8I", n, F, K, B, M, chunk, self.rows, 0)

    def _chunked(self, name, threads, nchunk, n, F, K, B, M, buffers, first=0):
        cbs = []
        batch = None
        for c in range(first, first + nchunk):
            if batch is None:
                batch = _metal.Batch(self.dev)
            batch.dispatch(name, threads, buffers, self._params(n, F, K, B, M, c), tg=32)
            if (c - first + 1) % self.chunks_per_cb == 0:
                cbs.append(batch.commit())
                batch = None
        if batch is not None:
            cbs.append(batch.commit())
        return cbs
