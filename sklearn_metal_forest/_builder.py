"""Batched GPU tree builder that reproduces scikit-learn's DepthFirstTreeBuilder.

Trees are built in *speculative* mode by default: the impurity sums
(sq_sum_total and children_impurity's sq_sum_left) are long sequential binary64
chains that only affect the stored impurities and two rarely binding leaf
tests. They are taken off the critical path, computed afterwards from archived
node orders, and every speculative decision is verified. A tree whose
verification fails is rebuilt in synchronous mode, which evaluates those tests
in place exactly like scikit-learn.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from sklearn.tree._tree import NODE_DTYPE, TREE_LEAF, TREE_UNDEFINED

from . import _metal

# Field indices mirrored from kernels/forest.metal.
NI_N, ND_N = 32, 16
NI_ACTIVE, NI_START, NI_END, NI_PAR, NI_DEPTH, NI_FIRST, NI_NKNOWN, NI_SPLIT = range(8)
NI_NTOTAL, NI_NSEQ, NI_NVISIT, NI_FOUND, NI_BFEAT, NI_BPOS, NI_BPPREV, NI_MAXFEAT = range(8, 16)
NI_MAXDEPTH, NI_MSS, NI_MSL, NI_RAND = 18, 19, 20, 21
NI_SWNONE, NI_SPEC, NI_ARCOFF, NI_FULL, NI_AMBIG = 26, 27, 28, 30, 31
ND_WN, ND_SQ, ND_IMP, ND_MWL, ND_WNS, ND_WL = 0, 1, 2, 3, 4, 6
ND_IMPL, ND_IMPR, ND_IMPROVE, ND_THR = 8, 9, 10, 11
FT_N, SI_N, SI_DONE = 8, 8, 5
EPSILON = float(np.finfo(np.float64).eps)
NODE_FIELDS = ["left_child", "right_child", "feature", "threshold", "impurity", "n_node_samples",
               "weighted_n_node_samples", "missing_go_to_left", "split_kind"]


def _fma(a: float, b: float, c: float) -> float:
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    return float(Fraction(a) * Fraction(b) + Fraction(c))  # exact, then one rounding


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
    deferred_seconds: float = 0.0
    steps: int = 0
    batches: int = 0
    batch_size: int = 0
    nodes: int = 0
    resynced_trees: int = 0
    ambiguous_nodes: int = 0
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
    order_off: int   # archive offset of this node's initial sample order


def _bits(x: float) -> np.uint64:
    return np.float64(x).view(np.uint64)


class MetalTreeBuilder:
    def __init__(self, rows_per_chunk: int = 32768, deferred_rows: int = 4096,
                 max_batch: int | None = None, memory_fraction: float = 0.6,
                 speculative: bool = True, defines: dict | None = None):
        self.rows = int(rows_per_chunk)
        self.deferred_rows = int(deferred_rows)
        self.max_batch = max_batch
        self.memory_fraction = memory_fraction
        self.speculative = speculative
        self.dev = _metal.Device(["softfloat.metal", "forest.metal"],
                                 {"DISABLE_FILTER": 0, **(defines or {})})
        self.stats = BuildStats()
        self._key = None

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
        if K > 128:
            raise ValueError("at most 128 outputs are supported")
        dev = self.dev
        self._Xbuf = dev.buffer(4 * n * F)
        self._Xbuf.view(np.float32, n * F)[:] = np.asfortranarray(X).ravel(order="F")
        self._Ybuf = dev.buffer(8 * n * K)
        self._Ybuf.view(np.uint64, n * K)[:] = y.view(np.uint64).ravel()
        order = np.argsort(X, axis=0, kind="stable").T.astype(np.int32)  # (F, n)
        stats.prepare_seconds = time.perf_counter() - t0
        masks = [(np.ones(n, bool) if j.sample_weight is None else j.sample_weight != 0) for j in jobs]
        M = max(int(m.sum()) for m in masks)
        depth_cap = max(min(j.max_depth, 64) for j in jobs) + 2
        arc_cap = M * depth_cap
        per_tree = 4 * F * M * 3 + 4 * M + 8 * n + 4 * arc_cap + 64 * F + 16 * F * (K + 2)
        shared = 4 * n * F + 8 * n * K
        budget = int(dev.max_working_set * self.memory_fraction) - shared
        B = max(1, min(len(jobs), budget // per_tree))
        if self.max_batch:
            B = min(B, self.max_batch)
        stats.batch_size = B
        speculative = self.speculative and all(j.min_impurity_decrease == 0.0 for j in jobs)
        for s in range(0, len(jobs), B):
            idx = list(range(s, min(s + B, len(jobs))))
            failed = self._build_batch(n, F, K, M, arc_cap, order, [jobs[i] for i in idx],
                                       [masks[i] for i in idx], stats, speculative)
            stats.batches += 1
            if failed:
                redo = [idx[i] for i in failed]
                stats.resynced_trees += len(redo)
                self._build_batch(n, F, K, M, arc_cap, order, [jobs[i] for i in redo],
                                  [masks[i] for i in redo], stats, False)
                stats.batches += 1
        stats.wall_seconds = time.perf_counter() - t0
        self.stats = stats
        return stats

    # ------------------------------------------------------------------
    def _alloc(self, n, F, K, B, M, arc_cap):
        dev = self.dev
        key = (n, F, K, B, M, arc_cap)
        if self._key == key:
            return
        self._key = None
        self.bufs = None
        self.bufs = {
            "W": dev.buffer(8 * B * n),
            "L": dev.buffer(4 * 2 * B * F * M),
            "S": dev.buffer(4 * B * M),
            "NI": dev.buffer(4 * B * NI_N),
            "ND": dev.buffer(8 * B * ND_N),
            "SUM": dev.buffer(8 * B * 3 * K),
            "FT": dev.buffer(4 * B * FT_N * F),
            "SC": dev.buffer(8 * B * F * (K + 3)),
            "SI": dev.buffer(4 * B * F * SI_N),
            "V": dev.buffer(4 * B * F * M),
            "AB": dev.buffer(4 * B * K),
            "ARC": dev.buffer(4 * B * arc_cap),
        }
        self._key = key

    def _buffers(self):
        b = self.bufs
        return [self._Xbuf, self._Ybuf, b["W"], b["L"], b["S"], b["NI"], b["ND"], b["SUM"],
                b["FT"], b["SC"], b["SI"], b["V"], b["AB"], b["ARC"]]

    def _params(self, chunk, rows=None):
        n, F, K, B, M, arc_cap = self._key
        return _metal.pack("8I", n, F, K, B, M, chunk, rows or self.rows, arc_cap)

    def _build_batch(self, n, F, K, M, arc_cap, order, jobs, masks, stats, speculative):
        """Build one batch; return indices (within the batch) that failed verification."""
        B = len(jobs)
        self._alloc(n, F, K, B, M, arc_cap)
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
        ARC = b["ARC"].view(np.int32, B * arc_cap).reshape(B, arc_cap)
        NI[:] = 0
        ND[:] = 0
        FT[:] = 0
        stacks, nodes, values, depth_seen, arc_used, extra = [], [], [], [], [], []
        for t, (job, mask) in enumerate(zip(jobs, masks)):
            sw = np.ones(n) if job.sample_weight is None else np.asarray(job.sample_weight, np.float64)
            W[t] = sw.view(np.uint64)
            m = int(mask.sum())
            S[t, :m] = np.flatnonzero(mask)
            ARC[t, :m] = S[t, :m]
            L[0, t, :, :m] = order[mask[order]].reshape(F, m)
            FT[t, 0] = np.arange(F)
            NI[t, NI_MAXFEAT] = job.max_features
            NI[t, NI_MAXDEPTH] = min(job.max_depth, 2**31 - 1)
            NI[t, NI_MSS] = job.min_samples_split
            NI[t, NI_MSL] = job.min_samples_leaf
            NI[t, NI_RAND] = np.uint32(job.rand_r_state).view(np.int32)
            NI[t, NI_SWNONE] = 1 if job.sample_weight is None else 0
            NI[t, NI_SPEC] = 1 if speculative else 0
            ND[t, ND_MWL] = _bits(job.min_weight_leaf)
            # Splitter.init: sequential sum of all weights in index order
            ND[t, ND_WNS] = _bits(_total_weight(job, n))
            stacks.append([_Rec(0, m, 0, -1, False, math.inf, 0, 0, 0)])
            nodes.append([])
            values.append([])
            depth_seen.append(-1)
            arc_used.append(m)
            extra.append([])
        buffers = self._buffers()
        R = self.rows
        while any(stacks):
            recs = [st.pop() if st else None for st in stacks]
            max_m = 0
            for t, rec in enumerate(recs):
                if rec is None:
                    NI[t, NI_ACTIVE] = 0
                    continue
                m = rec.end - rec.start
                if speculative and arc_used[t] + m > arc_cap:
                    raise MemoryError("order archive exhausted")
                NI[t, NI_ACTIVE] = 1
                NI[t, NI_START], NI[t, NI_END] = rec.start, rec.end
                NI[t, NI_PAR], NI[t, NI_DEPTH] = rec.parity, rec.depth
                NI[t, NI_FIRST] = 1 if rec.parent == -1 else 0
                NI[t, NI_NKNOWN] = rec.n_constant
                NI[t, NI_ARCOFF] = arc_used[t]
                NI[t, NI_FULL] = 0
                NDf[t, ND_IMP] = rec.impurity
                max_m = max(max_m, m)
            nchunk = max(1, -(-max_m // R))
            scan_chunks = max(1, -(-3 * max_m // R))
            batch = _metal.Batch(self.dev)
            for c in range(nchunk):
                batch.dispatch("node_init", B * 32, buffers, self._params(c), tg=32)
            p0 = self._params(0)
            batch.dispatch("node_eval", B * 32, buffers, p0, tg=32)
            batch.dispatch("feat_stats", B * F, buffers, p0, tg=32)
            batch.dispatch("draw", B, buffers, p0, tg=32)
            batch.dispatch("chain_sort", B * F, buffers, p0, tg=32)
            for c in range(scan_chunks):
                batch.dispatch("scan", B * F * 32, buffers, self._params(c), tg=32)
            self._tail(batch, buffers, B, F, nchunk, p0)
            stats.gpu_seconds += batch.commit().wait()
            self._finish_scans(NI, SI, B, F, scan_chunks, nchunk, buffers, p0, stats)
            ambiguous = np.flatnonzero((NI[:, NI_ACTIVE] == 1) & (NI[:, NI_AMBIG] == 1))
            if ambiguous.size:
                # Some proxies of tied features were only known within a bound and
                # could not separate the winner: replay every tied order exactly.
                stats.ambiguous_nodes += int(ambiguous.size)
                saved = NI[:, NI_ACTIVE].copy()
                NI[:, NI_ACTIVE] = 0
                NI[ambiguous, NI_ACTIVE] = 1
                NI[ambiguous, NI_FULL] = 1
                NI[ambiguous, NI_AMBIG] = 0
                batch = _metal.Batch(self.dev)
                batch.dispatch("chain_sort", B * F, buffers, p0, tg=32)
                for c in range(scan_chunks):
                    batch.dispatch("scan", B * F * 32, buffers, self._params(c), tg=32)
                self._tail(batch, buffers, B, F, nchunk, p0)
                stats.gpu_seconds += batch.commit().wait()
                self._finish_scans(NI, SI, B, F, scan_chunks, nchunk, buffers, p0, stats)
                NI[:, NI_ACTIVE] = saved
            stats.steps += 1
            for t, rec in enumerate(recs):
                if rec is None:
                    continue
                n_node = rec.end - rec.start
                wn = float(NDf[t, ND_WN])
                is_leaf = NI[t, NI_SPLIT] == 0
                found = (not is_leaf) and NI[t, NI_FOUND] == 1
                if not is_leaf:
                    is_leaf = not found
                    if found and not speculative:
                        is_leaf = float(NDf[t, ND_IMPROVE]) + EPSILON < jobs[t].min_impurity_decrease
                impurity = float(NDf[t, ND_IMP])
                node_id = len(nodes[t])
                if rec.parent >= 0:
                    nodes[t][rec.parent][0 if rec.is_left else 1] = node_id
                pos = int(NI[t, NI_BPOS]) if found else rec.end
                if is_leaf:
                    nodes[t].append([TREE_LEAF, TREE_LEAF, TREE_UNDEFINED, float(TREE_UNDEFINED),
                                     impurity, n_node, wn, 0, -1])
                else:
                    n_left, n_right = pos - rec.start, rec.end - pos
                    nodes[t].append([0, 0, int(NI[t, NI_BFEAT]), float(NDf[t, ND_THR]),
                                     impurity, n_node, wn, 1 if n_left > n_right else 0, 0])
                values[t].append(SUM[t, 2 * K:3 * K].copy())
                depth_seen[t] = max(depth_seen[t], rec.depth)
                arc = 0
                if speculative:
                    info = {"st": SUM[t, :K].copy(), "wn": wn, "order": rec.order_off, "n": n_node,
                            "parent": rec.parent, "is_left": rec.is_left, "split": not is_leaf}
                    if found:
                        arc = arc_used[t]
                        info.update(sl=SUM[t, K:2 * K].copy(), wl=float(NDf[t, ND_WL]),
                                    nl=pos - rec.start, arc=arc)
                        arc_used[t] += n_node
                    extra[t].append(info)
                if not is_leaf:
                    n_const = int(NI[t, NI_NTOTAL])
                    child_par = 1 - rec.parity
                    stacks[t].append(_Rec(pos, rec.end, rec.depth + 1, node_id, False,
                                          float(NDf[t, ND_IMPR]), n_const, child_par, arc + (pos - rec.start)))
                    stacks[t].append(_Rec(rec.start, pos, rec.depth + 1, node_id, True,
                                          float(NDf[t, ND_IMPL]), n_const, child_par, arc))
        failed = []
        if speculative:
            failed = self._finish_speculative(jobs, nodes, extra, n, K, stats)
        for t, job in enumerate(jobs):
            if t in failed:
                continue
            arr = nodes[t]
            nd = np.zeros(len(arr), dtype=NODE_DTYPE)
            for name, col in zip(NODE_FIELDS, zip(*arr)):
                nd[name] = col
            vals = np.asarray(values[t], dtype=np.float64).reshape(len(arr), K, 1)
            job.tree.__setstate__({"max_depth": depth_seen[t], "node_count": len(arr),
                                   "nodes": nd, "values": vals})
            stats.nodes += len(arr)
        return failed

    def _finish_scans(self, NI, SI, B, F, scan_chunks, nchunk, buffers, p0, stats):
        """Run more scan chunks if any scan did not finish (rare), then redo the tail."""
        extra_c = scan_chunks
        while True:
            active = (NI[:, NI_ACTIVE] == 1) & (NI[:, NI_SPLIT] == 1)
            nv = NI[:, NI_NVISIT]
            if not any(active[t] and not SI[t, :nv[t], SI_DONE].all() for t in range(B)):
                return
            batch = _metal.Batch(self.dev)
            for c in range(extra_c, extra_c + scan_chunks):
                batch.dispatch("scan", B * F * 32, buffers, self._params(c), tg=32)
            extra_c += scan_chunks
            self._tail(batch, buffers, B, F, nchunk, p0)
            stats.gpu_seconds += batch.commit().wait()

    def _tail(self, batch, buffers, B, F, nchunk, p0):
        batch.dispatch("decide", B, buffers, p0, tg=32)
        batch.dispatch("partition", B, buffers, p0, tg=32)
        for c in range(nchunk):
            batch.dispatch("children_init", B * 32, buffers, self._params(c), tg=32)
        batch.dispatch("children_eval", B, buffers, p0, tg=32)
        batch.dispatch("split_lists", B * F, buffers, p0, tg=32)

    # ------------------------------------------------------------------
    def _finish_speculative(self, jobs, nodes, extra, n, K, stats):
        """Compute exact impurities from archived orders and verify decisions."""
        t0 = time.perf_counter()
        tasks, where = [], []
        for t, infos in enumerate(extra):
            swnone = 1 if jobs[t].sample_weight is None else 0
            for i, info in enumerate(infos):
                tasks.append((t, info["order"], info["n"], 0, swnone))
                where.append((t, i, 0))
                if "sl" in info:
                    tasks.append((t, info["arc"], info["nl"], 1, swnone))
                    where.append((t, i, 1))
        T = len(tasks)
        task_buf = self.dev.buffer(4 * 8 * T)
        tv = task_buf.view(np.int32, 8 * T).reshape(T, 8)
        tv[:] = 0
        tv[:, :5] = np.asarray(tasks, dtype=np.int32)
        acc_buf = self.dev.buffer(8 * T)
        arc_cap = self._key[5]
        Rd = self.deferred_rows
        chunks = -(-max(tk[2] for tk in tasks) // Rd)
        bufs = [self._Ybuf, self.bufs["W"], self.bufs["ARC"], task_buf, acc_buf]
        batch = None
        for c in range(chunks):
            if batch is None:
                batch = _metal.Batch(self.dev)
            batch.dispatch("deferred_sq", T, bufs, _metal.pack("8I", n, K, T, c, Rd, arc_cap, 0, 0), tg=64)
            if (c + 1) % 8 == 0:
                stats.gpu_seconds += batch.commit().wait()
                batch = None
        if batch is not None:
            stats.gpu_seconds += batch.commit().wait()
        acc = acc_buf.view(np.uint64, T).view(np.float64)
        sq = {key: float(v) for key, v in zip(where, acc)}
        failed = []
        Kf = float(K)
        for t, infos in enumerate(extra):
            mid = jobs[t].min_impurity_decrease
            wns = _total_weight(jobs[t], n)
            imp = [0.0] * len(infos)
            ok = True
            for i, info in enumerate(infos):  # parents precede children
                p = info["parent"]
                if p == -1:
                    wn = info["wn"]
                    v = sq[(t, i, 0)] / wn
                    for k in range(K):
                        mk = float(info["st"][k]) / wn
                        v = v - mk * mk
                    imp[i] = v / Kf
                else:
                    imp[i] = infos[p]["il"] if info["is_left"] else infos[p]["ir"]
                if info["split"] and not imp[i] > EPSILON:
                    ok = False
                    break
                if "sl" in info:
                    wn, wl = info["wn"], info["wl"]
                    wr = wn - wl
                    sql, sqt = sq[(t, i, 1)], sq[(t, i, 0)]
                    il = sql / wl
                    ir = (sqt - sql) / wr
                    for k in range(K):
                        slk = float(info["sl"][k])
                        srk = float(info["st"][k]) - slk
                        a, c = slk / wl, srk / wr
                        il = il - a * a
                        ir = ir - c * c
                    info["il"], info["ir"] = il / Kf, ir / Kf
                    improvement = (wn / wns) * _fma(-(wl / wn), info["il"],
                                                    _fma(-(wr / wn), info["ir"], imp[i]))
                    if info["split"] and improvement + EPSILON < mid:
                        ok = False
                        break
                nodes[t][i][4] = imp[i]
            if not ok:
                failed.append(t)
        stats.deferred_seconds += time.perf_counter() - t0
        return failed


def _total_weight(job, n):
    if job.sample_weight is None:
        return float(n)
    return float(np.cumsum(np.asarray(job.sample_weight, np.float64))[-1])
