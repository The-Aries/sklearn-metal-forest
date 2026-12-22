"""CPU backend (numba). Integer sums; split scores in IEEE binary64 without
fused multiply-add (numba emits no contraction unless fastmath is enabled)."""

from __future__ import annotations

import time

import numba
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True, nogil=True)
def _node_stats(idx, w, qy, qyy, nt, ns, nc, S, Q, W):
    K = qy.shape[1]
    for j in prange(nt.shape[0]):
        t = nt[j]
        ws = np.int64(0)
        for p in range(ns[j], ns[j] + nc[j]):
            i = idx[p]
            wi = np.int64(w[t, i])
            ws += wi
            for k in range(K):
                S[j, k] += qy[i, k] * wi
                Q[j, k] += qyy[i, k] * wi
        W[j] = ws


@njit(cache=True, nogil=True, inline="always")
def _scan(hs, hw, hn, lo, hi, Sj, Wj, cnt, msl, mwl, sl):
    """SPEC: best bin of one feature from its histogram. Returns (found, P, bin, NL)."""
    K = Sj.shape[0]
    sl[:] = 0
    nl = np.int64(0)
    wl = np.int64(0)
    have = False
    best = 0.0
    bb = -1
    bnl = np.int64(0)
    for b in range(lo, hi + 1):
        if hn[b] == 0:
            continue
        nl += hn[b]
        wl += hw[b]
        for k in range(K):
            sl[k] += hs[b, k]
        nr = cnt - nl
        wr = Wj - wl
        if nl < msl or nr < msl or wl < mwl or wr < mwl:
            continue
        A = 0.0
        B = 0.0
        for k in range(K):
            s = np.float64(sl[k])
            A = A + s * s
            r = np.float64(Sj[k] - sl[k])
            B = B + r * r
        p_ = A / np.float64(wl) + B / np.float64(wr)
        if not have or p_ > best:
            have = True
            best = p_
            bb = b
            bnl = nl
    return have, best, bb, bnl


@njit(cache=True, nogil=True)
def _node_sample_major(binsT, idx, w, qy, t, start, cnt, Sj, Wj, fj, msl, mwl, found, P, bb, NL, j):
    """Large node: read each sample's targets once and update the histograms of
    all candidate features (they stay in cache), instead of re-reading the
    targets once per feature."""
    C = fj.shape[0]
    K = qy.shape[1]
    active = False
    for c in range(C):
        if fj[c] >= 0:
            active = True
    if not active:
        return
    H = np.zeros((C, 256, K), np.int64)
    HW = np.zeros((C, 256), np.int64)
    HN = np.zeros((C, 256), np.int64)
    q = np.empty(K, np.int64)
    for p in range(cnt):
        i = idx[start + p]
        wi = np.int64(w[t, i])
        for k in range(K):
            q[k] = qy[i, k] * wi
        row = binsT[i]
        for c in range(C):
            f = fj[c]
            if f < 0:
                continue
            b = row[f]
            HN[c, b] += 1
            HW[c, b] += wi
            for k in range(K):
                H[c, b, k] += q[k]
    sl = np.zeros(K, np.int64)
    for c in range(C):
        if fj[c] < 0:
            continue
        hn = HN[c]
        lo = 0
        while lo < 256 and hn[lo] == 0:
            lo += 1
        hi = 255
        while hi >= 0 and hn[hi] == 0:
            hi -= 1
        if lo >= hi:
            continue
        have, best, b_, nl_ = _scan(H[c], HW[c], hn, lo, hi, Sj, Wj, cnt, msl, mwl, sl)
        if have:
            found[j, c] = True
            P[j, c] = best
            bb[j, c] = b_
            NL[j, c] = nl_


@njit(parallel=True, cache=True, nogil=True)
def _best_splits(bins, binsT, idx, w, qy, nt, ns, nc, S, W, feats, msl, mwl, found, P, bb, NL, sm_min):
    m, C = feats.shape
    K = qy.shape[1]
    for j in prange(m):
        t = nt[j]
        cnt = nc[j]
        start = ns[j]
        if cnt >= sm_min:
            _node_sample_major(binsT, idx, w, qy, t, start, cnt, S[j], W[j], feats[j], msl[j], mwl[j],
                               found, P, bb, NL, j)
            continue
        # gather the node's weighted targets once: contiguous rows
        qn = np.empty((cnt, K), np.int64)
        wn = np.empty(cnt, np.int64)
        for p in range(cnt):
            i = idx[start + p]
            wi = np.int64(w[t, i])
            wn[p] = wi
            for k in range(K):
                qn[p, k] = qy[i, k] * wi
        bn = np.empty(cnt, np.uint8)
        hs = np.zeros((256, K), np.int64)
        hw = np.zeros(256, np.int64)
        hn = np.zeros(256, np.int64)
        sl = np.zeros(K, np.int64)
        for c in range(C):
            f = feats[j, c]
            if f < 0:
                continue
            lo = 255
            hi = 0
            for p in range(cnt):
                b = bins[f, idx[start + p]]
                bn[p] = b
                if b < lo:
                    lo = b
                if b > hi:
                    hi = b
            if lo == hi:
                continue  # constant in this node: no split
            for b in range(lo, hi + 1):
                hw[b] = 0
                hn[b] = 0
                for k in range(K):
                    hs[b, k] = 0
            for p in range(cnt):
                b = bn[p]
                hn[b] += 1
                hw[b] += wn[p]
                for k in range(K):
                    hs[b, k] += qn[p, k]
            have, best, b_, nl_ = _scan(hs, hw, hn, lo, hi, S[j], W[j], cnt, msl[j], mwl[j], sl)
            if have:
                found[j, c] = True
                P[j, c] = best
                bb[j, c] = b_
                NL[j, c] = nl_


@njit(parallel=True, cache=True, nogil=True)
def _best_from_hist(H, rows, S, W, nc, feats, msl, mwl, found, P, bb, NL):
    """Scan histograms built elsewhere (GPU). H[h, c, bin, 0:K | K=W | K+1=N]."""
    nh = rows.shape[0]
    C = feats.shape[1]
    K = S.shape[1]
    for h in prange(nh * C):
        hh = h // C
        c = h % C
        j = rows[hh]
        if feats[j, c] < 0:
            continue
        Hc = H[hh, c]
        hn = Hc[:, K + 1]
        lo = 0
        while lo < 256 and hn[lo] == 0:
            lo += 1
        hi = 255
        while hi >= 0 and hn[hi] == 0:
            hi -= 1
        if lo >= hi:
            continue
        sl = np.zeros(K, np.int64)
        have, best, b_, nl_ = _scan(Hc[:, :K], Hc[:, K], hn, lo, hi, S[j], W[j], nc[j], msl[j], mwl[j], sl)
        if have:
            found[j, c] = True
            P[j, c] = best
            bb[j, c] = b_
            NL[j, c] = nl_


@njit(parallel=True, cache=True, nogil=True)
def _partition(bins, idx, tmp, ns, nc, feat, thrbin):
    for j in prange(ns.shape[0]):
        f = feat[j]
        b = thrbin[j]
        s = ns[j]
        e = s + nc[j]
        o = s
        for p in range(s, e):
            if bins[f, idx[p]] <= b:
                tmp[o] = idx[p]
                o += 1
        for p in range(s, e):
            if bins[f, idx[p]] > b:
                tmp[o] = idx[p]
                o += 1
        for p in range(s, e):
            idx[p] = tmp[p]


class CpuBackend:
    """CPU backend; with ``engine`` (a GPU histogram engine) it becomes the hybrid
    backend: the GPU builds the histograms of nodes with at least ``big``
    samples while the CPU handles the small nodes, and the CPU then scans all
    histograms with the same code. Integer histograms are identical wherever
    they are built, so results do not depend on the split of work."""

    def __init__(self, threads: int | None = None, engine=None, big: int = 16384, sm_min: int = 2048):
        if threads:
            numba.set_num_threads(int(threads))
        self.engine = engine
        self.big = big
        self.sm_min = sm_min
        self.share = 0.3       # fraction of the large nodes' features given to the GPU
        self._rate_g = None    # samples x features per second, measured
        self._rate_c = None
        self.name = "cpu" if engine is None else f"{engine.name}+cpu"
        self.release()

    def release(self):
        """Drop the data of the last build, including the engine's device memory."""
        self.bins = self.binsT = self.qy = self.qyy = self.w = self.idx = self.tmp = None
        if self.engine is not None:
            self.engine.release_all()

    def _load(self, attr, src, dtype):
        """Replace array ``attr`` (engine-visible) by a copy of ``src``."""
        old = getattr(self, attr)
        setattr(self, attr, None)
        if old is not None and self.engine is not None:
            self.engine.release(old)
        del old
        arr = np.empty(src.shape, dtype) if self.engine is None else self.engine.array(src.shape, dtype)
        arr[...] = src
        setattr(self, attr, arr)

    def set_data(self, bins):
        self._load("bins", bins, np.uint8)
        self.binsT = np.ascontiguousarray(np.asarray(bins).T)  # sample-major copy (CPU)
        if self.engine is not None:
            self.engine.set_bins(bins)

    def set_targets(self, qy, qyy):
        self._load("qy", qy, np.int64)
        self.qyy = np.ascontiguousarray(qyy)  # CPU only

    def load_trees(self, tasks):
        self._load("w", np.stack([t.wq for t in tasks]), np.uint32)
        sizes = [len(t.idx) for t in tasks]
        offsets = list(np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64))
        self._load("idx", np.concatenate([t.idx for t in tasks]), np.int32)
        self.tmp = np.empty_like(np.asarray(self.idx))
        return offsets

    def node_stats(self, nt, ns, nc):
        m, K = len(nt), self.qy.shape[1]
        S = np.zeros((m, K), np.int64)
        Q = np.zeros((m, K), np.int64)
        W = np.zeros(m, np.int64)
        _node_stats(self.idx, self.w, self.qy, self.qyy, nt.astype(np.int64), ns.astype(np.int64),
                    nc.astype(np.int64), S, Q, W)
        return S, Q, W

    def best_splits(self, nt, ns, nc, S, W, feats, msl, mwl):
        m, C = feats.shape
        found = np.zeros((m, C), np.bool_)
        P = np.zeros((m, C))
        bb = np.zeros((m, C), np.int64)
        NL = np.zeros((m, C), np.int64)
        nt = nt.astype(np.int64)
        ns = ns.astype(np.int64)
        nc = nc.astype(np.int64)
        S = np.ascontiguousarray(S)
        W = np.ascontiguousarray(W)
        feats = np.ascontiguousarray(feats)
        msl = msl.astype(np.int64)
        mwl = mwl.astype(np.int64)
        big = np.flatnonzero(nc >= self.big) if self.engine is not None else np.empty(0, np.int64)
        feats_c = feats
        handle = None
        Cg = 0
        if len(big):
            # the GPU takes the first Cg candidate features of every large node;
            # Cg balances finishing times for this level's mix of node sizes
            if self._rate_g and self._rate_c:
                nb = float(nc[big].sum())
                ns_ = float(nc.sum()) - nb
                self.share = min(1.0, (nb + ns_) * self._rate_g / ((self._rate_g + self._rate_c) * nb))
            Cg = int(round(self.share * C))
            Cg = min(C, max(0, Cg))
        if Cg > 0:
            feats_g = feats[big].copy()
            feats_g[:, Cg:] = -1
            feats_c = feats.copy()
            feats_c[big, :Cg] = -1
            handle = self.engine.start(self.bins, self.qy, self.w, self.idx, nt[big], ns[big], nc[big],
                                       feats_g)
        t0 = time.perf_counter()
        _best_splits(self.bins, self.binsT, self.idx, self.w, self.qy, nt, ns, nc, S, W, feats_c, msl,
                     mwl, found, P, bb, NL, self.sm_min)
        t_cpu = time.perf_counter() - t0
        if handle is None and len(big) and t_cpu > 1e-3:
            r = C * float(nc.sum()) / t_cpu
            self._rate_c = r if self._rate_c is None else 0.5 * (self._rate_c + r)
        if handle is not None:
            H, t_gpu = self.engine.finish(handle)
            feats_gfull = np.full_like(feats, -1)
            feats_gfull[big] = feats_g
            _best_from_hist(H, big, S, W, nc, feats_gfull, msl, mwl, found, P, bb, NL)
            self._balance(Cg, C, nc, big, t_cpu, t_gpu)
        return found, P, bb, NL

    def _balance(self, Cg, C, nc, big, t_cpu, t_gpu):
        """Re-balance the GPU share from the measured throughputs (EMA)."""
        nb = float(nc[big].sum())
        work_g = Cg * nb
        work_c = (C - Cg) * nb + C * float(nc.sum() - nb)
        if t_gpu > 0 and work_g > 0:
            r = work_g / t_gpu
            self._rate_g = r if self._rate_g is None else 0.5 * (self._rate_g + r)
        if t_cpu > 1e-3 and work_c > 0:
            r = work_c / t_cpu
            self._rate_c = r if self._rate_c is None else 0.5 * (self._rate_c + r)

    def partition(self, nt, ns, nc, feat, thrbin):
        _partition(self.bins, self.idx, self.tmp, ns.astype(np.int64), nc.astype(np.int64),
                   feat.astype(np.int64), thrbin.astype(np.int64))
