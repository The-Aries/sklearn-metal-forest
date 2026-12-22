"""NVIDIA GPU engine (CuPy): integer histograms of large nodes.

Same contract as the Metal engine. The GPU has its own memory, so the
weighted targets and bins of the large nodes are gathered on the device into
compact arrays, in groups bounded by ``max_bytes``; histograms are built in
shared memory with 64-bit integer atomics and copied back to the host.
"""

from __future__ import annotations

import threading
import time

import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover
    cp = None

GROUP = 16      # outputs per block (shared memory: 256 * 18 * 8 = 36.9 KB)
CHUNK = 16384   # samples per block
THREADS = 256

_SOURCE = r"""
typedef unsigned long long u64;
#define HG @GROUP@
#define HW (HG + 2)

extern "C" __global__ void gather(const unsigned char *binsT, const long long *qy, const unsigned int *w,
                                  const int *idx, const long long *tasks, long long *qn, unsigned char *bn,
                                  int n, int K, int F, long long NC) {
    // task: [abs_start, compact_start, len, tree]
    const long long *tk = tasks + 4 * blockIdx.x;
    long long start = tk[0], cstart = tk[1], len = tk[2], t = tk[3];
    for (long long s = threadIdx.x; s < len; s += blockDim.x) {
        int i = idx[start + s];
        long long wi = (long long)w[t * n + i];
        const long long *src = qy + (long long)i * K;
        long long *dst = qn + (cstart + s) * K;
        for (int k = 0; k < K; ++k) dst[k] = src[k] * wi;
        const unsigned char *row = binsT + (long long)i * F;
        for (int f = 0; f < F; ++f) bn[(long long)f * NC + cstart + s] = row[f];
    }
}

extern "C" __global__ void hist_big(const unsigned char *bn, const long long *qn, const long long *tasks,
                                    u64 *H, int K, int KW, int C, long long NC) {
    // task: [h, c, f, compact_start, len, group]
    __shared__ u64 h[256 * HW];
    const long long *tk = tasks + 6 * blockIdx.x;
    int hh = (int)tk[0], c = (int)tk[1], f = (int)tk[2], grp = (int)tk[5];
    long long cstart = tk[3], len = tk[4];
    int k0 = grp * HG;
    int gk = min(HG, K - k0);
    for (int x = threadIdx.x; x < 256 * HW; x += blockDim.x) h[x] = 0ULL;
    __syncthreads();
    const unsigned char *bf = bn + (long long)f * NC + cstart;
    const long long *qs = qn + cstart * K + k0;
    for (long long s = threadIdx.x; s < len; s += blockDim.x) {
        int b = bf[s];
        const long long *q = qs + s * K;
        for (int k = 0; k < gk; ++k) atomicAdd(&h[b * HW + k], (u64)q[k]);
        if (grp == 0) atomicAdd(&h[b * HW + HG + 1], 1ULL);  /* count; weights: hist_weight */
    }
    __syncthreads();
    u64 *Hn = H + (((long long)hh * C + c) * 256) * KW;
    for (int x = threadIdx.x; x < 256 * HW; x += blockDim.x) {
        u64 v = h[x];
        if (v == 0ULL) continue;
        int b = x / HW, col = x % HW;
        int dst;
        if (col < gk) dst = k0 + col;
        else if (grp == 0 && col == HG) dst = K;
        else if (grp == 0 && col == HG + 1) dst = K + 1;
        else continue;
        atomicAdd(&Hn[(long long)b * KW + dst], v);
    }
}

extern "C" __global__ void hist_weight(const unsigned char *bn, const long long *wn, const long long *tasks,
                                       u64 *H, int K, int KW, int C, long long NC) {
    // weights per (node, feature, chunk); task: [h, c, f, compact_start, len, 0]
    __shared__ u64 h[256];
    const long long *tk = tasks + 6 * blockIdx.x;
    int hh = (int)tk[0], c = (int)tk[1], f = (int)tk[2];
    long long cstart = tk[3], len = tk[4];
    for (int x = threadIdx.x; x < 256; x += blockDim.x) h[x] = 0ULL;
    __syncthreads();
    const unsigned char *bf = bn + (long long)f * NC + cstart;
    for (long long s = threadIdx.x; s < len; s += blockDim.x) atomicAdd(&h[bf[s]], (u64)wn[cstart + s]);
    __syncthreads();
    u64 *Hn = H + (((long long)hh * C + c) * 256) * KW;
    for (int x = threadIdx.x; x < 256; x += blockDim.x)
        if (h[x]) atomicAdd(&Hn[(long long)x * KW + K], h[x]);
}
"""


def cuda_available() -> bool:
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # pragma: no cover
        return False


class CudaHistEngine:
    name = "cuda"

    def __init__(self, max_bytes: int | None = None):
        if not cuda_available():
            raise RuntimeError("CUDA is not available")
        mod = cp.RawModule(code=_SOURCE.replace("@GROUP@", str(GROUP)), options=("--fmad=false",))
        self.k_gather = mod.get_function("gather")
        self.k_hist = mod.get_function("hist_big")
        self.k_weight = mod.get_function("hist_weight")
        free, total = cp.cuda.runtime.memGetInfo()
        self.max_bytes = max_bytes or int(free * 0.5)
        self._dev = {}
        self.binsT_host = None

    def release(self, arr):
        for key in [k for k, (host, _) in self._dev.items() if host is arr]:
            del self._dev[key]

    def release_all(self):
        self._dev.clear()
        self.binsT_host = None
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    def array(self, shape, dtype):
        return np.empty(shape, dtype)

    def set_bins(self, bins):
        self.binsT_host = np.ascontiguousarray(np.asarray(bins).T)
        self._dev.pop("binsT", None)

    def _device(self, key, host):
        """Upload ``host`` once per object (bins, targets, weights)."""
        cur = self._dev.get(key)
        if cur is None or cur[0] is not host:
            cur = (host, cp.asarray(host))
            self._dev[key] = cur
        return cur[1]

    def start(self, bins, qy, w, idx, nt, ns, nc, feats):
        """Run on a worker thread so the CPU share proceeds concurrently."""
        box = {}
        idx_now = np.array(idx, copy=True)  # the CPU may not touch idx before finish, but be safe

        def run():
            try:
                box["out"] = self._run(bins, qy, w, idx_now, nt, ns, nc, feats)
            except BaseException as exc:  # pragma: no cover
                box["err"] = exc

        th = threading.Thread(target=run, daemon=True)
        th.start()
        return th, box

    def finish(self, handle):
        th, box = handle
        th.join()
        if "err" in box:
            raise box["err"]
        return box["out"]

    def _run(self, bins, qy, w, idx, nt, ns, nc, feats):
        t0 = time.perf_counter()
        m, C = feats.shape
        F, n = bins.shape
        K = qy.shape[1]
        KW = K + 2
        binsT = self._device("binsT", self.binsT_host)
        qy_d = self._device("qy", qy)
        w_d = self._device("w", w)
        idx_d = cp.asarray(idx)
        H = np.zeros((m, C, 256, KW), np.int64)
        per_pos = K * 8 + F + 8
        groups = -(-K // GROUP)
        order = np.arange(m)
        h0 = 0
        while h0 < m:
            # nodes of this group, bounded by memory
            h1, npos = h0, 0
            while h1 < m and (h1 == h0 or (npos + int(nc[h1])) * per_pos <= self.max_bytes):
                npos += int(nc[h1])
                h1 += 1
            sel = order[h0:h1]
            cst = np.concatenate(([0], np.cumsum(nc[sel])[:-1])).astype(np.int64)
            NC = int(npos)
            g = np.asarray([(int(ns[h]) + s0, int(cst[r]) + s0, min(4096, int(nc[h]) - s0), int(nt[h]))
                            for r, h in enumerate(sel) for s0 in range(0, int(nc[h]), 4096)], np.int64)
            qn = cp.empty((NC, K), cp.int64)
            bn = cp.empty((F, NC), cp.uint8)
            self.k_gather((len(g),), (THREADS,), (binsT, qy_d, w_d, idx_d, cp.asarray(g), qn, bn,
                                                  np.int32(n), np.int32(K), np.int32(F), np.int64(NC)))
            rows, wrows = [], []
            for r, h in enumerate(sel):
                for c in range(C):
                    f = feats[h, c]
                    if f < 0:
                        continue
                    for s0 in range(0, int(nc[h]), CHUNK):
                        ln = min(CHUNK, int(nc[h]) - s0)
                        wrows.append((r, c, f, int(cst[r]) + s0, ln, 0))
                        for gi in range(groups):
                            rows.append((r, c, f, int(cst[r]) + s0, ln, gi))
            Hd = cp.zeros((len(sel), C, 256, KW), cp.uint64)
            if rows:
                tk = cp.asarray(np.asarray(rows, np.int64))
                self.k_hist((len(rows),), (THREADS,), (bn, qn, tk, Hd, np.int32(K), np.int32(KW),
                                                       np.int32(C), np.int64(NC)))
                # weights of the gathered samples (same order as qn)
                wn_d = cp.empty(NC, cp.int64)
                for r, h in enumerate(sel):
                    a, ln = int(ns[h]), int(nc[h])
                    wn_d[int(cst[r]):int(cst[r]) + ln] = w_d[int(nt[h])][idx_d[a:a + ln]].astype(cp.int64)
                tw = cp.asarray(np.asarray(wrows, np.int64))
                self.k_weight((len(wrows),), (THREADS,), (bn, wn_d, tw, Hd, np.int32(K), np.int32(KW),
                                                          np.int32(C), np.int64(NC)))
            H[h0:h1] = Hd.get().view(np.int64)
            del qn, bn, Hd
            h0 = h1
        cp.cuda.Stream.null.synchronize()
        return H, time.perf_counter() - t0
