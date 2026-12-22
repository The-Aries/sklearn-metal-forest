"""Apple GPU engine: integer histograms of large nodes (CPU does the rest).

Arrays shared with the CPU backend live in Metal shared-storage buffers, so the
CPU (numba) and the GPU read and write the same memory without copies.
"""

from __future__ import annotations

import numpy as np

from . import _metal

GROUP = 12          # outputs per SIMD group (threadgroup memory: 256 * 14 * 8 bytes)
CHUNK = 16384       # samples per SIMD group


class MetalHistEngine:
    name = "metal"

    def __init__(self):
        if not _metal.available():
            raise RuntimeError("Metal is not available")
        self.dev = _metal.Device(["hist.metal"], {"HG": GROUP})
        self.release_all()

    def release_all(self):
        self._buffers = {}
        self._H = self._tasks = self._gtasks = self._qn = self._bn = self.binsT = None

    def array(self, shape, dtype):
        dtype = np.dtype(dtype)
        count = int(np.prod(shape))
        buf = self.dev.buffer(max(16, count * dtype.itemsize))
        arr = buf.view(dtype, count).reshape(shape)
        self._buffers[arr.__array_interface__["data"][0]] = buf
        return arr

    def release(self, arr):
        del self._buffers[arr.__array_interface__["data"][0]]

    def _buf(self, arr):
        return self._buffers[arr.__array_interface__["data"][0]]

    def _scratch(self, attr, nbytes):
        cur = getattr(self, attr)
        if cur is None or cur[1] < nbytes:
            cur = (self.dev.buffer(max(16, nbytes)), nbytes)
            setattr(self, attr, cur)
        return cur[0]

    def set_bins(self, bins):
        if self.binsT is not None:
            self.release(self.binsT)
        self.binsT = self.array((bins.shape[1], bins.shape[0]), np.uint8)
        self.binsT[...] = bins.T

    def start(self, bins, qy, w, idx, nt, ns, nc, feats):
        """Encode and commit the histograms of the given nodes; returns a handle."""
        m, C = feats.shape
        K = qy.shape[1]
        KW = K + 2
        groups = -(-K // GROUP)
        rows = []
        for h in range(m):
            for c in range(C):
                f = feats[h, c]
                if f < 0:
                    continue
                for s0 in range(0, int(nc[h]), CHUNK):
                    ln = min(CHUNK, int(nc[h]) - s0)
                    for g in range(groups):
                        rows.append((h, c, f, nt[h], ns[h] + s0, ln, g, 0))
        tasks_np = np.asarray(rows, dtype=np.int32).reshape(-1, 8)
        tbuf = self._scratch("_tasks", tasks_np.nbytes)
        tbuf.view(np.int32, tasks_np.size)[:] = tasks_np.ravel()
        hbytes = m * C * 256 * KW * 8
        hbuf = self._scratch("_H", hbytes)
        H = hbuf.view(np.int64, m * C * 256 * KW).reshape(m, C, 256, KW)
        H.fill(0)
        F, n = bins.shape
        NP = len(idx)
        g = [(int(ns[h]) + s0, min(4096, int(nc[h]) - s0), int(nt[h]), 0)
             for h in range(m) for s0 in range(0, int(nc[h]), 4096)]
        g_np = np.asarray(g, dtype=np.int32).ravel()
        gbuf = self._scratch("_gtasks", g_np.nbytes)
        gbuf.view(np.int32, g_np.size)[:] = g_np
        qnbuf = self._scratch("_qn", NP * K * 8)
        bnbuf = self._scratch("_bn", NP * F)
        params = _metal.pack("7I", n, K, KW, len(tasks_np), C, NP, F)
        batch = _metal.Batch(self.dev)
        batch.dispatch("gather", len(g) * 256,
                       [self._buf(self.binsT), self._buf(qy), self._buf(w), self._buf(idx), gbuf, qnbuf,
                        bnbuf], params, tg=256)
        batch.dispatch("hist_big", len(tasks_np) * 32,
                       [bnbuf, qnbuf, self._buf(w), self._buf(idx), tbuf, hbuf], params, tg=32)
        batch.commit()
        return batch, H

    def finish(self, handle):
        batch, H = handle
        return H, batch.wait()
