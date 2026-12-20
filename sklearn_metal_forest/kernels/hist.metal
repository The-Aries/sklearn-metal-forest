// Integer histograms of large nodes for the deterministic histogram forest.
// One SIMD group builds the histogram of one (node, feature, sample chunk,
// output group) in threadgroup memory: lane k < HG owns output k0 + k, lanes
// HG and HG+1 own the weight and the sample count (first output group only),
// so no two lanes ever write the same word. The partial histogram is then
// added to the node's histogram with 64-bit integer atomics, built from two
// 32-bit atomics with an explicit carry. Integer addition is associative, so
// the result does not depend on scheduling.
#include <metal_stdlib>
using namespace metal;

#define HW (HG + 2)

struct HistParams { uint n, K, KW, ntask, C, NP, F; };

inline void atomic_add64(device atomic_uint *p, long v) {
    ulong u = ulong(v);
    uint lo = uint(u), hi = uint(u >> 32);
    uint old = atomic_fetch_add_explicit(p, lo, memory_order_relaxed);
    uint carry = (old + lo < old) ? 1u : 0u;
    uint add_hi = hi + carry;
    if (add_hi != 0u) atomic_fetch_add_explicit(p + 1, add_hi, memory_order_relaxed);
}

// Gather the samples of the large nodes into contiguous, node-ordered arrays:
// qn[p] = qy[idx[p]] * w (K values) and bn[f][p] = bins of idx[p].
// task: [start, len, tree, 0]
kernel void gather(device const uchar *binsT [[buffer(0)]],
                   device const long *qy [[buffer(1)]],
                   device const uint *w [[buffer(2)]],
                   device const int *idx [[buffer(3)]],
                   device const int *tasks [[buffer(4)]],
                   device long *qn [[buffer(5)]],
                   device uchar *bn [[buffer(6)]],
                   constant HistParams &P [[buffer(7)]],
                   uint g [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    device const int *tk = tasks + 4 * g;
    uint start = uint(tk[0]), len = uint(tk[1]), t = uint(tk[2]);
    for (uint s = tid; s < len; s += 256) {
        uint p = start + s;
        uint i = uint(idx[p]);
        long wi = long(w[ulong(t) * P.n + i]);
        device const long *src = qy + ulong(i) * P.K;
        device long *dst = qn + ulong(p) * P.K;
        for (uint k = 0; k < P.K; ++k) dst[k] = src[k] * wi;
        device const uchar *row = binsT + ulong(i) * P.F;
        for (uint f = 0; f < P.F; ++f) bn[ulong(f) * P.NP + p] = row[f];
    }
}

// Histogram of one (node, feature, chunk, output group) from the gathered
// arrays; samples are read sequentially. task: [h, c, f, tree, start, len, group, 0]
kernel void hist_big(device const uchar *bn [[buffer(0)]],
                     device const long *qn [[buffer(1)]],
                     device const uint *w [[buffer(2)]],
                     device const int *idx [[buffer(3)]],
                     device const int *tasks [[buffer(4)]],
                     device atomic_uint *H [[buffer(5)]],
                     constant HistParams &P [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup long h[256 * HW];
    device const int *tk = tasks + 8 * g;
    uint hh = uint(tk[0]), c = uint(tk[1]), f = uint(tk[2]), t = uint(tk[3]);
    uint start = uint(tk[4]), len = uint(tk[5]), grp = uint(tk[6]);
    uint k0 = grp * HG;
    uint gk = min(uint(HG), P.K - k0);
    for (uint x = lane; x < 256 * HW; x += 32) h[x] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar *bf = bn + ulong(f) * P.NP + start;
    device const long *qs = qn + ulong(start) * P.K + k0;
    device const int *is = idx + start;
    device const uint *wt = w + ulong(t) * P.n;
    // 32 bins (and weights) per coalesced load, broadcast by shuffles; target
    // loads issued 8 ahead of the threadgroup updates.
    for (uint s0 = 0; s0 < len; s0 += 32) {
        uint cntb = min(32u, len - s0);
        bool ok = lane < cntb;
        uint my_b = ok ? uint(bf[s0 + lane]) : 0u;
        uint my_w = (ok && grp == 0) ? wt[is[s0 + lane]] : 0u;
        for (uint u0 = 0; u0 < cntb; u0 += 8) {
            uint uc = min(8u, cntb - u0);
            uint bb[8], ww[8];
            long q[8];
            for (uint u = 0; u < 8; ++u) {
                ushort src = ushort(u0 + min(u, uc - 1));
                bb[u] = simd_shuffle(my_b, src);
                ww[u] = simd_shuffle(my_w, src);
            }
            if (lane < gk) {
                for (uint u = 0; u < 8; ++u) q[u] = qs[ulong(s0 + u0 + min(u, uc - 1)) * P.K + lane];
                for (uint u = 0; u < uc; ++u) h[bb[u] * HW + lane] += q[u];
            } else if (grp == 0 && lane == HG) {
                for (uint u = 0; u < uc; ++u) h[bb[u] * HW + HG] += long(ww[u]);
            } else if (grp == 0 && lane == HG + 1) {
                for (uint u = 0; u < uc; ++u) h[bb[u] * HW + HG + 1] += 1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint *Hn = H + 2 * ((ulong(hh) * P.C + c) * 256) * P.KW;
    for (uint x = lane; x < 256 * HW; x += 32) {
        long v = h[x];
        if (v == 0) continue;
        uint b = x / HW, col = x % HW;
        uint dst;
        if (col < gk) dst = k0 + col;
        else if (grp == 0 && col == HG) dst = P.K;
        else if (grp == 0 && col == HG + 1) dst = P.K + 1;
        else continue;
        atomic_add64(Hn + 2 * (ulong(b) * P.KW + dst), v);
    }
}
