// Depth-first tree building, replicating scikit-learn 1.10's DepthFirstTreeBuilder,
// BestSplitter, DensePartitioner and MSE criterion operation by operation.
//
// One batch holds B trees. In each step every active tree processes exactly one
// node (the top of its depth-first stack), so all per-tree state (random number
// generator, feature permutation) evolves exactly as on the CPU.

struct Params {
    uint n;        // rows of X
    uint F;        // features
    uint K;        // outputs
    uint B;        // trees in batch
    uint M;        // per-tree capacity of the sample arrays
    uint chunk;    // chunk index for resumable kernels
    uint rows;     // rows processed per chunk
    uint arc_cap;  // per-tree capacity of the order archive
};

#define MAXKPL 4   // outputs per SIMD lane: K <= 128

inline f64 shuffle64(f64 v, ushort lane) {
    uint2 h = as_type<uint2>(v);
    h.x = simd_shuffle(h.x, lane);
    h.y = simd_shuffle(h.y, lane);
    return as_type<ulong>(h);
}

// ---- per-tree integer fields (NI) ----
#define NI_N 32
#define NI_ACTIVE 0
#define NI_START 1
#define NI_END 2
#define NI_PAR 3
#define NI_DEPTH 4
#define NI_FIRST 5
#define NI_NKNOWN 6
#define NI_SPLIT 7
#define NI_NTOTAL 8
#define NI_NSEQ 9
#define NI_NVISIT 10
#define NI_FOUND 11
#define NI_BFEAT 12
#define NI_BPOS 13
#define NI_BPPREV 14
#define NI_MAXFEAT 15
#define NI_MAXDEPTH 18
#define NI_MSS 19
#define NI_MSL 20
#define NI_RAND 21
#define NI_NCHAIN 22
#define NI_SHIFT_S 23
#define NI_SHIFT_W 24
#define NI_FILTER 25
#define NI_SWNONE 26
#define NI_SPEC 27
#define NI_ARCOFF 28
#define NI_GEB 29
#define NI_FULL 30
#define NI_AMBIG 31
#define NI_TRAIL 16

// ---- per-tree double fields (ND) ----
#define ND_N 16
#define ND_WN 0
#define ND_SQ 1
#define ND_IMP 2
#define ND_MWL 3
#define ND_WNS 4
#define ND_WL 6
#define ND_SQL 7
#define ND_IMPL 8
#define ND_IMPR 9
#define ND_IMPROVE 10
#define ND_THR 11
#define ND_XPREV 13
#define ND_XPOS 14

// ---- per-tree per-feature integer fields (FEAT), each block has F entries ----
#define FT_N 8
#define FT_FEATURES 0
#define FT_CONSTFEAT 1
#define FT_ISCONST 2
#define FT_TIED 3
#define FT_SEQ 4
#define FT_VISIT 5
#define FT_CHAIN 6
#define FT_EXACT 7

// ---- scan state per (tree, visited feature) ----
#define SI_N 8
#define SI_POS 0
#define SI_P 1
#define SI_BPOS 2
#define SI_BPPREV 3
#define SI_FOUND 4
#define SI_DONE 5
#define SI_AMBIG 6

constant f64 F64_EPS = 0x3CB0000000000000UL;   // np.finfo(float64).eps
constant f64 F64_TWO = 0x4000000000000000UL;
constant f64 F64_HALF = 0x3FE0000000000000UL;
constant f64 F64_NEG_INF = 0xFFF0000000000000UL;

#define BUFFERS \
    device const float *X [[buffer(0)]], \
    device const ulong *Y [[buffer(1)]], \
    device const ulong *W [[buffer(2)]], \
    device int *L [[buffer(3)]], \
    device int *S [[buffer(4)]], \
    device int *NI [[buffer(5)]], \
    device ulong *ND [[buffer(6)]], \
    device ulong *SUM [[buffer(7)]], \
    device int *FT [[buffer(8)]], \
    device ulong *SC [[buffer(9)]], \
    device int *SI [[buffer(10)]], \
    device float *V [[buffer(11)]], \
    device float *AB [[buffer(12)]], \
    device int *ARC [[buffer(13)]], \
    constant Params &P [[buffer(14)]]

inline device int *list_ptr(device int *L, constant Params &P, uint par, uint t, uint f) {
    return L + ((ulong(par) * P.B + t) * P.F + f) * ulong(P.M);
}

inline device int *ft(device int *FT, constant Params &P, uint t, uint block) {
    return FT + (ulong(t) * FT_N + block) * P.F;
}

inline f64 yv(device const ulong *Y, constant Params &P, int i, uint k) {
    return Y[ulong(i) * P.K + k];
}

inline f64 wv(device const ulong *W, constant Params &P, uint t, int i) {
    return W[ulong(t) * P.n + uint(i)];
}

// ------------------------------------------------------------------------
// Node initialisation: Criterion.init over samples[start:end] in node order.
// Thread j < K: sum_total[k]; j == K: weighted_n_node_samples;
// j == K + 1: sq_sum_total (p-major over k, one sequential chain).
// ------------------------------------------------------------------------
kernel void node_init(BUFFERS, uint tid [[thread_position_in_grid]]) {
    uint lane = tid & 31u, t = tid >> 5;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE]) return;
    int start = ni[NI_START], end = ni[NI_END];
    int lo = start + int(P.chunk * P.rows);
    int hi = min(end, lo + int(P.rows));
    device const int *s = S + ulong(t) * P.M;
    device ulong *nd = ND + t * ND_N;
    device ulong *st = SUM + ulong(t) * 3 * P.K;
    uint kpl = (P.K + 31u) >> 5;
    f64 acc[MAXKPL];
    float ab[MAXKPL];
    for (uint j = 0; j < kpl; ++j) {
        uint k = lane + 32u * j;
        acc[j] = (P.chunk == 0 || k >= P.K) ? 0UL : st[k];
        ab[j] = (P.chunk == 0 || k >= P.K) ? 0.0f : AB[t * P.K + k];
    }
    f64 wn = P.chunk == 0 ? 0UL : nd[ND_WN];
    for (int p = lo; p < hi; ++p) {
        int i = s[p];
        f64 w = wv(W, P, t, i);
        for (uint j = 0; j < kpl; ++j) {
            uint k = lane + 32u * j;
            if (k < P.K) {
                f64 wy = f64_mul(w, yv(Y, P, i, k));
                acc[j] = f64_add(acc[j], wy);
                ab[j] += fabs(f64_to_float_scaled(wy, 0));
            }
        }
        wn = f64_add(wn, w);
    }
    for (uint j = 0; j < kpl; ++j) {
        uint k = lane + 32u * j;
        if (k < P.K) { st[k] = acc[j]; AB[t * P.K + k] = ab[j]; }
    }
    if (lane == 0) nd[ND_WN] = wn;
    if (lane == 0 && !ni[NI_SPEC]) {
        // synchronous mode: sq_sum_total, one sequential chain (p-major over k)
        f64 sq = P.chunk == 0 ? 0UL : nd[ND_SQ];
        for (int p = lo; p < hi; ++p) {
            int i = s[p];
            f64 w = wv(W, P, t, i);
            for (uint k = 0; k < P.K; ++k) {
                f64 y = yv(Y, P, i, k);
                sq = f64_fma(f64_mul(w, y), y, sq);
            }
        }
        nd[ND_SQ] = sq;
    }
}

// Node values, root impurity and the pre-split leaf test.
kernel void node_eval(BUFFERS, uint tid [[thread_position_in_grid]]) {
    uint lane = tid & 31u, t = tid >> 5;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE]) return;
    device ulong *nd = ND + t * ND_N;
    device ulong *st = SUM + ulong(t) * 3 * P.K;
    f64 wn = nd[ND_WN];
    for (uint k = lane; k < P.K; k += 32u) st[2 * P.K + k] = f64_div(st[k], wn);
    if (lane != 0) return;
    f64 Kf = f64_from_float(float(P.K));
    int n = ni[NI_END] - ni[NI_START];
    bool leaf = ni[NI_DEPTH] >= ni[NI_MAXDEPTH] || n < ni[NI_MSS] || n < 2 * ni[NI_MSL] ||
                f64_lt(wn, f64_mul(F64_TWO, nd[ND_MWL]));
    if (!ni[NI_SPEC]) {
        if (ni[NI_FIRST]) {
            f64 imp = f64_div(nd[ND_SQ], wn);
            for (uint k = 0; k < P.K; ++k) {
                f64 m = f64_div(st[k], wn);
                imp = f64_sub(imp, f64_mul(m, m));
            }
            nd[ND_IMP] = f64_div(imp, Kf);
        }
        leaf = leaf || f64_le(nd[ND_IMP], F64_EPS);
    }
    ni[NI_SPLIT] = leaf ? 0 : 1;
    ni[NI_FOUND] = 0;
    float amax = 0.0f;
    for (uint k = 0; k < P.K; ++k) amax = max(amax, AB[t * P.K + k]);
    int es = 0;
    bool ok = isfinite(amax) && amax > 0.0f;
    if (ok) frexp(amax, es);
    ni[NI_SHIFT_S] = es;
    ni[NI_SHIFT_W] = f64_exponent(wn) + 1;
    ni[NI_FILTER] = ok ? 1 : 0;
}

// Constant and tie flags of every feature over the node, from the sorted lists.
kernel void feat_stats(BUFFERS, uint gid [[thread_position_in_grid]]) {
    uint t = gid / P.F, f = gid % P.F;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT]) return;
    int start = ni[NI_START], end = ni[NI_END];
    device const int *l = list_ptr(L, P, ni[NI_PAR], t, f);
    device const float *x = X + ulong(f) * P.n;
    float xmin = x[l[start]], xmax = x[l[end - 1]];
    ft(FT, P, t, FT_ISCONST)[f] = (xmax <= xmin + 1e-7f) ? 1 : 0;
    int tied = 0;
    float prev = xmin;
    for (int p = start + 1; p < end; ++p) {
        float v = x[l[p]];
        if (v == prev) { tied = 1; break; }
        prev = v;
    }
    ft(FT, P, t, FT_TIED)[f] = tied;
}

inline uint our_rand_r(thread uint &seed) {
    if (seed == 0) seed = 1;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % (uint(2147483647) + 1);
}

// Feature sampling loop of node_split_best (Fisher-Yates with constant tracking).
kernel void draw(BUFFERS, uint t [[thread_position_in_grid]]) {
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT]) return;
    device int *features = ft(FT, P, t, FT_FEATURES);
    device int *constant_features = ft(FT, P, t, FT_CONSTFEAT);
    device const int *isconst = ft(FT, P, t, FT_ISCONST);
    device const int *tied = ft(FT, P, t, FT_TIED);
    device int *seq = ft(FT, P, t, FT_SEQ);
    device int *visit = ft(FT, P, t, FT_VISIT);
    device int *chain = ft(FT, P, t, FT_CHAIN);
    device int *exact = ft(FT, P, t, FT_EXACT);
    uint state = uint(ni[NI_RAND]);
    int n_features = int(P.F), max_features = ni[NI_MAXFEAT];
    int f_i = n_features, n_visited = 0, n_found = 0, n_drawn = 0;
    int n_known = ni[NI_NKNOWN], n_total = n_known, nseq = 0, nvisit = 0;
    while (f_i > n_total && (n_visited < max_features || n_visited <= n_found + n_drawn)) {
        n_visited += 1;
        int span = f_i - n_found - n_drawn;
        int f_j = n_drawn + int(our_rand_r(state) % uint(span));
        if (f_j < n_known) {
            int tmp = features[n_drawn]; features[n_drawn] = features[f_j]; features[f_j] = tmp;
            n_drawn += 1;
            continue;
        }
        f_j += n_found;
        int feat = features[f_j];
        seq[nseq++] = feat;
        if (isconst[feat]) {
            int tmp = features[f_j]; features[f_j] = features[n_total]; features[n_total] = tmp;
            n_found += 1;
            n_total += 1;
            continue;
        }
        f_i -= 1;
        int tmp = features[f_i]; features[f_i] = features[f_j]; features[f_j] = tmp;
        exact[nvisit] = nseq - 1;   // seq index, converted to a flag below
        visit[nvisit++] = feat;
    }
    for (int i = 0; i < n_known; ++i) features[i] = constant_features[i];
    for (int i = n_known; i < n_known + n_found; ++i) constant_features[i] = features[i];
    ni[NI_RAND] = int(state);
    ni[NI_NTOTAL] = n_total;
    ni[NI_NSEQ] = nseq;
    ni[NI_NVISIT] = nvisit;
    int nchain = 0;
    for (int i = 0; i < nseq; ++i)
        if (tied[seq[i]] && (i == 0 || !tied[seq[i - 1]])) chain[nchain++] = i;
    ni[NI_NCHAIN] = nchain;
    // Only the tied features after the last tie-free sorted feature determine
    // the final sample order; their orders are replayed exactly before the scan.
    int trail = 0;
    for (int i = 0; i < nseq; ++i) if (!tied[seq[i]]) trail = i + 1;
    ni[NI_TRAIL] = trail;
    for (int vi = 0; vi < nvisit; ++vi) {
        int si_ = exact[vi];
        exact[vi] = (!tied[seq[si_]] || si_ >= trail) ? 1 : 0;
    }
    ni[NI_AMBIG] = 0;
}

// ---- scikit-learn simultaneous_sort(use_three_way_partition=True) ----
inline void sswap(device float *v, device int *ix, int i, int j) {
    float tv = v[i]; v[i] = v[j]; v[j] = tv;
    int ti = ix[i]; ix[i] = ix[j]; ix[j] = ti;
}

inline float median3(device const float *v, int n) {
    float a = v[0], b = v[n / 2], c = v[n - 1];
    if (a < b) {
        if (b < c) return b;
        else if (a < c) return c;
        else return a;
    } else if (b < c) {
        if (a < c) return a;
        else return c;
    } else return b;
}

inline void sift_down(device float *v, device int *ix, int start, int end) {
    int root = start;
    while (true) {
        int child = root * 2 + 1;
        int maxind = root;
        if (child < end && v[maxind] < v[child]) maxind = child;
        if (child + 1 < end && v[maxind] < v[child + 1]) maxind = child + 1;
        if (maxind == root) break;
        sswap(v, ix, root, maxind);
        root = maxind;
    }
}

inline void heapsort(device float *v, device int *ix, int n) {
    int start = (n - 2) / 2, end = n;
    while (true) {
        sift_down(v, ix, start, end);
        if (start == 0) break;
        start -= 1;
    }
    end = n - 1;
    while (end > 0) {
        sswap(v, ix, 0, end);
        sift_down(v, ix, 0, end);
        end -= 1;
    }
}

inline void insertion_sort(device float *v, device int *ix, int n) {
    for (int i = 1; i < n; ++i) {
        float tv = v[i];
        int ti = ix[i];
        int j = i;
        while (j > 0 && v[j - 1] > tv) {
            v[j] = v[j - 1];
            ix[j] = ix[j - 1];
            j -= 1;
        }
        v[j] = tv;
        ix[j] = ti;
    }
}

inline void introsort_3way(device float *v0, device int *ix0, int n0) {
    // maxd = 2 * (intp_t) log2(n) as computed by libm for n < 2^40
    int maxd0 = n0 > 0 ? 2 * (31 - int(clz(uint(n0)))) : 0;
    int st_off[160], st_n[160], st_d[160];
    int sp = 0;
    st_off[sp] = 0; st_n[sp] = n0; st_d[sp] = maxd0; sp++;
    while (sp > 0) {
        sp--;
        int off = st_off[sp], n = st_n[sp], maxd = st_d[sp];
        device float *v = v0 + off;
        device int *ix = ix0 + off;
        bool done = false;
        while (n > 15) {
            if (maxd <= 0) { heapsort(v, ix, n); done = true; break; }
            maxd -= 1;
            float pivot = median3(v, n);
            int i = 0, l = 0, r = n;
            while (i < r) {
                if (v[i] < pivot) { sswap(v, ix, i, l); i += 1; l += 1; }
                else if (v[i] > pivot) { r -= 1; sswap(v, ix, i, r); }
                else i += 1;
            }
            if (l > 0) { st_off[sp] = off; st_n[sp] = l; st_d[sp] = maxd; sp++; }
            v += r; ix += r; off += r; n -= r;
        }
        if (!done) insertion_sort(v, ix, n);
    }
}

// Exact replay of the sample-order chain through tied features: every tied
// sorted feature is sorted from the order left by the previous sorted feature.
kernel void chain_sort(BUFFERS, uint gid [[thread_position_in_grid]]) {
    uint t = gid / P.F, c = gid % P.F;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT]) return;
    bool full = ni[NI_FULL] != 0;
    if (full ? int(c) >= ni[NI_NCHAIN] : (c != 0 || ni[NI_TRAIL] >= ni[NI_NSEQ])) return;
    int start = ni[NI_START], end = ni[NI_END], m = end - start;
    uint par = uint(ni[NI_PAR]);
    device const int *seq = ft(FT, P, t, FT_SEQ);
    device const int *tied = ft(FT, P, t, FT_TIED);
    int i = full ? ft(FT, P, t, FT_CHAIN)[c] : ni[NI_TRAIL];
    int nseq = ni[NI_NSEQ];
    device const int *src = i == 0 ? (S + ulong(t) * P.M) : list_ptr(L, P, par, t, uint(seq[i - 1]));
    for (; i < nseq && tied[seq[i]]; ++i) {
        uint f = uint(seq[i]);
        device int *dst = list_ptr(L, P, par, t, f);
        device float *v = V + (ulong(t) * P.F + f) * ulong(P.M);
        device const float *x = X + ulong(f) * P.n;
        for (int p = start; p < end; ++p) {
            int s = src[p];
            dst[p] = s;
            v[p] = x[s];
        }
        introsort_3way(v + start, dst + start, m);
        src = dst;
    }
}

// Split search: one SIMD group per (tree, visited feature). Each lane owns
// the running sums of outputs lane, lane+32, ...; the BestSplitter control
// flow is uniform across the group. Sums are exact binary64; a certified float
// filter skips the exact proxy where it cannot beat the current best.
kernel void scan(BUFFERS, uint tid [[thread_position_in_grid]]) {
    uint lane = tid & 31u, gid = tid >> 5;
    uint t = gid / P.F, vi = gid % P.F;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT] || int(vi) >= ni[NI_NVISIT]) return;
    device int *si = SI + gid * SI_N;
    device ulong *sc = SC + ulong(gid) * (P.K + 3);
    if (P.chunk > 0 && si[SI_DONE]) return;
    int start = ni[NI_START], end = ni[NI_END];
    uint f = uint(ft(FT, P, t, FT_VISIT)[vi]);
    device const int *order = list_ptr(L, P, uint(ni[NI_PAR]), t, f);
    device const float *x = X + ulong(f) * P.n;
    device const ulong *nd = ND + t * ND_N;
    device const ulong *st = SUM + ulong(t) * 3 * P.K;
    f64 wn = nd[ND_WN], mwl = nd[ND_MWL];
    int msl = ni[NI_MSL];
    int shs = ni[NI_SHIFT_S], shw = ni[NI_SHIFT_W];
    bool use_filter = ni[NI_FILTER] != 0 && !DISABLE_FILTER;
    uint kpl = (P.K + 31u) >> 5;
    f64 sl[MAXKPL];
    int pos, p, bpos, bpprev, found, ambig;
    f64 wl, best;
    float bdelta;  // order-uncertainty bound of the best proxy (scaled units)
    // A tied feature that is not in the trailing chain is scanned in a sorted
    // order whose ties may differ from scikit-learn's. Its proxies are then
    // only known within a rigorous bound; exact features have bound 0.
    bool exact = ni[NI_FULL] != 0 || ft(FT, P, t, FT_EXACT)[vi] != 0;
    if (P.chunk == 0) {
        for (uint j = 0; j < kpl; ++j) sl[j] = 0UL;
        wl = 0UL; best = F64_NEG_INF; bdelta = 0.0f;
        pos = start; p = start; bpos = end; bpprev = end; found = 0; ambig = 0;
    } else {
        for (uint j = 0; j < kpl; ++j) { uint k = lane + 32u * j; sl[j] = k < P.K ? sc[k] : 0UL; }
        wl = sc[P.K]; best = sc[P.K + 1]; bdelta = as_type<float>(uint(sc[P.K + 2]));
        pos = si[SI_POS]; p = si[SI_P]; bpos = si[SI_BPOS]; bpprev = si[SI_BPPREV]; found = si[SI_FOUND];
        ambig = si[SI_AMBIG];
    }
    int m_node = end - start;
    // gamma_m = m u / (1 - m u), u = 2^-53, times a safety factor
    float gam = exact ? 0.0f : 8.0f * float(m_node) * 1.12e-16f;
    float ab_scale = 1.0f + float(m_node) * 7.0e-8f + 2.5e-7f;
    float bestf = found ? f64_to_float_scaled(best, 2 * shs - shw) * (1.0f - 4.0e-7f) : -INFINITY;
    float Kf = float(P.K);
    uint kproxy = P.K >= 4 ? (P.K & ~3u) : 0u;
    int budget = int(P.rows);
    while (p < end && budget > 0) {
        p += 1;
        while (p < end && x[order[p]] <= x[order[p - 1]] + 1e-7f) p += 1;
        int p_prev = p - 1;
        budget -= 1;
        if (p == end) continue;
        if (p - start < msl || end - p < msl) continue;
        if ((p - pos) <= (end - p)) {
            for (int q = pos; q < p; ++q) {
                int i = order[q];
                f64 w = wv(W, P, t, i);
                for (uint j = 0; j < kpl; ++j) {
                    uint k = lane + 32u * j;
                    if (k < P.K) sl[j] = f64_fma(w, yv(Y, P, i, k), sl[j]);
                }
                wl = f64_add(wl, w);
            }
            budget -= (p - pos);
        } else {
            for (uint j = 0; j < kpl; ++j) { uint k = lane + 32u * j; sl[j] = k < P.K ? st[k] : 0UL; }
            wl = wn;
            for (int q = end - 1; q >= p; --q) {
                int i = order[q];
                f64 w = wv(W, P, t, i);
                f64 nw = f64_neg(w);
                for (uint j = 0; j < kpl; ++j) {
                    uint k = lane + 32u * j;
                    if (k < P.K) sl[j] = f64_fma(nw, yv(Y, P, i, k), sl[j]);
                }
                wl = f64_sub(wl, w);
            }
            budget -= (end - p);
        }
        pos = p;
        f64 wr = f64_sub(wn, wl);
        if (f64_lt(wl, mwl) || f64_lt(wr, mwl)) continue;
        float delta = 0.0f;
        bool need_float = (found && use_filter && isfinite(bestf)) || !exact;
        float approx = 0.0f, bound = 0.0f;
        if (need_float) {
            float wlf = f64_to_float_scaled(wl, shw), wrf = f64_to_float_scaled(wr, shw);
            float wnf = f64_to_float_scaled(wn, shw);
            float sl2 = 0.0f, sr2 = 0.0f, err = 0.0f, dl = 0.0f, dr = 0.0f;
            for (uint j = 0; j < kpl; ++j) {
                uint k = lane + 32u * j;
                if (k < P.K) {
                    float a = f64_to_float_scaled(sl[j], shs);
                    float r = f64_to_float_scaled(st[k], shs) - a;
                    float ab = ldexp(AB[t * P.K + k], -shs);
                    sl2 += a * a;
                    sr2 += r * r;
                    err += ab * (fabs(r) + ab);
                    if (!exact) {
                        float dk = 2.0f * gam * ab * ab_scale;   // bound on |sum_left[k] difference|
                        dl += (2.0f * fabs(a) + dk) * dk;
                        dr += (2.0f * fabs(r) + dk) * dk + 4.0e-16f * fabs(r) * fabs(r);
                    }
                }
            }
            sl2 = simd_sum(sl2); sr2 = simd_sum(sr2); err = simd_sum(err);
            approx = sl2 / wlf + sr2 / wrf;
            bound = approx * (Kf + 8.0f) * 2.4e-7f + err * 1.5e-6f / wrf + sl2 * 5.0e-7f / wlf + 1e-30f;
            if (!exact) {
                dl = simd_sum(dl); dr = simd_sum(dr);
                float dw = gam * wnf;                          // bound on |weighted_n_left difference|
                float wlm = wlf * (1.0f - 1e-6f) - dw, wrm = wrf * (1.0f - 1e-6f) - dw;
                if (wlm <= 0.0f || wrm <= 0.0f) delta = INFINITY;
                else delta = 2.0f * (dl / wlm + dr / wrm + sl2 * dw / (wlf * wlm) + sr2 * dw / (wrf * wrm)
                                     + approx * (Kf + 4.0f) * 4.5e-16f) + 1e-30f;
            }
        }
        if (found && use_filter && isfinite(bestf) && isfinite(approx) && isfinite(bound) &&
            approx + bound + delta < bestf - bdelta) continue;
        // exact proxy_impurity_improvement (sequential over k, computed by every lane)
        f64 pl = 0UL, pr = 0UL;
        for (uint k = 0; k < P.K; ++k) {
            f64 a = shuffle64(sl[k >> 5], ushort(k & 31u));
            f64 r = f64_sub(st[k], a);
            if (k < kproxy) {
                pl = f64_add(pl, f64_mul(a, a));
                pr = f64_add(pr, f64_mul(r, r));
            } else {
                pl = f64_fma(a, a, pl);
                pr = f64_fma(r, r, pr);
            }
        }
        f64 proxy = f64_add(f64_div(pl, wl), f64_div(pr, wr));
        if (!exact && found) {
            // intervals [proxy - delta, proxy + delta] and [best - bdelta, best + bdelta]
            float pf = f64_to_float_scaled(proxy, 2 * shs - shw);
            float bf = f64_to_float_scaled(best, 2 * shs - shw);
            float slack = (fabs(pf) + fabs(bf)) * 4.0e-7f;
            if (fabs(pf - bf) <= delta + bdelta + slack) ambig = 1;
        }
        if (!found || f64_gt(proxy, best)) {
            best = proxy; bpos = p; bpprev = p_prev; found = 1; bdelta = delta;
            bestf = f64_to_float_scaled(best, 2 * shs - shw) * (1.0f - 4.0e-7f);
        }
    }
    for (uint j = 0; j < kpl; ++j) { uint k = lane + 32u * j; if (k < P.K) sc[k] = sl[j]; }
    if (lane == 0) {
        sc[P.K] = wl; sc[P.K + 1] = best; sc[P.K + 2] = as_type<uint>(bdelta);
        si[SI_POS] = pos; si[SI_P] = p; si[SI_BPOS] = bpos; si[SI_BPPREV] = bpprev;
        si[SI_FOUND] = found; si[SI_DONE] = p >= end ? 1 : 0; si[SI_AMBIG] = ambig;
    }
}

// Combine the per-feature results in visit order (strict improvement wins).
kernel void decide(BUFFERS, uint t [[thread_position_in_grid]]) {
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT]) return;
    device ulong *nd = ND + t * ND_N;
    device const int *visit = ft(FT, P, t, FT_VISIT);
    int shs = ni[NI_SHIFT_S], shw = ni[NI_SHIFT_W];
    int nvisit = ni[NI_NVISIT];
    // scikit-learn keeps the first strictly better feature in visit order.
    int found = 0, bvi = 0;
    f64 best = F64_NEG_INF;
    for (int vi = 0; vi < nvisit; ++vi) {
        uint gid = t * P.F + uint(vi);
        if (!SI[gid * SI_N + SI_FOUND]) continue;
        f64 v = SC[ulong(gid) * (P.K + 3) + P.K + 1];
        if (!found || f64_gt(v, best)) { best = v; bvi = vi; found = 1; }
    }
    ni[NI_FOUND] = found;
    if (!found) return;
    // Certify the choice when some proxies are only known within a bound.
    uint wg = t * P.F + uint(bvi);
    float wd = as_type<float>(uint(SC[ulong(wg) * (P.K + 3) + P.K + 2]));
    bool ambiguous = wd > 0.0f && SI[wg * SI_N + SI_AMBIG] != 0;
    if (!ambiguous) {
        float wf = f64_to_float_scaled(best, 2 * shs - shw);
        for (int vi = 0; vi < nvisit && !ambiguous; ++vi) {
            if (vi == bvi) continue;
            uint gid = t * P.F + uint(vi);
            if (!SI[gid * SI_N + SI_FOUND]) continue;
            float d = as_type<float>(uint(SC[ulong(gid) * (P.K + 3) + P.K + 2]));
            if (d == 0.0f && wd == 0.0f) continue;   // both exact: the comparison above is exact
            float vf = f64_to_float_scaled(SC[ulong(gid) * (P.K + 3) + P.K + 1], 2 * shs - shw);
            float slack = (fabs(vf) + fabs(wf)) * 4.0e-7f;
            if (!(vf + d + wd + slack < wf)) ambiguous = true;
        }
    }
    if (ambiguous && !ni[NI_FULL]) { ni[NI_AMBIG] = 1; ni[NI_FOUND] = 0; return; }
    uint gid = t * P.F + uint(bvi);
    int f = visit[bvi];
    int bpos = SI[gid * SI_N + SI_BPOS], bpprev = SI[gid * SI_N + SI_BPPREV];
    ni[NI_BFEAT] = f; ni[NI_BPOS] = bpos; ni[NI_BPPREV] = bpprev;
    device const int *order = list_ptr(L, P, uint(ni[NI_PAR]), t, uint(f));
    device const float *x = X + ulong(f) * P.n;
    float a = x[order[bpprev]], b = x[order[bpos]];
    nd[ND_XPREV] = as_type<uint>(a);
    nd[ND_XPOS] = as_type<uint>(b);
    f64 thr = f64_add(f64_mul(f64_from_float(a), F64_HALF), f64_mul(f64_from_float(b), F64_HALF));
    nd[ND_THR] = thr;
    // Node samples satisfy x <= a or x >= b, so x <= thr reduces to a float test.
    ni[NI_GEB] = f64_le(f64_from_float(b), thr) ? 1 : 0;
}

inline float left_cutoff(device const int *ni, device const ulong *nd) {
    return as_type<float>(uint(ni[NI_GEB] ? nd[ND_XPOS] : nd[ND_XPREV]));
}

// partition_samples_final on the order left by the last sorted feature, then
// archive the resulting order for the deferred impurity computation.
kernel void partition(BUFFERS, uint t [[thread_position_in_grid]]) {
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT] || !ni[NI_FOUND]) return;
    int start = ni[NI_START], end = ni[NI_END];
    device const int *seq = ft(FT, P, t, FT_SEQ);
    device const int *fo = list_ptr(L, P, uint(ni[NI_PAR]), t, uint(seq[ni[NI_NSEQ] - 1]));
    device int *s = S + ulong(t) * P.M;
    for (int p = start; p < end; ++p) s[p] = fo[p];
    device const float *x = X + ulong(ni[NI_BFEAT]) * P.n;
    float cut = left_cutoff(ni, ND + t * ND_N);
    int ps = start, pe = end;
    while (ps < pe) {
        if (x[s[ps]] <= cut) ps += 1;
        else { pe -= 1; int tmp = s[ps]; s[ps] = s[pe]; s[pe] = tmp; }
    }
    if (ni[NI_SPEC]) {
        device int *arc = ARC + ulong(t) * P.arc_cap + uint(ni[NI_ARCOFF]);
        for (int p = start; p < end; ++p) arc[p - start] = s[p];
    }
}

// criterion.reset(); criterion.update(best_pos), lanes over outputs.
kernel void children_init(BUFFERS, uint tid [[thread_position_in_grid]]) {
    uint lane = tid & 31u, t = tid >> 5;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT] || !ni[NI_FOUND]) return;
    int start = ni[NI_START], end = ni[NI_END], pos = ni[NI_BPOS];
    device const int *s = S + ulong(t) * P.M;
    device ulong *nd = ND + t * ND_N;
    device ulong *st = SUM + ulong(t) * 3 * P.K;
    bool forward = (pos - start) <= (end - pos);
    int off = int(P.chunk * P.rows);
    uint kpl = (P.K + 31u) >> 5;
    f64 acc[MAXKPL];
    f64 wl;
    for (uint j = 0; j < kpl; ++j) {
        uint k = lane + 32u * j;
        if (k >= P.K) { acc[j] = 0UL; continue; }
        if (P.chunk == 0) acc[j] = forward ? 0UL : st[k];
        else acc[j] = st[P.K + k];
    }
    if (P.chunk == 0) wl = forward ? 0UL : nd[ND_WN];
    else wl = nd[ND_WL];
    if (forward) {
        int lo = start + off, hi = min(pos, lo + int(P.rows));
        for (int p = lo; p < hi; ++p) {
            int i = s[p];
            f64 w = wv(W, P, t, i);
            for (uint j = 0; j < kpl; ++j) {
                uint k = lane + 32u * j;
                if (k < P.K) acc[j] = f64_fma(w, yv(Y, P, i, k), acc[j]);
            }
            wl = f64_add(wl, w);
        }
    } else {
        int hi = end - 1 - off, lo = max(pos, hi - int(P.rows) + 1);
        for (int p = hi; p >= lo; --p) {
            int i = s[p];
            f64 w = wv(W, P, t, i);
            f64 nw = f64_neg(w);
            for (uint j = 0; j < kpl; ++j) {
                uint k = lane + 32u * j;
                if (k < P.K) acc[j] = f64_fma(nw, yv(Y, P, i, k), acc[j]);
            }
            wl = f64_sub(wl, w);
        }
    }
    for (uint j = 0; j < kpl; ++j) { uint k = lane + 32u * j; if (k < P.K) st[P.K + k] = acc[j]; }
    if (lane == 0) nd[ND_WL] = wl;
    if (lane == 0 && !ni[NI_SPEC]) {
        // synchronous mode: children_impurity's sq_sum_left
        f64 sq = P.chunk == 0 ? 0UL : nd[ND_SQL];
        uint ksq = (!ni[NI_SWNONE] && P.K >= 8) ? (P.K & ~7u) : 0u;
        int lo = start + off, hi = min(pos, lo + int(P.rows));
        for (int p = lo; p < hi; ++p) {
            int i = s[p];
            f64 w = wv(W, P, t, i);
            for (uint k = 0; k < P.K; ++k) {
                f64 y = yv(Y, P, i, k);
                f64 wy = f64_mul(w, y);
                sq = k < ksq ? f64_add(sq, f64_mul(wy, y)) : f64_fma(wy, y, sq);
            }
        }
        nd[ND_SQL] = sq;
    }
}

// children_impurity and impurity_improvement (synchronous mode only).
kernel void children_eval(BUFFERS, uint t [[thread_position_in_grid]]) {
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT] || !ni[NI_FOUND] || ni[NI_SPEC]) return;
    device ulong *nd = ND + t * ND_N;
    device const ulong *st = SUM + ulong(t) * 3 * P.K;
    f64 wn = nd[ND_WN], wl = nd[ND_WL];
    f64 wr = f64_sub(wn, wl);
    f64 Kf = f64_from_float(float(P.K));
    f64 il = f64_div(nd[ND_SQL], wl);
    f64 ir = f64_div(f64_sub(nd[ND_SQ], nd[ND_SQL]), wr);
    for (uint k = 0; k < P.K; ++k) {
        f64 sl = st[P.K + k];
        f64 sr = f64_sub(st[k], sl);
        f64 a = f64_div(sl, wl), b = f64_div(sr, wr);
        il = f64_sub(il, f64_mul(a, a));
        ir = f64_sub(ir, f64_mul(b, b));
    }
    il = f64_div(il, Kf);
    ir = f64_div(ir, Kf);
    nd[ND_IMPL] = il;
    nd[ND_IMPR] = ir;
    f64 inner = f64_fma(f64_neg(f64_div(wr, wn)), ir, nd[ND_IMP]);
    inner = f64_fma(f64_neg(f64_div(wl, wn)), il, inner);
    nd[ND_IMPROVE] = f64_mul(f64_div(wn, nd[ND_WNS]), inner);
}

// Stable partition of every feature's sorted list into the children.
kernel void split_lists(BUFFERS, uint gid [[thread_position_in_grid]]) {
    uint t = gid / P.F, f = gid % P.F;
    if (t >= P.B) return;
    device int *ni = NI + t * NI_N;
    if (!ni[NI_ACTIVE] || !ni[NI_SPLIT] || !ni[NI_FOUND]) return;
    int start = ni[NI_START], end = ni[NI_END], pos = ni[NI_BPOS];
    uint par = uint(ni[NI_PAR]);
    device const int *src = list_ptr(L, P, par, t, f);
    device int *dst = list_ptr(L, P, 1 - par, t, f);
    device const float *xb = X + ulong(ni[NI_BFEAT]) * P.n;
    float cut = left_cutoff(ni, ND + t * ND_N);
    int a = start, b = pos;
    for (int p = start; p < end; ++p) {
        int i = src[p];
        if (xb[i] <= cut) dst[a++] = i; else dst[b++] = i;
    }
}

// ------------------------------------------------------------------------
// Deferred impurity sums over archived node orders. Each task is one
// sequential binary64 chain; tasks are independent.
// kind 0: Criterion.init sq_sum_total; kind 1: children_impurity sq_sum_left.
// ------------------------------------------------------------------------
struct DParams {
    uint n;
    uint K;
    uint ntasks;
    uint chunk;
    uint rows;
    uint arc_cap;
    uint pad0;
    uint pad1;
};

kernel void deferred_sq(device const ulong *Y [[buffer(0)]],
                        device const ulong *W [[buffer(1)]],
                        device const int *ARC [[buffer(2)]],
                        device const int *TASK [[buffer(3)]],
                        device ulong *ACC [[buffer(4)]],
                        constant DParams &D [[buffer(5)]],
                        uint g [[thread_position_in_grid]]) {
    if (g >= D.ntasks) return;
    device const int *task = TASK + g * 8;
    int t = task[0], off = task[1], m = task[2], kind = task[3], swnone = task[4];
    int lo = int(D.chunk * D.rows);
    if (lo >= m && D.chunk > 0) return;
    int hi = min(m, lo + int(D.rows));
    device const int *arc = ARC + ulong(t) * D.arc_cap + uint(off);
    device const ulong *w = W + ulong(t) * D.n;
    uint ksq = (kind == 1 && !swnone && D.K >= 8) ? (D.K & ~7u) : 0u;
    f64 acc = D.chunk == 0 ? 0UL : ACC[g];
    for (int p = lo; p < hi; ++p) {
        int i = arc[p];
        f64 wi = w[i];
        device const ulong *yr = Y + ulong(i) * D.K;
        for (uint k = 0; k < D.K; ++k) {
            f64 y = yr[k];
            f64 wy = f64_mul(wi, y);
            acc = k < ksq ? f64_add(acc, f64_mul(wy, y)) : f64_fma(wy, y, acc);
        }
    }
    ACC[g] = acc;
}
