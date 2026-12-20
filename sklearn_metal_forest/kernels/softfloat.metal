// IEEE 754 binary64 arithmetic emulated with integer operations.
//
// Apple GPUs have no hardware float64. Every function here returns the
// correctly rounded (round-to-nearest-even) binary64 result, so results are
// bit-identical to a CPU that executes the same operation sequence. Values are
// carried as raw bit patterns (ulong). NaN inputs produce the default quiet NaN.

#include <metal_stdlib>
using namespace metal;

typedef ulong f64;

constant ulong F64_MANT_MASK = (1UL << 52) - 1;
constant ulong F64_HIDDEN = 1UL << 52;
constant f64 F64_QNAN = 0x7FF8000000000000UL;
constant f64 F64_INF = 0x7FF0000000000000UL;
constant f64 F64_ONE = 0x3FF0000000000000UL;
constant f64 F64_NEG_ZERO = 0x8000000000000000UL;

struct u128 {
    ulong hi;
    ulong lo;
};

inline int clz64(ulong x) {
    uint hi = uint(x >> 32);
    return hi != 0 ? int(clz(hi)) : 32 + int(clz(uint(x)));
}

inline int msb128(u128 x) {
    return x.hi != 0 ? 127 - clz64(x.hi) : 63 - clz64(x.lo);
}

inline u128 mul64x64(ulong a, ulong b) {
    ulong a0 = a & 0xFFFFFFFFUL, a1 = a >> 32;
    ulong b0 = b & 0xFFFFFFFFUL, b1 = b >> 32;
    ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    ulong mid = (p00 >> 32) + (p01 & 0xFFFFFFFFUL) + (p10 & 0xFFFFFFFFUL);
    u128 r;
    r.lo = (p00 & 0xFFFFFFFFUL) | (mid << 32);
    r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return r;
}

inline u128 shl128(u128 x, int s) {
    u128 r;
    if (s == 0) return x;
    if (s >= 128) { r.hi = 0; r.lo = 0; return r; }
    if (s >= 64) { r.hi = x.lo << (s - 64); r.lo = 0; return r; }
    r.hi = (x.hi << s) | (x.lo >> (64 - s));
    r.lo = x.lo << s;
    return r;
}

// Shift right by s and OR every discarded bit into bit 0 ("jamming").
inline u128 shr_jam128(u128 x, int s) {
    u128 r;
    if (s <= 0) return x;
    if (s >= 128) { r.hi = 0; r.lo = (x.hi | x.lo) != 0 ? 1UL : 0UL; return r; }
    ulong sticky;
    if (s >= 64) {
        int t = s - 64;
        ulong lost = x.lo | (t == 0 ? 0UL : (x.hi << (64 - t)));
        r.lo = t == 0 ? x.hi : (x.hi >> t);
        r.hi = 0;
        sticky = lost != 0 ? 1UL : 0UL;
    } else {
        ulong lost = x.lo << (64 - s);
        r.lo = (x.lo >> s) | (x.hi << (64 - s));
        r.hi = x.hi >> s;
        sticky = lost != 0 ? 1UL : 0UL;
    }
    r.lo |= sticky;
    return r;
}

inline bool ge128(u128 a, u128 b) {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

inline u128 add128(u128 a, u128 b) {
    u128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1UL : 0UL);
    return r;
}

inline u128 sub128(u128 a, u128 b) {
    u128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1UL : 0UL);
    return r;
}

// Round the exact value (-1)^sign * R * 2^re (R != 0) to binary64.
inline f64 round_pack(uint sign, u128 R, int re) {
    int t = msb128(R);
    int E = re + t - 52;
    if (E < -1074) E = -1074;
    int sh = E - re;
    ulong M;
    bool hbit = false, sticky = false;
    if (sh <= 0) {
        M = R.lo << (-sh);
    } else if (sh > 128) {
        M = 0; sticky = true;
    } else {
        u128 q = sh >= 128 ? u128{0, 0} : (sh >= 64 ? u128{0, sh == 64 ? R.hi : (R.hi >> (sh - 64))}
                                                     : u128{R.hi >> sh, (R.lo >> sh) | (R.hi << (64 - sh))});
        M = q.lo;
        int hb = sh - 1;  // index of the half bit
        hbit = hb >= 64 ? ((R.hi >> (hb - 64)) & 1UL) != 0 : ((R.lo >> hb) & 1UL) != 0;
        // sticky: any bit below hb
        if (hb == 0) sticky = false;
        else if (hb >= 64) sticky = R.lo != 0 || (hb > 64 && (R.hi << (128 - hb)) != 0);
        else sticky = (R.lo << (64 - hb)) != 0;
    }
    if (hbit && (sticky || (M & 1UL))) M += 1;
    if (M == (1UL << 53)) { M >>= 1; E += 1; }
    ulong s = ulong(sign) << 63;
    if (E > 971) return s | F64_INF;
    if (M >= F64_HIDDEN) return s | (ulong(E + 1075) << 52) | (M & F64_MANT_MASK);
    return s | M;
}

struct unpacked {
    uint sign;
    int e;     // exponent of the least significant mantissa bit
    ulong m;   // integer mantissa
    int cls;   // 0 zero, 1 finite, 2 inf, 3 nan
};

inline unpacked unpack(f64 x) {
    unpacked u;
    u.sign = uint(x >> 63);
    int ef = int((x >> 52) & 0x7FF);
    ulong fr = x & F64_MANT_MASK;
    if (ef == 0x7FF) { u.cls = fr != 0 ? 3 : 2; u.m = 0; u.e = 0; }
    else if (ef == 0) {
        if (fr == 0) { u.cls = 0; u.m = 0; u.e = 0; }
        else { u.cls = 1; u.m = fr; u.e = -1074; }
    } else { u.cls = 1; u.m = fr | F64_HIDDEN; u.e = ef - 1075; }
    return u;
}

// Correctly rounded a * b + c.
inline f64 f64_fma(f64 a, f64 b, f64 c) {
    unpacked ua = unpack(a), ub = unpack(b), uc = unpack(c);
    if (ua.cls == 3 || ub.cls == 3 || uc.cls == 3) return F64_QNAN;
    uint sp = ua.sign ^ ub.sign;
    if (ua.cls == 2 || ub.cls == 2) {
        if (ua.cls == 0 || ub.cls == 0) return F64_QNAN;
        if (uc.cls == 2 && uc.sign != sp) return F64_QNAN;
        return (ulong(sp) << 63) | F64_INF;
    }
    if (uc.cls == 2) return c;
    if (ua.cls == 0 || ub.cls == 0) {
        if (uc.cls == 0) return (sp != 0 && uc.sign != 0) ? F64_NEG_ZERO : 0UL;
        return c;
    }
    u128 P = mul64x64(ua.m, ub.m);
    int pe = ua.e + ub.e;
    if (uc.cls == 0) return round_pack(sp, P, pe);
    int tp = msb128(P);
    P = shl128(P, 126 - tp);
    pe -= 126 - tp;
    u128 C = {0, uc.m};
    int tc = 63 - clz64(uc.m);
    C = shl128(C, 126 - tc);
    int ce = uc.e - (126 - tc);
    int re;
    int d = pe - ce;
    if (d >= 0) { C = shr_jam128(C, d); re = pe; }
    else { P = shr_jam128(P, -d); re = ce; }
    u128 R;
    uint sign;
    if (sp == uc.sign) { R = add128(P, C); sign = sp; }
    else if (ge128(P, C)) { R = sub128(P, C); sign = sp; }
    else { R = sub128(C, P); sign = uc.sign; }
    if (R.hi == 0 && R.lo == 0) return 0UL;
    return round_pack(sign, R, re);
}

inline f64 f64_mul(f64 a, f64 b) { return f64_fma(a, b, F64_NEG_ZERO); }
inline f64 f64_add(f64 a, f64 b) { return f64_fma(a, F64_ONE, b); }
inline f64 f64_neg(f64 a) { return a ^ F64_NEG_ZERO; }
inline f64 f64_sub(f64 a, f64 b) { return f64_fma(a, F64_ONE, f64_neg(b)); }

// Correctly rounded a / b.
inline f64 f64_div(f64 a, f64 b) {
    unpacked ua = unpack(a), ub = unpack(b);
    uint sign = ua.sign ^ ub.sign;
    ulong s = ulong(sign) << 63;
    if (ua.cls == 3 || ub.cls == 3) return F64_QNAN;
    if (ua.cls == 2) return ub.cls == 2 ? F64_QNAN : (s | F64_INF);
    if (ub.cls == 2) return s;
    if (ub.cls == 0) return ua.cls == 0 ? F64_QNAN : (s | F64_INF);
    if (ua.cls == 0) return s;
    int sa = 52 - (63 - clz64(ua.m));
    ulong ma = ua.m << sa; int ea = ua.e - sa;
    int sb = 52 - (63 - clz64(ub.m));
    ulong mb = ub.m << sb; int eb = ub.e - sb;
    if (ma < mb) { ma <<= 1; ea -= 1; }
    ulong q = 0, r = ma;
    for (int i = 0; i < 55; ++i) {
        q <<= 1;
        if (r >= mb) { r -= mb; q |= 1UL; }
        r <<= 1;
    }
    u128 R = {0, (q << 1) | (r != 0 ? 1UL : 0UL)};
    return round_pack(sign, R, ea - eb - 55);
}

// Exact conversion of a float32 to binary64.
inline f64 f64_from_float(float x) {
    uint b = as_type<uint>(x);
    ulong s = ulong(b >> 31) << 63;
    int ef = int((b >> 23) & 0xFF);
    ulong fr = ulong(b & 0x7FFFFF);
    if (ef == 0xFF) return fr != 0 ? F64_QNAN : (s | F64_INF);
    ulong m; int e;
    if (ef == 0) {
        if (fr == 0) return s;
        m = fr; e = -149;
    } else { m = fr | (1UL << 23); e = ef - 150; }
    int sh = 52 - (63 - clz64(m));
    m <<= sh; e -= sh;
    return s | (ulong(e + 1075) << 52) | (m & F64_MANT_MASK);
}

inline bool f64_is_zero(f64 a) { return (a & ~F64_NEG_ZERO) == 0; }

// Total order key for non-NaN values; +0 and -0 map to the same key.
inline ulong f64_key(f64 a) {
    if (f64_is_zero(a)) return 1UL << 63;
    return (a >> 63) != 0 ? ~a : (a | (1UL << 63));
}

inline bool f64_lt(f64 a, f64 b) { return f64_key(a) < f64_key(b); }
inline bool f64_le(f64 a, f64 b) { return f64_key(a) <= f64_key(b); }
inline bool f64_gt(f64 a, f64 b) { return f64_key(a) > f64_key(b); }

// Approximate float value of a * 2^-shift (used only by the search filter).
inline float f64_to_float_scaled(f64 a, int shift) {
    unpacked u = unpack(a);
    if (u.cls == 0) return 0.0f;
    if (u.cls != 1) return u.sign ? -INFINITY : INFINITY;
    int t = 63 - clz64(u.m);
    // keep the top 24 bits; truncation error is below 2^-23 relative
    ulong top = t > 23 ? (u.m >> (t - 23)) : u.m;
    int e = u.e + (t > 23 ? t - 23 : 0) - shift;
    float v;
    if (e > 104) v = INFINITY;
    else if (e < -200) v = 0.0f;
    else v = ldexp(float(top), e);
    return u.sign ? -v : v;
}

inline int f64_exponent(f64 a) {
    // floor(log2|a|) for finite non-zero a, else 0
    unpacked u = unpack(a);
    if (u.cls != 1) return 0;
    return u.e + (63 - clz64(u.m));
}
