// Test entry points for the binary64 emulation.

kernel void sf_test(device const ulong *a [[buffer(0)]],
                    device const ulong *b [[buffer(1)]],
                    device const ulong *c [[buffer(2)]],
                    device ulong *out [[buffer(3)]],
                    constant uint &n [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    out[5 * i + 0] = f64_fma(a[i], b[i], c[i]);
    out[5 * i + 1] = f64_mul(a[i], b[i]);
    out[5 * i + 2] = f64_add(a[i], c[i]);
    out[5 * i + 3] = f64_sub(a[i], c[i]);
    out[5 * i + 4] = f64_div(a[i], b[i]);
}

kernel void sf_from_float(device const float *x [[buffer(0)]],
                          device ulong *out [[buffer(1)]],
                          constant uint &n [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    out[i] = f64_from_float(x[i]);
}
