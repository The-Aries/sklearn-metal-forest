"""Bitwise tests of the GPU binary64 emulation against the CPU."""

import math

import numpy as np
import pytest

from sklearn_metal_forest import _metal

pytestmark = pytest.mark.skipif(not _metal.available(), reason="Metal is not available")


def _bits(x):
    return np.asarray(x, dtype=np.float64).view(np.uint64)


def _random_doubles(rng, n):
    kind = rng.integers(0, 6, size=n)
    out = np.empty(n, dtype=np.float64)
    # wide exponent range
    m = rng.random(n) + 1.0
    e = rng.integers(-1100, 1024, size=n)
    out[:] = np.ldexp(m, np.clip(e, -1074, 1023))
    # moderate values
    sel = kind == 1
    out[sel] = rng.normal(size=sel.sum()) * 10.0 ** rng.integers(-5, 6, size=sel.sum())
    # small integers (bootstrap counts) and halves
    sel = kind == 2
    out[sel] = rng.integers(0, 8, size=sel.sum()) / rng.choice([1.0, 2.0, 4.0], size=sel.sum())
    # subnormals
    sel = kind == 3
    out[sel] = rng.integers(1, 2**52, size=sel.sum()).astype(np.uint64).view(np.float64)
    # random bit patterns (finite only)
    sel = kind == 4
    bits = rng.integers(0, 2**63, size=sel.sum(), dtype=np.uint64)
    vals = bits.view(np.float64)
    vals[~np.isfinite(vals)] = 1.5
    out[sel] = vals
    # zeros and signs
    sel = kind == 5
    out[sel] = rng.choice([0.0, -0.0, 1.0, -1.0, 2.0**-1074, 1.7976931348623157e308], size=sel.sum())
    out *= rng.choice([1.0, -1.0], size=n)
    return out


def _fma(x, y, z):
    try:
        return math.fma(x, y, z)
    except OverflowError:
        # IEEE overflow returns infinity with the sign of the exact result
        from fractions import Fraction
        return math.inf if Fraction(x) * Fraction(y) + Fraction(z) > 0 else -math.inf
    except ValueError:
        return math.nan


def _check(got, want):
    got_f = got.view(np.float64)
    nan = np.isnan(want)
    assert np.all(np.isnan(got_f[nan]))
    mismatch = (got != _bits(want)) & ~nan
    assert not mismatch.any(), f"{mismatch.sum()} mismatches, first index {np.flatnonzero(mismatch)[:5]}"


def test_arithmetic_is_bit_exact():
    dev = _metal.test_device()
    rng = np.random.default_rng(0)
    n = 400_000
    a, b = _random_doubles(rng, n), _random_doubles(rng, n)
    c = _random_doubles(rng, n)
    # force near-cancellation for half of the fma cases
    near = rng.random(n) < 0.3
    with np.errstate(all="ignore"):
        c[near] = -(a[near] * b[near]) * (1 + rng.normal(size=near.sum()) * 1e-12)
    c[~np.isfinite(c)] = 1.0
    bufs = [dev.buffer(n * 8) for _ in range(3)]
    for buf, arr in zip(bufs, (a, b, c)):
        buf.view(np.uint64)[:n] = _bits(arr)
    out = dev.buffer(5 * n * 8)
    batch = _metal.Batch(dev)
    batch.dispatch("sf_test", n, bufs + [out], np.array([n], np.uint32).tobytes())
    batch.commit().wait()
    got = out.view(np.uint64, 5 * n).reshape(n, 5)
    with np.errstate(all="ignore"):
        want_fma = np.array([_fma(x, y, z) for x, y, z in zip(a, b, c)])
        _check(got[:, 0], want_fma)
        _check(got[:, 1], a * b)
        _check(got[:, 2], a + c)
        _check(got[:, 3], a - c)
        _check(got[:, 4], a / b)


def test_float_to_double_is_exact():
    dev = _metal.test_device()
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2**32, size=200_000, dtype=np.uint64).astype(np.uint32).view(np.float32)
    x = x[np.isfinite(x)]
    n = x.size
    inp, out = dev.buffer(n * 4), dev.buffer(n * 8)
    inp.view(np.float32)[:n] = x
    batch = _metal.Batch(dev)
    batch.dispatch("sf_from_float", n, [inp, out], np.array([n], np.uint32).tobytes())
    batch.commit().wait()
    assert np.array_equal(out.view(np.uint64, n), x.astype(np.float64).view(np.uint64))
