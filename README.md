# sklearn-metal-forest

Train scikit-learn `RandomForestRegressor` and `DecisionTreeRegressor` models on
the Apple GPU (Metal) with **bit-identical** results: the same tree structure,
split thresholds, node values and impurities as scikit-learn 1.10.0 on macOS
arm64, down to the last bit of every float64.

```python
import sklearn_metal_forest as smf

forest = smf.RandomForestRegressor(n_estimators=64, max_depth=12, min_samples_leaf=10,
                                   max_features=1.0, random_state=0)
forest.fit(X, Y, sample_weight=w)   # trees are built on the GPU
forest.predict(X_new)               # a normal scikit-learn forest from here on
```

The estimators are subclasses of scikit-learn's own classes. scikit-learn still
validates the input, draws the bootstrap samples and seeds every tree; only the
Cython tree builder is replaced. The fitted `estimators_` are ordinary
`sklearn.tree.DecisionTreeRegressor` objects, so prediction, pickling,
`feature_importances_` and OOB scores work unchanged.

> **Status: research prototype.** Correctness is the strong part; speed is not.
> On current Apple GPUs the exact path is slower than scikit-learn on the CPU
> (see [Performance](#performance) and [Why it is slow](#why-it-is-slow)).

## Deterministic histogram forest: the same model on every device

`HistRandomForestRegressor` / `HistDecisionTreeRegressor` trade bit-identity
*with scikit-learn's exact splitter* for something more useful in practice:
**the fitted model is bit-identical on every machine and backend** — CPU on
macOS or Linux (x86-64 or arm64), Apple GPU, NVIDIA GPU — and training is
several times faster than scikit-learn on the CPU.

```python
forest = smf.HistRandomForestRegressor(n_estimators=64, max_depth=12, min_samples_leaf=10,
                                       max_features=1.0, random_state=0)
forest.hist_options = {"backend": "auto"}   # "auto" (CUDA if present, else CPU), "cpu", "cuda", "metal"
forest.fit(X, Y, sample_weight=w)
```

How every source of floating-point disagreement is removed:

* **Bins without arithmetic.** Each feature gets at most 256 bins whose edges
  are values picked by integer positions in the sorted column.
* **Integer sums.** Targets and weights are converted once to 64-bit
  fixed-point integers. All node and histogram sums are integer sums, so the
  order of accumulation (threads, atomics, devices) cannot change them. With
  bootstrap the tree weights are integer counts and the sums are exact.
* **One scoring rule.** A split's score is evaluated in binary64 by a single
  fixed sequence of correctly rounded operations, never fused (`SPEC` in
  `_hist_core.py`), with first-best tie breaking.
* **Host-side outputs.** Node values and impurities are computed from the
  integer sums by the same NumPy code everywhere.

Work is divided by what each unit does well: the GPU builds the integer
histograms of large nodes, the CPU (numba, all cores) handles small nodes and
scans every histogram, and the share given to the GPU is re-balanced from the
measured throughput of both. Because histograms are integers, the result does
not depend on how the work was split.

Verified: the test suite compares every backend with a pure-Python reference
bit for bit; `tests/cross_device.py` trained the same forests on a Mac mini
(M1: CPU, CPU+GPU), a MacBook Air (M5: CPU, CPU+GPU) and a Linux PC (x86-64
CPU, CPU+GTX 750 via CUDA) and all six results were identical, node by node
and prediction by prediction. Inputs must themselves be identical: building
targets with BLAS (`X @ beta`) already differs in the last bit across
platforms.

Speed on synthetic data shaped like a weighted 34-output problem (770,293
rows x 63 features x 34 outputs, `max_depth=12`, `min_samples_leaf=10`,
`max_features=1.0`, bootstrap, 8 trees, machines also running other jobs):

| Machine | scikit-learn (exact) | Histogram forest, CPU | Histogram forest, CPU + GPU |
|---|---|---|---|
| Mac mini M1, 4 threads | about 91 s ¹ | 28 s | slower (M1 GPU) ² |
| Linux AMD FX-4300, 2 threads | — | 174 s | 155 s (GTX 750) |

¹ Measured with 4 trees (45.5 s) and doubled.
² Building histograms is limited by memory bandwidth and by scatter-add
latency. On Apple silicon the GPU shares the CPU's memory, so the GPU adds
little; on the M1 it is slower than the CPU and should not be used. The M5 GPU
is about five times faster than the M1 GPU and helps when the CPU is busy with
other work. A discrete GPU with its own memory (GTX 750) adds about 13 %.

The results differ from scikit-learn's exact splitter because thresholds are
restricted to bin edges. Prediction differences are of the same order as
changing the random seed, typically somewhat larger (up to about twice the
seed-to-seed difference at 64 trees in our tests), with essentially unchanged
held-out error.

## Install

```bash
pip install git+https://github.com/The-Aries/sklearn-metal-forest
```

Requirements: macOS on Apple silicon, Python 3.10+, `scikit-learn==1.10.0`,
`pyobjc-framework-Metal`. No compiler is needed: the Metal kernels are compiled
at run time.

## What is supported

The GPU path covers `criterion="squared_error"` (and the deprecated
`"friedman_mse"` alias), dense `float32`-convertible input without missing
values, up to 128 outputs, `sample_weight`, `bootstrap`, `max_samples`,
`max_features` (any value), `max_depth`, `min_samples_split`,
`min_samples_leaf`, `min_weight_fraction_leaf`, `min_impurity_decrease`,
`ccp_alpha`, `oob_score` and `warm_start`.

Anything else (other criteria, `max_leaf_nodes`, `monotonic_cst`, missing values,
categorical features, sparse input, another scikit-learn version, no Metal
device) falls back to scikit-learn's CPU builder with a `RuntimeWarning`. The
attribute `metal_backend_` tells which path was used.

## How bit-identical replay works

scikit-learn's tree builder is deterministic, so the GPU replays it operation by
operation:

* **binary64 on a GPU without binary64.** Apple GPUs have no float64 hardware.
  `kernels/softfloat.metal` implements IEEE 754 binary64 `fma`, `+`, `-`, `*`
  and `/` with integer operations and round-to-nearest-even, including
  subnormals. It is tested bit for bit against the CPU on 400 000 random cases.
* **The compiler's choices are replayed too.** Whether `a + b * c` is rounded
  once (fused multiply-add) or twice is decided by the C compiler, not by the
  source code. The macOS arm64 wheel fuses the `update` loop and `init`, but its
  vectorised `proxy_impurity_improvement` uses separate multiply and add for the
  first `4*floor(K/4)` outputs, and the weighted `children_impurity` loop does the
  same for the first `8*floor(K/8)` outputs. The kernels follow the disassembly
  exactly.
* **Same sample order.** Ties in a feature are ordered by scikit-learn's
  unstable introsort, and that order changes the floating-point sums. A feature
  without ties has a unique sorted order, so the GPU keeps presorted lists and
  only replays introsort, sequentially, for tied features, starting from the
  order left by the previous feature exactly as scikit-learn does.
* **Same random numbers.** The xorshift generator, the Fisher–Yates feature
  sampling and the constant-feature bookkeeping run per tree on the GPU in the
  original depth-first node order.
* **Speculation with verification.** The impurity sums are long sequential
  chains that only affect stored impurities and two rarely binding leaf tests.
  They are computed after the tree is built, from archived node orders, and
  every speculative decision is checked. A tree that fails the check is rebuilt
  in synchronous mode.

The test suite (`pytest`) compares every node field and value bit for bit with
scikit-learn across single- and multi-output targets, weights, tied, discrete,
duplicated, constant and nearly constant features, signed zeros, all supported
parameters, forests with bootstrap, OOB scores and warm start.

## Performance

Synthetic data shaped like a weighted 34-output problem (one third of the
features discrete with many ties), `max_features=1.0`, `min_samples_leaf=10`,
`max_depth=12` unless noted. GPU runs on a MacBook Air (M5, 10-core GPU) that
was also running unrelated CPU jobs; the scikit-learn reference ran on a Mac
mini (M1) with 4 threads. Both use the same macOS arm64 wheel, so their trees
are comparable bit for bit.

| Workload | GPU (M5) | scikit-learn CPU (M1, 4 threads) | Bit-identical trees |
|---|---|---|---|
| 770,293 rows × 63 features × 34 outputs, 4 trees | 1,552 s ¹ | 45.5 s | 4 / 4 (31,782 nodes) |
| 100,000 rows × 63 features × 34 outputs, 64 trees | 643 s | 85 s | 64 / 64 (324,332 nodes) |
| 50,000 rows × 20 features × 34 outputs, 8 trees, depth 8 | 11.8 s | 1.07 s ² | 8 / 8 |

¹ Measured with the version before the trailing-chain optimisation; only 4
trees fit in one batch, so GPU occupancy was low.
² scikit-learn on the same M5 machine, all cores.

Peak resident memory of the GPU run at full size was 2.3 GB. In short: the
results are exact, and the GPU is currently about 8× (64-tree batch) to 34×
(4-tree batch) slower than four CPU threads.

Reproduce with `benchmarks/benchmark.py`.

## Why it is slow

Exact replay forces the GPU to do exactly the work scikit-learn does, in the
same order, in emulated binary64:

* One emulated fused multiply-add costs about 1.7 µs of latency and peaks at
  about 1.9 × 10⁹ operations per second on an M1 GPU with 65 536 threads. A
  CPU core does a native one in a few nanoseconds.
* Each running sum must be accumulated sequentially, because floating-point
  addition is not associative. Parallelism therefore comes only from
  (tree × feature × output) chains, never from splitting a sum.
* At full occupancy the whole M1 GPU delivers roughly the binary64 throughput
  that scikit-learn achieves on a few CPU cores. In practice occupancy is lower.

A GPU forest that is fast on Apple silicon has to give up bit-identical
results (for example float32 histograms, as in other GPU tree libraries). This
project deliberately chose the opposite trade-off.

## Licence

BSD 3-Clause. The algorithms are ports of scikit-learn's BSD-licensed code; see
`LICENSE`.
