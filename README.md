<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://felix-st.github.io/kdsplines/assets/kdsplines-logo-dark.svg">
    <img alt="kdsplines" src="https://felix-st.github.io/kdsplines/assets/kdsplines-logo.svg" width="640">
  </picture>
</p>

<p align="center"><b>Stable interpolating splines of arbitrary degree in knot-derivative representation</b></p>

**kdsplines** computes interpolating splines of any degree, on arbitrary knots, with any combination of
derivative boundary conditions. Instead of B-spline coefficients, the unknowns are the even-order derivatives of
the spline at the knots. Every polynomial piece follows from these values by explicit formulas, and the remaining
linear system is banded with bandwidth at most 3⌊d/2⌋ + 1. The spline interpolates the data by construction, and
the computation stays accurate at high degrees, where the standard B-spline collocation can become severely
ill-conditioned.

<p align="center">
  <img alt="Splines of degree 11 and 21 computed by SciPy and by kdsplines, compared with the exact spline"
       src="https://felix-st.github.io/kdsplines/assets/spline_comparison.svg" width="860">
</p>
<p align="center"><sub>Natural splines of degree 11 on irregular knots (left) and degree 21 on equidistant knots
(right). The reference spline is computed in exact rational arithmetic. The relative error of SciPy's
<code>make_interp_spline</code> is of the order 10³, that of kdsplines 10⁻¹⁵.</sub></p>

## Features

- **Any degree,** odd or even
- **Any knots,** in any units
- **Any derivative boundary conditions:** natural, clamped, or any combination at the two ends
- **Stable at high degrees**
- **Piecewise power form:** fast evaluation, derivatives, conversion to SciPy's `PPoly`
- **Parametric curves and additive models**
- **B-spline collocation, SciPy and an exact reference** in the same call, for comparison
- **C backend,** with a Python implementation of the same algorithm

## Installation

```bash
pip install --pre kdsplines
```

kdsplines requires Python 3.10 or later and depends on NumPy, SciPy and python-flint. Releases are currently
alpha versions, hence `--pre`. The development version installs directly from GitHub:

```bash
pip install "git+https://github.com/Felix-St/kdsplines.git"
```

**C backend.** The wheels on PyPI include the compiled C backend for Linux (x86_64, aarch64), macOS (Apple
silicon, Intel) and Windows (x64, ARM64), so no compiler is needed. It depends on nothing but the C standard
library. Elsewhere, and when installing from GitHub, pip compiles it if it finds a C compiler; otherwise kdsplines
installs without it, and you pass `backend="python"` (the default `"c"` raises an error).
`kdsplines.c_available()` reports whether the C backend is available.

## Quick start

```python
import numpy as np
import kdsplines

x = np.linspace(0, 2 * np.pi, 20)
s = kdsplines.interpolate(x, np.sin(x), degree=21, bc="natural")

s(1.0)                # value at x = 1
s(1.0, nu=2)          # second derivative
s.derivative(3)       # third derivative, as a spline of degree 18
s.to_ppoly()          # the same spline as scipy.interpolate.PPoly
s.c                   # power coefficients: s(t) = sum_k c[i, k] (t - x[i])^k on [x[i], x[i+1]]
```

## Usage

### `interpolate(x, y, degree=5, bc="natural", *, method="kd+ir", backend="c", ir_steps=2)`

| Parameter | Description |
|---|---|
| `x` | Knots, strictly increasing, shape `(n,)`. |
| `y` | Data, shape `(n,)`, or `(n, q)` for `q` components sharing the knots. |
| `degree` | Any degree d ≥ 1, odd or even. |
| `bc` | Boundary conditions: `"natural"`, `"clamped"`, or explicit derivative conditions (below). |
| `method` | `"kd+ir"` (default), `"kd"`, `"bspline+ir"`, `"scipy"`, or `"exact"` (below). |
| `backend` | `"c"` (default) or `"python"`, for the KD methods. Without a built C library, pass `"python"`. |
| `ir_steps` | Steps of iterative refinement of `"kd+ir"` and `"bspline+ir"` (default 2). |

It returns a `KDSpline` (a SciPy `BSpline` for the B-spline methods, see below). Invalid input raises `ValueError`: knots that are not finite or not strictly increasing,
non-finite data, and boundary orders that are wrong in number, range, or repeated.

### Boundary conditions

A spline of degree d has d − 1 degrees of freedom, which the boundary conditions fix:

| `bc` | Conditions | Example, d = 5 |
|---|---|---|
| `"natural"` | Derivatives of orders ⌈d/2⌉, …, d − 1 vanish at both ends. For odd d, this is the smoothest interpolant. | s‴ = s⁗ = 0 at both ends |
| `"clamped"` | Derivatives of orders 1, …, ⌊d/2⌋ vanish at both ends, e.g. a motion at rest. | s′ = s″ = 0 at both ends |
| `(bcl, bcr)` | Lists of `(order, value)` at `x[0]` and `x[-1]`, with orders in 1, …, d − 1 and d − 1 conditions in total. | see below |

For even degree, the d − 1 conditions cannot be split equally; `"natural"` and `"clamped"` then impose one more
condition at the left end. Explicit conditions cover any combination, for example a quintic trajectory with
prescribed velocity and acceleration at both ends:

```python
t = np.linspace(0.0, 2.0, 12)
q = np.sin(t)
bc = ([(1, 1.0), (2, 0.0)],          # s'(t0) = 1,  s''(t0) = 0
      [(1, np.cos(2.0)), (2, -np.sin(2.0))])
s = kdsplines.interpolate(t, q, degree=5, bc=bc)
```

### Vector-valued data and multidimensional splines

Data of shape `(n, q)` gives a spline with `q` components that share the knots and the boundary orders. Boundary
values can differ per component (an array with one entry per component). The C backend factorizes the system once
for all components. Two multidimensional constructions build on this (`kdsplines/multidim.py`):

```python
# One-to-p: parametric curve, one spline per coordinate
t = np.linspace(0, 1, 30)
curve = kdsplines.interpolate_curve(t, np.c_[np.cos(6 * t), np.sin(6 * t), t], degree=7)
curve(0.5)                                     # a point in R^3

# p-to-one: additive model S(z) = sum_r w_r S_r(z_r)
X = np.random.default_rng(0).uniform(size=(50, 2))
f = kdsplines.interpolate_additive(X, np.sin(X[:, 0]) + X[:, 1] ** 2, degree=5)
f(X[0]), f.partial(X[0], r=1)                  # value, partial derivative with respect to z_1
```

### Methods and backends

| `method` | Computation |
|---|---|
| `"kd+ir"` | Knot-derivative coordinates, power-of-two equilibration, banded LU with partial pivoting, and `ir_steps` steps of iterative refinement. |
| `"kd"` | Knot-derivative coordinates, plain banded LU. |
| `"bspline+ir"` | SciPy's B-spline collocation system, solved like `"kd+ir"`. |
| `"scipy"` | `scipy.interpolate.make_interp_spline`. |
| `"exact"` | B-spline collocation solved in rational arithmetic (FLINT), coefficients rounded to double once. Slow for large n and d (see below). |

The KD methods and `"exact"` return a `KDSpline`. `"bspline+ir"` and `"scipy"` return the
`scipy.interpolate.BSpline` of the collocation, unconverted, so that the baselines are exactly what B-spline
collocation gives; it evaluates the same way, `s(x, nu=k)`. The KD methods run on one of two backends, which
implement the same algorithm; their errors against the exact spline agree to rounding:

| `backend` | Implementation |
|---|---|
| `"c"` | Compiled C library: assembly in band storage, banded LU with partial pivoting written out for narrow bands, and the refinement. Several components with one factorization. |
| `"python"` | NumPy implementation with LAPACK's banded solver (`dgbtrf`/`dgbtrs`), used by the experiments in `reproduce/`. |

### Baselines and the exact reference

`kdsplines.core` contains the low-level versions of the methods, as used for the paper, and the exact reference
spline with its certified evaluation. Boundary conditions
are given as lists of `(order, value)`:

```python
from kdsplines import core

x = np.linspace(0, 2 * np.pi, 20); y = np.sin(x); d = 11
bcl, bcr = [(k, 0.0) for k in range(6, 11)], [(k, 0.0) for k in range(6, 11)]    # natural conditions
xq = np.linspace(0, 2 * np.pi, 201)

ev = core.fit_method("bspline_ir", x, y, d, bcl, bcr)      # "scipy", "bspline_ir", "kd" or "kd_ir"
ev(xq), ev(xq, 2)                                          # values and second derivatives
exact = core.reference(x, y, d, bcl, bcr, xq, orders=[0], n_pert=0)["ref"][0]
```

The exact spline is computed by B-spline collocation in rational arithmetic and rounded to double precision once.
Its cost grows roughly cubically with the number of knots (about two minutes for n = 2000, d = 5), so it serves for
validation, not for production use.

## Method

The method is explained on the [project page](https://felix-st.github.io/kdsplines/).

## Accuracy

<p align="center">
  <img alt="Relative maximum error against the degree for SciPy, B-spline collocation with refinement, and
            knot-derivative coordinates with and without refinement" src="https://felix-st.github.io/kdsplines/assets/accuracy.svg" width="860">
</p>
<p align="center"><sub>Relative maximum error against the exact spline on the random set of the paper (median and
interquartile range per degree); the dashed line is the inherent sensitivity of the problems to rounding of the
inputs. KD+IR is kdsplines with iterative refinement, the default.</sub></p>

With natural boundary conditions, B-spline collocation loses about one decimal digit per degree, while kdsplines
stays at the inherent sensitivity of the problem. The only setting in which B-spline collocation is competitive is
rough data (noise, random values) with clamped boundary conditions at high degree.

## Performance

| d = 21, sine data, equidistant knots, natural conditions | n = 20 | n = 200 | n = 2000 |
|---|---|---|---|
| backend `"python"` | 0.17 ms | 1.2 ms | 14 ms |
| backend `"c"` | 0.05 ms | 0.42 ms | 4.2 ms |
| SciPy `make_interp_spline` (B-spline collocation) | 0.09 ms | 0.19 ms | 1.1 ms |

Single core of an Intel Core Ultra 9 285K, called from Python. The knot-derivative system requires about d/2 times
as many operations as B-spline collocation, so SciPy fits faster for many knots. kdsplines fits faster for few
knots, and it evaluates faster because it returns the power form instead of a B-spline (about four times faster
than SciPy's B-spline at d = 21).

## Testing

```bash
pip install ".[test]"
python -m pytest tests
```

Besides unit tests against the exact spline, `tests/test_golden.py` compares everything the package computes on a
fixed set of problems with a recording in `tests/golden/`, bit for bit, so that any change of results is detected.
Exact results are compared on every platform, floating-point results only on the platform and library versions of
the recording (`python tests/make_golden.py --force "reason"` records a new baseline).

## Reproducing the paper

[`reproduce/`](https://github.com/Felix-St/kdsplines/tree/main/reproduce) runs every experiment of the paper and makes every figure, table, and number quoted in
the text from the results:

```bash
cd reproduce
pip install -r requirements.txt          # the exact versions used for the paper
./run_all.sh                             # every experiment, then figures.py
```

MATLAB and Maple are not run: their results are stored in `reproduce/commercial/`, together with the code that
produced them. [`reproduce/README.md`](https://github.com/Felix-St/kdsplines/blob/main/reproduce/README.md) lists which script produces which part of the paper and
how long it takes.

## Repository structure

| Path | Content |
|---|---|
| `kdsplines/` | The package: `interpolate` and `KDSpline` (`api.py`); the Python implementation, the B-spline baselines and the exact reference (`core.py`); the C backend (`fast.py`); parametric curves and additive models (`multidim.py`) |
| `cpp/` | The C backend `kd_fast.c` |
| `splines.py` | A generic implementation in exact arithmetic, which cross-checks the exact reference (`tests/test_golden.py`) |
| `tests/` | Unit tests and the golden-master recording |
| `reproduce/` | The experiments, figures, and tables of the paper |

## License

BSD 3-Clause License, see [`LICENSE`](https://github.com/Felix-St/kdsplines/blob/main/LICENSE). The banded LU of the C backend is translated from LAPACK
(DGBTF2, DGBTRS); its license is in [`LICENSE-LAPACK`](https://github.com/Felix-St/kdsplines/blob/main/LICENSE-LAPACK).

## Citation

If you use kdsplines, please cite the accompanying paper, available as a preprint on
[arXiv](https://arxiv.org/abs/2612.27176).

> Philipp Hartmann\*, Felix Störck\*, Jannick Stranghöner, Barbara Hammer, and Klaus Neumann.
> *kdsplines: Stable Computation of Interpolating Splines in Knot-Derivative Representation.*
> arXiv:2612.27176, 2026. (\*Equal contribution)

```bibtex
@misc{hartmann_2026_kdsplines,
      title={kdsplines: Stable Computation of Interpolating Splines in Knot-Derivative Representation}, 
      author={Philipp Hartmann and Felix Störck and Jannick Stranghöner and Barbara Hammer and Klaus Neumann},
      year={2026},
      eprint={2612.27176},
      archivePrefix={arXiv},
      primaryClass={cs.MS},
      url={https://arxiv.org/abs/2612.27176}, 
}
```
