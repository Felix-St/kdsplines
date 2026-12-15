"""Tests of the package interface: python -m pytest tests"""
import numpy as np
import pytest

import kdsplines
from kdsplines import core

BACKENDS = ["python"] + (["c"] if kdsplines.c_available() else [])
AVAILABLE = "c" if kdsplines.c_available() else "python"     # the default "c" needs the compiled library


def exact(x, y, d, bcl, bcr, xq, nu=0):
    return core.reference(x, y, d, bcl, bcr, xq, orders=[nu], n_pert=0)["ref"][0]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("d,bc", [(1, "natural"), (2, "natural"), (2, "clamped"), (3, "natural"), (5, "clamped"), (7, "natural"), (6, "natural"), (9, "clamped")])
def test_matches_exact_spline(backend, d, bc):
    x = np.sort(np.r_[0.0, np.random.default_rng(d).uniform(0, 2 * np.pi, 18), 2 * np.pi])
    y = np.sin(x)
    s = kdsplines.interpolate(x, y, degree=d, bc=bc, backend=backend)
    lo, ro = core.bc_orders(d, bc)
    xq = np.linspace(x[0], x[-1], 301)
    for nu in (0, 2):
        ref = exact(x, y, d, [(k, 0.0) for k in lo], [(k, 0.0) for k in ro], xq, nu)
        assert np.abs(s(xq, nu) - ref).max() <= 1e-11 * np.abs(ref).max()
    assert np.allclose(s(x), y, rtol=0, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_boundary_values_and_vector_data(backend):
    x = np.linspace(0, 1, 12)
    Y = np.stack([np.sin(3 * x), np.cos(3 * x)], axis=1)
    bc = ([(1, np.array([3.0, 0.0])), (2, 0.0)], [(1, 0.5), (2, np.array([-1.0, 1.0]))])
    s = kdsplines.interpolate(x, Y, degree=5, bc=bc, backend=backend)
    assert s(x).shape == (12, 2)
    assert np.allclose(s(0.0, 1), [3.0, 0.0]) and np.allclose(s(1.0, 1), [0.5, 0.5])
    assert np.allclose(s(1.0, 2), [-1.0, 1.0], atol=1e-9)
    for j in range(2):
        sj = kdsplines.interpolate(x, Y[:, j], degree=5, backend=backend,
                                   bc=([(1, [3.0, 0.0][j]), (2, 0.0)], [(1, 0.5), (2, [-1.0, 1.0][j])]))
        assert np.allclose(sj(x[:-1] + 0.03), s(x[:-1] + 0.03)[:, j], rtol=0, atol=1e-12)


def test_backends_agree_and_options():
    x = np.linspace(0, 10, 40)
    y = np.exp(-x / 3) * np.cos(x)
    xq = np.linspace(0, 10, 500)
    v = [kdsplines.interpolate(x, y, degree=9, backend=b)(xq) for b in BACKENDS]
    assert max(np.abs(a - v[0]).max() for a in v) < 1e-12
    for b in BACKENDS:
        a = kdsplines.interpolate(x, y, degree=9, method="kd", backend=b)(xq)
        assert np.abs(a - v[0]).max() < 1e-6
        a = kdsplines.interpolate(x, y, degree=9, backend=b, ir_steps=5)(xq)
        assert np.abs(a - v[0]).max() < 1e-12


@pytest.mark.parametrize("method", kdsplines.METHODS)
def test_methods_match_exact_spline_and_take_vector_data(method):
    x = np.sort(np.r_[0.0, np.random.default_rng(3).uniform(0, 2 * np.pi, 10), 2 * np.pi])
    Y = np.stack([np.sin(x), np.cos(x)], axis=1)
    xq = np.linspace(x[0], x[-1], 101)
    s = kdsplines.interpolate(x, Y, degree=5, bc="natural", method=method, backend=AVAILABLE)
    lo, ro = core.bc_orders(5, "natural")
    for j in range(2):
        ref = exact(x, Y[:, j], 5, [(k, 0.0) for k in lo], [(k, 0.0) for k in ro], xq)
        assert np.abs(s(xq)[:, j] - ref).max() <= 1e-11 * np.abs(ref).max()


def test_derivative_and_ppoly():
    x = np.linspace(-1, 2, 15)
    s = kdsplines.interpolate(x, x ** 3 - x, degree=5, backend=AVAILABLE)
    xq = np.linspace(-1, 2, 50)
    assert np.allclose(s.derivative(2)(xq), s(xq, 2))
    assert np.allclose(s.to_ppoly()(xq), s(xq))


@pytest.mark.parametrize("kwargs, msg", [(dict(x=[0, 1, 1, 2]), "strictly increasing"),
                                         (dict(y=[0, np.nan, 1, 2]), "finite"),
                                         (dict(bc=([(1, 0.0)], [])), "boundary conditions"),
                                         (dict(backend="gpu"), "backend"),
                                         (dict(ir_steps=-1), "ir_steps"),
                                         (dict(method="spline"), "method"),
                                         (dict(x=np.linspace(0, 1, 10), y=np.zeros(10), degree=21), "at least 11 knots")])
def test_invalid_input(kwargs, msg):
    args = dict(x=[0.0, 1.0, 2.0, 3.0], y=[0.0, 1.0, 0.0, 1.0], degree=3, bc="natural")
    args.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        kdsplines.interpolate(args.pop("x"), args.pop("y"), **args)


def test_default_backend_without_c_library(monkeypatch):
    monkeypatch.setattr(kdsplines.fast, "c_available", lambda: False)
    with pytest.raises(RuntimeError, match="not available"):
        kdsplines.interpolate([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0], degree=3)


@pytest.mark.parametrize("d,bc,knots", [(5, "natural", "random"), (13, "clamped", "equidistant"), (21, "natural", "random")])
def test_bspline_baseline_is_scipy(d, bc, knots):
    """The B-spline + IR baseline solves SciPy's system: without equilibration and refinement it is SciPy, bit for bit."""
    x, y, bcl, bcr = core.make_problem("sin", knots, 20, d, bc, seed=2)
    s = core.fit_scipy(x, y, d, bcl, bcr)
    b = core.fit_bspline(x, y, d, bcl, bcr, equilibrate=False, refine=0)
    assert np.array_equal(s.t, b.t) and np.array_equal(s.c, b.c)
