"""Tests of the parametric curves and additive models (kdsplines.multidim)."""
import numpy as np
import pytest

import kdsplines

BACKENDS = ["python"] + (["c"] if kdsplines.c_available() else [])
AVAILABLE = "c" if kdsplines.c_available() else "python"     # the default "c" needs the compiled library


@pytest.mark.parametrize("backend", BACKENDS)
def test_curve_passes_through_the_points_coordinatewise(backend):
    tau = np.linspace(0, 1, 25)
    P = np.c_[np.cos(6 * tau), np.sin(6 * tau), tau ** 2]
    curve = kdsplines.interpolate_curve(tau, P, degree=7, backend=backend)
    assert curve(tau).shape == (25, 3) and curve(0.5).shape == (3,)
    assert np.allclose(curve(tau), P, rtol=0, atol=1e-12)
    t = np.linspace(0, 1, 101)
    for r in range(3):                       # the same as one spline per coordinate
        s = kdsplines.interpolate(tau, P[:, r], degree=7, backend=backend)
        assert np.allclose(curve(t)[:, r], s(t), rtol=0, atol=1e-12)


def test_curve_checks_the_shape():
    with pytest.raises(ValueError, match="shape"):
        kdsplines.interpolate_curve(np.linspace(0, 1, 10), np.zeros(10))


@pytest.mark.parametrize("backend", BACKENDS)
def test_additive_model_interpolates_with_weights_summing_to_one(backend):
    X = np.random.default_rng(1).uniform(size=(30, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 - X[:, 2]
    f = kdsplines.interpolate_additive(X, y, degree=5, backend=backend)
    assert np.allclose(f(X), y, rtol=0, atol=1e-10)
    assert np.ndim(f(X[0])) == 0 and np.isclose(f(X[0]), y[0])
    g = kdsplines.interpolate_additive(X, y, degree=5, weights=[0.5, 0.3, 0.2], backend=backend)
    assert np.allclose(g(X), y, rtol=0, atol=1e-10)
    h = kdsplines.interpolate_additive(X, y, degree=5, weights=[1.0, 1.0, 1.0], backend=backend)
    assert np.allclose(h(X), 3 * y, rtol=0, atol=1e-10)          # S(X[i]) = (w_1 + ... + w_p) y[i]


def test_additive_model_terms_and_partial_derivatives():
    X = np.random.default_rng(2).uniform(size=(20, 2))
    y = X[:, 0] - 2 * X[:, 1]
    f = kdsplines.interpolate_additive(X, y, degree=3, weights=[0.25, 0.75], backend=AVAILABLE)
    z = np.array([[0.3, 0.6], [0.5, 0.1]])
    S0, S1 = f.components
    assert np.allclose(f(z), 0.25 * S0(z[:, 0]) + 0.75 * S1(z[:, 1]))
    assert np.allclose(f.partial(z, 1, nu=2), 0.75 * S1(z[:, 1], 2))
    assert repr(f) == "AdditiveSpline(degree=3, coordinates=2)"


@pytest.mark.parametrize("X, y, kwargs, msg", [
    (np.zeros((5, 2, 1)), np.zeros(5), {}, "shape"),
    (np.zeros((5, 2)), np.zeros(4), {}, "shape"),
    (np.c_[np.arange(5.0), [0, 1, 1, 2, 3]], np.zeros(5), {}, "coordinate 1"),
    (np.c_[np.arange(5.0), np.arange(5.0) ** 2], np.zeros(5), {"weights": [1.0]}, "weights"),
])
def test_additive_model_invalid_input(X, y, kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        kdsplines.interpolate_additive(X, y, degree=3, backend=AVAILABLE, **kwargs)


def test_additive_model_checks_the_points():
    f = kdsplines.interpolate_additive(np.c_[np.arange(6.0), np.arange(6.0) ** 2], np.arange(6.0), degree=3,
                                       backend=AVAILABLE)
    with pytest.raises(ValueError, match="shape"):
        f(np.zeros(3))
