"""Multidimensional splines built from the one-dimensional ones (paper, Sec. 3.5).

interpolate_curve     one-to-p, parametric curves: S(t) in R^p with S(tau_i) = y_i, one spline per coordinate
interpolate_additive  p-to-one, additive models:   S(z) = w_1 S_1(z_1) + ... + w_p S_p(z_p), z in R^p

    t = np.linspace(0, 1, 30)
    curve = kdsplines.interpolate_curve(t, np.c_[np.cos(6 * t), np.sin(6 * t), t], degree=7)
    curve(0.5)                                   # a point in R^3

    X = np.random.default_rng(0).uniform(size=(50, 2))
    f = kdsplines.interpolate_additive(X, np.sin(X[:, 0]) + X[:, 1] ** 2, degree=5)
    f(X[0])                                      # the data value at X[0]
"""
import numpy as np

from .api import interpolate


def interpolate_curve(tau, points, degree=5, bc="natural", **options):
    """Parametric curve through points[i] at the parameter value tau[i]: one spline per coordinate.

    tau     increasing parameter values, shape (n,)
    points  the points, shape (n, p)
    All coordinates share the knots tau and the boundary orders, so they share the knot-derivative system; the C
    backend factorizes it once for all p coordinates.  Boundary values can differ per coordinate (an array with p
    entries, see interpolate).  Returns the spline of interpolate (a KDSpline, or a SciPy BSpline for the B-spline
    methods) whose values have shape (..., p); options go to interpolate."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError(f"points must have shape (n, p), got {points.shape}")
    return interpolate(tau, points, degree, bc, **options)


class AdditiveSpline:
    """S(z) = sum_r w_r S_r(z_r): one KDSpline S_r per coordinate r of z, with the weights w_r."""

    def __init__(self, components, weights):
        self.components = list(components)
        self.weights = np.asarray(weights, dtype=float)

    def __call__(self, z):
        """S at the points z, shape (..., p); the result has shape (...)."""
        z = self._points(z)
        return sum(w * s(z[..., r]) for r, (w, s) in enumerate(zip(self.weights, self.components)))

    def partial(self, z, r, nu=1):
        """The nu-th partial derivative with respect to coordinate r, w_r S_r^(nu)(z_r): the other terms of the sum
        do not depend on z_r."""
        return self.weights[r] * self.components[r](self._points(z)[..., r], nu)

    def _points(self, z):
        z = np.asarray(z, dtype=float)
        if z.ndim == 0 or z.shape[-1] != len(self.components):
            raise ValueError(f"z must have shape (..., {len(self.components)}), got {z.shape}")
        return z

    def __repr__(self):
        s = self.components[0]
        return f"AdditiveSpline(degree={getattr(s, 'degree', getattr(s, 'k', None))}, coordinates={len(self.components)})"


def interpolate_additive(X, y, degree=5, bc="natural", *, weights=None, **options):
    """Additive model S(z) = sum_r w_r S_r(z_r) through the points (X[i], y[i]).

    X        the points, shape (n, p); in every coordinate r the n values X[:, r] must be distinct, because they are
             the knots of S_r
    y        the values, shape (n,)
    weights  w_1 .. w_p, default 1/p each
    Each S_r interpolates the data along its coordinate, S_r(X[i, r]) = y[i].  Hence S(X[i]) = (w_1 + ... + w_p) y[i],
    and S interpolates the data exactly when the weights sum to 1, as the default ones do.  All S_r have the same
    degree and boundary conditions; options go to interpolate.  Returns an AdditiveSpline."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError(f"X must have shape (n, p) and y shape (n,), got {X.shape} and {y.shape}")
    p = X.shape[1]
    weights = np.full(p, 1.0 / p) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (p,):
        raise ValueError(f"weights must have {p} entries, got shape {weights.shape}")
    components = []
    for r in range(p):
        order = np.argsort(X[:, r], kind="stable")
        knots = X[order, r]
        if np.any(np.diff(knots) == 0):
            raise ValueError(f"coordinate {r} of X has repeated values; they would be repeated knots of S_{r}")
        components.append(interpolate(knots, y[order], degree, bc, **options))
    return AdditiveSpline(components, weights)
