"""Interpolating splines of arbitrary degree in knot-derivative coordinates.

    import numpy as np, kdsplines
    x = np.linspace(0, 2 * np.pi, 20)
    s = kdsplines.interpolate(x, np.sin(x), degree=7, bc="natural")
    s(1.0), s(1.0, nu=2), s.derivative(3)

Methods: "kd+ir" (default), "kd", "bspline+ir", "scipy", "exact"; backends of the KD methods: "c" (compiled
library, default) and "python" (NumPy and LAPACK); see kdsplines.interpolate.  The Python implementation, the
B-spline baselines, and the exact reference spline are in kdsplines.core, the C backend in kdsplines.fast.  Parametric curves and additive models: interpolate_curve, interpolate_additive
(kdsplines.multidim)."""
from .api import BACKENDS, METHODS, KDSpline, interpolate
from .fast import c_available
from .multidim import AdditiveSpline, interpolate_additive, interpolate_curve

__version__ = "0.1.0a2"
__all__ = ["interpolate", "KDSpline", "METHODS", "BACKENDS", "c_available", "interpolate_curve", "interpolate_additive",
           "AdditiveSpline"]
