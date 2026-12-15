"""User interface: interpolate() and the spline it returns."""
import math

import numpy as np

from . import core, fast

METHODS = ("kd+ir", "kd", "bspline+ir", "scipy", "exact")
BACKENDS = ("c", "python")


class KDSpline:
    """Interpolating spline in piecewise power form: on [x_i, x_{i+1}],
    S(x) = sum_k c[i, k] (x - x_i)^k.  For vector-valued data, c has shape (n - 1, d + 1, q).
    Outside [x_0, x_{n-1}], the first and last pieces are extended."""

    def __init__(self, x, c):
        self.x = np.asarray(x, dtype=float)
        self.c = np.asarray(c, dtype=float)

    @property
    def degree(self):
        return self.c.shape[1] - 1

    def __call__(self, xq, nu=0):
        """Values (nu = 0) or the nu-th derivative at xq; shape xq.shape (+ (q,) for vector-valued data)."""
        xq = np.asarray(xq, dtype=float)
        flat = xq.ravel()
        if self.c.ndim == 2:
            return core.pp_eval(self.x, self.c, flat, nu).reshape(xq.shape)
        out = np.stack([core.pp_eval(self.x, self.c[:, :, j], flat, nu) for j in range(self.c.shape[2])], axis=-1)
        return out.reshape(xq.shape + (self.c.shape[2],))

    def derivative(self, nu=1):
        """The nu-th derivative as a spline of degree d - nu."""
        d = self.degree
        if nu > d:
            return KDSpline(self.x, np.zeros((self.c.shape[0], 1) + self.c.shape[2:]))
        k = np.arange(nu, d + 1)
        f = np.array([math.perm(int(j), nu) for j in k], dtype=float)
        f = f.reshape((1, -1) + (1,) * (self.c.ndim - 2))
        return KDSpline(self.x, self.c[:, nu:] * f)

    def to_ppoly(self):
        """The same spline as scipy.interpolate.PPoly."""
        from scipy.interpolate import PPoly
        return PPoly(np.moveaxis(self.c[:, ::-1], 1, 0), self.x)

    def __repr__(self):
        q = "" if self.c.ndim == 2 else f", {self.c.shape[2]} components"
        return f"KDSpline(degree={self.degree}, knots={len(self.x)}{q})"


def _conditions(bc, d):
    """(left orders, right orders, left values, right values); values are scalars or arrays."""
    if isinstance(bc, str):
        lo, ro = core.bc_orders(d, bc)
        return lo, ro, [0.0] * len(lo), [0.0] * len(ro)
    bcl, bcr = bc
    return [int(k) for k, _ in bcl], [int(k) for k, _ in bcr], [v for _, v in bcl], [v for _, v in bcr]


def interpolate(x, y, degree=5, bc="natural", *, method="kd+ir", backend="c", ir_steps=2):
    """Interpolating spline of the given degree through (x[i], y[i]).

    bc        "natural": derivatives of orders ceil(d/2) .. d-1 vanish at both ends (for odd d, the smoothest
              interpolant); "clamped": derivatives of orders 1 .. floor(d/2) vanish (for example, rest at both ends);
              or (bcl, bcr), lists of (order, value) at x[0] and x[-1] with d - 1 conditions in total.
              For vector-valued y, a value can be an array with one entry per component.
    method    "kd+ir" (default): knot-derivative coordinates, equilibration, ir_steps steps of iterative refinement
              "kd": knot-derivative coordinates, plain banded LU
              "bspline+ir": SciPy's B-spline collocation system, equilibration, ir_steps steps of refinement
              "scipy": scipy.interpolate.make_interp_spline
              "exact": B-spline collocation in exact rational arithmetic (FLINT), coefficients rounded once to
              double; its cost grows quickly with n and d
    backend   "c" (compiled library, default) or "python" (NumPy and LAPACK), for "kd+ir" and "kd"; without a
              built C library, pass "python".  The other methods ignore it.
    ir_steps  steps of iterative refinement of "kd+ir" and "bspline+ir" (default 2)
    y can have shape (n,) or (n, q); the q components share the knots and are fitted with one factorization by the
    C backend.  Raises ValueError for invalid input.
    Returns a KDSpline (piecewise power form) for "kd+ir", "kd" and "exact", and the scipy.interpolate.BSpline of
    the B-spline collocation for "bspline+ir" and "scipy", unconverted; both evaluate as s(x, nu)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if isinstance(ir_steps, bool) or not isinstance(ir_steps, (int, np.integer)) or ir_steps < 0:
        raise ValueError(f"ir_steps must be a non-negative integer, got {ir_steps!r}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vector = y.ndim == 2
    Y = y if vector else y[:, None]
    if Y.ndim != 2 or len(Y) != len(x):
        raise ValueError("y must have shape (n,) or (n, q) with n = len(x)")
    d = degree
    lo, ro, lv, rv = _conditions(bc, d)
    q = Y.shape[1]
    LV = np.stack([np.broadcast_to(np.asarray(v, float), (q,)) for v in lv], axis=1) if lv else np.zeros((q, 0))
    RV = np.stack([np.broadcast_to(np.asarray(v, float), (q,)) for v in rv], axis=1) if rv else np.zeros((q, 0))
    if sorted(lo) == sorted(core.bc_orders(d, "natural")[0]) and sorted(ro) == sorted(core.bc_orders(d, "natural")[1]) \
            and len(x) < -(-d // 2):
        # natural splines need n >= ceil(d/2) knots; with fewer, the system is singular, which rounding can hide
        raise ValueError(f"natural conditions of degree {d} need at least {-(-d // 2)} knots, got {len(x)}")
    cols = [(Y[:, j], list(zip(lo, LV[j])), list(zip(ro, RV[j]))) for j in range(q)]
    for yj, bcl, bcr in cols:                              # uniform validation and error messages
        core.check_problem(x, yj, d, bcl, bcr)
    if method in ("kd+ir", "kd"):
        ir = method == "kd+ir"
        steps = ir_steps if ir else 0
        if backend == "c":
            if not fast.c_available():
                raise RuntimeError('the C backend is not available (no wheel for this platform and no C compiler at '
                                   'installation); pass backend="python"')
            C = fast.fit_kd_c_multi(x, Y.T, d, lo, LV, ro, RV, refine=steps, equilibrate=ir)   # (q, n-1, d+1)
        else:
            C = np.stack([core.fit_kd(x, yj, d, bcl, bcr, equilibrate=ir, refine=steps) for yj, bcl, bcr in cols])
    elif method == "exact":
        ex = core.ExactBSpline(x, d, lo, ro)
        sols = ex.solve([ex.rhs(Y[:, j], LV[j], RV[j]) for j in range(q)])
        C = np.array([[[core.to_float(v) for v in row] for row in ex.power_form(c)] for c in sols])
    else:
        fit = (lambda yj, bcl, bcr: core.fit_bspline(x, yj, d, bcl, bcr, refine=ir_steps)) if method == "bspline+ir" \
            else (lambda yj, bcl, bcr: core.fit_scipy(x, yj, d, bcl, bcr))
        fits = [fit(yj, bcl, bcr) for yj, bcl, bcr in cols]
        if not vector:
            return fits[0]
        from scipy.interpolate import BSpline                # components share the knot vector
        return BSpline(fits[0].t, np.stack([s.c for s in fits], axis=1), d)
    return KDSpline(x, np.moveaxis(C, 0, -1) if vector else C[0])
