"""
Methods and exact reference for the spline benchmarks (Python and NumPy).

Methods (all float64):
  scipy            scipy.interpolate.make_interp_spline, as shipped
  bspline_ir       SciPy's B-spline collocation system (d + 1 coincident end knots), reimplemented and
                   solved like kd_ir: power-of-two equilibration + 2 steps of iterative refinement
  kd               knot-derivative coordinates, plain banded LU
  kd_ir            knot-derivative coordinates, equilibration + 2 refinement steps

Exact reference:
  The B-spline collocation system with coincident end knots, built and solved in exact
  rational arithmetic (FLINT). It shares no code with the knot-derivative method.
  Every reference value is the exact value rounded once to the nearest double, certified by
  ball arithmetic (reference()).

Boundary conditions are given SciPy-style: bcl = [(order, value), ...] at x_1,
bcr = [(order, value), ...] at x_n, with len(bcl) + len(bcr) = d - 1.

The C implementation of fit_kd: kdsplines/fast.py.
"""
import math
from functools import lru_cache

import flint
import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.linalg import lapack
from scipy.sparse import csr_matrix

ARB_PREC = 512
flint.ctx.prec = ARB_PREC
U = 2.0 ** -53  # unit roundoff


# --------------------------------------------------------------------------------------
# Boundary conditions and test functions
# --------------------------------------------------------------------------------------
def bc_orders(d, kind):
    """Derivative orders (left, right) for the classical boundary conditions."""
    m = d // 2
    if kind == "natural":            # orders ceil(d/2) .. d-1 at both ends
        left = list(range((d + 1) // 2, d))
        right = list(range((d + 1) // 2, d))
        if d % 2 == 0:               # even degree: one condition too many, drop the lowest on the right
            right = right[1:]
    elif kind == "clamped":          # orders 1 .. floor(d/2) at both ends
        left = list(range(1, m + 1))
        right = list(range(1, m + 1)) if d % 2 else list(range(1, m))
    else:
        raise ValueError(kind)
    return left, right


def check_problem(x, y, d, bcl, bcr):
    """
    Validate an interpolation problem; raise ValueError with a specific message instead of returning NaN.
    Requires: integer d >= 1; at least two strictly increasing, finite knots; finite data of the same length;
    boundary conditions (order, value) with integer orders 1..d-1, no order twice at the same end, finite values,
    and len(bcl) + len(bcr) = d - 1.
    """
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"degree must be an integer >= 1, got {d!r}")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("x must be a one-dimensional array with at least two knots")
    if y.shape != x.shape:
        raise ValueError(f"x and y must have the same length, got {len(x)} and {y.size}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite (no NaN or inf)")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing (no duplicate or unsorted knots)")
    for name, bcs in (("bcl", bcl), ("bcr", bcr)):
        orders = []
        for item in bcs:
            k, v = item
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= d - 1:
                raise ValueError(f"{name}: derivative orders must be integers in 1..{d - 1}, got {k!r}")
            if not np.isfinite(float(v)):
                raise ValueError(f"{name}: boundary value of order {k} is not finite")
            orders.append(int(k))
        if len(set(orders)) != len(orders):
            raise ValueError(f"{name}: an order is prescribed twice at the same end")
    if len(bcl) + len(bcr) != d - 1:
        raise ValueError(f"degree {d} needs d - 1 = {d - 1} boundary conditions, got {len(bcl) + len(bcr)}")
    return x, y


def deriv(fname, k, x):
    """k-th derivative of the test function at x (float)."""
    if fname == "sin":
        return [np.sin, np.cos, lambda z: -np.sin(z), lambda z: -np.cos(z)][k % 4](x)
    if fname == "exp":
        return np.exp(x)
    raise ValueError(fname)


def make_problem(fname, knots, n, d, bc, seed=0, a=0.0, b=2 * np.pi):
    """Knots, data and boundary conditions for one test case."""
    rng = np.random.default_rng(seed)
    if knots == "equidistant":
        x = np.linspace(a, b, n)
    elif knots == "random":          # sorted uniform draws: harsh, spacing ratios of 100-1000s occur
        x = np.sort(np.r_[a, rng.uniform(a, b, n - 2), b])
    elif knots == "jittered":        # milder: equidistant, interior knots shifted by up to +-40% of h
        x = np.linspace(a, b, n)
        x[1:-1] += rng.uniform(-0.4, 0.4, n - 2) * (b - a) / (n - 1)
    else:
        raise ValueError(knots)
    if fname == "random":
        y = np.random.default_rng(seed + 10_000).standard_normal(n)
        dv = lambda k, z: 0.0
    else:
        y = deriv(fname, 0, x)
        dv = lambda k, z: float(deriv(fname, k, z))
    ol, orr = bc_orders(d, bc) if isinstance(bc, str) else bc
    if bc == "natural":
        bcl, bcr = [(k, 0.0) for k in ol], [(k, 0.0) for k in orr]
    else:
        bcl, bcr = [(k, dv(k, x[0])) for k in ol], [(k, dv(k, x[-1])) for k in orr]
    return x, y, bcl, bcr


# --------------------------------------------------------------------------------------
# Banded LU with optional power-of-two equilibration and iterative refinement
# --------------------------------------------------------------------------------------
def _pow2_scale(v):
    """Power of two s with s * v in [0.5, 1) (exact scaling)."""
    v = np.where(v > 0, v, 1.0)
    _, e = np.frexp(v)
    return np.ldexp(1.0, -e)


def banded_solve(A, b, band, equilibrate=True, refine=2):
    """
    Solve A x = b, A a scipy sparse matrix with a narrow band, by LAPACK dgbtrf/dgbtrs, with power-of-two
    equilibration and `refine` steps of fixed-precision iterative refinement.
    band: (kl, ku) of the band storage passed to LAPACK.  LAPACK's rounding depends on it, so B-spline collocation
    passes SciPy's (d, d) to factor exactly as make_interp_spline does.
    """
    A = csr_matrix(A)
    A.sum_duplicates()
    N = A.shape[0]
    r = _pow2_scale(np.abs(A).max(axis=1).toarray().ravel()) if equilibrate else np.ones(N)
    As = csr_matrix(A.multiply(r[:, None]))
    c = _pow2_scale(np.abs(As).max(axis=0).toarray().ravel()) if equilibrate else np.ones(N)
    As = csr_matrix(As.multiply(c[None, :])).tocoo()
    kl, ku = band
    ab = np.zeros((2 * kl + ku + 1, N))
    ab[kl + ku + As.row - As.col, As.col] = As.data
    lu, piv, info = lapack.dgbtrf(ab, kl, ku)
    if info > 0:
        raise np.linalg.LinAlgError("singular matrix (exact zero pivot)")

    def solve(rhs):
        z, _ = lapack.dgbtrs(lu, kl, ku, (r * rhs)[:, None], piv)
        return c * z[:, 0]

    x = solve(b)
    for _ in range(int(refine)):
        x = x + solve(b - A @ x)
    return x


# --------------------------------------------------------------------------------------
# Knot-derivative coordinates (the method of the paper)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def kd_tables(d):
    """
    Exact local formulas for degree d, rounded once to float64.

    With t = (x - x_i)/h and b_k = a_{i,k} h^k, the scaled local unknowns are
      E = [h^{2j} D_{i,j}]_{j=0..m}  ++  [h^{2j} D_{i+1,j}]_{j=0..mR}
    (mR = m for odd d, m-1 for even d) and b = R E with a rational matrix R.
    Returns R, RP[k] (row giving h^k s_i^{(k)}(x_{i+1})), RL[k] (h^k s_i^{(k)}(x_i)),
    and for each local column its knot side (0 = left, 1 = right) and order j.
    """
    m, mR = d // 2, (d // 2 if d % 2 else d // 2 - 1)
    L = (m + 1) + (mR + 1)
    assert L == d + 1
    M = flint.fmpq_mat(d + 1, d + 1)
    row = 0
    for j in range(m + 1):                         # left:  (2j)! b_{2j} = E_L,j
        M[row, 2 * j] = math.factorial(2 * j)
        row += 1
    for j in range(mR + 1):                        # right: sum_k k!/(k-2j)! b_k = E_R,j
        for k in range(2 * j, d + 1):
            M[row, k] = math.perm(k, 2 * j)
        row += 1
    R = M.inv()                                    # (d+1) x L, exact
    Rq = [[R[i, j] for j in range(L)] for i in range(d + 1)]
    RP = [[sum((math.perm(l, k) * Rq[l][c] for l in range(k, d + 1)), flint.fmpq(0))
           for c in range(L)] for k in range(d + 1)]
    RL = [[math.factorial(k) * Rq[k][c] for c in range(L)] for k in range(d + 1)]
    tofl = lambda T: np.array([[float(v) for v in row_] for row_ in T])
    side = np.array([0] * (m + 1) + [1] * (mR + 1))
    jcol = np.array(list(range(m + 1)) + list(range(mR + 1)))
    return dict(R=tofl(Rq), RP=tofl(RP), RL=tofl(RL), side=side, jcol=jcol, m=m, mR=mR)


@lru_cache(maxsize=64)
def _pattern(n, d, lorders, rorders):
    """Index structure of the knot-derivative system for these sizes, as flat arrays.

    Unknowns: the knot derivatives D[p, j] (even order 2j at knot p) not fixed by the data or by even-order
    boundary conditions, ordered by knot, then j (which makes the matrix banded).  Rows: odd-order boundary
    conditions at x_1, continuity of the odd-order derivatives at the interior knots, odd-order boundary conditions
    at x_n."""
    T = kd_tables(d)
    m, side, jcol = T["m"], T["side"], T["jcol"]
    L = d + 1
    known = np.zeros((n, m + 1), bool)
    known[:, 0] = True
    if d % 2 == 0:
        known[n - 1, m] = True
    oddL = [(q, k) for q, k in enumerate(lorders) if k % 2]
    oddR = [(q, k) for q, k in enumerate(rorders) if k % 2]
    for q, k in enumerate(lorders):
        if k % 2 == 0:
            known[0, k // 2] = True
    for q, k in enumerate(rorders):
        if k % 2 == 0:
            known[n - 1, k // 2] = True
    var = -np.ones((n, m + 1), int)
    var[~known] = np.arange((~known).sum())
    N = int((~known).sum())
    odd_ks = np.arange(1, d, 2)
    mo = len(odd_ks)
    if len(oddL) + (n - 2) * mo + len(oddR) != N:
        raise ValueError(f"system not square; need len(bcl)+len(bcr) = d-1")
    # known values: index into the vector K = [y_0 .. y_{n-1}, lvals..., rvals..., 0]
    src = np.full((n, m + 1), -1, int)
    src[:, 0] = np.arange(n)
    for q, k in enumerate(lorders):
        if k % 2 == 0:
            src[0, k // 2] = n + q
    for q, k in enumerate(rorders):
        if k % 2 == 0:
            src[n - 1, k // 2] = n + len(lorders) + q
    if d % 2 == 0:
        src[n - 1, m] = n + len(lorders) + len(rorders)          # the zero entry
    # entries: (row, piece, table, k, column c, sign)
    R_, P_, K_, C_, S_ = [], [], [], [], []
    def add(rows, pieces, tab, k, sign):
        coef = T[tab][k]
        for c in np.nonzero(coef)[0]:
            R_.append(rows); P_.append(pieces); K_.append(np.full(len(rows), k)); C_.append(np.full(len(rows), c))
            S_.append(np.full(len(rows), sign * coef[c]))
    for q, (_, k) in enumerate(oddL):
        add(np.array([q]), np.array([0]), "RL", k, 1.0)
    p = np.arange(1, n - 1)
    for q, k in enumerate(odd_ks):
        rows = len(oddL) + (p - 1) * mo + q
        add(rows, p - 1, "RP", k, 1.0)
        add(rows, p, "RL", k, -1.0)
    off = len(oddL) + (n - 2) * mo
    for q, (_, k) in enumerate(oddR):
        add(np.array([off + q]), np.array([n - 2]), "RP", k, 1.0)
    if not R_:                                                   # d = 1: no unknowns, every D is known
        R_, P_, K_, C_ = ([np.zeros(0, int)] for _ in range(4))
        S_ = [np.zeros(0)]
    rows, pieces, ks, cs, coefs = (np.concatenate(v) for v in (R_, P_, K_, C_, S_))
    knot, j = pieces + side[cs], jcol[cs]
    expo = 2 * j - ks                                            # h^expo of the piece
    v = var[knot, j]
    unk = v >= 0
    # matrix entries; duplicates (D_p from pieces p-1 and p) are summed by bincount
    mr, mc = rows[unk], v[unk]
    kl, ku = int((mr - mc).max(initial=0)), int((mc - mr).max(initial=0))
    W, ldab = kl + ku + 1, 2 * kl + ku + 1
    lin = (kl + ku + mr - mc) + mc * ldab                        # LAPACK band storage (F-order ldab x N)
    rlin = mr * W + (mc - mr + kl)                               # row-major band: Rb[i, s] = A(i, i - kl + s)
    # row of every element of the lower (kl + ku + 1) x N part of the LAPACK band (out-of-range rows: any valid row,
    # the element is zero)
    rowof = np.clip(np.arange(N)[None, :] + np.arange(W)[:, None] - ku, 0, N - 1)
    bnd = dict(N=N, kl=kl, ku=ku, lin=lin, rlin=rlin, rowof=rowof, coef=coefs[unk], hidx=None,
               piece=pieces[unk], expo=expo[unk],
               rrow=rows[~unk], rcoef=coefs[~unk], rpiece=pieces[~unk], rexpo=expo[~unk], rsrc=src[knot, j][~unk],
               bcrow=np.r_[np.arange(len(oddL)), off + np.arange(len(oddR))].astype(int),
               bcsrc=np.r_[[n + q for q, _ in oddL], [n + len(lorders) + q for q, _ in oddR]].astype(int),
               var=var, known=known, src=src)
    # flat indices into H (rows e + d, columns pieces) for the matrix and right-hand-side terms
    bnd["hidx"] = (expo[unk] + d) * (n - 1) + pieces[unk]
    bnd["rhidx"] = (expo[~unk] + d) * (n - 1) + pieces[~unk]
    unkn = (var >= 0).ravel()
    bnd["unk_flat"], bnd["known_flat"], bnd["known_src"] = unkn, ~unkn, src.ravel()[~unkn]
    # coefficients: a[i, k] = sum_c R[k, c] h_i^(2 jcol[c] - k) D(i + side[c], jcol[c])
    bnd["loc"] = np.stack([np.arange(n - 1) + side[c] for c in range(L)], 1) * (m + 1) + jcol[None, :]
    bnd["cexpo"] = 2 * jcol[None, :] - np.arange(d + 1)[:, None]  # (d+1) x L
    return bnd


def fit_kd(x, y, d, bcl, bcr, equilibrate=True, refine=2):
    """Knot-derivative method: local power coefficients a[i, k] of (x - x_i)^k, shape (n - 1, d + 1).

    The pattern of the system is cached per (n, d, boundary orders); a fit is a few vectorized operations and
    LAPACK dgbtrf/dgbtrs (no other BLAS calls, which may start threads)."""
    x, y = check_problem(x, y, d, bcl, bcr)
    n = len(x)
    S = _pattern(n, d, tuple(k for k, _ in bcl), tuple(k for k, _ in bcr))
    N, kl, ku = S["N"], S["kl"], S["ku"]
    W, ldab = kl + ku + 1, 2 * kl + ku + 1
    h = np.diff(x)
    H = h[None, :] ** np.arange(-d, d + 1)[:, None]                 # (2d+1) x (n-1), as h ** e in core
    Hf = H.ravel()
    K = np.r_[y, [v for _, v in bcl], [v for _, v in bcr], 0.0]
    vals = S["coef"] * Hf[S["hidx"]]
    ab = np.bincount(S["lin"], weights=vals, minlength=ldab * N).reshape(N, ldab).T      # F-order, unscaled
    Rb = np.bincount(S["rlin"], weights=vals, minlength=W * N).reshape(N, W)            # row-major band copy
    rhs = -np.bincount(S["rrow"], weights=S["rcoef"] * Hf[S["rhidx"]] * K[S["rsrc"]], minlength=N).astype(float)
    rhs[S["bcrow"]] += K[S["bcsrc"]]
    z = np.zeros(0)                                               # d = 1: nothing to solve
    if N:
        # equilibration (powers of two): row maxima, then column maxima of the row-scaled matrix
        sub = ab[kl:]                                                 # A(j + t - ku, j) = sub[t, j]
        if equilibrate:
            r = _pow2_scale(np.abs(Rb).max(axis=1))
            sub *= r[S["rowof"]]
            c = _pow2_scale(np.abs(sub).max(axis=0))
            sub *= c[None, :]
        else:
            r = c = np.ones(N)
        lu, piv, info = lapack.dgbtrf(ab, kl, ku, overwrite_ab=1)
        if info > 0:
            raise np.linalg.LinAlgError("singular matrix (exact zero pivot)")

        def solve(v):
            z, _ = lapack.dgbtrs(lu, kl, ku, r * v, piv)
            return c * z

        z = solve(rhs)
        zpad = np.zeros(N + kl + ku)
        win = np.lib.stride_tricks.sliding_window_view(zpad, W)      # win[i, s] = z[i - kl + s]
        for _ in range(refine):                                       # residual with the unscaled matrix
            zpad[kl:kl + N] = z
            z = z + solve(rhs - np.einsum("ij,ij->i", Rb, win))
    D = np.empty(S["var"].size)
    D[S["unk_flat"]] = z
    D[S["known_flat"]] = K[S["known_src"]]
    Dloc = D[S["loc"]]                                            # (n-1) x L
    G = Dloc[None, :, :] * H[S["cexpo"] + d].transpose(0, 2, 1)  # (d+1) x (n-1) x L: h^(2j-k) D
    return np.matmul(G, kd_tables(d)["R"][:, :, None])[:, :, 0].T


def pp_eval(x, a, xq, k=0):
    """Evaluate the k-th derivative of the piecewise power form by Horner's scheme."""
    n1, d = a.shape[0], a.shape[1] - 1
    xq = np.asarray(xq, float)
    if k > d:
        return np.zeros_like(xq)
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n1 - 1)
    t = xq - x[i]
    out = a[i, d] * float(math.perm(d, k))
    for l in range(d - 1, k - 1, -1):
        out = out * t + a[i, l] * float(math.perm(l, k))
    return out


# --------------------------------------------------------------------------------------
# B-spline collocation in float64
# --------------------------------------------------------------------------------------
def knots_coincident(x, d):
    return np.r_[(x[0],) * d, x, (x[-1],) * d]


def bspline_colloc_float(t, d, x, y, bcl, bcr):
    """Collocation matrix [left BC rows; interpolation rows; right BC rows] via SciPy's basis evaluation."""
    N = len(t) - d - 1
    basis = BSpline(t, np.eye(N), d)
    rows = [basis(x[0], nu=k) for k, _ in bcl] + [basis(x)] + [basis(x[-1], nu=k) for k, _ in bcr]
    A = np.vstack([np.atleast_2d(r) for r in rows])
    b = np.r_[[v for _, v in bcl], y, [v for _, v in bcr]]
    return A, b


def fit_bspline(x, y, d, bcl, bcr, equilibrate=True, refine=2):
    x, y = check_problem(x, y, d, bcl, bcr)
    t = knots_coincident(x, d)
    A, b = bspline_colloc_float(t, d, x, y, bcl, bcr)
    c = banded_solve(csr_matrix(A), b, (d, d), equilibrate=equilibrate, refine=refine)
    return BSpline(t, c, d)


def fit_scipy(x, y, d, bcl, bcr):
    return make_interp_spline(x, y, k=d, bc_type=(bcl or None, bcr or None))


METHOD_LABELS = {
    "scipy": "SciPy make_interp_spline",
    "bspline_ir": "B-spline + IR",
    "kd": "KD (plain LU)",
    "kd_ir": "KD + IR (this work)",
}


def fit_method(name, x, y, d, bcl, bcr):
    """Fit with the named method; returns an evaluator ev(xq, k) -> k-th derivative."""
    if name == "scipy":
        s = fit_scipy(x, y, d, bcl, bcr)
        return lambda xq, k=0: s(xq, nu=k)
    if name in ("bspline_ir", "bspline_ir10"):
        s = fit_bspline(x, y, d, bcl, bcr, refine=10 if name == "bspline_ir10" else 2)
        return lambda xq, k=0: s(xq, nu=k)
    if name in ("kd", "kd_ir", "kd_ir10"):
        ir = name != "kd"
        a = fit_kd(x, y, d, bcl, bcr, equilibrate=ir, refine=(10 if name == "kd_ir10" else 2) if ir else 0)
        return lambda xq, k=0: pp_eval(x, a, xq, k)
    raise ValueError(name)


# --------------------------------------------------------------------------------------
# Exact reference: B-spline collocation and evaluation in rational arithmetic
# --------------------------------------------------------------------------------------
def q(v):
    """Exact rational of a float."""
    return flint.fmpq(*float(v).as_integer_ratio())


def to_float(v):
    """Nearest double of an fmpq (Python's integer division rounds correctly), or the midpoint of an arb."""
    if isinstance(v, flint.fmpq):
        try:
            return int(v.p) / int(v.q)
        except OverflowError:                        # beyond the double range
            return math.inf if v > 0 else -math.inf
    return float(v.mid())


def ders_basis_funs(span, u, p, nder, t):
    """
    Derivatives 0..nder of the p+1 nonzero B-splines at u (Piegl & Tiller, Alg. A2.3).
    Generic in the number type (fmpq or arb). All divisors
    are knot differences across the span t[span] < t[span+1], hence never zero.
    """
    ndu = [[0] * (p + 1) for _ in range(p + 1)]
    ndu[0][0] = 1
    left, right = [0] * (p + 1), [0] * (p + 1)
    for j in range(1, p + 1):
        left[j] = u - t[span + 1 - j]
        right[j] = t[span + j] - u
        saved = 0
        for r in range(j):
            ndu[j][r] = right[r + 1] + left[j - r]
            temp = ndu[r][j - 1] / ndu[j][r]
            ndu[r][j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j][j] = saved
    ders = [[0] * (p + 1) for _ in range(nder + 1)]
    for j in range(p + 1):
        ders[0][j] = ndu[j][p]
    for r in range(p + 1):
        a = [[0] * (p + 1) for _ in range(2)]
        s1, s2 = 0, 1
        a[0][0] = 1
        for k in range(1, nder + 1):
            dd = 0
            rk, pk = r - k, p - k
            if r >= k:
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk]
                dd = a[s2][0] * ndu[rk][pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else p - r
            for j in range(j1, j2 + 1):
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j]
                dd += a[s2][j] * ndu[rk + j][pk]
            if r <= pk:
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r]
                dd += a[s2][k] * ndu[r][pk]
            ders[k][r] = dd
            s1, s2 = s2, s1
    fac = p
    for k in range(1, nder + 1):
        for j in range(p + 1):
            ders[k][j] *= fac
        fac *= p - k
    return ders


class ExactBSpline:
    """Exact collocation system for fixed knots, degree and boundary-condition orders."""

    def __init__(self, x, d, orders_l, orders_r):
        self.x = np.asarray(x, float)
        self.d, self.n = d, len(x)
        self.t = knots_coincident(self.x, d)
        self.N = len(self.t) - d - 1
        self.orders_l, self.orders_r = list(orders_l), list(orders_r)
        assert len(self.orders_l) + len(self.orders_r) + self.n == self.N
        tq = [q(v) for v in self.t]
        conds = [(0, k) for k in self.orders_l] + [(i, 0) for i in range(self.n)] + \
                [(self.n - 1, k) for k in self.orders_r]
        A = flint.fmpq_mat(self.N, self.N)
        for row, (i, k) in enumerate(conds):
            span = d + min(i, self.n - 2)           # right end uses the last interval
            dr = ders_basis_funs(span, tq[span] if i < self.n - 1 else tq[span + 1], d, k, tq)
            for r in range(d + 1):
                A[row, span - d + r] = dr[k][r]
        self.A = A
        self._T = None

    def rhs(self, y, vl, vr):
        return [q(v) for v in vl] + [q(v) for v in y] + [q(v) for v in vr]

    def solve(self, rhs_cols):
        """Exact solve for several right-hand sides (lists of fmpq). Returns list of coefficient lists."""
        B = flint.fmpq_mat(self.N, len(rhs_cols))
        for j, col in enumerate(rhs_cols):
            for i, v in enumerate(col):
                B[i, j] = v
        C = self.A.solve(B)
        return [[C[i, j] for i in range(self.N)] for j in range(len(rhs_cols))]

    def solve_ball(self, rhs_cols, prec=1024):
        """
        Certified solve in ball arithmetic at `prec` bits (used for the tiny perturbations of the
        sensitivity estimate, where a few correct digits suffice). Falls back to the exact solve.
        """
        old = flint.ctx.prec
        try:
            flint.ctx.prec = prec
            B = flint.fmpq_mat(self.N, len(rhs_cols))
            for j, col in enumerate(rhs_cols):
                for i, v in enumerate(col):
                    B[i, j] = v
            C = flint.arb_mat(self.A).solve(flint.arb_mat(B))
            return [[C[i, j] for i in range(self.N)] for j in range(len(rhs_cols))]
        except (ZeroDivisionError, ValueError):
            return self.solve(rhs_cols)
        finally:
            flint.ctx.prec = old

    def _taylor_maps(self):
        """Per interval: derivatives of the d+1 nonzero B-splines at x_i (exact, fmpq)."""
        if self._T is None:
            tq = [q(v) for v in self.t]
            self._T = [ders_basis_funs(self.d + i, tq[self.d + i], self.d, self.d, tq)
                       for i in range(self.n - 1)]
        return self._T

    def power_form(self, coef):
        """
        Local power coefficients a[i][k] of the spline with B-spline coefficients `coef`.
        Exact (fmpq) for exact coefficients; arb for the ball coefficients of the perturbation solves.
        """
        d = self.d
        zero = coef[0] * 0
        inv_fact = [flint.fmpq(1, math.factorial(k)) for k in range(d + 1)]
        return [[sum((Ti[k][r] * coef[i + r] for r in range(d + 1)), zero) * inv_fact[k] for k in range(d + 1)]
                for i, Ti in enumerate(self._taylor_maps())]


PREC0, PREC_MAX = 512, 8192


def _round_exact(v):
    """Correctly rounded double of the exact value in ball v; 'zero' if the ball contains 0; None if undecided."""
    if v.rad() == 0 and v.mid() == 0:
        return 0.0
    if v.contains(0):
        return "zero"
    m = float(v.mid())
    if not math.isfinite(m):
        return None
    if m == 0.0:                                  # below the double range
        return None
    up = abs(math.nextafter(m, math.inf if m > 0 else -math.inf) - m)
    dn = abs(m - math.nextafter(m, 0.0))
    h = flint.arb(min(up, dn)) / 2
    return m if (v.lower() > flint.arb(m) - h) and (v.upper() < flint.arb(m) + h) else None


def _tight(row, rel=2.0 ** -60):
    """Every ball of one interval's power form is small against the largest coefficient of that interval."""
    scale = max(abs(float(v.mid())) for v in row)
    return all(math.isfinite(float(v.rad())) and float(v.rad()) <= rel * scale for v in row) if scale > 0 else \
        all(float(v.rad()) == 0 for v in row)


def _with_prec(prec, f):
    old = flint.ctx.prec
    flint.ctx.prec = prec
    try:
        return f()
    finally:
        flint.ctx.prec = old


class _Intervals:
    """Per interval and precision: Taylor map (arb), power form of the exact coefficients, derivative polynomials."""

    def __init__(self, ex, coef, kmax):
        self.ex, self.coef, self.kmax = ex, coef, kmax
        self.tq = [q(v) for v in ex.t]
        self.cache = {}

    def taylor(self, i, prec):
        key = ("T", i, prec)
        if key not in self.cache:
            d = self.ex.d
            self.cache[key] = _with_prec(prec, lambda: flint.arb_mat(
                ders_basis_funs(d + i, flint.arb(self.tq[d + i]), d, d, [flint.arb(v) for v in self.tq])))
        return self.cache[key]

    def power_form(self, i, coef, prec):
        d = self.ex.d
        Ti = self.taylor(i, prec)

        def f():
            a = Ti * flint.arb_mat(d + 1, 1, [flint.arb(coef[i + r]) for r in range(d + 1)])
            return [a[k, 0] / math.factorial(k) for k in range(d + 1)]
        return _with_prec(prec, f)

    def polys(self, i, prec):
        key = ("P", i, prec)
        if key not in self.cache:
            pf = self.power_form(i, self.coef, prec)

            def f():
                P = [flint.arb_poly(pf)]
                for _ in range(self.kmax):
                    P.append(P[-1].derivative())
                return P
            self.cache[key] = _with_prec(prec, f)
        return self.cache[key]

    def exact_values(self, i, xv, orders):
        """Exact rational evaluation at one point, on interval i only."""
        d = self.ex.d
        Ti = ders_basis_funs(d + i, self.tq[d + i], d, d, self.tq)
        c = [sum((Ti[k][r] * self.coef[i + r] for r in range(d + 1)), flint.fmpq(0)) * flint.fmpq(1, math.factorial(k))
             for k in range(d + 1)]
        t = q(xv) - q(self.ex.x[i])
        for k in range(max(orders) + 1):
            for l in range(d - 1, k - 1, -1):
                c[l] = c[l] + c[l + 1] * t
        return [to_float(c[k] * math.factorial(k)) for k in orders]


def reference(x, y, d, bcl, bcr, xq, orders=None, n_pert=3, seed=0, stats=None):
    """
    Exact spline for the given float inputs, evaluated at xq for derivative `orders`: every value is the exact value
    rounded once to the nearest double.  The collocation system is solved exactly (FLINT fmpq); the power form and the
    evaluation use ball arithmetic (arb) on the exact solution, and a value is accepted only if its whole ball lies
    inside the rounding interval of one double, otherwise the precision is doubled (exact rational evaluation as the
    last resort).  Also returns the inherent sensitivity: the relative change of the exact spline when data and
    boundary values are perturbed by relative amounts u (worst of n_pert sign patterns), from a ball solve repeated at
    doubled precision until its power form is tight.
    """
    orders = list(range(d)) if orders is None else list(orders)
    ex = ExactBSpline(x, d, [k for k, _ in bcl], [k for k, _ in bcr])
    vl, vr = [v for _, v in bcl], [v for _, v in bcr]
    cols = [ex.rhs(y, vl, vr)]
    rng = np.random.default_rng(seed + 777)
    uq = flint.fmpq(1, 2 ** 53)
    for _ in range(n_pert):
        base = np.r_[vl, y, vr]
        s = rng.choice([-1, 1], size=len(base))
        cols.append([q(b) * uq * int(si) for b, si in zip(base, s)])
    sols = ex.solve(cols[:1]) + (ex.solve_ball(cols[1:]) if n_pert else [])
    coef = sols[0]
    iv = _Intervals(ex, coef, max(orders))
    idx = np.clip(np.searchsorted(ex.x, xq, side="right") - 1, 0, ex.n - 2)
    ref = np.full((len(orders), len(xq)), np.nan)
    n_exact, prec_used = 0, PREC0
    for p, (xv, i) in enumerate(zip(xq, idx)):
        i = int(i)
        prec, done = PREC0, False
        while prec <= PREC_MAX:
            P = iv.polys(i, prec)
            t = _with_prec(prec, lambda: flint.arb(q(xv)) - flint.arb(q(ex.x[i])))
            vals = _with_prec(prec, lambda: [P[k](t) for k in orders])
            r = [_round_exact(v) for v in vals]
            if "zero" in r or None not in r and all(isinstance(v, float) for v in r):
                if "zero" not in r:
                    ref[:, p], done = r, True
                break
            prec *= 2
        prec_used = max(prec_used, min(prec, PREC_MAX))
        if not done:
            ref[:, p] = iv.exact_values(i, xv, orders)
            n_exact += 1
    if stats is not None:
        stats.update(prec=prec_used, exact_points=n_exact)
    sens = np.zeros(len(orders))
    pert = cols[1:]
    prec, dpfs = 1024, None
    while pert and prec <= PREC_MAX:            # ball solve of the perturbed systems, until its power form is tight
        sp = ex.solve_ball(pert, prec=prec)
        cand = [[iv.power_form(i, c, prec) for i in range(ex.n - 1)] for c in sp]
        if all(_tight(row) for dpf in cand for row in dpf):
            dpfs = cand
            break
        prec *= 2
    if pert and dpfs is None:                   # exact solve of the perturbed systems
        dpfs = [[iv.power_form(i, c, PREC_MAX) for i in range(ex.n - 1)] for c in ex.solve(pert)]
    if stats is not None:
        stats.update(sens_prec=prec)
    for dpf in dpfs or []:
        a = np.array([[float(v.mid()) for v in row] for row in dpf])
        for o, k in enumerate(orders):
            dv = pp_eval(ex.x, a, xq, k)
            sens[o] = max(sens[o], np.abs(dv).max() / max(np.abs(ref[o]).max(), 1e-300))
    return dict(ref=ref, sens=sens, orders=orders, exact=ex, coef=coef)


def rel_errors(ev, ref, xq, orders):
    """Relative maximum error per derivative order: max|S^(k) - ref_k| / max|ref_k|."""
    out = []
    for o, k in enumerate(orders):
        try:
            v = ev(xq, k)
            e = np.abs(v - ref[o]).max() / max(np.abs(ref[o]).max(), 1e-300)
            out.append(float(e) if np.isfinite(e) else float("inf"))
        except Exception:
            out.append(float("inf"))
    return out
