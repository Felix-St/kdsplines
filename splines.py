"""
The generic implementation: interpolating splines of arbitrary degree in knot-derivative coordinates, with the
coefficient formulas of each problem built by substitution, generic over the number type.  It is used in exact
rational arithmetic (FLINT fmpq) to cross-check the exact reference of the package (tests/test_golden.py); the
floating-point implementations are kdsplines/core.py and kdsplines/fast.py.

Notation (as in the paper):
  segment i:  s_i(x) = sum_l a[i][l] * (x - x_i)^l,   h_i = x_{i+1} - x_i
  unknowns:   D[i,j] = s^(2j)(x_i) for j >= 1          (D[i,0] = y_i is known)

Even-order BCs fix D values directly (exact by construction). Odd-order BCs
and odd-order continuity at the interior knots form the linear system.

Coefficients are kept as affine forms in the unknowns: dicts
{unknown index: factor}, with the key CONST holding the constant part.
"""
from math import factorial as fact
from fractions import Fraction
import numpy as np
import flint
import mpmath as mp
from kdsplines.core import check_problem

mp.mp.dps = 50  # digits for evaluating the exact spline

CONST = -1  # key of the constant part in an affine form


def to_q(v):
    """Float -> exact rational (the float's exact binary value, no rounding)."""
    f = Fraction(v)
    return flint.fmpq(f.numerator, f.denominator)


def _add(form, other, scale, zero):
    """Affine forms: return form + scale * other."""
    out = dict(form)
    for key, val in other.items():
        out[key] = out.get(key, zero) + scale * val
    return out


def _deriv_form(a, k, t, Num, d):
    """Affine form of the k-th derivative of a segment at local coordinate t,
    given the segment's coefficient forms a[0..d]."""
    zero = Num(0)
    out = {}
    for l in range(k, d + 1):
        out = _add(out, a[l], Num(fact(l) // fact(l - k)) * t ** (l - k), zero)
    return out


def knotderiv_build(x, y, d, bc_left, bc_right, Num):
    """Set up the knot-derivative system.

    x, y               knots and data values
    d                  degree
    bc_left, bc_right  lists of (derivative order, value) at x_0 and x_{n-1}
    Num                number type (float or flint.fmpq)

    Returns (equations, coeff_forms, h, n_unknowns):
      equations    list of (affine form, right-hand side), one per unknown
      coeff_forms  coeff_forms[i][l] = affine form of a_{i,l}
      h            interval lengths h_i
    """
    n, m, odd = len(x), d // 2, d % 2 == 1  # highest even derivative order is 2m
    zero = Num(0)

    # Even-order BCs fix a D value; all other BCs become equations.
    # For even d, D[n-1,m] occurs in no segment, so the right end can fix only up to m-1.
    fixed_D, bc_rows = {}, []
    for order, value in bc_left:
        j = order // 2
        if order % 2 == 0 and 1 <= j <= m:
            fixed_D[(0, j)] = value
        else:
            bc_rows.append(("L", order, value))
    for order, value in bc_right:
        j = order // 2
        if order % 2 == 0 and 1 <= j <= (m if odd else m - 1):
            fixed_D[(n - 1, j)] = value
        else:
            bc_rows.append(("R", order, value))

    # Number the remaining D values as unknowns, knot by knot.
    unknown_index = {}
    for i in range(n):
        j_max = m if (odd or i < n - 1) else m - 1
        for j in range(1, j_max + 1):
            if (i, j) not in fixed_D:
                unknown_index[(i, j)] = len(unknown_index)

    def D_form(i, j):
        """Affine form of D[i,j]: the data value y_i, a fixed BC value, or an unknown."""
        if j == 0:
            return {CONST: y[i]}
        if (i, j) in fixed_D:
            return {CONST: fixed_D[(i, j)]}
        return {unknown_index[(i, j)]: Num(1)}

    # Express every coefficient a_{i,l} through the D values (Section 3.1).
    coeff_forms, h = [], []
    for i in range(n - 1):
        h_i = x[i + 1] - x[i]
        h.append(h_i)
        a = [None] * (d + 1)
        # even coefficients: a_{i,2j} = D[i,j] / (2j)!
        for j in range(m + 1):
            a[2 * j] = {key: val / Num(fact(2 * j)) for key, val in D_form(i, j).items()}
        # odd coefficients, highest first: continuity of order 2j at x_{i+1},
        # s_i^(2j)(x_{i+1}) = D[i+1,j], is linear in a_{i,2j+1}; all other terms are known
        for j in range((d - 1) // 2, -1, -1):
            rest = D_form(i + 1, j)
            for l in range(2 * j, d + 1):
                if l == 2 * j + 1:
                    continue
                rest = _add(rest, a[l], -Num(fact(l) // fact(l - 2 * j)) * h_i ** (l - 2 * j), zero)
            denom = Num(fact(2 * j + 1)) * h_i
            a[2 * j + 1] = {key: val / denom for key, val in rest.items()}
        coeff_forms.append(a)

    # Remaining conditions: odd-order continuity at the interior knots ...
    equations = []
    for i in range(n - 2):
        for k in range(1, d, 2):
            left = _deriv_form(coeff_forms[i], k, h[i], Num, d)                          # s_i^(k)(x_{i+1})
            right = {key: Num(fact(k)) * val for key, val in coeff_forms[i + 1][k].items()}  # s_{i+1}^(k)(x_{i+1})
            equations.append((_add(left, right, Num(-1), zero), zero))
    # ... plus the BCs that did not fix a D value.
    for side, order, value in bc_rows:
        if side == "L":  # s_0^(k)(x_0) = k! a_{0,k}
            form = {key: Num(fact(order)) * val for key, val in coeff_forms[0][order].items()}
        else:            # s_{n-2}^(k)(x_{n-1})
            form = _deriv_form(coeff_forms[-1], order, h[-1], Num, d)
        equations.append((form, value))

    n_unknowns = len(unknown_index)
    assert len(equations) == n_unknowns, (len(equations), n_unknowns)
    return equations, coeff_forms, h, n_unknowns


def _assemble(equations, n_unknowns, Num):
    """Affine forms -> dense matrix A and right-hand side b (constant parts moved to b)."""
    A = [[Num(0)] * n_unknowns for _ in range(n_unknowns)]
    b = [Num(0)] * n_unknowns
    for row, (form, value) in enumerate(equations):
        b[row] = value - form[CONST] if CONST in form else value
        for key, val in form.items():
            if key != CONST:
                A[row][key] = val
    return A, b


def _coeff_values(coeff_forms, solution, Num):
    """Plug the solved unknowns into the affine forms -> coefficients a[i][l]."""
    out = []
    for a in coeff_forms:
        row = []
        for form in a:
            value = Num(0)
            for key, val in form.items():
                value = value + (val if key == CONST else val * solution[key])
            row.append(value)
        out.append(row)
    return out


def knotderiv_exact(x, y, d, bc_left, bc_right):
    """Solve exactly in rationals, taking all inputs at their exact float values.
    Returns the coefficients a[i][l] as flint.fmpq."""
    check_problem(x, y, d, bc_left, bc_right)
    x_q = [to_q(v) for v in x]
    y_q = [to_q(v) for v in y]
    equations, coeff_forms, _, n_unknowns = knotderiv_build(
        x_q, y_q, d,
        [(k, to_q(v)) for k, v in bc_left],
        [(k, to_q(v)) for k, v in bc_right], flint.fmpq)
    A, b = _assemble(equations, n_unknowns, flint.fmpq)
    A_q = flint.fmpq_mat(n_unknowns, n_unknowns, [e for row in A for e in row])
    b_q = flint.fmpq_mat(n_unknowns, 1, b)
    sol = A_q.solve(b_q)
    return _coeff_values(coeff_forms, [sol[i, 0] for i in range(n_unknowns)], flint.fmpq)


def q2mp(q):
    """Exact rational -> mpmath number (mp.mp.dps digits)."""
    return mp.mpf(int(q.p)) / mp.mpf(int(q.q))


# ---------- evaluation ----------
def eval_pp_exact(x, coeffs_q, x_eval, max_order):
    """Exact spline evaluated with mp.mp.dps digits: derivatives 0..max_order at x_eval,
    returned rounded to float as an array [max_order + 1, len(x_eval)]."""
    d = len(coeffs_q[0]) - 1
    coeffs_mp = [[q2mp(c) for c in row] for row in coeffs_q]
    x_mp = [mp.mpf(v) for v in x]
    res = np.zeros((max_order + 1, len(x_eval)))
    for g, xv in enumerate(x_eval):
        i = min(max(int(np.searchsorted(x, xv, side="right")) - 1, 0), len(x) - 2)  # segment
        t = mp.mpf(float(xv)) - x_mp[i]                                             # local coordinate
        for k in range(max_order + 1):
            s = mp.mpf(0)
            for l in range(d, k - 1, -1):  # Horner on the k-th derivative
                s = s * t + (fact(l) // fact(l - k)) * coeffs_mp[i][l]
            res[k, g] = float(s)
    return res


def bc_lists(d, kind, f_derivs=None, x0=None, xn=None):
    """Standard BCs as (bc_left, bc_right), each a list of (order, value).
    natural: orders ceil(d/2)..d-1 set to 0
    clamped: orders 1..floor(d/2), values f_derivs(order, x0) and f_derivs(order, xn)
    For even d the right end gets one condition less: order d/2 is dropped there."""
    m = d // 2
    if kind == "natural":
        if d % 2:
            left, right = list(range(m + 1, d)), list(range(m + 1, d))
        else:
            left, right = list(range(m, d)), list(range(m + 1, d))
        return [(k, 0.0) for k in left], [(k, 0.0) for k in right]
    if kind == "clamped":
        if d % 2:
            left, right = list(range(1, m + 1)), list(range(1, m + 1))
        else:
            left, right = list(range(1, m + 1)), list(range(1, m))
        return [(k, f_derivs(k, x0)) for k in left], [(k, f_derivs(k, xn)) for k in right]
    raise ValueError(kind)

