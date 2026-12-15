"""Golden-master tests: the code computes exactly what it computed when tests/golden/ was recorded
(python tests/make_golden.py).  See golden_cases.py for the problems and the two groups of results.

Exact results are compared bit for bit everywhere.  Floating-point results are compared bit for bit on the platform
and library versions of the recording and skipped elsewhere; KDSPLINES_GOLDEN_RTOL=1e-14 (for example) accepts
differences up to that size relative to the largest entry of each array."""
import numpy as np
import pytest

import golden_cases as gc

GOLD = gc.load()
pytestmark = pytest.mark.skipif(GOLD is None, reason="no golden master; record it with python tests/make_golden.py")


@pytest.fixture(scope="module")
def now():
    return gc.compute(GOLD[1])


def _same_platform():
    rec, cur = GOLD[0]["fingerprint"], gc.fingerprint()
    if rec != cur:
        pytest.skip(f"floating-point results are compared only where they were recorded: recorded with {rec}, "
                    f"running with {cur}")


def _keys(prefix):
    return sorted(k for k in GOLD[1] if k.startswith(prefix) and "/input/" not in k)


def _check(found):
    assert not found, f"{len(found)} result(s) changed:\n  " + "\n  ".join(found[:25])


def test_exact_results_unchanged(now):
    """Per-degree tables and exact reference values: identical on every platform."""
    arrays, errors = now
    _check(gc.differences(GOLD[1], arrays, errors, _keys("exact/"), rtol=0.0))


def test_problem_generation_unchanged():
    _same_platform()
    inputs = gc.make_inputs()
    keys = sorted(k for k in GOLD[1] if "/input/" in k)
    assert sorted(inputs) == keys
    _check(gc.differences(GOLD[1], inputs, {}, keys))


def test_floating_point_results_unchanged(now):
    """Fits of all backends and methods, their evaluation, and the inherent sensitivity."""
    _same_platform()
    arrays, errors = now
    _check(gc.differences(GOLD[1], arrays, errors, _keys("float/")))
    expected = GOLD[0]["errors"]
    changed = sorted(k for k in set(expected) | set(errors) if expected.get(k) != errors.get(k))
    _check([f"{k}: raised {expected.get(k)}, now {errors.get(k)}" for k in changed])


def test_generic_exact_kd_is_the_reference_spline():
    """splines.py (knot-derivative coordinates, exact) and core.ExactBSpline (B-spline collocation, exact) give the
    same piecewise polynomials, coefficient for coefficient."""
    pytest.importorskip("mpmath", reason="splines.py needs mpmath")
    splines = pytest.importorskip("splines", reason="splines.py is part of a source checkout only")
    for i in gc.EXACT:
        x, y, d, bcl, bcr = gc.problem(GOLD[1], i)
        ex = gc.core.ExactBSpline(x, d, [k for k, _ in bcl], [k for k, _ in bcr])
        pf = ex.power_form(ex.solve([ex.rhs(y, [v for _, v in bcl], [v for _, v in bcr])])[0])
        kd = splines.knotderiv_exact(x, y, d, bcl, bcr)
        assert [list(r) for r in pf] == [list(r) for r in kd], f"problem {i}"
