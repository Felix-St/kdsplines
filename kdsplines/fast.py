"""The C backend (cpp/kd_fast.c, through ctypes).

It computes the spline of kdsplines.core.fit_kd (same formulation, equilibration, banded LU with partial pivoting,
iterative refinement) and returns the local power coefficients a[i, k] of (x - x_i)^k, shape (n - 1, d + 1).
Use them through kdsplines.interpolate; the functions here are the low-level interface.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import core as bc

# ------------------------------------------------------------------------------------------------------------
# C implementation
# ------------------------------------------------------------------------------------------------------------
_LIB = None


class KdInfo(ctypes.Structure):
    _fields_ = [("N", ctypes.c_int), ("kl", ctypes.c_int), ("ku", ctypes.c_int), ("info", ctypes.c_int),
                ("t", ctypes.c_double * 5)]


def _lib_path():
    """The C library: built by pip into the package, or by `make -C cpp libkdfast.so` in a source checkout."""
    here = Path(__file__).resolve().parent
    for p in sorted(here.glob("_libkdfast*")) + [here.parent / "cpp" / "libkdfast.so"]:
        if p.suffix in (".so", ".dylib", ".pyd", ".dll") and p.exists():
            return p
    return None


def c_available():
    """True if the C library is built and loads."""
    try:
        _lib()
        return True
    except OSError:
        return False


def _lib():
    global _LIB
    if _LIB is None:
        path = _lib_path()
        if path is None:
            raise OSError("C library not found: install a wheel of kdsplines, build it with a C compiler (pip "
                          "install from source), or run make -C cpp libkdfast.so in the source tree")
        lib = ctypes.CDLL(str(path))
        D, I, C = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int
        lib.kd_fit.argtypes = [C, C, D, D, C, I, D, C, I, D, D, D, D, C, C, D, ctypes.POINTER(KdInfo)]
        lib.kd_fit.restype = C
        lib.kd_fit_multi.argtypes = [C, C, D, C, D, C, I, D, C, I, D, D, D, D, C, C, D, ctypes.POINTER(KdInfo)]
        lib.kd_fit_multi.restype = C
        lib.kd_eval.argtypes = [C, C, D, D, C, D, C, D]
        lib.kd_eval.restype = C
        _LIB = lib
    return _LIB


@lru_cache(maxsize=None)
def _tables_c(d):
    T = bc.kd_tables(d)
    return tuple(np.ascontiguousarray(T[k], dtype=np.float64) for k in ("R", "RP", "RL"))


def _dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ip(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def fit_kd_c(x, y, d, bcl, bcr, refine=2, equilibrate=True, return_info=False):
    """C implementation of core.fit_kd: local power coefficients, shape (n - 1, d + 1)."""
    x = np.ascontiguousarray(x, dtype=np.float64); y = np.ascontiguousarray(y, dtype=np.float64)
    n = len(x)
    lo = np.array([k for k, _ in bcl], np.intc); lv = np.array([v for _, v in bcl], np.float64)
    ro = np.array([k for k, _ in bcr], np.intc); rv = np.array([v for _, v in bcr], np.float64)
    R, RP, RL = _tables_c(d)
    a = np.empty((n - 1, d + 1))
    info = KdInfo()
    ret = _lib().kd_fit(n, d, _dp(x), _dp(y), len(lo), _ip(lo), _dp(lv), len(ro), _ip(ro), _dp(rv), _dp(R), _dp(RP),
                        _dp(RL), int(refine), int(bool(equilibrate)), _dp(a), ctypes.byref(info))
    _check(ret)
    if return_info:
        return a, dict(N=info.N, kl=info.kl, ku=info.ku, t=list(info.t))
    return a


def eval_kd_c(x, a, xq, k=0):
    """k-th derivative of the local power form a (from fit_kd_c) at xq, by Horner's scheme in C (as core.pp_eval)."""
    x = np.ascontiguousarray(x, dtype=np.float64); a = np.ascontiguousarray(a, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64); shape = xq.shape
    xq = np.ascontiguousarray(xq.ravel())
    out = np.empty_like(xq)
    if _lib().kd_eval(len(x), a.shape[1] - 1, _dp(x), _dp(a), len(xq), _dp(xq), int(k), _dp(out)) != 0:
        raise ValueError("kd_eval: invalid input")
    return out.reshape(shape)


def _check(ret):
    if ret == -1:
        raise ValueError("invalid input (knots must be finite and increasing, data finite, orders in 1..d-1)")
    if ret == -2:
        raise ValueError("system not square: need d - 1 boundary conditions")
    if ret == -3:
        raise MemoryError("kd_fit: out of memory")
    if ret != 0:
        raise np.linalg.LinAlgError(f"singular knot-derivative system (info {ret})")


def fit_kd_c_multi(x, Y, d, lorders, LV, rorders, RV, refine=2, equilibrate=True, return_info=False):
    """B splines with the same knots and boundary orders, one factorization: Y (B, n) data, LV (B, len(lorders)) and
    RV (B, len(rorders)) boundary values. Returns coefficients of shape (B, n - 1, d + 1)."""
    x = np.ascontiguousarray(x, dtype=np.float64); Y = np.ascontiguousarray(np.atleast_2d(Y), dtype=np.float64)
    B, n = Y.shape
    lo = np.array(lorders, np.intc); ro = np.array(rorders, np.intc)
    LV = np.ascontiguousarray(np.reshape(LV, (B, len(lo))), dtype=np.float64)
    RV = np.ascontiguousarray(np.reshape(RV, (B, len(ro))), dtype=np.float64)
    R, RP, RL = _tables_c(d)
    A = np.empty((B, n - 1, d + 1))
    info = KdInfo()
    ret = _lib().kd_fit_multi(n, d, _dp(x), B, _dp(Y), len(lo), _ip(lo), _dp(LV), len(ro), _ip(ro), _dp(RV), _dp(R),
                              _dp(RP), _dp(RL), int(refine), int(bool(equilibrate)), _dp(A), ctypes.byref(info))
    _check(ret)
    if return_info:
        return A, dict(N=info.N, kl=info.kl, ku=info.ku, t=list(info.t))
    return A
