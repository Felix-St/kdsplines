# C implementation

`kd_fast.c` is the C backend of `kdsplines` (built by `pip install`, or as `libkdfast.so` with `make`), a complete knot-derivative fit called from Python through ctypes (`kdsplines/fast.py`):

- **Input:** knots, data, any derivative boundary conditions, and the per-degree tables (exact rationals rounded
  once, from `kdsplines.core.kd_tables`).
- **Output:** the local power coefficients.
- **Steps:**
  1. assembly directly into band storage;
  2. power-of-two equilibration;
  3. banded LU with partial pivoting;
  4. two refinement steps;
  5. the coefficients.
- **Same algorithm as `kdsplines.core.fit_kd`:** on the 8763 problems of the random set the errors against the exact
  spline agree, with median 1.3e-14 for both.
- **Banded LU:** LAPACK's unblocked `dgbtf2` algorithm (partial pivoting), written out without BLAS calls per
  column and specialized to the number of subdiagonals. The library needs only the C standard library.
- **Powers of the knot distances** in double-double arithmetic with exact products (Dekker), rounded once: the
  correctly rounded h^e, identical on every platform. This needs a build without fused multiply-adds
  (`-ffp-contract=off`, set by `setup.py` and the Makefile).
- **Several splines:** `kd_fit_multi` fits B splines with the same knots, for example the coordinates of a curve,
  with one assembly and one factorization.

```
make libkdfast.so
python -c "import kdsplines; print(kdsplines.c_available())"   # from the repository root
```

The runtime experiment of the paper is `reproduce/runtime.py`.
