"""Experiment 5: computation time.  sin data on equidistant knots with natural BC; SciPy against the C
backend of KD+IR, both called from Python; every time is the mean of repeated runs after one untimed warm-up run.
  fit        fit time against n for d = 5, 13, 21 (SciPy, KD+IR, and the exact reference spline up to about 60 s)
  eval       evaluation time per point against d at n = 200, 10^5 sorted points: SciPy (de Boor), SciPy after
             conversion to the local power form (PPoly.from_spline, Horner), KD+IR (Horner)
  convert    time of PPoly.from_spline at n = 200 (d = 3..25) and n = 10^4 (d = 5, 13, 21)
  ir_steps   fit time of KD+IR with 0..10 refinement steps and its phases (timers of the C code)
  inputs     fit and evaluation time across sin / random data, equidistant / random knots, natural / clamped BC
Needs the C backend (make -C cpp libkdfast.so, or pip install of the package).  Run it alone on an idle core, e.g.
  taskset -c 4 python runtime.py
usage: python runtime.py          -> results/runtime.json"""
import time

import numpy as np

from common import RESULTS, kd, write_json

NS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
DEGREES = [5, 13, 21]
SWEEP = list(range(3, 26, 2))
N_FIXED, N_POINTS = 200, 100_000
REF_LIMIT = 60.0                        # s; larger n are skipped for the reference spline once exceeded


def mean_time(f, reps=31):
    f()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return float(np.mean(t))


def problem(n, d, data="sin", knots="equidistant", bcn="natural", rng=None):
    if data == "sin" and knots == "equidistant":
        return kd.make_problem("sin", "equidistant", n, d, bcn)
    x = np.linspace(0, 2 * np.pi, n) if knots == "equidistant" else \
        np.sort(np.r_[0, 2 * np.pi, rng.uniform(0, 2 * np.pi, n - 2)])
    y = np.sin(x) if data == "sin" else rng.standard_normal(n)
    lo, ro = kd.bc_orders(d, bcn)
    return x, y, [(k, 0.0) for k in lo], [(k, 0.0) for k in ro]


def reference_fit_time(x, y, d, bcl, bcr):
    t0 = time.perf_counter()
    ex = kd.ExactBSpline(x, d, [k for k, _ in bcl], [k for k, _ in bcr])
    ex.solve([ex.rhs(y, [v for _, v in bcl], [v for _, v in bcr])])
    return time.perf_counter() - t0


def main():
    from scipy.interpolate import PPoly
    from kdsplines.fast import eval_kd_c, fit_kd_c
    rows, rng = [], np.random.default_rng(0)
    print("fit time against n")
    for d in DEGREES:
        ref_ok = True
        for n in NS:
            x, y, bcl, bcr = problem(n, d)
            reps = 31 if n <= 2000 else 11
            r = dict(kind="fit", d=d, n=n, scipy=mean_time(lambda: kd.fit_scipy(x, y, d, bcl, bcr), reps),
                     kd_ir=mean_time(lambda: fit_kd_c(x, y, d, bcl, bcr), reps))
            if ref_ok:
                r["reference"] = reference_fit_time(x, y, d, bcl, bcr)
                ref_ok = r["reference"] < REF_LIMIT and r["reference"] * (2.5 ** 3) < 10 * REF_LIMIT
            rows.append(r)
            print(f"  d={d:2d} n={n:5d}  SciPy {r['scipy']:.2e}  KD+IR {r['kd_ir']:.2e}  reference {r.get('reference', np.nan):.2e} s",
                  flush=True)
    print("evaluation per point and conversion against d")
    for d in SWEEP:
        x, y, bcl, bcr = problem(N_FIXED, d)
        xq = np.sort(rng.uniform(x[0], x[-1], N_POINTS))
        s = kd.fit_scipy(x, y, d, bcl, bcr)
        pp = PPoly.from_spline(s)
        a = fit_kd_c(x, y, d, bcl, bcr)
        rows.append(dict(kind="eval", d=d, n=N_FIXED, points=N_POINTS, scipy=mean_time(lambda: s(xq)),
                         scipy_ppoly=mean_time(lambda: pp(xq)), kd_ir=mean_time(lambda: eval_kd_c(x, a, xq)),
                         convert=mean_time(lambda: PPoly.from_spline(s))))
    for d in DEGREES:
        x, y, bcl, bcr = problem(10_000, d)
        s = kd.fit_scipy(x, y, d, bcl, bcr)
        rows.append(dict(kind="convert", d=d, n=10_000, convert=mean_time(lambda: PPoly.from_spline(s), 11),
                         scipy=mean_time(lambda: kd.fit_scipy(x, y, d, bcl, bcr), 11),
                         kd_ir=mean_time(lambda: fit_kd_c(x, y, d, bcl, bcr), 11)))
    print("refinement steps")
    for n in (N_FIXED, 10_000):
        for d in (5, 9, 13, 17, 21, 25):
            x, y, bcl, bcr = problem(n, d)
            for k in range(11):
                ph = np.mean([fit_kd_c(x, y, d, bcl, bcr, refine=k, return_info=True)[1]["t"] for _ in range(11)], axis=0)
                rows.append(dict(kind="ir_steps", n=n, d=d, steps=k, phases=ph.tolist(),
                                 time=mean_time(lambda: fit_kd_c(x, y, d, bcl, bcr, refine=k), 31 if n < 1000 else 11)))
    print("independence of data, knots and BC")
    for n in (N_FIXED, 10_000):
        for d in (5, 21):
            for data in ("sin", "random"):
                for knots in ("equidistant", "random"):
                    for bcn in ("natural", "clamped"):
                        x, y, bcl, bcr = problem(n, d, data, knots, bcn, rng)
                        xq = np.sort(rng.uniform(x[0], x[-1], N_POINTS))
                        s, a = kd.fit_scipy(x, y, d, bcl, bcr), fit_kd_c(x, y, d, bcl, bcr)
                        reps = 31 if n < 1000 else 11
                        rows.append(dict(kind="inputs", n=n, d=d, data=data, knots=knots, bc=bcn,
                                         scipy_fit=mean_time(lambda: kd.fit_scipy(x, y, d, bcl, bcr), reps),
                                         kd_fit=mean_time(lambda: fit_kd_c(x, y, d, bcl, bcr), reps),
                                         scipy_eval=mean_time(lambda: s(xq), reps), kd_eval=mean_time(lambda: eval_kd_c(x, a, xq), reps)))
    write_json(RESULTS / "runtime.json", rows)


if __name__ == "__main__":
    main()
