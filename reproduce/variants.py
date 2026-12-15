"""Experiment 2 and 3: the random set at other degrees, with the knots, data and BC of each problem.
  even     every problem at the next even degree d+1                       -> results/even.jsonl
  limits   every problem that qualifies for every odd degree d = 25, 27, ..., 51 (natural BC: n >= 26 knots, the
           minimum for degree 51; clamped BC: all), at each of these degrees  -> results/limits.jsonl
Exact reference, inherent sensitivity and the value RME of the four methods; explosive splines are kept here and
removed by the figures.  Needs results/random_set.jsonl.  "limits" is long: about 64 h on 23 cores.
usage: python variants.py even|limits [workers]   (restartable)"""
import sys
import time

import numpy as np

from common import N_EVAL, RESULTS, errors, kd, reference, random_set, run_jobs
from problems import make_case

LIMIT_DEGREES = list(range(25, 52, 2))


def problem(cid, cls, d, bcn):
    """Problem cid of the random set posed at degree d: same knots and data, BC of the same type for degree d
    (prescribed derivatives from the generating function where it is smooth at the ends, otherwise zero)."""
    info, x, y, _, _, tr, _ = make_case(cid, cls)
    lo, ro = kd.bc_orders(d, bcn)
    use_true = bcn != "natural" and info["family"] not in ("brownian", "random")
    val = lambda k, z: float(tr(k, np.array([z]))[0]) if use_true else 0.0
    return info, x, y, [(k, val(k, x[0])) for k in lo], [(k, val(k, x[-1])) for k in ro]


def run(job):
    info, x, y, bcl, bcr = problem(job["id"], job["cls"], job["d"], job["bc"])
    xq = np.linspace(x[0], x[-1], N_EVAL)
    out = dict(job, family=info["family"], knots=info["knots"], n=len(x), d0=info["d"],
               data="smooth" if job["cls"] == "smooth" else "rough")
    t0 = time.time()
    try:
        o = reference(x, y, job["d"], bcl, bcr, xq, orders=[0], n_pert=3, seed=job["id"])
    except ZeroDivisionError:
        return dict(out, singular=True)
    ref = o["ref"]
    return dict(out, singular=False, t_ref=time.time() - t0, sens=o["sens"].tolist(),
                growth=float(np.abs(ref[0]).max() / max(np.abs(y).max(), 1e-300)),
                err={m: v[0] for m, v in errors(x, y, job["d"], bcl, bcr, xq, ref, [0]).items()})


def jobs(mode):
    out = []
    for r in random_set():
        base = dict(id=r["key"], cls=r["cls"], bc=r["bc"])
        if mode == "even":
            out.append(dict(base, d=r["d"] + 1, key=f"{r['key']}_d{r['d'] + 1}"))
        elif r["bc"] == "clamped" or r["n"] >= (LIMIT_DEGREES[-1] + 1) // 2:
            out += [dict(base, d=d, key=f"{r['key']}_d{d}") for d in LIMIT_DEGREES]
    return sorted(out, key=lambda j: -j["d"] ** 3 * j.get("n", 1))   # expensive first


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("even", "limits"), __doc__
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    run_jobs(run, jobs(mode), RESULTS / f"{mode}.jsonl", workers)
