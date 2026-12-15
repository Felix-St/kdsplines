"""Experiment 1: the random set.  For each of the 10^4 drawn problems: the exact
reference spline at 201 equally spaced points, its inherent sensitivity, and the RME of SciPy, B-spline + IR, KD, and
KD+IR for every derivative order 0..d-1.  The random set is the 8763 problems that are not explosive.
usage: python random_set.py [workers]          -> results/random_set.jsonl  (restartable)"""
import sys
import time

import numpy as np

from common import N_EVAL, RESULTS, errors, reference, run_jobs
from problems import case_ids, make_case


def run(job):
    cid, cls = job["key"], job["cls"]
    info, x, y, bcl, bcr, _, _ = make_case(cid, cls)
    d = info["d"]
    xq = np.linspace(x[0], x[-1], N_EVAL)
    out = dict(key=cid, **info)
    t0 = time.time()
    try:
        o = reference(x, y, d, bcl, bcr, xq, n_pert=3, seed=cid)
    except ZeroDivisionError:                     # singular system: no spline exists
        return dict(out, singular=True)
    ref = o["ref"]
    return dict(out, singular=False, t_ref=time.time() - t0, sens=o["sens"].tolist(),
                growth=float(np.abs(ref[0]).max() / max(np.abs(y).max(), 1e-300)),
                err=errors(x, y, d, bcl, bcr, xq, ref, range(d)))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    run_jobs(run, [dict(key=cid, cls=cls) for cid, cls in case_ids()], RESULTS / "random_set.jsonl", workers)
