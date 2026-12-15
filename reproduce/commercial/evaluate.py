"""Errors of MATLAB and Maple on the random set, from their raw outputs, against the exact reference spline:
  matlab/matlab_spapi_clamped_random.bin      (matlab/run_matlab.m)       spapi, clamped problems
  maple/maple_random_01.txt                   (maple/run_maple_random.mpl) symbolic Spline, Digits 17, natural and clamped
  maple/maple_fast_random_01.txt              (maple/run_maple_fast_random.mpl) numeric ArrayInterpolation, natural
Writes results_random.jsonl, one line per problem and routine: key (problem id of problems.make_case), impl, status
(0 ok, 1 failed or did not return, 3 MATLAB computed but warned), time in seconds, err (RME of the values).
The stored results_random.jsonl is the output of this script for the runs of the paper (MATLAB R2024b with Curve
Fitting Toolbox 24.2, Maple 2025.1).
usage: python evaluate.py [workers]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
from common import reference, rme                             # noqa: E402
from export_problems import problems                       # noqa: E402


def matlab(P):
    a = np.fromfile(H / "matlab" / "matlab_spapi_clamped_random.bin", "<f8")
    pos, out = 0, {}
    for i, p in enumerate(P):
        status, sec, nt = int(a[pos]), float(a[pos + 1]), int(a[pos + 2])
        pos += 3 + nt
        v = a[pos:pos + len(p["xq"])]
        pos += len(p["xq"])
        if status != 2:
            out[i] = ("matlab_spapi_clamped", status, sec, v)
    assert pos == len(a)
    return out


def maple(P, fname, names):
    """Lines 'index status seconds v_1 ... v_201'; a line with only the index: Maple did not return (failed)."""
    got = {}
    for l in (H / "maple" / fname).read_text().splitlines():
        w = l.split()
        if w:
            got[int(w[0])] = w[1:]
    out = {}
    for i, w in got.items():
        name = names[P[i]["kind"]]
        if len(w) < 2:
            out[i] = (name, 1, float("nan"), None)
        else:
            st, sec = int(w[0]), float(w[1])
            v = np.array([float(s) for s in w[2:]]) if st == 0 else None
            if st == 0 and (len(v) != len(P[i]["xq"]) or not np.all(np.isfinite(v))):
                st, v = 1, None
            out[i] = (name, st, sec, v)
    return out


def reference(p):
    return reference(p["x"], p["y"], p["d"], p["bcl"], p["bcr"], p["xq"], orders=[0], n_pert=0)["ref"][0]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    P = problems()
    runs = [matlab(P), maple(P, "maple_random_01.txt", {0: "maple_natural", 1: "maple_clamped"}),
            maple(P, "maple_fast_random_01.txt", {0: "maple_fast_natural"})]
    need = sorted({i for r in runs for i in r})
    with ProcessPoolExecutor(workers) as ex:
        ref = dict(zip(need, ex.map(reference, [P[i] for i in need], chunksize=20)))
    with open(H / "results_random.jsonl", "w") as fh:
        for r in runs:
            for i, (name, st, sec, v) in sorted(r.items()):
                err = rme(v, ref[i]) if st in (0, 3) and v is not None else float("inf")
                fh.write(json.dumps(dict(key=P[i]["id"], impl=name, status=st, time=sec, err=err)) + "\n")
    print("wrote results_random.jsonl")


if __name__ == "__main__":
    main()
