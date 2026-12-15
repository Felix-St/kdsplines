"""Write the random set as input for MATLAB and Maple: problems_random.bin (MATLAB, matlab/run_matlab.m) and
maple/problems_random.txt (the same numbers, one per line, for Maple's ImportVector), in the order of
random_set_ids.txt.  Floats keep all digits, so both programs read the original doubles.
File layout (float64, little endian): nprob, then per problem
    n, d, kind, nl, nr, nq,  x[n], y[n],  (k, value) * nl,  (k, value) * nr,  xq[nq]      kind: 0 natural, 1 clamped
usage: python export_problems.py"""
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
from common import N_EVAL                                  # noqa: E402
from problems import make_case                             # noqa: E402


def ids():
    return [int(l) for l in (H / "random_set_ids.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]


def problems():
    out = []
    for cid in ids():
        info, x, y, bcl, bcr, _, _ = make_case(cid, "smooth" if cid < 100000 else "unsmooth")
        out.append(dict(id=cid, x=x, y=y, d=info["d"], kind=0 if info["bc"] == "natural" else 1, bcl=bcl, bcr=bcr,
                        xq=np.linspace(x[0], x[-1], N_EVAL)))
    return out


def main():
    P = problems()
    a = [float(len(P))]
    for p in P:
        a += [len(p["x"]), p["d"], p["kind"], len(p["bcl"]), len(p["bcr"]), len(p["xq"])] + list(p["x"]) + list(p["y"])
        for k, v in p["bcl"] + p["bcr"]:
            a += [k, v]
        a += list(p["xq"])
    a = np.asarray(a, "<f8")
    a.tofile(H / "problems_random.bin")
    (H / "maple").mkdir(exist_ok=True)
    np.savetxt(H / "maple" / "problems_random.txt", a, fmt="%.17e")
    print(f"wrote problems_random.bin and maple/problems_random.txt ({len(P)} problems)")


if __name__ == "__main__":
    main()
