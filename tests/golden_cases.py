"""Golden master: fixed problems and what the package and the building blocks of the experiments compute from them.

make_golden.py records the results of the current code in tests/golden/; test_golden.py recomputes them and
compares.  Record before a cleanup, then run the tests after every step: any change of behaviour shows up.

Two groups of results:
  exact  derived from exact rational arithmetic (per-degree tables, exact reference values): the same on every
         platform, so always compared bit for bit.
  float  floating-point results (problem generation, fits, evaluation, inherent sensitivity): reproducible only with
         the same platform and library versions, so compared bit for bit when the fingerprint of the recording
         matches and skipped otherwise.
All recomputations start from the stored inputs, so a change in the problem generator does not hide or cause changes
elsewhere.
"""
import json
import os
import platform
import sys
from datetime import date
from pathlib import Path

import flint
import numpy as np
import scipy

import kdsplines
from kdsplines import core

HERE = Path(__file__).resolve().parent
GOLDEN_NPZ, GOLDEN_JSON = HERE / "golden" / "golden.npz", HERE / "golden" / "golden.json"
ROOT = HERE.parent
if (ROOT / "splines.py").exists() and str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))       # scripts of a source checkout (splines.py); appended, so that an
                                     # installed kdsplines is still the one imported

# (test function, knots, n, degree, boundary conditions, seed[, factor applied to x])
SPECS = [
    ("sin", "equidistant", 12, 3, "natural", 0),
    ("random", "random", 12, 3, "clamped", 1),
    ("exp", "jittered", 12, 4, "natural", 2),
    ("sin", "random", 12, 4, "clamped", 3),
    ("random", "equidistant", 12, 5, "natural", 4),
    ("exp", "random", 12, 5, "clamped", 5),
    ("sin", "jittered", 12, 7, "natural", 6),
    ("random", "random", 12, 7, "clamped", 7),
    ("exp", "equidistant", 14, 8, "natural", 8),
    ("sin", "random", 14, 8, "clamped", 9),
    ("random", "jittered", 16, 11, "natural", 10),
    ("sin", "equidistant", 16, 11, "clamped", 11),
    ("exp", "random", 20, 15, "natural", 12),
    ("random", "equidistant", 20, 15, "clamped", 13),
    ("sin", "equidistant", 20, 21, "natural", 14),
    ("random", "random", 20, 21, "clamped", 15),
    ("sin", "jittered", 20, 25, "natural", 16),
    ("exp", "equidistant", 20, 25, "clamped", 17),
    ("sin", "random", 80, 7, "natural", 18),                         # many knots
    ("sin", "equidistant", 24, 41, "natural", 19),                   # very high degree
    ("sin", "jittered", 12, 5, ([1, 3], [2, 4]), 20),                # mixed derivative conditions
    ("random", "random", 12, 6, ([1, 2, 5], [3, 4]), 21),            # even degree, mixed
    ("exp", "equidistant", 12, 9, ([1, 2, 3, 4, 5, 6, 7, 8], []), 22),  # all conditions at one end
    ("sin", "equidistant", 12, 5, "natural", 23, 1e9),               # abscissae in nanoseconds
]
EXACT = [0, 1, 2, 4, 5, 20, 21]             # small problems that are also solved exactly
VECTOR = [0, 5, 13, 20]                     # problems also fitted with two-column data
METHODS = ("scipy", "bspline_ir", "bspline_ir10", "kd", "kd_ir", "kd_ir10")
TABLE_DEGREES = sorted({1, 2} | {s[3] for s in SPECS})
N_EVAL = 21


def fingerprint():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                flint=flint.__version__, system=platform.system(), machine=platform.machine(),
                c_backend=kdsplines.c_available())


def _p(i):
    return f"p{i:02d}"


def make_inputs():
    """The problems as arrays, from core.make_problem: x, y, and boundary conditions as rows (order, value)."""
    out = {}
    for i, (fname, knots, n, d, bc, seed, *scale) in enumerate(SPECS):
        x, y, bcl, bcr = core.make_problem(fname, knots, n, d, bc, seed=seed)
        if scale:
            x = x * scale[0]
        out[f"float/{_p(i)}/input/x"] = x
        out[f"float/{_p(i)}/input/y"] = y
        out[f"float/{_p(i)}/input/bcl"] = np.array(bcl, dtype=float).reshape(-1, 2)
        out[f"float/{_p(i)}/input/bcr"] = np.array(bcr, dtype=float).reshape(-1, 2)
    return out


def problem(inputs, i):
    g = lambda name: inputs[f"float/{_p(i)}/input/{name}"]
    conds = lambda a: [(int(k), float(v)) for k, v in a]
    return g("x"), g("y"), SPECS[i][3], conds(g("bcl")), conds(g("bcr"))


def compute(inputs):
    """Everything recorded for the stored inputs: ({key: array}, {key: name of the exception raised})."""
    arrays, errors = {}, {}

    def record(key, fn):
        try:
            arrays[key] = np.asarray(fn(), dtype=float)
        except Exception as e:                                       # noqa: BLE001
            errors[key] = type(e).__name__

    backends = ["python"] + (["c"] if kdsplines.c_available() else [])
    for i in range(len(SPECS)):
        x, y, d, bcl, bcr = problem(inputs, i)
        p, e = f"float/{_p(i)}", f"exact/{_p(i)}"
        bc = (bcl, bcr)
        Y = np.stack([y, y[::-1]], axis=1)
        for b in backends:
            record(f"{p}/interp/{b}/default", lambda: kdsplines.interpolate(x, y, d, bc, backend=b).c)
            record(f"{p}/interp/{b}/plain", lambda: kdsplines.interpolate(x, y, d, bc, method="kd", backend=b).c)
            if i in VECTOR:
                record(f"{p}/interp/{b}/vector", lambda: kdsplines.interpolate(x, Y, d, bc, backend=b).c)
        xq = np.linspace(x[0], x[-1], N_EVAL)
        for m in METHODS:
            def evaluate():
                f = core.fit_method(m, x, y, d, bcl, bcr)
                return np.stack([f(xq, k) for k in (0, 1, d // 2)])
            record(f"{p}/fit/{m}", evaluate)
        if i in EXACT:
            seed = SPECS[i][5]
            o = core.reference(x, y, d, bcl, bcr, xq, orders=[0, 1, 2], n_pert=3, seed=seed)
            arrays[f"{e}/reference/ref"], arrays[f"{p}/reference/sens"] = np.asarray(o["ref"]), np.asarray(o["sens"])
            record(f"{e}/interp/exact", lambda: kdsplines.interpolate(x, y, d, bc, method="exact").c)
    for d in TABLE_DEGREES:
        T = core.kd_tables(d)
        for k in ("R", "RP", "RL"):
            arrays[f"exact/tables/d{d:02d}/{k}"] = T[k]
    return arrays, errors


def save(inputs, arrays, errors, note=""):
    GOLDEN_NPZ.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN_NPZ, **inputs, **arrays)
    GOLDEN_JSON.write_text(json.dumps(dict(recorded=str(date.today()), note=note, fingerprint=fingerprint(),
                                           errors=errors), indent=1) + "\n", encoding="utf-8")


def load():
    """(meta, {key: array}) of the recording, or None if there is none."""
    if not (GOLDEN_NPZ.exists() and GOLDEN_JSON.exists()):
        return None
    with np.load(GOLDEN_NPZ) as z:
        data = {k: z[k] for k in z.files}
    return json.loads(GOLDEN_JSON.read_text(encoding="utf-8")), data


def differences(golden, new, new_errors, keys, rtol=None):
    """Descriptions of the keys whose arrays differ: bit for bit, or beyond rtol (relative to the largest
    finite entry) if rtol is given or set in the environment variable KDSPLINES_GOLDEN_RTOL."""
    rtol = float(os.environ.get("KDSPLINES_GOLDEN_RTOL", 0)) if rtol is None else rtol
    out = []
    for k in keys:
        if k not in new:
            out.append(f"{k}: now raises {new_errors.get(k, 'nothing (missing)')}")
            continue
        a, b = golden[k], new[k]
        if a.shape != b.shape:
            out.append(f"{k}: shape {a.shape} -> {b.shape}")
            continue
        if np.array_equal(a, b, equal_nan=True):
            continue
        fin = np.isfinite(a) & np.isfinite(b)
        scale = max(float(np.max(np.abs(a[fin]), initial=0.0)), 1e-300)
        rel = float(np.max(np.abs(a[fin] - b[fin]), initial=0.0)) / scale
        special_same = np.array_equal(np.where(fin, 0, a), np.where(fin, 0, b), equal_nan=True)
        if rtol > 0 and special_same and rel <= rtol:
            continue
        out.append(f"{k}: max difference {rel:.1e} relative to the largest entry"
                   + ("" if special_same else "; inf/nan entries differ"))
    return out
