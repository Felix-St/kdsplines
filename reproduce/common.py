"""Shared parts of the reproduction scripts: paths, the four methods, the exact reference, the error measure, and the
plot style of the paper.  Everything numerical comes from the kdsplines package of this repository."""
import json
import os
import shutil
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                      # one thread per worker; timing on one core
import warnings

warnings.filterwarnings("ignore")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # the kdsplines package of this repository
import kdsplines.core as kd                             # noqa: E402
from kdsplines.core import reference                         # noqa: E402  exact reference spline (FLINT) and sensitivity

RESULTS, FIGURES, TABLES, DATA = HERE / "results", HERE / "figures", HERE / "tables", HERE / "data"
COMMERCIAL = HERE / "commercial"
U = kd.U                                                 # unit roundoff of double precision, 2^-53
METHODS = ["scipy", "bspline_ir", "kd", "kd_ir"]        # SciPy, B-spline + IR, KD, KD+IR (experimental setup)
N_EVAL = 201                                            # equally spaced evaluation points per problem
EXPLOSIVE = 1e3                                         # reference spline larger than the data by this factor


def fit(method, x, y, d, bcl, bcr):
    """Spline of one of METHODS; returns ev(xq, k) for the k-th derivative."""
    return kd.fit_method(method, x, y, d, bcl, bcr)


def rme(v, ref):
    """Relative maximum error of the values v against the reference values ref; inf if v is not finite."""
    v = np.asarray(v, float)
    if not np.all(np.isfinite(v)):
        return float("inf")
    return float(np.abs(v - ref).max() / max(np.abs(ref).max(), 1e-300))


def errors(x, y, d, bcl, bcr, xq, ref, orders):
    """RME of every method for each derivative order in orders, inf where a method fails."""
    out = {}
    for m in METHODS:
        try:
            ev = fit(m, x, y, d, bcl, bcr)
            out[m] = [rme(ev(xq, k), ref[i]) for i, k in enumerate(orders)]
        except Exception:                                # noqa: BLE001  a failing method counts as inf
            out[m] = [float("inf")] * len(orders)
    return out


def read_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# plot style of the paper
# ---------------------------------------------------------------------------------------------------------------
COLORS = dict(kd_ir="#1f5fa8", kd="#8db9e8", bspline_ir="#c62828", scipy="#f19089", maple="#8e5bb5", matlab="#3a9a5b")
STYLE = {"scipy": dict(color=COLORS["scipy"], marker="o", label="SciPy"),
         "bspline_ir": dict(color=COLORS["bspline_ir"], marker="s", label="B-spline + IR"),
         "kd": dict(color=COLORS["kd"], marker="^", label="KD (ours)"),
         "kd_ir": dict(color=COLORS["kd_ir"], marker="D", label="KD+IR (ours)")}
LABEL = {"kd_ir": "KD+IR (ours)", "kd": "KD (ours)", "bspline_ir": "B-spline + IR", "scipy": "SciPy",
         "matlab": "MATLAB", "maple": "Maple"}
FLOOR, CEIL = 1e-17, 1e8                                # plot range of errors; inf is drawn at CEIL
YTICKS = [1e-15, 1e-10, 1e-5, 1, 1e5]
USE_TEX = False


def setup_style():
    """Matplotlib settings of the paper; LaTeX text if a LaTeX installation is found."""
    global USE_TEX
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    USE_TEX = shutil.which("latex") is not None
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Computer Modern"] if USE_TEX else ["DejaVu Serif"],
        "mathtext.fontset": "cm", "text.usetex": USE_TEX,
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.4,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.markersize": 3.5, "lines.linewidth": 1.2})


def savefig(fig, name, exts=("pdf", "png")):
    import matplotlib.pyplot as plt
    FIGURES.mkdir(exist_ok=True)
    for ext in exts:
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight", pad_inches=0, dpi=200)
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf")


def clipped(v):
    v = np.asarray(v, float)
    return np.clip(np.where(np.isfinite(v), v, CEIL), FLOOR, CEIL)


def run_jobs(func, jobs, out, workers, key="key"):
    """Run func(job) for every job whose key is not yet in the JSON-lines file out, in parallel, appending each result
    as soon as it is done (restartable: rerun the script after an interruption)."""
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r[key] for r in read_jsonl(out)}
    jobs = [j for j in jobs if j[key] not in done]
    print(f"{out.name}: {len(done)} done, {len(jobs)} to run with {workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex, open(out, "a") as fh:
        futs = [ex.submit(func, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            fh.write(json.dumps(f.result()) + "\n")
            fh.flush()
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)


def random_set(path=None):
    """The problems of the random set: records of random_set.py that are not singular and not explosive."""
    recs = read_jsonl(path or RESULTS / "random_set.jsonl")
    return [r for r in recs if not r["singular"] and r["growth"] <= EXPLOSIVE]
