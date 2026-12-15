"""The problems of the random set: make_case(cid, cls) draws family, degree, BC, knots and n
from numpy.random.default_rng(cid) and returns the knots, data and BC.  Smooth problems have cid = 0..4999, rough ones
cid = 100000..104999 (cls 'unsmooth').  The random set is the 8763 of these 10^4 problems whose reference spline is
not explosive (random_set.py)."""
from math import factorial

import numpy as np

from common import kd as bc

SMOOTH = ["bandlimited", "damped", "exp", "runge"]
UNSMOOTH = ["kink", "c1", "jump", "noisy", "brownian", "random"]
L = 2 * np.pi
N_SMOOTH = N_ROUGH = 5000


def case_ids():
    """(cid, cls) of all 10^4 drawn problems."""
    return [(i, "smooth") for i in range(N_SMOOTH)] + [(100000 + i, "unsmooth") for i in range(N_ROUGH)]


def knots(kind, n, rng, a=0.0, b=2 * np.pi):
    if kind == "equidistant":
        return np.linspace(a, b, n)
    if kind == "jittered":
        x = np.linspace(a, b, n)
        x[1:-1] += rng.uniform(-0.4, 0.4, n - 2) * (b - a) / (n - 1)
        return x
    if kind == "random":
        while True:
            x = np.sort(np.r_[a, rng.uniform(a, b, n - 2), b])
            if np.diff(x).min() > 1e-6 * (b - a):
                return x
    if kind == "graded":
        r = 1e3 ** (1 / (n - 2))
        h = r ** np.arange(n - 1)
        return a + np.r_[0, np.cumsum(h)] / h.sum() * (b - a)
    if kind == "clustered":
        base = np.linspace(a, b, n // 2 + 1)
        h = base[1] - base[0]
        return np.sort(np.r_[base, base[1:-1 if n % 2 == 0 else -1][: n - len(base)] + 1e-3 * h])[:n]
    raise ValueError(kind)


class Truth:
    """sum of Re(c e^{lam x}) + Re(c / (x - p)) terms plus optional non-smooth parts."""

    def __init__(self, exps=(), poles=(), kink=None, c1=None, jump=None, path=None):
        self.exps, self.poles, self.kink, self.c1, self.jump, self.path = exps, poles, kink, c1, jump, path

    def __call__(self, k, x):
        x = np.asarray(x, float)
        if self.path is not None:
            grid, vals = self.path
            return np.interp(x, grid, vals) if k == 0 else np.full_like(x, np.nan)
        out = np.zeros_like(x)
        for c, lam in self.exps:
            out += np.real(c * lam ** k * np.exp(lam * x))
        for c, p in self.poles:
            out += np.real(c * (-1) ** k * float(factorial(k)) / (x - p) ** (k + 1))
        if self.kink is not None:
            b, c = self.kink
            out += b * np.abs(x - c) if k == 0 else (b * np.sign(x - c) if k == 1 else 0.0)
        if self.c1 is not None:
            b, c = self.c1
            u = x - c
            out += [b * u * np.abs(u), 2 * b * np.abs(u), 2 * b * np.sign(u)][k] if k <= 2 else 0.0
        if self.jump is not None:
            b, c = self.jump
            out += b * (x >= c) if k == 0 else 0.0
        return out


def base_bandlimited(rng):
    return [(rng.normal() * np.exp(1j * rng.uniform(0, 2 * np.pi)) , 1j * rng.uniform(0.3, 3.0)) for _ in range(3)]


def make_case(cid, cls):
    rng = np.random.default_rng(cid)
    fam = rng.choice(SMOOTH if cls == "smooth" else UNSMOOTH)
    d = int(rng.choice(np.arange(3, 26, 2)))
    bcn = str(rng.choice(["natural", "clamped"]))
    kn = str(rng.choice(["equidistant", "jittered", "random", "graded", "clustered"]))
    n = int(rng.integers(15, 81))
    x = knots(kn, n, rng)
    meta = {}
    if fam == "bandlimited":
        tr = Truth(exps=base_bandlimited(rng))
    elif fam == "damped":
        tr = Truth(exps=[(np.exp(1j * rng.uniform(0, 2 * np.pi)), -rng.uniform(0, 0.5) + 1j * rng.uniform(0.5, 4))])
    elif fam == "exp":
        tr = Truth(exps=[(1.0, rng.uniform(-1, 1)), (rng.normal(), 0.0)])
    elif fam == "runge":
        a, c0 = rng.uniform(0.5, 20), rng.uniform(0.3 * L, 0.7 * L)
        b = 1 / np.sqrt(a)
        tr = Truth(poles=[(-1j / np.sqrt(a), c0 + 1j * b)])                 # = 1 / (1 + a (x - c0)^2)
        meta = dict(a=a)
    elif fam in ("kink", "c1", "jump"):
        c0, b = rng.uniform(0.25 * L, 0.75 * L), rng.uniform(0.5, 2) * rng.choice([-1, 1])
        tr = Truth(exps=base_bandlimited(rng), **{fam: (b, c0)})
    elif fam == "noisy":
        tr = Truth(exps=base_bandlimited(rng))
        meta = dict(sigma=float(10 ** rng.uniform(-6, -1)))
    elif fam == "brownian":
        grid = np.linspace(0, L, 20001)
        path = np.r_[0, np.cumsum(rng.normal(size=20000) * np.sqrt(L / 20000))]
        tr = Truth(path=(grid, path))
        x = np.unique(grid[np.clip(np.searchsorted(grid, x), 0, 20000)])
        while len(x) < n:                                                 # re-fill collisions
            x = np.unique(np.r_[x, grid[rng.integers(0, 20001, n - len(x))]])
        x = np.r_[grid[0], x[1:-1], grid[-1]] if x[0] != grid[0] else x
        x[-1] = grid[-1]
    else:  # random
        tr = None
    if tr is None:
        y = rng.standard_normal(len(x))
    else:
        y = tr(0, x)
        if fam == "noisy":
            y = y + meta["sigma"] * rng.standard_normal(len(x))
    lo, ro = bc.bc_orders(d, bcn)
    smooth_ends = fam not in ("brownian", "random")
    val = lambda k, z: float(tr(k, np.array([z]))[0]) if (bcn == "clamped" and smooth_ends) else 0.0
    bcl, bcr = [(k, val(k, x[0])) for k in lo], [(k, val(k, x[-1])) for k in ro]
    truth_orders = {"kink": [0, 1], "c1": [0, 1, 2], "jump": [0], "noisy": [0, 1], "brownian": [0], "random": []}.get(
        fam, list(range(min(4, d))))
    return dict(id=cid, cls=cls, family=str(fam), d=d, bc=bcn, knots=kn, n=len(x), **meta), x, y, bcl, bcr, tr, \
        [k for k in truth_orders if k < d]
