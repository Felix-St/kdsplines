"""All figures and tables of the paper, and the numbers quoted in the text, from the results of the experiments
(results/*.json*, and commercial/results_random.jsonl for MATLAB and Maple).  Nothing is recomputed here except the
two splines of the visual abstract.  Writes figures/*.pdf, tables/*.tex and report.txt; parts whose results are
missing are skipped with a message.
usage: python figures.py [part ...]      parts: abstract accuracy ranking randomset commercial even limits units runtime"""
import json
import sys

import numpy as np

from common import (CEIL, COLORS, COMMERCIAL, EXPLOSIVE, FLOOR, LABEL, METHODS, RESULTS, STYLE, TABLES, U, YTICKS,
                    clipped, fit, kd, reference, random_set, read_jsonl, savefig, setup_style)

from autorank import autorank                                  # noqa: E402  before LaTeX is switched on (it refuses usetex)

setup_style()
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402

PANELS = [("smooth", "natural"), ("smooth", "clamped"), ("rough", "natural"), ("rough", "clamped")]
RANKED = ["kd_ir", "kd", "bspline_ir", "scipy", "matlab", "maple"]
BUDGET = 10.0                                                  # s per spline for MATLAB and Maple (experimental setup)
REPORT = {}                                                    # part -> lines of report.txt
PART = [None]


def say(*lines):
    for line in lines:
        print("  " + line)
        REPORT.setdefault(PART[0], []).append(line)


def data(r):
    return "smooth" if r["cls"] == "smooth" else "rough"


def write_table(name, lines):
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote tables/{name}.tex")


def legend_above(fig, handles, labels):
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), frameon=False,
               columnspacing=1.4, handlelength=1.8)


def method_lines(ax, recs, err, sens):
    """Median (line) and interquartile range (band) over the records of each degree, for the four methods and the
    inherent sensitivity (dashed)."""
    ds = sorted({r["d"] for r in recs})
    for m in METHODS:
        st = STYLE[m]
        v = [[err(r, m) for r in recs if r["d"] == d] for d in ds]
        ax.semilogy(ds, clipped([np.median(e) for e in v]), marker=st["marker"], color=st["color"], label=st["label"])
        ax.fill_between(ds, clipped([np.percentile(e, 25) for e in v]), clipped([np.percentile(e, 75) for e in v]),
                        color=st["color"], alpha=0.15, lw=0)
    ax.semilogy(ds, clipped([np.median([sens(r) for r in recs if r["d"] == d]) for d in ds]), "k--", lw=0.9,
                label="inherent sensitivity")
    ax.set_yticks(YTICKS)
    ax.set_ylim(FLOOR, CEIL * 3)


def four_panels(recs, err, sens, name, xticks):
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
    for ax, (dat, bcn) in zip(axs, PANELS):
        method_lines(ax, [r for r in recs if data(r) == dat and r["bc"] == bcn], err, sens)
        ax.set(title=f"{dat} data, {bcn} BC", xlabel="degree $d$", xticks=xticks)
    axs[0].set_ylabel("relative maximum error")
    legend_above(fig, *axs[0].get_legend_handles_labels())
    fig.tight_layout(w_pad=0.6)
    savefig(fig, name)


# ---------------------------------------------------------------------------------------------------------------
def abstract():
    """Visual abstract (spline_comparison): SciPy and KD+IR on sin data, n = 20, natural BC, d = 11 on random knots
    and d = 21 on equidistant knots, with the reference spline.  Compact: shared y axis with marks at 1 and -1, no axis
    labels, legend directly on top."""
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 1.7), sharey=True)
    for ax, (kn, d, seed) in zip(axs, (("random", 11, 5), ("equidistant", 21, 0))):
        x, y, bcl, bcr = kd.make_problem("sin", kn, 20, d, "natural", seed=seed)
        xq = np.linspace(x[0], x[-1], 1201)
        ref = reference(x, y, d, bcl, bcr, xq, orders=[0], n_pert=0, seed=seed)["ref"][0]
        cur = {m: fit(m, x, y, d, bcl, bcr)(xq, 0) for m in ("scipy", "kd_ir")}
        ax.plot(xq, ref, color="0.72", lw=6, solid_capstyle="round", label="reference spline", zorder=1)
        ax.plot(xq, cur["scipy"], color=COLORS["scipy"], lw=1.4, label="SciPy", zorder=2)
        ax.plot(xq, cur["kd_ir"], color=COLORS["kd_ir"], lw=1.4, label="ours", zorder=3)
        ax.plot(x, y, "o", ms=4, mfc="white", mec="k", mew=0.9, label="data", zorder=4)
        ax.set_ylim(-1.45, 1.45)
        ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        ax.tick_params(axis="y", length=0, labelleft=ax is axs[0])
        e = {m: float(np.abs(cur[m] - ref).max() / np.abs(ref).max()) for m in cur}
        say(f"abstract, {kn} knots, d={d}: RME SciPy {e['scipy']:.1e}, KD+IR {e['kd_ir']:.1e}")
    axs[0].set_yticks([-1, 0, 1], ["$-1$", "", "$1$"])
    fig.tight_layout(w_pad=0.4)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, axs[0].get_position().y1),
               frameon=False, fontsize=9, borderaxespad=0.1, borderpad=0.1, columnspacing=1.5)
    savefig(fig, "spline_comparison", ("pdf", "png", "svg"))                # svg: docs/assets/ of the README


def accuracy(R):
    """Figures 5 and 6: value error against the degree, and the error of every derivative order at d = 21."""
    four_panels(R, lambda r, m: r["err"][m][0], lambda r: r["sens"][0], "paper_accuracy", [5, 10, 15, 20, 25])
    d = 21
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
    for ax, (dat, bcn) in zip(axs, PANELS):
        sub = [r for r in R if r["d"] == d and data(r) == dat and r["bc"] == bcn]
        for m in METHODS:
            st = STYLE[m]
            ax.semilogy(range(d), clipped([np.median([r["err"][m][k] for r in sub]) for k in range(d)]),
                        marker=st["marker"], color=st["color"], label=st["label"])
        ax.semilogy(range(d), clipped([np.median([r["sens"][k] for r in sub]) for k in range(d)]), "k--", lw=0.9,
                    label="inherent sensitivity")
        ax.set(title=f"{dat} data, {bcn} BC", xlabel=r"derivative order $\xi$", ylim=(FLOOR, CEIL * 3), xticks=[0, 5, 10, 15, 20])
        ax.set_yticks(YTICKS)
    axs[0].set_ylabel("relative maximum error")
    legend_above(fig, *axs[0].get_legend_handles_labels())
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "paper_derivatives")
    for dat, bcn in PANELS:
        sub = [r for r in R if data(r) == dat and r["bc"] == bcn]
        for d in (13, 21, 25):
            s = [r for r in sub if r["d"] == d]
            say(f"accuracy {dat:6s} {bcn:8s} d={d}: median RME " +
                ", ".join(f"{m} {np.median([r['err'][m][0] for r in s]):.0e}" for m in METHODS) +
                f", inherent {np.median([r['sens'][0] for r in s]):.0e}")


# ---------------------------------------------------------------------------------------------------------------
def commercial_errors(R):
    """Error matrix of the six ranked methods on the random set: inf where a method returns no result (error, run
    that does not return, over the budget, BC it cannot impose)."""
    C = {}
    for r in read_jsonl(COMMERCIAL / "results_random.jsonl"):
        C.setdefault(r["key"], {})[r["impl"]] = r

    def res(r):
        if r is None:
            return np.inf
        if r["status"] == 1 or not np.isfinite(r["err"]) or (r["time"] or 0) > BUDGET:
            return np.inf
        return r["err"]

    E = []
    for r in R:
        c = C.get(r["key"], {})
        e = [r["err"][m][0] for m in ("kd_ir", "kd", "bspline_ir", "scipy")]
        e.append(np.inf if r["bc"] == "natural" else res(c.get("matlab_spapi_clamped")))
        sym = res(c.get("maple_natural" if r["bc"] == "natural" else "maple_clamped"))
        e.append(min(sym, res(c.get("maple_fast_natural"))) if r["bc"] == "natural" else sym)
        E.append(e)
    return np.array(E, float), C, res


def autorank_of(E):
    import pandas as pd
    S = -np.log10(np.clip(E, 1e-17, 1.0))
    S[~np.isfinite(E)] = -1.0                                 # no result: below every computed result
    df = pd.DataFrame(S, columns=[LABEL[k] for k in RANKED])
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):                    # autorank prints its tables
        res = autorank(df, alpha=0.05, verbose=False, order="descending", force_mode="nonparametric")
    return {k: float(res.rankdf.loc[LABEL[k], "meanrank"]) for k in RANKED}, float(res.cd)


def ranking(R):
    """Critical difference diagram, most accurate method (overall and by category), mean ranks by category."""
    if not (COMMERCIAL / "results_random.jsonl").exists():
        print("  ranking skipped: commercial/results_random.jsonl missing")
        return
    E, _, _ = commercial_errors(R)
    rank, cd = autorank_of(E)
    say("ranking, random set: " + ", ".join(f"{LABEL[k]} {v:.2f}" for k, v in rank.items()) + f"; CD {cd:.2f}")
    order = sorted(rank, key=rank.get)
    k = len(order)
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    ax.set(xlim=(k + 2.6, 1 - 2.6), ylim=(-(k / 2) * 0.5 - 0.3, 1.25))
    ax.axis("off")
    ax.plot([k, 1], [0, 0], "k", lw=0.9)
    for t in np.arange(1, k + 0.01, 0.5):
        ax.plot([t, t], [0, 0.12 if t == int(t) else 0.06], "k", lw=0.9)
        if t == int(t):
            ax.text(t, 0.2, f"{int(t)}", ha="center", va="bottom")
    ax.plot([k, k - cd], [0.85, 0.85], "k", lw=1.2)
    for t in (k, k - cd):
        ax.plot([t, t], [0.78, 0.92], "k", lw=1.2)
    ax.text(k - cd / 2, 0.97, "CD", ha="center", va="bottom")
    half = (k + 1) // 2
    for side, group in (("right", order[:half]), ("left", order[half:][::-1])):
        for i, m in enumerate(group):
            y, xe = -0.5 * (i + 1), (1 - 0.35 if side == "right" else k + 0.35)
            ax.plot([rank[m], rank[m], xe], [0, y, y], "k", lw=0.9)
            ax.text(xe + (-0.1 if side == "right" else 0.1), y, f"{LABEL[m]} ({rank[m]:.2f})", va="center",
                    ha="left" if side == "right" else "right")
    assert np.diff([rank[m] for m in order]).min() > cd, "methods within CD of each other: draw connecting bars"
    savefig(fig, "paper_ranking")

    best = np.argmin(np.where(np.isfinite(E), np.maximum(E, 1e-17), np.inf), axis=1)   # ties: first listed method
    Cl = np.clip(np.where(np.isfinite(E), E, np.inf), 1e-17, None)
    say("most accurate (ties for the first listed): " + ", ".join(f"{LABEL[m]} {np.mean(best == j):.1%}" for j, m in enumerate(RANKED)),
        "within a factor of ten of the most accurate: " + ", ".join(f"{LABEL[m]} {np.mean(Cl[:, j] <= 10 * Cl.min(1)):.1%}"
                                                                    for j, m in enumerate(RANKED)),
        f"KD+IR more accurate than SciPy {np.mean(Cl[:, 0] < Cl[:, 3]):.1%}, SciPy more accurate than KD+IR {np.mean(Cl[:, 3] < Cl[:, 0]):.1%}")
    deg = lambda lo, hi: (lambda r: lo <= r["d"] <= hi)
    groups = [[("all problems", lambda r: True)],
              [(f"{dat}, {b} BC", lambda r, dat=dat, b=b: data(r) == dat and r["bc"] == b) for dat, b in PANELS],
              [(f"$d={lo},\\dots,{hi}$", deg(lo, hi)) for lo, hi in ((3, 7), (9, 15), (17, 25))],
              [(f"{kn} knots", lambda r, kn=kn: r["knots"] == kn) for kn in ("equidistant", "jittered", "random", "graded", "clustered")]]
    for full in (False, True):
        gs = groups if full else groups[:2]
        fig, ax = plt.subplots(figsize=(6.2, 3.6 if full else 1.9))
        y, ticks = 0.0, []
        for g in gs:
            for name, cond in g:
                sel = np.array([cond(r) for r in R])
                left = 0.0
                for j, m in enumerate(RANKED):
                    w = 100 * np.mean(best[sel] == j)
                    ax.barh(y, w, left=left, height=0.72, color=COLORS[m])
                    if w >= 5:
                        ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                                color="0.1" if m in ("kd", "scipy") else "white")
                    left += w
                ticks.append((y, name))
                y += 1
            y += 0.55
        ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="share of problems on which the method is the most accurate [" +
               (r"\%" if plt.rcParams["text.usetex"] else "%") + "]")
        ax.grid(visible=False)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in RANKED], [LABEL[m] for m in RANKED],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False, columnspacing=0.8,
                  handlelength=1.0, handletextpad=0.4, fontsize=7.5)
        savefig(fig, "paper_which_full" if full else "paper_which")

    cats = [("Random set", lambda r: True), ("Natural", lambda r: r["bc"] == "natural"),
            ("Clamped", lambda r: r["bc"] == "clamped"), ("Smooth data", lambda r: data(r) == "smooth"),
            ("Rough data", lambda r: data(r) == "rough"), ("$d=3,\\dots,7$", deg(3, 7)), ("$d=9,\\dots,15$", deg(9, 15)),
            ("$d=17,\\dots,25$", deg(17, 25))] + \
           [(f"{kn.capitalize()} knots", lambda r, kn=kn: r["knots"] == kn) for kn in ("equidistant", "jittered", "random", "graded", "clustered")]
    rule = ("Random set", "Clamped", "Rough data", "$d=17,\\dots,25$")
    head = ["Category", "Problems", "KD+IR", "KD", "B-spline + IR", "SciPy", r"\matlab", r"\maple"]
    T1 = [r"\begin{tabular}{lrcccccccc}", r"\toprule", " & ".join(head + ["CD", "Ours best"]) + r" \\", r"\midrule"]
    for lab, cond in cats:
        sel = np.array([cond(r) for r in R])
        mr, c = autorank_of(E[sel])
        Cl = np.clip(np.where(np.isfinite(E[sel]), E[sel], np.inf), 1e-17, None)
        ours = np.mean(Cl[:, :2].min(1) <= Cl[:, 2:].min(1))
        lo, n = min(mr.values()), int(sel.sum())
        T1.append(" & ".join([lab, str(n)] + [(rf"\textbf{{{v:.2f}}}" if v == lo else f"{v:.2f}") for v in mr.values()]
                             + [f"{c:.2f}", f"{100 * ours:.0f}\\,\\%"]) + r" \\")
        if lab in rule:
            T1.append(r"\midrule")
        say(f"ranking {lab:22s} n={n}: " + ", ".join(f"{k} {v:.2f}" for k, v in mr.items()) + f"; CD {c:.2f}; ours best {ours:.0%}")
    write_table("ranking_categories", T1 + [r"\bottomrule", r"\end{tabular}"])


def randomset(R, A):
    """Table of the composition of the random set; counts of the drawn problems."""
    explosive = [r for r in A if not r["singular"] and r["growth"] > EXPLOSIVE]
    say(f"random set: {len(A)} problems drawn, {sum(r['singular'] for r in A)} singular, {len(explosive)} explosive "
        f"removed, {len(R)} remain; knots n = {min(r['n'] for r in R)}..{max(r['n'] for r in R)}")
    rows = [("Smooth data", "family", [("bandlimited", "sum of three sinusoids"), ("damped", "damped oscillation"),
                                       ("exp", "exponential function"), ("runge", "Runge function $1/(1+a(x-c)^2)$")]),
            ("Rough data", "family", [("kink", "three sinusoids with a kink"),
                                      ("c1", "three sinusoids with a jump in the second derivative"),
                                      ("jump", "three sinusoids with a jump"), ("noisy", "three sinusoids with noise"),
                                      ("brownian", "Brownian path"), ("random", "independent standard normal values")]),
            ("Boundary conditions", "bc", [("natural", "natural"), ("clamped", "clamped")]),
            ("Knots", "knots", [("equidistant", "equidistant"), ("jittered", r"jittered (shifted by up to $\pm40\,\%$ of the spacing)"),
                                ("random", "uniformly random"), ("graded", "graded (geometric, last interval $10^3$ times the first)"),
                                ("clustered", "clustered (pairs of knots $10^{-3}$ spacings apart)")]),
            ("Degree", "d", [((3, 7), "$d=3,5,7$"), ((9, 15), "$d=9,\\dots,15$"), ((17, 25), "$d=17,\\dots,25$")])]
    T = [r"\begin{tabular}{llrr}", r"\toprule", r"& Property & Problems & Share \\", r"\midrule"]
    for head, field, vals in rows:
        for i, (v, text) in enumerate(vals):
            n = sum((v[0] <= r["d"] <= v[1]) if field == "d" else r[field] == v for r in R)
            T.append(f"{head if i == 0 else ''} & {text} & {n} & {100 * n / len(R):.1f}\\,\\% \\\\")
        T.append(r"\midrule")
    T += [f"All problems & & {len(R)} & 100\\,\\% \\\\", r"\bottomrule", r"\end{tabular}"]
    write_table("randomset", T)


def commercial(R):
    """Table of the MATLAB and Maple appendix and its numbers: MATLAB and Maple on the random set."""
    if not (COMMERCIAL / "results_random.jsonl").exists():
        print("  commercial skipped: commercial/results_random.jsonl missing")
        return
    E, C, res = commercial_errors(R)
    rec = lambda r, impl: C.get(r["key"], {}).get(impl)
    rows = [("natural", "Inherent", lambda r: r["sens"][0], False),
            ("natural", "KD+IR", lambda r: r["err"]["kd_ir"][0], False),
            ("natural", "SciPy", lambda r: r["err"]["scipy"][0], False),
            ("natural", r"\maple, symbolic", lambda r: res(rec(r, "maple_natural")), True),
            ("natural", r"\maple, numeric", lambda r: res(rec(r, "maple_fast_natural")), True),
            ("clamped", "Inherent", lambda r: r["sens"][0], False),
            ("clamped", "KD+IR", lambda r: r["err"]["kd_ir"][0], False),
            ("clamped", "SciPy", lambda r: r["err"]["scipy"][0], False),
            ("clamped", r"\maple, symbolic", lambda r: res(rec(r, "maple_clamped")), True),
            ("clamped", r"\matlab", lambda r: res(rec(r, "matlab_spapi_clamped")), True)]
    DEG = [5, 9, 13, 17, 21, 25]
    p10 = lambda v: f"$10^{{{int(np.round(np.log10(max(v, 1e-17))))}}}$"
    T = [r"\begin{tabular}{lllcccccc}", r"\toprule",
         "Conditions & Implementation & & " + " & ".join(f"$d={d}$" for d in DEG) + r" \\", r"\midrule"]
    for i, (bcn, lab, f, show_result) in enumerate(rows):
        if i == 5:
            T.append(r"\midrule")
        cols = {d: np.array([f(r) for r in R if r["bc"] == bcn and r["d"] == d]) for d in DEG}
        first = bcn if lab == "Inherent" else ""
        T.append(f"{first} & {lab} & median & " + " & ".join(p10(np.median(c[np.isfinite(c)])) for c in cols.values()) + r" \\")
        T.append(r" &  & 90\,\% & " + " & ".join(p10(np.quantile(c[np.isfinite(c)], 0.9)) for c in cols.values()) + r" \\")
        if show_result:
            T.append(r" &  & result & " + " & ".join(f"{100 * np.mean(np.isfinite(c)):.0f}\\,\\%" for c in cols.values()) + r" \\")
        if bcn == "natural" and lab == r"\maple, numeric":
            T.append(r" & \matlab & & \multicolumn{6}{c}{natural conditions cannot be expressed} \\")
    write_table("commercial", T + [r"\bottomrule", r"\end{tabular}"])
    for bcn, impl in (("natural", "maple_natural"), ("natural", "maple_fast_natural"), ("natural", "maple"),
                      ("clamped", "maple_clamped"), ("clamped", "matlab_spapi_clamped")):
        sub = [r for r in R if r["bc"] == bcn]
        e = np.array([min(res(rec(r, "maple_natural")), res(rec(r, "maple_fast_natural"))) if impl == "maple"
                      else res(rec(r, impl)) for r in sub])
        sens = np.array([max(r["sens"][0], U) for r in sub])
        within = lambda v: np.mean(v <= 100 * sens)
        t = [rec(r, impl)["time"] for r in sub if impl != "maple" and rec(r, impl) and rec(r, impl)["status"] in (0, 3)]
        say(f"commercial {bcn} {impl}: {len(sub)} problems, result {np.mean(np.isfinite(e)):.0%}, within 100x inherent "
            f"{within(e):.0%} (SciPy {within(np.array([r['err']['scipy'][0] for r in sub])):.0%}, KD+IR "
            f"{within(np.array([r['err']['kd_ir'][0] for r in sub])):.0%}), more accurate than KD+IR by >10x "
            f"{int(np.sum(10 * e < np.array([r['err']['kd_ir'][0] for r in sub])))}"
            + (f", median time {np.median(t):.2g} s" if t else ""))
    m = [rec(r, "matlab_spapi_clamped") for r in R if r["bc"] == "clamped"]
    bad = [q for q, r in zip(m, [r for r in R if r["bc"] == "clamped"])
           if q and q["status"] in (0, 3) and q["err"] > max(100 * max(r["sens"][0], U), 1e-10)]
    say(f"commercial MATLAB: {sum(q['status'] == 1 for q in m if q)} runs end with an error; of {len(bad)} inaccurate "
        f"results (>1e-10 and >100x inherent) {sum(q['status'] == 3 for q in bad)} with a warning; "
        f"warnings on accurate results {sum(q['status'] == 3 for q in m if q and q not in bad)}")
    hung = [r for r in R if r["bc"] == "natural" and rec(r, "maple_fast_natural") and np.isnan(rec(r, "maple_fast_natural")["time"])]
    if hung:
        say(f"commercial Maple ArrayInterpolation does not return on {len(hung)} problems, smallest d*n "
            f"{min(r['d'] * r['n'] for r in hung)}")


# ---------------------------------------------------------------------------------------------------------------
def even():
    """paper_even: the random set at the next even degree."""
    A = read_jsonl(RESULTS / "even.jsonl")
    if not A:
        print("  even skipped: results/even.jsonl missing")
        return
    sing = sum(r["singular"] for r in A)
    R = [r for r in A if not r["singular"]]
    expl = [r for r in R if r["growth"] > EXPLOSIVE]
    say(f"even: {len(A)} problems, {sing} singular, {len(expl)} explosive ({len(expl) / len(R):.1%})")
    reg = [r for r in R if r["growth"] <= EXPLOSIVE]
    four_panels(reg, lambda r, m: r["err"][m], lambda r: r["sens"][0], "paper_even", [4, 10, 16, 22, 26])
    for dat, bcn in PANELS:
        s = [r for r in reg if data(r) == dat and r["bc"] == bcn and r["d"] == 26]
        say(f"even {dat} {bcn} d=26: median RME " + ", ".join(f"{m} {np.median([r['err'][m] for r in s]):.0e}" for m in METHODS)
            + f", inherent {np.median([r['sens'][0] for r in s]):.0e}")
    ratio = np.array([r["err"]["kd_ir"] / max(r["sens"][0], U) for r in expl])
    say(f"even explosive: KD+IR above 100x inherent in {np.mean(ratio > 100):.0%}")


def limits():
    """paper_limits: the random set at d = 25, 27, ..., 51 (problems that qualify for degree 51), all non-singular
    problems including explosive splines, median over the same problems at every degree."""
    A = read_jsonl(RESULTS / "limits.jsonl")
    if not A:
        print("  limits skipped: results/limits.jsonl missing")
        return
    R = [r for r in A if not r["singular"]]
    say(f"limits: {len({r['id'] for r in A})} problems at d=25..51, {len(A)} cases, {len(A) - len(R)} singular, "
        f"{sum(r['growth'] > EXPLOSIVE for r in R)} explosive")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
    for ax, (dat, bcn) in zip(axs, PANELS):
        sub = [r for r in R if data(r) == dat and r["bc"] == bcn]
        ds = sorted({r["d"] for r in sub})
        at = lambda d: [r for r in sub if r["d"] == d]
        for m in METHODS:
            st = STYLE[m]
            ax.semilogy(ds, [max(np.median([r["err"][m] for r in at(d)]), FLOOR) for d in ds],
                        marker=st["marker"], ms=3, color=st["color"], label=st["label"])
        ax.semilogy(ds, [np.median([r["sens"][0] for r in at(d)]) for d in ds], "k--", lw=0.9, label="inherent sensitivity")
        ax.set(title=f"{dat} data, {bcn} BC", xlabel="degree $d$", ylim=(FLOOR, 1e50), xlim=(24, 52), xticks=[25, 31, 37, 43, 51])
        ax.set_yticks([1e-15, 1e-5, 1e5, 1e15, 1e25, 1e35, 1e45])
        for d in (25, 51):
            say(f"limits {dat} {bcn} d={d} ({len(at(d))} problems): median RME " +
                ", ".join(f"{m} {np.median([r['err'][m] for r in at(d)]):.0e}" for m in METHODS) +
                f", inherent {np.median([r['sens'][0] for r in at(d)]):.0e}")
    axs[0].set_ylabel("relative maximum error")
    legend_above(fig, *axs[0].get_legend_handles_labels())
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "paper_limits")


def units():
    """paper_units, paper_units_cubic: public time series, quintic and cubic natural spline."""
    for name, out in (("quintic", "paper_units"), ("cubic", "paper_units_cubic")):
        path = RESULTS / f"units_{name}.json"
        if not path.exists():
            print(f"  units skipped: {path.name} missing")
            continue
        R = json.loads(path.read_text())
        mu = r"\textmu s" if plt.rcParams["text.usetex"] else "us"
        short = {"FRED 10-y yield, daily": "FRED yield, daily", "Open-Meteo temperature, hourly": "Open-Meteo, hourly",
                 "Binance BTC/USDT close, hourly": "Binance BTC, hourly", "EuRoC MH01 position x, 20 Hz": "EuRoC, 20 Hz",
                 "PX4 quadrotor altitude, 10 Hz": "PX4 altitude, 10 Hz", "PX4 quadrotor altitude (GNSS), 5 Hz": "PX4 GNSS, 5 Hz"}
        red = COLORS["scipy"]
        cols = [("scipy", "SciPy", dict(marker="o", color=red), -0.3),
                ("scipy_rescaled", "SciPy, time rescaled", dict(marker="o", color=red, mfc="white"), -0.15)] + \
               [(m, STYLE[m]["label"], dict(marker=STYLE[m]["marker"], color=STYLE[m]["color"]), dy)
                for m, dy in (("bspline_ir", 0.0), ("kd", 0.15), ("kd_ir", 0.3))]
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        for i, r in enumerate(R):
            for k, _, st, dy in cols:
                ax.plot([max(min(r[k], CEIL * 1e28), FLOOR)], [i + dy], ls="none", ms=4.5, **st)
        ax.set_xscale("log")
        ax.set_yticks(range(len(R)), [f"{short[r['series'].strip()]} ({r['unit'].split()[0].replace('us', mu)})" for r in R])
        ax.set_ylim(len(R) - 0.5, -0.5)
        ax.set(xlim=(FLOOR, 1e36), xlabel="relative maximum error")
        ax.set_xticks([1e-15, 1e-5, 1e5, 1e15, 1e25, 1e35])
        ax.legend([Line2D([], [], ls="none", ms=4.5, **st) for _, _, st, _ in cols], [lab for _, lab, _, _ in cols],
                  loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handletextpad=0.2)
        savefig(fig, out)
        for r in R:
            say(f"units {name} {r['series'].strip():36s} {r['unit']:16s} n={r['n']}: " +
                ", ".join(f"{k} {r[k]:.0e}" for k, *_ in cols))


def runtime():
    """paper_runtime and the times quoted in the performance section."""
    path = RESULTS / "runtime.json"
    if not path.exists():
        print("  runtime skipped: results/runtime.json missing")
        return
    R = json.loads(path.read_text())
    red, blue, dark = COLORS["scipy"], COLORS["kd_ir"], COLORS["bspline_ir"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for d, ls in ((5, "-"), (21, "--")):
        c = sorted([r for r in R if r["kind"] == "fit" and r["d"] == d], key=lambda r: r["n"])
        ax.loglog([r["n"] for r in c], [r["scipy"] for r in c], ls, color=red, marker="o", ms=3)
        ax.loglog([r["n"] for r in c], [r["kd_ir"] for r in c], ls, color=blue, marker="D", ms=3)
        o = [r for r in c if "reference" in r]
        ax.loglog([r["n"] for r in o], [r["reference"] for r in o], ls, color="k", marker="x", ms=3)
    ax.set(xlabel="number of knots $n$", ylabel="fit time [s]")
    h = [Line2D([], [], color=red, marker="o", ms=3), Line2D([], [], color=blue, marker="D", ms=3),
         Line2D([], [], color="k", marker="x", ms=3), Line2D([], [], color="0.4", ls="-"), Line2D([], [], color="0.4", ls="--")]
    ax.legend(h, ["SciPy", "KD+IR (ours)", "reference spline", "$d=5$", "$d=21$"], fontsize=7, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0)
    E = sorted([r for r in R if r["kind"] == "eval"], key=lambda r: r["d"])
    for m, col, mk, mfc, lab in (("scipy", red, "o", red, "SciPy (de Boor)"), ("scipy_ppoly", dark, "s", "white", "SciPy, power form"),
                                 ("kd_ir", blue, "D", blue, "KD+IR (ours)")):
        bx.semilogy([r["d"] for r in E], [r[m] / r["points"] * 1e9 for r in E], color=col, marker=mk, ms=3, mfc=mfc, label=lab)
    bx.set(xlabel="degree $d$", ylabel="evaluation time per point [ns]", xticks=[5, 10, 15, 20, 25])
    bx.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0)
    fig.tight_layout(w_pad=2.0)
    savefig(fig, "paper_runtime")
    for d in (5, 13, 21):
        c = {r["n"]: r for r in R if r["kind"] == "fit" and r["d"] == d}
        say(f"runtime fit d={d}: KD+IR / SciPy " + ", ".join(f"n={n} {c[n]['kd_ir'] / c[n]['scipy']:.2f}" for n in sorted(c)))
    ref = [r for r in R if r["kind"] == "fit" and "reference" in r and r["d"] == 5 and r["n"] == 2000]
    if ref:
        say(f"runtime reference spline d=5 n=2000: {ref[0]['reference']:.0f} s")
    for r in E:
        if r["d"] in (5, 21):
            say(f"runtime eval d={r['d']} n=200: per point de Boor {r['scipy'] / r['points'] * 1e9:.1f} ns, SciPy power form "
                f"{r['scipy_ppoly'] / r['points'] * 1e9:.1f} ns, KD+IR {r['kd_ir'] / r['points'] * 1e9:.1f} ns; conversion "
                f"{r['convert'] * 1e3:.2f} ms")
    fit200 = {r["d"]: r for r in R if r["kind"] == "fit" and r["n"] == 200}
    for r in [r for r in E if r["d"] in fit200] + [r for r in R if r["kind"] == "convert"]:
        f = fit200[r["d"]] if r["kind"] == "eval" else r
        say(f"runtime conversion d={r['d']} n={r['n']}: {r['convert'] * 1e3:.2f} ms = {r['convert'] / f['scipy']:.1f} x SciPy fit, "
            f"{r['convert'] / f['kd_ir']:.1f} x KD+IR fit")
    I = [r for r in R if r["kind"] == "ir_steps"]
    for n in sorted({r["n"] for r in I}):
        for d in sorted({r["d"] for r in I}):
            rr = sorted([r for r in I if r["n"] == n and r["d"] == d], key=lambda r: r["steps"])
            t = np.array([r["time"] for r in rr])
            ph = rr[2]["phases"]
            say(f"runtime IR n={n} d={d}: one step {np.polyfit(range(len(t)), t, 1)[0] / t[0]:.1%} of the fit without "
                f"refinement, two steps {t[2] / t[0] - 1:+.0%}; share of the two steps in the fit {ph[3] / sum(ph):.0%}")
    P = [r for r in R if r["kind"] == "inputs"]
    for n in sorted({r["n"] for r in P}):
        for d in sorted({r["d"] for r in P}):
            s = [r for r in P if r["n"] == n and r["d"] == d]
            say(f"runtime inputs n={n} d={d}: max/min over data, knots, BC " +
                ", ".join(f"{k} {max(r[k] for r in s) / min(r[k] for r in s):.2f}" for k in ("scipy_fit", "kd_fit", "scipy_eval", "kd_eval")))


# ---------------------------------------------------------------------------------------------------------------
PARTS = ["abstract", "accuracy", "ranking", "randomset", "commercial", "even", "limits", "units", "runtime"]

if __name__ == "__main__":
    parts = sys.argv[1:] or PARTS
    A = read_jsonl(RESULTS / "random_set.jsonl")
    R = random_set()
    for p in parts:
        print(f"[{p}]")
        PART[0] = p
        if p in ("accuracy", "ranking", "randomset", "commercial") and not R:
            print("  skipped: results/random_set.jsonl missing (python random_set.py)")
            continue
        {"abstract": abstract, "accuracy": lambda: accuracy(R), "ranking": lambda: ranking(R),
         "randomset": lambda: randomset(R, A), "commercial": lambda: commercial(R), "even": even, "limits": limits,
         "units": units, "runtime": runtime}[p]()
    path = RESULTS.parent / "report.txt"                    # numbers quoted in the text, one section per part
    old, cur = {}, None
    for line in (path.read_text().splitlines() if path.exists() else []):
        if line.startswith("## "):
            cur = line[3:]
        elif line and cur:
            old.setdefault(cur, []).append(line)
    old.update(REPORT)
    path.write_text("".join(f"## {p}\n" + "\n".join(old[p]) + "\n\n" for p in PARTS if p in old))
    print("wrote report.txt")
