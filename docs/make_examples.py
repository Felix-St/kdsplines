"""Writes the Examples section of docs/index.html: runs the code of each example and draws its result as inline SVG
in the colours of the page (light and dark theme).  Edit the examples here, then run:  python docs/make_examples.py"""
import functools
import html
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                  # the kdsplines of this checkout
import kdsplines                                       # noqa: E402

if not kdsplines.c_available():                       # same spline to rounding; the code shown uses the default
    for mod in (kdsplines, kdsplines.multidim):
        mod.interpolate = functools.partial(kdsplines.api.interpolate, backend="python")

PREAMBLE = "import numpy as np\nimport kdsplines\n"
PI_TICKS = ([0, np.pi, 2 * np.pi], ["0", "π", "2π"])

EXAMPLES = [
    dict(title="Values and derivatives",
         text="A spline of degree 7 through nine samples, with its first two derivatives.",
         code='''import numpy as np
import kdsplines

x = np.linspace(0, 2 * np.pi, 9)
s = kdsplines.interpolate(x, np.sin(x), degree=7)

t = np.linspace(0, 2 * np.pi, 400)
s(t), s(t, nu=1), s(t, nu=2)  # spline, 1st and 2nd derivative''',
         plot=lambda ns: dict(
             xlim=(0, 2 * np.pi), ylim=(-1.35, 1.35), xticks=PI_TICKS, yticks=([-1, 0, 1], ["−1", "0", "1"]),
             lines=[(ns["t"], ns["s"](ns["t"], nu=2), "c3", "s″"), (ns["t"], ns["s"](ns["t"], nu=1), "c2", "s′"),
                    (ns["t"], ns["s"](ns["t"]), "c1", "s")],
             points=(ns["x"], np.sin(ns["x"])))),
    dict(title="Parametric curve",
         text="One spline per coordinate, here through eleven points of a spiral.",
         code='''t = np.linspace(0, 1, 11)
r = 1 + t
P = np.c_[r * np.cos(3 * np.pi * t), r * np.sin(3 * np.pi * t)]

curve = kdsplines.interpolate_curve(t, P, degree=9)
xy = curve(np.linspace(0, 1, 400))  # shape (400, 2)''',
         plot=lambda ns: dict(
             equal=True, lines=[(ns["xy"][:, 0], ns["xy"][:, 1], "c1", None)],
             points=(ns["P"][:, 0], ns["P"][:, 1]))),
    dict(title="Comparison with B-spline collocation",
         text="The same call with <code>method=</code> gives SciPy's B-spline collocation and the exact spline.",
         code='''x = np.linspace(0, 2 * np.pi, 20)
y = np.sin(x)

ours = kdsplines.interpolate(x, y, degree=21)
scipy = kdsplines.interpolate(x, y, degree=21, method="scipy")
exact = kdsplines.interpolate(x, y, degree=21, method="exact")''',
         plot=lambda ns: (lambda t: dict(
             xlim=(0, 2 * np.pi), ylim=(-1.9, 1.9), xticks=PI_TICKS, yticks=([-1, 0, 1], ["−1", "0", "1"]),
             lines=[(t, ns["exact"](t), "ref", "exact"), (t, ns["scipy"](t), "sp", "SciPy"),
                    (t, ns["ours"](t), "kd", "kdsplines")],
             points=(ns["x"], ns["y"])))(np.linspace(0, 2 * np.pi, 600))),
]

W, H, ML, MR, MT, MB = 440, 250, 30, 8, 8, 22         # SVG size and margins of the plot area


def highlight(code):
    """HTML of the code with strings and comments marked."""
    out = []
    for tok in re.split(r'("[^"\n]*"|#[^\n]*)', code):
        e = html.escape(tok, quote=False)
        out.append(f'<span class="st">{e}</span>' if tok.startswith('"') else
                   f'<span class="cm">{e}</span>' if tok.startswith("#") else e)
    return "".join(out)


def svg(spec, uid):
    """Inline SVG of the lines and points of spec; colours and fonts come from the page's CSS."""
    px, py = spec["points"]
    if spec.get("equal"):                              # equal scaling, bounds from the data
        xs = np.concatenate([l[0] for l in spec["lines"]] + [px]); ys = np.concatenate([l[1] for l in spec["lines"]] + [py])
        cx, cy, half = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, 0.55 * max(np.ptp(xs) * (H - MT - MB) / (W - ML - MR), np.ptp(ys))
        ylim = (cy - half, cy + half); hx = half * (W - ML - MR) / (H - MT - MB); xlim = (cx - hx, cx + hx)
    else:
        xlim, ylim = spec["xlim"], spec["ylim"]
    X = lambda v: ML + (np.asarray(v) - xlim[0]) / (xlim[1] - xlim[0]) * (W - ML - MR)
    Y = lambda v: H - MB - (np.asarray(v) - ylim[0]) / (ylim[1] - ylim[0]) * (H - MT - MB)
    span = ylim[1] - ylim[0]                           # values far outside the plot are capped (clipped anyway)
    path = lambda a, b: "M" + " L".join(f"{p:.1f} {q:.1f}" for p, q in
                                        zip(X(a), Y(np.clip(b, ylim[0] - span, ylim[1] + span))))
    parts = [f'<svg class="ex-plot" viewBox="0 0 {W} {H}" role="img" aria-hidden="true">',
             f'<defs><clipPath id="{uid}"><rect x="{ML}" y="{MT}" width="{W - ML - MR}" height="{H - MT - MB}"/></clipPath></defs>']
    for v, lab in zip(*spec.get("xticks", ([], []))):
        parts.append(f'<line class="g" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{MT}" y2="{H - MB}"/>'
                     f'<text class="t" x="{X(v):.1f}" y="{H - 6}" text-anchor="middle">{lab}</text>')
    for v, lab in zip(*spec.get("yticks", ([], []))):
        parts.append(f'<line class="g" x1="{ML}" x2="{W - MR}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                     f'<text class="t" x="{ML - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{lab}</text>')
    if spec.get("equal"):
        parts.append(f'<rect class="g" x="{ML}" y="{MT}" width="{W - ML - MR}" height="{H - MT - MB}" fill="none"/>')
    parts.append(f'<g clip-path="url(#{uid})">')
    parts += [f'<path class="ln {cls}" d="{path(a, b)}"/>' for a, b, cls, _ in spec["lines"]]
    parts.append("</g>")
    parts += [f'<circle class="pt" cx="{p:.1f}" cy="{q:.1f}" r="3.6"/>' for p, q in zip(X(px), Y(py))]
    parts.append("</svg>")
    return "".join(parts)


def legend(spec):
    items = [(cls, lab) for _, _, cls, lab in reversed(spec["lines"]) if lab]
    if not items:
        return ""
    return '<figcaption class="ex-legend">' + "".join(
        f'<span><i class="sw {cls}"></i>{html.escape(lab)}</span>' for cls, lab in items) + "</figcaption>"


def section():
    articles = []
    for i, ex in enumerate(EXAMPLES, 1):
        ns = {}
        exec(ex["code"] if ex["code"].startswith("import") else PREAMBLE + ex["code"], ns)
        spec = ex["plot"](ns)
        articles.append(f'''      <article class="example">
        <div class="ex-text">
          <h3>{ex["title"]}</h3>
          <p>{ex["text"]}</p>
          <pre><code>{highlight(ex["code"])}</code></pre>
        </div>
        <figure class="ex-fig">{svg(spec, f"exClip{i}")}{legend(spec)}</figure>
      </article>''')
    return f'''<!-- examples: written by docs/make_examples.py, edit the examples there -->
  <section class="sec sec-wide" id="examples" aria-labelledby="examplesTitle">
    <div class="sec-head">
      <span class="eyebrow">Examples</span>
      <h2 id="examplesTitle">A few lines of code</h2>
      <p>Each plot shows the result of the code next to it.</p>
    </div>
    <div class="sec-body examples">
{chr(10).join(articles)}
    </div>
  </section>
  <!-- /examples -->'''


if __name__ == "__main__":
    page = HERE / "index.html"
    text = page.read_text(encoding="utf-8")
    new, count = re.subn(r"<!-- examples:.*?<!-- /examples -->", lambda m: section(), text, flags=re.S)
    if count != 1:
        sys.exit("docs/index.html needs exactly one block <!-- examples: ... --> ... <!-- /examples -->")
    page.write_text(new, encoding="utf-8")
    print("wrote the Examples section of docs/index.html")
