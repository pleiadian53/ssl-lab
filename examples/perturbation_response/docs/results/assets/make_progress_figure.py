"""Draw the progress figure on the repository README: the generative pipeline against the references.

Every number is a published delta-correlation from the results ledger
(examples/perturbation_response/docs/results/index.md): the best generative pipeline
per round (rounds 1, 3, 11, 12, 13), the from-scratch NB-VAE (rounds 1, 6, 11) and the
training-free additive reference (from round 7). Writes a light and a dark SVG next to
this script; the README picks one by the reader's color scheme.

Usage: python make_progress_figure.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent

# Published Δr on the twenty held-out two-gene pairs (results ledger).
ROUNDS = ["1", "3", "6", "7", "11", "12", "13"]
PIPE = {"1": 0.648, "3": 0.648, "11": 0.837, "12": 0.900, "13": 0.921}
VAE = {"1": 0.766, "3": 0.766, "6": 0.858, "7": 0.858, "11": 0.939, "12": 0.939, "13": 0.939}
ADD = 0.961  # from round 7
STEPS = [  # (round, marker, key text) for the pipeline's jumps
    ("11", "1", "round 11: the decoder's library size is counted over the genes it models"),
    ("12", "2", "round 12: encoder and decoder trained together"),
    ("13", "3", "round 13: the same joint training, started from random weights"),
]

THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", s1="#257de0", s2="#f47230", ref="#666666"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", s1="#338ced", s2="#e76624", ref="#9c9c9c"),
}

W, H = 780, 500
L, R, T, B = 52, 200, 88, 132
YMIN, YMAX = 0.60, 1.00
FONT = 'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif"'


def x(r: str) -> float:
    return L + ROUNDS.index(r) * (W - L - R) / (len(ROUNDS) - 1)


def y(v: float) -> float:
    return T + (YMAX - v) / (YMAX - YMIN) * (H - T - B)


def step_path(series: dict) -> str:
    pts = [(x(r), y(v)) for r, v in series.items()]
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for (_, y0), (x1, y1) in zip(pts, pts[1:]):
        d += f" L{x1:.1f},{y0:.1f} L{x1:.1f},{y1:.1f}"
    return d


def text(xp, yp, s, c, size=11, color="ink2", anchor="start", weight="400"):
    return (f'<text x="{xp:.1f}" y="{yp:.1f}" {FONT} font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{c[color]}">{s}</text>')


def svg(mode: str) -> str:
    c = THEMES[mode]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">',
         '<title id="t">Perturbation response: generative pipeline versus references</title>',
         '<desc id="d">Step chart of published delta-correlation on twenty held-out gene pairs, by round. '
         'Generative pipeline: 0.648 in rounds 1 and 3, 0.837 in round 11, 0.900 in round 12, 0.921 in round 13. '
         'From-scratch NB-VAE: 0.766, then 0.858 from round 6, 0.939 from round 11. Additive reference: 0.961 from round 7.</desc>',
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         text(L, 26, "Predicting unseen gene pairs: the generative pipeline is closing in on the references", c, 15, "ink", weight="600"),
         text(L, 46, "Δr: correlation of predicted with measured change on each pair's top 20 genes, averaged over 20 held-out pairs", c, 12)]
    # legend row
    lx = L
    for name, col in (("Generative pipeline: encoder, transition, count decoder", c["s1"]), ("From-scratch NB-VAE", c["s2"])):
        o.append(f'<circle cx="{lx + 5}" cy="68" r="5" fill="{col}"/>')
        o.append(text(lx + 15, 72, name, c, 12, "ink"))
        lx += 15 + len(name) * 6.5 + 28
    o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="68" y2="68" stroke="{c["ref"]}" stroke-width="2" stroke-dasharray="5 3"/>')
    o.append(text(lx + 28, 72, "Additive reference", c, 12, "ink"))
    # grid and axes
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(text(L - 8, y(v) + 4, f"{v:.1f}", c, anchor="end"))
    for r in ROUNDS:
        o.append(text(x(r), H - B + 18, r, c, anchor="middle"))
    o.append(text((L + W - R) / 2, H - B + 36, "round of the results ledger", c, anchor="middle"))
    # additive reference
    o.append(f'<line x1="{x("7"):.1f}" x2="{W - R:.1f}" y1="{y(ADD):.1f}" y2="{y(ADD):.1f}" stroke="{c["ref"]}" stroke-width="2" stroke-dasharray="6 4"/>')
    # series
    for s, col in ((VAE, c["s2"]), (PIPE, c["s1"])):
        o.append(f'<path d="{step_path(s)}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round"/>')
        for r, v in s.items():
            o.append(f'<circle cx="{x(r):.1f}" cy="{y(v):.1f}" r="4.5" fill="{col}" stroke="{c["bg"]}" stroke-width="2"/>')
    # end labels, stacked with a minimum gap
    ends = [("Additive 0.961", ADD), ("NB-VAE 0.939", 0.939), ("Pipeline 0.921", 0.921)]
    prev = -1e9
    for label, v in ends:
        yy = max(y(v) + 4, prev + 17)
        o.append(text(W - R + 12, yy, label, c, 12, "ink"))
        prev = yy
    # inline notes on the NB-VAE and the starting pipeline
    o.append(text(x("1") + 6, y(0.766) - 9, "encoder blind to the perturbation", c))
    o.append(text(x("6") + 6, y(0.858) - 9, "encoder reads the perturbation", c))
    o.append(text(x("1") + 6, y(0.648) + 20, "transport flow on the frozen JEPA encoder", c))
    # numbered markers on the pipeline's jumps, with a key below the axis
    for r, n, _ in STEPS:
        prev_v = list(PIPE.values())[list(PIPE).index(r) - 1]
        my = (y(prev_v) + y(PIPE[r])) / 2
        mx = x(r) + (12 if r != ROUNDS[-1] else -14)
        o.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="8" fill="{c["bg"]}" stroke="{c["s1"]}" stroke-width="1.5"/>')
        o.append(text(mx, my + 4, n, c, 11, "ink", anchor="middle", weight="600"))
    for i, (_, n, key) in enumerate(STEPS):
        ky = H - B + 62 + i * 18
        o.append(f'<circle cx="{L + 8}" cy="{ky - 4}" r="8" fill="{c["bg"]}" stroke="{c["s1"]}" stroke-width="1.5"/>')
        o.append(text(L + 8, ky, n, c, 11, "ink", anchor="middle", weight="600"))
        o.append(text(L + 24, ky, key, c, 12))
    o.append('</svg>')
    return "\n".join(o)


for mode in THEMES:
    open(f"{OUT}/perturbation-progress-{mode}.svg", "w").write(svg(mode))
print("written")
