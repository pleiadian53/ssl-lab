"""Draw the two figures on evaluation in docs/experimental-method.

  what-metrics-see.svg      what each metric looks at. The bars and dots are a drawing; every score
                            printed on it is computed from what is drawn, with ssllab.eval.
  reference-scales.svg      where the models stand between predicting nothing and a perfect model.
                            Real scores, from the results ledger and 29_what_the_metrics_see.py.

Usage: python docs/images/make_metrics_figures.py
"""
import sys

import numpy as np

from make_readme_figures import ROOT, W, curve, line, o, rect, save, text

sys.path.insert(0, str(ROOT / "src"))
from ssllab.eval.calibration import energy_distance, interval_coverage, mean_wasserstein  # noqa: E402
from ssllab.eval.effect_size import pearson  # noqa: E402

MEASURED = np.array([.95, .55, .20, -.75, .40, .65, -.45, -.20])
# (score, name, color, side, label anchor). Ledger rounds 7, 11 and 13; real cells from script 29.
DELTA_R = [(.711, "same average for every pair", "old", "up", "middle"), (.837, "our model, frozen encoder", "gen", "down", "middle"),
           (.921, "our model, co-adapted", "gen", "up", "end"), (.939, "conditional VAE", "walkf", "down", "end"),
           (.961, "sum of single genes", "walkf", "up", "middle"), (.978, "real cells", "real", "down", "middle")]
SIZE = [(1.0, "no effect", "old", "up", "start"), (.803, "same average for every pair", "old", "down", "middle"),
        (.591, "our model, frozen encoder", "gen", "up", "end"), (.461, "our model, co-adapted", "gen", "down", "end"),
        (.455, "conditional VAE", "walkf", "up", "middle"), (.289, "sum of single genes", "walkf", "down", "middle"),
        (.174, "real cells", "real", "up", "middle")]


def key(x, y, cls, tcls, name):
    o.append(f'<circle class="{cls}" cx="{x}" cy="{y - 5}" r="5"/>')
    text(x + 11, y, name, tcls, 14, 600, "start")


def change(x, y, predicted, title):
    """Predicted and measured change of eight genes, with both mean-effect scores."""
    text(x + 92, y - 62, title, "ink", 14, 600)
    line(x - 6, y, x + 190, y, "line", 1.2)
    for k, (p, m) in enumerate(zip(predicted, MEASURED)):
        for dx, v, cls in ((0, p, "gen"), (9, m, "real")):
            rect(x + 24 * k + dx, y - max(v, 0) * 46, 8, max(abs(v) * 46, 1), cls, 1.5)
    r, e = pearson(predicted, MEASURED), np.linalg.norm(predicted - MEASURED) / np.linalg.norm(MEASURED)
    text(x + 92, y + 66, f"Δr = {r:.2f}", "ink", 17, 700)
    text(x + 92, y + 88, f"size error = {e:.2f}", "ink", 17, 700)


def what_metrics_see():
    rng = np.random.default_rng(5)
    rect(0, 0, W, 600, "surface", 12)
    text(24, 34, "What each metric looks at", "ink", 20, 650, "start")
    key(700, 34, "gen", "gent", "predicted"), key(812, 34, "real", "realt", "measured")

    rect(24, 52, 912, 244, "card", 10)
    text(44, 82, "The average change, gene by gene", "ink", 17, 650, "start")
    wrong = MEASURED[[5, 2, 3, 7, 6, 4, 0, 1]]
    change(66, 188, .5 * MEASURED, "right genes, half the size")
    change(372, 188, wrong, "right size, wrong genes")
    change(678, 188, MEASURED + np.array([.06, -.08, .05, .07, -.06, .04, -.05, .08]), "close on both")

    # one gene at a time
    rect(24, 310, 448, 274, "card", 10)
    text(44, 340, "The cells, one gene at a time", "ink", 17, 650, "start")
    true, pred = rng.normal(0, 1, 4000), rng.normal(.25, .55, 4000)
    edges = np.linspace(-3.2, 3.2, 45)
    mid = (edges[1:] + edges[:-1]) / 2
    def px(v): return 248 + 62 * v
    base = 506
    for v, cls in ((true, "reals"), (pred, "gens")):
        h = np.histogram(v, edges, density=True)[0]
        h = np.convolve(h, [.25, .5, .25], "same")
        curve([(px(a), base - 165 * b) for a, b in zip(mid, h)], cls, 2.6)
    lo, hi = np.quantile(pred, [.1, .9])
    rect(px(lo), base - 128, px(hi) - px(lo), 128, "gen", 2, 'opacity=".13"')
    line(44, base, 452, base, "line", 1.2)
    text(px((lo + hi) / 2), base + 18, "the model's 80% interval", "gent", 13, 600)
    c = interval_coverage(pred[:, None], true[:, None], [0])
    w = mean_wasserstein(pred[:, None], true[:, None], [0])
    text(248, base + 44, f"coverage = {c:.2f} (too narrow)", "ink", 15.5, 700)
    text(248, base + 65, f"Wasserstein distance = {w:.2f}", "ink", 15.5, 700)

    # genes together
    rect(488, 310, 448, 274, "card", 10)
    text(508, 340, "The cells, all genes together", "ink", 17, 650, "start")
    cov = np.array([[1, .93], [.93, 1]])
    T = rng.multivariate_normal([0, 0], cov, 1500)
    P = np.column_stack([rng.permutation(column) for column in T.T])
    for k, (cloud, cls, name) in enumerate(((P, "gen", "predicted"), (T, "real", "measured"))):
        cx, cy = 606 + 212 * k, 434
        line(cx - 78, cy + 72, cx + 78, cy + 72, "line", 1.2), line(cx - 78, cy + 72, cx - 78, cy - 72, "line", 1.2)
        for x, y in cloud[:170]:
            if max(abs(x), abs(y)) < 2.6:
                o.append(f'<circle class="{cls}" cx="{cx + 27 * x:.1f}" cy="{cy - 25 * y:.1f}" r="2.6" opacity=".6"/>')
        text(cx, cy + 88, "gene 1", "ink2", 12.5)
        o.append(f'<text class="ink2" x="{cx - 86}" y="{cy}" font-size="12.5" text-anchor="middle" transform="rotate(-90 {cx - 86} {cy})">gene 2</text>')
    w = mean_wasserstein(P, T, [0, 1])
    e = energy_distance(P, T, [0, 1])
    text(712, base + 44, f"gene by gene: Wasserstein distance = {w:.2f}", "ink", 15.5, 700)
    text(712, base + 65, f"together: energy distance = {e:.2f}", "ink", 15.5, 700)
    save("what-metrics-see.svg", 600,
         "Top: predicted and measured change of eight genes. A prediction with the right genes at half the size scores a perfect delta-r and a size error of one "
         "half; one with the right size on the wrong genes fails both. Bottom left: one gene's predicted cells are too narrow, so coverage is low. Bottom right: "
         "two genes that match one at a time but not together, which only the energy distance notices.")


def scale(y, title, values, lo, hi):
    """One horizontal axis, worst on the left, with every reference and model on it."""
    x0, x1 = 64, 896
    text(44, y - 92, title, "ink", 17, 650, "start")
    text(916, y - 92, "better →", "ink2", 14, 400, "end")
    line(x0, y, x1, y, "line", 2)
    for v, name, cls, side, anchor in values:
        x = x0 + (x1 - x0) * (v - lo) / (hi - lo)
        tip = y - 30 if side == "up" else y + 30
        line(x, y, x, tip, "line", 1.2)
        o.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{y}" r="7.5"/>')
        tx = x + {"start": -8, "middle": 0, "end": 8}[anchor]
        first, second = (tip - 22, tip - 5) if side == "up" else (tip + 15, tip + 32)
        text(tx, first, name, "ink", 13.5, 600, anchor)
        text(tx, second, f"{v:.3g}", "ink2", 13.5, 400, anchor)


def reference_scales():
    rect(0, 0, W, 474, "surface", 12)
    text(24, 34, "A score means something once you know what is below and above it", "ink", 20, 650, "start")
    rect(24, 52, 912, 196, "card", 10), rect(24, 262, 912, 196, "card", 10)
    scale(172, "Is the pattern right? Correlation of the change, Δr", DELTA_R, .68, 1.0)
    scale(382, "Is the size right? Error as a share of the change", SIZE, 1.02, .1)
    save("reference-scales.svg", 474,
         "Two scales, worst on the left. Correlation of the change: same average for every pair 0.711, our model with a frozen encoder 0.837, co-adapted 0.921, "
         "conditional VAE 0.939, sum of single genes 0.961, real cells 0.978. Size error: no effect 1, same average 0.803, frozen encoder 0.591, co-adapted 0.461, "
         "conditional VAE 0.455, sum of single genes 0.289, real cells 0.174.")


if __name__ == "__main__":
    what_metrics_see(), reference_scales()
