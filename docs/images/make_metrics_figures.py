"""Draw the figures on evaluation in docs/experimental-method.

  pattern-and-size.svg      the two scores of the average change. The bars are a drawing; the scores
                            printed on it are computed from what is drawn.
  spread-correlation.svg    which genes vary, in measured cells and in cells from two models
  coverage-steps.svg        how coverage is computed, for one gene and cells from the conditional VAE
  coverage.svg              measured cells inside and outside a predicted interval, three cases
  coverage-levels.svg       the same question asked with the middle 50%, 80% and 95%
  wasserstein.svg           twelve measured and twelve generated cells, matched in order
  energy-distance.svg       distances between and within two groups of cells, two genes at a time
  reference-scales.svg      where the models stand between predicting nothing and a perfect model.
                            Scores from the results ledger and 29_what_the_metrics_see.py.

The cells are real ones from held-out gene pairs of Norman 2019, and cells generated for those
pairs by two round-11 models. They sit in metric_figure_data.json, so drawing needs no model.
`--prepare` rebuilds that file from the Norman cache, the round-11 checkpoints and the stored
output of 29_what_the_metrics_see.py. Every score on a figure is computed with ssllab.eval.

Usage: python docs/images/make_metrics_figures.py [--prepare]
"""
import argparse
import json
import sys

import numpy as np

from make_readme_figures import HERE, ROOT, W, curve, line, o, rect, save, text

sys.path.insert(0, str(ROOT / "src"))
from ssllab.eval.calibration import energy_distance, interval_coverage, mean_wasserstein, spread_correlation  # noqa: E402
from ssllab.eval.effect_size import pearson  # noqa: E402

DATA = HERE / "metric_figure_data.json"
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


def pattern_and_size():
    rect(0, 0, W, 306, "surface", 12)
    text(24, 34, "Two scores for the average change: is the pattern right, is the size right?", "ink", 20, 650, "start")
    rect(24, 52, 912, 238, "card", 10)
    key(44, 80, "gen", "gent", "predicted"), key(156, 80, "real", "realt", "measured")
    text(916, 80, "eight genes, one pair of bars each", "ink2", 13.5, 400, "end")
    wrong = MEASURED[[5, 2, 3, 7, 6, 4, 0, 1]]
    change(66, 184, .5 * MEASURED, "right genes, half the size")
    change(372, 184, wrong, "right size, wrong genes")
    change(678, 184, MEASURED + np.array([.06, -.08, .05, .07, -.06, .04, -.05, .08]), "close on both")
    save("pattern-and-size.svg", 306,
         "Predicted and measured change of eight genes, three examples. The right genes at half the size score a correlation of 1.00 and a size error of 0.50. "
         "The right size on the wrong genes fails both. A close prediction scores 0.99 and 0.11.")


def dots(values, px, y, step, cls, r=4.0, width=.09, extra=""):
    """Stack one dot per cell over its value, like a histogram made of cells."""
    count = {}
    for v in np.sort(values):
        k = round(v / width)
        o.append(f'<circle class="{cls(v)}" cx="{px(k * width):.1f}" cy="{y - r - step * count.get(k, 0):.1f}" r="{r}" {extra}/>')
        count[k] = count.get(k, 0) + 1


def spread(d):
    d = d["spread"]
    rect(0, 0, W, 424, "surface", 12)
    text(24, 34, "Spread correlation: does the model know which genes vary?", "ink", 20, 650, "start")
    rect(24, 52, 376, 356, "card", 10)
    text(44, 82, "Sixty measured cells, two genes", "ink", 17, 650, "start")
    def px(v): return 64 + 62 * v
    for k, (name, note) in enumerate((("GAPDH", "steady: every cell reads about the same"), ("AIF1", "variable: some cells read zero, some high"))):
        v, y = np.array(d["cells"][name]), 218 + 144 * k
        dots(v, px, y, 5.6, lambda _: "real", 2.8, .1)
        line(56, y, 384, y, "line", 1.2)
        text(84, y - 106, name, "ink", 14.5, 650, "start")
        text(84, y - 89, note, "ink2", 13, 400, "start")
        text(380, y - 106, f"spread {v.std():.2f}", "ink", 14.5, 650, "end")
    for v in range(6):
        text(px(v), 382, f"{v}", "ink2", 12.5)
    text(px(2.5), 400, "expression", "ink2", 13)
    for k, (key_, name) in enumerate((("vae", "Conditional VAE"), ("flow", "Our model, frozen encoder"))):
        x = 416 + 264 * k
        rect(x, 52, 256, 356, "card", 10)
        text(x + 128, 82, name, "ink", 15, 650)
        a, b = np.array(d["std"]["measured"]), np.array(d["std"][key_])
        def qx(v): return x + 48 + 176 * (v - .2) / 1.0
        def qy(v): return 338 - 216 * (v - .2) / 1.0
        for v in (.2, .6, 1.0):
            line(qx(.2), qy(v), qx(1.2), qy(v), "grid", 1)
            text(qx(.2) - 8, qy(v) + 4, f"{v:g}", "ink2", 12.5, 400, "end"), text(qx(v), 356, f"{v:g}", "ink2", 12.5)
        line(qx(.2), qy(.2), qx(1.2), qy(1.2), "line", 1.2, 'stroke-dasharray="4 4"')
        for u, v in zip(a, b):
            o.append(f'<circle class="gen" cx="{qx(u):.1f}" cy="{qy(v):.1f}" r="5" opacity=".85"/>')
        text(x + 136, 376, "spread among measured cells", "ink2", 13)
        o.append(f'<text class="ink2" x="{x + 16}" y="230" font-size="13" text-anchor="middle" transform="rotate(-90 {x + 16} 230)">spread among generated cells</text>')
        text(x + 128, 398, f"correlation {pearson(a, b):.2f}", "ink", 15.5, 700)
    save("spread-correlation.svg", 424,
         f"Left: measured cells for two genes, GAPDH with almost the same value in every cell and AIF1 with widely different ones. Right: the spread of twenty genes among "
         f"measured and generated cells. The conditional VAE orders them correctly, correlation {pearson(d['std']['measured'], d['std']['vae']):.2f}; our frozen-encoder model "
         f"less well, {pearson(d['std']['measured'], d['std']['flow']):.2f}.")


def coverage_steps(d):
    d = d["coverage"]
    everyone, shown = np.array(d["generated"]), np.array(d["shown"])
    fifty = np.quantile(everyone, (np.arange(50) + .5) / 50)  # fifty cells that stand for all the generated ones
    lo, hi = np.quantile(everyone, [.1, .9])
    inside = int(((shown >= lo) & (shown <= hi)).sum())
    print(f"coverage steps: interval {lo:.2f} to {hi:.2f}, generated inside {((fifty >= lo) & (fifty <= hi)).sum()}, measured inside {inside} of {len(shown)}, "
          f"all measured cells {interval_coverage(everyone[:, None], np.array(d['measured'])[:, None], [0]):.3f}")
    rect(0, 0, W, 506, "surface", 12)
    text(24, 34, f"Coverage, step by step, for one gene: {d['gene']}", "ink", 20, 650, "start")
    rect(24, 52, 912, 438, "card", 10)
    def px(v): return 330 + 560 * v / 4
    rect(px(lo), 96, px(hi) - px(lo), 330, "gen", 3, 'opacity=".13"')
    for v in (lo, hi):
        line(px(v), 96, px(v), 426, "gens", 2, 'stroke-dasharray="5 4"')
        text(px(v), 88, f"{v:.1f}", "gent", 14, 650)
    for y, (title, *rest) in ((238, ("1. Look at the generated cells", "One dot is one cell, placed at the", f"value of {d['gene']} in that cell.", "Leave out the lowest tenth and the",
                                     "highest tenth. The rest lies between", f"{lo:.1f} and {hi:.1f}.")),
                              (426, ("2. Count the measured cells", "The same gene, now in real cells.", f"{inside} of these {len(shown)} have a value between", f"{lo:.1f} and {hi:.1f}, so the coverage",
                                     f"is {inside}/{len(shown)} = {inside / len(shown):.2f}."))):
        text(44, y - 110, title, "ink", 16, 650, "start")
        for k, words in enumerate(rest):
            text(44, y - 86 + 20 * k, words, "ink2", 14, 400, "start")
        line(322, y, 898, y, "line", 1.2)
    dots(fifty, px, 238, 13.5, lambda v: "gen" if lo <= v <= hi else "old", 6, .1)
    dots(shown, px, 426, 13.5, lambda v: "real" if lo <= v <= hi else "old", 6, .1)
    for v in range(5):
        text(px(v), 445, f"{v}", "ink2", 13)
    text(px(2), 470, f"expression of {d['gene']} in one cell (log scale)", "ink2", 13.5)
    save("coverage-steps.svg", 506,
         f"Top: fifty generated cells, each placed at its expression of {d['gene']}. The lowest and the highest tenth are left out, and the middle 80% lie between {lo:.1f} and {hi:.1f}. "
         f"Bottom: fifty measured cells on the same scale. {inside} of them have a value between {lo:.1f} and {hi:.1f}, a coverage of {inside / len(shown):.2f}.")


def coverage(d):
    d = d["coverage"]
    base, measured, shown = np.array(d["predicted"]), np.array(d["measured"]), np.array(d["shown"])
    fifty = np.quantile(base, (np.arange(50) + .5) / 50)
    rect(0, 0, W, 498, "surface", 12)
    text(24, 34, "The same measured cells against three predictions", "ink", 20, 650, "start")
    said = []
    for k, (name, factor, verdict) in enumerate((("Generated cells too alike", .5, "too few: the model is too sure"),
                                                 ("Generated cells vary like real ones", 1., "about right"),
                                                 ("Generated cells vary too much", 1.75, "too many: the model is too vague"))):
        x = 24 + 308 * k
        rect(x, 52, 296, 430, "card", 10)
        text(x + 148, 80, name, "ink", 15, 650)
        def scaled(v): return np.maximum(base.mean() + factor * (v - base.mean()), 0)
        p = scaled(base)
        lo, hi = np.quantile(p, [.1, .9])
        def px(v): return x + 24 + 248 * v / 4.4
        rect(px(lo), 112, px(hi) - px(lo), 258, "gen", 3, 'opacity=".13"')
        text(px((lo + hi) / 2), 104, f"middle 80%: {lo:.1f} to {hi:.1f}", "gent", 12.5, 600)
        inside = (shown >= lo) & (shown <= hi)
        dots(scaled(fifty), px, 222, 8.4, lambda v: "gen" if lo <= v <= hi else "old", 4.1, .16)
        dots(shown, px, 370, 9.6, lambda v: "real" if lo <= v <= hi else "old", 4.4, .16)
        for y, words, ink in ((222, "generated", "gent"), (370, "measured", "realt")):
            line(x + 16, y, x + 280, y, "line", 1.2)
            text(x + 18, y - 88, words, ink, 12.5, 600, "start")
        for v in range(5):
            text(px(v), 387, f"{v}", "ink2", 12)
        text(x + 148, 406, f"expression of {d['gene']} in one cell", "ink2", 12.5)
        text(x + 148, 434, f"{inside.sum()} of {len(shown)} measured cells inside", "ink", 15, 700)
        text(x + 148, 453, verdict, "ink2", 13.5)
        c = interval_coverage(p[:, None], measured[:, None], [0])
        text(x + 148, 471, f"all {len(measured)} cells: coverage {c:.2f}", "ink2", 13)
        said.append(f"{name}: middle 80% from {lo:.1f} to {hi:.1f}, {inside.sum()} of {len(shown)} shown cells inside, coverage {c:.2f} over all cells.")
    save("coverage.svg", 498, f"Fifty generated and fifty measured cells, placed at their expression of {d['gene']}, in three cases. " + " ".join(said))


def coverage_levels(d):
    rows, levels = d["levels"], (.5, .8, .95)
    rect(0, 0, W, 356, "surface", 12)
    text(24, 34, "The same test with a narrower and a wider interval", "ink", 20, 650, "start")
    rect(24, 52, 912, 288, "card", 10)
    x0, x1 = 250, 900
    def px(v): return x0 + (x1 - x0) * v
    for v in (0, .2, .4, .6, .8, 1):
        line(px(v), 84, px(v), 284, "grid", 1), text(px(v), 304, f"{100 * v:.0f}%", "ink2", 13)
    text((x0 + x1) / 2, 326, "share of measured cells found inside (vertical mark: the share that was asked for)", "ink2", 13.5)
    names = (("too narrow", "cells too alike", "old"), ("perfect", "real cells", "real"), ("too wide", "cells vary too much", "old"))
    for k, q in enumerate(levels):
        y = 116 + 66 * k
        text(44, y + 1, f"The middle {100 * q:.0f}%", "ink", 15, 650, "start")
        text(44, y + 19, "of the generated cells", "ink2", 13, 400, "start")
        v = [rows[n][f"{q:g}"] for n, *_ in names]
        line(px(v[0]), y, px(v[2]), y, "line", 2)
        line(px(q), y - 17, px(q), y + 17, "curve", 2.5)
        for u, (n, label, cls) in zip(v, names):
            o.append(f'<circle class="{cls}" cx="{px(u):.1f}" cy="{y}" r="8"/>')
            at = px(u) + (q > .9) * {"too narrow": 0, "perfect": -11, "too wide": 13}[n]
            text(at, y + 27, f"{100 * u:.0f}%", "ink2", 12.5, 600)
            if k == 0:
                text(at, y - 24, label, "ink", 13, 600)
    save("coverage-levels.svg", 356, "Share of measured cells inside the interval that holds the middle 50, 80 or 95 percent of the predicted cells. " + " ".join(
        f"At {100 * q:.0f} percent: cells that vary half as much {100 * rows['too narrow'][f'{q:g}']:.0f}, real cells {100 * rows['perfect'][f'{q:g}']:.0f}, "
        f"cells that vary 1.5 times as much {100 * rows['too wide'][f'{q:g}']:.0f}." for q in levels))


def wasserstein(d):
    d = d["wasserstein"]
    a, b = np.sort(d["generated"]), np.sort(d["measured"])
    rect(0, 0, W, 404, "surface", 12)
    text(24, 34, "Wasserstein distance: how far do the cells have to move?", "ink", 20, 650, "start")
    rect(24, 52, 452, 336, "card", 10)
    text(44, 82, f"Twelve cells of each kind, for the gene {d['gene']}", "ink", 17, 650, "start")
    def px(v): return 60 + 380 * v / 3.6
    for i, (u, v) in enumerate(zip(a, b)):
        y = 112 + 17.5 * i
        line(px(u), y, px(v), y, "line", 2)
        o.append(f'<circle class="gen" cx="{px(u):.1f}" cy="{y:.1f}" r="5.2"/><circle class="real" cx="{px(v):.1f}" cy="{y:.1f}" r="5.2"/>')
    line(52, 322, 452, 322, "line", 1.2)
    for v in range(4):
        text(px(v), 339, f"{v}", "ink2", 12.5)
    key(310, 118, "gen", "gent", "generated, sorted"), key(310, 140, "real", "realt", "measured, sorted")
    w = mean_wasserstein(a[:, None], b[:, None], [0])
    text(250, 370, f"average length of the gray lines = {w:.2f}", "ink", 15.5, 700)

    rect(492, 52, 444, 336, "card", 10)
    text(512, 82, "Three different mistakes, the same distance", "ink", 17, 650, "start")
    z = np.linspace(-6, 6, 24001)
    normal = np.exp(-z ** 2 / 2)
    grid = (np.arange(4000) + .5) / 4000
    real = np.interp(grid, np.cumsum(normal) / normal.sum(), z)
    two = np.sign(real) * np.abs(real) ** .35
    two /= two.std()
    narrow = 1 - .3 / np.abs(real).mean()
    shape = .3 / np.abs(real - two).mean()
    cases = (("all values too high", real + .3), ("values too alike", narrow * real), ("two groups, not one", real + shape * (two - real)))
    for k, (name, pred) in enumerate(cases):
        y, edges = 172 + 88 * k, np.linspace(-3.4, 3.4, 41)
        mid = (edges[1:] + edges[:-1]) / 2
        def qx(v): return 778 + 42 * v
        line(632, y, 924, y, "line", 1.2)
        for v, cls in ((real, "reals"), (pred, "gens")):
            h = np.convolve(np.histogram(v, edges, density=True)[0], [.25, .5, .25], "same")
            curve([(qx(m), y - 88 * t) for m, t in zip(mid, h)], cls, 2.4)
        text(512, y - 24, name, "ink", 14, 600, "start")
        text(512, y - 5, f"distance {mean_wasserstein(pred[:, None], real[:, None], [0]):.2f}", "ink2", 14, 400, "start")
    save("wasserstein.svg", 404,
         f"Left: twelve generated and twelve measured cells for {d['gene']}, each group sorted and joined in order by lines; their average length is {w:.2f}. Right: three "
         "drawn predictions, one shifted, one too narrow and one split into two groups, all at a distance of 0.30 from the measured curve.")


def energy(d):
    d = d["energy"]
    cells = {k: np.array(v) for k, v in d["cells"].items()}
    M = cells["measured"]
    rect(0, 0, W, 576, "surface", 12)
    text(24, 34, "Energy distance: are the two groups of cells mixed or apart?", "ink", 20, 650, "start")
    key(716, 34, "gen", "gent", "generated"), key(826, 34, "real", "realt", "measured")
    rect(24, 52, 912, 168, "card", 10)
    A = np.array([(-34, -26), (-4, -40), (-44, 8), (-12, 2), (-26, 34)]) * .9
    B = np.array([(20, -16), (46, -32), (30, 12), (58, 6), (40, 38)]) * .9
    for k, (name, pairs) in enumerate((("between the groups", [(p, q) for p in A for q in B]),
                                       ("within the generated cells", [(p, q) for i, p in enumerate(A) for q in A[:i]]),
                                       ("within the measured cells", [(p, q) for i, p in enumerate(B) for q in B[:i]]))):
        cx, cy = 190 + 290 * k, 124
        for p, q in pairs:
            line(cx + p[0], cy + p[1], cx + q[0], cy + q[1], "line", 1, 'opacity=".6"')
        for pts, cls in ((A, "gen"), (B, "real")):
            for x, y in pts:
                o.append(f'<circle class="{cls}" cx="{cx + x:.1f}" cy="{cy + y:.1f}" r="6"/>')
        text(cx, 188, "average distance", "ink2", 13.5), text(cx, 206, name, "ink", 14.5, 650)
    text(44, 130, "2 ×", "ink", 22, 650, "start")
    text(335, 130, "−", "ink", 24, 650), text(625, 130, "−", "ink", 24, 650)
    said = []
    top = max(cells[k].max() for k in cells)
    for k, (key_, name, note) in enumerate((("again", "Real cells, other half", "mixed"), ("vae", "Conditional VAE", "nearly mixed"),
                                            ("unlinked", "Genes not linked", "wrong shape"), ("control", "Untreated cells", "wrong place"))):
        x, P = 24 + 230 * k, cells[key_]
        rect(x, 234, 222, 326, "card", 10)
        text(x + 111, 261, name, "ink", 15, 650)
        def px(v): return x + 36 + 170 * v / top
        def py(v): return 452 - 170 * v / top
        line(px(0), py(0), px(top), py(0), "line", 1.2), line(px(0), py(0), px(0), py(top), "line", 1.2)
        order = [(v, c) for pair in zip(M[:110], P[:110]) for v, c in zip(pair, ("real", "gen"))]
        for (u, v), cls in order:
            o.append(f'<circle class="{cls}" cx="{px(u):.1f}" cy="{py(v):.1f}" r="2.9" opacity=".6"/>')
        text(x + 121, 470, d["genes"][0], "ink2", 12.5)
        o.append(f'<text class="ink2" x="{x + 24}" y="367" font-size="12.5" text-anchor="middle" transform="rotate(-90 {x + 24} 367)">{d["genes"][1]}</text>')
        def mean(p, q): return np.linalg.norm(p[:, None] - q[None], axis=-1).mean()
        e = energy_distance(P, M, [0, 1])
        text(x + 111, 498, f"2 × {mean(P, M):.2f} − {mean(P, P):.2f} − {mean(M, M):.2f}", "ink2", 13.5)
        text(x + 111, 524, f"energy distance {e:.2f}", "ink", 15.5, 700)
        text(x + 111, 546, note, "ink2", 13.5)
        said.append(f"{name}: {e:.2f}.")
    save("energy-distance.svg", 576,
         "Top: the energy distance is twice the average distance between generated and measured cells, minus the average distance within each group. Bottom: four "
         f"predictions for {d['genes'][0]} and {d['genes'][1]} against the same measured cells. " + " ".join(said))


def prepare():
    import torch
    from ssllab.data.perturbseq import load_cache
    from ssllab.generative.count_decoder import median_modeled_depth
    from ssllab.generative.cvae import ConditionalNBVAE
    from ssllab.generative.perturb import load_cond_flow, load_count_decoder, predicted_population

    out, cpu, rng = ROOT / "output", torch.device("cpu"), np.random.default_rng(0)
    cache = load_cache(ROOT / "data/norman2019")
    X, names, pid, genes = np.asarray(cache.hvg_X), [str(n) for n in cache.pert_names], np.asarray(cache.pert_id), list(cache.gene_ids)
    flow = load_cond_flow(out / "norman_sweep_control_s0/checkpoints/cond_flow.pt")
    decoder = load_count_decoder(out / "norman_r11_dec_hvg_s0/checkpoints/count_decoder.pt")
    vae = ConditionalNBVAE.from_checkpoint(torch.load(out / "norman_r11_vae_hvg_s0/checkpoints/cvae_baseline.pt", map_location=cpu), cpu)
    n = 400
    depth = torch.full((n,), median_modeled_depth(cache.counts))
    def real(pair): return X[pid == names.index(pair)]
    def seeded(f, *args, **kw):  # the count noise draws from torch's global generator
        torch.manual_seed(0)
        return np.asarray(f(*args, generator=torch.Generator().manual_seed(0), **kw))
    def ask_flow(pair): return seeded(predicted_population, flow, decoder, names.index(pair), n, depth)
    def ask_vae(pair): return seeded(vae.generate_population, names.index(pair), n, depth, device=cpu)
    def some(v, k): return np.round(v[rng.choice(len(v), k, replace=False)].astype(float), 3).tolist()

    pair = "FOSB+UBASH3B"
    top, T = cache.de_genes["per_pert"][pair]["top_idx"][:20], real(pair)
    data = {"spread": {"pair": pair, "cells": {g: some(T[:, genes.index(g)], 60) for g in ("GAPDH", "AIF1")},
                       "std": {k: np.round(v[:, top].std(0).astype(float), 4).tolist() for k, v in (("measured", T), ("vae", ask_vae(pair)), ("flow", ask_flow(pair)))}}}
    pair = "AHR+KLF1"
    T, V = real(pair), ask_vae(pair)
    T = T[rng.permutation(len(T))]
    first, second = T[:len(T) // 2], T[len(T) // 2:]
    g = genes.index("S100A11")
    # for the step-by-step picture, each generated cell gets the total count of one measured cell
    totals = torch.as_tensor(np.asarray(cache.counts[pid == names.index(pair)].sum(1)).ravel(), dtype=torch.float32)
    D = seeded(vae.generate_population, names.index(pair), len(totals), totals, device=cpu)
    data["coverage"] = {"pair": pair, "gene": "S100A11", "predicted": np.round(first[:, g].astype(float), 3).tolist(),
                        "measured": np.round(second[:, g].astype(float), 3).tolist(), "shown": some(second[:, g], 50),
                        "generated": np.round(D[:, g].astype(float), 3).tolist()}
    g = genes.index("PNMT")
    data["wasserstein"] = {"pair": pair, "gene": "PNMT", **{k: np.round(np.quantile(v[:, g].astype(float), (np.arange(12) + .5) / 12), 3).tolist()
                                                                        for k, v in (("generated", V), ("measured", T))}}
    two = [genes.index("HBZ"), genes.index("HBG2")]
    k = len(second)
    data["energy"] = {"pair": pair, "genes": ["HBZ", "HBG2"], "cells": {
        "measured": some(second[:, two], k), "again": some(first[:, two], k), "vae": some(V[:, two], k),
        "unlinked": np.round(np.column_stack([rng.permutation(c) for c in first[:, two].T]).astype(float), 3).tolist(),
        "control": some(real("control")[:, two], k)}}
    summary = json.loads((out / "what_the_metrics_see.json").read_text())["summary"]
    data["levels"] = {kind: {f"{q:g}": round(summary[kind][f"coverage_{q:g}"], 4) for q in (.5, .8, .95)} for kind in ("too narrow", "perfect", "too wide")}
    print("HBZ and HBG2 correlate", {k: round(pearson(v[:, two[0]], v[:, two[1]]), 2) for k, v in (("measured", T), ("vae", V))})
    DATA.write_text(json.dumps(data) + "\n")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        prepare()
    data = json.loads(DATA.read_text())
    pattern_and_size(), spread(data), coverage_steps(data), coverage(data), coverage_levels(data), wasserstein(data), energy(data), reference_scales()
