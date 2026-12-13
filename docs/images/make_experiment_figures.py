"""Draw the figures on selection, seeds, ablations and intervals in docs/experimental-method.

  choosing-genes.svg        which genes two ranking rules pick, for one held-out gene pair
  runs-and-seeds.svg        the score of each training run of four models
  one-change-at-a-time.svg  what each comparison changes, and what it can therefore tell you
  paired-comparison.svg     twenty pairs scored by two models, with the interval found two ways
  four-verdicts.svg         four real intervals and the conclusion each one supports

The numbers sit in experiment_figure_data.json, so drawing needs only numpy. `--prepare` rebuilds
that file from the processed Norman data and the stored reports of rounds 11 to 13.

Usage: python docs/images/make_experiment_figures.py [--prepare]
"""
import argparse
import json
import sys

import numpy as np

from make_readme_figures import HERE, ROOT, W, line, o, rect, save, text

DATA = HERE / "experiment_figure_data.json"
PAIR = "AHR+KLF1"
RUNS = {"frozen": ("norman_r11_flow_hvg", "effect_size.json"), "jepa": ("norman_r12_flow_joint", "effect_size.json"),
        "random": ("norman_r13_flow_random_lr3", "effect_size.json"), "vae": ("norman_r11_vae_hvg", "effect_size_cvae.json")}


def prepare():
    import scanpy as sc

    scores = {}
    for name, (run, report) in RUNS.items():
        runs = [json.loads((ROOT / f"output/{run}_s{s}/reports/{report}").read_text())["per_pert"] for s in range(3)]
        pairs = sorted(runs[0])
        scores[name] = [[round(r[p], 6) for p in pairs] for r in runs]

    a = sc.read_h5ad(ROOT / "data/norman2019/processed.h5ad")
    sub = a[a.obs.perturbation.isin([PAIR, "control"])].copy()
    sc.tl.rank_genes_groups(sub, "perturbation", groups=[PAIR], reference="control", method="wilcoxon")
    r = sub.uns["rank_genes_groups"]
    where = {g: i for i, g in enumerate(sub.var_names)}
    order = np.array([where[g] for g in r["names"][PAIR]])
    treated = (sub.obs.perturbation == PAIR).to_numpy()
    X = sub.X.tocsr()
    change = np.asarray(X[treated].mean(0) - X[~treated].mean(0)).ravel()
    detected = np.asarray((X[treated] > 0).mean(0)).ravel()
    top = {k: order[np.argsort(-np.abs(np.asarray(r[f][PAIR], float)))[:20]] for k, f in (("ratio", "logfoldchanges"), ("rank", "scores"))}
    others = np.random.default_rng(0).choice(len(change), 900, replace=False)
    def rows(ix): return [[round(float(detected[i]), 4), round(float(change[i]), 4)] for i in ix]
    DATA.write_text(json.dumps({"pairs": pairs, "scores": scores, "genes": {"pair": PAIR, "cells": int(treated.sum()),
                    "others": rows(others), **{k: rows(v) for k, v in top.items()}}}) + "\n")


def choosing_genes(d):
    g = d["genes"]
    rect(0, 0, W, 452, "surface", 12)
    text(24, 34, f"Two ways to pick twenty genes for {g['pair']}", "ink", 20, 650, "start")
    rect(24, 52, 470, 384, "card", 10)
    text(44, 82, "Every dot is a gene", "ink", 17, 650, "start")
    x0, x1, y0, y1 = 92, 470, 380, 108
    def px(v): return x0 + (x1 - x0) * v
    def py(v): return y0 + (y1 - y0) * min(abs(v), 2.0) / 2.0
    for v in (0, .5, 1, 1.5, 2):
        line(x0, py(v), x1, py(v), "grid", 1)
        text(x0 - 10, py(v) + 4, f"{v:g}", "ink2", 12.5, 400, "end")
    for v in (0, .25, .5, .75, 1):
        text(px(v), y0 + 20, f"{100 * v:.0f}%", "ink2", 12.5)
    for det, ch in g["others"]:
        o.append(f'<circle class="old" cx="{px(det):.1f}" cy="{py(ch):.1f}" r="2.4" opacity=".45"/>')
    for k, cls in (("rank", "real"), ("ratio", "gen")):
        for det, ch in g[k]:
            o.append(f'<circle class="{cls}" cx="{px(det):.1f}" cy="{py(ch):.1f}" r="5"/>')
    text((x0 + x1) / 2, y0 + 42, "treated cells in which the gene is detected", "ink2", 13.5)
    o.append(f'<text class="ink2" x="50" y="{(y0 + y1) / 2}" font-size="13.5" text-anchor="middle" transform="rotate(-90 50 {(y0 + y1) / 2})">size of the measured change</text>')
    text(px(0) + 6, py(.72), "largest fold change:", "gent", 14, 650, "start")
    text(px(0) + 6, py(.72) + 18, "all twenty are in this corner", "gent", 14, 400, "start")
    line(px(.03), py(.72) + 28, px(.008), py(0) - 10, "gens", 1.5)
    text(px(.47), py(1.62), "clearest rank test", "realt", 14, 650)

    rect(510, 52, 426, 384, "card", 10)
    text(530, 82, "What a model is asked to predict", "ink", 17, 650, "start")
    for k, cls, tcls, name, base in (("ratio", "gen", "gent", "twenty genes with the largest fold change", 168),
                                     ("rank", "real", "realt", "twenty genes with the clearest rank test", 338)):
        text(530, base - 52 - 30 * (k == "rank"), name, tcls, 14, 650, "start")
        line(530, base, 916, base, "line", 1.2)
        for i, (_, ch) in enumerate(sorted(g[k], key=lambda t: -t[1])):
            h = 46 * ch
            rect(534 + 19 * i, base - max(h, 0), 13, max(abs(h), 1), cls, 1.5)
    text(530, 420, "Each bar is one gene's measured change, on the same scale.", "ink2", 13.5, 400, "start")
    save("choosing-genes.svg", 452,
         f"Left: each gene of {g['pair']} by how many treated cells it is detected in and how much it changes. The twenty genes with the largest fold change all sit at "
         "zero detection and zero change. The twenty with the clearest rank test are detected in many cells and change a lot. Right: the changes themselves, "
         "invisible for the first group and large for the second.")


def runs_and_seeds(d):
    rows = [("frozen", "our model, frozen encoder", "gen"), ("jepa", "our model, co-adapted from JEPA", "gen"),
            ("random", "our model, co-adapted from random", "gen"), ("vae", "conditional VAE", "walkf")]
    rect(0, 0, W, 330, "surface", 12)
    text(24, 34, "The same recipe, trained three times", "ink", 20, 650, "start")
    rect(24, 52, 912, 262, "card", 10)
    lo, hi, x0, x1 = .82, .96, 330, 830
    def px(v): return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    for v in (.82, .84, .86, .88, .90, .92, .94, .96):
        line(px(v), 82, px(v), 262, "grid", 1)
        text(px(v), 282, f"{v:.2f}", "ink2", 13)
    text((x0 + x1) / 2, 302, "correlation of the change, Δr (higher is better)", "ink2", 13.5)
    text(884, 76, "average", "ink2", 13)
    for k, (key, name, cls) in enumerate(rows):
        y, s = 104 + 46 * k, np.mean(d["scores"][key], 1)
        text(x0 - 18, y + 5, name, "ink", 14.5, 600, "end")
        line(px(min(s)), y, px(max(s)), y, "line", 2)
        for v in s:
            o.append(f'<circle class="{cls}" cx="{px(v):.1f}" cy="{y}" r="7" stroke="#fcfcfb" stroke-width="1"/>')
        line(px(s.mean()), y - 15, px(s.mean()), y + 15, "curve", 2.5)
        text(884, y + 5, f"{s.mean():.3f}", "ink", 15, 650)
    save("runs-and-seeds.svg", 330, "Three training runs of four models. " + " ".join(
        f"{n}: {', '.join(f'{v:.3f}' for v in np.sort(np.mean(d['scores'][k], 1)))}." for k, n, _ in rows))


def one_change():
    cols = ["Encoder's start", "Encoder's training", "Transition", "Decoder"]
    same = "same"
    rows = [("Count the right total", [same, same, same, "all genes → modeled genes"], "due to the decoder", "+0.147"),
            ("Train the encoder too", [same, "frozen → trained", same, same], "due to the training", "+0.071"),
            ("Start from random", ["JEPA → random", same, same, same], "no clear difference", "+0.012"),
            ("Nonlinear transition", [same, same, "linear → nonlinear", same], "no real difference", "+0.002"),
            ("Conditional VAE", ["different", "different", "none", "different"], "due to which part?", "+0.017")]
    rect(0, 0, W, 430, "surface", 12)
    text(24, 34, "What changed, and so what the result can tell you", "ink", 20, 650, "start")
    rect(24, 52, 912, 362, "card", 10)
    xs, cw = [232, 376, 520, 664], 136
    for x, c in zip(xs, cols):
        text(x + cw / 2, 84, c, "ink2", 13.5, 600)
    text(870, 84, "Result", "ink2", 13.5, 600)
    for k, (name, cells, says, score) in enumerate(rows):
        y = 102 + 58 * k + (14 if k == 4 else 0)
        if k == 4:
            line(44, y - 10, 916, y - 10, "line", 1.2)
        text(44, y + 28, name, "ink", 14, 650, "start")
        for x, c in zip(xs, cells):
            changed = c != same
            rect(x, y, cw - 4, 46, "genbg" if changed else "soft", 6)
            words = c.split(" → ")
            if len(words) == 2:
                text(x + cw / 2 - 2, y + 20, words[0], "gent", 12.5, 600)
                text(x + cw / 2 - 2, y + 36, "→ " + words[1], "gent", 12.5, 600)
            else:
                text(x + cw / 2 - 2, y + 28, c, "gent" if changed else "ink2", 13, 600 if changed else 400)
        text(870, y + 20, score, "ink", 15.5, 700)
        text(870, y + 38, says, "ink2", 12)
    save("one-change-at-a-time.svg", 430,
         "Five comparisons. Four change one component each: the decoder's total, gain 0.147; the encoder's training, gain 0.071; the encoder's starting weights, "
         "0.012, no clear difference; and the form of the transition, 0.002, no real difference. The conditional VAE differs in every component, so its lead of 0.017 "
         "cannot be assigned to one of them.")


def paired(d):
    sys.path.insert(0, str(ROOT / "src"))
    from ssllab.eval.bootstrap import percentile_interval, resample_indices

    a, b = np.mean(d["scores"]["random"], 0), np.mean(d["scores"]["vae"], 0)
    idx = resample_indices(len(a))
    together = percentile_interval(b - a, idx)["ci"]
    other = np.random.default_rng(1).integers(0, len(a), idx.shape)
    apart = np.percentile(b[idx].mean(1) - a[other].mean(1), [2.5, 97.5])
    print(f"paired {np.round(together, 4)}, unpaired {np.round(apart, 4)}, VAE ahead on {(b > a).sum()} of {len(a)}, "
          f"sd of scores {a.std(ddof=1):.3f} and {b.std(ddof=1):.3f}, sd of differences {(b - a).std(ddof=1):.3f}")
    # chapter 7 also quotes the interval when the three training runs of each model are redrawn as well
    rng, runs = np.random.default_rng(0), [np.array(d["scores"][k]) for k in ("vae", "random")]
    both = [np.subtract(*(r[rng.integers(0, 3, 3)].mean(0)[i].mean() for r in runs)) for i in idx]
    print(f"pairs and runs redrawn {np.round(np.percentile(both, [2.5, 97.5]), 4)}")
    rect(0, 0, W, 452, "surface", 12)
    text(24, 34, "The same forty scores, compared in two ways", "ink", 20, 650, "start")
    rect(24, 52, 400, 384, "card", 10)
    text(44, 82, "Each line is one gene pair", "ink", 17, 650, "start")
    xa, xb = 148, 318
    def py(v): return 372 - 252 * (v - .64) / .36
    for v in (.7, .8, .9, 1.0):
        line(xa - 34, py(v), xb + 34, py(v), "grid", 1)
        text(xa - 44, py(v) + 4, f"{v:.1f}", "ink2", 13, 400, "end")
    for u, v in zip(a, b):
        line(xa, py(u), xb, py(v), "line" if v > u else "reals", 1.5, 'opacity=".75"')
        o.append(f'<circle class="gen" cx="{xa}" cy="{py(u):.1f}" r="4.5"/><circle class="walkf" cx="{xb}" cy="{py(v):.1f}" r="4.5"/>')
    text(xa, 400, "our model", "gent", 14.5, 650), text(xb, 400, "conditional VAE", "walkt", 14.5, 650)
    text(44, 422, f"The VAE is ahead on {(b > a).sum()} pairs, gray lines.", "ink2", 13.5, 400, "start")

    rect(440, 52, 496, 384, "card", 10)
    text(460, 82, "How far ahead is the VAE?", "ink", 17, 650, "start")
    lo, hi, x0, x1 = -.08, .08, 476, 900
    def px(v): return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    for v in (-.08, -.04, 0, .04, .08):
        text(px(v), 386, f"{v:+.2f}" if v else "0", "ink2", 13)
    line(x0, 364, x1, 364, "line", 1.2)
    text((x0 + x1) / 2, 412, "VAE minus our model, Δr", "ink2", 13.5)
    for y, ci, title, note in ((166, apart, "Compare the two averages", "could be zero, or go either way"),
                               (286, together, "Compare pair by pair, then average", "above zero")):
        text(460, y - 34, title, "ink", 14.5, 650, "start")
        line(px(0), y - 22, px(0), y + 16, "line", 1.5, 'stroke-dasharray="4 4"')
        line(px(ci[0]), y, px(ci[1]), y, "curve", 4, 'stroke-linecap="round"')
        o.append(f'<circle class="curvef" cx="{px((b - a).mean()):.1f}" cy="{y}" r="7"/>')
        text(460, y + 32, f"95% interval {ci[0]:+.3f} to {ci[1]:+.3f}: {note}", "ink2", 13.5, 400, "start")
    save("paired-comparison.svg", 452,
         f"Left: twenty gene pairs, each scored by our model and by the conditional VAE; the VAE is ahead on {(b > a).sum()}. Right: the average lead is "
         f"{(b - a).mean():.3f}. Comparing averages gives an interval from {apart[0]:.3f} to {apart[1]:.3f}, comparing pair by pair {together[0]:.3f} to {together[1]:.3f}.")


def verdicts():
    rows = [("Training encoder and decoder together", .0711, .010, .133, "better", "the whole interval is above zero"),
            ("Matching cells by optimal transport", -.021, -.039, -.002, "worse", "the whole interval is below zero"),
            ("A transition that changes over time", -.0004, -.0023, .0015, "no meaningful difference", "the whole interval is inside the band"),
            ("Starting the encoder from JEPA weights", -.012, -.057, .034, "undecided", "a gain and a loss are both possible")]
    rect(0, 0, W, 408, "surface", 12)
    text(24, 34, "Four experiments, four kinds of conclusion", "ink", 20, 650, "start")
    rect(24, 52, 912, 340, "card", 10)
    lo, hi, x0, x1 = -.08, .14, 346, 690
    def px(v): return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    rect(px(-.02), 76, px(.02) - px(-.02), 262, "soft", 0)
    line(px(0), 76, px(0), 338, "line", 1.5, 'stroke-dasharray="4 4"')
    for v in (-.05, 0, .05, .1):
        text(px(v), 358, f"{v:+.2f}" if v else "0", "ink2", 13)
    text((x0 + x1) / 2, 380, "change in Δr; the band marks ±0.02, too small to matter", "ink2", 13.5)
    for k, (name, est, a, b, verdict, why) in enumerate(rows):
        y = 108 + 64 * k
        text(44, y + 5, name, "ink", 14, 600, "start")
        line(px(a), y, px(b), y, "curve", 4, 'stroke-linecap="round"')
        o.append(f'<circle class="curvef" cx="{px(est):.1f}" cy="{y}" r="6.5"/>')
        text(708, y - 2, verdict, "ink", 15, 700, "start")
        text(708, y + 16, why, "ink2", 12.5, 400, "start")
    save("four-verdicts.svg", 408, "Four intervals. " + " ".join(f"{n}: {e:+.3f}, from {a:+.3f} to {b:+.3f}, {v}." for n, e, a, b, v, _ in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        prepare()
    data = json.loads(DATA.read_text())
    choosing_genes(data), runs_and_seeds(data), one_change(), paired(data), verdicts()
