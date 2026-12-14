"""Draw shift-or-matrix.svg: what two kinds of operator learn about the order of a meal and a walk.

Top: the first of the 200 test mornings of the coupled world, in both orders, as the simulated body has it and as two
models predict it (300 days of training, seed 0). Bottom: the size of the interaction each model learned in both worlds,
by days of training, one dot per seed. The numbers come from output/digital_phenotyping/compare_operators.json, which
02_compare_operators.py writes; `--prepare` copies the ones drawn here into shift_or_matrix.json.

Usage: python examples/digital_phenotyping/assets/make_comparison_figure.py [--prepare]
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "docs/images"))
import make_readme_figures as fig  # noqa: E402

DATA = HERE / "shift_or_matrix.json"
ORDERS = [("walk, meal", "walk", "walk first"), ("meal, walk", "reals", "meal first")]
ARMS = [("shift", "line", "old", "shift"), ("matrix_loose", "gens", "genbg", "matrix, no penalty"), ("matrix", "gens", "gen", "matrix")]


def prepare() -> None:
    r = json.loads((ROOT / "output/digital_phenotyping/compare_operators.json").read_text())
    c = r["worlds"]["coupled"]
    curves = {"body": c["true_example"], "shift": c["runs"]["shift/300/0"]["example"], "matrix": c["runs"]["matrix/300/0"]["example"]}
    DATA.write_text(json.dumps({
        "curves": {k: {o: [round(x, 2) for x in v[o]] for o, *_ in ORDERS} for k, v in curves.items()},
        "true": {w: v["true_interaction_rms"] for w, v in r["worlds"].items()},
        "learned": {w: {a: {str(n): [round(v["runs"][f"{a}/{n}/{s}"]["interaction_rms"], 2) for s in r["seeds"]] for n in (14, 60, 300)}
                        for a, *_ in ARMS} for w, v in r["worlds"].items()}}) + "\n")


def draw(d: dict) -> None:
    fig.rect(0, 0, fig.W, 690, "surface", 12)
    fig.text(24, 34, "The same meal and the same walk, in both orders", "ink", 20, 650, "start")
    fig.line(534, 28, 558, 28, "walk", 3)
    fig.text(566, 33, "walk first, then the meal", "ink", 14, 400, "start")
    fig.line(744, 28, 768, 28, "reals", 3)
    fig.text(776, 33, "meal first, then the walk", "ink", 14, 400, "start")
    titles = {"body": "The simulated body", "shift": "Learned: actions as shifts", "matrix": "Learned: shifts and matrices"}
    for k, (name, title) in enumerate(titles.items()):
        x = 24 + 308 * k
        fig.rect(x, 52, 296, 274, "card", 10)
        fig.text(x + 18, 80, title, "ink", 15.5, 650, "start")
        def px(i): return x + 46 + 232 * i / 60
        def py(v): return 276 - 150 * (v + 10) / 100
        for v in (0, 40, 80):
            fig.line(px(0), py(v), px(60), py(v), "grid", 1)
            fig.text(px(0) - 8, py(v) + 4.5, v, "ink2", 12.5, 400, "end")
        for h in range(6):
            fig.text(px(12 * h), 296, h, "ink2", 12.5)
        fig.text(px(30), 315, "hours", "ink2", 12.5)
        peaks = []
        for order, cls, _ in ORDERS:
            y = d["curves"][name][order]
            fig.curve([(px(i + 1), py(v)) for i, v in enumerate(y)], cls, 2.6, 'style="fill:none"')
            peaks.append(max(y))
        fig.text(x + 18, 102, f"peaks {peaks[0]:.0f} and {peaks[1]:.0f}, a gap of {peaks[0] - peaks[1]:.0f} mg/dL", "ink2", 13, 400, "start")
        fig.text(x + 18, 124, "glucose above rest, mg/dL", "ink2", 12, 400, "start")
    fig.text(24, 360, "How strong an interaction each model learned", "ink", 20, 650, "start")
    fig.text(936, 360, "one dot per training run", "ink2", 13.5, 400, "end")
    for k, (world, title) in enumerate((("coupled", "When the walk really works better after a meal"), ("additive", "When it does not"))):
        x = 24 + 462 * k
        fig.rect(x, 376, 450, 298, "card", 10)
        fig.text(x + 18, 404, title, "ink", 15.5, 650, "start")
        def py(v): return 618 - 180 * v / 18
        for v in (0, 5, 10, 15):
            fig.line(x + 50, py(v), x + 432, py(v), "grid", 1)
            fig.text(x + 42, py(v) + 4.5, v, "ink2", 12.5, 400, "end")
        t = d["true"][world]
        fig.line(x + 50, py(t), x + 432, py(t), "curve", 1.8, 'stroke-dasharray="5 4"')
        fig.text(x + 432, py(t) - 8, f"true: {t:.1f}", "ink", 13, 600, "end")
        for j, n in enumerate((14, 60, 300)):
            mid = x + 100 + 106 * j
            fig.text(mid, 640, f"{n} days", "ink2", 13)
            for a, (arm, _, fill, _) in enumerate(ARMS):
                for s, v in enumerate(d["learned"][world][arm][str(n)]):
                    fig.o.append(f'<circle class="{fill}" cx="{mid + 28 * (a - 1) + 5 * (s - 1):.1f}" cy="{py(v):.1f}" r="5"/>')
        if k == 0:
            xx = x + 60
            for arm, _, fill, label in ARMS:
                fig.o.append(f'<circle class="{fill}" cx="{xx}" cy="660" r="5"/>')
                fig.text(xx + 11, 664.5, label, "ink", 13, 400, "start")
                xx += 30 + 7.4 * len(label)
        else:
            fig.text(x + 241, 664, "interaction in mg/dL, by days of training data", "ink2", 13)
    fig.save(os.path.relpath(HERE / "shift-or-matrix.svg", fig.HERE), 690,
             "Top: glucose after one meal and one walk in both orders. " + " ".join(
                 f"{titles[n]}: peaks {max(c['walk, meal']):.0f} with the walk first and {max(c['meal, walk']):.0f} with the meal first." for n, c in d["curves"].items())
             + f" Bottom: size of the learned interaction. Where the true one is {d['true']['coupled']:.1f} mg/dL, the matrix models learn 8 to 16 with 14 days "
             "of data and about 12 with 300. Where there is none, the matrix model with a penalty stays below 3.5, and without a penalty it learns up to 5 with 14 days. "
             "The shift model always learns zero.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        prepare()
    draw(json.loads(DATA.read_text()))
