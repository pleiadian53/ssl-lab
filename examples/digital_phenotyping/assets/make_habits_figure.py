"""Draw habits-and-insulin.svg: what a model can and cannot learn from a person with habits.

Top: the first of the 200 test scenarios in the coupled world, for the simulated body and for `matrix` models trained on 300
days with 5,000 steps (seed 0). Bottom: the interaction that `matrix` models invent in the additive world, one dot per training
run, as a share of the true interaction in the coupled world. The numbers come from output/digital_phenotyping/compare_habits.json
and compare_habits_5000_steps.json, which 04_compare_habits.py writes; `--prepare` copies the ones drawn here into
habits_and_insulin.json.

Usage: python examples/digital_phenotyping/assets/make_habits_figure.py [--prepare]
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

DATA = HERE / "habits_and_insulin.json"
HABITS = [("mixed/varied", "walks on either side", "doses vary"), ("routine/varied", "walks by the clock", "doses vary"),
          ("after/varied", "walks only after meals", "doses vary"), ("mixed/exact", "walks on either side", "doses match meals"),
          ("routine/exact", "walks by the clock", "doses match meals")]
LIMIT = 20


def prepare() -> None:
    short, long = (json.loads((ROOT / f"output/digital_phenotyping/{n}.json").read_text()) for n in ("compare_habits", "compare_habits_5000_steps"))
    real = long["true_size"]["coupled"]["order"]
    run = lambda habit: long["runs"][f"coupled/{habit}/matrix/300/0"]["example"]  # noqa: E731
    body = long["true_example"]["coupled"]
    curves = {"dose": {"body": body["half dose"], "can": run("mixed/varied")["half dose"], "cannot": run("mixed/exact")["half dose"]},
              "walk": {"body": body["walk, meal"], "can": run("mixed/varied")["walk, meal"], "cannot": run("after/varied")["walk, meal"]}}
    DATA.write_text(json.dumps({
        "curves": {c: {k: [round(x, 2) for x in v] for k, v in d.items()} for c, d in curves.items()},
        "invented": {h: {str(r["steps"]): [round(100 * r["runs"][f"additive/{h}/matrix/300/{s}"]["size"]["order"] / real, 1) for s in r["seeds"]]
                         for r in (short, long)} for h, *_ in HABITS}}) + "\n")


def draw(d: dict) -> None:
    fig.rect(0, 0, fig.W, 716, "surface", 12)
    fig.text(24, 34, "Two things a model asks of a person's habits", "ink", 20, 650, "start")
    cards = (("dose", "The same meal with half the insulin", "learned, doses vary", "learned, doses always match the meal"),
             ("walk", "A walk before the meal", "learned, walks on either side", "learned, walks only after meals"))
    for k, (name, title, can, cannot) in enumerate(cards):
        x, c = 24 + 462 * k, d["curves"][name]
        fig.rect(x, 52, 450, 316, "card", 10)
        fig.text(x + 18, 80, title, "ink", 15.5, 650, "start")
        for j, (cls, label) in enumerate((("curve", "simulated body"), ("gens", can), ("reals", cannot))):
            y = 101 + 19 * j
            fig.line(x + 18, y, x + 40, y, cls, 3)
            fig.text(x + 48, y + 4.5, f"{label}: peak {max(c[('body', 'can', 'cannot')[j]]):.0f}", "ink", 13, 400, "start")
        def px(i): return x + 50 + 380 * i / 60
        def py(v): return 322 - 150 * v / 135
        for v in (0, 40, 80, 120):
            fig.line(px(0), py(v), px(60), py(v), "grid", 1)
            fig.text(px(0) - 8, py(v) + 4.5, v, "ink2", 12.5, 400, "end")
        for h in range(6):
            fig.text(px(12 * h), 341, h, "ink2", 12.5)
        fig.text(px(30), 359, "hours; glucose above rest in mg/dL", "ink2", 12.5)
        for key, cls in (("cannot", "reals"), ("body", "curve"), ("can", "gens")):
            fig.curve([(px(i + 1), py(v)) for i, v in enumerate(c[key])], cls, 2.6, 'style="fill:none"')
    fig.text(24, 404, "The interaction a model invents where there is none", "ink", 20, 650, "start")
    fig.rect(24, 420, 912, 280, "card", 10)
    fig.o.append('<circle class="old" cx="46" cy="444" r="5"/>')
    fig.text(57, 448.5, "1,000 training steps", "ink", 13, 400, "start")
    fig.o.append('<circle class="gen" cx="212" cy="444" r="5"/>')
    fig.text(223, 448.5, "5,000 training steps", "ink", 13, 400, "start")
    fig.text(918, 448.5, "one dot per training run, percent of the true interaction", "ink2", 13, 400, "end")
    def py(v): return 644 - 170 * v / 50
    for v in (0, 10, 20, 30, 40, 50):
        fig.line(76, py(v), 918, py(v), "grid", 1)
        fig.text(68, py(v) + 4.5, f"{v}%", "ink2", 12.5, 400, "end")
    fig.line(76, py(LIMIT), 918, py(LIMIT), "curve", 1.8, 'stroke-dasharray="5 4"')
    fig.text(918, py(LIMIT) - 7, "limit", "ink", 13, 600, "end")
    for j, (habit, walks, doses) in enumerate(HABITS):
        mid = 150 + 160 * j
        fig.text(mid, 665, walks, "ink", 13)
        fig.text(mid, 683, doses, "ink2", 13)
        for side, steps, cls in ((-1, "1000", "old"), (1, "5000", "gen")):
            vals = d["invented"][habit][steps]
            at = mid + 26 * side
            mean = sum(vals) / len(vals)
            fig.line(at - 20, py(mean), at + 20, py(mean), "curve" if cls == "old" else "gens", 2.5)
            for s, v in enumerate(vals):
                fig.o.append(f'<circle class="{cls}" cx="{at + 6 * (s - (len(vals) - 1) / 2):.1f}" cy="{py(v):.1f}" r="4.5"/>')
    w, o = d["curves"]["dose"], d["curves"]["walk"]
    mean = lambda h, n: sum(d["invented"][h][n]) / len(d["invented"][h][n])  # noqa: E731
    fig.save(os.path.relpath(HERE / "habits-and-insulin.svg", fig.HERE), 716,
             f"Top left: with half the insulin glucose peaks at {max(w['body']):.0f} in the simulated body, {max(w['can']):.0f} in a model that saw varied doses "
             f"and {max(w['cannot']):.0f} in one that saw doses always matching the meal. Top right: with a walk before the meal the peaks are "
             f"{max(o['body']):.0f}, {max(o['can']):.0f} for a model that saw walks on either side and {max(o['cannot']):.0f} for one that only saw walks after meals. "
             "Bottom: invented interaction, mean with 1,000 and 5,000 steps: " + "; ".join(
                 f"{a}, {b} {mean(h, '1000'):.0f} and {mean(h, '5000'):.0f} percent" for h, a, b in HABITS) + ".")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        prepare()
    draw(json.loads(DATA.read_text()))
