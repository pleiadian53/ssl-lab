"""Draw jepa-across-people.svg: how well models with different starting points plan a breakfast for a new person.

One dot per target person: the regret of the plans a model chose for that person, averaged over 20 breakfasts and two training
seeds, after the model was trained on the person's first 3, 7 or 14 days. A vertical bar marks the median over the 20 people.
The rows are five of the eight arms of 07_jepa_across_people.py; the JEPA rows are the arms whose encoder was trained further on
the person. The numbers come from output/digital_phenotyping/jepa_across_people/summary.json, which that script writes;
`--prepare` copies the ones drawn here into jepa_across_people.json.

Usage: python examples/digital_phenotyping/assets/make_people_figure.py [--prepare]
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "docs/images"))
import make_readme_figures as fig  # noqa: E402

DATA = HERE / "jepa_across_people.json"
BUDGETS = (3, 7, 14)
ARMS = (("person", "the new person's days only", "old"), ("pooled", "pretrained to forecast glucose", "curvef"),
        ("jepa-tuned", "JEPA pretrained, no actions", "real"), ("jepa-ac-tuned", "JEPA pretrained with actions", "gen"),
        ("random-frozen", "a random encoder, kept fixed", "oldt"))
TOP = 60


def prepare() -> None:
    s = json.loads((ROOT / "output/digital_phenotyping/jepa_across_people/summary.json").read_text())
    DATA.write_text(json.dumps({f"{b}|{a}": [round(r, 2) for r in s["varied"][f"{b}|{a}"]["regret"]]
                                for b in BUDGETS for a, *_ in ARMS}) + "\n")


def draw(d: dict) -> None:
    height = 452
    fig.rect(0, 0, fig.W, height, "surface", 12)
    fig.text(24, 34, "How far each new person's planned mornings fall short of the best plan", "ink", 20, 650, "start")
    fig.text(24, 58, "one dot per person: regret in mg/dL, averaged over 20 breakfasts; the bar is the median over 20 people",
             "ink2", 13.5, 400, "start")
    left, width, gap = 236, 222, 14
    row = lambda j: 128 + 52 * j  # noqa: E731
    for j, (_, label, _) in enumerate(ARMS):
        fig.text(left - 14, row(j) + 4.5, label, "ink", 13.5, 400, "end")
    for k, budget in enumerate(BUDGETS):
        x0 = left + k * (width + gap)
        fig.rect(x0, 78, width, 334, "card", 10)
        fig.text(x0 + width / 2, 101, f"trained on {budget} days", "ink", 14.5, 650)
        def px(v): return x0 + 14 + (width - 28) * min(v, TOP) / TOP
        for v in range(0, TOP + 1, 20):
            fig.line(px(v), 114, px(v), 372, "grid", 1)
            fig.text(px(v), 392, v, "ink2", 12.5)
        for j, (arm, _, cls) in enumerate(ARMS):
            vals = d[f"{budget}|{arm}"]
            for i, v in enumerate(sorted(vals)):
                jitter = ((i * 7) % 5 - 2) * 3.2
                fig.o.append(f'<circle class="{cls}" cx="{px(v):.1f}" cy="{row(j) + jitter:.1f}" r="3.6" opacity=".8"/>')
            med = statistics.median(vals)
            fig.line(px(med), row(j) - 13, px(med), row(j) + 13, "curve", 2.6)
    fig.text(left + 1.5 * width + gap, 438, "regret in mg/dL: the plan's cost on the body minus the cost of the body's own best plan",
             "ink2", 12.5)
    med = lambda b, a: statistics.median(d[f"{b}|{a}"])  # noqa: E731
    fig.save(os.path.relpath(HERE / "jepa-across-people.svg", fig.HERE), height,
             "Median regret in mg/dL after 3, 7 and 14 days: " + "; ".join(
                 f"{label}, " + ", ".join(f"{med(b, arm):.1f}" for b in BUDGETS) for arm, label, _ in ARMS) + ".")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        prepare()
    draw(json.loads(DATA.read_text()))
