"""Draw benchmark-overview.svg: the three-stage model, its two references, and how all are scored.

Used by docs/experimental-method/index.md. The cells, vectors and bars are a drawing. The three
scores are real, from the results ledger (rounds 7, 11 and 13): delta-correlation averaged over the
twenty held-out gene pairs.

Usage: python docs/images/make_benchmark_figure.py
"""
import numpy as np

from make_readme_figures import W, arrow, cells, line, o, rect, save, text

SCORES = {"pipeline": "0.921", "vae": "0.939", "sum": "0.961"}
A = np.array([.75, -.10, .35, -.45, .05, .30, -.15, .10])   # drawn effect of gene A alone
B = np.array([.10, .50, -.15, -.25, .60, -.05, -.40, .15])  # drawn effect of gene B alone
MEASURED = np.array([.95, .30, .12, -.80, .50, .34, -.62, .20])


def bars(x, y, values, cls="gen", step=12.0, width=8.0, scale=30.0):
    """One bar per gene, up or down from the line at y."""
    line(x - 4, y, x + step * len(values), y, "line", 1.2)
    for k, v in enumerate(values):
        rect(x + step * k, y - max(v, 0) * scale, width, max(abs(v) * scale, 1), cls, 1.5)


def pill(x, y, label, w=134):
    rect(x - w / 2, y - 14, w, 28, "walk", 14, 'stroke-width="1.5"')
    text(x, y + 5, label, "walkt", 13.5, 600)


def stage(x, y, name, w=84, h=56):
    rect(x, y - h / 2, w, h, "genbg", 8, 'stroke-width="1.8"')
    text(x + w / 2, y + 5, name, "gent", 15.5, 650)


def population(x, y, rng):
    """A small cells-by-genes table, the form the generated data takes."""
    level = np.clip(.45 + .5 * MEASURED, .08, 1)
    for (i, j), v in np.ndenumerate(np.clip(level + rng.normal(0, .13, (6, 8)), .06, 1)):
        rect(x + 11 * j, y - 33 + 11 * i, 9.5, 9.5, "gen", 1.5, f'opacity="{v:.2f}"')


def scored(y, predicted, score):
    """The right-hand column: predicted and measured change side by side, and the score."""
    arrow(670, 704, y, 2.5)
    line(712, y, 712 + 17 * 8, y, "line", 1.2)
    for k, (p, m) in enumerate(zip(predicted, MEASURED)):
        for dx, v, cls in ((0, p, "gen"), (7, m, "real")):
            rect(714 + 17 * k + dx, y - max(v, 0) * 34, 6, max(abs(v) * 34, 1), cls, 1.2)
    text(892, y + 8, score, "ink", 22, 700)


def main():
    rng = np.random.default_rng(4)
    rect(0, 0, W, 712, "surface", 12)
    text(24, 34, "Three ways to predict an experiment nobody has run", "ink", 20, 650, "start")

    # our pipeline
    rect(24, 52, 640, 248, "card", 10)
    text(44, 82, "Our model, in three stages", "ink", 17, 650, "start")
    cy = 172
    cells(78, cy)
    text(78, cy + 50, "untreated", "ink2", 13.5), text(78, cy + 66, "cells", "ink2", 13.5)
    arrow(112, 134, cy), stage(138, cy, "encoder"), arrow(226, 248, cy)
    rect(252, cy - 60, 168, 120, "soft", 8)
    start = np.column_stack([rng.normal(288, 9, 8), rng.normal(cy + 32, 8, 8)])
    for x, y in start:
        x2, y2 = x + 88 + rng.normal(0, 4), y - 62 + rng.normal(0, 4)
        line(x, y, x2, y2, "gens", 1.2, 'opacity=".45"')
        o.append(f'<circle class="old" cx="{x:.1f}" cy="{y:.1f}" r="4"/><circle class="gen" cx="{x2:.1f}" cy="{y2:.1f}" r="4.5"/>')
    text(336, cy - 70, "transition", "gent", 15.5, 650)
    pill(336, cy + 78, "switch on A and B")
    arrow(424, 446, cy), stage(450, cy, "decoder"), arrow(538, 560, cy)
    population(566, cy, rng)
    text(609, cy + 50, "generated", "gent", 13.5, 650), text(609, cy + 66, "cells", "gent", 13.5, 650)
    o.append(f'<path class="gens" d="M180,{cy + 34} V{cy + 106} H492 V{cy + 34}" fill="none" stroke-width="1.8" stroke-dasharray="4 4"/>')
    text(336, cy + 122, "co-adaptation: encoder and decoder trained together", "gent", 13.5, 600)

    # reference 1
    rect(24, 314, 640, 118, "card", 10)
    text(44, 342, "Reference 1: a conditional VAE, trained from scratch", "ink", 17, 650, "start")
    cy = 388
    pill(111, cy, "switch on A and B"), arrow(184, 222, cy)
    rect(228, cy - 24, 286, 48, "soft", 8)
    text(371, cy + 5, "one network, trained in one go", "ink", 15, 600)
    arrow(520, 560, cy), population(566, cy, rng)

    # reference 2
    rect(24, 446, 640, 132, "card", 10)
    text(44, 474, "Reference 2: a simple sum, nothing to train", "ink", 17, 650, "start")
    cy = 518
    for x, v, cls, name in ((76, A, "old", "measured: A alone"), (272, B, "old", "measured: B alone"), (500, A + B, "gen", "predicted: A and B")):
        bars(x, cy, v, cls, scale=26)
        text(x + 46, cy + 46, name, "gent" if cls == "gen" else "ink2", 13.5, 650 if cls == "gen" else 400)
    text(222, cy + 8, "+", "ink", 24, 600), text(434, cy + 8, "=", "ink", 24, 600)

    # the score
    rect(680, 52, 256, 526, "card", 10)
    text(700, 82, "Scored against the lab", "ink", 17, 650, "start")
    for x, cls, t, name in ((705, "gen", "gent", "predicted"), (800, "real", "realt", "measured")):
        o.append(f'<circle class="{cls}" cx="{x}" cy="103" r="5"/>')
        text(x + 10, 108, name, t, 13.5, 600, "start")
    scored(172, MEASURED * .72 + np.array([.10, .14, -.12, .05, -.20, .16, .05, .12]), SCORES["pipeline"])
    scored(388, MEASURED * .80 + np.array([.05, -.10, .10, .05, .08, -.12, .06, .02]), SCORES["vae"])
    scored(518, A + B, SCORES["sum"])
    for y, s in ((240, "change of each gene,"), (257, "predicted and measured,"), (274, "for 20 unseen gene pairs"), (291, "(1 is a perfect match)")):
        text(808, y, s, "ink2", 13.5)

    # how the model is developed
    rect(24, 592, 912, 104, "card", 10)
    text(44, 620, "How we improve our model, round after round", "ink", 17, 650, "start")
    steps = ("change one stage", "train with three seeds", "score on the same 20 pairs", "keep it if the gain is real")
    for k, s in enumerate(steps):
        x = 44 + 224 * k
        rect(x, 636, 198, 40, "soft", 8)
        text(x + 99, 661, s, "ink", 14, 600)
        if k < 3:
            arrow(x + 200, x + 223, 656, 2)
    save("benchmark-overview.svg", 712,
         "Top: the model turns untreated cells into vectors with an encoder, moves the vectors with a transition that knows which genes are switched on, and "
         "turns them into generated cells with a decoder. Below: the two references, a conditional VAE trained from scratch and the sum of the two "
         f"single-gene effects. Right: predicted and measured changes compared, with scores {SCORES['pipeline']}, {SCORES['vae']} and {SCORES['sum']}. "
         "Bottom: the model is improved by changing one stage, training with three seeds, scoring on the same twenty pairs and keeping real gains.")


if __name__ == "__main__":
    main()
