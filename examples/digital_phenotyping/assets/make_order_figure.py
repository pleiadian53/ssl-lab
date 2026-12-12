"""Draw the figure in the digital phenotyping README: one meal and one walk, in both orders.

Each action is an operator: a function that takes a person's state before the action to the state
after it. The two rows apply the same two operators to the same starting state, in opposite order.

The curves are computed, not drawn by hand, but the model behind them is a toy. It keeps four
numbers for the state: food in the stomach, food in the gut, glucose above its resting level, and
how much faster than usual the muscles take glucose up. Food passes from stomach to gut to blood. A
walk raises the uptake, and the rise fades over the following hour. Uptake removes glucose in
proportion to how much is there, so it does most when glucose is already high, and that is why the
order matters. The constants were picked to give a plausible shape. They are not fitted to data or
to any person. `--check` varies them and reports how often the order of the two peaks holds.

Usage: python examples/digital_phenotyping/assets/make_order_figure.py
"""
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("meal-walk-order.svg")
REST = 100.0  # resting glucose, mg/dL
SLOT, END = 30, 180  # minutes given to each action, and the length of the picture


BODY = dict(food=40, clear=0.012, push=0.0012, fade=40)  # minutes, per minute, per minute squared, minutes


def flow(state, minutes, walking=False):
    """Let the body run for `minutes`, walking or not."""
    path = [np.array(state, float)]
    for _ in range(minutes * 10):
        stomach, gut, glucose, uptake = path[-1]
        path.append(path[-1] + 0.1 * np.array([
            -stomach / BODY["food"],
            (stomach - gut) / BODY["food"],
            3.2 * gut / BODY["food"] - (BODY["clear"] + uptake) * glucose,
            BODY["push"] * walking - uptake / BODY["fade"]]))
    return np.array(path)


def meal(state):
    return flow(np.array(state) + [50, 0, 0, 0], SLOT)  # 50 g of carbohydrate, then the body runs


def walk(state):
    return flow(state, SLOT, walking=True)


def rest(state):
    return flow(state, END - 2 * SLOT)


def day(*operators):
    """Apply operators one after another. Returns the glucose curve and the states between them."""
    state, curve, states = np.zeros(4), [], [np.zeros(4)]
    for op in operators:
        path = op(state)
        state = path[-1]
        curve.append(path[:-1, 2])
        states.append(state)
    return REST + np.concatenate(curve), [REST + s[2] for s in states]


STYLE = """
  text { font-family: system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .card { fill: #fcfcfb; stroke: #dcdbd6; } .ink { fill: #1f1f1d; } .ink2 { fill: #5a5955; }
  .grid { stroke: #e6e5e0; } .guide { stroke: #b9b8b2; } .curve { stroke: #3b3a37; }
  .meal { fill: #fdece3; stroke: #f47230; } .mealt { fill: #b9470c; }
  .walk { fill: #e1edfb; stroke: #257de0; } .walkt { fill: #1a5fae; }
  .rest { fill: #f1f0ec; stroke: #b9b8b2; }
  .dot { fill: #3b3a37; stroke: #fcfcfb; } .gap { stroke: #1f1f1d; } .gapf { fill: #1f1f1d; }
  @media (prefers-color-scheme: dark) {
    .card { fill: #1a1a19; stroke: #3b3a37; } .ink { fill: #f2f1ed; } .ink2 { fill: #b5b4ae; }
    .grid { stroke: #30302e; } .guide { stroke: #62615c; } .curve { stroke: #dddcd6; }
    .meal { fill: #40271b; stroke: #e76624; } .mealt { fill: #ff9d69; }
    .walk { fill: #1b304a; stroke: #338ced; } .walkt { fill: #86bbf7; }
    .rest { fill: #292927; stroke: #62615c; }
    .dot { fill: #dddcd6; stroke: #1a1a19; } .gap { stroke: #f2f1ed; } .gapf { fill: #f2f1ed; }
  }
"""
W, CARD, GAP = 960, 322, 18
X0, X1 = 92, 912  # the plot, from minute 0 to minute END
LO, HI = 92, 164  # glucose range shown
o: list[str] = []


def text(x, y, s, cls="ink", size=15.5, weight=400, anchor="middle"):
    o.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
             f'text-anchor="{anchor}">{s}</text>')


def sub(a, b):
    """A symbol with a subscript, followed by text back on the baseline."""
    return f'{a}<tspan font-size="11.5" dy="4">{b}</tspan><tspan dy="-4">&#8203;</tspan>'


def row(top, title, formula, operators, primes, other_peak=None):
    curve, states = day(*(op for op, *_ in operators))
    base, height = top + 280, 140

    def px(minute): return X0 + (X1 - X0) * minute / END
    def py(g): return base - height * (g - LO) / (HI - LO)

    o.append(f'<rect class="card" x="16" y="{top}" width="{W - 32}" height="{CARD}" rx="10"/>')
    text(40, top + 34, title, "ink", 20, 650, "start")
    text(X1, top + 34, formula, "ink2", 17, anchor="end")

    for g in (100, 130, 160):
        o.append(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{py(g):.1f}" y2="{py(g):.1f}"/>')
        text(X0 - 12, py(g) + 5, str(g), "ink2", 13.5, anchor="end")
    for h in range(END // 60 + 1):
        text(px(60 * h), base + 24, f"{h} h" if h else "start", "ink2", 13.5)

    text(X0 + 10, top + 132, "glucose, mg/dL", "ink2", 13.5, anchor="start")

    edges = [0, SLOT, 2 * SLOT, END]
    for k, (_, cls, name, what) in enumerate(operators):
        a, b = px(edges[k]) + 5, px(edges[k + 1]) - 5
        o.append(f'<rect class="{cls}" x="{a:.1f}" y="{top + 54}" width="{b - a:.1f}" height="54" rx="10" stroke-width="2"/>')
        tone = cls + "t" if cls != "rest" else "ink2"
        text((a + b) / 2, top + 78, sub("Ô", name), tone, 20, 650)
        text((a + b) / 2, top + 99, what, "ink2", 13.5)
    for k in range(3):
        o.append(f'<line class="guide" x1="{px(edges[k]):.1f}" x2="{px(edges[k]):.1f}" y1="{top + 54}" '
                 f'y2="{py(states[k]) - 8:.1f}" stroke-dasharray="2 4" stroke-width="1.5"/>')

    pts = " ".join(f"{px(i / 10):.1f},{py(g):.1f}" for i, g in enumerate(curve) if i % 10 == 0)
    peak, at = curve.max(), curve.argmax() / 10
    if other_peak:
        x, y = px(at), py(other_peak)
        o.append(f'<line class="guide" x1="{X0}" x2="{X1}" y1="{y:.1f}" y2="{y:.1f}" stroke-dasharray="6 5" stroke-width="1.5"/>')
        text(X1, y - 8, "peak when the walk came first", "ink2", 14, anchor="end")
        yb = py(peak) - 5
        o.append(f'<line class="gap" x1="{x:.1f}" x2="{x:.1f}" y1="{y + 2:.1f}" y2="{yb - 7:.1f}" stroke-width="2"/>'
                 f'<path class="gapf" d="M{x:.1f},{yb:.1f} l-5,-9 h10 Z"/>')
        text(x + 14, (y + yb) / 2 + 5, "a lower peak", "ink", 15, 650, "start")
    else:
        text(px(at), py(peak) - 12, "the peak", "ink", 15, 650)
    o.append(f'<polyline class="curve" points="{pts}" fill="none" stroke-width="2.5" stroke-linejoin="round"/>')
    for k in range(3):
        x, y = px(edges[k]), py(states[k])
        o.append(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="6" stroke-width="2"/>')
        text(x + 11, y + 20, sub("s" + ("′" if k and primes else ""), k), "ink", 16, 650, "start")
    return peak


def main():
    m = (meal, "meal", "meal", "eat breakfast")
    w = (walk, "walk", "walk", "go for a walk")
    r = (rest, "rest", "rest", "the rest of the morning, the same in both rows")
    o.clear()
    def formula(a, b, p): return f's{p}<tspan font-size="11.5" dy="4">2</tspan><tspan dy="-4"> = {sub("Ô", a)}( {sub("Ô", b)}( {sub("s", 0)}) )</tspan>'
    high = row(16, "Walk first, then the meal", formula("meal", "walk", ""), [w, m, r], False)
    low = row(16 + CARD + GAP, "Meal first, then the walk", formula("walk", "meal", "′"), [m, w, r], True, high)
    total = 2 * CARD + GAP + 32
    label = ("The same walk and the same meal in both orders. Each action is an operator that carries the person's "
             "state to the next one, and glucose peaks lower when the walk comes after the meal.")
    OUT.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {total}" role="img" aria-label="{label}">'
                   f"<style>{STYLE}</style>\n" + "\n".join(o) + "\n</svg>\n")
    print(f"peak {high:.0f} with the walk first, {low:.0f} with the meal first; wrote {OUT.name}")


def check():
    """Draw the constants at random within a factor of two and compare the two peaks."""
    rng, usual, wins, n = np.random.default_rng(0), dict(BODY), 0, 300
    for _ in range(n):
        BODY.update({k: v * 2 ** rng.uniform(-1, 1) for k, v in usual.items()})
        wins += day(meal, walk, rest)[0].max() < day(walk, meal, rest)[0].max()
    BODY.update(usual)
    print(f"the peak is lower with the meal first in {wins} of {n} random bodies")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
