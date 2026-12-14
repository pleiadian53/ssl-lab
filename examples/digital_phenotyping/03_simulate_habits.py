#!/usr/bin/env python3
"""Simulated days of a person who takes insulin with meals and walks at habitual times.

``01_simulate_days.py`` draws the order of walks and meals at random and has no insulin. Real recordings are less
convenient. This script extends that simulator in two ways, so that one can see how much variety a recording needs
before a model can learn from it what each action does.

**The body** keeps the four quantities of ``01_simulate_days.py`` and adds two for injected insulin: what is still under
the skin, and what is active. Three things are different:

- Insulin lowers glucose while it is active, over about six hours, and it is slower than food, so glucose still rises after
  a meal. Without insulin, glucose returns to rest slowly. Food is absorbed somewhat faster than in ``01_simulate_days.py``.
- Food raises glucose by 30% more before 11:00 than later, as breakfast does in many people. This is what makes the time
  of day matter: a habit that ties the order of actions to the hour can now be mistaken for an effect of the order.
- People dose for the grams they believe they eat. The logged grams are that belief, and the true amount differs from it
  by about 15%.

**The two worlds** are those of ``01_simulate_days.py``. In the ``coupled`` world, walking and insulin remove more glucose
when there is more of it. In the ``additive`` world, they remove amounts that do not depend on glucose, with constants set
so that both are equally strong on average in the two worlds. There, actions never change each other's effect.

**Walking habits.** Six in ten meals have a walk within the hour.

- ``mixed``    before or after the meal, at random
- ``routine``  as counted in a real recording, HUPA-UCM (``00_count_order_episodes.py``): before noon 8 walks come before the
               meal and 87 after it, later in the day 128 before and 67 after
- ``after``    always after the meal

**Dosing habits.**

- ``varied``  one unit for 10 g, give or take 25%, one meal in ten without insulin, and after one meal in ten an extra unit
              or two, one and a half to three hours later
- ``exact``   one unit for 10 g, give or take 5%, with every meal and never otherwise

Nothing here is fitted to a person. The constants give plausible curves in the coupled world. In the additive world glucose can now
and then fall to values no person has, because nothing there slows its removal when it is already low.

Usage: python examples/digital_phenotyping/03_simulate_habits.py     # prints a short summary
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("simulate_days", Path(__file__).with_name("01_simulate_days.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

REST, ROW, SUB, ROWS, WORLDS = base.REST, base.ROW, base.SUB, base.ROWS, base.WORLDS
CLEAR = 0.005                       # per minute: slower than in 01, because this body makes no insulin of its own
FOOD, SKIN, INSULIN = 28.0, 70.0, 0.20  # minutes to pass each stage of food and of insulin; share of glucose one unit removes in all
MORNING_ENDS, MORNING = 11 * 60, 1.3
GRAMS_PER_UNIT, LOG_SD = 10.0, 0.15
WALKING, DOSING = ("mixed", "routine", "after"), ("varied", "exact")
BEFORE = {"mixed": (0.5, 0.5), "routine": (8 / 95, 128 / 195), "after": (0.0, 0.0)}  # share of walks before the meal: morning, later
_constants: tuple[float, float] | None = None


def run(world: str, grams: np.ndarray, walking: np.ndarray, units: np.ndarray, first_row: np.ndarray | int = 0,
        push: np.ndarray | None = None, start: np.ndarray | None = None, constants: tuple[float, float] | None = None) -> np.ndarray:
    """True states ``(days, rows + 1, 6)``: stomach, gut, glucose above rest, uptake, insulin under the skin, active insulin.

    ``grams`` (true), ``walking`` and ``units`` are ``(days, rows)``; ``first_row`` is the row of the day at which they begin.
    """
    if world == "additive" and constants is None:
        constants = additive_constants()
    n, rows = grams.shape
    s = np.zeros((n, 6)) if start is None else start.copy()
    out = np.zeros((n, rows + 1, 6))
    out[:, 0] = s
    dt, first = ROW / SUB, np.broadcast_to(first_row, n)
    for t in range(rows):
        s[:, 0] += grams[:, t]
        s[:, 4] += units[:, t]
        food = base.MGDL_PER_GRAM * np.where((first + t) * ROW < MORNING_ENDS, MORNING, 1.0)
        for _ in range(SUB):
            stomach, gut, glucose, uptake, skin, active = s.T
            by_walk, by_insulin = (glucose, REST + glucose) if world == "coupled" else constants
            d = np.stack([-stomach / FOOD, (stomach - gut) / FOOD,
                          food * gut / FOOD - CLEAR * glucose - uptake * by_walk - INSULIN * active / SKIN * by_insulin
                          + (0 if push is None else push[:, t]),
                          base.PUSH * walking[:, t] - uptake / base.FADE, -skin / SKIN, (skin - active) / SKIN], axis=1)
            s = s + dt * d
        out[:, t + 1] = s
    return out


def additive_constants() -> tuple[float, float]:
    """What walking and insulin meet on average in the coupled world, over days with mixed walks and varied doses."""
    global _constants
    if _constants is None:
        d = schedule(400, "mixed", "varied", np.random.default_rng(12345))
        s = run("coupled", d["true_grams"], d["walking"], d["units"])
        _constants = (float((s[..., 3] * s[..., 2]).sum() / s[..., 3].sum()),
                      float((s[..., 5] * (REST + s[..., 2])).sum() / s[..., 5].sum()))
    return _constants


def schedule(days: int, walking_habit: str, dosing_habit: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Logged and true grams, walking and insulin units, each ``(days, rows)``."""
    logged, walking, units = (np.zeros((days, ROWS)) for _ in range(3))

    def add_walk(d, start, rows):
        walking[d, max(0, start):max(0, min(ROWS, start + rows))] = 1.0

    for d in range(days):
        for hour in (8, 13, 19):
            at = int(round((hour * 60 + rng.uniform(-60, 60)) / ROW))
            logged[d, at] = rng.uniform(30, 80)
            spread, missed = (0.25, 0.1) if dosing_habit == "varied" else (0.05, 0.0)
            dose = logged[d, at] / GRAMS_PER_UNIT * np.exp(rng.normal(0, spread))
            if rng.random() >= missed:
                units[d, at] += dose
            if dosing_habit == "varied" and rng.random() < 0.1:
                units[d, at + rng.integers(18, 37)] += rng.uniform(1, 2)
            length, gap = rng.integers(3, 10), rng.integers(0, 13)
            if rng.random() < 0.6:
                first = rng.random() < BEFORE[walking_habit][int(at * ROW >= 12 * 60)]
                add_walk(d, at - gap - length if first else at + gap, length)
        if rng.random() < 0.5 and walking_habit == "mixed":
            add_walk(d, rng.integers(7 * 12, 22 * 12), rng.integers(3, 10))
    true = logged * np.exp(rng.normal(0, LOG_SD, logged.shape))
    return {"grams": logged, "true_grams": true, "walking": walking, "units": units}


def simulate(world: str, days: int, walking_habit: str, dosing_habit: str, seed: int) -> dict[str, np.ndarray]:
    """What a model sees (``glucose``, ``grams``, ``walking``, ``units``) and the truth (``state``, ``true_grams``)."""
    rng = np.random.default_rng(seed)
    d = schedule(days, walking_habit, dosing_habit, rng)
    d["state"] = run(world, d["true_grams"], d["walking"], d["units"], push=base.unlogged_push(days, rng))
    d["glucose"] = REST + d["state"][:, :-1, 2] + rng.normal(0, base.SENSOR_SD, (days, ROWS))
    return d


def main() -> None:
    print("additive world: walking meets {:.0f} mg/dL above rest, insulin meets {:.0f} mg/dL".format(*additive_constants()))
    for world in WORLDS:
        for w, i in ((w, i) for w in WALKING for i in DOSING):
            g = simulate(world, 200, w, i, seed=1)["glucose"]
            print(f"{world:9s}{w:8s} walks, {i:6s} doses: mean {g.mean():.0f}, 5th to 95th percentile {np.percentile(g, 5):.0f} to "
                  f"{np.percentile(g, 95):.0f}, below 70 {np.mean(g < 70):.0%}, lowest {g.min():.0f}, highest {g.max():.0f}")
        none = np.zeros((1, 72))
        grams, before, after, dose = (none.copy() for _ in range(4))
        grams[0, 15], dose[0, 15] = 60, 6
        before[0, 6:12] = after[0, 18:24] = 1
        runs = {"no insulin": (grams, none, none), "half dose": (grams, none, dose / 2), "full dose": (grams, none, dose),
                "full dose, walk before": (grams, before, dose), "full dose, walk after": (grams, after, dose)}
        y = {k: run(world, *v, first_row=170)[0, :, 2] for k, v in runs.items()}
        print("          60 g in the evening, peak and six-hour glucose above rest: " + ", ".join(f"{k} {v.max():.0f}/{v[-1]:.0f}" for k, v in y.items()))


if __name__ == "__main__":
    main()
