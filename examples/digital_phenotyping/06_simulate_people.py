#!/usr/bin/env python3
"""A population of simulated people, each with a body of their own.

``03_simulate_habits.py`` has one body: the same insulin sensitivity, the same speed of digestion, the same effect of a walk
for everyone. To ask whether a model can learn something from many people that helps it with a new one, the people have to
differ. This script draws, for every person, six constants of the coupled body of ``03_simulate_habits.py`` and two habits,
and simulates their days.

**What differs between people**, each drawn independently:

=====================  ==========================================  =================================================
constant               range                                       what it changes
=====================  ==========================================  =================================================
``insulin``            0.6 to 1.6 times ``INSULIN``, log-uniform    how much glucose one unit of insulin removes
``food``               20 to 40 minutes, uniform                    how fast a meal passes from stomach to blood
``skin``               50 to 95 minutes, uniform                    how fast insulin leaves the skin and acts
``clear``              0.7 to 1.4 times ``CLEAR``, log-uniform      how fast glucose returns to rest on its own
``walk``               0.6 to 1.5 times the walk effect, log-unif.  how much a walk helps the muscles take up glucose
``morning``            1.0 to 1.5, uniform                          how much more a breakfast raises glucose than later meals
=====================  ==========================================  =================================================

**The insulin ratio.** A person doses by a ratio of grams per unit that a clinician set for them. It follows their insulin
sensitivity, but not exactly: the ratio is ``10 * insulin`` grams per unit, so a more sensitive person takes fewer units, times a factor drawn log-normally with a spread of
20%. The *usual dose* for a meal is its logged grams divided by this ratio, and doses in a plan are given relative to it.

**Habits.** The walking habit is ``mixed``, ``routine`` or ``after`` with equal chance, and the dosing habit is ``varied`` for
seven people in ten and ``exact`` for the rest, as defined in ``03_simulate_habits.py``. Callers can fix either habit.

Only the coupled world is simulated. With every constant at its default value, a person's days are exactly those of
``03_simulate_habits.py``.

Usage: python examples/digital_phenotyping/06_simulate_people.py      # prints a short summary of a small population
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("simulate_habits", Path(__file__).with_name("03_simulate_habits.py"))
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)
base = sim.base

CONSTANTS = ("insulin", "food", "skin", "clear", "walk", "morning")
DEFAULT = {"insulin": 1.0, "food": sim.FOOD, "skin": sim.SKIN, "clear": 1.0, "walk": 1.0, "morning": sim.MORNING}


def draw_people(n: int, seed: int, walking_habit: str | None = None, dosing_habit: str | None = None) -> list[dict]:
    """``n`` people, each a dict of the six constants, the insulin ratio (grams per unit) and the two habits."""
    rng = np.random.default_rng(seed)
    people = []
    for _ in range(n):
        p = {"insulin": float(np.exp(rng.uniform(np.log(0.6), np.log(1.6)))), "food": float(rng.uniform(20, 40)),
             "skin": float(rng.uniform(50, 95)), "clear": float(np.exp(rng.uniform(np.log(0.7), np.log(1.4)))),
             "walk": float(np.exp(rng.uniform(np.log(0.6), np.log(1.5)))), "morning": float(rng.uniform(1.0, 1.5))}
        p["ratio"] = float(sim.GRAMS_PER_UNIT * p["insulin"] * np.exp(rng.normal(0, 0.2)))
        p["walking_habit"] = walking_habit or str(rng.choice(sim.WALKING))
        p["dosing_habit"] = dosing_habit or ("varied" if rng.random() < 0.7 else "exact")
        people.append(p)
    return people


def default_person(walking_habit: str = "mixed", dosing_habit: str = "varied") -> dict:
    return {**DEFAULT, "ratio": sim.GRAMS_PER_UNIT, "walking_habit": walking_habit, "dosing_habit": dosing_habit}


def run(person: dict, grams: np.ndarray, walking: np.ndarray, units: np.ndarray, first_row: np.ndarray | int = 0,
        push: np.ndarray | None = None, start: np.ndarray | None = None) -> np.ndarray:
    """True states ``(days, rows + 1, 6)`` of this person's body, as in ``03_simulate_habits.run`` (coupled world).

    The constants of ``person`` may be numbers, or arrays ``(days,)`` when the days belong to different people.
    """
    n, rows = grams.shape
    k = {c: np.broadcast_to(np.asarray(person[c], dtype=float), (n,)) for c in CONSTANTS}
    food_time, skin_time = k["food"], k["skin"]
    insulin, clear, walk = sim.INSULIN * k["insulin"], sim.CLEAR * k["clear"], base.PUSH * k["walk"]
    s = np.zeros((n, 6)) if start is None else start.copy()
    out = np.zeros((n, rows + 1, 6))
    out[:, 0] = s
    dt, first = sim.ROW / sim.SUB, np.broadcast_to(first_row, n)
    for t in range(rows):
        s[:, 0] += grams[:, t]
        s[:, 4] += units[:, t]
        food = base.MGDL_PER_GRAM * np.where((first + t) * sim.ROW < sim.MORNING_ENDS, k["morning"], 1.0)
        for _ in range(sim.SUB):
            stomach, gut, glucose, uptake, skin, active = s.T
            d = np.stack([-stomach / food_time, (stomach - gut) / food_time,
                          food * gut / food_time - clear * glucose - uptake * glucose - insulin * active / skin_time * (sim.REST + glucose)
                          + (0 if push is None else push[:, t]),
                          walk * walking[:, t] - uptake / base.FADE, -skin / skin_time, (skin - active) / skin_time], axis=1)
            s = s + dt * d
        out[:, t + 1] = s
    return out


def simulate(person: dict, days: int, seed: int) -> dict[str, np.ndarray]:
    """One person's days: what a model sees (``glucose``, ``grams``, ``walking``, ``units``) and the truth (``state``, ``true_grams``)."""
    rng = np.random.default_rng(seed)
    d = sim.schedule(days, person["walking_habit"], person["dosing_habit"], rng)
    d["units"] = d["units"] * sim.GRAMS_PER_UNIT / person["ratio"]
    d["state"] = run(person, d["true_grams"], d["walking"], d["units"], push=base.unlogged_push(days, rng))
    d["glucose"] = sim.REST + d["state"][:, :-1, 2] + rng.normal(0, base.SENSOR_SD, (days, sim.ROWS))
    return d


def main() -> None:
    people = draw_people(8, seed=0)
    print(f"{'insulin':>8s}{'food':>6s}{'skin':>6s}{'clear':>7s}{'walk':>6s}{'morning':>8s}{'g/unit':>8s}  habits"
          f"{'mean':>18s}{'peak after meals':>18s}")
    for i, p in enumerate(people):
        d = simulate(p, 30, seed=i)
        g = d["state"][:, :-1, 2]
        print(f"{p['insulin']:8.2f}{p['food']:6.0f}{p['skin']:6.0f}{p['clear']:7.2f}{p['walk']:6.2f}{p['morning']:8.2f}{p['ratio']:8.1f}"
              f"  {p['walking_habit']:7s} {p['dosing_habit']:6s}{sim.REST + g.mean():10.0f} mg/dL{np.percentile(g.max(1), 50):12.0f} above rest")


if __name__ == "__main__":
    main()
