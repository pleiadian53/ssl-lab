#!/usr/bin/env python3
"""Simulated days of meals and walks, from two bodies that differ in one term.

**Why simulate.** In recorded data nobody can replay a morning with the walk moved to the other side of the
meal, so the true effect of the order is never seen. In a simulator it can be computed exactly, and a model
that claims to have learned it can be checked.

**The body** is the toy of the README's first figure (``assets/make_order_figure.py``), with the same constants.
It has four numbers for a state: food in the stomach, food in the gut, glucose above its resting level, and
*uptake*, how much faster than usual the muscles take glucose up. A walk raises the uptake, which then fades
with a time constant of 40 minutes. Nothing here is fitted to a person.

**The two worlds** differ in what the uptake removes from the blood, per minute:

- ``coupled``   uptake x glucose above rest. The same walk removes more after a meal than before breakfast, so
                a meal and a walk change each other's effect.
- ``additive``  uptake x a constant. A walk removes the same amount whenever it happens, so the effects of a
                meal and a walk add up exactly. The constant is the uptake-weighted average of the glucose above
                rest over simulated days of the coupled world, so an average walk is equally strong in both.

**What a model sees**, every five minutes: glucose with sensor noise, the logged grams of each meal (with an
error of about 15%), and the fraction of the five minutes spent walking. Glucose also drifts for reasons that
are not logged, as a slowly varying random push.

**A day** has three meals near 8:00, 13:00 and 19:00 with 30 to 80 g each. Each meal has a walk that ends up to an
hour before it (30% of meals), one that starts up to an hour after it (30%), or none. Half of the days have one more
walk at a random time. Walks last 15 to 45 minutes. The order is drawn at random, unlike in real life, where it goes
with the time of day.

Usage: python examples/digital_phenotyping/01_simulate_days.py     # prints a short summary of both worlds
"""
from __future__ import annotations

import numpy as np

REST = 100.0                  # resting glucose, mg/dL
ROW, SUB = 5, 10              # minutes per row of data; integration steps per row
ROWS = 24 * 60 // ROW
FOOD, CLEAR, PUSH, FADE, MGDL_PER_GRAM = 40.0, 0.012, 0.0012, 40.0, 3.2
WORLDS = ("coupled", "additive")
SENSOR_SD, LOG_SD = 3.0, 0.15
PUSH_SD, PUSH_TIME = 0.12, 60.0   # unlogged push on glucose: mg/dL per minute, and how long it lasts (minutes)
_constant: float | None = None


def run(world: str, grams: np.ndarray, walking: np.ndarray, push: np.ndarray | None = None,
        constant: float | None = None, start: np.ndarray | None = None) -> np.ndarray:
    """True states ``(days, rows + 1, 4)`` from ``start``, or from rest; entry ``t`` is the state when row ``t`` begins.

    ``grams`` and ``walking`` are ``(days, rows)``: food eaten as the row begins, and the fraction of it walked.
    """
    if world == "additive" and constant is None:
        constant = additive_constant()
    n, rows = grams.shape
    s = np.zeros((n, 4)) if start is None else start.copy()
    out = np.zeros((n, rows + 1, 4))
    out[:, 0] = s
    dt = ROW / SUB
    for t in range(rows):
        s[:, 0] += grams[:, t]
        for _ in range(SUB):
            stomach, gut, glucose, uptake = s.T
            removed = uptake * (glucose if world == "coupled" else constant)
            d = np.stack([-stomach / FOOD, (stomach - gut) / FOOD,
                          MGDL_PER_GRAM * gut / FOOD - CLEAR * glucose - removed + (0 if push is None else push[:, t]),
                          PUSH * walking[:, t] - uptake / FADE], axis=1)
            s = s + dt * d
        out[:, t + 1] = s
    return out


def additive_constant() -> float:
    """Average glucose above rest while uptake is raised, weighted by the uptake, in the coupled world."""
    global _constant
    if _constant is None:
        grams, walking = schedule(400, np.random.default_rng(12345))
        s = run("coupled", grams, walking)
        _constant = float((s[..., 3] * s[..., 2]).sum() / s[..., 3].sum())
    return _constant


def schedule(days: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Meals (grams per row) and walks (fraction of each row) for ``days`` days."""
    grams, walking = np.zeros((days, ROWS)), np.zeros((days, ROWS))

    def add_walk(d, start, rows):
        walking[d, max(0, start):max(0, min(ROWS, start + rows))] = 1.0

    for d in range(days):
        for hour in (8, 13, 19):
            at = int(round((hour * 60 + rng.uniform(-60, 60)) / ROW))
            grams[d, at] += rng.uniform(30, 80)
            length, gap, side = rng.integers(3, 10), rng.integers(0, 13), rng.random()
            if side < 0.3:
                add_walk(d, at - gap - length, length)
            elif side < 0.6:
                add_walk(d, at + gap, length)
        if rng.random() < 0.5:
            add_walk(d, rng.integers(7 * 12, 22 * 12), rng.integers(3, 10))
    return grams, walking


def unlogged_push(days: int, rng: np.random.Generator) -> np.ndarray:
    keep = np.exp(-ROW / PUSH_TIME)
    p = np.zeros((days, ROWS))
    p[:, 0] = rng.normal(0, PUSH_SD, days)
    for t in range(1, ROWS):
        p[:, t] = keep * p[:, t - 1] + rng.normal(0, PUSH_SD * np.sqrt(1 - keep**2), days)
    return p


def simulate(world: str, days: int, seed: int) -> dict[str, np.ndarray]:
    """What a model sees (``glucose``, ``grams``, ``walking``, each ``(days, rows)``) and the truth (``state``, ``true_grams``)."""
    rng = np.random.default_rng(seed)
    grams, walking = schedule(days, rng)
    state = run(world, grams, walking, unlogged_push(days, rng))
    glucose = REST + state[:, :-1, 2] + rng.normal(0, SENSOR_SD, (days, ROWS))
    logged = grams * np.exp(rng.normal(0, LOG_SD, grams.shape))
    return {"glucose": glucose, "grams": logged, "walking": walking, "state": state, "true_grams": grams}


def main() -> None:
    print(f"the additive world's constant: {additive_constant():.1f} mg/dL above rest")
    for world in WORLDS:
        d = simulate(world, 300, seed=1)
        g = d["glucose"]
        print(f"{world:9s} glucose mean {g.mean():.0f}, 5th to 95th percentile {np.percentile(g, 5):.0f} to {np.percentile(g, 95):.0f}, "
              f"range {g.min():.0f} to {g.max():.0f} mg/dL")
        grams, w_before, w_after, none = (np.zeros((1, 60)) for _ in range(4))
        grams[0, 15] = 60
        w_before[0, 6:12] = w_after[0, 18:24] = 1
        y = {k: run(world, g_, w_)[0, :, 2] for k, g_, w_ in (("meal only", grams, none), ("walk before the meal", grams, w_before),
                                                             ("walk after the meal", grams, w_after))}
        print("          60 g meal, 30-minute walk 15 minutes before or after it, peak above rest: "
              + ", ".join(f"{k} {v.max():.1f}" for k, v in y.items()))


if __name__ == "__main__":
    main()
