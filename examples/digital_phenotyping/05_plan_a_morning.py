#!/usr/bin/env python3
"""Choose an insulin dose and a walk for a given breakfast by searching through a learned model.

A demonstration of planning with the operators of ``04_compare_habits.py``, on the simulated body of ``03_simulate_habits.py``
(coupled world). It is not a comparison with a pre-set answer, and the body is a toy: nothing here is dosing advice.

**The task.** A breakfast of 30 to 80 grams arrives 75 minutes into a resting morning. Choose the insulin dose taken with it (zero to
twice the usual dose for the meal), and one walk (its start, from 60 minutes before the meal to 90 minutes after, and its length,
zero to 45 minutes). The cost of a plan is the mean over the next five hours of the squared distance between glucose and its
resting level, reported as a root mean square in mg/dL. Too high and too low count alike.

**The search** is the cross-entropy method: draw 128 plans, keep the 16 the model likes best, draw the next 128 around
them, and repeat eight times. The model predicts the glucose of every plan. The chosen plan is then played on the simulated body.

**Who plans.** Three trained models per person (seeds 0 to 2; 300 days, 5,000 steps, penalty 0.1) for two people who differ in one habit:
one whose doses vary, and one whose doses always match the meal. For comparison: the usual dose without a walk, and the same
search run on the simulated body itself, which shows how good a plan can be.

Usage: python examples/digital_phenotyping/05_plan_a_morning.py        # about ten minutes on a laptop, CPU only
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("compare_habits", Path(__file__).with_name("04_compare_habits.py"))
hab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hab)
ops, sim = hab.ops, hab.sim

MORNINGS, MEAL_AT, START = 50, hab.MEAL_AT, hab.STARTS["morning"]
LOW, HIGH = np.array([0.0, -12.0, 0.0]), np.array([2.0, 18.0, 9.0])       # dose relative to the usual one, walk start, walk length (rows)
DRAWS, KEEP, ROUNDS = 128, 16, 8


def actions_of(plans: np.ndarray, meals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(n, 3)`` plans and ``(n,)`` grams to grams, walking and units per five minutes."""
    n, rows = len(plans), np.arange(ops.HORIZON)
    grams, units = np.zeros((n, ops.HORIZON)), np.zeros((n, ops.HORIZON))
    grams[:, MEAL_AT] = meals
    units[:, MEAL_AT] = plans[:, 0] * meals / sim.GRAMS_PER_UNIT
    first, length = MEAL_AT + np.round(plans[:, 1])[:, None], np.round(plans[:, 2])[:, None]
    return grams, ((rows >= first) & (rows < first + length)).astype(float), units


def on_body(plans: np.ndarray, meals: np.ndarray) -> np.ndarray:
    return sim.run("coupled", *actions_of(plans, meals), first_row=START)[:, 1:, 2]


def in_model(model, history: np.ndarray):
    """A function that predicts glucose above rest for plans, all from the same resting morning."""
    @torch.no_grad()
    def predict(plans, meals):
        gh = torch.tensor((history - sim.REST) / ops.SCALE, dtype=torch.float32).expand(len(plans), -1)
        still = np.zeros((len(plans), ops.HISTORY))
        start = torch.full((len(plans),), START)
        return ops.SCALE * model(gh, hab.actions(still, still, still), hab.actions(*actions_of(plans, meals)), hab.clock(start)).numpy()
    return predict


def cost(glucose: np.ndarray) -> np.ndarray:
    return np.sqrt((glucose**2).mean(1))


def search(predict, meal: float, rng: np.random.Generator) -> tuple[np.ndarray, list]:
    mean, spread, rounds = (LOW + HIGH) / 2, (HIGH - LOW) / 2, []
    for _ in range(ROUNDS):
        plans = np.clip(rng.normal(mean, spread, (DRAWS, 3)), LOW, HIGH)
        c = cost(predict(plans, np.full(DRAWS, meal)))
        best = plans[np.argsort(c)[:KEEP]]
        rounds.append({"plans": plans.round(3).tolist(), "cost": c.round(2).tolist()})
        mean, spread = best.mean(0), best.std(0) + 1e-3
    return mean, rounds


def train(job: tuple) -> tuple[str, int, dict]:
    dosing, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, c = hab.inputs(sim.simulate("coupled", 360, "mixed", dosing, seed=2000 + 10 * seed))
    model = ops.WorldModel("matrix", ("meal", "walk", "insulin"), dim=hab.DIM, context=2)
    return dosing, seed, ops.fit(model, g, c, 300, seed, steps, 0.1, hab.clock)[0].state_dict()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    rng = np.random.default_rng(870)
    meals = rng.uniform(30, 80, MORNINGS)
    histories = sim.REST + rng.normal(0, sim.base.SENSOR_SD, (MORNINGS, ops.HISTORY))
    planners = {"body": [on_body]}
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for dosing, _, state in pool.map(train, [(d, s, args.steps) for d in ("varied", "exact") for s in args.seeds], chunksize=1):
            model = ops.WorldModel("matrix", ("meal", "walk", "insulin"), dim=hab.DIM, context=2)
            model.load_state_dict(state)
            planners.setdefault(dosing, []).append(model.eval())
    shown = int(np.argmax(meals))       # the largest breakfast keeps its curves and search rounds, for a figure
    usual = np.tile([1.0, 0.0, 0.0], (MORNINGS, 1))
    result = {"meals": meals.tolist(), "shown": shown,
              "usual": {"cost": cost(on_body(usual, meals)).tolist(), "curve": on_body(usual, meals)[shown].tolist()}}
    print(f"{'planner':10s}{'cost on the body':>18s}{'cost it expected':>18s}{'dose':>8s}{'walk start':>12s}{'walk length':>13s}")
    print(f"{'usual':10s}{np.mean(result['usual']['cost']):18.1f}")
    for name, group in planners.items():
        rows = []
        for k, model in enumerate(group):
            for i in range(MORNINGS):
                predict = model if name == "body" else in_model(model, histories[i])
                plan, rounds = search(predict, meals[i], np.random.default_rng(1000 * k + i))
                real, believed = on_body(plan[None], meals[i:i + 1]), predict(plan[None], meals[i:i + 1])
                rows.append({"seed": k, "morning": i, "plan": plan.tolist(), "cost": float(cost(real)[0]), "expected": float(cost(believed)[0]),
                             **({"curve": real[0].tolist(), "believed": believed[0].tolist(), "rounds": rounds} if i == shown and k == 0 else {})})
        result[name] = rows
        p = np.mean([r["plan"] for r in rows], 0)
        print(f"{name:10s}{np.mean([r['cost'] for r in rows]):18.1f}{np.mean([r['expected'] for r in rows]):18.1f}{p[0]:8.2f}{5 * p[1]:12.0f}{5 * p[2]:13.0f}")
    out = Path(__file__).resolve().parents[2] / "output/digital_phenotyping/plan_a_morning.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
