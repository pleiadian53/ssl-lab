#!/usr/bin/env python3
"""How much variety does a recording need before a model can learn what each action does?

This docstring is the protocol. It was committed before the runs that count, and the code below implements it.
Development used one other seed at 300 days (``--dev``).

**The question.** ``02_compare_operators.py`` showed that a model with one matrix and one shift per action can learn that a walk
lowers glucose more after a meal. Its simulated person walked before or after meals at random and took no insulin. Real
people have habits: most morning walks follow breakfast, and insulin comes with every meal. A habit removes the comparisons a
model learns from. This script asks which of two things can still be learned under which habits: the effect of the order of a
meal and a walk, and the effect of insulin.

**The data** come from ``03_simulate_habits.py``, with its two worlds (``coupled`` and ``additive``). Five combinations of habits:

=========  =========  ==========================================================================
walks      doses      what is special
=========  =========  ==========================================================================
mixed      varied     the reference: walks on either side of a meal, doses that vary
routine    varied     walks as in a real recording: mostly after breakfast, mostly before later meals
after      varied     walks only ever after a meal
mixed      exact      insulin always in proportion to the meal
routine    exact      both habits together
=========  =========  ==========================================================================

**The models** are those of ``02_compare_operators.py``, with three actions (meal, walk, insulin) and a state of 16 numbers.
``shift`` has a shift per action, ``matrix`` a matrix and a shift, with the same penalty chosen on validation days. Their encoder also reads
the time of day at which the forecast starts. ``matrix_noclock`` does not; it runs only at 300 days with varied doses. Food raises
glucose more in the morning, so a model without a clock could mistake the hour for an effect of the order.

14, 60 and 300 days of training data; seeds 0, 1 and 2, each with its own training days.

**What is measured**, in 200 scenarios that start at rest, half before breakfast and half before dinner, all with a full dose:

- *Order*: the interaction of meal and walk, glucose after both, minus after the meal alone, minus after the walk alone, plus after
  neither, where the dose belongs to the meal. Reported as the share missed (squared error over squared size of the true one; 0 is
  perfect, a model that only adds scores 1) in the coupled world, together and for each order, and as the size of the interaction the
  model invents in the additive world, relative to the true one in the coupled world.
- *Insulin*: the same meal with a full and with half a dose. The difference between the two curves is what the second half of the dose
  does. Reported as the share missed in both worlds; a model that predicts no effect scores 1.
- *Forecast error* on 100 new days with the same habits, and on 100 days with the reference habits.

**The two answers for each habit**, fixed in advance, for ``matrix`` at 300 days, seeds averaged, 95% percentile intervals over scenarios:

- *The order can be learned* if the interval of the share missed lies below 0.5 in the coupled world, and the invented interaction in the
  additive world is at most 20% of the size of the true one in the coupled world.
- *The effect of insulin can be learned* if the interval of the share missed lies below 0.5 in both worlds.

The other sizes, ``shift`` and ``matrix_noclock`` are descriptive. The same two answers are printed for them.

**Follow-up, described after the first results and before its own runs.** With 1,000 training steps, the ``matrix`` models at 300 days
recovered the interaction of the coupled world under most habits, but in the additive world they invented 19% to 37% of its size, hardly less than
at 60 days. The number of steps was taken over from ``02_compare_operators.py``, where the body had no insulin. The follow-up asks whether the
invented interaction comes from training that is too short: ``--steps 5000 --sizes 300 --seeds 0 1 2 3 4 5``, everything else unchanged, the same
two answers with the same limits. Seeds 0 to 2 compare the two lengths on the same training days; seeds 3 to 5 are new days.

Usage: python examples/digital_phenotyping/04_compare_habits.py        # 12 minutes on 32 CPU cores, several hours on a laptop
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ops = _load("compare_operators", "02_compare_operators.py")
sim = _load("simulate_habits", "03_simulate_habits.py")

from ssllab.eval.bootstrap import percentile_interval, resample_indices  # noqa: E402  (02 puts src/ on the path)

HABITS = (("mixed", "varied"), ("routine", "varied"), ("after", "varied"), ("mixed", "exact"), ("routine", "exact"))
ARMS = ("shift", "matrix", "matrix_noclock")
SIZES, DIM, STEPS = (14, 60, 300), 16, 1000
TEST_DAYS, TEST_SEED, SCENARIOS = 100, 9100, 200
MEAL_AT = 15                                    # rows into a scenario
STARTS = {"morning": 8 * 12 - MEAL_AT, "evening": 19 * 12 - MEAL_AT}


def actions(grams: np.ndarray, walking: np.ndarray, units: np.ndarray) -> torch.Tensor:
    """``(days, rows, 5)``: 1 for time passing, meal size, walk, insulin, 1 if a meal was logged."""
    return torch.tensor(np.stack([np.ones_like(grams), grams / 50.0, walking, units / 5.0, grams > 0], -1), dtype=torch.float32)


def inputs(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor((d["glucose"] - sim.REST) / ops.SCALE, dtype=torch.float32), actions(d["grams"], d["walking"], d["units"])


def clock(start: torch.Tensor) -> torch.Tensor:
    """The time of day at which a forecast starts, as a point on a circle."""
    angle = 2 * torch.pi * start / sim.ROWS
    return torch.stack([torch.sin(angle), torch.cos(angle)], 1)


def no_clock(start: torch.Tensor) -> None:
    return None


def scenarios(n: int, seed: int) -> dict:
    """``n`` resting starts, half before breakfast and half before dinner, with a meal after 75 minutes and one walk."""
    rng = np.random.default_rng(seed)
    grams, before, after = (np.zeros((n, ops.HORIZON)) for _ in range(3))
    for i in range(n):
        grams[i, MEAL_AT] = rng.uniform(30, 80)
        length, gap = rng.integers(3, 10), rng.integers(0, 7)
        before[i, MEAL_AT - gap - length: MEAL_AT - gap] = 1
        after[i, MEAL_AT + gap: MEAL_AT + gap + length] = 1
    none, dose = np.zeros_like(grams), grams / sim.GRAMS_PER_UNIT
    evening = np.arange(n) >= n // 2
    return {"glucose": sim.REST + rng.normal(0, sim.base.SENSOR_SD, (n, ops.HISTORY)), "evening": evening,
            "start": np.where(evening, STARTS["evening"], STARTS["morning"]),
            "plans": {"neither": (none, none, none), "meal": (grams, none, dose), "walk before": (none, before, none),
                      "walk after": (none, after, none), "walk, meal": (grams, before, dose), "meal, walk": (grams, after, dose),
                      "half dose": (grams, none, dose / 2)}}


def true_curves(world: str, sc: dict) -> dict[str, np.ndarray]:
    return {k: sim.run(world, *plan, first_row=sc["start"])[:, 1:, 2] for k, plan in sc["plans"].items()}


@torch.no_grad()
def predicted_curves(model, sc: dict, context) -> dict[str, np.ndarray]:
    gh = torch.tensor((sc["glucose"] - sim.REST) / ops.SCALE, dtype=torch.float32)
    still = np.zeros((len(gh), ops.HISTORY))
    ch, extra = actions(still, still, still), context(torch.tensor(sc["start"]))
    return {k: ops.SCALE * model(gh, ch, actions(*plan), extra).numpy() for k, plan in sc["plans"].items()}


def effects(curves: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The interaction of meal and walk, ``(scenarios, 2 orders, rows)``, and what the second half of a dose does, ``(scenarios, rows)``."""
    return {"order": ops.interactions(curves), "insulin": curves["meal"] - curves["half dose"]}


@torch.no_grad()
def forecast_rmse(model, d: dict, context) -> np.ndarray:
    """Per test day, error of the five-hour forecast against the true glucose, mg/dL."""
    g, c = inputs(d)
    starts = torch.arange(ops.HISTORY, sim.ROWS - ops.HORIZON - 1, 12)
    out = []
    for day in range(len(g)):
        gh, ch, cf, _ = ops.windows(g, c, torch.full_like(starts, day), starts)
        truth = np.stack([d["state"][day, s + 1: s + 1 + ops.HORIZON, 2] for s in starts])
        out.append(np.sqrt(np.mean((ops.SCALE * model(gh, ch, cf, context(starts)).numpy() - truth) ** 2)))
    return np.array(out)


def squared(x: np.ndarray) -> np.ndarray:
    return (x**2).reshape(len(x), -1).sum(1)


def one_run(job: tuple) -> tuple[str, dict]:
    world, walking, dosing, arm, days, seed, steps, dev = job
    torch.set_num_threads(1)
    context = no_clock if arm == "matrix_noclock" else clock
    g, c = inputs(sim.simulate(world, days + max(4, days // 5), walking, dosing, seed=2000 + 10 * seed))
    fits = []
    for penalty in (0.0,) if arm == "shift" else ops.PENALTIES:
        torch.manual_seed(seed)
        model = ops.WorldModel(arm, ("meal", "walk", "insulin"), dim=DIM, context=2 if context is clock else 0)
        fits.append(ops.fit(model, g, c, days, seed, steps, penalty, context))
    model, info = min(fits, key=lambda f: f[1]["val_rmse"])
    sc = scenarios(SCENARIOS, seed=87 + dev)
    curves = predicted_curves(model, sc, context)
    truth, learned = effects(true_curves(world, sc)), effects(curves)
    return f"{world}/{walking}/{dosing}/{arm}/{days}/{seed}", {
        **info, "rmse": forecast_rmse(model, sim.simulate(world, TEST_DAYS, walking, dosing, TEST_SEED + dev), context).tolist(),
        "rmse_mixed_varied": forecast_rmse(model, sim.simulate(world, TEST_DAYS, "mixed", "varied", TEST_SEED + dev), context).tolist(),
        "missed": {k: squared(learned[k] - truth[k]).tolist() for k in truth},
        "missed_by_order": [squared(learned["order"][:, o] - truth["order"][:, o]).tolist() for o in (0, 1)],
        "size": {k: ops.rms(learned[k]) for k in learned}, "example": {k: v[0].tolist() for k, v in curves.items()}}


def score(result: dict) -> None:
    """Average over seeds, print the table, and answer the two questions for each habit at the largest size."""
    sc = scenarios(SCENARIOS, seed=87 + result["dev"])
    truth = {w: effects(true_curves(w, sc)) for w in sim.WORLDS}
    size = {w: {k: squared(v) for k, v in truth[w].items()} for w in truth}
    by_order = [squared(truth["coupled"]["order"][:, o]) for o in (0, 1)]
    real = ops.rms(truth["coupled"]["order"])
    idx_sc, idx_day, seeds, runs = resample_indices(SCENARIOS), resample_indices(TEST_DAYS), result["seeds"], result["runs"]
    result["true_size"] = {w: {k: ops.rms(v) for k, v in truth[w].items()} for w in truth}
    result["true_example"] = {w: {k: v[0].tolist() for k, v in true_curves(w, sc).items()} for w in sim.WORLDS}

    def share(values, whole):
        m = np.mean(values, 0)
        return {"mean": float(m.sum() / whole.sum()), "ci": np.percentile(m[idx_sc].sum(1) / whole[idx_sc].sum(1), [2.5, 97.5]).tolist()}

    print(f"\ntrue interaction in the coupled world {real:.1f} mg/dL; true effect of the second half of a dose "
          f"{result['true_size']['coupled']['insulin']:.1f} (coupled) and {result['true_size']['additive']['insulin']:.1f} (additive)")
    print(f"{'days':>4s}  {'walks':8s}{'doses':8s}{'model':16s}| coupled: forecast  order missed (walk first, meal first)  insulin missed | "
          "additive: forecast  invented order  insulin missed")
    summary = result["summary"] = {}
    for key in dict.fromkeys(tuple(k.split("/")[1:5]) for k in sorted(runs, key=lambda k: (int(k.split("/")[4]),))):
        row = {}
        for w in sim.WORLDS:
            rs = [runs["/".join((w, *key, str(s)))] for s in seeds]
            row[w] = {"rmse": percentile_interval(np.mean([r["rmse"] for r in rs], 0), idx_day),
                      "rmse_mixed_varied": percentile_interval(np.mean([r["rmse_mixed_varied"] for r in rs], 0), idx_day),
                      "insulin_missed": share([r["missed"]["insulin"] for r in rs], size[w]["insulin"]),
                      "order_size": float(np.mean([r["size"]["order"] for r in rs]))}
            if w == "coupled":
                row[w]["order_missed"] = share([r["missed"]["order"] for r in rs], size[w]["order"])
                row[w]["order_missed_by_order"] = [share([r["missed_by_order"][o] for r in rs], by_order[o])["mean"] for o in (0, 1)]
        walking, dosing, arm, days = key
        c, a = row["coupled"], row["additive"]
        row["learns_order"] = bool(c["order_missed"]["ci"][1] <= 0.5 and a["order_size"] <= 0.2 * real)
        row["learns_insulin"] = bool(max(c["insulin_missed"]["ci"][1], a["insulin_missed"]["ci"][1]) <= 0.5)
        summary["/".join(key)] = row
        o1, o2 = c["order_missed_by_order"]
        print(f"{days:>4s}  {walking:8s}{dosing:8s}{arm:16s}| {c['rmse']['mean']:17.2f}{c['order_missed']['mean']:14.2f}   ({o1:.2f}, {o2:.2f})"
              f"{c['insulin_missed']['mean']:26.2f} | {a['rmse']['mean']:18.2f}{a['order_size'] / real:16.0%}{a['insulin_missed']['mean']:16.2f}"
              + (f"   order: {'yes' if row['learns_order'] else 'no'}, insulin: {'yes' if row['learns_insulin'] else 'no'}" if arm != "shift" else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--jobs", type=int, default=6, help="models trained side by side, one CPU thread each")
    ap.add_argument("--dev", action="store_true", help="development: other training, test and scenario seeds, nothing written")
    args = ap.parse_args()
    seeds = [s + 500 * args.dev for s in args.seeds]
    jobs = [(w, *h, arm, n, s, args.steps, int(args.dev)) for n in sorted(args.sizes, reverse=True) for h in HABITS for arm in ARMS
            for w in sim.WORLDS for s in seeds if arm != "matrix_noclock" or (n == max(SIZES) and h[1] == "varied")]
    result = {"seeds": seeds, "steps": args.steps, "dev": int(args.dev), "constants": sim.additive_constants(), "runs": {}}
    name = "compare_habits" if args.steps == STEPS else f"compare_habits_{args.steps}_steps"
    out = Path(__file__).resolve().parents[2] / f"output/digital_phenotyping/{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.jsonl")           # one line per finished model, so an interrupted run can go on
    if not args.dev and partial.exists():
        lines = partial.read_text().splitlines(keepends=True)
        done = [json.loads(line) for line in lines if line.endswith("\n")]
        result["runs"] = {d["name"]: d["run"] for d in done if d["steps"] == args.steps}
        jobs = [j for j in jobs if "/".join(map(str, j[:6])) not in result["runs"]]
        print(f"going on after {len(result['runs'])} finished models")
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for k, (name, r) in enumerate(pool.imap_unordered(one_run, jobs), 1):
            result["runs"][name] = r
            if not args.dev:
                with partial.open("a") as f:
                    f.write(json.dumps({"name": name, "steps": args.steps, "run": r}) + "\n")
            print(f"[{k}/{len(jobs)}] {name:44s} forecast {np.mean(r['rmse']):6.2f}  order {r['size']['order']:6.2f}  insulin {r['size']['insulin']:6.2f}  "
                  f"penalty {r['penalty']:g}", flush=True)
    score(result)
    if not args.dev:
        out.write_text(json.dumps(result))
        partial.unlink(missing_ok=True)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
