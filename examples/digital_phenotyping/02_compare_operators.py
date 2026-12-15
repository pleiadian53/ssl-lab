#!/usr/bin/env python3
"""Can a model learn from ordinary days that a walk and a meal change each other's effect?

This docstring is the protocol. It was committed before the runs that count, and the code below implements it.
Development used other random seeds for training, test days and scenarios (``--dev``).

**The question.** A sequence of actions is predicted by applying one operator after another. If every operator only
shifts the state, the effects of a meal and a walk add up in the state, whatever the order and the time between them.
An operator that also has a matrix can act differently on different states, so that a walk does more after a meal. Two
things have to hold for that to be useful: the model finds the dependence from ordinary days when it exists, and it does
not invent one when it does not.

**The data** come from ``01_simulate_days.py``: in the ``coupled`` world a walk removes more glucose when there is more
of it, in the ``additive`` world it always removes the same amount. A model sees what a sensor and a logbook would give
it. It never sees the true state, and it never sees the same morning twice.

**The models** share everything but the step. An encoder turns the last three hours of glucose, meals and walks into a
state z of 12 numbers. One operator per five minutes moves it, five hours ahead, with the actions logged in those five
minutes. A linear map reads glucose from each state. With m the grams and w the walking of a five-minute row, the step is
(every model is also told that a meal was logged, apart from its size, because a logged size is inexact):

- ``shift``      z -> exp(M0) z + b0 + m b_meal + w b_walk: the body's own drift is a matrix, an action is a shift
- ``matrix``     z -> exp(M0 + m M_meal + w M_walk) z + b0 + m b_meal + w b_walk: an action is a shift and a matrix
- ``matrix_loose``  the same without the penalty described below
- ``free``       z -> z + a neural network of (z, m, w): no structure, as a check on what the matrix form gives up
- ``shift_mlp``  ``shift``, with a neural network in place of the linear map to glucose. Its state still adds up, but
                 its glucose need not, so it asks whether a flexible readout can stand in for the matrices

Training minimizes the squared error of predicted glucose over the whole five hours, on sensor readings, for 1,000 steps.
``matrix`` also pays a penalty on the squared size of M_meal and M_walk. Each run trains with four weights from 0.001 to 1 and
keeps the one with the lowest error on its own validation days. Development showed why: with two weeks of data and no
penalty, the matrices invent an interaction as large as the real one. 14, 60 and 300
days of training data, the last about half of the longest recording in our first real dataset. Seeds 0, 1 and 2, each
with its own training days. The checkpoint with the lowest error on separate validation days is kept.

**What is measured**

- *Forecast error*: 100 new days, a five-hour forecast from every hour, root mean squared error against the true glucose
  per day, in mg/dL. The reference is the forecast that glucose stays as it is. The floor is a forecast that knows the
  body exactly, the true state at the start and the true grams, and misses only the unlogged pushes.
- *Interaction*: 200 scenarios start from the same resting morning. Glucose after both actions, minus after the meal alone,
  minus after the walk alone, plus after neither. If effects add up, this is zero at every moment. It is computed for the
  walk before the meal and after it, for each model and for the true body.
- *Share missed*: the squared error of the learned interaction divided by the squared size of the true one. 0 is perfect,
  and a model that always adds scores 1, as ``shift`` must by construction.
- *Order gap in peak*: how much higher glucose peaks when the walk comes first. Reported only. It is not zero in the
  additive world, because timing alone moves a peak, so it is not evidence that actions interact.

**The checks, fixed in advance**, at 300 days, seeds averaged, 95% percentile intervals over test days or scenarios:

1. *Finds it when it is there.* In the coupled world, ``matrix`` forecasts better than ``shift`` (interval of the difference
   below 0), and the interval of its share missed lies below 0.5.
2. *Stays quiet when it is not.* In the additive world, the interaction ``matrix`` learns is at most 20% of the size of the true
   one in the coupled world, and its forecast error is within 0.5 mg/dL of that of ``shift``.

Everything else is descriptive: the 14- and 60-day runs, ``matrix_loose``, ``free`` and ``shift_mlp``.

Usage: python examples/digital_phenotyping/02_compare_operators.py        # about half an hour on a laptop, CPU only
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ssllab.action_operator.context_operator import (  # noqa: E402
    ContextConditionedOperator, DirectInterventionPolicy, NamedBasis)
from ssllab.eval.bootstrap import percentile_interval, resample_indices  # noqa: E402

_spec = importlib.util.spec_from_file_location("simulate_days", HERE / "01_simulate_days.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)

HISTORY, HORIZON = 36, 60          # rows of five minutes: three hours read, five hours predicted
DIM, SCALE = 12, 40.0              # width of the learned state; mg/dL per unit of scaled glucose
ARMS = ("shift", "matrix", "matrix_loose", "free", "shift_mlp")
SIZES = (14, 60, 300)              # days of training data
TEST_DAYS, TEST_SEED, SCENARIOS = 100, 9000, 200
STEPS, BATCH, LR = 1000, 128, 3e-3
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0)   # on the squared size of the action matrices; `matrix` picks one per run on validation days


def actions(grams: np.ndarray, walking: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.stack([np.ones_like(grams), grams / 50.0, walking, grams > 0], -1), dtype=torch.float32)


def inputs(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled glucose ``(days, rows)`` and actions ``(days, rows, 4)``: 1 for time passing, meal size, walk, 1 if a meal was logged."""
    g = torch.tensor((d["glucose"] - sim.REST) / SCALE, dtype=torch.float32)
    return g, actions(d["grams"], d["walking"])


class WorldModel(nn.Module):
    """History window -> state; one operator per five minutes, in time order; state -> glucose.

    The last axis of an action tensor holds a constant 1, one amount per entry of ``actions``, and a flag for a logged meal.
    ``context`` is the number of extra inputs the encoder reads, such as the time of day.
    """

    def __init__(self, arm: str, actions: tuple[str, ...] = ("meal", "walk"), dim: int = DIM, context: int = 0):
        super().__init__()
        self.arm, self.n_actions, self.channels = arm, len(actions), len(actions) + 2
        width = (1 + len(actions)) * HISTORY + context
        self.enc_linear, self.enc_mlp = nn.Linear(width, dim), nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, dim))
        self.read = nn.Linear(dim, 1)
        self.read_mlp = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 1)) if arm == "shift_mlp" else None
        if arm == "free":
            self.step = nn.Sequential(nn.Linear(dim + self.channels, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, dim))
            nn.init.zeros_(self.step[-1].weight)
            nn.init.zeros_(self.step[-1].bias)
        else:
            names = ["time", *actions] if arm.startswith("matrix") else ["time"]
            self.op = ContextConditionedOperator(NamedBasis(dim, names, init_scale=0.01),
                                                 DirectInterventionPolicy(len(names), learn_gain=False), use_bias=True, c_dim=self.channels)

    def forward(self, g_hist: torch.Tensor, c_hist: torch.Tensor, c_future: torch.Tensor,
                context: torch.Tensor | None = None) -> torch.Tensor:
        """Scaled glucose at the end of each future row, ``(batch, rows)``."""
        zs = self.roll(self.encode(g_hist, c_hist, context), c_future)
        y = self.read(zs)
        if self.read_mlp is not None:
            y = y + self.read_mlp(zs)
        return y[..., 0]

    def encode(self, g_hist: torch.Tensor, c_hist: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """The state ``(batch, dim)`` from the history window and the extra inputs."""
        h = torch.cat([g_hist, *(c_hist[..., 1 + k] for k in range(self.n_actions)), *([] if context is None else [context])], dim=1)
        return self.enc_linear(h) + self.enc_mlp(h)

    def roll(self, z: torch.Tensor, c_future: torch.Tensor) -> torch.Tensor:
        """The state after each future row, ``(batch, rows, dim)``, one operator per row."""
        if self.arm != "free":                      # one matrix per distinct action, reused wherever it occurs
            kinds, which = torch.unique(c_future.reshape(-1, self.channels), dim=0, return_inverse=True)
            which = which.view(c_future.shape[:2])
            A = self.op.operator_matrix(None, kinds[:, : self.op.basis.num_generators])
            b = self.op.bias_head(kinds)
        zs = []
        for t in range(c_future.shape[1]):
            if self.arm == "free":
                z = z + self.step(torch.cat([z, c_future[:, t]], dim=1))
            else:
                z = torch.einsum("bij,bj->bi", A[which[:, t]], z) + b[which[:, t]]
            zs.append(z)
        return torch.stack(zs, 1)


def windows(g: torch.Tensor, c: torch.Tensor, day: torch.Tensor, start: torch.Tensor):
    """History before row ``start`` (its glucose reading included), actions from it on, glucose after each row."""
    back, ahead = torch.arange(-HISTORY, 0), torch.arange(HORIZON)
    d, s = day[:, None], start[:, None]
    return g[d, s + back + 1], c[d, s + back], c[d, s + ahead], g[d, s + ahead + 1]


def train(arm: str, world: str, days: int, seed: int, steps: int, penalty: float = 0.0) -> tuple[WorldModel, dict]:
    g, c = inputs(sim.simulate(world, days + max(4, days // 5), seed=1000 + 10 * seed))
    torch.manual_seed(seed)
    return fit(WorldModel(arm), g, c, days, seed, steps, penalty)


def fit(model: WorldModel, g: torch.Tensor, c: torch.Tensor, days: int, seed: int, steps: int, penalty: float = 0.0,
        context=lambda start: None, lr: float = LR) -> tuple[WorldModel, dict]:
    """Train on the first ``days`` days, keep the checkpoint that forecasts the remaining ones best.

    ``context`` maps the rows at which forecasts start to the encoder's extra inputs. Parameters that do not require a gradient
    stay as they are, which is how an encoder is kept frozen; ``lr`` is the peak learning rate.
    """
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    lo, hi = HISTORY, sim.ROWS - HORIZON - 1
    v_day = torch.arange(days, len(g)).repeat_interleave(len(range(lo, hi, 12)))
    v_start = torch.arange(lo, hi, 12).repeat(len(g) - days)
    best, best_state, began = np.inf, None, time.time()
    for k in range(steps):
        day, start = torch.randint(0, days, (BATCH,), generator=gen), torch.randint(lo, hi, (BATCH,), generator=gen)
        gh, ch, cf, y = windows(g, c, day, start)
        loss = ((model(gh, ch, cf, context(start)) - y) ** 2).mean()
        if penalty:
            loss = loss + penalty * (model.op.basis.B[1:] ** 2).sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (k + 1) % 100 == 0:
            with torch.no_grad():
                gh, ch, cf, y = windows(g, c, v_day, v_start)
                v = float(((model(gh, ch, cf, context(v_start)) - y) ** 2).mean())
            if v < best:
                best, best_state = v, {n: p.clone() for n, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), {"penalty": penalty, "val_rmse": SCALE * best**0.5, "seconds": time.time() - began}


@torch.no_grad()
def forecast_rmse(model: WorldModel | None, d: dict) -> np.ndarray:
    """Per test day, error of the five-hour forecast against the true glucose, mg/dL. ``None`` = glucose stays as it is."""
    g, c = inputs(d)
    starts = torch.arange(HISTORY, sim.ROWS - HORIZON - 1, 12)
    out = []
    for day in range(len(g)):
        gh, ch, cf, _ = windows(g, c, torch.full_like(starts, day), starts)
        pred = gh[:, -1:].expand(-1, HORIZON) if model is None else model(gh, ch, cf)
        truth = np.stack([d["state"][day, s + 1: s + 1 + HORIZON, 2] for s in starts])
        out.append(np.sqrt(np.mean((SCALE * pred.numpy() - truth) ** 2)))
    return np.array(out)


def floor_rmse(world: str, d: dict) -> np.ndarray:
    """The same error for a forecast that knows the body, the true state and the true grams, but not the unlogged pushes."""
    starts = range(HISTORY, sim.ROWS - HORIZON - 1, 12)
    sq = [(sim.run(world, d["true_grams"][:, s: s + HORIZON], d["walking"][:, s: s + HORIZON], start=d["state"][:, s])[:, 1:, 2]
           - d["state"][:, s + 1: s + 1 + HORIZON, 2]) ** 2 for s in starts]
    return np.sqrt(np.mean(sq, axis=(0, 2)))


def scenarios(n: int, seed: int = 77) -> dict:
    """The same resting morning with a meal 75 minutes in, a walk before it or after it, only one of them, or neither."""
    rng = np.random.default_rng(seed)
    grams, before, after = (np.zeros((n, HORIZON)) for _ in range(3))
    at = 15
    for i in range(n):
        grams[i, at] = rng.uniform(30, 80)
        length, gap = rng.integers(3, 10), rng.integers(0, 7)
        before[i, at - gap - length: at - gap] = 1
        after[i, at + gap: at + gap + length] = 1
    none = np.zeros_like(grams)
    return {"glucose": sim.REST + rng.normal(0, sim.SENSOR_SD, (n, HISTORY)),
            "plans": {"neither": (none, none), "meal": (grams, none), "walk before": (none, before), "walk after": (none, after),
                      "walk, meal": (grams, before), "meal, walk": (grams, after)}}


def interactions(curves: dict[str, np.ndarray]) -> np.ndarray:
    """What the pair does beyond the sum of its parts, for both orders: ``(scenarios, 2, rows)``, mg/dL."""
    return np.stack([curves["walk, meal"] - curves["meal"] - curves["walk before"] + curves["neither"],
                     curves["meal, walk"] - curves["meal"] - curves["walk after"] + curves["neither"]], axis=1)


@torch.no_grad()
def predicted_curves(model: WorldModel, sc: dict) -> dict[str, np.ndarray]:
    gh = torch.tensor((sc["glucose"] - sim.REST) / SCALE, dtype=torch.float32)
    ch = actions(np.zeros((len(gh), HISTORY)), np.zeros((len(gh), HISTORY)))
    out = {}
    for name, (grams, walking) in sc["plans"].items():
        out[name] = SCALE * model(gh, ch, actions(grams, walking)).numpy()
    return out


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def score(result: dict) -> None:
    """The table, the two pre-committed checks and their verdicts; adds them to ``result``."""
    idx_day, idx_sc = resample_indices(TEST_DAYS), resample_indices(SCENARIOS)
    seeds, summary = result["seeds"], {}
    reference = result["worlds"]["coupled"]["true_interaction_rms"]
    for world, w in result["worlds"].items():
        print(f"\n{world}: 'glucose stays as it is' misses by {np.mean(w['persistence']):.1f} mg/dL, the floor by {np.mean(w['floor']):.2f}; "
              f"the true interaction is {w['true_interaction_rms']:.1f} mg/dL (root mean square)")
        print(f"  {'days':>4s}  {'arm':13s}{'forecast error':>15s}{'learned interaction':>21s}{'share missed':>14s}{'order gap in peak':>19s}")
        kinds = dict.fromkeys(tuple(k.split("/")[:2]) for k in w["runs"])
        for arm, days in sorted(kinds, key=lambda a: (int(a[1]), ARMS.index(a[0]))):
            runs = [w["runs"][f"{arm}/{days}/{s}"] for s in seeds]
            row = {"rmse": percentile_interval(np.mean([r["rmse"] for r in runs], 0), idx_day),
                   "interaction_rms": [r["interaction_rms"] for r in runs],
                   "peak_gap": float(np.mean([np.subtract(r["peaks"]["walk, meal"], r["peaks"]["meal, walk"]) for r in runs]))}
            text_share = ""
            if world == "coupled":
                miss, size = np.mean([r["interaction_sq_error"] for r in runs], 0), np.array(w["true_interaction_sq"])
                boot = miss[idx_sc].sum(1) / size[idx_sc].sum(1)
                row["share_missed"] = {"mean": float(miss.sum() / size.sum()), "ci": np.percentile(boot, [2.5, 97.5]).tolist()}
                text_share = f"{row['share_missed']['mean']:.3f}"
            summary[f"{world}/{arm}/{days}"] = row
            print(f"  {days:>4s}  {arm:13s}{row['rmse']['mean']:15.2f}{np.mean(row['interaction_rms']):21.2f}{text_share:>14s}{row['peak_gap']:19.1f}")
        print(f"        {'true':13s}{'':15s}{w['true_interaction_rms']:21.2f}{'':14s}"
              f"{np.mean(np.subtract(w['true_peaks']['walk, meal'], w['true_peaks']['meal, walk'])):19.1f}")
        for days in sorted({int(d) for a, d in kinds if a == "matrix"}):
            for other in ("shift", "matrix_loose", "free", "shift_mlp"):
                if (other, str(days)) in kinds:
                    def per_day(a): return np.mean([w["runs"][f"{a}/{days}/{s}"]["rmse"] for s in seeds], 0)
                    c = summary[f"{world}/matrix - {other}/{days}"] = percentile_interval(per_day("matrix") - per_day(other), idx_day)
                    print(f"  {days:>4d}  matrix - {other:12s} forecast error {c['mean']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]")
    result["summary"] = summary
    top = max(SIZES)
    if f"additive/matrix - shift/{top}" in summary and f"coupled/matrix/{top}" in summary:
        c, a = summary[f"coupled/matrix - shift/{top}"], summary[f"additive/matrix - shift/{top}"]
        share = summary[f"coupled/matrix/{top}"]["share_missed"]
        false = np.mean(summary[f"additive/matrix/{top}"]["interaction_rms"]) / reference
        finds = c["ci"][1] < 0 and share["ci"][1] <= 0.5
        quiet = false <= 0.2 and a["ci"][0] >= -0.5 and a["ci"][1] <= 0.5
        result["verdict"] = {"finds_it_when_present": bool(finds), "quiet_when_absent": bool(quiet), "false_interaction_share": float(false)}
        print(f"\nfinds the interaction when it is there: {'yes' if finds else 'no'}\nstays quiet when it is not: {'yes' if quiet else 'no'} "
              f"(learned interaction is {false:.1%} of the true one in the coupled world)")


def one_run(job: tuple) -> tuple[str, str, dict]:
    """Train one model and score it on the test days and on the scenarios."""
    world, arm, days, seed, steps, dev = job
    torch.set_num_threads(1)
    test = sim.simulate(world, TEST_DAYS, seed=TEST_SEED + dev)
    sc = scenarios(SCENARIOS, seed=77 + dev)
    true_i = interactions({k: sim.run(world, *plan)[:, 1:, 2] for k, plan in sc["plans"].items()})
    fits = [train(arm, world, days, seed, steps, p) for p in (PENALTIES if arm == "matrix" else (0.0,))]
    model, info = min(fits, key=lambda f: f[1]["val_rmse"])
    curves = predicted_curves(model, sc)
    pred_i = interactions(curves)
    return world, f"{arm}/{days}/{seed}", {
        **info, "rmse": forecast_rmse(model, test).tolist(), "interaction_rms": rms(pred_i),
        "interaction_sq_error": ((pred_i - true_i) ** 2).sum((1, 2)).tolist(),
        "peaks": {k: curves[k].max(1).tolist() for k in curves}, "example": {k: v[0].tolist() for k, v in curves.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--jobs", type=int, default=5, help="models trained side by side, one CPU thread each")
    ap.add_argument("--dev", action="store_true", help="development: other training, test and scenario seeds, nothing written")
    args = ap.parse_args()
    seeds = [s + 500 * args.dev for s in args.seeds]
    sc = scenarios(SCENARIOS, seed=77 + args.dev)
    result = {"seeds": seeds, "steps": args.steps, "constant": sim.additive_constant(), "worlds": {}}
    for world in sim.WORLDS:
        test = sim.simulate(world, TEST_DAYS, seed=TEST_SEED + args.dev)
        true = {k: sim.run(world, *plan)[:, 1:, 2] for k, plan in sc["plans"].items()}
        true_i = interactions(true)
        result["worlds"][world] = {
            "persistence": forecast_rmse(None, test).tolist(), "floor": floor_rmse(world, test).tolist(), "true_interaction_rms": rms(true_i),
            "true_interaction_sq": (true_i**2).sum((1, 2)).tolist(), "true_peaks": {k: v.max(1).tolist() for k, v in true.items()},
            "true_example": {k: v[0].tolist() for k, v in true.items()}, "runs": {}}
    jobs = [(w, a, n, s, args.steps, int(args.dev)) for n in sorted(args.sizes, reverse=True) for w in sim.WORLDS for a in args.arms for s in seeds]
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for k, (world, name, r) in enumerate(pool.imap_unordered(one_run, jobs), 1):
            result["worlds"][world]["runs"][name] = r
            print(f"[{k}/{len(jobs)}] {world:9s}{name:20s} forecast {np.mean(r['rmse']):6.2f}  interaction rms {r['interaction_rms']:6.2f}  "
                  f"penalty {r['penalty']:g}", flush=True)
    score(result)
    if not args.dev:
        out = HERE.parents[1] / "output/digital_phenotyping/compare_operators.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
