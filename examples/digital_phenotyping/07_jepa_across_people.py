#!/usr/bin/env python3
"""Does a state learned the JEPA way from many people help a model plan for a new person with few days of data?

**Protocol, fixed before any result was seen (2026-12-14).**

*Question.* A world model for one person has three parts: an encoder that turns the last three hours into a state, one
operator per five minutes chosen by the logged actions, and a readout of glucose (``02_compare_operators.py``, ``matrix``
arm, with the clock of ``04_compare_habits.py``). Until now all three were trained on that person's days alone. Here a
population of other people is available first. Does an encoder pretrained on them by predicting the *embedding* of later
windows, then given to a new person, lead to better plans than a model trained on the new person alone, and better than a
model pretrained on the population with the ordinary forecasting loss?

*People* (``06_simulate_people.py``). A pool of 200 people with 60 days each, whose bodies and habits differ. Held out:
20 target people with doses that vary (primary) and 10 with doses that always match the meal (exploratory). A target person
has 14 days for training, one more day for choosing the checkpoint, and 10 days for testing forecasts.

*Arms*, all with the same encoder, operators and readout (state of 16 numbers), trained on the target's first 3, 7 or 14 days:

==================  ==========================================================================================
``person``          trained on the target alone, from a random start (the model of the earlier studies)
``pooled``          trained on the pool to forecast glucose, then trained further on the target
``jepa-frozen``     encoder pretrained on the pool, JEPA without actions, kept fixed; operators and readout trained on the target
``jepa-tuned``      the same encoder, trained further with everything else on the target
``jepa-ac-frozen``  encoder and operators pretrained on the pool, JEPA with actions; encoder fixed
``jepa-ac-tuned``   the same start, everything trained further on the target
``random-frozen``   a random encoder, kept fixed (floor)
``pca-frozen``      the principal components of the pool's history windows as the encoder, kept fixed (floor)
==================  ==========================================================================================

*Pretraining by JEPA.* A context encoder reads the three-hour window ending at row ``t``. A slowly moving copy of it (an
exponential average of its weights, momentum 0.996) reads the windows ending 30, 60 and 120 minutes later. A predictor must
return those three embeddings: without actions, a small network that is told only how far ahead to look; with actions, the
operators themselves, applied row by row to the logged meals, walks and insulin in between. The loss is the smooth L1
distance to the slow copy's embeddings plus VICReg on the context embeddings, as in the perturbation encoder. No glucose
value is predicted during pretraining.

*Training on a target.* ``fit`` of ``02_compare_operators.py``: 1,500 steps, penalty 0.1 on the action matrices, the
checkpoint with the best forecast of the held-out day. Arms that start from pretrained weights use a third of the learning
rate. Frozen encoders receive no updates.

*Planning.* The task of ``05_plan_a_morning.py``: for each of 20 breakfasts of 30 to 80 grams per target person, choose
the insulin dose (0 to 2 times the person's usual dose, the logged grams divided by their ratio) and one walk, by the
cross-entropy method in the model, and play the plan on the person's simulated body. The same search run on the body itself
gives the best plan this search can find.

*Primary endpoint.* **Regret**: the cost of the model's plan on the body minus the cost of the body's own plan, in mg/dL of
root mean square distance from rest over five hours. Averaged over the 20 breakfasts and over the 2 training seeds, per target
person. Contrasts, each a paired difference over the 20 varied-dose targets, negative = the first arm plans better:

- ``jepa-frozen - person``, ``jepa-tuned - person``, ``jepa-tuned - pooled``,
- ``jepa-ac-frozen - person``, ``jepa-ac-tuned - person``, ``jepa-ac-tuned - pooled``,

at each of the three budgets: one family of 18 contrasts with max-t simultaneous 95% intervals (``ssllab.eval.bootstrap``,
10,000 resamples of target people). A contrast is called a gain if its simultaneous interval lies below zero, and a loss if it
lies above.

*Secondary, described without tests.* Regret of every arm including the floors; forecast error on the 10 test days; the gap
between the cost a model expected and the cost it got; the planned dose. *Exploratory:* the 10 targets with matched doses,
budget 7 days, arms ``person``, ``pooled``, ``jepa-tuned`` and ``jepa-ac-tuned``: can knowledge from the pool give back the
effect of insulin that the target's own days cannot show?

*Not decided by this run.* Whether the same holds for real people. The bodies are simulated, the encoder reads three hours,
and every person starts planning from a resting morning, so the state cannot tell people apart at that moment: what a
pretrained model brings to a target has to come through how quickly it adapts to the target's days.

Usage::

    python examples/digital_phenotyping/07_jepa_across_people.py --smoke      # a minute on a laptop, checks the plumbing
    python examples/digital_phenotyping/07_jepa_across_people.py --jobs 32    # the run, about 35 minutes on 32 cores

An interrupted run continues where it stopped: every pretrained model and every finished target job is saved as it ends.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hab = _load("compare_habits", "04_compare_habits.py")
ops, sim = hab.ops, hab.sim
people = _load("simulate_people", "06_simulate_people.py")
plan = _load("plan_a_morning", "05_plan_a_morning.py")

from ssllab.eval.bootstrap import maxt_family, resample_indices  # noqa: E402  (02 puts src/ on the path)
from ssllab.objectives.jepa_loss import vicreg_reg  # noqa: E402

ARMS = ("person", "pooled", "jepa-frozen", "jepa-tuned", "jepa-ac-frozen", "jepa-ac-tuned", "random-frozen", "pca-frozen")
EXPLORATORY_ARMS = ("person", "pooled", "jepa-tuned", "jepa-ac-tuned")
CONTRASTS = (("jepa-frozen", "person"), ("jepa-tuned", "person"), ("jepa-tuned", "pooled"),
             ("jepa-ac-frozen", "person"), ("jepa-ac-tuned", "person"), ("jepa-ac-tuned", "pooled"))
HORIZONS = (6, 12, 24)                     # rows ahead that the JEPA predictor must reach: 30, 60 and 120 minutes
MOMENTUM, PENALTY = 0.996, 0.1
FULL = {"pool": 200, "pool_days": 60, "targets": 20, "matched": 10, "budgets": (3, 7, 14), "seeds": (0, 1),
        "pre_steps": 10000, "steps": 1500, "breakfasts": 20, "test_days": 10}
SMOKE = {"pool": 6, "pool_days": 6, "targets": 2, "matched": 1, "budgets": (3,), "seeds": (0,),
         "pre_steps": 200, "steps": 200, "breakfasts": 2, "test_days": 2}
TRAIN_DAYS = 14                             # a target's first 14 days; the budget takes the first 3, 7 or 14, day 15 validates


def new_model() -> ops.WorldModel:
    return ops.WorldModel("matrix", ("meal", "walk", "insulin"), dim=hab.DIM, context=2)


def encoder_parameters(model: ops.WorldModel) -> list[nn.Parameter]:
    return [*model.enc_linear.parameters(), *model.enc_mlp.parameters()]


# ----------------------------------------------------------------------------------------------------- data

def pool_people(cfg: dict) -> list[dict]:
    return people.draw_people(cfg["pool"], seed=100)


def target_people(cfg: dict, kind: str) -> list[dict]:
    return people.draw_people(cfg["targets"] if kind == "varied" else cfg["matched"], seed=200 if kind == "varied" else 300,
                              dosing_habit=kind)


def pool_data(cfg: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
    """All pool days as ``(days, rows)`` glucose and ``(days, rows, 5)`` actions; the last day of every person validates."""
    train, val = [], []
    for i, p in enumerate(pool_people(cfg)):
        g, c = hab.inputs(people.simulate(p, cfg["pool_days"], seed=10_000 + i))
        train.append((g[:-1], c[:-1]))
        val.append((g[-1:], c[-1:]))
    g = torch.cat([x[0] for x in train + val])
    c = torch.cat([x[1] for x in train + val])
    return g, c, sum(len(x[0]) for x in train)


def target_data(cfg: dict, kind: str, i: int) -> dict:
    p = target_people(cfg, kind)[i]
    return people.simulate(p, TRAIN_DAYS + 1 + cfg["test_days"], seed=(20_000 if kind == "varied" else 30_000) + i)


# ----------------------------------------------------------------------------------------------------- pretraining

def pretrain_jepa(g: torch.Tensor, c: torch.Tensor, days: int, seed: int, steps: int, with_actions: bool) -> ops.WorldModel:
    """Encoder (and, with actions, the operators) trained to predict the embeddings of later windows. No glucose is predicted."""
    torch.manual_seed(seed)
    model = new_model()
    slow = copy.deepcopy(model).requires_grad_(False)
    head = None if with_actions else nn.Sequential(nn.Linear(hab.DIM + len(HORIZONS), 64), nn.SiLU(), nn.Linear(64, hab.DIM))
    params = encoder_parameters(model) + (list(model.op.parameters()) if with_actions else list(head.parameters()))
    opt = torch.optim.AdamW(params, lr=ops.LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    lo, hi = ops.HISTORY, sim.ROWS - ops.HORIZON - 1
    reach = max(HORIZONS)
    for _ in range(steps):
        day, start = torch.randint(0, days, (ops.BATCH,), generator=gen), torch.randint(lo, hi - reach, (ops.BATCH,), generator=gen)
        gh, ch, cf, _ = ops.windows(g, c, day, start)
        z = model.encode(gh, ch, hab.clock(start))
        zs = model.roll(z, cf[:, :reach]) if with_actions else None
        loss = 0.0
        for j, k in enumerate(HORIZONS):
            with torch.no_grad():
                gk, ck, _, _ = ops.windows(g, c, day, start + k)
                target = slow.encode(gk, ck, hab.clock(start + k))
            if with_actions:
                pred = zs[:, k - 1]
            else:
                pred = head(torch.cat([z, F.one_hot(torch.full((len(z),), j), len(HORIZONS)).float()], 1))
            loss = loss + F.smooth_l1_loss(pred, target) / len(HORIZONS)
        loss = loss + vicreg_reg(z)[0]
        if with_actions:
            loss = loss + PENALTY * (model.op.basis.B[1:] ** 2).sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_slow, p in zip(encoder_parameters(slow), encoder_parameters(model)):
                p_slow.mul_(MOMENTUM).add_(p, alpha=1 - MOMENTUM)
    return model.eval()


def pca_model(g: torch.Tensor, c: torch.Tensor, days: int) -> ops.WorldModel:
    """An encoder that returns the leading principal components of the history window, scaled to unit variance."""
    model = new_model()
    gen = torch.Generator().manual_seed(0)
    lo, hi = ops.HISTORY, sim.ROWS - ops.HORIZON - 1
    day, start = torch.randint(0, days, (20_000,), generator=gen), torch.randint(lo, hi, (20_000,), generator=gen)
    gh, ch, _, _ = ops.windows(g, c, day, start)
    h = torch.cat([gh, *(ch[..., 1 + k] for k in range(model.n_actions)), hab.clock(start)], 1)
    mean = h.mean(0)
    _, s, v = torch.linalg.svd(h - mean, full_matrices=False)
    scale = s[: hab.DIM] / np.sqrt(len(h) - 1)
    with torch.no_grad():
        model.enc_linear.weight.copy_(v[: hab.DIM] / scale[:, None])
        model.enc_linear.bias.copy_(-(v[: hab.DIM] @ mean) / scale)
        model.enc_mlp[-1].weight.zero_()
        model.enc_mlp[-1].bias.zero_()
    return model


def pretrain(job: tuple) -> str:
    kind, seed, cfg, out = job
    path = Path(out) / "pretrained" / f"{kind}_seed{seed}.pt"
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    began = time.time()
    g, c, days = pool_data(cfg)
    if kind == "pooled":
        torch.manual_seed(seed)
        model = ops.fit(new_model(), g, c, days, seed, cfg["pre_steps"], PENALTY, hab.clock)[0]
    elif kind == "pca":
        model = pca_model(g, c, days)
    else:
        model = pretrain_jepa(g, c, days, seed, cfg["pre_steps"], with_actions=kind == "jepa-ac")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"pretrained {kind} seed {seed} in {time.time() - began:.0f} s", flush=True)
    return str(path)


# ----------------------------------------------------------------------------------------------------- one target

def start_for(arm: str, seed: int, out: str) -> tuple[ops.WorldModel, float]:
    """The arm's starting model, with frozen parts marked, and its learning rate."""
    torch.manual_seed(seed)
    model = new_model()
    source = {"pooled": "pooled", "jepa-frozen": "jepa", "jepa-tuned": "jepa", "jepa-ac-frozen": "jepa-ac",
              "jepa-ac-tuned": "jepa-ac", "pca-frozen": "pca"}.get(arm)
    if source:
        state = torch.load(Path(out) / "pretrained" / f"{source}_seed{0 if source == 'pca' else seed}.pt")
        if source == "pooled":           # everything was trained on the pool
            keep = state
        elif source == "jepa-ac":        # encoder and operators were trained; the readout was not
            keep = {k: v for k, v in state.items() if not k.startswith("read")}
        else:                            # only the encoder was trained or computed
            keep = {k: v for k, v in state.items() if k.startswith("enc_")}
        model.load_state_dict(keep, strict=False)
    if arm.endswith("-frozen"):
        for p in encoder_parameters(model):
            p.requires_grad_(False)
    return model, ops.LR if arm in ("person", "random-frozen", "pca-frozen") else ops.LR / 3


@torch.no_grad()
def forecast_rmse(model: ops.WorldModel, d: dict, days: range) -> float:
    g, c = hab.inputs(d)
    starts = torch.arange(ops.HISTORY, sim.ROWS - ops.HORIZON - 1, 12)
    sq = []
    for day in days:
        gh, ch, cf, _ = ops.windows(g, c, torch.full_like(starts, day), starts)
        pred = ops.SCALE * model(gh, ch, cf, hab.clock(starts)).numpy()
        truth = np.stack([d["state"][day, s + 1: s + 1 + ops.HORIZON, 2] for s in starts])
        sq.append((pred - truth) ** 2)
    return float(np.sqrt(np.mean(sq)))


def breakfasts(cfg: dict, kind: str, i: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng((50_000 if kind == "varied" else 60_000) + i)
    return rng.uniform(30, 80, cfg["breakfasts"]), sim.REST + rng.normal(0, sim.base.SENSOR_SD, (cfg["breakfasts"], ops.HISTORY))


def actions_for(person: dict):
    """Plans to actions for this person: the dose is relative to their usual dose, the logged grams over their ratio."""
    def actions_of(plans, meals):
        grams, walking, units = plan.actions_of(plans, meals)
        return grams, walking, units * sim.GRAMS_PER_UNIT / person["ratio"]
    return actions_of


def on_body_for(person: dict):
    actions_of = actions_for(person)
    return lambda plans, meals: people.run(person, *actions_of(plans, meals), first_row=plan.START)[:, 1:, 2]


def in_model_for(model: ops.WorldModel, person: dict, history: np.ndarray):
    actions_of = actions_for(person)

    @torch.no_grad()
    def predict(plans, meals):
        gh = torch.tensor((history - sim.REST) / ops.SCALE, dtype=torch.float32).expand(len(plans), -1)
        still = np.zeros((len(plans), ops.HISTORY))
        start = torch.full((len(plans),), plan.START)
        return ops.SCALE * model(gh, hab.actions(still, still, still), hab.actions(*actions_of(plans, meals)), hab.clock(start)).numpy()
    return predict


def body_job(job: tuple) -> str:
    """The best plans the search finds on the target's own body: the reference for regret."""
    kind, i, cfg, out = job
    path = Path(out) / "targets" / f"{kind}_t{i:02d}_body.json"
    if not path.exists():
        person = target_people(cfg, kind)[i]
        on_body = on_body_for(person)
        meals, _ = breakfasts(cfg, kind, i)
        rows = []
        for j, meal in enumerate(meals):
            best, _ = plan.search(on_body, meal, np.random.default_rng(777 + j))
            rows.append({"plan": best.tolist(), "cost": float(plan.cost(on_body(best[None], meals[j:j + 1]))[0])})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"kind": kind, "target": i, "breakfasts": rows}))
    return str(path)


def target_job(job: tuple) -> str:
    kind, i, budget, arm, seed, cfg, out = job
    path = Path(out) / "targets" / f"{kind}_t{i:02d}_b{budget:02d}_{arm}_s{seed}.json"
    if path.exists():
        return str(path)
    torch.set_num_threads(1)
    began = time.time()
    person, d = target_people(cfg, kind)[i], target_data(cfg, kind, i)
    g, c = hab.inputs(d)
    keep = list(range(budget)) + [TRAIN_DAYS]
    model, lr = start_for(arm, seed, out)
    model, info = ops.fit(model, g[keep], c[keep], budget, seed, cfg["steps"], PENALTY, hab.clock, lr=lr)
    on_body = on_body_for(person)
    meals, histories = breakfasts(cfg, kind, i)
    rows = []
    for j, meal in enumerate(meals):
        predict = in_model_for(model, person, histories[j])
        best, _ = plan.search(predict, meal, np.random.default_rng(1000 * seed + j))
        rows.append({"plan": best.tolist(), "cost": float(plan.cost(on_body(best[None], meals[j:j + 1]))[0]),
                     "expected": float(plan.cost(predict(best[None], meals[j:j + 1]))[0])})
    result = {"kind": kind, "target": i, "budget": budget, "arm": arm, "seed": seed, "breakfasts": rows,
              "forecast_rmse": forecast_rmse(model, d, range(TRAIN_DAYS + 1, len(g))), "val_rmse": info["val_rmse"],
              "seconds": time.time() - began}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return str(path)


# ----------------------------------------------------------------------------------------------------- scoring

def load(out: Path, kind: str, cfg: dict, arms, budgets) -> dict:
    """Per target: regret, expected-minus-actual cost, forecast error and dose, averaged over seeds and breakfasts."""
    n = cfg["targets"] if kind == "varied" else cfg["matched"]
    body = [[b["cost"] for b in json.loads((out / "targets" / f"{kind}_t{i:02d}_body.json").read_text())["breakfasts"]] for i in range(n)]
    table = {}
    for b in budgets:
        for arm in arms:
            regret, gap, rmse, dose = (np.zeros(n) for _ in range(4))
            for i in range(n):
                runs = [json.loads((out / "targets" / f"{kind}_t{i:02d}_b{b:02d}_{arm}_s{s}.json").read_text()) for s in cfg["seeds"]]
                regret[i] = np.mean([[x["cost"] - body[i][j] for j, x in enumerate(r["breakfasts"])] for r in runs])
                gap[i] = np.mean([[x["expected"] - x["cost"] for x in r["breakfasts"]] for r in runs])
                rmse[i] = np.mean([r["forecast_rmse"] for r in runs])
                dose[i] = np.mean([[x["plan"][0] for x in r["breakfasts"]] for r in runs])
            table[(b, arm)] = {"regret": regret, "gap": gap, "rmse": rmse, "dose": dose}
    return table


def score(out: Path, cfg: dict) -> dict:
    table = load(out, "varied", cfg, ARMS, cfg["budgets"])
    diffs = {f"{a} - {b} @ {d} d": table[(d, a)]["regret"] - table[(d, b)]["regret"] for d in cfg["budgets"] for a, b in CONTRASTS}
    family = maxt_family(diffs, resample_indices(cfg["targets"], 10_000, seed=0))
    print(f"\nRegret in mg/dL over {cfg['targets']} target people with varied doses (lower is better):")
    print(f"{'arm':16s}" + "".join(f"{f'{d} days':>22s}" for d in cfg["budgets"]))
    for arm in ARMS:
        print(f"{arm:16s}" + "".join(f"{table[(d, arm)]['regret'].mean():8.2f} (fc {table[(d, arm)]['rmse'].mean():5.1f}, d {table[(d, arm)]['dose'].mean():4.2f})"
                                       for d in cfg["budgets"]))
    print(f"\nContrasts, negative = the first arm plans better; simultaneous 95% intervals, critical value {family['critical_value']:.2f}:")
    for name, r in family["contrasts"].items():
        lo, hi = r["ci_simultaneous"]
        verdict = "gain" if hi < 0 else "loss" if lo > 0 else "not established"
        print(f"  {name:34s}{r['diff']:+8.2f}  [{lo:+.2f}, {hi:+.2f}]  {verdict}")
    summary = {"config": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, "family": family,
               "varied": {f"{b}|{a}": {k: v.tolist() for k, v in row.items()} for (b, a), row in table.items()}}
    explore_budget = 7 if 7 in cfg["budgets"] else cfg["budgets"][0]
    matched = load(out, "exact", cfg, EXPLORATORY_ARMS, (explore_budget,))
    print(f"\nExploratory, {cfg['matched']} target people with matched doses, {explore_budget} days:")
    for arm in EXPLORATORY_ARMS:
        r = matched[(explore_budget, arm)]
        print(f"  {arm:16s} regret {r['regret'].mean():7.2f}   planned dose {r['dose'].mean():.2f}   expected minus actual {r['gap'].mean():+.2f}")
    summary["matched"] = {f"{b}|{a}": {k: v.tolist() for k, v in row.items()} for (b, a), row in matched.items()}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="a tiny population and short training, to check the plumbing")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None, help="where to keep models and per-target results")
    args = ap.parse_args()
    cfg = SMOKE if args.smoke else FULL
    root = Path(__file__).resolve().parents[2] / "output/digital_phenotyping"
    out = Path(args.out) if args.out else root / ("jepa_across_people_smoke" if args.smoke else "jepa_across_people")
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        pool.map(pretrain, [(k, s, cfg, str(out)) for k in ("pooled", "jepa", "jepa-ac") for s in cfg["seeds"]] + [("pca", 0, cfg, str(out))],
                 chunksize=1)
        jobs = [("body", ("varied", i, cfg, str(out))) for i in range(cfg["targets"])]
        jobs += [("body", ("exact", i, cfg, str(out))) for i in range(cfg["matched"])]
        jobs += [("fit", ("varied", i, b, a, s, cfg, str(out))) for b in cfg["budgets"] for a in ARMS for s in cfg["seeds"]
                 for i in range(cfg["targets"])]
        explore_budget = 7 if 7 in cfg["budgets"] else cfg["budgets"][0]
        jobs += [("fit", ("exact", i, explore_budget, a, s, cfg, str(out))) for a in EXPLORATORY_ARMS for s in cfg["seeds"]
                 for i in range(cfg["matched"])]
        done = 0
        for _ in pool.imap_unordered(run_job, jobs, chunksize=1):
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} target jobs after {(time.time() - began) / 60:.0f} min", flush=True)
    summary = score(out, cfg)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {out / 'summary.json'}")


def run_job(job: tuple) -> str:
    kind, args = job
    return body_job(args) if kind == "body" else target_job(args)


if __name__ == "__main__":
    main()
