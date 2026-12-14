"""The simulated days and the operator comparison in examples/digital_phenotyping."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "compare_operators", Path(__file__).resolve().parents[1] / "examples/digital_phenotyping/02_compare_operators.py")
ops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ops)
sim = ops.sim
_spec = importlib.util.spec_from_file_location("compare_habits", Path(ops.__file__).with_name("04_compare_habits.py"))
habits = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(habits)


def true_interaction(world, sc):
    return ops.interactions({k: sim.run(world, *plan, constant=26.0)[:, 1:, 2] for k, plan in sc["plans"].items()})


def test_only_the_coupled_world_has_an_interaction():
    sc = ops.scenarios(20)
    assert np.abs(true_interaction("additive", sc)).max() < 1e-9
    assert ops.rms(true_interaction("coupled", sc)) > 5


def test_a_run_can_be_continued_from_a_state():
    grams, walking = sim.schedule(2, np.random.default_rng(0))
    whole = sim.run("coupled", grams, walking)
    rest = sim.run("coupled", grams[:, 100:], walking[:, 100:], start=whole[:, 100])
    np.testing.assert_allclose(rest, whole[:, 100:], atol=1e-12)


@pytest.mark.parametrize("arm, adds_up", [("shift", True), ("matrix", False), ("free", False), ("shift_mlp", False)])
def test_which_models_can_hold_an_interaction(arm, adds_up):
    torch.manual_seed(0)
    model = ops.WorldModel(arm)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    curves = ops.predicted_curves(model, ops.scenarios(10))
    share = ops.rms(ops.interactions(curves)) / ops.rms(curves["meal, walk"] - curves["neither"])
    assert (share < 1e-4) if adds_up else (share > 1e-3)


def test_windows_line_up():
    g = torch.arange(sim.ROWS, dtype=torch.float32)[None]
    c = g[..., None].expand(-1, -1, 4)
    gh, ch, cf, y = ops.windows(g, c, torch.tensor([0]), torch.tensor([50]))
    assert gh[0, -1] == 50 and ch[0, -1, 0] == 49 and cf[0, 0, 0] == 50 and y[0, 0] == 51


def test_with_insulin_only_the_coupled_world_has_an_interaction():
    sc, constants = habits.scenarios(20, seed=1), (22.0, 130.0)
    for world in sim.WORLDS:
        curves = {k: habits.sim.run(world, *plan, first_row=sc["start"], constants=constants)[:, 1:, 2] for k, plan in sc["plans"].items()}
        effect = habits.effects(curves)
        assert effect["insulin"].min() < -10                       # more insulin, less glucose
        assert ops.rms(effect["order"]) > 5 if world == "coupled" else np.abs(effect["order"]).max() < 1e-9


def test_habits_do_what_they_say():
    def walks_before(habit):
        d = habits.sim.schedule(300, habit, "exact", np.random.default_rng(0))
        count = {"morning": [0, 0], "later": [0, 0]}
        for day in range(300):
            for at in np.flatnonzero(d["grams"][day]):
                part = count["morning" if at < 144 else "later"]
                part[0] += d["walking"][day, at - 1] > 0 or d["walking"][day, at - 12: at].any()
                part[1] += d["walking"][day, at: at + 13].any()
        return {k: v[0] / sum(v) for k, v in count.items()}, d
    routine, d = walks_before("routine")
    assert routine["morning"] < 0.2 and routine["later"] > 0.5
    assert walks_before("after")[0]["later"] == 0
    meals = d["grams"] > 0
    assert np.corrcoef(d["grams"][meals], d["units"][meals])[0, 1] > 0.95 and d["units"][~meals].sum() == 0


def test_the_clock_reaches_the_forecast():
    torch.manual_seed(0)
    model = ops.WorldModel("matrix", ("meal", "walk", "insulin"), dim=16, context=2)
    sc = habits.scenarios(4, seed=1)
    a = habits.predicted_curves(model, sc, habits.clock)["meal"]
    b = habits.predicted_curves(model, {**sc, "start": sc["start"] + 60}, habits.clock)["meal"]
    assert np.abs(a - b).max() > 1e-3
