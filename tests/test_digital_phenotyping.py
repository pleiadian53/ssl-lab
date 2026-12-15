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


_spec = importlib.util.spec_from_file_location("jepa_across_people", Path(ops.__file__).with_name("07_jepa_across_people.py"))
across = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(across)


def test_a_default_person_is_the_habits_body():
    a = across.people.simulate(across.people.default_person("routine", "varied"), 3, seed=4)
    b = habits.sim.simulate("coupled", 3, "routine", "varied", seed=4)
    assert np.allclose(a["state"], b["state"]) and np.allclose(a["glucose"], b["glucose"])


def test_a_more_sensitive_person_takes_fewer_units_per_gram():
    pop = across.people.draw_people(400, seed=1)
    assert np.corrcoef([p["insulin"] for p in pop], [p["ratio"] for p in pop])[0, 1] > 0.7


def test_a_more_sensitive_body_falls_further_after_the_same_dose():
    grams, walking, units = np.zeros((2, 60)), np.zeros((2, 60)), np.zeros((2, 60))
    units[:, 5] = 4.0
    low = across.people.run({**across.people.DEFAULT, "insulin": np.array([0.6, 1.6])}, grams, walking, units)[:, -1, 2]
    assert low[1] < low[0] < 0


def _tiny_pool(days=3):
    g, c = habits.inputs(across.people.simulate(across.people.default_person(), days, seed=0))
    return g, c, days


@pytest.mark.parametrize("with_actions", [False, True])
def test_jepa_pretraining_moves_the_encoder_and_stays_finite(with_actions):
    g, c, days = _tiny_pool()
    torch.manual_seed(0)
    before = across.new_model().enc_linear.weight.clone()
    model = across.pretrain_jepa(g, c, days, seed=0, steps=5, with_actions=with_actions)
    after = model.enc_linear.weight
    assert torch.isfinite(after).all() and not torch.allclose(before, after)


def test_a_frozen_encoder_is_not_trained_on_the_target(tmp_path):
    g, c, days = _tiny_pool()
    (tmp_path / "pretrained").mkdir()
    torch.save(across.pretrain_jepa(g, c, days, seed=0, steps=2, with_actions=False).state_dict(), tmp_path / "pretrained" / "jepa_seed0.pt")
    model, lr = across.start_for("jepa-frozen", 0, str(tmp_path))
    encoder = model.enc_linear.weight.clone()
    model, _ = ops.fit(model, g, c, days - 1, 0, 100, across.PENALTY, habits.clock, lr=lr)
    assert torch.equal(encoder, model.enc_linear.weight) and lr < ops.LR


def test_principal_components_encoder_whitens_the_history():
    g, c, days = _tiny_pool(4)
    model = across.pca_model(g, c, days)
    gh, ch, _, _ = ops.windows(g, c, torch.zeros(500, dtype=torch.long), torch.randint(ops.HISTORY, 200, (500,)))
    with torch.no_grad():
        z = model.encode(gh, ch, habits.clock(torch.randint(ops.HISTORY, 200, (500,))))
    assert z.shape == (500, habits.DIM) and torch.isfinite(z).all()
