"""The four round-16 transitions: identity start, matrix forms, field integration, loading."""

from __future__ import annotations

import pytest
import torch

from ssllab.generative.condition import build_pert_gene_matrix
from ssllab.generative.operator_perturb import PerturbationOperator
from ssllab.generative.perturb import load_transition, sample_perturbed_latents
from ssllab.generative.transition import (
    ARMS,
    FieldTransition,
    MeanShiftTransition,
    build_transition,
    identity_start_deviation,
)

NAMES = ["control", "A", "B", "A+B"]
DIM = 8


def _pert_gene():
    return build_pert_gene_matrix(NAMES)[0]


def _build(arm, **kw):
    torch.manual_seed(0)
    return build_transition(arm, _pert_gene(), DIM, num_generators=3, gene_dim=4, cond_dim=6,
                            hidden=16, n_layers=2, n_steps=5, **kw)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_starts_at_the_identity(arm):
    z = torch.randn(32, DIM)
    assert identity_start_deviation(_build(arm), z, [0, 1, 2, 3]) == 0.0


def test_operator_arms_differ_only_in_the_matrix_form():
    aff, ex = _build("aff"), _build("exp")
    ex.load_state_dict(aff.state_dict())              # identical parameters
    with torch.no_grad():
        for m in (aff, ex):
            m.policy[-1].bias.fill_(0.3)              # move every alpha off zero
    pid = torch.tensor([3])
    M = aff.generator(aff.coefficients(pid))
    assert torch.allclose(aff.operator_matrix(pid), torch.eye(DIM) + M, atol=1e-6)
    assert torch.allclose(ex.operator_matrix(pid), torch.matrix_exp(M), atol=1e-5)
    assert not torch.allclose(aff.operator_matrix(pid), ex.operator_matrix(pid), atol=1e-3)


def test_operator_default_is_the_exponential_and_bad_forms_fail():
    op = PerturbationOperator(pert_gene=_pert_gene(), dim=DIM, num_generators=2)
    assert op.matrix_form == "exp"
    with pytest.raises(ValueError):
        PerturbationOperator(pert_gene=_pert_gene(), dim=DIM, matrix_form="log")


@pytest.mark.parametrize("autonomous", [True, False])
def test_constant_field_moves_by_its_velocity_and_pays_its_squared_speed(autonomous):
    f = FieldTransition(_pert_gene(), DIM, autonomous=autonomous, hidden=16, n_layers=2, n_steps=10)
    b = torch.arange(DIM, dtype=torch.float32) / DIM
    with torch.no_grad():
        f.field.out_proj.bias.copy_(b)                # v(z, t, c) = b everywhere
    z = torch.randn(5, DIM)
    end, kinetic = f.integrate(z, torch.tensor([1]))
    assert torch.allclose(end, z + b, atol=1e-5)
    assert torch.allclose(kinetic, torch.full((5,), float(b.pow(2).sum())), atol=1e-5)
    stats = f.path_stats(z, torch.tensor([1]))
    assert stats["path_length"] == pytest.approx(float(b.norm()), rel=1e-5)


def test_autonomous_field_never_sees_time_and_tdep_does():
    seen = {}
    for arm in ("auto", "tdep"):
        f = _build(arm)
        times = []
        f.field.register_forward_hook(lambda mod, inp, out, times=times: times.append(float(inp[1][0])))
        f.integrate(torch.randn(3, DIM), torch.tensor([1]))
        seen[arm] = times
    assert seen["auto"] == [0.0] * 5
    assert seen["tdep"] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])


def test_batched_perturbations_match_separate_integration():
    f = _build("tdep")
    with torch.no_grad():
        for p in f.parameters():
            p.add_(0.05 * torch.randn_like(p))
    za, zb = torch.randn(4, DIM), torch.randn(3, DIM)
    rows = torch.tensor([1] * 4 + [3] * 3)
    joint, _ = f.integrate(torch.cat([za, zb]), rows)
    assert torch.allclose(joint[:4], f.pushforward(za, torch.tensor([1])), atol=1e-6)
    assert torch.allclose(joint[4:], f.pushforward(zb, torch.tensor([3])), atol=1e-6)


@pytest.mark.parametrize("arm", ["exp", "auto"])
def test_checkpoint_loads_into_the_sampling_bundle(tmp_path, arm):
    model = _build(arm)
    recipe = {"num_generators": 3, "gene_dim": 4, "cond_dim": 6, "compose": "additive",
              "hidden": 16, "n_layers": 2, "n_steps": 5}
    path = tmp_path / "transition.pt"
    torch.save({"model": model.state_dict(), "arm": arm, "recipe": recipe, "dim": DIM, "n_perts": len(NAMES),
                "pert_gene": _pert_gene(), "mean": torch.zeros(DIM), "std": torch.ones(DIM),
                "ctrl_pool": torch.randn(20, DIM), "latent_source": {"space_key": "test"}}, path)
    bundle = load_transition(path, n_steps=9)
    assert bundle["kind"] == "operator" and bundle["arm"] == arm
    assert bundle["n_steps"] == (9 if arm == "auto" else None)
    z = sample_perturbed_latents(bundle, 3, 7, generator=torch.Generator().manual_seed(0))
    assert z.shape == (7, DIM)


@pytest.mark.parametrize("arm", ["aff", "exp"])
def test_operator_returns_z_bit_for_bit_at_init_and_equals_Az_plus_b_after(arm):
    # Applied as z + (A - I) z: an untrained operator is exactly the identity in any arithmetic
    # (reduced-precision matmuls such as TF32 round A z even for A = I, but z @ 0 is exactly 0).
    op = _build(arm)
    z = torch.randn(16, DIM)
    assert torch.equal(op.pushforward(z, torch.tensor([2])), z)
    with torch.no_grad():
        op.policy[-1].bias.fill_(0.2)
        op.residual[-1].bias.fill_(0.1)
    pid = torch.tensor([2])
    b = op.residual_scale * op.residual(op.cond(pid.view(1)))
    assert torch.allclose(op.pushforward(z, pid), z @ op.operator_matrix(pid).T + b, atol=1e-5)
    assert torch.allclose(op.departure(op.generator(op.coefficients(pid))),
                          op.operator_matrix(pid) - torch.eye(DIM), atol=1e-6)


def test_stochastic_operator_applies_one_matrix_per_cell():
    op = PerturbationOperator(pert_gene=_pert_gene(), dim=DIM, num_generators=2, stochastic=True)
    z, pid = torch.randn(4, DIM), torch.tensor([1])
    torch.manual_seed(0)
    out = op.pushforward(z, pid)
    torch.manual_seed(0)
    A = torch.matrix_exp(op.generator(op.coefficients(pid, n=4)))          # the same draws, one A per cell
    assert torch.allclose(out, torch.bmm(A, z.unsqueeze(-1)).squeeze(-1), atol=1e-5)
    with torch.no_grad():
        op.log_sigma[-1].bias.fill_(-100.0)                                # no spread: alpha = 0 exactly
    assert torch.equal(op.pushforward(z, pid), z)


@pytest.mark.parametrize("arm", ["aff", "auto"])
def test_mean_shift_keeps_the_mean_displacement_and_drops_the_shape(arm):
    model = _build(arm)
    with torch.no_grad():                       # move the transition off its identity start
        for prm in model.parameters():
            prm.add_(0.3 * torch.randn_like(prm))
    pool = torch.randn(50, DIM) + 0.5
    shift = MeanShiftTransition(model, pool, chunk=7)     # chunks of 7 exercise the running sum
    pid = torch.tensor([3])
    full = model.pushforward(pool, pid)
    reduced = shift.pushforward(pool, pid)
    assert torch.allclose(reduced.mean(0), full.mean(0), atol=1e-5)          # same mean shift
    assert torch.allclose(reduced - pool, (reduced - pool)[:1].expand_as(pool))  # one vector for every cell
    assert not torch.allclose(full - pool, (full - pool)[:1].expand_as(pool), atol=1e-3)
    z = torch.randn(9, DIM)                       # any other cloud moves by that same vector
    assert torch.allclose(shift.pushforward(z, pid) - z, shift.mean_shift(pid).expand(9, DIM))


def test_shift_ablation_loads_and_draws_the_same_control_cells(tmp_path):
    model = _build("aff")
    recipe = {"num_generators": 3, "gene_dim": 4, "cond_dim": 6, "compose": "additive",
              "hidden": 16, "n_layers": 2, "n_steps": 5}
    path = tmp_path / "transition.pt"
    torch.save({"model": model.state_dict(), "arm": "aff", "recipe": recipe, "dim": DIM, "n_perts": len(NAMES),
                "pert_gene": _pert_gene(), "mean": torch.zeros(DIM), "std": torch.ones(DIM),
                "ctrl_pool": torch.randn(20, DIM), "latent_source": {"space_key": "test"}}, path)
    full, shift = load_transition(path), load_transition(path, ablate="shift")
    assert shift["ablate"] == "shift" and isinstance(shift["model"], MeanShiftTransition)
    # At the identity start the mean shift is zero, so both return the drawn control cells unchanged:
    # equal outputs mean the ablation consumed no random numbers and drew the same cells.
    a = sample_perturbed_latents(full, 3, 7, generator=torch.Generator().manual_seed(0))
    b = sample_perturbed_latents(shift, 3, 7, generator=torch.Generator().manual_seed(0))
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        load_transition(path, ablate="matrix")
