"""The four transitions of round 16, one interface: carry a control cloud of latents to a perturbed one.

Every transition model in the perturbation pipeline answers the same question: given a cloud of
control-cell latents and a perturbation ``p``, where does the cloud go? Earlier rounds compared two
answers that differed in several ways at once, the action operator ``A_p = exp(M_p)`` and the
flow-matching transport field. Round 16 builds four answers that differ one step at a time, so that
each step's contribution can be priced on its own:

``aff``
    An affine endpoint map ``z -> (I + M_p) z + b_p``. The matrix is emitted directly, with no
    exponential. ``M_p`` is a combination of a small learned basis, with coefficients read from the
    perturbation's embedding, exactly as in the round-3 operator.
``exp``
    The same map with the exponential, ``z -> exp(M_p) z + b_p``. This is round 3's operator plus a
    bias head. It is also the time-one map of the affine field ``dz/dt = M_p z + b'_p``, which is
    what makes it the bridge to the two field arms.
``auto``
    A nonlinear **autonomous** field, ``dz/dt = v(z, c)``, integrated from ``t = 0`` to ``t = 1``. It
    keeps what ``exp`` has, a velocity that does not change with time, and drops linearity.
    Autonomy is what makes running the field for time ``s`` and then for time ``t`` the same as
    running it for ``s + t``, so applying an intervention twice is well defined.
``tdep``
    The same network fed the actual transport time, ``dz/dt = v(z, t, c)``. This is the form the
    flow-matching transport uses, and it gives up the property above.

So ``exp - aff`` prices the exponential, ``auto - exp`` prices nonlinearity with the time-independent
form held fixed, and ``tdep - auto`` prices time dependence.

Three things are shared by construction so that only one thing changes per contrast:

- **The condition.** Every arm reads the perturbation through the same gene-set embedding
  :class:`~ssllab.generative.condition.GeneSetEmbedding`, by default additive over the target
  genes. A held-out pair is therefore embedded from its two genes in every arm, and how a pair is
  composed is not part of the comparison.
- **The identity start.** The operator's coefficient and bias heads are zero-initialized, and the
  field's output layer is zero-initialized, so at initialization every arm maps every latent to
  itself. Each arm has to earn every departure from "this perturbation does nothing".
- **The penalty.** The operators pay the squared Frobenius norm of ``M_p``. The fields pay the
  kinetic energy of the path, the time integral of the mean squared speed. For a linear field
  ``v = M z`` acting on standardized latents (zero mean, identity covariance), the mean squared
  speed is ``E ||M z||^2 = ||M||_F^2``, so the kinetic penalty is the Frobenius penalty generalized
  to nonlinear fields, and one weight serves all four arms.

The fields are integrated by forward Euler with a fixed number of steps, in training and in
evaluation. The operators need no integration: ``exp`` is computed exactly, and ``aff`` is not a
flow at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from ssllab.generative.condition import GeneSetEmbedding
from ssllab.generative.flow import VelocityMLP
from ssllab.generative.operator_perturb import PerturbationOperator

ARMS = ("aff", "exp", "auto", "tdep")
OPERATOR_ARMS = {"aff": "direct", "exp": "exp"}     # arm -> PerturbationOperator.matrix_form
FIELD_ARMS = {"auto": True, "tdep": False}          # arm -> autonomous


class FieldTransition(nn.Module):
    """A conditional velocity field integrated from ``t = 0`` to ``t = 1``, as a transition.

    Args:
        pert_gene: ``(n_perts, n_genes)`` multi-hot matrix of each perturbation's target genes.
        dim: the latent width D.
        autonomous: if True the field never sees time: its time input is held at 0 at every step,
            so the velocity depends on the state and the perturbation alone. If False the field is
            fed the current transport time.
        hidden, n_layers: the width and depth of the velocity network. The network is the same
            :class:`~ssllab.generative.flow.VelocityMLP` the flow-matching transport uses, so the
            two field arms and the reference flow share an architecture and a parameter count.
        gene_dim, cond_dim, compose: the gene-set condition, as in every other transition.
        n_steps: forward-Euler steps from ``t = 0`` to ``t = 1``.

    No condition dropout and no guidance: those belong to flow matching's classifier-free guidance,
    and this field is trained by matching distributions, with the condition always present.
    """

    def __init__(
        self,
        pert_gene: Tensor,
        dim: int,
        autonomous: bool,
        hidden: int = 256,
        n_layers: int = 4,
        gene_dim: int = 64,
        cond_dim: int = 128,
        compose: str = "additive",
        n_steps: int = 20,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.autonomous = autonomous
        self.n_steps = n_steps
        self.cond = GeneSetEmbedding(pert_gene, gene_dim=gene_dim, out_dim=cond_dim, compose=compose)
        self.field = VelocityMLP(data_dim=dim, hidden=hidden, n_layers=n_layers, cond_dim=cond_dim)
        # The identity start: a zero output layer gives v = 0 everywhere, so the integrated map is
        # the identity until training moves it.
        nn.init.zeros_(self.field.out_proj.weight)
        nn.init.zeros_(self.field.out_proj.bias)

    def integrate(self, z: Tensor, pert_id: Tensor, n_steps: int | None = None) -> tuple[Tensor, Tensor]:
        """Carry ``z`` ``(n, D)`` to ``t = 1``. Returns the end points and each cell's kinetic energy.

        ``pert_id`` is one perturbation for the whole cloud (shape ``(1,)``) or one per row (``(n,)``),
        which lets a training step integrate several perturbations' clouds as one batch.
        The kinetic energy of a path is ``sum_k dt * ||v_k||^2``, the Euler estimate of the time
        integral of the squared speed.
        """
        n = z.shape[0]
        pid = pert_id.reshape(-1)
        if pid.numel() == 1:
            pid = pid.expand(n)
        c = self.cond(pid)
        steps = n_steps or self.n_steps
        dt = 1.0 / steps
        kinetic = torch.zeros(n, device=z.device, dtype=z.dtype)
        for k in range(steps):
            t = torch.full((n,), 0.0 if self.autonomous else k * dt, device=z.device)
            v = self.field(z, t, c)
            kinetic = kinetic + dt * (v ** 2).sum(-1)
            z = z + dt * v
        return z, kinetic

    def pushforward(self, z_ctrl: Tensor, pert_id: Tensor) -> Tensor:
        """The same contract as the operators: control latents in, predicted perturbed latents out."""
        return self.integrate(z_ctrl, pert_id)[0]

    @torch.no_grad()
    def path_stats(self, z: Tensor, pert_id: Tensor) -> dict[str, float]:
        """Mean kinetic energy and mean path length of the cloud's paths, for describing geometry.

        Path length is ``sum_k dt * ||v_k||``, the distance a cell travels along its path; the straight
        line from start to end is never longer, and the two are equal when the path does not bend.
        """
        n = z.shape[0]
        pid = pert_id.reshape(-1).expand(n) if pert_id.numel() == 1 else pert_id
        c = self.cond(pid)
        dt = 1.0 / self.n_steps
        kinetic = torch.zeros(n, device=z.device)
        length = torch.zeros(n, device=z.device)
        start = z
        for k in range(self.n_steps):
            t = torch.full((n,), 0.0 if self.autonomous else k * dt, device=z.device)
            v = self.field(z, t, c)
            kinetic += dt * (v ** 2).sum(-1)
            length += dt * v.norm(dim=-1)
            z = z + dt * v
        return {"kinetic": float(kinetic.mean()), "path_length": float(length.mean()),
                "displacement": float((z - start).norm(dim=-1).mean())}


def build_transition(arm: str, pert_gene: Tensor, dim: int, *, num_generators: int = 16, gene_dim: int = 64,
                     cond_dim: int = 128, compose: str = "additive", hidden: int = 256, n_layers: int = 4,
                     n_steps: int = 20) -> nn.Module:
    """Build one of the four round-16 arms, untrained, at its identity start.

    The two operator arms are :class:`~ssllab.generative.operator_perturb.PerturbationOperator` with
    a bias head (``residual_scale=1.0``, so the residual is a plain per-perturbation bias ``b_p``)
    and the arm's matrix form. Its policy network keeps that class's default width of 256.
    """
    if arm in OPERATOR_ARMS:
        return PerturbationOperator(pert_gene=pert_gene, dim=dim, num_generators=num_generators,
                                    gene_dim=gene_dim, cond_dim=cond_dim, compose=compose,
                                    residual_scale=1.0, matrix_form=OPERATOR_ARMS[arm])
    if arm in FIELD_ARMS:
        return FieldTransition(pert_gene=pert_gene, dim=dim, autonomous=FIELD_ARMS[arm], hidden=hidden,
                               n_layers=n_layers, gene_dim=gene_dim, cond_dim=cond_dim, compose=compose,
                               n_steps=n_steps)
    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


@torch.no_grad()
def identity_start_deviation(model: nn.Module, z: Tensor, pert_ids: list[int]) -> float:
    """Largest absolute change an untrained transition makes to ``z`` over the given perturbations.

    Round 16's gate (a) requires this to be below 1e-6 at initialization for every arm.
    """
    worst = 0.0
    for p in pert_ids:
        out = model.pushforward(z, torch.tensor([int(p)], device=z.device))
        worst = max(worst, float((out - z).abs().max()))
    return worst


ABLATIONS = ("shift",)


class MeanShiftTransition(nn.Module):
    """A trained transition reduced to its mean shift: every control latent moves by the same vector.

    Any transition moves a control cloud ``z`` to ``T_p(z)``. Write its displacement
    ``delta_p(z) = T_p(z) - z`` as a mean part and a shape part,

        ``delta_p(z) = m_p + (delta_p(z) - m_p)``,   with   ``m_p = E[delta_p(z)]``

    over the control pool. The mean part translates the cloud; the shape part is everything else, for an
    affine operator ``(A_p - I)(z - mu)`` with ``mu`` the control mean, which stretches, rotates and shears
    the cloud about its center. This wrapper keeps only the translation: ``z -> z + m_p``. Scoring it
    beside the full transition prices the shape part. If the two score the same on an endpoint, the
    learned matrix (or the field's nonlinearity) does no measurable work on that endpoint beyond fixing
    the mean shift, and the transition is, for that endpoint, a learned per-perturbation translation.

    ``m_p`` is computed once per perturbation over the whole control pool the transition was trained
    from, so it does not depend on which control cells a prediction happens to draw, and computing it
    consumes no random numbers: a prediction through this wrapper draws exactly the same control cells
    as the same prediction through the full transition, which makes the two a paired comparison.
    """

    def __init__(self, model: nn.Module, ctrl_pool: Tensor, chunk: int = 4096):
        super().__init__()
        self.model = model
        self.register_buffer("ctrl_pool", ctrl_pool, persistent=False)
        self.chunk = chunk
        self._shift: dict[int, Tensor] = {}

    @torch.no_grad()
    def mean_shift(self, pert_id: Tensor) -> Tensor:
        """``m_p``, the transition's mean displacement of the control pool, ``(D,)``."""
        key = int(pert_id.reshape(-1)[0])
        if key not in self._shift:
            total = torch.zeros(self.ctrl_pool.shape[1], device=self.ctrl_pool.device, dtype=self.ctrl_pool.dtype)
            for z in self.ctrl_pool.split(self.chunk):
                total += (self.model.pushforward(z, pert_id) - z).sum(0)
            self._shift[key] = total / len(self.ctrl_pool)
        return self._shift[key]

    def pushforward(self, z_ctrl: Tensor, pert_id: Tensor) -> Tensor:
        return z_ctrl + self.mean_shift(pert_id)


def ablate_transition(model: nn.Module, ablate: str | None, ctrl_pool: Tensor) -> nn.Module:
    """Return ``model`` unchanged (``ablate=None``) or reduced as named; see :data:`ABLATIONS`."""
    if ablate is None:
        return model
    if ablate == "shift":
        return MeanShiftTransition(model, ctrl_pool).eval()
    raise ValueError(f"unknown ablation {ablate!r}; expected one of {ABLATIONS}")
