"""Round 16 Stage B: train one of four transitions on the same latents, under one objective.

Four ways to carry a cloud of control-cell latents onto the cloud of cells that received a
perturbation, each differing from the next in one respect (:mod:`ssllab.generative.transition`):

    aff    z -> (I + M_p) z + b_p          an affine endpoint map, the matrix emitted directly
    exp    z -> exp(M_p) z + b_p           the same with the exponential (round 3's operator + bias)
    auto   dz/dt = v(z, c), t from 0 to 1  a nonlinear field that does not depend on time
    tdep   dz/dt = v(z, t, c)              the same network, fed the transport time

All four are trained the same way, so a difference between two arms belongs to the one thing that
differs between them and not to the training objective. Each step draws a few perturbations; for
each it carries a cloud of control latents through the arm and scores the result against a cloud
of the perturbation's real cells with the energy distance, which needs no pairing between the two
clouds (sequencing destroys the cell, so no cell is observed both before and after). A small
penalty prices the size of the motion: the squared Frobenius norm of ``M_p`` for the operators and
the kinetic energy of the path for the fields, which agree for a linear field on standardized
latents. The protocol that fixes these settings is the docstring of ``06_score_round16.py``.

The latents come from a frozen encoder checkpoint (``--encoder``) or from a precomputed embedding
store (``--latents``), through the same loading path as ``04_train_cond_flow.py``, and are
standardized with the training cells' mean and standard deviation, as every Stage B is.

Usage
-----
    # one arm on the frozen JEPA encoder
    python examples/perturbation_response/action-operator/05_train_transition.py --arm auto \\
        --experiment norman_r16_auto_jepa_s0 --encoder output/norman_stage_a/checkpoints/encoder.pt --seed 0

    # one arm on a precomputed store (Geneformer V2, projected to 256)
    python examples/perturbation_response/action-operator/05_train_transition.py --arm exp \\
        --experiment norman_r16_exp_v2p_s0 --latents output/geneformer_full/stores_p256/V2-104M_cell --seed 0

    # smoke
    python examples/perturbation_response/action-operator/05_train_transition.py --arm tdep \\
        --experiment smoke_r16 --encoder output/norman_stage_a/checkpoints/encoder.pt \\
        --limit 3000 --epochs 2 --steps-per-epoch 5

Output
------
    output/<experiment>/checkpoints/transition.pt        the trained arm, its recipe and latent stats
    output/<experiment>/reports/stage_b_transition.json  recipe, per-epoch history, identity-start
                                                         check, geometry of the learned motions, and
                                                         the held-out latent energy distance
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SRC = Path(__file__).resolve().parents[3] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.checkpoint import load_jepa
from ssllab.data.perturbseq import get_perturbseq_dataloaders
from ssllab.embeddings import PrecomputedSource, file_md5, jepa_space_key
from ssllab.experiment import experiment
from ssllab.generative.condition import build_pert_gene_matrix
from ssllab.generative.operator_perturb import energy_distance
from ssllab.generative.transition import ARMS, FIELD_ARMS, build_transition, identity_start_deviation
from ssllab.utils import get_device, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

IDENTITY_TOL = 1e-6     # gate (a) of round 16


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train one round-16 transition arm on cell latents.")
    p.add_argument("--arm", type=str, required=True, choices=list(ARMS))
    p.add_argument("--experiment", type=str, required=True)
    p.add_argument("--output-root", type=str, default="output")
    p.add_argument("--encoder", type=str, default=None, help="a frozen encoder checkpoint (encoder.pt)")
    p.add_argument("--latents", type=str, default=None,
                   help="read cell vectors from this embedding store instead of running an encoder")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--artifact", type=str, default="norman2019")
    p.add_argument("--split", type=str, default="combo", choices=["combo", "cells"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps-per-epoch", type=int, default=100)
    p.add_argument("--perts-per-step", type=int, default=8, help="perturbations sampled per optimizer step")
    p.add_argument("--cloud-size", type=int, default=128, help="cells per cloud, control and real")
    p.add_argument("--min-cells", type=int, default=20, help="skip perturbations with fewer training cells")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty-weight", type=float, default=1e-4,
                   help="weight of ||M_p||_F^2 (operators) or the path's kinetic energy (fields)")
    p.add_argument("--num-generators", type=int, default=16, help="operators: size of the learned basis")
    p.add_argument("--cond-dim", type=int, default=128)
    p.add_argument("--gene-dim", type=int, default=64)
    p.add_argument("--compose", type=str, default="additive", choices=["additive", "deepsets"])
    p.add_argument("--hidden", type=int, default=256, help="fields: velocity network width")
    p.add_argument("--n-layers", type=int, default=4, help="fields: velocity network residual blocks")
    p.add_argument("--n-steps", type=int, default=20, help="fields: forward-Euler steps from t=0 to t=1")
    p.add_argument("--limit", type=int, default=None, help="cap the number of cells (smoke only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    if (args.encoder is None) == (args.latents is None):
        p.error("give exactly one of --encoder or --latents")
    return args


@torch.no_grad()
def precompute_latents(jepa, loader, device, source=None):
    """Every training cell once, frozen encoder or store lookup -> aligned (Z, pert_id, is_control)."""
    Z, P, C = [], [], []
    for b in loader:
        Z.append(source.encode(b["row"]) if source is not None else jepa.embed(b["tokens"].to(device)).cpu())
        P.append(b["pert_id"])
        C.append(b["is_control"])
    return torch.cat(Z), torch.cat(P), torch.cat(C)


def step_loss(model, arm: str, perts, by_pert, ctrl_pool, cloud_size: int, weight: float, device,
              gen: torch.Generator):
    """Mean over the drawn perturbations of (energy distance + weight * penalty), and its two parts.

    The clouds are drawn from ``gen`` alone, which no model touches, so every arm trained with the
    same seed sees the identical sequence of perturbations and cells.
    """
    reals, ctrls, pids = [], [], []
    for p in perts:
        real = by_pert[int(p)]
        m = min(cloud_size, len(real))
        reals.append(real[torch.randint(len(real), (m,), device=device, generator=gen)])
        ctrls.append(ctrl_pool[torch.randint(len(ctrl_pool), (m,), device=device, generator=gen)])
        pids.append(int(p))
    energy = torch.zeros((), device=device)
    penalty = torch.zeros((), device=device)
    if arm in FIELD_ARMS:
        # All clouds of the step integrate as one batch, each row with its own perturbation.
        sizes = [len(c) for c in ctrls]
        row_pid = torch.cat([torch.full((m,), p, dtype=torch.long, device=device) for m, p in zip(sizes, pids)])
        z_end, kinetic = model.integrate(torch.cat(ctrls), row_pid)
        for pred, real, kin in zip(z_end.split(sizes), reals, kinetic.split(sizes)):
            energy = energy + energy_distance(pred, real)
            penalty = penalty + kin.mean()
    else:
        for ctrl, real, p in zip(ctrls, reals, pids):
            pid = torch.tensor([p], device=device)
            energy = energy + energy_distance(model.pushforward(ctrl, pid), real)
            penalty = penalty + model.action_energy(pid)
    n = len(pids)
    return (energy + weight * penalty) / n, energy.item() / n, penalty.item() / n


@torch.no_grad()
def geometry(model, arm: str, trainable, ctrl_pool, dim: int, device, cloud: int = 256, seed: int = 0) -> dict:
    """How large the learned motions are, per perturbation, summarized by the median (secondary 5)."""
    g = torch.Generator().manual_seed(seed)
    z = ctrl_pool[torch.randint(len(ctrl_pool), (min(cloud, len(ctrl_pool)),), generator=g).to(device)]
    rows = []
    for p in trainable:
        pid = torch.tensor([int(p)], device=device)
        if arm in FIELD_ARMS:
            rows.append(model.path_stats(z, pid))
        else:
            M = model.generator(model.coefficients(pid))
            A = model.matrix(M)
            rows.append({"M_fro": float(M.norm()), "A_minus_I_fro": float((A - torch.eye(dim, device=device)).norm()),
                         "displacement": float((model.pushforward(z, pid) - z).norm(dim=-1).mean())})
    return {f"median_{k}": float(np.median([r[k] for r in rows])) for k in rows[0]}


@torch.no_grad()
def heldout_latent_energy(model, test_loader, jepa, source, mean, std, ctrl_pool, pert_names, device,
                          n_ctrl: int = 200, max_real: int = 500, min_cells: int = 20, seed: int = 0) -> dict:
    """Energy distance in latent space between each held-out perturbation's carried control cloud and its
    real held-out cells (secondary 7). Descriptive only: no decoder is involved.

    The control cloud is ``n_ctrl`` training control latents drawn with a fixed seed; the real cloud is
    the perturbation's held-out cells, at most ``max_real`` of them, in their stored order.
    """
    Z, P, C = precompute_latents(jepa, test_loader, device, source)
    Zn = ((Z - mean) / std).to(device)
    pid_np, ctrl_np = P.numpy(), C.numpy().astype(bool)
    g = torch.Generator().manual_seed(seed)
    z0 = ctrl_pool[torch.randint(len(ctrl_pool), (n_ctrl,), generator=g).to(device)]
    out = {}
    for p in np.unique(pid_np[~ctrl_np]):
        idx = np.where((pid_np == p) & ~ctrl_np)[0]
        if len(idx) < min_cells:
            continue
        pred = model.pushforward(z0, torch.tensor([int(p)], device=device))
        out[str(pert_names[p])] = float(energy_distance(pred, Zn[idx[:max_real]]))
    return {"per_pert": out, "mean": float(np.mean(list(out.values()))) if out else float("nan"),
            "n_perts": len(out), "n_ctrl": n_ctrl, "max_real": max_real}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    exp = experiment(args.experiment, args.output_root).ensure()
    t0 = time.time()

    jepa, source = None, None
    if args.encoder:
        jepa = load_jepa(args.encoder, device)
    train_loader, _, test_loader = get_perturbseq_dataloaders(
        batch_size=256, data_dir=args.data_dir, artifact=args.artifact,
        split=args.split, limit=args.limit, seed=0,
    )
    if args.latents:
        source = PrecomputedSource.open(args.latents, train_loader.meta["fingerprint"])
        identity = source.identity()
        dim = source.dim
        logger.info("latents from store %s (%s, width %d)", args.latents, identity.get("source"), dim)
    else:
        identity = {"kind": "jepa", "encoder": str(args.encoder), "encoder_md5": file_md5(args.encoder),
                    "width": jepa.cfg.embed_dim, "space_key": jepa_space_key(jepa)}
        dim = jepa.cfg.embed_dim
    pert_names = train_loader.meta["pert_names"]
    n_perts = len(pert_names)

    # 1. Latents, standardized with the training cells' statistics, as every Stage B.
    Z, pert_id, is_control = precompute_latents(jepa, train_loader, device, source)
    mean, std = Z.mean(0), Z.std(0) + 1e-6
    Zn = (Z - mean) / std
    ctrl_pool = Zn[is_control.bool()].to(device)
    if len(ctrl_pool) == 0:
        raise RuntimeError("no control cells in the training set; increase --limit")

    # 2. The training unit is a perturbation with enough cells to estimate its cloud.
    by_pert: dict[int, torch.Tensor] = {}
    pid_np, ctrl_np = pert_id.numpy(), is_control.numpy().astype(bool)
    for p in np.unique(pid_np):
        if pert_names[p] == "control":
            continue
        idx = np.where((pid_np == p) & ~ctrl_np)[0]
        if len(idx) >= args.min_cells:
            by_pert[int(p)] = Zn[idx].to(device)
    trainable = sorted(by_pert)
    if not trainable:
        raise RuntimeError("no perturbation has enough training cells to form a cloud")
    logger.info("arm %s: %d training latents (width %d), %d controls, %d trainable perturbations",
                args.arm, len(Zn), dim, len(ctrl_pool), len(trainable))

    # 3. The arm, at its identity start (gate a).
    pert_gene, gene_vocab = build_pert_gene_matrix(pert_names)
    model = build_transition(args.arm, pert_gene, dim, num_generators=args.num_generators, gene_dim=args.gene_dim,
                             cond_dim=args.cond_dim, compose=args.compose, hidden=args.hidden,
                             n_layers=args.n_layers, n_steps=args.n_steps).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    probe = ctrl_pool[: min(256, len(ctrl_pool))]
    dev0 = identity_start_deviation(model, probe, trainable[:8])
    if dev0 > IDENTITY_TOL:
        raise SystemExit(f"identity start violated: an untrained {args.arm} moves a latent by {dev0:.3g}")
    logger.info("%s: %d parameters, %d target genes; identity start holds (max change %.1e)",
                args.arm, n_params, len(gene_vocab), dev0)

    # 4. Train: energy distance between the carried control cloud and the real cloud, plus the penalty.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)                              # which perturbations each step
    cloud_gen = torch.Generator(device=device).manual_seed(args.seed)    # which cells in each cloud
    history = {"loss": [], "energy": [], "penalty": [], "grad_norm_median": [], "grad_norm_max": []}
    for epoch in range(args.epochs):
        model.train()
        tot, en, pen, norms = [], [], [], []
        for _ in range(args.steps_per_epoch):
            perts = rng.choice(trainable, size=min(args.perts_per_step, len(trainable)), replace=False)
            loss, e, q = step_loss(model, args.arm, perts, by_pert, ctrl_pool, args.cloud_size,
                                   args.penalty_weight, device, cloud_gen)
            opt.zero_grad()
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)))
            opt.step()
            tot.append(loss.item()); en.append(e); pen.append(q)
        history["loss"].append(float(np.mean(tot)))
        history["energy"].append(float(np.mean(en)))
        history["penalty"].append(float(np.mean(pen)))
        history["grad_norm_median"].append(float(np.median(norms)))
        history["grad_norm_max"].append(float(np.max(norms)))
        logger.info("epoch %d/%d  loss %.4f  energy %.4f  penalty %.3f  grad norm median %.3g",
                    epoch + 1, args.epochs, history["loss"][-1], history["energy"][-1],
                    history["penalty"][-1], history["grad_norm_median"][-1])

    model.eval()
    geo = geometry(model, args.arm, trainable, ctrl_pool, dim, device)
    heldout = heldout_latent_energy(model, test_loader, jepa, source, mean, std, ctrl_pool, pert_names, device)
    loss = np.array(history["loss"])
    diverged = bool(len(loss) and np.max(loss) > 2.0 * loss[0])
    recipe = {"arm": args.arm, "split": args.split, "epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch,
              "perts_per_step": args.perts_per_step, "cloud_size": args.cloud_size, "min_cells": args.min_cells,
              "lr": args.lr, "grad_clip": args.grad_clip, "penalty_weight": args.penalty_weight,
              "num_generators": args.num_generators, "cond_dim": args.cond_dim, "gene_dim": args.gene_dim,
              "compose": args.compose, "hidden": args.hidden, "n_layers": args.n_layers, "n_steps": args.n_steps,
              "limit": args.limit, "seed": args.seed}

    out = exp.checkpoints / "transition.pt"
    torch.save({
        "model": model.state_dict(), "arm": args.arm, "recipe": recipe,
        "dim": dim, "n_perts": n_perts, "pert_gene": pert_gene,
        "mean": mean, "std": std, "ctrl_pool": ctrl_pool.cpu(),
        "latent_source": identity,     # the latent space; a decoder paired with this arm must share it
    }, out)
    exp.write_report("stage_b_transition", {
        "arm": args.arm, "recipe": recipe, "n_parameters": n_params, "latent_source": identity,
        "identity_start_max_change": dev0, "train_cells": len(Zn), "n_controls": int(is_control.sum()),
        "n_trainable_perts": len(trainable), "history": history, "final_loss": history["loss"][-1],
        "max_loss_over_first": float(np.max(loss) / loss[0]), "diverged": diverged,
        "geometry": geo, "heldout_latent_energy": heldout, "seconds": time.time() - t0,
    })
    logger.info("geometry: %s", ", ".join(f"{k} {v:.3f}" for k, v in geo.items()))
    logger.info("held-out latent energy distance: mean %.4f over %d perturbations", heldout["mean"], heldout["n_perts"])
    logger.info("saved %s -> %s (%.0f s)%s", args.arm, out, time.time() - t0, "  DIVERGED" if diverged else "")


if __name__ == "__main__":
    main()
