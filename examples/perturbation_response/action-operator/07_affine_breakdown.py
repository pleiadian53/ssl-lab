"""Where does the affine assumption break? Two training-free measures per perturbation (round 16, secondary 9).

Round 5 found that, in the frozen JEPA encoder's coordinates, the map from the control population to a
perturbed population is close to affine: a nonlinear map explains only about 1.5% more of the response than
the best affine map. That is a statement about the typical perturbation. This script asks the question
perturbation by perturbation, so that if a nonlinear transition helps anywhere in round 16, the gain can be
set against where the affine assumption measurably fails. Nothing is trained; both measures are computed
from the data, in the same 20-component subspace round 5's probe uses.

**Affine residual.** Fit the Gaussian optimal-transport map from the control cloud to the perturbed cloud on
40% of each. That map is affine, and it is the affine map that matches the two clouds' means and
covariances. Carry the remaining control cells through it and measure the energy distance to the remaining
perturbed cells. Some distance is left even when the truth is exactly affine, because the map is estimated
from a few hundred cells. So the same procedure is run on a synthetic perturbed cloud that *is* an exact
affine image of the control cloud, of the same size (round 5's floor), and subtracted:

    affine_residual = E(real) − E(synthetic affine)

Positive means the perturbed population is not an affine image of the control population, by more than
the estimation itself explains. ``affine_residual_frac`` divides it by the response size (below), which puts
strong and weak responders on one scale.

**Added multimodality.** Fit Gaussian mixtures with one and with two full-covariance components to the
perturbed cloud's 5 leading components and take the gain in BIC from the second component (positive means
two components describe the cloud better, after the penalty for their extra parameters). The control
population is not a single Gaussian either, so the same gain on a control cloud of the same size is
subtracted:

    added_multimodality = BIC gain(perturbed) − BIC gain(size-matched control)

Positive means the perturbation created structure the control population does not have, such as a
subpopulation of responders beside non-responders. No deterministic invertible map can create that, which is
what a stochastic transition would be for. ``added_multimodality_per_cell`` divides by the cloud size, since
BIC gains grow with the number of cells.

**Response size.** ``effect_size = E_id − E_floor``: the energy distance between the held-out control and
perturbed cells, minus the distance between two halves of the perturbed cells, which is what sampling alone
produces. It is how far the perturbation moves the cloud beyond noise, in the same units as the residual.

Every measure is averaged over ``--seeds`` random splits. Held-out pairs are included; their cells are used
only to describe, never to predict anything.

Usage
-----
    python examples/perturbation_response/action-operator/07_affine_breakdown.py --encoder-name jepa \\
        --encoder output/norman_stage_a/checkpoints/encoder.pt
    python examples/perturbation_response/action-operator/07_affine_breakdown.py --encoder-name v2p \\
        --latents output/geneformer_full/stores_p256/V2-104M_cell
    # smoke: three perturbations per stratum, one seed, small clouds
    python .../07_affine_breakdown.py --encoder-name jepa --encoder <ckpt> --smoke

Output
------
    output/<experiment>/reports/affine_breakdown_<encoder-name>.json
        per_pert[<perturbation>] = {affine_residual, added_multimodality, effect_size, ...}, read by
        06_score_round16.py; and per-stratum summaries.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import load_cache  # noqa: E402
from ssllab.experiment import experiment  # noqa: E402
from ssllab.utils import get_device, set_seed  # noqa: E402

_spec = importlib.util.spec_from_file_location("koopman_probe", _HERE.parent / "co-adaptation/01_koopman_linearity_probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)     # round 5's probe: its subspace, Gaussian-OT map, energy and affine null

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-perturbation affine residual and added multimodality.")
    p.add_argument("--encoder-name", type=str, required=True, help="names the report: affine_breakdown_<name>.json")
    p.add_argument("--encoder", type=str, default=None, help="a frozen encoder checkpoint")
    p.add_argument("--latents", type=str, default=None, help="or a precomputed embedding store")
    p.add_argument("--experiment", type=str, default="norman_r16_affine_breakdown")
    p.add_argument("--output-root", type=str, default="output")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--artifact", type=str, default="norman2019")
    # the subspace: round 5's probe settings, so the same seed gives the same 20 components
    p.add_argument("--split", type=str, default="combo", choices=["combo", "cells"])
    p.add_argument("--pca-dim", type=int, default=20)
    p.add_argument("--min-cells", type=int, default=150)
    p.add_argument("--max-cells-per-pert", type=int, default=1000)
    p.add_argument("--control-pool-size", type=int, default=3000)
    p.add_argument("--pca-per-pert", type=int, default=200)
    p.add_argument("--strata", type=str, nargs="+", default=list(probe.STRATA), choices=list(probe.STRATA))
    p.add_argument("--limit-perts", type=int, default=None)
    # the measures
    p.add_argument("--fit-frac", type=float, default=0.4, help="share of each cloud used to fit the affine map")
    p.add_argument("--n-eval", type=int, default=512, help="cap on the held-out control cells carried by the map")
    p.add_argument("--gmm-dims", type=int, default=5, help="leading components the mixtures are fit on")
    p.add_argument("--gmm-n-init", type=int, default=3)
    p.add_argument("--seeds", type=int, default=3, help="random splits averaged per perturbation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke", action="store_true",
                   help="three perturbations per stratum, one seed, small clouds, one mixture start")
    args = p.parse_args()
    if (args.encoder is None) == (args.latents is None):
        p.error("give exactly one of --encoder or --latents")
    if args.smoke:
        args.limit_perts, args.seeds, args.control_pool_size, args.max_cells_per_pert, args.gmm_n_init = 3, 1, 600, 300, 1
    return args


@torch.no_grad()
def affine_energy(ctrl: torch.Tensor, pert: torch.Tensor, fit_frac: float, n_eval: int, gen: torch.Generator) -> dict:
    """Fit the Gaussian-OT affine map on a share of each cloud; score it on the rest."""
    pc, pp = torch.randperm(len(ctrl), generator=gen), torch.randperm(len(pert), generator=gen)
    nc, npf = max(2, int(fit_frac * len(ctrl))), max(2, int(fit_frac * len(pert)))
    ctrl_fit, ctrl_ev = ctrl[pc[:nc]], ctrl[pc[nc:]]
    pert_fit, pert_ev = pert[pp[:npf]], pert[pp[npf:]]
    if len(ctrl_ev) > n_eval:
        ctrl_ev = ctrl_ev[torch.randperm(len(ctrl_ev), generator=gen)[:n_eval]]
    A, b = probe.bures_affine(ctrl_fit, pert_fit)
    return {"E_affine": float(probe.energy_u(ctrl_ev @ A.T + b, pert_ev)),
            "E_id": float(probe.energy_u(ctrl_ev, pert_ev)),
            "E_floor": probe._floor(pert_ev, gen)}


def bic_gain(X: np.ndarray, n_init: int, seed: int) -> float:
    """BIC(one component) − BIC(two components), full covariance; positive favors two components."""
    bic = [GaussianMixture(c, covariance_type="full", n_init=n_init, random_state=seed, reg_covar=1e-6).fit(X).bic(X)
           for c in (1, 2)]
    return float(bic[0] - bic[1])


def breakdown(ctrl: torch.Tensor, pert: torch.Tensor, args, gen: torch.Generator, seed: int) -> dict:
    real = affine_energy(ctrl, pert, args.fit_frac, args.n_eval, gen)
    synthetic = probe.make_affine_null(ctrl, pert, gen)           # an exact affine image of the control cloud
    null = affine_energy(ctrl, synthetic, args.fit_frac, args.n_eval, gen)
    d = args.gmm_dims
    ctrl_matched = ctrl[torch.randint(len(ctrl), (len(pert),), generator=gen)]
    g_pert = bic_gain(pert[:, :d].double().numpy(), args.gmm_n_init, seed)
    g_ctrl = bic_gain(ctrl_matched[:, :d].double().numpy(), args.gmm_n_init, seed)
    effect = real["E_id"] - real["E_floor"]
    residual = real["E_affine"] - null["E_affine"]
    return {"affine_residual": residual, "effect_size": effect,
            "affine_residual_frac": residual / effect if effect > 0.05 * max(abs(real["E_id"]), 1e-8) else None,
            "added_multimodality": g_pert - g_ctrl, "added_multimodality_per_cell": (g_pert - g_ctrl) / len(pert),
            "E_affine_real": real["E_affine"], "E_affine_null": null["E_affine"], "E_id": real["E_id"],
            "E_floor": real["E_floor"], "bic_gain_pert": g_pert, "bic_gain_ctrl": g_ctrl}


def _mean(rows: list[dict], key: str):
    v = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(v)) if v else None


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    t0 = time.time()
    exp = experiment(args.experiment, args.output_root).ensure()
    cache = load_cache(Path(args.data_dir) / args.artifact)
    encode, source_info = probe.make_encoder(args, cache, device)
    logger.info("%s: latents %s", args.encoder_name, source_info["describe"])
    rng = np.random.default_rng(args.seed)                        # as the probe, so the subspace is the same
    sub = probe.build_subspace(encode, cache, args, rng)
    Z_ctrl = sub["Z_ctrl"].cpu()

    per_pert: dict[str, dict] = {}
    for s in sub["active_strata"]:
        for pid, name in sub["perts_by_stratum"][s]:
            cloud = sub["clouds_k"][pid].cpu()
            rows = []
            for si in range(args.seeds):
                seed = 1000 * args.seed + 97 * si + pid
                rows.append(breakdown(Z_ctrl, cloud, args, torch.Generator().manual_seed(seed), seed))
            per_pert[name] = {"stratum": s, "n_cells": int(len(cloud)), **{k: _mean(rows, k) for k in rows[0]}}
        logger.info("stratum %-15s %d perturbations", s, len(sub["perts_by_stratum"][s]))

    summary = {}
    for s in sub["active_strata"] + ["all"]:
        recs = [r for r in per_pert.values() if s == "all" or r["stratum"] == s]
        out = {"n": len(recs)}
        for m in ("affine_residual", "affine_residual_frac", "added_multimodality", "added_multimodality_per_cell"):
            v = np.array([r[m] for r in recs if r[m] is not None], float)
            e = np.array([r["effect_size"] for r in recs if r[m] is not None], float)
            out[m] = {"median": float(np.median(v)) if v.size else None,
                      "share_positive": float(np.mean(v > 0)) if v.size else None,
                      "spearman_with_effect_size": float(spearmanr(v, e)[0]) if v.size > 2 else None}
        summary[s] = out
    a = summary["all"]
    logger.info("all %d: affine residual median %.4f (positive %.0f%%, Spearman with effect %+.2f); "
                "added multimodality median %.1f (positive %.0f%%, Spearman with effect %+.2f)", a["n"],
                a["affine_residual"]["median"], 100 * a["affine_residual"]["share_positive"],
                a["affine_residual"]["spearman_with_effect_size"], a["added_multimodality"]["median"],
                100 * a["added_multimodality"]["share_positive"], a["added_multimodality"]["spearman_with_effect_size"])

    exp.write_report(f"affine_breakdown_{args.encoder_name}", {
        "encoder_name": args.encoder_name, "config": vars(args),
        **{k: v for k, v in source_info.items() if k != "describe"},
        "pca_dim": sub["k"], "pca_retained_variance": sub["explained"], "n_control": int(len(Z_ctrl)),
        "summary": summary, "per_pert": per_pert, "seconds": time.time() - t0,
    })
    logger.info("wrote %s", exp.reports / f"affine_breakdown_{args.encoder_name}.json")


if __name__ == "__main__":
    main()
