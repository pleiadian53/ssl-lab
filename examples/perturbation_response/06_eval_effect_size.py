"""Eval — does the method recover effect size?

The benchmark that decides everything (Part 4 of the tutorial / Part 5 of the
design-space series): for each perturbation, generate a predicted response, and
correlate its differential expression Δ = mean(perturbed) − mean(control) against
the true Δ on the perturbation's top-DE genes (Pearson r). A model with a good
latent but poor effect size — the Cell-JEPA failure — scores low here; the whole
point of the conditional-flow + count-decoder method is to score high.

Default split is **cells** (held-out cells of *seen* perturbations) — the
in-distribution test of effect-size recovery. (Held-out *combos* need a
compositional perturbation embedding; that is a follow-up, since a learned
per-perturbation table cannot embed an unseen combination.)

Usage
-----
    python examples/perturbation_response/06_eval_effect_size.py --n 200
    python examples/perturbation_response/06_eval_effect_size.py --limit-perts 20 --n 100   # smoke

Output
------
    output/<experiment>/reports/effect_size.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import SPLIT_TEST, load_cache
from ssllab.eval.effect_size import run_effect_size_eval
from ssllab.experiment import experiment
from ssllab.generative.perturb import (
    load_cond_flow,
    load_count_decoder,
    load_operator,
    load_operator_algebra,
    load_transition,
    predicted_expression,
)
from ssllab.utils import get_device, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate effect-size recovery (Pearson Δ on top-DE genes).")
    p.add_argument("--experiment", type=str, default="norman_stage_a")
    p.add_argument("--output-root", type=str, default="output")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--artifact", type=str, default="norman2019")
    p.add_argument("--split", type=str, default="cells", choices=["cells", "combo"])
    p.add_argument("--n", type=int, default=200, help="generated cells per perturbation")
    p.add_argument("--steps", type=int, default=100, help="ODE integration steps")
    p.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance weight")
    p.add_argument("--stage-b", type=str, default="flow",
                   choices=["flow", "operator", "operator_algebra", "transition"],
                   help="which Stage-B model to grade: the conditional flow (cond_flow.pt), round 3's "
                        "action operator (operator.pt), the operator-algebra variant "
                        "(operator_algebra.pt), or a round-16 transition (transition.pt). All produce a "
                        "cloud of outcome latents, so the harness below is identical for any of them.")
    p.add_argument("--transition-steps", type=int, default=None,
                   help="transition only: Euler steps for the field arms (default: the step count they "
                        "were trained with); the operator arms ignore it")
    p.add_argument("--transition-ablate", type=str, default=None, choices=["shift"],
                   help="transition only: score a reduced form of the trained transition. 'shift' moves every "
                        "control latent by the transition's mean displacement of the control pool, which prices "
                        "the part that reshapes the cloud. Give a report name or suffix of its own with it")
    p.add_argument("--report-name", type=str, default="effect_size",
                   help="report file name under reports/, so a non-default setting never overwrites the "
                        "standing report")
    p.add_argument("--decoder", type=str, default=None,
                   help="path to a count_decoder.pt to REUSE. A Stage-B lever (flow or "
                        "operator) does not change the readout, so the decoder is reused "
                        "rather than retrained. Defaults to this experiment\'s own.")
    p.add_argument("--top-k", type=int, default=20, help="top-DE genes for the correlation")
    p.add_argument("--min-test-cells", type=int, default=20, help="skip perts with fewer held-out cells")
    p.add_argument("--limit-perts", type=int, default=None, help="cap #perturbations (smoke)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    exp = experiment(args.experiment, args.output_root).ensure()

    if args.stage_b == "operator":
        bundle = load_operator(exp.checkpoints / "operator.pt", device)
    elif args.stage_b == "operator_algebra":
        bundle = load_operator_algebra(exp.checkpoints / "operator_algebra.pt", device)
    elif args.stage_b == "transition":
        bundle = load_transition(exp.checkpoints / "transition.pt", device, n_steps=args.transition_steps,
                                     ablate=args.transition_ablate)
    else:
        bundle = load_cond_flow(exp.checkpoints / "cond_flow.pt", device)
    decoder = load_count_decoder(args.decoder or (exp.checkpoints / "count_decoder.pt"), device)
    cache = load_cache(Path(args.data_dir) / args.artifact)

    hvg = cache.hvg_X                                  # (N, G) normalized expression
    split_col = cache.split_cells if args.split == "cells" else cache.split_combo
    control_mean = hvg[cache.is_control.astype(bool)].mean(0)
    gen = torch.Generator().manual_seed(args.seed)

    def predict(pid: int, name: str):
        return predicted_expression(bundle, decoder, pid, args.n,
                                    guidance=args.guidance, steps=args.steps, device=device, generator=gen)

    per_pert, summary = run_effect_size_eval(
        predict,
        hvg_X=hvg, pert_names=cache.pert_names, pert_id=cache.pert_id,
        is_test=(split_col == SPLIT_TEST), de_genes=cache.de_genes["per_pert"],
        control_mean=control_mean, top_k=args.top_k, min_test_cells=args.min_test_cells,
        limit_perts=args.limit_perts, log=logger.info,
    )
    logger.info("effect-size Δ-correlation: mean %.3f  median %.3f  over %d perturbations (split=%s, n=%d)",
                summary["mean_delta_r"], summary["median_delta_r"], summary["n_perturbations"], args.split, args.n)

    exp.write_report(args.report_name, {
        "split": args.split, "n_generated": args.n, "guidance": args.guidance, "top_k": args.top_k,
        "cond_type": bundle.get("cond_type", "table"), "stage_b": args.stage_b,
        "transition_arm": bundle.get("arm"), "transition_steps": bundle.get("n_steps"), "transition_ablate": bundle.get("ablate"),
        **summary, "per_pert": per_pert,
    })
    logger.info("wrote report -> %s", exp.reports / f"{args.report_name}.json")


if __name__ == "__main__":
    main()
