#!/usr/bin/env python3
"""Score round 16: which assumption in the transition does measurable work?

This docstring is the pre-registered protocol. It was committed before any round-16 arm was trained,
and the code below implements it; a change to either after the first full run is reported as a
deviation.

Question
--------
Every transition model in the ledger carries a cloud of control-cell latents onto the cloud of cells
that received a perturbation, and the models differ in what form they allow that transport to take.
Two forms have been compared, the action operator ``A_p = exp(M_p)`` and the flow-matching transport
field, and they tied (round 3; in the re-baseline after round 11, Δr 0.848 against 0.837 on the frozen
JEPA encoder). That tie cannot say which assumption, if any, does work, because the two models differ
in four things at once: whether the map is linear in the state, whether it is written as the time-one
map of a continuous-time flow, whether that flow depends on time, and the training objective.

Round 16 changes one of these at a time, under a single training objective, on four encoders:

- **the exponential**: is writing an affine endpoint map as ``exp(M)`` better than emitting the
  matrix directly?
- **nonlinearity**: does a nonlinear autonomous field ``v(z, c)`` beat the linear one, with the
  continuous-time, time-independent form held fixed?
- **time dependence**: does letting the field depend on transport time, ``v(z, t, c)``, beat the
  autonomous field?

The question behind it is whether linear dynamics is too strong an assumption for this transition.
Perturb-seq observes only the two endpoints, so the continuous-time form cannot be tested against
intermediate states (round 5, "What no snapshot experiment can test"). What can be tested is whether
each added freedom predicts held-out perturbations better.

Arms
----
Every arm maps a perturbation ``p`` to a deterministic transport of the control cloud, conditioned on
the same gene-set embedding ``c = e(p)`` with additive composition over genes (condition width 128,
gene width 64), so a held-out pair is predicted from its two genes' embeddings in every arm and
composition is not part of the comparison. Every arm starts at the identity map
(``ssllab.generative.transition``).

======  ===========================================  =================================================  ===========================
arm     map applied to a control latent z            what depends on p                                  penalty, weight 1e-4
======  ===========================================  =================================================  ===========================
aff     z -> (I + M_p) z + b_p                       M_p = sum of 16 learned basis matrices weighted by  ||M_p||_F^2
                                                     alpha_p; alpha_p and b_p from zero-initialized
                                                     heads on c
exp     z -> exp(M_p) z + b_p                        identical to aff                                    ||M_p||_F^2
auto    integrate dz/dt = v(z, c) from t=0 to 1      the transport flow's VelocityMLP (hidden 256,      kinetic energy,
                                                     4 residual blocks) with its time input held at 0;  E int_0^1 ||v||^2 dt
                                                     last layer zero-initialized
tdep    integrate dz/dt = v(z, t, c) from t=0 to 1   the same network, fed the actual t                 kinetic energy
======  ===========================================  =================================================  ===========================

- ``aff`` and ``exp`` share the basis size, the policy network, the bias head, the penalty and the
  initialization seed. The only difference is ``I + M`` against ``exp(M)``, so their contrast prices
  the exponential and nothing else. ``exp`` differs from round 3's operator only by the bias head
  ``b_p``, which makes it affine rather than linear, matching round 5's affine probe.
- ``auto`` and ``tdep`` share the network, its parameter count and the integrator. The only
  difference is whether the time input varies. Neither uses condition dropout or guidance, which
  belong to flow matching's classifier-free guidance.
- ``exp`` is the time-one map of the affine autonomous field ``dz/dt = M_p z + b'_p``, so ``auto``
  against ``exp`` relaxes linearity while keeping the continuous-time, time-independent form.
- The penalties correspond: for a linear field ``v = M z`` on standardized latents,
  ``E ||M z||^2 = ||M||_F^2``, so the kinetic penalty generalizes the Frobenius penalty and the same
  weight is used throughout. The weight is round 3's default; fitting the response is the aim here,
  not staying near the identity.
- The fields are integrated by forward Euler with K = 20 steps, in training and in evaluation.

**Training, identical for all four arms** (``05_train_transition.py``). The energy distance between
the transported control cloud and the observed perturbed cloud, unpaired, as round 3. 60 epochs of 100
steps; 8 perturbations and clouds of 128 cells per step; perturbations with at least 20 training
cells; AdamW at learning rate 1e-3; gradient clipping at 1.0; combo split; seeds 0, 1 and 2. The
perturbations of each step are drawn by a NumPy generator and the cells of each cloud by a dedicated
torch generator, both seeded by the run's seed and touched by nothing else, so the four arms of a
seed see the identical sequence of clouds. Latents are standardized with the training cells' mean and
standard deviation, as every Stage B.

Encoders
--------
Each arm on seed ``s`` is trained on, and read out through, seed ``s``'s encoder and decoder.

======  ==============================================  ======================================  =================================  ================
name    latents                                         decoder                                 reference transport flow           ceiling, flow Δr
======  ==============================================  ======================================  =================================  ================
jepa    the frozen JEPA encoder, norman_stage_a         norman_r11_dec_hvg_s{s}                 norman_sweep_control_s{s}, read    0.865, 0.837
                                                                                                through that decoder
joint   round 12's co-adapted encoder,                  the same run's decoder                  norman_r12_flow_joint_s{s}         0.936, 0.900
        norman_r12_joint_s{s}
random  round 13's random start at encoder rate 1e-3,   the same run's decoder                  norman_r13_flow_random_lr3_s{s}    0.961, 0.921
        norman_r13_random_lr3_s{s}
v2p     frozen Geneformer V2-104M gene mean projected   norman_gf_dec_v2_cell_p_s{s}            norman_gf_flow_v2_cell_p_s{s}      0.909, 0.866
        to 256 (store geneformer_full/stores_p256/
        V2-104M_cell)
======  ==============================================  ======================================  =================================  ================

The ceiling is the readout ceiling (real held-out cells encoded and decoded), the flow the round-1
transport flow; both are seed means of Δr. Every latent space is 256 wide. The four encoders were
chosen because each supplies a distinct comparison: ``jepa`` the original representation, ``joint``
adaptation starting from pretraining, ``random`` the reconstruction-trained alternative starting
point, and ``v2p`` external foundation-model pretraining. The full-width 768 V2 store is not included.
Runs: 4 arms x 4 encoders x 3 seeds = 48 trainings, experiments ``norman_r16_{arm}_{encoder}_s{s}``.

**References, re-read and not retrained.** On each encoder, its transport flow. On ``jepa`` the flow
``norman_sweep_control_s{s}`` is read through round 11's decoder in ``norman_r16_flow_jepa_s{s}``, so
that its population report uses the current sampling settings; its Δr must reproduce
``norman_r11_flow_hvg_s{s}`` (gate d). The additive reference, ``norman_additive``, throughout.

Predictions
-----------
Every arm as every round: 200 transported control cells per held-out pair, generation seed 0, decoded
by the encoder's decoder (``06_eval_effect_size.py --stage-b transition``); profiles, e_p and the
model's own control prediction from ``19_score_interaction.py --kind transition``; population quality
and calibration from ``10_eval_calibration.py --stage-b transition`` (sampled counts normalized like
the data, at the median real total over the modeled genes).

Primary endpoint and decision rule
----------------------------------
**Pipeline Δr under the measured control**: the Pearson correlation of predicted and measured change
over each of the 20 held-out pairs' top 20 genes. Seeds are averaged per pair, then the four encoders
are averaged per pair with equal weight, so each arm has one value per pair.

One max-t family of three contrasts, each written so that a positive value means the added freedom
helps:

- ``exponential``: ``exp − aff``
- ``nonlinearity``: ``auto − exp``
- ``time dependence``: ``tdep − auto``

Joint paired bootstrap over the 20 pairs, 10,000 resamples, seed 0; simultaneous intervals from the
95th percentile of the maximum studentized deviation (``ssllab.eval.bootstrap.maxt_family``). At least
18 pairs must be finite in every arm.

Per contrast, with margin δ = 0.02, the first reading that applies, in this order:

- **helps** if the estimate is at least +0.02 and the simultaneous interval lies wholly above 0;
- **hurts** if the simultaneous interval lies wholly below 0;
- **no measurable work** if the simultaneous interval lies wholly inside [−0.02, +0.02]: the freedom
  neither helps nor hurts by more than the margin. This reading is new to the ledger. It is the one
  the question needs, because the headroom under each encoder's ceiling is about 0.04 and ties are
  the expected outcome;
- **inconclusive** otherwise, with the interval reported.

The margin is the ledger's size for a meaningful gain, adopted as a practical choice, not derived.

Round-level reading, for the question "is linear dynamics too strong?": if ``nonlinearity`` helps, it
is, on these encoders. If it does no measurable work, an affine endpoint map loses nothing measurable
to a nonlinear field at this margin, and the affine form stands as the simpler model. If
``exponential`` does no measurable work, ``exp(M)`` is confirmed as a parameterization without
predictive consequence here.

Secondaries (percentile intervals on the same resamples, no verdicts)
---------------------------------------------------------------------
1. The three contrasts on each encoder separately.
2. **The size-aware error e_p, the prominent secondary.** The same three contrasts, pooled the same
   way, reported in the same table as the primary and on equal footing in the write-up, because every
   learned model shrinks effects and a transition that changes the size of the response but not its
   direction shows here first. Also both endpoints under the own-control convention.
3. The objective: each encoder's transport flow against ``tdep``, flow matching against
   energy-distance training of the same network family. And every arm against its encoder's
   transport flow and against the additive reference.
4. Population quality and calibration: coverage against the nominal 0.80, spread correlation,
   per-gene W1, joint energy distance; every arm and every reference flow, and the three contrasts.
5. Geometry: for ``aff`` and ``exp``, the median over perturbations of ``||M_p||_F`` and
   ``||A_p − I||_F``; for ``auto`` and ``tdep``, of kinetic energy and path length. Are perturbations
   smaller motions on the co-adapted encoders than on the frozen one?
6. Linearity of each encoder's latent response: the round-5 probe
   (``co-adaptation/01_koopman_linearity_probe.py``, 20 components) on each encoder, the
   affine-versus-nonlinear gap, read from ``norman_r16_probe_{encoder}``.
7. Held-out latent energy distance per arm, descriptive only: a better latent fit has failed to
   predict a better downstream score three times in this project.
8. On ``jepa``, round 3's operator (re-baseline, ``norman_rb_operator_s{s}``) against ``exp``: the bias
   head's effect, under the measured control.
9. **Where the affine assumption breaks, per perturbation (training-free,
   ``07_affine_breakdown.py``).** On each encoder, in the round-5 probe's 20-component subspace, for
   every perturbation with at least 150 cells (held-out pairs included; their clouds are used only
   to describe, never to predict):

   - *affine residual*: the energy distance between the control cloud carried by the Gaussian
     optimal-transport map (affine, fit on 40% of each cloud) and the remaining real perturbed cells,
     minus the same quantity for a synthetic perturbed cloud that is an exact affine image of the
     control cloud at matched size (the round-5 floor). Positive means the perturbed population is
     not an affine image of the control population;
   - *added multimodality*: the BIC gain of a two-component over a one-component full-covariance
     Gaussian mixture on the perturbed cloud's 5 leading components, minus the same gain on a
     size-matched control cloud. Positive means the perturbation created structure a single cloud
     does not have, such as a responder subpopulation.

   Reported descriptively: the distribution of both measures per encoder; their Spearman correlation
   with effect size, to see whether the breakdowns are the strong or the weak responders; and, on the
   20 held-out pairs, their Spearman correlation with the per-pair contrasts ``auto − exp`` and
   ``exp − aff``. If nonlinearity helps anywhere, this says whether it helps where the affine
   assumption measurably breaks. With 20 pairs these correlations are exploratory.

A stochastic transition, the only form that can split one population into responders and
non-responders, is not an arm. It asks whether outcome variability beyond what the starting cell's
embedding determines improves the generated population, which needs population-sensitive endpoints,
and is left to a focused follow-up.

Gates (any failure stops the scoring)
-------------------------------------
(a) **Identity start.** At initialization every arm maps every latent to itself within 1e-6, as each
    run's ``stage_b_transition.json`` records.
(b) **Recipe.** Every run records its arm, its latent source (the encoder checkpoint's md5, or the
    store's content hash), the combo split, its seed and the recipe values above; its decoder is the
    encoder's decoder (md5), and where the decoder records its latent space, the two agree.
(c) **Discretization.** For ``auto`` and ``tdep``, pipeline Δr at K = 40 differs from K = 20 by less
    than 0.005 in mean over pairs and seeds, on every encoder. If not, every field arm is scored at
    K = 40 (Δr, e_p and population) and the deviation is reported.
(d) **References reproduce.** Each reference flow's and each arm's Δr recomputed here from the saved
    profiles equals its ``effect_size.json`` within 1e-6; each decoder's readout ceiling recomputed
    from its saved profiles reproduces its ``ceiling.json`` within 1e-6. The re-read ``jepa`` flow
    equals ``norman_r11_flow_hvg_s{s}`` per pair within 1e-3: it regenerates the predictions rather
    than recomputing them from saved profiles, so device arithmetic enters (a CPU re-read of a GPU run
    differed by up to 9e-5), while a different flow or decoder moves per-pair Δr by 1e-2 or more.
(e) **Divergence.** A run whose epoch-mean loss ever exceeds twice its first epoch's is reported as
    diverged. If any arm diverges on an encoder, that encoder leaves the pooled primary for all arms,
    and the primary is reported over the remaining encoders, at least three.

Usage (on the pod or locally after the fetch, from the repo root):
    python examples/perturbation_response/action-operator/06_score_round16.py \\
        --output-root output --out output/round16_compare.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
_EP = _HERE.parent
_SRC = _EP.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import cache_fingerprint, load_cache  # noqa: E402
from ssllab.embeddings import load_store  # noqa: E402
from ssllab.eval.bootstrap import maxt_family, percentile_interval, resample_indices  # noqa: E402

_spec = importlib.util.spec_from_file_location("round10", _EP / "23_score_round10.py")
round10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(round10)       # round 10's Scorer: per-pair metrics under both conventions

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

SEEDS = (0, 1, 2)
ARMS = ("aff", "exp", "auto", "tdep")
FIELD_ARMS = ("auto", "tdep")
ENCODERS = ("jepa", "joint", "random", "v2p")
PRIMARY = {"exponential": ("exp", "aff"), "nonlinearity": ("auto", "exp"), "time dependence": ("tdep", "auto")}
MARGIN, K_TOL, MIN_PAIRS, MIN_ENCODERS, IDENTITY_TOL, REPRO_TOL = 0.02, 0.005, 18, 3, 1e-6, 1e-6
REGEN_TOL = 1e-3      # gate (d), the re-read jepa flow: regenerated predictions, so device arithmetic enters
KEYS = ("delta_r", "rel_err")
CONVS = ("measured", "own")
POP = ("coverage", "spread_r", "wasserstein", "energy")
RECIPE = {"split": "combo", "epochs": 60, "steps_per_epoch": 100, "perts_per_step": 8, "cloud_size": 128,
          "min_cells": 20, "lr": 1e-3, "grad_clip": 1.0, "penalty_weight": 1e-4, "num_generators": 16,
          "cond_dim": 128, "gene_dim": 64, "compose": "additive", "hidden": 256, "n_layers": 4, "n_steps": 20,
          "limit": None}
SMOKE_FREE = ("epochs", "steps_per_epoch", "limit")      # the smoke run trains briefly on a few cells

# encoder -> (kind, path pattern under the output root)
LATENTS = {"jepa": ("encoder", "norman_stage_a/checkpoints/encoder.pt"),
           "joint": ("encoder", "norman_r12_joint_s{s}/checkpoints/encoder.pt"),
           "random": ("encoder", "norman_r13_random_lr3_s{s}/checkpoints/encoder.pt"),
           "v2p": ("store", "geneformer_full/stores_p256/V2-104M_cell")}
DECODER = {"jepa": "norman_r11_dec_hvg_s{s}", "joint": "norman_r12_joint_s{s}",
           "random": "norman_r13_random_lr3_s{s}", "v2p": "norman_gf_dec_v2_cell_p_s{s}"}
FLOW = {"jepa": "norman_r16_flow_jepa_s{s}", "joint": "norman_r12_flow_joint_s{s}",
        "random": "norman_r13_flow_random_lr3_s{s}", "v2p": "norman_gf_flow_v2_cell_p_s{s}"}
JEPA_FLOW_PUBLISHED = "norman_r11_flow_hvg_s{s}"
CEILING = {"jepa": "norman_ceiling_r11_hvg_s{s}", "joint": "norman_ceiling_r12_joint_s{s}",
           "random": "norman_ceiling_r13_random_lr3_s{s}", "v2p": "norman_gf_ceiling_v2_cell_p_s{s}"}
ROUND3_OPERATOR = "norman_rb_operator_s{s}"
PROBE = "norman_r16_probe_{e}"
BREAKDOWN = "norman_r16_affine_breakdown/reports/affine_breakdown_{e}.json"


def run_exp(arm: str, enc: str, s: int) -> str:
    return f"norman_r16_{arm}_{enc}_s{s}"


def _fail(msg: str) -> None:
    raise SystemExit(f"GATE FAILED: {msg}")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verdict(diff: float, lo: float, hi: float) -> str:
    if diff >= MARGIN and lo > 0:
        return "helps"
    if hi < 0:
        return "hurts"
    if lo >= -MARGIN and hi <= MARGIN:
        return "no measurable work"
    return "inconclusive"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", default="output")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--artifact", default="norman2019")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="smoke only; the protocol uses 0 1 2")
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS),
                   help="smoke only; the protocol uses all four")
    p.add_argument("--smoke", action="store_true",
                   help="smoke only: gate (b) ignores epochs, steps and the cell limit; gate (d) reports the "
                        "re-read jepa flow and the ceilings without stopping; the three-encoder minimum is waived")
    p.add_argument("--out", default="output/round16_compare.json")
    args = p.parse_args()
    seeds, encoders = tuple(args.seeds), tuple(args.encoders)
    root = Path(args.output_root)
    cache = load_cache(Path(args.data_dir) / args.artifact)
    sc = round10.Scorer(cache)
    pairs = sc.pairs

    def js(path: Path) -> dict:
        return json.loads(Path(path).read_text())

    # ---- gates (a), (b), (e): every run's record --------------------------------------------- #
    source_id = {}
    for e in encoders:
        kind, pat = LATENTS[e]
        if kind == "store":
            st = load_store(root / pat, expect_fingerprint=cache_fingerprint(cache))
            source_id[e] = {s: ("content_md5", st.manifest["content_md5"]) for s in seeds}
        else:
            source_id[e] = {s: ("encoder_md5", md5(root / pat.format(s=s))) for s in seeds}
    records, diverged = {}, {}
    for e in encoders:
        for s in seeds:
            dec_src = root / DECODER[e].format(s=s) / "checkpoints/count_decoder.pt"
            dec_md5 = md5(dec_src)
            dec_space = (torch.load(dec_src, map_location="cpu", weights_only=False).get("latent_source") or {}).get("space_key")
            for a in ARMS:
                exp = root / run_exp(a, e, s)
                rep = js(exp / "reports/stage_b_transition.json")
                if rep["identity_start_max_change"] > IDENTITY_TOL:
                    _fail(f"{exp.name}: identity start moved a latent by {rep['identity_start_max_change']:.3g}")
                r = rep["recipe"]
                want = {**RECIPE, "arm": a, "seed": s}
                bad = {k: (r.get(k), v) for k, v in want.items()
                       if not (args.smoke and k in SMOKE_FREE) and r.get(k) != v}
                if bad:
                    _fail(f"{exp.name}: recipe differs from the protocol {bad}")
                key, val = source_id[e][s]
                if (rep.get("latent_source") or {}).get(key) != val:
                    _fail(f"{exp.name}: did not read the {e} latents ({key})")
                if md5(exp / "checkpoints/count_decoder.pt") != dec_md5:
                    _fail(f"{exp.name}: decoder is not {DECODER[e].format(s=s)}'s")
                if dec_space is not None and dec_space != rep["latent_source"].get("space_key"):
                    _fail(f"{exp.name}: decoder and transition read different latent spaces")
                loss = np.asarray(rep["history"]["loss"], float)
                ratio = float(loss.max() / loss[0])
                records[(a, e, s)] = rep
                diverged[(a, e, s)] = {"max_over_first": ratio, "diverged": ratio > 2.0}
    logger.info("gates (a), (b) passed")
    dropped = sorted({e for (a, e, s), d in diverged.items() if d["diverged"]})
    pooled = tuple(e for e in encoders if e not in dropped)
    if len(pooled) < (1 if args.smoke else MIN_ENCODERS):
        _fail(f"divergence leaves {len(pooled)} encoders in the pooled primary ({', '.join(pooled) or 'none'})")
    logger.info("gate (e): pooled encoders %s%s", ", ".join(pooled),
                f"; dropped after divergence: {', '.join(dropped)}" if dropped else "")

    # ---- gate (c): discretization of the field arms ------------------------------------------ #
    k_check = {}
    for e in encoders:
        for a in FIELD_ARMS:
            k20 = [np.mean(list(js(root / run_exp(a, e, s) / "reports/effect_size.json")["per_pert"].values())) for s in seeds]
            k40 = [np.mean(list(js(root / run_exp(a, e, s) / "reports/effect_size_k40.json")["per_pert"].values())) for s in seeds]
            k_check[f"{a} {e}"] = {"k20": float(np.mean(k20)), "k40": float(np.mean(k40)),
                                   "diff": float(np.mean(k40) - np.mean(k20))}
    k_pass = all(abs(v["diff"]) < K_TOL for v in k_check.values())
    field_suffix = "" if k_pass else "_k40"
    logger.info("gate (c) %s", "passed" if k_pass else "did not pass: every field arm is scored at K = 40 (deviation)")

    # ---- gate (d): reproduce, then score ----------------------------------------------------- #
    def learned(exp: Path, kind: str, report: str, suffix: str = "") -> dict:
        z = np.load(exp / f"reports/profiles_{kind}{suffix}.npz", allow_pickle=True)
        out = sc.score({str(k): q for k, q in zip(z["pair_names"], z["pair_profiles"])}, z["control_profile"])
        ref = js(exp / "reports" / report.replace(".json", f"{suffix}.json"))["per_pert"]
        worst = max(abs(out["measured"][k]["delta_r"] - ref[k]) for k in pairs)
        if worst > REPRO_TOL:
            _fail(f"{exp.name}: Δr does not reproduce {report} (max |diff| {worst:.2g})")
        return out

    reproduce = {"jepa_flow": {}, "ceilings": {}}
    scored: dict[str, list[dict]] = {}
    population: dict[str, list[dict]] = {}
    for e in encoders:
        for a in ARMS:
            suffix = field_suffix if a in FIELD_ARMS else ""
            scored[f"{a}|{e}"] = [learned(root / run_exp(a, e, s), "transition", "effect_size.json", suffix) for s in seeds]
            population[f"{a}|{e}"] = [js(root / run_exp(a, e, s) / f"reports/calibration_transition{suffix}.json") for s in seeds]
        scored[f"flow|{e}"] = [learned(root / FLOW[e].format(s=s), "flow", "effect_size.json") for s in seeds]
        population[f"flow|{e}"] = [js(root / FLOW[e].format(s=s) / "reports/calibration_flow.json") for s in seeds]
        for s in seeds:
            if e == "jepa":
                here = js(root / FLOW[e].format(s=s) / "reports/effect_size.json")["per_pert"]
                pub = js(root / JEPA_FLOW_PUBLISHED.format(s=s) / "reports/effect_size.json")["per_pert"]
                worst = max(abs(here[k] - pub[k]) for k in pairs)
                reproduce["jepa_flow"][s] = worst
                if worst > REGEN_TOL and not args.smoke:
                    _fail(f"re-read jepa flow s{s} does not reproduce {JEPA_FLOW_PUBLISHED.format(s=s)} (max |diff| {worst:.2g})")
            c = js(root / CEILING[e].format(s=s) / "reports/ceiling.json")
            z = np.load(root / CEILING[e].format(s=s) / "reports/ceiling_profiles.npz", allow_pickle=True)
            prof = {str(n): q for n, q in zip(z["roundtrip__names"], z["roundtrip__profiles"])}
            got = float(np.nanmean([sc.score(prof, z["roundtrip__control"])["measured"][k]["delta_r"] for k in pairs]))
            reproduce["ceilings"][f"{e} s{s}"] = {"here": got, "published": c["arms"]["roundtrip"]["mean_delta_r"]}
            if abs(got - c["arms"]["roundtrip"]["mean_delta_r"]) > REPRO_TOL and not args.smoke:
                _fail(f"{e} s{s}: readout ceiling {got:.6f} does not reproduce {c['arms']['roundtrip']['mean_delta_r']:.6f}")
    scored["additive"] = [learned(root / "norman_additive", "additive", "effect_size_additive.json")]
    pops = [r for runs in population.values() for r in runs]
    if any(r.get("normalize") != "data" for r in pops) or len({round(r["depth"], 6) for r in pops}) != 1:
        _fail("population reports are not all normalized like the data at one sampling depth")
    logger.info("gate (d) passed")

    # ---- per-pair vectors -------------------------------------------------------------------- #
    def per_pair(name: str, conv: str = "measured", key: str = "delta_r") -> np.ndarray:
        return np.array([np.mean([r[conv][k][key] for r in scored[name]]) for k in pairs])

    def pooled_arm(a: str, conv: str = "measured", key: str = "delta_r", encs=pooled) -> np.ndarray:
        return np.mean([per_pair(f"{a}|{e}", conv, key) for e in encs], axis=0)

    def pop_pair(name: str, key: str) -> np.ndarray:
        return np.array([np.mean([r["per_pert"][k][key] for r in population[name]]) for k in pairs])

    def pooled_pop(a: str, key: str, encs=pooled) -> np.ndarray:
        return np.mean([pop_pair(f"{a}|{e}", key) for e in encs], axis=0)

    def masked(*v):
        ok = np.all([np.isfinite(x) for x in v], axis=0)
        return ok, [x[ok] for x in v], resample_indices(int(ok.sum()), args.n_boot, 0)

    def pi(*vecs, combine=lambda *a: a[0]):
        ok_, sub_, ix = masked(*vecs)
        r = percentile_interval(combine(*sub_), ix, args.alpha)
        r["n_pairs"] = int(ok_.sum())
        return r

    diff = lambda a, b: a - b  # noqa: E731

    # ---- primary ----------------------------------------------------------------------------- #
    vec = {a: pooled_arm(a) for a in ARMS}
    ok, _, idx = masked(*vec.values())
    if ok.sum() < MIN_PAIRS:
        _fail(f"only {int(ok.sum())} pairs finite in every arm")
    fam = maxt_family({name: vec[a][ok] - vec[b][ok] for name, (a, b) in PRIMARY.items()}, idx, args.alpha)
    for c in fam["contrasts"].values():
        c["verdict"] = verdict(c["diff"], *c["ci_simultaneous"])
    v = {k: c["verdict"] for k, c in fam["contrasts"].items()}
    reading = []
    if v["nonlinearity"] == "helps":
        reading.append("nonlinearity helps: linear dynamics is too strong an assumption on these encoders")
    elif v["nonlinearity"] == "no measurable work":
        reading.append("nonlinearity does no measurable work: an affine endpoint map loses nothing measurable "
                       "to a nonlinear field at this margin, and the affine form stands as the simpler model")
    else:
        reading.append(f"nonlinearity: {v['nonlinearity']}")
    if v["exponential"] == "no measurable work":
        reading.append("exp(M) is a parameterization without predictive consequence here")
    else:
        reading.append(f"exponential: {v['exponential']}")
    reading.append(f"time dependence: {v['time dependence']}")
    fam["round_reading"] = "; ".join(reading)
    means = {a: float(np.mean(vec[a][ok])) for a in ARMS}

    # ---- secondaries ------------------------------------------------------------------------- #
    # 1. per encoder; 2. e_p and the own-control convention, pooled
    per_encoder = {e: {name: {conv: {k: pi(per_pair(f"{a}|{e}", conv, k), per_pair(f"{b}|{e}", conv, k), combine=diff)
                                     for k in KEYS} for conv in CONVS} for name, (a, b) in PRIMARY.items()}
                   for e in encoders}
    pooled_contrasts = {name: {conv: {k: pi(pooled_arm(a, conv, k), pooled_arm(b, conv, k), combine=diff) for k in KEYS}
                               for conv in CONVS} for name, (a, b) in PRIMARY.items()}
    table = {"pooled": {a: {conv: {k: pi(pooled_arm(a, conv, k)) for k in KEYS} for conv in CONVS} for a in ARMS},
             **{e: {a: {conv: {k: pi(per_pair(f"{a}|{e}", conv, k)) for k in KEYS} for conv in CONVS}
                    for a in ARMS + ("flow",)} for e in encoders},
             "additive": {conv: {k: pi(per_pair("additive", conv, k)) for k in KEYS} for conv in CONVS}}
    # 3. the objective, and every arm against its flow and against additivity
    flow_pooled = lambda conv, k: np.mean([per_pair(f"flow|{e}", conv, k) for e in pooled], axis=0)  # noqa: E731
    vs_flow = {a: {"pooled": {conv: {k: pi(pooled_arm(a, conv, k), flow_pooled(conv, k), combine=diff) for k in KEYS}
                              for conv in CONVS},
                   **{e: {conv: {k: pi(per_pair(f"{a}|{e}", conv, k), per_pair(f"flow|{e}", conv, k), combine=diff)
                                 for k in KEYS} for conv in CONVS} for e in encoders}} for a in ARMS}
    vs_additive = {a: {conv: {k: pi(pooled_arm(a, conv, k), per_pair("additive", conv, k), combine=diff) for k in KEYS}
                       for conv in CONVS} for a in ARMS}
    # 4. population
    pop_table = {"pooled": {a: {k: pi(pooled_pop(a, k)) for k in POP} for a in ARMS + ("flow",)},
                 **{e: {a: {k: pi(pop_pair(f"{a}|{e}", k)) for k in POP} for a in ARMS + ("flow",)} for e in encoders}}
    pop_contrasts = {name: {k: pi(pooled_pop(a, k), pooled_pop(b, k), combine=diff) for k in POP}
                     for name, (a, b) in PRIMARY.items()}
    # 5. geometry and 7. held-out latent energy, seed means
    geometry = {e: {a: {k: float(np.mean([records[(a, e, s)]["geometry"][k] for s in seeds]))
                        for k in records[(a, e, seeds[0])]["geometry"]} for a in ARMS} for e in encoders}
    heldout_energy = {e: {a: float(np.mean([records[(a, e, s)]["heldout_latent_energy"]["mean"] for s in seeds]))
                          for a in ARMS} for e in encoders}
    # 6. linearity of each encoder's response
    probe = {}
    for e in encoders:
        f = root / PROBE.format(e=e) / "reports/koopman_probe.json"
        probe[e] = js(f) if f.exists() else "not run"
    # 8. round 3's operator against exp, on jepa
    round3 = "not scored"
    if "jepa" in encoders:
        r3_dr = np.array([np.mean([js(root / ROUND3_OPERATOR.format(s=s) / "reports/effect_size.json")["per_pert"][k]
                                   for s in seeds]) for k in pairs])
        r3_ep = np.array([np.mean([js(root / ROUND3_OPERATOR.format(s=s) / "reports/interaction_operator.json")["per_pert"][k]["rel_err"]
                                   for s in seeds]) for k in pairs])
        round3 = {"delta_r": pi(per_pair("exp|jepa"), r3_dr, combine=diff),
                  "rel_err": pi(per_pair("exp|jepa", "measured", "rel_err"), r3_ep, combine=diff),
                  "convention": "measured", "contrast": "exp − round-3 operator"}
    # 9. where the affine assumption breaks
    breakdown = {}
    for e in encoders:
        f = root / BREAKDOWN.format(e=e)
        if not f.exists():
            breakdown[e] = "not run"
            continue
        rows = js(f)["per_pert"]
        names = list(rows)
        out = {}
        for m in ("affine_residual", "added_multimodality"):
            x = np.array([rows[n][m] for n in names], float)
            y = np.array([rows[n]["effect_size"] for n in names], float)
            good = np.isfinite(x) & np.isfinite(y)
            out[f"{m} vs effect size"] = {"spearman": float(spearmanr(x[good], y[good])[0]), "n": int(good.sum())}
            held = [k for k in pairs if k in rows]
            for name, (a, b) in (("nonlinearity", PRIMARY["nonlinearity"]), ("exponential", PRIMARY["exponential"])):
                d = dict(zip(pairs, per_pair(f"{a}|{e}") - per_pair(f"{b}|{e}")))
                xs = np.array([rows[k][m] for k in held], float)
                ds = np.array([d[k] for k in held], float)
                g2 = np.isfinite(xs) & np.isfinite(ds)
                out[f"{m} vs {name}"] = {"spearman": float(spearmanr(xs[g2], ds[g2])[0]), "n": int(g2.sum())}
        out["summary"] = {m: {"median": float(np.nanmedian([rows[n][m] for n in names])),
                              "share_positive": float(np.nanmean([rows[n][m] > 0 for n in names]))}
                          for m in ("affine_residual", "added_multimodality")}
        breakdown[e] = out

    # ---- report ------------------------------------------------------------------------------ #
    bar = "=" * 100
    print(bar + f"\nPRIMARY: pipeline Δr (measured control), seeds then encoders averaged per pair; "
                f"encoders {', '.join(pooled)}\n" + bar)
    for a in ARMS:
        print(f"  {a:6s} {means[a]:.4f}")
    for name, c in fam["contrasts"].items():
        lo, hi = c["ci_simultaneous"]
        ep = pooled_contrasts[name]["measured"]["rel_err"]
        print(f"  {name:16s} {PRIMARY[name][0]} − {PRIMARY[name][1]}: {c['diff']:+.4f}  simultaneous "
              f"[{lo:+.4f}, {hi:+.4f}]  {c['verdict']:20s} | e_p {ep['mean']:+.4f} [{ep['ci'][0]:+.4f}, {ep['ci'][1]:+.4f}]")
    print(f"  max-t critical value {fam['critical_value']:.3f}\n  ROUND: {fam['round_reading']}")
    print(bar + "\nSECONDARY: per encoder, Δr / e_p (measured control)\n" + bar)
    for e in encoders:
        row = "  ".join(f"{a} {table[e][a]['measured']['delta_r']['mean']:.3f}/{table[e][a]['measured']['rel_err']['mean']:.3f}"
                        for a in ARMS + ("flow",))
        print(f"  {e:7s} {row}")
    print(f"  gate (c): {'passed' if k_pass else 'did not pass; fields scored at K = 40'}; dropped encoders: {dropped or 'none'}")

    result = {
        "protocol": "action-operator/06_score_round16.py docstring", "seeds": list(seeds), "encoders": list(encoders),
        "smoke": args.smoke, "pairs": pairs, "n_boot": args.n_boot, "alpha": args.alpha, "margin": MARGIN,
        "gates": {"discretization": {"passed": k_pass, "per_arm_encoder": k_check,
                                     "scored_at": "K = 20" if k_pass else "K = 40"},
                  "divergence": {f"{a} {e} s{s}": d for (a, e, s), d in diverged.items()},
                  "pooled_encoders": list(pooled), "dropped_encoders": dropped, "reproduce": reproduce},
        "primary": {"endpoint": "pipeline Δr, measured control, seeds then encoders averaged per pair",
                    "arms": means, "contrast_arms": PRIMARY, **fam},
        "secondary": {
            "per_encoder_contrasts": per_encoder, "pooled_contrasts_both_endpoints": pooled_contrasts,
            "table": table, "vs_flow": vs_flow, "vs_additive": vs_additive,
            "population": pop_table, "population_contrasts": pop_contrasts,
            "geometry": geometry, "koopman_probe": probe, "heldout_latent_energy": heldout_energy,
            "round3_operator_vs_exp": round3, "affine_breakdown": breakdown,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
