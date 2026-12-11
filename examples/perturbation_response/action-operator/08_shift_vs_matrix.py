"""Is a round-16 transition more than a learned translation? Shift versus shape, per perturbation.

Round 16 found that four transitions tie: an affine endpoint map ``aff``, the same map written with a
matrix exponential ``exp``, an autonomous nonlinear field ``auto`` and a time-dependent field ``tdep``. A
tie between four forms that differ in how they can reshape a cloud raises a simpler question. Does any of
them use its capacity to reshape the cloud at all, or is each, on these endpoints, a learned
per-perturbation translation that happens to be parameterized four ways?

Every transition ``T_p`` moves a control latent ``z`` by ``delta_p(z) = T_p(z) - z``. Over the control pool
the displacement splits into a mean part and a shape part,

    delta_p(z) = m_p + s_p(z),     m_p = E[delta_p(z)],     E[s_p(z)] = 0,

and, because the shape part averages to zero, the mean squared displacement splits the same way:

    E ||delta_p||^2 = ||m_p||^2 + E ||s_p||^2.

The mean part translates the whole cloud. The shape part is everything else: for an affine operator
``z -> A_p z + b_p`` it is ``(A_p - I)(z - mu)``, with ``mu`` the control mean, which stretches, rotates
and shears the cloud about its center; for a field it is whatever the field does beyond the average move.
The split is the right one because it does not depend on where the origin of latent space sits. Splitting
the affine map by its parameters, ``b_p`` against ``(A_p - I) z``, does: move the origin and part of the
bias becomes part of the matrix term. So the bias is reported only as a description, and the question is
put to the mean shift.

Two measurements, on the trained round-16 checkpoints, with no retraining.

**1. Decomposition (``--decompose``, one run at a time).** For every perturbation, over the transition's
whole control pool in its standardized coordinates:

- ``shift_share = ||m_p||^2 / E||delta_p||^2``: the fraction of the mean squared displacement that is
  translation. 1 means a pure translation.
- ``rel_shift = ||m_p|| / r`` and ``rel_shape = sqrt(E||s_p||^2) / r``, where ``r = sqrt(E||z - mu||^2)``
  is the control cloud's radius: how far the cloud moves, and how far a typical cell moves relative to
  the cloud's center, each in units of the cloud's own size.
- operators only: ``||b_p||``, ``||(A_p - I) mu||`` (the two add up to ``m_p``) and ``||M_p||_F``.

**2. The shift ablation (the readouts, with ``--transition-ablate shift``).** Replace each transition by
its mean shift, ``z -> z + m_p``, and score it with round 16's three readouts unchanged: 06 for the mean
response, 19 for the interaction metrics and the stored profiles, 10 for population quality. ``m_p`` is
computed over the whole pool and consumes no random numbers, so the reduced transition is read on the
same control cells as the full one: the two are paired, cell for cell.

Protocol (fixed before any shift-ablation number was seen)
---------------------------------------------------------

**Primary.** For each arm, the contrast full minus shift on the mean-response Δ-correlation ``Δr``
(measured-control convention, top 20 genes), seed-averaged per held-out pair and averaged over the four
encoders, on the 20 held-out pairs. The four contrasts, one per arm, form one family with max-t
simultaneous 95% intervals from a joint bootstrap over pairs (10,000 resamples). Each contrast gets round
16's verdict with its margin of 0.02:

- *no measurable work* if the simultaneous interval lies inside ±0.02: on this endpoint the shape part
  of the transition adds nothing measurable to its mean shift, and the transition reads as a translation;
- *helps* if the difference is at least 0.02 and the interval excludes zero;
- *hurts* if the interval lies below zero;
- *inconclusive* otherwise.

**Reading.** If every arm returns *no measurable work*, round 16's four-way tie has a plain explanation:
on the mean-response endpoint every form reduces to the translation, so the forms could not differ there.
If an arm's shape part *helps*, that arm uses its capacity to reshape, and the tie means the forms reshape
equally well. Either way the reading is about the mean response only; population quality is the place
where reshaping must matter, and it is reported as a secondary.

**Secondaries, with intervals and no verdicts.** (1) The same contrast on relative error ``e_p`` and under
the own-control convention. (2) Per encoder. (3) Population quality, full minus shift: coverage, spread
correlation, mean Wasserstein distance, energy distance. A translation cannot change the cloud's spread,
so this is where the shape part is expected to show. (4) The decomposition: medians over the held-out pairs
and over all perturbations, per arm and encoder.

**Gates.** (a) The full arm's stored profiles, re-scored, reproduce round 16's ``effect_size.json`` to 1e-6.
(b) The shift run's profiles reproduce its own ``effect_size_shift.json`` (19 checks this when it runs).
(c) Every decomposition reports a mean displacement that matches the shift wrapper's to 1e-4 relative.

Usage
-----
    # on the pod, after round 16 (run_shift_vs_matrix_pod.sh does all of it):
    python .../08_shift_vs_matrix.py --decompose --experiment norman_r16_aff_joint_s0
    python .../06_eval_effect_size.py --experiment norman_r16_aff_joint_s0 --split combo --stage-b transition \\
        --transition-ablate shift --report-name effect_size_shift
    python .../19_score_interaction.py --experiment norman_r16_aff_joint_s0 --kind transition \\
        --transition-ablate shift --suffix _shift
    python .../10_eval_calibration.py --experiment norman_r16_aff_joint_s0 --split combo --stage-b transition \\
        --transition-ablate shift --report-name calibration_transition_shift
    # anywhere the reports are, after all 48 runs:
    python .../08_shift_vs_matrix.py --score

Output
------
    output/<experiment>/reports/shift_decomposition.json      per run (--decompose)
    output/round16_shift_vs_matrix.json                       the scored comparison (--score)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_EP = _HERE.parent
_SRC = _EP.parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import SPLIT_TEST, load_cache  # noqa: E402
from ssllab.eval.bootstrap import maxt_family, percentile_interval, resample_indices  # noqa: E402
from ssllab.generative.operator_perturb import PerturbationOperator  # noqa: E402
from ssllab.generative.perturb import load_transition  # noqa: E402
from ssllab.utils import get_device  # noqa: E402

_spec = importlib.util.spec_from_file_location("round16", _HERE / "06_score_round16.py")
round16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(round16)       # round 16's constants, verdict rule and round 10's Scorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ARMS, ENCODERS, SEEDS = round16.ARMS, round16.ENCODERS, round16.SEEDS
KEYS, CONVS, POP = round16.KEYS, round16.CONVS, round16.POP
SHIFT_TOL, REPRO_TOL = 1e-4, round16.REPRO_TOL
DECOMP = "shift_decomposition"


# ---- 1. decomposition ---------------------------------------------------------------------------- #
@torch.no_grad()
def decompose(model, ctrl_pool: torch.Tensor, pid: int, chunk: int = 4096) -> dict:
    """Mean and shape parts of one perturbation's displacement over the control pool."""
    p = torch.tensor([pid], device=ctrl_pool.device)
    n, dim = ctrl_pool.shape
    mu = ctrl_pool.mean(0)
    s1 = torch.zeros(dim, dtype=torch.float64, device=ctrl_pool.device)
    s2 = torch.zeros((), dtype=torch.float64, device=ctrl_pool.device)
    for z in ctrl_pool.split(chunk):
        d = (model.pushforward(z, p) - z).double()
        s1 += d.sum(0)
        s2 += (d ** 2).sum()
    m = s1 / n
    total = float(s2 / n)
    shift_sq = float((m ** 2).sum())
    radius = float(((ctrl_pool - mu).double() ** 2).sum(1).mean().sqrt())
    out = {"total_sq": total, "shift_sq": shift_sq, "shape_sq": max(total - shift_sq, 0.0),
           "shift_share": shift_sq / total if total > 0 else float("nan"),
           "rel_shift": shift_sq ** 0.5 / radius, "rel_shape": max(total - shift_sq, 0.0) ** 0.5 / radius,
           "mean_shift": m.float().cpu()}
    if isinstance(model, PerturbationOperator):
        M = model.generator(model.coefficients(p))
        D = model.departure(M)
        b = model.residual_scale * model.residual(model.cond(p.view(1))).squeeze(0)
        out.update({"b_norm": float(b.norm()), "Dmu_norm": float((D @ mu).norm()), "M_fro": float(M.norm())})
    return out


def run_decompose(args) -> None:
    from ssllab.generative.transition import MeanShiftTransition

    device = get_device(args.device)
    exp = Path(args.output_root) / args.experiment
    bundle = load_transition(exp / "checkpoints" / "transition.pt", device)
    model, pool = bundle["model"], bundle["ctrl_pool"]
    if args.limit_pool:
        pool = pool[: args.limit_pool]
    cache = load_cache(Path(args.data_dir) / args.artifact)
    names = [str(x) for x in cache.pert_names]
    control_ids = set(np.unique(cache.pert_id[cache.is_control.astype(bool)]).tolist())
    held_out = set(np.unique(cache.pert_id[cache.split_combo == SPLIT_TEST]).tolist()) - control_ids
    pids = [i for i in range(bundle["n_perts"]) if i not in control_ids]
    if args.limit_perts:
        pids = sorted(held_out)[: args.limit_perts] + [i for i in pids if i not in held_out][: args.limit_perts]
    shift = MeanShiftTransition(model, pool)
    per_pert, worst = {}, 0.0
    for i in pids:
        r = decompose(model, pool, i)
        m = r.pop("mean_shift")
        ref = shift.mean_shift(torch.tensor([i], device=pool.device)).float().cpu()
        worst = max(worst, float((m - ref).norm() / max(float(ref.norm()), 1e-12)))
        per_pert[names[i]] = {**r, "held_out": i in held_out}
    if worst > SHIFT_TOL:
        raise SystemExit(f"GATE FAILED (c): decomposition mean shift differs from the wrapper's by {worst:.2g} relative")

    def summary(sel: list[str]) -> dict:
        keys = [k for k in per_pert[sel[0]] if k != "held_out"]
        return {k: {"median": float(np.median([per_pert[n][k] for n in sel])),
                    "q10": float(np.quantile([per_pert[n][k] for n in sel], 0.1)),
                    "q90": float(np.quantile([per_pert[n][k] for n in sel], 0.9))} for k in keys} | {"n": len(sel)}

    held = [n for n, v in per_pert.items() if v["held_out"]]
    report = {"experiment": args.experiment, "arm": bundle["arm"], "n_pool": int(len(pool)), "dim": int(bundle["dim"]),
              "gate_c_max_rel_diff": worst,
              "summary": {"held_out_pairs": summary(held) if held else None, "all": summary(list(per_pert))},
              "per_pert": per_pert}
    (exp / "reports").mkdir(parents=True, exist_ok=True)
    (exp / "reports" / f"{DECOMP}.json").write_text(json.dumps(report, indent=1))
    s = report["summary"]["held_out_pairs"] or report["summary"]["all"]
    logger.info("%s: shift_share median %.3f [q10 %.3f, q90 %.3f], rel_shift %.3f, rel_shape %.3f over %d perturbations",
                args.experiment, s["shift_share"]["median"], s["shift_share"]["q10"], s["shift_share"]["q90"],
                s["rel_shift"]["median"], s["rel_shape"]["median"], s["n"])


# ---- 2. scoring ---------------------------------------------------------------------------------- #
def run_score(args) -> None:
    ARMS, ENCODERS, SEEDS = tuple(args.arms), tuple(args.encoders), tuple(args.seeds)
    root = Path(args.output_root)
    cache = load_cache(Path(args.data_dir) / args.artifact)
    sc = round16.round10.Scorer(cache)
    pairs = sc.pairs
    js = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    run = lambda a, e, s: root / round16.run_exp(a, e, s) / "reports"  # noqa: E731

    def scored(a, e, s, sfx):
        z = np.load(run(a, e, s) / f"profiles_transition{sfx}.npz", allow_pickle=True)
        out = sc.score({str(k): q for k, q in zip(z["pair_names"], z["pair_profiles"])}, z["control_profile"])
        ref = js(run(a, e, s) / f"effect_size{sfx}.json")["per_pert"]
        worst = max(abs(out["measured"][k]["delta_r"] - ref[k]) for k in pairs)
        if worst > REPRO_TOL:
            raise SystemExit(f"GATE FAILED ({'a' if not sfx else 'b'}): {a} {e} s{s}{sfx} does not reproduce "
                             f"effect_size{sfx}.json (max |diff| {worst:.2g})")
        return out

    S = {(a, e, v): [scored(a, e, s, "" if v == "full" else "_shift") for s in SEEDS]
         for a in ARMS for e in ENCODERS for v in ("full", "shift")}
    P = {(a, e, v): [js(run(a, e, s) / f"calibration_transition{'' if v == 'full' else '_shift'}.json") for s in SEEDS]
         for a in ARMS for e in ENCODERS for v in ("full", "shift")}
    D = {(a, e): [js(run(a, e, s) / f"{DECOMP}.json") for s in SEEDS] for a in ARMS for e in ENCODERS}
    logger.info("gates (a), (b) passed: full and shift profiles reproduce their effect-size reports")

    def vec(a, v, conv="measured", key="delta_r", encs=ENCODERS):
        return np.mean([[np.mean([r[conv][k][key] for r in S[(a, e, v)]]) for k in pairs] for e in encs], axis=0)

    def pop(a, v, key, encs=ENCODERS):
        return np.mean([[np.mean([r["per_pert"][k][key] for r in P[(a, e, v)]]) for k in pairs] for e in encs], axis=0)

    idx = resample_indices(len(pairs), args.n_boot, 0)
    pi = lambda x: percentile_interval(x, idx, args.alpha)  # noqa: E731

    # primary: full - shift on Δr, measured convention, pooled over encoders; one family of four
    fam = maxt_family({a: vec(a, "full") - vec(a, "shift") for a in ARMS}, idx, args.alpha)
    for a, c in fam["contrasts"].items():
        c["verdict"] = round16.verdict(c["diff"], *c["ci_simultaneous"])
        c["full_mean"], c["shift_mean"] = float(vec(a, "full").mean()), float(vec(a, "shift").mean())
    verdicts = {a: c["verdict"] for a, c in fam["contrasts"].items()}
    if all(v == "no measurable work" for v in verdicts.values()):
        reading = ("on the mean response every round-16 transition reduces to its mean shift: the shape part does "
                   "no measurable work in any arm, so the four forms could not differ on this endpoint")
    else:
        reading = "; ".join(f"{a}: shape part {v}" for a, v in verdicts.items())
    fam["reading"] = reading

    secondary = {
        "endpoints_pooled": {a: {conv: {k: {"full": pi(vec(a, "full", conv, k)), "shift": pi(vec(a, "shift", conv, k)),
                                            "full_minus_shift": pi(vec(a, "full", conv, k) - vec(a, "shift", conv, k))}
                                        for k in KEYS} for conv in CONVS} for a in ARMS},
        "per_encoder": {e: {a: {conv: {k: pi(vec(a, "full", conv, k, (e,)) - vec(a, "shift", conv, k, (e,)))
                                       for k in KEYS} for conv in CONVS} for a in ARMS} for e in ENCODERS},
        "population_pooled": {a: {k: {"full": pi(pop(a, "full", k)), "shift": pi(pop(a, "shift", k)),
                                      "full_minus_shift": pi(pop(a, "full", k) - pop(a, "shift", k))}
                                  for k in POP} for a in ARMS},
        "decomposition": {e: {a: {grp: {k: float(np.mean([d["summary"][grp][k]["median"] for d in D[(a, e)]]))
                                        for k in D[(a, e)][0]["summary"][grp] if k != "n"}
                                  for grp in ("held_out_pairs", "all")} for a in ARMS} for e in ENCODERS},
    }
    out = {"protocol": __doc__, "pairs": pairs, "n_boot": args.n_boot, "alpha": args.alpha, "margin": round16.MARGIN,
           "primary": fam, "secondary": secondary}
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))
    for a, c in fam["contrasts"].items():
        lo, hi = c["ci_simultaneous"]
        logger.info("%-4s full %.3f  shift %.3f  diff %+.4f  simultaneous [%+.4f, %+.4f]  %s",
                    a, c["full_mean"], c["shift_mean"], c["diff"], lo, hi, c["verdict"])
    logger.info("reading: %s", reading)
    logger.info("wrote %s", args.out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decompose", action="store_true", help="decompose one trained transition (needs its checkpoint)")
    mode.add_argument("--score", action="store_true", help="score all 48 runs from their reports")
    p.add_argument("--experiment", help="--decompose: the run, e.g. norman_r16_aff_joint_s0")
    p.add_argument("--output-root", default="output")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--artifact", default="norman2019")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit-pool", type=int, default=None, help="smoke only: first N control latents")
    p.add_argument("--limit-perts", type=int, default=None, help="smoke only: N held-out and N other perturbations")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default="output/round16_shift_vs_matrix.json")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS), help="smoke only; the protocol uses all four")
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS),
                   help="smoke only; the protocol uses all four")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="smoke only; the protocol uses 0 1 2")
    args = p.parse_args()
    if args.decompose:
        if not args.experiment:
            p.error("--decompose needs --experiment")
        run_decompose(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
