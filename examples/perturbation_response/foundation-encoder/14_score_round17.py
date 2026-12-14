#!/usr/bin/env python3
"""Score round 17: what does a learned encoder add over principal components?

This docstring is the pre-registered protocol. It was committed before the round's decoders and flows were
trained, and the code below implements it; a change to either after the first full run would be reported as a
deviation.

Question
--------
Every pipeline so far starts with a learned encoder that turns a cell into 256 numbers: our JEPA encoder,
frozen or trained further together with the decoder, or Geneformer. Principal component analysis gives 256
numbers per cell with no neural network at all: the weighted sums of the 5,000 panel genes that preserve as
much of the variation between cells as possible. This round puts those numbers through the same decoder and the
same flow. A learned encoder has to do better than that to justify its cost.

What was known when this was written: ``31_probe_floors.py`` had read 256 principal components with a linear map
at Δr 0.940 on the same 20 held-out pairs, against 0.852 for the frozen JEPA encoder. No decoder and no flow had
been trained on principal components.

Arms
----
All pipelines share the decoder recipe of round 11 (30 epochs, combo split, library size over the modeled genes)
and round 1's transport flow (``04_train_cond_flow.py --split combo --cond-type geneset --flow-base control
--coupling independent --epochs 60``, hidden width 256, learning rate 1e-3, no clipping), seeds 0, 1 and 2.

=========  =====================================================  =============================================
arm        encoder                                                runs
=========  =====================================================  =============================================
pca        256 principal components, fit on the combo split's     new: ``norman_gf_{dec,ceiling,flow}_pca_s{s}``
           training cells (``13_pca_store.py``), not rescaled
jepa       JEPA, pretrained and frozen                            round 14's, re-read
joint      JEPA start, trained further with the decoder           round 12's, re-read
random     random start, trained with the decoder (lr 1e-3);      round 13's ``random_lr3``, re-read
           the best pipeline so far
v2p        Geneformer V2-104M gene mean, projected to 256         round 14's ``v2_cell_p``, re-read
=========  =====================================================  =============================================

In the joint and random arms the decoder was trained together with the encoder; in the others on fixed vectors.
References: the conditioned NB-VAE of round 11 and the additive sum of single-gene effects.

Primary endpoint and decision rule
----------------------------------
**Full-pipeline Δr** under the measured control: the Pearson correlation of predicted and measured change over
each held-out pair's top 20 genes, averaged over the three seeds per pair and then over the 20 pairs.

One max-t family of two contrasts, each written so that a positive value means the learned encoder is better:

- ``frozen pretraining``: ``jepa − pca``
- ``joint training``: ``random − pca``

Joint paired bootstrap over the pairs, 10,000 resamples, seed 0, simultaneous 95% intervals
(``ssllab.eval.bootstrap.maxt_family``). At least 18 pairs must be finite in every arm. Per contrast:

- **the learned encoder adds** if the estimate is at least +0.02 and the interval lies wholly above 0;
- **the learned encoder is worse than principal components** if the interval lies wholly below 0;
- **not shown to add** otherwise; the interval then says how large an advantage can be ruled out.

Secondaries (percentile intervals on the same resamples, no verdicts)
---------------------------------------------------------------------
1. Every arm: pipeline and readout ceiling, Δr and the size-aware error e_p, under both control conventions;
   every learned arm minus ``pca`` on all of them; ``pca`` against the VAE and against additivity.
2. Population quality and calibration of the pipelines (``10_eval_calibration.py``): coverage, spread
   correlation, per-gene W1, joint energy distance; every learned arm minus ``pca``, and ``pca`` against the VAE.
3. Headroom: readout ceiling minus pipeline, per arm.
4. The linear readout of ``pca`` and ``jepa``, descriptive.
5. Sensitivity of the two primary contrasts to single pairs: the estimate and the plain percentile interval with
   each pair left out in turn, and the number of pairs on which the learned encoder is ahead. Rounds 13 and 15
   showed that one pair can widen every interval of a max-t family.

Gates (any failure stops the scoring)
-------------------------------------
(a) Every ceiling's identity arm scores above 0.999 and its roundtrip, recomputed from the saved profiles,
    reproduces ``ceiling.json`` within 1e-6.
(b) The new decoders record mode ``dec``, library size ``hvg``, the combo split, no cell limit, 30 epochs and the
    PCA store's content hash; the new flows are 256 wide with hidden width 256, learning rate 1e-3, no clipping,
    and read the same store.
(c) Every pipeline, re-read ones included, reproduces its ``effect_size.json`` within 1e-6, and every population
    report is normalized like the data and sampled at the same total count.
(d) The PCA store covers all 109,737 processed cells and was computed on this cache.
(e) A new flow whose epoch-mean loss ever exceeds twice its first epoch's is reported as diverged, and the arm
    as not trainable under this recipe.

Usage (on the pod, or locally after the fetch):
    python examples/perturbation_response/foundation-encoder/14_score_round17.py --output-root output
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
_SRC = _HERE.parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import cache_fingerprint, load_cache  # noqa: E402
from ssllab.embeddings import load_store  # noqa: E402
from ssllab.eval.bootstrap import maxt_family, percentile_interval, resample_indices  # noqa: E402

_spec = importlib.util.spec_from_file_location("gf07", _HERE / "07_score_comparison.py")
gf07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gf07)          # round 14's scorer: its Scorer and constants

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_CELLS, POP, KEYS, CONVS, _fail = gf07.N_CELLS, gf07.POP, gf07.KEYS, gf07.CONVS, gf07._fail
STORE = "embeddings/norman_pca256"
# arm -> (pipeline experiment, readout-ceiling experiment)
ARMS = {
    "pca": ("norman_gf_flow_pca_s{s}", "norman_gf_ceiling_pca_s{s}"),
    "jepa": ("norman_gf_flow_jepa_s{s}", "norman_gf_ceiling_jepa_s{s}"),
    "joint": ("norman_r12_flow_joint_s{s}", "norman_ceiling_r12_joint_s{s}"),
    "random": ("norman_r13_flow_random_lr3_s{s}", "norman_ceiling_r13_random_lr3_s{s}"),
    "v2p": ("norman_gf_flow_v2_cell_p_s{s}", "norman_gf_ceiling_v2_cell_p_s{s}"),
}
LEARNED = ("jepa", "joint", "random", "v2p")
PRIMARY = {"frozen pretraining": ("jepa", "pca"), "joint training": ("random", "pca")}
VAE, ADDITIVE = "norman_r11_vae_hvg_s{s}", "norman_additive"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-root", default="output")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--artifact", default="norman2019")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="smoke only; the protocol uses 0 1 2")
    p.add_argument("--smoke", action="store_true", help="smoke only: gate (b) ignores epochs and the cell limit")
    p.add_argument("--out", default="output/round17_compare.json")
    args = p.parse_args()
    root = Path(args.output_root)
    cache = load_cache(Path(args.data_dir) / args.artifact)
    sc = gf07.round10.Scorer(cache)
    pairs = sc.pairs

    def js(path: Path) -> dict:
        return json.loads(path.read_text())

    # ---- gate (d): the store ------------------------------------------------------------------ #
    store = load_store(root / STORE, expect_fingerprint=cache_fingerprint(cache))
    if store.width != 256 or store.n != N_CELLS or not np.array_equal(store.row_idx, np.arange(N_CELLS)):
        _fail(f"the PCA store is {store.width} wide and covers {store.n} rows")
    md5 = store.manifest["content_md5"]

    # ---- gate (b): the new runs' recipe -------------------------------------------------------- #
    flow_training = []
    for s in args.seeds:
        rep = js(root / f"norman_gf_dec_pca_s{s}/reports/coadapt.json")
        if rep.get("mode") != "dec" or rep.get("library_size") != "hvg" or rep.get("split") != "combo":
            _fail(f"pca s{s}: decoder records {rep.get('mode')!r}, {rep.get('library_size')!r}, {rep.get('split')!r}")
        if not args.smoke and (rep.get("limit") is not None or rep["config"]["epochs"] != 30):
            _fail(f"pca s{s}: decoder trained with limit {rep.get('limit')}, {rep['config']['epochs']} epochs")
        exp = root / ARMS["pca"][0].format(s=s)
        fl = torch.load(exp / "checkpoints/cond_flow.pt", map_location="cpu", weights_only=False)
        if fl["dim"] != 256 or fl["hidden"] != 256 or abs(fl.get("lr", 1e-3) - 1e-3) > 1e-12 or fl.get("grad_clip") is not None:
            _fail(f"pca s{s}: flow recipe dim {fl['dim']}, hidden {fl['hidden']}, lr {fl.get('lr')}, clip {fl.get('grad_clip')}")
        for what, src in (("decoder", rep.get("latent_source")), ("flow", fl.get("latent_source")),
                          ("ceiling", js(root / ARMS["pca"][1].format(s=s) / "reports/ceiling.json").get("latent_source"))):
            if (src or {}).get("content_md5") != md5:
                _fail(f"pca s{s}: the {what} did not read the PCA store")
        loss = np.array(js(exp / "reports/stage_b_flow.json")["history"]["cfm_loss"], float)
        flow_training.append({"seed": s, "final_loss": float(loss[-1]), "max_over_first": float(loss.max() / loss[0]),
                              "diverged": bool(loss.max() > 2 * loss[0])})
    if any(r["diverged"] for r in flow_training) and not args.smoke:
        Path(args.out).write_text(json.dumps({"not_trainable": True, "flow_training": flow_training}, indent=2))
        _fail("a PCA flow diverged: the arm is not trainable under this recipe")
    logger.info("gates (b), (d), (e) passed")

    # ---- gates (a), (c): every score, recomputed from the saved profiles ------------------------ #
    scored: dict[str, list[dict]] = {}

    def add(key: str, names, profiles, control, published: dict | float) -> None:
        out = sc.score({str(n): q for n, q in zip(names, profiles)}, control)
        got = {k: out["measured"][k]["delta_r"] for k in pairs}
        worst = (max(abs(got[k] - published[k]) for k in pairs) if isinstance(published, dict)
                 else abs(float(np.nanmean(list(got.values()))) - published))
        if worst > 1e-6:
            _fail(f"{key}: does not reproduce its published score (largest difference {worst:.2g})")
        scored.setdefault(key, []).append(out)

    def pipeline(key: str, exp: Path, kind: str, report: str) -> None:
        z = np.load(exp / f"reports/profiles_{kind}.npz", allow_pickle=True)
        add(key, z["pair_names"], z["pair_profiles"], z["control_profile"], js(exp / "reports" / report)["per_pert"])

    pops: dict[str, list[dict]] = {}
    depths = set()

    def population(key: str, path: Path) -> None:
        r = js(path)
        if r.get("normalize") != "data":
            _fail(f"{path}: not normalized like the data")
        depths.add(r["depth"])
        pops.setdefault(key, []).append(r["per_pert"])

    for arm, (flow, ceiling) in ARMS.items():
        for s in args.seeds:
            exp = root / flow.format(s=s)
            pipeline(f"pipeline_{arm}", exp, "flow", "effect_size.json")
            population(arm, exp / "reports/calibration_flow.json")
            c = js(root / ceiling.format(s=s) / "reports/ceiling.json")
            if c["arms"]["identity"]["mean_delta_r"] <= 0.999:
                _fail(f"identity arm, {arm} s{s}")
            z = np.load(root / ceiling.format(s=s) / "reports/ceiling_profiles.npz", allow_pickle=True)
            for rung in ("roundtrip", "linear"):
                add(f"{rung}_{arm}", z[f"{rung}__names"], z[f"{rung}__profiles"], z[f"{rung}__control"],
                    c["arms"][rung]["mean_delta_r"])
    for s in args.seeds:
        exp = root / VAE.format(s=s)
        pipeline("vae", exp, "vae", "effect_size_cvae.json")
        population("vae", exp / "reports/calibration_vae.json")      # the re-baseline's, at the pipelines' depth
    pipeline("additive", root / ADDITIVE, "additive", "effect_size_additive.json")
    if len(depths) != 1:
        _fail(f"population reports sampled at different depths: {sorted(depths)}")
    logger.info("gates (a), (c) passed")

    def per_pair(key: str, conv: str, metric: str) -> np.ndarray:
        return np.array([np.mean([r[conv][k][metric] for r in scored[key]]) for k in pairs])

    def pop(key: str, metric: str) -> np.ndarray:
        return np.array([np.mean([r[k][metric] for r in pops[key]]) for k in pairs])

    def pi(v: np.ndarray) -> dict:
        v = v[np.isfinite(v)]
        return {**percentile_interval(v, resample_indices(len(v), args.n_boot, 0), args.alpha), "n_pairs": int(len(v))}

    # ---- primary ------------------------------------------------------------------------------ #
    vec = {a: per_pair(f"pipeline_{a}", "measured", "delta_r") for a in ARMS}
    ok = np.all([np.isfinite(vec[a]) for a in ("pca", "jepa", "random")], axis=0)
    if ok.sum() < 18:
        _fail(f"only {int(ok.sum())} evaluable pairs")
    diffs = {name: vec[a][ok] - vec[b][ok] for name, (a, b) in PRIMARY.items()}
    fam = maxt_family(diffs, resample_indices(int(ok.sum()), args.n_boot, 0), args.alpha)
    kept = [k for k, good in zip(pairs, ok) if good]
    sensitivity = {}
    for name, c in fam["contrasts"].items():
        lo, hi = c["ci_simultaneous"]
        c["verdict"] = ("the learned encoder adds" if c["diff"] >= 0.02 and lo > 0
                        else "the learned encoder is worse than principal components" if hi < 0 else "not shown to add")
        d = diffs[name]
        sensitivity[name] = {"pairs_learned_ahead": int((d > 0).sum()), "n_pairs": len(d),
                             "leave_one_out": {k: pi(np.delete(d, i)) for i, k in enumerate(kept)}}

    # ---- secondaries -------------------------------------------------------------------------- #
    table = {key: {conv: {m: pi(per_pair(key, conv, m)) for m in KEYS} for conv in CONVS} for key in scored}
    contrasts = {f"{rung}: {a} − pca": {conv: {m: pi(per_pair(f"{rung}_{a}", conv, m) - per_pair(f"{rung}_pca", conv, m))
                                               for m in KEYS} for conv in CONVS}
                 for rung in ("pipeline", "roundtrip", "linear") for a in LEARNED}
    contrasts.update({f"pipeline: pca − {ref}": {conv: {m: pi(per_pair("pipeline_pca", conv, m) - per_pair(ref, conv, m))
                                                        for m in KEYS} for conv in CONVS} for ref in ("vae", "additive")})
    pop_table = {a: {m: pi(pop(a, m)) for m in POP} for a in pops}
    pop_contrasts = {f"{a} − pca": {m: pi(pop(a, m) - pop("pca", m)) for m in POP} for a in pops if a != "pca"}
    headroom = {a: pi(per_pair(f"roundtrip_{a}", "measured", "delta_r") - vec[a]) for a in ARMS}

    # ---- report ------------------------------------------------------------------------------- #
    print("PRIMARY: full-pipeline Δr, measured control, seeds averaged per pair")
    for name, c in fam["contrasts"].items():
        s_, (lo, hi) = sensitivity[name], c["ci_simultaneous"]
        print(f"  {name:20s} {PRIMARY[name][0]} − pca: {c['diff']:+.4f} simultaneous [{lo:+.4f}, {hi:+.4f}], ahead on "
              f"{s_['pairs_learned_ahead']}/{s_['n_pairs']}: {c['verdict']}")
    print(f"  max-t critical value {fam['critical_value']:.3f}\n")
    print(f"  {'':10s}{'pipeline':>9s}{'e_p':>7s}{'ceiling':>9s}{'linear':>8s}{'coverage':>10s}{'spread':>8s}{'W1':>7s}{'energy':>8s}")
    for a in (*ARMS, "vae", "additive"):
        key = f"pipeline_{a}" if a in ARMS else a
        row = [table[key]["measured"][m]["mean"] for m in KEYS]
        row += [table[f"{r}_{a}"]["measured"]["delta_r"]["mean"] if a in ARMS else np.nan for r in ("roundtrip", "linear")]
        row += [pop_table[a][m]["mean"] if a in pops else np.nan for m in POP]
        print(f"  {a:10s}" + "".join(f"{v:{w}.3f}" for v, w in zip(row, (9, 7, 9, 8, 10, 8, 7, 8))))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "protocol": "foundation-encoder/14_score_round17.py docstring", "seeds": args.seeds, "smoke": args.smoke,
        "pairs": pairs, "n_boot": args.n_boot, "alpha": args.alpha, "store": store.manifest,
        "primary": {"endpoint": "full-pipeline Δr, measured control", "arms": {a: float(np.mean(v[ok])) for a, v in vec.items()},
                    "contrast_arms": PRIMARY, **fam, "sensitivity": sensitivity},
        "secondary": {"table": table, "contrasts": contrasts, "population": pop_table, "population_contrasts": pop_contrasts,
                      "headroom": headroom, "flow_training": flow_training},
        "per_pair": {key: dict(zip(pairs, per_pair(key, "measured", "delta_r").tolist())) for key in scored},
    }, indent=2, default=float))
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
