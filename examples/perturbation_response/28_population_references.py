"""What would a perfect model score on the population metrics, and what would a useless one score?

Coverage, spread, W1 and energy distance (``ssllab.eval.calibration``) have no obvious scale. An
energy distance of 0.66 is neither good nor bad until it is placed between two references, and this
script measures both on the same held-out pairs and the same top-20 genes as every model:

    real cells      one random half of a pair's held-out cells plays the generated population and
                    is scored against the other half. The two halves are different cells from the
                    same population, so this is what a model that generated the right population
                    would score, with sampling noise included.
    control cells   unperturbed cells play the generated population. This is the prediction that
                    the perturbation does nothing.

Both draw 200 cells, the size of every model's generated population, through the same
``run_calibration_eval`` metrics. The real-cell reference repeats the random split 20 times.

Why coverage needs its own reference. The nominal target is 0.80, the mass of a central 80%
interval, and it is exact for a continuous quantity. Expression is not continuous: a gene that reads
zero in at least 10% of cells has an interval whose lower end is zero, and the interval then contains
every zero, not only the zeros above the 10th percentile. Such a gene is covered near 0.90 by its own
population. Section 2 of the output measures how many scored genes are like that and what each kind
contributes.

Two limits. The real-cell reference is slightly conservative, because it estimates a population from
half of a pair's cells, at most 200 drawn with replacement, and scores it on the other half, while a
model is scored on all of them. And it says nothing about the predicted mean response, whose own
noise floor is ``split_half_floor`` in ``ssllab.eval.interaction``.

Nothing is trained and no checkpoint is read. Intervals are percentile intervals from a bootstrap
over the pairs, 10,000 resamples with seed 0, after averaging the repeats within each pair.

Usage
-----
    python examples/perturbation_response/28_population_references.py --out output/population_references.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import SPLIT_TEST, load_cache
from ssllab.eval.bootstrap import percentile_interval, resample_indices
from ssllab.eval.calibration import energy_distance, interval_coverage, mean_wasserstein, spread_correlation

METRICS = {"coverage": interval_coverage, "spread": spread_correlation,
           "wasserstein": mean_wasserstein, "energy": energy_distance}


def score(pred, true) -> dict[str, float]:
    """The four production metrics; the columns are already the pair's scored genes."""
    genes = range(true.shape[1])
    return {k: f(pred, true, genes) for k, f in METRICS.items()}


def mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main() -> None:
    p = argparse.ArgumentParser(description="Real-cell and control-cell references for the population metrics.")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--artifact", type=str, default="norman2019")
    p.add_argument("--n", type=int, default=200, help="cells drawn as the generated population, as for every model")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--min-test-cells", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    cache = load_cache(Path(args.data_dir) / args.artifact)
    names = [str(n) for n in cache.pert_names]
    X, de = cache.hvg_X, cache.de_genes["per_pert"]
    control = X[cache.is_control.astype(bool)]
    held_out = cache.split_combo == SPLIT_TEST

    real, ctrl, by_gene = {}, {}, {"zero": [], "other": []}
    for pid, name in enumerate(names):
        cells = np.where((cache.pert_id == pid) & held_out)[0]
        if name == "control" or name not in de or len(cells) < args.min_test_cells:
            continue
        top = [i for i in de[name]["top_idx"][: args.top_k] if i < X.shape[1]]
        T, C = X[cells][:, top], control[:, top]
        rng = np.random.default_rng([args.seed, pid])
        real_rows, ctrl_rows = [], []
        for _ in range(args.repeats):
            order = rng.permutation(len(T))
            a, b = T[order[: len(T) // 2]], T[order[len(T) // 2:]]
            pred = a[rng.integers(len(a), size=args.n)]
            real_rows.append(score(pred, b))
            ctrl_rows.append(score(C[rng.integers(len(C), size=args.n)], T))
            starts_at_zero = np.quantile(pred, 0.1, axis=0) == 0
            for g, z in enumerate(starts_at_zero):
                by_gene["zero" if z else "other"].append(interval_coverage(pred, b, [g]))
        real[name], ctrl[name] = mean_rows(real_rows), mean_rows(ctrl_rows)

    boot = resample_indices(len(real), 10_000, 0)
    summary = {}
    print(f"\n1. References over {len(real)} held-out pairs, {args.repeats} repeats, {args.n} cells drawn\n")
    for label, table in (("real cells", real), ("control cells", ctrl)):
        summary[label] = {}
        for k in METRICS:
            v = np.array([row[k] for row in table.values()])
            lo, hi = percentile_interval(v, boot)["ci"]
            summary[label][k] = {"mean": float(v.mean()), "interval": [float(lo), float(hi)],
                                 "min_pair": float(v.min()), "max_pair": float(v.max())}
            print(f"  {label:14s} {k:12s} {v.mean():.3f} [{lo:.3f}, {hi:.3f}]   pairs {v.min():.3f} to {v.max():.3f}")

    n_zero, n_other = len(by_gene["zero"]), len(by_gene["other"])
    summary["coverage_by_gene_kind"] = {
        "share_starting_at_zero": n_zero / (n_zero + n_other),
        "coverage_starting_at_zero": float(np.mean(by_gene["zero"])),
        "coverage_other": float(np.mean(by_gene["other"])),
    }
    s = summary["coverage_by_gene_kind"]
    print("\n2. Why real cells cover more than 0.80\n")
    print(f"  genes whose interval starts at zero   {s['share_starting_at_zero']:.1%} of scored genes, "
          f"covered {s['coverage_starting_at_zero']:.3f}")
    print(f"  all other genes                       covered {s['coverage_other']:.3f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"settings": vars(args), "summary": summary,
                                              "per_pair": {"real cells": real, "control cells": ctrl}}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
