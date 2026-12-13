"""Which mistake does each metric notice? Damage real cells in one known way and score the result.

A metric is easiest to understand from the mistakes it catches and the ones it misses. For each
held-out pair, one random half of its measured cells plays the prediction and is scored against the
other half. That untouched half is the "perfect" row. Every other row applies one deliberate change
to it, so any movement in a score is caused by that change alone:

    half the effect    every cell is moved halfway back toward the control average
    effect doubled     every cell is moved by the pair's whole effect once more
    wrong genes        the pair's effect is dealt to the genes in a random order
    one average cell   every cell is replaced by the average cell
    too narrow         each cell's distance from the average is halved
    too wide           each cell's distance from the average is multiplied by 1.5
    genes unlinked     each gene's values are shuffled across cells on their own, which keeps every
                       gene's distribution and destroys how genes vary together
    no effect          unperturbed control cells in place of a prediction

The two mean-effect scores use the predicted cells' average; the four population scores use the
cells. Pairs, genes, cell numbers and the metrics themselves are those of every model in the ledger.
Moving or stretching cells can give expression values a real cell cannot have, such as values below
zero. That is fine for testing a metric and would not be fine for a model.

Coverage asks how many measured cells fall inside the predicted middle 80%. The second table repeats
it for other shares than 80%, to show what the choice of level changes.

Nothing is trained. About a minute on a laptop.

Usage
-----
    python examples/perturbation_response/29_what_the_metrics_see.py --out output/what_the_metrics_see.json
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
from ssllab.eval.calibration import energy_distance, interval_coverage, mean_wasserstein, spread_correlation
from ssllab.eval.effect_size import pearson

COLUMNS = ("delta_r", "e_p", "spread", "coverage", "wasserstein", "energy")
LEVELS = (0.5, 0.8, 0.95)  # shares of the predicted cells the coverage interval should hold


def score(pred, true, control_mean) -> dict[str, float]:
    """All six scores; the columns are already the pair's scored genes."""
    genes = range(true.shape[1])
    d_pred, d_true = pred.mean(0) - control_mean, true.mean(0) - control_mean
    return {
        "delta_r": pearson(d_pred, d_true),
        "e_p": float(np.linalg.norm(d_pred - d_true) / np.linalg.norm(d_true)),
        # Identical cells have no spread to rank; rounding error would otherwise be correlated.
        "spread": spread_correlation(pred, true, genes) if pred.std(0).max() > 1e-5 else float("nan"),
        "coverage": interval_coverage(pred, true, genes),
        "wasserstein": mean_wasserstein(pred, true, genes),
        "energy": energy_distance(pred, true, genes),
        **{f"coverage_{q:g}": interval_coverage(pred, true, genes, 0.5 - q / 2, 0.5 + q / 2) for q in LEVELS},
    }


def damaged(cells, control_mean, control_cells, rng) -> dict[str, np.ndarray]:
    """The untouched prediction and its damaged versions, one change each."""
    mean = cells.mean(0)
    effect = mean - control_mean
    return {
        "perfect": cells,
        "half the effect": cells - 0.5 * effect,
        "effect doubled": cells + effect,
        "wrong genes": cells - effect + rng.permutation(effect),
        "one average cell": np.repeat(mean[None], len(cells), axis=0),
        "too narrow": mean + 0.5 * (cells - mean),
        "too wide": mean + 1.5 * (cells - mean),
        "genes unlinked": np.column_stack([rng.permutation(column) for column in cells.T]),
        "no effect": control_cells,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--artifact", type=str, default="norman2019")
    p.add_argument("--n", type=int, default=200, help="cells drawn as the prediction, as for every model")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--min-test-cells", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    cache = load_cache(Path(args.data_dir) / args.artifact)
    X, de = cache.hvg_X, cache.de_genes["per_pert"]
    control = X[cache.is_control.astype(bool)]
    held_out = cache.split_combo == SPLIT_TEST

    per_pair: dict[str, dict[str, dict[str, float]]] = {}
    for pid, name in enumerate(str(n) for n in cache.pert_names):
        cells = np.where((cache.pert_id == pid) & held_out)[0]
        if name == "control" or name not in de or len(cells) < args.min_test_cells:
            continue
        top = [i for i in de[name]["top_idx"][: args.top_k] if i < X.shape[1]]
        T, C = X[cells][:, top], control[:, top]
        rng = np.random.default_rng([args.seed, pid])
        rows: dict[str, list[dict[str, float]]] = {}
        for _ in range(args.repeats):
            order = rng.permutation(len(T))
            a, b = T[order[: len(T) // 2]], T[order[len(T) // 2:]]
            pred = a[rng.integers(len(a), size=args.n)]
            for kind, cloud in damaged(pred, C.mean(0), C[rng.integers(len(C), size=args.n)], rng).items():
                rows.setdefault(kind, []).append(score(cloud, b, C.mean(0)))
        per_pair[name] = {kind: {c: float(np.mean([r[c] for r in rs])) for c in rs[0]} for kind, rs in rows.items()}

    kinds = list(next(iter(per_pair.values())))
    summary = {k: {c: float(np.mean([pair[k][c] for pair in per_pair.values()])) for c in next(iter(per_pair.values()))[k]} for k in kinds}
    print(f"{len(per_pair)} held-out pairs, {args.repeats} random halves each, {args.n} cells\n")
    print(f"{'prediction':18s}" + "".join(f"{c:>13s}" for c in COLUMNS))
    for k in kinds:
        print(f"{k:18s}" + "".join(f"{summary[k][c]:13.3f}" for c in COLUMNS))
    print(f"\n{'share of cells inside':22s}" + "".join(f"{f'middle {q:.0%}':>13s}" for q in LEVELS))
    for k in kinds:
        print(f"{k:22s}" + "".join(f"{summary[k][f'coverage_{q:g}']:13.3f}" for q in LEVELS))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"settings": vars(args), "summary": summary, "per_pair": per_pair}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
