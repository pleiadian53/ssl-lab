"""Score the same trained models on two gene lists: what the choice of genes decides.

Every metric in this study is computed on the twenty genes that respond most to a perturbation.
"Respond most" can be defined in two common ways, by the largest fold change or by the clearest
Wilcoxon rank test, and on sparse single-cell counts the two pick different genes. For each of the
twenty held-out pairs this script builds both lists from the measured cells and reports

- what the chosen genes look like: expression, size of the change, how many treated cells express
  them, and how many are significant against control;
- what each list does to a comparison: the effect-size correlation of the stored predictions of two
  models, three training runs each, with nothing retrained or generated again.

The lists here are ranked only, without the detection and significance checks that
``00_process_norman.py`` adds. On these twenty pairs the rank-test list is the same either way.

Usage (CPU, about a minute; needs the Norman cache and the stored reports of round 11):
    python examples/perturbation_response/30_what_the_gene_list_decides.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scanpy as sc

MODELS = {"our model, frozen encoder": "norman_r11_flow_hvg_s{}/reports/profiles_flow.npz",
          "conditional VAE": "norman_r11_vae_hvg_s{}/reports/profiles_vae.npz"}
RULES = {"largest fold change": "logfoldchanges", "clearest rank test": "scores"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/norman2019")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.output_dir)

    runs = {m: [np.load(out / path.format(s)) for s in range(3)] for m, path in MODELS.items()}
    pairs = [str(p) for p in next(iter(runs.values()))[0]["pair_names"]]
    cells = sc.read_h5ad(Path(args.data_dir) / "processed.h5ad")
    cells = cells[cells.obs.perturbation.isin(pairs + ["control"])].copy()
    sc.tl.rank_genes_groups(cells, "perturbation", groups=pairs, reference="control", method="wilcoxon")
    found, column = cells.uns["rank_genes_groups"], {g: i for i, g in enumerate(cells.var_names)}
    group, X = cells.obs.perturbation.astype(str).to_numpy(), cells.X.tocsr()
    control = np.asarray(X[group == "control"].mean(0)).ravel()

    genes = {rule: [] for rule in RULES}
    scores = {rule: {m: np.zeros((3, len(pairs))) for m in MODELS} for rule in RULES}
    for k, pair in enumerate(pairs):
        treated = X[group == pair]
        mean, detected = np.asarray(treated.mean(0)).ravel(), np.asarray((treated > 0).mean(0)).ravel()
        where = np.array([column[g] for g in found["names"][pair]])
        for rule, field in RULES.items():
            top = np.argsort(-np.abs(np.asarray(found[field][pair], dtype=float)), kind="stable")[: args.top_k]
            ix, significant = where[top], np.asarray(found["pvals_adj"][pair], dtype=float)[top] < 0.05
            genes[rule].append([mean[ix].mean(), np.abs(mean - control)[ix].mean(), np.median(detected[ix]), significant.mean()])
            for m in MODELS:
                for s in range(3):
                    assert str(runs[m][s]["pair_names"][k]) == pair
                    predicted = runs[m][s]["pair_profiles"][k]
                    scores[rule][m][s, k] = np.corrcoef((predicted - control)[ix], (mean - control)[ix])[0, 1]

    report = {"pairs": pairs, "average_expression_all_genes": float(control.mean()), "rules": {}}
    for rule in RULES:
        look = dict(zip(("expression", "change", "detected", "significant"), np.mean(genes[rule], 0).round(4).tolist()))
        sweep = {m: scores[rule][m].mean(1).round(4).tolist() for m in MODELS}
        report["rules"][rule] = {"genes": look, "delta_r_by_run": sweep}
        print(f"{rule}: {look}")
        for m, v in sweep.items():
            print(f"    {m}: {v}, spread between runs {max(v) - min(v):.3f}")
    (out / "what_the_gene_list_decides.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
