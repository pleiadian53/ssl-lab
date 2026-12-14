"""Read two questions from the same cell vectors, and measure what the answers are worth.

An encoder turns a cell into 256 numbers. Put a small linear model, a head, on top and it can be
asked a question. This script asks two:

- which perturbation did this cell receive? A logistic regression over the treated cells, scored by
  its accuracy on cells it was not fitted to;
- what does the perturbation do? A ridge regression to the expression of 5,000 genes, fitted on the
  training cells and scored by the effect-size correlation on the twenty held-out gene pairs.

A score means little alone, so the same two heads are fitted to vectors nobody trained: the same
encoder with random weights, random sums of the genes, and 256 principal components. Two more floors
come from the questions themselves: always giving the most common answer, and shuffled answers.

Each set of vectors is scaled to unit average spread, and the penalty of the logistic regression is
chosen on a quarter of its own training cells, so that no set is favored by its scale.

Usage (CPU, roughly half an hour, most of it spent encoding 110,000 cells three times):
    python examples/perturbation_response/31_probe_floors.py
Writes output/probe_floors.json.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ssllab.checkpoint import load_jepa, random_jepa_like  # noqa: E402
from ssllab.data.perturbseq import (  # noqa: E402
    DEFAULT_N_TOKENS, SPLIT_TEST, SPLIT_TRAIN, load_cache, make_gene_partition)
from ssllab.embeddings import JepaSource  # noqa: E402
from ssllab.eval.bootstrap import percentile_interval, resample_indices  # noqa: E402
from ssllab.eval.collapse import effective_rank  # noqa: E402

WIDTH, PENALTIES = 256, (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_ridge(Z, Y, lam=1.0):
    zm, ym = Z.mean(0), Y.mean(0)
    A = (Z - zm).astype("f8")
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y - ym))
    return W, ym - zm @ W


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/norman2019")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--pretrained", default="norman_stage_a/checkpoints/encoder.pt")
    ap.add_argument("--probe-train", type=int, default=20000)
    ap.add_argument("--probe-test", type=int, default=10000)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    out, device = Path(args.output_dir), torch.device("cpu")

    c = load_cache(Path(args.data_dir))
    X, pert, names = np.asarray(c.hvg_X), np.asarray(c.pert_id), [str(n) for n in c.pert_names]
    tok = c.manifest.get("tokenization", {})
    part = make_gene_partition(c.n_hvg, int(tok.get("n_tokens", DEFAULT_N_TOKENS)), int(tok.get("partition_seed", 0)))
    treated, control = ~c.is_control.astype(bool), X[c.is_control.astype(bool)].mean(0)
    fit = np.flatnonzero(c.split_combo == SPLIT_TRAIN)
    rng = np.random.default_rng(0)
    top = c.de_genes["per_pert"]
    pairs = {names[p]: np.flatnonzero((pert == p) & (c.split_combo == SPLIT_TEST))
             for p in np.unique(pert[c.split_combo == SPLIT_TEST])}
    pairs = {n: ix for n, ix in pairs.items() if n in top and len(ix)}

    def encode(model, path):
        return JepaSource(model, path, X, part, device, 1024).encode(np.arange(len(X))).numpy()

    pretrained = out / args.pretrained

    def untrained(seed):
        torch.manual_seed(seed)
        return encode(random_jepa_like(pretrained, device), pretrained)

    mean = X[fit].mean(0)
    vectors = {
        "pretrained encoder": lambda: encode(load_jepa(pretrained, device), pretrained),
        "untrained encoder, seed 0": lambda: untrained(0),
        "untrained encoder, seed 1": lambda: untrained(1),
        "random sums of genes, seed 0": lambda: (X - mean) @ np.random.default_rng(0).normal(size=(X.shape[1], WIDTH)).astype("f4"),
        "random sums of genes, seed 1": lambda: (X - mean) @ np.random.default_rng(1).normal(size=(X.shape[1], WIDTH)).astype("f4"),
        "256 principal components": lambda: PCA(WIDTH, svd_solver="randomized", random_state=0).fit(
            X[rng.choice(fit, min(20000, len(fit)), replace=False)]).transform(X),
    }

    def effect_size(Z, Y):
        W, b = fit_ridge(Z[fit], Y)
        r = []
        for name, ix in pairs.items():
            g = top[name]["top_idx"][:20]
            r.append(np.corrcoef(((Z[ix] @ W + b).mean(0) - control)[g], (X[ix].mean(0) - control)[g])[0, 1])
        return np.array(r)

    a = np.random.default_rng(1).permutation(np.flatnonzero(treated & (c.split_cells == SPLIT_TRAIN)))[: args.probe_train]
    b = np.random.default_rng(2).permutation(np.flatnonzero(treated & (c.split_cells == SPLIT_TEST)))[: args.probe_test]
    inner, held = a[len(a) // 4:], a[: len(a) // 4]

    def accuracy(Z, y):
        def score(C, rows, on):
            return LogisticRegression(C=C, max_iter=500).fit(Z[rows], y[rows]).score(Z[on], y[on])
        C = max(PENALTIES, key=lambda C: score(C, inner, held))
        return float(score(C, a, b)), C

    _, counts = np.unique(pert[a], return_counts=True)
    common = np.unique(pert[a])[counts.argmax()]
    every = np.flatnonzero(c.split_cells == SPLIT_TEST)
    report = {"held_out_pairs": len(pairs), "probe_cells": [len(a), len(b)], "perturbations": len(counts),
              "floors": {"uniform guess": 1 / len(counts), "most common perturbation": float((pert[b] == common).mean()),
                         "always 'untreated', if untreated cells are included": float((~treated[every]).mean())}, "vectors": {}}
    print(json.dumps(report["floors"], indent=1), flush=True)
    print(f"\n{'vectors':32s}{'which one?':>11s}{'penalty':>9s}{'what it does':>14s}{'rank':>7s}   effect minus pretrained, 95% interval, pairs above")
    for name, make in vectors.items():
        Z = make().astype("f4")
        Z = (Z - Z[fit].mean(0)) / Z[fit].std(0).mean()
        acc, C = accuracy(Z, pert)
        row = {"accuracy": acc, "penalty_C": C, "effect_size": float((r := effect_size(Z, X[fit])).mean()), "effect_size_per_pair": dict(zip(pairs, r.tolist())),
               "effective_rank": effective_rank(torch.from_numpy(Z[a[:8000]]))}
        if name == "pretrained encoder":
            mixed = pert.copy()
            mixed[a] = np.random.default_rng(3).permutation(pert[a])
            row["accuracy_shuffled"] = accuracy_shuffled = float(
                LogisticRegression(C=C, max_iter=500).fit(Z[a], mixed[a]).score(Z[b], pert[b]))
            row["effect_size_shuffled"] = float(effect_size(Z, X[fit][np.random.default_rng(3).permutation(len(fit))]).mean())
            reference = r
        else:
            lo, hi = percentile_interval(r - reference, resample_indices(len(r)))["ci"]
            row["effect_size_minus_pretrained"] = {"mean": float((r - reference).mean()), "ci": [float(lo), float(hi)],
                                                   "pairs_above": int((r > reference).sum())}
        report["vectors"][name] = row
        print(f"{name:32s}{acc:11.3f}{C:9.0e}{row['effect_size']:14.3f}{row['effective_rank']:7.0f}"
              + (f"   {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] {d['pairs_above']}/{len(pairs)}"
                 if (d := row.get("effect_size_minus_pretrained")) else ""), flush=True)
        if name == "pretrained encoder":
            print(f"{'  the same, answers shuffled':32s}{accuracy_shuffled:11.3f}{'':9s}{row['effect_size_shuffled']:14.3f}", flush=True)
        (out / "probe_floors.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
