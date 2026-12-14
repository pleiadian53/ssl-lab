#!/usr/bin/env python3
"""Write each cell's 256 leading principal components as an embedding store.

**Why.** Every encoder in this project turns a cell's expression of 5,000 genes into a short vector. Principal
component analysis does the same without any learning objective of its own: it picks the 256 weighted sums of
genes that preserve as much of the variation between cells as possible. Round 17 gives these vectors to the
same decoder and the same flow as every other encoder, to see what a learned encoder adds.

**What is computed.** The input is the matrix every encoder of ours reads, log-normalized expression of the
5,000 panel genes. The mean and the components are fit on the combo split's training cells only
(``split_combo == 0``), the cells the decoder and the flow train on, so the held-out pairs do not shape the
coordinates they are scored in. Every cell is then projected. The components are exact (eigendecomposition of
the covariance in float64) and are not rescaled, the same convention as the projections of Geneformer's
embeddings in rounds 14 and 15 (``05_project_store.py``).

Needs about 15 GB of memory. Runs on the pod, as the first step of round 17.

Usage (from the repo root):
    python examples/perturbation_response/foundation-encoder/13_pca_store.py --out output/embeddings/norman_pca256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[3] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ssllab.data.perturbseq import SPLIT_TRAIN, TOKENS_NPZ, cache_fingerprint_from_dir  # noqa: E402
from ssllab.embeddings import provenance, write_store  # noqa: E402
from ssllab.embeddings.project import fit_pca  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--artifact", default="norman2019")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--out", default="output/embeddings/norman_pca256")
    args = ap.parse_args()

    cache_dir = Path(args.data_dir) / args.artifact
    with np.load(cache_dir / TOKENS_NPZ, allow_pickle=True) as z:
        X, split = z["hvg_X"].astype(np.float32), z["split_combo"]
    fit_rows = np.flatnonzero(split == SPLIT_TRAIN)
    mean, comps, evals = fit_pca(X[fit_rows], args.k)

    step = 8192
    Z = np.concatenate([((X[i:i + step] - mean) @ comps.T).astype(np.float32) for i in range(0, len(X), step)])
    share = float(evals[:args.k].sum() / evals.sum())
    store = write_store(args.out, Z, np.arange(len(X), dtype=np.int64),
                        source="pca", dataset_fingerprint=cache_fingerprint_from_dir(cache_dir),
                        model=f"{args.k} principal components of log-normalized expression, {X.shape[1]} genes",
                        fit_rows="combo split, training cells (split_combo == 0)", n_fit_rows=int(len(fit_rows)),
                        explained_variance_share=share, **provenance(__file__))
    np.savez(Path(args.out) / "projection.npz", mean=mean, components=comps, eigenvalues=evals)
    print(json.dumps({k: store.manifest[k] for k in ("width", "n", "n_fit_rows", "explained_variance_share", "content_md5")}))


if __name__ == "__main__":
    main()
