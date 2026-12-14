"""Draw round-17-by-pair.svg: for each held-out gene pair, how far two learned encoders sit from principal components.

Both panels show the same difference: the pair's delta-correlation from the full pipeline on a learned encoder,
minus the one from the same pipeline on 256 principal components, each averaged over three seeds. The numbers sit
in round17_by_pair.json; `--prepare` rebuilds that file from output/round17_compare.json, which
foundation-encoder/14_score_round17.py writes.

Usage: python examples/perturbation_response/docs/results/assets/make_round17_figure.py [--prepare]
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "docs/images"))
import make_readme_figures as fig  # noqa: E402

DATA = HERE / "round17_by_pair.json"
ARMS = [("jepa", "JEPA, pretrained and frozen"), ("random", "Trained with the decoder, from random weights")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    if ap.parse_args().prepare:
        per_pair = json.loads((ROOT / "output/round17_compare.json").read_text())["per_pair"]
        DATA.write_text(json.dumps({a: per_pair[f"pipeline_{a}"] for a in ("pca", "jepa", "random")}, indent=1) + "\n")
    d = json.loads(DATA.read_text())
    diff = {a: {p: d[a][p] - d["pca"][p] for p in d["pca"]} for a, _ in ARMS}
    pairs = sorted(d["pca"], key=lambda p: diff["jepa"][p])
    top, step = 128, 22
    bottom = top + step * (len(pairs) - 1) + 14
    fig.rect(0, 0, fig.W, bottom + 78, "surface", 12)
    fig.text(24, 34, "Each learned encoder compared with principal components, pair by pair", "ink", 20, 650, "start")
    fig.rect(24, 52, 912, bottom + 10, "card", 10)
    for i, p in enumerate(pairs):
        fig.text(176, top + step * i + 4.5, p, "ink2", 13, 400, "end")
    for (arm, title), x0 in zip(ARMS, (196, 572)):
        x1 = x0 + 340
        def px(v): return x0 + (x1 - x0) * (v + .65) / .8
        fig.text(x0, 82, title, "ink", 15, 650, "start")
        ahead = sum(v > 0 for v in diff[arm].values())
        fig.text(x0, 102, f"ahead of principal components on {ahead} of {len(pairs)} pairs", "ink2", 13, 400, "start")
        for v in (-.6, -.4, -.2, 0):
            fig.line(px(v), top - 12, px(v), bottom, "curve" if v == 0 else "grid", 1.6 if v == 0 else 1)
            fig.text(px(v), bottom + 18, f"{v:g}".replace("-", "−"), "ink2", 13)
        fig.text((x0 + x1) / 2, bottom + 42, "difference in Δr (0 = principal components)", "ink2", 13)
        for i, p in enumerate(pairs):
            y, v = top + step * i, diff[arm][p]
            fig.line(px(0), y, px(v), y, "gens", 2)
            fig.o.append(f'<circle class="gen" cx="{px(v):.1f}" cy="{y}" r="5"><title>{p}: {v:+.3f}</title></circle>')
    means = {a: sum(diff[a].values()) / len(pairs) for a, _ in ARMS}
    fig.save(os.path.relpath(HERE / "round-17-by-pair.svg", fig.HERE), bottom + 78,
             "Difference in effect-size correlation between the pipeline on a learned encoder and the pipeline on principal components, for twenty "
             f"held-out gene pairs. JEPA, frozen: mean {means['jepa']:+.3f}, lowest {min(diff['jepa'].values()):+.3f} on {pairs[0]}. "
             f"Trained with the decoder from random weights: mean {means['random']:+.3f}, between {min(diff['random'].values()):+.3f} "
             f"and {max(diff['random'].values()):+.3f}.")


if __name__ == "__main__":
    main()
