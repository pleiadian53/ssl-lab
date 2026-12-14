# Round 17 — what does a learned encoder add over principal components?

*Part of [the results ledger](index.md), which holds the standing verdict, the scoreboard and the settings every round shares. Previous: [round 16](round-16-transition-form.md).*

> **Status.** Every result on this page is final. The protocol ran as committed, with no amendment.

**What changed.** Every pipeline in this ledger begins with a learned encoder, a network that turns the expression of 5,000 genes in one cell into a vector of 256 numbers. This round replaces that network with **principal component analysis** (PCA), a direct calculation. Each of its 256 numbers is a weighted sum of the genes, with the weights chosen so that the 256 sums together preserve as much of the variation between cells as any 256 such sums can. The decoder, the transport flow, the data and the scoring stay the same.

**Why this question.** A learned encoder costs training time, design decisions and, for a foundation model, many millions of other cells. It should give something in return that a calculation of a few minutes does not. A first look with a linear probe suggested that this is a demanding comparison: a linear map reads the perturbation effect from 256 principal components at a $\Delta r$ of $0.940$, against $0.852$ from the frozen JEPA encoder ([Chapter 9a of the methodology series](../../../../docs/experimental-method/09a-probes-and-weak-instruments.md)). A probe is handed the vectors of real held-out cells, though. Whether the advantage survives when the flow has to *predict* those vectors is what this round measures.

## Experimental settings

**The new arm.** `pca` uses 256 principal components of log-normalized expression. They are computed exactly, from the covariance matrix of the 5,000 genes over the 96,322 training cells of the `combo` split, so no held-out pair influences them. Every cell is then projected onto them, without rescaling. The 256 components keep $25.4\%$ of the variance of the training cells. Most of the rest is spread thinly over thousands of directions, as one would expect of counting noise in sparse data.

**The arms it is compared with** were trained in earlier rounds and are re-read here. All vectors are 256 wide.

| arm | encoder | decoder | from |
|---|---|---|---|
| `pca` | 256 principal components | trained on the fixed vectors | new |
| `jepa` | JEPA, pretrained and then frozen | trained on the fixed vectors | [round 14](round-14-foundation-encoder.md) |
| `v2p` | frozen Geneformer V2-104M, mean over genes, projected to 256 | trained on the fixed vectors | [round 14](round-14-foundation-encoder.md) |
| `joint` | JEPA start, trained further with the decoder | trained together with the encoder | [round 12](round-12-coadaptation.md) |
| `random` | random start, trained with the decoder at encoder learning rate $10^{-3}$ | trained together with the encoder | [round 13](round-13-random-start.md) |

The references are the conditioned NB-VAE of [round 11](round-11-library-size.md) and the additive sum of the two single-gene effects.

- **Decoder.** Round 11's count decoder, 30 epochs on the `combo` split, with the library size counted over the modeled genes.
- **Flow.** Round 1's transport flow from control cells to perturbed cells: gene-set condition, independent coupling, hidden width 256, 60 epochs, learning rate $10^{-3}$.
- **Seeds.** 0, 1 and 2 for every arm.
- **Scoring.** The 20 held-out pairs, the top 20 genes of each, 200 generated cells per pair, and both control conventions of [round 10](round-10-control-reference.md). Numbers below use the measured control unless they say otherwise.
- **Compute.** About 35 minutes on one A40 GPU, including the components, an on-pod smoke run and the scoring.
- **Gates, all passed.** The vectors cover all 109,737 cells and were computed on the same cache as every other arm. Reading our own encoder through the same code path reproduced round 11's published readout ceilings on all three seeds. Every pipeline reproduced its stored $\Delta r$ within $10^{-6}$ from its saved profiles. No flow diverged.

## The pre-committed endpoint

The protocol is the docstring of [`14_score_round17.py`](../../foundation-encoder/14_score_round17.py), committed before any decoder or flow was trained on the components. The primary endpoint is the full pipeline's $\Delta r$, with seeds averaged per pair. One max-$t$ family holds two contrasts, written so that a positive value favors the learned encoder:

- **frozen pretraining:** `jepa` minus `pca`;
- **joint training:** `random` minus `pca`, the best pipeline so far against the components.

The learned encoder *adds* if it is ahead by at least $0.02$ with a simultaneous 95% interval wholly above zero. It is *worse than principal components* if the interval lies wholly below zero. Otherwise it is *not shown to add*, and the interval says how large an advantage is ruled out.

## Verdict: neither learned encoder is shown to add

| contrast, full-pipeline $\Delta r$ | learned | `pca` | difference | simultaneous 95% interval | pairs ahead | verdict |
|---|---|---|---|---|---|---|
| frozen pretraining, `jepa` − `pca` | $0.830$ | $0.925$ | $-0.095$ | $[-0.208, +0.019]$ | 1 of 20 | not shown to add |
| joint training, `random` − `pca` | $0.921$ | $0.925$ | $-0.003$ | $[-0.022, +0.015]$ | 8 of 20 | not shown to add |

The max-$t$ critical value is $3.625$. The three seeds of the new pipeline score $0.924$, $0.930$ and $0.921$.

![Two panels with one row per held-out gene pair, showing the difference in effect-size correlation between a learned encoder and principal components. The frozen JEPA encoder is behind on 19 of 20 pairs, by 0.586 on OSR2+UBASH3B and by 0.30 on FOSB+UBASH3B. The encoder trained with the decoder from random weights stays within 0.04 of principal components on all pairs but PLK4+STIL, where it is 0.08 behind.](assets/round-17-by-pair.svg)

***Figure 1.** The two contrasts of the primary endpoint, one gene pair per row. Both panels use the same scale.*

The two contrasts share a verdict, and Figure 1 shows how different they are.

**Joint training ties the components.** The two pipelines agree closely on almost every pair, and the interval is narrow: it rules out an advantage of the learned encoder larger than about $0.015$. Leaving out any one pair keeps the difference between $-0.006$ and $+0.001$.

**The frozen JEPA encoder is behind on 19 of 20 pairs, and the size of the gap varies a great deal.** It is below $0.06$ on 15 of the pairs and reaches $0.586$ on OSR2+UBASH3B. That pair alone makes the family's interval wide enough to reach above zero. Without it the difference is $-0.069$ $[-0.108, -0.037]$, and no other pair moves it as much. These leave-one-out intervals are unadjusted and carry no verdict.

## Secondary results

Everything in this section was planned and carries no verdict. Intervals are 95% percentile intervals over the pairs, unadjusted for their number.

**The whole table.** The readout ceiling hands the decoder real held-out cells, and the linear readout hands the same vectors to a linear map. For `pca` it is $0.944$ here and $0.940$ in the first look above, which estimated the components approximately from 20,000 cells.

| arm | pipeline $\Delta r$ | $e_p$ ↓ | readout ceiling | linear readout | coverage | spread_r ↑ | $W_1$ ↓ | energy ↓ |
|---|---|---|---|---|---|---|---|---|
| **`pca`** | $0.925$ | $0.442$ | $0.955$ | $0.944$ | $0.785$ | $0.661$ | $0.304$ | $0.500$ |
| `random` | $0.921$ | $0.461$ | $0.961$ | $0.951$ | $0.811$ | $0.738$ | $0.304$ | $0.478$ |
| `joint` | $0.900$ | $0.472$ | $0.936$ | $0.916$ | $0.797$ | $0.701$ | $0.315$ | $0.564$ |
| `v2p` | $0.866$ | $0.539$ | $0.909$ | $0.893$ | $0.761$ | $0.680$ | $0.370$ | $0.750$ |
| `jepa` | $0.830$ | $0.578$ | $0.863$ | $0.852$ | $0.774$ | $0.673$ | $0.402$ | $0.895$ |
| conditioned NB-VAE | $0.939$ | $0.455$ | | | $0.776$ | $0.819$ | $0.262$ | $0.355$ |
| additive reference | $0.961$ | $0.289$ | | | | | | |

**Every learned encoder minus the components**, through the full pipeline. A positive $\Delta r$ and a negative $e_p$ favor the learned encoder.

| contrast | $\Delta r$ | $e_p$ | $\Delta r$, own control | $e_p$, own control |
|---|---|---|---|---|
| `random` − `pca` | $-0.003$ $[-0.014, +0.006]$ | $+0.020$ $[+0.001, +0.039]$ | $-0.001$ $[-0.012, +0.009]$ | $-0.002$ $[-0.024, +0.019]$ |
| `joint` − `pca` | $-0.025$ $[-0.049, -0.009]$ | $+0.030$ $[+0.003, +0.059]$ | $-0.028$ $[-0.057, -0.009]$ | $+0.031$ $[-0.003, +0.071]$ |
| `v2p` − `pca` | $-0.059$ $[-0.109, -0.026]$ | $+0.097$ $[+0.046, +0.141]$ | $-0.051$ $[-0.099, -0.021]$ | $+0.146$ $[+0.093, +0.197]$ |
| `jepa` − `pca` | $-0.095$ $[-0.162, -0.044]$ | $+0.137$ $[+0.083, +0.185]$ | $-0.082$ $[-0.150, -0.037]$ | $+0.187$ $[+0.108, +0.265]$ |

**Populations are where joint training keeps an edge.** The spread correlation asks whether the genes that vary most from cell to cell in the measured population also vary most in the generated one. There `random` is ahead of `pca` by $0.077$ $[+0.048, +0.105]$, and its coverage is $0.026$ $[+0.015, +0.038]$ higher, closer to the $0.835$ that real cells score. Per-gene $W_1$ and energy distance are level. The frozen encoders generate populations further from the real ones than `pca` does, by $0.395$ in energy distance for `jepa` and $0.250$ for `v2p`.

**Against the references.** In $\Delta r$ and $e_p$ the components pipeline is about level with the conditioned NB-VAE, $-0.014$ $[-0.032, +0.005]$ and $-0.013$ $[-0.053, +0.026]$. The NB-VAE generates better populations, with a spread correlation higher by $0.157$ $[+0.098, +0.222]$ and an energy distance lower by $0.145$ $[+0.055, +0.235]$. Additivity stays ahead on the mean effect, by $0.036$ $[+0.018, +0.055]$ in $\Delta r$ and by $0.153$ $[+0.095, +0.214]$ in $e_p$.

**The loss in the flow is the same as elsewhere.** The pipeline on the components sits $0.030$ $[+0.018, +0.046]$ below its readout ceiling. For the four learned encoders that distance is $0.033$ to $0.043$.

## What it means

**Principal components are now the floor for encoder work on this dataset.** A new encoder should be compared with them, and not only with the encoder it replaces. Rounds 12 to 14 each found an encoder better than the frozen JEPA one. All of the encoders re-read here from those rounds score below the $0.925$ of the components on the mean effect.

**The comparison also suggests why joint training helped.** Principal components are the best 256 weighted sums for rebuilding a cell's log-normalized expression. Joint training asks for the same thing in a more flexible form, a network trained so that a decoder can rebuild the counts. The two arrive at the same $\Delta r$, while the frozen encoders, which were trained to predict a hidden part of a cell from the rest, do less well. This fits the idea that the mean effect rewards an encoder for keeping each gene's activity readable. The round does not test that idea directly.

**The case for a learned encoder now rests on what a linear summary cannot give.** Three places to look follow from the results:

- *The generated population.* Joint training already gives a better spread and coverage than the components, at the same mean effect. This is also where the NB-VAE leads every pipeline.
- *Few training cells.* Components are estimated from the same cells the pipeline trains on. An encoder pretrained on other cells could have an advantage when those are scarce, which is the claim made for self-supervised pretraining and is still to be tested here.
- *Joint training of a pretrained encoder.* Geneformer has been used only frozen. If it is trained together with the decoder, $0.925$ is the score to exceed.

## Limits

- One dataset, one cell line and one split. The held-out pairs combine genes that were each seen alone in training, and their effects are close to additive. A linear summary may serve less well where effects are less regular.
- The comparison is at 256 numbers per cell. Fewer or more components were not tried.
- The recipe of the decoder and the flow was chosen in earlier rounds on learned encoders and was not tuned for the components.
- In the `joint` and `random` arms the decoder was trained together with the encoder, in the others on fixed vectors. The joint-training contrast therefore compares two whole recipes.
- Pairs share genes, so the twenty are not independent.

## Scripts and reports

- [`foundation-encoder/13_pca_store.py`](../../foundation-encoder/13_pca_store.py) computes the components and writes them as an embedding store.
- [`foundation-encoder/run_gf_compare_pod.sh`](../../foundation-encoder/run_gf_compare_pod.sh) with `ROUND=17` runs the gates, the smoke pass, three decoders, their readout ceilings, three flows and the scoring.
- [`foundation-encoder/14_score_round17.py`](../../foundation-encoder/14_score_round17.py) holds the protocol and writes `output/round17_compare.json`.
- [`assets/make_round17_figure.py`](assets/make_round17_figure.py) draws Figure 1.

---

*Up: [the results ledger](index.md). Previous: [round 16](round-16-transition-form.md).*
