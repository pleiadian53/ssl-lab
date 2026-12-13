# Running an experiment you can trust

*A methodology series on the part of research that decides whether any of the rest of it meant anything: how to measure, how to compare, and how to know when a number is telling you something. It is written for method development, where you build a thing, compare it against a baseline, and have to decide honestly whether it won.*

Most guides to machine-learning research are about ideas. This one is about the scaffolding around them. That scaffolding is unglamorous and it is where the failures actually happen, because a broken idea announces itself and a broken measurement does not. **A metric computed on the wrong inputs does not crash. It returns a number, and the number is plausible, and it is stable across runs, and it is meaningless.** By the time it reaches a results table it is wearing a suit.

## The worked example

The principles in this series are illustrated through an ongoing project in this repository, which sets out to make a **JEPA** representation *generative* for single-cell gene perturbation: given the genes to activate, it generates the population of cells you would expect to see afterwards. It enters a field with established conditional generators, the CPA and scPPDM lineage. The dataset is Norman 2019 Perturb-seq, and the test is twenty two-gene combinations that were held out of training.

The model works in three stages. An **encoder** turns each cell into a compact vector. A **transition** moves the vectors of untreated cells to where activating the chosen genes would take them. A **decoder** turns the moved vectors back into gene counts. Its predictions are compared with two references: a conditional variational autoencoder (VAE) trained from scratch on the same data, and a simple sum that takes the measured effect of each gene on its own and adds the two together.

All of them are scored the same way. For each held-out combination, take the twenty genes that respond most, and compute the correlation between the predicted and the measured change in their expression. The score, written $\Delta r$, is the average over the twenty combinations, and $1$ is perfect. The current results are:

| Model | $\Delta r$ |
|---|---|
| Sum of the two single-gene effects, no training | $0.961$ |
| Conditional VAE trained from scratch | $0.939$ |
| Our pipeline, encoder starting from random weights | $0.921$ |
| Our pipeline, encoder pretrained with JEPA | $0.900$ |

In both versions of the pipeline, the encoder and the decoder are trained together. The sum predicts only an average change, while the other models generate whole populations of cells.

Three changes brought the pipeline to where it is now, and the numbers in Figure 1 mark them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pleiadian53/ssl-lab/main/examples/perturbation_response/docs/results/assets/perturbation-progress-dark.svg">
  <img alt="Step chart of the score by round of experiments. The generative pipeline rises from 0.648 to 0.837 at mark 1, to 0.900 at mark 2 and to 0.921 at mark 3. The from-scratch VAE rises from 0.766 to 0.858 to 0.939, and the sum of single-gene effects sits at 0.961." src="https://raw.githubusercontent.com/pleiadian53/ssl-lab/main/examples/perturbation_response/docs/results/assets/perturbation-progress-light.svg" width="760">
</picture>

***Figure 1.** The score by round of experiments, with the three turning points marked. NB-VAE is the conditional VAE of the table, named for the negative binomial distribution it uses to model gene counts. The additive reference is the sum of the two single-gene effects.*

1. **Scaling the decoder by the right total** ($0.648$ to $0.837$). The decoder predicts each gene's share of a cell's counts and multiplies it by the cell's total. That total has to cover the same genes the decoder models. Correcting it lifted the VAE as well, because both models share this step.
2. **Training the encoder and the decoder together** ($0.837$ to $0.900$). A frozen encoder keeps whatever its own training objective valued. Trained together with the decoder, it also learns to keep what the decoder needs to rebuild the cell.
3. **Starting the encoder from random weights** ($0.900$ to $0.921$). With this much data, joint training does at least as well without JEPA pretraining. Whether pretraining helps when data are scarce is still open.

Results like these raise the questions the chapters answer. Is this the right score, and is it computed on the right genes ([Chapters 1](01-what-are-you-measuring.md) and [2](02-the-scoring-seam.md))? Would the order change with another random seed ([Chapter 3](03-seeds-and-noise.md))? Is each reference a fair one, and what does a gap to it say about any single component ([Chapter 4](04-ablations-and-controls.md))? With only twenty test combinations, is $0.921$ really better than $0.900$ ([Chapter 5](05-from-difference-to-verdict.md))? And which of the three stages should be improved next ([Chapter 7](07-the-ceiling.md))? Some chapters quote scores from earlier versions of these models, so the numbers there can differ from the table.

The full method series lives at [conditional-flow + JEPA](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/conditional-flow-jepa/index.md), and its running scoreboard is the [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md). You do not need either to read this series. Where a number appears here, it appears to make a methodological point, not a biological one.

## The chapters

1. **[What are you actually measuring?](01-what-are-you-measuring.md)** — the metric, the **unit of analysis**, and the single most consequential decision in an evaluation: what counts as one observation. Why an aggregate score is not a sample, why a per-item metric is, and why choosing one primary endpoint before you look is the cheapest integrity you will ever buy.
2. **[The scoring seam](02-the-scoring-seam.md)** — every metric is computed on some *support*: a subset of items, features, or timesteps. That subset is chosen by code you probably have not read. A worked case where the support was chosen by a plausible-looking criterion that selected entirely the wrong features, which silently pinned one metric at a constant and inverted the sign of another. The general lesson, and the acceptance gate that prevents it.
3. **[Seeds, and the noise you cannot see](03-seeds-and-noise.md)** — what a seed actually controls, why a single seed is a narrator you cannot trust, and the distinction that matters more than either: **seed noise versus metric noise**. In our case most of what we had attributed to seed variance turned out to be measurement variance, and fixing the metric bought statistical power for free.
4. **[Ablations and controls](04-ablations-and-controls.md)** — an A/B changes *one* thing. A **control** changes everything and asks a different question. Confusing the two is how a whole-method gap gets misattributed to a single component. Plus the structural invariant that makes ablations cheap, and the one-lever-per-arm rule that we broke and then could not un-break.
5. **[From a difference to a verdict](05-from-difference-to-verdict.md)** — the paired bootstrap, why pairing is not optional on a small test set, why contrasts that share arms must be resampled **jointly**, and how a max-$t$ simultaneous interval keeps a family of comparisons honest. Includes the multiplicity arithmetic that made us retract a finding we had already announced.
6. **[Failure modes](06-failure-modes.md)** — a catalogue of the ways an experiment lies to you, each one drawn from this project: a better training loss with a worse model (three separate times), a two-lever arm that cannot attribute its own result, a data fetch that silently overwrote correct results with stale ones, and a log stream whose silence meant nothing at all.
7. **[The ceiling](07-the-ceiling.md)** — the constructive turn. Once you can trust a measurement, the next question is which measurement is worth improving. Replace a stage with an **oracle** (the ground truth it was trying to produce), measure the ceiling, and read off whether the stage is a bottleneck or already saturated. In our case it proved the stage under active development had almost no headroom left, and pointed to the decoder, where a single correction then lifted every model in the comparison. It trains nothing and it takes an afternoon.
    - **[7a — Probes, and other deliberately weak instruments](07a-probes-and-weak-instruments.md)** *(companion)* — the instrument behind Chapter 7's linear arm, and the family it belongs to. Why the same probe wears a logistic head to ask *which* perturbation and a ridge head to ask *what it did*; why a linear map beating a trained nonlinear decoder rules out capacity as the explanation; why an absolute probe score is meaningless without a floor. Then the rest of the toolbox, organized by the question it answers: $k$-NN and effective rank and CKA for the representation; the oracle ladder for the bottleneck; posterior collapse, prior-versus-aggregate-posterior mismatch, two-sample tests and variance decomposition for the generator; shuffle controls and no-op checks for the training. The selection rule throughout: **ask what the instrument must be unable to fake.**

## The one idea

If you take a single thing from the first six chapters, take the habit they are all really about: **make every stage assert something about its own output before the next stage consumes it.** Not because assertions catch bugs, though they do. Because the alternative is discovering the bug at the *metric*, which is the worst possible place to discover anything, since a metric is precisely the thing that will hand you a confident number no matter how badly you have fed it.

And if you take a second thing, take it from the last chapter: **before you improve a component, measure whether it can matter.** The two habits are the same instinct pointed in opposite directions. One makes a stage prove its output is trustworthy; the other asks a stage what it could achieve if its input were perfect. Together they keep you from both computing a number you cannot trust and improving a number that cannot move.

---

*Part of [ssl-lab](../index.md). The project this is drawn from: [perturbation response](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/index.md).*
