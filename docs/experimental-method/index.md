# Running an experiment you can trust

*A methodology series on the part of research that decides whether any of the rest of it meant anything: how to measure, how to compare, and how to know when a number is telling you something. It is written for method development, where you build a thing, compare it against a baseline, and have to decide honestly whether it won.*

Most guides to machine-learning research are about ideas. This one is about the scaffolding around them. That scaffolding is unglamorous and it is where the failures actually happen, because a broken idea announces itself and a broken measurement does not. **A metric computed on the wrong inputs does not crash. It returns a number, and the number is plausible, and it is stable across runs, and it is meaningless.** By the time it reaches a results table it is wearing a suit.

## The worked example

The principles in this series are illustrated through an ongoing project in this repository, which sets out to make a **JEPA** representation *generative* for single-cell gene perturbation: given the genes to activate, it generates the population of cells you would expect to see afterwards. It enters a field with established conditional generators, the CPA and scPPDM lineage. The dataset is Norman 2019 Perturb-seq, and the test is twenty two-gene combinations that were held out of training.

The model works in three stages. An **encoder** turns each cell into a compact vector. A **transition** moves the vectors of untreated cells to where activating the chosen genes would take them. A **decoder** turns the moved vectors back into gene counts. Its predictions are compared with two references: a conditional variational autoencoder (VAE) trained from scratch on the same data, and a simple sum that takes the measured effect of each gene on its own and adds the two together. Figure 1 shows the three side by side, how they are scored, and how the model is improved.

![Top: untreated cells pass through an encoder, a transition told to switch on genes A and B, and a decoder, which gives generated cells; the encoder and the decoder are trained together. Below: the two references, a conditional VAE trained from scratch and the sum of two measured single-gene effects. Right: predicted and measured changes compared for each, with scores 0.921, 0.939 and 0.961. Bottom: change one stage, train with three seeds, score on the same 20 pairs, keep it if the gain is real.](../images/benchmark-overview.svg)

***Figure 1.** How we benchmark and develop the model. A and B stand for any two genes. The cells and bars are drawings, and the scores are the current results.*

All of them are scored the same way. For each held-out combination, take the twenty genes that respond most, and compute the correlation between the predicted and the measured change in their expression. The score, written $\Delta r$, is the average over the twenty combinations, and $1$ is perfect. The current results are:

| Model | Encoder and decoder | $\Delta r$ |
|---|---|---|
| Sum of the two single-gene effects | none, nothing is trained | $0.961$ |
| Conditional VAE | trained together from scratch | $0.939$ |
| Our model, principal components | no trained encoder: $256$ principal components, decoder trained on top | $0.925$ |
| Our model, co-adapted | trained together, encoder starting from random weights | $0.921$ |
| Our model, co-adapted | trained together, encoder starting from JEPA pretraining | $0.900$ |
| Our model, frozen encoder | encoder fixed after JEPA pretraining, decoder trained on top | $0.837$ |

**Co-adaptation** means that the encoder and the decoder are trained together, so that each adjusts to the other. It accounts for the step from $0.837$ to $0.900$ and above. **Principal components** are weighted sums of genes calculated directly from the data, so that row shows what the model reaches without a trained encoder. It is the score a trained encoder has to exceed on the average effect. The co-adapted encoder is level with it there and generates cells whose variation is more realistic ([round 17](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-17-principal-components.md)). In all four versions of our model the transition is a flow, a network that moves the vectors step by step. Using an [action operator](../action_operator/00-from-actions-to-operators.md) instead, which moves them with a single matrix and a shift, changed the scores of the three versions with a trained encoder by no more than $0.005$ in [round 16](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-16-transition-form.md). The sum predicts only an average change, while the other models generate whole populations of cells.

Three changes brought the model to where it is now, and the numbers in Figure 2 mark them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pleiadian53/ssl-lab/main/examples/perturbation_response/docs/results/assets/perturbation-progress-dark.svg">
  <img alt="Step chart of the score by round of experiments. The generative pipeline rises from 0.648 to 0.837 at mark 1, to 0.900 at mark 2 and to 0.921 at mark 3. The from-scratch VAE rises from 0.766 to 0.858 to 0.939, and the sum of single-gene effects sits at 0.961." src="https://raw.githubusercontent.com/pleiadian53/ssl-lab/main/examples/perturbation_response/docs/results/assets/perturbation-progress-light.svg" width="760">
</picture>

***Figure 2.** The score by round of experiments, with the three turning points marked. NB-VAE is the conditional VAE of the table, named for the negative binomial distribution it uses to model gene counts. The additive reference is the sum of the two single-gene effects.*

1. **Scaling the decoder by the right total** ($0.648$ to $0.837$). The decoder predicts each gene's share of a cell's counts and multiplies it by the cell's total. That total has to cover the same genes the decoder models. Correcting it lifted the VAE as well, because both models share this step.
2. **Co-adaptation, training the encoder and the decoder together** ($0.837$ to $0.900$). A frozen encoder keeps whatever its own training objective valued. Trained together with the decoder, it also learns to keep what the decoder needs to rebuild the cell.
3. **Starting the encoder from random weights** ($0.900$ to $0.921$). With this much data, joint training does at least as well without JEPA pretraining. Whether pretraining helps when data are scarce is still open.

Results like these raise the questions the chapters answer. What exactly is being scored, and which mistakes can this score not see ([Chapters 1](01-what-are-you-measuring.md) and [2](02-evaluation-metrics.md))? Is it computed on the right genes ([Chapter 3](03-the-scoring-seam.md))? What would a simple rule or a perfect model score ([Chapter 4](04-benchmarking.md))? Would the order change with another random seed ([Chapter 5](05-seeds-and-noise.md))? Is each reference a fair one, and what does a gap to it say about any single component ([Chapter 6](06-ablations-and-controls.md))? With only twenty test combinations, is $0.921$ really better than $0.900$ ([Chapter 7](07-from-difference-to-verdict.md))? And which of the three stages should be improved next ([Chapter 9](09-the-ceiling.md))? Chapter 9 follows the model from its first version to the current one, so it also quotes earlier scores.

The full method series lives at [conditional-flow + JEPA](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/conditional-flow-jepa/index.md), and its running scoreboard is the [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md). You do not need either to read this series. Where a number appears here, it appears to make a methodological point, not a biological one.

## The chapters

1. **[What are you actually measuring?](01-what-are-you-measuring.md)** What to decide before choosing a metric: what counts as one observation (here, one gene combination), why the evaluation should save a score for each one, and which result will decide the question.
2. **[Evaluation metrics](02-evaluation-metrics.md).** The six metrics we use and the mistakes each one catches. Two grade the average change, its pattern ($\Delta r$) and its size (the relative error $e_p$). Four grade the generated population: spread correlation, coverage, the Wasserstein distance and the energy distance.
3. **[The scoring seam](03-the-scoring-seam.md).** How to choose the items a metric is computed on. The chapter compares two common rules for picking responsive genes, shows why one of them picks silent ones, and explains how to choose a rule that cannot fail this way and how to check its output.
4. **[Building a benchmark](04-benchmarking.md).** How to turn a metric into a test you can repeat: the split, the references that give a score its meaning, fair comparison, automatic checks, and a protocol written before the run.
5. **[Seeds and noise](05-seeds-and-noise.md).** What a random seed controls, how many runs a comparison needs, and whether more runs or more test items would help. It also shows how to tell noise in the training from noise in the measurement, which can often be reduced without training anything more.
6. **[Ablations and controls](06-ablations-and-controls.md).** An ablation changes one thing and tells you what that component contributes. A control solves the task another way and tells you how the whole method ranks. The chapter covers what each can show, how to turn a control into a series of ablations, which controls are worth having, and how to keep the runs cheap.
7. **[From a difference to a verdict](07-from-difference-to-verdict.md).** How to decide whether a difference in scores is real when the test set is small. It builds up the paired bootstrap step by step, extends it to several comparisons at once, and shows how to read an interval as one of four conclusions: better, worse, no meaningful difference, or undecided.
8. **[Failure modes](08-failure-modes.md).** The signs that a result is wrong, what usually causes each one, and a cheap safeguard against it. Examples are a training loss that improves while the model does not, a score that never moves, and an input file that was silently replaced. It ends with an order in which to check a strange number.
9. **[The ceiling](09-the-ceiling.md).** How to find out which stage of a pipeline is worth improving before you spend time on it. Replace the output of one stage with the true answer, score the rest, and you have the best result that stage could ever give you. It requires no training of the model and takes an afternoon.
    - **[9a. Probes, and other deliberately weak instruments](09a-probes-and-weak-instruments.md).** Several heads can share one trained encoder, and some of them are there to diagnose it. This companion shows how to ask an encoder a question with a simple linear model, what to compare the score with, and how the gap between a simple reader and a trained one tells you which of the two to improve. It also lists other instruments by the question they answer.

## The one idea

If you take a single thing from the first eight chapters, take the habit they are all really about: **make every stage assert something about its own output before the next stage consumes it.** Not because assertions catch bugs, though they do. Because the alternative is discovering the bug at the *metric*, which is the worst possible place to discover anything, since a metric is precisely the thing that will hand you a confident number no matter how badly you have fed it.

And if you take a second thing, take it from the last chapter: **before you improve a component, measure whether it can matter.** The two habits are the same instinct pointed in opposite directions. One makes a stage prove its output is trustworthy; the other asks a stage what it could achieve if its input were perfect. Together they keep you from both computing a number you cannot trust and improving a number that cannot move.

---

*Part of [ssl-lab](../index.md). The project this is drawn from: [perturbation response](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/index.md).*
