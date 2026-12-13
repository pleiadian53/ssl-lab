# Chapter 4 — Building a benchmark

*A benchmark is a question that can be asked again and again in exactly the same way. This chapter describes its parts: the test split, the references that give scores a meaning, the scoring conventions, the checks that run before any result is read, and the short protocol that says in advance what will count as an improvement.*

---

## 1. What a benchmark is made of

A metric tells you how to score one prediction. A benchmark fixes everything around the metric, so that a score obtained today can be compared with one obtained six months from now. Ours has five parts.

| Part | In our project |
|---|---|
| **Question** | Can a model predict how cells respond to two genes switched on together, when it has only seen each gene alone and other pairs? |
| **Data and split** | Norman 2019 Perturb-seq, with twenty gene pairs held out of training |
| **References** | no effect, one average effect, the sum of single-gene effects, a conditional VAE, and real cells |
| **Scoring** | the six metrics of [Chapter 2](02-evaluation-metrics.md), on each pair's twenty most responsive genes, computed by one piece of code |
| **Decision rule** | a protocol written before each round of experiments |

The rest of the chapter takes them in turn.

## 2. The split decides the question

How you hold out data determines what a good score means. The same dataset can support several questions:

- **Hold out cells** of perturbations the model has seen. A good score means that the model reproduces known responses. This is a useful first test, and an easy one.
- **Hold out pairs** while both genes of each pair remain in training on their own. A good score means that the model can *combine* effects it knows. This is our main test.
- **Hold out genes** entirely. A good score means that the model can predict the effect of a gene it has never seen perturbed, for which it needs outside information about the gene.

Each step down the list is harder and supports a stronger claim, so say which one you used whenever you report a score.

For the split to be valid, the test items must be held out of *every* trained stage. Our model has three stages, so the held-out pairs are excluded when the encoder is trained as well as when the transition and the decoder are. This is easy to overlook with a pretrained encoder, because its training uses no labels and may seem harmless. It has still seen the test data.

## 3. References give a score its meaning

Is $0.84$ a good correlation? The question has no answer until you know what simpler predictions score. We keep five references, ordered by how much they know.

![Two scales with the worst scores on the left. Correlation of the change: the same average for every pair 0.711, our model with a frozen encoder 0.837, our model co-adapted 0.921, conditional VAE 0.939, sum of single genes 0.961, real cells 0.978. Size error: no effect 1, same average for every pair 0.803, our model with a frozen encoder 0.591, our model co-adapted 0.461, conditional VAE 0.455, sum of single genes 0.289, real cells 0.174.](../images/reference-scales.svg)

***Figure 1.** The current models between their references. Gray marks predictions that know nothing about the pair, blue the two references to beat, purple our model, and orange the score of real cells.*

1. **No effect.** Predict that the perturbation does nothing. The size error is then exactly $1$, and any model above that is worse than silence.
2. **One average effect.** Predict the same change for every pair, the average over the training perturbations. It scores $0.711$ in $\Delta r$ without knowing which pair it was asked about. Many perturbations share a general response, and this reference shows how much of a score comes from that alone.
3. **The best simple rule.** Write down what an expert would predict with no model at all. For two genes, that is the sum of their separately measured effects. It scores $0.961$, higher than every trained model so far, which makes it the most informative line in the table.
4. **A strong learned baseline.** Train a standard model of the same kind, with the same inputs and the same care as your own. Ours is a conditional VAE.
5. **Real data.** Score one half of the measured cells against the other half. This is what a perfect model would score with this much data, and it is usually not a perfect number.

The first two keep you from being impressed too early. The third and fourth are what you have to beat. The fifth tells you when to stop, because a model that scores like real data leaves nothing more for this benchmark to measure.

**References can answer different questions.** The sum predicts an average and no cells, so it has no score on the population metrics, where the VAE is the reference to beat. Keep the two questions apart when you report results: "does the model predict the average effect better than a simple sum?" and "does it generate more realistic populations than the VAE?"

## 4. Make the comparison fair

Two scores can be compared only if everything except the model is the same.

- **The same test items and the same scoring code.** Run one scoring script on every model, the baselines included. Do not copy a baseline's score from its paper, where the genes, the normalization or the averaging may differ.
- **The same information.** Our VAE receives the perturbation in the same form as our model, as a sum of one learned vector per gene. With a plain label per pair it could not handle new pairs at all, and beating it would prove nothing about our model.
- **The same effort.** Give the baseline the same number of training runs and the same attention to its settings. Ours gained $0.083$ in $\Delta r$ when its encoder was also given the perturbation. That improvement belongs in the benchmark, even though it raises the bar for our own model.
- **The same treatment of generated and measured data.** Measured cells are normalized by dividing each cell's counts by that cell's own total. Generated cells have to go through the same steps. The effect can be large: scoring one set of generated cells two ways, once normalized like the data and once divided by a fixed number, gave a coverage of $0.80$ and $0.38$. The first says the model is well calibrated and the second says it is badly overconfident, for the same cells.

[Chapter 6](06-ablations-and-controls.md) goes further into how to build a fair baseline and what a comparison with it can tell you.

## 5. Check the machinery before reading the result

A scoring pipeline has many steps, and a mistake in any of them produces a number that looks normal. A few automatic checks, which we call **gates**, catch most mistakes. The comparison script runs them first and stops if one fails.

| Gate | What it catches |
|---|---|
| Feed the true answer in as the prediction and confirm a score of $1.000$ | misaligned genes, wrong test cells, wrong reference |
| Score an old model again and confirm its stored score | a change in the data, the code or the conventions |
| Confirm that every model was scored on the same list of items | missing or extra test cases |
| Confirm that each model file records the settings its name claims | the wrong model in the wrong row |
| Compute the score by two separate code paths | a bug in either of them |

Gates are cheap to write and pay off every time something changes.

## 6. Write the protocol before the run

A protocol is a short text, saved before any result exists, that says what the experiment will decide and how. Ours sits at the top of each round's scoring script, so that the plan and the code that carries it out stay together. It answers six questions. The example is the round that tested co-adaptation, which means training the encoder and the decoder together.

| Question | Example |
|---|---|
| **What is the question?** | Does training the encoder and the decoder together let the model keep more of each cell? |
| **What is compared?** | Frozen encoder against co-adapted encoder, three training runs each, everything else equal |
| **What is the primary endpoint?** | $\Delta r$ when the decoder reads real held-out cells, over the twenty pairs |
| **What counts as a success?** | A gain of at least $0.02$, with a confidence interval entirely above zero |
| **What is secondary?** | Size error, the population metrics, the full model's score |
| **Which gates must pass?** | The old model reproduces its stored score, and the true answer scores $1.000$ |

The result was a gain of $0.071$ with an interval from $0.010$ to $0.133$, so the change was kept. Because the rule came first, there was nothing to argue about.

Choose the size of a meaningful gain by thinking about use: what is the smallest improvement that would change what you do next? [Chapter 7](07-from-difference-to-verdict.md) explains how the intervals are computed.

## 7. Keep a ledger

Results are worth more when they accumulate in one place. Our [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) has one page per round and one table with every model. Three rules keep it useful.

- **Compare within a round first.** Models trained and scored side by side differ only in what the round changed. Comparisons across rounds go through the references, which appear in each of them.
- **When a convention changes, score everything again.** If you improve the normalization or the choice of genes, old and new scores no longer share a scale. Run the stored models through the new scoring and start a new table.
- **Link every number to the script and the model that produced it.** A score nobody can reproduce cannot serve as a reference.

## 8. The same parts in other fields

| Field | The split that tests the real question | A simple rule that is hard to beat |
|---|---|---|
| Forecasting | later dates, not random ones | repeat the last value, or last season's |
| Clinical prediction | new patients, ideally from another hospital | age, sex and one or two standard measurements |
| Language models | tasks written after the training data was collected | the same model with a plain prompt |
| Recommendation | later interactions by the same users | suggest what is popular |
| Protein or molecule modeling | new families, not close relatives of training examples | copy the answer of the nearest known example |

In each of them, score the simple rule first. It takes an afternoon, and it tells you how much room there is for a model.

---

*Previous: [The scoring seam](03-the-scoring-seam.md). Up: [Running an experiment you can trust](index.md). Next: [Seeds, and the noise you cannot see](05-seeds-and-noise.md).*
