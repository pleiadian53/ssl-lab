# Part 4 — Sampling and evaluation

*Making new digits, and finding out whether they are any good.*

All the pieces are in place. To make a digit that nobody wrote, draw a point from the prior and decode it:

$$
z^{*} \sim p(z), \qquad \tilde x = D_\omega(z^{*}).
$$

![Ten generated digits and, below each, the most similar of sixty thousand training digits. The pairs resemble each other and differ in their strokes. One of the ten generated digits is a blot that reads as no digit.](images/new-digits.svg)

***Figure 1.** Top: the first ten digits drawn from the model, without selection. Bottom: for each, the most similar of the 60,000 training digits.*

Most of them can be read at once, and the last is a blot. The bottom row answers the question one should ask of any generator: did it make these, or did it remember them? Each generated digit has relatives in the training data, as it should, and none is a copy.

## Judging without looking

For digits, looking is enough to get an impression. For a cell described by the activity of 5,000 genes, looking tells us nothing. If we want to carry the method to other data, the judgment has to be done with numbers, and the numbers should still make sense when the data are no longer images.

A good generator has to satisfy several demands at once, and each needs its own measurement:

| We ask | We measure | Result on digits |
|---|---|---|
| Do samples look real? | How confident an independent classifier is about each one | $0.92$ on average |
| Are all kinds present? | How many of the ten classes appear, and how evenly | all ten, evenness $0.996$ of $1$ |
| Is each sample realistic? | **Precision**: the share of samples that fall among real examples | $0.65$ |
| Is the whole range covered? | **Recall**: the share of real examples that fall among the samples | $0.41$ |
| Are they new? | Distance from each sample to the nearest training digit, compared with the same distance for real test digits | $2.73$ against $2.53$ |

Two things in this table deserve a comment.

**The judge is independent.** Precision, recall and distances are measured in the feature space of a separate classifier, and not on JEPA's own map. A model graded on its own map would be judging itself by its own standard.

**Precision and recall pull apart.** Samples are more often realistic than they are varied. The model writes good ordinary digits and fewer of the unusual ones. No single score would have shown that, which is why one number is never enough. The note on [evaluating generated samples](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/docs/evaluating-generated-samples.md) explains each measure, and the series on [running an experiment you can trust](../experimental-method/02-evaluation-metrics.md) shows how the same ideas are used for populations of cells.

## Where to go from digits

The digits show that the recipe works from end to end: a model that learned only to predict embeddings now produces new examples. Three directions lead on from here.

**More variety and sharper strokes.** Averaging the patches into one point per image gives up the knowledge of where things are. A prior over the whole *set* of patch embeddings would keep it.

**Other kinds of data.** The encoder cuts an image into patches. Cut a cell into genes or a recording into stretches of time, and the rest of the pipeline stays the same. Only the decoder has to change, because counts and sensor readings behave differently from pixels. [Chapter 6](06-route-a-latent-decoder-head.md) shows how to match it to the data.

**Answering a question.** This is the most important one. The model above makes *a* digit, and we have no say in which. Nobody needs a random cell. People ask for the cell they would get with a particular gene switched on. Part II is about making the generator listen.

## In code

| Piece | Where |
|---|---|
| Sample and decode | [`05_sample_and_decode.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/05_sample_and_decode.py) |
| Evaluate | [`06_eval_samples.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/06_eval_samples.py), [`src/ssllab/eval/generative.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/eval/generative.py) |
| The whole pipeline in one command | [`run_pod_pipeline.sh`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/run_pod_pipeline.sh) |
| All results of the reference run | [`examples/generative_jepa/results/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/generative_jepa/results) |

---

*Previous: [Part 3, the decoder](03-the-decoder.md). Next: [Part 5, two gaps and four routes](05-two-gaps-four-routes.md), where Part II begins.*
