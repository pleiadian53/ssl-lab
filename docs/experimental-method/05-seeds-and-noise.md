# Chapter 5 — Seeds and noise

*Train the same model twice and you get two different scores. This chapter explains where the difference comes from, how to measure it, how many training runs a comparison needs, and when a better measurement helps more than another run.*

---

## 1. What a seed controls

A **random seed** is the number that starts the computer's random-number generator. Training a neural network draws from that generator all the time:

- **Starting weights.** Every parameter begins at a random value, and training moves it from there. Different starting points lead to different final models.
- **The order of the data.** Examples arrive in shuffled batches, and each batch changes the model that the next one sees.
- **Noise used in training.** Dropout, data augmentation and, in generative models, the random noise levels or times at which the model is trained.
- **Sampling.** A generative model draws random numbers again each time it produces output. The same trained model gives slightly different cells, and a slightly different score, on every draw.

Changing the seed and nothing else gives a model that is equally valid and scores a little differently. How little is something to measure.

## 2. The seed sweep

A **seed sweep** trains the same recipe several times with different seeds and scores each run. We use three runs for every model.

![Dot plot with three training runs per model. Our model with a frozen encoder: 0.830, 0.839, 0.841. Co-adapted from JEPA weights: 0.898, 0.900, 0.901. Co-adapted from random weights: 0.915, 0.923, 0.926. Conditional VAE: 0.928, 0.943, 0.945.](../images/runs-and-seeds.svg)

***Figure 1.** Three runs of each of our current models. The vertical mark is the average. Co-adapted means that the encoder was trained together with the decoder.*

A sweep gives you two things.

**A better estimate.** The average of three runs describes the recipe better than any single run does. Report the average, and keep the individual scores.

**The noise level.** The spread between runs is the size of the difference you can get by changing nothing. A claimed improvement has to be judged against it.

Figure 1 shows both easy and hard cases. The gap between a frozen and a co-adapted encoder, $0.837$ against $0.900$, is many times larger than the spread within either. One run of each would have given the right answer. The gap between our best model and the VAE, $0.921$ against $0.939$, is about as large as the spread. Suppose you had trained each of them once. Depending on the two seeds, the VAE would have been ahead by as little as $0.003$ or as much as $0.029$. The first looks like a tie and the second like a clear win, for the same two recipes.

## 3. How many runs?

If single runs scatter with a standard deviation $\sigma$, then the average of $N$ runs scatters with $\sigma / \sqrt{N}$. Three runs reduce the noise by a factor of $1.7$. To halve it again you need twelve.

A practical order:

1. **Explore with one run.** It is enough to discard ideas that are clearly worse.
2. **Compare with three.** This is the minimum for a results table, because two runs say almost nothing about the spread.
3. **Add runs when the gap is close to the spread** and the decision matters. Five to ten runs are common for close calls.

Use the same number of runs for the baseline. If you train your model ten times and report the best, and train the baseline once, you have compared a maximum with an average.

## 4. Two sources of noise: runs and test items

The seed is only one reason why a score could have come out differently. The other is the choice of test items. Our twenty gene pairs are a small sample of all possible pairs, and another twenty would give another average.

The two call for different remedies, so compare their sizes. A **standard error** is the typical distance between an estimated average and its true value. For two of the comparisons in Figure 1:

| Comparison | Difference | Standard error from the choice of pairs | Standard error from the seeds |
|---|---|---|---|
| co-adapted from JEPA minus frozen encoder | $0.063$ | $0.019$ | $0.003$ |
| conditional VAE minus co-adapted from random | $0.017$ | $0.006$ | $0.006$ |

In the first comparison, the test pairs are the main source of doubt, and more training runs would change little. In the second, both matter equally, and more runs would help as much as more pairs.

With only three runs, the seed column is a rough estimate. It is still enough to show where the next hour of computing should go. [Chapter 7](07-from-difference-to-verdict.md) shows how to turn the pair-to-pair variation into a confidence interval.

## 5. Noise in the model or noise in the measurement?

A large spread between runs does not always come from training. Sometimes the models are nearly the same and the *measurement* is unstable.

Here is an example. We scored the same three trained models, the first row of Figure 1, on two lists of genes. On the genes picked by a rank test, their scores span $0.011$. On the genes picked by fold change, which are almost all silent ([Chapter 3](03-the-scoring-seam.md)), they span $0.077$. The models are identical in both cases, so the sevenfold difference in spread comes entirely from the measurement. Anyone who saw only the second set would conclude that training is unstable and start buying more runs.

So when the spread looks large, examine the metric before you pay for more runs. Common reasons for an unstable measurement:

- **The items carry no signal.** Check the selection.
- **Too few samples per item.** If a score is computed from two hundred generated cells, try two thousand and see whether it settles. Generating is much cheaper than training.
- **One item dominates the average.** Look at the score of each item. A median alongside the mean shows whether a single item decides the result.
- **Sampling differs between runs.** Fix the seed used for generation, so that the runs differ only in training.

An improvement to the measurement benefits every comparison you make afterwards, including those with models you trained months ago.

## 6. Know what your seeds do not vary

A sweep measures only the variation it includes. If part of the system is trained once and reused, its randomness is missing from the spread.

In our first row of Figure 1, all three runs share one pretrained encoder, and only the transition and the decoder were trained again. Its spread describes those two stages. In the third row, every stage started from new random weights in every run, so its spread covers the whole model. Both are legitimate, but they answer different questions. State which parts were retrained when you report a spread.

## 7. The same idea in other fields

| Field | What else acts like a seed | What to do |
|---|---|---|
| Language models | sampling temperature, the order of the examples in the prompt, the wording of the prompt | repeat the evaluation, vary the order, report the spread |
| Reinforcement learning | the environment's randomness and exploration; some runs solve the task and others never do | use ten or more runs and show all of them, since an average of successes and failures describes neither |
| Forecasting | which period was held out | test on several periods |
| Small medical datasets | which patients are in the test set | repeat the split, always keeping a patient's records together |

## 8. In practice

1. Train each recipe at least three times before it enters a results table.
2. Record every run's score next to the average.
3. Compare the gap with the spread between runs and with the variation between test items, and spend your effort on the larger one.
4. If the spread is surprisingly large, check the measurement first.

---

*Previous: [Building a benchmark](04-benchmarking.md). Up: [Running an experiment you can trust](index.md). Next: [Ablations and controls](06-ablations-and-controls.md).*
