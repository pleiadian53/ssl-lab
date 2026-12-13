# Chapter 7 — From a difference to a verdict

*One model scores higher than another on a small test set. Is it better, or was it lucky with the test items? This chapter builds the answer step by step: compare item by item, put an interval around the average difference, widen it when you test several things at once, and read off one of four conclusions.*

---

## 1. Start from one score per item

As [Chapter 1](01-what-are-you-measuring.md) recommends, the evaluation saves one score for each test item. In our project an item is a held-out pair of genes, and there are twenty of them. Each model is trained three times, and its three scores for the same pair are averaged first.

Write $A_i$ and $B_i$ for the scores of two models on item $i$, where $i$ runs from $1$ to $n$, the number of items. The quantity of interest is the average difference

$$\bar{d} = \frac{1}{n} \sum_{i=1}^{n} d_i, \qquad d_i = A_i - B_i.$$

Our example is the conditional VAE against our best model. The VAE averages $0.939$ and our model $0.921$, so $\bar{d} = 0.017$. With another twenty pairs the numbers would have come out differently. Could the order have been reversed?

## 2. Compare item by item

![Left: twenty gene pairs, each drawn as a line between its score from our model and its score from the conditional VAE. Scores range from 0.63 to 0.99 and the VAE is ahead on 17 pairs. Right: comparing the two averages gives a 95% interval from minus 0.030 to plus 0.063. Comparing pair by pair gives plus 0.005 to plus 0.030.](../images/paired-comparison.svg)

***Figure 1.** The same scores, compared in two ways. Each is a correlation $\Delta r$ between predicted and measured change.*

The left side of Figure 1 shows why the two averages alone are a poor basis. Pairs differ greatly in difficulty: one scores near $0.65$ with either model and several score above $0.95$ with both. If you treat the two sets of scores as unrelated, this variation between pairs hides a gap of $0.017$ completely.

The lines tell a clearer story. Most of them rise a little. A pair that is hard for one model is hard for the other as well, and taking the difference on each pair removes the difficulty that they share. The scores vary between pairs with a standard deviation of $0.08$, and the differences with only $0.03$.

This is called a **paired** comparison. It costs nothing, provided that both models are scored on the same items.

## 3. Put an interval around the difference

How much would the average difference change with other test items? We cannot collect new ones, but we can imitate it by drawing from the ones we have. This is the **bootstrap**:

1. Draw $n$ items from the $n$ you have, at random and with repetition. Some items appear twice and others not at all.
2. Compute the average difference over this draw.
3. Repeat 10,000 times.
4. Take the range that contains the middle 95% of the results.

That range is a **95% confidence interval**. The figure's data are in the repository, so the calculation can be repeated from its main folder:

```python
import json
import numpy as np

scores = json.load(open("docs/images/experiment_figure_data.json"))["scores"]
# average the three runs: one score per gene pair
ours = np.mean(scores["random"], axis=0)
vae = np.mean(scores["vae"], axis=0)
d = vae - ours

draws = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
print(f"{d.mean():.3f}, interval {low:.3f} to {high:.3f}")
# 0.017, interval 0.005 to 0.030
```

The interval lies above zero, so the VAE's lead is unlikely to be luck with the choice of pairs. Treating the two models' scores as unrelated gives $-0.030$ to $+0.063$, which would have left the question open.

The bootstrap does not assume that the scores follow a bell curve. That is convenient here, because correlations have an upper limit of $1$ and tend to pile up below it.

## 4. Several comparisons at once

A 95% interval misses the truth one time in twenty. If you make twenty comparisons between models that are in fact equal, you should expect about one "significant" result. The more you test, the more likely it is that something looks good by accident.

Two measures keep this under control.

**Name one primary question before the experiment.** The primary comparisons decide the outcome. Everything else is secondary: report it with intervals and use it to understand the result or to plan the next experiment, without declaring winners. The comparison with the VAE above is such a secondary result in our ledger.

**Widen the intervals of the primary comparisons** so that all of them hold together. We use a method called **max-$t$**. It extends the bootstrap in three steps. Let $c$ be one of the comparisons and $\mathrm{se}_c$ the standard error of its average difference $\bar{d}_c$, which is the standard deviation of its item differences divided by $\sqrt{n}$. A star marks the same quantities computed on one bootstrap draw. The method is built on how far a draw's average lands from the observed one, in units of the draw's own standard error:

$$t_c^{*} = \frac{\bar{d}_c^{*} - \bar{d}_c}{\mathrm{se}_c^{*}}.$$

1. In every draw, use the same items for all comparisons, and compute $t_c^{*}$ for each of them.
2. Keep the largest $|t_c^{*}|$ among the comparisons. This is the worst error anywhere in the set.
3. Let $q$ be the value that this worst error stays below in 95% of the draws. The interval for each comparison is $\bar{d}_c \pm q \cdot \mathrm{se}_c$.

With 95% confidence, all the intervals contain their true values at the same time. For a single comparison with well-behaved data, $q$ would be about $2$. In our experiment on co-adaptation, with two primary comparisons, it was $3.35$.

A simpler alternative is the Bonferroni correction, which divides the allowed error rate by the number of comparisons. It is safe, but it is stricter than necessary when the comparisons are related, as ours are, since they share models and test items. Max-$t$ takes the relation into account because every draw uses the same items throughout. Our [implementation](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/eval/bootstrap.py) fits on one page.

## 5. Four possible conclusions

Before the experiment, decide what size of difference would matter to you. We use $0.02$ in $\Delta r$. Then the position of the interval gives the conclusion.

![Four intervals with a band of plus or minus 0.02 around zero. Training encoder and decoder together, 0.010 to 0.133: better. Matching cells by optimal transport, minus 0.039 to minus 0.002: worse. A transition that changes over time, minus 0.002 to plus 0.002: no meaningful difference. Starting the encoder from JEPA weights, minus 0.057 to plus 0.034: undecided.](../images/four-verdicts.svg)

***Figure 2.** Four primary results from our experiments, with simultaneous intervals.*

- **Better.** The whole interval is above zero. Training the encoder and the decoder together improves the score by $0.071$, and by at least $0.010$.
- **Worse.** The whole interval is below zero. This variant of the transition's training paired each control cell with a similar treated cell. It lowered the score by $0.021$.
- **No meaningful difference.** The whole interval lies within $\pm 0.02$. Allowing the transition to change over time makes no difference that we would care about, so the simpler version is the better choice.
- **Undecided.** The interval contains zero and reaches beyond the band. Starting the encoder from JEPA weights might help by up to $0.034$ or hurt by up to $0.057$. The experiment could not tell.

The last two are often both reported as "not significant", although they mean opposite things. One is an answer and the other is a request for more data. The interval shows which one you have, so report it, and not only a p-value.

The size of the gain is a separate question. Our rule asks for an estimate of at least $0.02$ and an interval above zero. Co-adaptation meets it, so we know that it helps. We do not know that it helps by more than $0.02$, because the lower end of the interval is $0.010$.

## 6. Look at the individual items

An average over twenty items can be driven by one of them, so plot the differences before you write the conclusion.

In our comparison of starting weights, a single pair, OSR2+UBASH3B, accounts for a large part of the difference. Such a pair also widens the max-$t$ intervals of every comparison in the set. Draws that happen to leave it out look far more certain than they should, and $q$ has to grow to make up for that. Here it rose to $5.5$.

The reverse also happens. Removing the pretraining from the Geneformer model of [Chapter 6](06-ablations-and-controls.md) lowered the score on all twenty pairs, by $0.2$ on average. Its simultaneous interval still ran from $-0.10$ to $+0.50$, because the size of the drop varied a lot between pairs and another comparison in the set had pushed $q$ to $6$. By the rule set in advance, this is undecided. The individual pairs make a strong case for testing it again, with a primary measure that a single pair cannot dominate, such as the median or the number of pairs that improve.

Keep the two apart in the report: first the verdict of the rule you wrote down, then what you noticed afterwards.

## 7. What the interval covers

An interval answers one specific question: how much could the result change with other test items? Three things are outside it.

**Training runs.** We average the three runs first, so the interval describes these trained models. [Chapter 5](05-seeds-and-noise.md) showed that for the VAE comparison, the seeds contribute as much uncertainty as the pairs. Drawing the runs at random as well, in the same bootstrap, widens the interval from $[0.005, 0.030]$ to $[0.000, 0.035]$. Its lower end now touches zero: these three trained VAEs are ahead of these three trained models, but whether newly trained ones would be is a close call. When a result is this close, train more runs before you rely on it.

**Related items.** The bootstrap treats items as independent. Our pairs share genes: UBASH3B, for example, occurs in three of the twenty. If a model handles that gene badly, three scores suffer together. The true uncertainty is therefore somewhat larger than the interval suggests. When items come in clear groups, such as several scans of one patient, draw whole groups instead of single items.

**Other data.** All items come from one experiment in one type of cell. No calculation on them can show that the result holds in another laboratory. That takes another dataset.

## 8. In practice

1. Save one score per item and per run.
2. Before the experiment, write down the primary comparisons and the smallest difference that matters.
3. Average the runs, take differences item by item, and bootstrap the items.
4. With several primary comparisons, use simultaneous intervals.
5. Look at the individual differences.
6. Report the estimate, the interval and one of the four conclusions.

---

*Previous: [Ablations and controls](06-ablations-and-controls.md). Up: [Running an experiment you can trust](index.md). Next: [Failure modes](08-failure-modes.md).*
