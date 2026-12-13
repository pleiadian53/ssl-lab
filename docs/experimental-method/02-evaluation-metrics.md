# Chapter 2 — Evaluation metrics: what each number can see

*A generative model can be right in one way and wrong in another. It can move the right genes by the wrong amount, or get the average cell right while every generated cell looks the same. This chapter introduces the six metrics we use, shows which mistakes each one catches, and explains how to choose among them.*

---

## 1. Two questions, two groups of metrics

Our model generates a population of cells after a perturbation, here two genes switched on together. There are two natural questions to ask about its output.

**Is the average change right?** Average the generated cells, subtract the average control cell, and compare the result with what was measured. Two metrics answer this, one for the pattern of the change and one for its size.

**Is the population right?** Cells that receive the same perturbation do not all respond alike. Some respond strongly and some hardly at all. Four metrics compare the generated cells with the measured ones as populations, three of them one gene at a time and one with all genes together.

![Top: predicted and measured change of eight genes, three examples. Right genes at half the size give a correlation of 1.00 and a size error of 0.50. The right size on the wrong genes gives a correlation near 0 and a size error of 1.34. A close prediction gives 0.99 and 0.11. Bottom left: one gene whose generated cells vary too little, with coverage 0.51. Bottom right: two genes that match one at a time but are not linked in the prediction, which gives a Wasserstein distance of 0 and an energy distance of 0.08.](../images/what-metrics-see.svg)

***Figure 1.** What each metric looks at. The data are drawn for illustration, and the scores are computed from what is drawn.*

Throughout the chapter, $p$ is one held-out gene pair and $g$ is a gene. Expression is measured on a logarithmic scale after correcting for how many molecules were captured from each cell. Each pair is scored on the twenty genes that respond to it most.

## 2. The average change

### Pattern: the correlation of the change, $\Delta r$

The measured change $\Delta_p$ lists, for each scored gene, its average expression in perturbed cells minus its average in control cells. The predicted change $\widehat{\Delta}_p$ is the same list computed from generated cells. The first metric is the Pearson correlation between the two, averaged over pairs:

$$\Delta r = \mathrm{mean}_p \left[ \mathrm{corr}\left( \widehat{\Delta}_p, \Delta_p \right) \right].$$

It asks whether the genes that should rise the most do rise the most, and whether the genes that should fall do fall. A score of $1$ means the pattern is exactly right, and $0$ means there is no relation.

**What it misses: size.** A correlation does not change when one list is multiplied by a positive number. A model that predicts every change at half its true size still scores $1$, as the first example in Figure 1 shows.

It is also important to correlate the *change* and not the expression itself. Perturbed and control cells are alike in most genes, so a model that returns the control cells unchanged would score a high correlation on raw expression while predicting no effect at all.

### Size: the relative error, $e_p$

The second metric measures how far the predicted change is from the measured one, as a fraction of the measured change:

$$e_p = \frac{\lVert \widehat{\Delta}_p - \Delta_p \rVert}{\lVert \Delta_p \rVert},$$

where $\lVert \cdot \rVert$ is the length of a vector, the square root of the sum of its squared entries. The reported number is the average over pairs, and lower is better. The scale is easy to read:

- $e_p = 0$ is a perfect prediction.
- $e_p = 0.5$ means the error is half as large as the change itself. A model with the right pattern at half the size scores exactly this.
- $e_p = 1$ is what you get by predicting no change at all. A model above $1$ is further from the truth than that.

Because $e_p$ reacts to both the pattern and the size, the two metrics are most useful as a pair. High $\Delta r$ with high $e_p$ says that the model has found the right genes and the wrong scale, which is often a calibration problem that can be fixed on its own.

**What both miss: everything except the average.** A model that returns the same average cell two hundred times gets full marks on both.

## 3. The population, one gene at a time

For the next three metrics, take one gene and compare its values across the generated cells with its values across the measured cells. Coverage and the Wasserstein distance are then averaged over the twenty genes, spread correlation combines the genes into one correlation, and all three are averaged over the pairs.

### Spread correlation: which genes vary?

Some genes respond almost identically in every cell, and others vary widely. Compute the standard deviation of each gene across the generated cells and across the measured cells, then correlate the two lists:

$$\mathrm{spread}_p = \mathrm{corr}_g\left( \mathrm{std}_g(\mathrm{generated}), \mathrm{std}_g(\mathrm{measured}) \right).$$

A value near $1$ means the model knows which genes vary most. Like any correlation, it says nothing about whether the overall amount of variation is right.

### Coverage: is the amount of variation right?

Take the generated cells and find the interval that holds the middle 80% of their values, from the 10th to the 90th percentile. Then count how many *measured* cells fall inside it. If the generated population varies as much as the real one and sits in the right place, the answer is about 80%.

- **Well below $0.80$:** the generated cells are too much alike, or they are in the wrong place.
- **Well above $0.80$:** the generated cells vary too much.

**Two things to know before reading it.** First, the target shifts when the data contain many exact zeros, which single-cell data do. If more than 10% of the cells read zero for a gene, the interval starts at zero and includes all of them, so it holds more than 80%. For our data, real cells scored against other real cells give about $0.83$, and that is the value to aim for. Second, coverage can look right for the wrong reason, because a population that is too wide and in the wrong place can still reach $0.80$. Read it together with the next metric.

### Wasserstein distance: how far apart are the two distributions?

Picture the generated values of one gene as a pile of sand and the measured values as another. The **1-Wasserstein distance** $W_1$ is the average distance each grain has to travel to turn the first pile into the second. When both samples have the same number of cells, it has a very simple recipe: sort both lists and average the absolute differences.

$W_1$ is zero only when the two distributions are identical, and it is in the same units as the data. If every generated cell is $0.3$ too high for a gene and otherwise correct, then $W_1 = 0.3$. It reacts to a wrong average, a wrong amount of variation and a wrong shape alike, which makes it a good single summary for one gene. The price is that the number alone does not say which of the three is wrong, and spread correlation and coverage help with that.

**What all three miss: how genes vary together.** They look at genes separately, so they cannot tell whether the cells with high values of one gene are also the cells with high values of another.

## 4. The population, all genes together

Treat each cell as a point with twenty coordinates, one per scored gene. The generated cells form one cloud and the measured cells another. The **energy distance** compares the clouds by averaging distances between points:

$$\mathcal{E} = 2 \mathbb{E}\lVert X - Y \rVert - \mathbb{E}\lVert X - X' \rVert - \mathbb{E}\lVert Y - Y' \rVert .$$

Here $X$ and $X'$ are two randomly chosen generated cells, $Y$ and $Y'$ are two randomly chosen measured cells, and $\mathbb{E}$ is the average over such choices. In words, take the typical distance *between* the clouds, counted twice, and subtract the typical distance *within* each of them. If the clouds are the same, the two parts cancel and the result is zero. Otherwise it is positive.

Because it uses whole cells, the energy distance can notice when each gene looks right and the combination does not, as in the bottom right of Figure 1. It also reacts to everything the gene-by-gene metrics react to, and those effects are usually larger. A high energy distance therefore says "the populations differ", and a low one, with good scores elsewhere, says that the joint structure is right too.

## 5. Which mistake does each metric catch?

The surest way to learn what a metric sees is to give it a known mistake. We took real cells and damaged them in one way at a time. For each held-out pair, half of its measured cells played the prediction and were scored against the other half. The first row below leaves them untouched, so it shows what a perfect model would score with this many cells.

| Prediction | $\Delta r$ | $e_p$ | spread | coverage | $W_1$ | energy |
|---|---|---|---|---|---|---|
| **Real cells, untouched** | $0.98$ | $0.17$ | $0.86$ | $0.83$ | $0.15$ | $0.14$ |
| Change at half its size | $0.98$ | $\mathbf{0.51}$ | $0.86$ | $\mathbf{0.70}$ | $\mathbf{0.40}$ | $\mathbf{0.64}$ |
| Change at twice its size | $0.98$ | $\mathbf{1.05}$ | $0.86$ | $\mathbf{0.61}$ | $\mathbf{0.78}$ | $\mathbf{2.31}$ |
| Change on the wrong genes | $\mathbf{-0.01}$ | $\mathbf{1.26}$ | $0.86$ | $\mathbf{0.55}$ | $\mathbf{0.82}$ | $\mathbf{3.49}$ |
| Every cell equal to the average cell | $0.98$ | $0.17$ | undefined | $\mathbf{0.00}$ | $\mathbf{0.71}$ | $\mathbf{2.39}$ |
| Cells vary 1.5 times too much | $0.98$ | $0.17$ | $0.86$ | $\mathbf{0.95}$ | $\mathbf{0.40}$ | $\mathbf{0.41}$ |
| Each gene right, genes not linked | $0.98$ | $0.17$ | $0.86$ | $0.83$ | $0.15$ | $\mathbf{0.19}$ |
| No effect: control cells | $\mathbf{0.00}$ | $\mathbf{1.00}$ | $\mathbf{0.45}$ | $\mathbf{0.56}$ | $\mathbf{0.75}$ | $\mathbf{2.53}$ |

Bold marks the scores that noticed. Three things stand out.

- **No single metric catches everything.** $\Delta r$ stays at $0.98$ in five of the seven damaged rows.
- **Only the energy distance notices unlinked genes**, and the signal is small: $0.19$ against $0.14$. It is in the same direction for 19 of the 20 pairs. If links between genes are your main question, use a metric aimed at them, for example by comparing the two gene-by-gene correlation matrices directly.
- **A perfect model does not score zero.** Two samples of the same population always differ a little, so $W_1$ and the energy distance have a floor, here $0.15$ and $0.14$. Scores are easier to judge between this row and the last one.

The script is [`29_what_the_metrics_see.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/29_what_the_metrics_see.py). It takes about a minute on a laptop, and adding a mistake you worry about takes one line. Trying this on your own metrics before using them is time well spent.

## 6. Reading the models with all six

Here are the current models on the same twenty pairs. The sum of single-gene effects predicts only an average, so it has no population scores.

| Model | $\Delta r$ | $e_p$ | spread | coverage | $W_1$ | energy |
|---|---|---|---|---|---|---|
| Real cells, for reference | $0.98$ | $0.17$ | $0.86$ | $0.83$ | $0.15$ | $0.14$ |
| Sum of the two single-gene effects | $0.961$ | $0.289$ | | | | |
| Conditional VAE | $0.939$ | $0.455$ | $0.819$ | $0.776$ | $0.262$ | $0.355$ |
| Our model, co-adapted, encoder from random weights | $0.921$ | $0.461$ | $0.738$ | $0.811$ | $0.304$ | $0.478$ |
| Our model, co-adapted, encoder from JEPA pretraining | $0.900$ | $0.472$ | $0.701$ | $0.797$ | $0.315$ | $0.564$ |
| Our model, frozen encoder | $0.837$ | $0.591$ | $0.660$ | $0.771$ | $0.412$ | $0.919$ |

Each group of columns adds something.

- **The size error narrows the gap.** The conditional VAE is ahead of our best model on the pattern, $0.939$ against $0.921$. On size the two are about level, $0.455$ against $0.461$.
- **Coverage hardly separates the models.** All of them are between $0.77$ and $0.81$, so all generate roughly the right amount of variation.
- **The distances do separate them.** Co-adaptation, which trains the encoder and the decoder together, takes the energy distance from $0.919$ to $0.478$. Real cells score $0.14$, so there is still room for every model.

## 7. Choosing metrics for your own project

Start from the claim you want to make.

| If you want to claim that the model | Use | Check it with |
|---|---|---|
| finds which features respond | correlation of the change | the relative error |
| predicts how large the response is | relative error | the correlation, to see whether the pattern or the size is off |
| reports its uncertainty correctly | coverage | $W_1$, since coverage can be right by accident |
| reproduces each feature's distribution | $W_1$ | spread and coverage, to see what is wrong |
| generates realistic samples as a whole | energy distance | a direct comparison of feature correlations |

Other metrics fill the same roles. The **maximum mean discrepancy** (MMD) is a close relative of the energy distance in which you choose how similarity between points is measured. The **Kolmogorov-Smirnov statistic** compares one feature at a time through the largest gap between the two cumulative distributions. A **classifier test** trains a model to tell generated samples from real ones, and the nearer its accuracy is to chance, the better the generator. It can find differences that no fixed formula was designed for, but its result depends on the classifier you train.

Four habits make any of these comparable between models:

1. **Treat generated data exactly like measured data.** Apply the same normalization, in the same order. For count data, score sampled counts and not expected rates, because rates leave out the randomness of measurement and make every population look too narrow.
2. **Use the same number of samples for every model.** Distances between finite samples depend on the sample size.
3. **Always compute the two reference rows**, real data against real data and "nothing happens". They turn a bare number into a position on a scale.
4. **Keep one primary metric** ([Chapter 1](01-what-are-you-measuring.md)) and report the others as description.

## 8. Try it

All of these metrics are in [`ssllab.eval`](https://github.com/pleiadian53/ssl-lab/tree/main/src/ssllab/eval). Each takes the generated cells, the measured cells and the features to score.

```python
import numpy as np
from ssllab.eval.calibration import energy_distance, interval_coverage, mean_wasserstein, spread_correlation

rng = np.random.default_rng(0)
widths = np.array([0.5, 1.0, 1.5, 2.0])            # four features that vary by different amounts
measured = rng.normal(0, widths, (500, 4))
generated = rng.normal(0, 0.5 * widths, (500, 4))  # right center, half the variation
features = range(4)

print(spread_correlation(generated, measured, features))  # close to 1: the right features vary most
print(interval_coverage(generated, measured, features))   # about 0.47, well below 0.80: too narrow
print(mean_wasserstein(generated, measured, features))    # about 0.5
print(energy_distance(generated, measured, features))     # above 0: the populations differ
```

The next chapter looks at something every metric here takes for granted: the choice of which genes to score.

---

*Previous: [What are you actually measuring?](01-what-are-you-measuring.md) Up: [Running an experiment you can trust](index.md). Next: [The scoring seam](03-the-scoring-seam.md).*
