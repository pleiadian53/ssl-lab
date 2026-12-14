# Chapter 2 — Evaluation metrics: what each number can see

*A generative model can be right in one way and wrong in another. It can move the right genes by the wrong amount, or get the average cell right while every generated cell looks the same. This chapter introduces the six metrics we use, shows which mistakes each one catches, and explains how to choose among them.*

---

## 1. Two questions, two groups of metrics

Our model generates a population of cells after a perturbation, here two genes switched on together. There are two natural questions to ask about its output.

**Is the average change right?** Average the generated cells, subtract the average control cell, and compare the result with what was measured. Two metrics answer this, one for the pattern of the change and one for its size.

**Is the population right?** Cells that receive the same perturbation do not all respond alike. Some respond strongly and some hardly at all. Four metrics compare the generated cells with the measured ones as populations, three of them one gene at a time and one with all genes together.

Throughout the chapter, $p$ is one held-out gene pair and $g$ is a gene. Expression is measured on a logarithmic scale after correcting for how many molecules were captured from each cell. Each pair is scored on the twenty genes that respond to it most.

## 2. The average change

![Predicted and measured change of eight genes, three examples. Right genes at half the size give a correlation of 1.00 and a size error of 0.50. The right size on the wrong genes gives a correlation near 0 and a size error of 1.34. A close prediction gives 0.99 and 0.11.](../images/pattern-and-size.svg)

***Figure 1.** The two scores of the average change. The bars are drawn for illustration, and the scores are computed from them.*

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

What varies in a population of cells is gene expression. Take two hundred cells in which the same two genes were switched on, and read one gene, say S100A11, in each of them. You get two hundred different numbers: $0$ in a few cells, around $2$ in most, above $3$ in some. Part of this is biology, since cells respond differently to the same perturbation, and part is the randomness of counting molecules. When this chapter speaks of the *variation* or the *spread* of a gene, it means how much these numbers differ from one cell to the next.

The next three metrics compare two such lists of numbers for the same gene: its expression in each generated cell, and its expression in each measured cell. Coverage and the Wasserstein distance are then averaged over the twenty genes, spread correlation combines the genes into one correlation, and all three are averaged over the pairs.

The figures from here on show real cells from two held-out gene pairs, together with cells that two models generated for them.

### Spread correlation: which genes vary?

Some genes respond almost identically in every cell, and others vary widely. The left side of Figure 2 shows one of each. GAPDH, a gene that every cell needs all the time, reads close to $4$ everywhere. AIF1 is silent in a third of the cells and clearly active in others.

![Left: sixty measured cells for GAPDH, all close to 4, and for AIF1, spread between 0 and 3. Right: the spread of twenty genes among measured and among generated cells. For the conditional VAE the points follow the diagonal, with correlation 0.95. For our frozen-encoder model they scatter more, with correlation 0.65.](../images/spread-correlation.svg)

***Figure 2.** Spread correlation for the pair FOSB+UBASH3B. On the right, every dot is one of the twenty scored genes.*

To score this, compute the standard deviation of each gene across the generated cells and across the measured cells, then correlate the two lists:

$$\mathrm{spread}_p = \mathrm{corr}_g\left( \mathrm{std}_g(\mathrm{generated}), \mathrm{std}_g(\mathrm{measured}) \right).$$

A value near $1$ means the model knows which genes vary most, as the VAE does here. Our frozen-encoder model makes some steady genes too variable and some variable ones too steady.

**What it misses: the overall amount of variation.** Like any correlation, it does not change when every spread is halved. All the dots would move down together and stay in line.

### Coverage: is the amount of variation right?

Coverage asks whether a gene's expression differs from cell to cell by the right amount in the generated population. It works with one gene at a time, and Figure 3 goes through it for S100A11, after AHR and KLF1 were switched on together.

![Top: fifty generated cells, each placed at its expression of S100A11. The lowest and the highest tenth are left out, and the middle 80% lie between 1.1 and 3.0. Bottom: fifty measured cells on the same scale. 41 of them have a value between 1.1 and 3.0, a coverage of 0.82.](../images/coverage-steps.svg)

***Figure 3.** Coverage for one gene. The generated cells come from the conditional VAE, which never saw this gene pair in training. Fifty cells stand for each population.*

1. **Read the gene in every generated cell.** Each cell gives one number, its expression of S100A11. Sort these numbers from low to high.
2. **Find where most of them lie.** Set aside the lowest tenth and the highest tenth. The cells that remain, the middle 80%, have values between $1.1$ and $3.0$. In effect the model says: "if you switch on AHR and KLF1, about 80% of the cells will have an S100A11 expression between $1.1$ and $3.0$." This range is called the model's 80% interval.
3. **Check this against the laboratory.** Read the same gene in the measured cells, and count how many have a value between $1.1$ and $3.0$. Here it is $41$ out of $50$, so the coverage is $41/50 = 0.82$.

The model said 80%, and reality said 82%. The figure shows fifty cells to keep the dots countable. Over all $238$ measured cells in this comparison the coverage is $0.87$, so the model's range for this gene is slightly too wide. The same is done for each of the twenty scored genes, and the results are averaged.

Why is this a test of the *amount* of variation? Because the width of the range depends on how much the generated cells differ from each other. Figure 4 keeps the measured cells the same and changes only that.

![The same fifty measured cells for S100A11 under three generated populations. If the generated cells are too alike, their middle 80% runs from 1.9 to 2.6, and 27 of 50 measured cells are inside. If they vary like real ones, it runs from 1.5 to 3.0, and 39 of 50 are inside. If they vary too much, it runs from 1.0 to 3.5, and 48 of 50 are inside.](../images/coverage.svg)

***Figure 4.** The same measured cells, three generated populations. The middle population is made of other real cells with the same two genes switched on. For the left and the right one, we squeezed and stretched their values around the average.*

On the left, the generated cells have almost the same S100A11 value, so their range is narrow, from $1.9$ to $2.6$, and nearly half of the real cells fall outside. On the right, the generated values are scattered widely, from $1.0$ to $3.5$, and almost every real cell falls inside. In the middle, the generated values differ as much as real ones do, and about 80% of the real cells are inside.

So the target is $0.80$, and a higher value is not better:

- **Well below $0.80$:** the generated cells are too much alike, or their values are in the wrong place. Many real cells have values the model did not expect.
- **Well above $0.80$:** the generated cells differ too much. The model is hardly ever wrong, because its range includes almost everything.

**Why 80%?** It is a convention, and other levels are just as valid. We could take the middle 50% of the generated cells and check that about 50% of the measured cells have a value in that range, or do the same with 95%. The two shares should agree at any level. To see what the choice changes, we repeat the test of Figure 4 at three levels, now for all genes and gene pairs:

![Share of measured cells inside the interval at three levels. Middle 50%: 22% for cells that are too alike, 56% for real cells, 72% for cells that vary too much. Middle 80%: 40%, 83% and 95%. Middle 95%: 55%, 95% and 99%.](../images/coverage-levels.svg)

***Figure 5.** Coverage at three levels, averaged over all genes and held-out pairs. Cells that are too alike vary half as much as real ones, and cells that vary too much 1.5 times as much.*

- At **95%**, a population that varies far too much looks almost perfect, $99\%$ against $95\%$, because there is no room left above. The edges are also uncertain: with two hundred generated cells, only five lie beyond each end.
- At **50%**, both mistakes are easy to see, but the test says nothing about the outer half of the cells, where the unusual ones are.
- At **80%**, both mistakes are still clearly visible, most of the population is tested, and twenty cells lie beyond each end, which is enough to place the edges well.

So $80\%$ is a practical middle, not a law. If calibration is the main claim of your project, report several levels. A model whose intervals are right at 50%, 80% and 95% has the whole range right.

**Zeros move the target.** In single-cell data many values are exactly zero. If more than 10% of the generated cells read zero for a gene, the interval starts at zero and includes all of those cells, so it holds more than 80% of them. This is why real cells scored against other real cells reach $0.83$ in Figure 5. For our data, that is the value to aim for.

**What it misses: two errors that cancel.** A population that is too wide and also in the wrong place can still reach $0.80$. The next metric notices.

### Similar, but not the same cells

Figure 4 raises a question about the goal itself. Should generated cells match real ones, or should they be allowed to differ?

The population should match. The single cells should not be expected to. If the laboratory repeated the experiment, it would get different cells from the same population, and a good model behaves like such a repetition. Its cells are new, and taken together they cannot be told apart from another batch of real ones. For this reason real cells scored against other real cells are our reference for a perfect score, and not a distance of zero.

It follows that the 20% outside the interval are not a tolerance for errors. One in five *real* cells lies outside the middle 80% of real cells too. The model should produce those unusual cells as well, about as often as they occur.

Two further properties matter, and coverage tests neither.

- **Is each generated cell plausible?** Every gene can be in its usual range while the combination never occurs in a living cell. This calls for metrics that look at whole cells, which is the subject of section 4.
- **Is each generated cell new?** A model that stored its training cells and returned them would score very well on every metric in this chapter. Testing on gene pairs that were held out of training protects against this, because there is nothing to copy. If you test on conditions the model has seen, also measure how far each generated cell is from its nearest training cell. It should be about as far as a real cell that was not used in training.

### Wasserstein distance: how far apart are the two distributions?

Suppose you could take each generated cell and move its value until the group matches the measured one. The **1-Wasserstein distance** $W_1$ is the average distance you would have to move them, if you did it in the most economical way. For a single gene, that way is simple: sort both groups and match them in order, the lowest with the lowest and the highest with the highest.

![Left: twelve generated and twelve measured values for the gene PNMT, sorted and joined in order. The average length of the joining lines is 0.39. Right: three predictions at the same distance of 0.30 from the measured curve. One is shifted upward, one is too narrow, and one has two groups in place of one.](../images/wasserstein.svg)

***Figure 6.** Left: PNMT in AHR+KLF1, measured and generated by the conditional VAE, with twelve evenly spaced cells standing for each group. Right: three drawn examples.*

$W_1$ is zero only when the two distributions are identical, and it has the same units as the data. In Figure 6 the VAE's cells read PNMT about $0.4$ too low.

It reacts to a wrong average, a wrong amount of variation and a wrong shape alike. This makes it a good single summary for one gene. The price is shown on the right of the figure: three quite different mistakes have the same distance. The number says how much is wrong, and spread correlation, coverage and a plot help to find out what.

**What all three miss: how genes vary together.** They look at genes separately, so they cannot tell whether the cells with high values of one gene are also the cells with high values of another.

## 4. The population, all genes together

Treat each cell as a point with twenty coordinates, one per scored gene. The generated cells form one cloud and the measured cells another. If the clouds are well mixed, then a generated cell is on average as far from a measured cell as two measured cells are from each other. The **energy distance** tests exactly this:

$$\mathcal{E} = 2 \mathbb{E}\lVert X - Y \rVert - \mathbb{E}\lVert X - X' \rVert - \mathbb{E}\lVert Y - Y' \rVert .$$

Here $X$ and $X'$ are two randomly chosen generated cells, $Y$ and $Y'$ are two randomly chosen measured cells, and $\mathbb{E}$ is the average over such choices. The first term measures distances between the clouds and the other two measure distances within each of them. If the clouds are the same, the terms cancel and the result is zero. Otherwise it is positive.

![Top: the energy distance is twice the average distance between generated and measured cells, minus the average distance within each group. Bottom: four predictions for the genes HBZ and HBG2 against measured cells. Other real cells score 0.01, the conditional VAE 0.07, real cells with the two genes unlinked 0.04, and untreated cells 1.62.](../images/energy-distance.svg)

***Figure 7.** Top: the three averages. Bottom: two hemoglobin genes in the pair AHR+KLF1, shown for four predictions. Every dot is one cell.*

Figure 7 uses two genes so that the clouds can be drawn. HBZ and HBG2 both belong to hemoglobin and rise and fall together, so the measured cells form a slanted cloud, with a correlation of $0.73$ between the genes. The third panel shows what happens if we shuffle each gene on its own. Every gene keeps exactly its real values, so spread, coverage and $W_1$ see nothing wrong. The cloud loses its slant, and the energy distance rises from $0.01$ to $0.04$. The VAE's cells keep most of the link, with a correlation of $0.54$.

The last panel puts these numbers in proportion. Untreated cells, which are simply in the wrong place, score $1.62$. The energy distance reacts to everything the gene-by-gene metrics react to, and those effects are usually much larger than a lost link. A high energy distance therefore says "the populations differ", and a low one, with good scores elsewhere, says that the genes also vary together as they should.

## 5. Which mistake does each metric catch?

The surest way to learn what a metric sees is to give it a known mistake. We took real cells and damaged them in one way at a time. For each held-out pair, half of its measured cells played the prediction and were scored against the other half. The first row below leaves them untouched, so it shows what a perfect model would score with this many cells.

| Prediction | $\Delta r$ | $e_p$ | spread | coverage | $W_1$ | energy |
|---|---|---|---|---|---|---|
| **Real cells, untouched** | $0.98$ | $0.17$ | $0.86$ | $0.83$ | $0.15$ | $0.14$ |
| Change at half its size | $0.98$ | $\mathbf{0.51}$ | $0.86$ | $\mathbf{0.70}$ | $\mathbf{0.40}$ | $\mathbf{0.64}$ |
| Change at twice its size | $0.98$ | $\mathbf{1.05}$ | $0.86$ | $\mathbf{0.61}$ | $\mathbf{0.78}$ | $\mathbf{2.31}$ |
| Change on the wrong genes | $\mathbf{-0.01}$ | $\mathbf{1.26}$ | $0.86$ | $\mathbf{0.55}$ | $\mathbf{0.82}$ | $\mathbf{3.49}$ |
| Every cell equal to the average cell | $0.98$ | $0.17$ | undefined | $\mathbf{0.00}$ | $\mathbf{0.71}$ | $\mathbf{2.39}$ |
| Cells vary half as much as they should | $0.98$ | $0.17$ | $0.86$ | $\mathbf{0.40}$ | $\mathbf{0.38}$ | $\mathbf{0.59}$ |
| Cells vary 1.5 times too much | $0.98$ | $0.17$ | $0.86$ | $\mathbf{0.95}$ | $\mathbf{0.40}$ | $\mathbf{0.41}$ |
| Each gene right, genes not linked | $0.98$ | $0.17$ | $0.86$ | $0.83$ | $0.15$ | $\mathbf{0.19}$ |
| No effect: control cells | $\mathbf{0.00}$ | $\mathbf{1.00}$ | $\mathbf{0.45}$ | $\mathbf{0.56}$ | $\mathbf{0.75}$ | $\mathbf{2.53}$ |

Bold marks the scores that noticed. Three things stand out.

- **No single metric catches everything.** $\Delta r$ stays at $0.98$ in six of the eight damaged rows.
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
- **Coverage hardly separates the models.** All of them are between $0.77$ and $0.81$, close to the $0.83$ of real cells, so all generate roughly the right amount of variation.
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
