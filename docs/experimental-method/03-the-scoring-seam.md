# Chapter 3 — The scoring seam: choosing what to score

*A metric is rarely computed on everything. Some rule picks the genes, test questions or time windows that count, and that rule decides what the metric can see. This chapter shows how to choose the rule, how to check what it picked, and how to keep it from changing unnoticed.*

---

## 1. Every metric has a selection in front of it

Our dataset measures five thousand genes in every cell, and switching on two genes changes only some of them. Scoring all five thousand would mostly test whether a model can leave unaffected genes alone. So each gene pair is scored on the twenty genes that respond to it most.

The selected items are called the **support** of the metric. The place where they are chosen, between the data and the score, is what we call the **scoring seam**. It deserves attention for a simple reason: everything after it depends on it. A metric computed on badly chosen genes still returns a normal-looking number, and no check on the metric itself will notice.

The seam usually sits in a preprocessing script, a few lines that rank and cut. In ours it is the line that decides what "respond most" means.

## 2. Two rules that sound alike

There are two common ways to rank genes by their response to a treatment.

**Fold change** asks by what factor a gene's activity was multiplied. Write $\bar{x}_g^{\mathrm{pert}}$ for the average expression of gene $g$ in treated cells and $\bar{x}_g^{\mathrm{ctrl}}$ for its average in control cells. The usual definition is

$$\log_2 \mathrm{FC}_g = \log_2 \frac{\bar{x}_g^{\mathrm{pert}} + \varepsilon}{\bar{x}_g^{\mathrm{ctrl}} + \varepsilon},$$

where $\varepsilon = 10^{-9}$ is a tiny constant that prevents a division by zero.

**A rank test** asks how consistently the gene differs between the two groups. The Wilcoxon test sorts all cells by their expression of gene $g$, adds up the ranks $U_g$ of the treated cells, and compares that sum with what chance would give:

$$z_g = \frac{U_g - \mathrm{E}[U_g]}{\mathrm{sd}[U_g]}.$$

Here $\mathrm{E}[U_g]$ and $\mathrm{sd}[U_g]$ are the average and standard deviation of the rank sum when the treatment does nothing. A large $z_g$, positive or negative, means that treated cells sit consistently above or below the controls.

Both rules claim to find the genes that respond most. On real data they pick completely different genes.

![Left: every gene of AHR+KLF1, by the share of treated cells in which it is detected and the size of its change. The twenty genes with the largest fold change sit together at zero detection and zero change, while the twenty with the clearest rank test are detected in most cells and change by 0.5 to 1.5. Right: the changes as bars, invisible for the first group and large for the second.](../images/choosing-genes.svg)

***Figure 1.** The two rules applied to one held-out gene pair, measured in 476 treated cells.*

The same happens for all twenty test pairs. Averaged over them, the selected genes look like this:

| The twenty genes picked by | Average expression in treated cells | Size of the change | Treated cells that express the gene | Statistically significant |
|---|---|---|---|---|
| largest fold change | $0.0006$ | $0.02$ | $0\%$ | $0\%$ |
| clearest rank test | $2.40$ | $0.75$ | $90\%$ | $100\%$ |

For comparison, the average expression over all genes is about $0.4$.

The choice decides the benchmark. On the rank-test genes, our model with a frozen encoder scores $0.84$ in correlation of the change and the conditional VAE scores $0.94$. On the fold-change genes, the same stored predictions score $-0.19$ and $0.02$. The second pair of numbers says nothing about the models, because there was no response to predict. [This script](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/30_what_the_gene_list_decides.py) computes both.

## 3. Why fold change picks silent genes

Take a gene that is almost never active, with an average of $0.02$ in control cells because a few of the 11,726 controls happened to show it. Suppose that none of the 476 treated cells do. Its fold change is

$$\log_2 \frac{0 + 10^{-9}}{0.02 + 10^{-9}} \approx -24.$$

A gene that truly doubles has a value of $1$. The silent gene wins the ranking by a wide margin, although all that happened is that a rare event was not seen in a smaller group of cells.

This is a property of ratios in general. A ratio becomes extreme when one of its parts is close to zero, whatever the reason. The rank test behaves differently. Nearly all cells have the same value for that gene, zero, so they are tied and the rank sum stays close to its expected value. The gene ends up at the bottom of the list, where it belongs.

You can see the difference with two made-up genes:

```python
import numpy as np
from scipy.stats import mannwhitneyu, norm

rng = np.random.default_rng(0)
# a silent gene: seen in 1% of control cells and in no treated cell
silent = np.repeat([2.0, 0.0], [100, 9900]), np.zeros(476)
# a responding gene: its average doubles
real = rng.poisson(2, 10000), rng.poisson(4, 476)

for name, (ctrl, pert) in {"silent": silent, "real": real}.items():
    fold = np.log2((pert.mean() + 1e-9) / (ctrl.mean() + 1e-9))
    # mannwhitneyu is the Wilcoxon rank-sum test; turn its p-value into |z|
    z = norm.isf(mannwhitneyu(pert, ctrl).pvalue / 2)
    print(f"{name}: fold change {fold:.1f}, rank test {z:.1f}")
# silent: fold change -24.3, rank test 2.2
# real: fold change 1.0, rank test 20.4
```

By fold change the silent gene wins, $24$ to $1$. By the rank test the real one does, $20$ to $2$.

## 4. Choose a rule that cannot fail this way

There are two ways to deal with a ranking rule that has a weak spot. You can add a filter, for example "ignore genes expressed in fewer than 10% of cells". Or you can choose a rule without the weak spot. We call such a rule **self-guarding**.

A filter works as long as everyone remembers to apply it. It can get lost when the code is copied to another project or rewritten. A self-guarding rule has nothing to lose. So prefer the second, and use filters as an additional check.

Three questions help to judge a selection rule before you use it:

- **What would an item need to look like to come out on top?** Try to construct a useless item that would win, such as the silent gene above.
- **Does the rule take noise into account?** Test statistics do, because they divide by the variation that chance would produce. Ratios and raw differences do not.
- **Does it use anything from the model being tested?** The support may depend on the measured data. It should never depend on a model's predictions, because then each model would be graded on a different exam.

## 5. Symptoms of a badly chosen support

When scores come back, some patterns point at the selection rather than at the model.

| Symptom | What it can mean | Example with silent genes |
|---|---|---|
| A score that does not move at all when the model changes | the data fix the answer | coverage is exactly $1.00$ for every model: all measured values are zero, and any interval that contains zero covers them |
| A correlation near zero or negative for every model | the true values hardly vary, so their order is noise | spread correlation, which compares how much each gene varies, comes out near zero or below |
| Good and poor models score about the same | the support contains little to predict | two models that differ by $0.10$ on responsive genes both score near zero |

If you see one of these, print the selected items before you change the model. A look at twenty gene names and their expression takes a minute.

## 6. Put a check at the seam

The script that selects our genes checks its own output and refuses to save a bad selection:

- a gene is eligible only if at least 10% of the treated cells express it and its difference from control is significant, with an adjusted p-value below $0.05$;
- if the typical selected gene is found in fewer than 5% of cells, or fewer than half of the genes are significant, the script stops with an error.

With the rank test in place, these conditions are almost always met. Keep the check anyway. It protects against the next change, when someone adds a dataset or tries a different ranking.

One rule follows from the check: **do not fill up a short list.** For 4 of our 236 perturbations, fewer than twenty genes pass, in one case only three. They are scored on the genes they have. Adding the next genes in line would bring back the ones that the check just rejected.

## 7. What a selection leaves out

A good support still hides something. Ours contains only genes that respond, so a model that wrongly changes a hundred other genes is not penalized for them. If that matters for your use, add a second support, for example a random sample of genes that did not respond, and report the two scores separately.

Write down next to each metric which items it uses and which it ignores. That is part of the metric's definition.

## 8. The same seam in other fields

| Field | The selection | How it can go wrong |
|---|---|---|
| Language models | the "hard" subset of a benchmark | if hard means "a reference model got it wrong", the subset fills up with mislabeled and ambiguous questions |
| Reinforcement learning | which episodes enter the average | dropping episodes that ran out of time removes the failures |
| Forecasting | which time windows are tested | skipping windows with missing values often skips the storms, outages and other unusual periods |
| Search | which documents were judged for relevance | if only the results of older systems were judged, a new system is marked down for finding something better |
| Classification | which classes are kept | removing rare classes may remove the ones that matter most |

## 9. In practice

1. Find the line of code that chooses what is scored. If a library default chooses it, read what that default does.
2. Print the chosen items and look at them.
3. Compare them with all items: are they active, significant, and typical of what you want to test?
4. Add a check that stops the pipeline when the selection stops making sense.

---

*Previous: [Evaluation metrics](02-evaluation-metrics.md). Up: [Running an experiment you can trust](index.md). Next: [Building a benchmark](04-benchmarking.md).*
