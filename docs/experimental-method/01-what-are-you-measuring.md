# Chapter 1 — What are you actually measuring?

*Before choosing a metric, decide what it will be computed on, one item at a time. This chapter covers the three decisions that make every later analysis possible: what counts as one observation, what the evaluation code should save, and which result will decide the question.*

---

## 1. Start with one observation

A reported score usually has a name and a number: "accuracy, 84 percent" or "correlation, 0.92". To know how far to trust it, you need one more thing: how much the number would move if you had tested on different examples. That depends on what you count as **one observation**.

The observation, also called the **unit of analysis**, is the thing you want your conclusion to be about. If you want to claim that a model handles gene combinations it has never seen, then one observation is one unseen gene combination. If you want to claim that a chatbot answers questions well, it is one question.

Choose it before you write the evaluation, because the code has to produce a score for each one.

## 2. Save a score per item, not only the average

Compare two ways of ending an evaluation script. The first pools everything into one number:

```python
score = pearson_correlation(all_predictions, all_truths)
```

The second computes a score for each item and averages at the end:

```python
scores = {item: score_one(item) for item in test_items}      # one number per item
report = {"per_item": scores, "mean": np.mean(list(scores.values()))}
```

Both give you a headline number. Only the second lets you ask the questions that follow. How much do the scores vary? Which items does the model fail on? Is model A better than model B on most items, or only on two of them? Every tool in the later chapters, from confidence intervals to paired comparisons, starts from that list of per-item scores, and it cannot be recovered from the average.

## 3. The worked example

Our model predicts what a population of cells looks like after two chosen genes are switched on. The test set is twenty gene pairs that were held out of training, so one observation is one gene pair.

For a held-out pair $p$, the score compares two lists of numbers. The first is the measured change $\Delta_p$: for each gene, its average expression in the perturbed cells minus its average in untreated control cells. The second is the predicted change $\widehat{\Delta}_p$, computed the same way from the cells the model generates. The score is their correlation,

$$r_p = \mathrm{corr}\left( \widehat{\Delta}_p, \Delta_p \right),$$

taken over the twenty genes that respond most to that pair. [Chapter 3](03-the-scoring-seam.md) explains how those genes are chosen and why the choice matters.

One model therefore gives twenty scores, one per pair, and the number in the results table is their average, written $\Delta r$:

$$\Delta r = \frac{1}{n} \sum_{p=1}^{n} r_p, \qquad n = 20 .$$

When a table in this series says $0.921$, there are twenty numbers behind it, and those twenty are what gets compared between models.

## 4. What not to count

The calculation above uses hundreds of cells, twenty genes and three training runs. It is tempting to count those instead, because there are more of them.

- **Cells are ingredients.** A pair's score is computed from its cells. More cells make that one score steadier, but they do not tell you how the model does on another pair.
- **Genes are coordinates.** A correlation over twenty genes is one number, not twenty.
- **Training runs answer a different question.** Retraining with a new random seed shows how stable the training is. It does not add a new test case. [Chapter 5](05-seeds-and-noise.md) covers what seeds are good for.

Counting ingredients as observations is called **pseudoreplication**, and it makes results look far more certain than they are. With 100,000 cells counted as observations in place of 20 pairs, every error bar would shrink by a factor of about $\sqrt{100000/20} \approx 70$, although nothing new has been learned about unseen pairs.

The same choice comes up in every field:

| Field | One observation | Often counted by mistake |
|---|---|---|
| Language models | one prompt or task | tokens, or several answers to the same prompt |
| Reinforcement learning | one training run, or one episode | time steps |
| Forecasting | one series, or one forecast start date | individual time points |
| Search | one query | retrieved documents |
| Clinical data | one patient | visits, heartbeats or image patches |

A useful test is to ask what you would need more of to be more certain. If the answer is "more patients", then the patient is the observation.

## 5. Choose the deciding result in advance

Most evaluations produce many numbers. With four models to compare and six metrics, there are already more than twenty comparisons you could make. Suppose none of the models truly differ. At the usual threshold of $0.05$, each comparison still has a one in twenty chance of looking like a real difference, so twenty of them give you

$$20 \times 0.05 = 1$$

false discovery on average. It will look exactly like a true one.

The remedy costs nothing. Before looking at any result, name one **primary endpoint**: the metric and the comparisons that will decide the question. Everything else is **secondary**. Secondary results are still worth reporting, with their intervals, because they describe how a model behaves and suggest what to test next. When one of them looks interesting, make it the primary endpoint of the next experiment and test it there.

In our project each round of experiments names its primary endpoint in a short protocol that is saved before the first run. For most rounds it is $\Delta r$. Rounds that ask a different question name a different one. When the question was whether models get the *size* of the change right, for instance, the primary endpoint was a size error, which [Chapter 2](02-evaluation-metrics.md) introduces. [Chapter 4](04-benchmarking.md) shows what such a protocol contains.

## 6. Checklist

Before running an experiment, write down the answers to four questions.

1. **What is one observation, and how many do I have?** If the answer is "the test set", the evaluation needs a smaller unit.
2. **Does my code save a score for every observation?** If it saves only the average, change it now.
3. **What is the primary endpoint?** One metric, with the comparisons it will decide.
4. **What can this metric not see?** Every metric misses something, and the next chapter is about finding out what.

---

*Up: [Running an experiment you can trust](index.md). Next: [Evaluation metrics](02-evaluation-metrics.md).*
