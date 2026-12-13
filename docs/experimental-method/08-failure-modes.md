# Chapter 8 — Failure modes: how to tell when a result is wrong

*Most mistakes in an experiment do not cause an error message. The program finishes and prints a number. This chapter describes the signs that give such mistakes away, what usually causes them, and the safeguards that catch them early.*

---

## 1. Signs to watch for

| What you see | A likely cause | Section |
|---|---|---|
| The training loss improves and the score does not | the loss measures something other than your goal | 2 |
| A score stays exactly the same whatever you change | the data or the scoring decide it, not the model | 3 |
| The same command gives a different number than last week | an input file was replaced | 4 |
| A result changes when an unrelated setting changes | generated and real data are treated differently | 5 |
| A finished job has no results, or a "failed" one does | you looked at a message and not at the job | 6 |
| A tiny improvement with an extremely small p-value | the wrong thing was counted as an observation | 7 |
| A result that is much better than expected | test data reached the training | 8 |

Each section below gives the cause, an example and a safeguard.

## 2. The loss improves and the model does not

**Cause.** A training loss is chosen because a computer can minimize it. It is related to what you want, but it is not the same thing. Past some point the two can part ways.

**Example.** Our transition learns to turn control cells into treated cells from pairs of one control cell and one treated cell. The measured data do not say which cells belong together, so the pairs are drawn at random. A refinement called optimal transport instead matches each control cell with a treated cell close to it. This makes the training target less noisy, and the loss fell from about $1.96$ to $1.48$. The score on held-out gene pairs dropped by $0.021$, a small but established loss. The new matching had made the training problem easier. It had not made the model better at the task.

**Safeguard.** Report the score next to the loss for every run, and choose between variants by the score on validation data. When the two disagree, find out why. The disagreement tells you something about your loss.

## 3. A score that never moves

**Cause.** If a score does not respond to changes in the model, the model does not determine it.

**Example.** Coverage is the share of measured cells that fall inside the model's predicted 80% interval. Suppose it is exactly $1.00$ for every model you try. That looks like a model whose intervals are too wide. It can also mean that the scored genes are silent: if every measured value is zero, any interval that includes zero covers all of them. [Chapter 3](03-the-scoring-seam.md) shows how such genes get selected.

**Safeguard.** Test the metric with predictions whose quality you know, before you use it to judge a model. Feed in the true answer, a damaged version of it, and a constant. The scores should come out best, worse and worst. [Chapter 2](02-evaluation-metrics.md) does this for all six of our metrics.

## 4. The same command, a different number

**Cause.** One of the inputs has changed. Typical ways are copying a whole results folder between machines, so that old files replace new ones, or a cache that is not rebuilt when the code changes.

**Example.** Experiments run on a rented machine, and results are copied back to a laptop. If the remote folder contains an outdated gene list and everything is copied, the outdated list silently replaces the current one. Every score computed afterwards uses the wrong genes, and each of them looks reasonable.

**Safeguards.**

- Copy named files from named runs, and never a whole folder over another.
- Store in each result what it was made from: the model file, the data version, the gene list, and the settings. A short fingerprint of each file, called a hash, is enough to notice a change.
- Before each new comparison, score an old model again and check that its stored score comes back exactly. We do this in every round, because one quick check covers data, code and settings at once.

If a fixed input no longer gives a fixed output, stop and find the reason before you run anything else.

## 5. Real and generated data treated differently

**Cause.** Measured data pass through several processing steps before they are scored. If the generated data skip one of them, or go through a slightly different version, the score measures the processing.

**Example.** Sequencing captures a different number of molecules from each cell, so measured cells are divided by their own total. Generated cells have totals as well. Dividing them by one fixed number instead leaves extra variation in some genes and removes it in others. On one and the same set of generated cells, coverage was $0.80$ with the correct step and $0.38$ with the fixed number.

**Safeguard.** Use one function for both kinds of data. Then test it: take real cells, pass them through the path meant for generated cells, and confirm that they score like real cells.

## 6. Looking at the message and not at the job

**Cause.** With remote or long-running jobs, you rarely see the job itself. You see a log window, a progress bar or the last line of a script, and each of these can fail on its own.

**Example.** A laptop goes to sleep and the connection to a training job breaks. The log stops and the local command reports an error, while the job on the remote machine finishes normally. The opposite also occurs: a script prints "done" in its last line even though a step in the middle failed.

**Safeguard.** Ask the system that runs the job for its status, and check that the expected output files exist, are complete and were written by this run. Let scripts stop at the first error, so that the last line is reached only after success.

## 7. Counting the wrong thing

**Cause.** Measurements that belong to the same item are counted as if they were independent.

**Example.** Our test set has twenty gene pairs and thousands of cells. Cells from one pair share the same treatment and the same prediction, so they cannot count as separate tests of the model. Treating them that way would make almost any difference look certain.

**Safeguard.** Decide what counts as one observation before you compute anything, and save one score for each. [Chapter 1](01-what-are-you-measuring.md) explains how to choose.

## 8. Too good to be true

**Cause.** Information about the test items has reached the training. This is called **leakage**.

**Examples.** An encoder is pretrained on every available cell, including the ones held out for testing. Near-copies of test items sit in the training set. A setting is tuned by looking at the test score, again and again.

**Safeguards.** Hold out the test items from every stage, including pretraining. Tune on separate validation data. Compare the result with the best possible score, the one that real data achieve against other real data. If a model gets above it, look for a leak before you celebrate.

## 9. Let every stage check its own output

The safeguards above have something in common. Each one catches a mistake close to where it happens. The script that selects genes knows what a sensible gene list looks like. The scoring script, three steps later, does not. It computes a score from whatever it receives.

So give each stage a few checks on its own output, and let it stop if one fails:

```python
def check_gene_list(detected, p_values):
    """Refuse a list of scored genes that the treatment did not affect."""
    if np.median(detected) < 0.05:
        raise RuntimeError("selected genes are almost silent")
    if np.mean(p_values < 0.05) < 0.5:
        raise RuntimeError("most selected genes do not differ from control")
```

Good checks are specific and cheap: the number of items, the range of values, the share of zeros, whether names match between two files. Raise an error instead of printing a warning, because warnings scroll by.

A check that has never failed is still worth keeping. It guards against changes that have not been made yet.

## 10. When a number looks strange

Work from the cheapest explanation to the most expensive one:

1. **Run the same command again.** If the number changes, look at inputs and seeds (sections 4 and 5).
2. **Score the true answer and a constant.** If these do not come out best and worst, the fault is in the scoring (section 3).
3. **Look at the items.** Print a few scored items with their predicted and true values.
4. **Compare with the last version that worked.** Undo the changes one at a time.
5. **Then look at the model.**

It is natural to begin with the model, since that is the part we find most interesting. The first three steps take minutes and settle many cases.

---

*Previous: [From a difference to a verdict](07-from-difference-to-verdict.md). Up: [Running an experiment you can trust](index.md). Next: [The ceiling](09-the-ceiling.md).*
