# Chapter 9a — Probes, and other deliberately weak instruments

*A companion to [Chapter 9](09-the-ceiling.md), which finds the stage of a pipeline that holds the result back. This chapter is about a tool that helps with that and with many other questions: put a very simple model on top of a trained one, and see what it can read. It explains how to build such a probe, what to compare its score with, and which other instruments answer the questions a probe cannot.*

---

## 1. One encoder, several heads

An encoder turns an input into a list of numbers. Ours turns a cell into $256$ of them. These numbers have no names, and looking at them tells you little. To use them, you put another model on top, called a **head**, which turns the $256$ numbers into something you care about.

The same encoder can carry many heads. Some of them you build because you want their output. Others you build because you want to know something about the encoder.

![A cell passes through one fixed encoder, which gives a vector of 256 numbers. Four heads read the same vector. Two build with it: a transition and decoder that generate cells after a perturbation, and a classifier of cell types. Two diagnose it: a linear map to expression, and a linear map to a label.](../images/one-encoder-many-heads.svg)

***Figure 1.** One encoder with four examples of heads.*

A head of the second kind is called a **probe**. Keep the encoder fixed, fit a simple model from its vectors to a target, and look at the score. We use two on our cell encoder:

| | Probe 1 | Probe 2 |
|---|---|---|
| Question | Do the numbers show *which* genes were switched on? | Do the numbers show *what that did* to the cell? |
| Target | one of $236$ perturbations | the expression of $5{,}000$ genes |
| Head | logistic regression, a linear classifier | ridge regression, a linear map |
| Score | share of cells labeled correctly | $\Delta r$, the correlation between the predicted and the measured change |

Everything else is the same, so a new question about the encoder costs a new target and a few minutes of computing. The encoder is not trained again.

The line between building and diagnosing is in the purpose, not in the head. Our [study of heart rhythms](https://github.com/pleiadian53/ssl-lab/blob/main/examples/ecg_rhythm/results/01-jepa-label-efficiency/README.md) shows one head doing both. There, an encoder is pretrained on electrocardiograms without labels, and a linear classifier on top of the fixed encoder names the rhythm. The scores below are areas under the ROC curve, where $1$ is perfect and $0.5$ is guessing:

| Labeled patients used | Trained from scratch | Pretrained, encoder fixed, linear head | Pretrained, then everything trained further |
|---|---|---|---|
| 5% | $0.712$ | $\mathbf{0.811}$ | $0.789$ |
| 100% | $0.881$ | $0.846$ | $\mathbf{0.886}$ |

With few labels, the linear head is the best *model* of the three. You could use it. With all labels it becomes a *diagnosis*: it stops at $0.846$ while training the encoder further reaches $0.886$. Part of what distinguishes the rhythms is therefore not easy to read from the pretrained encoder, and that tells you where to work next.

This way of using one encoder is common. Self-supervised image models are routinely graded by fitting a linear classifier on their fixed features, and language researchers use probes to ask what a model's internal vectors reveal about grammar. The idea of linear probes for the layers of a network goes back to [Alain and Bengio (2016)](https://arxiv.org/abs/1610.01644).

## 2. Why the head should be simple

A more powerful head would usually score higher. For a diagnosis, that is a disadvantage.

Suppose the head is a large network and it scores well. Either the encoder had arranged the information so that it was easy to find, or the head worked it out from a tangled input by itself. You cannot tell which, so you have learned little about the encoder. A linear map can only add up the $256$ numbers with fixed weights. If it finds the answer, the answer was there, and it was easy to reach.

> **Choose an instrument that cannot produce a good result for the wrong reason.**

[Chapter 3](03-the-scoring-seam.md) uses the same principle to choose a ranking rule. Here it has two practical consequences.

**A high score is strong evidence.** It says: at least this much is in the vectors, and even the simplest reader finds it.

**A low score is weak evidence.** The information may be missing, or it may be stored in a form a linear map cannot read. To find out, fit a more flexible head as well. If a small neural network clearly does better than the linear map on held-out data, the information is there in a more complicated form. If it does not, the encoder has probably lost it.

## 3. What to compare the score with

A probe score means nothing until you know what you would get without a trained encoder. This comparison value is called the **floor**, and there are several. Use the highest one that applies.

**Floors that come from the question.** What can be scored without looking at the vectors at all?

- For Probe 1, pure guessing among $236$ perturbations is right in $0.4\%$ of the cells. Always naming the most common perturbation is right in $1.8\%$, so that is the floor to use. The common answer can matter a great deal. If untreated cells were included as one more class, always answering "untreated" would already be right in $11\%$ of the cells, because there are so many of them.
- For Probe 2, shuffle the answers: give each cell the expression of some other cell and fit the same linear map. It can then learn only the average cell, and it predicts the same change for every gene pair. This still scores $0.71$, because many perturbations move the same genes in the same direction. A $\Delta r$ of $0.71$ is therefore worth nothing here.

**Floors that come from the vectors.** Would the same probe do as well on vectors that nobody trained? Three kinds are easy to make, all with $256$ numbers per cell:

- the same encoder with random weights, before any training;
- random sums of the genes, where each of the $256$ numbers adds up all genes with random weights;
- the first $256$ principal components, which are the weighted sums of genes that preserve as much of the variation between cells as possible.

![Two probes on four sets of vectors. Which genes were switched on: JEPA encoder 8.8% of cells labeled correctly, the same encoder untrained 8.0%, random sums of genes 12.8%, principal components 28.0%; always naming the most common perturbation gives 1.8%. What switching them on does: 0.85, 0.89, 0.91 and 0.94; predicting the same change for every pair gives 0.71.](../images/probe-floors.svg)

***Figure 2.** Both probes on our pretrained encoder and on three kinds of vectors that required no training. The dashed lines mark what can be scored without looking at the vectors.*

Read on its own, the pretrained encoder looks good. It names the right perturbation almost five times as often as the best guess, and the linear map reaches a $\Delta r$ of $0.85$. The floors change the conclusion. An untrained encoder does about as well on the first probe and better on the second, and random sums of genes do better on both. The difference on the second probe is steady: the untrained encoder is ahead by about $0.04$ and the random sums by $0.06$, each on at least $19$ of the $20$ gene pairs, and the [paired intervals](07-from-difference-to-verdict.md) lie above zero.

How can random numbers be so informative? Genes do not change one by one. They move in groups, so the effect of a perturbation follows a limited number of patterns, and $256$ random sums are enough to keep most of them. A high score shows that the information is in the vectors. Only the floor shows whether the *training* put it there or made it easier to read.

For our project this was a useful answer. JEPA pretraining hides a part of the cell's genes and rewards the encoder for predicting the *vector* of the hidden part from the visible one. Nothing in that objective asks it to keep the activity of each gene easy to read, and the probe shows that some of it became harder to read. The remedy is an objective that asks for it. When the encoder is trained together with the decoder, which has to rebuild the gene counts, the linear map reads $0.92$ if training continues from the pretrained weights and $0.95$ if it starts from random ones. The second is slightly above even the principal components. The predictions of the full model improved with it, from $0.837$ with the frozen encoder to $0.900$ and $0.921$.

A floor can also be carried through the whole model. In [round 17](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-17-principal-components.md) we replaced the encoder by the $256$ principal components, kept the same kind of decoder and transition, and trained both on these vectors. The full model then scores $0.925$, level with the $0.921$ of the best encoder we have trained. The encoder trained together with the decoder still has an advantage in how the generated cells vary: its spread correlation is $0.74$, against $0.66$ for the principal components. So the probe had pointed in the right direction, and the full comparison showed where a learned encoder can still earn its cost. For the average effect of a gene pair, the number to beat is now $0.925$.

## 4. Compare a simple reader with a trained one

A probe becomes a tool for decisions when you put its score next to that of the head you actually use. In our model this is the decoder, a neural network trained to turn a cell's vector into gene counts. Both read the same vectors of real held-out cells, and both are scored with $\Delta r$.

![Effect-size correlation read from six sets of vectors by a linear map and by a trained decoder. Co-adapted from random weights: linear 0.951, decoder 0.961. Principal components: 0.944 and 0.955. Co-adapted from JEPA: 0.916 and 0.936. Geneformer pretrained: 0.913 and 0.908. JEPA frozen: 0.852 and 0.865. Geneformer with random weights: 0.849 and 0.708.](../images/two-readers.svg)

***Figure 3.** Two readers on five encoders and on principal components. Geneformer is a published encoder pretrained on many millions of other cells. The scores come from [rounds 12 to 17](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) of the results ledger.*

The pattern of the two scores tells you which part to work on:

| Linear map | Trained decoder | What it suggests |
|---|---|---|
| high | high | Both stages work. Look at the next one. |
| low | low | Little is there to be read. Improve the encoder. |
| high | low | The vectors hold more than the decoder uses. Improve the decoder, or the scale of its input. |
| low | high | The information is there in a form that needs a nonlinear reader. Often fine. |

Our frozen JEPA encoder is an example of the second row. The two readers agree closely, at $0.852$ and $0.865$, so a better decoder had little left to gain. The encoder had to change. Training it together with the decoder raised both scores, to $0.916$ and $0.936$, and starting that training from random weights gave $0.951$ and $0.961$. That the *linear* score rose as well is informative: the improvement is in the vectors themselves, and not only in a decoder that got used to them.

Geneformer with random weights is an example of the third row. The linear map reads $0.849$ and the decoder only $0.708$. The vectors of this untrained network differ very little from cell to cell. A likely reason for the gap is that the decoder, which is trained step by step, has trouble with such small differences, while the linear map is solved exactly. Judged by the decoder alone, this encoder would look worse than it is.

**Check the units before you compare.** Both readers must report the same quantity on the same scale. If one returns logarithms of rates and the other averages of logarithms, part of the gap between them is a difference in units.

## 5. What a probe does not tell you

- **How good the finished model will be.** Our linear map is given the vectors of *real* held-out cells. When the model is used, those cells do not exist yet, and the transition has to predict their vectors. With our best co-adapted encoder the full model scores $0.921$, below the $0.951$ that a linear map reads from the same encoder. A probe measures what is available, not what is achieved.
- **Whether the model uses the information.** A probe shows that something *can* be read from the vectors. The rest of the pipeline may still ignore it.
- **Which of two encoders is better, unless the conditions are equal.** The penalty of a regression acts on the size of the numbers. Two encoders with differently scaled vectors are in effect given different penalties. Scale the vectors first, and choose the penalty for each encoder on held-out training cells.

A probe is also a supervised model and can overfit like one. Fit it on training data and score it on cells, and if possible on conditions, that it has not seen.

## 6. Other instruments, by question

Each of the following is simple and answers one question. Start from the question.

### Is the representation good?

**Nearest neighbors.** Give each held-out cell the label that is most common among its closest neighbors in the space of vectors. Nothing is fitted, so nothing can be learned by the probe itself. This asks whether similar cells are placed close together, which a linear probe does not require.

**Effective rank.** How many of the $256$ directions does the encoder really use? Collect the vectors of many cells in a matrix, subtract the mean, and compute its singular values $s_1, \dots, s_D$, where $D = 256$ and each $s_i$ says how much the cells vary along one direction. Turn them into shares, $q_i = s_i / \sum_j s_j$, and compute

$$\mathrm{erank} = \exp\left(-\sum_{i=1}^{D} q_i \log q_i\right).$$

If the cells vary equally in ten directions and not at all in the others, the result is $10$. If they vary equally in all directions, it is $256$. Our frozen encoder has $213$, and the co-adapted ones have $229$ to $238$. If the value falls to a few directions during training, the encoder is discarding most of what distinguishes the cells, a failure called **collapse**. No labels are needed, so this can be logged in every epoch. Compare values only between encoders of the same width.

**Spread of each number.** The standard deviation of each of the $256$ numbers across cells catches the other form of collapse. If it shrinks toward zero, the encoder gives nearly the same vector for every cell. The [collapse guard](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/conditional-flow-jepa/03c-the-vicreg-collapse-guard.md) in our pretraining keeps it up.

**Similarity of two encoders.** Centered kernel alignment, CKA, compares the vectors that two encoders give to the same cells. It is $1$ if the two arrange the cells in the same way, apart from a rotation and a change of scale, and near $0$ if they have nothing in common. It shows how far training has moved an encoder. Co-adaptation took ours from $1.00$ to $0.50$ relative to its pretrained starting point. So this was a substantial change and not a fine adjustment.

### Where is the bottleneck?

**The oracle.** [Chapter 9](09-the-ceiling.md): replace one stage by the true answer and see how much the final score improves.

**The ablation.** [Chapter 6](06-ablations-and-controls.md): remove or change one part and see how much the score drops.

### Does the generator really generate?

**Reconstruction against generation.** Pass real held-out cells through the encoder and the decoder, and score the result. Then score the cells the full model generates, with the same metric. The difference is the cost of having to predict the vectors. For our best co-adapted model it is $0.961$ against $0.921$.

**Predicted against real vectors.** If generation is much worse than reconstruction, compare the vectors the model predicts with those of real cells. A decoder trained on real vectors can fail on predicted ones that lie elsewhere. A distance between two groups of points, such as the [energy distance](02-evaluation-metrics.md#4-the-population-all-genes-together), or a plot of both is enough to see it.

**Unused latent numbers.** A conditional VAE can learn to ignore its random latent input and let the decoder do all the work. This is called **posterior collapse**. For each latent number, compute how far the encoder's distribution is from the default distribution it is pulled toward, measured as a Kullback–Leibler divergence. A number whose divergence stays near zero carries no information about the cell.

**Where the variation comes from.** The generated cells differ from each other for two reasons: each one starts from a different vector $z$, and the decoder adds random counting noise. The variance of a gene's expression $x_g$ splits into exactly these parts:

$$\mathrm{Var}[x_g] = \underbrace{\mathbb{E}_z\left[\mathrm{Var}(x_g \mid z)\right]}_{\text{counting noise}} + \underbrace{\mathrm{Var}_z\left[\mathbb{E}(x_g \mid z)\right]}_{\text{differences between cells}}.$$

Here $\mathbb{E}$ is an average and $\mathrm{Var}$ a variance, and the subscript $z$ means that they are taken over the generated vectors. In our frozen-encoder model the two parts are $0.52$ and $0.26$. Together they give $0.77$, close to the $0.82$ of real cells. So the total is nearly right, but two thirds of it is counting noise. Two models can have the same total variance, and the same coverage, with very different shares of real variety. [Script 11](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/11_diagnose_variance.py) computes the split.

### Is the training doing what you think?

**The score next to the loss.** Log both. If the loss keeps falling and the score does not move, the two have parted ways. [Chapter 8](08-failure-modes.md) gives an example.

**The model before training.** If a model is designed to start by changing nothing, check that it does. Our [action operator](../action_operator/00-from-actions-to-operators.md) moves a cell's vector by a matrix $A = \exp(M)$, where the network that produces $M$ starts at zero. Then $A$ has to be the identity matrix, and one line of code confirms it before any training time is spent.

**Shuffled labels.** Fit the same model to answers in random order. If it still does well, the evaluation leaks, or the score can be reached without the input. Section 3 shows an example of the second case.

## 7. Choosing an instrument

Three questions are enough in most cases:

1. **What do I want to decide?** "Is the encoder good?" is too vague. "Should I spend the next month on the encoder or on the decoder?" leads directly to the comparison in section 4.
2. **What is the simplest instrument that can answer it?** The simpler it is, the fewer explanations a good score has.
3. **What would the score be if the answer were no?** Compute that floor before you look at the result.

## 8. Try it

The following probe needs only scikit-learn. It builds a small example in which the encoder has kept the label along one direction:

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
label = rng.integers(0, 2, 2000)        # two kinds of cells
vectors = rng.normal(size=(2000, 256))  # stands for an encoder's output
vectors[:, 0] += 2.0 * label            # one number depends on the kind

train, test = slice(0, 1500), slice(1500, 2000)
def probe(answers):
    head = LogisticRegression(C=0.01).fit(vectors[train], answers[train])
    return head.score(vectors[test], label[test])

print(probe(label))                     # about 0.77: it can be read
print(probe(rng.permutation(label)))    # about 0.51: the floor
```

To probe your own model, replace `vectors` by the output of your encoder and `label` by the question you want to ask. [Script 31](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/31_probe_floors.py) does this for our cell encoder, with both probes and all the floors of section 3.

---

*Up: [Running an experiment you can trust](index.md). Companion to [Chapter 9, the ceiling](09-the-ceiling.md).*
