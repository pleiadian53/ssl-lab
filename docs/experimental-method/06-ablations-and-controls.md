# Chapter 6 — Ablations and controls

*Some comparisons tell you which part of a model does the work. Others tell you whether the model is worth having. This chapter explains how to set up each kind, what each can and cannot show, and how to arrange a project so that such comparisons stay cheap.*

---

## 1. Two kinds of comparison

Our model has three stages. An encoder turns a cell into a vector, a transition moves the vector to where a treatment would take it, and a decoder turns the result back into gene counts. The conditional VAE, our learned baseline, solves the same task with a single network trained from start to finish.

Comparisons in such a project come in two kinds.

- An **ablation** changes one thing and keeps everything else the same. If the score changes, that one thing is the reason.
- A **control** is a different way to solve the whole task, such as a baseline model or a simple rule. If it scores better or worse, you learn how your method ranks, but not why.

![A table of five comparisons. Four change a single component: the decoder's total, plus 0.147; the encoder's training, plus 0.071; the encoder's starting weights, plus 0.012 with no clear difference; a nonlinear transition, plus 0.002 with no real difference. The last row, the conditional VAE, differs in every component and leads by 0.017, which cannot be assigned to any of them.](../images/one-change-at-a-time.svg)

***Figure 1.** Five comparisons from this project, with the changed component in color. Results are differences in $\Delta r$, the correlation between predicted and measured change. The first three rows score the decoder on real held-out cells, and the last two score the complete model.*

In a results table the two kinds look the same: a name and a number. So it helps to note, next to each row, what differs from the reference.

## 2. What an ablation shows

Each of the first four rows of Figure 1 answers one question.

- **Count the right total.** The decoder predicts each gene's share of a cell's counts and multiplies by the cell's total. Counting that total over the genes the decoder models, instead of all measured genes, raised the score by $0.147$.
- **Train the encoder too.** Letting the encoder learn together with the decoder, instead of keeping it frozen, gave another $0.071$.
- **Start from random.** Starting that joint training from random weights, instead of weights pretrained with JEPA, changed the score by $0.012$. This is too little to call with twenty test pairs.
- **Nonlinear transition.** Replacing the matrix that moves the vectors with a neural network changed the score by $0.002$, and the interval around it is narrow. Here we can say that the extra flexibility does not matter for this test.

The second and the fourth result both led to a decision. One change was kept, and the other allowed us to stay with the simpler model. An ablation that shows no difference is useful when it is precise enough. [Chapter 7](07-from-difference-to-verdict.md) explains how to tell "no difference" from "cannot tell".

## 3. What a control shows

The last row of Figure 1 is the conditional VAE. It scores $0.939$ and our best model $0.921$. This answers a question that no ablation can: how does the whole method compare with a reasonable alternative?

It does not say where the gap of $0.017$ comes from. The VAE has a different encoder, a different training objective and no separate transition. It is tempting to pick the difference you find most interesting and call it the cause. The comparison gives no support for that.

To find the cause, turn the control into a series of ablations: change one difference at a time. We did this with a large pretrained model, Geneformer V2. Used as the encoder, it read held-out cells better than our own frozen encoder, $0.908$ against $0.863$. It also differed from ours in at least four ways. So the next experiment built four variants of Geneformer, each changing one property:

| Property | Variant | Score of the variant | Reference |
|---|---|---|---|
| pretraining | same network, random weights | $0.708$ | $0.908$ |
| which genes it reads | only the 5,000 genes our encoder reads | $0.921$ | $0.908$ |
| how many genes per cell | lists cut to 2,048 genes | $0.907$ | $0.908$ |
| size of the network | a model three times larger | $0.919$ | $0.908$ |

Three of the properties change the score by about $0.01$ or less. Only removing the pretraining changes it a lot, and it does so on all twenty pairs. By the strict rule of that experiment none of the four was formally established, for reasons that [Chapter 7](07-from-difference-to-verdict.md) takes up. Even so, we now know which property deserves the next experiment.

## 4. Changing one thing is harder than it sounds

**Settings may have to change along with the component.** When we replaced the pretrained starting weights with random ones, we first kept the learning rate. That changes exactly one thing. But the rate had been chosen for careful adjustment of a pretrained encoder, and it might be too small to train a new one. So we ran a second variant with a higher rate. The first variant answers "what do the weights contribute in this recipe?" and the second "what is the best that a random start can do?". When a component has settings of its own, run both.

**Later stages may have to be retrained.** Our transition is trained on the encoder's vectors. If the encoder changes, the old transition no longer fits, and scoring it would punish the new encoder for something it did not do. Retrain whatever depends on the changed part, with the same recipe for all variants.

**Two changes can depend on each other.** Suppose you want to test a new encoder and a new decoder. Running only "both" against "neither" cannot separate them. Running all four combinations can:

| | old decoder | new decoder |
|---|---|---|
| **old encoder** | reference | effect of the decoder alone |
| **new encoder** | effect of the encoder alone | both together |

If the gain from both is larger than the two single gains added up, the changes help each other. This design costs one extra run compared with testing each change on its own. If you only have the budget for "both", treat the result as a first look and not as evidence for either part.

## 5. Useful controls

A control does not have to be a competing model. Some of the most useful ones take information away and ask whether the score drops.

| Control | Question it answers |
|---|---|
| **Random weights** in place of trained ones | Does the training matter, or does the architecture alone explain the score? |
| **Shuffled labels**: give the model the wrong perturbation | Does the model use its input? |
| **The same answer for every input** | How much of the score comes from a response that all items share? |
| **A simple rule with no training** | Is a model needed at all? |
| **The true answer passed through your pipeline** | Is the rest of the pipeline able to score well? |

In our project, predicting the same average change for every gene pair already scores $0.711$, and adding up two separately measured single-gene effects scores $0.961$. Both take minutes to compute and both change how every other number is read.

**Make the baseline strong.** A control is informative only if it had a fair chance: the same inputs, the same data, the same number of runs and comparable care with its settings. [Chapter 4](04-benchmarking.md) lists the conditions. If your method beats a baseline that was set up carelessly, the result says something about the baseline.

## 6. Build the system so that ablations are cheap

How many questions you ask depends on what each one costs. Two habits keep the cost low.

**Separate the stages and save what passes between them.** In our model with a frozen encoder, the vectors of all cells are computed once and stored. Testing four decoders then means training four small decoders. The encoder and the transition are left alone, and the variants cannot differ in them by accident.

**Score stages on their own.** The decoder can be tested without the transition, by giving it the vectors of real held-out cells. This is faster, and it removes the transition's errors from the comparison. The first three rows of Figure 1 were measured this way. [Chapter 9](09-the-ceiling.md) develops this idea further.

There is a trade-off. A system trained as a whole can perform better, because its parts adapt to each other, as the gain of $0.071$ shows. Separate stages are easier to study. One way to have both is to find out which parts matter with separate stages, and then train them together.

## 7. The same ideas in other fields

| Field | An ablation | A control |
|---|---|---|
| Language models | the same model with and without retrieved documents | a smaller model with a careful prompt |
| Reinforcement learning | the same agent without its exploration bonus | a scripted policy, or random actions |
| Recommendation | the same ranker without one feature group | show the most popular items |
| Medical prediction | the same model without the laboratory values | the risk score that clinics already use |

## 8. In practice

1. Write next to each planned run what differs from its reference. If the note contains the word "and", consider splitting the run.
2. Decide for each comparison whether it is an ablation or a control, and claim only what that kind can show.
3. Keep one simple rule and one strong learned baseline in every results table.
4. When a whole method wins or loses, follow up with single changes before explaining why.

---

*Previous: [Seeds and noise](05-seeds-and-noise.md). Up: [Running an experiment you can trust](index.md). Next: [From a difference to a verdict](07-from-difference-to-verdict.md).*
