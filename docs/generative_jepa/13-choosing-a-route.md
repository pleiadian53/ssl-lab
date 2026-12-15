# Part 13 — Choosing a route

*Which model to build depends on what one wants back from it. This chapter turns the series into a guide: start from the question, pick the parts, and know what to measure against.*

The series has used one map in three ways. Part I picked points on it to make new examples. Part II picked points where a condition sends them, to answer a question with a population. Part III rolled points forward under actions, to choose what to do. A builder rarely needs all three at once. The question decides which parts are worth building, and which simple alternatives they have to beat.

```mermaid
flowchart TD
    Q{"What do you want back?"}
    Q -->|"new examples,<br/>no condition"| P1["Prior + decoder<br/>chapters 2–3"]
    Q -->|"a population that answers<br/>a question"| P2["Conditional flow + decoder<br/>matched to the data<br/>chapters 6 and 9"]
    Q -->|"a decision"| P3["World model + planner<br/>chapter 10"]
    P2 --> B2["compare with: a conditional VAE<br/>from scratch, a simple map,<br/>a training-free guess"]
    P3 --> B3["check by planning on data<br/>where the outcome is known"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class P1,P2,P3 accent;
    class Q,B2,B3 io;
```

## Asking for a population

When the question is "what would these cells look like if…?", or any other question with many right answers, the model of [chapter 9](09-conditional-flow-prior.md) is a natural first choice: a conditional flow on the map, followed by a decoder suited to the data.

**Why the flow.** It can take any shape, so a response in which some cells go one way and some another is no harder for it than a single bell curve. It trains with one squared error, with no second network to balance. And it is modular: the map, the flow and the decoder can each be trained, replaced and tested on their own. The [two-fates example](07-route-b-variational-and-beyond-gaussian.md) shows what a single Gaussian does instead: it puts its prediction in the empty valley between the fates.

**Why the decoder deserves the first effort.** Everything the model says is read through the decoder, and the benchmark scores what comes out of it. For gene counts this means a negative binomial with the cell's total count in the right place ([chapter 6](06-route-a-latent-decoder-head.md), [companion 6b](06b-the-count-likelihood.md)). In the cell experiments of [chapter 11](11-application-computational-biology.md), getting that total right raised every model with a decoder more than any change to the map or the flow did.

**A good order of work.** Build the decoder and check it by reading real cells through it. Train a conditional VAE on the same cells as a reference. Then add the flow. A heavier generator, such as conditioned diffusion ([chapter 8](08-route-c-conditioned-diffusion.md)), is worth its cost only if the flow cannot fit the shape of the data.

### Three references to measure against

A generative model is judged by comparison, and three comparisons have proven their worth.

- **A conditional VAE trained from scratch** on the same data, with an encoder that also reads the condition. It is the standard model of the field, and in its strongest form it is hard to beat.
- **A simple map.** Principal components of the data, or even random sums of its features, in place of the learned encoder. If a learned map does no better, the learning has not yet paid for itself on this question.
- **A guess without training.** For pairs of perturbations, the sum of the two single effects. It predicts no population, but for the average effect it sets a high bar.

[Chapter 11](11-application-computational-biology.md) shows all three on the same benchmark, and the [methodology series](../experimental-method/index.md) explains how to compare models fairly.

### Route A or Route B?

The two routes can look identical on a diagram: the predictor gives the parameters of a distribution, a point is drawn from it, the decoder turns the point into data. What tells them apart is how the spread is trained. Ask one question: *during training, does some network get to see the true outcome?*

- **Yes: Route B.** A posterior $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ sees the outcome $x_{\mathrm{out}}$ along with the baseline $z_b$ and the perturbation $z_p$, and proposes where on the map it lies. The prior $\pi(z \mid z_b, z_p)$, which has to do without the outcome and is the one we draw from at generation, is trained toward it by a $\mathrm{KL}$ term. The spread of the prior is trained to match the real spread of outcomes ([chapter 7](07-route-b-variational-and-beyond-gaussian.md)).
- **No: Route A.** Randomness enters as an extra input, and its spread is whatever reconstruction happened to leave it.

The conditional flow gets the benefit of Route B without the pair of networks and the $\mathrm{KL}$ term to balance: it learns the whole distribution of outcomes directly from examples, and it is not limited to one bell curve ([chapter 9](09-conditional-flow-prior.md), with the formal side in [companion 9a](09a-three-identities-formalized.md)).

### When one needs a likelihood

A flow gives samples easily. A probability for a particular point is available too, by following the flow backward, but only on the map. Once a decoder follows the flow, the probability of a given data point, such as a particular cell's counts, no longer has an exact formula. For most questions about populations this does not matter. It matters for **scoring**: comparing how likely two specific outcomes are, as when one asks whether a genetic variant makes a sequence less probable than the reference. For that use, a model whose probability is exact in data space is the better tool, and the choice of family should be made with it in mind.

## Asking for a decision

When the question is "what should we do?", the parts are a world model and a planner ([chapter 10](10-route-d-world-model-planning.md)). Here the choices are different ones.

**The form of the operator.** With a single action, as in the cell experiments, a plain affine map predicted as well as more structured ones. With a sequence of actions, structure decides what can be learned: shifts alone cannot express that the order of two actions matters, and a matrix per action can ([chapter 12](12-application-digital-phenotyping.md)).

**The data.** A planner asks about actions the person did not take. A model can answer only for actions that varied on their own somewhere in its data. Before training, count how often the actions of interest part ways with their usual companions: doses with meals, walks with the hour of the day.

**The check.** Forecasting accuracy on ordinary days does not show whether a model can plan. Plan with it, on data where the true outcome of the chosen plan can be found, as the simulator allows. A model that forecast well and planned a breakfast without insulin is the example to remember.

**The spread.** A world model that returns a fan of outcomes lets the planner prefer plans that are good on most days over plans that are excellent on average and occasionally dangerous. For health, this is often the more important property.

## Where a JEPA map earns its place

The map can come from many places: a JEPA encoder, an encoder trained together with the decoder, a foundation model trained on millions of examples, or principal components. The results so far suggest where each is strong.

| The setting | What the evidence shows | Where it comes from |
|---|---|---|
| Few labeled examples | Pretraining the JEPA way and fine-tuning helps most when labels are scarce, and the advantage fades as labels become plentiful | Our ECG study, +0.078 AUROC at 5% labels, a tie at 100% |
| One action, plenty of data | A simple map does as well as a learned one on the average effect; training the map with the decoder helps the populations | Our cell experiments, [chapter 11](11-application-computational-biology.md) |
| Sequences of actions and planning | Predicting on the map plans faster and generalizes better than predicting the data itself; the choice of encoder is a separate question | Published robot and navigation studies, [chapter 10](10-route-d-world-model-planning.md) |

The pattern is consistent with what JEPA is trained to do. It learns by predicting what is hidden from what is visible, so it is most valuable where a model has to predict a lot from little: from few labels, or many steps ahead. The third row is the one we are now testing ourselves, by training the state of the digital phenotyping models the JEPA way across many people and comparing them at planning.

## Directions that stay open

Several directions follow from the series, and they can be pursued side by side.

- **Operators with structure.** Building the condition from named, composable generators, as in the [Operator World Models](../operator_world_models/index.md) series, lets a model handle orders and combinations of actions it was not trained on, and its matrices can be read. Sequences of actions are where this structure showed its value so far.
- **Maps trained for prediction across people.** In a simulated population, pretraining on many people helped a model plan for a new person with three days of data when the JEPA predictor was the action operators, and did not help when the predictor never saw an action. The open steps are real recordings, and pretraining that predicts both glucose and the embedding.
- **Maps that also generate.** Two changes could let one JEPA serve both prediction and generation. The state can be split into two parts, one that the predictor must forecast and one that keeps the details a decoder needs to draw an example. And the predictor itself can be made stochastic, returning a distribution over next states rather than a single one, so that sampling from it generates varied futures.
- **Maps shaped by the task.** Training the map together with the decoder improved the generated populations of cells. Whether the same holds when the map is also asked to predict, and on which data, is an open question.
- **Distributions over futures.** Combining a conditional flow with the operators of a world model, so that each step returns a distribution and a planner can see the fan of outcomes.

---

*Previous: [Part 12, a person, actions in sequence](12-application-digital-phenotyping.md). Back to the [series overview](index.md).*
