# Part 5 — Two gaps, four routes

*What a generator needs in order to answer a question, and the ways to give it to JEPA.*

Part I ended with a model that writes digits and cannot be asked for a particular one. Real questions come with a condition. What will these cells look like if we switch on this gene? What will this person's glucose do after that meal?

JEPA seems close to answering them. Its predictor already takes a situation and says something about what it cannot see. Let us tell it what was done, and write $c$ for this **condition**: a gene, a drug, a meal. The predictor then returns a point on the map, $\hat z = g_\phi(z_{\mathrm{ctx}}, c)$, where $z_{\mathrm{ctx}}$ is the embedding of the starting situation. What is still missing?

![Three cards. JEPA predicts a single point on the map for the perturbed cells. Closing the first gap gives a cloud of points, most in one place and some in another. Closing the second gap turns each point into a cell with measurable gene activity.](images/one-or-many.svg)

***Figure 1.** Two things stand between JEPA's prediction and an answer one can compare with an experiment.*

**The first gap: one answer where there are many.** Switch on a gene in a dish of identical cells and they do not all respond alike. Some change a lot, some a little, and some take a different path altogether. JEPA returns one point. We need a *distribution* over points, so that drawing again gives another possible cell.

**The second gap: a point where we need data.** A cloud on the map still cannot be held against a measurement. No instrument reads embeddings. We need a *decoder* that turns each point into gene counts, a glucose curve or an image.

The gaps are independent. A decoder alone gives one cell per question. A distribution alone gives many unreadable points. In the rest of the series they are called **G1** (a distribution over outcomes) and **G2** (a decoder to data). The digit generator of Part I closed both, without a condition: its prior gave the distribution, and its decoder gave the image.

## Four routes

There are four established ways to go on, and they differ mainly in how they close the first gap.

| Route | The idea | Distribution over outcomes (G1) | Path to data (G2) | A published example |
|---|---|---|---|---|
| **[A: decoder on the latent](06-route-a-latent-decoder-head.md)** | Add a decoder to what the predictor returns, and let the latent vary | A random latent | A decoder matched to the data | Conditional autoencoders for cells |
| **[B: variational JEPA](07-route-b-variational-and-beyond-gaussian.md)** | Let the predictor return a distribution, and train it to match the real spread | The predictor's own distribution | The same decoder | [Var-JEPA](https://arxiv.org/abs/2603.20111) |
| **[C: conditioned diffusion](08-route-c-conditioned-diffusion.md)** | Leave JEPA as it is, and train a second model that generates, steered by the map | Random noise, shaped step by step | Built in, or a decoder | [D-JEPA](https://arxiv.org/abs/2410.03755) |
| **[D: planning](10-route-d-world-model-planning.md)** | Roll the predictor forward under different actions and choose the best | Not needed for the basic version | Only to show the chosen plan | [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) |

```mermaid
flowchart TD
    ENC["JEPA: a map and a predictor"] --> Q{"What do you want back?"}
    Q -->|"data"| DATA{"Where does the<br/>variety come from?"}
    Q -->|"a decision"| D["Route D<br/>plan over actions"]
    DATA -->|"a random latent"| A["Route A"]
    DATA -->|"the predictor's<br/>own distribution"| B["Route B"]
    DATA -->|"a second,<br/>generative model"| C["Route C"]
    B --> F["Conditional flow prior<br/>chapter 9"]
    C --> F
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class A,B,C,D,F accent;
    class ENC,Q,DATA io;
```

Routes A, B and C return data. Route D returns a decision, and it uses the predictor itself where the others use mostly the map. Routes B and C look like opposites and meet in one model, the **conditional flow prior** of [chapter 9](09-conditional-flow-prior.md), which is the one this project builds.

## What makes a good answer

Before choosing a route, it helps to know what a good answer looks like. Suppose a model predicts cells after a perturbation, and its predicted cells look almost exactly like the measured ones. Is it good?

Not necessarily. Most of what a cell is does not change when one gene is switched on. A model that returns the *untouched* cells also looks almost exactly right, and it has told us nothing. Predicting that tomorrow will be like today is right on most days and useless on the day the weather turns.

What we want to know is the **effect**: the difference between the cells with and without the intervention. It has a direction (which genes go up, which go down) and a size (by how much). Both are small compared with everything that stays the same, and that makes them easy to miss. A study that applied JEPA to single cells found exactly this: the map was better at describing the state of a cell and no better at estimating the size of an effect ([Cell-JEPA, 2026](https://arxiv.org/abs/2602.02093)).

Two principles for the design follow, and they shaped everything we built:

- **Score the change, and not only the state.** The series on experiments has a chapter on [what exactly is being measured](../experimental-method/01-what-are-you-measuring.md).
- **Reach the data.** An effect is measured in counts or in mg/dL. A decoder that respects how such data behave is part of the answer, and [chapter 6](06-route-a-latent-decoder-head.md) builds one.

## The shape of the variety

The simplest way to return a distribution is a Gaussian: a center and a spread. It is easy to train and to sample from, and it has a single peak. If some cells go one way and others another, a Gaussian puts its center in between, where there are no cells. [Chapter 7](07-route-b-variational-and-beyond-gaussian.md) looks at this closely and climbs from the Gaussian to distributions of any shape.

## What none of the routes gives for free

All of these models are made to be *sampled*. Asking how probable a given data point is under the model is a different request. It is what one needs to rank genetic variants by how unusual they look, for example. A flow or a diffusion model can compute such a probability for points on the map. Once a decoder follows, the probability of the *data* is no longer available exactly. If scoring is the goal, that should be known before a route is chosen, and [chapter 13](13-choosing-a-route.md) returns to it.

---

*Previous: [Part 4, sampling and evaluation](04-sampling-and-evaluation.md). Next: [Part 6, a decoder on the latent](06-route-a-latent-decoder-head.md). Symbols: the [notation reference](notation.md).*
