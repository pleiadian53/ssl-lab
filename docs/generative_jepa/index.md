# Generative JEPA

*From a model that understands data to one that can create it, answer with it, and plan with it.*

Show a child enough handwriting and something forms in their head that is not a stack of pictures. They can tell a hasty 4 from a 9, they can write a 4 of their own, and they can write the kind you ask for, big or slanted or crossed. Understanding and creating draw on the same inner picture of what digits are like.

**JEPA**, the joint-embedding predictive architecture, learns such an inner picture from unlabeled data. It hides part of an example and learns to predict what the hidden part *means*, as a short array of numbers called an **embedding**. What comes out is a map on which similar things lie close together. JEPA stops there. It can place a digit on the map, and it has no way to go from a place on the map back to a digit.

This series builds what is missing, and then asks what the finished model is good for.

![Three cards over the same map of points. Make something new: points on the map become five generated digits. Make what was asked for: points where the sevens are become four different sevens. Choose what to do: the path across the map that reaches a goal, with the steps eat, inject and walk.](images/three-uses.svg)

***Figure 1.** One map, three uses. The map and the digits come from the models built in Part I. The right card is a drawing.*

**Part I makes something new.** We learn a map, learn to pick a believable point on it, and learn to turn that point into data. The example is handwritten digits, because one can see at a glance whether a digit is any good.

**Part II makes what was asked for.** A useful generator answers a question: what would these cells look like with that gene switched on? The same question has many right answers, since no two cells respond alike, so the model has to return a whole population of them.

**Part III chooses what to do.** A person's day is a chain of actions, and each one acts on a body the last one has changed. Here the model is asked to look ahead: to try out sequences of actions on the map and find one that leads where we want to go. This is where learning to *predict* on the map pays off most directly, because looking ahead is what JEPA was trained to do.

## The chapters

**Part I: make something new**

| Chapter | What you learn |
|---|---|
| [0 · What it means to generate](00-generative-models-and-why-jepa.md) | What a generative model is, and why one would build it on a map |
| [1 · The JEPA encoder](01-the-jepa-encoder.md) | How a map is learned by predicting what is hidden |
| [2 · The latent prior](02-the-latent-prior.md) | How to pick a new, believable point: a flow from noise to data |
| [3 · The decoder](03-the-decoder.md) | How to get from a point back to data, and what is lost on the way |
| [4 · Sampling and evaluation](04-sampling-and-evaluation.md) | Generating, and finding out whether the results are any good |

**Part II: make what was asked for**

| Chapter | What you learn |
|---|---|
| [5 · Two gaps, four routes](05-two-gaps-four-routes.md) | What a generative JEPA has to add, and the four ways to add it |
| [6 · Route A: a decoder on the latent](06-route-a-latent-decoder-head.md) | Matching the decoder to the data, with gene counts as the example |
| [7 · Route B: a predictor that knows its uncertainty](07-route-b-variational-and-beyond-gaussian.md) | Predicting a distribution, and why one bell curve is often not enough |
| [8 · Route C: conditioned diffusion](08-route-c-conditioned-diffusion.md) | Generating by removing noise, steered by the map |
| [9 · The conditional flow prior](09-conditional-flow-prior.md) | The model this project builds, where the routes meet |

**Part III: choose what to do**

| Chapter | What you learn |
|---|---|
| [10 · Route D: planning with a world model](10-route-d-world-model-planning.md) | Rolling actions forward on the map, and where JEPA has its natural advantage |
| [11 · Cells: one action at a time](11-application-computational-biology.md) | The toolkit on gene perturbations, and what seventeen rounds of experiments taught |
| [12 · A person: actions in sequence](12-application-digital-phenotyping.md) | The toolkit on a day of meals, insulin and walks |
| [13 · Choosing a route](13-choosing-a-route.md) | Which model to build for which question |

**Close-ups.** Some chapters have companions that work one idea through slowly. You can skip them on a first reading.

| Companion | Subject |
|---|---|
| [6a · From rate to counts](06a-rate-library-size-and-counts.md) | One small cell, from gene shares to a count, in numbers |
| [6b · The count likelihood](06b-the-count-likelihood.md) | The negative binomial: where its formula comes from and how to compute it |
| [7a · JEPA's two streams](07a-jepa-two-streams-and-route-b.md) | Which network produces which vector |
| [7b · The prior and the KL term](07b-the-prior-and-the-kl-term.md) | Why the prior is learned, with the derivation |
| [7c · Which network is the prior?](07c-which-network-is-the-prior.md) | Before and after seeing the outcome, without assuming any background |
| [9a · Three descriptions of one model](09a-three-identities-formalized.md) | Why routes B and C lead to the same object |
| [9b · Classifier-free guidance](09b-classifier-free-guidance.md) | A dial that makes a generator follow its condition more closely |

The [notation reference](notation.md) lists every symbol. The [data primer](appendix-data-modalities.md) explains gene counts, health records and sensor streams from scratch.

## Where to start

- **New to generative models or to JEPA:** begin with [chapter 0](00-generative-models-and-why-jepa.md) and read Part I in order.
- **You know latent generative models:** begin with [chapter 5](05-two-gaps-four-routes.md), which lays out the whole design space.
- **You care about planning and sequences of actions:** read [chapter 1](01-the-jepa-encoder.md) for the idea of JEPA, then go to [chapter 10](10-route-d-world-model-planning.md).

## The code

Part I is runnable from [`examples/generative_jepa/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/generative_jepa). The models of Part II are applied to cells in [`examples/perturbation_response/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/perturbation_response), and the sequences of Part III are studied in [`examples/digital_phenotyping/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/digital_phenotyping).
