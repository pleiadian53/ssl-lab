# Part 9 — The conditional flow prior

*Give the flow of chapter 2 one more input, and it answers questions. This is the generator the project builds.*

The last two chapters climbed toward the same place from two sides. Route B began with a predictor that returns a Gaussian and asked for richer shapes, and at the top of its ladder stood a flow. Route C began with a separate generator that is steered by the map, and a flow is the simplest such generator. We already own one. It is the prior of [chapter 2](02-the-latent-prior.md), and it only has to learn to listen.

## One more input

In chapter 2, the velocity field $v_\eta(z, t)$ said which way to drift at each place and time. It carried noise onto the cloud of *all* data. Now we train on pairs, a point $z_1$ together with the condition $c$ it belongs to, and let the field see the condition:

$$
\mathcal{L}(\eta) = \mathbb{E}\big\lVert v_\eta(z_t, t, c) - (z_1 - z_0) \big\rVert^2, \qquad z_t = (1-t) z_0 + t z_1 .
$$

The straight lines and the squared error are the same as before. To generate, start from noise $z_0 \sim \mathcal{N}(0, I)$, hold $c$ fixed, and follow the arrows from $t = 0$ to $t = 1$. The result is a draw from $p(z \mid c)$: a point that fits the request.

![A table of generated digits. Each column asks for one class from zero to nine, and each row starts from the same random noise. Rows differ in handwriting. Most of the forty digits match the request, and a few are blurred.](images/digits-on-request.svg)

***Figure 1.** A conditional flow on the digits of Part I. The condition is the class. All digits in a row begin at the same point of noise.*

The figure shows the division of labor. The *condition* decides what is drawn, so every column is one digit. The *noise* decides which version of it, so each row is a fresh attempt. Out of 1,000 digits requested this way, 100 of each class, an independent classifier recognized the requested digit in 953.

Ask once and you get one answer. Ask a thousand times and you get the population.

## From digits to cells

For the questions of this project, the condition is a pair $c = (z_b, z_p)$: the embedding of an untouched cell, and a vector that stands for the perturbation.

```mermaid
flowchart LR
    XB(["untouched cell"]) --> ENC["encoder"]
    P(["perturbation"]) --> EMB["embedding e(p)"]
    ENC -->|"z_b"| COND["condition c"]
    EMB -->|"z_p"| COND
    NOISE(["noise"]) --> FLOW["conditional flow<br/>v(z, t, c)"]
    COND --> FLOW
    FLOW -->|"a point on the map"| DEC["count decoder"]
    DEC --> GEN(["generated cell"])
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,EMB,FLOW,DEC accent;
    class XB,P,NOISE,COND,GEN io;
```

Two design choices deserve a word.

**How to write down a perturbation.** With one learned vector per perturbation, the model has nothing to say about a perturbation it has never seen. If instead each *gene* has a vector and a combination is built from the vectors of its genes, the model can be asked about a pair it never met. What a model can be asked is decided here, before any flow is trained.

**Where to start the flow.** The journey may begin in noise, as in Figure 1. It may also begin at a real untouched cell and lead to where that cell goes when perturbed. Then the flow describes the *change* itself. Our perturbation pipeline uses this version.

## Why a flow

- **It can take any shape.** Two fates, long tails, coordinates that move together: nothing has to be decided in advance.
- **It is simple to train.** There is one squared error, with no second network to balance against and no noise schedule to choose.
- **It is quick to sample.** The paths are smooth, so a few dozen steps suffice.

In exchange, the distribution is known only through its samples. There is no formula for $p(z \mid c)$ to read off, though it can be computed for a given point by following the flow backward.

A sampling trick called **classifier-free guidance** lets one trade variety for closeness to the request, after training is finished. [Part 9b](09b-classifier-free-guidance.md) derives it and shows when it helps. And [Part 9a](09a-three-identities-formalized.md) proves the claim this chapter opened with, that the top of Route B and the flow version of Route C are the same object.

## How much should the map know about the question?

In the arrangement above, the encoder never hears about perturbations. It describes cells, and everything about the intervention happens downstream. That is one end of a scale:

| How the condition enters | What the map learns | What it costs |
|---|---|---|
| **Downstream only** | A general description of states | Detail that the task needs may be missing |
| **Joint training** | Whatever the decoder and the generator need | The map becomes specific to the task |
| **From the beginning** | How states *change* when something is done | It needs data in which actions and their consequences were recorded |

The third row points ahead. JEPA learned its map by predicting hidden parts of one example. Suppose the hidden part is *the next moment*, and the predictor is told what was done in between. Then the map is shaped, from the start, by what actions do. The predictor is no longer a means that is thrown away after training. It is a model of how the world responds.

Part III is about what one can do with such a model.

## In code

| Piece | Where |
|---|---|
| Train and sample the conditional flow on digits | [`07_train_conditional_flow.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/07_train_conditional_flow.py), [`08_sample_conditional.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/08_sample_conditional.py) |
| The flow | [`src/ssllab/generative/flow.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/generative/flow.py) |
| The pipeline for cells | [`examples/perturbation_response/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/perturbation_response) |

---

*Previous: [Part 8, conditioned diffusion](08-route-c-conditioned-diffusion.md). Next: [Part 10, planning with a world model](10-route-d-world-model-planning.md), where Part III begins.*
