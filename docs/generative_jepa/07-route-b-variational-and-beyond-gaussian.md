# Part 7 — Route B: a predictor that knows its uncertainty

*Let the predictor return a whole distribution, teach it the right spread, and give it a shape that fits.*

Ask a weather service about tomorrow and it says "70% chance of rain". It does not name one outcome. It has seen enough days like today to know how far they can drift apart.

Route B gives JEPA's predictor the same ability. Given a starting situation and a condition, it returns a distribution over where the outcome may land on the map, and it *learns* how wide that distribution should be. The second part is what distinguishes this route from Route A.

## Two inputs, one distribution

From here on we use two names for what the predictor is told:

- $z_b$ is the **baseline**, the embedding of the situation we start from: an untouched cell, or a person this morning. It comes from the encoder, $z_b = f_\theta(x_b)$.
- $z_p$ is the **intervention**, a learned vector that stands for what was done: a gene, a drug, a meal. It comes from a small table or network of its own, $z_p = e(p)$ for intervention $p$. The [note on condition embeddings](QA/condition-embedding-where-it-comes-from.md) explains why the two come from different places.

The predictor returns a center and a spread for each coordinate of the outcome $z$. The simplest distribution with a center and a spread is the Gaussian:

$$
(\mu_\pi, \sigma_\pi) = g_\phi(z_b, z_p), \qquad \pi(z \mid z_b, z_p) = \mathcal{N}\big(\mu_\pi, \mathrm{diag}(\sigma_\pi^2)\big).
$$

To draw an outcome, take standard noise $\varepsilon$, stretch it and shift it:

$$
\hat z = \mu_\pi + \sigma_\pi \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I),
$$

where $\odot$ multiplies coordinate by coordinate. Draw a thousand times and decode each point, and you have a population of cells.

The distribution $\pi$ is called the **prior**, because it says what to expect *before* the outcome is seen. At the moment of prediction it is all we have.

## Learning the right spread

How can a model learn how wide its predictions should be? By being allowed, during training, to look at what really happened.

Alongside the predictor, a second network reads the real outcome as well. It returns another distribution, $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$, where $x_{\mathrm{out}}$ is the measured cell. This is the **posterior**, what one believes *after* seeing the outcome. Training asks for two things at once. A point drawn from the posterior must decode into the real cell. And the prior, which has to guess without looking, must stay close to the posterior.

The distance between the two is measured by the **Kullback–Leibler divergence**, written $\mathrm{KL}(q_\phi \Vert \pi)$. It is zero when the two distributions are the same and grows as they part.

```mermaid
flowchart LR
    SETUP["baseline z_b and<br/>intervention z_p"] --> PRIOR["prior π<br/>guesses without looking"]
    SETUP --> POST["posterior q<br/>has seen the outcome"]
    OUT(["real outcome"]) --> POST
    POST -->|"draw a point, decode it"| REC["must resemble<br/>the real cell"]
    PRIOR <-.->|"must stay close (KL)"| POST
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class PRIOR,POST accent;
    class SETUP,OUT,REC io;
```

Think of a student who practices with the answers at hand and sits the exam without them. Practicing with the answers shows how different the answers to one question can be. The prior has to learn that spread, because in the exam it is alone. If many different outcomes follow the same baseline and intervention, the posteriors spread out, and the prior must widen to cover them.

The complete training loss has three terms, and each one has a job:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{predict}} + \lambda_{\mathrm{kl}} \mathrm{KL}(q_\phi \Vert \pi) + \lambda_{\mathrm{dec}} \mathcal{L}_{\mathrm{decode}}.
$$

| Term | What it asks | What it is for |
|---|---|---|
| $\mathcal{L}_{\mathrm{predict}}$ | The predicted center is close to the embedding of the real outcome | This is JEPA's own loss. It keeps the map meaningful |
| $\mathrm{KL}(q_\phi \Vert \pi)$ | Guessing and knowing agree | The right spread, which closes the first gap |
| $\mathcal{L}_{\mathrm{decode}}$ | The decoder makes the real data likely, as in [chapter 6](06-route-a-latent-decoder-head.md) | Reaching the data, which closes the second gap |

The weights $\lambda_{\mathrm{kl}}$ and $\lambda_{\mathrm{dec}}$ set the balance. With too much weight on the KL term, the posterior stops telling outcomes apart, because the cheapest way to agree is to say nothing. With too little, prior and posterior drift apart, and generated points land where the decoder has never been.

Two companions go deeper: [7b](07b-the-prior-and-the-kl-term.md) derives the KL term and the bound it comes from, and [7c](07c-which-network-is-the-prior.md) goes slowly through the difference between prior and posterior. [7a](07a-jepa-two-streams-and-route-b.md) lists every vector and the network that produces it.

## One peak is not enough

Now to the shape. A Gaussian has one peak. Many biological outcomes have two.

Picture a gene that brings a cell to a fork. Some cells go on to become one type, others another. Both kinds are in the dish, and hardly anything lies between them.

![A histogram with two peaks, fate X and fate Y. A single Gaussian fitted to it has its center between the peaks, where almost no cell lies. A distribution with two peaks follows the histogram.](images/two-fates.svg)

***Figure 1.** One intervention, two fates. The cells are simulated.*

The Gaussian does what it can. It puts its center between the two groups and makes itself wide. The cell it considers most likely is one that never occurs. The average of two fates is not a fate.

A Gaussian with separate spreads for each coordinate has a second limit. It cannot say that two coordinates move *together*, and living systems are full of things that rise and fall together.

There is a ladder of distributions that lead away from these limits:

| Distribution | What it can express | What it asks in return |
|---|---|---|
| Gaussian, separate spreads | One peak, no joint movement | Nothing. It is the starting point |
| Gaussian, full covariance | One tilted peak | Many more numbers to predict |
| Mixture of Gaussians | Several peaks | Choosing how many |
| **Flow** | Almost any shape | Sampling in several steps |
| **Diffusion** | Almost any shape | Sampling in many steps |

Look again at how the Gaussian is sampled: take noise, stretch it, shift it. One step from noise to outcome, and a very simple one. A flow takes noise and moves it in *many* small steps, each as simple as that. The small steps add up to any shape one needs. So the ladder is really a question of how many steps we allow between noise and outcome. At the top, Route B arrives at the same machinery as Part I's prior, and [chapter 9](09-conditional-flow-prior.md) starts from there.

## How it relates to familiar models

A predictor that returns a Gaussian, a posterior that sees the outcome and a decoder at the end: readers who know variational autoencoders will recognize a conditional one, living on JEPA's map. [Var-JEPA](https://arxiv.org/abs/2603.20111) makes the connection from the other side. It starts from a full variational model and shows that ordinary JEPA is the special case in which the predictor returns a point. In that view, the devices JEPA uses against collapse, such as the slowly moving target encoder, stand in for terms that a full variational model has anyway.

Route B here keeps JEPA's slow target encoder, makes only the outcome uncertain, and adds what Var-JEPA does not aim at: an intervention among the inputs, and a decoder for counts.

The conditional variational autoencoder is also the model to measure oneself against. Trained from scratch on our cell data, with an encoder that reads the intervention, it generates the most realistic populations of any model we have tested. [Chapter 11](11-application-computational-biology.md) has the numbers.

---

*Previous: [Part 6, a decoder on the latent](06-route-a-latent-decoder-head.md). Next: [Part 8, conditioned diffusion](08-route-c-conditioned-diffusion.md). Close-ups: [7a](07a-jepa-two-streams-and-route-b.md), [7b](07b-the-prior-and-the-kl-term.md), [7c](07c-which-network-is-the-prior.md).*
