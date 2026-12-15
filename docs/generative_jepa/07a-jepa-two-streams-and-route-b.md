# Part 7a — JEPA from scratch, rebuilt for Route B: where every latent comes from

*A close-up of the architecture behind [chapter 7](07-route-b-variational-and-beyond-gaussian.md). It rebuilds JEPA's two streams from the ground up, adds Route B one change at a time, and follows every vector to the network that produces it.*

Route B places the structure of a conditional variational autoencoder on top of JEPA's two-stream design. Once it is in place there are several vectors in play: a baseline, an intervention, an outcome, a center and a spread for the prior, a center and a spread for the posterior, and a sampled point. Chapter 7 explains what each of them is for. This page is the wiring diagram, and it shows which stream and which network produces each one. It assumes only the idea of [chapter 1](01-the-jepa-encoder.md), that JEPA predicts embeddings instead of pixels, and builds the rest from scratch.

The page builds up in order. First comes **vanilla JEPA**, the two streams, with nothing generative about them. Then comes the **reframe** that turns the prediction target from a hidden region of the same input into a different observation. This alone introduces $z_b$, $z_p$ and $z'$. Then come **Route B's two changes**. The predictor returns a distribution instead of a point, which introduces the prior's center $\mu_\pi$ and spread $\sigma_\pi$ and the sampled point $\hat z$. And a second network, the posterior, reads the real outcome during training. By the end there is a single table saying where each vector is born and which stream it lives in.

## Vanilla JEPA: the two streams, precisely

JEPA learns by **predicting the embedding of a hidden part of an input from the embedding of the visible part**, entirely in the latent space and without ever reconstructing pixels. A model trained this way could cheat by mapping everything to one constant vector, which makes every prediction perfect and the map worthless. To prevent this, JEPA uses an **asymmetric two-stream** design.

**The online stream**, also called the context stream, is fully trainable and has two parts:

- an **encoder** $f_\theta$, with weights $\theta$, that maps the *visible* part of the input to a representation;
- a **predictor** $g_\phi$, with weights $\phi$, that takes the context representation together with a *query* saying which hidden part to predict, and returns a **predicted representation** of that hidden part.

**The target stream** is not trained by gradient. It has one part:

- a **target encoder** $f_{\bar\theta}$, with weights $\bar\theta$, that reads the input and supplies the representation of the hidden part. That is the whole target stream.

Three properties make the design work, and they are the ones most easily gotten wrong:

- **The target encoder is a running average of the online encoder.** Its weights are not learned directly. They follow the online encoder's weights as an exponential moving average (EMA), $\bar\theta \leftarrow m \bar\theta + (1-m)\theta$, with a momentum $m$ close to 1. An EMA is a running average that moves a little toward the new value at every step. Applied to weights, it gives a stable copy of the encoder that drifts slowly a few steps behind.
- **There is no predictor on the target stream.** Only the online side predicts, and the target side only encodes. If both sides were symmetric and trainable, the easiest way to make two representations match would be to make both constant, a failure called **representation collapse**. The asymmetry, together with the stop-gradient below, is what blocks it.
- **The target is held fixed by a stop-gradient.** The target representation is treated as a fixed goal, and no gradient flows back into $f_{\bar\theta}$. This is written $\mathrm{sg}(\cdot)$.

The training objective asks the predicted representation to match the actual target representation, measured in the latent space. With a squared distance it reads

$$
\mathcal{L}_{\mathrm{JEPA}} = \big\lVert g_\phi(f_\theta(\text{visible}), \text{query}) - \mathrm{sg}\big(f_{\bar\theta}(\text{held-out})\big) \big\rVert^2.
$$

Chapter 1 uses SmoothL1, a distance that behaves like the squared error for small differences, and the choice does not change any of the roles traced here.

```mermaid
flowchart LR
    subgraph ON["online stream: trainable"]
      VIS["visible part"] --> ENC["encoder f_θ"] --> CR["context rep"]
      CR --> PRED["predictor g_φ (+ query)"] --> ZHAT["predicted rep ẑ"]
    end
    subgraph TG["target stream: EMA, stop-grad"]
      HELD["held-out part"] --> TENC["target encoder f_θ̄<br/>(EMA of f_θ)"] --> ZT["target rep z′"]
    end
    ZHAT -. "match (latent distance)" .-> ZT
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,PRED,TENC accent;
    class VIS,CR,ZHAT,HELD,ZT io;
```

So in vanilla JEPA there are exactly two representations of interest: the predictor's output $\hat z$ in the online stream, and the target encoder's output $z'$ in the target stream. The loss pulls the first toward the second. Some implementations also add a **projector**, a small network placed after the encoder on both streams before the predictor and the loss. It is a useful empirical device and plays no part in the roles traced here, so it is folded into the encoder and not drawn separately.

> **Keep this shape in mind:** a latent for the present, a predictor, a predicted latent, a slowly moving goal encoded by the EMA copy, and a loss that matches them. Route B keeps this shape and changes what plays the roles of the present, the goal and the prediction.

## The reframe: the target becomes a different observation

One conceptual move turns JEPA toward generation, and it introduces three of the vectors at once.

In vanilla JEPA the hidden target is *one or more masked regions of the same input*: a set of hidden patches of the same image, usually several regions rather than a single patch. The [note on target selection](QA/jepa-target-selection-and-coverage.md) explains how many regions there are, how they are chosen, and whether the visible and hidden sets together cover the whole image. For a **conditional generative** task the target becomes a *different observation*. Given a **baseline** and an **intervention applied to it**, the model predicts the **outcome**. In the running biology example, the baseline is a control cell $x_b$, the intervention is a drug or a gene $p$, and the outcome is a perturbed cell $x_{\mathrm{out}}$.

Read the two streams again with this new target, and the vectors appear:

- **The online stream now carries two inputs.** It encodes the baseline, $z_b = f_\theta(x_b)$, and it embeds the intervention, $z_p = e(p)$, where $e$ is a small learned table or network for the identity of the intervention, such as a drug or a knocked-out gene. The predictor's query is no longer a position. It is the condition, so the predictor takes the pair, $g_\phi(z_b, z_p)$. The two inputs come from different mechanisms, the encoder for the state and a learned embedding for the intervention, and they are trained differently. The [note on condition embeddings](QA/condition-embedding-where-it-comes-from.md) explains where $e$ comes from and whether it is learned within JEPA.
- **The target stream encodes the actual outcome.** The EMA target encoder reads the real perturbed cell, $z' = f_{\bar\theta}(x_{\mathrm{out}})$, under a stop-gradient. This is the goal: what the cell actually became, written as a point on the map.

The model is still deterministic. It is now a conditional JEPA, which predicts the outcome's latent from the baseline and the condition and matches it to the EMA-encoded real outcome:

$$
\hat z = g_\phi(z_b, z_p), \qquad \mathcal{L} = \big\lVert \hat z - \mathrm{sg}(z') \big\rVert^2.
$$

```mermaid
flowchart LR
    subgraph ON["online stream: trainable"]
      XB["baseline x_b"] --> ENC["encoder f_θ"] --> ZB["z_b"]
      P["intervention p"] --> EMB["embed e(·)"] --> ZP["z_p"]
      ZB --> PRED["predictor g_φ"]
      ZP --> PRED
      PRED --> ZHAT["predicted outcome ẑ"]
    end
    subgraph TG["target stream: EMA, stop-grad"]
      XO["actual outcome x_out"] --> TENC["target encoder f_θ̄"] --> ZP2["z′ (the goal)"]
    end
    ZHAT -. "match" .-> ZP2
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,EMB,PRED,TENC accent;
    class XB,ZB,P,ZP,ZHAT,XO,ZP2 io;
```

This already places three of the vectors. **$z_b$ and $z_p$ are produced in the online stream**, by the encoder and by the condition embedding. **$z'$ is produced by the EMA target encoder, from the actual outcome.** None of this is generative yet, because the predictor still returns a single point $\hat z$. The generative part takes two more steps.

## Route B's first change: the predictor returns a distribution

The deterministic model above has the defect that [chapter 7](07-route-b-variational-and-beyond-gaussian.md) starts from. It gives one prediction per condition, while identical cells under the *same* intervention respond *differently*, so the right answer is a spread of outcomes. Route B's first change is to let the predictor return the **parameters of a distribution** over the outcome's latent instead of a single vector. In the Gaussian case these are a center and a spread for each coordinate, and chapter 7 calls the resulting distribution the **prior**, $\pi$, because it says what to expect before the outcome is seen:

$$
(\mu_\pi, \sigma_\pi) = g_\phi(z_b, z_p), \qquad \pi(z \mid z_b, z_p) = \mathcal{N}\big(\mu_\pi, \mathrm{diag}(\sigma_\pi^2)\big).
$$

Here $\mathcal{N}$ is a Gaussian, $\mu_\pi$ is its center, $\sigma_\pi$ holds one standard deviation per coordinate, and $\mathrm{diag}(\sigma_\pi^2)$ is the covariance matrix with those variances on the diagonal and zeros elsewhere. In code the network usually returns $\log \sigma_\pi^2$, which can be any real number, and the spread is recovered by exponentiating it. So the predictor's output layer now has **two outputs, $\mu_\pi$ and $\sigma_\pi$**, where before it had one. That is where the center and the spread come from: they are the predictor's two outputs, computed in the online stream from $(z_b, z_p)$.

A sampled point is produced with the **reparameterization trick**. Draw standard noise, then scale and shift it by the predicted parameters:

$$
\hat z = \mu_\pi + \sigma_\pi \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I),
$$

where $\odot$ multiplies coordinate by coordinate and $I$ is the identity matrix. The trick matters for training. A gradient cannot pass through a bare "draw a sample" step, but it can pass through $\mu + \sigma \odot \varepsilon$, with $\varepsilon$ treated as an outside input. The randomness is moved into $\varepsilon$, which has no parameters. Each fresh $\varepsilon$ gives a different $\hat z$, so repeated draws produce a *population* of predicted outcome latents from one $(z_b, z_p)$.

The center keeps the goal it had in conditional JEPA. The loss $\mathcal{L}_{\mathrm{predict}}$ of chapter 7 asks the predicted center to lie close to the embedding of the real outcome,

$$
\mathcal{L}_{\mathrm{predict}} = \big\lVert \mu_\pi - \mathrm{sg}(z') \big\rVert^2,
$$

so the cloud is centered on what actually happened. This is JEPA's own loss, and it keeps the map meaningful.

```mermaid
flowchart LR
    subgraph ON["online stream: trainable"]
      XB["x_b"] --> ENC["f_θ"] --> ZB["z_b"]
      P["p"] --> EMB["e(·)"] --> ZP["z_p"]
      ZB --> PRED["predictor g_φ"]
      ZP --> PRED
      PRED --> MU["μ_π"]
      PRED --> SIG["σ_π"]
      EPS["ε ~ N(0, I)"] --> SAMP["ẑ = μ_π + σ_π ⊙ ε"]
      MU --> SAMP
      SIG --> SAMP
    end
    subgraph TG["target stream: EMA, stop-grad"]
      XO["x_out"] --> TENC["f_θ̄"] --> ZPR["z′ (the goal)"]
    end
    MU -. "center matches outcome" .-> ZPR
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,EMB,PRED,SAMP,TENC accent;
    class XB,ZB,P,ZP,MU,SIG,EPS,ZPR io;
```

Compared with vanilla JEPA, nothing in the two-stream skeleton has changed: the same online encoder, the same EMA target, the same goal under a stop-gradient. The predictor's single output has become a pair $(\mu_\pi, \sigma_\pi)$, and a reparameterized noise draw turns that pair into a sampled point $\hat z$.

What this diagram does not yet contain is anything that teaches $\sigma_\pi$ the right width. The center is pulled toward $z'$, but no term compares the spread with the spread of real outcomes. A model that stops here is Route A with a Gaussian output, which the section *Where the variety comes from* of [chapter 6](06-route-a-latent-decoder-head.md) describes: easy to build, with nothing in training that checks whether the spread is right. The second change supplies that check.

## Route B's second change: a posterior that sees the outcome

The check comes from a simple fact: **at generation time the outcome is not available.** During training the real perturbed cell exists, and so does its embedding $z'$. At deployment the model predicts an unseen outcome, so the distribution it samples from must be produced *without* seeing it. That distribution is the prior $\pi$ that the predictor already returns. To teach the prior its width, chapter 7 adds a second distribution, which is allowed to look at the answer during training.

- The **prior** $\pi(z \mid z_b, z_p)$ is returned by the predictor $g_\phi$. It depends only on the baseline and the intervention, and never on the outcome. **This is what is sampled at generation.**
- The **posterior** $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ is returned by a **second network**. It reads the same baseline and intervention and, in addition, the real outcome $x_{\mathrm{out}}$. It says where the outcome's latent is, once the outcome has been seen. In the Gaussian case it returns its own center and spread, written here $\mu_q$ and $\sigma_q$. A natural way for it to read the outcome is through the outcome's embedding $z'$, which places the outcome on the same map; the recognition-network diagram in [companion 7c](07c-which-network-is-the-prior.md) draws it that way. Chapter 7 writes the posterior with $x_{\mathrm{out}}$, and this page follows that notation.

During training, a point is drawn from the posterior and decoded, and the decoder must turn it into the real cell. The **Kullback–Leibler divergence** $\mathrm{KL}(q_\phi \Vert \pi)$, a measure that is zero when the two distributions are the same and grows as they part, ties the two together. Because the posterior has seen many different outcomes for the same baseline and intervention, the prior has to widen until it covers them, and this is how $\sigma_\pi$ learns the right spread. The full Route B loss of chapter 7 is the prediction term, this coupling, and the decoder term $\mathcal{L}_{\mathrm{decode}}$ of [chapter 6](06-route-a-latent-decoder-head.md), which reaches the data:

$$
\mathcal{L} = \underbrace{\lVert \mu_\pi - \mathrm{sg}(z') \rVert^2}_{\mathcal{L}_{\mathrm{predict}}} + \lambda_{\mathrm{kl}} \underbrace{\mathrm{KL}(q_\phi \Vert \pi)}_{\text{prior} \leftrightarrow \text{posterior}} + \lambda_{\mathrm{dec}} \mathcal{L}_{\mathrm{decode}}.
$$

The weights $\lambda_{\mathrm{kl}}$ and $\lambda_{\mathrm{dec}}$ set the balance among the three terms.

```mermaid
flowchart LR
    subgraph TR["TRAINING (outcome available)"]
      direction LR
      C1["(z_b, z_p)"] --> PI1["prior π(z | z_b, z_p)<br/>from the predictor g_φ"]
      C1 --> Q["posterior q_φ<br/>second network"]
      XOUT["real outcome x_out"] --> Q
      Q --> S1["sample ẑ → decode → match the real cell"]
      Q -. "KL ties π and q" .-> PI1
    end
    subgraph TE["GENERATION (no outcome)"]
      direction LR
      C2["(z_b, z_p)"] --> PI2["prior π(z | z_b, z_p)<br/>from the predictor g_φ"] --> S2["sample ẑ → decode → predicted outcome"]
    end
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class Q,PI1,PI2 accent;
    class C1,XOUT,S1,C2,S2 io;
```

The defining structure is the asymmetry between training and generation. During training the decoder learns from points drawn from the posterior, which knows the outcome. At generation the posterior cannot run, because there is no outcome for it to read, so points are drawn from the prior instead. The KL term is what makes these two clouds agree. [Companion 7b](07b-the-prior-and-the-kl-term.md) derives the term and the bound it comes from, and explains why the prior has to be learned and conditional rather than the fixed $\mathcal{N}(0, I)$ of a textbook VAE.

## The full vector inventory: where each one is born

Here is the table the page has been building toward. It lists every vector in Route B, the network and stream that produce it, and whether it exists during training, at generation, or both.

| vector | what it is | produced by | stream | when it exists |
|---|---|---|---|---|
| $x_b$ | the baseline observation, a control cell | given data | input | both |
| $z_b = f_\theta(x_b)$ | the encoded baseline, the "before" | online **encoder** $f_\theta$ | online | both |
| $p$, $z_p = e(p)$ | the intervention, and its learned embedding | condition **embedding** $e$ | online | both |
| $\mu_\pi$, $\sigma_\pi$ | center and spread of the prior $\pi(z \mid z_b, z_p)$ | the **predictor** $g_\phi$'s two outputs | online | both |
| $x_{\mathrm{out}}$ | the *actual* outcome, a real perturbed cell | given data | input | **training only** |
| $z' = f_{\bar\theta}(x_{\mathrm{out}})$ | the encoded real outcome, the **goal** of $\mathcal{L}_{\mathrm{predict}}$ | the **EMA target encoder** $f_{\bar\theta}$ | target | **training only** |
| $\mu_q$, $\sigma_q$ | center and spread of the posterior $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ | the **posterior network** | online | **training only** |
| $\varepsilon \sim \mathcal{N}(0, I)$ | reparameterization noise, with no parameters | a noise draw | none | both |
| $\hat z$ | a *sampled* outcome latent: $\mu_q + \sigma_q \odot \varepsilon$ in training, $\mu_\pi + \sigma_\pi \odot \varepsilon$ at generation | the reparameterization step | online | both |

Two readings of this table carry most of the structure:

- **The outcome, $x_{\mathrm{out}}$ and $z'$, exists only during training,** and so does everything computed from it, including the posterior. The outcome is the goal for the prior's center and the input that lets the posterior know the answer. At generation it is gone, which is why the outcome-blind prior is the distribution one samples from.
- **The prior is the predictor's output, not a separate module.** Its center and spread are the predictor growing a second output. The posterior is the one genuinely new network, and it is used only during training.

## Mapping back to chapter 7, and what comes next

The notation lines up with chapter 7 directly. There the predictor returns the prior $\pi(z \mid z_b, z_p) = \mathcal{N}(\mu_\pi, \mathrm{diag}(\sigma_\pi^2))$, a second network returns the posterior $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$, and the two are tied by $\mathrm{KL}(q_\phi \Vert \pi)$. Those are the pieces drawn above. The section *How it relates to familiar models* of [chapter 7](07-route-b-variational-and-beyond-gaussian.md) observes that, with a Gaussian, the whole model is a conditional VAE living on JEPA's map, and the wiring shows this literally. An outcome-aware posterior, a conditional prior, a KL between them and a decoder form the skeleton of a conditional VAE. It is wrapped around JEPA's online and EMA-target streams, and the EMA target supplies a goal in representation space on top of the goal the decoder has in data space.

The same wiring also shows which piece is limited. It is the shape of the predicted distribution: a Gaussian with one spread per coordinate, which has a single peak for each condition. Everything else stays as drawn when one climbs the ladder of distributions in the section *One peak is not enough* of [chapter 7](07-route-b-variational-and-beyond-gaussian.md): the two streams, the EMA goal, the sampled point, and the roles of prior and posterior. At the top of that ladder, the Gaussian center and spread are replaced by a conditional velocity field $v_\eta(z, t, c)$, with weights $\eta$, a flow time $t$ and the condition $c$, which moves noise onto the outcome in many small steps. That is the [conditional flow prior](09-conditional-flow-prior.md) of chapter 9: the same skeleton, with a far more expressive distribution where the Gaussian used to be.

---

*Back to [Part 7, Route B](07-route-b-variational-and-beyond-gaussian.md). Background: [Part 1, the JEPA encoder](01-the-jepa-encoder.md). Next close-ups: [7b, the prior and the KL term](07b-the-prior-and-the-kl-term.md), and [7c, which network is the prior](07c-which-network-is-the-prior.md). Next chapter: [Part 8, Route C](08-route-c-conditioned-diffusion.md). Symbols: the [notation reference](notation.md).*
