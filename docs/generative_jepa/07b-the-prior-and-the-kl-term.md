# Part 7b — The learnable prior and the KL term, up close

*A close-up of the section "Learning the right spread" in [chapter 7](07-route-b-variational-and-beyond-gaussian.md). It answers three questions in order: what the learnable prior is and why it is not the textbook $\mathcal{N}(0, I)$, why the posterior has to stay close to the prior, and where the KL term in the loss comes from, both as a lower bound and as a closed formula.*

Chapter 7 introduces two distributions over the outcome's latent and ties them with a KL term. [Companion 7a](07a-jepa-two-streams-and-route-b.md) shows where each of them sits in JEPA's two streams. Both take "minimize the KL between posterior and prior" as a known step. This page works that step out slowly: why the prior is learned, why the two distributions are pulled together, and where the formula for the KL term comes from. It assumes the vocabulary of chapter 7: the baseline $z_b$, the intervention $z_p$, the prior $\pi$ that the predictor returns, the posterior $q_\phi$ that also reads the real outcome, and the way a point is sampled from a Gaussian by scaling and shifting noise. Nothing else is needed.

The three questions come in the order one meets them. First, what the prior is. Then, why it has to be coupled to the posterior. Last, the derivation of the coupling term itself: where it comes from, a lower bound on the probability of the data, and what it evaluates to, a closed formula for two Gaussians.

## The learnable prior, and why not $\mathcal{N}(0, I)$

Chapter 7 works with two distributions over the outcome's latent $z$, the point on the map where the outcome lands. [Companion 7a](07a-jepa-two-streams-and-route-b.md) wires them into the architecture in its section *Route B's second change: a posterior that sees the outcome*:

- the **prior** $\pi(z \mid z_b, z_p) = \mathcal{N}(\mu_\pi, \mathrm{diag}(\sigma_\pi^2))$ is what the **predictor** $g_\phi$ returns. It depends only on the baseline $z_b$ and the intervention $z_p$, and it is what one samples at **generation**, when no outcome exists. Here $\mu_\pi$ is its center and $\sigma_\pi$ holds one standard deviation per coordinate.
- the **posterior** $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ is returned by a **second network** that also reads the real outcome $x_{\mathrm{out}}$. It exists only during training, because only then is there an outcome to read. Its center and spread are written $\mu_q$ and $\sigma_q$ on this page.

The word doing quiet work is **conditional**. The prior takes $(z_b, z_p)$ as inputs and returns its own parameters $(\mu_\pi, \sigma_\pi)$. In Route B the network that does this is JEPA's predictor itself, and this is a natural fit: the predictor already reads the baseline and the intervention and never sees the outcome, which is exactly what a prior must do. It is the "prior" row of the table in the section *The full vector inventory: where each one is born* of [companion 7a](07a-jepa-two-streams-and-route-b.md). A prior that changes with its inputs is a real departure from the textbook VAE, and it is worth seeing why Route B needs it.

**The textbook choice is a fixed, unconditional standard normal.** In a plain VAE the prior is $p(z) = \mathcal{N}(0, I)$, a Gaussian centered at zero with the identity matrix $I$ as covariance. It has no parameters and no inputs, and it is the same unit Gaussian for every example. It is a fine default when the latent space is a generic code and one only wants *a* plausible sample. Route B, however, is **conditional**. The question is never "give me a plausible cell". It is "give me a plausible cell *given this baseline and this drug*". A single global $\mathcal{N}(0, I)$ cannot answer that. It has no slot for the condition, so by construction it would return the same cloud of outcomes whichever drug one asked about.

Picture it concretely. Take two interventions on the same cell: a strong differentiation drug that drives the cell to a sharply different state, and a vehicle control that barely moves it. The cloud of plausible outcomes for the first lies far from the baseline and may have several peaks. For the second it sits almost on top of the baseline. A fixed $\mathcal{N}(0, I)$ describes neither, since it is a generic blob in latent space with no memory of the condition. A **learnable conditional prior** can place a *different* cloud for each $(z_b, z_p)$: near the baseline for the control, far away and wide for the differentiation drug. That is the capability that $\mathcal{N}(0, I)$ structurally lacks.

It helps to see the choice as a dial with three settings, from least to most expressive:

| prior | inputs | what it can express | where it fits |
|---|---|---|---|
| **fixed** $\mathcal{N}(0, I)$ | none | one generic latent cloud, the same for all examples | the textbook VAE, fine for *unconditional* generation |
| **learnable unconditional** $\mathcal{N}(\mu_\pi, \mathrm{diag}(\sigma_\pi^2))$ | none, but its parameters are fit to data | one cloud, shaped to the actual spread of the latents | a better-calibrated unconditional prior |
| **learnable conditional** $\pi(z \mid z_b, z_p)$ | the baseline and the intervention | a *different* cloud for each condition | **Route B**: generation *given* an intervention |

Route B sits in the bottom row, because conditioning is the whole point. Once the prior is allowed to be conditional, the next question is how *expressive* its shape may be: a Gaussian, a mixture or a flow. That question is the ladder of distributions in the section *One peak is not enough* of [chapter 7](07-route-b-variational-and-beyond-gaussian.md), and it ends at the [conditional flow prior](09-conditional-flow-prior.md) of chapter 9. This page stays on the Gaussian rung, because what matters here is that the prior is learned and conditional, not its shape.

So the prior is learnable and conditional because generation needs a distribution to sample from that is blind to the outcome and aware of the condition, and a fixed unit Gaussian is neither aware of the condition nor fit to the data. It lives in the online stream, as the predictor's output. What has not yet been explained is why it should be tied to the posterior at all. Why not learn the prior directly and leave $q_\phi$ out? That is the next question, and it is the heart of the matter.

## Why the posterior must stay close to the prior

The answer comes twice: once as a concrete story about training and generation, and once as the principle that story is an instance of.

### The operational reason: training and generation must see the same latents

Look closely at *which distribution feeds the decoder at each phase*, because the asymmetry carries the whole argument.

- **During training**, the real outcome is available. The latent is sampled from the **posterior**, $\hat z \sim q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$, the cloud that has seen the outcome, and decoded. The decoder learns to turn *those* latents into the right data. So the decoder is trained on **posterior samples**.
- **At generation**, the outcome is gone and the posterior cannot run. The latent is sampled from the **prior**, $\hat z \sim \pi(z \mid z_b, z_p)$, the cloud that is blind to the outcome, and decoded.

The decoder has only ever *learned* on latents drawn from the posterior. If the prior places its cloud somewhere else, with a different center or a different spread, then generation feeds the decoder latents from a region it was never trained on. The decoder is asked to extrapolate, and the outcomes it produces are blurry, off-condition or simply wrong. **The decoder is competent only over the region of latent space it saw in training, and that region is set by the posterior.**

The KL term $\mathrm{KL}(q_\phi \Vert \pi)$ closes this gap. It pulls the two clouds together, so that the cloud sampled at generation sits where the cloud used in training sits. The latents of training and of generation then come from the same place, and at generation the decoder is asked only what it was taught.

```mermaid
flowchart TB
    subgraph BAD["without the coupling"]
      QB["posterior cloud<br/>(decoder trained here)"]
      PB["prior cloud<br/>(sampled at generation, elsewhere)"]
      PB -. "latents land where the decoder was never trained<br/>→ decoder extrapolates → wrong outcomes" .-> QB
    end
    subgraph GOOD["with KL(q ‖ π) minimized"]
      QG["posterior cloud"]
      PG["prior cloud, pulled to overlap"]
      PG -- "latents land where the decoder was trained" --- QG
    end
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class QB,PB io;
    class QG,PG accent;
```

In this reading **the KL is a consistency constraint between training and generation.** It is not a vague regularizer that keeps things smooth. Its job is precise: make the distribution that is *sampled* at generation agree with the distribution that was *decoded from* in training, so that the decoder is never surprised. This is also how the prior learns its width. When many different outcomes follow the same baseline and intervention, the posteriors for those outcomes spread out, and the prior has to widen to cover them.

### The principled reason: it follows from a lower bound

The operational story explains *why one would want* the prior and the posterior aligned. The deeper fact is that the KL does not have to be imposed by hand. It **follows directly** from writing down the natural training objective, a **variational lower bound** on the probability of the data, which the next section derives. In brief: trying to make the real outcome as probable as possible under the model produces exactly two terms, "decode the latent well" and "keep the posterior close to the prior". The KL is not an added extra. It is half of the objective that follows from asking for likely data.

> **The bottleneck reading.** A third, complementary intuition is worth knowing. The KL measures, in **nats**, the units of information that come from using the natural logarithm, how much information the posterior spends moving away from the prior. Penalizing it turns the latent into a *channel of limited capacity*: the posterior may deviate from the prior only as far as it can pay for by decoding the data better. With too small a KL weight the posterior uses the channel too freely, memorizing individual outcomes, and generation from the prior suffers. With too large a weight the posterior is pressed onto the prior and **ignores the outcome it reads**. This is **posterior collapse**, the failure that the section *Learning the right spread* of [chapter 7](07-route-b-variational-and-beyond-gaussian.md) describes for a large $\lambda_{\mathrm{kl}}$: the posterior stops telling outcomes apart, because the cheapest way to agree with the prior is to say nothing. The KL weight is the knob that sets the channel's width.

## Where the KL term comes from: the variational lower bound

This section makes the principled reason precise. To keep the formulas short, write $s = (z_b, z_p)$ for the **setup**, the baseline together with the intervention, and $x$ for the real outcome $x_{\mathrm{out}}$, the perturbed cell. The goal of a generative model is to make the **real data probable**, so we want to maximize the conditional log-likelihood $\log p(x \mid s)$. The model produces $x$ through a latent. It samples $z$ from the prior $\pi(z \mid s)$ and then decodes it with $p_\omega(x \mid z)$, the distribution over data that the decoder of [chapter 6](06-route-a-latent-decoder-head.md), with weights $\omega$, returns for a latent $z$. So the quantity we want is an average over all latents,

$$
\log p(x \mid s) = \log \int p_\omega(x \mid z) \pi(z \mid s) \mathrm{d}z.
$$

That integral is intractable, because it averages the decoder over *every* latent, and almost all of them explain $x$ poorly. The variational idea is to bring in the posterior $q_\phi(z \mid s, x)$, which reads the outcome and so can concentrate on the latents that do explain it, and to use it as an importance weight. Multiply and divide by $q_\phi$ inside the integral, recognize an expectation under $q_\phi$, and apply **Jensen's inequality**: because $\log$ is concave, the $\log$ of an average is at least the average of the $\log$. Writing $\mathbb{E}_{q_\phi}$ for the average over $z \sim q_\phi(z \mid s, x)$,

$$
\log p(x \mid s) = \log \mathbb{E}_{q_\phi}\left[ \frac{p_\omega(x \mid z) \pi(z \mid s)}{q_\phi(z \mid s, x)} \right] \ge \mathbb{E}_{q_\phi}\big[\log p_\omega(x \mid z)\big] + \mathbb{E}_{q_\phi}\left[\log \frac{\pi(z \mid s)}{q_\phi(z \mid s, x)}\right].
$$

The second expectation is, by definition, the **negative** KL divergence from $q_\phi$ to $\pi$. So the bound reads

$$
\log p(x \mid s) \ge \underbrace{\mathbb{E}_{q_\phi}\big[\log p_\omega(x \mid z)\big]}_{\text{decode the real data well}} - \underbrace{\mathrm{KL}\big(q_\phi(z \mid s, x) \Vert \pi(z \mid s)\big)}_{\text{posterior close to prior}} =: \mathrm{ELBO}.
$$

This is the **evidence lower bound**, or ELBO. The first term rewards a posterior whose samples the decoder can turn back into the real $x$. The second penalizes a posterior that strays from the prior. Maximizing the ELBO maximizes a lower bound on the likelihood of the data, which makes it the objective itself rather than a heuristic.

The bound also explains why the posterior is given the outcome. It holds for any distribution $q_\phi$, and the amount by which it falls short is exactly $\mathrm{KL}\big(q_\phi(z \mid s, x) \Vert p(z \mid x, s)\big)$, where $p(z \mid x, s) = p_\omega(x \mid z) \pi(z \mid s) / p(x \mid s)$ is the model's exact posterior. That exact posterior depends on $x$. A $q_\phi$ that can read $x$ is able to approach it and make the bound tight, while one that could not read $x$ would leave a gap however well it was trained.

Flip the sign to get a loss to minimize, and the two generative terms of Route B appear:

$$
-\mathrm{ELBO} = \underbrace{- \mathbb{E}_{q_\phi}\big[\log p_\omega(x \mid z)\big]}_{\mathcal{L}_{\mathrm{decode}}} + \underbrace{\mathrm{KL}\big(q_\phi \Vert \pi\big)}_{\mathcal{L}_{\mathrm{KL}}}.
$$

The decoder term $\mathcal{L}_{\mathrm{decode}}$ is the negative log-likelihood of the decoder's distribution: for gene counts, the negative-binomial loss derived in [companion 6b](06b-the-count-likelihood.md), and for pixels, the binary cross-entropy of chapter 3. The KL term $\mathcal{L}_{\mathrm{KL}}$ is the coupling. **Neither is invented: both follow from the single act of lower-bounding $\log p(x \mid s)$.** That is the precise sense in which the KL is half of the objective.

> **Where $\mathcal{L}_{\mathrm{predict}}$ fits.** The ELBO yields two terms, decode and KL, while the loss in the section *Learning the right spread* of [chapter 7](07-route-b-variational-and-beyond-gaussian.md) has *three*. The extra one, $\mathcal{L}_{\mathrm{predict}} = \lVert \mu_\pi - \mathrm{sg}(z') \rVert^2$, is **not** part of the ELBO. Here $z' = f_{\bar\theta}(x_{\mathrm{out}})$ is the real outcome encoded by JEPA's slowly moving target encoder, and $\mathrm{sg}$ is the stop-gradient that holds it fixed. This term is JEPA's own loss in representation space, added on top of the bound. It has two jobs. It keeps the map meaningful, since it *is* JEPA's prediction loss. And it gives the prior's center, the predictor's output, a direct target: the encoded real outcome. That direct target is what makes this a model grounded in JEPA rather than a plain conditional VAE. So two terms come from the variational bound and carry the generative content, and one term comes from JEPA and carries the representation. This matches the three jobs in chapter 7's table: the prediction term keeps the map meaningful, the KL term gives the right spread, and the decoder term reaches the data.

With the bound established, one task remains. The KL is still written abstractly, and for two Gaussians with a separate spread per coordinate it has a clean closed form. Deriving it is the last step.

## The closed-form KL between two diagonal Gaussians

The KL divergence is defined as the average, under $q$, of the log-ratio of the two densities:

$$
\mathrm{KL}(q \Vert \pi) = \mathbb{E}_{q}\big[\log q(z) - \log \pi(z)\big].
$$

Do **one dimension** first, with posterior $q = \mathcal{N}(\mu_q, \sigma_q^2)$ and prior $\pi = \mathcal{N}(\mu_\pi, \sigma_\pi^2)$. The log-density of a one-dimensional Gaussian with center $\mu$ and variance $\sigma^2$ is

$$
\log \mathcal{N}(z \mid \mu, \sigma^2) = -\tfrac{1}{2}\log(2\pi\sigma^2) - \frac{(z - \mu)^2}{2\sigma^2}.
$$

In this formula, and only here, $\pi$ is the number $3.14159\ldots$, not the prior. It appears in both log-densities with the same coefficient and cancels in their difference.

Subtract the two log-densities and take the average under $q$. Two standard facts about a draw $z \sim q$ do all the work:

- $\mathbb{E}_{q}\big[(z - \mu_q)^2\big] = \sigma_q^2$, the posterior's own variance. This handles the $\log q$ part.
- $\mathbb{E}_{q}\big[(z - \mu_\pi)^2\big] = \sigma_q^2 + (\mu_q - \mu_\pi)^2$, the variance plus the squared distance between the two centers. This is the familiar split of a mean squared distance into variance and squared bias, and it handles the $\log \pi$ part.

Carry them through:

$$
\mathrm{KL}(q \Vert \pi) = \underbrace{\tfrac{1}{2}\log\frac{\sigma_\pi^2}{\sigma_q^2}}_{\text{from the two }\log(2\pi\sigma^2)\text{ terms}} - \underbrace{\frac{\mathbb{E}_q[(z-\mu_q)^2]}{2\sigma_q^2}}_{= 1/2} + \underbrace{\frac{\mathbb{E}_q[(z-\mu_\pi)^2]}{2\sigma_\pi^2}}_{= (\sigma_q^2 + (\mu_q-\mu_\pi)^2)/(2\sigma_\pi^2)}.
$$

Collecting the pieces gives the result for one dimension:

$$
\mathrm{KL}(q \Vert \pi) = \log\frac{\sigma_\pi}{\sigma_q} + \frac{\sigma_q^2 + (\mu_q - \mu_\pi)^2}{2\sigma_\pi^2} - \frac{1}{2}.
$$

A **diagonal** Gaussian, one with a separate spread per coordinate and no correlations, factorizes into independent one-dimensional Gaussians, and the KL **adds up** across independent coordinates. So for a latent with $D$ coordinates, indexed by $i = 1, \dots, D$, the KL between the posterior $q_\phi$ and the prior $\pi$ is the sum of $D$ copies of the formula above:

$$
\mathcal{L}_{\mathrm{KL}} = \sum_{i=1}^{D} \left[ \log\frac{\sigma_{\pi,i}}{\sigma_{q,i}} + \frac{\sigma_{q,i}^2 + (\mu_{q,i} - \mu_{\pi,i})^2}{2 \sigma_{\pi,i}^2} - \frac{1}{2} \right].
$$

This is the term that enters the Route B loss of chapter 7 with weight $\lambda_{\mathrm{kl}}$. Its gradient reaches both networks. It moves the posterior's center and spread toward the prior, and it moves the prior's center and spread, which are the predictor's outputs, toward the posterior.

**The textbook special case serves as a check.** Fix the prior to the standard normal, $\mu_{\pi,i} = 0$ and $\sigma_{\pi,i} = 1$, as a plain VAE does. Then $\log(\sigma_{\pi,i}/\sigma_{q,i}) = -\tfrac{1}{2}\log\sigma_{q,i}^2$, the denominators become 1, and each term reduces to

$$
\tfrac{1}{2}\big(\sigma_{q,i}^2 + \mu_{q,i}^2 - 1 - \log\sigma_{q,i}^2\big),
$$

which is the familiar KL term of a standard VAE. The general formula contains it as the corner $\mu_\pi = 0$, $\sigma_\pi = 1$.

> **A numeric check in one dimension.** Take a posterior $\mathcal{N}(1, 0.5^2)$ against a standard-normal prior $\mathcal{N}(0, 1)$. The general formula gives $\log(1/0.5) + (0.25 + 1)/(2 \cdot 1) - 0.5 = 0.693 + 0.625 - 0.5 = 0.818$ nats. The reduced VAE formula gives $\tfrac{1}{2}(0.25 + 1 - 1 - \log 0.25) = \tfrac{1}{2}(0.25 + 1.386) = 0.818$ nats. They agree, as they must, which confirms that the algebra and the special case line up.

With the prior and the KL worked out, the Route B loss of chapter 7 can be read for what it is: a variational lower bound, made of a decoder term and a KL term, placed on a backbone trained the JEPA way by the prediction term. Three terms do three jobs. The prior is the predictor's own output, conditioned on the baseline and the intervention, and the KL term, by tying it to a posterior that has seen the outcome, is what teaches it how wide the outcomes really spread.

---

*Back to [Part 7, Route B](07-route-b-variational-and-beyond-gaussian.md). Architecture: [7a, JEPA's two streams](07a-jepa-two-streams-and-route-b.md). Prior and posterior without any background assumed: [7c](07c-which-network-is-the-prior.md). The decoder term: [Part 6](06-route-a-latent-decoder-head.md) and [6b, the count likelihood](06b-the-count-likelihood.md). Symbols: the [notation reference](notation.md).*
