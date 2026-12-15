# Part 9a — The three identities, made precise: one push-forward, three training stories

*A close-up of [chapter 9](09-conditional-flow-prior.md) for readers who want its opening claim as something they can check. The three descriptions turn out to be one generative object, and they differ in a single place: how the flow is trained.*

Chapter 9 opens by saying that three things arrive at the same model. This page makes that statement precise with one tool, the **push-forward** of a distribution through a map, and then separates the part of the statement that is exact from the part that holds only in a limit.

The three descriptions are these. The first is the prior of [chapter 2](02-the-latent-prior.md), the flow that carries noise onto the cloud of data, with a condition added; we call it the **completed starter**. The second is **Route C** of [chapter 8](08-route-c-conditioned-diffusion.md), a separate generator over the map steered by the condition, built as a flow in place of a diffusion model. The third is **Route B** of [chapter 7](07-route-b-variational-and-beyond-gaussian.md), a predictor that returns a distribution, taken to the top of its ladder of shapes.

Chapter 9 argues for their unity in words, and in words it invites a fair objection. Route B trains a prior and a posterior tied by a Kullback–Leibler term, and a flow is trained by a plain regression on velocities. As *training objectives* these are not the same thing. As *generative objects*, meaning the distribution one actually samples, they are, and that is what the push-forward lets us show.

The page builds up in order. First it names the one object, a base Gaussian pushed through a conditioned flow map, and fixes the notation for a push-forward. Then it takes each of the three descriptions in turn and shows that it specifies that same object. Finally it separates the two things the informal claim runs together: the generative object, where the equivalence is exact, and the training objective, where it holds only at the optimum. What comes out is a precise version of the claim: one architecture, three training stories, and a single distribution they all aim at.

## The one object: a base Gaussian pushed through a conditioned flow

Everything rests on a single construction, so we build it carefully.

Start with the conditioned velocity field of chapter 9, from its section *One more input*: a network $v_\eta(z, t, c)$ with weights $\eta$. It takes a position $z \in \mathbb{R}^D$ on a map with $D$ coordinates, a flow time $t \in [0, 1]$, and a condition $c = (z_b, z_p)$, made of the embedding $z_b$ of the baseline and the vector $z_p$ that stands for the intervention. Hold the condition $c$ fixed and read $v_\eta(\cdot, \cdot, c)$ as a vector field on $\mathbb{R}^D$ that changes with time. Following it defines the **flow map** $\phi^c_t$, which answers the question "where is a point that started at $z_0$ at time $t$, under condition $c$?":

$$
\frac{d}{dt} \phi^c_t(z_0) = v_\eta\big(\phi^c_t(z_0), t, c\big), \qquad \phi^c_0(z_0) = z_0.
$$

The object we care about is the map at time one, written $\Phi_c := \phi^c_1$, where $:=$ means "is defined as". It sends a point of noise to a generated latent: $z = \Phi_c(z_0)$.

Now the key definition. Feed the standard Gaussian $\mathcal{N}(0, I)$, which has mean zero and the identity matrix $I$ as covariance, through $\Phi_c$, and you get a distribution over latents. The recipe is concrete. Draw a point of noise $z_0 \sim \mathcal{N}(0, I)$, apply the map, and record where $z = \Phi_c(z_0)$ lands. Do that for the whole cloud of noise, and the landing points trace out a distribution. Call it $p_\eta(z \mid c)$:

$$
p_\eta(z \mid c) := (\Phi_c)_* \mathcal{N}(0, I), \qquad \text{that is, } z = \Phi_c(z_0) \text{ with } z_0 \sim \mathcal{N}(0, I).
$$

The middle expression is the standard shorthand for that recipe, called the **push-forward** of $\mathcal{N}(0, I)$ through $\Phi_c$. The subscript star means "push the whole distribution through the map". It is not a product, and $(\Phi_c)_* \mathcal{N}(0, I)$ multiplies nothing. It names the distribution one gets by sending every draw from $\mathcal{N}(0, I)$ through $\Phi_c$.

That is the one object. It is fully determined by two ingredients and nothing else: the **base** $\mathcal{N}(0, I)$, and the **conditioned field** $v_\eta$, which fixes $\Phi_c$. Two constructions that share both ingredients define the *same* distribution, not a similar one. The rest of the page is the observation that all three descriptions share both ingredients.

> **Why a push-forward, and not a density.** The distribution $p_\eta(z \mid c)$ was defined by *how to sample it*, not by a formula for its density. That is deliberate, and it is the bargain chapter 9 describes in its section *Why a flow*: a flow gives an easy sampler and only an *implicit* density, which can be computed for a given point by following the flow backward and tracking how it stretches space, and in return it can take shapes a Gaussian cannot reach. The push-forward is the natural language for an object defined by its sampler.

Chapter 9 also describes a version of the flow whose journey starts at a real untouched cell in place of noise. Its push-forward is then taken from the distribution of untouched cells, and the comparison with Route B below, whose sampler starts from Gaussian noise, no longer lines up term by term. This page stays with the start from noise.

## Identity 1: the completed starter *is* this object, by construction

This one is immediate, and it is why we start here. Chapter 9, in its section *One more input*, builds the completed starter as exactly this push-forward. It takes the velocity field $v_\eta(z, t)$ of chapter 2, adds a slot for the condition to get $v_\eta(z, t, c)$, and samples by following the field from $z_0 \sim \mathcal{N}(0, I)$ to $t = 1$. Following the field *is* $\Phi_c$, and the distribution of the samples *is* $(\Phi_c)_* \mathcal{N}(0, I)$.

So the completed starter is not *like* the one object. It is the definition of it, written in the starter's vocabulary. Identity 1 holds by definition, and we keep it as the anchor against which the other two are measured.

## Identity 2: Route C with a flow is the same push-forward

Chapter 8 describes Route C as keeping JEPA as the map and training a *separate* conditional generator over it, a learned way of turning noise into data that is steered by $c$. The words "turning noise into data" are the clue. A map that carries a base distribution onto a target distribution is called a **transport**. A conditional transport built as a flow is a map $\Phi_c$, and the model it defines is $(\Phi_c)_* \mathcal{N}(0, I)$, the object of Identity 1 once more.

The choice between diffusion and flow does not change the *kind* of object. It changes only the family of paths the transport follows:

- **Diffusion**, described in chapter 8 in the sections *The way out* and *The way back*, learns a reverse process with many steps and a winding path. Its sampler adds fresh noise at every step, so it is not itself a fixed map $\Phi_c$. But, as chapter 8 notes in its section *What about probabilities?*, the same model can be run as a smooth, deterministic journey with the same distribution at every time. That journey *is* a transport map, so even diffusion's generative distribution is a push-forward of the base.
- **Rectified flow**, from [chapter 2](02-the-latent-prior.md) and [chapter 9](09-conditional-flow-prior.md), is a deterministic map $\Phi_c$ from the start. It is trained on straight lines from noise to data. The learned paths are not straight themselves, since the field averages many lines that cross, but they bend only gently, which is why a few dozen steps are enough.

Take the flow member of this family, give it the slot for the condition, and you have the *same field* $v_\eta(z, t, c)$ and the *same* $\Phi_c$ as in Identity 1. "Route C with a flow" and "the completed starter" are two names for one construction: a conditioned transport over the JEPA map. The one difference between diffusion and flow is a choice of path family, and it leaves the kind of object, a conditioned push-forward, unchanged.

## Identity 3: the top of Route B's ladder is the same push-forward

This identity needs the most care, because Route B looks the most different. It has a prior, a posterior and a Kullback–Leibler term, and none of these appear above. The bridge is the **reparameterization map**, the step that turns noise into a sample.

Chapter 7, in its section *Two inputs, one distribution*, lets the predictor $g_\phi$ return a center $\mu_\pi$ and a spread $\sigma_\pi$ for each coordinate, and samples the outcome latent by transforming noise:

$$
\hat z = \mu_\pi + \sigma_\pi \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I),
$$

where $\odot$ multiplies coordinate by coordinate. Read the right-hand side as a *map* applied to noise: $\hat z = T_\phi(\varepsilon; c)$ with $c = (z_b, z_p)$, where in the Gaussian case $T_\phi$ is the affine map $\varepsilon \mapsto \mu_\pi + \sigma_\pi \odot \varepsilon$. Chapter 7, in its section *One peak is not enough*, makes the decisive observation: this affine map is a flow with a single step, and the ladder of richer distributions is the move of letting $T_\phi$ become richer. The rungs are a Gaussian with full covariance, which is affine but tilted, a mixture, which uses several maps, and, at the **top rung**, a *flow*: a map built from many small steps that follow a velocity field.

At that top rung, $T_\phi(\cdot; c)$ is no longer affine. It is a velocity field followed from time zero to time one, which is exactly a flow map $\Phi_c$. So the distribution Route B samples at the top of its ladder is

$$
(T_\phi)_* \mathcal{N}(0, I) = (\Phi_c)_* \mathcal{N}(0, I) = p_\eta(z \mid c).
$$

The same object once more. Route B reaches it by asking how expressive the sampler of its distribution can be, and answering that it can be a flow. The sampler that answer produces is the sampler of Identities 1 and 2.

One point remains, because Route B has *two* distributions. In chapter 7 the predictor returns the **prior** $\pi(z \mid c)$, and this is the distribution sampled at generation. A second network, which also reads the real outcome $x_{\mathrm{out}}$, returns the **posterior** $q_\phi(z \mid c, x_{\mathrm{out}})$, and it serves only during training. The two are tied by the term $\mathrm{KL}(q_\phi \Vert \pi)$, as chapter 7 explains in its section *Learning the right spread*. The ladder of shapes is therefore climbed by the prior, the distribution the predictor returns and generation samples. That is why chapter 9 can call one model both the top of Route B and the conditional flow *prior*: at the top of the ladder, the prior one samples is the flow. How well that prior matches the real spread of outcomes depends on the training, through the posterior and the KL term, and the next section takes this up, because it is where the equivalence stops being exact.

## Where the equivalence is exact, and where it is only a limit

We can now state the precise version of the claim. It has two clauses, which the informal version runs together.

**Exact, as generative objects.** Identities 1, 2 and 3 all sample $(\Phi_c)_* \mathcal{N}(0, I)$ for a conditioned velocity field $v_\eta(z, t, c)$. Given the *same* trained field and the *same* base, the three produce samples with **identical distributions**. This is an identity of distributions, not an analogy. The architecture is shared all the way to the integration.

**A limit, as training objectives.** What differs is *how each description fits* $v_\eta$, and therefore *which* field each lands on in practice, with finite data and finite training:

- **Identities 1 and 2** fit the field by **conditional flow matching**. They regress $v_\eta(z_t, t, c)$ onto the velocity of the straight line, $u_t = z_1 - z_0$, at the point $z_t = (1-t) z_0 + t z_1$, over pairs $(z_1, c)$ of a real outcome latent and its condition, as in chapter 9's section *One more input*. At the optimum this field carries the base onto the *true conditional distribution of outcome latents*, written $p(z_1 \mid c)$: the distribution of the encoded real outcomes for a given condition.
- **Identity 3** fits the field inside a **variational objective**. It has a term that pulls the predicted center toward the encoded real outcome, $\mathcal{L}_{\mathrm{predict}}$, a Kullback–Leibler term that ties the prior to the posterior, and a decoding term, $\mathcal{L}_{\mathrm{decode}}$, as in the loss of chapter 7's section *Learning the right spread*. At its optimum, with an exact posterior, the KL term driven to zero and the prior fitted to the encoded outcomes, the prior it samples is *also* $p(z_1 \mid c)$.

So all three are **estimators of the same target**, $p(z_1 \mid c)$. They are realized by the same architecture and differ only in the way they get there. At the ideal optimum they coincide. In practice the regression route, conditional flow matching, and the variational route, a lower bound with a KL term, can land on *different* fields: different estimators of the same quantity. They also fail in different ways. Conditional flow matching has no balance between two networks to get wrong. The variational route depends on the weight $\lambda_{\mathrm{kl}}$ of its KL term: with too much weight, the posterior stops telling outcomes apart, and with too little, prior and posterior drift apart, as chapter 7 describes.

```mermaid
flowchart TD
    subgraph routes["three training stories"]
      CFM["Identities 1 and 2:<br/>conditional flow matching<br/>(regression on velocities)"]
      VAR["Identity 3:<br/>variational objective<br/>(posterior, KL and decoder)"]
    end
    CFM -->|"fits"| FIELD["one conditioned field<br/>v_η(z, t, c)"]
    VAR -->|"fits, in the limit"| FIELD
    FIELD -->|"flow map at time one, Φ_c"| PUSH["one push-forward:<br/>Φ_c carries N(0, I) to p(z given c)"]
    PUSH -->|"at the optimum"| TARGET["the true conditional<br/>p(z₁ given c)"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class FIELD,PUSH accent;
    class CFM,VAR,TARGET io;
```

The same picture explains the question [chapter 13](13-choosing-a-route.md) asks, in its section *Route A or Route B?*, to tell the routes apart: during training, does some network get to see the true outcome? Route B answers yes with its posterior, which reads the outcome and passes what it learns to the prior through the KL term. The flow answers in its own way. No network takes the outcome as an extra input, but every training pair contains a real outcome latent $z_1$, and the regression target is built from it. So the spread of the flow is fitted to the spread of real outcomes by construction, which is the benefit of Route B, without a second network and without a KL weight to balance. This is a statement about the objective, the clause in which the three descriptions stop being identical.

## What the precise version buys

Because the generative *object* is shared, one implementation serves all three descriptions: a conditioned velocity field, followed from noise to the map. And because the descriptions differ only in how that field is fitted, two choices can be made *independently*. The **path family**, flow or diffusion, can be chosen by cost and by the shape of the data. The **training story**, regression or a variational bound, can be chosen by what is easiest to train well and by chapter 13's question about how the spread is fitted. Neither choice changes what is ultimately being modeled. That freedom is the practical content of the statement that the routes were two descriptions of the same idea.

---

*Back to [Part 9, the conditional flow prior](09-conditional-flow-prior.md). Background: [Part 7, Route B](07-route-b-variational-and-beyond-gaussian.md) and [Part 8, Route C](08-route-c-conditioned-diffusion.md). The question that tells the routes apart: [Part 13, choosing a route](13-choosing-a-route.md). Symbols: the [notation reference](notation.md).*
