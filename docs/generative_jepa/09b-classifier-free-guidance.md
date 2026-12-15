# Part 9b — Classifier-free guidance: a volume knob for the condition

*A companion to [chapter 9](09-conditional-flow-prior.md). The conditional flow of that chapter generates a point on the map for a given condition. This page adds a dial that sets how strongly the flow follows its condition, and the dial can be turned at sampling time without retraining. It is called classifier-free guidance, and it is the reason two flags, `--p-drop` and `--guidance`, appear in the perturbation-response code.*

The page builds guidance from a picture up to a derivation. It starts with guidance as arithmetic on two arrows, shows where that arithmetic comes from in Bayes' rule, explains how a single network is trained to supply both arrows, and ends with what the dial is expected to do to a generated population of cells and how one would measure it. The symbols follow the [notation reference](notation.md), and the flow-matching mechanics are those of [chapter 2](02-the-latent-prior.md) and [chapter 9](09-conditional-flow-prior.md).

---

## A conditional model that still hedges

Picture the pipeline of chapter 9 at work. There is a JEPA encoder $f_\theta$, a trained conditional velocity field $v_\eta(z, t, c)$ whose network parameters are $\eta$, and a count decoder. In the velocity field, $z$ is a point on the map, $t \in [0, 1]$ is the flow time, which runs from noise at $t = 0$ to data at $t = 1$, and $c$ is the condition. We pick a perturbation, say switching on the transcription factor KLF1. We build its condition $c = (z_b, z_p)$ from the embedding $z_b$ of an untouched control cell and the perturbation embedding $z_p$, generate a few hundred cells, decode them, and compare their average change from control with the measured change. The generated cells move in KLF1's direction, but by less than the measured cells do. The model responded to the perturbation, and it hedged. The cell experiments of [chapter 11](11-application-computational-biology.md) show this pattern: in its first figure, the generated cells of a held-out pair move in the same direction as the measured ones, usually by less.

Why would a correctly trained conditional generator hedge? There are two reasons, and they compound.

1. **A squared error is learned as an average.** The conditional flow is trained with a squared error: it predicts the velocity $u_t = z_1 - z_0$ of a straight line from a noise point $z_0$ to a data point $z_1$, as in the section "One more input" of chapter 9. A squared error is minimized by an average. With unlimited data and a large enough network, that average is exactly the field that carries noise onto the right distribution, as chapter 2 explains in "Where the arrows come from". A perturbation screen is far from that limit, since each perturbation may have only a few hundred cells. With so few examples per condition and a network of limited size, the safest prediction drifts toward the pooled distribution $p(z)$ of all cells, where most of the probability mass sits. The condition's distinctive push is real, but it is learned only faintly.

2. **One may want to trade variety for fidelity on purpose.** Even with a perfectly trained model, at generation time we may care less about capturing every cell of the responding population and more about the question "what does this perturbation do, distinctively?" That is a deliberate re-weighting, and we would like to control it at sampling time with a dial rather than with a new training run.

So we want a single number $s$ with a clear meaning. At $s = 1$ the model generates from $p(z \mid c)$ as it was trained. Above $1$ it leans harder into the condition, sharpening the response at the cost of some variety. Classifier-free guidance is that number, and the rest of this page builds it from the ground up.

---

## Guidance as arithmetic on arrows

Before any probability theory, here is the whole idea as a picture, on the map where the flow lives.

Freeze the clock at some point of the generation: you are at position $z$ at flow time $t$, deciding which way to step. Two velocity fields could tell you where to go.

- $v_\eta(z, t, \varnothing)$ is the **unconditional** arrow. The symbol $\varnothing$, read "null", means that no condition is given. This arrow points the way the pooled cloud of all cells flows, whatever perturbation they received. It is the direction of "just make some plausible cell".
- $v_\eta(z, t, c)$ is the **conditional** arrow, with $c$ the KLF1 condition. It points the way the cloud of cells responding to KLF1 flows.

The difference between them,

$$
\Delta v = v_\eta(z, t, c) - v_\eta(z, t, \varnothing),
$$

is the part of the motion that exists because of the condition. Take away what all cells have in common, and what remains is the push specific to the perturbation. The quantity $\Delta v$ is a vector on the map: the conditional arrow minus the unconditional arrow, which says how the perturbation bends the flow relative to no perturbation.

Guidance takes not one $\Delta v$ of push from the perturbation, but $s$ of them. The **guided velocity** is

$$
\tilde v_s(z, t, c) = v_\eta(z, t, \varnothing) + s \big[ v_\eta(z, t, c) - v_\eta(z, t, \varnothing) \big] = v_\eta(z, t, \varnothing) + s \Delta v .
$$

Here $\tilde v_s$ is the guided arrow we will actually follow, $s \ge 0$ is the **guidance scale**, the dial, and the bracket is $\Delta v$, the push specific to the perturbation. Start at the unconditional arrow, then add $s$ copies of that push.

Three settings tell the story:

- $s = 0$: $\tilde v_0 = v_\eta(z, t, \varnothing)$. The perturbation is ignored entirely and the model generates a generic cell.
- $s = 1$: $\tilde v_1 = v_\eta(z, t, \varnothing) + \Delta v = v_\eta(z, t, c)$, exactly the plain conditional. Nothing is amplified.
- $s > 1$: the arrow **extrapolates past** the conditional, stepping further in the direction of the perturbation than the model, on its own, would.

Here is the geometry. The guided arrow lands on the conditional one when $s = 1$, and reaches one more $\Delta v$ beyond it for each unit of extra guidance.

<svg viewBox="0 0 460 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Vector diagram of classifier-free guidance as arrow arithmetic">
  <defs>
    <marker id="ah-gray" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 Z" fill="#94a3b8"/></marker>
    <marker id="ah-indigo" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 Z" fill="#6366f1"/></marker>
    <marker id="ah-amber" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 Z" fill="#f59e0b"/></marker>
    <marker id="ah-dash" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 Z" fill="#475569"/></marker>
  </defs>
  <!-- base point -->
  <circle cx="80" cy="260" r="4" fill="#0f172a"/>
  <text x="60" y="278" font-family="ui-sans-serif, system-ui" font-size="13" fill="#0f172a">z (position at time t)</text>
  <!-- unconditional arrow -->
  <line x1="80" y1="260" x2="240" y2="200" stroke="#94a3b8" stroke-width="2.5" marker-end="url(#ah-gray)"/>
  <text x="150" y="245" font-family="ui-sans-serif, system-ui" font-size="13" fill="#64748b">v(z,t,∅)  uncond</text>
  <!-- conditional arrow -->
  <line x1="80" y1="260" x2="300" y2="130" stroke="#6366f1" stroke-width="2.5" marker-end="url(#ah-indigo)"/>
  <text x="238" y="150" font-family="ui-sans-serif, system-ui" font-size="13" fill="#6366f1">v(z,t,c)  cond  (s=1)</text>
  <!-- delta v #1 : uncond tip -> cond tip -->
  <line x1="240" y1="200" x2="300" y2="130" stroke="#475569" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#ah-dash)"/>
  <text x="300" y="196" font-family="ui-sans-serif, system-ui" font-size="12" fill="#475569">Δv</text>
  <!-- delta v #2 : cond tip -> guided tip (s=2) -->
  <line x1="300" y1="130" x2="360" y2="60" stroke="#475569" stroke-width="2" stroke-dasharray="5 4" marker-end="url(#ah-dash)"/>
  <text x="360" y="118" font-family="ui-sans-serif, system-ui" font-size="12" fill="#475569">Δv</text>
  <!-- guided arrow s=2 -->
  <line x1="80" y1="260" x2="360" y2="60" stroke="#f59e0b" stroke-width="2.5" marker-end="url(#ah-amber)"/>
  <text x="300" y="52" font-family="ui-sans-serif, system-ui" font-size="13" fill="#d97706">guided  (s=2)</text>
</svg>

The unconditional arrow, in gray, and the conditional arrow, in indigo, share a tail. The gap between their tips is $\Delta v$, drawn dashed. Guidance with $s = 2$, in amber, starts from the unconditional tip and lays down two copies of $\Delta v$, landing beyond the conditional arrow. That overshoot is the amplification: the flow now pushes into regions that look more distinctively like a KLF1 response than the training data alone would suggest.

That is the entire mechanism. The sections below explain why it is legitimate, why it needs a special step during training, and what it costs.

---

## The ancestor: classifier guidance and a Bayes identity

Guidance did not begin free of classifiers. It began with an actual classifier, and the classifier-free version is best understood as a clever way to remove it. So we meet the ancestor first, and it takes one line of Bayes' rule.

We need one tool, the **score**. The score of a distribution $p$ at a point $z$ is the gradient

$$
\nabla_z \log p(z),
$$

where $\nabla_z$ is the vector of partial derivatives with respect to the coordinates of $z$, one per dimension of the map, and $\log p(z)$ is the logarithm of the density. The score points in the direction in which $\log p$ increases fastest at $z$, which is uphill in probability. Nudge $z$ a little along the score and it becomes more typical of $p$. Score-based generative models, diffusion and, by close analogy, flows, work by repeatedly stepping along an estimate of the score.

Now the one line. Bayes' rule relates the conditional density $p(z \mid c)$ to the unconditional density $p(z)$ and a classifier $p(c \mid z)$, the probability that a point $z$ belongs to condition $c$:

$$
p(z \mid c) = \frac{p(c \mid z) p(z)}{p(c)}.
$$

Take the logarithm, which turns products into sums, and then the gradient $\nabla_z$. The term $\log p(c)$ does not depend on $z$, so its gradient vanishes:

$$
\underbrace{\nabla_z \log p(z \mid c)}_{\text{conditional score}} = \underbrace{\nabla_z \log p(z)}_{\text{unconditional score}} + \underbrace{\nabla_z \log p(c \mid z)}_{\text{classifier gradient}}.
$$

In words: the direction toward a more probable cell given the perturbation equals the direction toward a more probable cell in general, plus the direction that makes a classifier more confident that the cell is a response to this perturbation. The last term is a signpost pointing toward "more like a KLF1 response".

**Classifier guidance** uses this by scaling the signpost. Instead of adding one classifier gradient, it adds $\gamma$ of them, with a weight $\gamma \ge 1$:

$$
\mathrm{score}_\gamma(z) = \nabla_z \log p(z) + \gamma \nabla_z \log p(c \mid z).
$$

With $\gamma > 1$ the sampler steers harder toward the class than the plain conditional would. It works, but it carries a cost: a separate classifier $p(c \mid z)$ has to be trained, and not on clean examples but on the noisy intermediate points that the generator passes through at every time $t$. That is an extra model, extra training, and a frequent source of fragility in practice. This is the piece that classifier-free guidance removes.

---

## Removing the classifier

The insight of Ho and Salimans (2022) is that the classifier was never needed as a separate object, because the same Bayes identity that introduced it can be rearranged to express it through quantities we already have. Solve the identity of the previous section for the classifier gradient:

$$
\nabla_z \log p(c \mid z) = \underbrace{\nabla_z \log p(z \mid c)}_{\text{conditional score}} - \underbrace{\nabla_z \log p(z)}_{\text{unconditional score}}.
$$

In words, the classifier's signpost is the conditional score minus the unconditional score. There is no need to train $p(c \mid z)$ at all. Its gradient can be manufactured by subtracting the unconditional score from the conditional score, and both of these come from a generative model, not from a classifier.

Substitute this back into the formula for classifier guidance and collect terms. We rename the weight $\gamma$ to $s$ to match the code:

$$
\begin{aligned}
\mathrm{score}_s(z)
&= \nabla_z \log p(z) + s \big[\nabla_z \log p(z \mid c) - \nabla_z \log p(z)\big] \\[4pt]
&= (1 - s) \nabla_z \log p(z) + s \nabla_z \log p(z \mid c).
\end{aligned}
$$

The final line can be read in two ways, and both are worth holding.

- **As an interpolation or extrapolation** between the unconditional and the conditional score, with weights $(1 - s)$ and $s$. At $s = 0$ it is the pure unconditional score, at $s = 1$ the pure conditional score, and at $s > 1$ it extrapolates past the conditional score, away from the unconditional one.
- **As the conditional score plus an extra push.** Rearranged, $\mathrm{score}_s = \nabla_z \log p(z \mid c) + (s - 1)\big[\nabla_z \log p(z \mid c) - \nabla_z \log p(z)\big]$, which is the plain conditional score plus $(s - 1)$ extra copies of the direction specific to the condition. This is the picture of arrows from earlier on this page, now derived rather than asserted.

No classifier appears anywhere. All that is needed is one model that can produce both the conditional and the unconditional score. How one model does both is the subject of the section on condition dropout below.

---

## From scores to velocities: guidance in a flow

The flow prior is built on **velocity fields**, not on scores. The network $v_\eta(z, t, c)$ predicts how fast a particle at position $z$ and time $t$, under condition $c$, should move. So we need guidance stated for velocities.

The structure carries over directly. In a flow, the velocity field plays the role that the score plays in diffusion: it is the learned vector field one follows to turn noise into data. The guidance combination transfers unchanged. Replace each score by the corresponding velocity and keep the same weights:

$$
\boxed{ \tilde v_s(z, t, c) = v_\eta(z, t, \varnothing) + s \big[ v_\eta(z, t, c) - v_\eta(z, t, \varnothing) \big] }
$$

or equivalently $\tilde v_s = (1 - s) v_\eta(z, t, \varnothing) + s v_\eta(z, t, c)$. This is the arithmetic on arrows from the start of the page, and that is the point: the picture we began with is the classifier-free guidance formula, now with a derivation behind it. Once more, $\tilde v_s$ is the guided velocity we follow, $v_\eta(z, t, \varnothing)$ is the unconditional velocity under the null condition, $v_\eta(z, t, c)$ is the conditional velocity, and $s$ is the guidance scale.

To generate, we follow the guided field instead of the plain conditional one. The only change to the sampler of chapter 9 is which velocity is asked for at each step:

$$
\frac{dz}{dt} = \tilde v_s(z, t, c), \qquad z(0) \sim \mathcal N(0, I), \qquad z^\ast = z(1).
$$

Here $\mathcal N(0, I)$ is the standard Gaussian and $z^\ast$ is the generated point.

**How exact is the transfer?** For the flows of chapter 2, which start from Gaussian noise and are trained on straight lines $z_t = (1 - t) z_0 + t z_1$, it is exact, and a short calculation shows why. The trained velocity at a place is the average of $z_1 - z_0$ over all training lines that pass through it, $v(z, t) = \mathbb{E}[z_1 - z_0 \mid z_t = z]$, where $\mathbb{E}[\cdot \mid z_t = z]$ averages over the lines that are at $z$ at time $t$. Write $p_t$ for the distribution of all travelers at time $t$. Because $z_t$ is a data point shrunk by $t$ and blurred with Gaussian noise of size $1 - t$, a standard identity for Gaussian blur, known as Tweedie's formula, ties the average starting noise to the score of $p_t$: $\mathbb{E}[z_0 \mid z_t = z] = -(1 - t) \nabla_z \log p_t(z)$. Since $z = t \mathbb{E}[z_1 \mid z_t = z] + (1 - t) \mathbb{E}[z_0 \mid z_t = z]$, these two facts give

$$
v(z, t) = \frac{z + (1 - t) \nabla_z \log p_t(z)}{t}, \qquad 0 < t \le 1 .
$$

The same holds with a condition, for $v_\eta(z, t, c)$ and the conditional score $\nabla_z \log p_t(z \mid c)$, with the same coefficients. Because the guidance weights $(1 - s)$ and $s$ add up to one, the guided velocity is exactly the velocity that belongs to the guided score, at every time $t$.

What the guided score describes is a tilted distribution at each time, proportional to $p_t(z \mid c)^s p_t(z)^{1-s}$. It sharpens the conditional toward what is distinctive about $c$. The tilted distributions at different times are not exactly blurred versions of one tilted distribution of data, so the points that arrive at $t = 1$ follow $p(z \mid c)^s p(z)^{1-s}$ only approximately. The same is true for diffusion. The sharpening is therefore a faithful mental model of what guidance does, and the exact distribution it reaches is known, like every distribution of a flow, through its samples, as chapter 9 notes in "Why a flow". Nothing here needs the paths to be straight: each training line is straight, but the learned field bends gently, as chapter 2 shows, and the identity above holds all the same.

One arrangement falls outside this argument. When the flow starts not from noise but at a real untouched cell, as in the paragraph "Where to start the flow" of chapter 9 and in the perturbation pipeline, the starting distribution is not Gaussian and the link between velocity and score above does not hold. Guidance is then the same arithmetic on arrows, without this probabilistic reading.

---

## One network, two jobs: condition dropout

The guidance formula needs two outputs from the same weights $\eta$: the conditional velocity $v_\eta(z, t, c)$ and the unconditional velocity $v_\eta(z, t, \varnothing)$. But the network was built to take a condition. How does it produce an output with no condition?

The answer is the training step that makes the method free of classifiers: **condition dropout**. During training, for each example and with some probability $p_{\mathrm{drop}}$, we hide the condition by replacing $c$ with a fixed **null token** $\varnothing$ and ask the network to predict the velocity anyway. The rest of the time it sees the real $c$. So the same weights are trained on a mixture of two tasks:

- most of the time, with probability $1 - p_{\mathrm{drop}}$, "given the perturbation, predict the velocity", which teaches $v_\eta(z, t, c)$;
- some of the time, with probability $p_{\mathrm{drop}}$, "given nothing, predict the velocity", which teaches $v_\eta(z, t, \varnothing)$, the flow of the pooled distribution of all cells.

One model plays two roles, and the only thing that separates them is whether the condition slot holds $c$ or $\varnothing$. That is the economy of classifier-free guidance: no second network and no classifier, only a coin flip during training.

```mermaid
flowchart LR
    Z["data latent z₁ + condition c"] --> COIN{"Bernoulli(p_drop)"}
    COIN -->|"keep c  (1 − p_drop)"| VC["v_η(z, t, c)<br/>conditional job"]
    COIN -->|"drop → ∅  (p_drop)"| VU["v_η(z, t, ∅)<br/>unconditional job"]
    VC --> ETA["shared weights η"]
    VU --> ETA
    ETA -->|"one flow-matching loss"| L["ℒ_CFM"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ETA,L accent;
    class Z,VC,VU,COIN io;
```

This is where the `--p-drop` flag lives. In `04_train_cond_flow.py` the loss is called as

```python
loss = cfm_loss(flow, z1, c=c, p_drop=args.p_drop)   # default p_drop = 0.1
```

so on about 10% of examples the condition is nulled, which teaches the shared weights the unconditional job alongside the conditional one. Here is a reference implementation, matching the `VelocityMLP(z, t, c)` interface of the project and typed for clarity:

```python
import torch
from torch import Tensor

def cfm_loss(
    flow: torch.nn.Module,      # v_η : (z, t, c) -> velocity, the VelocityMLP
    z1: Tensor,                 # (B, D) real data latents (frozen JEPA latents)
    c: Tensor,                  # (B, C) encoded condition (output of ConditionEncoder)
    p_drop: float = 0.1,        # probability of nulling the condition per example
    c_null: Tensor | None = None,  # (C,) the null token ∅; learned param or zeros
) -> Tensor:
    """Conditional flow-matching loss with classifier-free condition dropout.

    Trains one velocity field to serve as BOTH v_η(z,t,c) and v_η(z,t,∅),
    by randomly replacing the condition with a null token during training.
    """
    B, D = z1.shape
    device = z1.device

    # 1. Straight-line interpolant between noise z0 and data z1 (chapter 2).
    z0 = torch.randn_like(z1)                        # z0 ~ N(0, I)
    t = torch.rand(B, 1, device=device)             # t ~ Uniform[0,1], per example
    zt = (1.0 - t) * z0 + t * z1                     # position on the line at time t
    u_t = z1 - z0                                    # constant target velocity

    # 2. Classifier-free dropout: null the condition on a Bernoulli(p_drop) mask.
    if c_null is None:
        c_null = torch.zeros_like(c[0])             # simplest null: the zero vector
    drop = (torch.rand(B, device=device) < p_drop)  # (B,) True where we null
    c_in = torch.where(drop.unsqueeze(1), c_null.expand_as(c), c)

    # 3. One mean-squared regression, the same objective as chapter 9.
    v_pred = flow(zt, t, c_in)                       # v_η(z_t, t, c_in)
    return ((v_pred - u_t) ** 2).mean()
```

Two design details matter for what "unconditional" will mean later on this page.

- **What the null token is.** The reference above uses the zero vector for clarity. The project's code uses the safer, standard choice, a learned null embedding: `VelocityMLP.null_cond`, a trainable parameter initialized to zeros, which the network sees whenever the condition is dropped. A learned token is preferable because a fixed zero may coincide with a meaningful region of the space of conditions. Because the null token lives on the model, the project's `ssllab.generative.flow.cfm_loss(model, z1, c, p_drop, z0)` reads it from `model.null_cond` instead of taking a `c_null` argument as the version above does. Its optional argument `z0` sets the starting points of the lines, which is how the flow is made to start at untouched cells instead of noise.
- **Where the drop happens.** Here we null the condition vector `c` after it has been encoded. An alternative nulls it further upstream, inside the condition encoder, which makes it possible to drop only part of the condition. That choice is the subject of the section on which part of the condition to drop, below.

---

## The sampling dial: `--guidance`

Training gave the network its two roles, and sampling uses them. At generation we follow the guided velocity derived above, and the guidance scale $s$ is the `--guidance` flag, whose default `1.0` is the plain conditional, with nothing amplified:

```python
@torch.no_grad()
def guided_velocity(
    flow: torch.nn.Module,
    z: Tensor, t: Tensor,       # current position and time
    c: Tensor, c_null: Tensor,  # real condition and null token
    guidance: float,            # s: 1.0 = plain conditional, >1 amplifies
) -> Tensor:
    """Guided velocity  ṽ_s = v(z,t,∅) + s·[v(z,t,c) − v(z,t,∅)]."""
    v_c = flow(z, t, c)
    if guidance == 1.0:
        return v_c              # fast path: no need for the extra forward pass
    v_u = flow(z, t, c_null)
    return v_u + guidance * (v_c - v_u)


@torch.no_grad()
def sample_perturbed_latents(
    flow: torch.nn.Module,
    c: Tensor,                  # (N, C) condition, one per cell to generate
    c_null: Tensor,             # (C,) the null token
    n: int, guidance: float, steps: int,
    device: str, generator: torch.Generator,
) -> Tensor:
    """Integrate the guided flow from noise to perturbed-cell latents (Euler)."""
    D = flow.data_dim
    z = torch.randn(n, D, device=device, generator=generator)  # z(0) ~ N(0, I)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n, 1), i * dt, device=device)
        v = guided_velocity(flow, z, t, c, c_null, guidance)
        z = z + dt * v                                         # Euler step
    return z                                                    # z* ~ sharpened p(z|c)
```

This has the shape of the project's `sample_perturbed_latents(bundle, pert_id, n, guidance, steps, ...)` in `src/ssllab/generative/perturb.py`, which `05_sample_perturbed.py` calls. There the guided step itself is taken by `euler_sample` in `src/ssllab/generative/flow.py`, which can also start from untouched cells instead of noise. Note the small point of efficiency. At $s = 1$ the unconditional forward pass can be skipped entirely, as in the fast path above. At $s \ne 1$ each integration step costs two network evaluations instead of one, the standard price of guidance.

> **A unit test from the identities.** Two properties should hold to machine precision: `guided_velocity(..., guidance=1.0) == flow(z, t, c)`, because guidance 1 is the plain conditional, and `guided_velocity(..., guidance=0.0) == flow(z, t, c_null)`, because guidance 0 is the unconditional. If either fails, the sign or the interpolation weights are wrong.

---

## What guidance does to a population

The picture of arrows shows guidance at one point. Look at the whole generated population and a simpler description appears: guidance sharpens the conditional distribution.

At $s = 1$ we sample $p(z \mid c)$ as trained: the full population of responding cells, with its real spread. As $s$ rises above $1$, sampling concentrates on the regions that are distinctive for this condition, where $p(z \mid c)$ is high and the pooled $p(z)$ is low. What all cells share, the mass that both distributions have in common, is suppressed, and the signature of the perturbation is exaggerated. The center of the population moves further from control, and its spread narrows.

<svg viewBox="0 0 460 240" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Guidance sharpens and shifts the conditional distribution">
  <defs>
    <marker id="ah2" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L8,3 L0,6 Z" fill="#d97706"/></marker>
  </defs>
  <!-- axis -->
  <line x1="60" y1="200" x2="410" y2="200" stroke="#94a3b8" stroke-width="1.5"/>
  <text x="300" y="222" font-family="ui-sans-serif, system-ui" font-size="12" fill="#64748b">a latent coordinate (e.g. a KLF1-response axis)</text>
  <!-- unconditional: wide, low, left -->
  <path d="M90 200 C 160 200 160 130 230 130 C 300 130 300 200 370 200" fill="none" stroke="#94a3b8" stroke-width="2.5"/>
  <text x="96" y="150" font-family="ui-sans-serif, system-ui" font-size="12" fill="#64748b">p(z)  pooled</text>
  <!-- conditional s=1: medium, shifted right -->
  <path d="M206 200 C 248 200 248 92 290 92 C 332 92 332 200 374 200" fill="none" stroke="#6366f1" stroke-width="2.5"/>
  <text x="250" y="86" font-family="ui-sans-serif, system-ui" font-size="12" fill="#6366f1">p(z|c)  s=1</text>
  <!-- guided s>1: narrow, taller, further right -->
  <path d="M270 200 C 298 200 298 66 326 66 C 354 66 354 200 382 200" fill="none" stroke="#f59e0b" stroke-width="2.5"/>
  <text x="336" y="60" font-family="ui-sans-serif, system-ui" font-size="12" fill="#d97706">s&gt;1  sharpened</text>
  <!-- push arrow -->
  <line x1="292" y1="112" x2="322" y2="86" stroke="#d97706" stroke-width="1.8" marker-end="url(#ah2)"/>
</svg>

From left to right: the pooled distribution $p(z)$, in gray, broad and centered near the average cell; the conditional $p(z \mid c)$, in indigo, shifted toward the KLF1 response; and the guided distribution for $s > 1$, in amber, narrower, taller and pushed further from the pool. Guidance buys strength and distinctiveness of the effect, and it pays in variety.

This is the classic trade of guidance, and it costs something in either direction:

| turning $s$ **up** | turning $s$ **down, toward 1** |
|---|---|
| a stronger, more distinct effect of the perturbation | a fuller, more faithful spread of the population |
| better *precision* toward the condition | better *recall*, more variety |
| risk of over-sharpening: artifacts, collapsed variance, biologically implausible extremes | risk of hedging: timid, smeared effects, as described at the top of this page |

There is a best setting, and it has to be found by measurement. That is why `--guidance` is a setting to sweep at evaluation rather than a fixed constant, as the section on cells below describes.

---

## Where guidance sits, and which part of the condition to drop

Where does all of this sit relative to the JEPA encoder? Cleanly downstream of it. Chapter 9 describes, in "How much should the map know about the question?", a scale of arrangements, and the conditional flow sits at the end where the condition enters downstream only. The encoder describes cells and never sees the perturbation. It produces the baseline embedding $z_b$, and all conditioning, and therefore all of guidance, lives in the flow's velocity field $v_\eta(z, t, c)$. Guidance does not touch JEPA at all: it is an operation on the flow's two velocity outputs, computed on the encoder's points. Turning `--guidance` up does not re-run, retrain or change the encoder. That modularity is what keeping the condition downstream buys.

There is, however, one real design decision that the two-part condition forces. The condition is a pair, $c = (z_b, z_p)$: the baseline embedding $z_b$ from the JEPA encoder and the perturbation embedding $z_p$. When we drop the condition to $\varnothing$, which part do we drop?

**Option A: drop the whole condition, $c \to \varnothing$.** The unconditional model becomes the fully pooled $p(z)$, with both the baseline and the perturbation forgotten. Guidance then amplifies the distance from the average cell of the whole dataset. The extra push includes a component that says "be less like the population average", which has nothing to do with this perturbation in particular.

**Option B: drop only the perturbation, $z_p \to \varnothing$, and keep $z_b$.** The unconditional model becomes $p(z \mid z_b)$: where cells go from this baseline when the model is not told which perturbation was applied, averaged over the perturbations seen in training. Guidance then amplifies the push relative to that reference, $\Delta v = v_\eta(z, t, (z_b, z_p)) - v_\eta(z, t, (z_b, \varnothing))$, which isolates what distinguishes this perturbation, starting from this baseline, and removes the component common to all cells that Option A leaves in.

For perturbation biology, Option B is usually the more meaningful target. The aim is to sharpen the effect of the perturbation, not the generic difference from an average cell. It answers "make the change specific to KLF1 larger", holding the baseline fixed, and that is the quantity a perturbation screen cares about. Its reference is the average over perturbations, not the response to no perturbation. A reference that means "no perturbation" would use the control condition in place of the null token, a variant this page does not develop further.

```mermaid
flowchart TD
    C["condition c = (z_b, z_p)"] --> A["Option A<br/>drop all → ∅"]
    C --> B["Option B<br/>drop only z_p, keep z_b"]
    A --> AU["uncond = p(z)<br/>pooled over all cells"]
    B --> BU["uncond = p(z | z_b)<br/>this baseline,<br/>perturbation unspecified"]
    AU --> AG["guidance amplifies:<br/>distance from the AVERAGE cell"]
    BU --> BG["guidance amplifies:<br/>the PERTURBATION-SPECIFIC push"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class BG accent;
    class C,A,B,AU,BU,AG io;
```

Which option the code implements depends on where the flow starts, because that decides what the condition vector contains.

- **Starting from noise**, with `--flow-base gaussian`, the default of `04_train_cond_flow.py`. The condition encoder, `ConditionEncoder` or `GeneSetConditionEncoder`, fuses the baseline and the perturbation embedding through a small network into a single condition vector `c`. Downstream there is no separate $z_b$ or $z_p$ part to slice out, and `cfm_loss` nulls the whole `c` to `null_cond`. This is Option A: "unconditional" means the pooled $p(z)$, and guidance amplifies the distance from the average cell.
- **Starting from an untouched cell**, with `--flow-base control`, the arrangement the perturbation pipeline of chapter 11 uses. The baseline is not part of the condition at all. It is the starting point of the flow, $z_0 = z_b$, and the condition is the perturbation embedding alone. Nulling the condition therefore keeps the baseline and drops only the perturbation, which is Option B in effect.

The two options give different meanings to the same `--guidance` number, and therefore different biological readings of a "stronger effect". In the arrangement that starts from noise, Option B can be had by moving the drop inside the condition encoder, replacing the perturbation pathway with a null perturbation while keeping the real $z_b$. That is a small change to `ssllab.generative.condition.ConditionEncoder`.

---

## Guidance in the cell application

Now the biology, where guidance becomes a lever on the scores one reports.

Recall the evaluation in [`06_eval_effect_size.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/06_eval_effect_size.py). For each held-out perturbation it generates a population and reads off the population's mean normalized expression from the count decoder. The function `predicted_expression` turns the decoder's gene shares $\rho$, which add up to one over the modeled genes, into the logarithm of one plus the count per ten thousand molecules, so the result does not depend on how many molecules were counted in a cell. It then computes the predicted change from control on the 20 genes that the perturbation moved most, and correlates it with the measured change. This correlation is the score $\Delta r$ of chapter 11. As chapter 11 explains in "How we score a prediction", $\Delta r$ measures the direction of the change and does not notice if every gene moves by half the right amount. The size of the change is measured by the size-aware error $e_p$: the distance between the predicted and the measured change, divided by the size of the measured change, so that $0$ is perfect and predicting no change at all scores $1$.

The hedging described at the top of this page is mainly a problem of size: generated cells that move the right way by too little. Guidance is the natural tool for it, and this is why `--guidance` runs through both the sampler and the evaluator:

```python
# 06_eval_effect_size.py
p.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance weight")
# ...
def predict(pid, name):
    return predicted_expression(bundle, decoder, pid, args.n,
                                guidance=args.guidance, steps=args.steps, ...)
```

Every result reported in chapter 11 was generated with guidance $1$, that is, without guidance. What guidance does to those scores is therefore a question to measure, and the measurement is a **sweep**: hold everything else fixed, evaluate at $s = 1, 1.5, 2, 3, \dots$, and record all the scores of chapter 11 at each setting. The mechanism suggests what to look for. The size-aware error $e_p$ should fall at first, as the predicted changes lengthen toward the measured ones, and rise again once guidance overshoots. $\Delta r$ measures direction, so it may change less, but it can fall once over-guidance pushes the population into implausible extremes, where artifact genes light up and the decoded counts drift away from anything a real cell shows. The population scores record the price. Coverage and the spread correlation are expected to fall as guidance narrows the population, and the energy distance shows whether the generated cloud as a whole moves toward the real one or away from it. The best $s$, if there is one above $1$, is where the gain in $e_p$ is worth the loss in population quality.

The two flags play different parts.

- `--p-drop`, set at training with default `0.1`, is not a dial to tune for each perturbation. It is the condition that makes guidance possible at all. It must be nonzero and modest, about 0.1 to 0.2, so that the shared weights learn the unconditional job well. When it is too small, the null branch tends to be undertrained and guidance becomes noisy. When it is too large, the conditional job is starved and the model learns the perturbations less well. Set it once, sensibly, and leave it.
- `--guidance`, set at sampling with default `1.0`, is the lever one does sweep. In biological terms it says how far to trust and amplify the model's reading of what this perturbation distinctively does. At `1.0` the result is the model's plain conditional. Above `1.0` the variety of the responding population is traded for a sharper, more distinct effect, and the scores of the sweep say how far is too far.

A better score under guidance is a statement about the average effect on the top genes, not proof that the whole responding population is right. Guidance can improve the mean effect while narrowing the population below its true spread. If the question is the average effect of KLF1, guidance up to the best setting serves it. If the question is the full variety of the KLF1 response, including a possible minority of cells that take a second fate, guidance should be pushed gently, while checking that a population with several modes, which a flow can represent as chapter 9 explains in "Why a flow", is not sharpened down to one. The dial that sharpens an effect can also erase a rare cell state.

---

## Guidance and composition: unseen combinations

Guidance controls how hard the model leans on a condition. It says nothing about which conditions can be formed. For the perturbation task of chapter 11, the conditions that matter most are the ones never seen in training: **unseen combinations of genes**. That capability comes from a different part of the code, one that combines cleanly with guidance, and chapter 9 introduces it in the paragraph "How to write down a perturbation".

The default condition of `04_train_cond_flow.py`, `--cond-type table`, embeds each perturbation through a learned lookup table, a per-perturbation `nn.Embedding`. That works for perturbations seen in training, but the table has no slot for a combination it never saw: there is no entry for $A + B$. The alternative, `--cond-type geneset`, which the pipeline of chapter 11 uses, builds the perturbation embedding from its target genes instead. Write $e(g)$ for a learned vector of gene $g$. Then

$$
z_p(A + B) = e(A) + e(B),
$$

an additive pool over a learned table with one row per gene. The function `build_pert_gene_matrix` turns each perturbation into the set of genes it targets, and `control` targets none, so its $z_p$ is the zero vector. Because the pooling runs over gene slots and never over a slot per perturbation, an unseen combination $A + B$ is assembled from the already trained parts $e(A)$ and $e(B)$. The flow can therefore be conditioned on, and generate, a perturbation it has never observed. A variant called `deepsets` computes $z_p = h_2\big(\sum_g h_1(e(g))\big)$, where $h_1$ and $h_2$ are small networks and the sum runs over the targeted genes. It refines the sum in a way that does not depend on the order of the genes and can capture interactions that a pure sum cannot. The held-out pairs of chapter 11 are scored this way, with `--split combo` in [`06_eval_effect_size.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/06_eval_effect_size.py).

The two levers are independent and can be combined:

- **Composition**, through the gene-set encoder, extends which conditions can be formed, including combinations absent from training.
- **Guidance** controls how hard the model leans on whichever condition was formed.

Point both at the same unseen pair, and the model generates $A + B$ through composition and then sharpens its predicted effect through guidance. That is the workflow a screen wants: predict an unseen intervention, then amplify it. Building a pair from the sum of its genes' vectors also parallels the operators of [chapter 10](10-route-d-world-model-planning.md) and [chapter 12](12-application-digital-phenotyping.md), where the matrix of one step adds up the generators of the actions taken in that step.

On an unseen combination, guidance needs more care than on a seen perturbation. It amplifies the model's extrapolated belief about $A + B$, and that belief rests on the additivity built into $e(A) + e(B)$. Where additivity fails, through genuine epistasis in which $A + B$ does what neither single gene predicts, guidance faithfully sharpens the wrong effect. So a sweep on held-out combinations carries an extra risk: error from extrapolation is compounded by amplification. Sweep more cautiously there, and read the scores of the held-out combinations, not those of perturbations seen in training.

---

## What it costs, and where it points

Guidance has five costs and properties to keep in view.

- **Two forward passes per step** whenever $s \ne 1$: the standard price of guidance at sampling time.
- **A trade between variety and fidelity.** Guidance sharpens the effect and narrows the population. The best setting has to be found by a sweep against the scores of chapter 11.
- **Sensitivity to the number of steps at high $s$.** A strongly guided velocity field bends more, so aggressive guidance may need more integration `steps` to stay stable, and it can still push points off the region where real cells lie, the over-sharpening described in the section on cells.
- **A meaning that depends on the null token.** Dropping all of $c$, which amplifies the distance from the average cell, and dropping only $z_p$, which amplifies the push specific to the perturbation, give different biology. Check which arrangement produced a number before interpreting it.
- **No change to the map.** Guidance lives entirely downstream of the encoder, and the representation is untouched.

Guidance is a correction at sampling time, added to an encoder that never sees the condition. It sits at the downstream end of the scale that chapter 9 lays out in "How much should the map know about the question?". It sharpens what the downstream flow already knows, but it cannot add conditioning that the encoder never learned. At the other end of that scale, conditioning is native to the representation and learned as the encoder's own task. That is the world model of [chapter 10](10-route-d-world-model-planning.md) and of the [Operator World Models](../operator_world_models/index.md) series, where the predictor becomes an operator configured by the action, $f_{\theta(c)}$ in that series' notation. Guidance and native conditioning are not rivals. One turns up a condition the flow was told about. The other builds the representation around the condition from the start. Which one to reach for depends on whether the intervention is a steering signal added downstream or the substance of the whole model.

---

*Companion to [Part 9, the conditional flow prior](09-conditional-flow-prior.md). Previous companion: [9a, three descriptions of one model](09a-three-identities-formalized.md). Next chapter: [Part 10, planning with a world model](10-route-d-world-model-planning.md). Symbols: the [notation reference](notation.md). Code: [`04_train_cond_flow.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/04_train_cond_flow.py) for `--p-drop`, and [`05_sample_perturbed.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/05_sample_perturbed.py) and [`06_eval_effect_size.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/06_eval_effect_size.py) for `--guidance`.*
