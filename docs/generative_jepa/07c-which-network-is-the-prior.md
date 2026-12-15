# Part 7c — Which network is the prior? Posterior, recognition, and the action-operator view

*A close-up of [chapter 7](07-route-b-variational-and-beyond-gaussian.md) that assumes no background in variational models. It works through what the prior and the posterior of Route B are, which network produces each, the two ways the networks can be wired, and how the action operator of [chapter 10](10-route-d-world-model-planning.md) holds the whole picture.*

Chapter 7 gives JEPA's predictor a new job. It returns a distribution over the outcome of an experiment, called the **prior**, and a second network that reads the real outcome returns another one, called the **posterior**. This page goes through that bookkeeping slowly, one object at a time.

It needs only the names chapter 7 introduces. The **baseline** $z_b = f_\theta(x_b)$ is the embedding of the cell we start from, $x_b$, made by the encoder $f_\theta$ of [chapter 1](01-the-jepa-encoder.md). The **intervention** $z_p = e(p)$ is a learned vector that stands for what was done, $p$, made by a small embedding $e$. The **outcome** $x_{\mathrm{out}}$ is the measured cell after the intervention. Everything else is built here.

Two things make the vocabulary slippery at first. The inputs $z_b$ and $z_p$ are fixed vectors, while a prior is supposed to be a distribution, so it is not obvious where the prior lives. And one network can be described from the training side or from the generation side, which invites two names for one thing. The page therefore starts by fixing what counts as the data, because prior and posterior mean nothing without it. It then separates the conditioning inputs from the prior, draws the two networks of chapter 7 next to a lighter one-network form, explains why it is the predictor that plays the prior, and ends with the action-operator view, which contains all of this as a special case.

## What counts as the data

"Prior" and "posterior" are never absolute words. They are always defined relative to some data being explained. So the first question is: in Route B, what plays the role of the data?

It is the **outcome**: the measured perturbed cell $x_{\mathrm{out}}$. Its position on the map is $z' = f_{\bar\theta}(x_{\mathrm{out}})$, where $f_{\bar\theta}$ is the target encoder of chapter 1, the slowly moving copy of the encoder. [Companion 7a](07a-jepa-two-streams-and-route-b.md) shows where $z'$ comes from in its section *The reframe: the target becomes a different observation*. The outcome latent $z$ is the quantity we put a distribution over, and $z'$ is the value it actually takes once the experiment is run.

The context $(z_b, z_p)$ is not the data. It is the setup, the givens of the experiment: this baseline cell, this gene switched on. It is known before, during and after the experiment, and it is never the thing being explained.

With the data fixed, the words before and after fall into place. They mean before and after the outcome, not before and after the context:

- The **prior** $\pi(z \mid z_b, z_p)$ is the belief about where the outcome latent $z$ will land *before* the outcome has been seen, given the setup. In words: before running the experiment, but knowing the baseline and the intervention, what range of after-states should one expect?
- The **posterior** $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$ is the belief about $z$ *after* the outcome has been seen. In words: now that the perturbed cell has been measured, where on the map is it?

Both condition on $(z_b, z_p)$. The one thing that distinguishes them is whether they have seen the outcome. That is the entire content of prior versus posterior here.

> **What the outcome really is, and why it calls for a distribution.** A natural reading of $x_b \to z_b$ and $x_{\mathrm{out}} \to z'$ is "the same cell, before and after the perturbation." That reading has to be set aside. Single-cell sequencing is destructive: reading a cell's transcripts breaks the cell open, so no cell is ever measured both before and after. The baseline $x_b$ is the gene counts of a **control** cell, and $x_{\mathrm{out}}$ is the counts of a **different**, perturbed cell. Both are measured on the same panel of genes and have the same length, but they come from two physical cells. The pairing exists only between *populations*, control cells against perturbed cells, and never between individual cells. This is why the outcome is a distribution to be inferred and not a single vector to be looked up, and it is the deeper reason Route B puts a distribution over $z$ at all. The [data primer](appendix-data-modalities.md) explains the counts themselves.

## The conditioning inputs are not the prior

A first guess is that the prior must be $z_b$ and $z_p$ themselves, since they are what we know before the outcome. But $z_b$, the encoded baseline, and $z_p$, the embedded intervention, are single vectors, and a prior has to be a probability distribution. So they cannot be the prior.

The way out is to separate two objects that merely share inputs:

| Object | What it is | Kind of thing |
|---|---|---|
| The **context** $z_b, z_p$ | The encodings of baseline and intervention | Fixed vectors, the givens |
| The **prior** $\pi(z \mid z_b, z_p)$ | A distribution over the outcome latent $z$, whose parameters are computed from that context | A probability distribution |

The prior is a distribution over $z$ that *takes* $z_b$ and $z_p$ as inputs. In chapter 7 the network that computes its parameters is the predictor $g_\phi$ itself. In the Gaussian case it returns a center $\mu_\pi$ and a spread $\sigma_\pi$ for each coordinate:

$$
(\mu_\pi, \sigma_\pi) = g_\phi(z_b, z_p), \qquad \pi(z \mid z_b, z_p) = \mathcal{N}\big(\mu_\pi, \mathrm{diag}(\sigma_\pi^2)\big).
$$

Here $\mathcal{N}(\mu, \Sigma)$ is the Gaussian with center $\mu$ and covariance $\Sigma$, and $\mathrm{diag}(\sigma_\pi^2)$ is the covariance with the squared spreads on its diagonal and zeros elsewhere, so each coordinate varies on its own. In code the network usually returns $\log \sigma_\pi^2$, which may take any sign, and the spread is recovered from it. The result is plainly a distribution, one that is *conditioned on* fixed inputs.

Conditioning on fixed inputs does not stop a distribution from being a distribution. Linear regression is the everyday example: $p(y \mid x) = \mathcal{N}(w^\top x, s^2)$, with a weight vector $w$ and a noise spread $s$, is a perfectly good distribution over the response $y$ even though the input $x$ is a fixed vector. Conditioning on a point is not the same as *being* a point. The name for $\pi(z \mid z_b, z_p)$ is a **conditional prior**, or a learned conditional prior, since the network's weights are trained. [Companion 7b](07b-the-prior-and-the-kl-term.md), in its section *The learnable prior, and why not $\mathcal{N}(0, I)$*, contrasts it with the fixed, input-free $\mathcal{N}(0, I)$ of the textbook variational autoencoder, where $I$ is the identity matrix, and explains why the difference matters.

## Two ways to wire the predictor

If the prior is a function of $(z_b, z_p)$, the posterior must differ from it somehow. There are two ways to arrange this, and they differ in whether the outcome reaches a network as an *input* or only as part of the *training signal*.

**The recognition form, which chapter 7 builds.** The predictor $g_\phi(z_b, z_p)$ returns the prior $\pi$. A second network, the **recognition network**, returns the posterior. It receives the same context and, in addition, the outcome:

$$
q_\phi(z \mid z_b, z_p, x_{\mathrm{out}}).
$$

In practice it reads the outcome through its embedding $z'$. In the Gaussian case it returns a center and a spread of its own, written $\mu_q$ and $\sigma_q$. The two distributions are unambiguous and differ in one input: the posterior sees the outcome during training, and the prior never does. This is the structure of the textbook conditional variational autoencoder of Sohn and colleagues (2015): a recognition network that reads the target, a conditional prior that does not, a decoder, and a Kullback–Leibler divergence $\mathrm{KL}(q_\phi \Vert \pi)$ that ties the prior to the posterior. The KL divergence is zero when two distributions agree and grows as they part. Chapter 7 adds JEPA's own term to these, $\mathcal{L}_{\mathrm{predict}} = \lVert \mu_\pi - \mathrm{sg}(z') \rVert^2$, which pulls the predicted center toward the embedding of the real outcome. Here $\mathrm{sg}$ is the stop-gradient of chapter 1, which treats $z'$ as a fixed target.

**A single network, sometimes called the amortized form.** Drop the recognition network. The predictor $g_\phi(z_b, z_p)$ returns one distribution, $(\mu_\pi, \sigma_\pi)$, and never sees the outcome. The outcome enters only through the losses: $\mathcal{L}_{\mathrm{predict}}$ pulls the center toward $z'$, and a decoding term asks points drawn from the distribution to decode into the measured cell. The one output then plays two parts. During training it is the distribution whose draws are compared with the outcome, the job the posterior does in the recognition form. At generation it is the distribution one samples, which is the prior. Texts that describe this form from the training side write the output as $q_\phi$, and texts that describe it from the generation side write it as $\pi$. Both name the same object, seen from two phases. With only one distribution there is nothing to tie it to, so this form has no KL term.

The choice between the two is a real design decision, and it is the question [chapter 13](13-choosing-a-route.md) uses, in its section *Route A or Route B?*, to tell those routes apart: *during training, does some network get to see the true outcome?* In the recognition form the answer is yes, because the posterior reads the outcome. With a single network it is no. There the spread $\sigma_\pi$ is shaped only by losses on the center and on decoded draws, and nothing in those losses compares the spread with how far real outcomes scatter around the center. Reconstruction on its own even rewards a narrow spread, since every draw away from the best point decodes a little worse. So, although the single network returns a distribution and looks like Route B on a diagram, it is Route A with a Gaussian output, the case [chapter 6](06-route-a-latent-decoder-head.md) describes in its section *Where the variety comes from*: easy to build, with nothing in training that checks whether the spread is right. Companion 7a takes the same two steps in order, in its sections *Route B's first change: the predictor returns a distribution* and *Route B's second change: a posterior that sees the outcome*. The second network is what turns Route A into Route B, which is why chapter 7 builds the recognition form and why the next section draws it.

## The recognition form, drawn

Chapter 7's diagram shows the prior guessing without looking and the posterior that has seen the outcome. Here is the same arrangement with every network and every input in place, because the second network and the extra input are exactly what make prior versus posterior visible in the wiring and not only in the loss.

```mermaid
flowchart LR
    XB(["baseline x_b"]) --> ENC["encoder f_θ"]
    P(["intervention p"]) --> EMB["embedding e"]
    XO(["outcome x_out<br/>(training only)"]) --> TENC["target encoder f_θ̄"]
    ENC -->|"z_b"| PRIOR["predictor g_φ returns the prior π<br/>inputs z_b, z_p"]
    EMB -->|"z_p"| PRIOR
    ENC -->|"z_b"| POST["recognition network<br/>returns the posterior q_φ<br/>inputs z_b, z_p, z′"]
    EMB -->|"z_p"| POST
    TENC -->|"z′, stop-gradient"| POST
    POST -->|"draw ẑ during training"| DEC["decoder"]
    PRIOR -.->|"draw ẑ at generation"| DEC
    POST -.->|"KL(q_φ ‖ π) pulls π toward q_φ"| PRIOR
    DEC --> OUT(["outcome counts"])
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,EMB,TENC,PRIOR,POST,DEC accent;
    class XB,P,XO,OUT io;
```

Read the wiring piece by piece:

- There are **two networks** that return distributions. The predictor, which returns the prior $\pi$, takes only $(z_b, z_p)$. The recognition network, which returns the posterior $q_\phi$, takes $(z_b, z_p, z')$: the same context plus the embedded real outcome, passed through the stop-gradient. The extra arrow that carries $z'$ into the recognition network, and only into it, is the whole prior-versus-posterior distinction made into a wire.
- **During training**, a point $\hat z$ is drawn from the *posterior*, which has seen the outcome, and decoded. The decoder therefore learns on points that carry information about the real cell. The term $\mathrm{KL}(q_\phi \Vert \pi)$ pulls the prior, which has not seen the outcome, toward that posterior.
- **At generation**, there is no outcome, so the recognition network has nothing to read and cannot run. Points are drawn from the **prior** instead. Because the KL term pulled the prior onto the posterior during training, these points land where the decoder was trained. [Companion 7b](07b-the-prior-and-the-kl-term.md) explains this in its section *Why the posterior must stay close to the prior*.

The single-network form is what one gets by merging these two networks into one: remove the $z'$ input, let the single predictor fill both boxes, and move the job of being informed by the outcome from an input wire to the loss $\mathcal{L}_{\mathrm{predict}}$. The merge is simpler, and it gives up the comparison between the spread and the real scatter that the second network makes possible, which is the step back from Route B to Route A.

## Why the predictor is the prior

Chapter 7 calls the predictor's distribution the prior because it says what to expect before the outcome is seen. The reason lies in the network's **inputs**.

The defining shape of JEPA's predictor is a map from the context to a prediction, $(z_b, z_p) \mapsto$ prediction, that never sees the outcome. A map that depends on the context alone and is blind to the outcome has exactly the shape of a prior, because a prior is by definition the belief held before the outcome. The posterior takes one more input, the outcome itself. So the network whose inputs line up with JEPA's predictor is the prior, not the posterior.

This is a happy coincidence of structure. JEPA's predictor was already a map from a context to a statement about an unseen latent, made without looking at the answer. To make it generative, one does not bolt on a separate generative module. One reads the predictor's output as the parameters $(\mu_\pi, \sigma_\pi)$ of the prior and samples from it at generation. Sampling at generation *is* sampling the prior.

In the recognition form the roles are therefore fixed: the predictor is $\pi$, and the posterior is the separate network that reads $z'$. In the single-network form one network is both, the posterior during training, where its draws are matched against the outcome, and the prior at generation, where it is sampled. The two names then describe one predictor, told apart only by whether the outcome is in play.

## One experiment, every object in place

Walk a single perturbation through, and each object lands where it belongs.

- **Setup, the context.** Encode the control cell, $z_b = f_\theta(x_b)$, and embed the intervention, $z_p = e(p)$. These are fixed vectors, the givens.
- **Prior, before the outcome.** Given this baseline and this intervention, where should the after-state be? That spread over the outcome latent is $\pi(z \mid z_b, z_p) = \mathcal{N}(\mu_\pi, \mathrm{diag}(\sigma_\pi^2))$, a real distribution whose parameters come from the fixed context. **This is what is sampled at generation.**
- **Outcome, the data.** Run the experiment, measure a perturbed cell $x_{\mathrm{out}}$, and encode it, $z' = f_{\bar\theta}(x_{\mathrm{out}})$. *This* is the data the prior came before.
- **Posterior, after the outcome.** Having read $z'$, the belief about $z$ tightens and moves toward where this cell actually lies: $q_\phi(z \mid z_b, z_p, x_{\mathrm{out}})$. A point drawn from it must decode into the measured cell.
- **Center.** The term $\mathcal{L}_{\mathrm{predict}}$ pulls the prior's center $\mu_\pi$ toward $z'$, which is JEPA's own loss kept inside Route B.
- **Coupling.** $\mathrm{KL}(q_\phi \Vert \pi)$ pulls the prior, blind to the outcome, toward the posterior, which has seen it, so that generation samples where training decoded.

The baseline and the intervention are the conditions of the experiment, and the perturbed cell is its result. Prior and posterior are beliefs about the result before and after seeing it, both taken given the conditions. That the conditions are fixed vectors is exactly as it should be, and it does not make the prior any less a distribution.

## The general view: the action operator

Everything above treats the intervention $z_p$ as an extra *input* fed to the predictor beside $z_b$. There is a more structured way to read the same arrow, and it is where this series meets the [Operator World Models](../operator_world_models/index.md) series: read the action not as an input but as an **operator that transforms the state**.

Write $a$ for the action, here the intervention. In place of feeding it in beside $z_b$, let the action choose a map that carries the baseline to the outcome. The form used in [chapter 10](10-route-d-world-model-planning.md), in its section *Operators with structure*, is

$$
\hat z = \exp\big(M(a)\big) z_b + b(a),
$$

where $M(a)$ is a square matrix built from the action, with one row and one column per coordinate of the map, $\exp$ is the matrix exponential, and $b(a)$ is a vector. Chapter 10 writes the same operator with a time index, $\hat z_{t+1} = \exp\big(M(a_t)\big) \hat z_t + b(a_t)$, because there actions follow one another and $a_t$ is the action taken at step $t$. For a single perturbation there is one step. The matrices from which $M(a)$ is assembled, its generators, are laid out in the operator series' chapter on [generator bases and the operator in code](../operator_world_models/04-generator-bases-and-the-operator-in-code.md). The Route B predictor draws the same arrow from $z_b$ to the outcome, and the operator view gives that arrow algebraic structure.

```mermaid
flowchart LR
    ZB(["state z_b"]) --> OP["action operator<br/>exp(M(a)) z + b(a)"]
    C(["action a"]) -->|"chooses M and b"| OP
    OP -->|"ẑ = exp(M(a)) z_b + b(a)"| ZN(["next state ẑ"])
    ZN -.->|"apply again: a rollout in time"| OP
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class OP accent;
    class ZB,C,ZN io;
```

Feeding the condition in as a flat input is the version without structure of letting the action choose an operator. Keeping the structure buys four things the input form cannot express.

- **Composition.** Two actions in sequence become two operators applied one after the other, so a sequence never seen in training can still be described from its parts. Actions taken at the same time can be combined by adding their generators inside the exponential, which is how [chapter 12](12-application-digital-phenotyping.md) builds $M(a_t)$ from the meal, the insulin and the walk in each five-minute step. [Chapter 11](11-application-computational-biology.md) describes a pair of genes by adding the embeddings of its two genes in the same spirit. Either way, a combination is built from its parts and does not need a vector of its own, which is what predicting unseen gene pairs requires.
- **Invertibility and a spectrum that can be read.** $\exp(M)$ can always be undone, so no two states are sent to the same place. The eigenvalues of $M(a)$ say whether an action pushes the state away from rest or lets it settle back. An eigenvalue with a positive real part marks a direction in which the state moves away from balance, a warning sign one can inspect, where a general network that takes the condition as an input keeps such behavior hidden.
- **Rollout in time.** An operator can be applied again and again, $z_b \to \hat z_1 \to \hat z_2 \to \cdots$, which turns a one-shot conditioned prediction into a world model that rolls a trajectory forward. Chapter 10 shows this in its section *The predictor becomes a world model*. It is the step from a single cell perturbation, one outcome, to the day of a person in chapter 12, a chain of actions each acting on a state the last one changed.
- **A decision variable.** Because the action is now a structured object, one can search over it, which is planning: "which action reaches the goal?" in place of "what does this action do?". Chapter 10 develops this in its section *A plan is the answer to a search*.

The prior and the posterior carry over unchanged, and they gain a concrete meaning. The **prior** is the distribution of the operator's output before the outcome is seen. Its randomness can come from a distribution over the operator itself, over $M$ and $b$, or from an explicit noise term added at each step, in place of a Gaussian head on a general network. The **posterior** is that belief once the real outcome $z'$ is in hand. So the action operator does not replace the prior and posterior of this page. It hosts them, and it adds composition, invertibility, rollout and planning. Route B, read this way, is what remains when one forgets the operator's algebra and keeps only a conditioned distribution over the next latent.

The two series use some letters differently. The Operator World Models series writes the encoder as $E$ and uses $f_{\theta(c)}$ for the operator, where this series writes the encoder as $f_\theta$ and the predictor as $g_\phi$. Chapter 10 translates between them in its section *Notation across the two series*. How much the map itself should know about actions, from an encoder that never hears of them to a map trained from the start on what actions do, is the subject of the section *How much should the map know about the question?* in [chapter 9](09-conditional-flow-prior.md). The operator series develops the idea in depth in [conditioning JEPA on actions](../operator_world_models/03-conditioning-jepa-on-actions.md).

In the end, the whole difference between prior and posterior comes down to one wire: the arrow that carries the outcome into a network. Everything else on this page, the two forms, the role of the predictor and the operator view, is a way of deciding where that wire goes and what happens when it is absent at generation.

---

*Back to [Part 7, a predictor that knows its uncertainty](07-route-b-variational-and-beyond-gaussian.md). Other close-ups: [7a, JEPA's two streams](07a-jepa-two-streams-and-route-b.md) and [7b, the prior and the KL term](07b-the-prior-and-the-kl-term.md). Ahead: [Part 10, planning with a world model](10-route-d-world-model-planning.md). Symbols: the [notation reference](notation.md).*
