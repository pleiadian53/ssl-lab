# Part 8 — Route C: conditioned diffusion

*Keep JEPA as the map, and let a second model do the generating by removing noise, step by step.*

The routes so far asked JEPA's predictor to become a generator. Route C leaves it alone. JEPA provides the map, and a separate model, built for nothing but generating, uses the map as its guide. The model is a **diffusion model**, the kind behind many of today's image generators.

![A handwritten seven in seven stages, from clean to pure noise. An arrow to the right says that noise is added again and again. An arrow to the left says that a network removes a little noise at a time.](images/noised-digit.svg)

***Figure 1.** The two directions of a diffusion model.*

Take a digit and spoil it slightly with noise. Then spoil it a little more, and again, until nothing is left but static. Anyone can do that. Now imagine doing it *backward*: taking a noisy image and making it slightly less noisy, in a way that moves toward something a person might have written. Whoever can do this step can start from pure static, repeat the step, and end with a new digit.

Each backward step is small, and that is why it can be learned. Going from static to a digit in one move is hopeless. Going from a slightly noisy 7 to a slightly less noisy 7 is not.

## The way out

Write $x_0$ for the clean example and $x_T$ for pure static after $T$ steps. Each step shrinks the signal a little and adds a little fresh noise $\epsilon \sim \mathcal{N}(0, I)$:

$$
x_t = \sqrt{1 - \beta_t} x_{t-1} + \sqrt{\beta_t} \epsilon .
$$

The small number $\beta_t$ says how much noise is added in step $t$. Repeating this many times has a convenient shortcut. Let $\bar\alpha_t = \prod_{s=1}^{t} (1 - \beta_s)$ be the share of the original signal's power that survives to step $t$. Then one can jump there directly:

$$
x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1 - \bar\alpha_t} \epsilon .
$$

Every stage in Figure 1 is such a blend of the clean digit and noise, with $\bar\alpha_t$ falling from $1$ to $0$. The noise in the figure is scaled to fit the range of grays.

## The way back

The network's task is as plain as it could be. Show it a noisy example and the stage it is at, and ask which noise was added:

$$
\mathcal{L}_{\mathrm{diff}} = \mathbb{E}_{x_0, t, \epsilon} \big\lVert \epsilon - \epsilon_\theta(x_t, t) \big\rVert^2 .
$$

Here $\epsilon_\theta$ is the network. Once it can name the noise, some of it can be subtracted, and that is one step back. To generate, start from static, $x_T \sim \mathcal{N}(0, I)$, and take the steps one after another down to $x_0$. A different static gives a different result.

There is a second way to read what the network learns. At every place, the noise it names points *away* from where real data are dense. Following the opposite direction leads uphill, toward more probable examples. That direction is called the **score**, the gradient of the log-probability of the noisy data. Seen this way, diffusion and the flow of [chapter 2](02-the-latent-prior.md) are close relatives. Both learn arrows that lead from noise to data. The flow was trained on straight lines, and it needs fewer steps. Diffusion takes a winding path that was invented first and has been studied longest.

## Steering it with the map

So far the model makes *some* digit. To make it answer a question, give the network the condition as a third input:

$$
\epsilon_\theta(x_t, t, c), \qquad c = (z_b, z_p).
$$

As in the last chapter, $z_b$ is the embedding of the baseline and $z_p$ stands for the intervention. Nothing else changes. Each step back now leans toward outcomes that fit this baseline and this intervention.

```mermaid
flowchart LR
    XB(["untouched cell"]) --> ENC["JEPA encoder<br/>fixed"]
    ENC --> C["condition c"]
    P(["intervention"]) --> C
    NOISE(["static"]) --> DIFF["remove a little noise"]
    C --> DIFF
    DIFF -->|"repeat"| DIFF
    DIFF --> OUT(["generated cell"])
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,DIFF accent;
    class XB,P,NOISE,C,OUT io;
```

Because the path from noise to outcome has many steps, the outcomes can have any shape: two fates, a long tail, coordinates that move together. The single peak of the last chapter is no obstacle here.

The steps can be taken in the space of the data or on the map. Working on the map is cheaper, and a decoder then turns the result into data. That is how large image generators are built, and it is the arrangement used in the next chapter.

## Two models with a clean boundary

The great practical advantage of Route C is that its parts can be developed separately.

- **The map can be replaced without touching the generator's design.** We have used this a great deal. The same generator was trained on JEPA's map, on maps from a foundation model of cells, and on principal components, with everything else held fixed. That is what makes such maps comparable ([chapter 11](11-application-computational-biology.md)).
- **The generator can be replaced without touching the map.** Diffusion can be exchanged for a flow.
- **The map stays what it was.** No signal from the generator reaches the encoder, so one map can serve many generators.

The price is a second model to train and many steps for each sample. The separation is also a choice with consequences. A map that never hears from the generator cannot learn to keep what the generator needs. In our experiments, letting the two talk to each other was one of the larger gains.

## What about probabilities?

A diffusion model can also be run as a smooth, deterministic journey between noise and data, and along such a journey the probability of an example can be computed. This makes Route C the natural starting point when examples have to be *scored* and not only generated, as long as the model works directly in the space where the scores are needed.

---

*Previous: [Part 7, a predictor that knows its uncertainty](07-route-b-variational-and-beyond-gaussian.md). Next: [Part 9, the conditional flow prior](09-conditional-flow-prior.md), where this route and the last one meet.*
