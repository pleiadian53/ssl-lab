# Part 0 — What it means to generate

*What a generative model is, why it helps to have a map, and what JEPA brings to it.*

Most models answer questions about data they are given. Is this a 7? Will this patient come back? What is this house worth? A **generative** model does something else. It produces data of its own: a digit nobody wrote, a sentence nobody said, a cell nobody measured.

To do that well it has to know what the data are *like*. Not one example, but the whole range of them: which ones are common, which are rare and which never happen. In the language of probability, real examples are draws from some distribution $p_{\mathrm{data}}(x)$, where $x$ stands for one example, an image or a cell. The distribution is high where realistic examples live and close to zero everywhere else. Nobody gets to see it. We see a finite pile of draws from it, the training data. A generative model with parameters $\vartheta$ defines a distribution $p_\vartheta(x)$ of its own that we *can* draw from, and training brings the two together.

![Three panels on the same map of handwriting. Left: gray contour hills show where real digits are common. Middle: the only thing available, a pile of real digits scattered over those hills, whose outline is dashed. Right: after training, the model's own blue hills cover the same ground as the dashed outline of the real ones, and the digits drawn from the model are new.](images/landscape.svg)

***Figure 1.** The task, drawn with real digits and a real model. Every digit has a place on a map where similar digits sit close together, so the zeros gather in one region, the ones in another, and so on. On each panel, the shaded hills are a smoothed count of how many digits fall in each place: high hills where digits are common, flat ground where there are none. On the left, in gray, are the hills of real handwriting, $p_{\mathrm{data}}(x)$. This is what we would like to know, and it is never seen directly. In the middle is all we are given: a finite pile of real digits drawn from those hills. The dashed line traces the outer edge of the gray hills. On the right, in blue, are the hills of a trained model, $p_\vartheta(x)$, worked out from the digits the model itself generated, shown in blue on top. The dashed line is the same edge of the real hills as in the middle, for comparison. Training adjusts the model until its blue hills stand where the gray ones stand. For example, the model should produce many zeros because the gray hill over the zeros is high, and nothing in the empty space between the zeros and the ones, because real handwriting has nothing there.*

Once that works, the model is useful far beyond pretty pictures. It can propose molecules, fill in missing measurements, say how surprising a new observation is, and show what a population of cells might look like under a treatment that nobody has tried.

## Why one would want a map

Suppose you tried to make a digit by choosing 784 gray values, one for each pixel of a $28 \times 28$ image. Almost every choice gives static. Realistic digits occupy a vanishingly small and oddly shaped corner of that enormous space, and a model would have to learn the exact shape of the corner.

People do not draw that way. Someone who writes a 4 does not decide on 784 shades of gray. They decide on a few things: which digit, how slanted, how large, crossed or open. Those few decisions are a much smaller space, and nearly every point in it gives something sensible.

Modern generators work the same way, in three steps:

1. **Learn a map.** An **encoder** turns each example $x$ into a short array of numbers $z$, its **latent** or **embedding**. A good encoder keeps what matters and places similar examples close together.
2. **Pick a point.** A **prior** $p(z)$ describes which points on the map are believable, so that we can draw a new one.
3. **Draw what is there.** A **decoder** $p(x \mid z)$ turns the point into an example.

$$
z \sim p(z), \qquad x \sim p(x \mid z).
$$

The symbol $\sim$ means "is drawn from". The image generators people use today follow this recipe, with a map learned first and a generator trained on top of it.

The second step is the least familiar, so it helps to picture it. On a map learned from handwritten digits, real examples do not spread evenly. They gather in clusters, one region for the sevens, another for the zeros, with empty space between them ([chapter 1](01-the-jepa-encoder.md) shows such a map). A point chosen at random would usually fall in the empty space, and the decoder would draw a smudge there. The prior is a learned recipe for choosing points the way the real ones are spread: often where digits are common, rarely where they are rare, and never in the gaps. In this series the recipe is a **flow** ([chapter 2](02-the-latent-prior.md)). It starts from random noise, which is easy to draw, and moves that noise step by step into the cloud of real points, so each run lands somewhere new but believable.

The three parts are trained from real data, and after that only two of them are needed to generate:

```mermaid
flowchart TB
    subgraph GEN["Generating, without any data"]
        direction LR
        N(["random noise"]) --> PG["prior moves it<br/>into the cloud,<br/>say among the sevens"]
        PG --> Z(["a new point<br/>that no real digit<br/>occupies"])
        Z --> DG["decoder draws<br/>the digit there"]
        DG --> OUT(["a seven<br/>nobody wrote"])
    end
    subgraph TRAIN["Training, on real examples"]
        direction LR
        X(["real digits"]) --> ENC["encoder<br/>places each digit<br/>on the map"]
        ENC --> PTS(["a cloud of points,<br/>clustered by kind"])
        PTS --> PT["prior learns<br/>where the points lie"]
        PTS --> DT["decoder learns to turn<br/>a point back into a digit"]
    end
    X ~~~ N
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,PT,DT,PG,DG accent;
    class X,PTS,N,Z,OUT io;
```

***Figure 2.** The recipe in two phases. During training the encoder makes the map, and the prior and the decoder learn from the points on it. To generate, the encoder is not needed: the prior turns noise into a believable point and the decoder draws it.*

There are other families. They differ in how they get from nothing to a sample:

| Family | How it makes a sample | Where it does well |
|---|---|---|
| **Autoregressive** | One piece at a time, each predicted from the ones before | Language, DNA, anything with an order |
| **Variational autoencoder (VAE)** | Draws a latent from a simple distribution and decodes it | Fast sampling and tidy latents |
| **Generative adversarial network (GAN)** | One pass through a generator trained to fool a critic | Sharp images |
| **Diffusion and flow** | Starts from noise and turns it into data step by step | Images, sound, molecules, and latents |

This series uses a flow for step 2 and a small decoder for step 3. Both are standard. The open question, and the one this project studies, is step 1: *what kind of map should a generator work on?*

## What JEPA brings

A common way to learn a map is to ask for the data back. An autoencoder squeezes an image into a few numbers and is graded on how well it can repaint the image from them. Such a map keeps whatever helps with repainting, including detail that means nothing, like the exact texture of a pen stroke.

JEPA asks a different question. It covers part of an example and predicts the *embedding* of the covered part from the rest. It never has to repaint anything. If the covered region holds a detail that cannot be foreseen, such as static or the wobble of a hand, the model is free to leave it out of the map altogether. What remains is what can be predicted: shape, kind, situation. [Chapter 1](01-the-jepa-encoder.md) shows how this works.

That choice has two consequences, and they run through the whole series.

**The map is organized by meaning.** On the digits of Part I, a map learned without a single label already sorts the digits by kind. In our [study of electrocardiograms](https://github.com/pleiadian53/ssl-lab/blob/main/examples/ecg_rhythm/README.md), pretraining this way helped most when only a few patients had been labeled, and the advantage faded as labels became plentiful.

**Fine detail is gone.** What JEPA left out, a decoder cannot put back. Whether that matters depends on what you want from the model. If you want to reproduce the exact level of every gene, detail is the point, and simpler maps that keep more of it can do better, as [chapter 11](11-application-computational-biology.md) shows with real cells. If you want to know where a situation is heading, the detail is mostly in the way, and predicting on the map is exactly the skill you need. [Chapter 10](10-route-d-world-model-planning.md) takes that up.

So JEPA is a good map for some journeys and less so for others. The rest of the series builds the vehicle, tries it on different roads, and learns which is which.

---

*Next: [Part 1, the JEPA encoder](01-the-jepa-encoder.md). Symbols: the [notation reference](notation.md).*
