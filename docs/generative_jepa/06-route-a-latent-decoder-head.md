# Part 6 — Route A: a decoder on the latent

*The shortest way from JEPA's prediction to data, and how to build a decoder that fits what it decodes.*

JEPA's predictor returns a point on the map. A decoder turns points into data. Put one behind the other and you have a generator that listens to a condition:

$$
\hat z = g_\phi(z_{\mathrm{ctx}}, c), \qquad \tilde x = D_\omega(\hat z).
$$

Here $z_{\mathrm{ctx}}$ is the embedding of the starting situation, $c$ is the condition, $g_\phi$ is the predictor, $D_\omega$ is the decoder, and $\tilde x$ is the generated example. This is Route A. Two questions decide whether it works. Does the decoder suit the data? And where does the variety come from?

```mermaid
flowchart LR
    CTX["untouched cell<br/>z_ctx"] --> PRED["predictor"]
    COND["condition c<br/>a gene, a drug"] --> PRED
    PRED --> ZH["point on the map ẑ"]
    ZH --> DEC["decoder"]
    DEC --> X["generated cell"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class PRED,DEC accent;
    class CTX,COND,ZH,X io;
```

## A decoder that knows what it is drawing

For pixels, chapter 3 read each output as the probability of ink. What should the output be for a cell?

Single-cell sequencing counts molecules. For each cell and each gene it reports how many transcripts were caught: 0, 0, 3, 0, 17, 1. (If this kind of data is new to you, the [data primer](appendix-data-modalities.md) explains it in a few minutes.) Counts have habits of their own:

- They are whole numbers and never negative. A decoder trained with squared error will happily predict $-3.2$ molecules.
- They vary more than simple counting would suggest, because cells really do differ from one another.
- Most of them are zero, often only because the molecule was there and was not caught.

A decoder trained with squared error treats all this as an error to be minimized. A better one *describes* it. It returns a distribution over counts, and it is trained to make the real counts likely under that distribution. The standard choice is the **negative binomial** (NB), a distribution over whole numbers with a mean $\mu$ and a second number $\kappa$ that says how strongly cells vary around it.

The mean has a structure worth building in. How many molecules we count from a gene depends on two very different things: how active the gene is, which is biology, and how many molecules were caught from this cell in total, which is largely luck. The decoder separates them:

$$
\rho = \mathrm{softmax}(\text{decoder}(z)), \qquad \mu = \ell \cdot \rho, \qquad x \mid z, \ell \sim \mathrm{NB}(\mu, \kappa).
$$

The **softmax** turns the decoder's outputs into shares $\rho$ that add up to one: this gene makes up $2\%$ of the cell's transcripts, that one $0.1\%$. The **library size** $\ell$ is the number of molecules counted in this cell, and it is given, not predicted. The last expression reads: given the point $z$ and the library size $\ell$, the counts $x$ are distributed as a negative binomial.

```mermaid
flowchart LR
    Z["point on the map z"] --> NET["decoder"]
    NET -->|"softmax"| RHO["shares ρ<br/>add up to one"]
    LIB["library size ℓ<br/>given"] --> MU
    RHO --> MU["mean count μ = ℓ · ρ"]
    NET --> DISP["variation κ"]
    MU --> NB["negative binomial"]
    DISP --> NB
    NB --> XHAT["counts"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class NET,NB accent;
    class Z,RHO,MU,DISP,LIB,XHAT io;
```

[Part 6a](06a-rate-library-size-and-counts.md) takes one small cell through these steps in numbers. [Part 6b](06b-the-count-likelihood.md) derives the formula of the negative binomial and shows how it is computed.

**One detail decides a great deal.** The shares add up to one over the genes the model covers. So the library size has to be counted over *the same genes*. Our dataset measures far more genes than the 5,000 that the model covers, and the total over all of them is about three times the total over the modeled ones. Using the larger total makes every predicted count come out wrong by the same factor, and the decoder bends its shares to make up for it. When we counted the library size over the modeled genes, every model with such a decoder improved, the readout ceiling from $0.718$ to $0.865$ in effect-size correlation ([round 11](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-11-library-size.md)). It was the largest single improvement in the whole study.

> **The same reasoning carries over to other data.** Pixels get a probability of ink, counts get a negative binomial, sensor readings get a Gaussian with a sensible spread. Write down how your data behave, and let the decoder return that.

## Where the variety comes from

The negative binomial is random, so decoding the same point twice gives two different cells. It is tempting to think that the first gap is closed. Look at what varies, though:

- **Counting noise.** The same cell, measured twice, gives slightly different counts. This is what the decoder's distribution describes.
- **Different cells.** Two cells with the same gene switched on are in different *states*. One has responded and the other has not.

The second kind is what we are after, and it lives on the map. If the predictor returns a single point, all generated cells are noisy copies of one cell. The point itself has to vary.

Route A does this in the simplest way available. Let the predictor return a center and a spread, draw a point from them, and decode it. Or draw the point from a prior, as Part I did. Both are easy to build. What they leave open is whether the spread of the generated points is the *right* spread, since nothing in the training compares it with the spread of real cells. That is the question Route B answers.

## Train the decoder alone, or the encoder with it?

There is one more choice, and it turned out to matter more than the choice between routes.

We can keep JEPA's map fixed and train only the decoder. The map stays what it was, a general description learned without any task, and the same map can serve many purposes. The decoder has to work with whatever detail is left.

Or we can train both together, so that the map keeps what the decoder needs. The whole model then comes close to a **conditional variational autoencoder** (cVAE), a well-known generator that learns its map by repainting. That is a good model, and it raises a fair question: if the map is retrained anyway, does it still matter that it began with JEPA?

This can be tested, and we did, on cells. Training the two together raised the readout ceiling from $0.865$ to $0.936$. Starting the same training from random numbers, with no JEPA at all, did at least as well ([round 13](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-13-random-start.md)). For this task, with all the data available, what counts is that the map keeps the activity of each gene readable. [Chapter 11](11-application-computational-biology.md) has the whole comparison.

Two habits follow for anyone who builds on Route A. Compare with a conditional autoencoder trained from scratch, because it is the natural alternative. And compare with the simplest map there is, principal components, because it costs a few minutes.

---

*Previous: [Part 5, two gaps and four routes](05-two-gaps-four-routes.md). Next: [Part 7, a predictor that knows its uncertainty](07-route-b-variational-and-beyond-gaussian.md). Close-ups: [6a, from rate to counts](06a-rate-library-size-and-counts.md) and [6b, the count likelihood](06b-the-count-likelihood.md).*
