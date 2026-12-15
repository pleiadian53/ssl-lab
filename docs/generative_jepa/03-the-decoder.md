# Part 3 — The decoder

*From a point on the map back to data.*

We can now pick a believable point on the map. A point is 128 numbers, and nobody can read them. The **decoder** $D_\omega$ turns them into an image. It is the simplest network in the pipeline, and it tells us something about the map itself.

## Training it

The encoder is finished and stays fixed. Each training image $x$ therefore has a fixed point $z = \mathrm{pool}(f_\theta(x))$, and the decoder learns to go the other way. The pixels of our digits lie between 0 and 1, so we read each as a probability of ink and use the matching loss, binary cross-entropy (BCE):

$$
\mathcal{L}_{\mathrm{rec}}(\omega) = \mathbb{E}_{x}\mathrm{BCE}\big(D_\omega(z), x\big), \qquad z = \mathrm{pool}\big(f_\theta(x)\big).
$$

Only the decoder's parameters $\omega$ are trained. For $28 \times 28$ images, a small multilayer perceptron is enough.

## What the map remembers

![Ten handwritten digits the models never saw, and below each the image decoded from its embedding. The decoded digits keep identity, slant and size, and their strokes are softer.](images/decoded-digits.svg)

***Figure 1.** Ten test digits, encoded to 128 numbers and decoded again.*

Compare the rows. The decoded digits have the right identity, the right slant and about the right proportions. The 2 keeps its loop. What changes is the stroke: edges are softer, and the thin 5 turns gray.

This is the encoder's choice becoming visible. JEPA learned to predict embeddings, and the exact edge of a pen stroke cannot be predicted from the rest of the digit, so it was never worth recording. The decoder fills in a typical stroke where the real one was not remembered.

Decoding real examples like this is also the first test of any latent generator, because it sets the limit for everything that follows. If the decoder cannot draw a *real* point well, no prior can help it draw an invented one. Later we call this limit the **readout ceiling**, and for cells it turned out to be the number to work on first.

## Choosing how much to remember

The softness is adjustable. There are three ways to get more detail through, each with a price:

| Way | What it gives | What it costs |
|---|---|---|
| Keep a point per patch instead of one per image | The decoder knows where things are | A larger and more structured prior |
| Train the encoder together with the decoder | The map keeps whatever the decoder needs | The map is now shaped by repainting as well as by prediction |
| Use a map that was built to preserve detail, such as principal components | Detail, with no training at all | A map organized by variation, and not by what is predictable |

Which is best depends on the job. For handwriting, soft strokes are no obstacle. For measuring how strongly a gene responds, fine detail *is* the answer, and in [chapter 11](11-application-computational-biology.md) the second and third rows of this table win clearly. For planning ahead, less detail can be better, as [chapter 10](10-route-d-world-model-planning.md) explains.

## In code

| Piece | Where |
|---|---|
| Train the decoder | [`examples/generative_jepa/03_train_decoder.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/03_train_decoder.py) |
| The network | [`src/ssllab/models/decoder.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/models/decoder.py) |

---

*Previous: [Part 2, the latent prior](02-the-latent-prior.md). Next: [Part 4, sampling and evaluation](04-sampling-and-evaluation.md).*
