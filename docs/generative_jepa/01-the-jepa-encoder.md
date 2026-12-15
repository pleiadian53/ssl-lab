# Part 1 — The JEPA encoder

*How a model draws a map of the data by guessing what is hidden.*

Cover part of a photograph of a street with your hand. You cannot say what color the third car is. You can say, with some confidence, that there are cars, that they are parked, and that they face the same way. You predicted the content of the hidden part without predicting its pixels.

JEPA turns this into a way of learning. It hides part of an example, and it asks the model for the *embedding* of the hidden part: a short array of numbers that says what is there.

![A handwritten two cut into sixteen patches, five of them hidden. A model that repaints predicts every hidden pixel. JEPA predicts the embedding of each hidden patch, drawn as bars, and compares it with the target embedding.](images/hide-and-predict.svg)

***Figure 1.** Two ways to learn from a hidden region. The bars are a drawing of embeddings.*

A model that repaints has to commit to every pixel, including strokes that could have gone either way. It spends effort on things that no one could foresee. JEPA can leave them out, because the embedding it predicts is one the model itself defines. Whatever cannot be predicted tends to drop out of the embedding, and what can be predicted stays.

## Three networks

In our running example, a digit of $28 \times 28$ pixels is cut into a $4 \times 4$ grid of patches. A random subset is hidden and called the **target**. The rest is the **context**. Three networks take part:

- the **encoder** $f_\theta$, a small vision transformer, turns the visible patches into embeddings;
- the **predictor** $g_\phi$ receives those embeddings and the *positions* of the hidden patches, and predicts their embeddings;
- the **target encoder** $f_{\bar\theta}$ sees the whole image and says what the embeddings of the hidden patches should have been.

Training makes the prediction and the target agree. Write $x_{\mathrm{ctx}}$ for the context patches and $\mathrm{tgt}$ for the positions of the target patches. Then the loss is

$$
\mathcal{L}(\theta, \phi) = \mathbb{E}_{x, \mathrm{mask}} \mathrm{SmoothL1}\Big( g_\phi\big(f_\theta(x_{\mathrm{ctx}}), \mathrm{tgt}\big), \mathrm{sg}\big(f_{\bar\theta}(x)_{\mathrm{tgt}}\big)\Big).
$$

The average $\mathbb{E}$ runs over images and random choices of what to hide. SmoothL1 is a distance that behaves like a squared error for small differences and like an absolute error for large ones. The symbol $\mathrm{sg}$, for *stop-gradient*, means that the target is taken as given and is not adjusted to make the task easier. Every quantity in this loss is an embedding. Pixels appear only as input.

## Keeping the map from collapsing

There is a lazy way to win this game. If every image is mapped to the same point, every prediction is perfect and the map is worthless. This is called **collapse**.

JEPA avoids it by making the target a slow copy of the encoder. The parameters $\bar\theta$ of the target encoder are never trained directly. They follow the encoder as a running average,

$$
\bar\theta \leftarrow m \bar\theta + (1-m)\theta,
$$

with a momentum $m$ that rises from $0.996$ to $1$ during training. The goal moves too slowly for the encoder to pull it into a corner. A second safeguard can be added, a penalty that keeps each coordinate of the embedding spread out and keeps different coordinates from repeating each other.

Two numbers show whether a map is healthy, and both cost almost nothing to compute during training:

- The **feature standard deviation** says how far the embeddings spread along each coordinate. If it falls toward zero, all examples are moving to the same point.
- The **effective rank** counts how many independent directions the map really uses. A map can be widely spread along two axes and flat along a hundred others. The first number misses that, and this one catches it.

In the reference run on digits, the effective rank rises from about $74$ to $103.7$ out of $128$ possible directions, and the standard deviation stays near $0.75$. The [note on representation diagnostics](https://github.com/pleiadian53/ssl-lab/blob/main/examples/jepa_basics/docs/representation-diagnostics.md) defines both in detail.

## Looking at the map

![Two thousand handwritten digits placed by the similarity of their embeddings, about a hundred of them drawn. Digits of the same kind form neighborhoods.](images/map-of-digits.svg)

***Figure 2.** Two thousand digits the encoder never saw in training, placed so that digits with similar embeddings are neighbors. The 128 numbers of each embedding were reduced to two for drawing, with t-SNE.*

The encoder was never told that there are ten digits, or that digits exist. The neighborhoods in Figure 2 formed because digits of a kind are predictable from their parts in the same way. A simple classifier that may only draw straight boundaries on this map recognizes $95.3\%$ of the test digits.

## One point per image

The encoder returns one embedding per patch. For the generator of the next chapters we want a single point per image, so we average them:

$$
z = \mathrm{pool}\big(f_\theta(x)\big) \in \mathbb{R}^{128}.
$$

This keeps the next two models small. It also gives up the knowledge of *where* in the image things were, and [chapter 4](04-sampling-and-evaluation.md#where-to-go-from-digits) comes back to that.

## What happens to the predictor

In Part I we keep the encoder and set the predictor aside. It has done its job, which was to make the encoder learn. This is how most work uses JEPA: prediction is the means, and the map is the result.

Keep the predictor in mind, though. It is a model that looks at a situation and says, on the map, what it cannot yet see. If what it cannot see is *the future*, and if we tell it what is about to be done, the means becomes the result. That is the turn the story takes in [Part III](10-route-d-world-model-planning.md).

## In code

| Piece | Where |
|---|---|
| Train the encoder | [`examples/jepa_basics/01_train_jepa_mnist.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/jepa_basics/01_train_jepa_mnist.py) |
| Encoder, predictor, target encoder, loss | [`src/ssllab/jepa/`](https://github.com/pleiadian53/ssl-lab/tree/main/src/ssllab/jepa), [`src/ssllab/objectives/jepa_loss.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/objectives/jepa_loss.py) |
| One point per image | `JEPAEncoder.embed_pooled` in [`src/ssllab/models/encoder.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/models/encoder.py) |
| Diagnostics and the linear classifier | [`src/ssllab/eval/`](https://github.com/pleiadian53/ssl-lab/tree/main/src/ssllab/eval) |

---

*Previous: [Part 0, what it means to generate](00-generative-models-and-why-jepa.md). Next: [Part 2, the latent prior](02-the-latent-prior.md), where we learn to pick a new point on the map. A question that often comes up: [how the hidden patches are chosen](QA/jepa-target-selection-and-coverage.md).*
