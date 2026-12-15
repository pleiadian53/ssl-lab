# Part 2 — The latent prior

*How to pick a new point on the map: let noise flow until it looks like data.*

[Chapter 1](01-the-jepa-encoder.md) gave every training image a point $z$ on a map with 128 coordinates. Together the points form a cloud with a complicated shape, dense where digits are common and empty where nothing sensible lives. To make a new digit, we need a new point *inside* that cloud. A point chosen blindly would almost surely land in the empty part.

So we need a way to draw points that fall where the data fall. This is the **prior**, $p(z)$. We build it with a method called **rectified flow**, and the idea fits in one picture.

![Five moments of a learned flow in two dimensions. At time zero the points form a round cloud of noise. They move along smooth curving paths and at time one they form two crescents. Six points are traced.](images/noise-to-data.svg)

***Figure 1.** A flow in two dimensions, trained on data that form two crescents. The orange traces follow six of the points.*

On the left is a cloud that is easy to draw from: plain Gaussian noise. On the right is the shape of the data. In between, every point drifts. If we knew which way each point should drift at each moment, we could start anywhere in the noise, follow the arrows, and arrive at a new point that belongs with the data. A rule that gives a direction and a speed for every place and time is called a **velocity field**. Learning the velocity field is all the learning there is.

## Where the arrows come from

Nobody tells us the right arrows. Flow matching gets them from a simple construction. Take one point of noise $z_0$ and one real data point $z_1$, and connect them with a straight line. At time $t$ between $0$ and $1$, a traveler on that line is at

$$
z_t = (1-t) z_0 + t z_1,
$$

and moves with the constant velocity

$$
u_t = \frac{d z_t}{dt} = z_1 - z_0.
$$

We made up this journey ourselves, so we know exactly where the traveler is and how fast it goes. Now we ask a network $v_\eta(z, t)$ to say the velocity from the place and the time alone, without telling it where the traveler came from or is going:

$$
\mathcal{L}_{\mathrm{CFM}}(\eta) = \mathbb{E}\big\lVert v_\eta(z_t, t) - u_t \big\rVert^2 .
$$

The average $\mathbb{E}$ is over random times $t$, random noise points $z_0$ and random data points $z_1$. The loss is called **conditional flow matching**, because each target velocity belongs to one particular pair of endpoints.

Many such lines pass through any given place, and they head in different directions. The network cannot satisfy them all, so it learns their average. One might expect an average of conflicting directions to be useless. It turns out to be exactly right: following the averaged arrows carries the whole cloud of noise onto the whole cloud of data. You can see it in Figure 1, where the points sort themselves into two crescents although no one ever assigned a point to a crescent. The traced paths also show what averaging does to the lines: each training journey was straight, but the averaged arrows bend, because a point in the middle of the cloud first heads toward the data in general and only later commits to one crescent.

## Following the arrows

To draw a new point, start from noise and follow the field:

$$
\frac{dz}{dt} = v_\eta(z, t), \qquad z(0) \sim \mathcal{N}(0, I), \qquad z^{*} = z(1).
$$

Here $\mathcal{N}(0, I)$ is the standard Gaussian, which has mean zero and unit spread in every direction. In code this is a loop of small steps, $z \leftarrow z + \Delta t \cdot v_\eta(z, t)$. The paths are smooth and bend only gently, so a few dozen steps are enough.

The next figure follows five draws through the real model. To see them we decode each intermediate point into an image, which is the subject of [chapter 3](03-the-decoder.md).

![Five random draws, each decoded at six moments of the flow. At the start they are scribbles. Around the middle a shape appears, and at the end they read as five, seven, six, nine and one.](images/journey.svg)

***Figure 2.** Five draws on their way from noise to a digit.*

At $t = 0$ the points are noise, and the decoder makes scribbles of them. Around the middle a decision falls: the first draw is becoming a 5, the second a 7. By the end each has settled into one digit. Nothing told the model to make a 5. It started in a place from which the arrows lead there.

## Two practical details

**Standardize first.** The embeddings come out of the encoder with whatever center and scale training gave them. The noise is centered at zero with unit spread. The task is easier if both clouds have the same center and size, so we subtract the mean $\mu$ of each coordinate and divide by its standard deviation $\sigma$ before training, and undo this after sampling: $z^{*} = \sigma \hat z^{*} + \mu$, where $\hat z^{*}$ is the sampled point in standardized coordinates.

**The network is small.** It is a multilayer perceptron that receives the place, and the time as a set of sine and cosine waves. The time adjusts the scale and the shift of the hidden units, a technique called FiLM. Nothing in it knows about images. It sees a vector and a time, so the same code later generates the latents of cells.

## In code

| Piece | Where |
|---|---|
| Train the prior | [`examples/generative_jepa/04_train_flow_prior.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/generative_jepa/04_train_flow_prior.py) |
| `VelocityMLP`, `linear_interpolant`, `cfm_loss`, `euler_sample` | [`src/ssllab/generative/flow.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/generative/flow.py) |

---

*Previous: [Part 1, the JEPA encoder](01-the-jepa-encoder.md). Next: [Part 3, the decoder](03-the-decoder.md), which turns a point on the map back into an image.*
