# Neural Operators

*Learning maps between whole functions: a tool for fields, not just vectors.*

Look at a weather map. It shows a temperature at every point of a continent, and the question everyone asks of it is what the same map will look like tomorrow. That question takes a whole map in and wants a whole map back.

Most neural networks are not built for it. They learn a map between **vectors**, which are lists of numbers, usually of a fixed length: an image in, a label out. Today's temperature is better described as a **function**. Name any place, and it gives you the temperature there. A quantity like this, with a value at every point in space, is called a **field**, and wind, pressure and the flow of water around a ship are fields too. A **neural operator** is a network that learns to turn one function into another: today's atmosphere into tomorrow's, the shape of a wing into the flow of air around it.

The traditional way to answer such questions is to write down the physics as differential equations and have a computer solve them step by step. It works, and it is slow. A neural operator learns the answer from many solved or observed examples and then gives it directly, with no equations left to solve. [FourCastNet](https://arxiv.org/abs/2202.11214), a global weather model built around this idea, produces a week-long forecast in less than two seconds, and at short lead times it matches the accuracy of a leading physics-based system on large-scale variables.

Weather is only the most familiar case. The same question, a whole field in and a whole field out, comes up in many places:

| Where | The field that goes in | The field that comes out |
|---|---|---|
| Weather | today's temperature, wind and pressure | the same quantities tomorrow |
| Aircraft and ship design | the shape of a wing or a hull | the flow of air or water around it |
| Groundwater | how easily water passes through the rock, place by place | the water pressure underground |
| Materials | the arrangement of grains and fibers inside a material | where the stress builds up under a load |
| Living tissue | a drug spread unevenly over a sheet of heart cells | the wave of voltage that crosses the sheet |

The last row is what first drew us to the topic. Every heartbeat is a wave of voltage sweeping across the heart, and whether that wave travels cleanly or breaks into a dangerous spiral cannot be seen in any single cell. Which of these problems we develop into a full study is still open, so the series introduces the method first and borrows its examples from several of them.

> **Why this series, and who it is for.** This is a top-down tutorial for a reader who has *not* met neural operators before. We lead with intuition: what the method *is*, what it consumes and produces, how to read its outputs, and where it breaks. Only then do we open the mathematics. Each chapter puts the concepts first and gathers the equations into a clearly marked section near the end, so you can get the whole mental model on a first pass and return for the derivations on a second.

---

## The one-sentence version, and the one picture

A neural operator is a neural network whose input and output are **functions**, trained so that, once learned, it maps a new input function to its output function in a single fast forward pass, *at any resolution you ask for*.

```mermaid
flowchart LR
    A["input function a(x)<br/>temperature, wind, pressure<br/>at every place x, today"] -->|"neural operator G_θ"| U["output function u(x)<br/>the same quantities<br/>tomorrow"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class A,U io;
```

Read it as: feed in *a whole field*, get back *a whole field*. Here $x$ is a place on the map, $a$ is the input field and $u$ is the output field. The learned object $G_\theta$, the operator with its trainable parameters $\theta$, stands in for something that classically would have required solving a differential equation from scratch every time. Train it once on many (input field, output field) pairs, and afterward it answers new inputs in milliseconds to seconds instead of hours.

---

## Why a *new* model family: three things ordinary networks cannot do

A natural objection: can't I just flatten the field onto a grid, feed the pixels to a convolutional network, and predict the output pixels? You can, and sometimes it even works, but you lose three properties that define the method and that matter enormously for science.

1. **Resolution invariance (discretization invariance).** A neural operator learns the map between the *underlying functions*, not between fixed-size pixel grids. So you can train on a coarse $64\times 64$ grid and evaluate on a fine $256\times 256$ grid, which is called *zero-shot super-resolution*, because the thing it learned was never tied to the grid. A plain CNN is welded to the resolution it trained on.
2. **Mesh / geometry freedom.** The input can be sampled at scattered, irregular points, which is how real measurements usually arrive: weather stations stand where people put them, not on a neat grid. And the output can be queried at *any* location you like, including ones you never measured.
3. **A map over a whole family of problems.** A classical solver solves *one* instance of an equation for *one* input. A neural operator learns the solution map for the *entire family* at once. Change the input field and the answer comes from one more forward pass, with no re-solving. That is what turns a slow simulator into a fast, queryable surrogate.

Together they let you ask "what if?" cheaply. What if the storm started fifty kilometers further north? What if the wing were a little thicker? A solver starts over for each question, while a trained operator can answer thousands of them in the time the solver needs for one. The same holds for the question we care about most in biology: what happens to the whole tissue if we apply this drug here?

---

## Where this sits relative to what we have already built

This series connects to the rest of the project at a precise and satisfying point. The [Operator World Models](../operator_world_models/index.md) series is also about **operators**, but those are operators on a *finite-dimensional latent state* $z$, where a learned matrix $A_\theta = \exp(M_\theta)$ pushes $z_t$ to $z_{t+1}$. Neural operators are the same spirit lifted one level higher: operators on *infinite-dimensional function spaces*, mapping a whole field to a whole field. One acts on the compressed *state* of a system; the other acts on the system's full *spatial extent*. They are complementary tools: the latent operator for the system's trajectory, the neural operator for its spatial emergence.

You will meet the term **tissue foundry** in later chapters. It is the application that got this series started: a model that takes an intervention applied to a piece of engineered human tissue, such as a drug, and predicts how the whole tissue responds over space and time. The chapters on [DeepONet](02-deeponet.md) and the [Fourier Neural Operator](03-the-fourier-neural-operator.md) each end by asking how well the architecture would suit it.

---

## Reading order

A top-down arc: understand the *idea* and the *interface* first, then meet the two landmark architectures, then the applications.

| Part | Topic | What you get |
|---|---|---|
| **[0 — What is a neural operator?](00-what-is-a-neural-operator.md)** | functions-to-functions; resolution invariance; three mental models | the whole concept with no heavy math; **start here** |
| **[1 — The operator-learning problem](01-the-operator-learning-problem.md)** | function spaces; the solution map $G$; discretization invariance; why it is hard | the precise problem statement, and why ordinary networks do not solve it |
| **[2 — DeepONet](02-deeponet.md)** | the branch/trunk architecture; the operator universal-approximation theorem | the first practical neural operator: how it factorizes "what" from "where" |
| **[3 — The Fourier Neural Operator](03-the-fourier-neural-operator.md)** | spectral convolution; the Fourier layer; zero-shot super-resolution | the workhorse architecture: learning the kernel in frequency space |
| *4 — Neural operators for tissue & PDEs (planned)* | the wave of voltage behind a heartbeat; the equations that describe it (reaction–diffusion); coupling to the world model | one application followed from start to finish (*to be written*) |
| *5 — Training, data, and limits (planned)* | data requirements; sim-to-real; failure modes; the frontier | what it takes to use one in practice (*to be written*) |

> **New to the underlying ideas?** You need only comfort with the idea of a function $f(x)$ and a neural network as a trainable function approximator. Everything else, including function spaces, integral kernels and the Fourier transform, is built up gently, just-in-time, where it is first needed.

---

*Start with [Part 0 — What is a neural operator?](00-what-is-a-neural-operator.md). The two architecture chapters ([DeepONet](02-deeponet.md), [FNO](03-the-fourier-neural-operator.md)) are the payoff; the two conceptual chapters before them are what make the architectures feel inevitable rather than arbitrary.*
