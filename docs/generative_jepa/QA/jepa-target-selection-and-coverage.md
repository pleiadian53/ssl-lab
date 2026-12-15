# Q&A — How JEPA chooses its prediction targets, and whether they cover the whole input

This note accompanies [chapter 1](../01-the-jepa-encoder.md), which hides a random subset of an image's patches and asks the model to predict their embeddings. It looks more closely at how the hidden patches are chosen: how many there are, how they are picked, and whether the visible and the hidden patches together cover the whole input. [Companion 7a](../07a-jepa-two-streams-and-route-b.md) returns to the same split when it rebuilds JEPA for Route B.

---

## The question

When JEPA trains, it splits an input into a part the encoder *sees* and a part it must *predict*. Three questions follow:

1. Does JEPA predict a **single** hidden patch, or a set of them? And if a set, is it a random pick?
2. What are the patches the encoder is given called, as opposed to the hidden ones?
3. Do the given and the hidden patches together make up the **whole** input, or can some patches be left over, belonging to neither?

**The short answer.** JEPA predicts several hidden regions, not one. The split into visible and hidden patches never puts a patch in both, but it need not cover every patch. A simple split that assigns each token to one side covers everything, while the standard block scheme for images, I-JEPA, leaves some patches unused at each step. The sections below explain each part.

As a running example we take an image cut into a $14 \times 14$ grid, $196$ patches in all, each a token the encoder can take in. Chapter 1 used a coarser $4 \times 4$ grid on small digits, and the ideas are the same.

---

## Two named sets: context and target

First the vocabulary, because the loose word "visible" hides a precise split. In each training step, every patch that takes part plays one of two roles:

- **Context**, the visible set: the patches fed to the **online encoder** $f_\theta$, the network being trained. Call this set $C$.
- **Target**, the hidden set: the patches held back, whose embeddings the model must predict. Call this set $T$. Their embeddings come from the **target encoder** $f_{\bar\theta}$, a slowly moving average of the online encoder, and the predictor must reproduce them from the context alone.

Chapter 1 writes $x_{\mathrm{ctx}}$ for the context patches and $\mathrm{tgt}$ for the positions of the target. Both sets belong to training. They are not a split into training and test data but two *roles within one step*: $C$ is what the online encoder sees, and $T$ is the goal that the target encoder provides. The loss pulls the predicted embeddings of the target toward those of the target encoder, on the map:

$$
\mathcal{L} = \mathrm{SmoothL1}\Big( g_\phi\big(f_\theta(x_C), T\big), \mathrm{sg}\big(f_{\bar\theta}(x)_T\big) \Big).
$$

Here $x$ is the whole input and $x_C$ its context patches. The predictor $g_\phi$, with parameters $\phi$, receives the embeddings of the context and the positions in $T$, which tell it *where* to predict. The target encoder sees the whole input, and $f_{\bar\theta}(x)_T$ keeps its embeddings at the positions in $T$. SmoothL1 is the distance of chapter 1, which behaves like a squared error for small differences and like an absolute error for large ones, and $\mathrm{sg}$ is the stop-gradient, which holds the target fixed so that it is not adjusted to make the task easier. In short: one subset is encoded, another is hidden, and the predicted embeddings of the hidden subset should match the target encoder's embeddings of the same patches.

---

## Not one patch: usually several, and how they are chosen matters

The hidden set $T$ is almost never a single patch. In the standard recipe for images, **I-JEPA** (Assran and colleagues, 2023), the targets are **several contiguous blocks**, typically about **four**. Each is a rectangle of many patches, covering a random share of roughly 15 to 20% of the image, with a random aspect ratio. The context $C$ is then one **large** block, covering roughly 85 to 100% of the image, with every patch that overlaps a target block **removed**, so that $C$ and $T$ never share a patch.

On our $14 \times 14$ image, one target block at about 17% of the image is on the order of 30 patches. With several such blocks, the hidden set is a sizable minority of the 196, and the context is most of what remains. The picture is not "predict one random patch" but "predict a handful of hidden blocks from one large context".

Is the pick random? Yes, but the **geometry** of the randomness is a real design choice:

- **Block masking**, as in I-JEPA, hides whole contiguous regions. This forces prediction of meaning: to fill a contiguous hole, the model must infer what is there rather than interpolate the texture of its neighbors. I-JEPA's own ablations show that this matters a great deal for images.
- **Scattered masking** hides individual patches at random. It is easier, and weaker for images, because a missing patch can often be guessed from the patches next to it.

Which is right depends on the kind of data. Blocks make sense only when tokens have neighbors, as image patches and the small space-time tubes of video do. For tokens with no spatial neighbors there are no blocks to form, so scattered masking is the natural choice. Tokens that each hold a group of genes of a single cell are an example, since the grouping of genes has no geometry. This is why the number and shape of the targets is a setting to choose, not a constant.

The project's implementation, in [`src/ssllab/jepa/masking.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/jepa/masking.py), uses scattered masking by default. It draws a random permutation of the tokens, holds out the first `n_target` of them as $T$, keeps the rest as $C$, and shares one split across the whole batch. The digits of chapter 1 and the single-cell encoder of [chapter 11](../11-application-computational-biology.md) use it. It is a stripped-down relative of I-JEPA's block masking, suited to tokens without spatial structure and short enough to read in a few lines. For ordered sequences such as heart recordings, the same module hides contiguous spans instead. In a nearly periodic signal, a scattered hidden token can be interpolated from its neighbors, while a hidden span that covers a whole beat cannot.

---

## Do context and target cover the whole input?

The answer has two parts.

**They never overlap.** A patch is either encoded as context or hidden as a target, never both. JEPA explicitly removes every target patch from the context, because otherwise the model could see the answer it is meant to predict. So $C \cap T = \varnothing$, where $\varnothing$ is the empty set, always.

**Whether together they cover the whole image depends on the scheme.**

- **An exact split**, like this project's split of tokens, assigns every token to exactly one of $C$ or $T$, so $C \cup T$ is all 196 patches and nothing is left over. With `n_target = 12` out of, say, 50 tokens, 12 are hidden and 38 form the context, covering everything.
- **Standard I-JEPA**, with one large context block and several target blocks, does not. Its context is a *single rectangle* covering 85 to 100% of the image, not "all patches except the targets". So a patch that lies **outside the context block and outside every target block** is simply **unused in that step**, a genuine leftover. With a context covering the whole image there are no leftovers. With a smaller context there generally are.

So the two sets do not have to tile the whole image. They never overlap by construction, but whether they also cover everything is a property of the masking scheme: always in the simple split of tokens, and generally not in I-JEPA, where leftover patches are normal.

```mermaid
flowchart LR
    subgraph IMG["the 196 patches"]
      C["context C<br/>(encoded by f_θ)"]
      T["target T<br/>(held out, encoded by f_θ̄)"]
      L["leftover<br/>(unused this step)"]
    end
    note["never overlapping (C ∩ T = ∅);<br/>covering everything only in the exact split;<br/>I-JEPA leaves a leftover region"]
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class C,T io;
    class L accent;
```

---

## What is fixed, and what is a setting

Some things are part of the JEPA template, and others are settings tuned for each kind of data.

- **Fixed by the template.** There are usually **several** hidden targets, chosen at random and removed from the context, and their target embeddings come from the slowly moving **target encoder** applied to the input. Context and target never overlap.
- **Settings to choose.** How many targets, how large, blocks or scattered tokens, how much of the input the context covers, and therefore whether leftovers exist. These choices change the quality of the map JEPA learns, and they depend on the kind of data, which is why an implementation exposes them as parameters rather than fixing one choice.

---

*Back to [chapter 1, the JEPA encoder](../01-the-jepa-encoder.md). Related: [companion 7a, JEPA's two streams](../07a-jepa-two-streams-and-route-b.md). Symbols: the [notation reference](../notation.md).*
