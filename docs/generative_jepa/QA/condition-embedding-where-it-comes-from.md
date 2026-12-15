# Q&A — Why the baseline and the condition use different mechanisms, and where the condition embedding comes from

This note accompanies [chapter 7](../07-route-b-variational-and-beyond-gaussian.md), which gives JEPA's predictor two inputs: the baseline $z_b = f_\theta(x_b)$, produced by the encoder, and the intervention $z_p = e(p)$, produced by a separate embedding. [Companion 7a](../07a-jepa-two-streams-and-route-b.md) introduces the same pair in its section on the reframe, where the target becomes a different observation. The two vectors come from two visibly different maps, and this note works through why, where the map $e$ comes from, and whether it is learned inside the model.

---

## The question

A conditional JEPA produces two vectors by two different routes. The baseline observation $x_b$, for example an untouched cell's gene counts, goes through the **encoder** $f_\theta$, giving $z_b = f_\theta(x_b)$. The intervention $p$, for example the gene that was switched on or the drug that was added, goes through a separate **embedding** $e$, giving $z_p = e(p)$. The predictor $g_\phi$, with parameters $\phi$, then takes both. Three questions follow:

1. Why two distinct mechanisms at all? Why not run both through the same encoder?
2. Where does the condition embedding $e(p)$ come from? Is it a separate, pretrained network?
3. Can $e$ be learned within JEPA, together with everything else?

**The short answer.** The baseline and the condition go through different maps because they are different kinds of thing: an observed state, read by the encoder that was trained on such states, and a named intervention, which needs its own map from a name to a vector. By default $e$ is a small lookup table learned inside the model, together with the predictor, not an external pretrained network. When the model must reach interventions never seen in training, $e$ can be replaced by an encoder that reads a description of the intervention, such as a drug's structure or a gene's features. The sections below take each part in turn.

---

## Two inputs of two different kinds, so two maps

The asymmetry mirrors a real asymmetry in the data. The two inputs are different *types*, and each needs the map that suits its type.

- **The baseline $x_b$ is a state, an observation.** A control cell's expression profile, an image, a sensor reading: high-dimensional, structured data of the kind the encoder was trained on. The right map is therefore the JEPA encoder $f_\theta$ itself, which was pretrained by self-supervision to turn such observations into points on the map. So $z_b = f_\theta(x_b)$ reuses a map that already exists.
- **The intervention $p$ is an identity, a name.** Which drug? Which gene was switched on? That is a categorical label, not an observation. There is no image of a drug for $f_\theta$ to read, and feeding a drug's name into an encoder of cell states would be a type error. So $p$ needs its own map, from the identity of an intervention to a vector. That map is $e$, and $z_p = e(p)$.

Read together, the design is a matter of types, not duplication: **states go through the state encoder, and interventions through an intervention encoder.** The encoder $f_\theta$ describes what the subject is, and $e$ describes what was done to it. They answer different questions about different objects, so they use different machinery, and the predictor $g_\phi(z_b, z_p)$ combines the two.

Could the two be unified? Only if one had an *observation* of the intervention, such as a drug's molecular structure. But then one would not be reusing the encoder of cells. One would be giving the intervention a proper encoder of its own, for that kind of observation, such as an encoder of molecules. Unification therefore does not merge the two maps into one. It turns $e$ into a richer encoder, which is the subject of the next section.

---

## Where $e(p)$ comes from: three options, the simplest by default

The map $e$ is a design choice, and the options form a ladder from the simplest to the most capable.

**A learned embedding table, the default.** In the simplest and most common form, $e$ is a lookup table with one learnable vector per intervention, just as a word embedding assigns a vector to each token. In code this is `nn.Embedding(num_interventions, d)`, where `num_interventions` is the number of distinct interventions and `d` the length of each vector. The table is initialized at random and **learned together with the predictor** by the same conditional loss. It is not a separate pretrained network. Drug number 7 gets a row of $d$ numbers, and training adjusts that row until $g_\phi(z_b, e(\text{drug 7}))$ predicts the outcomes of drug 7 well.

**An encoder of descriptions, to reach beyond the training set.** Instead of a bare table, $z_p$ can be derived from a *description* of the intervention:

- for drugs, their molecular structure, as a fingerprint or through a pretrained encoder of the compound's graph;
- for genes, features of the gene, such as a graph of known relations between genes, an embedding learned from which genes are active together, or a protein language model applied to the gene's product.

Here $e$ is a feature map, possibly pretrained, followed by a small trainable projection.

**Why one would climb to the second form: unseen interventions.** A lookup table has **no row for an intervention it never saw**. Hand it a new drug and it cannot produce $z_p$, so it cannot predict that drug's effect. An encoder of descriptions maps *any* intervention with a known description to a vector, so it can attempt **zero-shot** prediction for interventions absent from training. That is how methods built to generalize to unseen or combined perturbations work: gene-perturbation models that embed genes through a graph of biological knowledge, for example, or drug models that embed compounds through their molecular structure. The trade-off is plain. The table is simple but works only for interventions seen in training. The encoder of descriptions reaches new interventions but needs a description and an encoder for it.

Between the two sits the construction that the cell experiments of [chapter 11](../11-application-computational-biology.md) use. The table has one vector per *gene*, and a pair of genes is described by the sum of its two vectors. A pair that was never measured can then be described, as long as each of its genes was seen in some other experiment. It reaches unseen combinations of seen genes, though not genes that never appeared at all. [Chapter 9](../09-conditional-flow-prior.md) discusses this choice in the paragraph "How to write down a perturbation".

```mermaid
flowchart LR
    P["intervention p<br/>(a drug, a gene switched on)"] --> CH{"how is p described?"}
    CH -->|"just an identity"| TAB["lookup table<br/>nn.Embedding"] --> ZP["z_p"]
    CH -->|"a structure / features"| ENC2["descriptor encoder<br/>(fingerprint / graph / PLM) + projection"] --> ZP
    note["table: simple, in-distribution only<br/>descriptor: zero-shot to unseen interventions"]
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class P,ZP io;
    class TAB,ENC2 accent;
```

---

## Yes, $e$ is learned within the model

To answer the third question directly: the condition embedding is **learned inside the model**, not imported as a finished external artifact. In the table form, $e$ is trained together with the predictor $g_\phi$ by the conditional objective. In the descriptor form, the pretrained *features* may be kept fixed, but the projection that turns them into $z_p$ is still trained together with the rest. Either way, $e$ is a part of the conditional JEPA, optimized end to end with the loss.

What *is* true, and is probably the source of the impression of two mechanisms, is that the two maps have **different training histories**:

- $f_\theta$ is **pretrained** by self-supervision on states, as in [chapter 1](../01-the-jepa-encoder.md). During conditioning it can be kept fixed, as a clean and reusable representation, or trained further together with the decoder, and chapter 11 compares the two;
- $e$ is **learned during the conditional phase**, because the identity of an intervention acquires meaning only once there are outcomes to align it with.

So the two mechanisms are really one model with two parts, trained at different times for different kinds of input. Nothing is handed to a black box unless one *chooses* the descriptor form for its reach to new interventions, and even then the connecting projection is learned in the model.

---

## A further step: the intervention as an operator

In the design above, the condition is a **vector** that the predictor takes alongside $z_b$: concatenate the two, then predict. A richer alternative lifts the intervention from a vector to an **operator** that acts on the baseline point, schematically $z' = \Theta(p) z_b$, where $\Theta(p)$ is a matrix built from the intervention and $z'$ is the predicted outcome. The intervention then becomes a learned transformation of the state rather than a side input. That changes what $z_p$ *is*, a transformation rather than a coordinate, and it buys composability and a structure that can be inspected, at the cost of a stronger modeling commitment. [Chapter 10](../10-route-d-world-model-planning.md) uses this form in "Operators with structure", and the [Operator World Models](../../operator_world_models/index.md) series develops it in depth. For Route B, the condition-vector design of chapter 7 is the simpler place to start.

---

*Back to [chapter 7, a predictor that knows its uncertainty](../07-route-b-variational-and-beyond-gaussian.md), and [companion 7a, JEPA's two streams](../07a-jepa-two-streams-and-route-b.md). Related: [chapter 11, cells](../11-application-computational-biology.md), where generalizing to unseen pairs of perturbations is the benchmark. Symbols: the [notation reference](../notation.md).*
