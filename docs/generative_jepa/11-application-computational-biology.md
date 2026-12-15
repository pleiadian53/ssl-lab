# Part 11 — Cells: one action at a time

*The toolkit of Part II, assembled into one model and put to work on a real question from biology: what happens to a cell when two of its genes are switched on? Seventeen rounds of experiments show what each part contributes.*

A cell's state can be read by counting the messenger molecules of each of its genes, a few thousand numbers per cell. The [data primer](appendix-data-modalities.md) explains the measurement. In a **Perturb-seq** experiment one changes something in each cell, for example switches on a particular gene with CRISPR activation, and then reads the state of thousands of such cells one by one. The question is whether a model can predict the outcome of an experiment that was not run.

The dataset we use, from Norman and colleagues (2019), switched on single genes and pairs of genes in a line of leukemia cells. 105 genes give 5,460 possible pairs, and 131 pairs were measured. Most pairs will never be measured, so a model that predicts unmeasured pairs well would let a laboratory choose which experiments are worth running.

![Left: a triangle of 5,460 possible gene pairs, of which 131 have been measured. Right: for IGDCC3 and ZBTB25, a pair held out of training, the activity of four genes in untouched, generated and measured cells. The generated cells move in the same direction as the measured ones, usually by less.](../images/perturbed-population.svg)

***Figure 1.** The question. Twenty of the measured pairs are held out of training and predicted. On the right, one of them: the generated cells move in the same direction as the measured ones.*

In the language of this series this is one action, applied once. An untouched cell is the state, switching on a pair of genes is the action, and the answer is a population of perturbed cells. There is no sequence and no plan, which makes it the cleanest test of Part II.

## The assembled model

Each part of the model is a chapter of this series.

```mermaid
flowchart LR
    CELL["untouched cell<br/>(gene counts)"] -->|"encoder f_θ"| ZB["its point<br/>on the map"]
    PERT["the two genes<br/>switched on"] -->|"embedding"| C["condition c"]
    ZB --> FLOW["conditional flow<br/>chapter 9"]
    C --> FLOW
    FLOW -->|"draw again and again"| ZP["points of<br/>perturbed cells"]
    ZP -->|"count decoder<br/>chapter 6"| OUT["a population of<br/>perturbed cells"]
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class FLOW,ZP accent;
    class CELL,ZB,PERT,C,OUT io;
```

**The map.** An encoder turns the counts of 5,000 genes into a point with 256 coordinates. The JEPA version learns it as in [chapter 1](01-the-jepa-encoder.md), with genes in the place of image patches: hide some genes of a cell, and predict the embedding of the hidden ones from the rest.

**The condition.** Each gene has a learned embedding, and a pair of genes is described by the sum of the two. A pair that was never measured can still be described, as long as each of its genes was seen in some other experiment.

**The flow.** A conditional flow, as in [chapter 9](09-conditional-flow-prior.md), carries the point of an untouched cell to where that cell would be after the perturbation. Each draw takes a different untouched cell, so the result is a cloud of points rather than one point. This closes the first gap of [chapter 5](05-two-gaps-four-routes.md).

**The decoder.** A negative binomial decoder, as in [chapter 6](06-route-a-latent-decoder-head.md), turns every point into gene counts, using the cell's total count to set the scale. This closes the second gap.

## How we score a prediction

A prediction is a population of cells, and a measurement is another. They can agree in several ways, and a model can be good in one and poor in another, so we score each separately. The [chapter on metrics](../experimental-method/02-evaluation-metrics.md) of the methodology series explains every score with pictures.

- **The direction of the change.** For each held-out pair, take the average change of the 20 genes that the perturbation moved most, predicted and measured, and compute the correlation between the two. This correlation, written $\Delta r$, is $1$ when every gene moves in the right proportion to the others. It is the score the field reports most often.
- **The size of the change.** The correlation does not notice if every gene moves by half the right amount. The size-aware error $e_p$ is the distance between the predicted and the measured change, divided by the size of the measured change. A perfect prediction scores $0$, and predicting no change at all scores $1$.
- **The population.** Do the generated cells vary as much as real ones do, and in the same genes? **Coverage** asks, gene by gene, what share of the real held-out cells fall within the range where the model puts 80% of its cells, with $0.80$ as the target. The **spread correlation** compares how much each gene varies across generated and real cells. The **energy distance** measures how far apart the two clouds of cells are as a whole, and lower is better.

Two references give these numbers a scale. The **additive reference** needs no training: it predicts a pair by adding the measured effects of its two genes, each switched on alone. It predicts one average profile and no population. The **conditioned NB-VAE** is a conditional variational autoencoder trained from scratch on the same cells, the standard model of the field in its strongest form.

## What the experiments taught

The same twenty held-out pairs have been scored in every round since the first. The table shows the full pipeline with five different maps, beside the two references.

| The map, or the model | $\Delta r$, higher is better | $e_p$, lower is better | Coverage, target 0.80 | Spread correlation | Energy distance |
|---|---|---|---|---|---|
| 256 principal components | 0.925 | 0.442 | 0.785 | 0.661 | 0.500 |
| Encoder trained with the decoder, from a random start | 0.921 | 0.461 | 0.811 | 0.738 | 0.478 |
| JEPA encoder trained further with the decoder | 0.900 | 0.472 | 0.797 | 0.701 | 0.564 |
| Geneformer V2, frozen, projected to 256 | 0.866 | 0.539 | 0.761 | 0.680 | 0.750 |
| JEPA encoder, frozen | 0.830 | 0.578 | 0.774 | 0.673 | 0.895 |
| Conditioned NB-VAE, trained from scratch | 0.939 | 0.455 | 0.776 | 0.819 | 0.355 |
| Additive reference | 0.961 | 0.289 | | | |

Four findings stand out.

**The decoder decides as much as the map.** A count decoder has to know how many molecules were counted in a cell, because a cell with twice the count shows every gene twice as often. Counting that total over the genes the decoder actually models, instead of over all measured genes, raised every model that has a decoder, the conditioned NB-VAE from 0.858 to 0.939 in $\Delta r$. [Companion 6b](06b-the-count-likelihood.md) shows where the total enters the likelihood.

**For one action with plenty of data, the map need not be learned.** Principal component analysis describes each cell by 256 weighted sums of its genes, computed directly from the training cells in a few minutes. With the same flow and decoder, it does as well as the best learned encoder. The frozen JEPA encoder is behind on 19 of the 20 pairs. A simple test of the maps on their own, before any flow is trained, points the same way.

![Two probes on four sets of vectors. Which genes were switched on: JEPA encoder 8.8% of cells labeled correctly, the same encoder untrained 8.0%, random sums of genes 12.8%, principal components 28.0%. What switching them on does: 0.85, 0.89, 0.91 and 0.94.](../images/probe-floors.svg)

***Figure 2.** A linear model reads two things off each map. Simple maps without any training are hard to beat on this question.*

**Training the map together with the decoder improves the populations.** When the encoder is trained jointly with the decoder, the generated cells vary more like real ones: coverage reaches 0.81 and the spread correlation 0.74, against 0.79 and 0.66 for principal components. Starting this training from the JEPA encoder or from random weights ends in about the same place.

**Adding the two single effects is a strong guess for the average.** No learned model has yet predicted the average change of a pair better than the additive reference, in direction or in size. What the learned models add is the population: the variety among cells, which the additive reference does not describe at all. The [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) has every round, with the settings and the confidence intervals.

## What this says about JEPA

These results fit what one would expect from the setting. JEPA's objective is to predict, from what is visible, what is hidden. Its value shows where that skill is needed: where labeled examples are few, and where a model has to look ahead through several steps. In this benchmark neither holds. There is a single step from untouched to perturbed, and nearly a hundred thousand cells to train on. A map that keeps the largest directions of variation in the data, which is what principal components do, has everything the flow needs.

The same encoder design does help elsewhere. On heart recordings, where diagnoses are known for only a few patients, pretraining an encoder the JEPA way and then fine-tuning it raised the area under the ROC curve by 0.078 when labels were available for 5% of the patients, and the advantage shrank to nothing when every patient was labeled ([the ECG study](https://github.com/pleiadian53/ssl-lab/blob/main/examples/ecg_rhythm/README.md)). Few labels is one of JEPA's natural settings. Sequences of actions are the other, and they are the subject of [chapter 12](12-application-digital-phenotyping.md).

The shape of the transition carries a similar message. In this one-step setting, a plain affine map $z' = (I + M) z + b$, written with the identity matrix $I$, a matrix $M$ and a vector $b$, predicts as well as the exponential form $\exp(M) z + b$ of [chapter 10](10-route-d-world-model-planning.md) and as well as a nonlinear network. With one step, the structure of the operator has nothing to act on. With a sequence of steps, it decides whether a model can learn that the order of actions matters.

## Choosing experiments by planning

The forward model answers "what does this pair do?". The question a laboratory cares about is often the reverse: which pair would move these cells toward a state we want, for example toward a healthy cell type? That is [Route D](10-route-d-world-model-planning.md) with a plan of length one. Encode the target state as $z_{\mathrm{goal}}$, let the model predict the population for every candidate pair, and rank the pairs by how close their predicted cells come to the goal. With 5,460 pairs the search can try all of them. With triples of genes, or doses of drugs, it would need the cross-entropy method of chapter 10.

Whatever the search proposes is a hypothesis for the bench. The model has learned which changes tended to come with which perturbations in the measured cells, and a pair whose predicted effect looks best may be one the model understands least. The experiments chosen this way are also the ones that teach the model the most when their results come back.

## In code

| Piece | Where |
|---|---|
| The pipeline, step by step | [`examples/perturbation_response/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/perturbation_response), with the [guide to running it](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/running-the-pipeline.md) |
| The method in depth | [Conditional flow JEPA](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/conditional-flow-jepa/index.md) |
| Every experiment, with settings | [The results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) |
| How to judge a generated population | [The methodology series](../experimental-method/index.md) |

---

*Previous: [Part 10, planning with a world model](10-route-d-world-model-planning.md). Next: [Part 12, a person, actions in sequence](12-application-digital-phenotyping.md).*
