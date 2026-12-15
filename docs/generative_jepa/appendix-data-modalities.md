# Appendix — A primer on the data modalities (for readers without a biology background)

*Optional background. The series uses biological and health data as worked examples, and this page explains those kinds of data from scratch so that the examples make sense. If you already know single-cell RNA sequencing, medical codes in health records, or the streams of wearable sensors, you can skip it. The machine-learning ideas of the series do not depend on anything here. Only the examples that illustrate them do.*

The design space of a generative JEPA does not depend on the kind of data. The routes deal with maps, priors and decoders, not with what the data are. Abstract routes are hard to learn from, though, so the chapters anchor each idea in a concrete setting: single-cell gene expression, for the count decoder of [chapter 6](06-route-a-latent-decoder-head.md) and the cell experiments of [chapter 11](11-application-computational-biology.md), and continuous health monitoring, for the person with diabetes of [chapter 12](12-application-digital-phenotyping.md). Those settings come with vocabulary that a reader from machine learning may not have met. This page supplies the minimum, in plain terms, and points back to where each piece is used.

---

## Single-cell RNA sequencing: gene counts, dropout, library size

**In one sentence.** A single-cell RNA sequencing experiment, scRNA-seq for short, measures how active each **gene** is in each individual **cell**, and it does so by counting molecules.

Here is what that means. Every cell contains messenger RNA, short-lived copies of its genes, and the number of copies of a given gene is a proxy for how strongly that gene is switched on. The instrument captures these molecules and counts them. So one cell becomes a long vector of **counts**, one whole number of zero or more for each of roughly 20,000 genes. A whole experiment is a large matrix, with cells as rows, genes as columns and counts in the entries.

```mermaid
flowchart LR
    CELL["one cell"] --> CAP["capture + count transcripts"]
    CAP --> VEC["count vector<br/>[gene_1: 0, gene_2: 5,<br/>gene_3: 0, …, gene_20k: 2]"]
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class CELL,VEC io;
    class CAP accent;
```

Three properties of that count vector decide how it should be modeled, and they are why chapter 6, in "A decoder that knows what it is drawing", replaces a decoder trained with squared error by one that returns a distribution over counts.

- **Counts are whole numbers and never negative.** A cell cannot have $-3.2$ molecules of a gene. A model that predicts arbitrary real numbers is already speaking the wrong language.
- **They are overdispersed.** Across cells, the count of a gene varies far more than a simple counting process would predict: the variance greatly exceeds the mean. The simple counting process here is the Poisson distribution, whose variance equals its mean. The **negative binomial** distribution, NB for short, was made for counts like these. It has a mean and a separate number that controls how widely the counts spread around it, so the variance can run high. [Companion 6b](06b-the-count-likelihood.md) derives its formula.
- **Most entries are zero.** Typically more than 90% of the entries are zero, and many of those are technical zeros: the gene was active, but none of its molecules happened to be captured. These missed molecules are called **dropout**, and they are an artifact of the measurement, not biology. The **zero-inflated** negative binomial, ZINB, adds an explicit probability of an extra zero to model this excess.

One more practical term is the **library size**. Different cells yield different total counts for purely technical reasons, because more molecules are captured from some cells than from others. The library size $\ell$ of a cell is its total number of captured molecules. Because this total is a technical nuisance, models separate two things: the shape of a cell's expression, a profile over genes whose shares add up to one, and how deeply the cell was sequenced, which is $\ell$. The mean count of each gene is then rebuilt as its share times $\ell$. That is the construction of chapter 6, where a softmax produces the shares and the library size scales them, and [companion 6a](06a-rate-library-size-and-counts.md) works it through in numbers for one small cell. Chapter 6 also shows why the total has to be counted over the same genes that the model covers.

### The perturbation setup

Much of the biology in this series is about **perturbations**, so here is the whole setup from scratch, assuming no prior exposure to it. You start with a **baseline** cell, also called a control cell, represented by its vector of gene counts, and you **apply something** to it: switch a gene off, switch a gene on, add a drug, or some combination. The experiments of chapter 11 switch genes on with CRISPR activation. The cell responds, and you measure it; call the result the **perturbed** cell. Three facts make this a generative problem rather than a lookup.

- **The task is prediction.** The models of this series aim to predict the perturbed cell from the baseline cell and the perturbation, without running the experiment. Put plainly, the question is: given this control cell and this perturbation, what does the cell become? That is conditional generation, from a baseline and a perturbation to the expression of a perturbed cell.
- **The response is a population, not a point.** Apply the same perturbation to many genetically identical cells and they respond differently, because biology is noisy. So the target is a whole **distribution** of perturbed cells that captures how cells differ from one another. That is why a model that returns one profile is not enough, the first gap of [chapter 5](05-two-gaps-four-routes.md).
- **What is scored is the change.** Comparing perturbed cells with baseline cells, gene by gene, gives the change in expression, called **differential expression**. The direction and size of that change are the perturbation's **effect**. Chapter 5 explains in "What makes a good answer" why the change, rather than the state after the perturbation, is the hard and important target, and why a model can describe cells well and still miss it.

An inverse use appears in chapter 11, in "Choosing experiments by planning". Instead of asking what a perturbation does, one asks **which** perturbation would push a cell toward a desired target state, for example toward a healthy cell type. That is a search over perturbations, the planning route of [chapter 10](10-route-d-world-model-planning.md) with a plan one step long.

> **A fuller treatment.** This series takes the perturbation example only as deep as the generative machinery needs. For a standalone guide to perturbation modeling, see the [genai-lab perturbation-prediction guide](https://github.com/pleiadian53/genai-lab/blob/main/docs/applications/perturbation_prediction.md). It covers datasets such as Perturb-seq, the established baselines scGen, CPA, GEARS and scPPDM, and the progression from VAEs through JEPA to diffusion. It is an optional reference, not a prerequisite.

### A tiny worked example

Here are three genes, one control cell and one perturbed cell, in raw counts:

| | gene A | gene B | gene C | library size $\ell$ |
|---|---|---|---|---|
| control | 8 | 0 | 40 | 48 |
| perturbed | 9 | 0 | 120 | 129 |

In raw counts, gene C tripled, gene A barely moved, and gene B reads zero in both cells, which is likely dropout. But the perturbed cell also yielded almost three times as many molecules in total, 129 against 48, so much of that rise is depth rather than biology. Comparing shares of each cell's total removes the depth. Gene C goes from $40/48 \approx 0.83$ to $120/129 \approx 0.93$ of the cell, and gene A from $8/48 \approx 0.17$ to $9/129 \approx 0.07$. Relative to the rest of the cell, C rose and A fell. The effect a good model must predict is that change in the profile, not merely that the perturbed cell still looks broadly like its baseline. This is why raw counts are normalized before they are compared, and why the decoder of chapter 6 predicts shares and takes the library size as given.

---

## Electronic health records: medical codes as a language

**In one sentence.** An electronic health record, EHR for short, turns a patient's clinical history into a sequence of **timestamped codes**, and that sequence can be treated like a sentence in a language.

When a clinician records a diagnosis, a prescription or a lab result, it is logged against a standard vocabulary: **SNOMED** for diagnoses, **RXNORM** for drugs and **LOINC** for lab tests. Each event is a code with a date. A patient thus becomes a chronological list of coded events. The list is sparse, because events happen only at visits, irregular, because there is no fixed clock, and symbolic, because it consists of codes rather than measurements. The sibling project [`ehr-sequencing`](https://github.com/pleiadian53/ehr-sequencing) treats such a list the way a language model treats text: codes are the words, and a patient's history is a document.

Here is a slice of the record of a patient with diabetes, in the format used by the [worked example on diabetes](../operator_world_models/05-worked-example-diabetes.md) of the Operator World Models series:

```
2024-01-15:  [LOINC:4548-4, SNOMED:44054006, RXNORM:860975]
2024-06-15:  [LOINC:4548-4, LOINC:2339-0]
```

`LOINC:4548-4` is an HbA1c test, which measures average blood glucose over about three months. `SNOMED:44054006` is type 2 diabetes. `RXNORM:860975` is a glucose-lowering drug, and `LOINC:2339-0` is a blood glucose result. The stream carries what the health system already knows about the patient: diagnoses, every drug started or stopped, every lab. It enters a model as one symbolic kind of data alongside the dense sensor streams described next.

---

## Wearable and continuous-monitoring streams

**In one sentence.** Wearables and medical sensors produce dense physiological time series, sampled continuously, and these are the raw material of **digital phenotyping**, following a person's health through the devices they carry.

The streams used in chapter 12 and in the worked example on diabetes include a **continuous glucose monitor**, CGM for short, which reads blood sugar every five minutes; an insulin pen or a phone on which doses are logged; and a watch that tracks steps, heart rate and sleep. A scale that logs weight is another example. These streams are dense but **heterogeneous**, with very different sampling rates, **irregular**, and **often missing**, because people take the watch off. Taking that irregularity as the native input, rather than forcing everything onto a clean grid first, is itself part of the modeling problem.

Real glucose and health-record data are **protected health information**. Working with identifiable data requires de-identification, consent or a waiver, approval by an ethics board, and secure handling. The health examples of this series use a simulated body and the open, de-identified [HUPA-UCM dataset](https://data.mendeley.com/datasets/3hbcscwz44/1), which chapter 12 draws on. What a model learns from them can suggest hypotheses about how a body responds. It is not medical advice.

---

## Where these show up in the series

| Kind of data | Introduced here for | Used in |
|---|---|---|
| **Single-cell gene counts** | the count decoder and the effect of a perturbation | [chapter 6](06-route-a-latent-decoder-head.md), [chapter 5](05-two-gaps-four-routes.md), [chapter 11](11-application-computational-biology.md) |
| **Medical codes in health records** | the symbolic history of a patient | the [worked example on diabetes](../operator_world_models/05-worked-example-diabetes.md) |
| **Wearable and glucose streams** | dense physiological monitoring | [chapter 12](12-application-digital-phenotyping.md), the [worked example on diabetes](../operator_world_models/05-worked-example-diabetes.md) |

---

*Series home: [Generative JEPA](index.md). Back to [Part 6, a decoder on the latent](06-route-a-latent-decoder-head.md).*
