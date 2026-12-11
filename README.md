# ssl-lab

[![Documentation](https://img.shields.io/badge/docs-pleiadian53.github.io%2Fssl--lab-indigo)](https://pleiadian53.github.io/ssl-lab/)

📖 **Documentation site (full math rendering):** <https://pleiadian53.github.io/ssl-lab/>

ssl-lab develops new methods for **generating biological data that can be trusted like measured data**. Generative models already produce convincing images and video. The goal here is the same capability for experiments: given a biological system and an intervention, generate the dataset the experiment would have produced, accurately enough to explore, prioritize and partly replace work that today needs new sequencing runs or extra assays.

The flagship target is **single-cell perturbation data**. Given a population of cells and a genetic perturbation, possibly a combination nobody has run, the model generates the perturbed population: which genes move, by how much, and how much the response varies from cell to cell. The same aim carries to other modalities, including physiological signals, health records and molecular structure.

**Reliable is measured, not assumed.** Generated data are scored on the direction and the size of the effects they predict and on whether the generated populations are calibrated, always against strong references: a model of the same task trained from scratch, and a training-free baseline that a useful generator must beat.

**The method line: self-supervised representations made generative.** The current build starts from JEPA (joint-embedding predictive architectures), a state-of-the-art self-supervised learner that predicts the *embeddings* of masked regions from their context instead of reconstructing raw data. On its own JEPA learns representations and cannot generate. To sample data the lab adds a **prior** over the latent and a **decoder** back to data space, matched to the data's likelihood. JEPA is the starting point because it is the frontier most worth extending, not a fixed commitment: each component is kept only where it earns its place against those references, and the aim is methods at and beyond the state of the art in both self-supervised learning and generative modeling.

A design-space survey of how to make JEPA generative recommends a **conditional flow prior**: generation *given a condition*, such as a perturbation or an intervention, paired with a decoder matched to the data. That conditional architecture is the one shown below.

```mermaid
flowchart LR
    XB(["baseline state x_b"]) --> ENC["JEPA encoder<br/>(frozen)"]
    P(["intervention p"]) --> EMB["embed e(p)"]
    ENC -- "z_b" --> COND["condition<br/>c = (z_b, z_p)"]
    EMB -- "z_p" --> COND
    NOISE(["noise ε"]) --> FLOW["conditional flow prior<br/>v_η(z, t, c)"]
    COND --> FLOW
    FLOW -- "sample z* ~ p(z given c)" --> DEC["decoder z → x<br/>(count-aware / pixel)"]
    DEC --> GEN(["generated sample<br/>given the condition"])

    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class ENC,EMB,FLOW,DEC accent;
    class XB,P,NOISE,GEN io;
```

> The unconditional generative slice is built and verified end to end, and the conditional flow prior, i.e. the `v(z, t, c)` path with classifier-free guidance, is implemented and method-de-risked. The method is modality-agnostic; its applications (single-cell perturbation, digital phenotyping, and more) and the full design space are the **[Generative JEPA series](docs/generative_jepa/index.md)** and [Research directions](#research-directions) below.

This *generative* slice is one of **two complementary extensions of JEPA**; the second makes prediction *active*. Both are laid out under [Research directions](#research-directions).

## Why ssl-lab exists

ssl-lab is a spin-off of its sibling project [genai-lab](https://github.com/pleiadian53/genai-lab) (generative AI for computational biology). It is where new methods for self-supervised and generative modeling are developed and stress-tested, starting from JEPA and the ideas built around it. The core is kept deliberately **modality-agnostic**, so a method proven on one kind of biological data can move to the next through a data adapter. Methods mature here and return to genai-lab as **genomic generative models** that can stand in for, and help plan, real experiments.

## Research directions

JEPA learns by predicting the embeddings of hidden parts of the data from the visible parts. That makes it a strong representation learner, but on its own it can neither generate data nor say what an action would do. ssl-lab extends it in two directions, and the two meet in one model.

```mermaid
flowchart LR
    J["JEPA<br/>predicts the embeddings<br/>of hidden regions"] --> G["1 · Generative JEPA<br/>make the representation<br/>sampleable"]
    J --> A["2 · Action operators<br/>make prediction active"]
    G --> GQ(["What would this experiment<br/>have measured?"])
    A --> AQ(["What happens if we intervene,<br/>and in what order?"])
    GQ --> M["One model that generates<br/>the outcome of an intervention<br/>and plans the intervention"]
    AQ --> M

    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class G,A,M accent;
    class J,GQ,AQ io;
```

| | 1 · Generative JEPA | 2 · Action operators |
|---|---|---|
| **Adds to JEPA** | A prior over the latent and a decoder matched to the data | A learned operator that says *what acted*, not only where to predict |
| **Status** | Method built and verified; sixteen rounds on perturbation response | Theory series written; first tests inside the perturbation study |
| **Start reading** | [Generative JEPA series](docs/generative_jepa/index.md) | [Action operators](docs/action_operator/00-from-actions-to-operators.md) |

### 1 · Generative JEPA: make the representation sampleable

The architecture is the one pictured above: a frozen JEPA encoder, a conditional flow prior that samples latents given an intervention, and a decoder matched to the data's likelihood. A [design-space survey](docs/generative_jepa/index.md) maps four routes to a generative JEPA and explains why the lab chose this one. The unconditional version is verified end to end, with a rich latent and genuinely novel samples. The method does not depend on the modality, so each application is a data adapter:

| Application | What the model generates | Status |
|---|---|---|
| **[Single-cell perturbation response](examples/perturbation_response/README.md)** | The perturbed cell population for a gene combination nobody has measured (Norman 2019 Perturb-seq) | Flagship; sixteen rounds in the [results ledger](examples/perturbation_response/docs/results/index.md) |
| **Digital phenotyping** | A fan of plausible futures for one person under an intervention, for example in diabetes management | Planned; see the [worked example](docs/operator_world_models/05-worked-example-diabetes.md) |
| **Further modalities** | Anything with a data adapter: counts, health-record codes, wearable streams | Surveyed in the [data-modalities primer](docs/generative_jepa/appendix-data-modalities.md) |

**Perturbation response so far.** Every round is scored on the same twenty held-out gene pairs against two references: a conditional NB-VAE trained from scratch, and a training-free reference that adds the two single-gene effects.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/perturbation_response/docs/results/assets/perturbation-progress-dark.svg">
  <img alt="Step chart of delta-correlation by round: the generative pipeline rises from 0.648 to 0.921, the from-scratch NB-VAE from 0.766 to 0.939, and the additive reference sits at 0.961." src="examples/perturbation_response/docs/results/assets/perturbation-progress-light.svg" width="760">
</picture>

- **The bottleneck was the readout, not the transition.** A ceiling analysis showed the transition stage had about 0.03 of room, while the decoder was losing far more. Counting the decoder's library size over the genes it models lifted every model (①).
- **Training the encoder together with the decoder closed most of the gap** (② and ③). The pipeline now scores 0.921 against the NB-VAE's 0.939, and its error on the size of the predicted change, 0.461 against 0.455, is about level.
- **No learned model yet beats adding the single-gene effects** on the mean effect of a pair (0.961). Addition predicts only a mean, though, so for generating calibrated populations of cells the NB-VAE remains the reference to beat.
- **Whether JEPA pretraining helps here is still open.** At full data, the same joint training from random weights does at least as well. The data-scarce setting, where pretraining paid off in the ECG study, is the next test. Separately, a frozen single-cell foundation model (Geneformer) reads held-out cells better than the lab's own encoder.

### 2 · Action operators: make prediction active

JEPA's predictor already acts like an operator on the latent state, but the only thing it is told is *where* or *when* to predict. Telling it *what acted* turns a passive predictor into a world model:

| | Passive JEPA | JEPA with an action operator |
|---|---|---|
| **The predictor is told** | Where or when to predict | Also what acted: a learned transformation of the latent state |
| **It can answer** | What is in the hidden region? | What happens under this intervention? What if we do A, then B? |
| **It becomes** | A representation learner | A world model that rolls futures forward and runs counterfactuals |

The action operator originated in the sibling project [GRL](https://github.com/pleiadian53/GRL), which holds the formalism. ssl-lab develops its methodology through special cases:

- **Perturbation response**, one or two genes activated at once and a single step. The operator is built and tested. It ties a transport flow, its algebra did not predict measured genetic interactions, and at a single step the exponential map, nonlinearity and time dependence add nothing measurable ([round 16](examples/perturbation_response/docs/results/round-16-transition-form.md)). GRL's [Part 4](https://pleiadian53.github.io/GRL/action_operator/04-the-minimum-viable-experiment/) reads these results back against the theory.
- **Digital phenotyping**, next. Interventions on one person arrive in sequence, so operators compose in time and the order of actions becomes something the data can measure.

The operators can be **learned** from data, as in behavioral and health monitoring, or **given** in advance, as the rotations and translations of a molecule are in protein modeling, which the sibling [protein-ml-lab](https://github.com/pleiadian53/protein-ml-lab) takes up. The theory reads in three parts:

1. **[Time-Series JEPA](docs/time_series_jepa/index.md)**: the substrate, JEPA on time series and multimodal channels, with the blind spot that motivates operators. Its first runnable instance is the [ECG rhythm study](examples/ecg_rhythm/README.md).
2. **[Action Operators](docs/action_operator/00-from-actions-to-operators.md)**: the foundation, what an action operator is and why JEPA benefits from one, with a gallery of concrete operators.
3. **[Operator World Models](docs/operator_world_models/index.md)**: the synthesis, a predictor conditioned on what acted, for counterfactual rollouts and composable interventions.

### Where the two meet

The condition a generative JEPA samples under can itself be an action, and the planner in the design survey's fourth route is an action operator. Generating the outcome of an intervention and choosing the intervention then become two uses of one model. Genomics gives a concrete case: first *sense*, locating candidate splice sites in an RNA sequence, then *perturb*, editing the sequence in silico to learn what each site does to splicing.

## The studies

Two applied studies are open to explore. Each is pre-registered, compares its arms within one study, and reports uncertainty with every number. Together they also ask a narrower question: what JEPA pretraining buys over training the same model from scratch.

| | Single-cell perturbation response | ECG rhythm classification |
|---|---|---|
| **Data** | Norman 2019 Perturb-seq, scored on twenty held-out two-gene combinations | PTB-XL, 21,799 twelve-lead ECGs |
| **Question** | Generate the perturbed cell population for gene pairs nobody has measured | Does JEPA pretraining help when few patients are labelled? |
| **Result so far** | The pipeline scores 0.921 against the from-scratch NB-VAE's 0.939 and the additive reference's 0.961; pretraining is not shown to help at full data | With 5% of patients labelled, pretraining adds 0.078 macro AUROC; with every patient labelled, it ties |
| **Try it in seconds** | `python examples/perturbation_response/00_process_norman.py --smoke` | `python examples/ecg_rhythm/00_process_ptbxl.py --smoke` |
| **Start here** | [Study guide](examples/perturbation_response/README.md) · [pipeline walkthrough](examples/perturbation_response/docs/running-the-pipeline.md) · [results ledger](examples/perturbation_response/docs/results/index.md) | [Study guide](examples/ecg_rhythm/README.md) · [results](examples/ecg_rhythm/results/01-jepa-label-efficiency/README.md) |

The smoke runs push a small synthetic dataset through each study's data processing, with no download, so they work straight after installation. The study guides take it from there to the real data.

The two studies have tested different conditions. In the ECG study, pretraining paid off when labels were scarce and stopped mattering when they were plentiful. The perturbation study has only been run at full data, where pretraining is not shown to help; whether it helps when data are scarce is the open test.

## Get started

```bash
git clone https://github.com/pleiadian53/ssl-lab.git && cd ssl-lab
mamba env create -f environment.yml    # or: conda env create -f environment.yml
conda activate ssllab
pip install -e .
```

| Page | What it covers |
|---|---|
| **[Quickstart](docs/project/quickstart.md)** | A five-step run of the whole generative stack in minutes on a laptop, where outputs go, and how to train on a GPU pod |
| **[Repository layout](docs/project/repository-layout.md)** | What lives in `src/`, `examples/` and `ops/`, and how code matures from an example into an application |
| **[Related projects](docs/project/related-projects.md)** | genai-lab, GRL, protein-ml-lab, tabular-icl-lab and NMDiff, and how each connects to this one |
