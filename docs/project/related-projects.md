# Related projects

ssl-lab sits in a small group of related repositories. Each one owns a different piece of the same research program, and methods move between them as they mature.

| Project | Relationship | In one line |
|---|---|---|
| [genai-lab](https://github.com/pleiadian53/genai-lab) | Parent | Generative AI for computational biology; methods proven here return there |
| [GRL](https://github.com/pleiadian53/GRL) | Origin of the action operator | Generalized reinforcement learning, where an action is a transformation the agent constructs |
| [protein-ml-lab](https://github.com/pleiadian53/protein-ml-lab) | Sibling, early work | Protein modeling and design, where the operators are known in advance |
| [tabular-icl-lab](https://github.com/pleiadian53/tabular-icl-lab) | Sibling, early work | Tabular foundation models and in-context learning as small-data references |
| [NMDiff](https://github.com/pleiadian53/nmdiff) | A different branch of self-supervised learning | The labeling function itself becomes the hypothesis to learn |

## genai-lab

The parent project, focused on generative AI for computational biology. ssl-lab was spun off from it to develop and stress-test new self-supervised and generative methods. Methods mature here and return to genai-lab as genomic generative models that can stand in for, and help plan, real experiments.

## GRL

GRL (Generalized Reinforcement Learning) is where the action operator originated. It treats an action as a transformation of the state that the agent constructs, rather than a label it picks from a menu, and it holds the formalism: the [action-operator series](https://pleiadian53.github.io/GRL/action_operator/01-the-grl0-gap/), which runs from the original paper's parametric actions to operators composed in an algebra. ssl-lab develops that idea's methodology through special cases, perturbation response first and digital phenotyping next, and GRL's [Part 4](https://pleiadian53.github.io/GRL/action_operator/04-the-minimum-viable-experiment/) reports what those experiments returned to the theory.

## protein-ml-lab

New methods for protein modeling and design across the protein-ML stack: ESM, the AlphaFold lineage, RFdiffusion, ProteinMPNN and Chroma. It is the natural home for the action operator's **given** pole. There the operators are the rotations and translations of a molecule in 3D space, genuine elements of the group SE(3) known in advance, so equivariance is demanded rather than learned. Frame-based structure prediction and generation, such as AlphaFold's residue frames and the flows of FrameDiff and RFdiffusion, are operators on SE(3) made literal.

The contrast with ssl-lab is the point. Here the operators are **learned** from data; in protein-ml-lab they are **known in advance**. These are the two ends of one dial between expressiveness and built-in structure, worked on in two sibling repositories.

## tabular-icl-lab

Tabular foundation models and in-context learning, with TabPFN at the center, applied to computational biology as strong small-data references, evaluation probes and carriers of domain priors. Its first route asks whether a tabular in-context learner can predict what additivity misses in ssl-lab's perturbation study: the part of a gene pair's effect that adding the two single-gene effects gets wrong.

## NMDiff

NMDiff is a distinct branch of self-supervised learning, outside the three classical families:

- **Contrastive** methods such as SimCLR and CLIP,
- **predictive** methods such as BERT, GPT and MAE,
- **self-distillation** methods such as BYOL and DINO

all share one structural property: the labeling function `T` that turns raw data into training targets is fixed, and only the encoder is learned. NMDiff promotes `T` itself to a hypothesis `L(·; θ)` parameterized by domain knowledge, and optimizes it jointly with the downstream classifier through an outer-loop criterion, the AUC across views. The labeling function is not a hyperparameter; it *is* the scientific hypothesis. Call it **hypothesis-driven self-supervised learning**.

Its application is the efficiency of nonsense-mediated decay of transcripts, where ground-truth labels do not exist, but the pattern carries to any label-scarce setting in which domain knowledge can parameterize candidate labelings. Among recent work that learns the supervision signal itself, including self-improving SSL, learned augmentations and programmatic weak supervision, NMDiff is the interpretable, low-dimensional instance driven by domain knowledge.
