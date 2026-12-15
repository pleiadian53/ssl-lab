# Part 6a — From rate to counts: composition, library size, and the NB mean, worked through

*A close-up of the count decoder from [chapter 6](06-route-a-latent-decoder-head.md). One small cell of six genes is followed from the decoder's output to a sampled count vector, and the arithmetic shows why the decoder splits a count into a share and a total.*

Chapter 6 builds its count decoder in one line: the decoder returns a share $\rho_g$ for every gene $g$, the shares add up to one, and multiplying them by the cell's library size $\ell$ gives the mean count $\mu_g = \ell \rho_g$ of a negative binomial. That line contains a modeling decision. It keeps the biological composition of the cell apart from the technical depth to which the cell was sequenced. The decision is easier to see in numbers than in symbols, so this page works one example from beginning to end. It uses only the vocabulary of the section *A decoder that knows what it is drawing* in [chapter 6](06-route-a-latent-decoder-head.md): the mean $\mu$, the dispersion $\kappa$, the library size $\ell$ and the shares $\rho$.

The page goes in four steps. First come the two ingredients, the shares $\rho$ and the total $\ell$, on a toy cell. Then the mean $\mu = \ell \rho$ is assembled from them. Two scenarios then show why the split is worth making: the same biology measured at different depths, and a perturbation that reshapes the cell, which is where the effect lives. Last comes the step from the mean to an actual noisy count. Real single-cell data have bigger numbers and the same mechanics, and the page scales up once at the end.

## The two ingredients: a composition and a depth

Take a deliberately tiny cell with **six genes**, called $A$ through $F$. Real data have thousands of genes, and six are enough to see everything.

**The shares $\rho$ say what fraction of the cell's transcripts each gene accounts for.** The decoder reads the latent point $z$ and returns one real number per gene, called a **logit**. A **softmax** then turns those logits into a probability vector, in which every entry is positive and all entries add up to one. It does so by exponentiating each logit and dividing by the sum. If the decoder's logits for three genes were $(2.0, 1.0, 0.0)$, the softmax would give

$$
\rho = \frac{(e^{2.0}, e^{1.0}, e^{0.0})}{e^{2.0} + e^{1.0} + e^{0.0}} = \frac{(7.39, 2.72, 1.00)}{11.11} = (0.665, 0.245, 0.090),
$$

and those three shares add up to one. For the six-gene cell, suppose the softmax produces

$$
\rho = (\underbrace{0.40}_{A}, \underbrace{0.25}_{B}, \underbrace{0.15}_{C}, \underbrace{0.10}_{D}, \underbrace{0.07}_{E}, \underbrace{0.03}_{F}), \qquad \textstyle\sum_g \rho_g = 1.
$$

Read this as **composition**: gene $A$ makes up 40% of this cell's transcripts, $B$ a quarter, and so on down to $F$ at 3%. It is a *relative* statement. It says nothing yet about how many molecules were actually counted, only about their proportions. This is the part the decoder predicts, and it is where the biology lives.

**The library size $\ell$ says how many transcripts this cell yielded in total.** Sequencing does not read every molecule in a cell. It captures a sample of them, and the size of that sample varies a lot from cell to cell. The variation is driven by technical factors, such as how efficiently molecules were captured and how deeply the library was sequenced, far more than by biology. The per-cell total is called the **library size** $\ell$. For the example cell, say the sequencer captured

$$
\ell = 10{,}000 \text{ total counts}.
$$

Chapter 6 makes $\ell$ a **given covariate, not a prediction**. It is read straight off the observed cell by summing its counts, and the decoder never has to guess it. The decoder's whole job is the *shape* $\rho$, and the *scale* $\ell$ is handed in.

## Assembling the mean: $\mu = \ell \rho$

The assembly is one multiplication. Each gene's share times the total depth gives its **expected count**:

$$
\mu_g = \ell \cdot \rho_g.
$$

For the example cell, gene by gene:

| gene | share $\rho_g$ | $\times \ell = 10{,}000$ | mean count $\mu_g$ |
|---|---|---|---|
| $A$ | 0.40 | | **4000** |
| $B$ | 0.25 | | **2500** |
| $C$ | 0.15 | | **1500** |
| $D$ | 0.10 | | **1000** |
| $E$ | 0.07 | | **700** |
| $F$ | 0.03 | | **300** |
| **sum** | **1.00** | | **10,000** |

So $\mu = (4000, 2500, 1500, 1000, 700, 300)$ is the number of transcripts we *expect* to count for each gene in this cell. The bottom row shows the appeal of this parameterization. Because the shares add up to one, the expected counts add up to exactly the library size, $\sum_g \mu_g = \ell \sum_g \rho_g = \ell \cdot 1 = \ell$. The shares $\rho$ distribute the budget $\ell$ across genes, and the budget is always spent exactly. The mean is therefore not the decoder's direct output. It is assembled from the predicted shape $\rho$ and the given depth $\ell$.

## Why split it this way: depth is a nuisance, composition is the signal

The split pays off as soon as two cells are compared. Two scenarios show how.

### Same biology, different depth

Take **two cells with identical biology**: the same cell type and the same state, and so the same composition $\rho$. They were sequenced to different depths, cell 1 at $\ell_1 = 10{,}000$ and cell 2 at $\ell_2 = 4{,}000$. The means scale with depth, term by term:

| gene | $\rho_g$ | cell 1: $\mu_g = 10{,}000 \cdot \rho_g$ | cell 2: $\mu_g = 4{,}000 \cdot \rho_g$ |
|---|---|---|---|
| $A$ | 0.40 | 4000 | 1600 |
| $B$ | 0.25 | 2500 | 1000 |
| $C$ | 0.15 | 1500 | 600 |
| $D$ | 0.10 | 1000 | 400 |
| $E$ | 0.07 | 700 | 280 |
| $F$ | 0.03 | 300 | 120 |

The **raw counts look completely different**. Gene $A$ reads about 4000 in cell 1 and about 1600 in cell 2. Yet nothing biological differs between the cells. The entire gap is sequencing depth, a technical artifact. A model fed raw counts and asked to learn the difference would spend capacity on a difference that is pure nuisance.

The split into share and depth removes this problem. Both cells share the same $\rho$. The model only ever has to predict that one profile, which does not depend on depth, and the per-cell $\ell$, read off the data, absorbs the technical scale. Put differently, dividing any observed count vector by its total recovers an estimate of $\rho$, which is why $\rho$ is the *normalized*, depth-free description of the cell. **The decoder predicts the biology through $\rho$, the library size carries the technical depth through $\ell$, and the two are kept apart on purpose.**

### A perturbation reshapes the profile, and that is the effect

Now the case this series is about. A perturbation does not change a cell's depth. It changes its composition. Suppose a drug strongly **raises the expression of gene $C$**. Because the shares must still add up to one, the other shares fall to make room. Hold the depth fixed at $\ell = 10{,}000$ to isolate the biological change:

| gene | control $\rho^{\mathrm{ctrl}}_g$ | $\mu^{\mathrm{ctrl}}_g$ | perturbed $\rho^{\mathrm{pert}}_g$ | $\mu^{\mathrm{pert}}_g$ | change |
|---|---|---|---|---|---|
| $A$ | 0.40 | 4000 | 0.32 | 3200 | −800 |
| $B$ | 0.25 | 2500 | 0.20 | 2000 | −500 |
| $C$ | 0.15 | 1500 | 0.30 | 3000 | **+1500 (2×)** |
| $D$ | 0.10 | 1000 | 0.08 | 800 | −200 |
| $E$ | 0.07 | 700 | 0.06 | 600 | −100 |
| $F$ | 0.03 | 300 | 0.04 | 400 | +100 |

The expected count of gene $C$ **doubles**, from 1500 to 3000, and the others dip slightly. That vector of changes, $(-800, -500, +1500, -200, -100, +100)$, *is* the perturbation's effect: the difference between the cells with and without the intervention, which the section *What makes a good answer* of [chapter 5](05-two-gaps-four-routes.md) singles out as the thing a model has to get right. [Chapter 11](11-application-computational-biology.md) scores it in its section *How we score a prediction*: for the 20 genes the perturbation moved most, it correlates the predicted change with the measured change. A model that predicts the reshaped $\rho^{\mathrm{pert}}$ accurately recovers this vector. A model that stops at a latent point and never decodes to counts has no place to express "+1500 on gene $C$" at all. This is the concrete mechanism behind chapter 5's advice to reach the data: an effect is measured in counts, so a decoder that respects how counts behave is part of the answer.

> **Composition is relative.** Because $\rho$ adds up to one, a share cannot rise without others falling, and the increases and decreases in the table have to balance. The decoder therefore models **relative** expression. Suppose a perturbation really raised the absolute number of transcripts of *every* gene. That change cannot be written as a change in $\rho$, since all the shares would stay where they were, and it would show up only in $\ell$, which the decoder takes as given. This is the well-known compositional nature of sequencing counts, and it is one reason library size and normalization are handled so carefully in practice. For most questions about differential expression, such as which genes shift relative to the rest, the relative profile is exactly what is wanted, and it helps to know the constraint is there.

## From the mean to an actual count: the NB draw

The mean $\mu_g$ is only the *expected* count. The observed count is noisy around it, and the **dispersion $\kappa$** sets how noisy. The section *One gene* of [companion 6b](06b-the-count-likelihood.md) shows that the negative binomial with mean $\mu$ and dispersion $\kappa$ has variance $\mu + \mu^2/\kappa$. Take gene $A$, with $\mu_A = 4000$, and see how the spread depends on $\kappa$:

| dispersion $\kappa_A$ | variance $= \mu + \mu^2/\kappa$ | standard deviation | what the counts do |
|---|---|---|---|
| $2$, strong overdispersion | $4000 + 8{,}000{,}000 = 8{,}004{,}000$ | $\approx 2829$ | swing widely, from about 1000 to 7000 |
| $100$, mild overdispersion | $4000 + 160{,}000 = 164{,}000$ | $\approx 405$ | cluster between about 3600 and 4400 |
| $\kappa \to \infty$, the Poisson limit | $4000$ | $\approx 63$ | stay tight, between about 3940 and 4060 |

So a *single* predicted state, $\mu_A = 4000$, can produce an observed count anywhere from about 1000 to about 7000 when the gene is strongly overdispersed with $\kappa = 2$. This is the **counting noise** that the section *Where the variety comes from* of [chapter 6](06-route-a-latent-decoder-head.md) separates from the variety between cells. Even with the cell's true state pinned down, the readout is noisy. The dispersion $\kappa$ is what lets the negative binomial describe that noise, instead of assuming, as a Poisson or a fixed-variance Gaussian would, that counts cluster tightly around their mean.

The whole pipeline for the example cell runs as follows. The decoder returns $\rho$ and a dispersion $\kappa_g$ for each gene. We assemble $\mu = \ell \rho$. Each gene's observed count is then a draw $x_g \sim \mathrm{NB}(\mu_g, \kappa_g)$. One plausible sampled count vector for the control cell, with a moderate $\kappa$, might read $(3870, 2560, 1410, 980, 720, 280)$. It is close to $\mu$ but jittered, and it adds up to roughly, not exactly, $\ell$. Drawing again gives a different vector. That difference is one cell's measurement noise, on top of whatever variation between outcomes the latent point already carried.

> **Where $\ell$ comes from at generation time.** During training $\ell$ is read off each real cell. When a new cell is *generated*, there is no observed total to read, so a target depth has to be supplied. One option is to sample $\ell$ from the dataset's distribution of library sizes. Another is to fix it at a reference depth, so that generated cells are comparable with one another. The decoder still predicts only the shape $\rho$ and the dispersion $\kappa$, and the scale is chosen.

## Scaling up: the same arithmetic at real size

Real single-cell data change the numbers and leave the mechanics alone. A typical experiment models a few thousand genes, often around 2000 after selecting the most variable ones, and per-cell library sizes have a **median around 10,000 to 15,000 counts**. So $\rho$ is a probability vector with thousands of entries and $\ell$ is a five-figure total. The same three steps run unchanged: a softmax gives shares $\rho$ that add up to one, scaling by the cell's $\ell$ gives $\mu = \ell \rho$, and counts are drawn from $\mathrm{NB}(\mu, \kappa)$.

One practical difference is sparsity. With the budget $\ell$ spread across thousands of genes, most $\mu_g$ are small, well under 1, and many genes read exactly zero in any given cell. Datasets with even more zeros than the negative binomial expects are handled by the zero-inflated variant in the section *Extra zeros* of [companion 6b](06b-the-count-likelihood.md).

The other practical point follows directly from $\sum_g \mu_g = \ell$. The shares add up to one over the genes the model covers, so $\ell$ has to be the total over **those same genes**. The paragraph *One detail decides a great deal*, in the section *A decoder that knows what it is drawing* of [chapter 6](06-route-a-latent-decoder-head.md), describes what happens otherwise. In the toy cell, suppose the six modeled genes had yielded 10,000 counts while the cell's total over all measured genes was 30,000. Feeding $\ell = 30{,}000$ into $\mu = \ell \rho$ would predict $\mu_A = 12{,}000$ for a gene observed near 4000, and every other gene would be off by the same factor of three. The decoder can only bend its shares to compensate, which is why counting the library size over the modeled genes improved every model with such a decoder.

With the assembly made concrete, the line "shares that add up to one, scaled by the library size" reads as a small, sturdy piece of machinery. [Companion 6b](06b-the-count-likelihood.md) takes the next step: it feeds this same $\mu = \ell \rho$ into the negative-binomial probability, gene by gene, derives where that probability comes from, and turns it into the training loss.

---

*Back to [Part 6, a decoder on the latent](06-route-a-latent-decoder-head.md). Next close-up: [6b, the count likelihood](06b-the-count-likelihood.md). New to single-cell counts? The [data primer](appendix-data-modalities.md). Symbols: the [notation reference](notation.md).*
