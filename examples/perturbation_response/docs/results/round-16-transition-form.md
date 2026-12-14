# Round 16 — which assumption in the transition does measurable work? The exponential, nonlinearity and time dependence, changed one at a time

*Part of [the results ledger](index.md), which holds the standing verdict, the scoreboard and the settings every round shares. Previous: [round 15](round-15-what-carries-the-gain.md) · Next: [round 17](round-17-principal-components.md).*

> **Status.** Every result on this page is final. The protocol ran as committed, with no amendment. The section [is each transition more than a translation?](#follow-up-is-each-transition-more-than-a-translation) is a follow-up on the same trained models, added after the round under its own protocol, which was fixed before any of its numbers were seen.

**What changed.** Every transition model in this ledger, the second stage of the pipeline, takes a cloud of control-cell latents and carries it onto the cloud of cells that received a perturbation. The models differ in what form that transport may take. Two forms have been compared so far. The action operator of [round 3](round-03-action-operator.md) applies one matrix per perturbation, written as a matrix exponential $A_p = \exp(M_p)$. The transport flow of round 1 integrates a learned, nonlinear velocity field that also depends on transport time. They tied, in round 3 and again in the [re-baseline](rebaseline-after-round-11.md) after round 11 ($\Delta r$ $0.848$ against $0.837$ on the frozen JEPA encoder). A tie between those two cannot say which assumption, if any, matters, because the two models differ in four things at once. The operator's map is linear in the cell's state and the flow's is not. The operator is written as the time-one map of a continuous-time system and the flow is integrated through time. The flow's field depends on time. And the two are trained by different objectives, energy distance for the operator and flow matching for the flow. This round builds four transitions that change one of those things at a time, trains them all by the same objective, and runs each on four encoders.

**Why this question.** Whether linear dynamics is too strong an assumption for a perturbation's effect on a cell's representation is the question the operator series rests on ([Chapter 2 of the series](../../action-operator/docs/02-why-linear-koopman.md)). Perturb-seq observes only two snapshots, control cells and perturbed cells, so the continuous-time story cannot be checked against intermediate states; [round 5](round-05-koopman-probe.md) explains why. What can be checked is whether each added freedom predicts held-out perturbations better. The headroom is small: under each encoder's readout ceiling the transport flow leaves about $0.03$ to $0.04$ in $\Delta r$, so a tie was the expected outcome, and the round was designed so that a tie could be read as a result rather than as a failure to find one.

## Experimental settings

**The four transitions.** Each maps a perturbation $p$ to a deterministic transport of the control cloud. In each, $z$ is a control cell's latent vector, $c = e(p)$ is the perturbation's gene-set embedding, and $M_p$ and $b_p$ are a matrix and a vector computed from $c$. The embedding sums the embeddings of the perturbation's genes, 64 wide per gene and 128 wide after projection, so a held-out pair is predicted from its two genes in every arm and how genes combine is not part of the comparison. Every arm starts at the identity map: before training it returns every latent unchanged.

| arm | map applied to a control latent $z$ | what depends on $p$ | penalty, weight $10^{-4}$ | parameters |
|---|---|---|---|---|
| `aff` | $z \mapsto (I + M_p) z + b_p$ | $M_p$, a weighted sum of 16 learned basis matrices whose weights come from $c$; $b_p$ from $c$ | $\lVert M_p \rVert_F^2$ | 1.20 M |
| `exp` | $z \mapsto \exp(M_p) z + b_p$ | identical to `aff` | $\lVert M_p \rVert_F^2$ | 1.20 M |
| `auto` | integrate $dz/dt = v(z, c)$ from $t = 0$ to $1$ | the transport flow's velocity network, 256 wide with 4 residual blocks, with its time input held at 0 | kinetic energy, $\mathbb{E} \int_0^1 \lVert v \rVert^2 dt$ | 0.99 M |
| `tdep` | integrate $dz/dt = v(z, t, c)$ from $t = 0$ to $1$ | the same network, fed the actual $t$ | kinetic energy | 0.99 M |

Here $I$ is the identity matrix, $\lVert M \rVert_F$ is the Frobenius norm, the square root of the sum of a matrix's squared entries, and $\mathbb{E}$ averages over the control cells being transported.

- **What each pair of adjacent arms isolates.** `aff` and `exp` share every parameter, network and seed; the only difference is $I + M$ against $\exp(M)$, so their contrast prices the exponential and nothing else. `exp` is the time-one map of the affine autonomous field $dz/dt = M_p z + b'_p$, with $b'_p$ a constant vector, so `auto` against `exp` relaxes linearity while keeping a field that does not depend on time. `auto` and `tdep` share the network and the integrator, and differ only in whether the time input varies.
- **The penalties correspond.** For a linear field $v = Mz$ on standardized latents, $\mathbb{E} \lVert Mz \rVert^2 = \lVert M \rVert_F^2$, so the kinetic penalty generalizes the Frobenius penalty and one weight serves all four arms. The weight is round 3's default.
- **Integration.** The two fields are integrated by forward Euler with $K = 20$ steps, in training and in evaluation.
- **`exp` against round 3's operator.** `exp` differs from round 3's deterministic operator only by the vector $b_p$, which makes the map affine rather than linear, matching round 5's affine probe.
- **Training, identical for all four arms** ([`05_train_transition.py`](../../action-operator/05_train_transition.py)). The loss is the energy distance between the transported control cloud and the observed perturbed cloud, with no pairing between cells, as in round 3. 60 epochs of 100 steps; each step draws 8 perturbations and clouds of 128 cells; only perturbations with at least 20 training cells are used; AdamW at learning rate $10^{-3}$; gradient clipping at $1.0$; the combo split; seeds 0, 1 and 2. Perturbations are drawn by a NumPy generator and cells by a dedicated torch generator, both seeded by the run's seed and used for nothing else, so the four arms of a seed see the identical sequence of clouds. Latents are standardized with the training cells' mean and standard deviation.
- **Applying the matrix exactly.** The operators compute $z + (A_p - I) z$ rather than $A_p z$, where $A_p$ is $I + M_p$ or $\exp(M_p)$. The two are equal in exact arithmetic. On the A40 GPU, PyTorch's default matrix multiplication rounds its inputs to TF32, a reduced-precision format, so $A z$ moves a latent slightly even when $A$ is exactly the identity, by up to $0.002$ in the first pod attempt, which failed the identity-start gate below. Multiplying by $A - I = 0$ gives exactly 0 in any arithmetic. The change was made after that attempt's on-pod smoke run, before any full run, and the protocol text was not touched.

**The four encoders.** Each arm on seed $s$ is trained on, and read out through, seed $s$'s encoder and decoder. Every latent space is 256 wide. Each encoder supplies a distinct comparison: `jepa` is the original representation, `joint` is adaptation from the JEPA pretraining, `random` is the reconstruction-trained alternative from a random start, and `v2p` is external foundation-model pretraining.

| name | latents | decoder | reference transport flow | readout ceiling, flow $\Delta r$ |
|---|---|---|---|---|
| `jepa` | the frozen JEPA encoder `norman_stage_a` | round 11's decoder `norman_r11_dec_hvg_s{s}` | `norman_sweep_control_s{s}`, read through that decoder | $0.865$, $0.837$ |
| `joint` | round 12's co-adapted encoder `norman_r12_joint_s{s}` | the same run's decoder | `norman_r12_flow_joint_s{s}` | $0.936$, $0.900$ |
| `random` | round 13's random start at encoder learning rate $10^{-3}$, `norman_r13_random_lr3_s{s}` | the same run's decoder | `norman_r13_flow_random_lr3_s{s}` | $0.961$, $0.921$ |
| `v2p` | frozen Geneformer V2-104M gene mean, projected to 256 ([round 14](round-14-foundation-encoder.md)) | `norman_gf_dec_v2_cell_p_s{s}` | `norman_gf_flow_v2_cell_p_s{s}` | $0.909$, $0.866$ |

That makes 4 arms × 4 encoders × 3 seeds = 48 trainings, named `norman_r16_{arm}_{encoder}_s{s}`. The reference flows and the additive reference are re-read, not retrained.

- **Predictions** follow every round: 200 transported control cells per held-out pair, generation seed 0, decoded by the encoder's decoder ([`06_eval_effect_size.py`](../../06_eval_effect_size.py) `--stage-b transition`); profiles, $e_p$ and each model's own control prediction from [`19_score_interaction.py`](../../19_score_interaction.py) `--kind transition`; population quality and calibration from [`10_eval_calibration.py`](../../10_eval_calibration.py) `--stage-b transition`, with sampled counts normalized like the data at the median real total over the modeled genes.
- **Compute.** One A40 GPU, four trainings at a time. One training took a median of 4.8 minutes for `aff`, 10.3 for `exp`, whose matrix exponential is the most expensive step, and 7.4 for each field. The whole round, an on-pod smoke run at tiny settings, the 48 trainings with their readouts, the field arms read again at $K = 40$, the reference re-reads, the linearity probe and the affine breakdown on every encoder, and the scoring, took about two and a half hours.
- **Gates, all passed before any arm was read.**
  - *Identity start.* At initialization every one of the 48 runs returned every latent unchanged; the largest recorded change is $0.0$.
  - *Recipe.* Every run records its arm, the combo split, its seed and the recipe above, and the md5 of its encoder or the content hash of its store; each decoder is its encoder's decoder by md5, and every decoder and transition read the same latent space.
  - *Discretization.* For both fields on every encoder, pipeline $\Delta r$ at $K = 40$ differs from $K = 20$ by at most $0.0003$, against a tolerance of $0.005$, so every arm is scored at $K = 20$.
  - *References reproduce.* Every arm's and every reference flow's $\Delta r$ recomputed from the saved profiles equals its stored report within $10^{-6}$; every encoder's readout ceiling reproduces its published value to about $10^{-9}$; the re-read `jepa` flow reproduces round 11's per pair exactly, a difference of $0.0$ on every seed.
  - *Divergence.* No run's epoch-mean loss rose above its first epoch's, so all four encoders enter the pooled primary.

## The pre-committed endpoint

The protocol is the docstring of [`06_score_round16.py`](../../action-operator/06_score_round16.py), committed before any round-16 arm was trained. The primary endpoint is the full pipeline's $\Delta r$ under the measured control: for each of the 20 held-out pairs, the Pearson correlation of predicted and measured change over the pair's top 20 genes. Seeds are averaged per pair, then the four encoders are averaged per pair with equal weight, so each arm has one value per pair.

One max-$t$ family holds three contrasts, each written so that a positive value means the added freedom helps:

- the exponential: `exp` minus `aff`;
- nonlinearity: `auto` minus `exp`;
- time dependence: `tdep` minus `auto`.

The intervals come from a joint paired bootstrap over the 20 pairs, 10,000 resamples with seed 0. With a margin of $0.02$, each contrast takes the first reading that applies, in this order:

- **helps** if the estimate is at least $+0.02$ and the simultaneous interval lies wholly above zero;
- **hurts** if the simultaneous interval lies wholly below zero;
- **no measurable work** if the simultaneous interval lies wholly inside $[-0.02, +0.02]$: the freedom neither helps nor hurts by more than the margin;
- **inconclusive** otherwise.

The third reading is new to this ledger. It is the one the question needs, because with a headroom of about $0.04$ ties were the expected outcome, and a tie with a wide interval would say nothing. The margin is the ledger's working size for a meaningful gain, adopted as a practical choice rather than derived from anything.

The protocol fixed the round's reading in advance. If nonlinearity helps, linear dynamics is too strong an assumption on these encoders. If it does no measurable work, an affine endpoint map loses nothing measurable to a nonlinear field at this margin, and the affine form stands as the simpler model. If the exponential does no measurable work, $\exp(M)$ is a parameterization without predictive consequence here.

## Verdict: none of the three freedoms does measurable work

| arm | pipeline $\Delta r$, pooled | contrast | estimate | simultaneous 95% interval | verdict |
|---|---|---|---|---|---|
| `aff` | $0.8819$ | | | | |
| `exp` | $0.8820$ | the exponential | $+0.0001$ | $[-0.0009, +0.0011]$ | no measurable work |
| `auto` | $0.8836$ | nonlinearity | $+0.0016$ | $[-0.0095, +0.0127]$ | no measurable work |
| `tdep` | $0.8832$ | time dependence | $-0.0004$ | $[-0.0023, +0.0015]$ | no measurable work |

The max-$t$ critical value is $3.718$. All three simultaneous intervals lie well inside $\pm 0.02$, so under the rule fixed in advance none of the three freedoms does measurable work. The round's reading follows: an affine endpoint map loses nothing measurable to a nonlinear field, and the affine form stands as the simpler model; writing the matrix as $\exp(M)$ changes nothing that can be predicted; and letting the field depend on time changes nothing either.

The intervals are informative, not merely wide. The exponential is ruled out from mattering by more than about $0.001$, and time dependence by more than about $0.002$. Nonlinearity has the widest interval, and even its far end, $+0.013$, is below the margin.

**The size-aware error says the same.** $e_p$ is the relative error of the predicted change, $\lVert \hat{\Delta}_p - \Delta_p \rVert_2 / \lVert \Delta_p \rVert_2$, where $\hat{\Delta}_p$ is the predicted and $\Delta_p$ the measured change of pair $p$ over its top 20 genes; predicting no change gives 1 and lower is better. The protocol made it the prominent secondary because a transition that changes how large a response is, but not its direction, would show here first. Pooled the same way, the arms score $0.507$, $0.505$, $0.502$ and $0.502$. On percentile intervals, which carry no verdict, the exponential lowers $e_p$ by $0.002$ $[0.001, 0.003]$, an interval clear of zero but a change of less than half a percent of the error; nonlinearity changes it by $-0.003$ $[-0.023, +0.017]$ and time dependence by $-0.001$ $[-0.003, +0.001]$.

## Secondary results, intervals only, no verdicts

- **Each encoder separately.** Seed means over the 20 pairs, $\Delta r$ and then $e_p$, under the measured control, with each encoder's reference transport flow.

  | encoder | `aff` | `exp` | `auto` | `tdep` | transport flow | readout ceiling |
  |---|---|---|---|---|---|---|
  | `jepa` | 0.836 / 0.593 | 0.836 / 0.591 | 0.828 / 0.611 | 0.829 / 0.611 | 0.837 / 0.591 | 0.865 |
  | `joint` | 0.905 / 0.455 | 0.905 / 0.450 | 0.904 / 0.451 | 0.903 / 0.453 | 0.900 / 0.472 | 0.936 |
  | `random` | 0.917 / 0.441 | 0.916 / 0.441 | 0.921 / 0.430 | 0.922 / 0.425 | 0.921 / 0.461 | 0.961 |
  | `v2p` | 0.871 / 0.540 | 0.871 / 0.539 | 0.881 / 0.517 | 0.879 / 0.517 | 0.866 / 0.539 | 0.909 |

  The exponential and time dependence stay within about $0.002$ on every encoder. Nonlinearity changes sign across encoders: on `jepa` the field is slightly worse, $-0.007$ $[-0.014, -0.001]$ in $\Delta r$ with $e_p$ $0.020$ $[0.002, 0.036]$ higher; on `joint` it is $-0.002$ $[-0.010, +0.004]$; on `random` $+0.005$ $[-0.006, +0.014]$; and on `v2p` $+0.010$ $[-0.003, +0.027]$, with $e_p$ $0.022$ lower $[-0.068, +0.016]$. Only the `jepa` interval excludes zero, and these are four uncorrected intervals; pooled, the differences cancel. If the sign pattern is real, a nonlinear field helps a little on the Geneformer latents and hurts a little on the frozen JEPA latents, which a round designed for that question would have to confirm.

- **Both endpoints under the own-control convention.** Scoring each prediction against the model's own predicted control instead of the measured one ([round 10](round-10-control-reference.md)), the pooled arms score $0.876$, $0.877$, $0.888$ and $0.888$ in $\Delta r$, and $0.533$, $0.528$, $0.498$ and $0.497$ in $e_p$. Nonlinearity's contrast is larger under this convention: $+0.011$ $[-0.003, +0.029]$ in $\Delta r$, and $e_p$ lower by $0.031$ $[0.005, 0.058]$. The exponential lowers $e_p$ by $0.004$ $[0.003, 0.006]$ and time dependence leaves both unchanged. So against their own baseline, the fields predict the size of the change about $6\%$ more accurately than the operators; against the measured control the difference is gone.

- **The training objective, and the references.** The same network family trained two ways, by energy distance in `tdep` and by flow matching in each encoder's transport flow, scores the same: `tdep` minus the flow is $+0.002$ $[-0.004, +0.009]$ pooled, with per-encoder estimates from $-0.008$ on `jepa` to $+0.013$ on `v2p`, every interval including zero. Every arm ties the transport flow, by $+0.001$ to $+0.003$ in $\Delta r$ with $e_p$ $0.009$ to $0.014$ lower, every interval including zero. Every arm trails the additive reference by about $0.078$ in $\Delta r$, for `aff` $-0.079$ $[-0.123, -0.044]$, and by about $0.21$ in $e_p$, for `aff` $0.218$ $[0.158, 0.283]$ higher.

- **Population quality and calibration.** Coverage is the fraction of true (cell, gene) entries inside each gene's central 80% predicted interval, pooled over each pair's top 20 genes, with the nominal $0.80$ as the target; spread is the correlation of per-gene standard deviations across those genes; $W_1$ is the per-gene Wasserstein distance, averaged, so it compares marginals only; energy distance is joint over the 20 genes. Lower is better for $W_1$ and energy. Pooled over the four encoders:

  | arm | coverage (gap to 0.80) | spread | $W_1$ | energy |
  |---|---|---|---|---|
  | `aff` | $0.773$ ($-0.027$) | $0.677$ | $0.342$ | $0.661$ |
  | `exp` | $0.775$ ($-0.025$) | $0.678$ | $0.340$ | $0.653$ |
  | `auto` | $0.769$ ($-0.031$) | $0.664$ | $0.351$ | $0.699$ |
  | `tdep` | $0.769$ ($-0.031$) | $0.664$ | $0.350$ | $0.697$ |
  | transport flow | $0.785$ ($-0.015$) | $0.695$ | $0.350$ | $0.678$ |
  | *real held-out cells, for reference* | $0.835$ ($+0.035$) | $0.858$ | $0.152$ | $0.137$ |

  The last row is what a perfect model would score. Real held-out cells, scored the same way as a generated population, cover $0.835$ rather than $0.80$, because the interval of a gene with many zero readings contains every zero ([the ledger's references](index.md#what-the-population-columns-can-reach)). Every arm is $0.050$ to $0.066$ short of that.

  The fields generate slightly worse populations than the operators: `auto` minus `exp` raises the energy distance by $0.046$ $[0.004, 0.092]$, with coverage, spread and $W_1$ moving the same way within their intervals. Most of that comes from `jepa`, where the fields' energy distance is $1.04$ against the operators' $0.93$ and their coverage $0.72$ against $0.74$; on `v2p` the fields are level with the operators or slightly better. The exponential improves every population measure by a small amount, energy by $0.008$ $[0.003, 0.012]$. The transport flow keeps the coverage closest to nominal.

- **A better latent fit that does not reach the cells.** On held-out perturbations, the energy distance between transported and real latent clouds is lower for the fields than for the operators on every encoder: `exp` against `auto`, $0.352$ against $0.332$ on `jepa`, $0.519$ against $0.445$ on `joint`, $0.584$ against $0.507$ on `random` and $0.434$ against $0.409$ on `v2p`. None of that improvement survives the decoder: pipeline $\Delta r$ is tied and the expression-space energy distance is slightly worse. This is the fourth time in this project that a better fit in latent space has failed to predict a better score downstream, which is why the protocol reported it descriptively.

- **Geometry: small, nearly straight motions.** For the operators, the median over perturbations of $\lVert A_p - I \rVert_F$ is $1.4$ to $2.1$ across encoders. The fields move a cell slightly further than the operators do, a median displacement of $3.4$ against $3.1$ on `jepa` and $5.4$ against $5.0$ on `joint`, and almost in a straight line: the path a cell travels is $1$ to $2\%$ longer than the straight segment between its start and end, on every encoder. The co-adapted encoders' latents move further than the frozen ones', a median displacement of about $5$ against about $3$, so perturbations are not smaller motions there.

- **How affine each encoder's response is.** [Round 5's probe](round-05-koopman-probe.md), run on each encoder's seed-0 latents in a 20-component subspace, measures the share of the response a nonlinear map explains beyond the best affine map, after subtracting what the same fit finds on a synthetic cloud that is exactly affine. The median share is $0.015$ $[0.000, 0.032]$ on `jepa`, $0.003$ $[-0.002, 0.010]$ on `joint`, $0.003$ $[-0.001, 0.006]$ on `random` and $0.007$ $[0.002, 0.016]$ on `v2p`. On every encoder the response is affine to within about $1.5\%$ wherever the probe can measure it. On the two frozen encoders a small non-affine share is distinguishable from zero; on the two encoders trained by reconstruction it is not. The `jepa` median reproduces round 5's $0.015$; the lower end of its interval, $0.003$ in round 5, differs slightly, because the probe's nonlinear fit, unlike its other quantities, is not reproduced bit for bit from one run to the next.

- **Round 3's operator against `exp`.** On `jepa`, adding the vector $b_p$ to round 3's deterministic operator, the one difference between them, changes $\Delta r$ by $-0.012$ $[-0.029, +0.004]$ and $e_p$ by $+0.012$ $[-0.022, +0.044]$, so the affine version is not distinguishable from the linear one.

- **Where the affine assumption breaks, per perturbation.** [`07_affine_breakdown.py`](../../action-operator/07_affine_breakdown.py) uses no trained model. In the probe's 20-component subspace, on each encoder, it takes every perturbation with at least 150 cells, 212 of them, held-out pairs included; their cells are used only to describe the data, never to predict. It measures two things:
  - the *affine residual*: how far the real perturbed cloud is from the best affine image of the control cloud, a Gaussian optimal-transport map fit on 40% of each cloud and scored by energy distance on the rest, minus the same quantity for a synthetic cloud that is an exact affine image at matched size. Positive means the perturbed population is not an affine image of the control population;
  - the *added multimodality*: how much better two Gaussian components describe the perturbed cloud's five leading components than one does, measured by the gain in the Bayesian information criterion, minus the same gain on a control cloud of the same size. Positive means the perturbation created structure that a single cloud does not have, such as a responding and a non-responding subpopulation.

  | encoder | affine residual, median | share positive | added multimodality, median | share positive |
  |---|---|---|---|---|
  | `jepa` | $-0.0004$ | 49% | $10.2$ | 69% |
  | `joint` | $+0.0013$ | 56% | $31.1$ | 75% |
  | `random` | $+0.0041$ | 60% | $37.3$ | 75% |
  | `v2p` | $+0.0047$ | 67% | $27.5$ | 63% |

  The affine residual is close to zero on every encoder: a typical perturbed population is an affine image of the control population, within what the synthetic affine cloud shows by chance. Added multimodality is positive for most perturbations on every encoder, so many perturbations do split cells into groups that a single shifted and stretched cloud cannot represent. Neither measure tracks effect size closely: their Spearman correlations with each perturbation's effect size are $-0.07$ to $+0.18$. On the 15 held-out pairs with enough cells, their correlations with the per-pair nonlinearity contrast range from $-0.34$ to $+0.29$ and change sign across encoders, so the nonlinear field's small per-pair gains and losses are not where the affine assumption measurably breaks.

## Follow-up: is each transition more than a translation?

A four-way tie between forms that differ in how they may reshape a cloud raises a simpler question. Does any of them use that freedom, or does each, on these endpoints, come down to moving the whole cloud by one vector? The follow-up answers it on the 48 trained transitions above, with no retraining. Its protocol and its reading rule are in the docstring of [`08_shift_vs_matrix.py`](../../action-operator/08_shift_vs_matrix.py) and were fixed before any of its numbers were seen.

**The split.** A transition $T_p$ moves a control latent $z$ by its displacement $\delta_p(z) = T_p(z) - z$. Averaging over the control cells, call $m_p = \mathbb{E}[\delta_p(z)]$ the mean shift and $s_p(z) = \delta_p(z) - m_p$ the shape part. Because the shape part averages to zero, the mean squared displacement splits exactly into the two:

$$\mathbb{E} \lVert \delta_p(z) \rVert^2 = \lVert m_p \rVert^2 + \mathbb{E} \lVert s_p(z) \rVert^2 .$$

The mean shift translates the cloud. The shape part is everything else: it stretches, rotates and shears the cloud about its center, and for an affine map it equals $(A_p - I)(z - \mu)$, where $A_p$ is $I + M_p$ or $\exp(M_p)$ and $\mu$ is the control cells' mean latent. The share of the displacement that is translation, $\lVert m_p \rVert^2 / \mathbb{E} \lVert \delta_p \rVert^2$, is 1 for a pure translation. This split does not depend on where latent space has its origin. The obvious alternative for the operators, the bias $b_p$ against the matrix term $(A_p - I) z$, does: moving the origin moves part of the bias into the matrix term.

**The ablation.** Each trained transition is replaced by its mean shift alone, $z \mapsto z + m_p$, with $m_p$ computed once over the whole control pool, and read through this round's readouts unchanged. Computing $m_p$ draws no random numbers, so the reduced transition is read on exactly the same control cells as the full one and the two are compared pair by pair. The primary contrast is the full transition minus its mean shift on pooled $\Delta r$, one contrast per arm, the four forming one family with max-t simultaneous intervals and this round's verdict rule and margin of $0.02$. Three gates passed: the full arms' stored profiles reproduce the reports above to $10^{-6}$, the reduced arms' profiles reproduce their own reports, and the mean shift computed by the decomposition matches the one the readouts used.

| arm | full transition | mean shift only | full minus shift, simultaneous 95% interval | verdict |
|---|---|---|---|---|
| `aff` | $0.882$ | $0.879$ | $+0.003$ $[-0.011, +0.017]$ | no measurable work |
| `exp` | $0.882$ | $0.879$ | $+0.003$ $[-0.011, +0.017]$ | no measurable work |
| `auto` | $0.884$ | $0.881$ | $+0.003$ $[-0.010, +0.016]$ | no measurable work |
| `tdep` | $0.883$ | $0.881$ | $+0.002$ $[-0.009, +0.014]$ | no measurable work |

**On the mean effect, every transition reduces to its mean shift.** Whatever a transition does beyond translating the cloud adds about $0.003$ to $\Delta r$, in every arm, and every interval lies inside the margin. That is the mechanism behind the round's tie: the four forms differ in how they can reshape, and reshaping is what the mean effect does not see, so on that endpoint they had nothing left to differ in.

**The transitions do reshape the cloud.** The share of the displacement that is translation, the median over the held-out pairs and averaged over seeds, is well below 1:

| encoder | `aff` | `exp` | `auto` | `tdep` |
|---|---|---|---|---|
| `jepa` | $0.64$ | $0.58$ | $0.34$ | $0.39$ |
| `joint` | $0.73$ | $0.65$ | $0.50$ | $0.50$ |
| `random` | $0.81$ | $0.76$ | $0.53$ | $0.52$ |
| `v2p` | $0.54$ | $0.51$ | $0.24$ | $0.25$ |

The fields reshape more than the operators, and on every encoder the shape part moves a typical cell by $13\%$ to $31\%$ of the control cloud's radius, the root mean squared distance of a control cell from $\mu$. For the operators, the bias carries almost all of the mean shift: $\lVert b_p \rVert$ is $2.7$ to $5.1$ against $0.1$ to $0.5$ for $\lVert (A_p - I) \mu \rVert$, because the control cloud sits near the origin of the standardized coordinates. So the bias moves the cloud and the matrix reshapes it.

**What the reshaping buys elsewhere.** On the other endpoints the shape part does consistent, small work. Full minus shift, pooled, with unadjusted 95% intervals and no verdicts:

| arm | $e_p$ | coverage | spread $r$ | $W_1$ | energy |
|---|---|---|---|---|---|
| `aff` | $-0.011$ $[-0.019, -0.005]$ | $+0.014$ $[+0.007, +0.022]$ | $+0.009$ $[-0.006, +0.022]$ | $-0.009$ $[-0.015, -0.004]$ | $-0.031$ $[-0.053, -0.012]$ |
| `exp` | $-0.013$ $[-0.020, -0.007]$ | $+0.016$ $[+0.009, +0.024]$ | $+0.010$ $[-0.005, +0.022]$ | $-0.010$ $[-0.017, -0.004]$ | $-0.034$ $[-0.058, -0.014]$ |
| `auto` | $-0.013$ $[-0.021, -0.005]$ | $+0.013$ $[+0.004, +0.022]$ | $-0.003$ $[-0.027, +0.019]$ | $-0.010$ $[-0.016, -0.004]$ | $-0.036$ $[-0.060, -0.015]$ |
| `tdep` | $-0.012$ $[-0.021, -0.005]$ | $+0.012$ $[+0.004, +0.021]$ | $-0.003$ $[-0.028, +0.019]$ | $-0.009$ $[-0.016, -0.004]$ | $-0.035$ $[-0.059, -0.014]$ |

Every sign favors the full transition where its interval excludes zero: the size of the predicted change is about $0.012$ closer in relative error, on values near $0.5$; coverage moves from about $0.76$ to about $0.77$, toward the nominal $0.80$ and the $0.835$ that real held-out cells score; and the generated populations sit closer to the real ones in per-gene Wasserstein distance and in joint energy distance. Per encoder, the gain in $e_p$ comes from the co-adapted and Geneformer encoders, $0.009$ to $0.021$; on the frozen JEPA encoder the shape part changes $\Delta r$ and $e_p$ by $0.003$ or less. Under the own-control convention the $\Delta r$ and $e_p$ contrasts agree in sign with the ones above and differ from them by at most $0.004$.

## What it means

On four encoders, the form of the transition does no measurable work on the mean effect of an unseen combination. Whether the map is written as $I + M$ or $\exp(M)$, whether it is affine or a nonlinear field, and whether that field depends on time, the pooled pipeline lands within about $0.002$ of $0.882$, and each interval rules out a difference of the size the ledger counts as meaningful. The simplest arm, a directly emitted affine map, is as good as any of them. That fits what the probe measures on the same latents: the response to a perturbation is affine to within about $1.5\%$, and the fields, given the freedom to bend, travel almost straight.

For the operator series this settles a question round 5 could only frame. The continuous-time story behind $\exp(M)$ is unverifiable on snapshot data, and this round shows it is also inconsequential for prediction: the exponential is a parameterization, useful because it starts at the identity and stays invertible, not a modeling assumption that the data reward. Linear dynamics is not too strong an assumption for this transition on these encoders.

It also moves the remaining gap. Each encoder's best transition sits about $0.03$ to $0.04$ below its readout ceiling: $0.029$ on `jepa`, $0.031$ on `joint`, $0.039$ on `random` and $0.028$ on `v2p`. Four forms of the transition, two training objectives and four encoders leave that gap where it was, so it is not a matter of functional form. What it is remains open, and this round offers two observations rather than an answer. The follow-up adds that no richer reshaping map will close it on the mean effect: every arm reduces there to its mean shift, and its reshaping, though real, shows up only as small gains in the size of the change and in the populations. Every arm here transports each control cell deterministically, so a cell's outcome is fixed by its starting point, while the breakdown finds that most perturbations add structure, such as subpopulations, that no affine image of the control cloud has; a transition that lets outcomes vary beyond the starting point is one candidate. And the fields fit the held-out latent clouds better without that reaching the decoded cells, which points at how the decoder reads transported latents as another.

## What it does not mean

- It does not show that perturbation responses are linear in gene expression. The comparison is in each encoder's latent space, after the encoder has done whatever nonlinear work it does.
- It does not show that the forms are equivalent on every endpoint. On populations the fields are slightly worse on `jepa`, and under the own-control convention they predict the size of the change slightly better; neither was the primary endpoint, and neither carries a verdict.
- It does not show that the per-encoder sign pattern for nonlinearity is real. Four uncorrected intervals, one excluding zero, are a hypothesis for a round designed to test it.
- It does not test a stochastic transition. Every arm here is deterministic. Whether letting a cell's outcome vary beyond what its starting point determines improves the generated population is a different question with population endpoints, left to a focused follow-up; the breakdown's finding that most perturbations add structure keeps it worth asking.
- No arm passes additivity. The best pooled arm, $0.884$, is $0.077$ below the additive reference.

## Limits

- The intervals describe the 20 held-out pairs, with seeds averaged per pair and encoders averaged with equal weight. Pairs share genes, so the twenty are not independent.
- Every arm uses one recipe: one penalty weight, one basis size, one network width, one schedule. A different penalty weight could change how far each arm moves, and was not explored.
- The fields are integrated with 20 Euler steps; the gate shows 40 steps changes $\Delta r$ by at most $0.0003$, but a higher-order integrator was not tried.
- The reference flows were trained by flow matching in earlier rounds and re-read here, so the comparison of objectives is between those runs and this round's `tdep`, not within one training round.
- The follow-up's mean shift is taken over the control pool each transition was trained from, and its secondary intervals are unadjusted for the twenty contrasts they cover.
- The probe and the breakdown read each encoder's seed-0 latents only, and both work in a 20-component subspace, which keeps 17% of the variance on `jepa`, 32% on `joint`, 35% on `random` and 89% on `v2p`.

## Scripts and reports

- [`action-operator/05_train_transition.py`](../../action-operator/05_train_transition.py) trains one arm on one encoder and seed, checks the identity start, and writes `stage_b_transition.json` with the recipe, the loss history, the geometry and the held-out latent energy distance.
- [`action-operator/run_round16_pod.sh`](../../action-operator/run_round16_pod.sh) checks every input, runs an on-pod smoke pass at tiny settings, then the 48 trainings with their readouts, the $K = 40$ readouts of the fields, the `jepa` reference re-read, the probe and the breakdown on every encoder, and the scoring.
- [`action-operator/06_score_round16.py`](../../action-operator/06_score_round16.py) holds the protocol and writes `output/round16_compare.json`.
- [`action-operator/08_shift_vs_matrix.py`](../../action-operator/08_shift_vs_matrix.py) holds the follow-up's protocol, decomposes each trained transition into its mean shift and shape part, and scores the mean-shift ablation into `output/round16_shift_vs_matrix.json`; [`action-operator/run_shift_vs_matrix_pod.sh`](../../action-operator/run_shift_vs_matrix_pod.sh) runs it on all 48 transitions. The ablation itself is `--transition-ablate shift` in the three readouts.
- [`action-operator/07_affine_breakdown.py`](../../action-operator/07_affine_breakdown.py) writes the per-perturbation breakdown, and [`co-adaptation/01_koopman_linearity_probe.py`](../../co-adaptation/01_koopman_linearity_probe.py) the probe, which reads an embedding store with `--latents`.
- The transitions themselves are in `ssllab.generative.transition` and `ssllab.generative.operator_perturb`. The [action-operator README](../../action-operator/README.md) describes the sub-program and every script.

---

*Up: [the results ledger](index.md). Previous: [round 15](round-15-what-carries-the-gain.md) · Next: [round 17](round-17-principal-components.md).*
