# action-operator: a perturbation as a transformation of the cell's state

Most generative models of perturbation response treat the perturbation as a label. They read "gene X was activated" as a condition and sample what a perturbed cell looks like. An action operator treats the perturbation as an **action on the state**: a map that takes a control cell's latent representation and carries it to where the perturbed cell lands. The perturbation's effect is then the operator's departure from doing nothing, and two perturbations combine by composing their operators. The idea comes from the sibling [GRL](https://github.com/pleiadian53/GRL) project, where a policy constructs an operator rather than picking an action from a menu. Perturbation response is the first place the idea meets real biological data.

This arm collects the operator's code, its theory series and its open questions in one place, so that the operator can be developed for perturbation response systematically rather than as a side branch of the transition stage. Every result it produces joins the shared [results ledger](../docs/results/index.md), on the same twenty held-out gene pairs, the same references and the same scoring as every other model.

## What the operator is, in this pipeline

The pipeline has three stages. A frozen encoder maps each cell's expression to a 256-dimensional latent $z$. A transition stage carries control latents to perturbed latents. A count decoder turns latents back into expression. An action operator is any map that plays the transition's role for a given perturbation, carrying a latent state to a latent state. It need not be linear, and in general a cell's response is not, so in general no matrix represents it. A matrix exists only in coordinates in which the response happens to close linearly, which is the condition [chapter 2](docs/02-why-linear-koopman.md) works out.

The form tested so far is the matrix one. For a perturbation $p$, a small network maps the perturbation to a short vector of coefficients, the coefficients weight a set of learned basis matrices into a generator matrix $M_p$, and the operator is the generator's matrix exponential, $A_p = \exp(M_p)$, applied to every control latent as $z' = A_p z$. Cells arrive unpaired, because sequencing destroys the cell, so the operator is trained to make the transported control cloud match the observed perturbed cloud as a distribution, using the energy distance, rather than to match individual cells.

The alternative in the same slot is the transport flow, which learns a velocity field $v(z, t, c)$ that depends on the latent $z$, on a transport time $t$ running from 0 to 1, and on the perturbation $c$, and integrates it to carry the control cloud onto the perturbed one. The flow's map from $t = 0$ to $t = 1$ is itself an action operator, a nonlinear one with no matrix form, and the matrix operator is the special case of that flow in which the velocity is linear in the state and constant in time, $v = M_p z$. So the comparison between the two is a comparison between a linear action operator and a general nonlinear one.

## What has been established

**Round 3: the operator ties the flow.** The [first operator round](../docs/results/round-03-action-operator.md) found no gain over the transport flow. Under the corrected conventions of the [re-baseline after round 11](../docs/results/rebaseline-after-round-11.md), the deterministic operator scores 0.848 on $\Delta r$, the correlation between each pair's predicted and measured mean effect, against the flow's 0.837. On $e_p$, the size-aware error of the predicted effect where lower is better, it scores 0.579 against the flow's 0.591. Both sit far from the training-free additive reference, which simply adds the two single-gene effects and reaches an $e_p$ of 0.289.

**Round 4: the commutator does not predict epistasis.** The [operator-algebra round](../docs/results/round-04-operator-algebra.md) gave each gene its own generator and composed pairs inside the group, so that the commutator $[M_A, M_B] = M_A M_B - M_B M_A$ carried the pair's interaction. The pre-registered prediction, that the size of the commutator tracks the measured genetic interaction, was refuted on every test. The run also exposed a conflict: the operator that fit the data had generators far from zero, where the commutator no longer means interaction, and the operator held near zero could not fit the data.

**Round 5: the response is close to affine.** The [Koopman probe](../docs/results/round-05-koopman-probe.md) asked whether the map from the control population to each perturbed population is affine in the frozen encoder's coordinates. It is, within the roughly twenty directions a few hundred cells can resolve: a nonlinear map explains only about 1.5% more of the response than the best affine map. The premise that failed in round 4 was therefore not linearity but size. The response is a large transformation, not a small motion near the identity.

## Two assumptions, only one of them testable

"The operator models the response as a linear dynamical system" bundles two different claims, and this arm keeps them apart.

The first claim is that the **endpoint map** from the control population to the perturbed population is affine in the latent coordinates. That is testable, round 5 tested it on the frozen JEPA encoder, and it held. It has not yet been tested on the encoders that later rounds trained jointly with the decoder, nor on Geneformer's embeddings.

The second claim is that the endpoint map is the result of **linear dynamics with a constant generator** run for one unit of time, which is what writing $A = \exp(M)$ suggests. A Perturb-seq experiment observes two snapshots and nothing in between, so this claim cannot be checked here: it is unverifiable with this data, not merely unverified. In this application $\exp(M)$ works as a parameterization of an endpoint map, valued because it starts at the identity and guarantees invertibility. Round 5's results page states this limit in full.

## The scripts, in order

| script | what it does | ledger |
|---|---|---|
| `01_train_operator.py` | trains the operator $A_p = \exp(M_p)$ for every perturbation on the frozen latents, deterministic or with stochastic coefficients and a per-perturbation residual | round 3 |
| `02_empirical_epistasis.py` | measures each pair's genetic interaction from the data alone: how far the pair's mean effect departs from the sum of its two single-gene effects | round 4 |
| `03_train_operator_algebra.py` | trains one generator per gene and composes pairs in the group through the symmetric product $\exp(M_A/2)\exp(M_B)\exp(M_A/2)$ | round 4 |
| `04_eval_bracket_epistasis.py` | the pre-registered test of whether the commutator's size predicts the measured interaction, against a permutation null | round 4 |
| `run_operator_pod.sh`, `run_operator_algebra_pod.sh`, `sweep_action_weight_pod.sh` | the pod runners for rounds 3 and 4, including the sweep over the least-action penalty that moved the generators back near the identity | rounds 3–4 |
| `05_train_transition.py` | trains one of four transitions on the same latents under one objective: an affine endpoint map with the matrix emitted directly, the same map written as $\exp(M)$, an autonomous nonlinear field $v(z, c)$, and the time-dependent field $v(z, t, c)$ | round 16 |
| `06_score_round16.py` | round 16's pre-registered protocol, as its docstring, and the scorer that implements it: which of the exponential, nonlinearity and time dependence does measurable work | round 16 |
| `07_affine_breakdown.py` | training-free, per perturbation, in round 5's probe subspace: how far the perturbed population is from an affine image of the control population beyond estimation noise, and how much mixture structure the perturbation adds beyond the control population's | round 16 |
| `run_round16_pod.sh` | the round-16 pod job: preflight of every input, a smoke of the whole round at tiny settings, the 48 trainings with their readouts, the reference re-read, the linearity probe on each encoder, and the scorer | round 16 |
| `08_shift_vs_matrix.py` | the round-16 follow-up, protocol in its docstring: splits each trained transition's displacement into its mean shift and its shape part, and scores the transition reduced to its mean shift beside the full one | round 16 follow-up |
| `run_shift_vs_matrix_pod.sh` | the follow-up's pod job: the decomposition and the three readouts of the mean-shift ablation on all 48 trained transitions, then the scorer | round 16 follow-up |

Operator models are scored by the shared evaluation scripts one level up, for example `06_eval_effect_size.py --stage-b operator`. The numerical checks behind the theory series, such as the radius within which the commutator describes a pair's interaction, live in [`docs/checks/`](docs/checks/).

## What comes next

Three directions were open. The second ran as round 16 and absorbed the first, since its $\exp(M)$ arm is the operator re-run on four encoders. **Its answer: none of the three assumptions does measurable work.** Pooled over four encoders, the four transitions score $0.882$ to $0.884$ in $\Delta r$, each adjacent contrast's simultaneous interval lies inside ±0.02, and every arm ties its encoder's transport flow, so the affine map stands as the simpler model and $\exp(M)$ is a parameterization without predictive consequence on these data. A follow-up on the same models shows why they tie: reduced to its mean shift, every transition keeps its $\Delta r$ to within about $0.003$, so on the mean effect each is a learned translation of the control cloud ([round 16](../docs/results/round-16-transition-form.md)). The descriptions below are kept as the design that was run.

**Re-run the operator on the newer encoders.** Every operator so far was trained on the frozen JEPA encoder. Later rounds produced encoders trained jointly with the decoder, both from the JEPA weights and from random weights, and a frozen Geneformer V2 encoder that reads the cells better than the frozen JEPA. Each leaves only about 0.04 of $\Delta r$ between its readout ceiling and its transport flow, so a tie on $\Delta r$ is the likely outcome. The more informative readouts are the size-aware error, the quality of the generated populations, and whether the response stays close to affine on each encoder.

**Separate "linear versus nonlinear" from "continuous-time versus endpoint-only" (round 16, done).** Four transitions on the same latents price each assumption on its own:

- an affine endpoint map with the matrix emitted directly, no exponential;
- the $\exp(M)$ operator;
- an autonomous nonlinear field $v(z, c)$ with no time input;
- the time-dependent transport flow.

The autonomous field matters beyond this experiment. Because it does not depend on time, running it for time $s$ and then for time $t$ is the same as running it for $s + t$, so applying an intervention twice is well defined, which a temporal world model needs and a time-dependent field gives up. The Lie-group picture carries over to it as well: the generator becomes a vector field, and the commutator becomes the bracket of two vector fields.

All four are trained by the same energy-distance objective on the frozen JEPA encoder, round 12's co-adapted encoder, round 13's encoder trained from a random start, and Geneformer V2's embeddings projected to 256 dimensions. The primary endpoint is $\Delta r$ averaged over the four encoders, with three contrasts, one per assumption, and a reading for "no measurable work" when an interval lies wholly within ±0.02. The size-aware error $e_p$ is reported beside it. The protocol is the docstring of [`06_score_round16.py`](06_score_round16.py).

**Composition order is left to the temporal setting.** In Perturb-seq both guides are delivered at once, so the order of two perturbations is not observed, and adding generators, which assumes they commute, is already what the strongest reference does. The ordered composition of the general framework belongs to settings where order is observed, such as digital phenotyping, where sleep and then exercise can differ from the reverse. That setting is developed in the [operator world models](../../../docs/operator_world_models/index.md) series.

## Where to read

- [Action operators: a development](docs/index.md), the theory series: what an operator is, why it is linear, why $\exp(M)$, the generator basis, composition and the commutator, training on unpaired data, the application, and what comes next. Written after the round-4 refutation, and explicit about which premises failed.
- The results ledger: [round 3](../docs/results/round-03-action-operator.md), [round 4](../docs/results/round-04-operator-algebra.md), [round 5](../docs/results/round-05-koopman-probe.md) and the [re-baseline](../docs/results/rebaseline-after-round-11.md).
- [Co-adaptation, chapter 0](../co-adaptation/docs/00-the-premise-as-a-number.md), which builds the instrument round 5 used to measure linearity.
- The library code: [`context_operator.py`](../../../src/ssllab/action_operator/context_operator.py) for the general basis-and-policy operator, [`operator_perturb.py`](../../../src/ssllab/generative/operator_perturb.py) for the round-3 operator, and [`operator_algebra.py`](../../../src/ssllab/generative/operator_algebra.py) for the per-gene generators of round 4.
