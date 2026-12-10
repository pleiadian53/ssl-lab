# When Can the Operator Be Linear? The Koopman Argument

*A cell's response to a perturbation is a tangled nonlinear cascade. Nothing requires that response to be linear, and in the cell's own coordinates it is not, so no matrix represents it there. If we nonetheless model it with a matrix acting on the encoder's latents, that choice deserves suspicion. This chapter asks what would justify it: in which coordinates, if any, a matrix representation exists at all. It borrows a move from classical mechanics, made by the mathematician Bernard Koopman in 1931: you do not linearize the dynamics, you choose coordinates in which they already are linear. It also names the premise our own encoder was never trained to satisfy, and reports what happened when we measured whether it holds anyway. Whether the transition should be linear at all is not settled here. A linear transition is one candidate among several, and the [action-operator arm's open questions](../../action-operator/README.md#what-comes-next) compare them directly.*

> **Recap: where this sits.** [Modeling the transition](07-modeling-the-transition-action-operators.md) built the action operator $A_p = \exp(M_p)$, which transports a control cell's latent to its perturbed counterpart, and showed in its §6 that this operator is not a rival to the transport flow but the *same flow with its velocity field restricted* to be linear in the state and constant in time. [Modeling the readout](08-modeling-the-readout-count-decoder.md) then answered the decoder handoff. Chapter 7 §8 left four things open, and this chapter takes the first: **why should the latent operator be linear at all, and why $\exp(M)$ specifically?**
>
> **Prerequisites and notation.** We reuse the encoder $E$, which maps a cell's expression state $s$ to a latent $z = E(s) \in \mathbb{R}^{256}$, and the operator $A_p$ from Chapter 7. The algebra of composing two operators is developed separately in the foundation series, [The algebra of composition](../../../../docs/action_operator/03-the-algebra-of-composition.md). Every symbol is defined at first use.

---

## 1. What a linear model has to assume

Activating a gene sets off a cascade. Transcription factors bind, feedback loops engage, downstream targets rise and fall on their own timescales, and hours later the cell settles somewhere new. In the cell's own expression coordinates this process is not linear: a response can saturate, switch on only past a threshold, and depend on where the cell started.

A linear map $z' = Az$, where $z$ is a control cell's latent and $z'$ the perturbed one, can do none of those things in the coordinates it acts on: doubling $z$ always doubles $z'$. Using one therefore rests on an assumption about the coordinates rather than about the biology.

> **The assumption.** There are coordinates $z = E(s)$, computed from the cell's state $s$ by an encoder $E$, in which the perturbation's effect is a linear map. The nonlinearity of the cascade is then carried by $E$, which may be as nonlinear as it needs to be, and not by the map.

### What has to be true for the assumption to hold

Cell by cell, the assumption says that every coordinate measured after the perturbation is a fixed linear combination of the coordinates measured before it. Four things have to be true for that.

- **The coordinates contain the right features, and the set closes.** It is not enough for the encoder to include the nonlinear feature the response depends on. Whatever that feature turns into after the perturbation must also be a combination of the coordinates. §3 shows a system that closes after adding a single squared term. Most systems do not close in finitely many coordinates: tracking $s$ under the map $F(s) = s^2$ requires $s^2$, which requires $s^4$, and so on without end.
- **The response is a function of the encoded state.** If two cells with the same latent respond differently, because of how well the guide worked, the cell-cycle phase, or anything else the encoder does not capture, then no map of $z$ describes the response, linear or not. The response is random given $z$.
- **The response neither splits nor merges populations.** An invertible linear map keeps the number of modes of a cloud. A switch-like response, in which some cells flip to a new state and others stay, is linear only in coordinates that behave like indicators of the two outcomes, and smooth encoders represent those poorly.
- **One set of coordinates serves every perturbation.** The encoder is shared, so the same coordinates must close under every perturbation's dynamics at once, which is a stronger demand than closing under one.

The data in this project can check only a weaker, population-level version. Cells arrive unpaired, so what can be tested is whether some affine map carries the control cloud onto the perturbed cloud. That holds whenever the perturbed population has the same shape as the control population up to a shift, a rotation and a stretch, and in particular whenever both are close to Gaussian, because the optimal-transport map between two Gaussians is affine.

There is a biological reason to expect that shape often. A population at steady state is mostly small fluctuations around one stable expression state, which the linear-noise approximation of stochastic gene expression describes as roughly Gaussian. A perturbation that moves the cells to another single stable state leaves a population of the same kind. The population version fails when the perturbation creates a new subpopulation, moves only some of the cells, or reshapes the cloud differently in different directions. Even where it holds, it says nothing about whether individual cells move linearly, since many maps carry one cloud onto the same other cloud.

Finally, the assumption can be made to hold by design rather than hoped for, by training the encoder together with linear per-perturbation maps. §6 describes how deep Koopman methods do it. A constant encoder satisfies any linearity demand trivially, so such training needs an anchor, such as a decoder that must still reconstruct the cell, to keep the coordinates informative.

The rest of the chapter makes these conditions precise. §2 and §3 show when such coordinates exist and why they are exactly what an encoder supplies, §6 notes that our encoder was never trained to supply them, and §7 reports what was measured.

## 2. Koopman's move: change what you track

The move comes from a short 1931 paper by Bernard Koopman on classical mechanics ([Koopman, 1931](https://doi.org/10.1073/pnas.17.5.315)). Quantum mechanics had just been rewritten in terms of linear operators acting on functions. Koopman showed that classical mechanics admits the same description: however nonlinear the motion of the state, its action on *functions of the state* is still linear, exactly and not as an approximation.

John von Neumann used the idea within a year to prove the ergodic theorem of statistical mechanics, described at the end of this section. After that it lived mostly in pure mathematics until the mid-2000s, when Igor Mezić and his collaborators revived it for modeling nonlinear systems from data ([Mezić, 2005](https://doi.org/10.1007/s11071-005-2824-x)). That revival led to deep Koopman methods, which train a neural-network encoder to find coordinates in which the dynamics are linear; §6 returns to them.

Two observations explain why anyone would want this, and they are worth having before the formalism.

**Measurements are what you actually have.** Nobody observes the full state of a cell, or of a turbulent fluid. What arrives is a list of numbers read off the state: gene counts, the temperature at a sensor, a position. Quantum mechanics had already made those readings, called *observables*, the primary objects of the theory, and Koopman asked whether classical mechanics could be told the same way. For modeling from data the appeal is direct, because a theory of how measurements evolve is a theory of what is in your dataset.

**Linear systems are the ones we can solve.** For a linear system the toolkit is complete. Eigenvalues say what grows, what decays and what oscillates; solutions add; predicting any number of steps ahead is a matrix power. Nonlinear systems have no comparable toolkit. The usual workaround, linearizing with the Jacobian around a fixed point, holds only near that point. Koopman offers linearity that holds everywhere, and charges for it in a different currency: dimension.

If you have fit a regression with polynomial features, you have seen this trade already. A curve that no straight line fits in $x$ is fit by a weighted sum of the features $x$, $x^2$ and $x^3$: nonlinear in the input, linear in the features. Koopman does the same for dynamics. The functions of the state play the role of the features, and §3 shows a case where three of them suffice.

The idea still sounds like a trick. Take any nonlinear dynamical system on a state $s$:

$$s_{t+1} = F(s_t),$$

where $F$ is the update rule, as nonlinear as you like. Instead of tracking the *state*, track **observables**: functions $g$ that read some scalar off the state, $g : \mathcal{S} \to \mathbb{R}$. An observable is any measurement you could make, such as "the expression of gene 12," or "the total UMI count," or "the square of the expression of gene 12."

Now define the **Koopman operator** $\mathcal{K}$, which advances an observable by one step:

$$(\mathcal{K}g)(s) = g\big(F(s)\big).$$

Read it slowly: $\mathcal{K}$ takes the *function* $g$ and returns a new *function*, the one that says "what $g$ will read after one step, as a function of where you are now."

Here is the claim. **$\mathcal{K}$ is linear. Exactly, always, for every $F$, no matter how nonlinear $F$ is.** The proof is one line:

$$\big(\mathcal{K}(\alpha g_1 + \beta g_2)\big)(s) = (\alpha g_1 + \beta g_2)\big(F(s)\big) = \alpha g_1\big(F(s)\big) + \beta g_2\big(F(s)\big) = \big(\alpha \mathcal{K}g_1 + \beta \mathcal{K}g_2\big)(s).$$

Nothing was assumed about $F$. The linearity comes from the fact that $\mathcal{K}$ acts by *composition with $F$*, and composition distributes over sums of functions for free.

The crucial distinction, and the one that trips everybody: **$\mathcal{K}$ is linear in the observable, not in the state.** The nonlinearity of $F$ has not been approximated away or ignored. It has been *moved*, out of the operator and into the observables the operator acts on.

> **A worked example.** Take a state that is a single number, the update $F(s) = s^2$, and two observables, $g(s) = s + 1$ and $h(s) = 2s$.
>
> Applying $\mathcal{K}$ means replacing $s$ by $F(s)$ inside the observable. So $(\mathcal{K}g)(s) = g(s^2) = s^2 + 1$, and $(\mathcal{K}h)(s) = h(s^2) = 2s^2$.
>
> Now add first and apply $\mathcal{K}$ second. The sum is $(g + h)(s) = (s + 1) + 2s = 3s + 1$, so $\big(\mathcal{K}(g + h)\big)(s) = 3s^2 + 1$. That is exactly $(\mathcal{K}g)(s) + (\mathcal{K}h)(s) = (s^2 + 1) + 2s^2$.
>
> Check it at $s = 3$. The next state is $F(3) = 9$, where the combined observable reads $3 \cdot 9 + 1 = 28$. The two pieces give $(\mathcal{K}g)(3) + (\mathcal{K}h)(3) = 10 + 18 = 28$.
>
> The map on states is not linear: $F(1 + 2) = 9$, while $F(1) + F(2) = 5$. The map on observables is. The squaring has not gone anywhere; it sits inside $\mathcal{K}g$ as the $s^2$, and $\mathcal{K}$ carries it along.

Nothing is free, and here is the bill. The space of all observables is a **function space**, and it is infinite-dimensional. So Koopman trades a nonlinear finite-dimensional problem for a linear infinite-dimensional one. That is a real trade, not a free lunch, and whether it is a good one depends entirely on the next step.

> **What von Neumann used it for.** ([von Neumann, 1932](https://doi.org/10.1073/pnas.18.1.70))
>
> Statistical mechanics rests on one question, and a billiard ball makes it concrete. A ball rolls without friction on a table shaped like a stadium. Its energy never changes, so its speed is fixed, and only its position and direction vary.
>
> ![Three panels on a stadium-shaped billiard table with the left half shaded. Panel 1: a typical launch criss-crosses the whole table. Panel 2: the running share of time this ball spends on the left half wobbles early, then settles onto one half, the dashed state-average line, while a trapped launch stays at one. Panel 3: the trapped launch bounces straight up and down between the two flat sides, inside the left half, forever.](../../action-operator/docs/assets/stadium-billiard.svg)
>
> There are two ways to ask how much time the ball spends on the left half:
>
> - **The time average.** Watch one ball for a long time and record the share of time it spends there. Panel 2 plots it.
> - **The state average.** Take every state the ball could have at that speed, each position paired with each direction, and count the share that put the ball on the left half. The answer is one half.
>
> The *ergodic question* is whether the two agree. Physics needs them to, because watching a gas of $10^{23}$ molecules forever is impossible, while averaging over its possible states can be computed.
>
> Koopman's operator settled it. A Hamiltonian flow preserves volume in the space of states, so the operator it induces on functions preserves their length, and the spectral theory of such operators shows that the time average always settles. It equals the state average when the system is **ergodic**, meaning almost no launch gets trapped in part of the table. Leonid Bunimovich proved in the 1970s that the stadium is ergodic. Trapped launches still exist, like the one in panel 3, but a ball launched at random lands on one with probability zero.

## 3. The bargain: an invariant subspace, which is exactly what an encoder is

An infinite-dimensional linear operator is not something you can put in a checkpoint. But you may not need all of it.

Suppose you can find a *finite* collection of observables $g_1, \dots, g_D$ whose span is **closed** under $\mathcal{K}$: applying $\mathcal{K}$ to any combination of them returns another combination of the same $D$ functions, never anything outside. Such a span is a **Koopman-invariant subspace**. On it, $\mathcal{K}$ is no longer an abstract infinite-dimensional object. It is a $D \times D$ **matrix**.

And now look at what those $D$ observables are, collected into a vector:

$$z = \big(g_1(s), g_2(s), \dots, g_D(s)\big) = E(s).$$

**That is an encoder.** The observable map and the encoder are the same object. Which delivers the reframe this whole chapter exists for:

> **Linearity is not an assumption about the biology. It is a demand on the encoder.** You are not claiming the cascade is linear. You are asking the representation to be a set of coordinates in which it *already* is. The nonlinearity does not get approximated. It gets absorbed into the definition of the coordinates.

### A worked example, so this is not just a promise

The classic demonstration is two-dimensional and completely explicit. Take the system

$$\dot{s}_1 = \mu s_1, \qquad \dot{s}_2 = \lambda\big(s_2 - s_1^2\big),$$

where $\mu$ and $\lambda$ are constants and the dot means the time derivative. This is genuinely nonlinear: the $s_1^2$ term is a parabola, and trajectories bend around it.

Now add **one** observable. Track $s_1$, $s_2$, and the square:

$$y_1 = s_1, \qquad y_2 = s_2, \qquad y_3 = s_1^2.$$

Differentiate each, using the chain rule on the third:

$$\dot{y}_1 = \mu s_1 = \mu y_1,$$
$$\dot{y}_2 = \lambda(s_2 - s_1^2) = \lambda y_2 - \lambda y_3,$$
$$\dot{y}_3 = 2 s_1 \dot{s}_1 = 2 s_1 (\mu s_1) = 2\mu s_1^2 = 2\mu y_3.$$

Every right-hand side is a linear combination of $y_1, y_2, y_3$. In matrix form:

$$\frac{d}{dt}\begin{pmatrix} y_1 \\ y_2 \\ y_3 \end{pmatrix} = \begin{pmatrix} \mu & 0 & 0 \\ 0 & \lambda & -\lambda \\ 0 & 0 & 2\mu \end{pmatrix} \begin{pmatrix} y_1 \\ y_2 \\ y_3 \end{pmatrix}.$$

A nonlinear system in two dimensions became an **exactly linear** system in three. Not approximately. Not to first order. Exactly, everywhere, for all time. The price was one extra coordinate, and the coordinate we added was precisely the nonlinearity that was causing the trouble.

This is the entire Koopman argument in one example. The system did not change. The coordinates did.

## 4. Why $\exp(M)$, and not just any matrix

Chapter 7 §6 answered this from the flow side: restrict a velocity field to $v(z) = Mz$, integrate $\dot z = Mz$, and the time-1 map is $z(1) = \exp(M) z(0)$. The Koopman picture gives the same answer from the other direction, and the two turn out to be one story.

In continuous time you do not get a single Koopman operator but a **family**, one for each elapsed time $t$, written $\mathcal{K}_t$. That family has an obvious property: evolving for time $t$ and then for time $u$ is the same as evolving for time $t+u$, and evolving for no time does nothing:

$$\mathcal{K}_{t+u} = \mathcal{K}_t \mathcal{K}_u, \qquad \mathcal{K}_0 = I.$$

A family like that is called a **one-parameter semigroup**, and every such family is generated by a single object. There is an operator $L$, the **Koopman generator**, with

$$\mathcal{K}_t = \exp(t L).$$

Restrict to a $D$-dimensional invariant subspace and $L$ becomes a $D \times D$ matrix, which is our $M$. The time-1 operator is $\exp(M)$.

> **The punchline.** $\exp$ is not a parameterization trick chosen to make optimization convenient. **It is what the Koopman family is.** $M$ is the generator of the dynamics; $A = \exp(M)$ is the evolution those dynamics produce. Writing $A = \exp(M)$ is not a way of representing an operator. It is the statement that the operator *came from* a flow.

Every property Chapter 7 leaned on now arrives as a consequence rather than a design choice:

| property | why it follows |
|---|---|
| $A$ is invertible | $\exp(M)$ is invertible for every $M$, with inverse $\exp(-M)$. Dynamics run backwards. |
| $A = I$ at initialization | $\exp(0) = I$. A zero generator is a system that does not evolve, so "this perturbation does nothing" is the natural starting point rather than an imposed one. |
| effects are small departures | $\lVert M \rVert$ small means the generator is weak, so the least-action penalty is a statement about the *dynamics*, not a regularizer bolted on. This is the one row the data did not bear out: Round 4 of the [results ledger](../results/round-04-operator-algebra.md) found the fitted generators at a median norm of about $12.4$, large rather than small, and Round 5 found the response they encode close to affine. Near-identity failed; linearity did not. |
| $M$ is easy to emit | generators live in a flat vector space, where a network can output anything; operators live on a curved manifold, where it cannot. |
| composition is clean | $\exp(M)^k = \exp(kM)$, and two different operators compose through the algebra developed in [the algebra of composition](../../../../docs/action_operator/03-the-algebra-of-composition.md). |

## 5. But there is no time in a Perturb-seq experiment

An honest objection to everything above: the Koopman story is about **dynamics**, and our setting has no clock. We do not observe a trajectory. We observe a control population and a perturbed population, and that is all.

The resolution is that the dynamics are real but unobserved. A cell hit with a CRISPR guide does not jump to its new state; it *runs* there, over hours of cascade, and then settles. The process exists. We simply measure only its endpoint, once, destructively.

So the operator models the **time-1 map of the response dynamics**, where "time 1" means "after the response has settled" and the normalization to $1$ is bookkeeping. This is the same move the transport flow already makes: its interpolation parameter $t$ running from $0$ to $1$ is not physical time either, just a dial that carries a control latent to a perturbed one. Chapter 7's generalization map calls this the $T=1$ corner of a temporal world model, and the Koopman framing is why that corner is a corner of anything: the same generator, evolved for longer or applied repeatedly, *is* the temporal case.

One more piece follows. Different perturbations induce different dynamics, so each gets its own generator. Writing $c = e(p)$ for the gene-set embedding of perturbation $p$, the model learns a **family of Koopman generators indexed by the intervention**, $M(c)$, which is exactly what the policy $\alpha = \pi(c)$ produces. This is action-conditioned Koopman, and it is the same construction the [operator world models](../../../../docs/operator_world_models/03-conditioning-jepa-on-actions.md) series applies to interventions in time.

## 6. The premise we never trained for

Here is the part that matters most, and it is a limitation rather than a defense.

The Koopman argument has a **premise**, and §3 stated it plainly: the encoder must supply observables spanning a subspace that is (approximately) closed under $\mathcal{K}$. Everything above is conditional on that. A linear operator on coordinates that are *not* Koopman-invariant is exactly the crude approximation the §1 objection accused us of, with no defense at all.

Methods built on this premise satisfy it *by construction*. Deep Koopman approaches train the encoder **jointly** with the linear operator, so the encoder is pushed toward coordinates in which the dynamics close. The linearity is not hoped for; it is optimized for. That joint training is the whole point.

**Our encoder was never asked.** Stage A trains the JEPA encoder by masked prediction: infer the embedding of held-out gene groups from the groups you can see. It is a good objective and it produces a good representation, and *nothing in it mentions dynamics at all*. There is no term that rewards a latent in which perturbation responses compose linearly. We then froze that encoder and bolted an operator on top.

So the honest status is: **we adopted the Koopman form without the Koopman training.** The operator is linear because we made it linear, and the argument that licenses linearity assumes a property of the encoder that our pipeline never optimized for. Round 5 has since checked it, and §7 reports what it found.

This connects to the two findings that dominate the current ledger. The [ceiling analysis](../../../../docs/experimental-method/07-the-ceiling.md) showed the frozen representation is *information-rich*, since a linear readout of it scores $0.852$, above the original from-scratch baseline's $0.766$ and just below the $0.858$ of the stronger baseline that round 6 of the [results ledger](../results/round-06-conditioned-encoder.md) made the strongest learned baseline, but also that the representation was never shaped for the thing consuming it. That is the same complaint in a different stage: the encoder was not co-adapted with the decoder, and it was not co-adapted with the dynamics either. It was trained alone, for a different objective, and then asked to serve two masters that had no say in it.

Which is why the ledger's standing open question, **unfreezing the encoder**, was the biggest swing left, and it is now under way as the [co-adaptation program](../../co-adaptation/README.md). The Koopman argument does not merely say "try joint training." It says *what to train it for*: coordinates in which the intervention's dynamics close linearly. The program's first measurement, reported in §7, changed the order of work. Phase 1 co-adapts the encoder with the decoder, where the ceiling locates the largest loss, and it comes next. Phase 2, which would co-adapt the encoder with the operator under a Koopman objective, has lost its linearization motive, because the frozen latents already respond close to affinely. Its other motive stays open: re-coordinatizing the encoder so that perturbations become small, well-conditioned motions in which the near-identity prior and the composition algebra would apply.

## 7. What the evidence says, and what it does not

Does our latent happen to be Koopman-ish anyway?

There is one suggestive data point, and it is weaker than it looks. The action operator, which restricts the velocity field to be linear, landed in a **dead tie** with the free transport flow, whose velocity field is an unrestricted neural network. If the latent dynamics were badly nonlinear, forcing them through a linear map should have *hurt*. It did not.

That reads like evidence for the premise, and it is worth almost nothing, because the ceiling explains it away. Stage B is **saturated**: an oracle that produces the real perturbed latents scores $0.679$, and the flow already scores $0.648$. There was only $0.031$ of room for *any* Stage B to distinguish itself. A metric with three points of headroom cannot tell a linear transition from a nonlinear one, so the tie is equally consistent with "the latent is approximately Koopman-invariant" and with "this benchmark could not have noticed either way." That is a genuine confound and it should not be argued around.

So the benchmark cannot test the premise. The premise is still **testable**, though, and it has now been tested. A direct check does not need the benchmark at all: fit a linear map from control latents to perturbed latents, fit a flexible nonlinear one on the same cells, and compare how well each predicts *the latent transition itself* rather than the downstream score. The [probe logic](../../../../docs/experimental-method/07a-probes-and-weak-instruments.md) applies unchanged: if the linear map does nearly as well, the coordinates are close to invariant and the operator's central assumption is earned. If the nonlinear map wins decisively, the JEPA latent is not a Koopman embedding, the linearity really is the crude approximation §1 feared, and the honest fix is to train an encoder that makes it true.

Round 5 of the [results ledger](../results/round-05-koopman-probe.md) ran this check, and [co-adaptation chapter 0](../../co-adaptation/docs/00-the-premise-as-a-number.md) builds it in full. Because sequencing destroys cells there are no before-and-after pairs to fit on, so the test that ran is distributional rather than per-pair. For each perturbation, an affine map and a residual network are each fitted to carry the control cloud onto the perturbed cloud by energy distance, and both are scored on held-out cells. The endpoint is a calibrated nonlinear gap: the fraction of the measurable response that the nonlinear map explains beyond the affine one, minus the same fraction measured on a synthetic cloud that is exactly affine by construction. On the $103$ single-gene perturbations its median is $0.015$, with a 95% interval of $[0.003, 0.032]$, against a pre-registered bar of $0.10$ for calling the latent nonlinear. The interval excludes zero, so by the letter of the rule the verdict is inconclusive, but in substance the response is close to affine. Among the half of the perturbations with the largest responses the median gap is only $0.005$. Two limits bound the reading. The test runs in the top $20$ principal components of the latent, which hold $17\%$ of its variance, because that is as large a subspace as a few hundred cells per perturbation can measure. And it speaks about populations, not individual cells: an affine map is sufficient to move one cloud onto the other.

So in the subspace the data can resolve, the frozen latent behaves approximately like a Koopman embedding, by the luck of the representation rather than by any training that asked for it. That also explains Round 4's large generators. The response in these coordinates is a large transformation, but an affine one, so what failed there was the near-identity premise and not linearity.

## 8. What this chapter does and does not license

**It licenses the form.** A linear latent operator is not a crude approximation of a nonlinear cascade. It is exact on a Koopman-invariant subspace, and the price of exactness is coordinates rather than fidelity. The matrix exponential is not a trick; it is the semigroup the dynamics generate, and invertibility, the identity start, the least-action prior, and clean composition are all consequences of that rather than separate choices.

**It does not license our instance by itself.** Everything above is conditional on an encoder that supplies Koopman coordinates, and ours was trained by masked prediction with no dynamical objective, then frozen. The form is defensible. Whether the instance earns it was measurable rather than merely arguable, and Round 5 measured it: in the subspace the data can resolve, the frozen latents respond close to affinely, so linearity is approximately earned, by the representation rather than by training. The near-identity start that the form makes natural is not earned, since the response in these coordinates is large.

> **Throughline.** You do not linearize the dynamics, you choose coordinates in which they are already linear, and the encoder is that choice. The Koopman operator is exactly linear on observables and infinite-dimensional; an invariant subspace makes it a matrix; the semigroup makes that matrix an exponential; and the generator is the object the model should learn. All of which holds precisely to the degree that the encoder supplies such coordinates. Ours was not built to, and in the subspace we can measure it approximately does anyway.

---

*Previous: [Modeling the readout — count decoders](08-modeling-the-readout-count-decoder.md). Up: [the method series](index.md). The algebra of composing two operators, and what it says about epistasis, is developed in the foundation series' [algebra of composition](../../../../docs/action_operator/03-the-algebra-of-composition.md); its application to two-gene perturbations is developed in [chapter 5 of the action-operator series](../../action-operator/docs/05-composition.md) and was tested in Round 4 of the results ledger, where the commutator of two genes' generators failed to predict their measured interaction. Current state of play: [the results ledger](../results/index.md).*
