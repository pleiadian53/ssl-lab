# 2. When can the operator be linear?

*A cell's response to an intervention is a tangled nonlinear cascade. Nothing requires that response to be linear, and in the cell's own coordinates it is not, so no matrix represents it there. If we nonetheless model it with a matrix acting on the encoder's latents, that choice deserves suspicion, and this chapter asks what would justify it: in which coordinates, if any, a matrix representation exists at all. The justification is not that the cascade is roughly linear. It borrows a move from classical mechanics, made by the mathematician Bernard Koopman in 1931: instead of linearizing the dynamics, change what you track until the dynamics are already linear in it. The chapter derives that carefully, shows a case where it is exact, and then states the premise it rests on, which our own encoder was never trained to satisfy, and which a later measurement found it approximately satisfies anyway. Whether the transition should be linear at all is not settled here. A linear transition is one candidate among several, and the [arm's open questions](../README.md#what-comes-next) compare them directly.*

> **Where this sits.** [Chapter 1](01-what-an-operator-is.md) established *what* the latent operator is and *what makes it mean anything*: the commuting square, which forces the built operator to be the faithful image of the real one. It left the operator's **form** open. This chapter asks when $f_\theta$ can be linear, and what that would demand of the encoder. The two turn out to be the same equation read twice, which is §6.

---

## 1. What a linear model has to assume

Activating a gene sets off a cascade. Transcription factors bind, feedback loops engage, downstream targets rise and fall on their own timescales, and hours later the cell settles somewhere new. In the cell's own expression coordinates this process is not linear: a response can saturate, switch on only past a threshold, and depend on where the cell started.

A linear map $z' = Az$, where $z$ is a control cell's latent and $z'$ the perturbed one, can do none of those things in the coordinates it acts on: doubling $z$ always doubles $z'$. Using one therefore rests on an assumption about the coordinates rather than about the biology.

> **The assumption.** There are coordinates $z = E(s)$, computed from the cell's state $s$ by an encoder $E$, in which the perturbation's effect is a linear map. The nonlinearity of the cascade is then carried by $E$, which may be as nonlinear as it needs to be, and not by the map.

### What has to be true for the assumption to hold

Cell by cell, the assumption says that every coordinate measured after the perturbation is a fixed linear combination of the coordinates measured before it. Four things have to be true for that.

- **The coordinates contain the right features, and the set closes.** It is not enough for the encoder to include the nonlinear feature the response depends on. Whatever that feature turns into after the perturbation must also be a combination of the coordinates. §4 shows a system that closes after adding a single squared term. Most systems do not close in finitely many coordinates: tracking $s$ under the map $F(s) = s^2$ requires $s^2$, which requires $s^4$, and so on without end. §5 explains which coordinates do close.
- **The response is a function of the encoded state.** If two cells with the same latent respond differently, because of how well the guide worked, the cell-cycle phase, or anything else the encoder does not capture, then no map of $z$ describes the response, linear or not. The response is random given $z$.
- **The response neither splits nor merges populations.** An invertible linear map keeps the number of modes of a cloud. A switch-like response, in which some cells flip to a new state and others stay, is linear only in coordinates that behave like indicators of the two outcomes, and smooth encoders represent those poorly.
- **One set of coordinates serves every perturbation.** The encoder is shared, so the same coordinates must close under every perturbation's dynamics at once, which is a stronger demand than closing under one. §8 returns to this.

The data in this project can check only a weaker, population-level version. Cells arrive unpaired, so what can be tested is whether some affine map carries the control cloud onto the perturbed cloud. That holds whenever the perturbed population has the same shape as the control population up to a shift, a rotation and a stretch, and in particular whenever both are close to Gaussian, because the optimal-transport map between two Gaussians is affine.

There is a biological reason to expect that shape often. A population at steady state is mostly small fluctuations around one stable expression state, which the linear-noise approximation of stochastic gene expression describes as roughly Gaussian. A perturbation that moves the cells to another single stable state leaves a population of the same kind. The population version fails when the perturbation creates a new subpopulation, moves only some of the cells, or reshapes the cloud differently in different directions. Even where it holds, it says nothing about whether individual cells move linearly, since many maps carry one cloud onto the same other cloud.

Finally, the assumption can be made to hold by design rather than hoped for, by training the encoder together with linear per-perturbation maps. §9 describes how deep Koopman methods do it. A constant encoder satisfies any linearity demand trivially, so such training needs an anchor, such as a decoder that must still reconstruct the cell, to keep the coordinates informative.

The rest of the chapter makes these conditions precise. §2 to §5 show when such coordinates exist, §6 shows that it is the same condition as Chapter 1's commuting square, and §9 and §10 report whether our encoder satisfies it.

## 2. Koopman's move: track functions, not states

The move comes from a short 1931 paper by Bernard Koopman on classical mechanics ([Koopman, 1931](https://doi.org/10.1073/pnas.17.5.315)). Quantum mechanics had just been rewritten in terms of linear operators acting on functions. Koopman showed that classical mechanics admits the same description: however nonlinear the motion of the state, its action on *functions of the state* is still linear, exactly and not as an approximation.

John von Neumann used the idea within a year to prove the ergodic theorem of statistical mechanics, described at the end of this section. After that it lived mostly in pure mathematics until the mid-2000s, when Igor Mezić and his collaborators revived it for modeling nonlinear systems from data ([Mezić, 2005](https://doi.org/10.1007/s11071-005-2824-x)). That revival led to deep Koopman methods, which train a neural-network encoder to find coordinates in which the dynamics are linear; §9 returns to them.

Two observations explain why anyone would want this, and they are worth having before the formalism.

**Measurements are what you actually have.** Nobody observes the full state of a cell, or of a turbulent fluid. What arrives is a list of numbers read off the state: gene counts, the temperature at a sensor, a position. Quantum mechanics had already made those readings, called *observables*, the primary objects of the theory, and Koopman asked whether classical mechanics could be told the same way. For modeling from data the appeal is direct, because a theory of how measurements evolve is a theory of what is in your dataset.

**Linear systems are the ones we can solve.** For a linear system the toolkit is complete. Eigenvalues say what grows, what decays and what oscillates; solutions add; predicting any number of steps ahead is a matrix power. Nonlinear systems have no comparable toolkit. The usual workaround, linearizing with the Jacobian around a fixed point, holds only near that point. Koopman offers linearity that holds everywhere, and charges for it in a different currency: dimension.

If you have fit a regression with polynomial features, you have seen this trade already. A curve that no straight line fits in $x$ is fit by a weighted sum of the features $x$, $x^2$ and $x^3$: nonlinear in the input, linear in the features. Koopman does the same for dynamics. The functions of the state play the role of the features, and §4 shows a case where three of them suffice.

The idea still reads like sleight of hand. Take any dynamical system on a state $s$,

$$s_{t+1} = F(s_t),$$

with $F$ as nonlinear as you like. Instead of tracking the *state*, track **observables**: functions that read some number off the state,

$$g : \mathcal{S} \to \mathbb{R}.$$

An observable is any measurement you could make. "The expression of gene 12" is an observable. So is "the total UMI count," and so is "the square of the expression of gene 12," and so is any nonlinear function of the state you care to name.

Now define the **Koopman operator** $\mathcal{K}$, which advances an observable by one step of the dynamics:

$$(\mathcal{K}g)(s) = g\big(F(s)\big).$$

Read that slowly, because the types matter. $\mathcal{K}$ eats a *function* $g$ and returns a *function*: the one that answers "what will $g$ read after one step, as a function of where we are now."

**Claim: $\mathcal{K}$ is linear. Exactly, always, for every $F$, however nonlinear $F$ is.** The proof is one line. Take two observables $g_1, g_2$ and two scalars $\alpha, \beta$:

$$\big(\mathcal{K}(\alpha g_1 + \beta g_2)\big)(s) = (\alpha g_1 + \beta g_2)\big(F(s)\big) = \alpha g_1\big(F(s)\big) + \beta g_2\big(F(s)\big) = \big(\alpha \mathcal{K}g_1 + \beta \mathcal{K}g_2\big)(s).$$

Nothing was assumed about $F$. The linearity comes from the fact that $\mathcal{K}$ acts by *composition with $F$ on the inside*, and composition distributes over sums of functions for free.

The distinction that trips everyone, worth stating flatly:

> **$\mathcal{K}$ is linear in the observable, not in the state.** The nonlinearity of $F$ has not been approximated away, ignored, or linearized about a fixed point. It has been **moved**, out of the operator and into the arguments the operator acts on.

> **A worked example.** Take a state that is a single number, the update $F(s) = s^2$, and two observables, $g(s) = s + 1$ and $h(s) = 2s$.
>
> Applying $\mathcal{K}$ means replacing $s$ by $F(s)$ inside the observable. So $(\mathcal{K}g)(s) = g(s^2) = s^2 + 1$, and $(\mathcal{K}h)(s) = h(s^2) = 2s^2$.
>
> Now add first and apply $\mathcal{K}$ second. The sum is $(g + h)(s) = (s + 1) + 2s = 3s + 1$, so $\big(\mathcal{K}(g + h)\big)(s) = 3s^2 + 1$. That is exactly $(\mathcal{K}g)(s) + (\mathcal{K}h)(s) = (s^2 + 1) + 2s^2$.
>
> Check it at $s = 3$. The next state is $F(3) = 9$, where the combined observable reads $3 \cdot 9 + 1 = 28$. The two pieces give $(\mathcal{K}g)(3) + (\mathcal{K}h)(3) = 10 + 18 = 28$.
>
> The map on states is not linear: $F(1 + 2) = 9$, while $F(1) + F(2) = 5$. The map on observables is. The squaring has not gone anywhere; it sits inside $\mathcal{K}g$ as the $s^2$, and $\mathcal{K}$ carries it along.

Nothing is free, and here is the bill. The space of all observables is a *function space*, and it is infinite-dimensional. Koopman trades a nonlinear finite-dimensional problem for a linear infinite-dimensional one. Whether that is a good trade depends entirely on the next step.

> **What von Neumann used it for.** ([von Neumann, 1932](https://doi.org/10.1073/pnas.18.1.70))
>
> Statistical mechanics rests on one question, and a billiard ball makes it concrete. A ball rolls without friction on a table shaped like a stadium. Its energy never changes, so its speed is fixed, and only its position and direction vary.
>
> ![Three panels on a stadium-shaped billiard table with the left half shaded. Panel 1: a typical launch criss-crosses the whole table. Panel 2: the running share of time this ball spends on the left half wobbles early, then settles onto one half, the dashed state-average line, while a trapped launch stays at one. Panel 3: the trapped launch bounces straight up and down between the two flat sides, inside the left half, forever.](assets/stadium-billiard.svg)
>
> There are two ways to ask how much time the ball spends on the left half:
>
> - **The time average.** Watch one ball for a long time and record the share of time it spends there. Panel 2 plots it.
> - **The state average.** Take every state the ball could have at that speed, each position paired with each direction, and count the share that put the ball on the left half. The answer is one half.
>
> The *ergodic question* is whether the two agree. Physics needs them to, because watching a gas of $10^{23}$ molecules forever is impossible, while averaging over its possible states can be computed.
>
> Koopman's operator settled it. A Hamiltonian flow preserves volume in the space of states, so the operator it induces on functions preserves their length, and the spectral theory of such operators shows that the time average always settles. It equals the state average when the system is **ergodic**, meaning almost no launch gets trapped in part of the table. Leonid Bunimovich proved in the 1970s that the stadium is ergodic. Trapped launches still exist, like the one in panel 3, but a ball launched at random lands on one with probability zero.

## 3. The bargain: a finite invariant subspace

An infinite-dimensional linear operator is not something you can store in a checkpoint. But you may not need all of it.

Suppose you can find a *finite* set of observables $g_1, \dots, g_D$ whose span is **closed** under $\mathcal{K}$: applying $\mathcal{K}$ to any one of them returns a combination of the same $D$ functions and never anything outside. In symbols, for each $i$ there are coefficients $A_{ij}$ with

$$\mathcal{K}g_i = \sum_{j=1}^{D} A_{ij} g_j .$$

Such a span is a **Koopman-invariant subspace**, and on it $\mathcal{K}$ is no longer abstract. It is the $D \times D$ matrix $A$.

Now watch what those observables are when you stack them into a vector:

$$z = \big(g_1(s), g_2(s), \dots, g_D(s)\big) = E(s).$$

**That is an encoder.** And the dynamics of $z$ follow immediately:

$$z'_i = g_i(s') = g_i\big(F(s)\big) = (\mathcal{K}g_i)(s) = \sum_j A_{ij} g_j(s) = (Az)_i,$$

so $z' = Az$, exactly. The latent operator of Chapter 1 *is* the Koopman operator restricted to the span of the encoder's coordinates.

> **The reframe this chapter exists for.** Linearity is not an assumption about the biology. It is a **demand on the encoder**. You are not claiming the cascade is linear; you are asking the representation to be a set of coordinates in which it already is. The nonlinearity is not approximated, it is absorbed into the definition of the coordinates.

A note on conventions, since sources differ and the mismatch causes real confusion: with the convention above, $\mathcal{K}g_i = \sum_j A_{ij} g_j$, the latent evolves as $z' = Az$ with no transpose. Some treatments expand in coordinates the other way and carry an $A^\top$. The content is identical; only the bookkeeping differs.

## 4. A case where it is exact

The reframe is a promise until you see it pay. The classic demonstration is small enough to check by hand.

Take the system

$$\dot{s}_1 = \mu s_1, \qquad \dot{s}_2 = \lambda\big(s_2 - s_1^2\big),$$

with constants $\mu, \lambda$ and the dot meaning a time derivative. This is genuinely nonlinear: the $s_1^2$ term bends every trajectory around a parabola, and no change of *state* variables removes it.

Now add **one** observable. Track $s_1$, $s_2$, and the square:

$$y_1 = s_1, \qquad y_2 = s_2, \qquad y_3 = s_1^2 .$$

Differentiate each, using the chain rule on the third:

$$\dot{y}_1 = \mu s_1 = \mu y_1,$$
$$\dot{y}_2 = \lambda(s_2 - s_1^2) = \lambda y_2 - \lambda y_3,$$
$$\dot{y}_3 = 2 s_1 \dot{s}_1 = 2 s_1 (\mu s_1) = 2\mu s_1^2 = 2\mu y_3 .$$

Every right-hand side is a linear combination of $y_1, y_2, y_3$. In matrix form:

$$\frac{d}{dt}\begin{pmatrix} y_1 \\ y_2 \\ y_3 \end{pmatrix} = \begin{pmatrix} \mu & 0 & 0 \\ 0 & \lambda & -\lambda \\ 0 & 0 & 2\mu \end{pmatrix} \begin{pmatrix} y_1 \\ y_2 \\ y_3 \end{pmatrix}.$$

A nonlinear system in two dimensions became an **exactly linear** system in three. Not approximately, not to first order, not near a fixed point: exactly, everywhere, for all time. The price was one extra coordinate, and the coordinate we added was precisely the nonlinearity that was causing the trouble.

The system did not change. The coordinates did. That is the entire Koopman argument, and everything else is about when you can find such coordinates and what it costs when you cannot.

## 5. Why finite invariant subspaces exist at all

The worked example might look like a lucky accident. It is not, and the reason is worth knowing because it tells you what kind of object you are asking the encoder to learn.

A **Koopman eigenfunction** is an observable $\varphi$ that the dynamics merely rescale:

$$\mathcal{K}\varphi = e^{\lambda}\varphi .$$

Such a function evolves as a pure exponential along any trajectory, $\varphi(s_t) = e^{\lambda t}\varphi(s_0)$, no matter how tangled the underlying motion is. Eigenfunctions are the dynamics' own natural coordinates.

Two facts follow. The span of any finite collection of eigenfunctions is automatically invariant, since each is mapped to a multiple of itself. And products of eigenfunctions are eigenfunctions, with the exponents adding. That is exactly why $s_1^2$ closed the example above: $s_1$ was an eigenfunction with rate $\mu$, so its square is one with rate $2\mu$.

So "find a Koopman-invariant subspace" is really "find enough of the dynamics' eigenfunctions, or enough of their products, to close." When such a finite set exists, the linear model is exact. When it does not, the honest statement is the next section.

## 6. The premise and the bridge are the same equation

Here is the unification that justifies developing these two chapters in this order, and it is the sharpest thing in the series.

Chapter 1 said the operator means something only when the commuting square holds:

$$E\big(\hat{O}(s)\big) = f_\theta\big(E(s)\big).$$

Now impose the *form* this chapter argues for, $f_\theta(z) = Az$, and read the square coordinate by coordinate. The $i$-th component of the left side is $g_i(\hat{O}(s))$, which is $(\mathcal{K}g_i)(s)$ by the definition of the Koopman operator. The $i$-th component of the right side is $\sum_j A_{ij} g_j(s)$. So the square commutes for every $s$ precisely when

$$\mathcal{K}g_i = \sum_j A_{ij} g_j \quad \text{for every } i,$$

which is **the definition of Koopman invariance**.

> **One equation, two readings.** *Equivariance* asks whether the operator is a faithful image of the real transformation. *Koopman invariance* asks whether the encoder's coordinates close under the dynamics. With a linear operator, these are the same statement. Chapter 1's bridge and this chapter's premise are not two conditions to satisfy separately; satisfying either with a linear $f_\theta$ is satisfying both.

That is also why training against the equivariance loss *is* training toward Koopman coordinates, and why an encoder trained without it has no reason to supply them.

## 7. What "approximately invariant" actually costs

Real encoders will not be exactly invariant, so the useful question is what the error looks like. Write the residual explicitly:

$$\mathcal{K}g_i = \sum_j A_{ij} g_j + r_i ,$$

where $r_i$ is whatever part of $\mathcal{K}g_i$ falls **outside** the span. Then the linear latent model is wrong by exactly $r$, and $\lVert r \rVert$ is the precise meaning of "how non-Koopman are these coordinates."

Two consequences worth carrying:

**The error is a property of the encoder, not of the operator.** No amount of cleverness in choosing $A$ removes $r$, because $r$ lives in directions the span cannot represent. If your latent is badly non-invariant, a better matrix will not save you and a *nonlinear* latent operator is treating the symptom.

**Errors compound under rollout.** One step costs $r$; $k$ steps of feeding the model's own output back in cost roughly $k$ accumulations of it, with no observation to re-anchor you. This is why the $T = 1$ setting of this series is forgiving and a long temporal rollout is not. It is also why the measurement reported in §10 says less than it might seem to: it bounds the one-step residual, at the level of populations, and nothing about how that residual would accumulate over many steps.

## 8. Control: a family of operators, one per intervention

Classical Koopman theory is for **autonomous** systems: one fixed $F$, one $\mathcal{K}$. Our setting has an intervention, and honesty requires saying that this is a generalization rather than the classical theorem.

Each intervention induces its own dynamics $F_c$, hence its own Koopman operator $\mathcal{K}_c$, hence its own matrix on the invariant subspace:

$$z' = A(c) z .$$

So what the model learns is a **family of Koopman operators indexed by the intervention**, which is exactly what a policy emitting coefficients from a condition produces. Two caveats belong here rather than in a footnote. The subspace must be invariant for *every* $c$ in the family, which is a stronger demand on the encoder than invariance for a single dynamics. And the theory for controlled Koopman systems is less clean than the autonomous case, so this is a well-motivated extension, not a theorem we are inheriting.

## 9. The premise our own encoder was never trained for

Everything above is conditional on §1's assumption. Without coordinates in which the effect closes linearly, a linear map is only an approximation to a nonlinear one, and its error is the residual of §7. So it matters a great deal *how* a project comes to have Koopman coordinates.

Methods built on this premise satisfy it **by construction**. Deep Koopman approaches train the encoder *jointly* with the linear operator, so gradient descent pushes the representation toward coordinates in which the dynamics close. The linearity is not hoped for, it is optimized for. That joint training is the entire point, and by §6 it is the same thing as training against the equivariance loss.

**Our encoder was never asked.** Stage A trains a JEPA encoder by masked prediction: infer the embedding of held-out gene groups from the groups you can see. It is a good objective and it produces a good representation, and **nothing in it mentions dynamics, interventions, or decoding**. There is no term rewarding a latent in which perturbation responses compose linearly. We then froze that encoder and attached an operator to it.

> **The honest status.** We adopted the Koopman *form* without the Koopman *training*. The operator is linear because we made it linear, and the argument licensing that choice assumes a property of the encoder our pipeline never optimized for, and for months never checked.

This is one of the two premises the [series index](index.md) warns can fail silently, and here it went unchecked for months. When it was finally measured (§10), it largely held, by luck of the representation rather than by design. The geometric premise that actually failed was a different one, near-identity, which [Chapter 7, §5](07-the-application.md#5-the-finding-that-outlived-the-hypothesis) takes up. The lesson of this section survives that outcome: a premise nobody trained for is unearned *by construction*, and the only way to learn whether it holds anyway is to check.

## 10. How you would actually check it

The premise is testable, and cheaply, which makes the long omission worse rather than better. The test below has since been run, as Phase 0 of the [co-adaptation program](../../co-adaptation/README.md), and its outcome closes this section.

**Do not test it on the downstream benchmark.** We have direct evidence that the benchmark cannot answer this question: the linear operator tied a free nonlinear velocity field, which *looks* like evidence that the latent dynamics are close to linear. It is worth almost nothing, because a [ceiling analysis](../../docs/workflows/03-diagnose.md) later showed that stage had at most $0.03$ of headroom. A metric with three points of room cannot distinguish a linear transition from a nonlinear one, so the tie is equally consistent with "the coordinates are nearly invariant" and "this benchmark could not have noticed either way." That is a genuine confound and it should not be argued around.

**Test it on the latent transition itself.** The obvious version would fit a linear map and a flexible nonlinear map on matched pairs $(z, z')$ and compare how well each predicts $z'$. Perturb-seq has no such pairs, because sequencing destroys the cell, so the version that works compares populations instead. For each perturbation, fit an affine map and a flexible nonlinear map to carry the control cloud of latents onto the perturbed cloud, and score each by the energy distance between the transported cloud and the real perturbed cells, on held-out cells. The gap between the two scores has to be read against a floor, so the same procedure is run on a synthetic perturbed cloud that is affine by construction, where any nonlinear advantage is pure fitting noise. This is the probe logic applied to dynamics: the affine map is the weak instrument, the calibrated gap is an estimate of $\lVert r \rVert$, and neither answer can be manufactured by the readout, because no readout is involved.

- If the linear map does nearly as well, the coordinates are close to invariant and the operator's central assumption is **earned**.
- If the nonlinear map wins decisively, the latent is not a Koopman embedding, §1's assumption fails on this encoder, and the honest fix is to train an encoder that makes it true rather than to add expressiveness downstream.

The measurement came out in the first case. On the frozen encoder, a nonlinear map explains only about $1.5\%$ more of the measurable response than the best affine map, and among the strongest responders about $0.5\%$. That holds within the roughly twenty-component subspace that a few hundred cells per perturbation can resolve, which carries $17\%$ of the latent variance, and at the level of populations rather than individual cells. [Co-adaptation chapter 0](../../co-adaptation/docs/00-the-premise-as-a-number.md) builds the instrument and its guards, and [Round 5 of the results ledger](../../docs/results/round-05-koopman-probe.md) records the verdict.

## 11. What this chapter licenses, and what it does not

**It licenses the form.** A linear latent operator is not a crude approximation of a nonlinear cascade. It is *exact* on a Koopman-invariant subspace, and the price of exactness is paid in coordinates rather than in fidelity. When such coordinates exist, "linear" costs nothing at all.

**It does not license our instance.** The argument is conditional on an encoder that supplies those coordinates. Ours was trained by masked prediction, with no dynamical objective, and then frozen. The form is defensible; the instance was never trained to satisfy it. Measured afterward, as §10 reports, the instance turned out close to affine in the subspace the data can resolve, so the premise is approximately earned there, by the representation's luck rather than by construction.

**And it says what to do when the premise is in doubt.** By §6, the fix is not a vaguer hope for a better representation. Koopman names the objective: train the encoder so that the intervention's dynamics close linearly in its coordinates, which is the equivariance loss of Chapter 1 applied to the encoder rather than only to the operator.

---

*Previous: [What an operator is](01-what-an-operator-is.md). Next: [why $\exp(M)$](03-why-exp-of-m.md), and what the generator buys. Up: [the series index](index.md).*
