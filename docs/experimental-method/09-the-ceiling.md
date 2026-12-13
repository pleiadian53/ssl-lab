# Chapter 9 — The ceiling: how good could this possibly get?

*Every previous chapter was about trusting a number once you have it. This one is about a question you should ask before you compute any number at all: can the thing you are about to improve even matter? There is a cheap experiment that answers it, and running it can save you months of improving a component that was never the bottleneck.*

---

## 1. Which stage should you improve next?

Most systems are built from stages, and at any moment you are working on one of them. The usual test of that work is to compare the new version of the stage with the old one. That tells you which version is better. It does not tell you whether the stage matters, and a better version of a stage that does not matter leaves the final score almost where it was.

The question to ask first is a different one:

> **If this stage were perfect and everything else stayed as it is, what would the score be?**

That number is the stage's **ceiling**. If your current score is already close to it, improving the stage cannot help much, however clever the improvement. If the ceiling is far above, the stage is worth your time.

The example in this chapter is the [cell perturbation model](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/conditional-flow-jepa/index.md) from the [introduction](index.md), which has three stages. The encoder turns a cell into a latent vector, the transition moves untreated cells' latents to where the perturbation would take them, and the decoder turns the moved latents into gene counts.

```mermaid
flowchart LR
    X(["untreated cell"]) --> E["encoder"] --> T["transition"] --> D["decoder"] --> S(["score"])
    R(["real perturbed cell"]) --> E2["encoder"] -. "the true answer replaces<br/>the transition's output" .-> D

    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    classDef io fill:#f8fafc,stroke:#94a3b8,color:#0f172a;
    class E,T,D,E2 accent;
    class X,R,S io;
```

Take the transition, the stage that holds most of the modeling ideas. In the first version of the model, with a frozen encoder and its original decoder, three designs of the transition scored $0.612$, $0.648$ and $0.645$ in $\Delta r$, the correlation between the predicted and the measured change. A transition that reproduced the real perturbed latents exactly would have scored $0.679$. The best design was therefore already within $0.031$ of a perfect transition, while the from-scratch baseline stood at $0.766$. No fourth design could have closed that gap. The room was elsewhere, and the rest of the chapter shows how to find out where.

The measurements in §3 and §5 come from that first version. §4 ends with what they led to and with the ceilings of the current models.

## 2. The idea: replace the component with an oracle

Take any stage of a pipeline. It consumes something, it produces something, and the thing it produces flows downstream to a metric. You want to know whether improving this stage can move the metric. The obstacle is that the stage is imperfect, so its output is contaminated by its own errors, and you cannot see past them to ask what a perfect version would achieve.

So build the perfect version. Not by training a better one, which is the expensive thing you are trying to decide whether to attempt. Build it by **substitution**: replace the stage's output with the ground truth it was trying to produce, and run the rest of the pipeline on that.

This is called an **oracle** or a **skyline**, the upper-bound twin of a baseline. A baseline tells you the floor, what you get with the least effort. A skyline tells you the ceiling, what you would get if this one stage were solved perfectly and everything else stayed as it is. The gap between the skyline and where you are now is the **headroom** in that stage. The gap between the skyline and your goal is the verdict on whether the stage can get you there at all.

The construction is specific to each stage but the recipe is always the same. Ask what the stage is *supposed* to produce, obtain the real version of that thing from held-out data, and inject it. In our case the transition is supposed to produce the perturbed latents. The real perturbed latents exist: they are what you get by encoding the actual held-out perturbed cells. So encode them and hand them straight to the decoder, skipping the transition entirely. That is a transition which is perfect by construction, and whatever it scores is the ceiling.

## 3. A ladder of oracles, each removing one suspect

A single skyline gives you one number. A **ladder** of them, each substituting a different amount of ground truth, decomposes the loss and tells you *which* stage is spending it. In our project the ladder had four rungs.

**The identity rung: feed the metric the truth itself.** Before trusting any oracle, check that the metric scores a perfect answer as perfect. Set the prediction equal to the true held-out mean, the exact quantity the metric compares against, and confirm the score is $1.000$. If it is not, the harness is misaligned and every other rung is meaningless. This is the same acceptance-gate habit as [Chapter 3](03-the-scoring-seam.md): a metric that cannot score the truth as perfect cannot be trusted to score anything. Ours returned $1.000$, so the ladder was safe to climb.

**The roundtrip rung: the real latents, through the real decoder.** Encode the actual held-out perturbed cells and decode them. The transition is perfect here; only the encoder and decoder are in the loop. This is the ceiling. It scored $0.679$.

**The latent-mean rung: the real latents, collapsed to their mean.** Feed the decoder a single averaged latent per perturbation instead of the full cloud, to ask whether the *spread* of the latents matters for this metric. It scored $0.706$, slightly *higher* than roundtrip, which is a finding in itself and is taken up in §5.

**The linear rung: the real latents, through a decoder that isn't the real one.** Fit a plain linear map from latents to expression on the training cells, and apply it to the real held-out latents, bypassing the trained decoder entirely. This asks a different question from the others: not "how good is our decoder" but "how much of the answer is present in the latent at all, for *any* readout." It scored $0.852$.

Read as a budget, from a perfect $1.000$ down to what the real transition achieves, with every predicted change taken against the measured control mean, the convention the benchmark used:

| step | from | to | lost | what the loss is |
|---|---|---|---|---|
| encoder, **under a linear readout** | $1.000$ | $0.852$ | $0.148$ | what a *linear* readout of the latent cannot recover |
| decoder | $0.852$ | $0.679$ | $0.173$ | what the trained decoder loses relative to a plain linear readout of the same latent |
| transition | $0.679$ | $0.648$ | $0.031$ | what the real transition loses relative to the perfect one |

The transition is responsible for $0.031$ of the loss. The decoder row is $0.173$, almost six times as much, and §4 explains what that row measures. So the ladder does more than measure one ceiling. It shows how the loss is divided between the stages, and here it points away from the transition and toward the readout.

Read the first row's qualifier carefully, because it is doing real work and it is easy to drop. That $0.148$ is **not** "information the encoder destroyed." It is what a *linear* map cannot pull back out, and those are different claims. The missing information might have been discarded when $5000$ genes were compressed into $256$ dimensions, or it might have been kept and stored **nonlinearly**, where a linear readout cannot reach. A linear probe cannot distinguish the two, so this row bounds the encoder only under the readout used to measure it. The distinction matters: the first case makes the encoder a hard wall, the second says even that residue is recoverable with a better-shaped readout. Separating them takes a different instrument, and [Chapter 9a](09a-probes-and-weak-instruments.md) names it.

## 4. What the ladder tells you

Two conclusions follow directly, and a third one is a surprise the ladder was not built to find.

**The transition is saturated.** It scores $0.648$ against a ceiling of $0.679$, which leaves at most $0.031$ of headroom in that stage however it is modeled. Its design still matters, since moving from the first design to the second gained $0.036$. But it is now close to the best it can do given what feeds it and what consumes it. When you are deciding what to build next, this is the most useful thing to know, and it comes from one script that trains none of the model's stages.

**The readout is where the score is lost, and what it loses is the scale.** The largest row in the budget, $0.173$, is the trained decoder scoring below a plain linear map on the very same latents. A row like this says where to look, not what is wrong. Here the effect is present in the decoder's output, but on a shifted and compressed scale. On the scored genes, the decoder reads expression about $0.55$ too low in log-normalized units, and across genes its reading rises only about $0.67$ for each unit of measured expression. The error is the same for every condition, and because the benchmark takes each predicted change against the *measured* control mean, it sits inside every predicted change. Taken against the decoder's own prediction for the control cells instead, the roundtrip rung scores $0.860$ and the linear rung $0.831$, and the gap is no longer established ([round 10 of the results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-10-control-reference.md)). So the thing to repair is the decoder's scale, and the end of this section shows how that was done.

**The representation holds most of the signal.** The linear rung scores $0.852$ on held-out perturbations, reading nothing but the frozen latents, while the full pipeline scores $0.648$ from the same encoder. Most of what the task needs is therefore in the latents, and more of it is lost after them than in them. This is easy to get wrong without the ladder. When a pipeline built on a learned representation scores below a simpler baseline, the natural suspect is the representation, and the natural next step is to rebuild the encoder first. The linear rung costs almost nothing and says to look at the decoder first.

That third conclusion is exactly why the experiment is worth making a habit. It is not only a go/no-go on the current stage. It relocates the problem.

### Following the ladder to the decoder

A ladder names the stage. It does not name the cause, so the next step was to look inside the decoder, and the place to look was the simplest case available: control cells, which nobody had perturbed and which the decoder had been trained on. If it misread those, the fault had nothing to do with predicting new perturbations.

It did misread them, and the pattern was telling. The genes a cell uses most came out too low, and the genes it barely uses came out too high. That pointed to how the decoder turns a latent into counts, which takes two steps. First it predicts a *share* for each gene, and the shares of the 5,000 genes it models must add up to one. Then it multiplies every share by the cell's **library size**, the total number of counts recorded in that cell. The library size had been added up over *every* gene measured in the cell, which is about three times the total over the 5,000 genes the decoder models.

Picture a restaurant bill split by percentages. The percentages have to add up to 100, and somebody has written down a total three times too large. Somebody at the table is going to be overcharged, whatever the split. A decoder in that position does the sensible thing and puts the surplus where it costs least, on the thousands of nearly silent genes, and then the shares left for the busy genes are too small. Nothing crashes. Every cell gets a plausible profile, and every profile is wrong in the same way.

That was still a hypothesis, so it got the treatment from [Chapter 6](06-ablations-and-controls.md): change one thing, hold everything else fixed, and retrain both versions side by side with three seeds each. The one thing was to add up the library size over the genes the decoder actually models. On control cells, the distance between the decoder's reading and the measured expression of the most active genes went from $-0.68$ to $-0.05$, in log-normalized units. The ceiling rose from $0.718$ to $0.865$, a gain of $0.147$ with a simultaneous interval of $[+0.053, +0.241]$. The $0.718$ is the old recipe retrained for this comparison, which is why it differs a little from the $0.679$ of the original decoder. The trained decoder now reads the latents about as well as the linear map does, so the largest row of the loss budget is gone ([round 11](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-11-library-size.md)).

The transition was not retrained at all. The same flow, producing the same latents, scored $0.686$ through the retrained old decoder and $0.837$ through the corrected one, a gain of $0.151$. For comparison, the three designs of the transition differ by less than $0.04$. The baseline carried the same fault, and it rose as well, from $0.858$ to $0.939$. This is worth expecting: when a fault sits in something two models share, fixing it helps both, and the comparison between them has to be read again from the start.

### Then ask the ceiling again

Once the decoder was fixed, the pipeline sat at $0.837$ under a ceiling of $0.865$, and the transition was close to saturated once more. So the next question was about what the ceiling holds fixed. The encoder had been trained first and frozen, and the decoder had to make do with whatever it was given. Training the two together raised the ceiling, and a transition retrained on the new latents followed it up.

| what changed | ceiling | full pipeline | room left for the transition |
|---|---|---|---|
| the first measurement | $0.679$ | $0.648$ | $0.031$ |
| library size counted over the modeled genes | $0.865$ | $0.837$ | $0.028$ |
| encoder and decoder trained together | $0.936$ | $0.900$ | $0.036$ |
| the same, with the encoder starting from random weights | $0.961$ | $0.921$ | $0.040$ |

Read the last column first. It hardly moves. The pipeline went from $0.648$ to $0.921$, and at every step the transition stayed within about $0.04$ of the best it could do. Nearly all of the progress came from raising the ceiling, and that option is invisible for as long as the question is "is this transition better than the last one?"

```mermaid
flowchart LR
    A["Measure the ceiling<br/>of the stage you<br/>are working on"] --> B{"Is there room<br/>under it?"}
    B -- "yes" --> C["Improve<br/>that stage"]
    B -- "no" --> D["Find what sets the ceiling,<br/>change one thing there,<br/>and test it"]
    C --> A
    D --> A

    classDef accent fill:#eef2ff,stroke:#6366f1,color:#1e1b4b;
    class A,B,C,D accent;
```

The ladder took an afternoon. It keeps paying for itself, because it is a question you can ask again after every answer.

## 5. Two subtleties that are easy to get wrong

**A ceiling is not a result.** The linear rung scored $0.852$, above the original baseline's $0.766$, and it is tempting to write down "a linear readout beats the baseline." It does not, in any sense you can ship. Against the stronger baseline of $0.858$ it does not even beat it on paper, but the caution would hold with the same force if it did. The linear rung was handed the *real* held-out latents, which a deployed model does not have; producing them is the transition's job, and the transition is imperfect. The linear readout is also not a generative model. It emits a mean, not a distribution, so it cannot be scored on calibration at all. An oracle rung is a **diagnostic, not a model**. It tells you where the loss lives; it is not a system you can run. Reporting a skyline as if it were an achieved result is its own failure mode, and it is a tempting one precisely because the number is good. Keep the ceiling in the sentence that names it: "if the transition were perfect *and* the readout were linear, the score would be $0.852$," which is a statement about headroom, not about a model that exists.

**A ceiling is specific to what you held fixed.** The roundtrip ceiling of $0.679$ is the ceiling *for this decoder*. It is not a universal upper bound on the task. The baseline uses its own, differently trained decoder, and at the time it scored $0.766$ in its original form and $0.858$ once its encoder also read the perturbation. Both sat above our decoder's ceiling without contradiction, for exactly this reason. State a ceiling with its conditions attached, always: this is the best the transition can do *given this encoder and this decoder*, and changing either moves the ceiling. The linear rung is what makes this concrete. It changed the readout and the ceiling jumped from $0.679$ to $0.852$, which is the whole point, that the ceiling was a property of the decoder and not of the task. Read against its own control, the decoder's ceiling is $0.860$, which shows the same thing from the other side: part of what a ceiling measures is the readout's scale.

**A ceiling inherits its reference.** Every rung here is scored as a change, a predicted profile minus a control profile, against a true change measured the same way. When the rung's readout and the measurement express expression differently, the difference survives into every change unless the control is read by the same readout. Here the decoder read expression lower than the measurement did, by an amount that was nearly the same for every condition, because of the library size described in §4. So a rung that changes the readout changes two things at once, how well the effect is recovered and how the readout's scale lines up with the measurement's, and only the first is what the ladder means to compare. The check is cheap: score each rung's change against its own prediction for the control cells as well as against the measured control. If the two conventions agree, the rung is comparing like with like. If they disagree, as they did here by $0.173$ against $-0.029$ ([round 10](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-10-control-reference.md)), the gap is in the scale, not in the information. Agreement in correlation is not a check of magnitude.

There is also a small genuine discovery hiding in the latent-mean rung. It scored $0.706$, above the full-cloud roundtrip's $0.679$. Feeding the decoder the averaged latent beat feeding it the real spread of latents. The reason is that the metric compares *means*, the decoder is nonlinear, and the mean of a nonlinear function over a spread-out cloud is not the function of the mean. For a mean-valued metric, latent spread is not just unnecessary, it actively costs a little through the curvature of the decoder. That is a real design fact, that a deterministic transition is not merely sufficient for this metric but slightly preferable, and it fell out of a rung that was included only for completeness. Oracle ladders tend to do this. Because they isolate one factor at a time, they surface effects that a full model blends together.

## 6. Why this is a control, and why it is cheap

[Chapter 6](06-ablations-and-controls.md) drew the line between an ablation, which removes one component to measure its contribution, and a control, which changes the whole setup to answer a different question. An oracle rung is a control of a particular kind: it replaces one stage with a privileged, impossible-in-practice version and asks what the rest of the pipeline would then do. The privilege is the point. You are deliberately giving the stage information it could never have, precisely so that its own limitations drop out of the measurement and you can see everything else clearly.

And it is cheap in the way that matters, which is that it trains nothing. The expensive thing in research is fitting models, and every rung on the ladder is a substitution followed by a forward pass. The real latents are one encode of data you already have. The identity rung is a lookup. The linear rung is a closed-form least-squares solve, seconds of arithmetic, not a training run. The entire ladder in this project ran on a laptop in minutes and answered a question that would otherwise have taken a week: building a fourth transition, only to find that it also scores around $0.65$. The asymmetry is the argument: an afternoon of substitution against a week of training, and the substitution is the one that can tell you the training was pointless before you do it.

The pre-commitment discipline from [Chapter 1](01-what-are-you-measuring.md) applies here too, and it is what keeps the ceiling honest. Decide the decision rule before you read the number. Ours was written down in advance: if the roundtrip ceiling comes back near the current score, the transition is saturated and we stop improving it; if it comes back near the goal, the transition has headroom and is worth another round. Writing that down first is what stops the ceiling from becoming a number you rationalize after the fact. A ceiling read honestly redirects the project. A ceiling read motivatedly just joins the results table as one more plausible number.

## 7. Your bottleneck is in some stage. Go find out which.

Nothing in the last six sections is about biology, or even about generative models. The structure is universal: a pipeline of stages, a metric at the end, and a decision about which stage to invest in. The ceiling is how you make that decision with a measurement instead of a hunch. Here is the same experiment in other fields, so you can build the rung that fits your pipeline.

**In retrieval-augmented question answering**, the stages are a retriever and a generator, and the standard mistake is to tune whichever one you find more interesting. The oracle rung for the retriever is **gold-context**: feed the generator the passage you *know* contains the answer, skipping retrieval, and score the answers. If gold-context accuracy is near your current accuracy, retrieval is not your bottleneck and a better retriever will do nothing; the generator cannot use the right passage even when handed it. If gold-context accuracy is far above, retrieval is exactly your bottleneck. The mirror-image rung, a perfect generator, is harder to build, but gold-context alone routinely overturns a team's assumption about which half to work on.

**In a multi-stage agent**, the stages are plan, tool call, and synthesis. Oracle each in turn by hand-writing the correct intermediate: the correct plan, the correct tool outputs, the correct retrieved state. If the agent succeeds when given a correct plan but fails on its own plans, the planner is the bottleneck. If it fails even with a correct plan and correct tool outputs, the failure is in synthesis and a better planner is wasted effort. A handful of hand-constructed oracle traces decides where the next month goes.

**In reinforcement learning**, the oracle is **privileged information**. Train or evaluate a policy that can see the true environment state, or the true dynamics, that the real agent must infer. If the privileged policy is barely better than yours, your perception stack is not the limit and improving state estimation will not help; the limit is in control. If it is far better, perception is the wall. The gap between a privileged expert and your agent is the single most informative number in an embodied project, and it is measured, not guessed.

**In time-series forecasting**, oracle the exogenous inputs. If your forecaster consumes covariates such as weather or promotions, feed it the *true future* values of those covariates, which you have in the historical data even though you will not have them at deployment. If the score with true future covariates is close to your current score, better covariate forecasting will not help you. If it is far above, the covariate uncertainty is your dominant error and that is where to invest.

**In a classification or perception pipeline**, oracle each preprocessing stage. Feed downstream the ground-truth segmentation, or the ground-truth detection boxes, or the perfectly cleaned input, and see how far the final metric jumps. A face recognizer given oracle-cropped faces, a scene parser given oracle depth, a document classifier given oracle OCR: each isolates whether the front of the pipeline is worth improving or whether the back of it cannot use even perfect input. And for the whole task, the **Bayes error**, the irreducible error that even a perfect model would suffer, is the ultimate ceiling; a human-performance estimate is its usual practical stand-in, and a model already near it has no headroom left to chase.

In every one of these, the recipe is identical. Find a stage. Ask what it is supposed to produce. Obtain the true version from held-out data. Inject it. Read how far the metric moves. The stages where the metric jumps are your bottlenecks. The stages where it does not are done, however unsatisfying it is to stop improving them.

So the practice, stated as a practice:

**Before you improve a stage, oracle it.** Substitute the ground truth for that stage's output and measure the ceiling. It trains none of your stages and it takes an afternoon.

**Build the ladder, not the single rung.** One oracle gives you a ceiling. A sequence of them, each substituting one more stage, gives you the loss budget and names the bottleneck instead of merely bounding it.

**Gate the ladder with an identity rung.** Feed the metric the truth and confirm it scores perfectly, before you trust any other rung.

**Commit to the decision rule first.** Write down what "saturated" and "has headroom" mean as numbers before you look, so the ceiling redirects the work instead of decorating it.

**And never confuse the ceiling with a result.** It is the best you *could* do with a stage solved for free. It is a compass, not a destination.

---

*Previous: [Failure modes](08-failure-modes.md). Up: [Running an experiment you can trust](index.md). The project this is drawn from: [perturbation response](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/index.md), whose [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) records the ceiling as the diagnostic that saturated the transition and relocated the problem to the decoder.*
