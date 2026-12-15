# Can what was learned from many people help plan for a new one?

*Part of the [digital phenotyping study](../README.md). The data on this page are simulated. No person was recorded.*

On the [second page](02-habits-and-insulin.md), a model learned what insulin does only from a person whose doses varied, and it needed about two weeks of that person's days to learn it well. A model of one person also plans for that person: [`05_plan_a_morning.py`](../05_plan_a_morning.py) asks it for the insulin dose and the walk that keep glucose closest to rest after breakfast, and a model trained on varied doses plans almost as well as a search on the simulated body itself.

A new person rarely brings two weeks of data, but other people's recordings are often available. Bodies have much in common: food raises glucose, insulin lowers it after a delay, a walk after a meal helps. This page asks whether a model can learn that common part from many people first, so that a few days of the new person are enough to plan their mornings. It compares the two ways of pretraining discussed in the [Generative JEPA series](../../../docs/generative_jepa/10-route-d-world-model-planning.md): predicting glucose, and predicting the *embedding* of later stretches of time, the way JEPA learns.

## A population

[`06_simulate_people.py`](../06_simulate_people.py) draws people whose bodies differ. Each person has their own sensitivity to insulin, between 0.6 and 1.6 times the reference body, their own speed of digesting food and of absorbing insulin, their own response to a walk, and their own increase in the effect of food in the morning. Each person also has habits: where their walks fall around meals, and whether their doses vary or always match the meal. Their *usual dose* for a meal is the grams of carbohydrate divided by their own ratio, which follows their sensitivity with some error, as it does for real people.

The pool has 200 people with 60 days each. Thirty further people are the *targets*, held out from the pool: 20 whose doses vary, the main group, and 10 whose doses always match the meal. A target gives the model its first 3, 7 or 14 days, one more day for choosing when to stop training, and 10 days for testing forecasts.

## Eight starting points

Every model has the same three parts, those of the earlier pages. An **encoder** reads the last three hours (glucose, logged meals, walks and insulin, and the time of day) and returns a **state** of 16 numbers. One **operator** per five minutes moves the state forward, chosen by the actions logged in those five minutes. A **readout** turns the state into glucose. The arms differ only in how the model starts before it trains on the target:

| Arm | Starting point |
|---|---|
| the new person's days only | a random start, as on the earlier pages |
| pretrained to forecast glucose | the whole model trained on the pool to forecast glucose |
| JEPA without actions, kept fixed or trained further | an encoder pretrained on the pool the JEPA way, with a predictor that is told only how far ahead to look |
| JEPA with actions, kept fixed or trained further | an encoder and operators pretrained on the pool the JEPA way, with the operators as the predictor, applied to the logged actions |
| a random encoder, kept fixed | a reference point: an encoder that has learned nothing |
| principal components, kept fixed | a reference point: the principal components of the pool's three-hour windows, a simple map learned without any prediction |

Pretraining the JEPA way works as follows. The encoder reads the window ending at some moment. A slowly moving copy of the encoder, whose weights are an average of the encoder's past weights, reads the windows ending 30, 60 and 120 minutes later. The predictor must return those three embeddings. No glucose value is predicted, so this pretraining could use recordings in which nothing was logged, apart from the actions that the second variant reads. A penalty keeps the embeddings spread out, so that the encoder cannot make prediction trivial by returning the same state for every window.

"Kept fixed" means the encoder gets no updates on the target, and only the operators and the readout are trained. "Trained further" means everything is trained on the target, at a third of the usual learning rate.

## What we measure

Each trained model plans 20 breakfasts of 30 to 80 grams for its target person: an insulin dose between 0 and 2 times the usual dose, and one walk. The plan is played on the person's simulated body, and its cost is the root mean square distance of glucose from rest over the next five hours, in mg/dL. The same search run on the body itself gives the best plan the search can find. The **regret** of a plan is its cost on the body minus the cost of that best plan, so a perfect planner has regret $0$. Each target person contributes one number per arm: the regret averaged over the 20 breakfasts and over two training runs.

The comparisons and the rule for calling a result were written into [`07_jepa_across_people.py`](../07_jepa_across_people.py) before the run. Six contrasts at each of the three budgets, eighteen in all, compare the JEPA arms with the new person's days only and with the model pretrained to forecast. Each is a difference of regret, paired over the 20 target people, with an interval that holds for all eighteen at once at 95%. A contrast counts as a gain if its whole interval lies below zero.

## Result

![Regret per target person for five starting points after 3, 7 and 14 days. After 3 days the medians are 19.4 mg/dL for the new person's days only, 2.3 pretrained to forecast glucose, 29.7 JEPA without actions, 3.8 JEPA with actions, and 3.3 for a random encoder kept fixed. After 14 days all medians lie between 1.5 and 3.2.](../assets/jepa-across-people.svg)

***Figure 1.** Each dot is one of the 20 target people whose doses vary, placed at the regret of the plans that a model chose for them, after the model trained on that person's first 3, 7 or 14 days. The bar marks the median. The JEPA rows are the models whose encoder was trained further on the person.*

**With three days, a model of the new person alone plans poorly.** Its median regret is $19.4$ mg/dL, and it chooses on average $0.73$ times the usual dose, where models that know the person well settle on $1.6$ to $1.8$ times. It also expects much better mornings than it gets: the cost it predicts for its own plan is $18$ mg/dL below the cost on the body. Three days do not show enough of insulin acting apart from food.

**Starting from the population closes most of that gap, if the starting point knows what actions do.** The model pretrained to forecast glucose has a median regret of $2.3$ after three days. The model pretrained the JEPA way with actions reaches $3.8$, close behind, and its expected costs are almost as accurate. Both bring operators that have already seen insulin, food and walks act in 200 bodies, so the new person's three days only need to adjust them.

**The state learned the JEPA way without actions does not help.** Its median regret after three days is $29.7$, worse than the new person's days alone, and it plans about half the usual dose. Kept fixed, the same encoder does no better. A *random* encoder kept fixed reaches a median of $3.3$, and the principal components $13.7$.

**With two weeks, the starting point stops mattering.** After 14 days every arm has a median regret between $1.5$ and $3.2$, and the new person's days alone are among the best.

**No contrast passes the test written before the run.** The regrets spread widely across people: after three days, in most arms a few targets have regrets of 40 to 57 mg/dL while the rest lie below 10. With 20 target people, intervals that must hold for eighteen comparisons at once become wide, and every one of the eighteen includes zero. The largest effect, JEPA with actions against the new person's days alone after three days, is a difference of $-14.2$ mg/dL with a simultaneous interval from $-35.6$ to $+7.1$.

Mean regret in mg/dL over the 20 target people whose doses vary (the pre-registered endpoint), with the median, the planned dose as a multiple of the usual dose, and the error of forecasts on the 10 test days:

| Arm | 3 days | 7 days | 14 days |
|---|---|---|---|
| the new person's days only | $21.4$ (median $19.4$), dose $0.73$, forecast $24.3$ | $7.8$ ($4.2$), $1.50$, $16.2$ | $2.4$ ($1.6$), $1.67$, $13.6$ |
| pretrained to forecast glucose | $5.7$ ($2.3$), $1.62$, $15.6$ | $3.7$ ($2.9$), $1.68$, $13.2$ | $3.3$ ($2.3$), $1.65$, $11.9$ |
| JEPA without actions, kept fixed | $28.0$ ($24.3$), $0.57$, $24.5$ | $11.4$ ($5.3$), $1.28$, $19.0$ | $5.2$ ($2.7$), $1.65$, $16.9$ |
| JEPA without actions, trained further | $28.1$ ($29.7$), $0.51$, $24.8$ | $9.4$ ($5.7$), $1.34$, $17.5$ | $2.6$ ($1.5$), $1.64$, $14.1$ |
| JEPA with actions, kept fixed | $7.2$ ($3.7$), $1.63$, $18.2$ | $7.0$ ($6.2$), $1.60$, $14.7$ | $3.3$ ($2.1$), $1.69$, $13.2$ |
| JEPA with actions, trained further | $7.2$ ($3.8$), $1.60$, $18.5$ | $6.2$ ($3.8$), $1.57$, $14.3$ | $3.4$ ($2.8$), $1.64$, $12.9$ |
| a random encoder, kept fixed | $9.6$ ($3.3$), $1.49$, $24.0$ | $7.1$ ($4.5$), $1.64$, $20.5$ | $4.0$ ($3.2$), $1.74$, $19.7$ |
| principal components, kept fixed | $15.0$ ($13.7$), $1.14$, $26.7$ | $9.2$ ($5.2$), $1.51$, $20.9$ | $3.4$ ($2.5$), $1.79$, $18.9$ |

The forecast error is the root mean square error of glucose forecasts in mg/dL.

<details>
<summary>The eighteen contrasts, with intervals that hold for all of them at once</summary>

A negative difference means the first arm plans better. The simultaneous intervals use the max-t method with 10,000 resamples of the target people, and the critical value is $6.96$.

| Contrast | 3 days | 7 days | 14 days |
|---|---|---|---|
| JEPA without actions, kept fixed, minus the new person's days only | $+6.6$ $[-13.7, +26.9]$ | $+3.6$ $[-10.4, +17.6]$ | $+2.8$ $[-11.3, +17.0]$ |
| JEPA without actions, trained further, minus the new person's days only | $+6.7$ $[-14.4, +27.7]$ | $+1.5$ $[-6.0, +9.1]$ | $+0.2$ $[-3.6, +4.0]$ |
| JEPA without actions, trained further, minus pretrained to forecast | $+22.4$ $[-3.8, +48.5]$ | $+5.6$ $[-11.1, +22.4]$ | $-0.8$ $[-5.4, +3.9]$ |
| JEPA with actions, kept fixed, minus the new person's days only | $-14.2$ $[-35.9, +7.5]$ | $-0.9$ $[-14.9, +13.1]$ | $+0.9$ $[-2.6, +4.4]$ |
| JEPA with actions, trained further, minus the new person's days only | $-14.2$ $[-35.6, +7.1]$ | $-1.6$ $[-13.2, +10.0]$ | $+1.0$ $[-2.0, +4.0]$ |
| JEPA with actions, trained further, minus pretrained to forecast | $+1.5$ $[-4.7, +7.7]$ | $+2.5$ $[-7.8, +12.8]$ | $+0.1$ $[-4.4, +4.6]$ |

</details>

**Doses that always match the meal.** For the 10 target people whose doses never vary, with 7 days, the question is whether the population can supply what their own days cannot show. The model of the person alone plans no insulin at all, as on the [planning page of the series](../../../docs/generative_jepa/10-route-d-world-model-planning.md), and its mean regret is $34.6$ mg/dL. JEPA without actions does the same, at $34.2$. JEPA with actions plans $1.06$ times the usual dose, with a mean regret of $14.3$ and a median of $5.7$. The model pretrained to forecast plans $1.54$ times the usual dose, with a regret of $3.5$: what insulin does was learned from the people whose doses varied, and it carried over to people whose own data could never have taught it.

## What it teaches

**What carries over between people is what actions do.** The two starting points that help both come with operators trained on the population. The one that does not help came from a predictor that never saw an action. In the matched-dose group the pattern is clearest: a person whose days cannot show insulin acting alone still gets a sensible plan from a model that learned insulin's effect elsewhere.

**A state learned without actions can be worse than one learned by no one.** The JEPA encoder without actions was trained to make the future predictable from the past alone. A body's future does depend on the past, and also on what the person does next, and a state that serves the first purpose need not keep what the second needs. With three days to learn from, operators built on that state learned too little of insulin's effect, while operators built on random sums of the same three hours learned enough. Whether the JEPA state hides insulin's trace or only makes it harder to reach is not yet measured, and a linear probe of the logged insulin on each state would tell.

**Good forecasts and good plans part ways again.** After three days, the fixed random encoder, the model of the new person alone and the JEPA encoder without actions forecast equally badly, with errors of $24$ to $25$ mg/dL. Their median regrets are $3.3$, $19.4$ and $29.7$. By two weeks the random encoder forecasts worst of all arms and still plans about as well as the rest. Planning asks what happens under actions the person did not take, and a forecast of ordinary days does not test that.

**Three days of a new person is where a population pays off.** By two weeks a model of one person, trained with varied doses, has caught up. The benefit of pretraining sits where data are scarcest, the same shape as in the [ECG study](../../ecg_rhythm/README.md), where pretraining helped most with the fewest labels.

## Limits

- The bodies are a toy with six quantities, and the people differ in a handful of constants. Real people differ in more ways, and some of those may not be shared.
- Every planned morning starts from rest, so the state at that moment cannot tell people apart. What a pretrained model brings has to come through how quickly it adapts to the target's days.
- With 20 target people the intervals are wide. Simulated people are cheap, and a run with many more targets would settle the contrasts of three days that are large here and not yet established.

## Where it goes next

Three steps follow. The first is a run with more target people, to test the three-day contrasts with intervals narrow enough to decide them. The second is the probe of the logged insulin on each state, to find out where the state learned without actions loses the effect of insulin. The third joins the two kinds of pretraining that worked, forecasting and JEPA with actions, to ask whether a model pretrained on both plans better than either.

## Run it

```bash
python examples/digital_phenotyping/06_simulate_people.py                   # a short summary of the simulated people
python examples/digital_phenotyping/07_jepa_across_people.py --smoke        # a minute on a laptop, checks the plumbing
python examples/digital_phenotyping/07_jepa_across_people.py --jobs 32      # about 35 minutes on 32 CPU cores
```

An interrupted run continues where it stopped. [`make_people_figure.py`](../assets/make_people_figure.py) draws the figure.

---

*Previous: [habits and insulin](02-habits-and-insulin.md). Up: [digital phenotyping](../README.md).*
