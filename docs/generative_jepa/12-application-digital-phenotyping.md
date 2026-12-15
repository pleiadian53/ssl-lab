# Part 12 — A person: actions in sequence

*A day is a chain of actions, each acting on a body the last one has changed. This chapter puts the toolkit to work on that setting, the one where a world model that predicts on the map has the most to offer.*

**Digital phenotyping** means following a person's health through the devices they carry: a glucose sensor that reads every five minutes, a watch that counts steps and heartbeats, a phone on which meals and insulin doses are logged. The [data primer](appendix-data-modalities.md) describes these streams. For a person with type 1 diabetes, whose body no longer makes insulin, they record a day of decisions and their consequences.

![Top: one day of glucose, heart rate and steps for a person with type 1 diabetes, with four meals and two walks marked. Bottom: the same day drawn as six operators applied in order, and a second row in which the afternoon walk and the meal after it swap places.](../images/one-day-of-actions.svg)

***Figure 1.** One day of a person with type 1 diabetes, from the open [HUPA-UCM dataset](https://data.mendeley.com/datasets/3hbcscwz44/1) (CC BY 4.0). Below, the same day as a sequence of actions, and a second version with two of them swapped.*

The top of Figure 1 is what the devices give. The bottom is how a world model reads it. The person begins the morning in some state. Breakfast changes that state, the walk changes the result, and so on through the day. In the afternoon this person walked and then ate, and glucose stayed high for hours. Would it have gone differently with the meal first and the walk after it?

That is a question [chapter 11](11-application-computational-biology.md) never had to ask. A cell received one action. Here actions follow one another, and the effect of each depends on what came before.

## The model

The world model is the one [chapter 10](10-route-d-world-model-planning.md) built, with three parts.

**The state.** An encoder reads the last three hours, glucose and the logged actions, together with the time of day, and turns them into a state of twelve numbers. Three hours, because a meal or a dose keeps acting for that long. The state holds what the current glucose reading cannot: food still being digested, insulin still under the skin, muscles still taking up glucose after a walk.

**The operators.** Every five minutes, an operator moves the state forward, chosen by what the person did in those five minutes:

$$
z_{t+1} = \exp\big(M(a_t)\big) z_t + b(a_t),
$$

where $z_t$ is the state, $a_t$ says how many grams were eaten, how many units of insulin were taken and whether the person was walking, $M(a_t)$ is a matrix and $b(a_t)$ a vector. Each kind of action has one learned matrix, called its generator, and $M(a_t)$ adds the generators up, each weighed by the amount of its action. Time passing has a generator of its own, present in every step, which describes how the body returns to rest.

**The readout.** A linear map reads glucose off each state, so a sequence of operators becomes a forecast of glucose.

Training compares five hours of forecast glucose with what the sensor showed. In the experiments below the encoder, the operators and the readout learn together, from this one goal.

## Does the order matter?

A walk helps muscles take up glucose, and it has more to work on once breakfast reaches the blood. So the same walk lowers glucose more after a meal than before it. A model in which every action adds a fixed change to the state, a **shift**, cannot represent this: the effects of a meal and a walk simply add, in either order. With a matrix per action, the effect of a walk depends on the state it meets.

Recorded days cannot show what would have happened in the other order, so we test this on a simulated body, where any morning can be replayed with the actions rearranged. The model sees what a sensor and a logbook would give: noisy glucose every five minutes, approximate grams, the walks.

What the simulator showed:

- With matrices, the model learns the interaction between a meal and a walk from 300 ordinary days and misses about 1% of it. With shifts alone it misses most of it.
- In a simulated body where the effects do add up, the same model learns an interaction a tenth as large. It finds the effect where there is one and stays quiet where there is none.
- With 14 days, the length of a typical recording, it still recovers most of the interaction, provided large matrices are penalized during training.

The [first results page](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/01-shifts-and-matrices.md) has the curves and the full comparison.

## What habits let a model learn

Real people have habits, and a habit removes comparisons. In the HUPA-UCM recordings, most morning walks follow breakfast, and people with type 1 diabetes take their insulin with meals. The second study builds such habits into the simulated person and asks what a model can still learn. Unless said otherwise, the findings come from models trained on 300 days.

**Insulin can be learned only from doses that vary.** If the dose always matches the meal exactly, food and insulin arrive together every time, and the recording only ever shows their sum. The model then gets the effect of half a dose badly wrong, worse than if it had assumed the dose does nothing. With doses that vary from meal to meal, as they do in real life when people misjudge a meal or correct a high reading, it misses less than 1% of insulin's effect.

**An order can be learned only where it was seen.** A model that saw walks only after meals learns that order well. For a walk before a meal it misses 75% of the effect, and it gives a confident curve anyway.

**A clock belongs in the state.** Food raises glucose more in the morning in this simulated body, and for a person with routines the order of actions goes with the hour. A model that cannot see the time of day mistakes one for the other, and misses two to four times as much of the true interaction.

**Variety counts for more than length.** Going from 14 days to 300 does not teach a model what insulin does if the doses always match. A few days on which dose and meal part ways teach it more than months on which they never do.

The [second results page](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/02-habits-and-insulin.md) has all five combinations of habits.

These findings matter most for planning. In [chapter 10](10-route-d-world-model-planning.md) the model trained on matched doses forecast ordinary days well, and then planned a breakfast with no insulin at all, because nothing in its data said that insulin matters on its own. A forecast is judged on the days the person lived. A plan is judged on a day the person has not yet lived, and the search goes straight to the actions the data covered least.

## Many evenings from one supper

Suppose the person eats the same supper on 400 evenings, with the same dose. Glucose will not follow the same curve each time. Stress, sleep, an illness coming on and the time since the last meal all act on the body, and none of them is written in the log.

![Two fans of glucose curves. Staying in, the peak lies between 84 and 100 in eight evenings out of ten. With a walk after the meal it lies between 56 and 67.](images/fan-of-evenings.svg)

***Figure 2.** The simulated body after a supper of 70 grams, on 400 evenings that differ only in influences nobody logged. The shaded bands hold half and eight tenths of the evenings, the thick line is the middle one.*

This is the first gap of [chapter 5](05-two-gaps-four-routes.md) again, now in time. One question, "what happens after this supper if I take a walk?", has many right answers. A world model that returns a single curve answers it with the middle line and hides the spread. A model that returns a distribution of next states, as in [chapter 7](07-route-b-variational-and-beyond-gaussian.md) and [chapter 9](09-conditional-flow-prior.md), rolled forward step by step, draws the whole fan. Then a planner can choose by what matters for safety: not the plan with the best average, but one that keeps glucose in range on most evenings and rarely lets it fall too low.

## What such a model is for

**Asking "what if".** Replay a stretch of days with one action changed: a walk moved after a meal, a larger dose, a later supper. This is the use behind Figure 1, and it needs only the forward model.

**Noticing change.** A model that knows the logged actions can say what glucose should have done. When the sensor keeps showing something else, the gap is change that the logged actions do not explain: an infection, a new medication, a slow drift in how the body handles sugar. A model with a distribution can say how unusual the gap is, against the person's own history.

**Planning.** Choose the dose and the walk for the next meal, as in [chapter 10](10-route-d-world-model-planning.md), or a routine for the next weeks.

All three rest on the same question: does the model know what each action does, or only what tended to happen around it? Real people walk *because* their glucose is high, and take extra insulin *because* a meal was large. In recorded data an action and the reason for it arrive together. Where the data contain enough variety, the effect of the action can be separated from its reason. Where they do not, a model's advice is a hypothesis for the person and their clinician to try, never an instruction.

## Where JEPA comes in

So far the state was learned end to end from one person's days, for one goal, forecasting glucose. This is where JEPA's way of learning has the most to offer, for the reasons [chapter 10](10-route-d-world-model-planning.md) collected.

Most of the recorded signal has no actions written beside it: weeks of heart rate and steps, glucose from people who logged little. A map can be learned from all of it by predicting what comes next on the map, and only the operators need the logged actions. A map learned across many people can carry what is common to bodies, so that one person's two weeks of data are spent on what is particular to them. And a predictor trained on the map, rather than on every wiggle of the sensor, spends its effort on what actions can change.

A simulated population gave a first answer. Models were pretrained on 200 simulated people whose bodies and habits differ, then trained on the first days of a new person and asked to plan that person's breakfasts. With three days of the new person, a model pretrained the JEPA way with the operators as its predictor, applied to the logged actions, planned nearly as well as a model pretrained to forecast glucose, and both did far better than a model of the new person alone. An encoder pretrained the JEPA way with a predictor that was told only how far ahead to look, and never saw an action, did not help, and planned worse than an encoder with random weights. For people whose doses always match their meals, the model pretrained to forecast learned the effect of insulin from others and planned sensible doses that their own days could never have taught. By two weeks of data the starting point stopped mattering. The [results page](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/03-jepa-across-people.md) has every comparison. With 20 new people the spread across people is wide, and a larger run will settle the differences at three days.

The next steps follow from that. HUPA-UCM includes one person followed for 574 days. Counting how often their doses and meals part ways tells us whether their recording has the variety a planner needs. Training the model on their earlier days and testing it on later ones tells us whether it holds up on a real body. And the same comparison across all 25 people of HUPA-UCM, with the operators as the JEPA predictor, will test whether what held in the simulated population holds for real bodies.

## In code

| Piece | Where |
|---|---|
| The study, with its data and results | [`examples/digital_phenotyping/`](https://github.com/pleiadian53/ssl-lab/tree/main/examples/digital_phenotyping) |
| Counting meals and walks in the real recordings | [`00_count_order_episodes.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/00_count_order_episodes.py) |
| The simulated body, with habits and insulin | [`03_simulate_habits.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/03_simulate_habits.py) |
| Operators with shifts and matrices | [`02_compare_operators.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/02_compare_operators.py) |
| What habits allow a model to learn | [`04_compare_habits.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/04_compare_habits.py) |
| Planning a morning | [`05_plan_a_morning.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/05_plan_a_morning.py) |
| A fuller model of a person | [Operator World Models, the worked example on diabetes](../operator_world_models/05-worked-example-diabetes.md) |

---

*Previous: [Part 11, cells](11-application-computational-biology.md). Next: [Part 13, choosing a route](13-choosing-a-route.md).*
