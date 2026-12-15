# Part 10 — Route D: planning with a world model

*Part III begins. The question changes from "what happens if we do this?" to "what should we do?", and JEPA's predictor, set aside since chapter 1, becomes the most important part of the model.*

A person with type 1 diabetes sits down to breakfast. Before the first bite they make two decisions: how much insulin to take, and whether to go for a walk, and when. Too little insulin and glucose climbs for hours. Too much and it falls too low, which is more dangerous. A walk lowers glucose too, more so when there is a lot of it, so a walk after the meal does more than the same walk before it. The best choice depends on the meal, on the state the person is in, and on the order of the actions.

Nothing in Parts I and II answers this directly. A conditional generator takes one condition and returns its consequences. Here we are given the consequence we want, glucose close to its resting level, and asked for the actions. The question is turned around, and the answer is a **plan**: a short sequence of actions in an order that matters.

The idea of this chapter fits in one sentence. If we have a model that can say what follows from a state and an action, we can try many plans *in the model*, compare where they lead, and carry out the best one. Planning is mostly imagining.

![On a map of states, many gray paths of four steps start from the present state. One of them reaches the goal and is highlighted. Nothing is decoded while searching, only the first action is carried out, and the search then starts again.](images/try-plans.svg)

***Figure 1.** Planning on the map. Every gray line is one sequence of four actions, played forward by the predictor. The comparison with the goal happens on the map, without turning any state back into data. The drawing is schematic.*

## The predictor becomes a world model

Recall how JEPA learned its map in [chapter 1](01-the-jepa-encoder.md). The encoder $f_\theta$ saw some patches of an image and turned them into embeddings. The predictor $g_\phi$ received those embeddings and the *positions* of the hidden patches, and predicted what the hidden patches would look like on the map. After training we kept the encoder and set the predictor aside. Its job had been to give the encoder something to learn from.

Now change two words. Let the hidden part be **the next moment** instead of a patch, and let the predictor be told **what was done** in between instead of where the patch sits. Write $z_t = f_\theta(x_t)$ for the state at time $t$, the embedding of everything observed so far, and $a_t$ for the action taken between $t$ and $t+1$: a meal of so many grams, so many units of insulin, a walk. The predictor becomes

$$
\hat z_{t+1} = g_\phi(z_t, a_t),
$$

and it is trained exactly as before, by comparing its prediction with the embedding of what actually came next. A model that says how a state responds to an action is called a **world model**. The predictor was a world model in waiting.

Because the prediction is again a state, it can be fed back in. Given a sequence of actions $a_t, a_{t+1}, \dots, a_{t+H-1}$, where $H$ is the **horizon**, the number of steps we look ahead, the predictor rolls the state forward one step at a time:

$$
\hat z_{t+1} = g_\phi(z_t, a_t), \qquad \hat z_{t+k+1} = g_\phi(\hat z_{t+k}, a_{t+k}) \quad \text{for } k = 1, \dots, H-1.
$$

This is one gray line in Figure 1. Each step is one call of a small network, so a computer can follow thousands of such lines in the time it takes to say what one of them means.

## A plan is the answer to a search

To compare plans we need a number that says how good the end of a line is. Call it the **planning energy** $\mathcal{E}$, a cost that is low for good plans. When the goal is a state, for example an image of how the scene should look in the end, we encode the goal into $z_{\mathrm{goal}} = f_\theta(x_{\mathrm{goal}})$ and measure how far the line ends from it:

$$
\mathcal{E}(a_t, \dots, a_{t+H-1}) = \big\lVert \hat z_{t+H} - z_{\mathrm{goal}} \big\rVert^2 .
$$

Here $\lVert \cdot \rVert^2$ is the squared distance on the map. When the goal is stated in a quantity we can measure, such as glucose, a small **readout** $r$ turns each state along the way into that quantity, and the energy adds up how far it strays. For the breakfast, with $\hat y_{t+k} = r(\hat z_{t+k})$ the predicted glucose above its resting level,

$$
\mathcal{E}(a_t, \dots, a_{t+H-1}) = \frac{1}{H} \sum_{k=1}^{H} \hat y_{t+k}^{2} .
$$

Too high and too low count alike, because the error is squared. The readout is a single number per state, far cheaper than a decoder that would draw a whole picture.

The plan we want is the one with the lowest energy:

$$
(a_t^{*}, \dots, a_{t+H-1}^{*}) = \arg\min_{a_t, \dots, a_{t+H-1}} \mathcal{E}(a_t, \dots, a_{t+H-1}).
$$

How do we search? Trying every plan is impossible, since the possible sequences multiply with every step. Gradients through the rolled-out model are one option, but they get stuck easily when actions interact. A simple method that works well in practice is the **cross-entropy method**:

1. Draw a few hundred plans at random from a wide distribution, for example a Gaussian over doses and walking times.
2. Roll each one forward and compute its energy.
3. Keep the best few, called the **elites**.
4. Fit a new, narrower distribution to the elites, by taking their mean and their spread.
5. Draw again from it, and repeat a handful of times.

The distribution walks toward good plans and contracts around them. The left panel of Figure 2 shows this for a real search: gray plans from the first round are scattered everywhere, and by the last round they sit in a tight cluster.

## Act, look again, plan again

A plan for the next five hours is a forecast, and forecasts go wrong. The world model is not perfect, and things happen that nobody wrote down: a stressful meeting, a late coffee. So a planner does not carry out the whole sequence blindly. It carries out the **first action**, observes what really happened, encodes the new situation, and searches again from there. This loop is called **model-predictive control**. Errors of the model are corrected at every step, because each new plan starts from what was observed, not from what was predicted.

The loop also shows why speed matters so much. A planner calls the world model hundreds of times per round, several rounds per decision, and makes a new decision at every step. A model that is slow to roll forward is too slow to plan with.

## A morning planned in a simulator

We tried this on a simulated body, where the consequences of every plan can be checked. The body is a small model of glucose that responds to meals, insulin and walks, with a walk working harder when glucose is high. It is a toy and nothing here is dosing advice, but it has the property that matters: the order of actions changes their effect.

The task: a breakfast of 30 to 80 grams arrives on a resting morning. Choose the insulin dose, from none to twice the usual dose for that meal, and one walk, its start between an hour before and an hour and a half after the meal, and its length up to 45 minutes. The cost is the energy above: the root mean square distance of glucose from its resting level over the next five hours, in mg/dL. The search is the cross-entropy method with 128 plans per round, 16 elites and eight rounds.

The world models are the operator models of [chapter 12](12-application-digital-phenotyping.md). Each reads the last three hours of glucose and actions into a state of twelve numbers, moves the state forward five minutes at a time with one learned operator per action, and reads glucose off the state. They learned from 300 simulated days of one person. We trained two kinds, which differ only in a habit of that person:

- one person's doses **vary** from meal to meal, sometimes more than the meal needs and sometimes less;
- the other person's doses always **match** the meal exactly.

![Left: plans drawn by the search, spread widely in the first round and close together in the last. Middle: a model that learned from varied doses plans an insulin dose and a walk, and glucose follows the curve the model expected. Right: a model that learned from matched doses plans no insulin at all and expects a low curve, while glucose climbs far higher.](images/plan-a-morning.svg)

***Figure 2.** The largest of fifty breakfasts, planned by the first model of each kind. Solid curves are what the simulated body does with the plan, dashed curves are what the model expected.*

Over all fifty breakfasts and three trained models of each kind, the cost in mg/dL came out as follows. A lower number means glucose stayed closer to rest.

| Who chooses the plan | Cost on the body | Cost the model expected |
|---|---|---|
| The usual dose, no walk | 52.3 | |
| Model that learned from varied doses | 21.0 | 21.5 |
| Model that learned from matched doses | 46.7 | 18.5 |
| The same search, run on the body itself | 20.0 | 20.0 |

The model that learned from varied doses plans almost as well as a search on the body itself, which is the best this search can do. On average it takes about one and a half times the usual dose and walks for 44 minutes, starting a few minutes after the meal. It expected a cost of 21.5 and got 21.0: it knew what its plan would do.

The model that learned from matched doses plans **no insulin at all**, and its plans are barely better than the usual dose without any walk. It expected a cost of 18.5 and got 46.7. Look at its data to see why. In every meal it ever saw, the insulin was exactly proportional to the carbohydrates, so the effect of the meal and the effect of the insulin always arrived together, in the same proportion. Any split of the credit between them explains those days equally well. The model settled on a split in which insulin does little, and nothing in its data could correct it. As a forecaster it is fine, because it is only ever asked about days like the ones it saw. As a planner it fails, because the search goes straight to the plans it has never seen, and finds that, in the model, skipping insulin looks harmless.

Two things follow, and both hold for planning in general.

**A planner finds the weak spots of its world model.** The search looks for the plans the model likes best, and the model likes best the plans where it is most wrong in the hopeful direction. Forecasting accuracy on ordinary days does not reveal this. The way to check a world model meant for planning is to plan with it, on data where the true consequence is known.

**Planning asks for variety in the data.** A model can learn what an action does only if the action varied on its own somewhere in the data. Which habits give a model enough variety, and how much, is the subject of the [habits study](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/02-habits-and-insulin.md): a person whose doses match the meal leaves insulin's own effect hidden, and a person who never walks before a meal leaves that order out of reach.

## Why a JEPA predictor is suited to planning

Nothing above requires that the world model be a JEPA. One could also plan with a video generator that draws every future frame, and compare the last frame with a picture of the goal. Several things favor making the predictions on the map instead.

**It is fast.** Each step of a rollout produces a short array of numbers, not an image, and the comparison with the goal happens on the map too. In the robot experiments of [V-JEPA 2](https://arxiv.org/abs/2506.09985), choosing one action took 16 seconds with a JEPA world model and about 4 minutes with a video generation model, Cosmos, used the same way. The JEPA planner also succeeded more often on the tasks that involved handling objects.

**It predicts what can be predicted.** A generator must draw everything, including details that no action influences and no one could foresee, such as the exact flicker of light on a wall, or the noise of a glucose sensor. A JEPA predictor is trained to predict the embedding, and the embedding keeps what is predictable from the context. The search then compares plans on what the plans can actually change.

**It reuses learning from data without actions.** Most recorded data has no actions written beside it: videos without motor commands, glucose traces without a careful logbook. The map can be learned from all of it, and only the predictor needs data with actions. V-JEPA 2 learned its map from more than a million hours of internet video and then trained the action-conditioned predictor on less than 62 hours of unlabeled robot video. The resulting planner moved robot arms in two laboratories it had never seen, given only a picture of the goal.

Two further studies point the same way. [PLDM](https://arxiv.org/abs/2502.14819) compared ways of learning to act from logged data without rewards, and planning with a latent dynamics model trained the JEPA way generalized best to new layouts and to lower-quality data. A systematic study of [JEPA world models for planning](https://arxiv.org/abs/2512.24497) found the advantage again, and added a useful distinction: a frozen DINO encoder, trained on images rather than with a JEPA objective, gave a better map for planning than the V-JEPA encoder did. What carries the benefit is predicting in embedding space. Which encoder supplies the embedding is a separate choice, to be made by trying.

This is the role Parts I and II hinted at. There, JEPA's map was one option among several for a generator, and on a single action with plenty of data a simpler map often did just as well (see [chapter 11](11-application-computational-biology.md)). Planning is different. It asks the model to predict many steps ahead, thousands of times, across sequences of actions, from data in which actions are often missing. That is the setting the JEPA objective was designed for. Our own simulated population shows which part of this matters. Models were pretrained on 200 simulated people and then given the first three days of a new one. A model pretrained the JEPA way, with the action operators as its predictor, planned that person's breakfasts nearly as well as a model pretrained to forecast glucose, and far better than a model of the new person alone. An encoder pretrained the JEPA way with a predictor that never saw an action did not help at all. For planning, the actions belong inside what JEPA predicts: the predictor is where the world model lives. With 20 new people the spread is wide, and the [results](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/03-jepa-across-people.md) give every comparison with its uncertainty.

## Operators with structure

What should $g_\phi$ look like? A general network that takes $z$ and $a$ and returns the next state can learn anything, which also means it can fit noise, and nothing about it can be read off. The models of Figure 2 use a more structured form, an **action operator**:

$$
\hat z_{t+1} = \exp\big(M(a_t)\big) \hat z_t + b(a_t).
$$

Here $M(a_t)$ is a square matrix with one row and column per coordinate of the state, built from the action, $\exp$ is the matrix exponential, and $b(a_t)$ is a vector. The vector alone, a **shift**, would move every state by the same amount, and the effects of a meal and a walk would simply add. The matrix lets an action do more in one state than in another, so a walk can do more after a meal, when glucose is high. With shifts alone a model cannot learn that the order of actions matters; with a matrix per action it can, and in our simulator it does, missing about one percent of the true effect of the order ([results](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/01-shifts-and-matrices.md)).

The exponential has further uses. $\exp(M)$ can always be undone, so no two states are sent to the same place, and the eigenvalues of $M$ say whether an action pushes the state away from rest or lets it settle back. The [Operator World Models](../operator_world_models/index.md) series develops this form in depth, with [conditioning JEPA on actions](../operator_world_models/03-conditioning-jepa-on-actions.md) and a [worked example on diabetes](../operator_world_models/05-worked-example-diabetes.md).

## Where planning sits among the routes

Routes A, B and C of Part II produce data: cells, curves, digits. Route D produces a decision. It needs no decoder while it searches, only a world model and an energy. It does not replace the other routes; it is built on top of one. To *show* what a chosen plan will do, as the curves in Figure 2 do, the predicted states are turned into data with a readout or a decoder from [chapter 6](06-route-a-latent-decoder-head.md).

The first gap of Part II returns here in a new form. A body does not respond to the same plan the same way every day. A world model that returns a distribution over next states, as in [chapter 7](07-route-b-variational-and-beyond-gaussian.md) and [chapter 9](09-conditional-flow-prior.md), lets a planner see the whole fan of possible outcomes and choose a plan that is good in most of them, rather than one that is excellent on average and occasionally dangerous. [Chapter 12](12-application-digital-phenotyping.md) shows such a fan for one evening.

## Seeing and doing

A world model learned from recorded days describes what *tended to follow* each action in those days. A planner uses it to say what *would follow* if we chose the action ourselves. These are the same only when nothing else decided both the action and the outcome. The person with matched doses shows how they can part ways: the meal decided the dose, so the data never showed the dose acting on its own. Variety in the data is what lets the two agree. Where the variety is missing, a plan is a well-reasoned hypothesis, and the way to settle it is to try it, carefully, and watch what happens. Model-predictive control does exactly that on a small scale: it acts one step, looks, and plans again.

## Notation across the two series

The [Operator World Models](../operator_world_models/index.md) series uses some of the same letters for different things. When reading both, translate as follows.

| What it is | This series | Operator World Models |
|---|---|---|
| Encoder | $f_\theta$ | $E$ (online $E_\xi$, slow copy $E_{\bar\xi}$) |
| Predictor that takes an action | $g_\phi(z, a)$ | $f_{\theta(c)}(z) = \exp(M_{\theta(c)}) z + b$ |
| The action | $a_t$, or the condition $c$ in Part II | $c_t$, with operator parameters $\theta(c_t)$ |
| What chooses the action | a search such as the cross-entropy method | a learned policy $\pi_\psi(z, c_t)$ |
| The next state | $\hat z_{t+1}$ | $z_{t+1}$ |

The letter $f$ is the encoder here and the operator there. The operator series' [notation page](../operator_world_models/notation.md) defines its side.

## In code

| Piece | Where |
|---|---|
| The simulated body, with habits and insulin | [`03_simulate_habits.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/03_simulate_habits.py) |
| The world models with shifts and matrices | [`02_compare_operators.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/02_compare_operators.py) |
| Planning a morning with the cross-entropy method | [`05_plan_a_morning.py`](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/05_plan_a_morning.py) |
| The action operator | [`src/ssllab/action_operator/context_operator.py`](https://github.com/pleiadian53/ssl-lab/blob/main/src/ssllab/action_operator/context_operator.py) |

---

*Previous: [Part 9, the conditional flow prior](09-conditional-flow-prior.md). Next: [Part 11, cells, one action at a time](11-application-computational-biology.md).*
