# Can a model learn that a walk works differently after a meal?

*Part of the [digital phenotyping study](../README.md). The data on this page are simulated. No person was recorded.*

A person's day is a sequence of actions, and an action operator is a learned rule for what one action does to the person's state. The simplest operator adds a fixed change to the state, whatever the state is. We call it a **shift**. A richer one also multiplies the state by a **matrix**, so that the same action can do more in one state and less in another.

The difference matters as soon as two actions follow each other. A walk lowers glucose more when glucose is high, so it does more after a meal than before one. If both actions are shifts, their effects on the state simply add up and this dependence is lost. Matrices can express it. Can a model also *learn* it from ordinary days, with noisy sensors and no repeated mornings? And does it keep quiet when there is nothing to learn?

## Why a simulator

In recorded data, nobody can replay a morning with the walk moved to the other side of the meal, so there is no true answer to check a model against. A simulator can replay it. [`01_simulate_days.py`](../01_simulate_days.py) contains two bodies that differ in a single term:

- in the **coupled** world, a walk removes more glucose when there is more of it;
- in the **additive** world, a walk always removes the same amount, set so that an average walk is equally strong in both worlds.

A model sees what a sensor and a logbook would give it: a noisy glucose reading every five minutes, the approximate grams of each meal, and the walks.

## The models

All models have the same three parts. An encoder turns the last three hours into a state of 12 numbers. One operator for every five minutes moves the state forward, depending on what the person did in those five minutes. A readout turns each state into a glucose value. Training compares five hours of predicted glucose with what the sensor showed.

| Model | What an action does to the state | Readout of glucose |
|---|---|---|
| shift | adds a fixed change | linear |
| matrix | adds a fixed change and multiplies by a matrix | linear |
| matrix, no penalty | the same, trained without the penalty described below | linear |
| free | anything, through a neural network | linear |
| shift, flexible readout | adds a fixed change | neural network |

Time passing without any action has its own matrix in the first three models and in the last one. It describes how the body returns to rest.

The matrices give a model much more freedom, and with little data it can use that freedom to fit noise. The matrix model therefore pays a **penalty** for large action matrices. How strong the penalty is gets decided in each training run on a few validation days.

## What we measure

**Forecast error.** On 100 new days, forecast the next five hours from every hour and compare with the true glucose. The error is in mg/dL, and lower is better.

**Interaction.** Take one resting morning and play it four times: with the meal and the walk, with the meal only, with the walk only, and with neither. Write $G_{\mathrm{both}}$, $G_{\mathrm{meal}}$, $G_{\mathrm{walk}}$ and $G_{\mathrm{none}}$ for glucose at some moment in these four versions. The interaction is what the pair does beyond the sum of its parts:

$$I = G_{\mathrm{both}} - G_{\mathrm{meal}} - G_{\mathrm{walk}} + G_{\mathrm{none}}.$$

If the effects add up, $I$ is zero at every moment. We compute it for 200 mornings, for both orders, for each model and for the simulated body. The **share missed** is the squared error of a model's $I$ divided by the squared size of the true one. A perfect model scores $0$, and a model that only adds scores $1$.

**Why not simply compare the peaks?** Glucose peaks lower when the walk comes after the meal in *both* worlds, by $16$ mg/dL in the coupled one and by $6$ in the additive one. In the additive world the reason is timing alone: a later walk is still removing glucose when the peak arrives. A lower peak is therefore no proof that one action changes the effect of the other.

## Result

![Top: glucose curves for one meal and one walk in both orders. In the simulated body the peaks are 80 and 55 mg/dL above rest. The shift model predicts 69 and 61, and lets glucose fall well below rest during a walk before breakfast. The matrix model predicts 75 and 51. Bottom: the interaction learned by each model with 14, 60 and 300 days of data, where the true one is 12.3 mg/dL and where it is zero.](../assets/shift-or-matrix.svg)

***Figure 1.** Top: the first of the 200 test mornings in the coupled world, with models trained on 300 days. Bottom: the size of the learned interaction, as a root mean square, for each training run.*

Two checks were fixed [before the final runs](../02_compare_operators.py), both at 300 days of data, and the matrix model passes both.

**It finds the interaction when it is there.** The matrix model misses $1\%$ of it, and its forecasts are better than those of the shift model by $1.43$ mg/dL, with a 95% interval of $[1.15, 1.72]$.

**It stays quiet when there is none.** In the additive world it learns an interaction of $1.2$ mg/dL, a tenth of the true one in the coupled world, and forecasts as well as the shift model.

The top row of the figure shows what the shift model gets wrong. It has to give a walk one fixed effect. So it lets glucose drop during a walk before breakfast, when the body hardly changes, and it underestimates what the same walk does after the meal.

The whole table, averaged over three training runs:

| Days of data | Model | Coupled world: forecast error | Coupled world: share missed | Additive world: forecast error | Additive world: learned interaction |
|---|---|---|---|---|---|
| 14 | shift | $8.53$ | $1$ | $7.67$ | $0$ |
| 14 | **matrix** | $7.42$ | $0.14$ | $7.78$ | $1.4$ |
| 14 | matrix, no penalty | $7.66$ | $0.17$ | $8.58$ | $4.8$ |
| 14 | free | $7.66$ | $0.20$ | $8.05$ | $4.3$ |
| 14 | shift, flexible readout | $7.48$ | $0.06$ | $7.70$ | $2.1$ |
| 60 | shift | $7.86$ | $1$ | $7.19$ | $0$ |
| 60 | **matrix** | $6.58$ | $0.04$ | $7.26$ | $2.3$ |
| 60 | matrix, no penalty | $6.57$ | $0.04$ | $7.36$ | $2.7$ |
| 60 | free | $6.59$ | $0.04$ | $7.25$ | $2.3$ |
| 60 | shift, flexible readout | $6.66$ | $0.15$ | $7.22$ | $1.6$ |
| 300 | shift | $7.78$ | $1$ | $7.08$ | $0$ |
| 300 | **matrix** | $6.34$ | $0.01$ | $7.04$ | $1.2$ |
| 300 | matrix, no penalty | $6.34$ | $0.02$ | $7.06$ | $1.6$ |
| 300 | free | $6.37$ | $0.02$ | $7.01$ | $1.6$ |
| 300 | shift, flexible readout | $6.57$ | $0.11$ | $7.06$ | $0.7$ |

For scale, the forecast that glucose stays as it is misses by $32$ to $35$ mg/dL. A forecast that knows the body exactly still misses by $5.1$ in the coupled world and $5.5$ in the additive one, because glucose also moves for reasons nobody logged.

## What it teaches

**Two weeks of data can be enough, if the matrices are kept in check.** With 14 days the matrix model already recovers most of the interaction. Without the penalty it also learns an interaction of almost $5$ mg/dL in the world that has none, and its forecasts there get worse. Two weeks is the usual length of a recording in our [first real dataset](../README.md#the-first-dataset), so the penalty is part of the method.

**A flexible readout can stand in for part of the matrices.** When a neural network reads glucose from the state, a model whose actions are only shifts recovers most of the interaction too. With 14 days it does as well as the matrix model, and with 300 days it misses $11\%$ where the matrix model misses $1\%$. The state still adds up, and the readout bends the sum. So a dependence on order in the *measurement* does not prove that the learned operators themselves depend on order. To interpret the operators, keep the readout linear, or compare with this model.

**The matrix form gives up nothing here.** The free model can learn any step, and it forecasts no better than the matrix model in either world. With 14 days it forecasts slightly worse.

## Limits

- The simulated body is a toy with four quantities and no insulin. It was built so that the interaction exists, and it says nothing about how large one is in people.
- Walks were placed before or after meals at random. In real recordings the order goes with the time of day, and people may walk because of their glucose.
- All days come from one unchanging body. Real people differ from each other and from week to week.
- The encoder was trained together with the operators to forecast glucose. Pretraining it on other people's recordings is a separate question.

## Where it goes next

The next step with the simulator is to make the days less convenient, one habit at a time: walks that mostly follow breakfast, and insulin that comes with every meal. This shows how much variety a recording needs before the order of two actions can be learned from it. Then the same model can be trained on the person with 574 days of data in HUPA-UCM, on earlier days, and tested on later ones.

## Run it

```bash
python examples/digital_phenotyping/01_simulate_days.py        # a short summary of both worlds
python examples/digital_phenotyping/02_compare_operators.py    # about half an hour on a laptop, CPU only
```

The second script holds the protocol in its docstring and writes `output/digital_phenotyping/compare_operators.json`. [`make_comparison_figure.py`](../assets/make_comparison_figure.py) draws the figure.

---

*Up: [digital phenotyping](../README.md). Background: [the algebra of composition](../../../docs/action_operator/03-the-algebra-of-composition.md).*
