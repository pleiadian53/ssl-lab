# Digital phenotyping: when actions come in sequence

Digital phenotyping means following a person's health through the devices they carry, such as a watch, a phone or a glucose sensor. It is the second application of the action operator in this repository, and it is at an early stage.

The first application, [perturbation response](../perturbation_response/README.md), gives a cell a single action and asks what the cell becomes. A person's day is a sequence of actions. Someone living with diabetes eats breakfast, takes insulin and goes for a walk, and each of these acts on a body that the one before has already changed. An action operator is a learned rule that takes a person's state before an action to their state after it, so a day becomes several operators applied one after another. That raises a question a single action cannot: does the order matter? Walking after a meal, for example, tends to lower the rise in glucose more than walking before it ([Engeroff et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10036272/)).

![The same walk and the same breakfast in both orders, one row for each. Colored boxes show the operators applied one after another, and the glucose curve below them passes through the state after each action. Glucose peaks lower in the row where the meal comes first and the walk second.](assets/meal-walk-order.svg)

***Figure 1.** One walk and one breakfast, in both orders. The curves come from a [toy model](assets/make_order_figure.py) of the body, not from a patient.*

Figure 1 plays the same morning twice. Both rows start from the same state $s_0$ and use the same two operators, $\hat{O}_{\text{walk}}$ and $\hat{O}_{\text{meal}}$, and only the order differs. Each operator takes the state it is handed and passes a new one to the next. In the top row the walk comes first, which gives $\hat{O}_{\text{meal}}(\hat{O}_{\text{walk}}(s_0))$. In the bottom row the meal comes first, which gives $\hat{O}_{\text{walk}}(\hat{O}_{\text{meal}}(s_0))$. Then the rest of the morning runs the same way in both.

The two mornings end up in different places because an operator's effect depends on the state it meets. A walk helps the muscles take up glucose, and it has much more to work on once breakfast is reaching the blood. Taken before the meal, the same walk seems to do nothing: glucose stays flat from $s_0$ to $s_1$. The state still changes, because the muscles go on taking up glucose a little faster for a while. This is why the state has to hold more than the glucose reading, and why a model has to learn it from a person's recent history.

This is what an action operator is meant to capture. Each action is learned once, as a transformation of the whole state, and a sequence is predicted by applying the operators in the order the actions happened. If swapping two of them changes the prediction, the model has learned that the order matters, and the size of the change says by how much. A model that only adds up the effect of a meal and the effect of a walk would give the same answer for both mornings.

## The first dataset

[HUPA-UCM](https://data.mendeley.com/datasets/3hbcscwz44/1) follows 25 people with type 1 diabetes, most of them for about two weeks and one for 574 days. It records glucose, insulin, carbohydrates, steps and heart rate, and it is openly available under CC BY 4.0.

Before training anything, we counted how often a meal and a walk happen within two hours of each other, in each order. The count uses meals that stand clear of other meals and have measured glucose around them.

| Around the meal | Meals |
|---|---|
| A walk before it only | 136 |
| A walk after it only | 154 |
| Walks before and after | 40 |
| Already walking when it started | 17 |
| No walk | 1,027 |

Both orders are well represented, and the count also shapes the design of the first model. About half of the meals with a walk on one side come from the person followed for 574 days, which makes that person the natural starting point. The order also goes with the time of day: before noon, 8 of these meals have the walk first and 87 have it second. Meals therefore have to be compared at similar hours, or a difference between breakfast and dinner could pass for an effect of order.

## Run the count

Download the `Preprocessed` folder from the dataset page, then run:

```bash
python examples/digital_phenotyping/00_count_order_episodes.py --data <path to Preprocessed>
```

The definitions of a meal, a walk and a usable episode are at the top of [the script](00_count_order_episodes.py), along with notes on how to read the dataset's columns. Add `--self-test` instead of `--data` to check the script on made-up days with known answers.

## A first model, on simulated days

Recorded days cannot show what would have happened in the other order, so the first model was trained and checked on simulated ones. It applies one operator every five minutes, with one matrix and one shift for each kind of action, and it has to find out from ordinary, noisy days that a walk lowers glucose more after a meal.

![Glucose after the same meal and walk in both orders, for the simulated body and two learned models, and the strength of the interaction each model learned with 14, 60 and 300 days of data.](assets/shift-or-matrix.svg)

***Figure 2.** The simulated body and two models trained on it. Actions that only shift the state miss most of the difference between the two orders. Adding a matrix to each action recovers it.*

With 300 days of data the matrix model misses $1\%$ of the interaction between meal and walk. In a simulated body where the two effects simply add up, it learns a tenth as much. With 14 days, the length of a typical recording, it still recovers most of it, provided that large matrices are penalized. The [results page](results/01-shifts-and-matrices.md) has the full comparison and explains how the interaction is measured.

```bash
python examples/digital_phenotyping/02_compare_operators.py
```

## What a person's habits allow a model to learn

Real days are less convenient. Walks mostly follow breakfast, and insulin comes with meals. The second study builds these habits into the simulator and asks what a model can still learn.

![Top: predictions for half a dose of insulin and for a walk before a meal, by models trained on people with different habits. Bottom: the interaction each model invents where there is none.](assets/habits-and-insulin.svg)

***Figure 3.** A model learns the effect of insulin only from a person whose doses vary. It learns the effect of a walk before a meal only from a person who sometimes takes one.*

When doses always match the meal, the model forecasts ordinary days well and still gets the effect of half a dose wrong, because food and insulin never come apart in its data. A few days that break a habit teach it more than many days that repeat one. The [results page](results/02-habits-and-insulin.md) has all five combinations of habits.

```bash
python examples/digital_phenotyping/04_compare_habits.py
```

## Planning a morning

A model that knows what actions do can be used to choose them. [`05_plan_a_morning.py`](05_plan_a_morning.py) gives a simulated person a breakfast of 30 to 80 grams and asks for the insulin dose and one walk that keep glucose closest to its resting level over the next five hours. The search is the cross-entropy method: draw 128 plans, keep the 16 the model likes best, draw again around them, eight times over. The model predicts glucose for every plan, and the chosen plan is then played on the simulated body.

The cost of a plan is the root mean square distance of glucose from rest over the five hours, in mg/dL, averaged over 50 breakfasts and three trained models of each kind:

| Who chooses the plan | Cost on the body | Cost the model expected |
|---|---|---|
| The usual dose, no walk | 52.3 | |
| A model trained on varied doses | 21.0 | 21.5 |
| A model trained on matched doses | 46.7 | 18.5 |
| The same search on the simulated body itself | 20.0 | 20.0 |

The model trained on varied doses plans almost as well as a search on the body itself, and gets the cost it expected. The model trained on doses that always match the meal plans no insulin at all, expects a good morning and gets a bad one. It forecasts ordinary days well, but its data never showed insulin acting on its own, and the search finds exactly that gap. The body is a toy, and nothing here is dosing advice. Chapter 10 of the [Generative JEPA series](../../docs/generative_jepa/10-route-d-world-model-planning.md) tells the story with figures.

```bash
python examples/digital_phenotyping/05_plan_a_morning.py        # about ten minutes on a laptop
```

## Planning for a new person

A new person rarely brings two weeks of data, but other people's recordings are often available. [`06_simulate_people.py`](06_simulate_people.py) draws a population whose bodies and habits differ, and [`07_jepa_across_people.py`](07_jepa_across_people.py) pretrains models on 200 of them before giving each model the first 3, 7 or 14 days of a new person and asking it to plan that person's breakfasts. The *regret* of a plan is how much worse it does on the person's simulated body than the best plan a search on the body itself can find, in the same mg/dL as above.

![Regret per new person for five starting points after 3, 7 and 14 days of their data.](assets/jepa-across-people.svg)

***Figure 4.** With three days, a model of the new person alone plans poorly. Starting from the population helps when the starting point knows what actions do: pretrained to forecast glucose, or pretrained the JEPA way with the operators as the predictor. A state pretrained the JEPA way without actions does not help. By two weeks the starting point stops mattering.*

After three days the median regret is 19.4 mg/dL for a model of the new person alone, 2.3 for one pretrained to forecast glucose, 3.8 for one pretrained the JEPA way with actions, and 29.7 for one pretrained the JEPA way without actions. With 20 new people the spread is wide, and none of the comparisons fixed before the run is established yet. For people whose doses always match the meal, the model pretrained to forecast learned insulin's effect from others and planned well, where a model of the person alone planned no insulin at all. The [results page](results/03-jepa-across-people.md) has every arm and the full test.

```bash
python examples/digital_phenotyping/07_jepa_across_people.py --jobs 32    # about 35 minutes on 32 CPU cores
```

## Where it goes next

The next step is a real recording: to count how often one person's doses and meals part ways, and then to train the model on that person's earlier days and test it on later ones. The [worked example](../../docs/operator_world_models/05-worked-example-diabetes.md) shows what a fuller model could look like.
