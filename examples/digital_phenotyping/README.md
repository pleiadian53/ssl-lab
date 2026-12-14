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

## Where it goes next

The next step is a real recording: to count how often one person's doses and meals part ways, and then to train the model on that person's earlier days and test it on later ones. The [worked example](../../docs/operator_world_models/05-worked-example-diabetes.md) shows what a fuller model could look like.
