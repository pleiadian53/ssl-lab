# Digital phenotyping: when actions come in sequence

Digital phenotyping means following a person's health through the devices they carry, such as a watch, a phone or a glucose sensor. It is the second application of the action operator in this repository, and it is at an early stage.

The first application, [perturbation response](../perturbation_response/README.md), gives a cell a single action and asks what the cell becomes. A person's day is a sequence of actions. Someone living with diabetes eats breakfast, takes insulin and goes for a walk, and each of these acts on a body that the one before has already changed. An action operator is a learned rule that takes a person's state before an action to their state after it, so a day becomes several operators applied one after another. That raises a question a single action cannot: does the order matter? Walking after a meal, for example, tends to lower the rise in glucose more than walking before it ([Engeroff et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10036272/)).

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

## Where it goes next

The next step is a first model of one person, with one operator for a meal and one for a walk. The [worked example](../../docs/operator_world_models/05-worked-example-diabetes.md) shows what such a model could look like.
