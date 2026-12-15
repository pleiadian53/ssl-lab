# How much variety does a recording need?

*Part of the [digital phenotyping study](../README.md). The data on this page are simulated. No person was recorded.*

On the [first page](01-shifts-and-matrices.md), a model learned from ordinary simulated days that a walk lowers glucose more after a meal. The simulated person made this easy. Walks fell before or after meals at random, and there was no insulin.

Real people have habits. In the recordings we [counted](../README.md#the-first-dataset), most morning walks follow breakfast, and people with type 1 diabetes take insulin with their meals. A habit removes comparisons. Someone who never walks before eating has never shown what such a walk does. So before training on a real recording, it pays to ask which habits still let a model learn what each action does.

## A person with habits

[`03_simulate_habits.py`](../03_simulate_habits.py) adds three things to the simulated body. Insulin waits under the skin, becomes active and then lowers glucose. Food raises glucose 30% more before eleven in the morning. And the person has habits, which can be switched one by one.

| Habit | Choices |
|---|---|
| Walks | on **either side** of a meal at random; **by the clock**, mostly after breakfast and mostly before later meals, in the proportions of the real recordings; or **only after** meals |
| Insulin doses | **varied**: the same meal sometimes gets more and sometimes less; or **matched**, always in exact proportion to the meal |

As before there are two worlds. In the **coupled** one, walks and insulin remove more glucose when there is more of it, so the order of a meal and a walk matters. In the **additive** one, every action has a fixed effect, so there is no interaction to find.

The model has one matrix and one shift for each of the three actions, and its encoder also reads the time of day. It trains on one simulated person's days and then predicts scenarios played on the simulator:

- **The order of a meal and a walk.** The *share missed* is the squared error of the learned interaction divided by the squared size of the true one, as defined on the [first page](01-shifts-and-matrices.md#what-we-measure). In the additive world we measure how large an interaction the model *invents*, as a percentage of the true one in the coupled world.
- **The effect of insulin.** The same meal is played with a full dose and with half a dose. The difference between the two glucose curves is what the second half of the dose does, and the model's version of it is scored in the same way. A model that thinks the second half does nothing scores $1$.

## Result

![Top left: the same meal with half the insulin peaks at 126 mg/dL above rest in the simulated body, at 126 in a model that saw doses vary, and at 82 in a model whose doses always matched the meal. Top right: with a walk before the meal the peaks are 93, 96 for a model that saw walks on either side, and 104 for one that only saw walks after meals. Bottom: the interaction invented in the additive world for five combinations of habits, lower with longer training under four of them.](../assets/habits-and-insulin.svg)

***Figure 1.** Top: one test scenario in the coupled world, with models trained on 300 days for 5,000 steps. Bottom: the interaction each trained model invents in the additive world, with the mean for each group as a bar.*

**Insulin can be learned when doses vary, and only then.** With varied doses the model misses less than $1\%$ of insulin's effect at 300 days, and $11$ to $20\%$ at 14 days. When doses always match the meal, it misses more than everything: its error is larger than if it had predicted no effect at all. Food and insulin arrive together every time, so the recording shows only their sum, and the model is free to split that sum in any way. In the top left of the figure, such a model expects *less* glucose from half a dose, where the body would show much more. Its ordinary forecasts stay good, because ordinary days never separate the two.

**The order can be learned wherever it was seen.** When walks fall on either side of meals, the model recovers the interaction in both orders. When walks only follow meals, it still learns that order well, missing $2\%$. For a walk *before* the meal, which it has never seen, it misses $75\%$.

**A clock is part of the method.** Food raises glucose more in the morning. A model that cannot see the time of day finds an easy substitute in the order of actions, since for a person with routines the order goes with the hour. Trained equally long without a clock, the model misses about twice as much of the true interaction when walks fall on either side, and almost four times as much when they follow the clock.

**Harder problems need longer training.** A useful model should also keep quiet where there is nothing to learn, and we set the limit at an invented interaction of $20\%$ of the true one. With the 1,000 training steps of the first page, only one of the five combinations of habits stayed below it, at $19\%$. We then trained five times longer on six sets of days instead of three. Now three stay below, and the other two end just above, at $21\%$ and $22\%$. Single runs still range from $4\%$ to $44\%$, so it is wise to train a few models before trusting an interaction found in one.

300 days of data, 5,000 steps, averaged over six training runs:

| Walks | Doses | Order: share missed | Walk first, meal first | Order: invented | Insulin: share missed, coupled | Insulin: share missed, additive |
|---|---|---|---|---|---|---|
| either side | varied | $0.05$ | $0.23$, $0.02$ | $12\%$ | $0.005$ | $0.004$ |
| by the clock | varied | $0.04$ | $0.16$, $0.02$ | $22\%$ | $0.005$ | $0.007$ |
| only after | varied | $0.12$ | $0.75$, $0.02$ | $21\%$ | $0.005$ | $0.003$ |
| either side | matched | $0.04$ | $0.18$, $0.02$ | $16\%$ | $1.21$ | $1.63$ |
| by the clock | matched | $0.04$ | $0.13$, $0.02$ | $19\%$ | $1.10$ | $1.62$ |

<details>
<summary>The same table with 1,000 steps, for 14, 60 and 300 days, averaged over three training runs</summary>

| Days | Walks | Doses | Order: share missed | Walk first, meal first | Order: invented | Insulin: share missed, coupled | Insulin: share missed, additive |
|---|---|---|---|---|---|---|---|
| 14 | either side | varied | $0.27$ | $0.75$, $0.18$ | $35\%$ | $0.11$ | $0.16$ |
| 14 | by the clock | varied | $0.50$ | $2.63$, $0.14$ | $101\%$ | $0.17$ | $0.20$ |
| 14 | only after | varied | $0.51$ | $1.02$, $0.42$ | $69\%$ | $0.19$ | $0.18$ |
| 14 | either side | matched | $0.23$ | $1.11$, $0.08$ | $24\%$ | $1.51$ | $1.82$ |
| 14 | by the clock | matched | $0.16$ | $0.47$, $0.11$ | $23\%$ | $1.65$ | $1.90$ |
| 60 | either side | varied | $0.15$ | $0.65$, $0.07$ | $27\%$ | $0.025$ | $0.011$ |
| 60 | by the clock | varied | $0.21$ | $0.88$, $0.10$ | $31\%$ | $0.039$ | $0.012$ |
| 60 | only after | varied | $0.26$ | $0.72$, $0.19$ | $43\%$ | $0.038$ | $0.019$ |
| 60 | either side | matched | $0.10$ | $0.28$, $0.07$ | $21\%$ | $1.57$ | $2.09$ |
| 60 | by the clock | matched | $0.16$ | $0.76$, $0.06$ | $49\%$ | $1.47$ | $2.06$ |
| 300 | either side | varied | $0.09$ | $0.41$, $0.03$ | $29\%$ | $0.008$ | $0.007$ |
| 300 | by the clock | varied | $0.02$ | $0.06$, $0.01$ | $22\%$ | $0.004$ | $0.005$ |
| 300 | only after | varied | $0.22$ | $1.39$, $0.02$ | $34\%$ | $0.006$ | $0.006$ |
| 300 | either side | matched | $0.01$ | $0.05$, $0.01$ | $19\%$ | $1.28$ | $1.81$ |
| 300 | by the clock | matched | $0.02$ | $0.10$, $0.01$ | $37\%$ | $1.34$ | $1.94$ |

</details>

## What it teaches

**A good forecast does not show that a model knows what its actions do.** The models trained on matched doses forecast ordinary days as well as the others. They fail when asked about a dose the person would not normally take, and that is the question anyone planning a dose will ask.

**The variety of a recording matters more than its length.** Going from 14 to 300 days does not help with insulin when doses always match meals. A few days on which the dose and the meal part ways are worth more than months on which they never do. In real recordings this variety exists, because people misjudge meals, correct high glucose and skip doses. How much of it one person has can be checked before any training.

**A model should say where its knowledge ends.** A model trained on after-meal walks gives a confident curve for a walk before breakfast. Nothing in the curve shows that it rests on no data. A planner that chooses among actions needs that warning.

## Limits

- The body is a toy with six quantities. In the additive world a full dose can push glucose to values no person would reach, so that world serves as a check on the model and not as a picture of a body.
- Habits here do not depend on glucose, apart from corrections after a meal. Real people also walk *because* their glucose is high, which can make a helpful action look harmful.
- The limits were fixed before the first runs. The longer training was added after seeing them, and was described in the [script](../04_compare_habits.py) before it ran.

## Where it goes next

The next step is the person with 574 days of data in HUPA-UCM: first a count of how often their doses and meals part ways, then the same model trained on earlier days and tested on later ones.

## Run it

```bash
python examples/digital_phenotyping/03_simulate_habits.py        # a short summary of the simulated habits
python examples/digital_phenotyping/04_compare_habits.py         # 12 minutes on 32 CPU cores, several hours on a laptop
python examples/digital_phenotyping/04_compare_habits.py --steps 5000 --sizes 300 --seeds 0 1 2 3 4 5    # an hour on 32 cores
```

An interrupted run continues where it stopped. [`make_habits_figure.py`](../assets/make_habits_figure.py) draws the figure.

---

*Previous: [shifts and matrices](01-shifts-and-matrices.md). Next: [planning for a new person](03-jepa-across-people.md). Up: [digital phenotyping](../README.md).*
