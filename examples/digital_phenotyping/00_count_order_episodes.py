"""Can this dataset say whether the order of a meal and a walk matters?

An operator for "meal" and an operator for "walk" only have an order to learn from if people
sometimes walk shortly before a meal and sometimes shortly after one. This script counts both.
It fits nothing.

Data: the preprocessed tables of the HUPA-UCM diabetes dataset (Hidalgo et al., Data in Brief
2024, CC BY 4.0, https://data.mendeley.com/datasets/3hbcscwz44/1), one file per person, one row
every five minutes, columns separated by semicolons:
time; glucose; calories; heart_rate; steps; basal_rate; bolus_volume_delivered; carb_input.

Four things the tables do not say, found by comparing them with the raw device files:
  - Carbohydrates are meant to be in servings of 10 g, but the Roche pumps (people 2, 4, 11 and 22)
    log grams, and those numbers were copied as they are. Here, 10 or more from these people is
    read as grams.
  - The FreeStyle sensor lets people log "food" with no amount. It appears as a bare 1. For the
    people who used it, a 1 is read as a meal of unknown size, and counts as a meal. Two of them
    (10 and 16) also logged real servings of 1 on a pump, which cannot be told apart.
  - Gaps in glucose were filled with straight lines, so nothing looks missing. Glucose that
    follows an exact straight line for an hour or more is treated as missing here.
  - Gaps in carbohydrates, insulin and steps are zeros, so a forgotten meal looks like no meal, and
    a watch left on the table looks like a person sitting still.

Definitions (all are options):
  meal     carbohydrate entries less than 30 minutes apart are one meal; it counts from 20 g
  walk     at least 10 minutes at 60 steps per minute or more; a pause of one row is bridged.
           The watch does not say what the person was doing, so "walk" means "was on their feet"
  before   the walk ends within the window (120 minutes) before the meal starts
  after    the walk starts within the window after the meal starts
  during   the walk began before the meal and was still going when it started
  usable   no other meal in the window before or in the three hours after; glucose measured
           for 80% of the time from 30 minutes before the meal to three hours after it; and the
           watch was on (no steps at all and a filled-in heart rate means it was not)

Usage:
  python examples/digital_phenotyping/00_count_order_episodes.py --data ~/work/data/clinical/hupa_ucm/raw/Preprocessed
  python examples/digital_phenotyping/00_count_order_episodes.py --self-test
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROW = 5  # minutes per row
GRAMS = {"HUPA0002P", "HUPA0004P", "HUPA0011P", "HUPA0022P"}  # their pumps log grams, not servings
FOOD_MARK = {"HUPA0004P", "HUPA0010P", "HUPA0011P", "HUPA0016P", "HUPA0019P", "HUPA0021P", "HUPA0022P"}  # 1 = "food"
ORDERS = ["before only", "after only", "both", "during", "neither"]


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";")
    d["time"] = pd.to_datetime(d["time"])
    d = d.sort_values("time").drop_duplicates("time").set_index("time")
    d = d.asfreq(f"{ROW}min")
    c = d["carb_input"].fillna(0)
    d["marked"] = (c == 1) & (path.stem in FOOD_MARK)
    d["grams"] = np.where(d["marked"], 0, np.where((c >= 10) & (path.stem in GRAMS), c, 10 * c))
    d["glucose"] = d["glucose"].mask(straight(d["glucose"]))
    d["watch_off"] = straight(d["heart_rate"])
    return d


def straight(x: pd.Series, minutes: int = 60) -> np.ndarray:
    """Rows on an exact straight line lasting at least `minutes`: filled in, not measured."""
    bend = x.diff().diff().abs().to_numpy()
    out = np.zeros(len(x), bool)
    for a, b in runs(bend < 1e-6, 0):  # a row with no bend continues the line of the two before it
        if (b - a + 2) * ROW >= minutes:
            out[max(a - 1, 0):b] = True  # both ends of the line are real readings
    return out


def runs(mask: np.ndarray, bridge: int) -> list[tuple[int, int]]:
    """Stretches of True as (first, last) rows, joined across gaps of at most `bridge` rows."""
    out: list[list[int]] = []
    for i in np.flatnonzero(mask):
        if out and i - out[-1][1] <= bridge + 1:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [(a, b) for a, b in out]


def episodes(d: pd.DataFrame, a: argparse.Namespace) -> list[dict]:
    """One record per meal: its size, the walks around it, and whether it is usable."""
    carbs, marked, off = d["grams"].to_numpy(), d["marked"].to_numpy(), d["watch_off"].to_numpy()
    steps = d["steps"].fillna(0).to_numpy()
    glucose = d["glucose"].to_numpy(float)
    bolus = d["bolus_volume_delivered"].fillna(0).to_numpy()
    meals = [(s, e) for s, e in runs((carbs > 0) | marked, a.merge // ROW - 1)
             if carbs[s:e + 1].sum() >= a.carbs or (marked[s:e + 1].any() and not a.known_size)]
    recorded = pd.Series(d.index[[s for s, _ in meals]].date).value_counts()
    walks = [(s, e) for s, e in runs(steps >= a.pace * ROW, 1) if (e - s + 1) * ROW >= a.walk]
    w, post = a.window // ROW, 180 // ROW
    out = []
    for s, e in meals:
        before = [s - we for ws, we in walks if 0 < s - we <= w]
        after = [ws - s for ws, we in walks if 0 <= ws - s <= w]
        during = any(ws < s <= we for ws, we in walks)
        order = ("during" if during else "both" if before and after else "before only" if before
                 else "after only" if after else "neither")
        lo, hi = s - 30 // ROW, s + post
        seen = glucose[max(lo, 0):hi + 1]
        covered = np.sum(np.isfinite(seen) & (seen > 0)) / (hi - lo + 1)
        alone = not any(s2 != s and s - w <= s2 <= s + post for s2, _ in meals)
        around = slice(max(s - w, 0), s + w + 1)
        worn = steps[around].sum() > 0 or off[around].mean() < 0.5
        size = carbs[s:e + 1].sum()
        out.append(dict(
            time=d.index[s], carbs=size if size else np.nan, order=order,
            usable=bool(alone and covered >= 0.8 and worn and recorded[d.index[s].date()] >= a.meals_per_day),
            gap_before=min(before) * ROW if before else np.nan, gap_after=min(after) * ROW if after else np.nan,
            insulin=bool(bolus[max(s - 6, 0):s + 7].sum() > 0)))
    return out


def count(people: dict[str, pd.DataFrame], a: argparse.Namespace) -> pd.DataFrame:
    return pd.DataFrame([dict(person=p, **e) for p, d in people.items() for e in episodes(d, a)])


def table(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby(["person", "order"]).size().unstack(fill_value=0).reindex(columns=ORDERS, fill_value=0)


def report(people: dict[str, pd.DataFrame], a: argparse.Namespace) -> pd.DataFrame:
    t = count(people, a)
    days = {p: d["glucose"].notna().sum() * ROW / 1440 for p, d in people.items()}
    per = table(t[t.usable]).reindex(people, fill_value=0)
    per.insert(0, "days", pd.Series(days).round(1))
    per.insert(1, "meals", t.groupby("person").size().reindex(people, fill_value=0))
    print(f"{len(people)} people, {sum(days.values()):.0f} days of measured glucose, {len(t)} meals, {int(t.usable.sum())} usable\n")
    print("Usable meals by what the person did around them:\n", per.to_string(), "\n")
    for name, part in (("all meals", t), ("usable", t[t.usable])):
        print(f"{name:10s}", {o: int((part.order == o).sum()) for o in ORDERS})
    u = t[t.usable]
    both = table(u)[["before only", "after only"]].min(axis=1)
    print("\npeople with at least 1, 3, 5 usable meals in EACH order:", [int((both >= k).sum()) for k in (1, 3, 5)])
    for o, g in (("before only", "gap_before"), ("after only", "gap_after")):
        x = u[u.order == o]
        if len(x):
            print(f"{o}: median gap {x[g].median():.0f} min, median meal {x.carbs.median():.0f} g, "
                  f"insulin within 30 min of the meal {100 * x.insulin.mean():.0f}%")
    part = pd.cut(u.time.dt.hour, [-1, 5, 11, 16, 20, 23], labels=["0-5h", "6-11h", "12-16h", "17-20h", "21-23h"])
    print("\nTime of day. If the two orders happen at different hours, order is mixed up with the hour:\n",
          pd.crosstab(u.order, part).reindex(["before only", "after only"]).to_string())

    def vary(label, **kw):
        c = count(people, argparse.Namespace(**{**vars(a), **kw}))
        c = c[c.usable]
        n = table(c)[["before only", "after only"]].min(axis=1)
        print(f"  {label:34s} {(c.order == 'before only').sum():4d} / {(c.order == 'after only').sum():4d}"
              f"   {int((n >= 3).sum()):2d}")

    print("\nHow much the count depends on the definitions")
    print("  (usable meals, before only / after only, then people with at least 3 of each):")
    vary("as above")
    vary("walk within 60 min of the meal", window=60)
    vary("meals with a known size only", known_size=True)
    vary("days with 2 or more recorded meals", meals_per_day=2)
    for pace in (40, 60, 80, 100):
        for walk in (10, 20):
            vary(f"{pace} steps/min for {walk} min", pace=pace, walk=walk)
    return t


def made_up_person() -> pd.DataFrame:
    """Five days with one 12:00 meal each and a known answer: before, after, both, neither, during."""
    t = pd.date_range("2024-01-01", periods=5 * 288, freq="5min")
    d = pd.DataFrame({c: 0.0 for c in ("glucose", "steps", "bolus_volume_delivered", "carb_input")}, index=t)
    d["glucose"] = 120 + np.random.default_rng(0).integers(-9, 10, len(t)).astype(float)
    d["marked"] = d["watch_off"] = False

    def walk(day, start, stop):
        d.loc[f"2024-01-0{day} {start}":f"2024-01-0{day} {stop}", "steps"] = 500

    for day in range(1, 6):
        d.loc[f"2024-01-0{day} 12:00", "carb_input"] = 3
        d.loc[f"2024-01-0{day} 12:10", "carb_input"] = 2        # the same meal
        d.loc[f"2024-01-0{day} 19:00", "carb_input"] = 1        # 10 g, too small to count
    walk(1, "11:00", "11:25"), walk(2, "12:30", "12:55")
    walk(3, "11:00", "11:25"), walk(3, "12:30", "12:55")
    walk(4, "08:00", "08:25"), walk(4, "12:30", "12:30")       # too early; too short
    walk(5, "11:50", "12:15")
    d["grams"] = 10 * d["carb_input"]
    return d


def self_test(a: argparse.Namespace) -> None:
    e = episodes(made_up_person(), a)
    assert [x["order"] for x in e] == ["before only", "after only", "both", "neither", "during"], e
    assert all(x["carbs"] == 50 and x["usable"] for x in e)
    assert e[0]["gap_before"] == 35 and e[1]["gap_after"] == 30
    d = made_up_person()
    d.loc["2024-01-01 12:00":"2024-01-01 14:00", "glucose"] = np.nan          # sensor off
    d.loc["2024-01-02 14:00", "marked"] = True                                # a second meal too soon
    assert [x["usable"] for x in episodes(d, a)][:3] == [False, False, False]
    g = pd.Series(np.random.default_rng(0).integers(80, 200, 60).astype(float))
    g[10:31] = np.linspace(g[10], g[30], 21)                                  # a filled gap, real at both ends
    assert list(np.flatnonzero(straight(g))) == list(range(11, 30))
    print("self-test passed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, help="write one row per meal to this CSV")
    p.add_argument("--carbs", type=float, default=20, help="smallest meal, grams")
    p.add_argument("--merge", type=int, default=30, help="entries closer than this are one meal, minutes")
    p.add_argument("--pace", type=float, default=60, help="steps per minute that count as walking")
    p.add_argument("--walk", type=int, default=10, help="shortest walk, minutes")
    p.add_argument("--window", type=int, default=120, help="how far from the meal a walk may be, minutes")
    p.add_argument("--known-size", action="store_true", help="leave out meals logged without an amount")
    p.add_argument("--meals-per-day", type=int, default=1, help="use only days with this many recorded meals")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test(a)
    files = sorted(a.data.expanduser().glob("*.csv")) if a.data else []
    if not files:
        p.error("no .csv files found; see the docstring for where to download them")
    t = report({f.stem: load(f) for f in files}, a)
    if a.out:
        t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
