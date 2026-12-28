"""Measure the pipeline against the simulator's answers, then switch off one fix at a time.

Error for daily counts is the total absolute difference over all days, divided by the true total.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd

from .checks import run_checks
from .pipeline import DAILY, Lakehouse
from .simulate import T0

FIXES = ["dedupe", "late", "clock", "schema", "identity", "bots"]
METRICS = ["active people", "suggestions shown", "suggestions kept", "agent cost", "activation rate", "week 1 retention"]


def errors(lake: Lakehouse) -> dict[str, float]:
    t = lambda n: pd.read_parquet(lake.raw / "truth" / f"{n}.parquet")
    day = lambda s: ((pd.to_datetime(s).astype("datetime64[ms]").astype("int64") - T0) // 86_400_000).values
    wape = lambda got, true: float((got.reindex(true.index).fillna(0) - true).abs().sum() / true.sum()
                                   + got[~got.index.isin(true.index)].abs().sum() / true.sum())
    u = lake.read("gold.daily_usage").toPandas().fillna(0)
    u.index = day(u.event_date)
    c = lake.read("gold.daily_agent").toPandas().groupby("event_date").cost_usd.sum()
    c.index = day(c.index)
    daily = t("daily").set_index("day")
    act = lake.read("gold.person_activation").toPandas().activated.mean()

    def week1(r, week, people):
        first = r[r[week].rank(method="dense") <= 6]  # cohorts with a full following week
        return first[first.week_n == 1][people].sum() / first[first.week_n == 0][people].sum()
    ret, true_ret = lake.read("gold.weekly_retention").toPandas(), t("retention")
    ret = ret[ret.cohort_week.astype(str) >= "2026-09-07"]
    true_act = t("activation").activated.mean()
    w, tw = week1(ret, "cohort_week", "people"), week1(true_ret, "cohort_week", "people")
    return dict(zip(METRICS, map(float, [wape(u.active_people, daily.active_people), wape(u.shown.astype(float), daily.shown),
                              wape(u.kept.astype(float), t("kept").set_index("day").kept), wape(c, t("agent").set_index("day").cost),
                              abs(act - true_act) / true_act, abs(w - tw) / tw])))


def same_gold(a: Lakehouse, b: Lakehouse) -> bool:
    """Exact row equality of the day-grain tables, both ways."""
    return all(x.exceptAll(y).isEmpty() and y.exceptAll(x).isEmpty()
               for x, y in ((a.read(f"gold.{n}").select(sorted(a.read(f"gold.{n}").columns)),
                             b.read(f"gold.{n}").select(sorted(b.read(f"gold.{n}").columns))) for n in DAILY))


def main() -> None:
    from .spark import session
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--work", default="data/eval")
    p.add_argument("--out", default="results")
    p.add_argument("--part", choices=["accuracy", "incremental"], required=True)
    p.add_argument("--tail", type=int, default=7, help="days to load one at a time")
    a = p.parse_args()
    spark, out, work = session(), Path(a.out), Path(a.work) / a.part
    out.mkdir(exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    full = Lakehouse(spark, a.raw, work / "full")
    if a.part == "accuracy":
        rows = {}
        for name, skip in [("full pipeline", [])] + [(f"without {f}", [f]) for f in FIXES] + [("no fixes", FIXES)]:
            lake = full if not skip else Lakehouse(spark, a.raw, work / "ablation", frozenset(skip))
            shutil.rmtree(lake.root, ignore_errors=True)
            lake.run_full()
            rows[name] = errors(lake)
            print(name, {k: round(v, 4) for k, v in rows[name].items()}, flush=True)
        (out / "accuracy.json").write_text(json.dumps(rows, indent=1))
    else:
        days = full.landed()[:json.loads((Path(a.raw) / 'meta.json').read_text())['days']]  # later days hold only stragglers
        inc = Lakehouse(spark, a.raw, work / "inc")
        inc.run_full(days[:-a.tail])
        full.run_full(days[:-a.tail])  # warm up the JVM so both timings are fair
        runs = []
        for d in days[-a.tail:]:
            t = time.time()
            touched = inc.run_day(d)
            runs.append(dict(day=d, seconds=round(time.time() - t, 1), event_days_rebuilt=len(touched)))
            print(runs[-1], flush=True)
        shutil.rmtree(full.root)
        t = time.time()
        full.run_full(days)
        res = dict(json.loads((Path(a.raw) / "meta.json").read_text()), full_rebuild_seconds=round(time.time() - t, 1), daily_runs=runs,
                   incremental_equals_full=same_gold(inc, full), checks=run_checks(inc))
        (out / "incremental.json").write_text(json.dumps(res, indent=1))
        print({k: v for k, v in res.items() if k != "daily_runs"})


if __name__ == "__main__":
    main()
