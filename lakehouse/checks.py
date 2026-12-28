"""Data quality checks that stop a run. Each one names the table and the rule it broke."""
from __future__ import annotations

from pyspark.sql import functions as F


class CheckFailed(Exception):
    pass


def run_checks(lake, max_quarantine: float = 0.005) -> dict[str, float]:
    silver, fact, usage = lake.read("silver.events"), lake.read("gold.fact_suggestion"), lake.read("gold.daily_usage")
    bronze_n, bad_n = lake.read("bronze.events").count(), lake.read("bronze.quarantine").count()
    s = silver.agg(F.count("*").alias("n"), F.countDistinct("event_id").alias("d"),
                   F.sum(F.col("item_id").isNull().cast("int") * (~F.col("event_name").isin("app_open", "sign_in")).cast("int")).alias("no_item"),
                   F.sum((F.col("event_ts") > F.col("received_ts")).cast("int")).alias("future")).first()
    results = {
        "bronze.quarantine: share of unreadable rows": (bad_n / max(bronze_n + bad_n, 1), max_quarantine),
        "silver.events: duplicate event_id": (s.n - s.d, 0),
        "silver.events: item events without an id (schema change missed)": (s.no_item, 0),
        "silver.events: event later than its arrival": (s.future, 0),
        "gold.fact_suggestion: duplicate item_id": (fact.count() - fact.select("item_id").distinct().count(), 0),
        "gold.daily_usage: kept above accepted or accepted above shown": (usage.where("kept > accepted or accepted > shown").count(), 0),
        "gold.daily_usage: shown differs from fact_suggestion": (abs(usage.agg(F.sum("shown")).first()[0] - fact.count()), 0),
    }
    broken = [f"{k} = {v} (limit {lim})" for k, (v, lim) in results.items() if v > lim]
    if broken:
        raise CheckFailed("; ".join(broken))
    return {k: float(v) for k, (v, _) in results.items()}
