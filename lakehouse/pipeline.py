"""Bronze, silver and gold tables for assistant usage, built one received day at a time.

bronze.events       parsed rows as received          bronze.quarantine   rows that are not valid JSON
silver.events       one row per event, true time     silver.identity     device -> person
gold.*              metrics people read; definitions are in metrics.yml
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

SCHEMA = """event_id string, event_name string, device_id string, user_id string, surface string, client_ts long, sent_ts long,
 received_ts long, schema_version int, props struct<suggestion_id string, run_id string, label string, latency_ms double, status string,
 tokens_in long, tokens_out long, item struct<id string, label string>, latency_s double,
 usage struct<input_tokens long, output_tokens long>>"""
KEEP_MS, PRICE_IN, PRICE_OUT, BOT_PER_DAY = 60_000, 1.0e-6, 5.0e-6, 600
ACTIVATION_KEPT, ACTIVATION_DAYS = 3, 7
DAILY = ["fact_suggestion", "fact_agent_run", "person_day"]


class Lakehouse:
    def __init__(self, spark: SparkSession, raw: str | Path, root: str | Path, skip: frozenset[str] = frozenset()):
        """`skip` turns single fixes off, so evaluate.py can measure what each one is worth."""
        self.spark, self.raw, self.root, self.skip = spark, Path(raw), Path(root), skip

    def path(self, name: str) -> str:
        return str((self.root / name.replace(".", "/")).absolute())

    def exists(self, name: str) -> bool:
        return DeltaTable.isDeltaTable(self.spark, self.path(name))

    def read(self, name: str) -> DataFrame:
        return self.spark.read.format("delta").load(self.path(name))

    def _write_days(self, df: DataFrame, name: str, col: str, days: list[str] | None) -> None:
        """Replace whole days, so running a day twice gives the same table."""
        w = df.write.format("delta").mode("overwrite").partitionBy(col)
        if days is not None and self.exists(name):
            w = w.option("replaceWhere", f"{col} in ({', '.join(repr(d) for d in days)})")
        w.save(self.path(name))

    # bronze ---------------------------------------------------------------------------------------------------------
    def bronze(self, days: list[str]) -> None:
        paths = [str(self.raw / "landing" / f"received_date={d}") for d in days if (self.raw / "landing" / f"received_date={d}").exists()]
        rows = (self.spark.read.option("basePath", str(self.raw / "landing")).text(paths)
                .withColumn("received_date", F.col("received_date").cast("string"))
                .withColumn("e", F.from_json("value", SCHEMA)))
        ok = F.col("e.event_id").isNotNull() & F.col("e.received_ts").isNotNull() & F.col("e.props").isNotNull()
        self._write_days(rows.where(ok).select("e.*", "received_date"), "bronze.events", "received_date", days)
        self._write_days(rows.where(~ok | ok.isNull()).select("value", "received_date"), "bronze.quarantine", "received_date", days)

    # silver ---------------------------------------------------------------------------------------------------------
    def silver(self, days: list[str]) -> list[str]:
        """Clean the new rows, merge them in, and return the event days that received rows."""
        p = F.col("props")
        v2 = (lambda c: F.lit(None)) if "schema" in self.skip else (lambda c: c)
        skew = F.lit(0) if "clock" in self.skip else F.col("received_ts") - F.col("sent_ts")
        new = (self.read("bronze.events").where(F.col("received_date").isin(days))
               # the client clock can be hours off, but its gap to the server clock at upload tells us by how much
               .withColumn("event_ts", F.col("client_ts") + skew)
               .select("event_id", "event_name", "device_id", "user_id", "surface", "event_ts", "received_ts",
                       F.coalesce(p["suggestion_id"], p["run_id"], v2(p["item"]["id"])).alias("item_id"),
                       F.coalesce(p["label"], v2(p["item"]["label"])).alias("label"),
                       F.coalesce(p["latency_ms"], v2(p["latency_s"] * 1000)).alias("latency_ms"), p["status"].alias("status"),
                       F.coalesce(p["tokens_in"], v2(p["usage"]["input_tokens"])).alias("tokens_in"),
                       F.coalesce(p["tokens_out"], v2(p["usage"]["output_tokens"])).alias("tokens_out"))
               .withColumn("event_date", F.date_format(F.timestamp_millis("event_ts"), "yyyy-MM-dd"))
               .withColumn("rn", F.expr("row_number() over (partition by event_id order by received_ts)"))
               .where("true" if "dedupe" in self.skip else "rn = 1").drop("rn"))
        if "late" in self.skip:
            new = new.where(F.col("event_date") == F.date_format(F.timestamp_millis("received_ts"), "yyyy-MM-dd"))
        new = new.persist()
        touched = {r[0] for r in new.select("event_date").distinct().collect()}
        if not self.exists("silver.events"):
            new.write.format("delta").partitionBy("event_date").save(self.path("silver.events"))
        else:
            # a retry can land days after the original, but keeps the same event day, so the merge only reads those days
            dates = ", ".join(repr(d) for d in sorted(touched))
            (DeltaTable.forPath(self.spark, self.path("silver.events")).alias("t")
             .merge(new.alias("s"), f"t.event_date in ({dates}) and t.event_date = s.event_date and t.event_id = s.event_id")
             .whenNotMatchedInsertAll().execute())
        links = new.where("user_id is not null").groupBy("device_id").agg(F.min_by("user_id", "event_ts").alias("user_id"))
        if not self.exists("silver.identity"):
            links.write.format("delta").save(self.path("silver.identity"))
        else:
            links.join(self.read("silver.identity"), "device_id", "left_anti").write.format("delta").mode("append").save(self.path("silver.identity"))
        new.unpersist()
        return sorted(touched)

    # gold -----------------------------------------------------------------------------------------------------------
    def _people(self, days: list[str] | None) -> DataFrame:
        """Silver events with a person attached, without scripted clients and staff accounts."""
        e = self.read("silver.events")
        if days is not None:
            e = e.where(F.col("event_date").isin(days))
        users = self.spark.read.parquet(str(self.raw / "users.parquet"))
        ident = self.read("silver.identity").join(users, "user_id", "left")
        if "identity" in self.skip:
            return self._drop_robots(e).join(users, "user_id", "left").withColumn("person_id", F.coalesce("user_id", "device_id")).where(
                ~F.coalesce("is_internal", F.lit(False)))
        return (self._drop_robots(e).drop("user_id")
                .join(ident, "device_id", "left").withColumn("person_id", F.coalesce("user_id", "device_id"))
                .where(~F.coalesce("is_internal", F.lit(False))))

    def _drop_robots(self, e: DataFrame) -> DataFrame:
        if "bots" in self.skip:
            return e
        robots = e.groupBy("device_id", "event_date").count().where(F.col("count") > BOT_PER_DAY).select("device_id", "event_date")
        return e.join(F.broadcast(robots), ["device_id", "event_date"], "left_anti")

    def gold_daily(self, days: list[str] | None) -> None:
        """Day-grain tables. With `days`, only those days are rebuilt."""
        if days is not None:  # acceptance or undo can fall just after midnight, so the day before is affected as well
            step = lambda d, n: str(dt.date.fromisoformat(d) + dt.timedelta(n))
            days = sorted(set(days) | {step(d, -1) for d in days})
            scope = sorted(set(days) | {step(d, 1) for d in days})
            keep = F.col("event_date").isin(days)
        else:
            scope, keep = None, F.lit(True)
        e = self._people(scope).persist()
        by = lambda name: e.where(F.col("event_name") == name)
        acc = by("suggestion_accepted").select("item_id", F.col("event_ts").alias("accepted_ts"))
        und = by("suggestion_undone").select("item_id", F.col("event_ts").alias("undone_ts"))
        fact = (by("suggestion_shown").where(keep)
                .select("item_id", "person_id", "account_id", "surface", F.col("label").alias("capability"), "latency_ms",
                        F.col("event_ts").alias("shown_ts"), "event_date")
                .join(acc, "item_id", "left").join(und, "item_id", "left")
                .withColumn("accepted", F.col("accepted_ts").isNotNull())
                .withColumn("kept", F.expr(f"accepted and not coalesce(undone_ts - accepted_ts <= {KEEP_MS}, false)"))
                .drop("accepted_ts", "undone_ts"))
        self._write_days(fact, "gold.fact_suggestion", "event_date", days)
        fin = by("agent_run_finished").select("item_id", "status", "tokens_in", "tokens_out", F.col("latency_ms").alias("duration_ms"))
        runs = (by("agent_run_started").where(keep).select("item_id", "person_id", "account_id", F.col("label").alias("agent"), "event_date")
                .join(fin, "item_id", "left").withColumn("status", F.coalesce("status", F.lit("never_finished")))
                .withColumn("cost_usd", F.coalesce(F.col("tokens_in") * PRICE_IN + F.col("tokens_out") * PRICE_OUT, F.lit(0.0))))
        self._write_days(runs, "gold.fact_agent_run", "event_date", days)
        pd_ = (e.where(keep).groupBy("event_date", "person_id").agg(F.first("account_id", True).alias("account_id"),
               F.min("event_ts").alias("first_ts"), F.count("*").alias("events")))
        self._write_days(pd_, "gold.person_day", "event_date", days)
        e.unpersist()

    def rename_devices(self) -> None:
        """Give a device's anonymous past to its owner once somebody signs in on it.

        A first sign-in can reach back weeks, so rebuilding whole days would rebuild nearly everything. This changes only the rows of
        those devices. It looks for gold rows still under a device id that now has an owner, so a run that stopped halfway heals itself.
        """
        users = self.spark.read.parquet(str(self.raw / "users.parquet")).select("user_id", "account_id", "is_internal")
        owner = (self.read("silver.identity").join(users, "user_id", "left").withColumn("is_internal", F.coalesce("is_internal", F.lit(False))))
        pdays = self.read("gold.person_day")
        moved = (pdays.drop("account_id").withColumnRenamed("person_id", "device_id").join(owner, "device_id")).persist()
        if moved.isEmpty():
            moved.unpersist()
            return
        todo = moved.select("device_id", "user_id", "account_id", "is_internal").distinct()
        for name in ("fact_suggestion", "fact_agent_run"):
            (DeltaTable.forPath(self.spark, self.path(f"gold.{name}")).alias("t").merge(F.broadcast(todo).alias("s"), "t.person_id = s.device_id")
             .whenMatchedDelete("s.is_internal")
             .whenMatchedUpdate(set={"person_id": "s.user_id", "account_id": "s.account_id"}).execute())
        # person_day has one row per person and day, so the device's row is removed and added to the owner's row in one atomic merge
        add = (moved.where("not is_internal").groupBy("event_date", F.col("user_id").alias("person_id"))
               .agg(F.first("account_id").alias("account_id"), F.min("first_ts").alias("first_ts"), F.sum("events").alias("events")).withColumn("gone", F.lit(False)))
        gone = moved.select("event_date", F.col("device_id").alias("person_id"), F.lit(None).cast("string").alias("account_id"), "first_ts", "events",
                            F.lit(True).alias("gone"))
        (DeltaTable.forPath(self.spark, self.path("gold.person_day")).alias("t")
         .merge(add.unionByName(gone).alias("s"), "t.event_date = s.event_date and t.person_id = s.person_id")
         .whenMatchedDelete("s.gone")
         .whenMatchedUpdate(set={"events": "t.events + s.events", "first_ts": "least(t.first_ts, s.first_ts)", "account_id": "s.account_id"})
         .whenNotMatchedInsert(condition="not s.gone", values={c: f"s.{c}" for c in pdays.columns}).execute())
        moved.unpersist()

    def gold_summary(self) -> None:
        """Small tables rebuilt in full from the day-grain tables."""
        for n in DAILY:
            self.read(f"gold.{n}").createOrReplaceTempView(n)
        q = {
            "daily_usage": """select d.event_date, d.active_people, s.shown, s.accepted, s.kept, s.kept / s.shown kept_rate from
                (select event_date, count(*) active_people from person_day group by 1) d left join
                (select event_date, count(*) shown, count_if(accepted) accepted, count_if(kept) kept from fact_suggestion group by 1) s using (event_date)""",
            "daily_agent": """select event_date, agent, count(*) runs, count_if(status='ok') succeeded, sum(cost_usd) cost_usd,
                sum(cost_usd) / nullif(count_if(status='ok'), 0) cost_per_success, percentile(duration_ms, 0.95) p95_ms from fact_agent_run group by 1, 2""",
            "person_activation": f"""with f as (select person_id, max(account_id) account_id, min(first_ts) first_ts from person_day group by 1)
                select f.person_id, f.account_id, f.first_ts,
                count_if(s.kept and s.shown_ts < f.first_ts + {ACTIVATION_DAYS} * 86400000) >= {ACTIVATION_KEPT} activated
                from f left join fact_suggestion s using (person_id) group by 1, 2, 3""",
            "weekly_retention": """with a as (select distinct person_id, date_trunc('week', cast(event_date as date)) w from person_day),
                f as (select person_id, min(w) cohort_week from a group by 1)
                select cast(cohort_week as date) cohort_week, cast(datediff(w, cohort_week) / 7 as int) week_n, count(*) people
                from f join a using (person_id) group by 1, 2""",
            "capability_usefulness": """select capability, surface, count(*) shown, avg(int(accepted)) accept_rate, avg(int(kept)) kept_rate,
                percentile(latency_ms, 0.95) p95_latency_ms from fact_suggestion group by 1, 2""",
        }
        for name, sql in q.items():
            self.spark.sql(sql).coalesce(1).write.format("delta").mode("overwrite").save(self.path(f"gold.{name}"))

    # runs -----------------------------------------------------------------------------------------------------------
    def landed(self) -> list[str]:
        return sorted(p.name.split("=")[1] for p in (self.raw / "landing").iterdir() if p.name.startswith("received_date="))

    def run_day(self, day: str) -> list[str]:
        """One scheduled run: load a received day and update only what it changed."""
        self.bronze([day])
        touched = self.silver([day])
        self.rename_devices()
        self.gold_daily(touched)
        self.gold_summary()
        return touched

    def run_full(self, days: list[str] | None = None) -> None:
        days = days or self.landed()
        self.bronze(days)
        self.silver(days)
        self.gold_daily(None)
        self.gold_summary()


if __name__ == "__main__":
    from .checks import run_checks
    from .spark import session
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--root", default="data/lake")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--day", help="received day to load, YYYY-MM-DD")
    g.add_argument("--full", action="store_true")
    a = p.parse_args()
    lake = Lakehouse(session(), a.raw, a.root)
    print("rebuilt event days:", lake.run_day(a.day)) if a.day else lake.run_full()
    run_checks(lake)
