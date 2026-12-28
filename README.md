# agent-usage-lakehouse

A Spark and Delta Lake pipeline that turns raw usage events from an AI writing assistant into numbers a product team can trust:
active people, activation, retention, which suggestions people keep, and what each agent run costs.

Client event logs are messy. Apps retry uploads, laptops sync days late, device clocks are wrong, people use a product before
they sign in, and a new release renames a field without telling anyone. This repository simulates those faults, repairs them,
and measures how wrong each metric would be without each repair.

## Results

30,000 simulated users, 56 days, 3.17 million real events that arrive as 3.30 million raw rows. The simulator keeps the correct answers, so
every number below is the error against the truth. For daily metrics it is the sum of the daily differences divided by the true total.

| | Active people | Suggestions shown | Suggestions kept | Agent cost | Activation | Week 1 retention |
|---|---|---|---|---|---|---|
| **Full pipeline** | 0.0% | 0.1% | 0.1% | 0.2% | 0.0% | 0.0% |
| Without removing duplicates | 0.0% | 6.0% | 8.2% | 7.9% | 1.3% | 0.0% |
| Without late uploads | 0.0% | 2.3% | 4.4% | 4.6% | 1.2% | 0.0% |
| Without clock correction | 0.8% | 0.6% | 0.7% | 0.9% | 0.0% | 0.1% |
| Without handling the renamed field | 0.0% | 0.1% | 54.3% | 54.2% | 39.2% | 0.0% |
| Without joining anonymous use to its owner | 22.5% | 0.1% | 0.1% | 0.2% | 47.3% | 47.8% |
| Without removing scripted clients | 0.1% | 3.9% | 0.1% | 0.2% | 0.3% | 0.2% |
| No repairs at all | 19.4% | 3.2% | 55.1% | 55.2% | 68.7% | 47.4% |

The most expensive fault is the quiet one. A renamed field raises no error, but without the fix more than half of the kept suggestions
disappear from the report.

**Incremental runs.** Loading one new day took 30.7 seconds (median of 7 days) against 60.6 seconds for a full rebuild, on a laptop, and the
fact tables are exactly equal to a full rebuild, row by row.

## How it works

```mermaid
flowchart LR
  L[landing files by received day] --> B[bronze.events]
  L --> Q[bronze.quarantine]
  B --> S[silver.events: one row per event, corrected time]
  B --> I[silver.identity: device to person]
  S --> F[gold facts by event day]
  I --> F
  F --> G[usage, agents, activation, retention, usefulness]
  G --> C{7 checks}
```

* **Duplicates**: a retry keeps its event id, so `MERGE` inserts each id once, even if the copy arrives days later.
* **Late uploads**: a run rebuilds the event days that received rows, not only the day it runs for.
* **Wrong clocks**: each upload carries the device's send time and the server's receive time. The gap corrects every event in it.
* **Renamed fields**: both schema versions are read into the same column. A check stops the run if an event has no item id.
* **Anonymous use**: when someone first signs in, that device's earlier activity moves to them. My first version rebuilt every day the device
  had touched, which was 47 to 52 of 56 days on the runs I measured. `rename_devices` now merges only the affected rows, and 6 or 7 days are rebuilt.
* **Scripted clients and staff** are left out of the gold tables.
* **Definitions**: `metrics.yml` says what each column means. A test fails if a gold column is missing from it.

## Run it

Needs Python 3.11+ and Java 17 or newer.

```bash
pip install -e ".[dev]"
pytest -q
python -m lakehouse.simulate --help
python -m lakehouse.pipeline --raw data/raw --full
python -m lakehouse.pipeline --raw data/raw --day 2026-11-01
python -m lakehouse.evaluate --part accuracy
```

`dags/assistant_usage.py` is the Airflow DAG for the daily run: it waits for the day's files, loads them, and runs the checks.

## Limits

* The data is simulated. I chose the faults and how often they happen, so the table shows what each repair is worth here, not at any real company.
* It ran on one laptop with local Spark. I have not tested it on a cluster or on Databricks.
* The small summary tables are rebuilt in full on each run. That is cheap here and would need work at a much larger size.
* A user who shares a device with someone else gets that device's anonymous history if they signed in first.

Built with Claude Code.
