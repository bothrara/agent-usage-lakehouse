"""Daily run: load yesterday's received events and update only the event days they changed.

A late or retried run is safe: a day is replaced, never added twice.
"""
import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

HOME = os.environ.get("LAKEHOUSE_HOME", "/opt/agent-usage-lakehouse")
PYTHON = os.environ.get("LAKEHOUSE_PYTHON", "python")
RAW, ROOT = os.environ.get("LAKEHOUSE_RAW", "data/raw"), os.environ.get("LAKEHOUSE_ROOT", "data/lake")

with DAG(
    dag_id="assistant_usage",
    schedule="0 2 * * *",
    start_date=datetime(2026, 9, 7),
    catchup=False,
    max_active_runs=1,  # days merge into the same tables, so they run in order
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
) as dag:
    landed = BashOperator(task_id="wait_for_files", bash_command=f"test -d '{HOME}/{RAW}/landing/received_date={{{{ ds }}}}'")
    load = BashOperator(task_id="load_and_check", cwd=HOME,
                        bash_command=f"'{PYTHON}' -m lakehouse.pipeline --raw {RAW} --root {ROOT} --day {{{{ ds }}}}")
    landed >> load
