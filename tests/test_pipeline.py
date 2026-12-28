"""Small end to end runs. The simulator is the oracle: it knows the correct numbers."""
import json

import pytest

from lakehouse.checks import CheckFailed, run_checks
from lakehouse.evaluate import errors, same_gold
from lakehouse.pipeline import Lakehouse


def test_metrics_match_what_really_happened(full):
    for metric, err in errors(full).items():
        # with only 300 people, a few staff devices that never sign in are enough to move a number by 2 to 3%
        assert err < 0.05, metric


def test_checks_pass_on_good_data(full):
    assert run_checks(full)["silver.events: duplicate event_id"] == 0


def test_running_days_one_at_a_time_equals_a_full_rebuild(spark, raw, full, tmp_path):
    inc = Lakehouse(spark, raw, tmp_path / "inc")
    days = inc.landed()
    inc.run_full(days[:-3])
    for d in days[-3:]:
        inc.run_day(d)
    assert same_gold(inc, full)
    before = inc.read("gold.fact_suggestion").count()
    inc.run_day(days[-2])  # a retried run must not change anything
    assert inc.read("gold.fact_suggestion").count() == before and same_gold(inc, full)


@pytest.mark.parametrize("fix,rule", [("dedupe", "duplicate event_id"), ("schema", "without an id")])
def test_checks_stop_a_broken_pipeline(spark, raw, tmp_path, fix, rule):
    lake = Lakehouse(spark, raw, tmp_path / fix, frozenset([fix]))
    lake.run_full()
    with pytest.raises(CheckFailed, match=rule):
        run_checks(lake)


def test_unreadable_rows_are_kept_aside(full):
    q = full.read("bronze.quarantine").toPandas()
    assert len(q) and all(_broken(v) for v in q.value)


def _broken(line):
    try:
        json.loads(line)
        return False
    except ValueError:
        return True
