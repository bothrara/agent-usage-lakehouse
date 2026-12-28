from pathlib import Path

import yaml


def test_every_gold_column_is_defined(full):
    doc = yaml.safe_load((Path(__file__).parent.parent / "metrics.yml").read_text())
    for table, cols in doc.items():
        assert set(full.read(table).columns) == set(cols) - {"grain"}, table
