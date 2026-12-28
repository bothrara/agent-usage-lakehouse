import pytest

from lakehouse.pipeline import Lakehouse
from lakehouse.simulate import write
from lakehouse.spark import session


@pytest.fixture(scope="session")
def spark():
    return session("2")


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    write(out, users=300, days=21, seed=3)
    return out


@pytest.fixture(scope="session")
def full(spark, raw, tmp_path_factory):
    lake = Lakehouse(spark, raw, tmp_path_factory.mktemp("full"))
    lake.run_full()
    return lake
