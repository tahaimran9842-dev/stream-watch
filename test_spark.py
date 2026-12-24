"""The streaming job must give the same scores as the offline benchmark."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("needs Java", allow_module_level=True)

from streamwatch.detectors import DETECTORS
from streamwatch.evaluate import run
from streamwatch.spark_job import make_session, read_events, start
from test_detectors import series

pytestmark = pytest.mark.spark


@pytest.mark.parametrize("name", ["rolling_z", "half_space_trees+cal"])
def test_stream_matches_offline_across_a_restart(tmp_path, name):
    data = {"a": series(seed=1), "b": series(seed=2)}
    events = tmp_path / "events"
    events.mkdir()

    def write(i, lo, hi):
        rows = [json.dumps({"series": k, "ts": t.isoformat(), "value": v})
                for k, df in data.items()
                for t, v in df.iloc[lo:hi].itertuples(index=False)]
        (events / f"{i}.json").write_text("\n".join(rows[::-1]) + "\n")

    spark = make_session("test")
    out, ckpt = str(tmp_path / "out"), str(tmp_path / "ckpt")

    def go():
        start(read_events(spark, str(events)), out, ckpt, name, once=True).awaitTermination()

    write(0, 0, 700)
    go()
    write(1, 650, 1500)  # overlaps the first file: repeats must be ignored
    go()                 # a new query, resuming from the checkpoint

    got = pd.read_parquet(out)
    for key, df in data.items():
        part = got[got["series"] == key].sort_values("ts")
        assert len(part) == len(df)
        np.testing.assert_allclose(part["score"], run(DETECTORS[name](), df))
