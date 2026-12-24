import pickle

import numpy as np
import pandas as pd
import pytest

from streamwatch.detectors import DETECTORS, HalfSpaceTrees
from streamwatch.evaluate import run

REAL = [n for n in DETECTORS if n != "random"]


def series(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="5min")
    v = 50 + 10 * np.sin(np.arange(n) * 2 * np.pi / 288) + rng.normal(0, 1, n)
    return pd.DataFrame({"timestamp": t, "value": v})


@pytest.mark.parametrize("name", REAL)
def test_future_cannot_change_past_scores(name):
    df = series()
    changed = df.copy()
    changed.loc[1000:, "value"] += 500
    a, b = run(DETECTORS[name](), df), run(DETECTORS[name](), changed)
    np.testing.assert_array_equal(a[:1000], b[:1000])


@pytest.mark.parametrize("name", REAL)
def test_pickling_midway_changes_nothing(name):
    df = series()
    model = DETECTORS[name]()
    first = run(model, df[:900])
    second = run(pickle.loads(pickle.dumps(model)), df[900:])
    np.testing.assert_array_equal(np.r_[first, second], run(DETECTORS[name](), df))


@pytest.mark.parametrize("name", [n for n in REAL if "cusum" not in n])
def test_large_jump_scores_high(name):
    df = series()
    df.loc[1200:1210, "value"] = 150
    scores = run(DETECTORS[name](), df)
    assert scores[1200:1215].max() > np.quantile(scores[300:1200], 0.99)


@pytest.mark.parametrize("name", ["cusum", "cusum+cal"])
def test_cusum_finds_a_small_lasting_shift(name):
    # Two standard deviations: too small for any single point to stand out.
    df = series()
    df["value"] = np.random.default_rng(3).normal(0, 1, len(df))
    df.loc[1200:, "value"] += 2
    scores = run(DETECTORS[name](), df)
    assert scores[1200:1260].max() > 2 * scores[300:1200].max()


@pytest.mark.parametrize("name", REAL)
def test_constant_series_is_quiet_and_finite(name):
    df = series()
    df["value"] = 3.0
    scores = run(DETECTORS[name](), df)
    assert np.isfinite(scores).all()
    assert scores[600:].max() <= scores[600:].min() + 1.01


def test_tree_counts_add_up():
    m = HalfSpaceTrees(trees=5, depth=4, window=100)
    run(m, series(400))
    inner = 2 ** 4 - 1
    for node in range(inner):
        kids = m.ref[:, 2 * node + 1] + m.ref[:, 2 * node + 2]
        np.testing.assert_array_equal(m.ref[:, node], kids)
    assert (m.ref[:, 0] == 100).all()
