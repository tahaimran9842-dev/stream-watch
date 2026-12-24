import numpy as np
import pandas as pd

from streamwatch.evaluate import alerts, count, held_out_counts, summarise

T = list(pd.date_range("2024-01-01", periods=100, freq="h"))


def test_cooldown_merges_nearby_alerts():
    s = np.zeros(100)
    s[[20, 21, 25, 26]] = 1
    assert alerts(T, s, 1) == [T[20], T[26]]


def test_count_events_and_false_alarms():
    s = np.zeros(100)
    s[[5, 30, 40, 80]] = 1  # 5 is in the probation period
    assert count(T, s, [(T[28], T[42]), (T[60], T[65])], 1) == (1, 2, 1)


def test_threshold_choice_ignores_the_held_out_series():
    # Series 0 would like threshold 0, the other two prefer threshold 1.
    table = np.array([[[1, 1, 0], [0, 1, 0]],
                      [[0, 1, 9], [1, 1, 0]],
                      [[0, 1, 9], [1, 1, 0]]])
    counts, picks = held_out_counts(table)
    assert picks[0] == 1
    assert counts[0].tolist() == [0, 1, 0]


def test_summary():
    s = summarise([[2, 4, 1], [1, 2, 0]])
    assert (s["precision"], s["recall"]) == (0.75, 0.5)
