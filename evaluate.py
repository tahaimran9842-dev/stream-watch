"""Event-level evaluation.

An alert inside a labelled window finds that event once, however many alerts
follow. Alerts outside every window are false alarms. After any alert the
detector stays quiet for COOLDOWN, as a pager would.
"""
import numpy as np
import pandas as pd

COOLDOWN = pd.Timedelta(hours=6)
PROBATION = 0.15  # NAB's convention: the start of each file is not scored


def run(detector, df):
    return np.array([detector.update(ts, x)
                     for ts, x in zip(df["timestamp"], df["value"])])


def alerts(times, scores, threshold, cooldown=COOLDOWN):
    out, quiet_until = [], None
    for i in np.flatnonzero(scores >= threshold):
        if quiet_until is None or times[i] >= quiet_until:
            out.append(times[i])
            quiet_until = times[i] + cooldown
    return out


def count(times, scores, windows, threshold):
    """Return (events found, events present, false alarms)."""
    start = int(PROBATION * len(times))
    times, scores = times[start:], scores[start:]
    windows = [(a, b) for a, b in windows if b >= times[0]]
    fired = alerts(times, scores, threshold)
    found = sum(any(a <= t <= b for t in fired) for a, b in windows)
    false = sum(not any(a <= t <= b for a, b in windows) for t in fired)
    return found, len(windows), false


def summarise(counts):
    """counts: array of (found, present, false), one row per series."""
    found, present, false = np.asarray(counts, float).sum(axis=0)
    precision = found / (found + false) if found + false else 0.0
    recall = found / present if present else 0.0
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "found": int(found), "false": int(false)}


def held_out_counts(table):
    """Leave-one-series-out threshold choice.

    table has shape (series, thresholds, 3). For each series the threshold is
    the one with the best F1 on all the others. Returns the resulting counts
    and the index of the threshold picked each time.
    """
    total = table.sum(axis=0)
    counts, picks = [], []
    for i in range(len(table)):
        found, present, false = (total - table[i]).T.astype(float)
        f1 = 2 * found / np.maximum(present + found + false, 1)
        k = int(np.argmax(f1))
        picks.append(k)
        counts.append(table[i, k])
    return np.array(counts), picks


def bootstrap_f1(counts, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(counts), size=(n, len(counts)))
    f1 = [summarise(counts[r])["f1"] for r in rows]
    return np.percentile(f1, [2.5, 97.5])
