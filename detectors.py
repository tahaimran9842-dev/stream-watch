"""Online detectors.

Every detector has one method, update(ts, x), which returns a score for x
using only earlier points and then learns from x. Higher means stranger.
Objects hold all their own state and can be pickled, which is what lets the
Spark job keep one per series.
"""
from collections import deque
from functools import partial
import math

import numpy as np


class RollingZ:
    """Distance from the rolling mean, in rolling standard deviations."""

    def __init__(self, window=288, min_points=30):
        self.window = window
        self.min_points = min_points
        self.values = deque(maxlen=window)

    def update(self, ts, x):
        score = 0.0
        if len(self.values) >= self.min_points:
            past = np.fromiter(self.values, float)
            sd = past.std()
            score = abs(x - past.mean()) / (sd + _floor(past))
        self.values.append(x)
        return score


class SeasonalMAD:
    """Compare with recent values from the same hour of day.

    Median and MAD are used because one past anomaly would otherwise widen
    the band for every later day.
    """

    def __init__(self, per_hour=120, min_points=12):
        self.min_points = min_points
        self.buckets = [deque(maxlen=per_hour) for _ in range(24)]

    def update(self, ts, x):
        bucket = self.buckets[ts.hour]
        score = 0.0
        if len(bucket) >= self.min_points:
            past = np.fromiter(bucket, float)
            med = np.median(past)
            mad = 1.4826 * np.median(np.abs(past - med))
            score = abs(x - med) / (mad + _floor(past))
        bucket.append(x)
        return score


class Cusum:
    """Two-sided CUSUM on the rolling z-score. Built for level shifts."""

    def __init__(self, window=288, min_points=30, slack=0.75, cap=8.0):
        self.window = window
        self.min_points = min_points
        self.slack = slack
        self.cap = cap  # one spike may add at most this much
        self.values = deque(maxlen=window)
        self.up = self.down = 0.0

    def update(self, ts, x):
        if len(self.values) >= self.min_points:
            past = np.fromiter(self.values, float)
            z = (x - past.mean()) / (past.std() + _floor(past))
            z = max(-self.cap, min(self.cap, z))
            self.up = max(0.0, self.up + z - self.slack)
            self.down = max(0.0, self.down - z - self.slack)
        self.values.append(x)
        return max(self.up, self.down)


class HalfSpaceTrees:
    """Half-Space Trees (Tan, Ting & Liu, IJCAI 2011).

    Random trees split the space without looking at the data. Each node counts
    how many points of the previous window fell into it; a point landing in a
    nearly empty region gets a high score. Input is the last `shingle` values,
    so odd shapes count as well as odd levels.
    """

    def __init__(self, trees=25, depth=8, window=250, shingle=4, seed=7):
        self.trees, self.depth = trees, depth
        self.window, self.shingle = window, shingle
        self.rng = np.random.default_rng(seed)
        self.recent = deque(maxlen=shingle)
        self.warmup = []
        self.lo = self.span = None
        self.seen = 0
        self._row = np.arange(trees)

        nodes = 2 ** (depth + 1) - 1
        self.dim = self.rng.integers(0, shingle, size=(trees, nodes))
        self.cut = np.zeros((trees, nodes))
        self._place_cuts()
        self.ref = np.zeros((trees, nodes))
        self.cur = np.zeros((trees, nodes))

    def _place_cuts(self):
        for t in range(self.trees):
            # Random work range per tree, as in the paper.
            s = self.rng.random(self.shingle)
            half = 2 * np.maximum(s, 1 - s)
            boxes = {0: (s - half, s + half)}
            for node in range(2 ** self.depth - 1):
                lo, hi = boxes.pop(node)
                d = self.dim[t, node]
                mid = (lo[d] + hi[d]) / 2
                self.cut[t, node] = mid
                left_hi, right_lo = hi.copy(), lo.copy()
                left_hi[d] = right_lo[d] = mid
                boxes[2 * node + 1] = (lo, left_hi)
                boxes[2 * node + 2] = (right_lo, hi)

    def _path(self, v):
        node = np.zeros(self.trees, dtype=int)
        path = [node]
        for _ in range(self.depth):
            right = v[self.dim[self._row, node]] >= self.cut[self._row, node]
            node = 2 * node + 1 + right
            path.append(node)
        return path

    def _count(self, path):
        for node in path:
            self.cur[self._row, node] += 1
        self.seen += 1
        if self.seen % self.window == 0:
            self.ref, self.cur = self.cur, np.zeros_like(self.cur)

    def _score(self, path):
        size_limit = 0.1 * self.window
        total = 0.0
        open_ = np.ones(self.trees, dtype=bool)
        for level, node in enumerate(path):
            mass = self.ref[self._row, node]
            stop = open_ & ((mass <= size_limit) | (level == self.depth))
            total += (mass[stop] * 2.0 ** level).sum()
            open_ &= ~stop
        top = self.trees * self.window * 2.0 ** self.depth
        return max(0.0, math.log(top) - math.log(total + 1.0))

    def update(self, ts, x):
        self.recent.append(x)
        if len(self.recent) < self.shingle:
            return 0.0
        v = np.array(self.recent)

        if self.lo is None:
            self.warmup.append(v)
            if len(self.warmup) == self.window:
                past = np.array(self.warmup)
                self.lo = past.min()
                self.span = (past.max() - self.lo) or 1.0
                for row in past:
                    self._count(self._path((row - self.lo) / self.span))
                self.warmup = []
            return 0.0

        path = self._path((v - self.lo) / self.span)
        score = self._score(path)
        self._count(path)
        return score


class RandomScore:
    """Scores that ignore the data. Any useful detector has to beat this."""

    def __init__(self, seed=7):
        self.rng = np.random.default_rng(seed)

    def update(self, ts, x):
        return -math.log10(1.0 - self.rng.random())


class Calibrated:
    """Divide a detector's score by the 99th percentile of its own past scores.

    Raw scores are not comparable between series, so one shared threshold
    favours the noisy ones. After this, 1.0 means "as odd as this series gets
    about once in a hundred points".
    """

    def __init__(self, inner, history=1000, min_points=100, refresh=20):
        self.inner = inner
        self.past = deque(maxlen=history)
        self.min_points = min_points
        self.refresh = refresh  # recompute the percentile every n points
        self.level = None
        self.n = 0

    def update(self, ts, x):
        raw = self.inner.update(ts, x)
        if len(self.past) >= self.min_points and self.n % self.refresh == 0:
            self.level = float(np.quantile(np.fromiter(self.past, float), 0.99))
        self.n += 1
        self.past.append(raw)
        return 0.0 if self.level is None else raw / (self.level + 1e-9)


def _floor(past):
    # Stops flat stretches from dividing by zero.
    return 1e-3 * abs(float(past.mean())) + 1e-9


def _calibrated(name):
    return Calibrated(DETECTORS[name]())


DETECTORS = {
    "random": RandomScore,
    "rolling_z": RollingZ,
    "seasonal_mad": SeasonalMAD,
    "cusum": Cusum,
    "half_space_trees": HalfSpaceTrees,
}
DETECTORS.update({
    f"{name}+cal": partial(_calibrated, name)
    for name in ("rolling_z", "seasonal_mad", "cusum", "half_space_trees")
})
