"""Score every detector on every real NAB series and write results/."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from streamwatch.data import list_series, load_series, load_windows
from streamwatch.detectors import DETECTORS
from streamwatch.evaluate import (alerts, bootstrap_f1, count,
                                  held_out_counts, run, summarise)


def score_one(job):
    root, det, name = job
    df = load_series(root, name)
    t0 = time.perf_counter()
    scores = run(DETECTORS[det](), df)
    return det, name, scores, time.perf_counter() - t0


def plot_example(root, windows, scores, threshold, det, name, path):
    df = load_series(root, name)
    times = list(df["timestamp"])
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(df["timestamp"], df["value"], lw=0.7, color="#3b4a5a")
    for i, (a, b) in enumerate(windows[name]):
        ax.axvspan(a, b, color="#f2b134", alpha=0.35, lw=0,
                   label="labelled window" if i == 0 else None)
    fired = alerts(times, scores, threshold)
    values = df.set_index("timestamp")["value"]
    ax.plot(fired, values.loc[fired], "v", color="#c8372d", ms=7, label="alert")
    ax.set_title(f"{name}: {det}", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.01)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/NAB")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    names = list_series(args.data)
    windows = load_windows(args.data)
    jobs = [(args.data, d, n) for d in DETECTORS for n in names]
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(score_one, jobs, chunksize=4))
    scores = {(d, n): s for d, n, s, _ in done}
    seconds = {d: sum(t for dd, _, _, t in done if dd == d) for d in DETECTORS}
    times = {n: list(load_series(args.data, n)["timestamp"]) for n in names}

    rows, per_group, thresholds = [], [], {}
    for det in DETECTORS:
        pooled = np.concatenate([scores[det, n] for n in names])
        grid = np.unique(np.quantile(pooled, 1 - np.geomspace(1e-5, 0.05, 40)))
        table = np.array([[count(times[n], scores[det, n], windows[n], th)
                           for th in grid] for n in names])
        counts, picks = held_out_counts(table)
        lo, hi = bootstrap_f1(counts)
        s = summarise(counts)
        rows.append({"detector": det, **s, "f1_low": lo, "f1_high": hi,
                     "points_per_s": len(pooled) / seconds[det]})
        thresholds[det] = float(np.median(grid[picks]))
        groups = np.array([n.split("/")[0] for n in names])
        for g in dict.fromkeys(groups):
            per_group.append({"group": g, "detector": det,
                              "f1": summarise(counts[groups == g])["f1"]})

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.3f")
    groups = pd.DataFrame(per_group).pivot(index="group", columns="detector",
                                           values="f1")[list(DETECTORS)]
    groups.to_csv(out / "f1_by_group.csv", float_format="%.3f")
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    print(len(names), "series,", len(pooled), "points,",
          int(table[:, 0, 1].sum()), "events")
    print(summary.round(3).to_string(index=False))
    print(groups.round(2).to_string())

    fig, ax = plt.subplots(figsize=(7, 3))
    s = summary.sort_values("f1")
    ax.errorbar(s["f1"], s["detector"], fmt="o", color="#3b4a5a", capsize=3,
                xerr=[s["f1"] - s["f1_low"], s["f1_high"] - s["f1"]])
    ax.set_xlabel("event F1, held-out threshold (95% bootstrap interval)")
    ax.set_xlim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "f1.png", dpi=130)

    for name, file in [
            ("realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv", "hit.png"),
            ("realKnownCause/machine_temperature_system_failure.csv", "miss.png")]:
        det = "cusum+cal"
        plot_example(args.data, windows, scores[det, name], thresholds[det],
                     det, name, out / file)


if __name__ == "__main__":
    main()
