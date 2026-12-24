"""Loading the Numenta Anomaly Benchmark (NAB) files."""
import json
from pathlib import Path

import pandas as pd

GROUPS = ["realAWSCloudwatch", "realAdExchange", "realKnownCause",
          "realTraffic", "realTweets"]


def list_series(root):
    root = Path(root)
    return [f"{g}/{p.name}" for g in GROUPS
            for p in sorted((root / "data" / g).glob("*.csv"))]


def load_series(root, name):
    df = pd.read_csv(Path(root) / "data" / name, parse_dates=["timestamp"])
    # A few files contain repeated or out-of-order timestamps.
    return (df.drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))


def load_windows(root):
    raw = json.loads((Path(root) / "labels" / "combined_windows.json").read_text())
    return {k: [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in v]
            for k, v in raw.items()}
