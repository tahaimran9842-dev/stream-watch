"""Replay NAB series as a stream of JSON events, one batch per tick.

Writes files into a folder by default, or sends to Kafka with --kafka.
"""
import argparse
import json
import os
import time
from pathlib import Path

from streamwatch.data import load_series

DEFAULT = ["realKnownCause/nyc_taxi.csv",
           "realKnownCause/machine_temperature_system_failure.csv",
           "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"]


def batches(root, names, size):
    frames = {n: load_series(root, n) for n in names}
    for start in range(0, max(map(len, frames.values())), size):
        yield [{"series": n, "ts": ts.isoformat(), "value": float(v)}
               for n, df in frames.items()
               for ts, v in df.iloc[start:start + size].itertuples(index=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/NAB")
    ap.add_argument("--series", nargs="+", default=DEFAULT)
    ap.add_argument("--batch", type=int, default=250, help="points per series per tick")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between ticks")
    ap.add_argument("--out", default="run/events")
    ap.add_argument("--kafka", metavar="HOST:PORT")
    ap.add_argument("--topic", default="readings")
    args = ap.parse_args()

    if args.kafka:
        from kafka import KafkaProducer
        producer = KafkaProducer(bootstrap_servers=args.kafka,
                                 key_serializer=str.encode,
                                 value_serializer=lambda e: json.dumps(e).encode())
    else:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)

    for i, events in enumerate(batches(args.data, args.series, args.batch)):
        if args.kafka:
            for e in events:  # keyed by series, so order holds within one
                producer.send(args.topic, key=e["series"], value=e)
            producer.flush()
        else:
            # Write then rename, so Spark never sees half a file.
            tmp = out / f".{i:06d}.tmp"
            tmp.write_text("\n".join(map(json.dumps, events)) + "\n")
            os.replace(tmp, out / f"{i:06d}.json")
        print(f"tick {i}: {len(events)} events", flush=True)
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
