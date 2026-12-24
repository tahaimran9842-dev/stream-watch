# streamwatch

Online anomaly detection for time series. Detectors are written from scratch in NumPy, compared on 47 real labelled series, and run live on Spark Structured Streaming with the same code.

![F1 by detector](results/f1.png)

## What the benchmark shows

321,157 points and 101 labelled events from the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (server metrics, ad prices, road traffic, tweet counts and others).

| Detector | Precision | Recall | F1 | 95% interval |
|---|---|---|---|---|
| random scores | 0.05 | 0.37 | 0.09 | 0.07–0.11 |
| rolling z-score | 0.28 | 0.33 | 0.30 | 0.23–0.38 |
| hour-of-day median | 0.03 | 0.13 | 0.05 | 0.03–0.13 |
| CUSUM | 0.06 | 0.15 | 0.09 | 0.05–0.19 |
| half-space trees | 0.24 | 0.37 | 0.29 | 0.22–0.38 |
| rolling z-score, calibrated | 0.22 | 0.48 | 0.31 | 0.25–0.37 |
| hour-of-day median, calibrated | 0.21 | 0.50 | 0.29 | 0.24–0.36 |
| **CUSUM, calibrated** | **0.52** | **0.31** | **0.39** | 0.29–0.49 |
| half-space trees, calibrated | 0.23 | 0.39 | 0.29 | 0.22–0.37 |

- **Random alerts catch 37% of events.** The labelled windows are wide, so recall means little without a random baseline.
- **Calibration matters more than the model for two detectors.** Raw scores differ in scale between series, so one shared threshold fails. Dividing each score by the 99th percentile of that series' own past scores takes CUSUM from 0.09 to 0.39 and the hour-of-day median from 0.05 to 0.29. It does nothing for the other two.
- **Half-space trees do not beat a rolling z-score here**, and run several times slower.
- **CUSUM's lead is not conclusive.** Its interval overlaps the others, and it is the best of eight variants, which flatters it.

It also misses some obvious failures. Here it catches a server problem:

![Detected](results/hit.png)

Here it raises nothing at all on a machine that breaks down. That series swings a lot even when healthy, which probably pushes its calibration level too high (not checked):

![Missed](results/miss.png)

## How it is scored

- An alert inside a labelled window finds that event once. Any alert outside is a false alarm. After an alert the detector is silent for 6 hours.
- The first 15% of each series is not scored.
- The threshold for each series is chosen on the other 46, never on itself.
- Intervals come from resampling whole series.

These numbers are not comparable with NAB's official leaderboard, which uses a different scoring formula.

## Run it

Needs Python 3.10+, and Java 17+ for Spark.

```bash
pip install -e ".[spark,dashboard,dev]"
python scripts/get_data.py
python scripts/benchmark.py     # rewrites results/
pytest
```

Live, in three terminals:

```bash
python -m streamwatch.spark_job
python scripts/replay.py
streamlit run dashboard.py
```

Delete `run/` before replaying from the start or changing detector.

**Kafka (not yet tested against a broker):** run `docker compose up -d` and `pip install -e ".[kafka]"`, then add `--kafka localhost:9092` to `replay.py`. Start the job with the connector that matches your Spark version:

```bash
spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.13:<spark version> \
  streamwatch/spark_job.py --kafka localhost:9092
```

## How it fits together

```
replay.py -> JSON files or Kafka -> Spark, one detector per series -> Parquet -> dashboard
```

| File | Contents |
|---|---|
| `streamwatch/detectors.py` | the detectors, each with a single `update(ts, x)` method |
| `streamwatch/evaluate.py` | event scoring, held-out thresholds, intervals |
| `streamwatch/spark_job.py` | the streaming job |
| `scripts/benchmark.py` | everything in `results/` |

Detector state is pickled into Spark's state store, so a stopped job resumes where it left off. Tests check that future data cannot change past scores, and that Spark gives the same scores as the offline benchmark across a restart. Points that arrive after a later one has been scored are dropped, because the detectors need time order.

## Limits

- Each detector sees one series at a time, so a fault spread over several is invisible.
- Window sizes were set by hand and not tuned.
- The calibration idea was tried after seeing the first results on this same data, so it needs checking on a different dataset.

## Data

NAB is fetched by the script and not included here. See its repository for licence terms.
