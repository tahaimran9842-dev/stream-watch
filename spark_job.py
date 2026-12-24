"""Score a live stream with Spark Structured Streaming.

Each series has its own detector, kept as pickled bytes in Spark's state
store. With a checkpoint folder the job can be stopped and restarted without
the detectors losing what they have learned.
"""
import argparse
import pickle

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming.state import GroupStateTimeout

from streamwatch.detectors import DETECTORS

EVENT = "series string, ts timestamp, value double"
SCORED = "series string, ts timestamp, value double, score double"
STATE = "model binary, last_ts timestamp"


def make_scorer(detector):
    def score(key, chunks, state):
        if state.exists:
            blob, last = state.get
            model = pickle.loads(bytes(blob))
        else:
            model, last = DETECTORS[detector](), None

        batch = pd.concat(list(chunks)).drop_duplicates("ts").sort_values("ts")
        # The detectors need time order, so late or repeated points are dropped.
        if last is not None:
            batch = batch[batch["ts"] > pd.Timestamp(last)]
        if batch.empty:
            return
        batch["score"] = [float(model.update(t, v))
                          for t, v in zip(batch["ts"], batch["value"])]
        state.update((pickle.dumps(model), batch["ts"].iloc[-1].to_pydatetime()))
        yield batch[["series", "ts", "value", "score"]]
    return score


def make_session(app="streamwatch"):
    return (SparkSession.builder.appName(app).master("local[2]")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def read_events(spark, folder=None, kafka=None, topic="readings"):
    if kafka:
        raw = (spark.readStream.format("kafka")
               .option("kafka.bootstrap.servers", kafka)
               .option("subscribe", topic)
               .option("startingOffsets", "earliest").load())
        return (raw.select(F.from_json(F.col("value").cast("string"), EVENT).alias("e"))
                   .select("e.*"))
    return (spark.readStream.schema(EVENT)
            .option("maxFilesPerTrigger", 1).json(folder))


def start(events, out, checkpoint, detector, once=False):
    scored = events.groupBy("series").applyInPandasWithState(
        make_scorer(detector), SCORED, STATE, "append", GroupStateTimeout.NoTimeout)
    writer = (scored.writeStream.format("parquet").outputMode("append")
              .option("path", out).option("checkpointLocation", checkpoint))
    writer = (writer.trigger(availableNow=True) if once
              else writer.trigger(processingTime="1 second"))
    return writer.start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="run/events")
    ap.add_argument("--kafka", metavar="HOST:PORT")
    ap.add_argument("--topic", default="readings")
    ap.add_argument("--out", default="run/scores")
    ap.add_argument("--checkpoint", default="run/checkpoint")
    ap.add_argument("--detector", default="cusum+cal", choices=list(DETECTORS))
    ap.add_argument("--once", action="store_true", help="process what is there, then stop")
    args = ap.parse_args()

    spark = make_session()
    spark.sparkContext.setLogLevel("WARN")
    events = read_events(spark, args.events, args.kafka, args.topic)
    start(events, args.out, args.checkpoint, args.detector, args.once).awaitTermination()


if __name__ == "__main__":
    main()
