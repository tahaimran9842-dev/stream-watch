"""Live view of the Spark job's output: streamlit run dashboard.py"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from streamwatch.evaluate import alerts

SCORES = Path("run/scores")
THRESHOLDS = json.loads(Path("results/thresholds.json").read_text())

st.set_page_config(page_title="streamwatch", layout="wide")
st.title("streamwatch")
detector = st.sidebar.selectbox("Detector the job is running", list(THRESHOLDS),
                                index=list(THRESHOLDS).index("cusum+cal"))
threshold = st.sidebar.number_input("Alert threshold", value=THRESHOLDS[detector],
                                    min_value=0.0, key=f"threshold-{detector}")


@st.fragment(run_every=2)
def view():
    files = [f for f in SCORES.glob("*.parquet") if f.stat().st_size]
    if not files:
        st.info("Nothing scored yet. Start the Spark job and scripts/replay.py.")
        return
    df = pd.concat(map(pd.read_parquet, files)).sort_values("ts")
    for name, part in df.groupby("series"):
        fired = alerts(list(part["ts"]), part["score"].to_numpy(), threshold)
        st.subheader(name)
        st.caption(f"{len(part):,} points, {len(fired)} alerts, last {part['ts'].iloc[-1]}")
        fig, ax = plt.subplots(figsize=(12, 2.4))
        ax.plot(part["ts"], part["value"], lw=0.7, color="#3b4a5a")
        ax.plot(fired, part.set_index("ts")["value"].loc[fired], "v", color="#c8372d")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)


view()
