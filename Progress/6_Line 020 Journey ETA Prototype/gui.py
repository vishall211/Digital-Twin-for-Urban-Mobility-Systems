"""One-click Streamlit demo for the Curitiba Line 020 journey ETA."""

from __future__ import annotations

import sys
from datetime import date, datetime, time
from importlib import reload
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prototype as eta  # noqa: E402
eta = reload(eta)  # Streamlit reruns the page but may keep imported modules in memory.

st.set_page_config(page_title="Line 020 ETA Demo", page_icon="🚌", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1280px;
        padding: 2.5rem 3rem 4rem;
    }
    h1 { margin-bottom: 0.4rem; }
    div[data-testid="stMetric"] {
        min-height: 120px;
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        background: rgba(128, 128, 128, 0.06);
    }
    div[data-testid="stMetricLabel"] { font-size: 1rem; }
    div[data-testid="stMetricValue"] { font-size: 2rem; }
    div[data-testid="stExpander"] { margin: 1.25rem 0; }
    div.stButton > button { min-height: 3.25rem; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Line 020 Journey ETA")
st.caption("Choose your stops and departure, then click **Run demo**.")


@st.cache_data(show_spinner="Loading stops…")
def load_stops() -> pd.DataFrame:
    if not eta.SUBSET_FILE.exists():
        raise FileNotFoundError("The prototype data is missing. Run the setup commands in the README first.")
    subset = pd.read_parquet(
        eta.SUBSET_FILE,
        columns=["from_stop_id", "from_stop_seq", "from_stop_name",
                 "to_stop_id", "to_stop_seq", "to_stop_name"],
    )
    starts = subset[["from_stop_id", "from_stop_seq", "from_stop_name"]].rename(
        columns={"from_stop_id": "stop_id", "from_stop_seq": "stop_seq", "from_stop_name": "stop_name"}
    )
    ends = subset[["to_stop_id", "to_stop_seq", "to_stop_name"]].rename(
        columns={"to_stop_id": "stop_id", "to_stop_seq": "stop_seq", "to_stop_name": "stop_name"}
    )
    return (pd.concat([starts, ends], ignore_index=True)
            .drop_duplicates("stop_id")
            .sort_values("stop_seq")
            .reset_index(drop=True))


try:
    stops = load_stops()
except Exception as exc:
    st.error(str(exc))
    st.stop()

stop_ids = stops["stop_id"].astype(str).tolist()
stop_names = dict(zip(stop_ids, stops["stop_name"].astype(str)))
stop_seq = dict(zip(stop_ids, stops["stop_seq"].astype(int)))
start_options = [stop_id for stop_id in stop_ids if stop_seq[stop_id] < max(stop_seq.values())]

# Default to a short 7-stop example so the first result is easy to understand.
default_start = "104501" if "104501" in start_options else start_options[0]
default_start_index = start_options.index(default_start)
default_end = next(
    (stop_id for stop_id in stop_ids if stop_seq[stop_id] == 6),
    next(stop_id for stop_id in stop_ids if stop_seq[stop_id] > stop_seq[default_start]),
)

st.subheader("Trip details")
stop_col, destination_col = st.columns(2, gap="large")
with stop_col:
    start_id = st.selectbox(
        "Board at", options=start_options, index=default_start_index,
        format_func=lambda value: f"{value} — {stop_names[value]}", key="start_stop",
    )
destinations = [stop_id for stop_id in stop_ids if stop_seq[stop_id] > stop_seq[start_id]]
end_default = default_end if default_end in destinations else destinations[-1]
with destination_col:
    end_id = st.selectbox(
        "Get off at", options=destinations, index=destinations.index(end_default),
        format_func=lambda value: f"{value} — {stop_names[value]}", key="end_stop",
    )

date_col, time_col = st.columns(2, gap="large")
with date_col:
    departure_date = st.date_input("Departure date", value=date(2019, 6, 12), key="departure_date")
with time_col:
    departure_time = st.time_input("Departure time", value=time(8, 15), key="departure_time")

st.caption(f"Selected trip: {stop_names[start_id]} → {stop_names[end_id]}")
run_demo = st.button("Run demo", type="primary", width="stretch")

if run_demo:
    departure_text = f"{departure_date.isoformat()} {departure_time.strftime('%H:%M')}"
    status = st.empty()
    progress_bar = st.progress(0, text="Starting journey estimate…")
    started = perf_counter()

    def show_live_progress(progress: dict) -> None:
        fraction = progress["current_hop"] / progress["total_hops"]
        progress_bar.progress(
            fraction,
            text=(f"Estimating hop {progress['current_hop']} of {progress['total_hops']}: "
                  f"{progress['from_stop_name']} → {progress['to_stop_name']}"),
        )

    status.info("Calculating the journey…")
    try:
        result = eta.predict_journey(start_id, end_id, departure_text, progress_callback=show_live_progress)
    except Exception as exc:
        progress_bar.empty()
        status.empty()
        st.error(f"Could not calculate this journey: {exc}")
        st.stop()
    calculation_seconds = perf_counter() - started
    completed_at = datetime.now().astimezone()
    status.empty()
    progress_bar.empty()

    st.divider()
    st.subheader("Journey estimate")
    cols = st.columns(4, gap="large")
    total_seconds = int(round(result["predicted_seconds"]))
    total_duration = f"{total_seconds // 60}m {total_seconds % 60:02d}s"
    cols[0].metric("Calibrated journey ETA", total_duration)
    low, high = result["range_p10_p90_minutes"]
    cols[1].metric("P10–P90 range", f"{low:.1f}–{high:.1f} min")
    cols[2].metric("Historical average", f"{result['historical_average_minutes']:.1f} min")
    cols[3].metric("Calculation time", f"{calculation_seconds:.2f} sec")
    st.write(f"**Estimated arrival:** {result['predicted_arrival']}")
    st.caption(
        f"Line {result['line']} · Itinerary {result['itinerary']} · Leave at {result['departure']} · "
        f"Finished at {completed_at.strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )

    st.subheader("Stop-by-stop travel time")
    st.caption("Each duration is the predicted time between consecutive stops. Arrival times include the accumulated journey time.")
    leg_table = pd.DataFrame(result["legs"])
    leg_table["Predicted duration"] = leg_table["predicted_seconds"].map(
        lambda seconds: f"{int(seconds // 60)}m {int(round(seconds % 60)):02d}s"
    )
    leg_table["Depart at"] = pd.to_datetime(leg_table["departure_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    leg_table["Estimated arrival"] = pd.to_datetime(leg_table["predicted_arrival"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(
        leg_table[["hop", "from_stop_name", "to_stop_name", "Predicted duration", "Depart at", "Estimated arrival"]]
        .rename(columns={"hop": "Hop", "from_stop_name": "From stop", "to_stop_name": "To stop"}),
        hide_index=True,
        width="stretch",
    )

    with st.expander(f"Show route stops ({len(result['route'])})", expanded=False):
        route = pd.DataFrame(result["route"])
        route.index = route.index + 1
        route.index.name = "Stop order"
        route = route.rename(columns={"stop_id": "Stop ID", "stop_name": "Stop name"})
        st.table(route)

    st.info(
        "On held-out complete routes, recursively simulated LightGBM achieved 380.8 seconds MAE "
        "versus 727.6 seconds for the historical baseline. These are historical test results, "
        "not a guarantee of live traffic conditions."
    )
