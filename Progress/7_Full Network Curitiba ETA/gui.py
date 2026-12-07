"""Streamlit demonstration UI for the full-network Curitiba ETA model."""
from __future__ import annotations

import html
import json
import sys
from datetime import date, time
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import network_eta as eta  # noqa: E402

st.set_page_config(page_title="DTUMOS Curitiba ETA", page_icon="🚌", layout="wide")
st.title("Curitiba Bus Journey ETA")
st.caption("Milestone 7 · Historical network model demonstration")

@st.cache_resource(show_spinner="Loading the trained network model…")
def load_model():
    metadata_path = eta.MODELS / "metadata.json"
    model_path = eta.MODELS / "network_lightgbm.joblib"
    if not metadata_path.exists() or not model_path.exists():
        raise FileNotFoundError("Model not found. Run Milestone 7 option 1 first.")
    return joblib.load(model_path), json.loads(metadata_path.read_text())


@st.cache_data(show_spinner="Loading route and stop sequences…")
def load_route_data():
    path = eta.DATA / "train.parquet"
    if not path.exists():
        raise FileNotFoundError("Prepared samples not found. Run Milestone 7 option 1 first.")
    return pd.read_parquet(path, columns=["line_code", "itinerary_id", "from_stop_seq",
                                          "distance_m", "service_category", "direction"])


@st.cache_data(show_spinner="Loading Curitiba route names…")
def load_line_names():
    catalog = eta.DATA / "line_name_catalog.parquet"
    if catalog.exists():
        return pd.read_parquet(catalog)
    lines_dir = eta.ROOT / "Datasets" / "CuritibaResearch_Bus-linear-interpolation" / "bus_lines"
    if not lines_dir.exists():
        lines_dir = eta.ROOT / "Datasets" / "Curitibaresearch_Bus-linear-interpolation" / "bus_lines"
    files = list(lines_dir.rglob("*.parquet")) if lines_dir.exists() else []
    if not files:
        raise FileNotFoundError("Raw Curitiba bus_lines data was not found; route names cannot be loaded.")
    frames = []
    for file in files:
        frame = pq.read_table(file, columns=["line_code", "line_name"]).to_pandas()
        frame["line_code"] = frame.line_code.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(3)
        frame["line_name"] = frame.line_name.fillna("").astype(str)
        frames.append(frame)
    counts = (pd.concat(frames, ignore_index=True)
              .groupby(["line_code", "line_name"], observed=True).size()
              .rename("observations").reset_index().sort_values("observations", ascending=False)
              .drop_duplicates("line_code")[["line_code", "line_name"]])
    counts.to_parquet(catalog, index=False, compression="snappy")
    return counts


@st.cache_data(show_spinner="Loading stop names from Curitiba itinerary files…")
def load_stop_names():
    """Build/cache readable stop labels from the raw itinerary geometry tables."""
    catalog = eta.DATA / "stop_name_catalog.parquet"
    if catalog.exists():
        return pd.read_parquet(catalog)
    itinerary_dir = eta.ROOT / "Datasets" / "CuritibaResearch_Bus-linear-interpolation" / "bus_itineraries"
    if not itinerary_dir.exists():
        itinerary_dir = eta.ROOT / "Datasets" / "Curitibaresearch_Bus-linear-interpolation" / "bus_itineraries"
    files = list(itinerary_dir.rglob("*.parquet")) if itinerary_dir.exists() else []
    if not files:
        raise FileNotFoundError("Raw Curitiba bus_itineraries data was not found; stop names cannot be loaded.")
    frames = []
    for file in files:
        frame = pq.read_table(file, columns=["line_code", "itinerary_id", "seq", "name"]).to_pandas()
        frame["line_code"] = frame.line_code.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(3)
        frame["itinerary_id"] = frame.itinerary_id.astype(str)
        frame["seq"] = pd.to_numeric(frame.seq, errors="coerce")
        frame["name"] = frame.name.fillna("").astype(str)
        frames.append(frame.dropna(subset=["seq"]))
    all_names = pd.concat(frames, ignore_index=True)
    counts = (all_names.groupby(["line_code", "itinerary_id", "seq", "name"], observed=True)
              .size().rename("observations").reset_index()
              .sort_values("observations", ascending=False)
              .drop_duplicates(["line_code", "itinerary_id", "seq"]))
    result = counts[["line_code", "itinerary_id", "seq", "name"]].copy()
    result["seq"] = result.seq.astype(int)
    result.to_parquet(catalog, index=False, compression="snappy")
    return result


try:
    model, metadata = load_model()
    train = load_route_data()
    stop_names = load_stop_names()
    line_names = load_line_names()
except Exception as exc:
    st.error(str(exc))
    st.stop()

route_index = train[["line_code", "itinerary_id"]].drop_duplicates().copy()
route_index["line_code"] = route_index.line_code.astype(str)
route_index["itinerary_id"] = route_index.itinerary_id.astype(str)
lines = sorted(route_index.line_code.unique())
default_line = "020" if "020" in lines else lines[0]
line_name_by_code = line_names.set_index("line_code").line_name.to_dict()
route_direction_by_key = (train.drop_duplicates(["line_code", "itinerary_id"])
                           .set_index(["line_code", "itinerary_id"]).direction.to_dict())


def line_label(code: str) -> str:
    name = line_name_by_code.get(code, "")
    return f"{name} · {code}" if name else f"Bus line {code}"

st.subheader("Plan a trip")
line = st.selectbox("Bus route", lines, index=lines.index(default_line), format_func=line_label)
itineraries = sorted(route_index.loc[route_index.line_code == line, "itinerary_id"].unique())
default_itinerary = "2702" if line == "020" and "2702" in itineraries else itineraries[0]


def itinerary_label(itin: str) -> str:
    direction = str(route_direction_by_key.get((line, itin), "Route"))
    route_name = line_name_by_code.get(line, "")
    label = f"{direction} — {route_name}" if route_name else f"{direction} direction"
    same_direction = sum(route_direction_by_key.get((line, candidate), "Route") == direction
                         for candidate in itineraries)
    return f"{label} · route option {itin}" if same_direction > 1 else label


itinerary = st.selectbox("Direction", itineraries,
                         index=itineraries.index(default_itinerary), format_func=itinerary_label)
route_rows = train[(train.line_code.astype(str) == line) &
                   (train.itinerary_id.astype(str) == itinerary)]
sequences = sorted(pd.to_numeric(route_rows.from_stop_seq, errors="coerce").dropna().astype(int).unique())
route_names = stop_names[(stop_names.line_code.astype(str) == line) &
                         (stop_names.itinerary_id.astype(str) == itinerary)]
names = route_names.drop_duplicates("seq").set_index("seq").name.to_dict()


def stop_label(seq: int) -> str:
    name = names.get(int(seq))
    return f"{name} (Stop {seq})" if name else f"Stop {seq} (name unavailable)"


if len(sequences) < 2:
    st.error("This route does not have enough prepared stop sequences to estimate a trip.")
    st.stop()
last = sequences[-1] + 1
origin = st.selectbox("Boarding stop", sequences, format_func=stop_label)
destination_options = sorted({seq for seq in sequences if seq > origin} | {last})
destination_default = destination_options[min(5, len(destination_options) - 1)]
destination = st.selectbox("Destination stop", destination_options,
                           index=destination_options.index(destination_default),
                           format_func=stop_label)
date_col, time_col = st.columns(2)
with date_col:
    departure_date = st.date_input("Date of travel", value=date.today())
with time_col:
    departure_time = st.time_input("Departure time", value=time(8, 15), step=300)
submitted = st.button("Estimate journey", type="primary", use_container_width=True)

if submitted:
    departure = f"{departure_date.isoformat()} {departure_time.strftime('%H:%M')}"
    try:
        with st.spinner("Estimating stop-to-stop travel times…"):
            result = eta.predict_route(line, itinerary, int(origin), int(destination), departure,
                                       0.0, model=model, metadata=metadata,
                                       train=train)
    except Exception as exc:
        st.error(f"Could not estimate this journey: {exc}")
        st.stop()

    st.divider()
    metric_cols = st.columns(3)
    total = result["predicted_travel_seconds"]
    metric_cols[0].metric("Predicted travel time", f"{int(total // 60)} min {int(total % 60):02d} sec")
    metric_cols[1].metric("Estimated arrival", result["predicted_arrival"])
    metric_cols[2].metric("Number of stop-to-stop hops", len(result["legs"]))
    st.caption(f"{line_label(line)} · {itinerary_label(itinerary)} · Departs {result['departure']} · {len(result['legs'])} stop-to-stop segments")
    legs = pd.DataFrame(result["legs"])
    legs["from_stop_name"] = legs.from_stop_seq.map(names).fillna("")
    legs["to_stop_name"] = legs.to_stop_seq.map(names).fillna("")
    legs["Predicted time"] = legs.predicted_seconds.map(lambda x: f"{int(x // 60)}m {int(x % 60):02d}s")
    legs["Distance"] = legs.distance_m.map(lambda x: f"{x:.0f} m")
    st.subheader("Journey route")
    st.caption("Animated estimate · this preview does not use live GPS")
    elapsed_seconds = 0.0
    stop_items = [{"name": names.get(int(legs.iloc[0].from_stop_seq), f"Stop {int(legs.iloc[0].from_stop_seq)}"),
                   "time": departure_time.strftime("%H:%M"), "role": "Board here"}]
    for i, leg in legs.iterrows():
        elapsed_seconds += float(leg.predicted_seconds)
        seq = int(leg.to_stop_seq)
        arrived = (pd.Timestamp(departure) + pd.to_timedelta(elapsed_seconds, unit="s")).strftime("%H:%M")
        role = "Destination" if i == len(legs) - 1 else "Next stop"
        stop_items.append({"name": names.get(seq, f"Stop {seq}"), "time": arrived, "role": role})

    animation_duration = max(12.0, min(60.0, len(legs) * 2.8))
    hop_duration = animation_duration / max(len(legs), 1)
    route_parts = [
        "<style>"
        "*{box-sizing:border-box}body{margin:0;font:13px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;color:#17324d}"
        ".viewport{width:100%;overflow-x:auto;scrollbar-width:none;-ms-overflow-style:none;padding:16px 4px 18px;background:linear-gradient(125deg,#10243b,#173952);border-radius:16px}.viewport::-webkit-scrollbar{display:none}.route{position:relative;display:flex;align-items:flex-start;width:max-content;min-width:100%;padding:0 18px}"
        ".rail{position:absolute;left:108px;right:108px;top:27px;height:4px;border-radius:4px;background:linear-gradient(90deg,#55a8f2,#21b6a8)}"
        f".bus{{position:absolute;z-index:2;left:91px;top:8px;font-size:25px;line-height:30px;animation:ride {animation_duration:.1f}s linear forwards;filter:drop-shadow(0 3px 4px #17324d35)}}"
        "@keyframes ride{to{left:calc(100% - 109px)}}"
        ".stop{position:relative;z-index:1;width:180px;flex:none;text-align:center;padding-top:15px;opacity:0;transform:translateY(7px);animation:arrive .55s ease-out forwards}.stop.first{opacity:1;transform:none;animation:none}@keyframes arrive{to{opacity:1;transform:translateY(0)}}.dot{width:22px;height:22px;margin:0 auto 13px;border:5px solid white;border-radius:50%;background:#1983cb;box-shadow:0 0 0 2px #1983cb}.stop.last .dot{background:#12a78f;box-shadow:0 0 0 2px #12a78f}"
        ".name{font-weight:700;font-size:13px;line-height:1.3;max-width:168px;min-height:34px;margin:0 auto;color:#fff}.role{color:#bed0df;font-size:10px;text-transform:uppercase;letter-spacing:.08em;font-weight:750;margin:5px 0}.time{display:inline-block;margin-top:3px;padding:4px 8px;border-radius:20px;background:#25445d;color:#fff;font-size:12px;font-weight:700}"
        ".leg{width:118px;flex:none;text-align:center;padding-top:51px;color:#d6e2ec;font-size:11px}.leg b{display:block;color:#fff;font-size:12px}.leg span{display:block;margin-top:3px}"
        "</style><div class='viewport'><div class='route'><div class='rail'></div><div class='bus'>🚌</div>"
    ]
    for i, stop in enumerate(stop_items):
        delay = max(0.0, (i - 1) * hop_duration + hop_duration * 0.65)
        route_parts.append(f"<div class='stop{' first' if i == 0 else ''}{' last' if i == len(stop_items)-1 else ''}' style='animation-delay:{delay:.2f}s'>"
                           f"<div class='dot'></div><div class='name'>{html.escape(str(stop['name']))}</div>"
                           f"<div class='role'>{stop['role']}</div><div class='time'>{html.escape(stop['time'])}</div></div>")
        if i < len(legs):
            leg = legs.iloc[i]
            sec = float(leg.predicted_seconds)
            route_parts.append(f"<div class='leg'><b>{int(sec//60)}m {int(sec%60):02d}s</b><span>{float(leg.distance_m):.0f} m</span></div>")
    route_parts.append("</div></div>")
    route_parts.append(f"""
        <script>
        (() => {{
          const viewport = document.querySelector('.viewport');
          const route = document.querySelector('.route');
          const bus = document.querySelector('.bus');
          const endAt = performance.now() + {animation_duration * 1000:.0f};
          function followBus() {{
            const busRect = bus.getBoundingClientRect();
            const viewRect = viewport.getBoundingClientRect();
            const busX = busRect.left - viewRect.left + viewport.scrollLeft;
            const target = Math.max(0, Math.min(route.scrollWidth - viewport.clientWidth, busX - viewport.clientWidth * 0.72));
            viewport.scrollLeft = target;
            if (performance.now() < endAt) requestAnimationFrame(followBus);
            else viewport.scrollLeft = route.scrollWidth;
          }}
          requestAnimationFrame(followBus);
        }})();
        </script>
        """)
    components.html("".join(route_parts), height=220, scrolling=False)
    st.subheader("Stop-by-stop details")
    st.dataframe(legs[["from_stop_seq", "from_stop_name", "to_stop_seq", "to_stop_name", "Distance", "departure", "Predicted time"]]
                 .rename(columns={"from_stop_seq": "From sequence", "from_stop_name": "From stop",
                                  "to_stop_seq": "To sequence", "to_stop_name": "To stop",
                                  "departure": "Estimated departure"}),
                 hide_index=True, use_container_width=True)
    st.info("Demonstration estimate from historical Curitiba bus data. It does not use live vehicle positions, current congestion, or measured passenger dwell time.")


st.divider()
st.subheader("Model accuracy comparison")
st.caption("Optional · shared test accuracy with a brief remark for each method")
with st.expander("View model accuracy table", expanded=False):
    benchmark_path = HERE / "baselines" / "metrics_comparison.csv"
    if benchmark_path.exists():
        benchmark = pd.read_csv(benchmark_path).sort_values("mae_sec")
        st.caption("Classical benchmark models use the same fixed 200,000-row Curitiba training sample. The production LightGBM row uses all 1,867,759 prepared training hops. Every method is scored on the same 10,000 future test hops. Simple rules are not trained models. Lower MAE/RMSE is better. These hop-level scores are not the selected journey's realized accuracy.")
        remarks = {
            "Milestone 7 LightGBM (full prepared train)": "Production model; trained on the full prepared training sample.",
            "Milestone 7 LightGBM (matched volume)": "LightGBM retrained on the same 200,000 rows as the classical ML models.",
            "Random Forest": "Averaged decision trees capture nonlinear patterns.",
            "Gradient Boosting (GBDT)": "Sequential trees correct earlier prediction errors.",
            "SVM (RBF kernel approximation)": "Nonlinear support-vector model using an efficient RBF approximation.",
            "Historical line/route/stop/time average": "Uses past average travel time for similar route, stop, and time.",
            "Neural Network (ANN)": "Learns nonlinear relationships across input features.",
            "Kalman Filter Speed Tracker": "Updates speed from the previous hop, then estimates travel time.",
            "Physics (18 km/h)": "Distance divided by a fixed 18 km/h assumed speed.",
            "Linear Regression (Ridge)": "Regularized linear relationship between features and travel time.",
            "Last-hop persistence": "Uses the previous hop time as the next-hop estimate.",
            "Overall median baseline": "Uses one fixed median travel time for every hop.",
        }
        benchmark["remark"] = benchmark.method.map(remarks).fillna("")
        display = benchmark[["method", "remark", "train_rows", "sample_count", "mae_sec", "rmse_sec", "r2"]].rename(columns={
            "method": "Model / baseline", "remark": "Remark", "train_rows": "Training hops", "sample_count": "Test hops",
            "mae_sec": "MAE (seconds)", "rmse_sec": "RMSE (seconds)", "r2": "R²"})
        st.dataframe(display, hide_index=True, use_container_width=True)
        st.caption("All rows are evaluated on the same 10,000 future test hops. Lower MAE and RMSE mean smaller errors. The full-prepared LightGBM uses 1,867,759 training hops; the classical comparison models use 200,000 each. The 15 GB source was scanned completely, but preparation samples eligible rows. These are hop-level results, not a guarantee for a specific journey.")
    else:
        st.info("The benchmark has not been generated yet. Run baselines/benchmark.py from the project environment to prepare the comparison.")
