"""Line 020 journey-time prototype built from the compiled Curitiba dataset.

Run from the repository root:
    python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" prepare
    python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" evaluate
    python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" prepare
    python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" evaluate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from bisect import bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import lightgbm as lgb
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "curitiba_eta_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
SPLIT_DIR = DATA_DIR / "splits"
RESULTS_DIR = HERE / "results"
MODEL_DIR = HERE / "models"
MASTER_FILE = ROOT / "Datasets" / "Processed" / "Final_Complete_Curitiba_Compiled" / "curitiba_complete_features.parquet"

LINE_CODE = "020"
ITINERARY_ID = "2702"
DATE_START = "2017-01-01"
DATE_END = "2026-12-31"
SUBSET_FILE = DATA_DIR / "line_020_itinerary_2702_all_available_dates.parquet"
TRAIN_FILE = SPLIT_DIR / "train.parquet"
VALIDATION_FILE = SPLIT_DIR / "validation.parquet"
TEST_FILE = SPLIT_DIR / "test.parquet"

SOURCE_COLUMNS = [
    "trip_id", "service_date", "vehicle", "line_code", "line_name",
    "itinerary_id", "service_category", "bus_color", "card_only", "direction",
    "segment_id", "from_stop_id", "to_stop_id", "from_stop_seq", "to_stop_seq",
    "from_stop_name", "to_stop_name", "distance_m", "departure_time",
    "arrival_time", "travel_time_sec", "dwell_time_sec", "hour", "minute",
    "time_bin_5min", "day_of_week", "day_index", "is_weekend", "is_peak_hour",
    "peak_period", "month", "is_interpolated",
]

NUMERIC_FEATURES = [
    "distance_m", "hour", "time_bin_5min", "day_index",
    "is_weekend", "is_peak_hour", "from_stop_seq",
    "prev_travel_time_sec",
]
CATEGORICAL_FEATURES = ["segment_id"]
CORE_FEATURES = NUMERIC_FEATURES[:7] + CATEGORICAL_FEATURES
FEATURE_SETS = {
    "compact_segment_time": CORE_FEATURES,
    "compact_plus_previous_hop": CORE_FEATURES + ["prev_travel_time_sec"],
}
TARGET = "travel_time_sec"


def _make_dirs() -> None:
    for path in (DATA_DIR, SPLIT_DIR, RESULTS_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _selected_row_groups(pf: pq.ParquetFile) -> list[int]:
    date_index = pf.schema_arrow.get_field_index("service_date")
    start, end = DATE_START, DATE_END
    result = []
    for i in range(pf.num_row_groups):
        stat = pf.metadata.row_group(i).column(date_index).statistics
        if stat and start <= str(stat.min)[:10] <= end:
            result.append(i)
    return result


def _attach_bus_ahead_time(df: pd.DataFrame) -> pd.DataFrame:
    """Use the latest completed earlier traversal by another vehicle, <=15 min old."""
    df = df.copy()
    df["bus_ahead_time_sec"] = np.nan
    for _, group in df.groupby("segment_id", sort=False):
        ordered = group.sort_values(["arrival_time", "departure_time"], kind="stable")
        arrivals = pd.to_datetime(ordered["arrival_time"]).tolist()
        vehicles = ordered["vehicle"].astype(str).tolist()
        travel = ordered[TARGET].astype(float).tolist()
        positions = ordered.index.tolist()
        for row_index in positions:
            departure = pd.Timestamp(df.at[row_index, "departure_time"])
            vehicle = str(df.at[row_index, "vehicle"])
            pos = bisect_right(arrivals, departure) - 1
            while pos >= 0 and vehicles[pos] == vehicle:
                pos -= 1
            if pos >= 0 and (departure - arrivals[pos]).total_seconds() <= 900:
                df.at[row_index, "bus_ahead_time_sec"] = travel[pos]
    return df


def _build_subset() -> pd.DataFrame:
    if not MASTER_FILE.exists():
        raise FileNotFoundError(f"Master Parquet not found: {MASTER_FILE}")
    pf = pq.ParquetFile(MASTER_FILE)
    row_groups = _selected_row_groups(pf)
    if not row_groups:
        raise ValueError(f"No row groups found between {DATE_START} and {DATE_END}.")

    frames = []
    for i in row_groups:
        day = pf.read_row_group(i, columns=SOURCE_COLUMNS).to_pandas()
        code = day["line_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(3)
        itin = day["itinerary_id"].astype(str).str.strip()
        keep = (code == LINE_CODE) & (itin == ITINERARY_ID)
        if keep.any():
            day = day.loc[keep].copy()
            day["line_code"] = LINE_CODE
            day["itinerary_id"] = ITINERARY_ID
            frames.append(day)

    if not frames:
        raise ValueError(f"No line {LINE_CODE}, itinerary {ITINERARY_ID} records found.")
    df = pd.concat(frames, ignore_index=True)
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["departure_time"] = pd.to_datetime(df["departure_time"], errors="coerce")
    df["arrival_time"] = pd.to_datetime(df["arrival_time"], errors="coerce")
    df["travel_time_sec"] = pd.to_numeric(df["travel_time_sec"], errors="coerce")
    df["distance_m"] = pd.to_numeric(df["distance_m"], errors="coerce")

    # Keep consecutive, physically usable hops and remove duplicate observations,
    # while preserving valid repeat crossings on different trips or at other times.
    df = df.dropna(subset=["departure_time", "arrival_time", TARGET, "distance_m", "trip_id"])
    df = df[(df["to_stop_seq"] == df["from_stop_seq"] + 1)]
    df = df[(df[TARGET] >= 5.0) & (df[TARGET] <= 600.0) & (df["distance_m"] > 0)]
    # `trip_id` is unique per hop in this compiled table, so use the observed
    # vehicle/date/segment/time keys to remove exact repeated crossings.
    df = df.drop_duplicates(
        subset=["service_date", "vehicle", "segment_id", "departure_time"], keep="first"
    )
    df = df.sort_values(["service_date", "vehicle", "departure_time", "from_stop_seq"], kind="stable").reset_index(drop=True)

    # Reconstruct runs only across exact continuity: same vehicle/date, next
    # stop sequence, and previous arrival equals next departure.
    by_vehicle_day = df.groupby(["service_date", "vehicle"], sort=False)
    prev_to_seq = by_vehicle_day["to_stop_seq"].shift(1)
    prev_arrival = by_vehicle_day["arrival_time"].shift(1)
    starts_run = prev_to_seq.ne(df["from_stop_seq"]) | prev_arrival.ne(df["departure_time"])
    starts_run |= by_vehicle_day.cumcount().eq(0)
    run_number = starts_run.groupby([df["service_date"], df["vehicle"]]).cumsum()
    df["run_id"] = df["service_date"].astype(str) + "_" + df["vehicle"].astype(str) + "_" + run_number.astype(str)
    df["prev_travel_time_sec"] = df.groupby("run_id", sort=False)[TARGET].shift(1).fillna(0.0)
    # Keep preparation linear-time on the multi-year extract. Bus-ahead matching
    # required a per-record Python search and did not justify its runtime cost.
    df["bus_ahead_time_sec"] = np.nan
    return df


def prepare() -> pd.DataFrame:
    _make_dirs()
    df = _build_subset()
    dates = sorted(df["service_date"].dropna().unique())
    if len(dates) < 10:
        raise ValueError(f"Only {len(dates)} service dates remain; not enough for date splits.")
    train_end = max(1, int(len(dates) * 0.70))
    validation_end = max(train_end + 1, int(len(dates) * 0.85))
    validation_end = min(validation_end, len(dates) - 1)
    date_sets = {
        "train": set(dates[:train_end]),
        "validation": set(dates[train_end:validation_end]),
        "test": set(dates[validation_end:]),
    }
    df["split"] = ""
    for name, selected in date_sets.items():
        df.loc[df["service_date"].isin(selected), "split"] = name

    df.to_parquet(SUBSET_FILE, index=False, compression="snappy")
    for name, path in (("train", TRAIN_FILE), ("validation", VALIDATION_FILE), ("test", TEST_FILE)):
        df.loc[df["split"] == name].to_parquet(path, index=False, compression="snappy")

    dwell = df["dwell_time_sec"].dropna().astype(float)
    summary = {
        "line_code": LINE_CODE,
        "itinerary_id": ITINERARY_ID,
        "requested_date_range": [DATE_START, DATE_END],
        "service_dates_found": len(dates),
        "rows_after_cleaning": len(df),
        "vehicles": int(df["vehicle"].nunique()),
        "stops": int(pd.concat([df["from_stop_id"], df["to_stop_id"]]).nunique()),
        "interpolated_share": float(df["is_interpolated"].mean()),
        "travel_time_sec_median": float(df[TARGET].median()),
        "travel_time_sec_mean": float(df[TARGET].mean()),
        "dwell_time_sec_min": float(dwell.min()),
        "dwell_time_sec_median": float(dwell.median()),
        "dwell_time_sec_max": float(dwell.max()),
        "dwell_time_sec_unique": int(dwell.nunique()),
        "split_dates": {
            name: [min(values), max(values), len(values)] for name, values in date_sets.items()
        },
        "split_rows": {name: int((df["split"] == name).sum()) for name in date_sets},
    }
    (RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    dwell.to_frame("dwell_time_sec").describe().to_csv(RESULTS_DIR / "dwell_time_summary.csv")
    plt.figure(figsize=(8, 4))
    plt.hist(dwell, bins=30, color="#3478b8", edgecolor="white")
    plt.xlabel("Dwell time (seconds)")
    plt.ylabel("Hop count")
    plt.title("Line 020 itinerary 2702 dwell-time distribution")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "dwell_time_distribution.png", dpi=160)
    plt.close()
    print(json.dumps(summary, indent=2))
    print(f"Saved subset: {SUBSET_FILE} ({SUBSET_FILE.stat().st_size / 1024**2:.1f} MB)")
    return df


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [p for p in (TRAIN_FILE, VALIDATION_FILE, TEST_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError("Run the prepare command first; missing: " + ", ".join(map(str, missing)))
    return tuple(pd.read_parquet(p) for p in (TRAIN_FILE, VALIDATION_FILE, TEST_FILE))


def _feature_frame(df: pd.DataFrame, categories: dict[str, list[str]], features: list[str]) -> pd.DataFrame:
    X = df.loc[:, features].copy()
    for name in CATEGORICAL_FEATURES:
        if name in X:
            values = X[name].astype(str)
            values = values.where(values.isin(categories[name]), "__UNKNOWN__")
            X[name] = pd.Categorical(values, categories=categories[name])
    for name in NUMERIC_FEATURES:
        if name in X:
            X[name] = pd.to_numeric(X[name], errors="coerce").astype("float32")
    return X


def _categories(train: pd.DataFrame) -> dict[str, list[str]]:
    return {
        name: sorted(train[name].fillna("UNKNOWN").astype(str).unique().tolist()) + ["__UNKNOWN__"]
        for name in CATEGORICAL_FEATURES
    }


def _new_model(quantile: float = 0.5) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile", alpha=quantile, n_estimators=350,
        learning_rate=0.05, num_leaves=31, min_child_samples=35,
        reg_lambda=1.0, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.9, random_state=42, n_jobs=4, verbosity=-1,
    )


def _fit_model(train: pd.DataFrame, features: list[str], categories: dict[str, list[str]], q: float = 0.5):
    X = _feature_frame(train, categories, features)
    y = train[TARGET].astype(float)
    model = _new_model(q)
    model.fit(X, y, categorical_feature="auto")
    return model


def _predict(model, data: pd.DataFrame, features: list[str], categories: dict[str, list[str]]) -> np.ndarray:
    return np.maximum(0.0, model.predict(_feature_frame(data, categories, features)))


def _baseline(train: pd.DataFrame, data: pd.DataFrame) -> np.ndarray:
    # The fallback order follows the mentor plan: segment + time bin + weekend,
    # then segment + hour, then segment only, then the training-set global mean.
    exact = train.groupby(["segment_id", "time_bin_5min", "is_weekend"], observed=True)[TARGET].mean()
    hourly = train.groupby(["segment_id", "hour"], observed=True)[TARGET].mean()
    segment = train.groupby("segment_id", observed=True)[TARGET].mean()
    global_mean = float(train[TARGET].mean())
    keys = pd.MultiIndex.from_frame(data[["segment_id", "time_bin_5min", "is_weekend"]])
    exact_values = exact.reindex(keys).to_numpy(dtype=float)
    keys2 = pd.MultiIndex.from_frame(data[["segment_id", "hour"]])
    hourly_values = hourly.reindex(keys2).to_numpy(dtype=float)
    seg_values = data["segment_id"].map(segment).to_numpy(dtype=float)
    result = exact_values.copy()
    missing = ~np.isfinite(result)
    result[missing] = hourly_values[missing]
    missing = ~np.isfinite(result)
    result[missing] = seg_values[missing]
    missing = ~np.isfinite(result)
    result[missing] = global_mean
    return np.maximum(0.0, result)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {
        "mae_sec": float(mean_absolute_error(y, pred)),
        "medae_sec": float(median_absolute_error(y, pred)),
        "rmse_sec": float(math.sqrt(mean_squared_error(y, pred))),
        "mape_pct": float(np.mean(np.abs(y - pred) / np.maximum(np.abs(y), 5.0)) * 100),
    }


def _trip_table(data: pd.DataFrame, y: np.ndarray, baseline: np.ndarray, pred: np.ndarray,
                low: np.ndarray | None = None, high: np.ndarray | None = None) -> pd.DataFrame:
    frame = data[["run_id", "vehicle", "service_date", "from_stop_seq", "to_stop_seq", TARGET]].copy()
    frame["baseline"] = baseline
    frame["model"] = pred
    if low is not None and high is not None:
        frame["low"] = low
        frame["high"] = high
    rows = []
    for run_id, group in frame.groupby("run_id", sort=False):
        actual = float(group[TARGET].sum())
        row = {
            "run_id": str(run_id),
            "vehicle": str(group["vehicle"].iloc[0]),
            "service_date": str(group["service_date"].iloc[0]),
            "hop_count": int(len(group)),
            "start_stop_seq": int(group["from_stop_seq"].min()),
            "end_stop_seq": int(group["to_stop_seq"].max()),
            "complete_route": bool(len(group) == 105 and group["from_stop_seq"].min() == 0 and group["to_stop_seq"].max() == 105),
            "actual_sec": actual,
            "baseline_sec": float(group["baseline"].sum()),
            "model_sec": float(group["model"].sum()),
        }
        if low is not None and high is not None:
            row["low_sec"] = float(group["low"].sum())
            row["high_sec"] = float(group["high"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _simulate_complete_routes(data: pd.DataFrame, model, features: list[str], categories: dict,
                             baseline_train: pd.DataFrame) -> pd.DataFrame:
    """Simulate full journeys from their first stop, feeding prior predictions forward."""
    groups = data.groupby("run_id", sort=False)
    complete_ids = [rid for rid, g in groups if len(g) == 105 and
                    g["from_stop_seq"].min() == 0 and g["to_stop_seq"].max() == 105]
    if not complete_ids:
        return pd.DataFrame(columns=["run_id", "actual_sec", "baseline_sec", "model_sec", "complete_route"])
    full = data[data["run_id"].isin(complete_ids)].sort_values(["run_id", "from_stop_seq"], kind="stable")
    ids = list(dict.fromkeys(full["run_id"].tolist()))
    index = {rid: i for i, rid in enumerate(ids)}
    starts = full.groupby("run_id", sort=False).first().reindex(ids)["departure_time"]
    start_ns = pd.to_datetime(starts).astype("int64").to_numpy()
    model_elapsed = np.zeros(len(ids), dtype=float)
    base_elapsed = np.zeros(len(ids), dtype=float)
    previous = np.zeros(len(ids), dtype=float)
    for seq in range(105):
        batch = full[full["from_stop_seq"] == seq].copy()
        positions = np.array([index[rid] for rid in batch["run_id"]], dtype=int)
        clock = pd.to_datetime(start_ns[positions] + (model_elapsed[positions] * 1e9).astype("int64"))
        batch["departure_time"] = clock
        batch["hour"] = clock.hour
        batch["minute"] = clock.minute
        batch["time_bin_5min"] = (clock.hour * 60 + clock.minute) // 5
        batch["day_index"] = clock.day_of_week
        batch["is_weekend"] = (clock.day_of_week >= 5).astype(int)
        mins = clock.hour * 60 + clock.minute
        mins = np.asarray(mins)
        batch["is_peak_hour"] = (((mins >= 420) & (mins <= 570)) |
                                 ((mins >= 1020) & (mins <= 1170))).astype(int)
        batch["prev_travel_time_sec"] = previous[positions]
        model_pred = _predict(model, batch, features, categories)
        model_elapsed[positions] += model_pred
        previous[positions] = model_pred

        bclock = pd.to_datetime(start_ns[positions] + (base_elapsed[positions] * 1e9).astype("int64"))
        bbatch = batch.copy()
        bbatch["departure_time"] = bclock
        bbatch["hour"] = bclock.hour
        bbatch["time_bin_5min"] = (bclock.hour * 60 + bclock.minute) // 5
        bbatch["is_weekend"] = (bclock.day_of_week >= 5).astype(int)
        bpred = _baseline(baseline_train, bbatch)
        base_elapsed[positions] += bpred

    actual = full.groupby("run_id", sort=False)[TARGET].sum().reindex(ids).to_numpy(float)
    return pd.DataFrame({"run_id": ids, "actual_sec": actual,
                         "baseline_sec": base_elapsed, "model_sec": model_elapsed,
                         "complete_route": True})


def _build_report_metrics(test: pd.DataFrame, baseline: np.ndarray, median: np.ndarray,
                          low: np.ndarray, high: np.ndarray, raw_median: np.ndarray,
                          route_sim: pd.DataFrame) -> pd.DataFrame:
    y = test[TARGET].to_numpy(dtype=float)
    trip = _trip_table(test, y, baseline, median, low, high)
    raw_trip = _trip_table(test, y, baseline, raw_median)
    trip = trip.merge(raw_trip[["run_id", "model_sec"]].rename(columns={"model_sec": "raw_model_sec"}), on="run_id")
    complete = route_sim
    rows = []
    for name, pred in (("historical_average", baseline), ("lightgbm_p50_raw", raw_median), ("journey_blend", median)):
        rows.append({"scope": "hop", "method": name, "sample_count": len(y), **_metrics(y, pred)})
    for name, pred_col in (("historical_average", "baseline_sec"), ("lightgbm_p50_raw", "raw_model_sec"), ("journey_blend", "model_sec")):
        rows.append({"scope": "full_trip_0_to_105", "method": name, "sample_count": len(complete),
                     **_metrics(complete["actual_sec"].to_numpy(), complete[pred_col].to_numpy())})
    complete_range = trip[trip["complete_route"]]
    coverage = ((complete_range["actual_sec"] >= complete_range["low_sec"]) &
                (complete_range["actual_sec"] <= complete_range["high_sec"])).mean()
    rows.append({"scope": "full_trip_range", "method": "summed_p10_p90", "mae_sec": np.nan,
                 "medae_sec": np.nan, "rmse_sec": np.nan, "mape_pct": np.nan,
                 "coverage_pct": float(coverage * 100), "sample_count": len(complete),
                 "mean_range_width_sec": float((complete_range["high_sec"] - complete_range["low_sec"]).mean())})
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS_DIR / "metrics_comparison.csv", index=False)
    complete.to_csv(RESULTS_DIR / "test_trip_predictions.csv", index=False)
    return result


def evaluate() -> pd.DataFrame:
    _make_dirs()
    train, validation, test = _load_splits()
    train["bus_ahead_time_sec"] = train["bus_ahead_time_sec"].fillna(train["bus_ahead_time_sec"].median())
    validation["bus_ahead_time_sec"] = validation["bus_ahead_time_sec"].fillna(train["bus_ahead_time_sec"].median())
    test["bus_ahead_time_sec"] = test["bus_ahead_time_sec"].fillna(train["bus_ahead_time_sec"].median())
    categories = _categories(train)

    # Compare the suggested feature increments on validation dates. Full-trip
    # MAE is the primary selection score because the demo returns a journey ETA.
    ablation_rows = []
    chosen_name = "time_and_segment"
    best_trip_mae = float("inf")
    validation_baseline = _baseline(train, validation)
    for name, features in FEATURE_SETS.items():
        model = _fit_model(train, features, categories, 0.5)
        val_trips = _simulate_complete_routes(validation, model, features, categories, train)
        trip_score = mean_absolute_error(val_trips["actual_sec"], val_trips["model_sec"])
        val_pred = _predict(model, validation, features, categories)
        hop_score = mean_absolute_error(validation[TARGET], val_pred)
        ablation_rows.append({"feature_set": name, "validation_hop_mae_sec": float(hop_score),
                              "validation_full_trip_mae_sec": float(trip_score),
                              "validation_baseline_full_trip_mae_sec": float(mean_absolute_error(val_trips["actual_sec"], val_trips["baseline_sec"])),
                              "feature_count": len(features)})
        if trip_score < best_trip_mae:
            best_trip_mae, chosen_name = trip_score, name
    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "feature_ablation.csv", index=False)
    features = FEATURE_SETS[chosen_name]
    # Calibrate how much the learned model should contribute to a whole trip.
    # Select alpha exclusively on validation complete routes; alpha=0 is the
    # historical baseline and alpha=1 is pure LightGBM.
    validation_model = _fit_model(train, features, categories, 0.5)
    validation_trips = _simulate_complete_routes(validation, validation_model, features, categories, train)
    blend_scores = []
    for alpha in np.linspace(0.0, 1.0, 21):
        blend = validation_trips["baseline_sec"] + alpha * (validation_trips["model_sec"] - validation_trips["baseline_sec"])
        blend_scores.append((float(mean_absolute_error(validation_trips["actual_sec"], blend)), float(alpha)))
    blend_mae, blend_alpha = min(blend_scores)
    final_train = pd.concat([train, validation], ignore_index=True)
    final_categories = _categories(final_train)
    categories = final_categories

    fitted = {}
    for q, name in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        model = _fit_model(final_train, features, final_categories, q)
        fitted[name] = model
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    meta = {"feature_set": chosen_name, "features": features, "categories": final_categories,
            "journey_blend_alpha": blend_alpha,
            "validation_blend_full_trip_mae_sec": blend_mae,
            "bus_ahead_fill": float(final_train["bus_ahead_time_sec"].median()),
            "train_dates": [str(train.service_date.min()), str(train.service_date.max())],
            "validation_dates": [str(validation.service_date.min()), str(validation.service_date.max())],
            "test_dates": [str(test.service_date.min()), str(test.service_date.max())],
            "model": "LightGBM LGBMRegressor with quantile objective",
            "final_fit_rows": int(len(final_train))}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    base_pred = _baseline(final_train, test)
    q10 = _predict(fitted["q10"], test, features, categories)
    raw_q50 = _predict(fitted["q50"], test, features, categories)
    q50 = raw_q50.copy()
    q90 = _predict(fitted["q90"], test, features, categories)
    # Blend all quantiles with the same historical estimate. The median blend
    # is the displayed journey prediction; quantiles remain ordered below.
    q10 = base_pred + blend_alpha * (q10 - base_pred)
    q50 = base_pred + blend_alpha * (q50 - base_pred)
    q90 = base_pred + blend_alpha * (q90 - base_pred)
    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)

    predictions = test[["trip_id", "vehicle", "service_date", "segment_id", "from_stop_id",
                        "to_stop_id", "from_stop_seq", "to_stop_seq", "departure_time", TARGET]].copy()
    predictions["baseline_sec"] = base_pred
    predictions["model_p50_sec"] = q50
    predictions["model_p10_sec"] = q10
    predictions["model_p90_sec"] = q90
    predictions.to_csv(RESULTS_DIR / "test_hop_predictions.csv", index=False)
    raw_route_sim = _simulate_complete_routes(test, fitted["q50"], features, categories, final_train)
    trip_details = _trip_table(test, test[TARGET].to_numpy(), base_pred, raw_q50)
    trip_details = trip_details[trip_details["complete_route"]][
        ["run_id", "vehicle", "service_date", "hop_count", "start_stop_seq", "end_stop_seq"]
    ]
    raw_route_sim = raw_route_sim.merge(trip_details, on="run_id", how="left", validate="one_to_one")
    raw_route_sim["complete_route"] = True
    raw_route_sim["raw_model_sec"] = raw_route_sim["model_sec"]
    raw_route_sim["model_sec"] = raw_route_sim["baseline_sec"] + blend_alpha * (
        raw_route_sim["raw_model_sec"] - raw_route_sim["baseline_sec"]
    )
    metrics = _build_report_metrics(test, base_pred, q50, q10, q90, raw_q50, raw_route_sim)

    trips = pd.read_csv(RESULTS_DIR / "test_trip_predictions.csv")
    trips["abs_error_sec"] = (trips["actual_sec"] - trips["model_sec"]).abs()
    test_detail = test.groupby("run_id", as_index=False).agg(
        interpolated_hops=("is_interpolated", "sum"),
        peak_hops=("is_peak_hour", "sum"),
    )
    trips = trips.merge(test_detail, on="run_id", how="left")
    def explain(row):
        if row["interpolated_hops"] > 0:
            return "Trip contains interpolated GPS hops."
        if row["peak_hops"] > 0:
            return "Peak-hour traffic may vary across buses and days."
        if row["hop_count"] <= 2:
            return "Very short trip; one noisy hop has a large effect."
        return "Residual remains large; inspect segment conditions and route observations."
    trips = trips[trips["complete_route"]].sort_values("abs_error_sec", ascending=False).head(3).copy()
    trips["why_it_may_be_wrong"] = trips.apply(explain, axis=1)
    trips.to_csv(RESULTS_DIR / "three_failure_cases.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"Selected feature set: {chosen_name}")
    print(f"Results saved under {RESULTS_DIR}")
    return metrics


def _load_demo_assets():
    train, validation, _ = _load_splits()
    meta_path = MODEL_DIR / "metadata.json"
    if not meta_path.exists():
        evaluate()
    meta = json.loads(meta_path.read_text())
    models = {name: joblib.load(MODEL_DIR / f"{name}.joblib") for name in ("q10", "q50", "q90")}
    subset = pd.read_parquet(SUBSET_FILE)
    train["bus_ahead_time_sec"] = train["bus_ahead_time_sec"].fillna(meta["bus_ahead_fill"])
    subset["bus_ahead_time_sec"] = subset["bus_ahead_time_sec"].fillna(meta["bus_ahead_fill"])
    baseline_fit = pd.concat([train, validation], ignore_index=True)
    return baseline_fit, subset, meta, models


def _query_feature(template: pd.Series, departure: pd.Timestamp, previous: float,
                   ahead: float, train: pd.DataFrame, meta: dict) -> pd.DataFrame:
    row = template.to_frame().T
    # Route templates are indexed by from_stop_seq in predict_journey.
    row["from_stop_seq"] = int(template.name)
    row["departure_time"] = departure
    row["hour"] = departure.hour
    row["minute"] = departure.minute
    row["time_bin_5min"] = (departure.hour * 60 + departure.minute) // 5
    row["day_index"] = departure.weekday()
    row["is_weekend"] = int(departure.weekday() >= 5)
    minute = departure.hour * 60 + departure.minute
    row["is_peak_hour"] = int(7 * 60 <= minute <= 9 * 60 + 30 or 17 * 60 <= minute <= 19 * 60 + 30)
    row["prev_travel_time_sec"] = previous
    row["bus_ahead_time_sec"] = ahead
    return row


def predict_journey(start_stop: str, end_stop: str, departure_text: str, progress_callback=None) -> dict:
    train, subset, meta, models = _load_demo_assets()
    departure = pd.Timestamp(datetime.strptime(departure_text, "%Y-%m-%d %H:%M"))
    route_stops = pd.concat([
        subset[["from_stop_id", "from_stop_seq", "from_stop_name"]].rename(
            columns={"from_stop_id": "stop_id", "from_stop_seq": "stop_seq", "from_stop_name": "stop_name"}),
        subset[["to_stop_id", "to_stop_seq", "to_stop_name"]].rename(
            columns={"to_stop_id": "stop_id", "to_stop_seq": "stop_seq", "to_stop_name": "stop_name"}),
    ]).drop_duplicates("stop_id").sort_values("stop_seq")
    start_rows = route_stops[route_stops["stop_id"].astype(str) == str(start_stop)]
    end_rows = route_stops[route_stops["stop_id"].astype(str) == str(end_stop)]
    if start_rows.empty or end_rows.empty:
        raise ValueError("Start or end stop ID is not in the selected line 020 itinerary. Run the stops command.")
    start_seq = int(start_rows.iloc[0]["stop_seq"])
    end_seq = int(end_rows.iloc[0]["stop_seq"])
    if end_seq <= start_seq:
        raise ValueError("End stop must come later on the selected direction of itinerary 2702.")

    # Static route templates from the selected itinerary, one template per hop.
    templates = subset.sort_values("departure_time").drop_duplicates("segment_id", keep="first").set_index("from_stop_seq")
    qtotals = {"q10": 0.0, "q50": 0.0, "q90": 0.0}
    clocks = {name: departure for name in qtotals}
    previous = {name: 0.0 for name in qtotals}
    base_total = 0.0
    base_clock = departure
    route = []
    journey_legs = []
    total_hops = end_seq - start_seq
    for hop_number, seq in enumerate(range(start_seq, end_seq), start=1):
        if seq not in templates.index:
            raise ValueError(f"No data-backed hop for stop sequence {seq} -> {seq + 1}.")
        template = templates.loc[seq]
        if isinstance(template, pd.DataFrame):
            template = template.iloc[0]
        route.append({"stop_id": str(template["from_stop_id"]), "stop_name": str(template["from_stop_name"])})
        hop_departures = clocks.copy()

        # Use the most recent completed earlier bus traversal on this hop.
        history = subset[(subset["segment_id"] == template["segment_id"]) &
                         (subset["arrival_time"] <= clocks["q50"]) &
                         (subset["vehicle"].astype(str) != str(template["vehicle"]))]
        ahead_value = float(history.sort_values("arrival_time").iloc[-1][TARGET]) if not history.empty else meta["bus_ahead_fill"]
        hop_predictions = {}
        baseline_hop = None
        b_row = template.to_frame().T
        b_row["time_bin_5min"] = (base_clock.hour * 60 + base_clock.minute) // 5
        b_row["hour"] = base_clock.hour
        b_row["is_weekend"] = int(base_clock.weekday() >= 5)
        b_row["segment_id"] = template["segment_id"]
        b_row["departure_time"] = base_clock
        baseline_hop = float(_baseline(train, b_row)[0])
        for name, model in models.items():
            row = _query_feature(template, clocks[name], previous[name], ahead_value, train, meta)
            pred = float(_predict(model, row, meta["features"], meta["categories"])[0])
            if name == "q50":
                pred = baseline_hop + float(meta.get("journey_blend_alpha", 1.0)) * (pred - baseline_hop)
            else:
                pred = baseline_hop + float(meta.get("journey_blend_alpha", 1.0)) * (pred - baseline_hop)
            hop_predictions[name] = pred
            qtotals[name] += pred
            previous[name] = pred
            clocks[name] += pd.to_timedelta(pred, unit="s")

        journey_legs.append({
            "hop": hop_number,
            "from_stop_id": str(template["from_stop_id"]),
            "from_stop_name": str(template["from_stop_name"]),
            "to_stop_id": str(template["to_stop_id"]),
            "to_stop_name": str(template["to_stop_name"]),
            "departure_time": hop_departures["q50"].isoformat(sep=" ", timespec="seconds"),
            "predicted_seconds": hop_predictions["q50"],
            "p10_arrival": clocks["q10"].isoformat(sep=" ", timespec="seconds"),
            "predicted_arrival": clocks["q50"].isoformat(sep=" ", timespec="seconds"),
            "p90_arrival": clocks["q90"].isoformat(sep=" ", timespec="seconds"),
            "elapsed_p10_minutes": qtotals["q10"] / 60,
            "elapsed_minutes": qtotals["q50"] / 60,
            "elapsed_p90_minutes": qtotals["q90"] / 60,
        })
        if progress_callback is not None:
            progress_callback({
                "current_hop": hop_number,
                "total_hops": total_hops,
                "from_stop_name": str(template["from_stop_name"]),
                "to_stop_name": str(template["to_stop_name"]),
            })

        base_total += baseline_hop
        base_clock += pd.to_timedelta(baseline_hop, unit="s")

    route.append({"stop_id": str(end_rows.iloc[0]["stop_id"]), "stop_name": str(end_rows.iloc[0]["stop_name"])})
    output = {
        "line": LINE_CODE,
        "itinerary": ITINERARY_ID,
        "departure": departure.isoformat(sep=" ", timespec="minutes"),
        "route": route,
        "legs": journey_legs,
        "predicted_seconds": qtotals["q50"],
        "predicted_minutes": qtotals["q50"] / 60,
        "range_p10_p90_minutes": [qtotals["q10"] / 60, qtotals["q90"] / 60],
        "historical_average_minutes": base_total / 60,
        "predicted_arrival": (departure + pd.to_timedelta(qtotals["q50"], unit="s")).isoformat(sep=" ", timespec="seconds"),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Line 020 passenger journey time prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Extract compact data and create chronological splits")
    sub.add_parser("evaluate", help="Fit LightGBM and compare it with the historical baseline")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "evaluate":
        evaluate()


if __name__ == "__main__":
    main()
