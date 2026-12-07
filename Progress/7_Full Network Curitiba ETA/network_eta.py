"""Milestone 7: stream full Curitiba history and fit a shared network ETA model.

Run from the repository root:
  .venv/bin/python "Progress/7_Full Network Curitiba ETA/network_eta.py" prepare
  .venv/bin/python "Progress/7_Full Network Curitiba ETA/network_eta.py" evaluate

The 15 GB source is scanned row-group by row-group. Training uses bounded
per-line reservoirs so the full network is represented without loading the
525M-row master table into memory.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "results"
MODELS = HERE / "models"
SAMPLE_LIMIT = {"train": 6000, "validation": 1500, "test": 1500}
SEED = 42
TARGET = "travel_time_sec"
CAT = ["line_code", "itinerary_id", "service_category", "direction"]
NUM = ["distance_m", "from_stop_seq", "time_bin_5min", "day_index",
       "is_weekend", "is_peak_hour", "prev_travel_time_sec"]
FEATURES = CAT + NUM
COLS = ["service_date", "vehicle", "line_code", "itinerary_id", "service_category",
        "direction", "from_stop_seq", "to_stop_seq", "distance_m", "departure_time",
        "arrival_time", "travel_time_sec", "time_bin_5min", "day_index", "is_weekend",
        "is_peak_hour", "is_interpolated"]


def make_dirs():
    for path in (DATA, OUT, MODELS):
        path.mkdir(parents=True, exist_ok=True)


def date_splits(pf: pq.ParquetFile):
    dates = []
    ix = pf.schema_arrow.get_field_index("service_date")
    for i in range(pf.num_row_groups):
        st = pf.metadata.row_group(i).column(ix).statistics
        if st:
            dates.append(str(st.min)[:10])
    dates = sorted(set(dates))
    a, b = int(len(dates) * .70), int(len(dates) * .85)
    return {d: ("train" if i < a else "validation" if i < b else "test")
            for i, d in enumerate(dates)}, dates


def add_run_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["service_date", "vehicle", "line_code", "itinerary_id",
                         "departure_time", "from_stop_seq"], kind="stable").copy()
    keys = ["service_date", "vehicle", "line_code", "itinerary_id"]
    grouped = df.groupby(keys, sort=False, observed=True)
    prev_seq, prev_arr = grouped["to_stop_seq"].shift(), grouped["arrival_time"].shift()
    starts = prev_seq.ne(df["from_stop_seq"]) | prev_arr.ne(df["departure_time"])
    starts |= grouped.cumcount().eq(0)
    run = starts.groupby([df[k] for k in keys], sort=False).cumsum()
    df["run_id"] = (df.service_date.astype(str) + "_" + df.vehicle.astype(str) + "_" +
                    df.line_code.astype(str) + "_" + df.itinerary_id.astype(str) + "_" + run.astype(str))
    df["prev_travel_time_sec"] = df.groupby("run_id", sort=False)[TARGET].shift().fillna(0.0)
    return df


def prepare():
    make_dirs()
    if not MASTER.exists():
        raise FileNotFoundError(f"Missing compiled dataset: {MASTER}")
    pf = pq.ParquetFile(MASTER)
    split_for, dates = date_splits(pf)
    # Keep bounded, uniform row reservoirs per line and split. Within each day
    # every row in a batch is eligible; reservoir replacement preserves date
    # coverage while giving larger service days proportionally more influence.
    reservoirs: dict[tuple[str, str], pd.DataFrame] = {}
    seen: dict[tuple[str, str], int] = {}
    rng = np.random.default_rng(SEED)
    row_count = {s: 0 for s in SAMPLE_LIMIT}
    for rg in range(pf.num_row_groups):
        day = pf.read_row_group(rg, columns=COLS).to_pandas()
        if day.empty:
            continue
        day["service_date"] = pd.to_datetime(day.service_date, errors="coerce").dt.strftime("%Y-%m-%d")
        day["line_code"] = day.line_code.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(3)
        day["itinerary_id"] = day.itinerary_id.astype(str)
        day["departure_time"] = pd.to_datetime(day.departure_time, errors="coerce")
        day["arrival_time"] = pd.to_datetime(day.arrival_time, errors="coerce")
        day[TARGET] = pd.to_numeric(day[TARGET], errors="coerce")
        day["distance_m"] = pd.to_numeric(day.distance_m, errors="coerce")
        day = day.dropna(subset=["service_date", "vehicle", "departure_time", "arrival_time", TARGET, "distance_m"])
        day = day[(day.to_stop_seq == day.from_stop_seq + 1) & day[TARGET].between(5, 600) & (day.distance_m > 0)]
        if day.empty:
            continue
        day = add_run_features(day)
        for service_date, date_group in day.groupby("service_date", sort=False):
            split = split_for.get(service_date)
            if split is None:
                continue
            limit = SAMPLE_LIMIT[split]
            for line, batch in date_group.groupby("line_code", sort=False):
                key = (split, str(line))
                prior = reservoirs.get(key)
                n_seen = seen.get(key, 0)
                new_n = len(batch)
                cap = min(limit, n_seen + new_n)
                old_keep = min(len(prior) if prior is not None else 0,
                               int(round(cap * n_seen / max(n_seen + new_n, 1))))
                new_keep = cap - old_keep
                if old_keep and prior is not None:
                    old = prior.iloc[rng.choice(len(prior), old_keep, replace=False)]
                else:
                    old = batch.iloc[:0]
                if new_keep:
                    new = batch.iloc[rng.choice(len(batch), min(new_keep, len(batch)), replace=False)]
                else:
                    new = batch.iloc[:0]
                reservoirs[key] = pd.concat([old, new], ignore_index=True)
                seen[key] = n_seen + new_n
                row_count[split] += new_n
        if (rg + 1) % 100 == 0:
            print(f"Scanned {rg + 1}/{pf.num_row_groups} row groups; retained "
                  f"{sum(map(len, reservoirs.values())):,} representative hops", flush=True)

    summary = {"source_rows": int(pf.metadata.num_rows), "row_groups": int(pf.num_row_groups),
               "service_dates": len(dates), "lines": len({line for _, line in reservoirs}),
               "routes": int(sum(1 for _ in [])), "rows_seen_after_cleaning": row_count,
               "reservoir_rows": {}, "date_ranges": {}, "reservoir_limit_per_line": SAMPLE_LIMIT}
    route_keys = set()
    for split in SAMPLE_LIMIT:
        frames = [reservoirs[(split, line)] for s, line in reservoirs if s == split]
        data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if data.empty:
            raise RuntimeError(f"No sampled records for {split} split")
        route_keys.update(zip(data.line_code.astype(str), data.itinerary_id.astype(str)))
        for col in CAT:
            data[col] = data[col].fillna("UNKNOWN").astype(str)
        data.to_parquet(DATA / f"{split}.parquet", index=False, compression="snappy")
        summary["reservoir_rows"][split] = len(data)
        split_dates = sorted(data.service_date.astype(str).unique())
        summary["date_ranges"][split] = [split_dates[0], split_dates[-1], len(split_dates)]
    summary["routes"] = len(route_keys)
    (OUT / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def feature_frame(df, categories):
    x = df[FEATURES].copy()
    for col in CAT:
        values = x[col].fillna("UNKNOWN").astype(str)
        values = values.where(values.isin(categories[col]), "__UNKNOWN__")
        x[col] = pd.Categorical(values, categories=categories[col])
    for col in NUM:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype("float32")
    return x


def make_baseline(train, data):
    train = train.copy()
    data = data.copy()
    train["hour"] = (pd.to_numeric(train["time_bin_5min"], errors="coerce") // 12).astype("Int16")
    data["hour"] = (pd.to_numeric(data["time_bin_5min"], errors="coerce") // 12).astype("Int16")
    group_cols = ["line_code", "itinerary_id", "from_stop_seq", "time_bin_5min", "is_weekend"]
    fallback_cols = [["line_code", "itinerary_id", "from_stop_seq", "hour"],
                     ["line_code", "itinerary_id", "from_stop_seq"], ["line_code", "from_stop_seq"]]
    stats = [train.groupby(group_cols, observed=True)[TARGET].mean()]
    stats += [train.groupby(cols, observed=True)[TARGET].mean() for cols in fallback_cols]
    result = np.full(len(data), train[TARGET].mean(), dtype=float)
    key = pd.MultiIndex.from_frame(data[group_cols])
    result[:] = stats[0].reindex(key).to_numpy(float)
    for cols, stat in zip(fallback_cols, stats[1:]):
        missing = ~np.isfinite(result)
        if missing.any():
            keys = pd.MultiIndex.from_frame(data.loc[missing, cols])
            result[missing] = stat.reindex(keys).to_numpy(float)
    result[~np.isfinite(result)] = float(train[TARGET].mean())
    return np.clip(result, 0, 600)


def metrics(y, pred):
    return {"mae_sec": float(mean_absolute_error(y, pred)),
            "medae_sec": float(median_absolute_error(y, pred)),
            "rmse_sec": float(math.sqrt(mean_squared_error(y, pred)))}


def evaluate():
    make_dirs()
    train, valid, test = [pd.read_parquet(DATA / f"{s}.parquet") for s in ("train", "validation", "test")]
    categories = {c: sorted(train[c].fillna("UNKNOWN").astype(str).unique().tolist()) + ["__UNKNOWN__"] for c in CAT}
    model = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=.04,
        num_leaves=31, max_depth=-1, min_child_samples=80, reg_lambda=2.0,
        subsample=.8, subsample_freq=1, colsample_bytree=.85, random_state=SEED,
        n_jobs=4, verbosity=-1)
    model.fit(feature_frame(train, categories), train[TARGET].astype(float), categorical_feature="auto",
              eval_X=feature_frame(valid, categories), eval_y=valid[TARGET].astype(float),
              callbacks=[lgb.early_stopping(40, verbose=False)])
    joblib.dump(model, MODELS / "network_lightgbm.joblib")
    pred = np.clip(model.predict(feature_frame(test, categories)), 0, 600)
    baseline = make_baseline(train, test)
    y = test[TARGET].to_numpy(float)
    rows = []
    for name, values in (("historical_route_time_baseline", baseline), ("network_lightgbm", pred)):
        rows.append({"scope": "held_out_hops", "method": name, "sample_count": len(y), **metrics(y, values)})
    detail = test[["service_date", "line_code", "itinerary_id", "from_stop_seq", "is_interpolated", TARGET]].copy()
    detail["baseline_sec"], detail["prediction_sec"] = baseline, pred
    per_line = []
    for line, group in detail.groupby("line_code", sort=False):
        per_line.append({"line_code": line, "sample_count": len(group),
                         "baseline_mae_sec": mean_absolute_error(group[TARGET], group.baseline_sec),
                         "model_mae_sec": mean_absolute_error(group[TARGET], group.prediction_sec)})
    per_line = pd.DataFrame(per_line).sort_values("sample_count", ascending=False)
    per_line.to_csv(OUT / "per_line_metrics.csv", index=False)
    detail.to_parquet(OUT / "test_predictions.parquet", index=False, compression="snappy")
    pd.DataFrame(rows).to_csv(OUT / "metrics_comparison.csv", index=False)
    metadata = {"model": "LightGBM L1 shared network hop model", "features": FEATURES,
                "categorical_features": CAT, "target": TARGET, "categories": categories,
                "best_iteration": int(model.best_iteration_ or model.n_estimators),
                "train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
                "lines_in_train": int(train.line_code.nunique()),
                "routes_in_train": int(train[["line_code", "itinerary_id"]].drop_duplicates().shape[0]),
                "seed": SEED}
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved model and metrics under {HERE}")


def predict_route(line_code: str, itinerary_id: str, start_seq: int, end_seq: int,
                  departure: str, previous_hop_sec: float = 0.0,
                  model=None, metadata=None, train=None):
    metadata = metadata or json.loads((MODELS / "metadata.json").read_text())
    model = model or joblib.load(MODELS / "network_lightgbm.joblib")
    train = train if train is not None else pd.read_parquet(DATA / "train.parquet")
    line_code, itinerary_id = str(line_code).zfill(3), str(itinerary_id)
    route = train[(train.line_code.astype(str) == line_code) &
                  (train.itinerary_id.astype(str) == itinerary_id)]
    if route.empty:
        raise ValueError("This line/itinerary has no training examples in the prepared history.")
    templates = route.groupby("from_stop_seq", observed=True).agg(
        distance_m=("distance_m", "median"), service_category=("service_category", lambda s: s.mode().iloc[0]),
        direction=("direction", lambda s: s.mode().iloc[0])).sort_index()
    if start_seq < int(templates.index.min()) or end_seq > int(templates.index.max()) + 1 or end_seq <= start_seq:
        raise ValueError(f"Choose a valid forward stop range {templates.index.min()}..{templates.index.max()+1}.")
    clock = datetime.strptime(departure, "%Y-%m-%d %H:%M")
    previous = float(previous_hop_sec)
    legs = []
    for seq in range(start_seq, end_seq):
        if seq not in templates.index:
            raise ValueError(f"No training template for route hop at stop sequence {seq}.")
        item = templates.loc[seq]
        minute, time_bin = clock.hour * 60 + clock.minute, (clock.hour * 60 + clock.minute) // 5
        row = {"line_code": line_code, "itinerary_id": itinerary_id,
               "service_category": str(item.service_category), "direction": str(item.direction),
               "distance_m": float(item.distance_m), "from_stop_seq": int(seq),
               "time_bin_5min": int(time_bin), "day_index": int(clock.weekday()),
               "is_weekend": int(clock.weekday() >= 5),
               "is_peak_hour": int(420 <= minute <= 570 or 1020 <= minute <= 1170),
               "prev_travel_time_sec": previous}
        pred = float(np.clip(model.predict(feature_frame(pd.DataFrame([row]), metadata["categories"]))[0], 0, 600))
        legs.append({"from_stop_seq": seq, "to_stop_seq": seq + 1, "departure": clock.isoformat(" ", timespec="minutes"),
                     "distance_m": float(item.distance_m), "predicted_seconds": pred})
        previous = pred
        clock += timedelta(seconds=pred)
    total = sum(x["predicted_seconds"] for x in legs)
    return {"line_code": line_code, "itinerary_id": itinerary_id,
            "departure": departure, "start_seq": start_seq, "end_seq": end_seq,
            "predicted_travel_seconds": round(total, 1),
            "predicted_arrival": (datetime.strptime(departure, "%Y-%m-%d %H:%M") + timedelta(seconds=total)).isoformat(" ", timespec="seconds"),
            "legs": legs}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("evaluate")
    route = sub.add_parser("predict-route")
    route.add_argument("--line", required=True)
    route.add_argument("--itinerary", required=True)
    route.add_argument("--start-seq", type=int, required=True)
    route.add_argument("--end-seq", type=int, required=True)
    route.add_argument("--departure", required=True, help="Local time, YYYY-MM-DD HH:MM")
    route.add_argument("--previous-hop-sec", type=float, default=0.0)
    args = parser.parse_args()
    start = time.perf_counter()
    if args.command == "prepare":
        prepare()
    elif args.command == "evaluate":
        evaluate()
    else:
        result = predict_route(args.line, args.itinerary, args.start_seq, args.end_seq,
                               args.departure, args.previous_hop_sec)
        print(json.dumps(result, indent=2))
    print(f"Elapsed: {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
