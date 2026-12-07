# Milestone 3: Full-Scale Feature Dataset

**Author:** Vishal Singh  
**Date:** 12 October 2026  
**Script:** [`build_full_dataset.py`](build_full_dataset.py) (~8 seconds runtime)  
**Output Dataset:** `full_segment_features_5min.parquet` (118,386 samples, ~0.96 MB)
**Sample Preview:** [`full_segment_features_sample.csv`](full_segment_features_sample.csv) (100 rows)

---

## Why I built this milestone

In Milestone 2, I tested our feature extraction logic on a single test run (~549 rows). In Milestone 3, my goal was to scale that pipeline to process full raw AVL tracking files across multiple days and dozens of vehicles.

This provided our modeling team with a high-variance dataset capturing real-world traffic swings across morning rush, evening rush, and late-night conditions.

---

## Files in this folder

| File | Type | What It Does |
| :--- | :--- | :--- |
| **[`build_full_dataset.py`](build_full_dataset.py)** | Python Script | Automated extraction pipeline that reads raw tracking files, links stop geometry, extracts segment traversals, tags 5-minute bins, and exports Parquet/CSV files. |
| **`full_segment_features_5min.parquet`** | Parquet (~0.96 MB) | The full-scale dataset containing **118,386 segment traversal runs** across 88 unique bus vehicles and 112 road links. |
| **[`full_segment_features_sample.csv`](full_segment_features_sample.csv)** | CSV (~18 KB) | 100-row preview for quick visual inspection in Excel or VS Code. |

---

## Dataset Statistics & Traffic Patterns

Here is what the full-scale dataset captured across the Curitiba network:

| Metric | Full Scale Value | What It Means |
| :--- | :---: | :--- |
| **Total Traversal Samples** | **118,386** | Individual stop-to-stop bus journeys |
| **Unique Bus Vehicles** | **88 buses** | Captures driving variance across different drivers and vehicles |
| **Distinct Road Segments** | **112** | Complete circular coverage of Route 021 |
| **5-Minute Bins Covered** | **240 / 288 bins** | Captures morning rush, midday, evening rush, and late night |
| **Average Segment Length** | **340.3 meters** | Typical distance between consecutive stops |
| **Average Traversal Time** | **69.1 seconds** | Average duration to travel between stops |
| **Overall Average Speed** | **23.3 km/h** | Typical operating speed in urban traffic |

### Traffic Period Breakdown:
* **Morning Peak (07:00–09:30):** 968 traversals | Average Speed: **30.5 km/h** | Congestion Index: **0.75** (traffic flows relatively smoothly).
* **Evening Peak (17:00–19:30):** 15,721 traversals | Average Speed: **22.6 km/h** | Congestion Index: **1.01** (heavy traffic and queue spillovers).
* **Off-Peak:** 101,697 traversals | Average Speed: **23.3 km/h** | Congestion Index: **1.00** (normal baseline operations).

---

## How to Load and Split the Data in Python

Here is the Python snippet to load this dataset and perform a strict chronological split (to prevent temporal data leakage):

```python
import pandas as pd

# 1. Load the full feature dataset (118,386 samples)
df = pd.read_parquet("Progress/3_Full Scale Features & Preprocessing – Oct 2026/full_segment_features_5min.parquet")

# 2. Sort chronologically (CRITICAL: prevents temporal data leakage!)
df = df.sort_values("departure_time").reset_index(drop=True)

# 3. Chronological 70% Train / 30% Test split
split_idx = int(0.70 * len(df))
train_df = df.iloc[:split_idx].copy()
test_df  = df.iloc[split_idx:].copy()

print(f"Train samples: {len(train_df):,} | Test samples: {len(test_df):,}")
```
