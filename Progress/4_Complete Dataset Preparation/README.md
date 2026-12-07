# Milestone 4: Date-Aware Multi-Line Dataset Preparation

**Author:** Vishal Singh  
**Date:** November 2026  
**Pipeline Script:** [`build_2020_complete_dataset.py`](build_2020_complete_dataset.py) (1,049 lines)  
**Master Compiler:** [`Code/03_Complete_Compiled_Curitibia Bus Data.py`](../../Code/03_Complete_Compiled_Curitibia%20Bus%20Data.py)  
**Baseline 2020 Dataset (script output):** `Datasets/Processed/2020_Baseline/2020_complete_segment_features.parquet` (generated locally when running `build_2020_complete_dataset.py`)  
**Master All-Years Dataset:** `Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet` (525.6M rows, 14.68 GB)

---

## Why I built this milestone

Between 2017 and 2026, the transit authority in Curitiba periodically updated bus routes, re-routed lines around road construction, and renamed or relocated stops. 

If you take a GPS ping from 2022 and join it against a static 2017 bus map, you get **route drift** — the coordinates don't match, and distance calculations break.

In Milestone 4, I built a date-aware pipeline that:
1. Ingests all three Curitiba transit tables (`bus_tracking`, `bus_itineraries`, and `bus_lines`).
2. Joins GPS tracking for each operational day with the **exact route layout from that identical date**.
3. Incorporates vehicle categories (Feeder vs Express BRT) and bus livery colors to account for different boarding mechanics.

---

## What `bus_lines` Adds to the Digital Twin

When I joined the `bus_lines` table into our pipeline, it unlocked two critical real-world transit mechanisms:

### 1. Boarding Mechanics by Service Category
Dwell times vary dramatically depending on the type of station:
* **`EXPRESSO` / `LIGEIRÃO` (Red BRT):** Uses raised glass tube stations (*estações tubo*) where passengers pay before boarding. When the bus pulls up, multiple wide doors open and boarding takes just **10 to 12 seconds**.
* **`ALIMENTADOR` (Orange Feeder):** Regular street-level buses where passengers climb steps. Boarding takes **18 to 22 seconds**.
* **Payment Friction:** Routes marked `card_only == 'S'` eliminate delays caused by passengers paying cash and waiting for physical change.

### 2. Corridor Physics: Dedicated Busways vs Mixed Traffic
Bus colors in Curitiba reflect right-of-way priority:
* **`VERMELHA` (Red):** Runs in central, dedicated bus-only lanes (*canaletas exclusivas*) with traffic-light priority.
* **`VERDE` (Green) / `AMARELA` (Yellow) / `LARANJA` (Orange):** Operates on standard streets alongside regular car traffic and is vulnerable to peak-hour traffic jams.

---

## Deliverables in this Milestone

| Deliverable | Location | Size / Rows | Description |
| :--- | :--- | :---: | :--- |
| **2020 Baseline Dataset** | `Datasets/Processed/2020_Baseline/2020_complete_segment_features.parquet` | 97.9 MB (15.15M rows) | Full calendar year 2020 for lines 020 and 021, used for initial baseline testing. |
| **Master Unified Dataset** | `Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet` | **14.68 GB** (**525.6M rows**) | Multi-year dataset with date-aware route layouts across 1,224 operational days (38 features). The number of line codes varies by date and across the full history. |
| **Dataset Analysis Guide** | [`COMPLETE_DATASET_ANALYSIS.md`](../../COMPLETE_DATASET_ANALYSIS.md) | Markdown | Complete plain-English breakdown of all 38 columns (raw vs engineered). |

---

## How to Load and Stream the Data Safely

Because the master compiled file is 14.68 GB, loading the whole file at once with `pandas.read_parquet()` will consume ~50 GB of RAM. Always stream row groups with `pyarrow`:

```python
import pyarrow.parquet as pq

# 1. Open the file handle
file_path = "Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet"
pf = pq.ParquetFile(file_path)

# 2. Read 1 full day of operations into memory in ~0.5s (~120 MB RAM):
cols = ['departure_time', 'vehicle', 'line_code', 'distance_m', 'dwell_time_sec', 'travel_time_sec']
df_day = pf.read_row_group(0, columns=cols).to_pandas()

print(f"Loaded {len(df_day):,} records for {df_day['departure_time'].iloc[0].strftime('%Y-%m-%d')}")
```
