# Curitiba Bus Dataset: Full Analysis & Feature Guide

**Author:** Vishal Singh  
**Project:** Digital Twin for Urban Mobility Systems  
**Master Dataset File (created locally; not included in Git):** `Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet`
**Raw Data Directory (downloaded locally; not included in Git):** `Datasets/CuritibaResearch_Bus-linear-interpolation/`

---

## Why I wrote this guide

When you first open this project, the dataset can feel overwhelming. We are dealing with over **525 million bus stop transitions** across **1,224 days of operations**, spanning multiple years.

I wrote this document to explain our data setup in plain, simple English:
1. What came in the raw Hugging Face download (the 3 subfolders).
2. What features were already in the raw data vs what features I had to engineer myself.
3. Which features are numerical and which are categorical.
4. The key modeling mistakes to avoid so our models don't cheat or fail.

If you are joining this project or running your own models on this data, this document will give you the exact context you need.

---

## 1. What does one row in our dataset actually mean?

Before diving into tables and schemas, here is the core concept:

Every single row in our master compiled dataset represents **one bus moving from one stop to the next stop**:

$$\text{Bus Leaves Stop A} \xrightarrow{\quad \text{travel\_time\_sec (seconds)} \quad} \text{Bus Arrives at Stop B}$$

* **Our main prediction target (`travel_time_sec`):** The number of seconds the bus takes to travel from Stop A to Stop B.
* **The setting:** Curitiba, Brazil — famous worldwide for creating the Bus Rapid Transit (BRT) system with dedicated bus lanes and glass tube stations (*estações tubo*).

---

## 2. The Raw Data (What I downloaded from Hugging Face)

The raw data I downloaded from Hugging Face sits in `Datasets/CuritibaResearch_Bus-linear-interpolation/` (~4.97 GB total).

When you look inside that folder, it is not one big file. It is organized into **3 distinct subfolders**, partitioned by date (`YYYY/Month/DD-Month-YYYY/part-*.parquet`):

```
Datasets/CuritibaResearch_Bus-linear-interpolation/
├── bus_tracking/       (1,224 daily files, 7 columns)   --> Bus GPS arrival events at stops
├── bus_lines/          (1,303 daily files, 5 columns)   --> Line names, categories, and bus colors
└── bus_itineraries/    (1,303 daily files, 15 columns)  --> Stop coordinates, station types, and distance
```

Here is what each of the 3 raw subfolders contains:

### Folder 1: `bus_tracking` (7 columns)
This records whenever a bus arrives at a stop:
* `vehicle`: The bus fleet number (e.g. `BB609`).
* `line_code`: Route number (e.g. `020`).
* `itinerary_id`: Specific path variant of that route (e.g. `2703`).
* `event_timestamp`: The exact timestamp the bus hit the stop (e.g. `2022-03-02 10:21:47`).
* `id`: Stop ID.
* `seq`: Stop sequence order on this route (1st stop, 2nd stop, 3rd stop...).
* `generated`: A boolean flag created by the Hugging Face dataset author.
  * If `False`, it was a real, raw GPS ping from the bus hardware.
  * If `True`, the bus temporarily lost GPS signal, so the author used linear interpolation to fill in the missing point.

### Folder 2: `bus_lines` (5 columns)
This contains operational information about each route:
* `line_code`: Route code (e.g. `512`, `020`).
* `line_name`: Route name in Portuguese (e.g. `ITAMARATI`, `STA. QUITÉRIA`).
* `service_category`: The transit tier (e.g. `ALIMENTADOR`, `EXPRESSO`, `TRONCAL`, `INTERBAIRROS`).
* `color`: The bus paint color (e.g. `LARANJA`, `VERMELHA`, `AMARELA`, `VERDE`, `PRATA`).
* `card_only`: Payment type (`S` for card-only contactless, `N` if cash is also accepted).

### Folder 3: `bus_itineraries` (15 columns)
This is the GIS map table that tells us where stops and roads physically are:
* `line_code`, `itinerary_id`: Route identifiers.
* `id`, `next_stop_id`: ID of the current stop and the next stop.
* `name`: Stop name (e.g. `Praça Rui Barbosa`).
* `latitude`, `longitude`: GPS coordinates of the stop.
* `number`: Street door/location number.
* `line_way`: Route direction (`IDA` = outbound, `VOLTA` = inbound).
* `type`: Station type (`Estação Tubo` raised tube station vs regular curbside stop).
* `seq`, `max_seq`: Stop position and total stops on this route.
* `next_stop_latitude`, `next_stop_longitude`: Coordinates of the next stop.
* `next_stop_delta_s`: The physical road distance in meters to the next stop.

### Note on Missing Years (2021 and 2023)
If you try to filter or compile `--years 2021` or `--years 2023`, it will fail. When I inspected the raw folders, I found that the Hugging Face dataset author did not upload 2021 or 2023. The actual dates present across the 1,224 files are:
* **2017:** 315 days
* **2018:** 341 days
* **2019:** 337 days
* **2020:** 212 days
* **2022:** 4 sample days
* **2024:** 11 sample days
* **2025:** 2 sample days
* **2026:** 2 sample days

---

## 3. How I Built the Master Compiled Parquet File

In the raw data, the tracking pings were in one folder, stop distances were in a second folder, and route names/colors were in a third folder.

To make the data ready for machine learning, I wrote a master compilation pipeline (`Code/03_Complete_Compiled_Curitibia Bus Data.py`) that:
1. Matches consecutive stop pings for each vehicle to calculate the actual travel time (`travel_time_sec`).
2. Joins the GIS route distance (`distance_m`) and stop names from `bus_itineraries`.
3. Joins the route category (`service_category`) and bus livery (`bus_color`) from `bus_lines`.
4. Calculates dwell times, time-of-day bins, rush hour flags, and traffic congestion baselines.
5. Exports everything into a single 14.68 GB Parquet file:  
   `Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet`.

---

## 4. Raw Features vs Features I Engineered

Our final master file has **38 columns**. Here is the honest breakdown of what came directly from the raw tables versus what I developed across Milestones 1 to 4:

### A. The 18 Features Inherited Directly from Raw Tables
These came straight from the raw files (I joined and mapped them):

1. `vehicle` (from `bus_tracking.vehicle`)
2. `line_code` (from `bus_tracking.line_code`)
3. `itinerary_id` (from `bus_tracking.itinerary_id`)
4. `departure_time` (from `bus_tracking.event_timestamp` at departure stop)
5. `arrival_time` (from `bus_tracking.event_timestamp` at arrival stop)
6. `from_stop_id` (from `bus_tracking.id` / `bus_itineraries.id`)
7. `from_stop_seq` (from `bus_tracking.seq` / `bus_itineraries.seq`)
8. `is_interpolated` (from `bus_tracking.generated`, converted from bool to 0/1)
9. `line_name` (from `bus_lines.line_name`)
10. `service_category` (from `bus_lines.service_category`)
11. `bus_color` (from `bus_lines.color`)
12. `card_only` (from `bus_lines.card_only`)
13. `to_stop_id` (from `bus_itineraries.next_stop_id`)
14. `to_stop_seq` (from `bus_itineraries.seq + 1`)
15. `from_stop_name` (from `bus_itineraries.name` at departure)
16. `to_stop_name` (from `bus_itineraries.name` at arrival)
17. `direction` (from `bus_itineraries.line_way`: `IDA` or `VOLTA`)
18. `distance_m` (from `bus_itineraries.next_stop_delta_s`: physical road length in meters)

### B. The 20 Features I Developed & Engineered
These are the features I designed and added myself:

1. **`travel_time_sec`** (Core Target): `arrival_time` minus `departure_time` in seconds.
2. `trip_id` (Milestone 3): Groups consecutive stop rows into whole continuous bus trips across the day.
3. `segment_id` (Milestone 2): Unique edge ID connecting Stop A to Stop B (`from_stop_id_to_stop_id`).
4. `dwell_time_sec` (Milestone 1 & 4): Estimated passenger boarding time. In Milestone 1 (`simple_mwe.py`), this was solved via L-BFGS-B constrained trajectory resampling following Yang et al.; in the master compiler (`03_Complete_Compiled_Curitibia Bus Data.py`), it uses a fast category-based heuristic prior (`min(travel_time_sec * 0.35, adjusted_priors)` calibrated by `service_category` and `card_only`).
5. `net_moving_sec` (Milestone 1): Travel time minus dwell time.
6. `speed_kmh` (Milestone 1): Average commercial speed along the link ($(\text{distance} / \text{travel\_time}) \times 3.6$).
7. `service_date` (Milestone 4): Date string (`YYYY-MM-DD`).
8. `hour` (Milestone 2): Hour of departure ($0 \dots 23$).
9. `minute` (Milestone 2): Minute of departure ($0 \dots 59$).
10. `time_bin_5min` (Milestone 2): 288 daily 5-minute time slots ($0 \dots 287$).
11. `time_slot` (Milestone 2): 5-minute time window string (e.g. `10:15-10:20`).
12. `day_of_week` (Milestone 4): Name of the day (`Monday`, `Tuesday`, etc.).
13. `day_index` (Milestone 4): Day index ($0 = \text{Monday}, 6 = \text{Sunday}$).
14. `month` (Milestone 4): Calendar month ($1 \dots 12$).
15. `year` (Milestone 4): Year of operation.
16. `is_weekend` (Milestone 4): 1 for Saturday and Sunday, 0 for weekdays.
17. `is_peak_hour` (Milestone 2): 1 during morning rush (7:00–9:30 AM) and evening rush (5:00–7:30 PM).
18. `peak_period` (Milestone 2): Rush hour label (`Morning Peak (07:00-09:30)`, `Evening Peak (17:00-19:30)`, `Off-Peak`).
19. `segment_hist_mean_sec` (Milestone 4): Average travel time for that road segment within the compiled day/weekend group (recompute strictly on the training split before modeling to avoid leakage).
20. `congestion_index` (Milestone 2): Observed travel time divided by historical baseline.

---

## 5. Numerical vs Categorical Features (For Model Training)

When preparing features for machine learning or deep learning models, here is the exact classification of all 38 columns:

### Numerical Features (18 Columns)
*Values with numbers, times, distances, counts, or binary flags:*

| Feature Name | Unit / Range | Origin | Meaning |
| :--- | :---: | :---: | :--- |
| **`travel_time_sec`** | **Seconds ($5 - 600\text{s}$)** | **Developed** | **TARGET VARIABLE:** Time taken between stops |
| `distance_m` | Meters ($10 - 13,000\text{m}$) | Raw | Distance between stops |
| `dwell_time_sec` | Seconds ($0 - 22\text{s}$) | Developed | Passenger boarding time |
| `net_moving_sec` | Seconds | Developed | Travel time minus dwell time (*target-derived*) |
| `speed_kmh` | km/h | Developed | Vehicle speed on this link (*target-derived*) |
| `segment_hist_mean_sec` | Seconds | Developed | Historical average time on this link |
| `congestion_index` | Ratio ($1.0 = \text{normal}$) | Developed | Congestion multiplier (*target-derived*) |
| `from_stop_seq` | $1, 2, 3 \dots$ | Raw | Departure stop sequence number |
| `to_stop_seq` | $2, 3, 4 \dots$ | Raw | Arrival stop sequence number |
| `hour` | $0 \dots 23$ | Developed | Departure hour |
| `minute` | $0 \dots 59$ | Developed | Departure minute |
| `time_bin_5min` | $0 \dots 287$ | Developed | 5-minute daily time bin |
| `day_index` | $0 \dots 6$ | Developed | Day index ($0 = \text{Mon}, 6 = \text{Sun}$) |
| `month` | $1 \dots 12$ | Developed | Month number |
| `year` | $2017 \dots 2026$ | Developed | Year |
| `is_weekend` | $0 \text{ or } 1$ | Developed | Weekend indicator |
| `is_peak_hour` | $0 \text{ or } 1$ | Developed | Rush hour indicator |
| `is_interpolated` | $0 \text{ or } 1$ | Raw | 1 if GPS was interpolated, 0 if raw GPS |

### Categorical Features (20 Columns)
*Labels, IDs, names, and text that need one-hot encoding, label encoding, or PyTorch entity embeddings:*

| Feature Name | Example Value | Origin | Meaning |
| :--- | :--- | :---: | :--- |
| `trip_id` | `TRIP_2017_0000001` | Developed | Unique ID for each complete bus trip |
| `service_date` | `2017-01-26` | Developed | Date string |
| `vehicle` | `BA002`, `BB609` | Raw | Bus vehicle fleet ID |
| `line_code` | `342`, `203`, `500` | Raw | Route number |
| `line_name` | `BAIRRO ALTO / BOA VISTA` | Raw | Route name in Portuguese |
| `itinerary_id` | `1024-1` | Raw | Specific route path variation ID |
| `service_category`| `ALIMENTADOR`, `EXPRESSO` | Raw | Transit service tier |
| `bus_color` | `LARANJA`, `VERMELHA` | Raw | Bus livery color |
| `card_only` | `S`, `N` | Raw | Whether card-only (`S`) or cash accepted (`N`) |
| `direction` | `IDA`, `VOLTA` | Raw | Direction (Outbound vs Inbound) |
| `segment_id` | `1024_1025` | Developed | Unique road link ID connecting 2 stops |
| `from_stop_id` | `25001` | Raw | Departure stop ID |
| `to_stop_id` | `25002` | Raw | Arrival stop ID |
| `from_stop_name` | `Terminal Bairro Alto` | Raw | Departure stop name |
| `to_stop_name` | `Rua Alberico Flores` | Raw | Arrival stop name |
| `departure_time` | `2017-01-26 10:18:51` | Raw | Departure timestamp |
| `arrival_time` | `2017-01-26 10:19:18` | Raw | Arrival timestamp |
| `time_slot` | `10:15-10:20`, `07:30-07:35` | Developed | 5-minute time window |
| `day_of_week` | `Monday`, `Tuesday` | Developed | Day name |
| `peak_period` | `Morning Peak (07:00-09:30)`, `Off-Peak` | Developed | Rush hour category |

---

## 6. What the Real Numbers Tell Us (Key Findings)

Here are the practical facts about Curitiba transit based on analyzing the master dataset:

1. **How long does a bus take between two stops?**
   * **Median:** **53.5 seconds** (~0.9 minutes).
   * **Mean:** **97.3 seconds** (~1.6 minutes).
   * Most stops take between **35 seconds and 90 seconds**. If a row shows 3 seconds, it is GPS jitter; if it shows 45 minutes, the bus was parked at a terminal.

2. **How far apart are stops?**
   * **Median:** **312 meters**.
   * Most stops are between 230m and 430m apart, which is roughly a 3-to-4 minute walk for passengers.

3. **How fast do the buses move?**
   * **Average Speed:** **21.5 km/h** in regular street traffic.
   * On dedicated central busways (*canaletas*), red BRT express buses reach **40 to 55 km/h**.

4. **What do the bus colors mean?**
   * 🟧 **Orange (Alimentador - 35.7%):** Feeder buses connecting outer suburbs to terminals.
   * 🟩 **Green (Interbairros - 21.1%):** Circular routes connecting neighborhoods without entering downtown.
   * 🟨 **Yellow (Convencional - 19.8%):** Radial routes connecting inner neighborhoods to downtown.
   * 🟥 **Red (Expresso BRT - 10.2%):** Giant bi-articulated buses on dedicated central busways.
   * ⬜ **Silver (Linha Direta - 5.5%):** Fast express buses that only stop at select glass tube stations.

---

## 7. Modeling Rules (Things I Learned the Hard Way)

When you start training machine learning models on this data, please keep these 3 rules in mind:

### Rule 1: Watch out for Target Leakage!
Three columns in our dataset were calculated **using the actual travel time**:
* `net_moving_sec`
* `speed_kmh`
* `congestion_index`

If you feed these into a model as input features, your model will get a fake 99% accuracy because it is seeing the answer! **Always drop these 3 columns before training.**

### Rule 2: Never use random train/test split
Never use `train_test_split(..., shuffle=True)`.  
In the real world, a digital twin uses **yesterday's data** to predict **tomorrow's bus**. If you shuffle rows randomly, you leak future information into the past. Always split chronologically by date or by whole bus trips.

### Rule 3: Use the previous stop's travel time (`prev_travel_time_sec`)
In Milestone 5, I found that the single most useful feature for predicting the next stop's travel time is **how long that same bus took on the stop right before it**. If a bus was delayed by traffic at Stop 2, it is almost certainly going to be delayed at Stop 3.

---

## 8. Quick Python Code to Load the Data

Because the file is 14.7 GB, you should never run `pd.read_parquet(...)` on the entire file at once (it will run out of memory).

Instead, stream it one day at a time using `pyarrow.parquet.ParquetFile`:

```python
import pyarrow.parquet as pq

# 1. Open the file handle
file_path = "Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet"
pf = pq.ParquetFile(file_path)

print(f"Total days available: {pf.num_row_groups:,}")

# 2. Read 1 full day of operations into memory in ~0.5s (~120 MB RAM):
cols = ['departure_time', 'vehicle', 'line_code', 'distance_m', 'dwell_time_sec', 'travel_time_sec']
day_df = pf.read_row_group(0, columns=cols).to_pandas()

print(f"Loaded {len(day_df):,} records for {day_df['departure_time'].iloc[0].strftime('%Y-%m-%d')}")
print(day_df.head())
```
