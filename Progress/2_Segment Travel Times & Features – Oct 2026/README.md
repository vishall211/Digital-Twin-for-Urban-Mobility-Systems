# Milestone 2: 5-Minute Road Segment Features

**Author:** Vishal Singh  
**Date:** 07 October 2026  
**Script:** [`extract_segment_features.py`](extract_segment_features.py)  
**Output Dataset:** `segment_features_5min.parquet` (549 runs, ~46 KB)
**Sample Preview:** [`segment_features_sample.csv`](segment_features_sample.csv) (100 rows)

---

## Why I built this milestone

In our team meeting on 1 October 2026, our mentor pointed out an important limitation: predicting arrival times across an entire 38-kilometer bus route as one single number is too coarse. Traffic changes constantly along different parts of the city and at different times of day.

To solve this, I built a feature extraction pipeline that:
1. Slices bus routes into consecutive **stop-to-stop road segments**.
2. Discretizes the 24-hour day into **288 five-minute time slots**.
3. Calculates a **traffic congestion index** to capture morning and evening rush-hour delays.

---

## Files in this folder

| File | Type | What It Does |
| :--- | :--- | :--- |
| **[`extract_segment_features.py`](extract_segment_features.py)** | Python Script | Cuts bus runs into stop-to-stop links, calculates speeds, separates dwell time, assigns 5-minute bins, and computes congestion indices. |
| **`segment_features_5min.parquet`** | Parquet (~46 KB) | Complete tabular feature dataset for initial prototype testing. |
| **[`segment_features_sample.csv`](segment_features_sample.csv)** | CSV (~15 KB) | 100-row preview for quick visual inspection in Excel or VS Code. |

---

## Engineering Details: How the features are calculated

Here is the exact logic I implemented to create these road segment features:

### 1. Segment Validation Filter
To ensure we only train on clean data, a segment traversal is kept only if:
$$\Delta \text{seq} = 1, \quad 10.0\text{s} \le \Delta t \le 600.0\text{s}, \quad d_m > 0$$
This filters out rows that fail the checks. It may remove GPS gaps or corrupted records, but does not identify every depot turnaround by itself.

### 2. Net Moving Time vs Dwell Time
Using the dwell time extracted in Milestone 1 ($11.9\text{s}$), we isolate pure road driving time:
$$\text{net\_moving\_sec} = \max(1.0, \, \text{round}(\Delta t - 11.9, \, 1))$$

### 3. 5-Minute Time Interval Binning ($0 \dots 287$)
I discretized the 24-hour day into 288 five-minute bins:
$$\text{time\_bin\_5min} = \left\lfloor \frac{\text{hour} \times 60 + \text{minute}}{5} \right\rfloor \in [0, 287]$$
* For example, a bus departing at $07:12$ gets mapped to bin $\lfloor (7 \times 60 + 12) / 5 \rfloor = \mathbf{86}$ (the 07:10–07:15 window).

### 4. Rush Hour Classification
$$\text{is\_peak\_hour} = \begin{cases} 1 & \text{if } (07:00 \le t \le 09:30) \text{ or } (17:00 \le t \le 19:30) \\ 0 & \text{otherwise (Off-Peak)} \end{cases}$$

### 5. Congestion Index (Traffic Multiplier)
To measure whether traffic is moving normally or stuck in a jam:
$$\text{congestion\_index} = \frac{\text{observed travel time}}{\text{historical average travel time on this segment}}$$
* An index of **$1.0$** means traffic is moving at normal historical speed.
* An index of **$1.5$** means the bus is taking 50% longer than usual (traffic jam).
* An index of **$0.8$** means free-flowing, faster-than-average traffic.

This index uses the observed segment travel time, so it is only available after the trip. It is useful for describing past traffic, but must not be used as an input when predicting that same trip's travel time.

---

## Prototype Results (Route 021 Anti-Horario)

* **Samples Extracted:** **549 segment traversals** across 112 unique road segments.
* **Speed Variations:**
  * Evening rush hour average speed dropped to **~19 km/h**.
  * Off-peak and morning speeds averaged **~30 km/h**.
* **Runtime:** The entire feature extraction script runs in **under 2 seconds**, proving that the pipeline logic is fast and ready to scale.
