# Milestone 1: Dwell Time Prototype & Minimum Working Example

**Author:** Vishal Singh  
**Date:** 01 October 2026  
**Script:** [`simple_mwe.py`](simple_mwe.py) (~1 second runtime)  
**Browser Demo:** [`prototype.html`](prototype.html) (interactive animated simulation)

---

## Why I built this prototype

In our team meeting on 28 September 2026, our mentor asked us to answer a fundamental question:  
**Can we reliably calculate bus stop dwell times (time spent boarding passengers) from low-frequency GPS tracking data, and does it actually improve arrival time predictions?**

On 1 October 2026, I built and presented this working prototype to the team. It proved two important things:
1. We can cleanly separate station dwell time from on-road driving time by placing a **30-meter stop zone** around each stop.
2. The prototype reports a reduction in arrival prediction error from **29.5 seconds to 25.2 seconds** (a **14.4% reduction**). This is an early, single-route demonstration result; the script's calculation uses one vehicle's trip and should not be treated as a network-wide accuracy result.

---

## Files in this folder

| File | What It Does | How to Run |
| :--- | :--- | :--- |
| **[`simple_mwe.py`](simple_mwe.py)** | Python script that loads Curitiba Route 021, calculates dwell times via constrained optimization, and verifies ETA accuracy. | `python "Progress/1_Dwell Time MWE & Prototype – 01 Oct 2026/simple_mwe.py"` |
| **[`prototype.html`](prototype.html)** | Interactive browser animation showing the bus driving along stops, waiting inside stop zones, and continuing along the route. | Double-click to open in any browser |
| **[`FLOWCHART.md`](FLOWCHART.md)** | Step-by-step diagram showing how raw GPS pings are converted into separated dwell and moving times. | View in VS Code or GitHub |
| **[`data/`](data/)** | Bundled sample Parquet files for Route 021 (Anti-Horario) so the script runs instantly with zero external dependencies. | Used automatically by `simple_mwe.py` |

---

## How the algorithm works (The Math)

The core challenge with low-frequency bus GPS pings (arriving every 15 to 30 seconds) is that a bus might arrive at a stop between two pings. We cannot just look at speedometer readings.

Here is the 4-step method I implemented to solve this:

### 1. Cumulative Route Distance
First, we calculate the cumulative road distance along the entire route:
$$\text{dist\_m}[s+1] = \text{dist\_m}[s] + \text{next\_stop\_delta\_s}[s]$$
For Route 021 Anti-Horario, the route spans **113 stops across 38.1 kilometers**.

### 2. The 30-Meter Platform Zone
Around every bus stop, I placed a physical platform zone of length $2G = 30\text{ meters}$ (15m before the stop, 15m after the stop).  
The physical on-road moving distance between stop $s$ and stop $s+1$ is then:
$$d_{\text{moving}}[s] = \max(10.0, \, \text{dist\_m}[s+1] - \text{dist\_m}[s] - 30.0)$$

### 3. Physical Speed Constraints
A city bus cannot drive at infinite speed. Assuming a maximum realistic bus speed of $V_{\max} = 20.0\text{ m/s}$ ($\approx 72\text{ km/h}$), the minimum moving time between stops must be:
$$\text{min\_moving\_time}[s] = \frac{d_{\text{moving}}[s]}{20.0}$$

### 4. Constrained Optimization (Trajectory Resampling)
Using the L-BFGS-B optimizer, we solve for moving times $TT_s$ and stop dwell times $ST_s$:
$$\min_{\mathbf{p}} \sum_{s=1}^S \left(\hat{t}_s - t_s^{\text{observed}}\right)^2 + 0.5 \sum_{s=1}^S \left(ST_s - 12.0\right)^2$$
* **Subject to physical bounds:**
  * $TT_s \ge \text{min\_moving\_time}[s]$
  * $0.0 \le ST_s \le 60.0\text{ seconds}$
* The regularization term $0.5 \sum (ST_s - 12.0)^2$ anchors low-frequency pings around the historical average (~12s) so noise doesn't blow up the estimate.

---

## Key Results (Route 021 Anti-Horario)

* **Average Dwell Time per Stop:** **11.9 seconds**
* **Trip Breakdown:**
  * **81.0%** of total trip time is spent driving on roads.
  * **19.0%** of total trip time is spent stopped at stations.
* **Accuracy Comparison:**
  * Baseline ETA error (without dwell time): **29.5 seconds**
  * Smart ETA error (with dwell time): **25.2 seconds**
  * **Reported error reduction:** **14.4%**

These figures are the prototype's reported result. The script fits dwell and moving times to the observed trip, then evaluates predictions on segments from that same trip. It does not use a separate held-out test set, so the result is not an independent estimate of future accuracy.

---

## How this feeds into our next milestones

The dwell time extracted here became a core building block for everything that followed:
* **Milestone 2:** Passed as `dwell_time_sec = 11.9s` to separate pure road driving time: `net_moving_sec = travel_time - dwell_time`.
* **Milestone 4 & Master Dataset:** Calibrated across different bus types (~10–12s for tube stations with level boarding vs ~18–22s for curbside cash boarding).
* **Milestone 5:** Tested as an input feature in baseline models. Later ablation work showed that the dwell feature should be assessed carefully because it is estimated and may be nearly constant.
