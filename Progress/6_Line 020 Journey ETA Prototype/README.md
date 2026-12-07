# Milestone 6: Line 020 Journey ETA

Milestone 6 is a journey-ETA prototype for one Curitiba route: line `020`, itinerary `2702`. It uses historical data; it does not read live bus positions or live traffic.

## Run the demo

The compiled Curitiba dataset and the model files must be available first. If the model files are missing, prepare the route data and train the models:

```bash
.venv/bin/python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" prepare
.venv/bin/python "Progress/6_Line 020 Journey ETA Prototype/prototype.py" evaluate
```

Then double-click [`Start ETA GUI.command`](Start%20ETA%20GUI.command) on macOS. The page lets you choose boarding and destination stops, a date, and a departure time. Click **Run demo** to see a calculation progress bar, journey estimate, predicted stop-by-stop times, and a table. The progress bar reports which hop the model is calculating; it is not live bus tracking.

## Data and model

The preparation step scans the compiled Parquet file one row group at a time and keeps line `020`, itinerary `2702`. In the saved run, it produced 3,022,001 usable hops from 562 service dates, with 180 vehicles represented.

The chronological splits contain 2,004,922 training hops, 498,237 validation hops, and 518,842 test hops. Model and blend choices are selected using training and validation data; final results are reported on the held-out test dates.

The model predicts one stop-to-stop travel time at a time, then feeds its predictions forward to estimate a journey. It uses distance, route segment, time and calendar fields, stop sequence, and previous-hop information. It does not use `dwell_time_sec` as an input. That field is an estimate, is often nearly constant, and does not measure how long passengers actually boarded. The model predicts the observed time from one stop to the next directly; subtracting an unreliable dwell estimate could make that prediction worse. Milestone 1 tested dwell time separately, but that experiment is not part of this final ETA model. At the boarding stop, the previous-hop input starts at zero. For later stops, the model uses its own previous prediction; it does not know the bus's actual current position or travel time.

## Saved results

On 518,842 held-out hops, LightGBM MAE was **21.24 seconds**, compared with **23.24 seconds** for the historical baseline. When simulating 2,216 complete trips from the start of the route, LightGBM MAE was **380.84 seconds** and the historical baseline MAE was **727.63 seconds**.

The summed P10–P90 range covered the test trips, but its average width was about **101.5 minutes**. That range is too wide to present as a precise passenger promise.

See `results/metrics_comparison.csv`, `results/feature_ablation.csv`, and `results/three_failure_cases.csv` for the saved evaluation details.

## Model comparison

[`shared_model_comparison.ipynb`](shared_model_comparison.ipynb) compares Milestone 5 model types and Milestone 6 models on the same 30,276 held-out hops. Most methods use the same 192,302 fit rows; the exact RBF-SVR uses 10,000 rows to keep training time manageable. Feature inputs differ by model, so this compares complete model pipelines, not algorithms with identical inputs.

The lowest MAEs in that shared comparison were Random Forest (16.50 sec), LightGBM (17.03 sec), GBDT (17.24 sec), and Trip LSTM (17.56 sec). These scores are hop-level results and should not be compared directly with the full-trip scores above.
