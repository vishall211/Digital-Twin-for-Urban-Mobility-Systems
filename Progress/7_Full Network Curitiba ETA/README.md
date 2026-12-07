# Milestone 7: Curitiba Network ETA

Milestone 7 trains one LightGBM model to predict travel time between consecutive bus stops across Curitiba routes. It uses historical records, not live bus locations or current traffic.

## Start the program

On macOS, double-click [`Run Milestone 7.command`](Run%20Milestone%207.command). The menu options are:

1. **Train and evaluate** using the saved prepared samples. If they are missing, the program prepares them from the compiled dataset.
2. **Rebuild samples and train.** This scans the large compiled file again; the recorded scan took about 16 minutes.
3. **Open the journey ETA page.** The model and prepared route data must be available.
4. **Estimate a route in the terminal.** This is a technical option; the passenger-facing page is easier to use.
5. Exit.

The compiled dataset must be present at `Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet`. See the main README for how to download and build it.

## How the model data is prepared

1. The preparation script scans the full 15 GB source file in date-sized pieces. The recorded run read 525,599,854 source rows from 1,224 dates.
2. It keeps valid consecutive stop-to-stop records and removes records with missing values or invalid travel times or distances.
3. It splits dates in order: earlier dates for training, then validation, then later dates for testing.
4. It keeps a bounded sample for each line: up to 6,000 training hops and 1,500 validation or test hops.
5. LightGBM trains on all prepared training hops. In the saved run, that was 1,867,759 hops. Validation data is used to stop training when scores stop improving. The model is evaluated on 499,173 held-out future hops.

### What “full dataset” means

The source file is fully scanned, but the model is **not** trained on every eligible source row. Of the 355,974,099 cleaned rows in the training date range, 1,867,759 were retained for training (about 0.52%). The retained sample covers many routes and dates. Training on every eligible row could take much more memory, storage, and time; it may help capture rare cases, but is not guaranteed to improve accuracy.

## Results

On the full prepared test sample of 499,173 hops, LightGBM had **27.95 seconds MAE** and **56.31 seconds RMSE**. The historical route/time baseline had **34.46 seconds MAE** and **65.59 seconds RMSE**. LightGBM had lower MAE on 273 of 350 lines that had test examples. Performance varies by line.

The saved date ranges are training: 2017-01-26 to 2019-07-30; validation: 2019-08-01 to 2020-03-02; test: 2020-03-03 to 2026-06-02. See `results/data_summary.json` for counts and `results/per_line_metrics.csv` for route-level scores.

## Passenger-facing page

Choose a named bus route, direction, boarding stop, destination, date, and departure time. After clicking **Estimate journey**, the page shows the travel-time estimate, an animated one-row route preview, and a stop-by-stop table. The preview automatically follows the bus and hides its scrollbar. It is an animation of the model's estimate, not live GPS tracking.

The model estimates each hop in sequence and feeds each prediction into the next hop. It uses route, stop, distance, time, calendar, and previous-hop features. It does not use `dwell_time_sec` as an input: this is an estimated field, not an actual record of passenger boarding, and the model predicts the observed stop-to-stop travel time directly. Subtracting an uncertain dwell estimate could add error. It also does not use live congestion or live bus positions. At a boarding stop, the GUI starts with previous-hop time set to zero; later hops use the model's own previous prediction, not an observed live bus time.

## Accuracy comparison

The page's comparison section is at the bottom and collapsed until opened. It shows MAE, RMSE, and R² on the same 10,000 future test hops:

- Classical models use the same 200,000 training rows. The RBF-SVM uses a 256-component kernel approximation so it can use that full sample. This benchmark is a separate random sample of 10,000 held-out future hops from the chronological test split; the headline production result above uses all 499,173 prepared test hops.
- The production LightGBM uses the full prepared training sample of 1,867,759 hops. A second LightGBM trained on 200,000 rows is included for an equal-volume comparison.
- Simple reference rules do not train a model; training-derived values and lookups use the 200,000-row comparison sample.
- The LSTM is omitted because the Milestone 7 sample contains individual hops, not the connected full-trip sequences needed by the Milestone 5 LSTM.

These new comparison scores use Milestone 7 data and should not be compared directly with Milestone 5's original scores. Milestone 5 used one service day and a different feature setup.

## Output files

- `models/`: saved production model and its feature metadata.
- `data/`: prepared samples and route/stop name lookups.
- `results/metrics_comparison.csv`: production model and historical baseline scores on the full prepared test sample.
- `baselines/metrics_comparison.csv`: model comparison scores used by the GUI.
