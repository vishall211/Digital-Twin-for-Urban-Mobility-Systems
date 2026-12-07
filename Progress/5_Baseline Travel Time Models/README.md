# Milestone 5: Travel-Time Baselines

This milestone checks whether machine-learning models can predict bus travel time better than simple rules. It compares 11 methods: four simple baselines, six classical/statistical models, and one LSTM.

## Data and evaluation

The notebook reads the first row group of the compiled Curitiba file, which represents one service day. It reconstructs 4,000 bus trips from that sample and splits them in time order: 2,800 for training, 600 for validation, and 600 for testing. The test set has 19,153 stop-to-stop hops.

The saved result table is `results/metrics_comparison.csv`. It reports the metrics below. Lower MAE and RMSE mean smaller errors; R² is not a percentage-accuracy score.

| Method | Test MAE | Test RMSE |
| --- | ---: | ---: |
| Trip LSTM | 21.92 sec | 50.36 sec |
| Random Forest | 24.78 sec | 45.32 sec |
| Gradient Boosting (GBDT) | 27.02 sec | 48.96 sec |
| Historical segment average | 33.72 sec | 54.26 sec |
| Neural Network (ANN) | 33.90 sec | 54.29 sec |
| RBF Support Vector Regression | 36.26 sec | 67.16 sec |
| Kalman speed tracker | 39.11 sec | 67.48 sec |
| Ridge regression | 43.20 sec | 73.21 sec |
| Fixed-speed rule (18 km/h) | 47.19 sec | 100.56 sec |
| Previous-hop persistence | 50.42 sec | 82.58 sec |
| Overall median guess | 52.03 sec | 91.78 sec |

### Important limits

- These results come from one service day and a small trip sample. They are not full-network results.
- The models use different inputs. Some also use the previous segment's **actual** travel time. That is only known after the bus has completed that segment, so it is not available when estimating from the start of a trip. These scores are not the same as a from-origin journey ETA.
- Do not compare these scores directly with Milestones 6 or 7. Those milestones use different samples and evaluate different prediction tasks.
- The notebook's saved output and the CSV disagree on the GBDT row: the CSV reports 27.02 sec MAE, while a saved notebook output reports 27.99 sec. Rerun the notebook and regenerate the CSV before quoting this number as a final result.

## Models and methods

The simple baselines are a training-set median, a fixed-speed distance rule, a historical segment average, and previous-hop persistence. The other models are Ridge regression, a Kalman speed tracker, RBF-SVR, an ANN, Random Forest, GBDT, and a two-layer Trip LSTM.

The notebook also includes grouped cross-validation for several model settings and a test of whether including estimated dwell time changes the scores. The `dwell_time_sec` field in the compiled data is estimated; it does not measure actual passenger boarding. Some Milestone 5 models use it for comparison, so those scores should not be read as evidence that the final Milestone 6 or 7 models use dwell time. Those final models exclude it because the estimate is uncertain and the target is the observed time from one stop to the next.

## Run the notebook

Install the project requirements. If JupyterLab is not already installed, install it separately:

```bash
python -m pip install jupyterlab
jupyter lab "Progress/5_Baseline Travel Time Models/05_Baseline_Travel_Time_Models.ipynb"
```

Run the notebook cells in order. The compiled Curitiba dataset must already exist at the path described in the main project README.
