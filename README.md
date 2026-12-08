# Digital Twin for Urban Mobility Systems

This project explores bus travel-time prediction using historical transit data from Curitiba, Brazil. It builds models that estimate how long a bus takes to travel between stops, then combines those estimates to produce a journey ETA.

**The current system is a research demonstration. It does not use live bus locations or live traffic.**

## Project at a glance

| Folder | What it contains |
| --- | --- |
| `Code/` | Scripts for downloading and preparing Curitiba data, an optional Delhi feed collector, and an EDA notebook. |
| `Datasets/` | Local raw and processed data. Large data files are not included in Git. |
| `Progress/` | Seven milestones, from early dwell-time experiments to the network-wide ETA prototype. |
| `Minutes of Meeting/` | Project meeting notes. Review these for private team information before publishing publicly. |
| `Presentations/` | Project presentation slides. |
| `Reports/` | Internship project report. See the [reports index](Reports/README.md). Private administrative forms are kept out of Git. |
| `Resources/` | Research notes and literature references. See the [research resource index](Resources/README.md). |

## Milestones

1. **Dwell-time prototype:** tested a stop-zone method on one route. Its reported 14.4% error reduction is an early prototype result, not a network-wide result.
2. **Segment features:** tested stop-to-stop links and five-minute time-of-day groups on a small sample.
3. **Larger feature sample:** expanded the segment pipeline to more service days and vehicles.
4. **Date-aware data preparation:** matched each day's bus tracking records to that day's route layout.
5. **Model baselines:** compared simple rules, classical machine-learning models, and an LSTM on a small chronological sample. These scores are not directly comparable to later milestones.
6. **Line 020 journey ETA:** built a passenger-facing prototype for line `020`, itinerary `2702`. On 2,216 held-out full trips, its sequential LightGBM estimate had 380.8 seconds MAE versus 727.6 seconds for the historical baseline.
7. **Curitiba network ETA:** trained a shared LightGBM model using a representative sample from the full compiled history. On 499,173 held-out hops, it had 27.95 seconds MAE versus 34.46 seconds for the historical baseline.

See [Progress/README.md](Progress/README.md) for the milestone summary and each milestone's README for details.

## Data and setup

The Curitiba source data is downloaded separately and is not stored in Git. The full compiled file is about 15 GB, so make sure you have enough disk space before building it.

From the project folder, create an environment and install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download and organize the public Curitiba dataset, then build the compiled file:

```bash
.venv/bin/python "Code/01_Raw_Dataset – Curitiba Bus Linear Interpolation.py"
.venv/bin/python "Code/03_Complete_Compiled_Curitibia Bus Data.py"
```

The download is several gigabytes. The compiler writes the master file to:

```text
Datasets/Processed/Final_Complete_Curitiba_Compiled/curitiba_complete_features.parquet
```

It processes the data in chunks. Do not try to load the entire compiled file into memory at once.

## Run Milestone 7

On macOS, double-click `Progress/7_Full Network Curitiba ETA/Run Milestone 7.command` and choose:

- **1** to train and evaluate with prepared samples. If they are missing, it prepares them from the compiled file.
- **2** to rebuild the samples from the full source, then train and evaluate. This scans the large source file again.
- **3** to open the journey ETA GUI. The model and prepared route data must exist first.

The GUI lets you choose a named bus route, direction, boarding stop, destination, date, and time. After estimating, it shows an animated route preview and a stop-by-stop table. The animation is illustrative; it is not live GPS.

More details, limitations, and benchmark results are in [the Milestone 7 README](Progress/7_Full%20Network%20Curitiba%20ETA/README.md).

## Run Milestone 6

Milestone 6 is a separate prototype for line `020`, itinerary `2702`. Its data and models must be prepared first. See [the Milestone 6 README](Progress/6_Line%20020%20Journey%20ETA%20Prototype/README.md) for setup and launch instructions.

## Delhi data

The Delhi GTFS-RT collector is optional and separate from the Curitiba ETA workflow. It needs a Delhi Open Transit Data API key. Keep the real key in the local, Git-ignored `credentials.py` file or the `DELHI_API_KEY` environment variable. Use `credentials_template.py` as a placeholder; never commit a real key.

## Results and limitations

The model target is historical travel time from one stop to the next. Journey estimates are built by adding predicted hop times. Milestone 7 scans the complete source but trains on a representative sample of eligible rows, not every row. The Milestone 7 README explains the sample sizes and test split.

The compiled dataset includes an estimated `dwell_time_sec` field, but the final Milestone 6 and 7 ETA models do not use it as an input. In Milestone 6 it was mostly constant and was only a heuristic, not a measured passenger boarding time. The final models predict the observed stop-to-stop travel time directly, so subtracting an uncertain dwell estimate could add error. Milestone 1 tested a separate dwell-time method; that early result does not mean dwell time is part of the current ETA models.

Accuracy varies by route and data coverage. Results are historical evaluations and do not guarantee future or live traffic performance. Do not compare scores across milestones unless they use the same data, split, target, and evaluation method.
