# Code and Data Preparation

This folder contains the main scripts and notebook used to prepare and inspect the project data.

## Main files

| File | Purpose |
| --- | --- |
| `01_Raw_Dataset – Curitiba Bus Linear Interpolation.py` | Downloads the public Curitiba dataset and organizes its Parquet files by table and service date. |
| `02_Raw_Dataset – Delhi Bus Data_RealTime.py` | Optional client for collecting Delhi GTFS-Realtime vehicle positions. It needs a Delhi API key. |
| `03_Complete_Compiled_Curitibia Bus Data.py` | Joins the Curitiba tracking, route, and line tables into one compiled Parquet file. It reads the source in chunks. |
| `04_Digital_Twin_Concise_EDA.ipynb` | Explores the compiled dataset and its features. |

## Build the Curitiba dataset

Run these commands from the project folder after installing `requirements.txt`:

```bash
.venv/bin/python "Code/01_Raw_Dataset – Curitiba Bus Linear Interpolation.py"
.venv/bin/python "Code/03_Complete_Compiled_Curitibia Bus Data.py"
```

The first script downloads several gigabytes of data. The second writes the compiled file under `Datasets/Processed/Final_Complete_Curitiba_Compiled/`. That data folder is kept on your computer and is not included in Git.

The compiler can also accept year and line filters. Run it with `--help` to see the current options.

## Delhi API key

The Delhi collector is optional. Put your key in the local `credentials.py` file or set the `DELHI_API_KEY` environment variable. `credentials.py` is ignored by Git. Never put a real key in the script or commit it.
