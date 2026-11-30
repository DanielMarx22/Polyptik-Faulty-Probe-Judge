# Bad Sensor or Real Problem?

CS 523 final project: using 18 years of IMOS Great Barrier Reef sensor data to tell
broken aquarium sensors apart from real swings, and to check Polyptik's grading
engine against natural reef variability.

## Layout

```
GEMINI.md     project memory, guidelines & self-updating status
TODO.md       scratchpad, checklist & notes from prof. dibbo
proposal/     LaTeX proposal
scripts/      the pipeline, run in order (see below)
notebooks/    exploratory eda and simulation prototypes
results/      figures/ and tables/ that go in the report
report/       final report LaTeX & bibtex
presentation/ slides.pptx (final talk) and slides.tex (beamer, same figures)
```

The data itself is large (~9 GB) so it lives outside OneDrive, in
`C:\Users\<you>\cs523_data\` (set in `scripts/config.py`):

```
cs523_data/
  imos_raw/<site>/<folder>/*.nc     downloaded IMOS NetCDF files
  imos_clean/site=<site>/*.parquet  cleaned 10-minute readings (long format)
  imos_features/site=<site>/*.parquet  rolling and climatological features for anomaly detection
  imos_hourly_normals.parquet       "normal for this hour" table from Spark
  tank_sim/readings.parquet         simulated tank readings with labels
  tank_sim/events.csv               every simulated event (ground truth)
  tank_sim/tanks.csv                settings of every simulated tank
  tank_sim/detections.parquet       rq2 detector output per reading
  tank_sim/grades.parquet           rq2 polyptik grades (truth / raw / filtered)
  models/detectors.joblib           rq1 models handed to rq2
  reef_series/<site>.parquet        shallow reef series used by rq3 and rq4
  reef_grades.parquet               every rq3 grader call
```

## Scripts

Run from the `scripts/` folder, e.g. `..\.venv\Scripts\python 01_clean_imos.py`.

| Script | What it does | RQ |
|--------|--------------|----|
| 00_download_imos.py | Downloads all quality-controlled temperature, CTD and pH files for the 9 GBR moorings + the Heron Island pH mooring | all |
| 01_clean_imos.py | Dask + xarray: flags -> good/suspect/bad, marks on-deck readings, 10-min averages, deg F and specific gravity, Parquet | all |
| 02_make_tank_data.py | Simulates 200 reef tanks (28 days each) with known sensor faults and real events | RQ2 |
| 03_spark_summaries.py | Spark SQL: data overview, where bad flags are, hourly normals, reef vs tank daily swings | RQ1, RQ3 |
| 04_figures.py | Coverage heatmap, example deployment with IMOS flags, reef vs tank daily swings | all |
| 05_features.py | Dask: rolling stats (1h, 6h, 24h), rate of change, spike test, flat-line counts, hourly normals z-scores | RQ1, RQ2 |
| 06_detectors.py | QARTOD rules, Isolation Forest, random forest and gradient boosting against the IMOS flags, split by deployment | RQ1 |
| 07_eval_tank.py | Two-step detector (ocean model + tank physics) on the simulated tanks, graded by Polyptik | RQ2 |
| 08_polyptik_grader.py | Polyptik's grading engine, unchanged, on 7-day reef windows at all 5 sensitivities (`--summary` redraws tables and figures) | RQ3 |
| 09_benchmarks.py | pandas vs Dask vs Spark, run time and peak memory at 1 %, 10 % and 100 % of the data (`--plot` redraws the figure) | RQ4 |

Scripts 07 and 08 import the grading engine from the Polyptik repo
(`POLYPTIK` in `config.py`, default `~/OneDrive/Desktop/Polyptik/backend`).

## Report

`report/report.tex` with `report/references.bib`, written in the course
final-report template. Figures are read from `../results/figures/`. Build with
`latexmk -pdf report.tex` from `report/`, or upload `overleaf_report.zip`
(the `report/` and `results/figures/` folders) to Overleaf and set the main
file to `report/report.tex`. Slides: `presentation/slides.pptx` for the talk;
`presentation/slides.tex` builds the same way as the report.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for every number in the report
(Python 3.14.0). PySpark needs Java 17+ on PATH. Fixed seed: `SEED = 523` in
`scripts/config.py`.

Scripts 07, 08 and 09 also need the Polyptik backend (`api/tank_state.py` and
`api/instruments.py`), which is a separate code base and is not in this folder.

## Run order

From `scripts/`: `python 00_download_imos.py`, then 01 to 09 in order. Scripts
01-08 take about 1.5 hours on a 4-core / 8 GB laptop after the 9.4 GB download;
09 (the benchmark) takes several hours.

## Privacy

No Polyptik user data is in this folder. When it is added, account ids must be
replaced with random ones first, and only totals are reported.
