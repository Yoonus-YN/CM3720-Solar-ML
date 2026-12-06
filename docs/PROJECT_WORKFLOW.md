# Project workflow and code walkthrough

## What the project predicts

The project estimates the next calendar day's measured daily global horizontal
irradiation (GHI), in `kWh/m²/day`, for the Castlereagh and Ridiyagama stations.
It is a one-day-ahead regression demonstration, not an electricity-generation
estimate or a live weather forecast.

The raw source measurements are one-minute observations. The model's inputs
are the site's recent daily GHI history and known calendar features. It never
uses the measured GHI from the day being predicted.

## Repository map

| Path | Purpose |
| --- | --- |
| `data/raw/local_measurements/` | Original downloaded station CSVs. Keep these originals unchanged and local unless redistribution is authorized. |
| `data/processed/` | Repaired/deduplicated station files and the daily modeling table. |
| `data/metadata/` | Station measurement metadata. |
| `data/DATA_CARD.md` | Dataset source, license, fields, preparation, and limitations. |
| `src/audit_solar_data_quality.py` | Missing-value, timestamp, range, and comments audit. |
| `src/repair_ridiyagama_csv.py` | Repairs malformed Ridiyagama CSV records while preserving the original file. |
| `src/resolve_ridiyagama_duplicates.py` | Checks and resolves the identified duplicate timestamp. |
| `src/prepare_daily_ghi.py` | Converts minute readings to daily GHI and applies the coverage threshold. |
| `src/train_daily_ghi_model.py` | Builds leakage-safe features, chronological splits, model tuning, evaluation, and saved artifacts. |
| `notebooks/solar_ghi_eda.ipynb` | Executed exploratory analysis of daily-data integrity, site distributions, monthly patterns, and test errors. |
| `models/` | Serialized model(s) and training metadata. |
| `reports/` | Audits, metric tables, and validation/test predictions. |
| `app.py` | Streamlit prediction, historical trend, and model comparison interface. |
| `tests/` | Focused tests for auditing, aggregation, split/feature logic, and the app. |

## Twelve stages: what each stage does

### 1. Project setup and environment

Use the project virtual environment so the scripts use the pinned dependencies
from `requirements.txt`. From PowerShell in the repository root:

```powershell
py -m venv .venv-clean
.\.venv-clean\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Do not type the PowerShell prompt itself; enter only the commands after `>`.
For notebook work, select `.venv-clean\Scripts\python.exe` as the notebook
kernel in VS Code.

### 2. Dataset collection and documentation

Download the solar measurement CSVs and station metadata from the source listed
in `data/DATA_CARD.md`. Put the solar CSVs at:

- `data/raw/local_measurements/castlereagh_solar_raw.csv`
- `data/raw/local_measurements/ridiyagama_solar_raw.csv`

Keep the raw CSVs unchanged. The public GitHub repository intentionally omits
the large raw/intermediate files; obtain them from the cited source locally.
The source is attributed in the data card and is identified as CC BY 4.0.

### 3. Raw inspection and quality auditing

Run the inspection/audit scripts to identify column layouts, malformed rows,
missing measurements, invalid timestamps, duplicates, and unusual values.
The consolidated audit can be run after preparing the repaired/deduplicated
Ridiyagama file:

```powershell
python src\repair_ridiyagama_csv.py
python src\resolve_ridiyagama_duplicates.py
python src\audit_solar_data_quality.py
```

The audit writes missing-value summaries to `reports/`. It skips the units row
only for the Castlereagh input; Ridiyagama's repaired file also contains its
units row. Invalid timestamps are not treated as duplicate valid timestamps.

### 4. Data cleaning and preparation

`repair_ridiyagama_csv.py` reconstructs malformed rows caused by commas in
comments and inserts the known missing measurement field where appropriate.
It validates row widths and leaves the original raw CSV unchanged.
`resolve_ridiyagama_duplicates.py` checks duplicate timestamps in the repaired
file. The daily aggregation also averages same-timestamp measurements before
calculating daily totals.

### 5. Exploratory data analysis

`notebooks/solar_ghi_eda.ipynb` was executed with the `.venv-clean` Python 3.12
kernel. It checks the derived daily file for required fields, missing values,
duplicate site/date records, and coverage; plots station-level distributions,
monthly trends, and month-of-year averages; compares raw daily weather
measurements with GHI; and reviews saved test metrics and prediction residuals
by site. Markdown cells interpret each analysis.

The observed file has 1,461 site-days, no missing required values or duplicate
site/date pairs, and minimum daily coverage of 0.999. Ridiyagama's mean daily
GHI is 5.416 kWh/m²/day versus 4.491 at Castlereagh. The month-of-year patterns
differ between stations, but the record is only about 2.5 years, so these are
descriptive rather than long-term seasonal estimates. Eleven low Ridiyagama
values fall below its IQR lower fence; they are candidates for source-record
review, not confirmed errors. Daily module temperature has a strong positive
rank association with GHI, while relative humidity has a negative association
at both stations. These correlations are descriptive, not causal, and weather
variables are not currently model inputs. See the notebook for charts and
held-out model error analysis.

### 6. Daily dataset and target engineering

`src/prepare_daily_ghi.py` reads minute measurements, parses timestamps,
averages duplicate timestamps, clips negative GHI to zero, and aggregates
valid readings by local calendar day. It estimates daily irradiation with:

```text
daily GHI (kWh/m²/day) = sum of minute GHI values (W/m²) / 60,000
```

Only days with at least 95% of the expected 1,440 valid minutes are kept. The
result is `data/processed/daily_ghi.csv`.

### 7. Feature engineering

`build_supervised_data()` in `src/train_daily_ghi_model.py` creates the
next-day target. Features include GHI lags at 1, 2, 3, 7, 14, and 30 days,
7- and 30-day rolling means, station identity, and target-day annual
seasonality encoded as sine/cosine. If any of the preceding 30 calendar days
is missing, that example is omitted rather than filling it with future data.

### 8. Chronological train, validation, and test preparation

The shared target dates are sorted and split in time order into 70% training,
15% validation, and 15% test. Both sites stay together on a target date.
Three expanding-window folds are created within the training period for
hyperparameter selection; each fold validates on 60 successive target dates
with the two sites kept together. The separate validation period chooses the
model family. Each final candidate is then refit on train plus validation, and
test is used for final, held-out measurement only.

Previous-day and 7-day GHI values are included as persistence baselines.

### 9. Machine-learning model development

The script compares Linear Regression, Random Forest, Gradient Boosting, and
CatBoost. Scaling and one-hot encoding are kept inside scikit-learn pipelines,
so fitted preprocessing is learned only from the training portion of a split.

### 10. Tuning and evaluation

The current script evaluates a small, explicit parameter candidate set with
three-fold expanding-window cross-validation on the training period. For each
candidate, it records fold MAE and selects that model family's parameters by
mean fold MAE. The independent chronological validation period then selects
the learned model family by combined-site MAE; the best tree-ensemble model is
also saved for comparison. This fixed search is reproducible and
laptop-friendly; Optuna is not currently used.

MAE, RMSE, and R² are reported for train, validation, and test, separately for
each site and combined. Do not select a model by its test score. Prediction
tables are saved in `reports/daily_ghi_validation_predictions.csv` and
`reports/daily_ghi_test_predictions.csv`. Fold-level tuning results are saved
in `reports/daily_ghi_rolling_cv_scores.csv`.

### 11. Streamlit application

Run:

```powershell
streamlit run app.py
```

The dashboard lets the user choose a station, forecast origin, forecast
horizon, and historical chart window. Historical windows include 1 month,
6 months, 1 year, and 5 years (or all available data). Forecast choices are
next day, 1 month, 6 months, 1 year, and 5 years; horizons beyond one day are
recursive projections that feed predicted values back into model inputs.
They are experimental, have no calibrated long-range uncertainty intervals,
and are not weather forecasts. The dashboard displays data freshness,
historical trends, validation/test metrics, and actual-versus-predicted
values. An optional updated daily CSV must include `date`, `site`, and
`ghi_kwh_m2_day`. Uploading a CSV refreshes the data for that app session; it
does not provide an automatic connection to a station sensor or weather API.

### 12. Testing, documentation, and submission

Run the focused project tests:

```powershell
python -m unittest discover -s tests -v
```

The repository includes setup instructions, a data card, this workflow guide,
the executed EDA notebook, model metrics, and prediction files. Before
submission, refresh the audit outputs, capture application screenshots, and
prepare the final assignment report, presentation, and viva answers required
by the lecturer.

## Current model result to explain

Hyperparameters were selected using the training-period rolling folds. The
selected candidate configurations had mean CV MAEs of `1.181` for Linear
Regression, `1.112` for Random Forest, `1.113` for Gradient Boosting, and
`1.078 kWh/m²/day` for CatBoost. Linear Regression then had the lowest
combined validation MAE (`0.980`) and was selected as the production model;
Random Forest was the best tree-ensemble candidate on validation (`1.110`).
On the held-out test set, the previous-day and 7-day persistence baselines
achieved combined MAEs of `1.243` and `1.808`, respectively. The learned
models' final scores are recorded in `reports/daily_ghi_model_metrics.csv`.
Report test results as final evaluation; do not use them to retune or select
the model.

## Important limitations

- Only two measurement stations and roughly two years of records are
  represented.
- A daily record is estimated from minute samples and filtered by coverage.
- Missing calendar days prevent construction of affected 30-day histories.
- The result predicts irradiance, not PV-system energy output.
- NASA POWER is not required for this project and should only be added as a
  separately documented supplementary comparison if approved.
