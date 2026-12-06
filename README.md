# CM3720-Solar-ML

## Project

This project prepares daily global horizontal irradiance (GHI) values for a
one-day-ahead regression task using measurements from the Castlereagh and
Ridiyagama solar stations in Sri Lanka. The model uses historical daily GHI
and known calendar features; it does not use measurements from the day being
predicted.

The measurements are published by the World Bank Group through
[ENERGYDATA.INFO](https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data).
The source dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Include the
publisher attribution and dataset citation when redistributing data.

The processed [daily GHI dataset](https://raw.githubusercontent.com/Yoonus-YN/CM3720-Solar-ML/main/data/processed/daily_ghi.csv)
contains 1,461 site-days across Castlereagh and Ridiyagama for
2024-01-13 to 2026-06-29. See the [data card](data/DATA_CARD.md) for the
confirmed schema, source attribution, processing steps, and limitations.

## Prepare and train

Place the source files in the paths used by the scripts:

- `data/raw/local_measurements/castlereagh_solar_raw.csv`
- `data/raw/local_measurements/ridiyagama_solar_raw.csv`

In PowerShell, from the repository root:

```powershell
py -m venv .venv-clean
.\.venv-clean\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\repair_ridiyagama_csv.py
python src\resolve_ridiyagama_duplicates.py
python src\prepare_daily_ghi.py
python src\train_daily_ghi_model.py
python -m unittest discover -s tests -v
```

The preparation script writes `data/processed/daily_ghi.csv`. It averages
duplicate timestamps, clips negative GHI readings to zero, integrates
the one-minute readings into `kWh/m²/day`, and retains days with at least 95%
minute coverage. See [the data card](data/DATA_CARD.md) for the derived
dataset's columns and limitations.

The training script creates chronological train (70%), validation (15%), and
test (15%) periods by target date, keeping both stations together on every
included date. It selects learned-model hyperparameters using three
expanding-window folds within the training period, then selects the model
family using validation MAE. The final test period is not used for either
decision. Each selected candidate is refit on train plus validation before
final test evaluation. The metrics report includes MAE, RMSE, and R² for the
combined sites and each site separately. Validation and test predictions are
written to `reports/daily_ghi_validation_predictions.csv` and
`reports/daily_ghi_test_predictions.csv`; candidate fold scores are saved to
`reports/daily_ghi_rolling_cv_scores.csv`.

The evaluation compares previous-day and 7-day persistence baselines with
Linear Regression, Random Forest, Gradient Boosting, and CatBoost.

The learned production model is selected by combined-site validation MAE.
The best tree-ensemble model is also saved for comparison. Detailed stage
descriptions, file roles, reproducibility steps, and viva preparation are in
[the project workflow guide](docs/PROJECT_WORKFLOW.md) and
[the presentation/viva guide](docs/PRESENTATION_AND_VIVA.md).
The latest evaluation summary is available in
[PROJECT_RESULTS.md](reports/PROJECT_RESULTS.md).

## Exploratory analysis

Open `notebooks/solar_ghi_eda.ipynb` in VS Code and select the project's
`.venv-clean\Scripts\python.exe` as the notebook kernel. The notebook has been
run and reviewed: it checks daily-data coverage and integrity, compares site
distributions and seasonal patterns, and evaluates saved test predictions.
It also compares daily GHI with aggregated raw weather measurements. Its
findings and charts are recorded in the notebook; the main result is that
Ridiyagama has higher mean daily GHI in this dataset, while the
validation-selected Linear Regression model has modest held-out test R²
(`0.135` combined). Weather correlations are descriptive and the weather
variables are not model inputs.

## Run the prediction app

After preparing the daily data and training the model, launch the Streamlit app
from the repository root:

```powershell
& .\.venv-clean\Scripts\Activate.ps1
& .\.venv-clean\Scripts\python.exe -m streamlit run app.py
```

The application opens locally, normally at `http://localhost:8501`.

### Stage 24 dashboard

The Streamlit dashboard contains six sections:

- Home: project scope, source attribution, station coverage, and current limits.
- Historical Data Analysis: filtered daily, monthly, annual, distribution,
  and historical-table views.
- Model Performance: validation, final test, fixed-origin multi-horizon
  backtesting, and skipped combinations.
- Forecast Dashboard: existing next-day, 30-day, 183-day, 365-day CatBoost
  outputs and the separate five-year monthly-average exploratory projection.
- Station Comparison: historical averages, monthly patterns, and forecast
  summaries for Castlereagh and Ridiyagama.
- About and Methodology: source, processing, features, model selection,
  backtesting, and limitations.

The five-year section always shows:
**EXPLORATORY PROJECTION – NOT A VALIDATED FORECAST**

The dashboard supports historical chart windows of 1 month, 6 months, 1 year,
and 5 years, plus all available history. Forecast horizons are next day,
1 month, 6 months, and 1 year, generated from 30 consecutive daily readings.
Forecasts beyond one day are experimental recursive projections: predicted
values become later model inputs, no weather forecast is supplied, and the
model has not been validated at those horizons. No calibrated long-range
uncertainty interval is provided.

## Leakage-free multi-horizon backtesting

Run the fixed-origin historical backtest with:

```powershell
python src\backtest_multi_horizon.py
python -m unittest tests.test_backtest_multi_horizon -v
```

The backtest uses forecast origins of 2025-01-12, 2025-04-12, 2025-07-12,
and 2025-10-12, with horizons of 1, 30, 183, and 365 days. A new CatBoost
model is trained at each origin using only feature-ready observations available
on or before that origin. Recursive forecasts use only actual historical GHI
plus previous predictions. Future actual GHI is used only after the predictions
are complete for metric calculation. The outputs and report are saved under
`reports/backtesting/`, and comparison charts under `reports/figures/`.

The app uses the bundled daily dataset by default. To refresh the forecast
origin, upload a prepared daily CSV containing `date`, `site`, and
`ghi_kwh_m2_day`. Uploading a file refreshes the app's input for that session;
it does not connect to a live sensor or weather service. Only Castlereagh and
Ridiyagama are supported because those are the sites used to train the model.
If the latest observation is stale, the app labels generated output as a
historical replay and shows the station's held-out one-day test MAE alongside
the result. This MAE is a past average error, not a confidence interval or a
guarantee for an individual prediction. The dashboard also shows data
freshness, historical trends, model metrics, and actual-versus-predicted values
for the validation and test periods.
