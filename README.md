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
included date. It selects model parameters using validation MAE, then refits
each model on train plus validation before its final test evaluation. The
metrics report includes MAE, RMSE, and R² for the combined sites and each site
separately. Validation and test predictions are written to
`reports/daily_ghi_validation_predictions.csv` and
`reports/daily_ghi_test_predictions.csv`.

## Run the prediction app

After preparing the daily data and training the model, launch the Streamlit app
from the repository root:

```powershell
streamlit run app.py
```

The app predicts next-day GHI for either station using 30 consecutive daily
readings through the selected cutoff date. It uses the bundled daily dataset by
default; an optional CSV upload must contain `date`, `site`, and
`ghi_kwh_m2_day` columns. Only Castlereagh and Ridiyagama are supported because
those are the sites used to train the model.
