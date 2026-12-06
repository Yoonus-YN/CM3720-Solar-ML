from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
STATIONS = ("Castlereagh", "Ridiyagama")
TARGET_COLUMN = "ghi_kwh_m2_day"


def load_daily_data(project_dir: Path | None = None) -> pd.DataFrame:
    root = project_dir or PROJECT_DIR
    path = root / "data" / "processed" / "daily_ghi.csv"
    if not path.exists():
        raise FileNotFoundError(f"Daily dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"date", "site", TARGET_COLUMN}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Daily dataset missing columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df = df.dropna(subset=["date", "site", TARGET_COLUMN])
    df = df[df["site"].isin(STATIONS)].copy()
    if df.duplicated(["site", "date"]).any():
        raise ValueError("Duplicate station/date records found.")
    return df.sort_values(["site", "date"]).reset_index(drop=True)


def load_csv(project_dir: Path | None, relative_path: str) -> pd.DataFrame:
    root = project_dir or PROJECT_DIR
    path = root / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")
    return pd.read_csv(path)


def load_forecast_horizon(
    horizon: str,
    project_dir: Path | None = None,
) -> pd.DataFrame:
    root = project_dir or PROJECT_DIR
    files = {
        "Next day": "reports/forecasts/forecast_next_day.csv",
        "30 days": "reports/forecasts/forecast_one_month.csv",
        "183 days": "reports/forecasts/forecast_six_months.csv",
        "365 days": "reports/forecasts/forecast_one_year.csv",
    }
    if horizon not in files:
        raise ValueError(f"Unknown CatBoost horizon: {horizon}")
    df = load_csv(root, files[horizon])
    df["forecast_reference_date"] = pd.to_datetime(
        df["forecast_reference_date"], errors="coerce"
    ).dt.normalize()
    df["forecast_date"] = pd.to_datetime(
        df["forecast_date"], errors="coerce"
    ).dt.normalize()
    if df[["forecast_reference_date", "forecast_date"]].isna().any().any():
        raise ValueError("Forecast contains invalid dates.")
    if df.duplicated(["site", "forecast_date"]).any():
        raise ValueError("Forecast contains duplicate station/date rows.")
    return df


def load_five_year_projection(project_dir: Path | None = None) -> pd.DataFrame:
    root = project_dir or PROJECT_DIR
    df = load_csv(
        root,
        "reports/forecasts/five_year_exploratory_projection.csv",
    )
    df["forecast_reference_date"] = pd.to_datetime(
        df["forecast_reference_date"], errors="coerce"
    ).dt.normalize()
    df["forecast_date"] = pd.to_datetime(
        df["forecast_date"], errors="coerce"
    ).dt.normalize()
    return df


def select_station_forecast(
    horizon: str,
    station: str,
    project_dir: Path | None = None,
) -> pd.DataFrame:
    if station not in STATIONS:
        raise ValueError(f"Unsupported station: {station}")
    if horizon == "Five-year exploratory projection":
        forecast = load_five_year_projection(project_dir)
        value_column = "projected_ghi_kwh_m2_day"
    else:
        forecast = load_forecast_horizon(horizon, project_dir)
        value_column = "predicted_ghi_kwh_m2_day"

    selected = forecast.loc[forecast["site"] == station].copy()
    if selected.empty:
        raise ValueError(f"No existing forecast output for {station}.")
    selected = selected.sort_values("forecast_step").reset_index(drop=True)
    if horizon == "Five-year exploratory projection":
        selected["predicted_ghi_kwh_m2_day"] = selected[value_column]
    return selected
