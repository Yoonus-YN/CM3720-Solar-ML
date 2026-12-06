from __future__ import annotations

from collections import deque
from typing import Protocol

import numpy as np
import pandas as pd

from src.forecast_features import build_forecast_features_from_window


class DailyGhiRegressor(Protocol):
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        ...


def recursive_daily_forecast(
    model: DailyGhiRegressor,
    history: pd.DataFrame,
    site: str,
    origin_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    required_columns = {"date", "site", "ghi_kwh_m2_day"}
    missing_columns = required_columns.difference(history.columns)
    if missing_columns:
        raise ValueError(
            f"Daily dataset is missing columns: {sorted(missing_columns)}"
        )

    origin = pd.Timestamp(origin_date).normalize()
    forecast_end = pd.Timestamp(end_date).normalize()
    if pd.isna(origin) or pd.isna(forecast_end) or forecast_end <= origin:
        raise ValueError("Forecast end date must be later than its origin date.")

    working_history = history.loc[
        history["site"] == site,
        ["date", "site", "ghi_kwh_m2_day"],
    ].copy()
    working_history["date"] = pd.to_datetime(
        working_history["date"],
        errors="coerce",
    ).dt.normalize()
    working_history["ghi_kwh_m2_day"] = pd.to_numeric(
        working_history["ghi_kwh_m2_day"],
        errors="coerce",
    )
    working_history = working_history.dropna(
        subset=["date", "ghi_kwh_m2_day"]
    )
    working_history = working_history.loc[
        working_history["date"] <= origin
    ].copy()
    if working_history["date"].duplicated().any():
        raise ValueError(f"History has duplicate dates for {site}.")

    site_series = (
        working_history.set_index("date")["ghi_kwh_m2_day"]
        .sort_index()
        .asfreq("D")
    )
    initial_window = site_series.reindex(
        pd.date_range(end=origin, periods=30, freq="D")
    )
    if initial_window.isna().any():
        raise ValueError(
            "Provide 30 consecutive valid daily GHI values ending on "
            f"{origin.date()} for {site}."
        )
    history_window = deque(
        initial_window.to_numpy(dtype=float),
        maxlen=30,
    )

    forecast_rows = []
    target_date = origin + pd.Timedelta(days=1)
    while target_date <= forecast_end:
        features = build_forecast_features_from_window(
            np.asarray(history_window),
            site,
            target_date,
        )
        prediction_values = np.asarray(model.predict(features)).reshape(-1)
        if prediction_values.size != 1 or not np.isfinite(prediction_values[0]):
            raise ValueError(
                f"Model returned an invalid GHI prediction for {target_date.date()}."
            )

        raw_prediction = float(prediction_values[0])
        prediction = max(raw_prediction, 0.0)
        forecast_rows.append(
            {
                "date": target_date,
                "raw_prediction": raw_prediction,
                "predicted_ghi_kwh_m2_day": prediction,
            }
        )
        history_window.append(prediction)
        target_date += pd.Timedelta(days=1)

    return pd.DataFrame(forecast_rows)
