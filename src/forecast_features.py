import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "ghi_lag_1",
    "ghi_lag_2",
    "ghi_lag_3",
    "ghi_lag_7",
    "ghi_lag_14",
    "ghi_lag_30",
    "ghi_rolling_mean_7d",
    "ghi_rolling_mean_30d",
    "target_doy_sin",
    "target_doy_cos",
]
FEATURE_COLUMNS = ["site", *NUMERIC_FEATURES]


def build_forecast_features_from_window(
    history_values: np.ndarray,
    site: str,
    target_date: str | pd.Timestamp,
) -> pd.DataFrame:
    values = np.asarray(history_values, dtype=float)
    if values.size != 30 or not np.isfinite(values).all():
        raise ValueError("A forecast feature window needs 30 finite daily values.")

    target = pd.Timestamp(target_date).normalize()
    if pd.isna(target):
        raise ValueError("Forecast target date must be valid.")
    features = feature_values_from_window(values, site, target)
    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


def feature_values_from_window(
    history: np.ndarray,
    site: str,
    target_date: pd.Timestamp,
) -> dict[str, object]:
    angle = 2 * np.pi * target_date.dayofyear / 365.25
    features = {
        "site": site,
        "target_doy_sin": np.sin(angle),
        "target_doy_cos": np.cos(angle),
        "ghi_rolling_mean_7d": history[-7:].mean(),
        "ghi_rolling_mean_30d": history.mean(),
    }
    for lag in (1, 2, 3, 7, 14, 30):
        features[f"ghi_lag_{lag}"] = history[-lag]
    return features
