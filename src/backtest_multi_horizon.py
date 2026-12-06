from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from model_config import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


DAILY_FILE = PROJECT_DIR / "data" / "processed" / "daily_ghi.csv"
FEATURE_FILE = PROJECT_DIR / "data" / "processed" / "solar_features.csv"
PARAMETERS_FILE = PROJECT_DIR / "models" / "catboost_best_parameters.json"
OUTPUT_DIR = PROJECT_DIR / "reports" / "backtesting"
FIGURE_DIR = PROJECT_DIR / "reports" / "figures"

FORECAST_ORIGINS = [
    pd.Timestamp("2025-01-12"),
    pd.Timestamp("2025-04-12"),
    pd.Timestamp("2025-07-12"),
    pd.Timestamp("2025-10-12"),
]
HORIZONS = [1, 30, 183, 365]
LAG_DAYS = [1, 7, 14, 30, 90]
ROLLING_WINDOWS = [7, 30]
RANDOM_SEED = 42


def load_and_validate_daily_data() -> pd.DataFrame:
    if not DAILY_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DAILY_FILE}")

    df = pd.read_csv(DAILY_FILE)
    required = ["date", "site", TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Daily dataset missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df[required].isna().any().any():
        raise ValueError("Missing date, site, or GHI values found.")
    if not np.isfinite(df[TARGET_COLUMN].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite GHI values found.")
    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError("Negative GHI values found in source data.")
    if df.duplicated(["site", "date"]).any():
        raise ValueError("Duplicate station/date records found.")

    df = df.sort_values(["site", "date"]).reset_index(drop=True)
    for site, group in df.groupby("site"):
        differences = group["date"].diff().dropna()
        if not differences.eq(pd.Timedelta(days=1)).all():
            raise ValueError(f"Non-consecutive daily dates found for {site}.")
    return df


def load_and_validate_features() -> pd.DataFrame:
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Feature dataset not found: {FEATURE_FILE}")

    df = pd.read_csv(FEATURE_FILE)
    required = ["date", "site", TARGET_COLUMN, "feature_ready", *FEATURE_COLUMNS]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Feature dataset missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df.duplicated(["site", "date"]).any():
        raise ValueError("Duplicate station/date records found in feature data.")
    df["feature_ready"] = df["feature_ready"].fillna(False).astype(bool)

    numeric_columns = [
        column for column in FEATURE_COLUMNS
        if column not in CATEGORICAL_FEATURES
    ] + [TARGET_COLUMN]
    ready = df[df["feature_ready"] == True]
    if not np.isfinite(ready[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature or target values found.")
    return df


def load_parameters() -> tuple[dict, int]:
    if not PARAMETERS_FILE.exists():
        raise FileNotFoundError(f"CatBoost parameters not found: {PARAMETERS_FILE}")
    with PARAMETERS_FILE.open("r", encoding="utf-8") as file:
        saved = json.load(file)

    parameters = dict(saved["best_hyperparameters"])
    iterations = int(saved["selected_iterations"])
    if saved["target_column"] != TARGET_COLUMN:
        raise ValueError("Saved target column does not match model configuration.")
    if saved["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError("Saved feature order does not match model configuration.")
    if saved["categorical_features"] != CATEGORICAL_FEATURES:
        raise ValueError("Saved categorical features do not match model configuration.")
    return parameters, iterations


def create_future_features(
    site: str,
    forecast_date: pd.Timestamp,
    history: list[float],
) -> pd.DataFrame:
    if len(history) < 90:
        raise ValueError(f"At least 90 historical values are required for {site}.")
    if not np.isfinite(np.asarray(history[-90:], dtype=float)).all():
        raise ValueError(f"Non-finite historical values found for {site}.")

    forecast_date = pd.Timestamp(forecast_date).normalize()
    year = forecast_date.year
    month = forecast_date.month
    day_of_year = forecast_date.dayofyear
    day_of_week = forecast_date.dayofweek
    annual_position = 2 * np.pi * (day_of_year - 1) / 365.2425
    monthly_position = 2 * np.pi * (month - 1) / 12

    values = {
        "site": str(site),
        "year": year,
        "month": month,
        "day_of_year": day_of_year,
        "day_of_week": day_of_week,
        "day_sin": np.sin(annual_position),
        "day_cos": np.cos(annual_position),
        "month_sin": np.sin(monthly_position),
        "month_cos": np.cos(monthly_position),
    }
    for lag in LAG_DAYS:
        values[f"ghi_lag_{lag}"] = float(history[-lag])
    for window in ROLLING_WINDOWS:
        recent = np.asarray(history[-window:], dtype=float)
        values[f"ghi_roll_mean_{window}"] = float(np.mean(recent))
        values[f"ghi_roll_std_{window}"] = float(np.std(recent, ddof=1))

    return pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]],
                        columns=FEATURE_COLUMNS)


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) == 0:
        raise ValueError("Cannot calculate metrics without observations.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Cannot calculate metrics with non-finite values.")
    r2 = r2_score(actual, predicted) if len(actual) >= 2 else float("nan")
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": r2,
    }


def train_origin_model(
    feature_data: pd.DataFrame,
    origin: pd.Timestamp,
    parameters: dict,
    iterations: int,
) -> tuple[CatBoostRegressor, int, pd.Timestamp]:
    eligible = feature_data[
        (feature_data["date"] <= origin)
        & (feature_data["feature_ready"] == True)
    ].copy()
    eligible = eligible.sort_values(["site", "date"]).reset_index(drop=True)

    if len(eligible) < 200:
        raise ValueError(
            f"Insufficient feature-ready training observations: {len(eligible)}."
        )
    if eligible.duplicated(["site", "date"]).any():
        raise ValueError("Duplicate station/date records in origin training data.")

    X = eligible[FEATURE_COLUMNS].copy()
    y = eligible[TARGET_COLUMN].copy()
    if X.isna().any().any():
        raise ValueError("Missing feature values in origin training data.")

    model_parameters = {
        **parameters,
        "iterations": iterations,
        "loss_function": "RMSE",
        "random_seed": RANDOM_SEED,
        "thread_count": 2,
        "verbose": False,
        "allow_writing_files": False,
    }
    model = CatBoostRegressor(**model_parameters)
    model.fit(X, y, cat_features=CATEGORICAL_FEATURES, verbose=False)
    training_last_date = pd.Timestamp(eligible["date"].max()).normalize()
    if training_last_date > origin:
        raise ValueError("Leakage audit failed: training_last_date is after origin.")
    return model, len(eligible), training_last_date


def future_window_is_complete(
    daily_data: pd.DataFrame,
    site: str,
    origin: pd.Timestamp,
    horizon_days: int,
) -> tuple[bool, str]:
    expected_dates = pd.date_range(
        origin + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )
    station_dates = set(
        daily_data.loc[daily_data["site"] == site, "date"].tolist()
    )
    missing_dates = [date for date in expected_dates if date not in station_dates]
    if missing_dates:
        missing_preview = ", ".join(date.strftime("%Y-%m-%d")
                                   for date in missing_dates[:5])
        suffix = "..." if len(missing_dates) > 5 else ""
        return False, (
            f"Missing {len(missing_dates)} future date(s); "
            f"first missing: {missing_preview}{suffix}"
        )
    return True, ""


def recursive_backtest(
    model: CatBoostRegressor,
    daily_data: pd.DataFrame,
    site: str,
    origin: pd.Timestamp,
    horizon_days: int,
    iterations: int,
) -> pd.DataFrame:
    historical = daily_data[
        (daily_data["site"] == site)
        & (daily_data["date"] <= origin)
    ].sort_values("date").copy()
    if len(historical) < 90:
        raise ValueError(f"Only {len(historical)} historical observations for {site}.")
    history = historical[TARGET_COLUMN].astype(float).tolist()
    origin_last_date = pd.Timestamp(historical["date"].max()).normalize()
    if origin_last_date != origin:
        raise ValueError(
            f"Origin {origin.date()} is not the station's last historical date "
            f"for {site}; found {origin_last_date.date()}."
        )

    persistence_prediction = float(history[-1])
    forecast_rows = []
    for step in range(1, horizon_days + 1):
        forecast_date = origin + pd.Timedelta(days=step)
        X_future = create_future_features(site, forecast_date, history)
        raw_prediction = float(model.predict(X_future)[0])
        if not np.isfinite(raw_prediction):
            raise ValueError(
                f"Invalid CatBoost prediction for {site} on {forecast_date.date()}."
            )
        prediction = max(0.0, raw_prediction)
        forecast_rows.append({
            "site": site,
            "forecast_origin": origin,
            "forecast_date": forecast_date,
            "horizon_days": horizon_days,
            "forecast_step": step,
            "catboost_prediction": prediction,
            "persistence_prediction": persistence_prediction,
        })
        history.append(prediction)

    if len(forecast_rows) != horizon_days:
        raise ValueError("Forecast step count does not match requested horizon.")
    if forecast_rows[0]["forecast_date"] != origin + pd.Timedelta(days=1):
        raise ValueError("Incorrect first forecast date.")

    forecast = pd.DataFrame(forecast_rows)

    # Future GHI is accessed only now, after recursive predictions are complete.
    future = daily_data[
        (daily_data["site"] == site)
        & (daily_data["date"] > origin)
        & (daily_data["date"] <= origin + pd.Timedelta(days=horizon_days))
    ][["date", TARGET_COLUMN]].copy()
    forecast = forecast.merge(
        future.rename(columns={"date": "forecast_date", TARGET_COLUMN: "actual_ghi"}),
        on="forecast_date",
        how="left",
        validate="one_to_one",
    )
    if forecast["actual_ghi"].isna().any():
        raise ValueError("Future actual GHI became incomplete after forecasting.")
    if len(forecast) != horizon_days:
        raise ValueError("Evaluation row count does not match requested horizon.")
    forecast["catboost_absolute_error"] = (
        forecast["catboost_prediction"] - forecast["actual_ghi"]
    ).abs()
    forecast["persistence_absolute_error"] = (
        forecast["persistence_prediction"] - forecast["actual_ghi"]
    ).abs()
    return forecast


def add_metrics(
    predictions: pd.DataFrame,
    metrics_rows: list[dict],
    station: str,
    horizon_days: int,
    origin: pd.Timestamp,
) -> None:
    actual = predictions["actual_ghi"].to_numpy(dtype=float)
    catboost = predictions["catboost_prediction"].to_numpy(dtype=float)
    persistence = predictions["persistence_prediction"].to_numpy(dtype=float)
    cat_metrics = calculate_metrics(actual, catboost)
    persistence_metrics = calculate_metrics(actual, persistence)
    for model_name, metrics in [
        ("CatBoost", cat_metrics),
        ("Persistence", persistence_metrics),
    ]:
        metrics_rows.append({
            "model": model_name,
            "station": station,
            "horizon_days": horizon_days,
            "forecast_origin": origin,
            "evaluated_days": len(predictions),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
        })


def build_horizon_comparison(
    metrics: pd.DataFrame,
    prediction_frames: list[pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    for model in ["CatBoost", "Persistence"]:
        for station in ["All", "Castlereagh", "Ridiyagama"]:
            for horizon in HORIZONS:
                matching = metrics[
                    (metrics["model"] == model)
                    & (metrics["horizon_days"] == horizon)
                    & (
                        (metrics["station"] == station)
                        if station != "All"
                        else (metrics["station"] == "All")
                    )
                ]
                if matching.empty:
                    continue
                if station == "All":
                    raw = pd.concat(prediction_frames, ignore_index=True)
                    raw = raw[raw["horizon_days"] == horizon]
                    actual = raw["actual_ghi"].to_numpy(dtype=float)
                    predicted = (
                        raw["catboost_prediction"].to_numpy(dtype=float)
                        if model == "CatBoost"
                        else raw["persistence_prediction"].to_numpy(dtype=float)
                    )
                    combined_metrics = calculate_metrics(actual, predicted)
                    obs_count = len(raw)
                    origins_count = raw["forecast_origin"].nunique()
                else:
                    raw = pd.concat(prediction_frames, ignore_index=True)
                    raw = raw[
                        (raw["horizon_days"] == horizon)
                        & (raw["site"] == station)
                    ]
                    if raw.empty:
                        continue
                    actual = raw["actual_ghi"].to_numpy(dtype=float)
                    predicted = (
                        raw["catboost_prediction"].to_numpy(dtype=float)
                        if model == "CatBoost"
                        else raw["persistence_prediction"].to_numpy(dtype=float)
                    )
                    combined_metrics = calculate_metrics(actual, predicted)
                    obs_count = len(raw)
                    origins_count = raw["forecast_origin"].nunique()

                rows.append({
                    "model": model,
                    "station": station,
                    "horizon_days": horizon,
                    "evaluated_origins": origins_count,
                    "evaluated_observations": obs_count,
                    "MAE": combined_metrics["MAE"],
                    "RMSE": combined_metrics["RMSE"],
                    "R2": combined_metrics["R2"],
                })
    return pd.DataFrame(rows)


def create_report(
    metrics: pd.DataFrame,
    horizon_comparison: pd.DataFrame,
    skipped: pd.DataFrame,
    prediction_count: int,
) -> str:
    metrics_table = (
        metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}")
        if not metrics.empty else "No valid evaluations."
    )
    comparison_table = (
        horizon_comparison.to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
        if not horizon_comparison.empty else "No valid horizon comparisons."
    )
    skipped_table = (
        skipped.to_string(index=False)
        if not skipped.empty else "No evaluations were skipped."
    )

    return f"""# Leakage-Free Multi-Horizon Backtesting Report

## Purpose

This report evaluates fixed-origin recursive forecasts for daily GHI at
Castlereagh and Ridiyagama. It does not validate the five-year exploratory
projection, and it does not claim nationwide representativeness.

## Backtesting methodology

- Historical origins: {", ".join(origin.strftime("%Y-%m-%d") for origin in FORECAST_ORIGINS)}.
- Horizons: 1 day, 30 days, 183 days, and 365 days.
- First forecast date: the calendar day immediately after the origin.
- Evaluated prediction rows: {prediction_count}.
- CatBoost hyperparameters and selected iterations were reused from
  `models/catboost_best_parameters.json`.
- No Optuna search was run.

## Training procedure

At each origin, a new CatBoost model was trained with feature-ready processed
rows whose target dates were on or before the origin. Both stations were used
where available. The selected iteration count and saved hyperparameters were
reused, with `random_seed=42`, `thread_count=2`, and the configured
categorical feature `site`.

## Recursive forecasting

For each station and origin, the initial history contained actual GHI only.
One day was predicted, appended to the artificial history, and the next feature
row was calculated from this history. Negative CatBoost predictions were
clipped to zero. Future actual GHI was not appended during recursive generation.

## Persistence baseline

Persistence predicts the origin-day actual GHI for every future day. It remains
constant across the horizon and is not updated with actual or predicted future
GHI.

## Leakage prevention

All lag and rolling features use only origin-day actual values and earlier
recursive predictions. Training rows were restricted to dates at or before the
origin and required `feature_ready=True`. Future GHI was merged only after all
recursive predictions for an evaluation window were generated. Duplicate,
missing, non-finite, and non-consecutive-data checks were applied.

## Metrics

MAE and RMSE are reported in kWh/m2/day. R2 is a descriptive skill measure.
Combined-site metrics concatenate corresponding observations directly;
station R2 values are not averaged.

## Origin and horizon metrics

```text
{metrics_table}
```

## Combined horizon comparison

```text
{comparison_table}
```

## Skipped evaluations

```text
{skipped_table}
```

## Limitations

- The dataset provides approximately two years of observations from only two
  stations and cannot establish nationwide or long-term climatology.
- Some origin/horizon combinations are unavailable because a station has fewer
  than the required number of complete future observations.
- Recursive errors may accumulate over 183 and 365 days.
- The 365-day results are sparse and should not be interpreted with the
  certainty of a rolling one-day test.
- Weather forecasts and external predictors are not used.
- The five-year output is an exploratory historical monthly-average projection,
  not a validated forecast.

## Rolling versus fixed-origin backtesting

The existing rolling one-day test measures repeated short-term updates. This
backtesting study instead starts at fixed historical origins and recursively
generates 30-, 183-, and 365-day sequences without later actual GHI in the
forecast loop. These are therefore genuinely fixed-origin multi-horizon
evaluations, not an aggregation of the existing one-day test.
"""


def plot_horizon_comparison(horizon_comparison: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = horizon_comparison[
        horizon_comparison["station"] == "All"
    ].copy()
    if all_rows.empty:
        return

    for metric, filename, ylabel in [
        ("MAE", "08_horizon_mae_comparison.png", "MAE (kWh/m2/day)"),
        ("RMSE", "09_horizon_rmse_comparison.png", "RMSE (kWh/m2/day)"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for model in ["CatBoost", "Persistence"]:
            model_rows = all_rows[all_rows["model"] == model].sort_values("horizon_days")
            if model_rows.empty:
                continue
            ax.plot(
                model_rows["horizon_days"],
                model_rows[metric],
                marker="o",
                linewidth=2,
                label=model,
            )
        ax.set_xticks([1, 30, 183, 365])
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Fixed-Origin {metric} by Forecast Horizon")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=150)
        plt.close(fig)


def plot_forecast_examples(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        return
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=False)

    for ax, site in zip(axes, ["Castlereagh", "Ridiyagama"]):
        site_rows = predictions[predictions["site"] == site]
        if site_rows.empty:
            ax.set_title(f"{site}: No complete backtest window")
            ax.axis("off")
            continue
        longest_horizon = int(site_rows["horizon_days"].max())
        longest = site_rows[site_rows["horizon_days"] == longest_horizon]
        origin = longest["forecast_origin"].max()
        example = longest[longest["forecast_origin"] == origin].copy()
        ax.plot(example["forecast_date"], example["actual_ghi"],
                label="Actual", linewidth=1.8)
        ax.plot(example["forecast_date"], example["catboost_prediction"],
                label="CatBoost", linewidth=1.8)
        ax.plot(example["forecast_date"], example["persistence_prediction"],
                label="Persistence", linewidth=1.5)
        ax.set_title(
            f"{site}: {longest_horizon}-Day Fixed-Origin Example "
            f"(Origin {origin.strftime('%Y-%m-%d')})"
        )
        ax.set_xlabel("Forecast date")
        ax.set_ylabel("Daily GHI (kWh/m2/day)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.autofmt_xdate()

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "10_multihorizon_forecast_examples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print("\nSTARTING LEAKAGE-FREE MULTI-HORIZON BACKTESTING\n")
    daily_data = load_and_validate_daily_data()
    feature_data = load_and_validate_features()
    parameters, iterations = load_parameters()
    print(
        f"Loaded {len(daily_data)} daily records and "
        f"{iterations} saved CatBoost iterations."
    )

    prediction_frames = []
    metric_rows = []
    skipped_rows = []

    for origin in FORECAST_ORIGINS:
        print(f"\nPROCESSING ORIGIN: {origin.strftime('%Y-%m-%d')}")
        try:
            model, training_count, training_last_date = train_origin_model(
                feature_data, origin, parameters, iterations
            )
            print(
                f"  CatBoost training rows={training_count}, "
                f"training_last_date={training_last_date.strftime('%Y-%m-%d')}"
            )
        except ValueError as error:
            reason = str(error)
            for site in ["Castlereagh", "Ridiyagama"]:
                for horizon in HORIZONS:
                    skipped_rows.append({
                        "site": site,
                        "forecast_origin": origin,
                        "horizon_days": horizon,
                        "reason": f"Origin model unavailable: {reason}",
                    })
            continue

        for site in ["Castlereagh", "Ridiyagama"]:
            for horizon in HORIZONS:
                complete, incomplete_reason = future_window_is_complete(
                    daily_data, site, origin, horizon
                )
                if not complete:
                    skipped_rows.append({
                        "site": site,
                        "forecast_origin": origin,
                        "horizon_days": horizon,
                        "reason": incomplete_reason,
                    })
                    print(
                        f"  SKIPPED {site} {horizon} days: "
                        f"{incomplete_reason}"
                    )
                    continue

                print(
                    f"  FORECASTING {site}: horizon={horizon} days"
                )
                try:
                    forecast = recursive_backtest(
                        model,
                        daily_data,
                        site,
                        origin,
                        horizon,
                        iterations,
                    )
                except ValueError as error:
                    skipped_rows.append({
                        "site": site,
                        "forecast_origin": origin,
                        "horizon_days": horizon,
                        "reason": str(error),
                    })
                    print(
                        f"  SKIPPED {site} {horizon} days: {error}"
                    )
                    continue

                prediction_frames.append(forecast)

                add_metrics(
                    forecast,
                    metric_rows,
                    station=site,
                    horizon_days=horizon,
                    origin=origin,
                )

                all_predictions = pd.concat(
                    [forecast], ignore_index=True
                )
                add_metrics(
                    all_predictions,
                    [],
                    station="Unused",
                    horizon_days=horizon,
                    origin=origin,
                )

    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames else pd.DataFrame()
    )
    metrics = (
        pd.DataFrame(metric_rows)
        if metric_rows else pd.DataFrame(
            columns=[
                "model", "station", "horizon_days", "forecast_origin",
                "evaluated_days", "MAE", "RMSE", "R2",
            ]
        )
    )
    skipped = (
        pd.DataFrame(skipped_rows)
        if skipped_rows else pd.DataFrame(
            columns=["site", "forecast_origin", "horizon_days", "reason"]
        )
    )

    # Combined metrics require direct concatenation, not averaging station R2.
    combined_rows = []
    if not predictions.empty:
        for model in ["CatBoost", "Persistence"]:
            for horizon in HORIZONS:
                for origin in FORECAST_ORIGINS:
                    subset = predictions[
                        (predictions["horizon_days"] == horizon)
                        & (predictions["forecast_origin"] == origin)
                    ]
                    if subset.empty:
                        continue
                    actual = subset["actual_ghi"].to_numpy(dtype=float)
                    predicted = (
                        subset["catboost_prediction"].to_numpy(dtype=float)
                        if model == "CatBoost"
                        else subset["persistence_prediction"].to_numpy(dtype=float)
                    )
                    combined = calculate_metrics(actual, predicted)
                    combined_rows.append({
                        "model": model,
                        "station": "All",
                        "horizon_days": horizon,
                        "forecast_origin": origin,
                        "evaluated_days": len(subset),
                        "MAE": combined["MAE"],
                        "RMSE": combined["RMSE"],
                        "R2": combined["R2"],
                    })
    if combined_rows:
        metrics = pd.concat(
            [metrics, pd.DataFrame(combined_rows)],
            ignore_index=True,
        )

    horizon_comparison = build_horizon_comparison(
        metrics, [predictions] if not predictions.empty else []
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not predictions.empty:
        predictions = predictions[
            [
                "site", "forecast_origin", "forecast_date", "horizon_days",
                "forecast_step", "actual_ghi", "catboost_prediction",
                "persistence_prediction", "catboost_absolute_error",
                "persistence_absolute_error",
            ]
        ].copy()
        predictions.to_csv(
            OUTPUT_DIR / "backtest_predictions.csv", index=False
        )
    else:
        pd.DataFrame(
            columns=[
                "site", "forecast_origin", "forecast_date", "horizon_days",
                "forecast_step", "actual_ghi", "catboost_prediction",
                "persistence_prediction", "catboost_absolute_error",
                "persistence_absolute_error",
            ]
        ).to_csv(OUTPUT_DIR / "backtest_predictions.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "backtest_metrics.csv", index=False)
    horizon_comparison.to_csv(
        OUTPUT_DIR / "backtest_horizon_comparison.csv", index=False
    )
    skipped.to_csv(
        OUTPUT_DIR / "backtest_skipped_evaluations.csv", index=False
    )

    report = create_report(
        metrics,
        horizon_comparison,
        skipped,
        len(predictions),
    )
    (OUTPUT_DIR / "BACKTESTING_REPORT.md").write_text(
        report, encoding="utf-8"
    )

    plot_horizon_comparison(horizon_comparison)
    plot_forecast_examples(predictions)

    print("\nBACKTESTING COMPLETED")
    print(f"Prediction rows: {len(predictions)}")
    print(f"Skipped combinations: {len(skipped)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
