import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.forecast_features import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_forecast_features_from_window,
    feature_values_from_window,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
DAILY_DATA_FILE = PROJECT_DIR / "data" / "processed" / "daily_ghi.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_FILE = MODEL_DIR / "daily_ghi_best_model.joblib"
BEST_COMPLEX_MODEL_FILE = MODEL_DIR / "daily_ghi_best_complex.joblib"
METRICS_FILE = REPORT_DIR / "daily_ghi_model_metrics.csv"
ROLLING_CV_SCORES_FILE = REPORT_DIR / "daily_ghi_rolling_cv_scores.csv"
VALIDATION_PREDICTIONS_FILE = REPORT_DIR / "daily_ghi_validation_predictions.csv"
PREDICTIONS_FILE = REPORT_DIR / "daily_ghi_test_predictions.csv"
METADATA_FILE = MODEL_DIR / "daily_ghi_model_metadata.json"

TARGET_COLUMN = "target_ghi_kwh_m2_day"
TRAIN_FRACTION = 0.70
VALIDATION_END_FRACTION = 0.85
ROLLING_CV_SPLITS = 3
ROLLING_CV_VALIDATION_DATES = 60

MODEL_CONFIGS = {
    "Linear Regression": [{}],
    "Random Forest": [
        {"n_estimators": 250, "max_depth": 6, "min_samples_leaf": 2},
        {"n_estimators": 400, "max_depth": 8, "min_samples_leaf": 5},
        {"n_estimators": 250, "max_depth": None, "min_samples_leaf": 5},
    ],
    "Gradient Boosting": [
        {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2},
        {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 2},
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
    ],
    "CatBoost": [
        {"iterations": 300, "depth": 4, "learning_rate": 0.03},
        {"iterations": 500, "depth": 4, "learning_rate": 0.05},
        {"iterations": 300, "depth": 6, "learning_rate": 0.05},
        {"iterations": 500, "depth": 6, "learning_rate": 0.03},
    ],
}


def build_supervised_data(daily_data: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"date", "site", "ghi_kwh_m2_day"}
    missing_columns = required_columns.difference(daily_data.columns)
    if missing_columns:
        raise ValueError(
            f"Daily dataset is missing columns: {sorted(missing_columns)}"
        )

    data = daily_data[["date", "site", "ghi_kwh_m2_day"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["ghi_kwh_m2_day"] = pd.to_numeric(
        data["ghi_kwh_m2_day"],
        errors="coerce",
    )
    data = data.dropna(subset=["date", "site", "ghi_kwh_m2_day"])

    if data.duplicated(["site", "date"]).any():
        raise ValueError("Daily dataset has duplicate site/date rows.")

    site_rows = []
    for site, site_data in data.groupby("site", sort=True):
        series = (
            site_data.set_index("date")["ghi_kwh_m2_day"]
            .sort_index()
            .asfreq("D")
        )
        rows = []
        for origin_date in series.index[:-1]:
            target_date = origin_date + pd.Timedelta(days=1)
            target = series.loc[target_date]
            if pd.isna(target):
                continue

            features = _feature_values(series, site, origin_date)
            if features is None:
                continue

            features["target_date"] = target_date
            features["origin_date"] = origin_date
            features[TARGET_COLUMN] = target
            rows.append(features)

        site_rows.append(pd.DataFrame(rows))

    if not site_rows:
        raise ValueError("No rows are available for model training.")

    supervised = pd.concat(site_rows, ignore_index=True)
    return supervised.sort_values(
        ["target_date", "site"]
    ).reset_index(drop=True)


def _feature_values(
    daily_ghi: pd.Series,
    site: str,
    origin_date: pd.Timestamp,
) -> dict[str, object] | None:
    history_dates = pd.date_range(
        end=origin_date,
        periods=30,
        freq="D",
    )
    history = daily_ghi.reindex(history_dates)
    if history.isna().any():
        return None

    target_date = origin_date + pd.Timedelta(days=1)
    return feature_values_from_window(
        history.to_numpy(dtype=float),
        site,
        target_date,
    )


def build_forecast_features(
    daily_history: pd.DataFrame,
    site: str,
    origin_date: str | pd.Timestamp,
) -> pd.DataFrame:
    required_columns = {"date", "site", "ghi_kwh_m2_day"}
    missing_columns = required_columns.difference(daily_history.columns)
    if missing_columns:
        raise ValueError(
            f"Daily dataset is missing columns: {sorted(missing_columns)}"
        )

    origin = pd.Timestamp(origin_date).normalize()
    site_data = daily_history.loc[
        daily_history["site"] == site,
        ["date", "ghi_kwh_m2_day"],
    ].copy()
    site_data["date"] = pd.to_datetime(
        site_data["date"],
        errors="coerce",
    )
    site_data["ghi_kwh_m2_day"] = pd.to_numeric(
        site_data["ghi_kwh_m2_day"],
        errors="coerce",
    )
    site_data = site_data.dropna(
        subset=["date", "ghi_kwh_m2_day"]
    )
    site_data = site_data.loc[site_data["date"] <= origin]

    if site_data["date"].duplicated().any():
        raise ValueError(f"History has duplicate dates for {site}.")

    series = (
        site_data.set_index("date")["ghi_kwh_m2_day"]
        .sort_index()
        .asfreq("D")
    )
    features = _feature_values(series, site, origin)
    if features is None:
        raise ValueError(
            "Provide 30 consecutive valid daily GHI values ending on "
            f"{origin.date()} for {site}."
        )
    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


def make_model(name: str, parameters: dict) -> Pipeline:
    if name == "Linear Regression":
        estimator = LinearRegression(**parameters)
        numeric_transformer = StandardScaler()
    elif name == "Random Forest":
        estimator = RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **parameters,
        )
        numeric_transformer = "passthrough"
    elif name == "Gradient Boosting":
        estimator = GradientBoostingRegressor(
            random_state=42,
            **parameters,
        )
        numeric_transformer = "passthrough"
    elif name == "CatBoost":
        estimator = CatBoostRegressor(
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            **parameters,
        )
        numeric_transformer = "passthrough"
    else:
        raise ValueError(f"Unknown model: {name}")

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "site",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["site"],
            ),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", estimator),
        ]
    )


def chronological_train_validation_test(
    supervised: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = np.array(sorted(supervised["target_date"].unique()))
    train_end_index = int(len(dates) * TRAIN_FRACTION)
    validation_end_index = int(len(dates) * VALIDATION_END_FRACTION)
    if (
        train_end_index <= 0
        or validation_end_index <= train_end_index
        or validation_end_index >= len(dates)
    ):
        raise ValueError(
            "Not enough unique target dates for chronological "
            "train/validation/test splits."
        )

    train_end_date = dates[train_end_index]
    validation_end_date = dates[validation_end_index]
    train = supervised.loc[
        supervised["target_date"] < train_end_date
    ].copy()
    validation = supervised.loc[
        (supervised["target_date"] >= train_end_date)
        & (supervised["target_date"] < validation_end_date)
    ].copy()
    test = supervised.loc[
        supervised["target_date"] >= validation_end_date
    ].copy()
    return train, validation, test


def rolling_origin_splits(
    supervised: pd.DataFrame,
    n_splits: int = ROLLING_CV_SPLITS,
    validation_size_dates: int = ROLLING_CV_VALIDATION_DATES,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    dates = np.array(sorted(supervised["target_date"].unique()))
    if n_splits < 2:
        raise ValueError("Rolling validation requires at least two splits.")
    if validation_size_dates < 1:
        raise ValueError("Validation window must contain at least one date.")
    if len(dates) <= n_splits * validation_size_dates:
        raise ValueError(
            "Not enough unique target dates for the requested rolling "
            "validation windows."
        )

    splitter = TimeSeriesSplit(
        n_splits=n_splits,
        test_size=validation_size_dates,
    )
    folds = []
    for training_indices, validation_indices in splitter.split(dates):
        training_dates = dates[training_indices]
        validation_dates = dates[validation_indices]
        training_fold = supervised.loc[
            supervised["target_date"].isin(training_dates)
        ].copy()
        validation_fold = supervised.loc[
            supervised["target_date"].isin(validation_dates)
        ].copy()
        folds.append((training_fold, validation_fold))
    return folds


def retain_shared_site_dates(supervised: pd.DataFrame) -> pd.DataFrame:
    site_count = supervised["site"].nunique()
    sites_per_date = supervised.groupby("target_date")["site"].nunique()
    shared_dates = sites_per_date.index[sites_per_date == site_count]
    return supervised.loc[
        supervised["target_date"].isin(shared_dates)
    ].copy()


def evaluate_regression(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def evaluate_site_scopes(
    data: pd.DataFrame,
    predictions: np.ndarray,
    split: str,
    model_name: str,
    parameters: dict,
    validation_mae: float | None = None,
    rolling_cv_mae: float | None = None,
) -> list[dict[str, object]]:
    evaluation = data[["site", TARGET_COLUMN]].copy()
    evaluation["prediction"] = predictions
    scopes = [("Combined", evaluation)]
    scopes.extend(
        (site, evaluation.loc[evaluation["site"] == site])
        for site in sorted(evaluation["site"].unique())
    )

    rows = []
    for site_scope, scope_data in scopes:
        rows.append(
            {
                "split": split,
                "site_scope": site_scope,
                "model": model_name,
                "selection_validation_mae": validation_mae,
                "selection_rolling_cv_mae": rolling_cv_mae,
                "parameters": json.dumps(parameters, sort_keys=True),
                "n_samples": len(scope_data),
                **evaluate_regression(
                    scope_data[TARGET_COLUMN].to_numpy(),
                    scope_data["prediction"].to_numpy(),
                ),
            }
        )
    return rows


def prediction_output(
    data: pd.DataFrame,
    predictions: np.ndarray,
) -> pd.DataFrame:
    output = data[
        ["target_date", "origin_date", "site", TARGET_COLUMN]
    ].copy()
    output = output.rename(
        columns={TARGET_COLUMN: "actual_ghi_kwh_m2_day"}
    )
    output["prediction"] = predictions
    return output


def select_best_model(validation_scores: dict[str, float]) -> str:
    if not validation_scores:
        raise ValueError("No validation scores are available for model selection.")
    return min(validation_scores, key=validation_scores.get)


def main() -> None:
    if not DAILY_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Daily dataset not found: {DAILY_DATA_FILE}. "
            "Run src/prepare_daily_ghi.py first."
        )

    daily_data = pd.read_csv(DAILY_DATA_FILE)
    all_supervised = build_supervised_data(daily_data)
    supervised = retain_shared_site_dates(all_supervised)
    train, validation, test = chronological_train_validation_test(supervised)
    rolling_folds = rolling_origin_splits(train)
    train_and_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    fitted_models = {}
    validation_scores = {}
    selected_parameters = {}
    metric_rows = []
    rolling_cv_rows = []
    rolling_cv_scores = {}
    validation_predictions = None
    test_predictions = None

    persistence_train = train["ghi_lag_1"].to_numpy()
    metric_rows.extend(
        evaluate_site_scopes(
            train,
            persistence_train,
            "train",
            "Persistence (previous day)",
            {},
        )
    )

    persistence_validation = validation["ghi_lag_1"].to_numpy()
    metric_rows.extend(
        evaluate_site_scopes(
            validation,
            persistence_validation,
            "validation",
            "Persistence (previous day)",
            {},
        )
    )
    validation_predictions = prediction_output(
        validation,
        persistence_validation,
    ).rename(columns={"prediction": "persistence_prediction"})

    persistence_test = test["ghi_lag_1"].to_numpy()
    metric_rows.extend(
        evaluate_site_scopes(
            test,
            persistence_test,
            "test",
            "Persistence (previous day)",
            {},
        )
    )
    test_predictions = prediction_output(
        test,
        persistence_test,
    ).rename(columns={"prediction": "persistence_prediction"})

    weekly_persistence_predictions = {}
    for split_name, split_data in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        weekly_predictions = split_data["ghi_lag_7"].to_numpy()
        metric_rows.extend(
            evaluate_site_scopes(
                split_data,
                weekly_predictions,
                split_name,
                "Persistence (7 days ago)",
                {},
            )
        )
        weekly_persistence_predictions[split_name] = prediction_output(
            split_data,
            weekly_predictions,
        ).rename(columns={"prediction": "weekly_persistence_prediction"})

    validation_predictions = validation_predictions.merge(
        weekly_persistence_predictions["validation"][
            ["target_date", "site", "weekly_persistence_prediction"]
        ],
        on=["target_date", "site"],
        how="left",
        validate="one_to_one",
    )
    test_predictions = test_predictions.merge(
        weekly_persistence_predictions["test"][
            ["target_date", "site", "weekly_persistence_prediction"]
        ],
        on=["target_date", "site"],
        how="left",
        validate="one_to_one",
    )

    for name, candidates in MODEL_CONFIGS.items():
        candidate_scores = []
        for parameters in candidates:
            fold_scores = []
            candidate_fold_rows = []
            for fold_number, (fold_train, fold_validation) in enumerate(
                rolling_folds,
                start=1,
            ):
                fold_model = make_model(name, parameters)
                fold_model.fit(
                    fold_train[FEATURE_COLUMNS],
                    fold_train[TARGET_COLUMN],
                )
                fold_prediction = fold_model.predict(
                    fold_validation[FEATURE_COLUMNS]
                )
                fold_metrics = evaluate_regression(
                    fold_validation[TARGET_COLUMN].to_numpy(),
                    fold_prediction,
                )
                fold_scores.append(fold_metrics["mae"])
                candidate_fold_rows.append(
                    {
                        "model": name,
                        "parameters": json.dumps(parameters, sort_keys=True),
                        "fold": fold_number,
                        "first_training_target_date": str(
                            fold_train["target_date"].min().date()
                        ),
                        "last_training_target_date": str(
                            fold_train["target_date"].max().date()
                        ),
                        "first_validation_target_date": str(
                            fold_validation["target_date"].min().date()
                        ),
                        "last_validation_target_date": str(
                            fold_validation["target_date"].max().date()
                        ),
                        "training_site_days": len(fold_train),
                        "validation_site_days": len(fold_validation),
                        **fold_metrics,
                    }
                )

            mean_cv_mae = float(np.mean(fold_scores))
            std_cv_mae = float(np.std(fold_scores, ddof=1))
            for row in candidate_fold_rows:
                row["mean_cv_mae"] = mean_cv_mae
                row["std_cv_mae"] = std_cv_mae
            rolling_cv_rows.extend(candidate_fold_rows)
            candidate_scores.append((mean_cv_mae, parameters))

        if not candidate_scores:
            raise ValueError(f"No parameter candidates configured for {name}.")

        best_cv_mae, best_parameters = min(
            candidate_scores,
            key=lambda result: result[0],
        )
        best_train_model = make_model(name, best_parameters)
        best_train_model.fit(
            train[FEATURE_COLUMNS],
            train[TARGET_COLUMN],
        )
        best_validation_mae = float(
            mean_absolute_error(
                validation[TARGET_COLUMN],
                best_train_model.predict(validation[FEATURE_COLUMNS]),
            )
        )

        validation_scores[name] = best_validation_mae
        selected_parameters[name] = best_parameters
        rolling_cv_scores[name] = best_cv_mae

        train_prediction = best_train_model.predict(train[FEATURE_COLUMNS])
        validation_prediction = best_train_model.predict(
            validation[FEATURE_COLUMNS]
        )
        metric_rows.extend(
            evaluate_site_scopes(
                train,
                train_prediction,
                "train",
                name,
                best_parameters,
                best_validation_mae,
                best_cv_mae,
            )
        )
        metric_rows.extend(
            evaluate_site_scopes(
                validation,
                validation_prediction,
                "validation",
                name,
                best_parameters,
                best_validation_mae,
                best_cv_mae,
            )
        )
        validation_model_predictions = prediction_output(
            validation,
            validation_prediction,
        )
        validation_predictions = validation_predictions.merge(
            validation_model_predictions[
                ["target_date", "site", "prediction"]
            ].rename(
                columns={
                    "prediction": f"{name.lower().replace(' ', '_')}_prediction"
                }
            ),
            on=["target_date", "site"],
            how="left",
            validate="one_to_one",
        )

        refit_model = make_model(name, best_parameters)
        refit_model.fit(
            train_and_validation[FEATURE_COLUMNS],
            train_and_validation[TARGET_COLUMN],
        )
        fitted_models[name] = refit_model
        test_prediction = refit_model.predict(test[FEATURE_COLUMNS])
        metric_rows.extend(
            evaluate_site_scopes(
                test,
                test_prediction,
                "test",
                name,
                best_parameters,
                best_validation_mae,
                best_cv_mae,
            )
        )
        test_model_predictions = prediction_output(test, test_prediction)
        test_predictions = test_predictions.merge(
            test_model_predictions[
                ["target_date", "site", "prediction"]
            ].rename(
                columns={
                    "prediction": f"{name.lower().replace(' ', '_')}_prediction"
                }
            ),
            on=["target_date", "site"],
            how="left",
            validate="one_to_one",
        )

    advanced_models = ("Random Forest", "Gradient Boosting", "CatBoost")
    best_model_name = select_best_model(validation_scores)
    best_complex_name = min(
        advanced_models,
        key=lambda name: validation_scores[name],
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_models[best_model_name], MODEL_FILE)
    joblib.dump(
        fitted_models[best_complex_name],
        BEST_COMPLEX_MODEL_FILE,
    )
    pd.DataFrame(metric_rows).to_csv(METRICS_FILE, index=False)
    pd.DataFrame(rolling_cv_rows).to_csv(
        ROLLING_CV_SCORES_FILE,
        index=False,
    )
    validation_predictions.to_csv(
        VALIDATION_PREDICTIONS_FILE,
        index=False,
    )
    test_predictions.to_csv(PREDICTIONS_FILE, index=False)

    split_ranges = {}
    for split_name, split_data in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        split_ranges[split_name] = {
            "first_target_date": str(
                split_data["target_date"].min().date()
            ),
            "last_target_date": str(
                split_data["target_date"].max().date()
            ),
            "site_days": len(split_data),
            "unique_target_dates": int(
                split_data["target_date"].nunique()
            ),
        }

    rolling_cv_fold_ranges = [
        {
            "fold": fold_number,
            "first_training_target_date": str(
                fold_train["target_date"].min().date()
            ),
            "last_training_target_date": str(
                fold_train["target_date"].max().date()
            ),
            "first_validation_target_date": str(
                fold_validation["target_date"].min().date()
            ),
            "last_validation_target_date": str(
                fold_validation["target_date"].max().date()
            ),
        }
        for fold_number, (fold_train, fold_validation) in enumerate(
            rolling_folds,
            start=1,
        )
    ]
    metadata = {
        "selected_model": best_model_name,
        "selected_parameters": selected_parameters[best_model_name],
        "selection_metric": (
            "lowest combined-site validation MAE after rolling-CV "
            "hyperparameter selection"
        ),
        "selection_validation_mae": validation_scores[best_model_name],
        "selection_rolling_cv_mae": rolling_cv_scores[best_model_name],
        "best_complex_model": best_complex_name,
        "best_complex_validation_mae": validation_scores[best_complex_name],
        "rolling_cv": {
            "method": "expanding-window TimeSeriesSplit",
            "n_splits": ROLLING_CV_SPLITS,
            "validation_size_target_dates": ROLLING_CV_VALIDATION_DATES,
            "hyperparameters_selected_by": "mean fold MAE",
            "fold_ranges": rolling_cv_fold_ranges,
        },
        "target": "Daily GHI for target_date in kWh/m^2/day",
        "forecast_horizon_days": 1,
        "evaluation_scope": (
            "Combined-site and per-site metrics on shared target dates"
        ),
        "production_model_training_last_target_date": str(
            train_and_validation["target_date"].max().date()
        ),
        "features": FEATURE_COLUMNS,
        "split_ranges": split_ranges,
    }
    METADATA_FILE.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("Chronological splits:")
    print(json.dumps(split_ranges, indent=2))
    print(
        "Selected model by combined-site validation MAE: "
        f"{best_model_name} ({validation_scores[best_model_name]:.3f})"
    )
    print(
        "Best ensemble model by combined-site validation MAE: "
        f"{best_complex_name} ({validation_scores[best_complex_name]:.3f})"
    )
    print("Hyperparameters selected by rolling-CV mean MAE:")
    print(
        pd.DataFrame(
            [
                {
                    "model": name,
                    "rolling_cv_mae": rolling_cv_scores[name],
                    "validation_mae": validation_scores[name],
                    "parameters": json.dumps(
                        selected_parameters[name],
                        sort_keys=True,
                    ),
                }
                for name in MODEL_CONFIGS
            ]
        ).to_string(index=False)
    )
    print(
        pd.DataFrame(metric_rows)
        .query("split == 'test'")
        .to_string(index=False)
    )
    print(f"Saved model: {MODEL_FILE}")
    print(f"Saved best ensemble model: {BEST_COMPLEX_MODEL_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")
    print(f"Saved rolling-CV scores: {ROLLING_CV_SCORES_FILE}")
    print(f"Saved validation predictions: {VALIDATION_PREDICTIONS_FILE}")
    print(f"Saved test predictions: {PREDICTIONS_FILE}")


if __name__ == "__main__":
    main()
