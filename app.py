import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.train_daily_ghi_model import build_forecast_features


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "models" / "daily_ghi_best_model.joblib"
MODEL_METADATA_FILE = PROJECT_DIR / "models" / "daily_ghi_model_metadata.json"
DAILY_DATA_FILE = PROJECT_DIR / "data" / "processed" / "daily_ghi.csv"
METRICS_FILE = PROJECT_DIR / "reports" / "daily_ghi_model_metrics.csv"
VALIDATION_PREDICTIONS_FILE = (
    PROJECT_DIR / "reports" / "daily_ghi_validation_predictions.csv"
)
TEST_PREDICTIONS_FILE = PROJECT_DIR / "reports" / "daily_ghi_test_predictions.csv"
TRAINED_SITES = ("Castlereagh", "Ridiyagama")

st.set_page_config(
    page_title="Sri Lanka Solar Intelligence",
    page_icon="☀️",
    layout="centered",
)
st.title("Sri Lanka Solar Intelligence")
st.subheader("Daily solar-radiation analysis and next-day prediction")
st.write(
    "Estimate daily global horizontal irradiance (GHI) in kWh/m²/day "
    "from historical measurements at the Castlereagh and Ridiyagama stations."
)
st.info(
    "This is a research demonstration based on two Sri Lankan stations, "
    "not a live weather forecast or a prediction of electricity generation."
)
st.caption("Selected model is determined by validation MAE, not test results.")

if not MODEL_FILE.exists() or not MODEL_METADATA_FILE.exists():
    st.error(
        "The trained model is missing. Run "
        "`python src\\train_daily_ghi_model.py` first."
    )
    st.stop()

if not DAILY_DATA_FILE.exists():
    st.error(f"The default daily dataset is missing: {DAILY_DATA_FILE}")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_default_history():
    return pd.read_csv(DAILY_DATA_FILE)


model = load_model()
metadata = json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
st.caption(
    f"Production model: {metadata['selected_model']} "
    "(selected using validation MAE)."
)
history_file = st.file_uploader(
    "Optional: upload daily history CSV",
    type=["csv"],
    help=(
        "Required columns: date, site, ghi_kwh_m2_day. "
        "The forecast uses only rows on or before your selected cutoff date."
    ),
)
history = (
    pd.read_csv(history_file)
    if history_file is not None
    else load_default_history()
)

required_columns = {"date", "site", "ghi_kwh_m2_day"}
missing_columns = required_columns.difference(history.columns)
if missing_columns:
    st.error(
        "The uploaded CSV is missing required columns: "
        + ", ".join(sorted(missing_columns))
    )
    st.stop()

original_row_count = len(history)
history["date"] = pd.to_datetime(
    history["date"],
    errors="coerce",
).dt.normalize()
history["ghi_kwh_m2_day"] = pd.to_numeric(
    history["ghi_kwh_m2_day"],
    errors="coerce",
)
history = history.dropna(subset=["date", "site", "ghi_kwh_m2_day"])
if len(history) < original_row_count:
    st.warning(
        f"Ignored {original_row_count - len(history)} rows with missing or "
        "invalid date, site, or GHI values."
    )
if history.duplicated(["site", "date"]).any():
    st.error("The history file contains duplicate site/date rows.")
    st.stop()
available_sites = [
    site for site in TRAINED_SITES if site in set(history["site"])
]
if not available_sites:
    st.error("The history file must contain Castlereagh or Ridiyagama data.")
    st.stop()

with st.form("forecast_inputs"):
    site = st.selectbox("Measurement station", available_sites)
    site_dates = sorted(
        pd.Timestamp(value)
        for value in history.loc[
            history["site"] == site,
            "date",
        ].dt.normalize().unique()
    )
    available_date_set = set(site_dates)
    origin_dates = [
        origin_date
        for origin_date in site_dates
        if all(
            origin_date - pd.Timedelta(days=offset) in available_date_set
            for offset in range(30)
        )
    ]

    if not origin_dates:
        st.error(
            "This station needs at least 30 consecutive daily GHI records "
            "before a prediction can be made."
        )
        st.stop()

    cutoff_date = st.date_input(
        "Use measurements through",
        value=origin_dates[-1].date(),
        min_value=origin_dates[0].date(),
        max_value=origin_dates[-1].date(),
    )
    submitted = st.form_submit_button("Predict next day")

if submitted:
    origin = pd.Timestamp(cutoff_date)
    if origin not in available_date_set or origin not in origin_dates:
        st.error(
            "Choose a cutoff date with 30 consecutive valid daily readings."
        )
        st.stop()

    features = build_forecast_features(history, site, origin)
    prediction = float(model.predict(features)[0])
    target_date = origin + pd.Timedelta(days=1)
    st.metric(
        label=f"Predicted daily GHI at {site} for {target_date:%Y-%m-%d}",
        value=f"{prediction:.2f} kWh/m²/day",
    )
    st.caption(
        f"Input history ends on {origin:%Y-%m-%d}. "
        "Measurements from the predicted day are not used as model inputs."
    )

site_history = (
    history.loc[history["site"] == site]
    .sort_values("date")
    .set_index("date")
)
st.header("Historical trend")
st.caption(
    f"Daily measured GHI at {site}. Gaps represent dates that did not "
    "meet the data-preparation coverage requirement."
)
st.line_chart(site_history["ghi_kwh_m2_day"])

monthly_history = (
    site_history["ghi_kwh_m2_day"]
    .resample("MS")
    .mean()
    .dropna()
    .rename("monthly_mean_ghi_kwh_m2_day")
)
st.subheader("Monthly mean daily GHI")
st.bar_chart(monthly_history)

if METRICS_FILE.exists():
    metrics = pd.read_csv(METRICS_FILE)
    st.header("Model comparison")
    metric_split = st.selectbox(
        "Evaluation period",
        ["test", "validation", "train"],
        key="metric_split",
    )
    metric_scopes = metrics.loc[
        metrics["split"] == metric_split,
        "site_scope",
    ].dropna().unique().tolist()
    default_scope = site if site in metric_scopes else "Combined"
    selected_scope = st.selectbox(
        "Evaluation scope",
        metric_scopes,
        index=metric_scopes.index(default_scope),
        key="metric_scope",
    )
    selected_metrics = metrics.loc[
        (metrics["split"] == metric_split)
        & (metrics["site_scope"] == selected_scope),
        ["model", "n_samples", "mae", "rmse", "r2"],
    ].sort_values("mae")
    st.dataframe(
        selected_metrics.round(3),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Actual and predicted GHI")
    prediction_split = st.selectbox(
        "Prediction period",
        ["test", "validation"],
        key="prediction_split",
    )
    prediction_file = (
        TEST_PREDICTIONS_FILE
        if prediction_split == "test"
        else VALIDATION_PREDICTIONS_FILE
    )
    if prediction_file.exists():
        predictions = pd.read_csv(
            prediction_file,
            parse_dates=["target_date"],
        )
        site_predictions = predictions.loc[
            predictions["site"] == site
        ].sort_values("target_date")
        prediction_columns = [
            column
            for column in site_predictions.columns
            if column.endswith("_prediction")
        ]
        prediction_names = {
            column: column.removesuffix("_prediction").replace("_", " ").title()
            for column in prediction_columns
        }
        if prediction_columns:
            selected_prediction = st.selectbox(
                "Model prediction",
                prediction_columns,
                format_func=lambda column: prediction_names[column],
                key="prediction_model",
            )
            comparison = site_predictions.set_index("target_date")[
                [
                    "actual_ghi_kwh_m2_day",
                    selected_prediction,
                ]
            ].rename(
                columns={
                    "actual_ghi_kwh_m2_day": "Actual",
                    selected_prediction: prediction_names[
                        selected_prediction
                    ],
                }
            )
            st.line_chart(comparison)
    else:
        st.warning(
            f"No {prediction_split} prediction report found. "
            "Run the training script to generate it."
        )
else:
    st.warning(
        "Model evaluation report is missing. Run "
        "`python src\\train_daily_ghi_model.py` to generate it."
    )
