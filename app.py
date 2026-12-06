import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.forecasting import recursive_daily_forecast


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
TARGET_COLUMN = "ghi_kwh_m2_day"
FORECAST_COLUMN = "predicted_ghi_kwh_m2_day"
HISTORY_WINDOWS = {
    "1 month": pd.DateOffset(months=1),
    "6 months": pd.DateOffset(months=6),
    "1 year": pd.DateOffset(years=1),
    "5 years": pd.DateOffset(years=5),
    "All available": None,
}
FORECAST_HORIZONS = {
    "Next day": pd.DateOffset(days=1),
    "1 month": pd.DateOffset(months=1),
    "6 months": pd.DateOffset(months=6),
    "1 year": pd.DateOffset(years=1),
}

st.set_page_config(
    page_title="Sri Lanka Solar Intelligence",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f3f8fc 0%, #ffffff 24rem);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4ebf2;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 3px 14px rgba(27, 55, 82, 0.05);
    }
    [data-testid="stSidebar"] {
        background: #f7fafc;
        border-right: 1px solid #e4ebf2;
    }
    h1, h2, h3 {
        letter-spacing: -0.02em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_FILE.exists() or not MODEL_METADATA_FILE.exists():
    st.error(
        "The trained model is missing. Run "
        "`python src\\train_daily_ghi_model.py` first."
    )
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_default_history():
    return pd.read_csv(DAILY_DATA_FILE)


model = load_model()
metadata = json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
selected_model_name = metadata["selected_model"]

st.title("☀️ Sri Lanka Solar Intelligence")
st.markdown(
    "### Daily solar-radiation insights and forecast scenarios"
)
st.caption(
    f"Production model: **{selected_model_name}** · "
    "Selected using chronological validation, not test results."
)

with st.sidebar:
    st.header("Forecast controls")
    history_file = st.file_uploader(
        "Upload updated daily station data",
        type=["csv"],
        help=(
            "Required columns: date, site, ghi_kwh_m2_day. Uploading a CSV "
            "refreshes the data used for this session; it does not connect "
            "to a live sensor or weather service."
        ),
    )

if history_file is not None:
    try:
        history = pd.read_csv(history_file)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        st.stop()
    data_source = "Uploaded CSV"
elif DAILY_DATA_FILE.exists():
    history = load_default_history()
    data_source = "Bundled station dataset"
else:
    st.error(
        "The bundled daily dataset is missing. Upload a prepared daily CSV "
        "with `date`, `site`, and `ghi_kwh_m2_day` columns."
    )
    st.stop()

required_columns = {"date", "site", TARGET_COLUMN}
missing_columns = required_columns.difference(history.columns)
if missing_columns:
    st.error(
        "The daily dataset is missing required columns: "
        + ", ".join(sorted(missing_columns))
    )
    st.stop()

history = history[["date", "site", TARGET_COLUMN]].copy()
history["date"] = pd.to_datetime(
    history["date"],
    errors="coerce",
).dt.normalize()
history["site"] = history["site"].astype("string").str.strip()
history[TARGET_COLUMN] = pd.to_numeric(
    history[TARGET_COLUMN],
    errors="coerce",
)
valid_ghi = np.isfinite(history[TARGET_COLUMN].to_numpy(dtype=float))
valid_rows = (
    history["date"].notna().to_numpy()
    & history["site"].notna().to_numpy()
    & valid_ghi
)
invalid_row_count = int((~valid_rows).sum())
if invalid_row_count:
    st.warning(
        f"Ignored {invalid_row_count} rows with invalid dates, site names, "
        "or non-finite GHI values."
    )
    history = history.loc[valid_rows].copy()

if history.empty:
    st.error("No valid daily station readings are available.")
    st.stop()
if (history[TARGET_COLUMN] < 0).any():
    st.error(
        "Daily GHI values cannot be negative. Correct the uploaded data "
        "before forecasting."
    )
    st.stop()
if history.duplicated(["site", "date"]).any():
    st.error("The daily dataset contains duplicate site/date rows.")
    st.stop()

unsupported_sites = sorted(set(history["site"]) - set(TRAINED_SITES))
if unsupported_sites:
    st.warning(
        "Rows for untrained stations were ignored: "
        + ", ".join(unsupported_sites)
    )
    history = history.loc[history["site"].isin(TRAINED_SITES)].copy()

available_sites = [
    site for site in TRAINED_SITES if site in set(history["site"])
]
if not available_sites:
    st.error(
        "The dataset must contain Castlereagh or Ridiyagama station data."
    )
    st.stop()

with st.sidebar:
    if data_source == "Uploaded CSV":
        st.caption("Source: uploaded readings · refresh the file to update.")
    else:
        st.caption("Source: saved local station data · not automatically live.")

    preferred_site_index = (
        available_sites.index("Castlereagh")
        if "Castlereagh" in available_sites
        else 0
    )
    site = st.selectbox(
        "Measurement station",
        available_sites,
        index=preferred_site_index,
    )

site_history = (
    history.loc[history["site"] == site]
    .sort_values("date")
    .reset_index(drop=True)
)
site_dates = pd.DatetimeIndex(site_history["date"].unique()).sort_values()
available_date_set = set(site_dates)
origin_dates = [
    date
    for date in site_dates
    if all(
        date - pd.Timedelta(days=offset) in available_date_set
        for offset in range(30)
    )
]
if not origin_dates:
    st.error(
        f"{site} needs at least 30 consecutive daily GHI readings before "
        "a forecast can be made."
    )
    st.stop()

with st.sidebar:
    cutoff_date = st.date_input(
        "Forecast origin (data through)",
        value=origin_dates[-1].date(),
        min_value=origin_dates[0].date(),
        max_value=origin_dates[-1].date(),
    )
    forecast_horizon = st.selectbox(
        "Future forecast horizon",
        list(FORECAST_HORIZONS),
        help=(
            "Forecasts beyond one day recursively feed model predictions "
            "back into their own inputs."
        ),
    )
    history_window = st.selectbox(
        "Historical chart window",
        list(HISTORY_WINDOWS),
        index=2,
    )
    forecast_requested = st.button(
        "Generate forecast",
        type="primary",
        use_container_width=True,
    )

origin = pd.Timestamp(cutoff_date).normalize()
latest_observation_date = site_history["date"].max()
latest_observation = site_history.loc[
    site_history["date"] == latest_observation_date,
    TARGET_COLUMN,
].iloc[-1]
days_since_observation = (
    pd.Timestamp.now().normalize() - latest_observation_date
).days

st.markdown(
    "Explore historical station measurements, then generate a forecast from "
    "the selected cutoff date. The app forecasts GHI irradiation, not PV "
    "electricity generation."
)
if days_since_observation > 1:
    st.warning(
        f"The latest {site} observation is **{latest_observation_date:%Y-%m-%d}** "
        f"({days_since_observation} days old). This is a forecast from saved "
        "or uploaded historical data, not a live weather forecast. Upload "
        "new station readings to refresh its starting point."
    )
elif days_since_observation < 0:
    st.warning(
        "The dataset contains a future-dated observation. Verify its date "
        "before interpreting forecasts."
    )
else:
    st.success(
        f"Recent station data is available through "
        f"**{latest_observation_date:%Y-%m-%d}**. Forecasts still use only "
        "the uploaded measurements and are not connected to a live feed."
    )

recent_observations = site_history.loc[site_history["date"] <= origin]
recent_mean = recent_observations.tail(30)[TARGET_COLUMN].mean()
summary_columns = st.columns(2)
summary_columns[0].metric(
    "Latest GHI",
    f"{latest_observation:.2f}",
    help=(
        "kWh/m²/day. Latest "
        f"{site} observation in the selected dataset."
    ),
)
summary_columns[1].metric(
    "30-day mean GHI",
    f"{recent_mean:.2f}",
    help="kWh/m²/day.",
)
st.caption(
    f"Data through {origin:%Y-%m-%d} · Source: {data_source} · "
    "GHI in kWh/m²/day."
)

forecast_tab, trends_tab, performance_tab = st.tabs(
    ["Forecast", "History & trends", "Model performance"]
)

with forecast_tab:
    st.subheader(f"{forecast_horizon} projection")
    st.caption(
        f"Station: {site} · Inputs stop at {origin:%Y-%m-%d} · "
        f"Model: {selected_model_name}"
    )
    if forecast_horizon != "Next day":
        st.warning(
            "Experimental recursive projection: this model was evaluated "
            "for one-day-ahead forecasting only. Forecasted GHI is reused "
            "as future input; no weather forecast is supplied, and calibrated "
            "uncertainty intervals are not available. Long-range values are "
            "illustrative, not reliable climate or resource forecasts."
        )

    if forecast_requested:
        forecast_end = origin + FORECAST_HORIZONS[forecast_horizon]
        if days_since_observation > 1:
            st.warning(
                f"Historical replay only: saved {site} readings end on "
                f"{latest_observation_date:%Y-%m-%d}. This projection uses "
                f"data through {origin:%Y-%m-%d} and its first target is "
                f"{origin + pd.Timedelta(days=1):%Y-%m-%d}; it is not a "
                "forecast for the current date."
            )
        try:
            forecast = recursive_daily_forecast(
                model,
                history,
                site,
                origin,
                forecast_end,
            )
        except ValueError as error:
            st.error(f"Could not generate the forecast: {error}")
        else:
            clipped_count = int((forecast["raw_prediction"] < 0).sum())
            if clipped_count:
                st.warning(
                    f"{clipped_count} negative model outputs were clipped to "
                    "zero because daily GHI cannot be negative."
                )
            forecast_columns = st.columns(3)
            forecast_columns[0].metric(
                "Mean GHI",
                f"{forecast[FORECAST_COLUMN].mean():.2f}",
                help="kWh/m²/day.",
            )
            forecast_columns[1].metric(
                "Final-day GHI",
                f"{forecast[FORECAST_COLUMN].iloc[-1]:.2f}",
                help="kWh/m²/day.",
            )
            forecast_columns[2].metric(
                "End date",
                f"{forecast['date'].iloc[-1]:%d %b}",
            )
            st.caption("Projected GHI values are in kWh/m²/day.")
            if METRICS_FILE.exists():
                forecast_metrics = pd.read_csv(METRICS_FILE)
                test_metric = forecast_metrics.loc[
                    (forecast_metrics["split"] == "test")
                    & (forecast_metrics["site_scope"] == site)
                    & (forecast_metrics["model"] == selected_model_name),
                    "mae",
                ]
                if not test_metric.empty:
                    st.caption(
                        f"One-day-ahead held-out test MAE for {site}: "
                        f"{test_metric.iloc[0]:.2f} kWh/m²/day. This is a "
                        "historical average error, not a confidence interval."
                    )

            recent_start = origin - pd.Timedelta(days=30)
            recent_history = site_history.loc[
                site_history["date"].between(recent_start, origin)
            ]
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=recent_history["date"],
                    y=recent_history[TARGET_COLUMN],
                    mode="lines",
                    name="Observed daily GHI",
                    line={"color": "#274c77", "width": 2},
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=forecast["date"],
                    y=forecast[FORECAST_COLUMN],
                    mode="lines",
                    name="Recursive projection",
                    line={"color": "#f28e2b", "width": 2.5},
                )
            )
            figure.add_vline(
                x=origin.to_pydatetime(),
                line_dash="dash",
                line_color="#7c8794",
                annotation_text="Forecast origin",
            )
            figure.update_layout(
                title="Observed history and projected daily GHI",
                xaxis_title="Date",
                yaxis_title="Daily GHI (kWh/m²/day)",
                template="plotly_white",
                height=480,
                hovermode="x unified",
                legend={"orientation": "h", "y": 1.12},
                margin={"l": 10, "r": 10, "t": 70, "b": 10},
            )
            figure.update_yaxes(rangemode="tozero", gridcolor="#e8edf2")
            figure.update_xaxes(showgrid=False)
            st.plotly_chart(
                figure,
                use_container_width=True,
                config={"displaylogo": False},
            )
            st.caption(
                "The orange line is a recursive model projection. It is not "
                "a live meteorological forecast, and no confidence interval "
                "is implied."
            )
    else:
        st.info(
            "Choose a station, forecast origin, and horizon in the sidebar, "
            "then select **Generate forecast**."
        )

with trends_tab:
    st.subheader(f"{site} historical solar profile")
    history_through_origin = site_history.loc[
        site_history["date"] <= origin
    ].copy()
    selected_window_offset = HISTORY_WINDOWS[history_window]
    if selected_window_offset is None:
        window_start = history_through_origin["date"].min()
    else:
        window_start = origin - selected_window_offset
    displayed_history = history_through_origin.loc[
        history_through_origin["date"] >= window_start
    ]
    if history_window == "5 years":
        st.caption(
            "Showing all available observations within the selected 5-year "
            "window; the local record may cover less than five years."
        )
    else:
        st.caption(
            f"Observed daily GHI from {displayed_history['date'].min():%Y-%m-%d} "
            f"through {origin:%Y-%m-%d}. Missing dates are not interpolated."
        )

    history_figure = go.Figure(
        go.Scatter(
            x=displayed_history["date"],
            y=displayed_history[TARGET_COLUMN],
            mode="lines",
            name="Observed daily GHI",
            line={"color": "#287271", "width": 1.8},
        )
    )
    history_figure.update_layout(
        title=f"Daily GHI · {history_window}",
        xaxis_title="Date",
        yaxis_title="Daily GHI (kWh/m²/day)",
        template="plotly_white",
        height=430,
        hovermode="x unified",
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
    )
    history_figure.update_yaxes(rangemode="tozero", gridcolor="#e8edf2")
    history_figure.update_xaxes(showgrid=False)
    st.plotly_chart(
        history_figure,
        use_container_width=True,
        config={"displaylogo": False},
    )

    monthly_history = (
        displayed_history.set_index("date")[TARGET_COLUMN]
        .resample("MS")
        .mean()
        .dropna()
    )
    monthly_figure = go.Figure(
        go.Bar(
            x=monthly_history.index,
            y=monthly_history,
            marker_color="#4c956c",
            name="Monthly mean",
        )
    )
    monthly_figure.update_layout(
        title="Monthly mean daily GHI",
        xaxis_title="Month",
        yaxis_title="Mean daily GHI (kWh/m²/day)",
        template="plotly_white",
        height=350,
        margin={"l": 10, "r": 10, "t": 60, "b": 10},
    )
    monthly_figure.update_yaxes(rangemode="tozero", gridcolor="#e8edf2")
    monthly_figure.update_xaxes(showgrid=False)
    st.plotly_chart(
        monthly_figure,
        use_container_width=True,
        config={"displaylogo": False},
    )

with performance_tab:
    st.subheader("Chronological model evaluation")
    st.caption(
        "The production model is chosen on validation MAE. Test results are "
        "shown for final evaluation and are not used to select a model."
    )
    if METRICS_FILE.exists():
        metrics = pd.read_csv(METRICS_FILE)
        metric_controls = st.columns(2)
        metric_split = metric_controls[0].selectbox(
            "Evaluation period",
            ["test", "validation", "train"],
            key="metric_split",
        )
        metric_scopes = metrics.loc[
            metrics["split"] == metric_split,
            "site_scope",
        ].dropna().unique().tolist()
        default_scope = site if site in metric_scopes else "Combined"
        selected_scope = metric_controls[1].selectbox(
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
        sample_count = (
            int(selected_metrics["n_samples"].iloc[0])
            if not selected_metrics.empty
            else 0
        )
        st.dataframe(
            selected_metrics[["model", "mae", "rmse", "r2"]]
            .round(3)
            .rename(
                columns={
                    "model": "Model",
                    "mae": "MAE",
                    "rmse": "RMSE",
                    "r2": "R²",
                }
            ),
            hide_index=True,
            use_container_width=True,
            column_config={
                "MAE": st.column_config.NumberColumn("MAE", format="%.2f"),
                "RMSE": st.column_config.NumberColumn("RMSE", format="%.2f"),
                "R²": st.column_config.NumberColumn("R²", format="%.2f"),
            },
        )
        st.caption(
            f"MAE and RMSE are in kWh/m²/day; R² is unitless. "
            f"Evaluation uses {sample_count} site-day records."
        )

        st.markdown("#### Actual versus predicted")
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
                column: column.removesuffix("_prediction")
                .replace("_", " ")
                .title()
                for column in prediction_columns
            }
            if prediction_columns:
                selected_prediction = st.selectbox(
                    "Model prediction",
                    prediction_columns,
                    index=(
                        prediction_columns.index(
                            f"{selected_model_name.lower().replace(' ', '_')}_prediction"
                        )
                        if f"{selected_model_name.lower().replace(' ', '_')}_prediction"
                        in prediction_columns
                        else 0
                    ),
                    format_func=lambda column: prediction_names[column],
                    key="prediction_model",
                )
                figure = go.Figure()
                figure.add_trace(
                    go.Scatter(
                        x=site_predictions["target_date"],
                        y=site_predictions["actual_ghi_kwh_m2_day"],
                        mode="lines",
                        name="Actual",
                        line={"color": "#274c77", "width": 2},
                    )
                )
                figure.add_trace(
                    go.Scatter(
                        x=site_predictions["target_date"],
                        y=site_predictions[selected_prediction],
                        mode="lines",
                        name=prediction_names[selected_prediction],
                        line={"color": "#f28e2b", "width": 2},
                    )
                )
                figure.update_layout(
                    title=f"{site} · {prediction_split.title()} period",
                    xaxis_title="Target date",
                    yaxis_title="Daily GHI (kWh/m²/day)",
                    template="plotly_white",
                    height=410,
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.12},
                    margin={"l": 10, "r": 10, "t": 65, "b": 10},
                )
                figure.update_yaxes(rangemode="tozero", gridcolor="#e8edf2")
                figure.update_xaxes(showgrid=False)
                st.plotly_chart(
                    figure,
                    use_container_width=True,
                    config={"displaylogo": False},
                )
        else:
            st.warning(
                f"No {prediction_split} prediction report found. "
                "Run the model training script to generate it."
            )
    else:
        st.warning(
            "Model evaluation reports are missing. Run "
            "`python src\\train_daily_ghi_model.py` to generate them."
        )
