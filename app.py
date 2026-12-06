from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_data import (
    STATIONS,
    TARGET_COLUMN,
    load_daily_data,
    load_csv,
    select_station_forecast,
)


PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Sri Lanka Solar Intelligence",
    page_icon="sun",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#f4f8fb 0%,#ffffff 22rem); }
    .block-container { max-width: 1440px; padding-top: 1.5rem; }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #dfe8ef;
        border-radius: 12px; padding: 1rem;
        box-shadow: 0 2px 12px rgba(38,70,83,.06);
    }
    [data-testid="stSidebar"] { background:#f7fafc; }
    h1,h2,h3 { letter-spacing:-.02em; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_history():
    return load_daily_data(PROJECT_DIR)


@st.cache_data
def load_optional_csv(relative_path: str):
    try:
        return load_csv(PROJECT_DIR, relative_path)
    except FileNotFoundError:
        return None


try:
    history = load_history()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()


def station_latest(station: str):
    site = history.loc[history["site"] == station]
    return site["date"].max(), int(len(site)), float(site[TARGET_COLUMN].mean())


with st.sidebar:
    st.markdown("## Sri Lanka Solar Intelligence")
    page = st.radio(
        "Navigation",
        [
            "Home",
            "Historical Data Analysis",
            "Model Performance",
            "Forecast Dashboard",
            "Station Comparison",
            "About and Methodology",
        ],
    )
    st.divider()
    st.caption("World Bank / ENERGYDATA.INFO")
    st.caption("Processed daily GHI: 2024-01-13 to 2026-06-29")


if page == "Home":
    st.title("Sri Lanka Solar Intelligence")
    st.markdown(
        "### Daily Global Horizontal Irradiance prediction and analysis"
    )
    st.info(
        "GHI is solar radiation received on a horizontal surface. "
        "This project does not predict electricity production."
    )

    cols = st.columns(4)
    total = len(history)
    cols[0].metric("Site-days", f"{total:,}")
    cols[1].metric("Stations", "2")
    cols[2].metric("First observation", history["date"].min().strftime("%Y-%m-%d"))
    cols[3].metric("Latest observation", history["date"].max().strftime("%Y-%m-%d"))

    site_cols = st.columns(2)
    for col, station in zip(site_cols, STATIONS):
        latest, count, average = station_latest(station)
        with col:
            st.subheader(station)
            st.metric("Latest measurement", latest.strftime("%Y-%m-%d"))
            st.metric("Historical site-days", f"{count:,}")
            st.metric("Mean daily GHI", f"{average:.2f} kWh/m²/day")

    st.divider()
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Project scope")
        st.markdown(
            """
            - **Purpose:** academic analysis and next-day GHI regression.
            - **Forecast horizons:** next day, 30 days, 183 days, 365 days,
              and a five-year exploratory monthly-average projection.
            - **Model:** existing chronological machine-learning system.
            - **Geography:** Castlereagh and Ridiyagama only.
            """
        )
    with right:
        st.subheader("Source and attribution")
        st.markdown(
            """
            **Publisher:** World Bank Group  
            **Platform:** ENERGYDATA.INFO  
            **License:** Creative Commons Attribution 4.0 (CC BY 4.0)

            [Original source](https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data)

            Data/information obtained from the World Bank via ENERGYDATA.INFO,
            under a project funded by the World Bank Group.
            """
        )

    st.warning(
        "Only two stations are represented. Results cannot establish "
        "nationwide representativeness. Five-year output is exploratory "
        "and is not a validated forecast."
    )


elif page == "Historical Data Analysis":
    st.title("Historical Data Analysis")
    control_left, control_right = st.columns([1, 3])
    station_filter = control_left.selectbox(
        "Station",
        ["Both stations", *STATIONS],
    )
    min_date = history["date"].min().date()
    max_date = history["date"].max().date()
    date_range = control_right.slider(
        "Date range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="YYYY-MM-DD",
    )

    filtered = history[
        history["date"].between(
            pd.Timestamp(date_range[0]),
            pd.Timestamp(date_range[1]),
        )
    ].copy()
    if station_filter != "Both stations":
        filtered = filtered.loc[filtered["site"] == station_filter]

    fig = px.line(
        filtered,
        x="date",
        y=TARGET_COLUMN,
        color="site",
        title="Daily GHI Trend",
        labels={"date": "Date", TARGET_COLUMN: "Daily GHI (kWh/m²/day)"},
    )
    fig.update_layout(template="plotly_white", hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)

    monthly = filtered.assign(
        month=filtered["date"].dt.to_period("M").dt.to_timestamp()
    ).groupby(["month", "site"], as_index=False)[TARGET_COLUMN].mean()
    annual = filtered.assign(
        year=filtered["date"].dt.year
    ).groupby(["year", "site"], as_index=False)[TARGET_COLUMN].mean()

    chart_left, chart_right = st.columns(2)
    monthly_fig = px.line(
        monthly,
        x="month",
        y=TARGET_COLUMN,
        color="site",
        title="Monthly Average GHI",
        labels={"month": "Month", TARGET_COLUMN: "Mean GHI (kWh/m²/day)"},
    )
    monthly_fig.update_layout(template="plotly_white")
    chart_left.plotly_chart(monthly_fig, use_container_width=True)

    annual_fig = px.bar(
        annual,
        x="year",
        y=TARGET_COLUMN,
        color="site",
        barmode="group",
        title="Annual Average GHI",
        labels={"year": "Year", TARGET_COLUMN: "Mean GHI (kWh/m²/day)"},
    )
    annual_fig.update_layout(template="plotly_white")
    chart_right.plotly_chart(annual_fig, use_container_width=True)

    station_comparison = px.box(
        filtered,
        x="site",
        y=TARGET_COLUMN,
        color="site",
        title="GHI Distribution by Station",
        labels={"site": "Station", TARGET_COLUMN: "Daily GHI (kWh/m²/day)"},
    )
    station_comparison.update_layout(template="plotly_white", showlegend=False)
    st.plotly_chart(station_comparison, use_container_width=True)

    st.subheader("Historical data table")
    st.dataframe(
        filtered.sort_values(["date", "site"]),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download filtered historical CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="sri_lanka_solar_filtered_history.csv",
        mime="text/csv",
    )


elif page == "Model Performance":
    st.title("Model Performance")
    st.caption(
        "Rolling one-day-ahead evaluation and fixed-origin recursive "
        "multi-horizon backtesting are different methods."
    )

    validation_metrics = load_optional_csv("reports/daily_ghi_model_metrics.csv")
    test_metrics = load_optional_csv("reports/final_test_metrics.csv")

    tab_validation, tab_test, tab_backtesting = st.tabs(
        ["Validation and Baselines", "Final Test", "Multi-Horizon Backtesting"]
    )

    with tab_validation:
        if validation_metrics is None:
            st.warning("Validation metrics report is unavailable.")
        else:
            combined = validation_metrics[
                validation_metrics["split"] == "validation"
            ]
            combined = combined[
                combined["site_scope"].isin(["Combined", "All"])
            ]
            if combined.empty:
                combined = validation_metrics[
                    validation_metrics["split"] == "validation"
                ]
                combined = combined[combined["site_scope"] == "Combined"]
            st.subheader("Validation metrics")
            st.dataframe(
                combined.rename(columns={
                    "model": "Model",
                    "mae": "MAE",
                    "rmse": "RMSE",
                    "r2": "R²",
                    "n_samples": "Evaluated site-days",
                })[
                    ["Model", "MAE", "RMSE", "R²", "Evaluated site-days"]
                ].round(3),
                use_container_width=True,
                hide_index=True,
            )

    with tab_test:
        if test_metrics is None:
            st.warning("Final test metrics report is unavailable.")
        else:
            st.subheader("Held-out final test")
            st.dataframe(
                test_metrics.rename(columns={
                    "station": "Station",
                    "model": "Model",
                    "MAE": "MAE",
                    "RMSE": "RMSE",
                    "R2": "R²",
                }),
                use_container_width=True,
                hide_index=True,
            )

    with tab_backtesting:
        comparison = load_optional_csv(
            "reports/backtesting/backtest_horizon_comparison.csv"
        )
        skipped = load_optional_csv(
            "reports/backtesting/backtest_skipped_evaluations.csv"
        )
        if comparison is None:
            st.warning("Multi-horizon backtesting comparison is unavailable.")
        else:
            combined = comparison[comparison["station"] == "All"].copy()
            fig = px.bar(
                combined,
                x="horizon_days",
                y="MAE",
                color="model",
                barmode="group",
                title="Combined Multi-Horizon MAE",
                labels={
                    "horizon_days": "Forecast horizon (days)",
                    "MAE": "MAE (kWh/m²/day)",
                },
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                combined.rename(columns={
                    "model": "Model",
                    "horizon_days": "Horizon (days)",
                    "evaluated_origins": "Evaluated origins",
                    "evaluated_observations": "Evaluated observations",
                    "MAE": "MAE",
                    "RMSE": "RMSE",
                    "R2": "R²",
                }).round(4),
                use_container_width=True,
                hide_index=True,
            )
        if skipped is not None and not skipped.empty:
            st.subheader("Missing or skipped combinations")
            st.dataframe(skipped, use_container_width=True, hide_index=True)
        else:
            st.success("No skipped backtesting combinations were recorded.")

        st.caption(
            "The rolling one-day system repeatedly updates using new history. "
            "Fixed-origin backtesting holds each origin fixed and recursively "
            "predicts for the whole selected horizon."
        )


elif page == "Forecast Dashboard":
    st.title("Forecast Dashboard")
    station = st.selectbox("Measurement station", STATIONS)
    horizon = st.selectbox(
        "Forecast horizon",
        [
            "Next day",
            "30 days",
            "183 days",
            "365 days",
            "Five-year exploratory projection",
        ],
    )

    try:
        forecast = select_station_forecast(horizon, station, PROJECT_DIR)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Forecast unavailable: {error}")
        st.stop()

    reference = pd.Timestamp(forecast["forecast_reference_date"].iloc[0])
    start = pd.Timestamp(forecast["forecast_date"].min())
    end = pd.Timestamp(forecast["forecast_date"].max())
    values = forecast["predicted_ghi_kwh_m2_day"].astype(float)

    st.markdown("#### Forecast period")
    metric_cols = st.columns(5)
    metric_cols[0].metric("Last actual date", reference.strftime("%Y-%m-%d"))
    metric_cols[1].metric("Forecast start", start.strftime("%Y-%m-%d"))
    metric_cols[2].metric("Forecast end", end.strftime("%Y-%m-%d"))
    metric_cols[3].metric("Mean projected GHI", f"{values.mean():.2f}")
    metric_cols[4].metric("Minimum / maximum", f"{values.min():.2f} / {values.max():.2f}")

    if horizon == "Five-year exploratory projection":
        st.error(
            "EXPLORATORY PROJECTION – NOT A VALIDATED FORECAST"
        )
        st.warning(
            "This projection assumes historical monthly averages remain "
            "representative. It is not a trained five-year prediction model "
            "and does not mix with CatBoost forecasts."
        )
    else:
        st.info(
            "The displayed values come from existing recursive CatBoost "
            "forecast outputs. Past forecast horizons are not live forecasts."
        )

    fig = px.line(
        forecast,
        x="forecast_date",
        y="predicted_ghi_kwh_m2_day",
        title=f"{station} · {horizon}",
        labels={
            "forecast_date": "Forecast date",
            "predicted_ghi_kwh_m2_day": "Projected GHI (kWh/m²/day)",
        },
    )
    fig.update_traces(line={"color": "#e67e22", "width": 2})
    fig.update_layout(template="plotly_white", hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)

    display = forecast.rename(columns={
        "forecast_date": "Forecast date",
        "forecast_step": "Forecast step",
        "predicted_ghi_kwh_m2_day": "Projected GHI (kWh/m²/day)",
    })[
        ["Forecast date", "Forecast step", "Projected GHI (kWh/m²/day)"]
    ]
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "Download forecast CSV",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name=f"{station.lower()}_{horizon.replace(' ', '_')}_forecast.csv",
        mime="text/csv",
    )


elif page == "Station Comparison":
    st.title("Station Comparison")
    comparison_rows = []
    for station in STATIONS:
        latest, count, average = station_latest(station)
        comparison_rows.append({
            "Station": station,
            "Latest observation": latest.strftime("%Y-%m-%d"),
            "Site-days": count,
            "Mean GHI (kWh/m²/day)": average,
        })
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

    month_pattern = history.assign(
        month=history["date"].dt.month
    ).groupby(["month", "site"], as_index=False)[TARGET_COLUMN].mean()
    fig = px.line(
        month_pattern,
        x="month",
        y=TARGET_COLUMN,
        color="site",
        title="Monthly GHI Pattern",
        labels={"month": "Calendar month", TARGET_COLUMN: "Mean GHI (kWh/m²/day)"},
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    forecast_rows = []
    for horizon in ["Next day", "30 days", "183 days", "365 days"]:
        for station in STATIONS:
            try:
                selected = select_station_forecast(horizon, station, PROJECT_DIR)
            except (FileNotFoundError, ValueError):
                continue
            forecast_rows.append({
                "Station": station,
                "Horizon": horizon,
                "Mean projected GHI": selected["predicted_ghi_kwh_m2_day"].mean(),
            })
    if forecast_rows:
        forecast_comparison = pd.DataFrame(forecast_rows)
        st.dataframe(
            forecast_comparison.round(3),
            use_container_width=True,
            hide_index=True,
        )
    st.warning(
        "Castlereagh and Ridiyagama provide only two local samples. "
        "They cannot represent all climates or regions of Sri Lanka."
    )


else:
    st.title("About and Methodology")
    st.markdown(
        """
        ## Dataset

        Measurements originate from the World Bank Group's Sri Lanka Solar
        Radiation Measurement Data, hosted on ENERGYDATA.INFO and licensed under
        CC BY 4.0.

        ## Data preparation

        One-minute GHI measurements were inspected, timestamps validated,
        duplicate timestamps investigated, negative readings clipped to zero,
        and daily GHI integrated to kWh/m²/day. Days below 95% coverage were
        excluded.

        ## Features and split

        The existing model uses station, calendar, lag, and rolling GHI features.
        Training and evaluation use chronological splits. The final test period
        is not used for model selection.

        ## Models

        Persistence baselines were compared with Linear Regression, Random
        Forest, Gradient Boosting, and CatBoost. Hyperparameters were selected
        through Optuna where applicable and expanding-window chronological
        validation. The dashboard does not retrain or tune models.

        ## Recursive forecasting

        For 30-, 183-, and 365-day horizons, earlier forecasts are appended to
        the input history and reused for later lag and rolling features.
        Negative model output is clipped consistently to zero.

        ## Multi-horizon backtesting

        Fixed historical origins are evaluated separately from the existing
        rolling one-day-ahead test. Future actual GHI is not used to calculate
        recursive features and is used only after forecasting for metrics.

        ## Five-year projection

        **EXPLORATORY PROJECTION – NOT A VALIDATED FORECAST**

        It repeats historical monthly average GHI patterns. It assumes past
        monthly averages remain representative and is not a trained five-year
        model.

        ## Limitations

        - Approximately two years of data.
        - Only two measurement stations.
        - No nationwide coverage.
        - Measurement and coverage variability.
        - Recursive forecast uncertainty increases over longer horizons.
        - No calibrated long-range uncertainty intervals.
        - GHI does not equal PV electricity production.
        """
    )
