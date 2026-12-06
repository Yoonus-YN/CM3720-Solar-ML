# Dashboard evidence

These screenshots document the local Streamlit dashboard and the project evaluation views.

| Screenshot | What it shows |
| --- | --- |
| [01_dashboard_overview.png](./01_dashboard_overview.png) | Dashboard overview, station controls, selected model, and the bundled-data freshness warning. |
| [03_forecast_error.png](./03_forecast_error.png) | Forecast replay result and historical test MAE. |
| [04a_daily_ghi_history.png](./04a_daily_ghi_history.png) | Full daily GHI history chart for Castlereagh. |
| [04b_monthly_ghi_profile.png](./04b_monthly_ghi_profile.png) | Monthly mean daily GHI profile. |
| [05_model_performance.png](./05_model_performance.png) | Chronological test-set comparison overview for Castlereagh. |
| [06_test_predictions.png](./06_test_predictions.png) | Full test comparison table and a preview of actual versus predicted values. |
| [07_test_actual_predicted.png](./07_test_actual_predicted.png) | Full actual-versus-predicted plot for the Castlereagh test period. |

## Interpretation note

The bundled Castlereagh readings in these captures end on **2026-01-12**. Forecast examples are historical replays from that cutoff, not current-day or live-weather forecasts. The displayed test comparison uses 80 site-day records; MAE and RMSE are in kWh/m²/day and R² is unitless. Test results are for final evaluation and are not used to select the production model.
