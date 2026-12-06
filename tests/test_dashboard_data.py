import unittest

from src.dashboard_data import (
    load_daily_data,
    load_forecast_horizon,
    load_five_year_projection,
    select_station_forecast,
)


class DashboardDataTests(unittest.TestCase):
    def test_daily_data_loads_both_supported_stations(self):
        history = load_daily_data()
        self.assertEqual(set(history["site"]), {"Castlereagh", "Ridiyagama"})
        self.assertFalse(history["date"].isna().any())

    def test_each_catboost_horizon_has_existing_output(self):
        for horizon in ["Next day", "30 days", "183 days", "365 days"]:
            forecast = load_forecast_horizon(horizon)
            self.assertFalse(forecast.empty)
            for station in ["Castlereagh", "Ridiyagama"]:
                station_forecast = select_station_forecast(horizon, station)
                self.assertEqual(
                    station_forecast["forecast_reference_date"].nunique(),
                    1,
                )

    def test_five_year_projection_is_not_mixed_with_catboost(self):
        projection = load_five_year_projection()
        self.assertIn("projected_ghi_kwh_m2_day", projection.columns)
        selected = select_station_forecast(
            "Five-year exploratory projection",
            "Castlereagh",
        )
        self.assertIn("predicted_ghi_kwh_m2_day", selected.columns)


if __name__ == "__main__":
    unittest.main()
