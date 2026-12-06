import unittest

import numpy as np
import pandas as pd

from src.forecasting import recursive_daily_forecast


class LagPlusHalfModel:
    def predict(self, features):
        return features["ghi_lag_1"].to_numpy() + 0.5


class NegativeModel:
    def predict(self, features):
        return np.array([-1.0])


class RecursiveDailyForecastTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-01-01", periods=45, freq="D")
        self.history = pd.DataFrame(
            {
                "date": self.dates,
                "site": "Castlereagh",
                "ghi_kwh_m2_day": np.arange(len(self.dates), dtype=float),
            }
        )

    def test_recursion_does_not_use_real_values_after_forecast_origin(self):
        origin = self.dates[39]
        self.history.loc[self.history["date"] > origin, "ghi_kwh_m2_day"] = 9999

        forecast = recursive_daily_forecast(
            LagPlusHalfModel(),
            self.history,
            "Castlereagh",
            origin,
            origin + pd.Timedelta(days=3),
        )

        self.assertEqual(
            forecast["date"].tolist(),
            list(pd.date_range(origin + pd.Timedelta(days=1), periods=3)),
        )
        self.assertEqual(
            forecast["predicted_ghi_kwh_m2_day"].tolist(),
            [39.5, 40.0, 40.5],
        )

    def test_negative_model_outputs_are_exposed_and_clipped_to_zero(self):
        origin = self.dates[29]

        forecast = recursive_daily_forecast(
            NegativeModel(),
            self.history,
            "Castlereagh",
            origin,
            origin + pd.Timedelta(days=1),
        )

        self.assertEqual(forecast.loc[0, "raw_prediction"], -1.0)
        self.assertEqual(forecast.loc[0, "predicted_ghi_kwh_m2_day"], 0.0)

    def test_forecast_end_must_be_after_origin(self):
        origin = self.dates[29]

        with self.assertRaisesRegex(ValueError, "later than its origin"):
            recursive_daily_forecast(
                LagPlusHalfModel(),
                self.history,
                "Castlereagh",
                origin,
                origin,
            )

    def test_missing_consecutive_history_is_rejected(self):
        origin = self.dates[39]
        incomplete_history = self.history.loc[
            self.history["date"] != self.dates[35]
        ]

        with self.assertRaisesRegex(ValueError, "30 consecutive valid daily GHI"):
            recursive_daily_forecast(
                LagPlusHalfModel(),
                incomplete_history,
                "Castlereagh",
                origin,
                origin + pd.Timedelta(days=1),
            )


if __name__ == "__main__":
    unittest.main()
