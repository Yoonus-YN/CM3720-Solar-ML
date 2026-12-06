import unittest

import numpy as np
import pandas as pd

from src.backtest_multi_horizon import (
    create_future_features,
    future_window_is_complete,
)


class MultiHorizonBacktestTests(unittest.TestCase):
    def test_future_features_use_exact_feature_order_and_sample_std(self):
        history = list(np.arange(1.0, 91.0))
        forecast_date = pd.Timestamp("2025-04-12")

        features = create_future_features(
            "Castlereagh", forecast_date, history
        )

        self.assertEqual(features.shape, (1, 18))
        self.assertEqual(features.loc[0, "ghi_lag_1"], 90.0)
        self.assertEqual(features.loc[0, "ghi_lag_7"], 84.0)
        self.assertAlmostEqual(
            features.loc[0, "ghi_roll_std_7"],
            np.std(history[-7:], ddof=1),
        )
        self.assertEqual(features.loc[0, "day_of_year"], 102)

    def test_future_features_require_90_observations(self):
        with self.assertRaisesRegex(ValueError, "90"):
            create_future_features(
                "Ridiyagama",
                pd.Timestamp("2025-04-12"),
                list(np.ones(89)),
            )

    def test_complete_future_window_requires_calendar_dates(self):
        daily = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=100, freq="D"),
            "site": "Castlereagh",
            "ghi_kwh_m2_day": np.ones(100),
        })

        complete, reason = future_window_is_complete(
            daily,
            "Castlereagh",
            pd.Timestamp("2025-01-12"),
            30,
        )
        self.assertTrue(complete)
        self.assertEqual(reason, "")


if __name__ == "__main__":
    unittest.main()
