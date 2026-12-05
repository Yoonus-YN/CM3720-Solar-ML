import unittest

import pandas as pd

from src.prepare_daily_ghi import aggregate_daily_ghi


class AggregateDailyGhiTests(unittest.TestCase):
    def test_integrates_ghi_and_averages_duplicate_minute(self):
        timestamps = pd.date_range(
            "2025-01-01",
            periods=1_368,
            freq="min",
        )
        minute_data = pd.DataFrame(
            {
                "Timestamp": timestamps,
                "GHI": [60.0] * len(timestamps),
            }
        )
        minute_data.loc[0, "GHI"] = -10.0
        minute_data = pd.concat(
            [minute_data, minute_data.iloc[[1]]],
            ignore_index=True,
        )

        daily, audit = aggregate_daily_ghi(minute_data, "Test")

        self.assertEqual(len(daily), 1)
        self.assertEqual(daily.iloc[0]["valid_minutes"], 1_368)
        self.assertAlmostEqual(
            daily.iloc[0]["ghi_kwh_m2_day"],
            1.367,
        )
        self.assertEqual(audit["duplicate_rows_averaged"], 1)

    def test_excludes_days_below_coverage_threshold(self):
        timestamps = pd.date_range(
            "2025-01-01",
            periods=1_367,
            freq="min",
        )
        minute_data = pd.DataFrame(
            {
                "Timestamp": timestamps,
                "GHI": [100.0] * len(timestamps),
            }
        )

        daily, _ = aggregate_daily_ghi(minute_data, "Test")

        self.assertTrue(daily.empty)


if __name__ == "__main__":
    unittest.main()
