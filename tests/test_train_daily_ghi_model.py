import unittest

import pandas as pd

from src.train_daily_ghi_model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_forecast_features,
    build_supervised_data,
    chronological_train_validation_test,
    evaluate_site_scopes,
    retain_shared_site_dates,
    select_best_model,
)


class BuildSupervisedDataTests(unittest.TestCase):
    def test_features_use_only_values_before_target_date(self):
        dates = pd.date_range("2025-01-01", periods=35, freq="D")
        daily_data = pd.DataFrame(
            {
                "date": dates,
                "site": "Test",
                "ghi_kwh_m2_day": range(1, 36),
            }
        )

        supervised = build_supervised_data(daily_data)
        row = supervised.loc[
            supervised["target_date"] == pd.Timestamp("2025-02-01")
        ].iloc[0]

        self.assertEqual(row["ghi_lag_1"], 31)
        self.assertEqual(row[TARGET_COLUMN], 32)
        self.assertEqual(
            set(FEATURE_COLUMNS),
            {"site", "ghi_lag_1", "ghi_lag_2", "ghi_lag_3", "ghi_lag_7",
             "ghi_lag_14", "ghi_lag_30", "ghi_rolling_mean_7d",
             "ghi_rolling_mean_30d", "target_doy_sin", "target_doy_cos"},
        )

    def test_does_not_create_target_across_missing_calendar_day(self):
        dates = pd.date_range("2025-01-01", periods=40, freq="D")
        daily_data = pd.DataFrame(
            {
                "date": dates.delete(34),
                "site": "Test",
                "ghi_kwh_m2_day": [
                    day for day in range(1, 41) if day != 35
                ],
            }
        )

        supervised = build_supervised_data(daily_data)

        self.assertFalse(
            (
                supervised["target_date"]
                == pd.Timestamp("2025-02-05")
            ).any()
        )

    def test_shared_date_filter_keeps_both_sites_together(self):
        dates = pd.date_range("2025-01-01", periods=35, freq="D")
        daily_data = pd.concat(
            [
                pd.DataFrame(
                    {
                        "date": dates,
                        "site": site,
                        "ghi_kwh_m2_day": range(1, 36),
                    }
                )
                for site in ("A", "B")
            ],
            ignore_index=True,
        )
        supervised = build_supervised_data(daily_data)
        shared = retain_shared_site_dates(supervised)

        self.assertTrue(
            (shared.groupby("target_date")["site"].nunique() == 2).all()
        )

    def test_chronological_splits_are_ordered_and_keep_sites_together(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        daily_data = pd.concat(
            [
                pd.DataFrame(
                    {
                        "date": dates,
                        "site": site,
                        "ghi_kwh_m2_day": range(1, 101),
                    }
                )
                for site in ("A", "B")
            ],
            ignore_index=True,
        )
        supervised = retain_shared_site_dates(
            build_supervised_data(daily_data)
        )

        train, validation, test = chronological_train_validation_test(
            supervised
        )

        self.assertLess(
            train["target_date"].max(),
            validation["target_date"].min(),
        )
        self.assertLess(
            validation["target_date"].max(),
            test["target_date"].min(),
        )
        for split in (train, validation, test):
            self.assertTrue(
                (split.groupby("target_date")["site"].nunique() == 2).all()
            )

    def test_metrics_include_each_site_and_combined_scope(self):
        data = pd.DataFrame(
            {
                "site": ["A", "A", "B", "B"],
                TARGET_COLUMN: [1.0, 3.0, 2.0, 4.0],
            }
        )

        rows = evaluate_site_scopes(
            data,
            predictions=pd.Series([1.0, 2.0, 3.0, 5.0]).to_numpy(),
            split="test",
            model_name="Example",
            parameters={},
        )

        scopes = {row["site_scope"]: row for row in rows}
        self.assertEqual(set(scopes), {"Combined", "A", "B"})
        self.assertEqual(scopes["Combined"]["n_samples"], 4)
        self.assertAlmostEqual(scopes["Combined"]["mae"], 0.75)
        self.assertAlmostEqual(scopes["A"]["mae"], 0.5)

    def test_selects_model_with_lowest_validation_mae(self):
        scores = {
            "Linear Regression": 0.98,
            "Random Forest": 1.10,
            "Gradient Boosting": 1.22,
        }

        self.assertEqual(select_best_model(scores), "Linear Regression")

    def test_forecast_features_ignore_values_after_cutoff(self):
        dates = pd.date_range("2025-01-01", periods=40, freq="D")
        daily_data = pd.DataFrame(
            {
                "date": dates,
                "site": "Test",
                "ghi_kwh_m2_day": range(1, 41),
            }
        )
        changed_future = daily_data.copy()
        changed_future.loc[
            changed_future["date"] > pd.Timestamp("2025-02-09"),
            "ghi_kwh_m2_day",
        ] = 9999

        original_features = build_forecast_features(
            daily_data,
            "Test",
            "2025-02-09",
        )
        changed_features = build_forecast_features(
            changed_future,
            "Test",
            "2025-02-09",
        )

        pd.testing.assert_frame_equal(original_features, changed_features)


if __name__ == "__main__":
    unittest.main()
