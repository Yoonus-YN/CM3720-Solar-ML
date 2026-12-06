import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parent.parent


class SolarAppTests(unittest.TestCase):
    def test_app_renders_analysis_and_forecast(self):
        app = AppTest.from_file(str(PROJECT_DIR / "app.py")).run(
            timeout=30
        )

        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "Measurement station",
            [item.label for item in app.selectbox],
        )
        self.assertIn(
            "Future forecast horizon",
            [item.label for item in app.selectbox],
        )
        self.assertIn(
            "Historical chart window",
            [item.label for item in app.selectbox],
        )
        metadata = json.loads(
            (PROJECT_DIR / "models" / "daily_ghi_model_metadata.json")
            .read_text(encoding="utf-8")
        )
        self.assertTrue(
            any(
                "Production model:" in item.value
                and metadata["selected_model"] in item.value
                for item in app.caption)
        )

        app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(
                item.label == "Mean GHI"
                for item in app.metric
            )
        )
        self.assertTrue(any(item.label == "Final-day GHI" for item in app.metric))
        self.assertTrue(
            any("Historical replay only" in item.value for item in app.warning)
        )
        self.assertTrue(
            any(
                "held-out test MAE for Castlereagh" in item.value
                for item in app.caption
            )
        )

        horizon_selectbox = next(
            item
            for item in app.selectbox
            if item.label == "Future forecast horizon"
        )
        self.assertEqual(
            horizon_selectbox.options,
            ["Next day", "1 month", "6 months", "1 year"],
        )
        horizon_selectbox.select("1 month").run(timeout=30)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(
                "Experimental recursive projection" in item.value
                for item in app.warning
            )
        )

        station_selectbox = next(
            item
            for item in app.selectbox
            if item.label == "Measurement station"
        )
        station_selectbox.select("Ridiyagama").run(timeout=30)
        app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(
                item.label == "Mean GHI"
                for item in app.metric
            )
        )


if __name__ == "__main__":
    unittest.main()
