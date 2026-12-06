import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parent.parent


class SolarAppTests(unittest.TestCase):
    def test_app_renders_navigation_and_forecast(self):
        app = AppTest.from_file(str(PROJECT_DIR / "app.py")).run(
            timeout=30
        )

        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "Navigation",
            [item.label for item in app.radio],
        )
        self.assertIn(
            "Forecast Dashboard",
            app.radio[0].options,
        )

        app.radio[0].set_value("Forecast Dashboard").run(timeout=30)
        self.assertIn(
            "Measurement station",
            [item.label for item in app.selectbox],
        )
        self.assertIn(
            "Forecast horizon",
            [item.label for item in app.selectbox],
        )
        horizon = next(
            item for item in app.selectbox if item.label == "Forecast horizon"
        )
        horizon.select("Five-year exploratory projection").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any(
                "EXPLORATORY PROJECTION – NOT A VALIDATED FORECAST" in item.value
                for item in app.error
            )
        )

    def test_all_dashboard_pages_render(self):
        app = AppTest.from_file(str(PROJECT_DIR / "app.py")).run(
            timeout=30
        )
        self.assertEqual(len(app.exception), 0)

        navigation = app.radio[0]
        for page in [
            "Home",
            "Historical Data Analysis",
            "Model Performance",
            "Forecast Dashboard",
            "Station Comparison",
            "About and Methodology",
        ]:
            navigation.set_value(page).run(timeout=30)
            self.assertEqual(
                len(app.exception),
                0,
                f"Exceptions found while rendering {page}",
            )

    def test_all_forecast_horizons_and_stations_render(self):
        app = AppTest.from_file(str(PROJECT_DIR / "app.py")).run(
            timeout=30
        )
        app.radio[0].set_value("Forecast Dashboard").run(timeout=30)

        station = next(
            item for item in app.selectbox
            if item.label == "Measurement station"
        )
        horizon = next(
            item for item in app.selectbox
            if item.label == "Forecast horizon"
        )

        for station_name in ["Castlereagh", "Ridiyagama"]:
            station.set_value(station_name).run(timeout=30)
            for horizon_name in [
                "Next day",
                "30 days",
                "183 days",
                "365 days",
                "Five-year exploratory projection",
            ]:
                horizon.set_value(horizon_name).run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                if horizon_name == "Five-year exploratory projection":
                    self.assertTrue(
                        any(
                            "NOT A VALIDATED FORECAST" in item.value
                            for item in app.error
                        )
                    )


if __name__ == "__main__":
    unittest.main()
