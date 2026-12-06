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
            "Monthly mean daily GHI",
            [item.value for item in app.subheader],
        )
        self.assertIn(
            "Evaluation period",
            [item.label for item in app.selectbox],
        )
        self.assertTrue(
            any("Production model: Linear Regression" in item.value
                for item in app.caption)
        )

        app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 1)
        self.assertIn("Predicted daily GHI", app.metric[0].label)

        app.selectbox[0].select("Ridiyagama").run(timeout=30)
        app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 1)
        self.assertIn("Ridiyagama", app.metric[0].label)


if __name__ == "__main__":
    unittest.main()
