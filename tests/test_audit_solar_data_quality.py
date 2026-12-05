import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.audit_solar_data_quality import audit_dataset


class AuditDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temp_path = Path(self.temporary_directory.name)
        self.output_directory = self.temp_path / "reports"

    def write_fixture(self, include_units_row=False):
        lines = [
            "Timestamp,GHI,DNI,Comments,Tamb",
        ]
        if include_units_row:
            lines.append("yyyy-mm-dd hh:mm,W/m2,W/m2,text,C")
        lines.extend(
            [
                "2024-01-01 05:00:00,,0,,20",
                "invalid-time-1,-1,2,bad time,21",
                "2024-01-01 07:00:00,10,5,clear,22",
                "2024-01-01 07:00:00,0,3,,23",
                "invalid-time-2,1,1,bad time,24",
            ]
        )
        input_file = self.temp_path / "sample.csv"
        input_file.write_text("\n".join(lines), encoding="utf-8")
        return input_file

    def test_keeps_first_measurement_when_file_has_no_units_row(self):
        input_file = self.write_fixture()
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            audit_dataset(
                "SAMPLE",
                input_file,
                output_dir=self.output_directory,
            )

        self.assertIn("Rows: 5", output.getvalue())
        report = pd.read_csv(
            self.output_directory / "sample_missing_values_audit.csv"
        )
        ghi = report.loc[report["Measurement"] == "GHI"].iloc[0]
        self.assertEqual(ghi["Missing_Count"], 1)
        self.assertEqual(ghi["Missing_Percentage"], 20.0)

    def test_skips_unit_row_and_does_not_count_invalid_timestamps_as_dupes(self):
        input_file = self.write_fixture(include_units_row=True)
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            audit_dataset(
                "SAMPLE",
                input_file,
                output_dir=self.output_directory,
                skip_unit_row=True,
            )

        output_text = output.getvalue()
        self.assertIn("Rows: 5", output_text)
        self.assertIn("Invalid timestamps: 2", output_text)
        self.assertIn("Duplicate timestamps: 1", output_text)
        report = pd.read_csv(
            self.output_directory / "sample_missing_values_audit.csv"
        )
        self.assertNotIn("yyyy-mm-dd hh:mm", report["Measurement"].to_list())

    def test_missing_input_fails_without_creating_report(self):
        missing_file = self.temp_path / "missing.csv"

        with self.assertRaises(FileNotFoundError):
            audit_dataset(
                "SAMPLE",
                missing_file,
                output_dir=self.output_directory,
            )

        self.assertFalse(self.output_directory.exists())


if __name__ == "__main__":
    unittest.main()
