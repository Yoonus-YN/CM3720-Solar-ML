
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "Castlereagh": (
        PROJECT_DIR
        / "data"
        / "raw"
        / "local_measurements"
        / "castlereagh_solar_raw.csv"
    ),
    "Ridiyagama": (
        PROJECT_DIR
        / "data"
        / "processed"
        / "ridiyagama_solar_repaired.csv"
    ),
}


def audit_timestamp(name, file_path):

    print("\n" + "=" * 75)
    print(f"{name.upper()} - TIMESTAMP AUDIT")
    print("=" * 75)

    if not file_path.exists():
        print("FILE NOT FOUND:", file_path)
        return

    print("Reading dataset...")

    df = pd.read_csv(
        file_path,
        skiprows=[1],
        encoding="utf-8-sig",
        low_memory=False
    )

    print("Dataset shape:", df.shape)
    print("Columns:", list(df.columns))

    df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="mixed",
    errors="coerce"
)

    invalid_timestamps = df["Timestamp"].isna().sum()

    valid_times = df["Timestamp"].dropna()

    print("\nTIMESTAMP RESULTS")
    print("-" * 75)

    print("Total observations:", len(df))
    print("Invalid timestamps:", invalid_timestamps)

    if valid_times.empty:
        print("No valid timestamps found.")
        return

    print("First timestamp:", valid_times.min())
    print("Last timestamp:", valid_times.max())

    duplicate_count = valid_times.duplicated().sum()

    print("Duplicate timestamps:", duplicate_count)

    sorted_times = valid_times.sort_values()
    intervals = sorted_times.diff().dropna()

    print("\nTIME INTERVAL ANALYSIS")
    print("-" * 75)

    if not intervals.empty:

        print("\nMost common time intervals:")
        print(intervals.value_counts().head(10))

        long_gaps = intervals[
            intervals > pd.Timedelta(minutes=1)
        ]

        print("\nIntervals longer than one minute:")
        print("Number of gaps:", len(long_gaps))

        if not long_gaps.empty:
            print("\nLargest gaps:")
            print(long_gaps.sort_values(ascending=False).head(10))

    print("\n" + "=" * 75)
    print(f"{name.upper()} TIMESTAMP AUDIT COMPLETED")
    print("=" * 75)


for dataset_name, dataset_path in DATASETS.items():
    audit_timestamp(dataset_name, dataset_path)
