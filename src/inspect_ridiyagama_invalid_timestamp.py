
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ridiyagama_solar_repaired.csv"
)

print("=" * 75)
print("RIDIYAGAMA INVALID TIMESTAMP INVESTIGATION")
print("=" * 75)

# Read timestamps as text first.
# This prevents pandas from automatically changing their format.
df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    low_memory=False,
    dtype={"Timestamp": "string"}
)

print("\nTotal rows:", len(df))

# Parse timestamps using mixed-format support.
parsed_timestamps = pd.to_datetime(
    df["Timestamp"],
    format="mixed",
    errors="coerce"
)

# Identify invalid timestamps.
invalid_mask = parsed_timestamps.isna()
invalid_rows = df[invalid_mask]

print("Invalid timestamp count:", len(invalid_rows))

if len(invalid_rows) == 0:
    print("\nNo invalid timestamps found.")
else:
    print("\n" + "=" * 75)
    print("INVALID RECORDS")
    print("=" * 75)

    for index in invalid_rows.index:
        print("\nDataFrame index:", index)
        print("Original timestamp:", repr(df.loc[index, "Timestamp"]))

        print("\nComplete record:")
        print(df.loc[index].to_string())

        print("\nNeighbouring records:")

        start = max(0, index - 2)
        end = min(len(df), index + 3)

        print(
            df.iloc[start:end][
                ["Timestamp", "GHI", "DNI", "DHI", "Comments"]
            ].to_string()
        )

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)
