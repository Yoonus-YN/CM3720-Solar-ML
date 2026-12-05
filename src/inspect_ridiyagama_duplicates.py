
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

file_path = Path(
    "data/processed/ridiyagama_solar_repaired.csv"
)

print("=" * 75)
print("RIDIYAGAMA DUPLICATE TIMESTAMP INVESTIGATION")
print("=" * 75)

# --------------------------------------------------
# LOAD THE REPAIRED DATASET
# --------------------------------------------------

print("\nLoading repaired dataset...")

df = pd.read_csv(
    file_path,
    skiprows=[1],
    encoding="utf-8-sig",
    low_memory=False
)

# Support both timestamp formats:
# YYYY-MM-DD HH:MM:SS
# YYYY-MM-DD HH:MM

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="mixed",
    errors="coerce"
)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# FIND DUPLICATE TIMESTAMPS
# --------------------------------------------------

duplicate_mask = df["Timestamp"].duplicated(keep=False)

duplicates = df.loc[duplicate_mask].copy()

print("\n" + "=" * 75)
print("DUPLICATE TIMESTAMP RESULTS")
print("=" * 75)

print("Number of rows involved:", len(duplicates))

if duplicates.empty:
    print("No duplicate timestamps found.")
else:
    print("\nDuplicated records:")
    print(
        duplicates.to_string(
            index=True,
            max_cols=None
        )
    )

    # --------------------------------------------------
    # INSPECT NEIGHBOURING RECORDS
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("NEIGHBOURING RECORDS")
    print("=" * 75)

    for row_index in duplicates.index:
        start = max(0, row_index - 3)
        end = min(len(df), row_index + 4)

        print(
            f"\nRecords around dataframe index {row_index}:"
        )

        print(
            df.iloc[start:end].to_string(
                index=True,
                max_cols=None
            )
        )

    # --------------------------------------------------
    # CHECK WHETHER THE DUPLICATE ROWS ARE IDENTICAL
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("DUPLICATE DATA COMPARISON")
    print("=" * 75)

    for timestamp, group in duplicates.groupby("Timestamp"):
        print("\nTimestamp:", timestamp)

        comparison = group.drop(columns=["Timestamp"])

        print(
            "Are all measurement fields identical?",
            comparison.nunique(dropna=False).eq(1).all()
        )

        print(
            "Number of different values in each column:"
        )
        print(
            comparison.nunique(dropna=False).to_string()
        )

print("\nInvestigation completed.")
