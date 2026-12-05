
from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ridiyagama_solar_repaired.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ridiyagama_solar_deduplicated.csv"
)


# ---------------------------------------------------------
# 2. LOAD THE REPAIRED DATASET
# ---------------------------------------------------------

print("=" * 75)
print("RIDIYAGAMA DUPLICATE RESOLUTION")
print("=" * 75)

print("\nLoading repaired dataset...")

df = pd.read_csv(
    INPUT_FILE,
    encoding="utf-8-sig",
    skiprows=[1],
    low_memory=False
)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="mixed",
    errors="coerce"
)

print("Original rows:", len(df))


# ---------------------------------------------------------
# 3. CHECK INVALID TIMESTAMPS
# ---------------------------------------------------------

invalid_count = df["Timestamp"].isna().sum()

print("Invalid timestamps:", invalid_count)

if invalid_count > 0:
    raise ValueError(
        "Invalid timestamps found. Stop and investigate before cleaning."
    )


# ---------------------------------------------------------
# 4. IDENTIFY DUPLICATE TIMESTAMPS
# ---------------------------------------------------------

duplicate_mask = df.duplicated(
    subset=["Timestamp"],
    keep=False
)

duplicate_rows = df[duplicate_mask].copy()

print("\nDuplicate rows:", len(duplicate_rows))

if not duplicate_rows.empty:

    print("\nDuplicate records:")
    print(
        duplicate_rows[
            ["Timestamp", "GHI", "DNI", "DHI", "WD", "WDstdev", "Comments"]
        ].to_string(index=False)
    )


# ---------------------------------------------------------
# 5. RESOLVE DUPLICATES
# ---------------------------------------------------------

# Count available numeric measurements in each record.
# Comments are excluded from this score.

numeric_columns = [
    column
    for column in df.select_dtypes(include="number").columns
    if column != "Timestamp"
]

df["_available_measurements"] = (
    df[numeric_columns].notna().sum(axis=1)
)

# Keep the record with the greatest number of available
# numerical measurements. Stable sorting preserves original
# order if two records have equal scores.

df = df.sort_values(
    by=["Timestamp", "_available_measurements"],
    ascending=[True, False],
    kind="stable"
)

# Preserve comments from all records sharing a timestamp.
comment_map = {}

for timestamp, group in df.groupby("Timestamp", sort=False):

    comments = (
        group["Comments"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    comments = [
        comment
        for comment in comments.unique()
        if comment
    ]

    comment_map[timestamp] = "; ".join(comments)


# Keep the best measurement record for each timestamp.
df = df.drop_duplicates(
    subset=["Timestamp"],
    keep="first"
).copy()

# Restore comments from all records belonging to that timestamp.
df["Comments"] = df["Timestamp"].map(comment_map)

df = df.drop(
    columns=["_available_measurements"]
)


# ---------------------------------------------------------
# 6. VERIFY CLEANED DATA
# ---------------------------------------------------------

df = df.sort_values("Timestamp").reset_index(drop=True)

remaining_duplicates = df["Timestamp"].duplicated().sum()

print("\n" + "=" * 75)
print("CLEANING RESULTS")
print("=" * 75)

print("Original measurement rows:", len(duplicate_rows) + len(df) - len(duplicate_rows))
print("Rows after cleaning:", len(df))
print("Rows removed:", len(duplicate_rows) + len(df) - len(duplicate_rows) - len(df))
print("Rows after cleaning:", len(df))
print("Remaining duplicate timestamps:", remaining_duplicates)

print("First timestamp:", df["Timestamp"].iloc[0])
print("Last timestamp:", df["Timestamp"].iloc[-1])

if remaining_duplicates != 0:
    raise ValueError("Duplicate timestamps still exist!")

# ---------------------------------------------------------
# 7. SAVE NEW DATASET
# ---------------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nCleaned dataset saved:")
print(OUTPUT_FILE)

print("\nOriginal repaired CSV was not modified.")

print("\n" + "=" * 75)
print("DUPLICATE RESOLUTION COMPLETED")
print("=" * 75)
