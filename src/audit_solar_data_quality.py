
from pathlib import Path
import pandas as pd

# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS = {
    "CASTLEREAGH": (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "local_measurements"
        / "castlereagh_solar_raw.csv"
    ),
    "RIDIYAGAMA": (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "ridiyagama_solar_deduplicated.csv"
    ),
}

OUTPUT_DIR = PROJECT_ROOT / "reports"
DATASETS_WITH_UNITS_ROW = {"CASTLEREAGH"}


# =========================================================
# 2. DATASET AUDIT FUNCTION
# =========================================================

def audit_dataset(
    site_name,
    file_path,
    output_dir=OUTPUT_DIR,
    skip_unit_row=False,
):

    print("\n" + "=" * 80)
    print(f"{site_name} - DATA QUALITY AUDIT")
    print("=" * 80)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        skiprows=[1] if skip_unit_row else None,
        low_memory=False
    )

    print("\nDATASET INFORMATION")
    print("-" * 80)
    print("File:", file_path.name)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column names:", list(df.columns))

    # Parse timestamps.
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        format="mixed",
        errors="coerce"
    )

    invalid_timestamps = df["Timestamp"].isna().sum()
    duplicate_timestamps = (
        df["Timestamp"].dropna().duplicated().sum()
    )

    print("\nTIMESTAMP QUALITY")
    print("-" * 80)
    print("Invalid timestamps:", invalid_timestamps)
    print("Duplicate timestamps:", duplicate_timestamps)
    print("First timestamp:", df["Timestamp"].min())
    print("Last timestamp:", df["Timestamp"].max())

    # Convert measurement columns to numeric.
    measurement_columns = [
        column for column in df.columns
        if column not in ["Timestamp", "Comments"]
    ]

    for column in measurement_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # -----------------------------------------------------
    # MISSING VALUE AUDIT
    # -----------------------------------------------------

    print("\nMISSING VALUE AUDIT")
    print("-" * 80)

    missing = df[measurement_columns].isna().sum()
    missing_percent = (
        missing / len(df) * 100
    )

    missing_report = pd.DataFrame({
        "Missing_Count": missing,
        "Missing_Percentage": missing_percent.round(4)
    })

    print(missing_report.to_string())

    # -----------------------------------------------------
    # SOLAR RADIATION AUDIT
    # -----------------------------------------------------

    solar_columns = ["GHI", "DNI", "DHI", "ModA", "ModB"]

    print("\nSOLAR RADIATION QUALITY")
    print("-" * 80)

    solar_results = []

    for column in solar_columns:

        if column not in df.columns:
            continue

        values = df[column]

        solar_results.append({
            "Measurement": column,
            "Missing": int(values.isna().sum()),
            "Zero": int((values == 0).sum()),
            "Negative": int((values < 0).sum()),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Mean": values.mean()
        })

    solar_report = pd.DataFrame(solar_results)

    print(solar_report.to_string(index=False))

    # -----------------------------------------------------
    # TEMPERATURE AND WEATHER AUDIT
    # -----------------------------------------------------

    weather_columns = [
        "Tamb", "RH", "WS", "WSgust",
        "WSstdev", "WD", "WDstdev", "BP",
        "Rain", "TModA", "TModB"
    ]

    available_weather = [
        column for column in weather_columns
        if column in df.columns
    ]

    print("\nWEATHER MEASUREMENT SUMMARY")
    print("-" * 80)

    if available_weather:
        print(
            df[available_weather]
            .describe()
            .round(3)
            .to_string()
        )

    # -----------------------------------------------------
    # DAYTIME / NIGHTTIME GHI MISSING VALUES
    # -----------------------------------------------------

    print("\nGHI MISSING VALUE TIME ANALYSIS")
    print("-" * 80)

    if "GHI" in df.columns:

        hours = df["Timestamp"].dt.hour

        # Approximate local-time groups for initial diagnosis.
        # These are not exact sunrise/sunset calculations.
        daytime = hours.between(6, 17)
        nighttime = (hours < 6) | (hours >= 18)

        print(
            "Missing GHI during approximate daytime:",
            int((df["GHI"].isna() & daytime).sum())
        )

        print(
            "Missing GHI during approximate nighttime:",
            int((df["GHI"].isna() & nighttime).sum())
        )

    # -----------------------------------------------------
    # COMMENTS AUDIT
    # -----------------------------------------------------

    print("\nCOMMENTS AUDIT")
    print("-" * 80)

    if "Comments" in df.columns:

        comments = df["Comments"].dropna().astype(str).str.strip()
        comments = comments[comments != ""]

        print("Rows with comments:", len(comments))
        print("\nMost common comments:")

        if len(comments) > 0:
            print(
                comments.value_counts().head(10).to_string()
            )
        else:
            print("No non-empty comments found.")

    # -----------------------------------------------------
    # SAVE REPORT
    # -----------------------------------------------------

    missing_report.insert(
        0,
        "Site",
        site_name
    )

    missing_report.insert(
        1,
        "Measurement",
        missing_report.index
    )

    missing_report = missing_report.reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / (
        site_name.lower() + "_missing_values_audit.csv"
    )

    missing_report.to_csv(
        report_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nMissing-value report saved:")
    print(report_file)

    print("\n" + "=" * 80)
    print(f"{site_name} AUDIT COMPLETED")
    print("=" * 80)


def main(output_dir=OUTPUT_DIR):
    for site_name, file_path in DATASETS.items():
        audit_dataset(
            site_name,
            file_path,
            output_dir=output_dir,
            skip_unit_row=site_name in DATASETS_WITH_UNITS_ROW,
        )

    print("\nALL SOLAR DATA QUALITY AUDITS COMPLETED.")


if __name__ == "__main__":
    main()
