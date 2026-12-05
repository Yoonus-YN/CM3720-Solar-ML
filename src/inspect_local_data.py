
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "raw" / "local_measurements"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

CSV_FILES = [
    "castlereagh_solar_raw.csv",
    "ridiyagama_solar_raw.csv",
]

EXCEL_FILES = [
    "castlereagh_metadata.xlsx",
    "ridiyagama_metadata.xlsx",
]


# --------------------------------------------------
# INSPECT CSV FILE
# --------------------------------------------------

def inspect_csv(filename):

    file_path = DATA_DIR / filename

    print("\n" + "=" * 70)
    print("CSV FILE:", filename)
    print("=" * 70)

    if not file_path.exists():
        print("ERROR: File not found!")
        print("Expected location:", file_path)
        return

    size_mb = file_path.stat().st_size / (1024 * 1024)

    print(f"File size: {size_mb:.2f} MB")

    try:
        # Read only the first five rows initially
        sample = pd.read_csv(
            file_path,
            encoding="utf-8-sig",
            nrows=5
        )

        print("\nCOLUMN NAMES:")
        for number, column in enumerate(sample.columns, start=1):
            print(f"{number}. {column}")

        print("\nFIRST FIVE ROWS:")
        print(sample.to_string(index=False))

        print("\nPOSSIBLE DATE/TIME COLUMNS:")

        date_columns = [
            column for column in sample.columns
            if any(word in str(column).lower()
                   for word in ["date", "time", "timestamp"])
        ]

        if date_columns:
            for column in date_columns:
                print("-", column)
        else:
            print("No obvious date/time column found.")
            print("We will inspect the metadata manually.")

        # Count all records without loading the entire file
        total_rows = 0

        for chunk in pd.read_csv(
            file_path,
            encoding="utf-8-sig",
            chunksize=100_000
        ):
            total_rows += len(chunk)

        print("\nTOTAL DATA ROWS:", total_rows)
        print("NUMBER OF COLUMNS:", len(sample.columns))

    except Exception as error:
        print("ERROR WHILE READING CSV:")
        print(error)


# --------------------------------------------------
# CHECK EXCEL METADATA FILES
# --------------------------------------------------

def inspect_excel(filename):

    file_path = METADATA_DIR / filename

    print("\n" + "=" * 70)
    print("METADATA FILE:", filename)
    print("=" * 70)

    if not file_path.exists():
        print("ERROR: Metadata file not found!")
        print("Expected location:", file_path)
        return

    size_mb = file_path.stat().st_size / (1024 * 1024)

    print(f"File size: {size_mb:.2f} MB")
    print("File exists successfully.")

    try:
        excel = pd.ExcelFile(file_path)

        print("\nWORKSHEETS:")
        for sheet in excel.sheet_names:
            print("-", sheet)

        for sheet in excel.sheet_names:
            print("\nSHEET:", sheet)

            metadata = pd.read_excel(
                file_path,
                sheet_name=sheet,
                header=None,
                nrows=15
            )

            print(metadata.to_string(index=False, header=False))

    except Exception as error:
        print("Could not inspect Excel file:")
        print(error)


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\nSRI LANKA SOLAR DATA INSPECTION")
    print("=" * 70)

    print("\nPART 1: SOLAR CSV FILES")

    for filename in CSV_FILES:
        inspect_csv(filename)

    print("\n\nPART 2: METADATA EXCEL FILES")

    for filename in EXCEL_FILES:
        inspect_excel(filename)

    print("\n" + "=" * 70)
    print("INSPECTION FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
