
from pathlib import Path
import csv

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "castlereagh_solar_raw.csv"
)

EXPECTED_COLUMNS = 14

print("=" * 75)
print("CASTLEREAGH CSV - PROPER CSV AUDIT")
print("=" * 75)

if not CSV_FILE.exists():
    raise FileNotFoundError(CSV_FILE)

# ============================================================
# 2. COUNTERS
# ============================================================

total_records = 0
correct_records = 0
extra_records = 0
missing_records = 0

extra_examples = []
missing_examples = []

# ============================================================
# 3. READ CSV USING THE CSV PARSER
# ============================================================

with open(
    CSV_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.reader(file)

    for record_number, row in enumerate(reader, start=1):

        total_records += 1

        column_count = len(row)

        if column_count == EXPECTED_COLUMNS:

            correct_records += 1

        elif column_count > EXPECTED_COLUMNS:

            extra_records += 1

            if len(extra_examples) < 10:

                extra_examples.append(
                    (record_number, column_count, row)
                )

        else:

            missing_records += 1

            if len(missing_examples) < 10:

                missing_examples.append(
                    (record_number, column_count, row)
                )

# ============================================================
# 4. DISPLAY RESULTS
# ============================================================

print("\nAUDIT RESULTS")
print("-" * 75)

print("Total CSV records:", total_records)
print("Expected columns:", EXPECTED_COLUMNS)
print("Correct records:", correct_records)
print("Records with extra columns:", extra_records)
print("Records with missing columns:", missing_records)

# ============================================================
# 5. DISPLAY EXTRA RECORDS
# ============================================================

print("\nEXTRA-COLUMN EXAMPLES")
print("-" * 75)

if extra_examples:

    for number, count, row in extra_examples:

        print(f"\nRecord {number}: {count} columns")

        print(row)

else:

    print("No extra-column records found.")

# ============================================================
# 6. DISPLAY MISSING RECORDS
# ============================================================

print("\nMISSING-COLUMN EXAMPLES")
print("-" * 75)

if missing_examples:

    for number, count, row in missing_examples:

        print(f"\nRecord {number}: {count} columns")

        print(row)

else:

    print("No missing-column records found.")

# ============================================================
# 7. FINAL STATUS
# ============================================================

print("\n" + "=" * 75)

if extra_records == 0 and missing_records == 0:

    print("RESULT: ALL RECORDS HAVE THE EXPECTED STRUCTURE.")

else:

    print("RESULT: STRUCTURAL ISSUES REQUIRE INVESTIGATION.")

print("=" * 75)
