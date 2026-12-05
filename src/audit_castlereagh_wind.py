
from pathlib import Path
import csv

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "castlereagh_wind_raw.csv"
)

print("=" * 75)
print("CASTLEREAGH WIND DATA - CSV STRUCTURE AUDIT")
print("=" * 75)

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_FILE}")

total_records = 0
column_counts = {}

with open(CSV_FILE, "r", encoding="cp1252", newline="") as file:
    reader = csv.reader(file)

    for record_number, row in enumerate(reader, start=1):
        total_records += 1
        count = len(row)

        column_counts[count] = column_counts.get(count, 0) + 1

        if record_number <= 3:
            print(f"\nRecord {record_number}:")
            print(row)

print("\n" + "-" * 75)
print("AUDIT RESULTS")
print("-" * 75)

print("Total CSV records:", total_records)
print("Different column counts:", len(column_counts))

for count, number_of_records in sorted(column_counts.items()):
    print(f"Records with {count} columns: {number_of_records}")

if len(column_counts) == 1:
    print("\nRESULT: All records have a consistent column count.")
else:
    print("\nRESULT: Different column counts detected. Further inspection required.")

print("=" * 75)
