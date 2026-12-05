
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "ridiyagama_solar_raw.csv"
)

EXPECTED_COLUMNS = 19

print("=" * 70)
print("RIDiyAGAMA CSV STRUCTURE AUDIT")
print("=" * 70)

if not CSV_FILE.exists():
    print("ERROR: File not found:", CSV_FILE)
    raise SystemExit(1)

total_lines = 0
correct_lines = 0
extra_columns = 0
missing_columns = 0

extra_examples = []
missing_examples = []

with open(
    CSV_FILE,
    "r",
    encoding="utf-8-sig",
    errors="replace"
) as file:

    for line_number, line in enumerate(file, start=1):

        total_lines += 1

        # Count comma-separated fields.
        field_count = len(line.rstrip("\r\n").split(","))

        if field_count == EXPECTED_COLUMNS:
            correct_lines += 1

        elif field_count > EXPECTED_COLUMNS:
            extra_columns += 1

            if len(extra_examples) < 10:
                extra_examples.append(
                    (line_number, field_count, line.strip())
                )

        else:
            missing_columns += 1

            if len(missing_examples) < 10:
                missing_examples.append(
                    (line_number, field_count, line.strip())
                )

print("\nAUDIT RESULTS")
print("-" * 70)
print("Total physical lines:", total_lines)
print("Expected columns:", EXPECTED_COLUMNS)
print("Correct lines:", correct_lines)
print("Lines with extra columns:", extra_columns)
print("Lines with missing columns:", missing_columns)

print("\nEXAMPLES OF LINES WITH EXTRA COLUMNS")
print("-" * 70)

for number, count, content in extra_examples:
    print(f"\nLine {number}: {count} fields")
    print(content)

print("\nEXAMPLES OF LINES WITH MISSING COLUMNS")
print("-" * 70)

for number, count, content in missing_examples:
    print(f"\nLine {number}: {count} fields")
    print(content)

print("\nAUDIT COMPLETED")
