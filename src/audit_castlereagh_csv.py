
from pathlib import Path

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

# ============================================================
# 2. START AUDIT
# ============================================================

print("=" * 75)
print("CASTLEREAGH SOLAR CSV STRUCTURE AUDIT")
print("=" * 75)

if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"CSV file not found: {CSV_FILE}"
    )

print("\nFile:", CSV_FILE)

print("Expected columns:", EXPECTED_COLUMNS)

# ============================================================
# 3. AUDIT COUNTERS
# ============================================================

total_lines = 0
correct_lines = 0
extra_columns = 0
missing_columns = 0

extra_examples = []
missing_examples = []

# ============================================================
# 4. READ AND CHECK EVERY PHYSICAL LINE
# ============================================================

with open(
    CSV_FILE,
    "r",
    encoding="utf-8-sig",
    errors="replace"
) as file:

    for line_number, line in enumerate(file, start=1):

        total_lines += 1

        fields = line.rstrip("\r\n").split(",")

        field_count = len(fields)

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

# ============================================================
# 5. DISPLAY AUDIT RESULTS
# ============================================================

print("\nAUDIT RESULTS")
print("-" * 75)

print("Total physical lines:", total_lines)

print("Expected columns:", EXPECTED_COLUMNS)

print("Correct lines:", correct_lines)

print("Lines with extra columns:", extra_columns)

print("Lines with missing columns:", missing_columns)

# ============================================================
# 6. DISPLAY EXTRA-COLUMN EXAMPLES
# ============================================================

print("\nEXAMPLES OF LINES WITH EXTRA COLUMNS")
print("-" * 75)

if extra_examples:

    for number, count, content in extra_examples:

        print(f"\nLine {number}: {count} fields")

        print(content)

else:

    print("No extra-column lines found.")

# ============================================================
# 7. DISPLAY MISSING-COLUMN EXAMPLES
# ============================================================

print("\nEXAMPLES OF LINES WITH MISSING COLUMNS")
print("-" * 75)

if missing_examples:

    for number, count, content in missing_examples:

        print(f"\nLine {number}: {count} fields")

        print(content)

else:

    print("No missing-column lines found.")

# ============================================================
# 8. FINISH
# ============================================================

print("\n" + "=" * 75)

print("CASTLEREAGH AUDIT COMPLETED")

print("=" * 75)
