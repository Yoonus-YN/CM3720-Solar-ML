
from pathlib import Path
from datetime import datetime
import csv
import os

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "ridiyagama_solar_raw.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ridiyagama_solar_repaired.csv"
)

TEMP_FILE = OUTPUT_FILE.with_suffix(".tmp")

EXPECTED_COLUMNS = 19

# ============================================================
# 2. TIMESTAMP VALIDATION
# ============================================================

def parse_timestamp(value):

    value = value.strip()

    accepted_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ]

    for timestamp_format in accepted_formats:

        try:
            parsed = datetime.strptime(
                value,
                timestamp_format
            )

            return parsed, timestamp_format

        except ValueError:
            continue

    return None, None


# ============================================================
# 3. NUMERIC VALIDATION
# ============================================================

def valid_numbers(values):

    try:

        for value in values:
            cleaned_value = value.strip()

            # NaN is a valid missing-value representation.
            if cleaned_value.lower() == "nan":
                continue

            float(cleaned_value)

        return True

    except ValueError:

        return False


# ============================================================
# 4. CHECK INPUT
# ============================================================

print("=" * 75)
print("RIDiyAGAMA CSV REPAIR - CORRECTED VERSION")
print("=" * 75)

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Original file not found: {INPUT_FILE}"
    )

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

print("\nOriginal file:")
print(INPUT_FILE)

print("\nOutput file:")
print(OUTPUT_FILE)

# ============================================================
# 5. COUNTERS
# ============================================================

total_lines = 0

normal_lines = 0

repaired_extra_lines = 0

repaired_missing_lines = 0

timestamps_with_seconds = 0

timestamps_without_seconds = 0

# ============================================================
# 6. PROCESS ORIGINAL CSV
# ============================================================

try:

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8-sig",
        errors="strict"
    ) as source:

        with open(
            TEMP_FILE,
            "w",
            encoding="utf-8",
            newline=""
        ) as destination:

            writer = csv.writer(destination)

            for line_number, raw_line in enumerate(
                source,
                start=1
            ):

                total_lines += 1

                fields = raw_line.rstrip("\r\n").split(",")

                # ------------------------------------------------
                # HEADER AND UNITS ROW
                # ------------------------------------------------

                if line_number <= 2:

                    if len(fields) != EXPECTED_COLUMNS:

                        raise ValueError(
                            f"Unexpected column count in "
                            f"header/units line {line_number}: "
                            f"{len(fields)}"
                        )

                    writer.writerow(fields)

                    normal_lines += 1

                    continue

                # ------------------------------------------------
                # CHECK TIMESTAMP FOR EVERY DATA ROW
                # ------------------------------------------------

                parsed_timestamp, timestamp_format = (
                    parse_timestamp(fields[0])
                )

                if parsed_timestamp is None:

                    raise ValueError(
                        f"Unrecognized timestamp at physical "
                        f"line {line_number}: {fields[0]!r}"
                    )

                if timestamp_format == "%Y-%m-%d %H:%M:%S":

                    timestamps_with_seconds += 1

                else:

                    timestamps_without_seconds += 1

                # ------------------------------------------------
                # CASE A: CORRECT 19-COLUMN ROW
                # ------------------------------------------------

                if len(fields) == EXPECTED_COLUMNS:

                    if not valid_numbers(fields[1:18]):

                        raise ValueError(
                            f"Invalid measurement value at "
                            f"line {line_number}"
                        )

                    writer.writerow(fields)

                    normal_lines += 1

                # ------------------------------------------------
                # CASE B: EXTRA COLUMNS FROM COMMENT COMMAS
                # ------------------------------------------------

                elif len(fields) > EXPECTED_COLUMNS:

                    # Timestamp + 17 numeric measurement columns
                    # must be present before the comment begins.

                    if not valid_numbers(fields[1:18]):

                        raise ValueError(
                            f"Invalid numeric measurement "
                            f"at extra-column line {line_number}"
                        )

                    repaired_fields = (
                        fields[:18]
                        + [",".join(fields[18:])]
                    )

                    if len(repaired_fields) != EXPECTED_COLUMNS:

                        raise ValueError(
                            f"Extra-column repair failed "
                            f"at line {line_number}"
                        )

                    writer.writerow(repaired_fields)

                    repaired_extra_lines += 1

                # ------------------------------------------------
                # CASE C: ONE MISSING COLUMN
                # ------------------------------------------------

                elif len(fields) == EXPECTED_COLUMNS - 1:

                    # This dataset's identified missing-column
                    # row is missing TModB.
                    # Its comment is the final existing field.

                    if not valid_numbers(fields[1:17]):

                        raise ValueError(
                            f"Unexpected missing-column structure "
                            f"at line {line_number}"
                        )

                    repaired_fields = (
                        fields[:17]
                        + [""]
                        + fields[17:]
                    )

                    if len(repaired_fields) != EXPECTED_COLUMNS:

                        raise ValueError(
                            f"Missing-column repair failed "
                            f"at line {line_number}"
                        )

                    writer.writerow(repaired_fields)

                    repaired_missing_lines += 1

                else:

                    raise ValueError(
                        f"Unexpected field count at line "
                        f"{line_number}: {len(fields)}"
                    )

    # ============================================================
    # 7. VERIFY THE REPAIRED FILE
    # ============================================================

    print("\nVerifying repaired CSV...")

    verified_rows = 0

    invalid_rows = []

    with open(
        TEMP_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as repaired_file:

        reader = csv.reader(repaired_file)

        for row_number, row in enumerate(
            reader,
            start=1
        ):

            verified_rows += 1

            if len(row) != EXPECTED_COLUMNS:

                invalid_rows.append(
                    (row_number, len(row))
                )

    if invalid_rows:

        raise ValueError(
            f"Verification failed: {invalid_rows[:10]}"
        )

    if verified_rows != total_lines:

        raise ValueError(
            "Input and output row counts do not match."
        )

    # ============================================================
    # 8. SAVE VERIFIED OUTPUT
    # ============================================================

    os.replace(
        TEMP_FILE,
        OUTPUT_FILE
    )

    # ============================================================
    # 9. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("REPAIR COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(f"Original physical lines: {total_lines}")

    print(f"Normal data/header/units lines: {normal_lines}")

    print(f"Repaired extra-column lines: {repaired_extra_lines}")

    print(f"Repaired missing-column lines: {repaired_missing_lines}")

    print(f"Timestamps with seconds: {timestamps_with_seconds}")

    print(f"Timestamps without seconds: {timestamps_without_seconds}")

    print(f"Verified output rows: {verified_rows}")

    print(f"Expected columns per row: {EXPECTED_COLUMNS}")

    print(f"Invalid output rows: {len(invalid_rows)}")

    print("\nOutput saved successfully:")

    print(OUTPUT_FILE)

    print("\nOriginal raw CSV was not modified.")

    print("=" * 75)

except Exception as error:

    if TEMP_FILE.exists():

        TEMP_FILE.unlink()

    print("\n" + "=" * 75)
    print("REPAIR FAILED")
    print("=" * 75)

    print("Reason:", error)

    print("\nOriginal raw CSV was not modified.")

    print("=" * 75)

    raise
