
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "ridiyagama_solar_raw.csv"
)

TARGET_LINE = 324739

print("=" * 75)
print("INVESTIGATING RIDIYAGAMA LINE 324739")
print("=" * 75)

if not CSV_FILE.exists():
    raise FileNotFoundError(CSV_FILE)

with open(
    CSV_FILE,
    "r",
    encoding="utf-8-sig",
    errors="replace"
) as file:

    for line_number, line in enumerate(file, start=1):

        if TARGET_LINE - 3 <= line_number <= TARGET_LINE + 3:

            content = line.rstrip("\r\n")
            fields = content.split(",")

            print("\n" + "-" * 75)
            print("PHYSICAL LINE:", line_number)
            print("-" * 75)

            print("Raw line:")
            print(repr(content))

            print("\nNumber of comma-separated fields:")
            print(len(fields))

            print("\nFirst field (timestamp):")
            print(repr(fields[0]))

            print("\nAll fields:")

            for index, value in enumerate(fields, start=1):
                print(f"Column {index}: {repr(value)}")

            print("\nTimestamp format check:")

            from datetime import datetime

            try:
                parsed = datetime.strptime(
                    fields[0].strip(),
                    "%Y-%m-%d %H:%M:%S"
                )

                print("VALID:", parsed)

            except ValueError as error:
                print("INVALID:", error)

        if line_number > TARGET_LINE + 3:
            break

print("\n" + "=" * 75)
print("INVESTIGATION COMPLETED")
print("=" * 75)
