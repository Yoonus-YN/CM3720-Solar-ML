
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "local_measurements"
    / "ridiyagama_solar_raw.csv"
)

print("=" * 70)
print("RIDiyAGAMA CSV ERROR INVESTIGATION")
print("=" * 70)

if not CSV_FILE.exists():
    print("ERROR: CSV file not found:", CSV_FILE)
    raise SystemExit(1)

# Read the original CSV without modifying it.
with open(
    CSV_FILE,
    "r",
    encoding="utf-8-sig",
    errors="replace"
) as file:

    lines = file.readlines()

print("Total physical lines:", len(lines))

# Display the lines around the reported problem.
print("\nLINES AROUND LINE 2138")
print("-" * 70)

for line_number in range(2133, 2143):

    if line_number <= len(lines):

        line = lines[line_number - 1]

        print(f"\nLINE {line_number}:")
        print(repr(line))

        print("Number of comma-separated fields:",
              len(line.rstrip("\r\n").split(",")))

print("\nINVESTIGATION FINISHED")
