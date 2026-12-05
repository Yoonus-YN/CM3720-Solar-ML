from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
EXPECTED_MINUTES_PER_DAY = 24 * 60
MIN_DAILY_COVERAGE = 0.95
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "daily_ghi.csv"

DATASETS = {
    "Castlereagh": (
        PROJECT_DIR
        / "data"
        / "raw"
        / "local_measurements"
        / "castlereagh_solar_raw.csv"
    ),
    "Ridiyagama": (
        PROJECT_DIR
        / "data"
        / "processed"
        / "ridiyagama_solar_repaired.csv"
    ),
}


def aggregate_daily_ghi(
    minute_data: pd.DataFrame,
    site: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    measurements = minute_data[["Timestamp", "GHI"]].copy()
    measurements["Timestamp"] = pd.to_datetime(
        measurements["Timestamp"],
        format="mixed",
        errors="coerce",
    )
    measurements["GHI"] = pd.to_numeric(
        measurements["GHI"],
        errors="coerce",
    )

    invalid_timestamps = int(measurements["Timestamp"].isna().sum())
    invalid_ghi = int(measurements["GHI"].isna().sum())
    measurements = measurements.dropna(subset=["Timestamp", "GHI"])

    duplicate_rows = int(measurements["Timestamp"].duplicated().sum())
    minute_data = (
        measurements.groupby("Timestamp", as_index=False)["GHI"]
        .mean()
        .sort_values("Timestamp")
    )

    minute_data["Date"] = minute_data["Timestamp"].dt.date
    minute_data["GHI"] = minute_data["GHI"].clip(lower=0)

    daily = (
        minute_data.groupby("Date", as_index=False)
        .agg(
            ghi_sum_wm2=("GHI", "sum"),
            valid_minutes=("GHI", "size"),
        )
    )
    daily["coverage_ratio"] = (
        daily["valid_minutes"] / EXPECTED_MINUTES_PER_DAY
    )
    daily = daily.loc[
        daily["coverage_ratio"] >= MIN_DAILY_COVERAGE
    ].copy()
    daily["ghi_kwh_m2_day"] = (
        daily["ghi_sum_wm2"] / 60_000
    )
    daily["site"] = site

    daily = daily[
        [
            "Date",
            "site",
            "ghi_kwh_m2_day",
            "valid_minutes",
            "coverage_ratio",
        ]
    ].rename(columns={"Date": "date"})

    audit = {
        "invalid_timestamps": invalid_timestamps,
        "invalid_ghi": invalid_ghi,
        "duplicate_rows_averaged": duplicate_rows,
        "days_retained": len(daily),
    }
    return daily, audit


def main() -> None:
    site_daily_data = []

    for site, file_path in DATASETS.items():
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dataset not found for {site}: {file_path}"
            )

        minute_data = pd.read_csv(
            file_path,
            skiprows=[1],
            usecols=["Timestamp", "GHI"],
            low_memory=False,
        )
        daily_data, audit = aggregate_daily_ghi(minute_data, site)

        print(
            f"{site}: {len(minute_data)} input rows; "
            f"{audit['invalid_timestamps']} invalid timestamps; "
            f"{audit['invalid_ghi']} invalid GHI values; "
            f"{audit['duplicate_rows_averaged']} duplicate rows averaged; "
            f"{audit['days_retained']} days retained."
        )
        site_daily_data.append(daily_data)

    result = pd.concat(site_daily_data, ignore_index=True)
    result = result.sort_values(["date", "site"]).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved {len(result)} daily records to {OUTPUT_FILE}")
    print(
        "Daily GHI range: "
        f"{result['ghi_kwh_m2_day'].min():.3f}–"
        f"{result['ghi_kwh_m2_day'].max():.3f} kWh/m²/day"
    )


if __name__ == "__main__":
    main()
