# Sri Lanka Daily Solar Radiation Dataset

## 1. Dataset Overview

**Dataset name:** Sri Lanka Daily Solar Radiation Dataset

**Project:** Sri Lanka Solar Intelligence

**Course:** CM3720 - Machine Learning

This dataset contains processed daily Global Horizontal Irradiation (GHI)
measurements from two solar measurement stations in Sri Lanka.

It is intended for academic research, exploratory data analysis, and
machine learning experiments involving daily solar irradiation.

## 2. Original Data Source

- **Publisher:** World Bank Group
- **Hosting platform:** ENERGYDATA.INFO
- **Original dataset:** https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data
- **Original license:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Dataset campaign:** Floating Solar Measurement Campaign in Sri Lanka

**Attribution:**

Data/information obtained from the World Bank via ENERGYDATA.INFO,
under a project funded by the World Bank Group.

## 3. Measurement Locations

The dataset contains measurements from two stations:

1. Castlereagh, Sri Lanka
2. Ridiyagama, Sri Lanka

These stations represent two measurement locations and do not represent
all climatic regions or solar conditions across Sri Lanka.

## 4. Dataset Statistics

| Property | Value |
|---|---|
| Total records | 1,461 site-days |
| Castlereagh records | 731 |
| Ridiyagama records | 730 |
| Number of stations | 2 |
| Overall first date | 2024-01-13 |
| Overall last date | 2026-06-29 |
| Temporal resolution | Daily |
| Target variable | Daily GHI irradiation |
| Target unit | kWh/m²/day |
| Number of columns | 5 |
| Missing values | 0 |
| Duplicate site-date records | 0 |

Station-specific date ranges:

- Castlereagh: 2024-01-13 to 2026-01-12.
- Ridiyagama: 2024-06-30 to 2026-06-29.

## 5. Column Descriptions

| Column | Description | Unit |
|---|---|---|
| date | Local observation date | YYYY-MM-DD |
| site | Measurement station | Text |
| ghi_kwh_m2_day | Daily GHI irradiation | kWh/m²/day |
| valid_minutes | Number of valid minute-level GHI timestamps used for that day | Count |
| coverage_ratio | Valid minutes divided by 1,440 expected minutes | Ratio (0 to 1) |

## 6. Data Processing

The original source contains minute-level solar measurements.

The processing workflow includes:

1. CSV structure inspection.
2. Timestamp parsing and validation.
3. Conversion of GHI measurements to numeric values.
4. Removal of records with invalid timestamps or invalid GHI values.
5. Investigation and averaging of duplicate timestamps.
6. Clipping negative GHI measurements to zero.
7. Daily aggregation of GHI measurements.
8. Calculation of daily measurement coverage.
9. Exclusion of days with less than 95% coverage.

For each day, the available minute-level GHI values are summed and divided
by 60,000 to convert the measurements from W/m² samples into estimated
daily irradiation in kWh/m²/day.

The coverage ratio is calculated as:

coverage_ratio = valid_minutes / 1440

The aggregation script is:

`src/prepare_daily_ghi.py`

The published CSV contains 1,461 records. All retained days have at least
95% coverage. The observed minimum coverage is approximately 99.93%.

## 7. Quality Checks

The published dataset was checked for:

- Missing values in all five columns.
- Duplicate date and station combinations.
- Invalid or non-finite GHI values.
- Negative daily GHI values.
- Days with less than 90% measurement coverage.
- Missing calendar days within each station's observed date range.

Results:

- Missing values: 0.
- Duplicate site-date records: 0.
- Invalid or non-finite daily GHI values: 0.
- Negative daily GHI values: 0.
- Days below 90% coverage: 0.
- Missing calendar days within the observed station ranges: 0.

These checks describe the current published dataset and do not imply that
the original instruments or measurements are error-free.

## 8. Known Limitations

- Only two measurement stations are included.
- The historical observation period is limited.
- The dataset cannot represent all locations or climate conditions in Sri Lanka.
- Measurement quality may be affected by sensor issues, maintenance, or environmental conditions.
- Negative sensor readings are clipped to zero during processing.
- Duplicate timestamps are averaged during aggregation.
- Days below the 95% coverage threshold are excluded.
- Daily GHI is solar irradiation, not electricity generation.
- Five-year model outputs from this project are exploratory projections,
  not validated five-year forecasts.

## 9. Intended Use

Suitable for:

- Academic machine learning projects.
- Solar radiation data analysis.
- Daily solar irradiation forecasting research.
- Educational and exploratory analysis.

Not intended to guarantee operational solar energy production or support
financial, investment, engineering, or infrastructure decisions.

## 10. License and Citation

The original dataset is published under the Creative Commons Attribution
4.0 International (CC BY 4.0) license.

Please retain attribution to the original data provider when reusing
or redistributing this derived dataset.

**Citation:**

World Bank Group. Sri Lanka Solar Radiation Measurement Data.
ENERGYDATA.INFO.

Original source:
https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data

License:
https://creativecommons.org/licenses/by/4.0/

## 11. Project Repository and Published Files

**GitHub repository:**
https://github.com/Yoonus-YN/CM3720-Solar-ML

**Published dataset page:**
https://github.com/Yoonus-YN/CM3720-Solar-ML/blob/main/data/publication/solar_daily_ghi.csv

**Direct CSV download:**
https://raw.githubusercontent.com/Yoonus-YN/CM3720-Solar-ML/main/data/publication/solar_daily_ghi.csv

**Dataset file:** `data/publication/solar_daily_ghi.csv`

**Data card:** `data/publication/DATA_CARD.md`

These repository links become available after the files are committed
and pushed to the public GitHub repository.

---

Maintained as part of the CM3720 Machine Learning assignment.

