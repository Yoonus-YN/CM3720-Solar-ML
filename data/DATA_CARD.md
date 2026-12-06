# Sri Lanka Daily Solar Radiation Dataset

## 1. Dataset Overview

**Dataset name:** Sri Lanka Daily Solar Radiation Dataset

**Project:** Sri Lanka Solar Intelligence

**Course:** CM3720 - Machine Learning

This dataset contains processed daily solar radiation measurements from two
solar measurement stations in Sri Lanka. It is intended for academic research,
exploratory analysis, and machine learning experiments involving daily Global
Horizontal Irradiation (GHI).

## 2. Original Data Source

- **Publisher:** World Bank Group
- **Hosting platform:** [ENERGYDATA.INFO](https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data)
- **Original source:** https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data
- **Original license:** [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

**Attribution:** World Bank via ENERGYDATA.INFO, under a project funded by the
World Bank Group. For more information: FLOATING SOLAR MEASUREMENT CAMPAIGN
IN SRI LANKA, 2026.

## 3. Measurement Locations

1. Castlereagh, Sri Lanka
2. Ridiyagama, Sri Lanka

These two stations represent different measurement environments. They do not
represent every climate region in Sri Lanka.

## 4. Dataset Statistics

- **Total records:** 1,461 site-days (731 Castlereagh; 730 Ridiyagama)
- **Number of stations:** 2
- **First measurement date:** 2024-01-13
- **Last measurement date:** 2026-06-29
- **Temporal resolution:** Daily
- **Target variable:** Daily GHI irradiation
- **Target unit:** kWh/m²/day
- **Number of columns:** 5
- **Generated file:** [`data/processed/daily_ghi.csv`](https://github.com/Yoonus-YN/CM3720-Solar-ML/blob/main/data/processed/daily_ghi.csv)
- **Downloadable dataset:** [Raw CSV](https://raw.githubusercontent.com/Yoonus-YN/CM3720-Solar-ML/main/data/processed/daily_ghi.csv)

Castlereagh measurements run from 2024-01-13 to 2026-01-12. Ridiyagama
measurements run from 2024-06-30 to 2026-06-29.

## 5. Column Descriptions

| Column | Description | Unit |
|---|---|---|
| `date` | Local observation date | YYYY-MM-DD |
| `site` | Measurement station | Text |
| `ghi_kwh_m2_day` | Daily GHI irradiation | kWh/m²/day |
| `valid_minutes` | Distinct timestamps with valid GHI measurements | Count |
| `coverage_ratio` | Daily measurement coverage (`valid_minutes / 1,440`) | Ratio (0 to 1) |

These fields are confirmed against `data/processed/daily_ghi.csv`.

## 6. Data Processing

The original source contains one-minute solar measurements.

The processing workflow includes:

- CSV structure inspection.
- Timestamp validation.
- Duplicate timestamp investigation.
- Missing-value analysis.
- Sensor measurement quality checks.
- Daily GHI aggregation.
- Daily measurement coverage verification.

The source contains one-minute measurements. The preparation script parses the
site-local timestamps, averages repeated timestamps, clips negative GHI
measurements to zero, then sums the minute values and divides by 60,000 to
convert W/m² samples into estimated daily kWh/m². Days with less than 95% of
the expected 1,440 valid minutes are excluded. The source metadata specifies
UTC+5:30 and a one-minute data resolution.

The daily GHI calculation and quality-control decisions are documented in
`src/prepare_daily_ghi.py` and the related project workflow documentation.

## 7. Known Limitations

- Only two measurement stations are included.
- The historical observation period is limited.
- Measurement quality may vary over time.
- Some sensor measurements may be missing or affected by maintenance or
  instrument issues.
- The dataset cannot represent all Sri Lankan locations.
- Long-term five-year outputs from this project are exploratory projections,
  not validated five-year daily forecasts.
- Daily irradiation is derived from one-minute GHI measurements; it is not
  electricity generation or a direct observation of daily energy production.
- Negative sensor readings are clipped to zero before integration.
- Duplicate timestamps are averaged. The observed Ridiyagama duplicate had the
  same GHI value in both rows.
- Days below 95% coverage are omitted, so the resulting time series can contain
  missing dates.

## 8. Intended Use

Suitable for:

- Academic machine learning projects.
- Solar radiation data analysis.
- Daily solar irradiation forecasting research.
- Educational and exploratory analysis.

Not intended to guarantee operational solar energy production or investment
decisions.

## 9. Citation

World Bank Group, Sri Lanka Solar Radiation Measurement Data,
ENERGYDATA.INFO.

**Original source:** https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data

**License:** Creative Commons Attribution 4.0 (CC BY 4.0)

## 10. Project Repository

- **GitHub:** https://github.com/Yoonus-YN/CM3720-Solar-ML
- **Published dataset:** https://raw.githubusercontent.com/Yoonus-YN/CM3720-Solar-ML/main/data/processed/daily_ghi.csv
- Maintained as part of the CM3720 Machine Learning assignment.

## Attribution

“Data/information/map obtained from the World Bank via ENERGYDATA.info, under
a project funded by the World Bank Group (WBG). For more information: FLOATING
SOLAR MEASUREMENT CAMPAIGN IN SRI LANKA, 2026.”
