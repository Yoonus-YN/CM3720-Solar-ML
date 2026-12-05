# Daily Sri Lanka Solar GHI Data Card

## Dataset summary

- **Dataset:** Daily Sri Lanka Solar GHI
- **Source:** [Sri Lanka - Solar Radiation Measurement Data](https://energydata.info/dataset/sri-lanka-solar-radiation-measurement-data)
- **Publisher:** World Bank Group, hosted on ENERGYDATA.INFO
- **Source license:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Records:** 1,461 site-days (731 Castlereagh, 730 Ridiyagama)
- **Sites:** Castlereagh and Ridiyagama, Sri Lanka
- **Period:** Castlereagh: 2024-01-13 to 2026-01-12; Ridiyagama: 2024-06-30 to 2026-06-29
- **Generated file:** `data/processed/daily_ghi.csv`

## Data preparation

The source contains one-minute measurements. The preparation script parses the
site-local timestamps, averages repeated timestamps, clips negative GHI
measurements to zero, then sums the minute values and divides by 60,000 to
convert W/m² samples into estimated daily kWh/m². Days with less than 95% of
the expected 1,440 valid minutes are excluded. The source metadata specifies
UTC+5:30 and a one-minute data resolution.

## Columns

| Column | Description |
| --- | --- |
| `date` | Local calendar date of the measurement day. |
| `site` | Measurement station: Castlereagh or Ridiyagama. |
| `ghi_kwh_m2_day` | Integrated daily global horizontal irradiance in kWh/m²/day. |
| `valid_minutes` | Number of distinct timestamps with a valid GHI measurement that day. |
| `coverage_ratio` | `valid_minutes / 1,440`. |

## Limitations

- The dataset represents two measurement stations, not all regions of Sri Lanka.
- Daily irradiation is derived from one-minute GHI measurements; it is not
  electricity generation or a direct observation of daily energy production.
- Negative sensor readings are clipped to zero before integration.
- Duplicate timestamps are averaged. The observed Ridiyagama duplicate had the
  same GHI value in both rows.
- Days below 95% coverage are omitted, so the resulting time series can have
  missing dates if future source files contain outages.
- The measurements span approximately two years per site and may not capture
  longer-term climate variability.

## Attribution

“Data/information/map obtained from the World Bank via ENERGYDATA.info, under
a project funded by the World Bank Group (WBG). For more information: FLOATING
SOLAR MEASUREMENT CAMPAIGN IN SRI LANKA, 2026.”
