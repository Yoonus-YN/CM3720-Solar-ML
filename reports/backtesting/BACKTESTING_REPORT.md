# Leakage-Free Multi-Horizon Backtesting Report

## Purpose

This report evaluates fixed-origin recursive forecasts for daily GHI at
Castlereagh and Ridiyagama. It does not validate the five-year exploratory
projection, and it does not claim nationwide representativeness.

## Backtesting methodology

- Historical origins: 2025-01-12, 2025-04-12, 2025-07-12, 2025-10-12.
- Horizons: 1 day, 30 days, 183 days, and 365 days.
- First forecast date: the calendar day immediately after the origin.
- Evaluated prediction rows: 2624.
- CatBoost hyperparameters and selected iterations were reused from
  `models/catboost_best_parameters.json`.
- No Optuna search was run.

## Training procedure

At each origin, a new CatBoost model was trained with feature-ready processed
rows whose target dates were on or before the origin. Both stations were used
where available. The selected iteration count and saved hyperparameters were
reused, with `random_seed=42`, `thread_count=2`, and the configured
categorical feature `site`.

## Recursive forecasting

For each station and origin, the initial history contained actual GHI only.
One day was predicted, appended to the artificial history, and the next feature
row was calculated from this history. Negative CatBoost predictions were
clipped to zero. Future actual GHI was not appended during recursive generation.

## Persistence baseline

Persistence predicts the origin-day actual GHI for every future day. It remains
constant across the horizon and is not updated with actual or predicted future
GHI.

## Leakage prevention

All lag and rolling features use only origin-day actual values and earlier
recursive predictions. Training rows were restricted to dates at or before the
origin and required `feature_ready=True`. Future GHI was merged only after all
recursive predictions for an evaluation window were generated. Duplicate,
missing, non-finite, and non-consecutive-data checks were applied.

## Metrics

MAE and RMSE are reported in kWh/m2/day. R2 is a descriptive skill measure.
Combined-site metrics concatenate corresponding observations directly;
station R2 values are not averaged.

## Origin and horizon metrics

```text
      model     station  horizon_days forecast_origin  evaluated_days    MAE   RMSE       R2
   CatBoost Castlereagh             1      2025-01-12               1 1.7634 1.7634      NaN
Persistence Castlereagh             1      2025-01-12               1 3.3920 3.3920      NaN
   CatBoost Castlereagh            30      2025-01-12              30 1.5746 1.8753  -0.0158
Persistence Castlereagh            30      2025-01-12              30 3.4129 3.8871  -3.3644
   CatBoost Castlereagh           183      2025-01-12             183 1.4996 1.7519   0.1269
Persistence Castlereagh           183      2025-01-12             183 3.4929 3.9639  -3.4698
   CatBoost Castlereagh           365      2025-01-12             365 1.4841 1.7412   0.0993
Persistence Castlereagh           365      2025-01-12             365 3.2347 3.7111  -3.0916
   CatBoost  Ridiyagama             1      2025-01-12               1 0.7789 0.7789      NaN
Persistence  Ridiyagama             1      2025-01-12               1 2.5309 2.5309      NaN
   CatBoost  Ridiyagama            30      2025-01-12              30 1.6824 1.8904   0.0244
Persistence  Ridiyagama            30      2025-01-12              30 3.3141 3.7417  -2.8219
   CatBoost  Ridiyagama           183      2025-01-12             183 1.5695 1.7826  -0.4985
Persistence  Ridiyagama           183      2025-01-12             183 4.1509 4.3744  -8.0233
   CatBoost  Ridiyagama           365      2025-01-12             365 1.4796 1.6933  -0.4016
Persistence  Ridiyagama           365      2025-01-12             365 4.0549 4.2844  -7.9727
   CatBoost Castlereagh             1      2025-04-12               1 0.1281 0.1281      NaN
Persistence Castlereagh             1      2025-04-12               1 0.3894 0.3894      NaN
   CatBoost Castlereagh            30      2025-04-12              30 1.2244 1.4568  -1.6138
Persistence Castlereagh            30      2025-04-12              30 0.7367 0.9091  -0.0178
   CatBoost Castlereagh           183      2025-04-12             183 1.5746 1.8230   0.0150
Persistence Castlereagh           183      2025-04-12             183 2.1656 2.5741  -0.9639
   CatBoost  Ridiyagama             1      2025-04-12               1 1.1715 1.1715      NaN
Persistence  Ridiyagama             1      2025-04-12               1 0.1133 0.1133      NaN
   CatBoost  Ridiyagama            30      2025-04-12              30 1.1931 1.3638  -1.6055
Persistence  Ridiyagama            30      2025-04-12              30 1.4428 1.6720  -2.9163
   CatBoost  Ridiyagama           183      2025-04-12             183 1.5449 1.7358  -1.5218
Persistence  Ridiyagama           183      2025-04-12             183 1.4622 1.8232  -1.7823
   CatBoost  Ridiyagama           365      2025-04-12             365 1.4632 1.6640  -0.6672
Persistence  Ridiyagama           365      2025-04-12             365 1.7429 2.1657  -1.8241
   CatBoost Castlereagh             1      2025-07-12               1 1.5734 1.5734      NaN
Persistence Castlereagh             1      2025-07-12               1 2.3788 2.3788      NaN
   CatBoost Castlereagh            30      2025-07-12              30 2.1140 2.2978  -0.3508
Persistence Castlereagh            30      2025-07-12              30 1.6914 2.3911  -0.4627
   CatBoost Castlereagh           183      2025-07-12             183 1.4937 1.7521  -0.0024
Persistence Castlereagh           183      2025-07-12             183 2.4758 2.9612  -1.8634
   CatBoost  Ridiyagama             1      2025-07-12               1 0.8577 0.8577      NaN
Persistence  Ridiyagama             1      2025-07-12               1 0.6773 0.6773      NaN
   CatBoost  Ridiyagama            30      2025-07-12              30 1.0286 1.2271  -0.1305
Persistence  Ridiyagama            30      2025-07-12              30 0.9477 1.1583  -0.0073
   CatBoost  Ridiyagama           183      2025-07-12             183 1.3483 1.5704  -0.2903
Persistence  Ridiyagama           183      2025-07-12             183 1.1435 1.3832  -0.0010
   CatBoost Castlereagh             1      2025-10-12               1 0.1179 0.1179      NaN
Persistence Castlereagh             1      2025-10-12               1 0.7821 0.7821      NaN
   CatBoost Castlereagh            30      2025-10-12              30 1.2742 1.5465   0.0168
Persistence Castlereagh            30      2025-10-12              30 1.5813 1.9781  -0.6086
   CatBoost  Ridiyagama             1      2025-10-12               1 1.2744 1.2744      NaN
Persistence  Ridiyagama             1      2025-10-12               1 0.8413 0.8413      NaN
   CatBoost  Ridiyagama            30      2025-10-12              30 1.1686 1.3340  -0.0097
Persistence  Ridiyagama            30      2025-10-12              30 1.3487 1.7118  -0.6628
   CatBoost  Ridiyagama           183      2025-10-12             183 1.3462 1.5530  -0.2308
Persistence  Ridiyagama           183      2025-10-12             183 1.2607 1.7287  -0.5252
   CatBoost         All             1      2025-01-12               2 1.2711 1.3631 -18.0827
   CatBoost         All             1      2025-04-12               2 0.6498 0.8333   0.1708
   CatBoost         All             1      2025-07-12               2 1.2156 1.2671  -0.7815
   CatBoost         All             1      2025-10-12               2 0.6961 0.9049   0.3317
   CatBoost         All            30      2025-01-12              60 1.6285 1.8828   0.0050
   CatBoost         All            30      2025-04-12              60 1.2088 1.4110  -1.6099
   CatBoost         All            30      2025-07-12              60 1.5713 1.8420   0.1529
   CatBoost         All            30      2025-10-12              60 1.2214 1.4442   0.0645
   CatBoost         All           183      2025-01-12             366 1.5346 1.7673  -0.0388
   CatBoost         All           183      2025-04-12             366 1.5598 1.7799   0.0054
   CatBoost         All           183      2025-07-12             366 1.4210 1.6637   0.0391
   CatBoost         All           183      2025-10-12             183 1.3462 1.5530  -0.2308
   CatBoost         All           365      2025-01-12             730 1.4818 1.7174   0.0107
   CatBoost         All           365      2025-04-12             365 1.4632 1.6640  -0.6672
Persistence         All             1      2025-01-12               2 2.9615 2.9926 -90.9746
Persistence         All             1      2025-04-12               2 0.2514 0.2868   0.9018
Persistence         All             1      2025-07-12               2 1.5280 1.7489  -2.3937
Persistence         All             1      2025-10-12               2 0.8117 0.8123   0.4616
Persistence         All            30      2025-01-12              60 3.3635 3.8151  -3.0851
Persistence         All            30      2025-04-12              60 1.0897 1.3457  -1.3738
Persistence         All            30      2025-07-12              60 1.3195 1.8787   0.1188
Persistence         All            30      2025-10-12              60 1.4650 1.8498  -0.5348
Persistence         All           183      2025-01-12             366 3.8219 4.1742  -4.7946
Persistence         All           183      2025-04-12             366 1.8139 2.2305  -0.5619
Persistence         All           183      2025-07-12             366 1.8097 2.3110  -0.8541
Persistence         All           183      2025-10-12             183 1.2607 1.7287  -0.5252
Persistence         All           365      2025-01-12             730 3.6448 4.0080  -4.3882
Persistence         All           365      2025-04-12             365 1.7429 2.1657  -1.8241
```

## Combined horizon comparison

```text
      model     station  horizon_days  evaluated_origins  evaluated_observations    MAE   RMSE       R2
   CatBoost         All             1                  4                       8 0.9581 1.1155   0.1200
   CatBoost         All            30                  4                     240 1.4075 1.6594   0.0816
   CatBoost         All           183                  4                    1281 1.4824 1.7126  -0.0094
   CatBoost         All           365                  2                    1095 1.4756 1.6998  -0.0976
   CatBoost Castlereagh             1                  4                       4 0.8957 1.1849  -5.6966
   CatBoost Castlereagh            30                  4                     120 1.5468 1.8242   0.0826
   CatBoost Castlereagh           183                  3                     549 1.5226 1.7760   0.0751
   CatBoost Castlereagh           365                  1                     365 1.4841 1.7412   0.0993
   CatBoost  Ridiyagama             1                  4                       4 1.0206 1.0415   0.3746
   CatBoost  Ridiyagama            30                  4                     120 1.2682 1.4764  -0.0545
   CatBoost  Ridiyagama           183                  4                     732 1.4522 1.6635  -0.5023
   CatBoost  Ridiyagama           365                  2                     730 1.4714 1.6788  -0.5179
Persistence         All             1                  4                       8 1.3881 1.7858  -1.2554
Persistence         All            30                  4                     240 1.8094 2.4144  -0.9442
Persistence         All           183                  4                    1281 2.3074 2.8901  -1.8746
Persistence         All           365                  2                    1095 3.0108 3.5033  -3.6621
Persistence Castlereagh             1                  4                       4 1.7356 2.1171 -20.3790
Persistence Castlereagh            30                  4                     120 1.8555 2.5282  -0.7621
Persistence Castlereagh           183                  3                     549 2.7114 3.2201  -2.0407
Persistence Castlereagh           365                  1                     365 3.2347 3.7111  -3.0916
Persistence  Ridiyagama             1                  4                       4 1.0407 1.3770  -0.0934
Persistence  Ridiyagama            30                  4                     120 1.7633 2.2950  -1.5480
Persistence  Ridiyagama           183                  4                     732 2.0043 2.6154  -2.7137
Persistence  Ridiyagama           365                  2                     730 2.8989 3.3946  -5.2064
```

## Skipped evaluations

```text
       site forecast_origin  horizon_days                                                                                                   reason
Castlereagh      2025-04-12           365  Missing 90 future date(s); first missing: 2026-01-13, 2026-01-14, 2026-01-15, 2026-01-16, 2026-01-17...
Castlereagh      2025-07-12           365 Missing 181 future date(s); first missing: 2026-01-13, 2026-01-14, 2026-01-15, 2026-01-16, 2026-01-17...
 Ridiyagama      2025-07-12           365  Missing 13 future date(s); first missing: 2026-06-30, 2026-07-01, 2026-07-02, 2026-07-03, 2026-07-04...
Castlereagh      2025-10-12           183  Missing 91 future date(s); first missing: 2026-01-13, 2026-01-14, 2026-01-15, 2026-01-16, 2026-01-17...
Castlereagh      2025-10-12           365 Missing 273 future date(s); first missing: 2026-01-13, 2026-01-14, 2026-01-15, 2026-01-16, 2026-01-17...
 Ridiyagama      2025-10-12           365 Missing 105 future date(s); first missing: 2026-06-30, 2026-07-01, 2026-07-02, 2026-07-03, 2026-07-04...
```

## Limitations

- The dataset provides approximately two years of observations from only two
  stations and cannot establish nationwide or long-term climatology.
- Some origin/horizon combinations are unavailable because a station has fewer
  than the required number of complete future observations.
- Recursive errors may accumulate over 183 and 365 days.
- The 365-day results are sparse and should not be interpreted with the
  certainty of a rolling one-day test.
- Weather forecasts and external predictors are not used.
- The five-year output is an exploratory historical monthly-average projection,
  not a validated forecast.

## Rolling versus fixed-origin backtesting

The existing rolling one-day test measures repeated short-term updates. This
backtesting study instead starts at fixed historical origins and recursively
generates 30-, 183-, and 365-day sequences without later actual GHI in the
forecast loop. These are therefore genuinely fixed-origin multi-horizon
evaluations, not an aggregation of the existing one-day test.
