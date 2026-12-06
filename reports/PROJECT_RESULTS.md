# Solar GHI model results

## Task

Predict next-day daily GHI irradiation (`kWh/m²/day`) at Castlereagh and
Ridiyagama using daily GHI history and calendar features. This is a regression
task. Evaluation uses chronological splits and reports MAE, RMSE, and R².

## Evaluation design

| Split | Target dates | Site-day rows | Use |
| --- | --- | ---: | --- |
| Train | 2024-07-30 to 2025-08-05 | 744 | Fit models and preprocessing. |
| Validation | 2025-08-06 to 2025-10-24 | 160 | Choose model/configuration by combined-site MAE. |
| Test | 2025-10-25 to 2026-01-12 | 160 | Final held-out comparison. |

Both stations appear for every included target date. The selected model is
refit on train plus validation before test evaluation.

## Exploratory analysis

The executed notebook checks 1,461 site-days from 2024-01-13 through
2026-06-29. It found no missing required values or duplicate site/date pairs;
minimum daily coverage is 0.999. Mean daily GHI is 4.491 kWh/m²/day at
Castlereagh and 5.416 at Ridiyagama. The month-of-year averages show different
patterns by site, but should be treated as descriptive because the record is
only about 2.5 years. The IQR rule flags 11 low Ridiyagama values for review;
they are not assumed to be data errors.

The notebook also validates that all 160 test predictions use the immediately
preceding day's data, then plots actual-versus-predicted values and residuals
for the validation-selected model. Linear Regression's test MAE is 1.213 at
Castlereagh and 1.060 at Ridiyagama, with prediction-minus-actual mean errors
of -0.095 and +0.193 kWh/m²/day, respectively.

The notebook now also aggregates common raw weather measurements to daily
means and verifies that the resulting GHI values match all 1,461 prepared
site-days. Daily module temperatures have strong positive Spearman
associations with GHI (0.834–0.896 across sites); relative humidity is
negatively associated (-0.805 at Castlereagh and -0.641 at Ridiyagama).
Pressure differs by site (0.385 and 0.007). These are unadjusted descriptive
relationships over a short record, not causal conclusions. Weather variables
are not included in the forecasting model.

## Model selection

Linear Regression had the lowest combined validation MAE among the learned
models (`0.980 kWh/m²/day`), so it is the production model. Random Forest was
the best of the tree-ensemble candidates on validation MAE (`1.098
kWh/m²/day`) and is retained as a separate model artifact for comparison.

The test set is not used to select the model. Although Gradient Boosting has
the lowest test MAE in this run, selecting it from the test results would
invalidate the holdout evaluation.

## Test results: combined sites

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Persistence (previous day) | 1.243 | 1.605 | -0.145 |
| Linear Regression (selected) | 1.136 | 1.395 | 0.135 |
| Random Forest | 1.085 | 1.342 | 0.199 |
| Gradient Boosting | 1.059 | 1.330 | 0.214 |
| CatBoost | 1.078 | 1.327 | 0.217 |

## Test results by station

| Site | Model | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Castlereagh | Persistence | 1.374 | 1.735 | -0.194 |
| Castlereagh | Linear Regression | 1.213 | 1.482 | 0.129 |
| Castlereagh | Random Forest | 1.139 | 1.429 | 0.190 |
| Castlereagh | Gradient Boosting | 1.128 | 1.433 | 0.185 |
| Castlereagh | CatBoost | 1.152 | 1.418 | 0.203 |
| Ridiyagama | Persistence | 1.112 | 1.462 | -0.097 |
| Ridiyagama | Linear Regression | 1.060 | 1.302 | 0.130 |
| Ridiyagama | Random Forest | 1.031 | 1.249 | 0.200 |
| Ridiyagama | Gradient Boosting | 0.989 | 1.218 | 0.239 |
| Ridiyagama | CatBoost | 1.003 | 1.230 | 0.224 |

## Interpretation and limitations

- Every learned model improves on persistence by combined-site test MAE in this
  run.
- The selected Linear Regression model has positive but modest test R²; it
  explains only a limited share of test-period variation.
- Tree ensembles score better on the combined test set in this run, but their
  validation MAEs were higher than Linear Regression. This is why the
  validation-selected model remains Linear Regression.
- The two sites differ in error levels; reporting only the combined score
  would hide that difference.
- The dataset covers two stations and a limited time span. Results do not
  establish accuracy for all of Sri Lanka or future climate conditions.
- Daily GHI is not electricity generation. System design and weather variables
  are not modeled.

The full per-split metrics and prediction-level values are in
`daily_ghi_model_metrics.csv`, `daily_ghi_validation_predictions.csv`, and
`daily_ghi_test_predictions.csv`.
