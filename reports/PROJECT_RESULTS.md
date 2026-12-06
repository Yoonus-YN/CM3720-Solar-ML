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

For hyperparameter tuning, the training period is evaluated using three
expanding-window folds, each with 60 successive validation target dates and
both stations kept together. Candidate parameters are selected by mean fold
MAE. The separate validation period selects the model family, and the final
test period is not used for either selection. Fold-level details are in
`daily_ghi_rolling_cv_scores.csv`.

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

## Model selection and rolling validation

The best parameter candidate within each learned model family had the
following mean rolling-CV MAE:

| Model family | Mean rolling-CV MAE |
| --- | ---: |
| Linear Regression | 1.181 |
| Random Forest | 1.112 |
| Gradient Boosting | 1.113 |
| CatBoost | 1.078 |

Linear Regression had the lowest combined validation MAE among the learned
models (`0.980 kWh/m²/day`), so it is the production model. Random Forest was
the best tree-ensemble candidate on validation MAE (`1.110 kWh/m²/day`) and is
retained as a separate model artifact for comparison. The CV score tunes
parameters; it does not select the model family. The test set is not used to
select the model. Random Forest has the lowest combined test MAE in this run,
but selecting it from test results would invalidate the holdout evaluation.

## Test results: combined sites

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Persistence (previous day) | 1.243 | 1.605 | -0.145 |
| Persistence (7 days ago) | 1.808 | 2.267 | -1.284 |
| Linear Regression (selected) | 1.136 | 1.395 | 0.135 |
| Random Forest | 1.080 | 1.332 | 0.211 |
| Gradient Boosting | 1.099 | 1.360 | 0.177 |
| CatBoost | 1.098 | 1.353 | 0.186 |

## Test results by station

| Site | Model | MAE | RMSE | R² |
| --- | --- | ---: | ---: | ---: |
| Castlereagh | Persistence (previous day) | 1.374 | 1.735 | -0.194 |
| Castlereagh | Persistence (7 days ago) | 1.943 | 2.432 | -1.345 |
| Castlereagh | Linear Regression | 1.213 | 1.482 | 0.129 |
| Castlereagh | Random Forest | 1.141 | 1.421 | 0.200 |
| Castlereagh | Gradient Boosting | 1.150 | 1.432 | 0.187 |
| Castlereagh | CatBoost | 1.174 | 1.446 | 0.171 |
| Ridiyagama | Persistence (previous day) | 1.112 | 1.462 | -0.097 |
| Ridiyagama | Persistence (7 days ago) | 1.673 | 2.088 | -1.236 |
| Ridiyagama | Linear Regression | 1.060 | 1.302 | 0.130 |
| Ridiyagama | Random Forest | 1.018 | 1.238 | 0.213 |
| Ridiyagama | Gradient Boosting | 1.048 | 1.285 | 0.153 |
| Ridiyagama | CatBoost | 1.023 | 1.253 | 0.194 |

## Interpretation and limitations

- Each learned model improves on the previous-day baseline by combined-site
  test MAE in this run. The 7-day persistence baseline performs substantially
  worse, with a negative R².
- The selected Linear Regression model has positive but modest test R²; it
  explains only a limited share of test-period variation.
- Random Forest has the lowest combined test MAE, but its validation MAE
  (`1.110`) was higher than Linear Regression's (`0.980`). The
  validation-selected production model therefore remains Linear Regression.
- The two sites differ in error levels; reporting only the combined score
  would hide that difference.
- The dataset covers two stations and a limited time span. Results do not
  establish accuracy for all of Sri Lanka or future climate conditions.
- Daily GHI is not electricity generation. System design and weather variables
  are not modeled.
- The app can create recursive multi-month/year projections, but model
  evaluation covers only one-day-ahead predictions. Those longer projections
  are experimental illustrations, not validated forecasts, and have no
  calibrated uncertainty intervals.

The full per-split metrics, rolling-CV fold scores, and prediction-level values
are in `daily_ghi_model_metrics.csv`, `daily_ghi_rolling_cv_scores.csv`,
`daily_ghi_validation_predictions.csv`, and `daily_ghi_test_predictions.csv`.
