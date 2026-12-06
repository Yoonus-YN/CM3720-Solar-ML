# Presentation outline and viva preparation

## Suggested five-minute presentation

### Slide 1 — Problem and objective (30 seconds)

- Predict next-day daily GHI for Castlereagh and Ridiyagama.
- Target: `kWh/m²/day`; task: regression.
- State clearly that GHI is not electricity generation.

### Slide 2 — Dataset and preparation (45 seconds)

- Identify the World Bank / ENERGYDATA.INFO source and CC BY 4.0 attribution.
- Explain the one-minute observations, repaired Ridiyagama CSV, duplicate
  handling, negative-value clipping, and 95% daily-coverage rule.
- Show the data-card period and counts.

### Slide 3 — EDA and site differences (60 seconds)

- Insert charts from the completed `notebooks/solar_ghi_eda.ipynb`.
- Discuss the daily time series, monthly means, distributions, and missing
  dates.
- Describe the strong positive module-temperature and negative relative-
  humidity associations with daily GHI as descriptive, not causal.

### Slide 4 — Features and validation design (60 seconds)

- Explain lag, rolling-mean, station, and seasonal features.
- Show the chronological 70/15/15 split.
- Explain the three expanding-window tuning folds inside the training period,
  that both stations remain grouped on each target date, and that the separate
  validation period selects the model family while test dates remain held out.

### Slide 5 — Models and results (75 seconds)

- Compare previous-day and 7-day persistence with Linear Regression, Random
  Forest, Gradient Boosting, and CatBoost.
- Show MAE, RMSE, and R² for the validation-selected model and the alternatives.
- Explain that the model is selected on validation MAE, not by searching for
  the best test result.

### Slide 6 — App, limitations, and conclusion (50 seconds)

- Demonstrate station/date selection, next-day prediction, history charts, and
  model metrics in Streamlit.
- State limitations: two sites, limited duration, coverage filtering, and no
  conversion from GHI to power output. Weather was explored but is not used as
  a model input.
- Give one justified next step, such as collecting a longer ground-measurement
  record and evaluating operational weather forecasts as additional features.

## Questions to practise for the viva

1. **What is GHI?**\
   Global horizontal irradiance is solar radiation received on a horizontal
   surface. This project integrates minute GHI samples to estimate daily
   irradiation in `kWh/m²/day`.

2. **Why is this regression?**\
   The target is a continuous numerical quantity, not a category.

3. **Why use a chronological split?**\
   A forecast must be evaluated on later dates than those used for training;
   random splitting could let future periods influence training.

4. **How did you avoid leakage?**\
   The features use only the preceding 30 valid daily readings and known
   calendar information. A test ensures future GHI values do not change
   forecast features.

5. **What does MAE mean here?**\
   It is the average absolute forecast error in `kWh/m²/day`; smaller values
   indicate closer predictions.

6. **Why report RMSE and R² too?**\
   RMSE penalizes larger errors more strongly; R² describes variance explained
   relative to a constant-mean prediction and can be negative.

7. **Why include persistence baselines?**\
   Previous-day and 7-day persistence check whether a learned model improves
   on simple forecasts using only recent history. In this test period,
   previous-day persistence had combined MAE 1.243, while the 7-day baseline
   was worse at 1.808 `kWh/m²/day`.

8. **Why can the two stations perform differently?**\
   Their weather, location, measurement coverage, and time ranges differ; the
   per-site metrics expose those differences.

9. **Does a high GHI prediction mean high electricity production?**\
   No. PV output also depends on panel orientation, efficiency, temperature,
   shading, inverter losses, and system design.

10. **What are the limitations?**\
    Two stations and approximately two years of observations limit geographic
    and long-term generalization. Days below the coverage threshold are
    excluded.

11. **How were parameters and the final model selected?**\
    Candidate hyperparameters were compared by mean MAE over three
    expanding-window folds inside the training period. The learned model family
    with the lowest combined-site MAE on the separate chronological validation
    period was selected. The test period is reserved for final evaluation.

12. **What is the next improvement?**\
    Extend the ground-measurement history and evaluate whether operational
    weather forecasts improve performance, using chronological validation and
    keeping the test set untouched.
