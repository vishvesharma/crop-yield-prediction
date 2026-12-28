# Crop Yield Prediction — INT234 Predictive Analytics, Project 30

| | |
|---|---|
| Course | INT234 — Predictive Analytics (Lovely Professional University) |
| Project | 30 — Crop Yield Prediction |
| Roll number | 6 |
| Problem type | Supervised machine learning — **regression** |
| Target | `Yield` — harvested tonnes per hectare (**t/ha**) |
| Dashboard | Python Streamlit app (`app.py`), runs locally |

The project predicts the crop yield of an Indian state's crop in a season from
crop, state, season, cultivated area, annual rainfall and fertilizer/pesticide
use. It compares Multiple Linear Regression, Random Forest, Gradient Boosting
and XGBoost, and shows which inputs the chosen model relies on most.

The estimate is **conditional on the values you enter**. It is not a guaranteed
harvest forecast and not farming advice. The data are state-level totals, not
individual farms.

Screenshots of the running dashboard (captured from the local app):
[Overview](docs/screenshots/1_overview.png) ·
[Data Analysis](docs/screenshots/2_data_analysis.png) ·
[Model Performance](docs/screenshots/3_model_performance.png) ·
[Predict Yield](docs/screenshots/4_predict_yield.png)

---

## 1. Dataset

**Agricultural Crop Yield in Indian States Dataset** by Akshat Gupta, Kaggle:
https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset
(license **CC BY-SA 4.0**). The file was downloaded from a public Hugging Face
mirror. It has the same size as the Kaggle file (1,620,945 bytes). Full details, units and
cleaning rules are in [`data/README.md`](data/README.md).

- Raw file: 19,689 rows x 10 columns, years 1997-2020, 55 crops, 30 states/UTs, 6 seasons.
- After cleaning: **18,086 rows**, 49 crops, 30 states, 6 seasons.
- Inputs actually used: Crop, State, Season, Annual_Rainfall, Area, Fertilizer, Pesticide.
- **Missing assignment factors:** temperature, humidity and soil are **not in
  the dataset**. They are not used and no values were invented.
- Fertilizer and pesticide in this dataset equal *Area x one national kg/ha
  rate per year*, so they are not crop-specific (see `data/README.md`).

## 2. Workflow

```text
data/raw/crop_yield.csv
   -> clean_data()            (data_utils.py)  trim labels, unit check, invalid labels
   -> engineer_features()     (data_utils.py)  log_area, fertilizer/ha, pesticide/ha
   -> split_by_year()         (train.py)       train 1997-2015, test 2016-2020
   -> Pipeline(ColumnTransformer + model)      preprocessing fitted on training folds only
   -> cross_val_score + GridSearchCV           forward-in-time folds inside 1997-2015
   -> evaluate on 2016-2020, save artifacts    models/, outputs/
   -> app.py (Streamlit) loads the saved pipeline -> same engineer_features() -> prediction
```

## 3. Project structure

```text
Pred_anal_vvs/
├── app.py                  # Streamlit dashboard: 4 pages, charts drawn from saved results, never retrains
├── train.py                # cleaning -> EDA figures -> split -> training/tuning -> evaluation -> artifacts
├── data_utils.py           # shared paths, schema, cleaning rules, feature engineering, prediction helpers
├── smoke_test.py           # 37 reproducibility / inference / dashboard checks
├── requirements.txt        # tested package versions
├── .streamlit/config.toml  # built-in theme (white, muted green), developer toolbar hidden, usage statistics off
├── data/raw/crop_yield.csv            # original file (unmodified)
├── data/processed/cleaned_crop_yield.csv
├── data/README.md                     # attribution, license, dictionary, cleaning, limitations
├── models/best_model.joblib           # fitted preprocessing + Random Forest pipeline (~18.7 MB)
├── models/model_metadata.json         # features, units, categories, ranges, split, versions
├── outputs/metrics.json, model_comparison.csv, predictions.csv, data_quality.json,
│   tuning_results.csv, feature_importance*.csv, error_by_crop.csv
├── outputs/figures/*.png              # 13 static figures (8 EDA + 5 model) for the report
├── docs/PROJECT_REPORT.md, VIVA_PREPARATION.md, LINKEDIN_DRAFT.md, screenshots/
├── INT234_Crop_Yield_Prediction_Project_Report.docx / .pdf   # university-format project report
├── report_assets/                     # charts, diagrams and screenshot crops used in the report
├── report_build/                      # report build scripts (own .venv; not needed to run the app)
├── REPORT_VERIFICATION.md             # page count, checks, placeholders and limitations of the report
├── INT234_Crop_Yield_Prediction_Presentation.pptx / _preview.pdf, PRESENTATION_VIVA_GUIDE.md
└── presentation_assets/, presentation_build/   # deck screenshots, charts and build scripts
```

## 4. Data cleaning

19,689 -> 18,086 rows. Rules (counts from the actual run):

| Rule | Rows removed |
|---|---|
| Duplicates, missing values, area <= 0, failed numeric conversion | 0 (none present) |
| Crops not reported in tonnes (Coconut = nuts; Cotton, Jute, Mesta, Sannhamp = bales) and the aggregate "Oilseeds total" | 1,228 |
| Zero yield / zero production (likely unreported) | 81 |
| Yield more than 2x away from Production / Area | 231 |
| Yield above 10x the crop's training-period median (e.g. maize 989.9 t/ha) | 63 |

## 5. Engineered features (shared by training and the app)

| Feature | Formula | Why |
|---|---|---|
| `log_area` | ln(1 + Area) | Area is extremely skewed (0.8 ha to 50.8 million ha, skewness 24.0); the log has skewness -0.38 |
| `fertilizer_per_hectare` | Fertilizer (kg) / Area (ha) | Puts fertilizer on a per-hectare basis; the raw total is almost a copy of Area (r = 0.97) |
| `pesticide_per_hectare` | Pesticide (kg) / Area (ha) | Same reason (r = 0.98 with Area) |

Example (Rice, Andhra Pradesh, Kharif, 2015 record): Area = 1,398,884 ha,
Fertilizer = 220,897,772.4 kg, Pesticide = 461,631.72 kg ->
`log_area` = 14.1512, `fertilizer_per_hectare` = 157.91 kg/ha,
`pesticide_per_hectare` = 0.33 kg/ha.

Final model inputs (7): `Crop`, `Season`, `State` (one-hot) and
`Annual_Rainfall`, `log_area`, `fertilizer_per_hectare`, `pesticide_per_hectare`.
`Production` is never an input (target leakage). `Crop_Year` is used only for the split.

## 6. Evaluation strategy and leakage prevention

- **Time-based split:** train on 1997-2015 (14,122 rows), test on 2016-2020
  (3,964 rows, 21.9%). All rows of a year stay on one side. A random split
  would mix future years into training and look more optimistic.
- **Validation:** `TimeSeriesSplit(3)` over the training years: 1997-2003 -> 2004-2007,
  1997-2007 -> 2008-2011, 1997-2011 -> 2012-2015.
- Imputers, one-hot encoder and scaler are inside a `Pipeline`, so they are fitted
  on the training part of each fold only.
- **Tuning:** `GridSearchCV` (8 combinations x 3 folds, scoring
  `neg_root_mean_squared_error`) for the two best ensembles from the baseline CV
  (Random Forest and XGBoost). Gradient Boosting and Linear Regression keep their
  baseline settings.
- **Selection rule:** lowest mean validation RMSE. The test set was used only once, for the final report.
- Automatic checks in `train.py`/`smoke_test.py`: no Production/Yield in inputs,
  training and test years do not overlap, every CV fold validates on later years.

## 7. Results (held-out test years 2016-2020, 3,964 rows)

Units: MAE and RMSE in t/ha, MSE in (t/ha)², R² has no unit. Validation RMSE is
the mean over the CV folds inside 1997-2015; Train RMSE uses all training rows;
every Test column uses the same 3,964 held-out rows.

| Model | Tuning | Validation RMSE | Train RMSE | Test MAE | Test MSE | Test RMSE | Test R² | Test MAPE* |
|---|---|---|---|---|---|---|---|---|
| Median baseline (reference) | - | 12.190 | 12.135 | 3.884 | 160.397 | 12.665 | -0.087 | 69.8% |
| Multiple Linear Regression | baseline | 6.349 | 6.230 | 2.818 | 42.307 | 6.504 | 0.713 | 178.1% |
| **Random Forest (selected)** | GridSearchCV | **3.104** | 1.269 | 1.026 | 16.012 | 4.002 | 0.892 | 25.9% |
| Gradient Boosting | baseline | 3.791 | 3.059 | 1.629 | 21.082 | 4.591 | 0.857 | 76.0% |
| XGBoost | GridSearchCV | 3.109 | 0.595 | 1.054 | 14.730 | 3.838 | 0.900 | 38.8% |

\*MAPE uses only test rows with actual yield >= 0.1 t/ha (3,952 used, 12 excluded),
because percentage errors explode near zero. MAE/MSE/RMSE/R² are the main metrics.

**Selected model: Random Forest** (`n_estimators=100, max_depth=None,
max_features=1.0, min_samples_leaf=2`). It had the lowest mean validation RMSE
(3.104 t/ha). XGBoost was almost tied (3.109) and happened to be slightly better
on the test years (RMSE 3.838 vs 4.002). The rule was fixed in advance, so the
validation-based choice was kept. Both ensembles clearly beat Linear Regression
and the baseline.

Training RMSE (1.27) is lower than validation (3.10) and test (4.00) RMSE. This
shows some variance/overfitting, and later years are harder because yields
rose over time (e.g. median rice yield 2.46 t/ha in 2015 vs 2.65 in 2019).

## 8. Explainability (actual run)

Random Forest `feature_importances_`, with one-hot columns summed per input:
**Crop 0.694**, State 0.151, log_area 0.111, Annual_Rainfall 0.026,
fertilizer_per_hectare 0.011, pesticide_per_hectare 0.006, Season 0.002.
The single largest encoded feature is `Crop = Sugarcane` (0.573), because
sugarcane yields (~50-65 t/ha) are far above other crops. Importance shows what
the model relies on, not what causes yield. The fertilizer/pesticide rates are
national yearly values, so their importance mostly reflects the time period.

## 9. Dashboard guide

The dashboard is deliberately mostly charts. Its explanations live here instead.
It has four pages, chosen from the menu at the top. Every chart is drawn by
Matplotlib/Seaborn from the files `train.py` saved, so all numbers match the
trained models. The app never retrains.

| Page | What it shows |
|---|---|
| **Overview** | KPIs (records, crops, states, selected model's test R²). Crop / state / season filters. Four charts: median yield by crop (selected crops in dark green), median yield by year, rainfall vs yield, and test R² of the four models (selected model in dark green). With no crop chosen, the trend and rainfall charts pool all crops. |
| **Data Analysis** | Filters (crops, states, seasons, years). Eight charts: yield histogram, yield by season (boxplot), median yield by state, yearly trend, fertilizer per hectare vs yield, area vs yield, correlation heatmap, rows removed by each cleaning rule. The full cleaned dataset is in an expander. |
| **Model Performance** | RMSE and R² charts for the four required models, a compact metrics table (selected row shaded green), feature importance (per input and top encoded columns). A model switcher shows actual vs predicted, residuals, residual distribution and test RMSE by crop for any model. Hyperparameters, tuning results and the split are in an expander. CSV downloads. |
| **Predict Yield** | Left: crop, state, season, rainfall, area, total fertilizer, total pesticide and a **Predict Yield** button. Right: predicted yield in large type, the model used, the recorded median for that crop/state/season, the model's test RMSE for that crop, and a chart of the prediction against recorded yields. |

**How to read the charts**
- **Log scales:** a log axis is used automatically when values span more than 100x
  (e.g. sugarcane ~53 t/ha vs cardamom ~0.08 t/ha). Otherwise small crops would be invisible.
- **Pooling:** with no crop selected, all crops are pooled, which mixes very
  different yield levels. Single-crop or few-crop views are more meaningful.
- **2020 in trend lines:** 2020 has only 37 rows, all from Uttarakhand, so yearly
  trend lines stop at 2019 (they only use years with at least 5 states).
- **Fertilizer per hectare** forms vertical stripes, because the dataset uses one
  national kg/ha value per year. For the charts, both per-hectare rates are
  rounded to 2 decimals (the precision of that national value). Fertilizer ÷ area
  otherwise leaves tiny floating-point noise, which would show as fake
  correlations inside a single year. Model inputs are not rounded.
- **The r values** in scatter legends are Pearson correlations computed on every
  matching record. They are left out when an input is constant (e.g. one
  year's fertilizer rate). They show association only, not causation. At most
  1,500 points per crop are drawn, so the charts stay readable.
- **Feature importance** shows how much the fitted Random Forest relied on each
  input to reduce error. It does not prove an agronomic effect.
- **Model selection:** the selected model has the lowest validation RMSE (diamonds
  on the RMSE chart). Test results were not used to choose it.
- **Log axes on Model Performance:** a log axis cannot show predictions ≤ 0.
  Those points are left out, and the chart states how many (820 for Multiple
  Linear Regression, 28 for XGBoost, 10 for Gradient Boosting, 0 for Random
  Forest). Switch "Log scale" off to see every prediction unchanged.
- **Predict Yield:** the form is pre-filled with the latest real training record
  for the chosen crop/state/season, and the prediction for those values is shown
  immediately. After editing values, press Predict Yield. Choosing another
  crop/state/season resets every input to that combination's record. The
  recorded median and the yearly chart are shown only when the combination has
  at least 5 recorded years. Otherwise the chart compares the prediction with
  the crop's records from all states. The "test RMSE for this crop" is the
  model's root mean squared error for that crop in 2016-2020. It is not a
  confidence interval. Warnings appear for values outside the training range.
  Area = 0, negative amounts or values too extreme for the model are rejected
  with a message.

## 10. Run locally

Tested with Python 3.13.5 on macOS. From the project folder:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# macOS only, once: XGBoost needs the OpenMP runtime
brew install libomp
python train.py          # ~1 minute; recreates models/ and outputs/
python smoke_test.py     # expect "All checks passed."
python -m streamlit run app.py
```

```bat
:: Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
python smoke_test.py
python -m streamlit run app.py
```

Open http://localhost:8501. If port 8501 is busy, run
`python -m streamlit run app.py --server.port 8503` and open
http://localhost:8503. The app needs no API keys, database or internet
connection once the files are present. If artifacts are missing it shows a
message asking you to run `python train.py`. The first time, Streamlit may ask
for an email in the terminal; just press Enter. `smoke_test.py` may print
harmless "missing ScriptRunContext" warnings. Start the dashboard fresh just
before a demo: if a long-running dashboard ever shows a dark page with a
"Deploy" button, it has lost the theme from `.streamlit/config.toml`; press
Ctrl+C and start it again from the project folder.

**Verified example prediction** (Predict Yield page defaults for Rice / Andhra
Pradesh / Kharif, taken from the 2015 record): area 1,398,884 ha, rainfall
940.7 mm, fertilizer 220,897,772.4 kg, pesticide 461,631.72 kg -> **3.06 t/ha**
(exact 3.0588). The recorded median for this combination is 2.72 t/ha over 23
recorded years (1997-2019), and the selected model's test RMSE for rice is 0.42 t/ha.
Held-out example from `outputs/predictions.csv`: Rice / Punjab / Kharif 2018,
actual 4.012 t/ha, Random Forest 3.837 t/ha.

## 11. Limitations

- No temperature, humidity, soil, irrigation or seed data in the dataset.
- Fertilizer/pesticide are national yearly averages, not measured per crop or state.
- State-level aggregates only; predictions do not describe individual farms.
- Tree models cannot extrapolate rising yield trends beyond the training years.
- Pooled RMSE is dominated by high-yield crops (banana, sugarcane, onion). See
  `outputs/error_by_crop.csv`.
- Annual rainfall and input totals are known only during or after the season,
  so this is a conditional estimate, not an advance forecast. No confidence interval is given.

## 12. Future deployment (not done yet — only when instructed)

1. Re-check the CC BY-SA 4.0 attribution and repository contents (no `.venv`).
2. Push to a GitHub repository you approve.
3. Make sure `app.py`, `data_utils.py`, `requirements.txt`, `.streamlit/config.toml`,
   `data/processed/`, `models/` and `outputs/` are in the repository (model file ~18.7 MB).
4. On Streamlit Community Cloud, connect the repository and choose `app.py`.
5. Open the deployed app and test a real prediction.
6. If the cloud Python/package versions differ, pin compatible versions or retrain there.

## 13. Attribution and academic integrity

- Data: Akshat Gupta, *Agricultural Crop Yield in Indian States Dataset*, Kaggle,
  CC BY-SA 4.0. The cleaned CSV is an adapted version under the same license.
- Libraries: pandas, NumPy, scikit-learn, XGBoost, Matplotlib, seaborn, Streamlit, joblib.
- No Kaggle notebook or other project code was copied.
- **AI assistance:** an AI coding assistant (GitHub Copilot) was used to write the
  code, create the charts and draft the documentation, presentation and report.
  Declare this as required by LPU / INT234 rules, and use
  `docs/VIVA_PREPARATION.md` to check that you understand every step.
