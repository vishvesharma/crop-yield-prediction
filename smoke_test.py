"""Small reproducibility and inference checks. Run after train.py:

    python smoke_test.py

Prints PASS/FAIL for each check and exits with code 1 if anything fails.
"""

import json
import math
import sys

import joblib
import numpy as np
import pandas as pd

import data_utils as du

failures = []


def check(name, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not condition:
        failures.append(name)


def main():
    # 1. Required artifacts exist.
    required = [du.RAW_DATA_PATH, du.PROCESSED_DATA_PATH, du.MODEL_PATH, du.METADATA_PATH,
                du.OUTPUTS_DIR / "metrics.json", du.OUTPUTS_DIR / "model_comparison.csv",
                du.OUTPUTS_DIR / "predictions.csv", du.OUTPUTS_DIR / "data_quality.json"]
    figures = sorted(du.FIGURES_DIR.glob("*.png"))
    required += [du.FIGURES_DIR / name for name in [
        "yield_distribution.png", "median_yield_by_crop.png", "yield_trend_by_year.png",
        "rainfall_vs_yield.png", "fertilizer_vs_yield.png", "correlation_heatmap.png",
        "yield_by_season.png", "cleaning_summary.png", "model_comparison.png",
        "r2_comparison.png", "actual_vs_predicted.png", "residuals.png",
        "feature_importance.png"]]
    missing = [str(p.relative_to(du.PROJECT_ROOT)) for p in required if not p.exists()]
    check("required artifacts and all 13 figures exist", not missing, ", ".join(missing)
          or f"{len(figures)} figures found")
    if missing:
        print("Run `python train.py` first.")
        sys.exit(1)

    metadata = json.loads(du.METADATA_PATH.read_text())
    metrics = json.loads((du.OUTPUTS_DIR / "metrics.json").read_text())
    predictions = pd.read_csv(du.OUTPUTS_DIR / "predictions.csv")
    comparison = pd.read_csv(du.OUTPUTS_DIR / "model_comparison.csv")
    model = joblib.load(du.MODEL_PATH)

    # 2. Schema and leakage.
    features = metadata["model_features"]
    check("model features match data_utils", features == du.MODEL_FEATURES)
    check("no leakage column (Production/Yield) in model inputs",
          not set(du.LEAKAGE_COLUMNS) & set(features))
    fitted_columns = list(model.named_steps["prep"].feature_names_in_)
    check("fitted pipeline expects exactly the declared features", fitted_columns == features)
    check("all four required models in comparison",
          {"Multiple Linear Regression", "Random Forest", "Gradient Boosting",
           "XGBoost"} <= set(comparison["model"]))
    check("selected model is recorded consistently",
          metadata["selected_model"] == metrics["selected_model"]
          == comparison.loc[comparison["selected"], "model"].item())

    # 3. Inference on a known held-out record, built WITHOUT target or production.
    record = predictions.iloc[0]
    user_input = {col: record[col] for col in du.RAW_INPUT_COLUMNS}
    check("example input contains no target/production",
          not set(du.LEAKAGE_COLUMNS) & set(user_input))
    value = du.predict_yield(model, user_input)
    check("prediction is a finite number", math.isfinite(value), f"{value:.4f} {du.TARGET_UNIT}")
    check("prediction matches saved predictions.csv",
          abs(value - record["pred_selected"]) < 1e-6,
          f"saved {record['pred_selected']:.4f}")

    # 4. Prediction table is consistent with the metrics.
    check("predictions.csv row count equals test rows",
          len(predictions) == metrics["split"]["test_rows"],
          f"{len(predictions)} rows")
    needed = {"row_id", "Crop_Year", "State", "Season", "Crop", "actual_yield",
              "pred_multiple_linear_regression", "pred_random_forest",
              "pred_gradient_boosting", "pred_xgboost", "pred_selected",
              "selected_abs_error", "selected_residual", "yield_unit"}
    check("predictions.csv has required columns", needed <= set(predictions.columns),
          ", ".join(sorted(needed - set(predictions.columns))))
    check("prediction columns contain only finite numbers",
          np.isfinite(predictions.filter(like="pred_").to_numpy()).all())
    rmse = float(np.sqrt(np.mean(predictions["selected_residual"] ** 2)))
    saved_rmse = metrics["models"][metrics["selected_model"]]["test_RMSE"]
    check("RMSE recomputed from predictions.csv equals metrics.json",
          abs(rmse - saved_rmse) < 1e-9, f"{rmse:.4f} {du.TARGET_UNIT}")
    check("test years come after training years",
          predictions["Crop_Year"].min() >= du.TEST_START_YEAR)

    # 5. Invalid and unusual inputs are handled.
    for label, change in [("area = 0", {"Area": 0}), ("negative fertilizer", {"Fertilizer": -5}),
                          ("text rainfall", {"Annual_Rainfall": "abc"})]:
        try:
            du.predict_yield(model, {**user_input, **change})
            check(f"invalid input rejected: {label}", False)
        except ValueError as error:
            check(f"invalid input rejected: {label}", True, str(error))
    unknown = {**user_input, "Crop": "Dragon fruit"}
    unknown_value = du.predict_yield(model, unknown)
    warnings = du.input_warnings(unknown, metadata)
    check("unknown crop gives a finite value and a warning",
          math.isfinite(unknown_value) and any("not seen in training" in w for w in warnings))
    out_of_range = {**user_input, "Annual_Rainfall": 50_000}
    check("out-of-range rainfall triggers a warning",
          any("outside the training range" in w for w in du.input_warnings(out_of_range, metadata)))

    # 6. Dashboard runs headlessly (Streamlit's built-in test runner).
    from streamlit.testing.v1 import AppTest

    app_file = str(du.PROJECT_ROOT / "app.py")
    app = AppTest.from_file(app_file, default_timeout=120)
    app.run()
    kpis = {m.label: m.value for m in app.metric}
    check("app opens on Overview with the four KPIs", not app.exception and len(kpis) == 4
          and kpis.get("Records") == f"{metrics['split']['train_rows'] + metrics['split']['test_rows']:,}",
          str(kpis))

    def page(function_name):
        """Run one dashboard page on its own (pages are functions in app.py)."""
        script = (f"import sys\nsys.path.insert(0, {str(du.PROJECT_ROOT)!r})\n"
                  f"import app\napp.{function_name}()")
        return AppTest.from_string(script, default_timeout=120)

    expected_charts = {"overview_page": 4, "data_analysis_page": 8,
                       "model_performance_page": 8, "predict_page": 1}
    pages = {}
    for name, n_charts in expected_charts.items():
        pages[name] = page(name)
        pages[name].run()
        charts = len(pages[name].get("image"))
        check(f"page {name} renders {n_charts} charts",
              not pages[name].exception and not pages[name].error and charts == n_charts,
              f"{charts} charts")

    overview = pages["overview_page"]
    overview.multiselect(key="ov_crops").set_value([]).run()
    overview.multiselect(key="ov_states").set_value(["Goa"]).run()
    check("overview handles empty crop filter and a state filter", not overview.exception)

    analysis = pages["data_analysis_page"]
    analysis.multiselect(key="da_crops").set_value([]).run()  # all 49 crops pooled
    check("data analysis draws all 8 charts with every crop pooled",
          not analysis.exception and len(analysis.get("image")) == 8)
    analysis.multiselect(key="da_crops").set_value(["Wheat"]).run()
    analysis.multiselect(key="da_seasons").set_value(["Autumn"]).run()  # no such records
    check("data analysis shows a message instead of empty charts",
          not analysis.exception and len(analysis.info) == 1)

    performance = pages["model_performance_page"]
    for model_name in ["Multiple Linear Regression", "XGBoost", "Gradient Boosting"]:
        performance.segmented_control(key="mp_model").set_value(model_name).run()
        check(f"model switcher shows {model_name}",
              not performance.exception and len(performance.get("image")) == 8)
    performance.toggle(key="mp_log").set_value(False).run()
    check("log-scale toggle works", not performance.exception)

    predict = pages["predict_page"]
    shown = [t.value for t in predict.title]
    check("prediction panel shows the saved model's value",
          not predict.exception and shown == [f"{value_for_defaults(model, 'Rice'):.2f} "
                                              f"{du.TARGET_UNIT}"], str(shown))
    predict.number_input[0].set_value(640.7)  # edit rainfall for Rice/Andhra Pradesh/Kharif
    predict.button[0].click().run()  # the form's "Predict Yield" submit button
    check("Predict Yield button reruns without errors", not predict.exception)
    predict.selectbox[2].set_value("Rabi").run()  # a scenario with the same default rainfall
    expected = value_for_defaults(model, "Rice", "Andhra Pradesh", "Rabi")
    shown = [t.value for t in predict.title]
    check("switching scenario resets every input to that scenario's record",
          shown == [f"{expected:.2f} {du.TARGET_UNIT}"], str(shown))
    predict.number_input[1].set_value(1e-31)  # area so small that kg/ha overflows
    predict.button[0].click().run()
    check("extreme area shows an error instead of crashing",
          not predict.exception and len(predict.error) == 1)

    real_model_path, real_outputs_dir = du.MODEL_PATH, du.OUTPUTS_DIR
    for label, attr, fake in [("model", "MODEL_PATH", du.MODELS_DIR / "does_not_exist.joblib"),
                              ("output", "OUTPUTS_DIR", du.PROJECT_ROOT / "no_outputs_here")]:
        setattr(du, attr, fake)  # simulate a missing artifact
        try:
            missing_app = AppTest.from_file(app_file, default_timeout=120)
            missing_app.run()
            check(f"app shows a friendly message when {label} files are missing",
                  not missing_app.exception and len(missing_app.error) > 0
                  and any("train.py" in c.value for c in missing_app.code))
        finally:
            du.MODEL_PATH, du.OUTPUTS_DIR = real_model_path, real_outputs_dir

    print(f"\n{'All checks passed.' if not failures else f'{len(failures)} check(s) failed.'}")
    sys.exit(1 if failures else 0)


def value_for_defaults(model, crop, state=None, season=None):
    """Prediction for the Predict page's pre-filled record: the latest training record
    of the crop/state/season (first state and season alphabetically when not given)."""
    clean = pd.read_csv(du.PROCESSED_DATA_PATH)
    train = clean[(clean["Crop_Year"] < du.TEST_START_YEAR) & (clean["Crop"] == crop)]
    state = state or sorted(train["State"].unique())[0]
    season = season or sorted(train.loc[train["State"] == state, "Season"].unique())[0]
    latest = train[(train["State"] == state) & (train["Season"] == season)] \
        .sort_values("Crop_Year").iloc[-1]
    return max(du.predict_yield(model, {c: latest[c] for c in du.RAW_INPUT_COLUMNS}), 0.0)


if __name__ == "__main__":
    main()
