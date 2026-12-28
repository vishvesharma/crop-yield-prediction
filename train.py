"""Offline training pipeline for the INT234 Crop Yield Prediction project.

Run once with ``python train.py``. It:
1. loads and cleans the raw CSV,
2. engineers three features,
3. makes EDA figures from the training years,
4. splits the data by year (train 1997-2015, test 2016-2020),
5. compares Linear Regression, Random Forest, Gradient Boosting and XGBoost with
   forward-in-time cross-validation and GridSearchCV,
6. evaluates every model on the same held-out test rows,
7. saves the selected fitted pipeline, metadata, metrics, predictions and figures.

The Streamlit app only loads these saved artifacts; it never retrains.
"""

import json
import platform
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")  # draw figures to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

import data_utils as du

RANDOM_STATE = 42
N_CV_FOLDS = 3
N_JOBS = 4  # threads per model; GridSearchCV runs folds one after another (no over-subscription)
SCORING = "neg_root_mean_squared_error"

BASELINE_NAME = "Median baseline"
REQUIRED_MODELS = ["Multiple Linear Regression", "Random Forest",
                   "Gradient Boosting", "XGBoost"]
ENSEMBLE_MODELS = ["Random Forest", "Gradient Boosting", "XGBoost"]
N_MODELS_TO_TUNE = 2  # tune only the best two ensembles from the baseline CV

GREEN, LIGHT_GREEN, BROWN, GREY = "#4a7c59", "#a3c4a8", "#8c6d46", "#7f7f7f"
MODEL_COLORS = {BASELINE_NAME: GREY, "Multiple Linear Regression": BROWN,
                "Random Forest": GREEN, "Gradient Boosting": "#6b9e78", "XGBoost": "#2f5d3a"}
FOCUS_CROPS = ["Rice", "Wheat", "Maize"]  # comparable cereals for single-crop charts

NUMERIC_LABELS = {
    "Annual_Rainfall": "Annual rainfall (mm)",
    "log_area": "log(1 + area in ha)",
    "fertilizer_per_hectare": "Fertilizer per hectare (kg/ha)",
    "pesticide_per_hectare": "Pesticide per hectare (kg/ha)",
}


# ---------------------------------------------------------------------------
# Split and validation folds
# ---------------------------------------------------------------------------
def split_by_year(df):
    """Hold out the latest crop years (>= TEST_START_YEAR) as the test set."""
    train = df[df["Crop_Year"] < du.TEST_START_YEAR].reset_index(drop=True)
    test = df[df["Crop_Year"] >= du.TEST_START_YEAR].reset_index(drop=True)
    return train, test


def make_year_folds(train_df, n_splits=N_CV_FOLDS):
    """Forward-in-time CV folds: always train on earlier years, validate on later ones.

    TimeSeriesSplit is applied to the sorted list of unique years, and each
    year group is then mapped back to the row positions of that year.
    """
    years = np.sort(train_df["Crop_Year"].unique())
    folds, fold_info = [], []
    for train_pos, val_pos in TimeSeriesSplit(n_splits=n_splits).split(years):
        fit_years, val_years = years[train_pos], years[val_pos]
        fit_rows = np.where(train_df["Crop_Year"].isin(fit_years))[0]
        val_rows = np.where(train_df["Crop_Year"].isin(val_years))[0]
        folds.append((fit_rows, val_rows))
        fold_info.append({
            "fit_years": f"{fit_years.min()}-{fit_years.max()}",
            "validation_years": f"{val_years.min()}-{val_years.max()}",
            "fit_rows": int(len(fit_rows)), "validation_rows": int(len(val_rows)),
        })
    return folds, fold_info


# ---------------------------------------------------------------------------
# Preprocessing and models
# ---------------------------------------------------------------------------
def build_preprocessor(scale_numeric):
    """One-hot encode categories; impute (and optionally scale) numeric columns.

    It is placed inside each model Pipeline, so during cross-validation it is
    re-fitted on the training part of every fold only.
    """
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", categorical, du.CATEGORICAL_FEATURES),
        ("num", Pipeline(numeric_steps), du.NUMERIC_FEATURES),
    ])


def build_models():
    """Baseline configuration and small tuning grid for every model.

    Each grid contains the baseline values, so tuning can never be worse than
    the baseline on the same validation folds.
    """
    def pipe(estimator, scale=False):
        return Pipeline([("prep", build_preprocessor(scale)), ("model", estimator)])

    return {
        BASELINE_NAME: {"pipeline": pipe(DummyRegressor(strategy="median")), "grid": None},
        "Multiple Linear Regression": {
            "pipeline": pipe(LinearRegression(), scale=True), "grid": None},
        "Random Forest": {
            "pipeline": pipe(RandomForestRegressor(
                n_estimators=100, max_features=0.5, min_samples_leaf=2,
                random_state=RANDOM_STATE, n_jobs=N_JOBS)),
            "grid": {"model__n_estimators": [100, 200],
                     "model__max_depth": [12, None],
                     "model__max_features": [0.5, 1.0]}},
        "Gradient Boosting": {
            "pipeline": pipe(GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.1, max_depth=3,
                random_state=RANDOM_STATE)),
            "grid": {"model__n_estimators": [150, 300],
                     "model__learning_rate": [0.05, 0.1],
                     "model__max_depth": [3, 5]}},
        "XGBoost": {
            "pipeline": pipe(XGBRegressor(
                objective="reg:squarederror", n_estimators=150, learning_rate=0.1,
                max_depth=4, tree_method="hist", random_state=RANDOM_STATE,
                n_jobs=N_JOBS)),
            "grid": {"model__n_estimators": [150, 300],
                     "model__learning_rate": [0.1, 0.2],
                     "model__max_depth": [4, 6]}},
    }


def model_params(pipeline):
    """The key hyperparameters of the estimator inside a pipeline (for reporting)."""
    keys = ["n_estimators", "max_depth", "max_features", "min_samples_leaf",
            "learning_rate", "strategy"]
    params = pipeline.named_steps["model"].get_params()
    return {k: params[k] for k in keys if k in params}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def evaluate_model(y_true, y_pred):
    """MAE, MSE, RMSE, R-squared and MAPE (only where actual >= MAPE_MIN_ACTUAL)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    mask = y_true >= du.MAPE_MIN_ACTUAL
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_percent": mape,
        "MAPE_rows_used": int(mask.sum()),
        "MAPE_rows_excluded": int((~mask).sum()),
    }


# ---------------------------------------------------------------------------
# Training and tuning
# ---------------------------------------------------------------------------
def train_models(train_df, folds):
    """Baseline CV for all models, GridSearchCV for the best two ensembles,
    then refit every model on all training years."""
    X, y = train_df[du.MODEL_FEATURES], train_df[du.TARGET]
    models = build_models()
    results = {}

    print("\nStep 1 - baseline configurations, forward-in-time CV RMSE:")
    for name, spec in models.items():
        scores = -cross_val_score(spec["pipeline"], X, y, cv=folds, scoring=SCORING)
        results[name] = {"baseline_cv_rmse_folds": scores.tolist(),
                         "baseline_cv_rmse_mean": float(scores.mean())}
        print(f"  {name:<28} folds={np.round(scores, 3)}  mean={scores.mean():.3f}")

    ranked = sorted(ENSEMBLE_MODELS, key=lambda m: results[m]["baseline_cv_rmse_mean"])
    to_tune = ranked[:N_MODELS_TO_TUNE]
    print(f"\nStep 2 - GridSearchCV for the best {N_MODELS_TO_TUNE} ensembles: {to_tune}")

    tuning_tables = []
    for name, spec in models.items():
        start = time.perf_counter()
        if name in to_tune:
            search = GridSearchCV(spec["pipeline"], spec["grid"], cv=folds,
                                  scoring=SCORING, n_jobs=1, refit=True)
            search.fit(X, y)
            fitted = search.best_estimator_  # already refitted on all training years
            best = search.best_index_
            cv_mean = -search.cv_results_["mean_test_score"][best]
            cv_std = search.cv_results_["std_test_score"][best]
            table = pd.DataFrame(search.cv_results_["params"])
            table.columns = [c.replace("model__", "") for c in table.columns]
            table.insert(0, "model", name)
            table["mean_cv_rmse"] = -search.cv_results_["mean_test_score"]
            table["std_cv_rmse"] = search.cv_results_["std_test_score"]
            table["rank"] = search.cv_results_["rank_test_score"]
            tuning_tables.append(table)
            print(f"  {name}: best {search.best_params_}  CV RMSE={cv_mean:.3f}")
        else:
            fitted = spec["pipeline"].fit(X, y)
            folds_rmse = results[name]["baseline_cv_rmse_folds"]
            cv_mean, cv_std = np.mean(folds_rmse), np.std(folds_rmse)
        results[name].update({
            "pipeline": fitted,
            "tuned": name in to_tune,
            "cv_rmse_mean": float(cv_mean),
            "cv_rmse_std": float(cv_std),
            "params": model_params(fitted),
            # For tuned models this includes the whole grid search.
            "train_time_seconds": round(time.perf_counter() - start, 2),
        })
    tuning = pd.concat(tuning_tables, ignore_index=True) if tuning_tables else pd.DataFrame()
    return results, to_tune, tuning


def select_model(results):
    """Pick the required model with the lowest mean validation RMSE (never test RMSE)."""
    return min(REQUIRED_MODELS, key=lambda m: results[m]["cv_rmse_mean"])


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
def encoded_feature_labels(pipeline):
    """Readable names for the columns produced by the preprocessor."""
    encoder = pipeline.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    labels, groups = [], []
    for col, categories in zip(du.CATEGORICAL_FEATURES, encoder.categories_):
        labels += [f"{col} = {c}" for c in categories]
        groups += [col] * len(categories)
    labels += [NUMERIC_LABELS[c] for c in du.NUMERIC_FEATURES]
    groups += list(du.NUMERIC_FEATURES)
    return labels, groups


def compute_feature_importance(pipeline, train_df):
    """Tree models: impurity-based feature_importances_.
    Linear model: permutation importance on the training rows (fallback)."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        labels, groups = encoded_feature_labels(pipeline)
        encoded = pd.DataFrame({"feature": labels, "input": groups,
                                "importance": model.feature_importances_})
        method = "feature_importances_ of the fitted tree ensemble"
    else:
        result = permutation_importance(pipeline, train_df[du.MODEL_FEATURES],
                                        train_df[du.TARGET], n_repeats=5,
                                        random_state=RANDOM_STATE, scoring=SCORING)
        encoded = pd.DataFrame({"feature": du.MODEL_FEATURES, "input": du.MODEL_FEATURES,
                                "importance": result.importances_mean})
        method = "permutation importance on training rows"
    encoded = encoded.sort_values("importance", ascending=False).reset_index(drop=True)
    # One-hot columns of the same input are summed so each original input gets one score.
    grouped = (encoded.groupby("input", as_index=False)["importance"].sum()
               .sort_values("importance", ascending=False).reset_index(drop=True))
    return encoded, grouped, method


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(du.FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def make_eda_figures(train_df, full_df, report):
    """EDA charts. All use training years only, except the yearly trend chart,
    which shows every year with the held-out test period shaded."""
    unit = du.TARGET_UNIT
    years = f"{train_df['Crop_Year'].min()}-{train_df['Crop_Year'].max()}"
    focus = train_df[train_df["Crop"].isin(FOCUS_CROPS)]

    # 1. Target distribution.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(train_df[du.TARGET], bins=60, color=GREEN)
    axes[0].set(title=f"Yield distribution (training years {years})",
                xlabel=f"Yield ({unit})", ylabel="Number of records")
    axes[1].hist(np.log10(train_df[du.TARGET]), bins=60, color=LIGHT_GREEN, edgecolor=GREEN)
    axes[1].set(title="Same data on a log10 scale",
                xlabel=f"log10(Yield in {unit})", ylabel="Number of records")
    save_figure(fig, "yield_distribution.png")

    # 2. Median yield of the 15 most frequently recorded crops.
    top = train_df["Crop"].value_counts().head(15).index
    med = (train_df[train_df["Crop"].isin(top)].groupby("Crop")[du.TARGET]
           .median().sort_values())
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(med.index, med.values, color=GREEN)
    ax.set_xscale("log")
    ax.set(title=f"Median yield of the 15 most recorded crops ({years})",
           xlabel=f"Median state-level yield ({unit}, log scale)", ylabel="")
    save_figure(fig, "median_yield_by_crop.png")

    # 3. Yearly trend for three cereals (all years, test period shaded).
    trend = (full_df[full_df["Crop"].isin(FOCUS_CROPS)]
             .groupby(["Crop_Year", "Crop"])[du.TARGET].median().reset_index())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(data=trend, x="Crop_Year", y=du.TARGET, hue="Crop", marker="o",
                 palette=[GREEN, BROWN, "#c9a227"], ax=ax)
    ax.axvspan(du.TEST_START_YEAR - 0.5, full_df["Crop_Year"].max() + 0.5,
               color=GREY, alpha=0.15, label="Held-out test years")
    ax.set(title="Median state-level yield by year (historical, not a forecast)",
           xlabel="Crop year", ylabel=f"Median yield ({unit})")
    ax.legend()
    save_figure(fig, "yield_trend_by_year.png")

    # 4. Rainfall vs yield.
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=focus, x="Annual_Rainfall", y=du.TARGET, hue="Crop", alpha=0.5,
                    s=18, palette=[GREEN, BROWN, "#c9a227"], ax=ax)
    ax.set(title=f"Annual rainfall vs yield - Rice, Wheat, Maize ({years})",
           xlabel="Annual rainfall (mm)", ylabel=f"Yield ({unit})")
    save_figure(fig, "rainfall_vs_yield.png")

    # 5. Fertilizer rate vs yield.
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=focus, x="fertilizer_per_hectare", y=du.TARGET, hue="Crop",
                    alpha=0.5, s=18, palette=[GREEN, BROWN, "#c9a227"], ax=ax)
    ax.set(title="Fertilizer per hectare vs yield - Rice, Wheat, Maize\n"
                 "(vertical stripes: the dataset uses one national kg/ha value per year)",
           xlabel="Fertilizer per hectare (kg/ha)", ylabel=f"Yield ({unit})")
    save_figure(fig, "fertilizer_vs_yield.png")

    # 6. Correlation heatmap of numeric columns (short labels for readability).
    labels = {"Yield": "Yield (t/ha)", "Area": "Area (ha)", "log_area": "log(1+Area)",
              "Annual_Rainfall": "Rainfall (mm)", "Fertilizer": "Fertilizer (kg)",
              "Pesticide": "Pesticide (kg)", "fertilizer_per_hectare": "Fertilizer/ha",
              "pesticide_per_hectare": "Pesticide/ha", "Crop_Year": "Crop year"}
    corr = train_df[list(labels)].corr().rename(index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="BrBG", vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "Pearson correlation"})
    ax.set_title(f"Correlation of numeric columns (training years {years}, all crops pooled)")
    save_figure(fig, "correlation_heatmap.png")

    # 7. Rice yield by season.
    rice = train_df[train_df["Crop"] == "Rice"]
    order = rice.groupby("Season")[du.TARGET].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=rice, x="Season", y=du.TARGET, order=order, color=LIGHT_GREEN, ax=ax)
    ax.set(title=f"Rice yield by season ({years}) - one crop, so units are comparable",
           xlabel="Season", ylabel=f"Yield ({unit})")
    save_figure(fig, "yield_by_season.png")

    # 8. Rows removed by each cleaning rule.
    step_labels = {"exact_duplicates": "Exact duplicates",
                   "missing_values": "Missing values",
                   "nonpositive_area": "Area <= 0",
                   "non_tonne_or_aggregate_crops": "Crops not in t/ha + aggregate",
                   "zero_yield_or_production": "Zero yield / production",
                   "yield_inconsistent_with_production_area": "Yield vs Production/Area > 2x apart",
                   "implausible_yield": "Yield > 10x crop median"}
    steps = pd.DataFrame(report["steps"])
    steps = steps[steps["rows_removed"] > 0]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(steps["step"].map(step_labels), steps["rows_removed"], color=BROWN)
    for i, v in enumerate(steps["rows_removed"]):
        ax.text(v, i, f" {v:,}", va="center")
    ax.invert_yaxis()
    ax.set(title=f"Rows removed by each cleaning rule (raw {report['raw_rows']:,} -> "
                 f"clean {report['clean_rows']:,})", xlabel="Rows removed")
    save_figure(fig, "cleaning_summary.png")


def make_model_figures(comparison, test_df, selected, importance_encoded, importance_grouped):
    unit = du.TARGET_UNIT
    names = comparison["model"].tolist()

    # RMSE comparison: validation vs test (same unit, same axis).
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - 0.2, comparison["cv_rmse_mean"], 0.4, label="Mean validation RMSE (CV)",
           color=LIGHT_GREEN, edgecolor=GREEN)
    ax.bar(x + 0.2, comparison["test_RMSE"], 0.4, label="Test RMSE (2016-2020)", color=GREEN)
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names])
    ax.set(title="Model comparison - RMSE (lower is better)", ylabel=f"RMSE ({unit})")
    ax.legend()
    save_figure(fig, "model_comparison.png")

    # R-squared comparison on its own axis.
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = [MODEL_COLORS[n] for n in names]
    ax.bar(names, comparison["test_R2"], color=colors)
    for i, v in enumerate(comparison["test_R2"]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Test R-squared (higher is better; can be negative)", ylabel="R-squared")
    ax.tick_params(axis="x", labelsize=9)
    save_figure(fig, "r2_comparison.png")

    # Actual vs predicted for the selected model.
    actual = test_df[du.TARGET]
    pred = test_df["pred_selected"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, log in zip(axes, [False, True]):
        ax.scatter(actual, pred.clip(lower=1e-3) if log else pred, s=10, alpha=0.4, color=GREEN)
        low = 1e-2 if log else 0
        high = max(actual.max(), pred.max()) * 1.05
        ax.plot([low, high], [low, high], color=BROWN, linestyle="--", label="Perfect prediction")
        if log:
            ax.set(xscale="log", yscale="log")
        ax.set(xlabel=f"Actual yield ({unit})", ylabel=f"Predicted yield ({unit})",
               title=("Log-log axes (small yields visible)" if log else "Linear axes"))
        ax.legend()
    fig.suptitle(f"{selected}: actual vs predicted on test years 2016-2020")
    save_figure(fig, "actual_vs_predicted.png")

    # Residuals.
    residual = test_df["selected_residual"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(pred, residual, s=10, alpha=0.4, color=GREEN)
    axes[0].axhline(0, color=BROWN, linestyle="--")
    axes[0].set(xlabel=f"Predicted yield ({unit})", ylabel=f"Residual = actual - predicted ({unit})",
                title="Residuals vs predicted")
    low, high = residual.quantile([0.01, 0.99])
    axes[1].hist(residual, bins=60, range=(low, high), color=GREEN)
    axes[1].axvline(0, color=BROWN, linestyle="--")
    axes[1].set(xlabel=f"Residual ({unit})", ylabel="Number of test records",
                title="Residual distribution (1st-99th percentile shown)")
    fig.suptitle(f"{selected}: residuals on the test years")
    save_figure(fig, "residuals.png")

    # Feature importance: top encoded columns and totals per original input.
    top = importance_encoded.head(12).iloc[::-1]
    grouped = importance_grouped.iloc[::-1].copy()
    grouped["label"] = grouped["input"].map(lambda c: NUMERIC_LABELS.get(c, c))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].barh(top["feature"], top["importance"], color=GREEN)
    axes[0].set(title="Top 12 encoded features", xlabel="Importance")
    axes[1].barh(grouped["label"], grouped["importance"], color=BROWN)
    axes[1].set(title="Total per original input\n(one-hot columns summed)", xlabel="Importance")
    fig.suptitle(f"{selected}: feature importance (association, not causation)")
    save_figure(fig, "feature_importance.png")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def write_json(path, data):
    def to_builtin(value):  # numpy numbers/bools -> plain Python values
        return value.item() if hasattr(value, "item") else str(value)
    path.write_text(json.dumps(data, indent=2, default=to_builtin), encoding="utf-8")


def save_artifacts(clean_df, train_df, test_df, report, results, selected, to_tune,
                   tuning, fold_info, comparison, importance_encoded,
                   importance_grouped, importance_method, leakage_checks):
    du.PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(du.PROCESSED_DATA_PATH, index=False)

    # compress=3 shrinks the Random Forest file several times; loading stays fast.
    joblib.dump(results[selected]["pipeline"], du.MODEL_PATH, compress=3)

    split = {
        "method": "chronological hold-out by crop year",
        "train_years": f"{train_df['Crop_Year'].min()}-{train_df['Crop_Year'].max()}",
        "test_years": f"{test_df['Crop_Year'].min()}-{test_df['Crop_Year'].max()}",
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        "test_share_of_rows": round(len(test_df) / len(clean_df), 4),
        "rows_per_test_year": {int(k): int(v) for k, v in
                               test_df["Crop_Year"].value_counts().sort_index().items()},
        "cv_strategy": f"TimeSeriesSplit({N_CV_FOLDS}) over unique training years",
        "cv_folds": fold_info,
    }

    numeric_ranges = {col: [float(train_df[col].min()), float(train_df[col].max())]
                      for col in ["Area", "Annual_Rainfall",
                                  "fertilizer_per_hectare", "pesticide_per_hectare"]}
    combos = sorted((train_df["Crop"] + " | " + train_df["State"] + " | "
                     + train_df["Season"]).unique())
    metadata = {
        "project": "INT234 Predictive Analytics - Project 30: Crop Yield Prediction",
        "created": datetime.now().isoformat(timespec="seconds"),
        "selected_model": selected,
        "selected_model_params": results[selected]["params"],
        "selection_rule": "lowest mean forward-in-time validation RMSE on training years",
        "target": du.TARGET, "target_unit": du.TARGET_UNIT,
        "raw_input_columns": du.RAW_INPUT_COLUMNS,
        "model_features": du.MODEL_FEATURES,
        "categorical_features": du.CATEGORICAL_FEATURES,
        "numeric_features": du.NUMERIC_FEATURES,
        "engineered_features": {
            "log_area": "ln(1 + Area)",
            "fertilizer_per_hectare": "Fertilizer (kg) / Area (ha)",
            "pesticide_per_hectare": "Pesticide (kg) / Area (ha)",
        },
        "excluded_columns": {"Production": "leakage (Yield is derived from it)",
                             "Crop_Year": "used for the split; not a model input",
                             "Area, Fertilizer, Pesticide": "used only to build engineered features"},
        "known_categories": {c: sorted(train_df[c].unique()) for c in du.CATEGORICAL_FEATURES},
        "known_combinations": combos,
        "numeric_ranges": numeric_ranges,
        "split": split,
        "random_state": RANDOM_STATE,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }
    write_json(du.METADATA_PATH, metadata)

    comparison.to_csv(du.OUTPUTS_DIR / "model_comparison.csv", index=False)
    tuning.to_csv(du.OUTPUTS_DIR / "tuning_results.csv", index=False)
    importance_encoded.to_csv(du.OUTPUTS_DIR / "feature_importance.csv", index=False)
    importance_grouped.to_csv(du.OUTPUTS_DIR / "feature_importance_by_input.csv", index=False)

    pred_cols = ["row_id", "Crop_Year", "State", "Season", "Crop", "Area",
                 "Annual_Rainfall", "Fertilizer", "Pesticide", du.TARGET]
    pred_cols += [f"pred_{m}" for m in [BASELINE_NAME] + REQUIRED_MODELS]
    pred_cols += ["pred_selected", "selected_abs_error", "selected_residual"]
    predictions = test_df[pred_cols].rename(columns={du.TARGET: "actual_yield"})
    predictions.columns = [c.lower().replace(" ", "_") if c.startswith("pred_") else c
                           for c in predictions.columns]
    predictions["yield_unit"] = du.TARGET_UNIT
    predictions.to_csv(du.OUTPUTS_DIR / "predictions.csv", index=False)

    errors = test_df.assign(squared_error=test_df["selected_residual"] ** 2)
    by_crop = errors.groupby("Crop").agg(
        test_rows=(du.TARGET, "size"),
        median_actual_yield=(du.TARGET, "median"),
        MAE=("selected_abs_error", "mean"),
        MSE=("squared_error", "mean"))
    by_crop["RMSE"] = np.sqrt(by_crop.pop("MSE"))
    by_crop = by_crop.sort_values("RMSE", ascending=False).reset_index()
    by_crop.to_csv(du.OUTPUTS_DIR / "error_by_crop.csv", index=False)

    models_out = {}
    for _, row in comparison.iterrows():
        models_out[row["model"]] = {k: row[k] for k in comparison.columns if k != "model"}
    metrics = {
        "selected_model": selected,
        "selection_rule": metadata["selection_rule"],
        "models_tuned_with_gridsearchcv": to_tune,
        "target_unit": du.TARGET_UNIT,
        "mape_policy": (f"MAPE uses only test rows with actual yield >= {du.MAPE_MIN_ACTUAL} "
                        f"{du.TARGET_UNIT}; smaller yields make percentage errors explode."),
        "split": split,
        "models": models_out,
        "feature_importance_method": importance_method,
        "top_inputs_by_importance": importance_grouped.head(7).to_dict("records"),
        "leakage_checks": leakage_checks,
    }
    write_json(du.OUTPUTS_DIR / "metrics.json", metrics)

    quality = dict(report)
    quality.update({
        "clean_columns": list(clean_df.columns),
        "n_crops": int(clean_df["Crop"].nunique()),
        "n_states": int(clean_df["State"].nunique()),
        "n_seasons": int(clean_df["Season"].nunique()),
        "years": f"{clean_df['Crop_Year'].min()}-{clean_df['Crop_Year'].max()}",
        "missing_values_clean": {c: int(v) for c, v in clean_df.isna().sum().items()},
        "target_summary_clean": clean_df[du.TARGET].describe().round(4).to_dict(),
        "target_skewness_clean": round(float(clean_df[du.TARGET].skew()), 3),
        "n_model_features": len(du.MODEL_FEATURES),
        "n_engineered_features": 3,
        "fertilizer_rate_unique_per_year": bool(
            (clean_df.groupby("Crop_Year")["fertilizer_per_hectare"].std() < 0.01).all()),
        "pesticide_rate_unique_per_year": bool(
            (clean_df.groupby("Crop_Year")["pesticide_per_hectare"].std() < 0.01).all()),
        "rainfall_unique_per_state_year": bool(
            (clean_df.groupby(["State", "Crop_Year"])["Annual_Rainfall"].nunique() == 1).all()),
    })
    write_json(du.OUTPUTS_DIR / "data_quality.json", quality)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    start = time.perf_counter()
    for folder in [du.MODELS_DIR, du.OUTPUTS_DIR, du.FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    raw = du.load_data()
    print(f"Raw data: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    clean, report = du.clean_data(raw)
    for step in report["steps"]:
        print(f"  {step['step']:<42} removed {step['rows_removed']:>4}  "
              f"remaining {step['rows_remaining']:,}")
    clean = du.engineer_features(clean)
    clean.insert(0, "row_id", np.arange(len(clean)))  # stable id for joining predictions

    train_df, test_df = split_by_year(clean)
    folds, fold_info = make_year_folds(train_df)
    print(f"\nTrain {train_df['Crop_Year'].min()}-{train_df['Crop_Year'].max()}: "
          f"{len(train_df):,} rows | Test {test_df['Crop_Year'].min()}-"
          f"{test_df['Crop_Year'].max()}: {len(test_df):,} rows")
    for f in fold_info:
        print(f"  CV fold: fit {f['fit_years']} -> validate {f['validation_years']}")

    # Leakage checks: stop immediately if any of them fails.
    leakage_checks = {
        "no_leakage_columns_in_features": not set(du.LEAKAGE_COLUMNS) & set(du.MODEL_FEATURES),
        "train_test_years_disjoint": train_df["Crop_Year"].max() < test_df["Crop_Year"].min(),
        "every_cv_fold_validates_on_later_years": all(
            train_df["Crop_Year"].iloc[f].max() < train_df["Crop_Year"].iloc[v].min()
            for f, v in folds),
        "test_rows_with_crop_unseen_in_training": int(
            (~test_df["Crop"].isin(train_df["Crop"])).sum()),
        "test_rows_with_state_unseen_in_training": int(
            (~test_df["State"].isin(train_df["State"])).sum()),
        "test_rows_with_season_unseen_in_training": int(
            (~test_df["Season"].isin(train_df["Season"])).sum()),
        "test_rows_with_crop_state_season_unseen_in_training": int(
            (~(test_df["Crop"] + test_df["State"] + test_df["Season"]).isin(
                train_df["Crop"] + train_df["State"] + train_df["Season"])).sum()),
    }
    assert leakage_checks["no_leakage_columns_in_features"]
    assert leakage_checks["train_test_years_disjoint"]
    assert leakage_checks["every_cv_fold_validates_on_later_years"]

    make_eda_figures(train_df, clean, report)

    results, to_tune, tuning = train_models(train_df, folds)
    selected = select_model(results)

    # Evaluate every model on the same held-out rows.
    rows = []
    for name in [BASELINE_NAME] + REQUIRED_MODELS:
        pipeline = results[name]["pipeline"]
        test_pred = pipeline.predict(test_df[du.MODEL_FEATURES])
        train_pred = pipeline.predict(train_df[du.MODEL_FEATURES])
        test_df[f"pred_{name}"] = test_pred
        metrics = evaluate_model(test_df[du.TARGET], test_pred)
        rows.append({
            "model": name,
            "role": "reference only" if name == BASELINE_NAME else "required",
            "tuned": "GridSearchCV" if results[name]["tuned"] else "baseline config",
            "cv_rmse_mean": results[name]["cv_rmse_mean"],
            "cv_rmse_std": results[name]["cv_rmse_std"],
            "train_RMSE": float(np.sqrt(mean_squared_error(train_df[du.TARGET], train_pred))),
            **{f"test_{k}": v for k, v in metrics.items()},
            "train_time_seconds": results[name]["train_time_seconds"],
            "params": json.dumps(results[name]["params"]),
            "selected": name == selected,
        })
    comparison = pd.DataFrame(rows)

    test_df["pred_selected"] = test_df[f"pred_{selected}"]
    test_df["selected_residual"] = test_df[du.TARGET] - test_df["pred_selected"]
    test_df["selected_abs_error"] = test_df["selected_residual"].abs()

    importance_encoded, importance_grouped, method = compute_feature_importance(
        results[selected]["pipeline"], train_df)
    make_model_figures(comparison, test_df, selected, importance_encoded, importance_grouped)

    save_artifacts(clean, train_df, test_df, report, results, selected, to_tune, tuning,
                   fold_info, comparison, importance_encoded, importance_grouped,
                   method, leakage_checks)

    print("\nResults on the held-out test years (unit: t/ha):")
    show = comparison[["model", "tuned", "cv_rmse_mean", "train_RMSE", "test_MAE",
                       "test_MSE", "test_RMSE", "test_R2", "test_MAPE_percent"]]
    print(show.round(3).to_string(index=False))
    best_test = comparison[comparison["role"] == "required"].sort_values("test_RMSE").iloc[0]
    print(f"\nSelected model (lowest validation RMSE): {selected}")
    if best_test["model"] != selected:
        print(f"Note: {best_test['model']} has the lowest TEST RMSE; the selection still "
              "follows validation, as planned.")
    print(f"Saved model to {du.MODEL_PATH.relative_to(du.PROJECT_ROOT)}")
    print(f"Total run time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
