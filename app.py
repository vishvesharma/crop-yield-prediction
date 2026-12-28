"""Streamlit dashboard for the INT234 Crop Yield Prediction project.

Run with:  python -m streamlit run app.py

The app only *loads* what train.py saved (cleaned data, fitted pipeline, metrics,
test predictions, feature importances). It never retrains a model. Every chart is
a Matplotlib/Seaborn figure drawn from those saved files, so the numbers shown
always match the trained models.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import data_utils as du

st.set_page_config(page_title="Crop Yield Prediction", page_icon=":material/agriculture:",
                   layout="wide")

UNIT = du.TARGET_UNIT
REQUIRED_MODELS = ["Multiple Linear Regression", "Random Forest", "Gradient Boosting", "XGBoost"]
DEFAULT_CROPS = ["Rice", "Wheat", "Maize"]
MAX_CROPS = 6      # more lines/colours than this make a chart hard to read
MIN_HISTORY = 5    # fewer recorded years than this is too few for a meaningful median

# Dark green always marks the selected model or the user's own selection.
DARK_GREEN, GREEN, LIGHT_GREEN = "#2e6b45", "#6fa27c", "#cfe3d2"
GREY, DARK_GREY, BROWN = "#c9cfc9", "#7d877f", "#9c7a4f"
CROP_COLORS = ["#2e6b45", "#c9962b", "#7fae7a", "#8c6d46", "#5b8fa8", "#b5654a"]
CHART_SIZE = (6.4, 3.9)  # one size for every chart, so text looks the same everywhere

sns.set_theme(style="whitegrid", rc={
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "axes.labelsize": 10, "axes.labelcolor": "#444444",
    "axes.edgecolor": "#d5dbd5", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "xtick.color": "#555555",
    "ytick.color": "#555555", "grid.color": "#ececec", "legend.fontsize": 9,
    "legend.frameon": False,
})

REQUIRED_FILES = [du.MODEL_PATH, du.METADATA_PATH, du.PROCESSED_DATA_PATH] + [
    du.OUTPUTS_DIR / name for name in [
        "metrics.json", "model_comparison.csv", "predictions.csv", "data_quality.json",
        "tuning_results.csv", "feature_importance.csv", "feature_importance_by_input.csv"]]

INPUT_LABELS = {"Crop": "Crop", "State": "State", "Season": "Season",
                "Annual_Rainfall": "Annual rainfall", "log_area": "Cultivated area (log)",
                "fertilizer_per_hectare": "Fertilizer per ha",
                "pesticide_per_hectare": "Pesticide per ha"}
CORR_LABELS = {"Yield": "Yield", "Area": "Area", "Fertilizer": "Fertilizer",
               "Pesticide": "Pesticide", "Annual_Rainfall": "Rainfall",
               "fertilizer_per_hectare": "Fert./ha", "pesticide_per_hectare": "Pest./ha",
               "Crop_Year": "Year"}
STEP_LABELS = {"exact_duplicates": "Exact duplicates", "missing_values": "Missing values",
               "nonpositive_area": "Area <= 0",
               "non_tonne_or_aggregate_crops": "Crop not in tonnes / aggregate",
               "zero_yield_or_production": "Zero yield or production",
               "yield_inconsistent_with_production_area": "Yield ÷ (Production/Area) outside 0.5-2",
               "implausible_yield": "Yield > 10x crop median"}


# ---------------------------------------------------------------------------
# Loading (cached: each file is read once, and again only after retraining)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(modified_time):
    return joblib.load(du.MODEL_PATH)


@st.cache_data
def load_csv(path, modified_time):
    return pd.read_csv(path)


@st.cache_data
def load_json(path, modified_time):
    return json.loads(path.read_text(encoding="utf-8"))


def read(path):
    """Load a saved CSV or JSON file; the file's modified time is part of the cache key."""
    loader = load_csv if path.suffix == ".csv" else load_json
    return loader(path, path.stat().st_mtime)


def output(name):
    return read(du.OUTPUTS_DIR / name)


def chart_data():
    """Cleaned data for the EDA charts, with the per-hectare rates rounded to 2
    decimals. The dataset uses one national rate per year; Fertilizer / Area
    recreates it with tiny floating-point noise, which would otherwise show up as
    fake correlations inside a single year. (Model inputs are not rounded.)"""
    data = read(du.PROCESSED_DATA_PATH).copy()
    rates = ["fertilizer_per_hectare", "pesticide_per_hectare"]
    data[rates] = data[rates].round(2)
    return data


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def filter_data(df, crops=None, states=None, seasons=None, years=None):
    """Keep rows matching the chosen filters; an empty selection means 'all'."""
    mask = pd.Series(True, index=df.index)
    if crops:
        mask &= df["Crop"].isin(crops)
    if states:
        mask &= df["State"].isin(states)
    if seasons:
        mask &= df["Season"].isin(seasons)
    if years:
        mask &= df["Crop_Year"].between(*years)
    return df[mask]


def trend_years(clean):
    """Years with records from at least 5 states. 2020 has only one state, so a
    yearly median for 2020 is not comparable and is left out of trend lines."""
    states = clean.groupby("Crop_Year")["State"].nunique()
    return states[states >= 5].index


def pred_column(model_name):
    """Column of predictions.csv that holds this model's test predictions."""
    return "pred_" + model_name.lower().replace(" ", "_")


def wide_range(values):
    """True when values span more than 100x; a log axis is then easier to read."""
    low, high = np.percentile(values, [1, 99])
    return bool(low > 0 and high / low > 100)  # plain bool: seaborn reads numpy bools as a log base


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def corr_text(x, y):
    """' (r = +0.23)' for a legend label, or '' when r cannot be computed
    (fewer than 3 records, or a constant column such as one year's national rate)."""
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return ""
    return f" (r = {np.corrcoef(x, y)[0, 1]:+.2f})"


# ---------------------------------------------------------------------------
# Chart helpers (every chart returns a Matplotlib figure)
# ---------------------------------------------------------------------------
def new_chart(title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=CHART_SIZE, layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return fig, ax


def show(fig):
    """Display a figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)


def no_data_chart(title, message):
    fig, ax = new_chart(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#666666", fontsize=10)
    ax.set_axis_off()
    return fig


def label_bars(ax, values, labels):
    """Write a label at the end of each horizontal bar."""
    for i, (value, text) in enumerate(zip(values, labels)):
        ax.text(value, i, "  " + text, va="center", fontsize=8.5, color="#333333")


def horizontal_bars(ax, names, values, colors, labels, log=False):
    ax.barh(names, values, color=colors, height=0.65)
    label_bars(ax, values, labels)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(min(values) / 2, max(values) * 5)
    else:
        ax.set_xlim(0, max(values) * 1.22)


def chart_crop_medians(data, highlight):
    """Median yield of the 15 most-recorded crops, plus any crop the user picked."""
    counts = data["Crop"].value_counts()
    shown = set(counts.head(15).index) | (set(highlight) & set(counts.index))
    medians = (data[data["Crop"].isin(shown)].groupby("Crop")[du.TARGET]
               .median().sort_values())
    other = LIGHT_GREEN if highlight else GREEN
    colors = [DARK_GREEN if crop in highlight else other for crop in medians.index]
    fig, ax = new_chart("Median yield by crop", f"Median yield ({UNIT}, log scale)")
    horizontal_bars(ax, medians.index, medians.values, colors,
                    [f"{v:.2f}" for v in medians.values], log=True)
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_trend(data, crops, years):
    """Median yield per year: one line per crop, or one pooled line."""
    in_years = data[data["Crop_Year"].isin(years)]
    if in_years.empty:
        return no_data_chart("Median yield by year",
                             "No records for these filters" if data.empty else
                             "Trend lines only use years with records from at least 5 states")
    data = in_years
    fig, ax = new_chart(f"Median yield by year, {data['Crop_Year'].min()}-"
                        f"{data['Crop_Year'].max()}", "Crop year", f"Median yield ({UNIT})")
    groups = ([(crop, data[data["Crop"] == crop], color)
               for crop, color in zip(crops, CROP_COLORS)] if crops
              else [("All crops", data, GREEN)])
    plotted = []
    for name, group, color in groups:
        yearly = group.groupby("Crop_Year")[du.TARGET].median()
        ax.plot(yearly.index, yearly.values, marker="o", markersize=3.5, linewidth=2,
                color=color, label=name)
        plotted.extend(yearly.values)
    if plotted and wide_range(plotted):
        ax.set_yscale("log")
    ax.legend(ncol=3)
    return fig


def chart_scatter(data, crops, x, title, xlabel, log_x=False):
    """Yield against one numeric input; the legend shows Pearson r for each crop."""
    fig, ax = new_chart(title, xlabel, f"Yield ({UNIT})")
    groups = ([(crop, data[data["Crop"] == crop], color)
               for crop, color in zip(crops, CROP_COLORS)] if crops
              else [("All crops", data, GREEN)])
    for name, group, color in groups:
        if group.empty:
            continue
        x_for_r = np.log10(group[x]) if log_x else group[x]
        # At most 1,500 points per crop are drawn so the chart stays readable;
        # r is still computed from every record.
        sample = group.sample(min(len(group), 1500), random_state=42)
        ax.scatter(sample[x], sample[du.TARGET], s=12, alpha=0.45, color=color,
                   edgecolor="none", label=name + corr_text(x_for_r, group[du.TARGET]))
    if log_x:
        ax.set_xscale("log")
    if wide_range(data[du.TARGET]):
        ax.set_yscale("log")
    ax.legend(markerscale=1.6)
    return fig


def chart_histogram(data, crops):
    log = wide_range(data[du.TARGET])
    fig, ax = new_chart(f"Yield distribution (median {data[du.TARGET].median():.2f} {UNIT})",
                        f"Yield ({UNIT}{', log scale' if log else ''})", "Records")
    if crops:
        sns.histplot(data, x=du.TARGET, hue="Crop", hue_order=crops,
                     palette=CROP_COLORS[:len(crops)], element="step", bins=40,
                     log_scale=log, ax=ax)
    else:
        sns.histplot(data, x=du.TARGET, color=GREEN, bins=40, log_scale=log, ax=ax)
    return fig


def chart_season_box(data, crops):
    order = data.groupby("Season")[du.TARGET].median().sort_values().index
    # Side-by-side boxes per crop for up to 3 crops; otherwise one box per season.
    style = (dict(hue="Crop", hue_order=crops, palette=CROP_COLORS[:len(crops)])
             if 1 < len(crops) <= 3 else dict(color=LIGHT_GREEN))
    fig, ax = new_chart("Yield by season", "", f"Yield ({UNIT})")
    sns.boxplot(data=data, x="Season", y=du.TARGET, order=order, fliersize=1.5,
                linewidth=0.8, ax=ax, **style)
    if wide_range(data[du.TARGET]):
        ax.set_yscale("log")
    if "hue" in style:
        # Legend above the plot on the right, so it never covers the boxes.
        sns.move_legend(ax, "lower right", bbox_to_anchor=(1, 1), ncol=3, title=None)
    return fig


def chart_state_medians(data, highlight):
    medians = data.groupby("State")[du.TARGET].median().sort_values().tail(15)
    other = LIGHT_GREEN if highlight else GREEN
    colors = [DARK_GREEN if state in highlight else other for state in medians.index]
    fig, ax = new_chart("Median yield by state (top 15)", f"Median yield ({UNIT})")
    horizontal_bars(ax, medians.index, medians.values, colors,
                    [f"{v:.2f}" for v in medians.values])
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_correlation(data):
    corr = (data[list(CORR_LABELS)].corr()
            .rename(index=CORR_LABELS, columns=CORR_LABELS))
    fig, ax = new_chart(f"Correlation of numeric columns (n = {len(data):,})")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # show each pair only once
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="BrBG", vmin=-1, vmax=1,
                annot_kws={"size": 7.5}, linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.tick_params(axis="x", rotation=40, labelsize=8.5)
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_cleaning(quality):
    steps = pd.DataFrame(quality["steps"]).iloc[::-1]
    removed = steps["rows_removed"].tolist()
    fig, ax = new_chart(f"Cleaning: {quality['raw_rows']:,} raw -> "
                        f"{quality['clean_rows']:,} rows", "Rows removed")
    horizontal_bars(ax, steps["step"].map(STEP_LABELS), removed,
                    [BROWN if v else GREY for v in removed], [f"{v:,}" for v in removed])
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_model_bars(comparison, selected, column, title, xlabel, labels):
    """Horizontal bars for the four required models; the selected one is dark green."""
    rows = comparison.set_index("model").loc[REQUIRED_MODELS[::-1]]  # first model on top
    colors = [DARK_GREEN if name == selected else GREY for name in rows.index]
    fig, ax = new_chart(title, xlabel)
    horizontal_bars(ax, rows.index, rows[column].values, colors, labels(rows))
    return fig, ax, rows


def chart_model_overview(comparison, selected):
    fig, ax, _ = chart_model_bars(
        comparison, selected, "test_R2", "Model comparison on unseen years 2016-2020",
        "Test R² (higher is better)",
        lambda r: [f"R² {a:.3f} · RMSE {b:.2f}" for a, b in zip(r["test_R2"], r["test_RMSE"])])
    ax.set_xlim(0, 1.45)
    ax.set_xticks(np.arange(0, 1.01, 0.2))  # R² cannot exceed 1
    return fig


def chart_rmse(comparison, selected):
    fig, ax, rows = chart_model_bars(
        comparison, selected, "test_RMSE", "RMSE by model",
        f"RMSE ({UNIT}), lower is better", lambda r: [f"{v:.3f}" for v in r["test_RMSE"]])
    ax.scatter(rows["cv_rmse_mean"], range(len(rows)), marker="D", s=30, color="#222222",
               zorder=3)
    fig.legend(handles=[
        Patch(color=DARK_GREEN, label="Test RMSE (selected)"),
        Patch(color=GREY, label="Test RMSE (others)"),
        Line2D([], [], marker="D", color="#222222", linestyle="",
               label="Validation RMSE (used to select)")], loc="outside lower center", ncol=3)
    return fig


def chart_r2(comparison, selected):
    fig, ax, _ = chart_model_bars(
        comparison, selected, "test_R2", "Test R² by model", "R², higher is better (max 1)",
        lambda r: [f"{v:.3f}" for v in r["test_R2"]])
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    return fig


def chart_importance(names, values, title):
    order = np.argsort(values)
    fig, ax = new_chart(title, "Importance")
    horizontal_bars(ax, np.asarray(names)[order], np.asarray(values)[order],
                    DARK_GREEN, [f"{v:.3f}" for v in np.asarray(values)[order]])
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_actual_vs_predicted(pred, model_name, color, log):
    actual, predicted = pred["actual_yield"], pred[pred_column(model_name)]
    fig, ax = new_chart(f"Actual vs predicted · {model_name}",
                        f"Actual yield ({UNIT})", f"Predicted yield ({UNIT})")
    keep = predicted > 0 if log else pd.Series(True, index=predicted.index)
    ax.scatter(actual[keep], predicted[keep], s=9, alpha=0.35, color=color, edgecolor="none")
    low = 1e-2 if log else min(0, predicted.min())
    high = max(actual.max(), predicted.max()) * 1.1
    ax.plot([low, high], [low, high], "--", color=BROWN, linewidth=1.3,
            label="Perfect prediction")
    if log:
        ax.set(xscale="log", yscale="log")
    hidden_note(ax, (~keep).sum())
    ax.legend(loc="upper left")
    return fig


def chart_residuals(pred, model_name, color, log):
    predicted = pred[pred_column(model_name)]
    residual = pred["actual_yield"] - predicted
    fig, ax = new_chart(f"Residuals vs predicted · {model_name}",
                        f"Predicted yield ({UNIT})", f"Actual - predicted ({UNIT})")
    keep = predicted > 0 if log else pd.Series(True, index=predicted.index)
    ax.scatter(predicted[keep], residual[keep], s=9, alpha=0.35, color=color,
               edgecolor="none")
    ax.axhline(0, color=BROWN, linestyle="--", linewidth=1.3)
    if log:
        ax.set_xscale("log")
    hidden_note(ax, (~keep).sum())
    return fig


def hidden_note(ax, n_hidden):
    """A log axis cannot show predictions <= 0, so say how many were left out."""
    if n_hidden:
        ax.text(0.99, 0.02, f"{n_hidden:,} predictions ≤ 0 not shown on log axis",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                color="#555555")


def chart_residual_histogram(pred, model_name, color):
    residual = pred["actual_yield"] - pred[pred_column(model_name)]
    low, high = residual.quantile([0.01, 0.99])
    fig, ax = new_chart(f"Residual distribution · {model_name}",
                        f"Actual - predicted ({UNIT}), 1st-99th percentile", "Test records")
    ax.hist(residual, bins=50, range=(low, high), color=color)
    ax.axvline(0, color=BROWN, linestyle="--", linewidth=1.3)
    return fig


def chart_error_by_crop(pred, model_name, color):
    squared = (pred["actual_yield"] - pred[pred_column(model_name)]) ** 2
    rmse = np.sqrt(squared.groupby(pred["Crop"]).mean()).sort_values().tail(12)
    fig, ax = new_chart(f"Test RMSE by crop · {model_name} (12 largest)", f"RMSE ({UNIT})")
    horizontal_bars(ax, rmse.index, rmse.values, color, [f"{v:.2f}" for v in rmse.values])
    ax.tick_params(axis="y", labelsize=8.5)
    return fig


def chart_prediction(history, crop_records, prediction, crop, state, season):
    """Prediction against recorded yields of the same crop/state/season, or against
    the crop's records from all states when that combination has too few years."""
    if len(history) >= MIN_HISTORY:
        h = history.sort_values("Crop_Year")
        fig, ax = new_chart(f"{crop} · {state} · {season}: recorded yields",
                            "Crop year", f"Yield ({UNIT})")
        ax.plot(h["Crop_Year"], h[du.TARGET], marker="o", markersize=4, color=DARK_GREY,
                linewidth=1.5, label="Recorded yield")
        ax.axhline(h[du.TARGET].median(), color=BROWN, linestyle=":", linewidth=1.5,
                   label=f"Recorded median {h[du.TARGET].median():.2f}")
    else:
        fig, ax = new_chart(f"{crop}: recorded yields in all states", f"Yield ({UNIT})",
                            "Records")
        ax.hist(crop_records[du.TARGET], bins=30, color=LIGHT_GREEN, edgecolor=GREEN)
    line = ax.axhline if len(history) >= MIN_HISTORY else ax.axvline
    line(prediction, color=DARK_GREEN, linestyle="--", linewidth=2.2,
         label=f"Prediction {prediction:.2f}")
    ax.legend(loc="best")
    return fig


# ---------------------------------------------------------------------------
# Page 1 - Overview
# ---------------------------------------------------------------------------
def overview_page():
    clean = chart_data()
    metrics = output("metrics.json")
    comparison = output("model_comparison.csv")
    raw_rows = output("data_quality.json")["raw_rows"]
    selected = metrics["selected_model"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", f"{len(clean):,}", border=True,
              help=f"Cleaned state-level records, 1997-2020 (raw file: {raw_rows:,})")
    k2.metric("Crops", clean["Crop"].nunique(), border=True)
    k3.metric("States", clean["State"].nunique(), border=True)
    k4.metric(f"Test R² · {selected}", f"{metrics['models'][selected]['test_R2']:.3f}",
              border=True, help="On the held-out years 2016-2020 "
                                f"({metrics['split']['test_rows']:,} rows)")

    f1, f2, f3 = st.columns([2, 2, 1.4])
    crops = f1.multiselect("Crops", sorted(clean["Crop"].unique()), default=DEFAULT_CROPS,
                           max_selections=MAX_CROPS, key="ov_crops",
                           placeholder="Choose up to 6 crops")
    states = f2.multiselect("States", sorted(clean["State"].unique()), key="ov_states",
                            placeholder="All states")
    seasons = f3.multiselect("Seasons", sorted(clean["Season"].unique()), key="ov_seasons",
                             placeholder="All seasons")

    context = filter_data(clean, states=states, seasons=seasons)  # all crops
    data = filter_data(context, crops=crops)
    present = [c for c in crops if c in set(data["Crop"])]

    c1, c2 = st.columns(2)
    with c1:
        show(chart_crop_medians(context, crops) if not context.empty
             else no_data_chart("Median yield by crop", "No records for these filters"))
    # With no crop chosen, the trend and rainfall charts pool all crops.
    with c2:
        show(chart_trend(data, present, trend_years(clean)))
    c1, c2 = st.columns(2)
    with c1:
        show(chart_scatter(data, present, "Annual_Rainfall", "Annual rainfall vs yield",
                           "Annual rainfall (mm)") if not data.empty
             else no_data_chart("Annual rainfall vs yield", "No records for these filters"))
    with c2:
        show(chart_model_overview(comparison, selected))

    st.caption("State-level records 1997-2020 · Data: Akshat Gupta, Agricultural Crop Yield "
               "in Indian States (Kaggle, CC BY-SA 4.0) · Temperature, humidity and soil "
               "are not in the dataset · Filters apply to the three data charts.")


# ---------------------------------------------------------------------------
# Page 2 - Data Analysis
# ---------------------------------------------------------------------------
def data_analysis_page():
    clean = chart_data()
    quality = output("data_quality.json")
    all_years = (int(clean["Crop_Year"].min()), int(clean["Crop_Year"].max()))

    f1, f2, f3, f4 = st.columns([2, 2, 1.4, 1.6])
    crops = f1.multiselect("Crops", sorted(clean["Crop"].unique()), default=DEFAULT_CROPS,
                           max_selections=MAX_CROPS, key="da_crops", placeholder="All crops")
    states = f2.multiselect("States", sorted(clean["State"].unique()), key="da_states",
                            placeholder="All states")
    seasons = f3.multiselect("Seasons", sorted(clean["Season"].unique()), key="da_seasons",
                             placeholder="All seasons")
    years = f4.slider("Years", *all_years, value=all_years, key="da_years")

    data = filter_data(clean, crops, states, seasons, years)
    if len(data) < 3:
        st.info("Too few records match these filters. Remove a filter to see the charts.")
        c1, _ = st.columns(2)
        with c1:
            show(chart_cleaning(quality))  # does not depend on the filters
        full_dataset_expander(clean)
        return
    present = [c for c in crops if c in set(data["Crop"])]
    st.caption(f"{plural(len(data), 'record')} · {plural(data['Crop'].nunique(), 'crop')} · "
               f"{plural(data['State'].nunique(), 'state')} · {years[0]}-{years[1]}"
               + ("" if crops else " · all crops pooled, so very different yield levels "
                                   "are mixed"))

    c1, c2 = st.columns(2)
    with c1:
        show(chart_histogram(data, present))
    with c2:
        show(chart_season_box(data, present))
    c1, c2 = st.columns(2)
    with c1:
        show(chart_state_medians(data, states))
    with c2:
        show(chart_trend(data, present, trend_years(clean)))
    c1, c2 = st.columns(2)
    with c1:
        show(chart_scatter(data, present, "fertilizer_per_hectare",
                           "Fertilizer per hectare vs yield",
                           "Fertilizer (kg/ha): one national value per year"))
    with c2:
        show(chart_scatter(data, present, "Area", "Cultivated area vs yield",
                           "Area (ha, log scale)", log_x=True))
    c1, c2 = st.columns(2)
    with c1:
        show(chart_correlation(data))
    with c2:
        show(chart_cleaning(quality))
    full_dataset_expander(clean)


def full_dataset_expander(clean):
    with st.expander(f"Full cleaned dataset ({len(clean):,} rows)"):
        st.dataframe(read(du.PROCESSED_DATA_PATH), hide_index=True, height=360)
        st.caption("Production is kept for reference only; it is never a model input.")


# ---------------------------------------------------------------------------
# Page 3 - Model Performance
# ---------------------------------------------------------------------------
def metrics_table(comparison, selected):
    """Compact metrics table with the selected model's row shaded green."""
    table = comparison[["model", "cv_rmse_mean", "test_MAE", "test_MSE", "test_RMSE",
                        "test_R2", "test_MAPE_percent"]].copy()
    table.columns = ["Model", "Validation RMSE", "Test MAE", "Test MSE", "Test RMSE",
                     "Test R²", "Test MAPE %"]
    table["Model"] = table["Model"].replace({"Median baseline": "Median baseline (reference)"})

    def shade(row):
        return ["background-color: #e3efe5" if row["Model"] == selected else ""] * len(row)

    numbers = table.columns[1:-1]
    return (table.style.apply(shade, axis=1)
            .format("{:.3f}", subset=numbers).format("{:.1f}", subset=["Test MAPE %"]))


def model_performance_page():
    metrics = output("metrics.json")
    comparison = output("model_comparison.csv")
    pred = output("predictions.csv")
    by_input = output("feature_importance_by_input.csv")
    encoded = output("feature_importance.csv")
    selected = metrics["selected_model"]
    split = metrics["split"]

    c1, c2 = st.columns(2)
    with c1:
        show(chart_rmse(comparison, selected))
    with c2:
        show(chart_r2(comparison, selected))

    st.dataframe(metrics_table(comparison, selected), hide_index=True)
    required = comparison[comparison["role"] == "required"].set_index("model")
    runner_up = required.drop(selected)["cv_rmse_mean"].idxmin()
    best_test = required["test_RMSE"].idxmin()
    note = (f"**{selected}** selected: lowest validation RMSE "
            f"({required.loc[selected, 'cv_rmse_mean']:.3f} vs {runner_up} "
            f"{required.loc[runner_up, 'cv_rmse_mean']:.3f}).")
    if best_test != selected:
        note += (f" {best_test} has a slightly lower test RMSE "
                 f"({required.loc[best_test, 'test_RMSE']:.3f} vs "
                 f"{required.loc[selected, 'test_RMSE']:.3f}); the choice was fixed before testing.")
    st.caption(note + f" Test = {split['test_rows']:,} rows from {split['test_years']}. "
               f"MAE/RMSE in {UNIT}, MSE in ({UNIT})², MAPE only where actual ≥ "
               f"{du.MAPE_MIN_ACTUAL} {UNIT}.")

    c1, c2 = st.columns(2)
    with c1:
        show(chart_importance(by_input["input"].map(INPUT_LABELS), by_input["importance"],
                              f"Feature importance by input · {selected}"))
    with c2:
        top = encoded.head(12)
        show(chart_importance(top["feature"], top["importance"],
                              f"Top 12 encoded features · {selected}"))

    m1, m2 = st.columns([4, 1], vertical_alignment="bottom")
    model_name = m1.segmented_control("Model shown below", REQUIRED_MODELS, default=selected,
                                      required=True, key="mp_model") or selected
    log = m2.toggle("Log scale", value=True, key="mp_log")
    color = DARK_GREEN if model_name == selected else DARK_GREY

    c1, c2 = st.columns(2)
    with c1:
        show(chart_actual_vs_predicted(pred, model_name, color, log))
    with c2:
        show(chart_residuals(pred, model_name, color, log))
    c1, c2 = st.columns(2)
    with c1:
        show(chart_residual_histogram(pred, model_name, color))
    with c2:
        show(chart_error_by_crop(pred, model_name, color))

    with st.expander("Hyperparameters, tuning and data split"):
        params = comparison[["model", "tuned", "params"]].copy()
        params["params"] = params["params"].map(
            lambda p: ", ".join(f"{k}={v}" for k, v in json.loads(p).items()) or "defaults")
        params.columns = ["Model", "Tuning", "Final parameters"]
        st.dataframe(params, hide_index=True)
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame({
            "Item": ["Training years", "Test years", "Validation", "Tuned with GridSearchCV"],
            "Value": [f"{split['train_years']} ({split['train_rows']:,} rows)",
                      f"{split['test_years']} ({split['test_rows']:,} rows)",
                      split["cv_strategy"], ", ".join(metrics["models_tuned_with_gridsearchcv"])],
        }), hide_index=True)
        b.dataframe(pd.DataFrame(split["cv_folds"]), hide_index=True)
        st.dataframe(output("tuning_results.csv").round(4), hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Download test predictions (CSV)",
                       (du.OUTPUTS_DIR / "predictions.csv").read_bytes(),
                       file_name="predictions.csv", mime="text/csv", width="stretch")
    d2.download_button("Download model comparison (CSV)",
                       (du.OUTPUTS_DIR / "model_comparison.csv").read_bytes(),
                       file_name="model_comparison.csv", mime="text/csv", width="stretch")


# ---------------------------------------------------------------------------
# Page 4 - Predict Yield
# ---------------------------------------------------------------------------
def predict_page():
    clean = read(du.PROCESSED_DATA_PATH)
    metadata = read(du.METADATA_PATH)
    pred = output("predictions.csv")
    model = load_model(du.MODEL_PATH.stat().st_mtime)
    selected = metadata["selected_model"]
    train = clean[clean["Crop_Year"] < du.TEST_START_YEAR]

    left, right = st.columns([1, 1.35], gap="large")
    with left, st.container(border=True):
        crops = metadata["known_categories"]["Crop"]
        crop = st.selectbox("Crop", crops, index=crops.index("Rice"))
        state = st.selectbox("State", sorted(train.loc[train["Crop"] == crop, "State"].unique()))
        season = st.selectbox("Season", sorted(train.loc[
            (train["Crop"] == crop) & (train["State"] == state), "Season"].unique()))
        # Defaults come from the latest real training record of this combination.
        latest = train[(train["Crop"] == crop) & (train["State"] == state)
                       & (train["Season"] == season)].sort_values("Crop_Year").iloc[-1]
        # One widget key per crop/state/season, so switching scenario always resets
        # every number to that scenario's record (never keeps an old edit).
        scenario = f"{crop}|{state}|{season}"
        with st.form("prediction_form", border=False):
            rainfall = st.number_input("Annual rainfall (mm)", min_value=0.0,
                                       value=float(latest["Annual_Rainfall"]), step=10.0,
                                       key=f"rain|{scenario}")
            area = st.number_input("Cultivated area (ha)", min_value=0.0,
                                   value=float(latest["Area"]), step=100.0,
                                   key=f"area|{scenario}")
            fertilizer = st.number_input(
                "Fertilizer used (kg, total)", min_value=0.0,
                value=float(latest["Fertilizer"]), step=1000.0, key=f"fert|{scenario}",
                help="Total for the whole area; the app divides by area. In this dataset "
                     "it equals area x one national kg/ha rate per year.")
            pesticide = st.number_input("Pesticide used (kg, total)", min_value=0.0,
                                        value=float(latest["Pesticide"]), step=10.0,
                                        key=f"pest|{scenario}",
                                        help="Total for the whole area; the app divides by area.")
            st.form_submit_button("Predict Yield", type="primary", width="stretch")
        st.caption(f"Pre-filled from the {int(latest['Crop_Year'])} record. "
                   "Change values and press Predict Yield.")

    # Number inputs inside a form keep their last submitted values, so this always
    # predicts for what was last submitted (or the pre-filled record at first).
    user_input = {"Crop": crop, "Season": season, "State": state, "Area": area,
                  "Annual_Rainfall": rainfall, "Fertilizer": fertilizer,
                  "Pesticide": pesticide}
    with right:
        errors = du.validate_user_input(user_input)
        if errors:
            for message in errors:
                st.error(message)
            return
        try:
            prediction = max(du.predict_yield(model, user_input), 0.0)  # yield cannot be negative
        except ValueError:
            # e.g. a near-zero area makes the per-hectare amounts too large for the model
            st.error("The model cannot use these values: the per-hectare amounts are far "
                     "too large. Check the area and the totals.")
            return
        history = clean[(clean["Crop"] == crop) & (clean["State"] == state)
                        & (clean["Season"] == season)]
        crop_test = pred[pred["Crop"] == crop]

        with st.container(border=True):
            st.caption(f"Predicted yield · {selected}")
            st.title(f"{prediction:.2f} {UNIT}", anchor=False)
            r1, r2 = st.columns(2)
            if len(history) >= MIN_HISTORY:
                median = history[du.TARGET].median()
                r1.metric("Recorded median", f"{median:.2f} {UNIT}",
                          delta=f"{prediction - median:+.2f} vs median", delta_color="off",
                          help=f"Median of {len(history)} recorded years "
                               f"({history['Crop_Year'].min()}-{history['Crop_Year'].max()}) "
                               "for this crop, state and season. A comparison, not a guarantee.")
            else:
                r1.metric("Recorded median", "n/a",
                          help=f"Only {len(history)} recorded years; too few for a median.")
            if not crop_test.empty:
                error = np.sqrt(np.mean((crop_test["actual_yield"]
                                         - crop_test["pred_selected"]) ** 2))
                r2.metric(f"Test RMSE for {crop}", f"{error:.2f} {UNIT}",
                          help=f"Root mean squared error of {selected} on {len(crop_test)} "
                               f"{crop} records from the held-out years 2016-2020.")

        for message in du.input_warnings(user_input, metadata):
            st.warning(message)
        show(chart_prediction(history, clean[clean["Crop"] == crop], prediction,
                              crop, state, season))
        with st.expander("Model input (engineered features)"):
            st.dataframe(du.make_model_input(user_input).round(4), hide_index=True)
        st.caption("Conditional estimate for a state-level record under the values entered; "
                   "not a forecast, and no confidence interval is computed.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.title("Crop Yield Prediction", anchor=False)
    st.caption("INT234 Predictive Analytics · Project 30")

    missing = [p.relative_to(du.PROJECT_ROOT) for p in REQUIRED_FILES if not p.exists()]
    if missing:
        st.error("Trained artifacts are missing, so the dashboard cannot load yet.")
        st.markdown("Missing files:\n" + "\n".join(f"- `{p}`" for p in missing))
        st.markdown("Run the training script once from the project folder, then refresh:")
        st.code("python train.py", language="bash")
        st.stop()

    # st.navigation shows the four pages as a menu at the top; only the chosen
    # page function runs on each interaction.
    pages = [
        st.Page(overview_page, title="Overview", url_path="overview", default=True),
        st.Page(data_analysis_page, title="Data Analysis", url_path="data-analysis"),
        st.Page(model_performance_page, title="Model Performance",
                url_path="model-performance"),
        st.Page(predict_page, title="Predict Yield", url_path="predict-yield"),
    ]
    st.navigation(pages, position="top").run()


if __name__ == "__main__":
    main()
