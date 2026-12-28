"""Shared data logic for the INT234 Crop Yield Prediction project.

Both ``train.py`` (offline training) and ``app.py`` (Streamlit dashboard) import
this module, so the cleaning rules, the engineered features and the model input
schema are defined in exactly one place.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (relative to this file, so the project works on any machine)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "crop_yield.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_crop_yield.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

DATASET_URL = "https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
TARGET = "Yield"
TARGET_UNIT = "t/ha"  # tonnes per hectare (Production in tonnes / Area in hectares)

CATEGORICAL_COLUMNS = ["Crop", "Season", "State"]
NUMERIC_COLUMNS = ["Crop_Year", "Area", "Production", "Annual_Rainfall",
                   "Fertilizer", "Pesticide", "Yield"]

# What a user types into the prediction form (original, un-engineered values).
RAW_INPUT_COLUMNS = ["Crop", "Season", "State", "Area",
                     "Annual_Rainfall", "Fertilizer", "Pesticide"]

# What the fitted pipeline actually receives.
CATEGORICAL_FEATURES = ["Crop", "Season", "State"]
NUMERIC_FEATURES = ["Annual_Rainfall", "log_area",
                    "fertilizer_per_hectare", "pesticide_per_hectare"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Never allowed as model inputs: Production is the numerator of Yield (leakage),
# and Yield is the target itself.
LEAKAGE_COLUMNS = ["Production", "Yield"]

# ---------------------------------------------------------------------------
# Cleaning rules (documented in data/README.md)
# ---------------------------------------------------------------------------
# Official Indian crop statistics do not report these crops in tonnes, so their
# "yield" is not in t/ha and cannot be pooled with the other crops.
NON_TONNE_CROPS = {
    "Coconut": "nuts",
    "Cotton(lint)": "bales of 170 kg",
    "Jute": "bales of 180 kg",
    "Mesta": "bales of 180 kg",
    "Sannhamp": "bales of 180 kg",
}
# An aggregate of several oilseed crops, not one crop.
AGGREGATE_CROPS = ["Oilseeds total"]

# Yield is documented as Production / Area. A row whose Yield differs from
# Production / Area by more than 2x is treated as an inconsistent label.
YIELD_RATIO_MIN = 0.5
YIELD_RATIO_MAX = 2.0

# A state-level average yield more than 10x the crop's median is physically
# implausible (e.g. maize at 989 t/ha) and indicates a data-entry/unit error.
IMPLAUSIBLE_YIELD_FACTOR = 10

# Chronological split: the latest five crop years (2016-2020, about 20% of the
# 1997-2020 span) are held out as the test set. The crop medians used by the
# implausible-yield rule are computed from earlier years only, so no test-period
# outcome influences cleaning.
TEST_START_YEAR = 2016

# MAPE is only computed where the actual yield is at least this value,
# because dividing by near-zero yields makes percentage errors explode.
MAPE_MIN_ACTUAL = 0.1


def load_data(path=RAW_DATA_PATH):
    """Read the raw CSV, with a helpful message if it has not been downloaded."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download crop_yield.csv from "
            f"{DATASET_URL} and place it in data/raw/ (see data/README.md)."
        )
    return pd.read_csv(path)


def _clean_label(series):
    """Strip outer spaces and collapse repeated inner spaces in a text column."""
    return series.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def clean_data(raw_df):
    """Clean the raw data and return (cleaned_df, report).

    Every rule is applied in a fixed order and the number of rows removed by
    each rule is stored in ``report`` so it can be shown in the dashboard.
    """
    df = raw_df.copy()
    report = {
        "raw_rows": int(len(df)),
        "raw_columns": list(df.columns),
        "missing_values_raw": {c: int(v) for c, v in df.isna().sum().items()},
        "steps": [],
    }

    def log_step(name, before, reason):
        report["steps"].append({
            "step": name,
            "rows_removed": int(before - len(df)),
            "rows_remaining": int(len(df)),
            "reason": reason,
        })

    # 1. Tidy category labels, e.g. "Kharif     " -> "Kharif".
    for col in CATEGORICAL_COLUMNS:
        df[col] = _clean_label(df[col])

    # 2. Convert numeric columns safely and count values that failed to convert.
    conversion_failures = {}
    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        conversion_failures[col] = int(converted.isna().sum() - df[col].isna().sum())
        df[col] = converted
    report["numeric_conversion_failures"] = conversion_failures

    # 3. Exact duplicate rows.
    before = len(df)
    df = df.drop_duplicates()
    log_step("exact_duplicates", before, "Identical rows (all 10 columns equal).")

    # Duplicate keys are only reported, never silently aggregated.
    key = ["Crop", "Crop_Year", "Season", "State"]
    report["duplicate_keys_after_dedup"] = int(df.duplicated(key).sum())

    # 4. Rows without a usable target or required inputs.
    before = len(df)
    df = df.dropna(subset=NUMERIC_COLUMNS + CATEGORICAL_COLUMNS)
    log_step("missing_values", before, "Missing target or required input.")

    # 5. Area is the denominator of yield, so it must be positive.
    before = len(df)
    df = df[df["Area"] > 0]
    log_step("nonpositive_area", before, "Area <= 0 cannot define a yield.")

    # 6. Keep only crops whose yield is genuinely in tonnes per hectare.
    before = len(df)
    df = df[~df["Crop"].isin(list(NON_TONNE_CROPS) + AGGREGATE_CROPS)]
    log_step("non_tonne_or_aggregate_crops", before,
             "Coconut (nuts) and Cotton/Jute/Mesta/Sannhamp (bales) are not in t/ha; "
             "'Oilseeds total' is an aggregate, not a crop.")

    # 7. Zero yield / zero production in a whole-state total is far more likely
    #    to be unreported production than a genuine state-wide crop failure.
    before = len(df)
    df = df[(df["Yield"] > 0) & (df["Production"] > 0)]
    log_step("zero_yield_or_production", before,
             "State-level zero production treated as unreported, not as a verified failure.")

    # 8. Yield must agree (within 2x) with the documented definition Production / Area.
    ratio = df["Yield"] / (df["Production"] / df["Area"])
    before = len(df)
    df = df[(ratio >= YIELD_RATIO_MIN) & (ratio <= YIELD_RATIO_MAX)]
    log_step("yield_inconsistent_with_production_area", before,
             f"Yield / (Production / Area) outside [{YIELD_RATIO_MIN}, {YIELD_RATIO_MAX}].")

    # 9. Physically implausible yields (more than 10x the crop's median).
    #    Medians come from training years only; a crop with no training rows
    #    cannot be judged, so its rows are kept (limit = infinity).
    train_medians = df[df["Crop_Year"] < TEST_START_YEAR].groupby("Crop")["Yield"].median()
    limit = df["Crop"].map(IMPLAUSIBLE_YIELD_FACTOR * train_medians).fillna(np.inf)
    before = len(df)
    df = df[df["Yield"] <= limit]
    log_step("implausible_yield", before,
             f"Yield > {IMPLAUSIBLE_YIELD_FACTOR} x the crop's median yield "
             f"(median from training years < {TEST_START_YEAR}).")

    df = df.sort_values(["Crop_Year", "State", "Crop", "Season"]).reset_index(drop=True)
    df["Crop_Year"] = df["Crop_Year"].astype(int)
    report["clean_rows"] = int(len(df))
    report["rows_removed_total"] = int(report["raw_rows"] - len(df))
    return df, report


def engineer_features(df):
    """Add the three engineered features used by the model.

    The same function is used for training rows and for a single form input,
    so the model always receives features computed in the same way.

    * log_area               = ln(1 + Area)        -> reduces the strong skew of area
    * fertilizer_per_hectare = Fertilizer / Area   -> kg of fertilizer per hectare
    * pesticide_per_hectare  = Pesticide / Area    -> kg of pesticide per hectare

    Invalid inputs (area <= 0 or negative amounts) become NaN instead of
    producing infinite or negative values; the pipeline imputer handles NaN.
    """
    out = df.copy()
    area = pd.to_numeric(out["Area"], errors="coerce")
    fertilizer = pd.to_numeric(out["Fertilizer"], errors="coerce")
    pesticide = pd.to_numeric(out["Pesticide"], errors="coerce")

    valid_area = area.where(area > 0)
    out["log_area"] = np.log1p(valid_area)
    out["fertilizer_per_hectare"] = fertilizer.where(fertilizer >= 0) / valid_area
    out["pesticide_per_hectare"] = pesticide.where(pesticide >= 0) / valid_area
    return out


def validate_user_input(user_input):
    """Return a list of error messages for a prediction input (empty = valid)."""
    errors = []
    for col in RAW_INPUT_COLUMNS:
        if col not in user_input or user_input[col] is None:
            errors.append(f"{col} is missing.")
    if errors:
        return errors

    for col in CATEGORICAL_FEATURES:
        if not str(user_input[col]).strip():
            errors.append(f"{col} must not be empty.")

    for col in ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]:
        try:
            value = float(user_input[col])
        except (TypeError, ValueError):
            errors.append(f"{col} must be a number.")
            continue
        if not np.isfinite(value):
            errors.append(f"{col} must be a finite number.")
        elif col == "Area" and value <= 0:
            errors.append("Area must be greater than 0 hectares.")
        elif value < 0:
            errors.append(f"{col} cannot be negative.")
    return errors


def make_model_input(user_input):
    """Turn one raw form input (dict) into the one-row feature table the model expects."""
    errors = validate_user_input(user_input)
    if errors:
        raise ValueError(" ".join(errors))
    row = pd.DataFrame([{col: user_input[col] for col in RAW_INPUT_COLUMNS}])
    for col in CATEGORICAL_FEATURES:
        row[col] = _clean_label(row[col])
    row = engineer_features(row)
    return row[MODEL_FEATURES]


def predict_yield(model, user_input):
    """Predict yield (t/ha) for one raw input using the saved fitted pipeline."""
    features = make_model_input(user_input)
    return float(model.predict(features)[0])


def input_warnings(user_input, metadata):
    """Warn when an input is outside what the model saw during training."""
    warnings = []
    features = engineer_features(pd.DataFrame([user_input])).iloc[0]

    known = metadata["known_categories"]
    for col in CATEGORICAL_FEATURES:
        if user_input[col] not in known[col]:
            warnings.append(f"{col} '{user_input[col]}' was not seen in training; "
                            "the model ignores it, so the estimate is less reliable.")

    combo = f"{user_input['Crop']} | {user_input['State']} | {user_input['Season']}"
    if combo not in metadata["known_combinations"]:
        warnings.append("This crop-state-season combination does not occur in the "
                        "training years, so the estimate is an extrapolation.")

    labels = {"Area": "Area", "Annual_Rainfall": "Annual rainfall",
              "fertilizer_per_hectare": "Fertilizer per hectare",
              "pesticide_per_hectare": "Pesticide per hectare"}
    for col, label in labels.items():
        value = user_input[col] if col in user_input else features[col]
        low, high = metadata["numeric_ranges"][col]
        if value < low or value > high:
            warnings.append(f"{label} = {value:,.2f} is outside the training range "
                            f"[{low:,.2f}, {high:,.2f}].")
    return warnings
