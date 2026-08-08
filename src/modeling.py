"""Shared modelling configuration and helper functions."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
MAX_ROWS_PER_TARGET = 250_000

TARGETS = {
    "persistence": "PERSEVAGR",
    "attention_control": "attention_control_from_distraction",
    "life_satisfaction": "LIFESAT",
    "creative_self_efficacy": "CREATEFF",
}

DIGITAL_NUMERIC_PREDICTORS = [
    "weekday_gaming_level",
    "weekday_social_network_browsing_level",
    "weekday_internet_entertainment_level",
    "weekday_practical_information_level",
    "weekday_social_communication_level",
    "weekday_tutorials_level",
    "weekday_content_creation_level",
    "weekend_gaming_level",
    "weekend_social_network_browsing_level",
    "weekend_internet_entertainment_level",
    "weekend_practical_information_level",
    "weekend_social_communication_level",
    "weekend_tutorials_level",
    "weekend_content_creation_level",
    "DIGDVPOL",
    "DIGPREP",
]

DIGITAL_CATEGORICAL_PREDICTORS = [
    "ST250Q02JA",
    "ST250Q04JA",
    "ST250Q05JA",
    "IC176Q01JA",
    "IC176Q02JA",
    "IC176Q03JA",
    "IC176Q04JA",
    "IC176Q05JA",
    "IC176Q06JA",
    "IC176Q07JA",
    "IC176Q08JA",
    "IC174Q01JA",
    "IC174Q07JA",
    "IC174Q08JA",
    "IC174Q09JA",
    "IC174Q10JA",
    "ST322Q01JA",
    "ST322Q02JA",
    "ST322Q03JA",
    "ST322Q04JA",
    "ST322Q06JA",
    "ST322Q07JA",
    "IC179Q01JA",
    "IC179Q03JA",
    "IC179Q04JA",
    "IC179Q05JA",
    "IC179Q06JA",
    "IC180Q02JA",
    "IC180Q03JA",
    "IC180Q07JA",
    "IC180Q08JA",
    "IC182Q01JA",
    "IC182Q02JA",
    "IC182Q03JA",
    "SC190Q09JA",
]

CONTROL_NUMERIC_PREDICTORS = [
    "AGE",
    "GRADE",
    "ESCS",
    "SCHSIZE",
    "STRATIO",
    "NEGSCLIM",
    "STUBEHA",
    "OPENCUL",
]

CONTROL_CATEGORICAL_PREDICTORS = ["CNT", "ST004D01T", "IMMIG"]

ALL_NUMERIC_PREDICTORS = DIGITAL_NUMERIC_PREDICTORS + CONTROL_NUMERIC_PREDICTORS
ALL_CATEGORICAL_PREDICTORS = DIGITAL_CATEGORICAL_PREDICTORS + CONTROL_CATEGORICAL_PREDICTORS
ALL_PREDICTORS = ALL_NUMERIC_PREDICTORS + ALL_CATEGORICAL_PREDICTORS

def validate_columns(data):
    required = set(ALL_PREDICTORS + list(TARGETS.values()) + ["CNTSCHID"])
    missing = sorted(required - set(data.columns))

    if missing:
        raise ValueError("Required modelling columns were not found:\n" + "\n".join(missing))

def prepare_target_data(data, target):
    required_columns = ALL_PREDICTORS + [target, "CNTSCHID"]
    model_data = data[required_columns].copy()

    model_data[target] = pd.to_numeric(model_data[target], errors="coerce")
    model_data = model_data.dropna(subset=[target])

    if len(model_data) > MAX_ROWS_PER_TARGET:
        model_data = model_data.sample(n=MAX_ROWS_PER_TARGET, random_state=RANDOM_STATE)

    for col in ALL_NUMERIC_PREDICTORS:
        model_data[col] = pd.to_numeric(model_data[col], errors="coerce")

    for col in ALL_CATEGORICAL_PREDICTORS:
        model_data[col] = model_data[col].astype("object").where(model_data[col].notna(), np.nan)

    return model_data

def create_school_split(model_data, target):
    groups = (
        model_data["CNT"].astype("string").fillna("UNKNOWN")
        + "::"
        + model_data["CNTSCHID"].astype("string").fillna("UNKNOWN")
    )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_indices, test_indices = next(splitter.split(model_data, model_data[target], groups=groups))

    return train_indices, test_indices

def build_pipeline(estimator, numeric_predictors, categorical_predictors):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_predictors),
        ("categorical", categorical_pipeline, categorical_predictors),
    ], sparse_threshold=1.0)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", clone(estimator)),
    ])

def calculate_metrics(y_true, predictions):
    y_array = np.asarray(y_true, dtype=float)
    prediction_array = np.asarray(predictions, dtype=float)

    valid = np.isfinite(y_array) & np.isfinite(prediction_array)
    valid_y = y_array[valid]
    valid_predictions = prediction_array[valid]

    if len(valid_y) < 2 or np.unique(valid_y).size < 2 or np.unique(valid_predictions).size < 2:
        correlation = np.nan
    else:
        correlation = spearmanr(valid_y, valid_predictions).statistic

    return {
        "mae": mean_absolute_error(valid_y, valid_predictions),
        "rmse": np.sqrt(mean_squared_error(valid_y, valid_predictions)),
        "r2": r2_score(valid_y, valid_predictions),
        "prediction_spearman": correlation,
    }

def extract_feature_importance(pipeline, target_name, model_name):
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "coef_"):
        effect_values = np.asarray(estimator.coef_).ravel()
        importance_values = np.abs(effect_values)

    elif hasattr(estimator, "feature_importances_"):
        effect_values = np.asarray(estimator.feature_importances_)
        importance_values = effect_values.copy()

    else:
        return pd.DataFrame()

    importance = pd.DataFrame({
        "target": target_name,
        "model": model_name,
        "feature": feature_names,
        "effect_value": effect_values,
        "importance": importance_values,
    })

    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    importance["rank"] = importance.index + 1

    return importance