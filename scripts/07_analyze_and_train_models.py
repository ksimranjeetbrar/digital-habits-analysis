"""Train and evaluate models for the four student outcomes."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METRICS_DIR, MODEL_DATA_PATH, TABLES_DIR
from src.modeling import (
    ALL_CATEGORICAL_PREDICTORS,
    ALL_NUMERIC_PREDICTORS,
    ALL_PREDICTORS,
    RANDOM_STATE,
    TARGETS,
    build_pipeline,
    calculate_metrics,
    create_school_split,
    extract_feature_importance,
    prepare_target_data,
    validate_columns,
)

MODELS = {
    "ridge": Ridge(alpha=1.0, solver="lsqr"),
    "decision_tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=500, random_state=RANDOM_STATE),
}

def main():
    if not MODEL_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {MODEL_DATA_PATH}")

    data = pd.read_parquet(MODEL_DATA_PATH)
    print(f"Loaded {data.shape[0]:,} rows and {data.shape[1]} columns.")

    validate_columns(data)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    metric_records = []
    importance_tables = []

    for target_name, target_column in TARGETS.items():
        print(f"\nTarget: {target_name}")

        model_data = prepare_target_data(data, target_column)
        train_indices, test_indices = create_school_split(model_data, target_column)

        X = model_data[ALL_PREDICTORS]
        y = model_data[target_column].astype(float)

        X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
        y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

        test_schools = model_data.iloc[test_indices][["CNT", "CNTSCHID"]].drop_duplicates().shape[0]
        baseline_mae = calculate_metrics(y_test, np.full(len(y_test), y_train.mean()))["mae"]

        print(f"Usable rows: {len(model_data):,}")
        print(f"Training rows: {len(X_train):,}")
        print(f"Testing rows: {len(X_test):,}")

        for model_name, estimator in MODELS.items():
            print(f"\nTraining {model_name}...")

            pipeline = build_pipeline(estimator, ALL_NUMERIC_PREDICTORS, ALL_CATEGORICAL_PREDICTORS)
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)
            metrics = calculate_metrics(y_test, predictions)

            metric_records.append({
                "target": target_name,
                "target_column": target_column,
                "model": model_name,
                "total_rows": len(model_data),
                "training_rows": len(X_train),
                "testing_rows": len(X_test),
                "testing_schools": test_schools,
                "baseline_mae": baseline_mae,
                **metrics,
            })

            importance = extract_feature_importance(pipeline, target_name, model_name)
            if not importance.empty:
                importance_tables.append(importance)

            print(f"MAE: {metrics['mae']:.4f}")
            print(f"RMSE: {metrics['rmse']:.4f}")
            print(f"R2: {metrics['r2']:.4f}")

    metrics = pd.DataFrame(metric_records)
    metrics.to_csv(METRICS_DIR / "model_metrics.csv", index=False)

    if importance_tables:
        pd.concat(importance_tables, ignore_index=True).to_csv(TABLES_DIR / "model_feature_importance.csv", index=False)

    print("\nModel comparison:")
    print(metrics[["target", "model", "baseline_mae", "mae", "rmse", "r2", "prediction_spearman"]].to_string(index=False))

if __name__ == "__main__":
    main()