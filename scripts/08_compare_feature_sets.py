"""Compare Ridge models using different feature sets."""

from pathlib import Path
import sys
import pandas as pd
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METRICS_DIR, MODEL_DATA_PATH
from src.modeling import (
    ALL_CATEGORICAL_PREDICTORS,
    ALL_NUMERIC_PREDICTORS,
    CONTROL_CATEGORICAL_PREDICTORS,
    CONTROL_NUMERIC_PREDICTORS,
    DIGITAL_CATEGORICAL_PREDICTORS,
    DIGITAL_NUMERIC_PREDICTORS,
    TARGETS,
    build_pipeline,
    calculate_metrics,
    create_school_split,
    prepare_target_data,
    validate_columns,
)

FEATURE_SETS = {
    "controls_only": (CONTROL_NUMERIC_PREDICTORS, CONTROL_CATEGORICAL_PREDICTORS),
    "digital_only": (DIGITAL_NUMERIC_PREDICTORS, DIGITAL_CATEGORICAL_PREDICTORS),
    "controls_plus_digital": (ALL_NUMERIC_PREDICTORS, ALL_CATEGORICAL_PREDICTORS),
}

def main():
    if not MODEL_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {MODEL_DATA_PATH}")

    data = pd.read_parquet(MODEL_DATA_PATH)
    print(f"Loaded {data.shape[0]:,} rows and {data.shape[1]} columns.")

    validate_columns(data)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    for target_name, target_column in TARGETS.items():
        print(f"\nTarget: {target_name}")

        # Use the same rows and train-test split for all three feature sets.
        model_data = prepare_target_data(data, target_column)
        train_indices, test_indices = create_school_split(model_data, target_column)

        y = model_data[target_column].astype(float)
        y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

        for feature_set, (numeric_predictors, categorical_predictors) in FEATURE_SETS.items():
            predictors = numeric_predictors + categorical_predictors

            X = model_data[predictors]
            X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]

            print(f"Training {feature_set} with {len(predictors)} predictors")

            pipeline = build_pipeline(Ridge(alpha=1.0, solver="lsqr"), numeric_predictors, categorical_predictors)
            pipeline.fit(X_train, y_train)

            metrics = calculate_metrics(y_test, pipeline.predict(X_test))

            records.append({
                "target": target_name,
                "feature_set": feature_set,
                "raw_predictor_count": len(predictors),
                "total_rows": len(model_data),
                "training_rows": len(train_indices),
                "testing_rows": len(test_indices),
                **metrics,
            })

            print(f"R²: {metrics['r2']:.4f}, MAE: {metrics['mae']:.4f}")

    comparison = pd.DataFrame(records)

    controls = comparison[comparison["feature_set"] == "controls_only"][["target", "mae", "r2"]]
    controls = controls.rename(columns={"mae": "controls_mae", "r2": "controls_r2"})

    comparison = comparison.merge(controls, on="target", how="left", validate="many_to_one")
    comparison["r2_gain_vs_controls"] = comparison["r2"] - comparison["controls_r2"]
    comparison["mae_reduction_vs_controls_percent"] = (
        (comparison["controls_mae"] - comparison["mae"]) / comparison["controls_mae"] * 100
    )

    output_path = METRICS_DIR / "feature_set_comparison.csv"
    comparison.to_csv(output_path, index=False)

    print("\nFeature-set comparison:")
    print(comparison[["target", "feature_set", "mae", "r2", "prediction_spearman", "r2_gain_vs_controls", "mae_reduction_vs_controls_percent"]].to_string(index=False))
    print(f"\nSaved to: {output_path}")

if __name__ == "__main__":
    main()