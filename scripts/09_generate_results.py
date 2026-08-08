"""Generate tables and figures used in the final report."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import METRICS_DIR, PLOTS_DIR, TABLES_DIR

TARGET_ORDER = ["persistence", "attention_control", "life_satisfaction", "creative_self_efficacy"]

TARGET_LABELS = {
    "persistence": "Persistence",
    "attention_control": "Attention control",
    "life_satisfaction": "Life satisfaction",
    "creative_self_efficacy": "Creative self-efficacy",
}

OUTCOME_TO_TARGET = {
    "Persistence": "persistence",
    "Attention control": "attention_control",
    "Life satisfaction": "life_satisfaction",
    "Creative self-efficacy": "creative_self_efficacy",
}

FEATURE_SET_LABELS = {
    "controls_only": "Controls only",
    "digital_only": "Digital only",
    "controls_plus_digital": "Controls + digital",
}

DIGITAL_FEATURE_LABELS = {
    "weekday_gaming_level": "Weekday gaming",
    "weekend_gaming_level": "Weekend gaming",
    "weekday_social_network_browsing_level": "Weekday social-network browsing",
    "weekend_social_network_browsing_level": "Weekend social-network browsing",
    "weekday_internet_entertainment_level": "Weekday internet entertainment",
    "weekend_internet_entertainment_level": "Weekend internet entertainment",
    "weekday_practical_information_level": "Weekday practical information",
    "weekend_practical_information_level": "Weekend practical information",
    "weekday_social_communication_level": "Weekday social communication",
    "weekend_social_communication_level": "Weekend social communication",
    "weekday_tutorials_level": "Weekday tutorials",
    "weekend_tutorials_level": "Weekend tutorials",
    "weekday_content_creation_level": "Weekday content creation",
    "weekend_content_creation_level": "Weekend content creation",
}

def order_targets(data):
    result = data.copy()
    result["target"] = pd.Categorical(result["target"], categories=TARGET_ORDER, ordered=True)
    return result.sort_values("target").reset_index(drop=True)

def create_model_summary(model_metrics, feature_sets):
    ridge = model_metrics[model_metrics["model"] == "ridge"][
        ["target", "testing_rows", "baseline_mae", "mae", "rmse", "r2", "prediction_spearman"]
    ].rename(columns={
        "mae": "ridge_mae",
        "rmse": "ridge_rmse",
        "r2": "ridge_r2",
        "prediction_spearman": "ridge_prediction_spearman",
    })

    tree = model_metrics[model_metrics["model"] == "decision_tree"][
        ["target", "mae", "rmse", "r2", "prediction_spearman"]
    ].rename(columns={
        "mae": "tree_mae",
        "rmse": "tree_rmse",
        "r2": "tree_r2",
        "prediction_spearman": "tree_prediction_spearman",
    })

    summary = ridge.merge(tree, on="target", validate="one_to_one")
    summary["ridge_mae_improvement_vs_baseline_percent"] = (summary["baseline_mae"] - summary["ridge_mae"]) / summary["baseline_mae"] * 100

    feature_r2 = feature_sets.pivot(index="target", columns="feature_set", values="r2").reset_index()
    feature_r2 = feature_r2.rename(columns={
        "controls_only": "controls_only_r2",
        "digital_only": "digital_only_r2",
        "controls_plus_digital": "combined_r2",
    })

    gains = feature_sets[feature_sets["feature_set"] == "controls_plus_digital"][["target", "r2_gain_vs_controls"]]

    summary = summary.merge(feature_r2, on="target").merge(gains, on="target")
    summary.insert(1, "target_label", summary["target"].map(TARGET_LABELS))

    summary = order_targets(summary)
    numeric_columns = summary.select_dtypes(include="number").columns
    summary[numeric_columns] = summary[numeric_columns].round(4)

    return summary

def create_top_correlations(correlations, top_n=5):
    result = correlations.copy()
    result["target"] = result["outcome"].map(OUTCOME_TO_TARGET)
    result["absolute_correlation"] = result["spearman_correlation"].abs()

    result = result.sort_values(["target", "absolute_correlation"], ascending=[True, False])
    result = result.groupby("target", observed=True, group_keys=False).head(top_n).copy()
    result["correlation_rank"] = result.groupby("target", observed=True).cumcount() + 1
    result.insert(1, "target_label", result["target"].map(TARGET_LABELS))

    result["spearman_correlation"] = result["spearman_correlation"].round(4)
    result["absolute_correlation"] = result["absolute_correlation"].round(4)

    return order_targets(result)

def create_top_coefficients(feature_importance, top_n=5):
    ridge = feature_importance[feature_importance["model"] == "ridge"].copy()
    digital = ridge[ridge["feature"].str.startswith(("numeric__weekday_", "numeric__weekend_"))].copy()

    digital["feature_name"] = digital["feature"].str.replace("numeric__", "", regex=False)
    digital["feature_label"] = digital["feature_name"].map(DIGITAL_FEATURE_LABELS)
    digital["absolute_coefficient"] = digital["effect_value"].abs()

    digital = digital.sort_values(["target", "absolute_coefficient"], ascending=[True, False])
    digital = digital.groupby("target", observed=True, group_keys=False).head(top_n).copy()
    digital["digital_rank"] = digital.groupby("target", observed=True).cumcount() + 1
    digital.insert(1, "target_label", digital["target"].map(TARGET_LABELS))

    digital["effect_value"] = digital["effect_value"].round(4)
    digital["absolute_coefficient"] = digital["absolute_coefficient"].round(4)

    return order_targets(digital)

def create_key_findings(model_summary, correlations, coefficients):
    strongest_correlations = correlations[correlations["correlation_rank"] == 1][
        ["target", "predictor", "spearman_correlation", "complete_cases"]
    ].rename(columns={
        "predictor": "strongest_bivariate_predictor",
        "spearman_correlation": "strongest_spearman",
        "complete_cases": "correlation_complete_cases",
    })

    strongest_coefficients = coefficients[coefficients["digital_rank"] == 1][
        ["target", "feature_label", "effect_value"]
    ].rename(columns={
        "feature_label": "strongest_adjusted_digital_feature",
        "effect_value": "adjusted_ridge_coefficient",
    })

    findings = model_summary[
        ["target", "target_label", "testing_rows", "ridge_r2", "tree_r2",
         "controls_only_r2", "digital_only_r2", "combined_r2", "r2_gain_vs_controls"]
    ].copy()

    findings = findings.merge(strongest_correlations, on="target", how="left")
    findings = findings.merge(strongest_coefficients, on="target", how="left")

    return order_targets(findings)

def save_model_plot(summary):
    x = np.arange(len(summary))
    width = 0.36

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, summary["ridge_r2"], width, label="Ridge")
    plt.bar(x + width / 2, summary["tree_r2"], width, label="Decision tree")
    plt.xticks(x, summary["target_label"], rotation=20, ha="right")
    plt.ylabel(r"Test $R^2$")
    plt.title("Predictive Performance by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "report_model_r2_comparison.png", dpi=250)
    plt.close()

def save_feature_set_plot(feature_sets):
    pivot = feature_sets.pivot(index="target", columns="feature_set", values="r2").reindex(TARGET_ORDER)
    x = np.arange(len(pivot))
    width = 0.25

    plt.figure(figsize=(11, 6))
    plt.bar(x - width, pivot["controls_only"], width, label=FEATURE_SET_LABELS["controls_only"])
    plt.bar(x, pivot["digital_only"], width, label=FEATURE_SET_LABELS["digital_only"])
    plt.bar(x + width, pivot["controls_plus_digital"], width, label=FEATURE_SET_LABELS["controls_plus_digital"])
    plt.xticks(x, [TARGET_LABELS[target] for target in pivot.index], rotation=20, ha="right")
    plt.ylabel(r"Test $R^2$")
    plt.title("Predictive Performance by Feature Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "report_feature_set_r2_comparison.png", dpi=250)
    plt.close()

def save_correlation_plot(correlations):
    plot_data = correlations.sort_values("absolute_correlation", ascending=False).head(12).copy()
    plot_data["label"] = plot_data["predictor"] + " -> " + plot_data["outcome"]
    plot_data = plot_data.sort_values("spearman_correlation")

    plt.figure(figsize=(11, 8))
    plt.barh(plot_data["label"], plot_data["spearman_correlation"])
    plt.axvline(0, linewidth=0.8)
    plt.xlabel("Spearman correlation")
    plt.title("Strongest Digital-Outcome Associations")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "report_strongest_correlations.png", dpi=250)
    plt.close()

def save_coefficient_plots(coefficients):
    for target in TARGET_ORDER:
        plot_data = coefficients[coefficients["target"] == target].sort_values("effect_value")

        if plot_data.empty:
            continue

        plt.figure(figsize=(9, 6))
        plt.barh(plot_data["feature_label"], plot_data["effect_value"])
        plt.axvline(0, linewidth=0.8)
        plt.xlabel("Standardized Ridge coefficient")
        plt.title("Top Adjusted Digital Associations: " + TARGET_LABELS[target])
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"report_top_digital_coefficients_{target}.png", dpi=250)
        plt.close()

def main():
    model_metrics = pd.read_csv(METRICS_DIR / "model_metrics.csv")
    feature_sets = pd.read_csv(METRICS_DIR / "feature_set_comparison.csv")
    correlations = pd.read_csv(TABLES_DIR / "digital_outcome_correlations.csv")
    feature_importance = pd.read_csv(TABLES_DIR / "model_feature_importance.csv")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    model_summary = create_model_summary(model_metrics, feature_sets)
    top_correlations = create_top_correlations(correlations)
    top_coefficients = create_top_coefficients(feature_importance)
    key_findings = create_key_findings(model_summary, top_correlations, top_coefficients)

    model_summary.to_csv(TABLES_DIR / "report_model_summary.csv", index=False)
    top_correlations.to_csv(TABLES_DIR / "report_top_correlations.csv", index=False)
    top_coefficients.to_csv(TABLES_DIR / "report_top_digital_coefficients.csv", index=False)
    key_findings.to_csv(TABLES_DIR / "report_key_findings.csv", index=False)

    save_model_plot(model_summary)
    save_feature_set_plot(feature_sets)
    save_correlation_plot(top_correlations)
    save_coefficient_plots(top_coefficients)

    print("\nReport model summary:")
    print(model_summary[["target_label", "testing_rows", "ridge_r2", "tree_r2", "controls_only_r2", "digital_only_r2", "combined_r2", "r2_gain_vs_controls"]].to_string(index=False))

    print("\nStrongest adjusted digital feature:")
    print(top_coefficients[top_coefficients["digital_rank"] == 1][["target_label", "feature_label", "effect_value"]].to_string(index=False))

    print(f"\nReport tables saved to: {TABLES_DIR}")
    print(f"Report figures saved to: {PLOTS_DIR}")

if __name__ == "__main__":
    main()