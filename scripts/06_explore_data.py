"""Explore relationships between digital habits and student outcomes."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_DATA_PATH, PLOTS_DIR, TABLES_DIR

DIGITAL_PREDICTORS = {
    "Weekday social-network browsing": "weekday_social_network_browsing_level",
    "Weekend social-network browsing": "weekend_social_network_browsing_level",
    "Weekday social communication": "weekday_social_communication_level",
    "Weekend social communication": "weekend_social_communication_level",
    "Weekday gaming": "weekday_gaming_level",
    "Weekend gaming": "weekend_gaming_level",
    "Weekday internet entertainment": "weekday_internet_entertainment_level",
    "Weekend internet entertainment": "weekend_internet_entertainment_level",
    "Weekday tutorials": "weekday_tutorials_level",
    "Weekend tutorials": "weekend_tutorials_level",
    "Weekday content creation": "weekday_content_creation_level",
    "Weekend content creation": "weekend_content_creation_level",
}

OUTCOMES = {
    "Persistence": "PERSEVAGR",
    "Attention control": "attention_control_from_distraction",
    "Life satisfaction": "LIFESAT",
    "Creative self-efficacy": "CREATEFF",
}

DIGITAL_LEVEL_LABELS = {
    0: "No time",
    1: "<1 hour",
    2: "1-3 hours",
    3: "3-5 hours",
    4: "5-7 hours",
    5: ">7 hours",
}

def create_correlations(data):
    records = []

    for predictor_name, predictor in DIGITAL_PREDICTORS.items():
        for outcome_name, outcome in OUTCOMES.items():
            pair = data[[predictor, outcome]].dropna()
            correlation = pair[predictor].corr(pair[outcome], method="spearman")

            records.append({
                "predictor": predictor_name,
                "outcome": outcome_name,
                "complete_cases": len(pair),
                "spearman_correlation": correlation,
            })

    result = pd.DataFrame(records)
    return result.sort_values("spearman_correlation", key=abs, ascending=False)

def create_correlation_heatmap(correlations):
    heatmap = correlations.pivot(index="predictor", columns="outcome",  values="spearman_correlation")
    heatmap = heatmap.reindex(index=DIGITAL_PREDICTORS.keys(), columns=OUTCOMES.keys())

    max_abs = heatmap.abs().max().max()

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(heatmap, cmap="coolwarm", vmin=-max_abs, vmax=max_abs, aspect="auto")

    ax.set_xticks(range(len(heatmap.columns)))
    ax.set_xticklabels(heatmap.columns, rotation=25, ha="right")

    ax.set_yticks(range(len(heatmap.index)))
    ax.set_yticklabels(heatmap.index)

    for row in range(len(heatmap.index)):
        for col in range(len(heatmap.columns)):
            value = heatmap.iloc[row, col]
            if pd.notna(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Spearman correlation")

    ax.set_title("Digital Habits and Student Outcomes")
    ax.set_xlabel("Student outcome")
    ax.set_ylabel("Digital activity")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "digital_outcome_correlation_heatmap.png", dpi=200)
    plt.close()

def create_social_media_summary(data):
    contexts = {
        "Weekday": "weekday_social_network_browsing_level",
        "Weekend": "weekend_social_network_browsing_level",
    }

    summaries = []

    for context, predictor in contexts.items():
        grouped = data.groupby(predictor, observed=True).agg(
            total_students=(predictor, "size"),
            persistence_count=("PERSEVAGR", "count"),
            persistence_mean=("PERSEVAGR", "mean"),
            attention_count=("attention_control_from_distraction", "count"),
            attention_mean=("attention_control_from_distraction", "mean"),
            life_satisfaction_count=("LIFESAT", "count"),
            life_satisfaction_mean=("LIFESAT", "mean"),
            creativity_count=("CREATEFF", "count"),
            creativity_mean=("CREATEFF", "mean"),
        ).reset_index()

        grouped = grouped.rename(columns={predictor: "digital_level"})
        grouped.insert(0, "context", context)
        grouped["digital_level_label"] = grouped["digital_level"].map(DIGITAL_LEVEL_LABELS)
        summaries.append(grouped)

    return pd.concat(summaries, ignore_index=True)

def create_social_media_plots(summary):
    plot_columns = {
        "Persistence": "persistence_mean",
        "Attention control": "attention_mean",
        "Life satisfaction": "life_satisfaction_mean",
        "Creative self-efficacy": "creativity_mean",
    }

    for context in ["Weekday", "Weekend"]:
        context_data = summary[summary["context"] == context].sort_values("digital_level")

        for outcome, column in plot_columns.items():
            plt.figure(figsize=(8, 5))
            plt.plot(context_data["digital_level"], context_data[column], marker="o")
            plt.xticks(context_data["digital_level"], context_data["digital_level_label"], rotation=25, ha="right")
            plt.xlabel(f"{context} social-network browsing")
            plt.ylabel(f"Mean {outcome.lower()}")
            plt.title(f"{outcome} by {context.lower()} social-network browsing")
            plt.tight_layout()

            filename = outcome.lower().replace(" ", "_") + f"_by_{context.lower()}_social_media.png"
            plt.savefig(PLOTS_DIR / filename, dpi=200)
            plt.close()

def main():
    if not MODEL_DATA_PATH.exists():
        raise FileNotFoundError(f"Processed data not found: {MODEL_DATA_PATH}")

    data = pd.read_parquet(MODEL_DATA_PATH)
    print(f"Loaded {data.shape[0]:,} rows and {data.shape[1]} columns.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    correlations = create_correlations(data)
    correlations.to_csv(TABLES_DIR / "digital_outcome_correlations.csv", index=False)

    create_correlation_heatmap(correlations)

    summary = create_social_media_summary(data)
    summary.to_csv(TABLES_DIR / "social_media_group_summary.csv", index=False)

    create_social_media_plots(summary)

    print("\nStrongest digital-outcome correlations:")
    print(correlations.head(15).to_string(index=False))

if __name__ == "__main__":
    main()