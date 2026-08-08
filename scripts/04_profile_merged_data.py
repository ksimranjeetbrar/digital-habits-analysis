"""Profile the merged dataset before cleaning."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MERGED_DATA_PATH, TABLES_DIR

QUESTIONNAIRE_COLUMNS = ["Option_ICTQ", "Option_WBQ", "Option_CT"]
MAX_CATEGORIES = 25

def create_column_profile(data):
    records = []

    for col in data.columns:
        series = data[col]
        values = series.dropna().astype("string").drop_duplicates().head(5)

        records.append({
            "column": col,
            "dtype": str(series.dtype),
            "non_missing_count": int(series.notna().sum()),
            "missing_count": int(series.isna().sum()),
            "missing_percent": series.isna().mean() * 100,
            "unique_non_missing": int(series.nunique(dropna=True)),
            "sample_values": " | ".join(values),
        })

    return pd.DataFrame(records).sort_values("missing_percent", ascending=False)

def create_response_categories(data, profile):
    columns = profile.loc[
        (profile["unique_non_missing"] > 0) &
        (profile["unique_non_missing"] <= MAX_CATEGORIES),
        "column"
    ]

    records = []

    for col in columns:
        counts = data[col].value_counts(dropna=False)

        for value, count in counts.items():
            records.append({
                "column": col,
                "value": "<MISSING>" if pd.isna(value) else str(value),
                "count": int(count),
                "percent": count / len(data) * 100,
            })

    return pd.DataFrame(records)

def create_questionnaire_coverage(data):
    records = []

    for col in QUESTIONNAIRE_COLUMNS:
        counts = data[col].value_counts(dropna=False)

        for value, count in counts.items():
            records.append({
                "questionnaire_column": col,
                "value": "<MISSING>" if pd.isna(value) else str(value),
                "count": int(count),
                "percent": count / len(data) * 100,
            })

    return pd.DataFrame(records)

def create_analysis_samples(data):
    digital_columns = [
        "IC177Q01JA", "IC177Q02JA", "IC177Q03JA", "IC177Q04JA",
        "IC177Q05JA", "IC177Q06JA", "IC177Q07JA"
    ]

    targets = {
        "persistence_index": "PERSEVAGR",
        "finish_boring_tasks": "ST307Q03JA",
        "quit_long_homework": "ST307Q07JA",
        "give_up_easily": "ST307Q10JA",
        "easily_distracted": "ST309Q02JA",
        "life_satisfaction": "LIFESAT",
        "experienced_wellbeing": "EXPWB",
        "creative_self_efficacy": "CREATEFF",
        "creativity_openness": "CREATOPN",
    }

    has_any_digital = data[digital_columns].notna().any(axis=1)
    has_all_digital = data[digital_columns].notna().all(axis=1)
    ict_participant = data["Option_ICTQ"].astype("string").eq("Yes").fillna(False)

    records = []

    for name, target in targets.items():
        available = data[target].notna()

        records.append({
            "analysis": name,
            "target_column": target,
            "target_non_missing": int(available.sum()),
            "target_and_ict_questionnaire": int((available & ict_participant).sum()),
            "target_and_any_core_digital": int((available & has_any_digital).sum()),
            "target_and_all_core_digital": int((available & has_all_digital).sum()),
        })

    return pd.DataFrame(records)

def main():
    if not MERGED_DATA_PATH.exists():
        raise FileNotFoundError(f"Merged dataset not found: {MERGED_DATA_PATH}")

    data = pd.read_parquet(MERGED_DATA_PATH)
    print(f"Loaded {data.shape[0]:,} rows and {data.shape[1]} columns.")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    overview = pd.DataFrame({
        "metric": ["rows", "columns", "unique_students", "unique_schools", "unique_countries"],
        "value": [
            len(data),
            data.shape[1],
            data["CNTSTUID"].nunique(),
            data[["CNT", "CNTSCHID"]].drop_duplicates().shape[0],
            data["CNT"].nunique(),
        ],
    })

    profile = create_column_profile(data)
    response_categories = create_response_categories(data, profile)
    questionnaire_coverage = create_questionnaire_coverage(data)
    analysis_samples = create_analysis_samples(data)

    overview.to_csv(TABLES_DIR / "data_overview.csv", index=False)
    profile.to_csv(TABLES_DIR / "column_profile.csv", index=False)
    response_categories.to_csv(TABLES_DIR / "response_categories.csv", index=False)
    questionnaire_coverage.to_csv(TABLES_DIR / "questionnaire_coverage.csv", index=False)
    analysis_samples.to_csv(TABLES_DIR / "analysis_sample_sizes.csv", index=False)

    print("\nQuestionnaire coverage:")
    print(questionnaire_coverage.to_string(index=False))

    print("\nAnalysis sample sizes:")
    print(analysis_samples.to_string(index=False))

    print("\nColumns with highest missingness:")
    print(profile[["column", "missing_percent", "unique_non_missing"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()