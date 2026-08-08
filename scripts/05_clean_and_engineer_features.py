"""Clean digital-use responses and create analysis features."""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    MERGED_DATA_PATH,
    MODEL_DATA_PATH,
    TABLES_DIR,
    WEEKDAY_DIGITAL_TIME_COLUMNS,
    WEEKEND_DIGITAL_TIME_COLUMNS,
)

DIGITAL_TIME_MAP = {
    "No time at all": 0,
    "Less than 1 hour a day": 1,
    "Between 1 and 3 hours a day": 2,
    "More than 3 hours and up to 5 hours a day": 3,
    "More than 5 hours and up to 7 hours a day": 4,
    "More than 7 hours a day": 5,
}

AGREEMENT_MAP = {
    "Strongly disagree": 1,
    "Disagree": 2,
    "Neither agree nor disagree": 3,
    "Agree": 4,
    "Strongly agree": 5,
}

DIGITAL_ACTIVITIES = [
    "gaming",
    "social_network_browsing",
    "internet_entertainment",
    "practical_information",
    "social_communication",
    "tutorials",
    "content_creation",
]

def map_category(series, mapping, column):
    observed = set(series.dropna().astype("string").unique())
    unexpected = observed - set(mapping)

    if unexpected:
        raise ValueError(f"Unexpected categories in {column}: {sorted(unexpected)}")

    return series.astype("string").map(mapping).astype("Float64")

def create_digital_features(data):
    created = []

    for activity, weekday_col, weekend_col in zip(DIGITAL_ACTIVITIES, WEEKDAY_DIGITAL_TIME_COLUMNS, WEEKEND_DIGITAL_TIME_COLUMNS):
        weekday_name = f"weekday_{activity}_level"
        weekend_name = f"weekend_{activity}_level"

        data[weekday_name] = map_category(data[weekday_col], DIGITAL_TIME_MAP, weekday_col)
        data[weekend_name] = map_category(data[weekend_col], DIGITAL_TIME_MAP, weekend_col)

        created.extend([weekday_name, weekend_name])

    return created

def main():
    if not MERGED_DATA_PATH.exists():
        raise FileNotFoundError(f"Merged data not found: {MERGED_DATA_PATH}")

    data = pd.read_parquet(MERGED_DATA_PATH)
    print(f"Loaded {data.shape[0]:,} rows and {data.shape[1]} columns.")

    created_columns = create_digital_features(data)

    distracted = map_category(data["ST309Q02JA"], AGREEMENT_MAP, "ST309Q02JA")

    # Reverse coded so a higher value means better attention control.
    data["attention_control_from_distraction"] = 6 - distracted
    created_columns.append("attention_control_from_distraction")

    MODEL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(MODEL_DATA_PATH, index=False)

    feature_summary = pd.DataFrame({
        "feature": created_columns,
        "non_missing_count": [int(data[col].notna().sum()) for col in created_columns],
        "missing_percent": [round(data[col].isna().mean() * 100, 2) for col in created_columns],
    })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    feature_summary.to_csv(TABLES_DIR / "engineered_feature_summary.csv", index=False)

    print(f"Created {len(created_columns)} engineered columns.")
    print(f"Final shape: {data.shape[0]:,} rows and {data.shape[1]} columns.")
    print(f"Saved to: {MODEL_DATA_PATH}")

if __name__ == "__main__":
    main()