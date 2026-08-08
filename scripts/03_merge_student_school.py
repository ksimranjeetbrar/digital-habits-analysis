"""Merge the selected student and school datasets."""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MERGED_DATA_PATH, SCHOOL_SELECTED_PATH, STUDENT_SELECTED_PATH, TABLES_DIR

MERGE_KEYS = ["CNT", "CNTSCHID"]

def main():
    if not STUDENT_SELECTED_PATH.exists():
        raise FileNotFoundError(f"Student data not found: {STUDENT_SELECTED_PATH}")

    if not SCHOOL_SELECTED_PATH.exists():
        raise FileNotFoundError(f"School data not found: {SCHOOL_SELECTED_PATH}")

    student = pd.read_parquet(STUDENT_SELECTED_PATH)
    school = pd.read_parquet(SCHOOL_SELECTED_PATH)

    print(f"Student data: {student.shape[0]:,} rows, {student.shape[1]} columns")
    print(f"School data: {school.shape[0]:,} rows, {school.shape[1]} columns")

    # These columns are already present in the student dataset.
    school = school.drop(columns=["CNTRYID", "OECD"])

    merged = student.merge(school, on=MERGE_KEYS, how="left", validate="many_to_one", indicator=True)

    matched = (merged["_merge"] == "both").sum()
    unmatched = (merged["_merge"] == "left_only").sum()
    match_rate = matched / len(merged) * 100

    print(f"Matched students: {matched:,}")
    print(f"Unmatched students: {unmatched:,}")
    print(f"Match rate: {match_rate:.2f}%")

    merge_summary = pd.DataFrame({
        "metric": [
            "student_rows_before_merge",
            "school_rows",
            "matched_student_rows",
            "unmatched_student_rows",
            "match_rate_percent",
            "merged_rows",
            "merged_columns",
        ],
        "value": [
            len(student),
            len(school),
            matched,
            unmatched,
            round(match_rate, 2),
            len(merged),
            len(merged.columns) - 1,
        ],
    })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    merge_summary.to_csv(TABLES_DIR / "merge_summary.csv", index=False)

    merged = merged.drop(columns="_merge")

    MERGED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(MERGED_DATA_PATH, index=False)

    print(f"Saved to: {MERGED_DATA_PATH}")
    print(f"Final shape: {merged.shape[0]:,} rows and {merged.shape[1]} columns")

if __name__ == "__main__":
    main()