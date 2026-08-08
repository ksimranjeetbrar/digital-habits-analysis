"""Select student variables needed for the analysis."""

from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import STUDENT_RAW_PATH, STUDENT_SELECTED_PATH, STUDENT_SELECTED_COLUMNS

def main():
    if not STUDENT_RAW_PATH.exists():
        raise FileNotFoundError(f"Student dataset not found: {STUDENT_RAW_PATH}")

    available_columns = pq.read_schema(STUDENT_RAW_PATH).names
    missing_columns = [col for col in STUDENT_SELECTED_COLUMNS if col not in available_columns]

    if missing_columns:
        raise ValueError("Missing student columns: " + ", ".join(missing_columns))

    print(f"Student dataset contains {len(available_columns):,} columns.")

    student = pd.read_parquet(STUDENT_RAW_PATH, columns=STUDENT_SELECTED_COLUMNS)
    print(f"Selected {student.shape[1]} columns for {student.shape[0]:,} students.")

    if student.duplicated(subset=["CNT", "CNTSTUID"]).any():
        raise ValueError("Duplicate student identifiers found.")

    STUDENT_SELECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    student.to_parquet(STUDENT_SELECTED_PATH, index=False)

    print(f"Saved to: {STUDENT_SELECTED_PATH}")

if __name__ == "__main__":
    main()