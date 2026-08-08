"""Select school variables needed for the analysis."""

from pathlib import Path
import sys
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SCHOOL_RAW_PATH, SCHOOL_SELECTED_PATH, SCHOOL_SELECTED_COLUMNS

def main():
    if not SCHOOL_RAW_PATH.exists():
        raise FileNotFoundError(f"School dataset not found: {SCHOOL_RAW_PATH}")

    available_columns = pq.read_schema(SCHOOL_RAW_PATH).names
    missing_columns = [col for col in SCHOOL_SELECTED_COLUMNS if col not in available_columns]

    if missing_columns:
        raise ValueError("Missing school columns: " + ", ".join(missing_columns))

    print(f"School dataset contains {len(available_columns):,} columns.")

    school = pd.read_parquet(SCHOOL_RAW_PATH, columns=SCHOOL_SELECTED_COLUMNS)
    print(f"Selected {school.shape[1]} columns for {school.shape[0]:,} schools.")

    if school.duplicated(subset=["CNT", "CNTSCHID"]).any():
        raise ValueError("Duplicate school identifiers found.")

    SCHOOL_SELECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    school.to_parquet(SCHOOL_SELECTED_PATH, index=False)

    print(f"Saved to: {SCHOOL_SELECTED_PATH}")

if __name__ == "__main__":
    main()