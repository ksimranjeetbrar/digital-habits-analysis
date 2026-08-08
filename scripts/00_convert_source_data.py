"""Convert PISA 2022 SPSS files to Parquet and save variable labels."""

from pathlib import Path
import sys
import pandas as pd
import pyreadstat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    METADATA_DIR,
    SCHOOL_RAW_PATH,
    SCHOOL_SAV_PATH,
    STUDENT_RAW_PATH,
    STUDENT_SAV_PATH,
    create_project_directories,
)

def convert_dataset(sav_path, parquet_path, metadata_path):
    if not sav_path.exists():
        raise FileNotFoundError(f"File not found: {sav_path}")

    _, metadata = pyreadstat.read_sav(str(sav_path), metadataonly=True)

    pd.DataFrame({
        "column_name": metadata.column_names,
        "question_or_label": metadata.column_labels,
    }).to_csv(metadata_path, index=False)

    data = pd.read_spss(sav_path)
    data.attrs.clear()
    data.to_parquet(parquet_path, index=False)

    print(f"Saved {data.shape[0]:,} rows and {data.shape[1]:,} columns to {parquet_path}")

def main():
    create_project_directories()
    convert_dataset(STUDENT_SAV_PATH, STUDENT_RAW_PATH, METADATA_DIR / "student_columns_with_labels.csv")
    convert_dataset(SCHOOL_SAV_PATH, SCHOOL_RAW_PATH, METADATA_DIR / "school_columns_with_labels.csv")

if __name__ == "__main__":
    main()