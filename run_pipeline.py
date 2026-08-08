"""Run the complete digital habits analysis pipeline."""

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

PIPELINE_SCRIPTS = [
    "01_select_student_variables.py",
    "02_select_school_variables.py",
    "03_merge_student_school.py",
    "04_profile_merged_data.py",
    "05_clean_and_engineer_features.py",
    "06_explore_data.py",
    "07_analyze_and_train_models.py",
    "08_compare_feature_sets.py",
    "09_generate_results.py",
]

def run_script(script_name):
    script_path = SCRIPTS_DIR / script_name

    if not script_path.exists():
        raise FileNotFoundError(f"Pipeline script not found: {script_path}")

    print("\n*************************************************")
    print(f"Running {script_name}")
    print("*************************************************")

    subprocess.run([sys.executable, str(script_path)], cwd=PROJECT_ROOT, check=True)

def main():
    for script_name in PIPELINE_SCRIPTS:
        run_script(script_name)

    print("\nPipeline completed successfully")

if __name__ == "__main__":
    main()