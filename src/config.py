"""Paths and variable lists used by the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

METADATA_DIR = PROJECT_ROOT / "metadata"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PLOTS_DIR = OUTPUTS_DIR / "plots"
TABLES_DIR = OUTPUTS_DIR / "tables"

STUDENT_SAV_PATH = EXTERNAL_DATA_DIR / "STU_QQQ_SPSS" / "CY08MSP_STU_QQQ.SAV"
SCHOOL_SAV_PATH = EXTERNAL_DATA_DIR / "SCH_QQQ_SPSS" / "CY08MSP_SCH_QQQ.SAV"

STUDENT_RAW_PATH = RAW_DATA_DIR / "pisa_student_full.parquet"
SCHOOL_RAW_PATH = RAW_DATA_DIR / "pisa_school_full.parquet"

STUDENT_SELECTED_PATH = INTERIM_DATA_DIR / "student_selected.parquet"
SCHOOL_SELECTED_PATH = INTERIM_DATA_DIR / "school_selected.parquet"
MERGED_DATA_PATH = INTERIM_DATA_DIR / "student_school_merged.parquet"
MODEL_DATA_PATH = PROCESSED_DATA_DIR / "model_data.parquet"

# Student identifiers and questionnaire participation
STUDENT_IDENTIFIER_COLUMNS = [
    "CNT", "CNTRYID", "CNTSCHID", "CNTSTUID", "OECD",
    "Option_ICTQ", "Option_WBQ", "Option_CT"
]

# Background variables used as model controls
STUDENT_CONTROL_COLUMNS = [
    "ST004D01T",
    "AGE",
    "GRADE",
    "ESCS",
    "IMMIG",
]

# Digital access at home
DIGITAL_ACCESS_COLUMNS = [
    "ST250Q02JA",
    "ST250Q04JA",
    "ST250Q05JA",
]

# Weekday and weekend digital activity
WEEKDAY_DIGITAL_TIME_COLUMNS = [
    "IC177Q01JA",
    "IC177Q02JA",
    "IC177Q03JA",
    "IC177Q04JA",
    "IC177Q05JA",
    "IC177Q06JA",
    "IC177Q07JA",
]

WEEKEND_DIGITAL_TIME_COLUMNS = [
    "IC178Q01JA",
    "IC178Q02JA",
    "IC178Q03JA",
    "IC178Q04JA",
    "IC178Q05JA",
    "IC178Q06JA",
    "IC178Q07JA",
]

# Educational digital-resource use
EDUCATIONAL_DIGITAL_COLUMNS = [
    "IC176Q01JA",
    "IC176Q02JA",
    "IC176Q03JA",
    "IC176Q04JA",
    "IC176Q05JA",
    "IC176Q06JA",
    "IC176Q07JA",
    "IC176Q08JA",
]

# Productive digital activities
PRODUCTIVE_DIGITAL_COLUMNS = [
    "IC174Q01JA",
    "IC174Q07JA",
    "IC174Q08JA",
    "IC174Q09JA",
    "IC174Q10JA",
]

# Notifications and digital habits
DIGITAL_HABIT_COLUMNS = [
    "ST322Q01JA",
    "ST322Q02JA",
    "ST322Q03JA",
    "ST322Q04JA",
    "ST322Q06JA",
    "ST322Q07JA",
]

# Digital rules and attitudes
DIGITAL_RULE_COLUMNS = [
    "IC179Q01JA",
    "IC179Q03JA",
    "IC179Q04JA",
    "IC179Q05JA",
    "IC179Q06JA",
]

# Online information behaviour
ONLINE_INFORMATION_COLUMNS = [
    "IC180Q02JA",
    "IC180Q03JA",
    "IC180Q07JA",
    "IC180Q08JA",
]

# Interest in digital technology
DIGITAL_INTEREST_COLUMNS = [
    "IC182Q01JA",
    "IC182Q02JA",
    "IC182Q03JA",
]

# Main outcomes and extra variables used when checking sample sizes
OUTCOME_COLUMNS = [
    "PERSEVAGR",
    "ST309Q02JA",
    "LIFESAT",
    "CREATEFF",
    "ST307Q03JA",
    "ST307Q07JA",
    "ST307Q10JA",
    "EXPWB",
    "CREATOPN",
]

STUDENT_SELECTED_COLUMNS = (
    STUDENT_IDENTIFIER_COLUMNS
    + STUDENT_CONTROL_COLUMNS
    + DIGITAL_ACCESS_COLUMNS
    + WEEKDAY_DIGITAL_TIME_COLUMNS
    + WEEKEND_DIGITAL_TIME_COLUMNS
    + EDUCATIONAL_DIGITAL_COLUMNS
    + PRODUCTIVE_DIGITAL_COLUMNS
    + DIGITAL_HABIT_COLUMNS
    + DIGITAL_RULE_COLUMNS
    + ONLINE_INFORMATION_COLUMNS
    + DIGITAL_INTEREST_COLUMNS
    + OUTCOME_COLUMNS
)

# School identifiers
SCHOOL_IDENTIFIER_COLUMNS = ["CNT", "CNTRYID", "CNTSCHID", "OECD"]

# School variables used in the models
SCHOOL_MODEL_COLUMNS = [
    "SCHSIZE",
    "STRATIO",
    "DIGDVPOL",
    "DIGPREP",
    "NEGSCLIM",
    "STUBEHA",
    "OPENCUL",
    "SC190Q09JA",
]

SCHOOL_SELECTED_COLUMNS = SCHOOL_IDENTIFIER_COLUMNS + SCHOOL_MODEL_COLUMNS

def create_project_directories():
    directories = [
        EXTERNAL_DATA_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        METADATA_DIR,
        METRICS_DIR,
        PLOTS_DIR,
        TABLES_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)