# Digital Habits Analysis

This project examines whether students' digital habits are associated with four non-academic outcomes using the PISA 2022 student and school questionnaire datasets:

- Persistence
- Attention control
- Life satisfaction
- Creative self-efficacy

The analysis compares different types of digital activity, including gaming, social-network browsing, internet entertainment, tutorials, practical-information use, social communication, and content creation.

Because the data are observational, the results are interpreted as associations rather than causal effects.

## Research Questions

1. Are students' digital habits associated with persistence?
2. Are students' digital habits associated with attention control?
3. Are students' digital habits associated with life satisfaction?
4. Are students' digital habits associated with creative self-efficacy?

## Data

The original PISA 2022 SPSS files are not included in this repository. To reproduce the project, download the student and school questionnaire files from the [official OECD PISA 2022 database](https://www.oecd.org/en/data/datasets/pisa-2022-database.html).

Then place them in:
```text
data/external/STU_QQQ_SPSS/CY08MSP_STU_QQQ.SAV
data/external/SCH_QQQ_SPSS/CY08MSP_SCH_QQQ.SAV
```

`00_convert_source_data.py` converts the SPSS files to Parquet and save them as:

```text
data/raw/pisa_student_full.parquet
data/raw/pisa_school_full.parquet
```

The source datasets contain:

- 613,744 student records and 1,278 student variables
- 21,629 school records and 431 school variables

After selecting only the variables needed for the analysis:

- Student dataset: 613,744 rows and 70 columns
- School dataset: 21,629 rows and 12 columns
- Merged dataset: 613,744 rows and 78 columns
- Processed dataset: 613,744 rows and 93 columns

Student and school records are merged using `CNT` and `CNTSCHID`. All selected student records were successfully matched to a school record.

## Project Structure

```text
digital-habits-analysis/
│
├── README.md
├── requirements.txt
├── run_pipeline.py
│
├── data/
│   ├── external/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── sample/
│
├── metadata/
│
├── outputs/
│   ├── metrics/
│   ├── plots/
│   └── tables/
│
├── scripts/
│   ├── 00_convert_source_data.py
│   ├── 01_select_student_variables.py
│   ├── 02_select_school_variables.py
│   ├── 03_merge_student_school.py
│   ├── 04_profile_merged_data.py
│   ├── 05_clean_and_engineer_features.py
│   ├── 06_explore_data.py
│   ├── 07_analyze_and_train_models.py
│   ├── 08_compare_feature_sets.py
│   └── 09_generate_results.py
│
└── src/
    ├── config.py
    └── modeling.py
```

## Analysis Pipeline

### 0. Convert source data

`00_convert_source_data.py`

- Reads the PISA student and school SPSS files
- Saves variable names and labels to `metadata/`
- Converts both datasets to Parquet

This is a one-time conversion step and is run separately from the main pipeline.

### 1. Select student variables

`01_select_student_variables.py`

- Selects the 70 student variables needed for the analysis
- Checks for duplicate student identifiers
- Saves the selected data to `data/interim/`

### 2. Select school variables

`02_select_school_variables.py`

- Selects the 12 school variables needed for the analysis
- Checks for duplicate school identifiers
- Saves the selected data to `data/interim/`

### 3. Merge student and school data

`03_merge_student_school.py`

- Performs a many-to-one left merge using `CNT` and `CNTSCHID`
- Reports matched and unmatched student records
- Saves the merged dataset to `data/interim/`

### 4. Profile the merged data

`04_profile_merged_data.py`

- Summarizes dataset size and missingness
- Examines questionnaire coverage
- Reports target-specific sample sizes
- Summarizes categorical response distributions

Some PISA questionnaire modules were not administered to every student, so the four outcomes have different numbers of available observations.

### 5. Clean and engineer features

`05_clean_and_engineer_features.py`

- Converts digital-use categories into ordinal levels from 0 to 5
- Creates seven weekday and seven weekend digital-activity features
- Reverse-codes the distractibility item so that higher values represent better attention control
- Creates 15 engineered features in total
- Saves the processed dataset to `data/processed/`

### 6. Exploratory analysis

`06_explore_data.py`

- Calculates Spearman correlations between digital habits and the four outcomes
- Compares outcomes across social-network browsing levels
- Produces exploratory tables and figures

### 7. Train and evaluate models

`07_analyze_and_train_models.py`

Ridge regression and decision tree regression are trained for each outcome.

The modeling pipeline:

- Uses target-specific valid samples
- Uses at most 250,000 rows per target
- Imputes missing predictor values
- Standardizes numeric variables
- One-hot encodes categorical variables
- Uses an 80/20 school-grouped train/test split
- Evaluates MAE, RMSE, R², and prediction Spearman correlation

Students from the same school are kept together in either the training or testing set.

### 8. Compare feature sets

`08_compare_feature_sets.py`

For each outcome, Ridge regression is trained using:

1. Controls only
2. Digital variables only
3. Controls plus digital variables

This comparison helps determine how much additional predictive information digital variables provide beyond student background and school characteristics.

### 9. Generate final results

`09_generate_results.py`

This script creates the summary tables and figures used to interpret and report the final results.

## Setup and Reproduction

Create and activate a virtual environment:

```cmd
python -m venv venv
venv\Scripts\activate
```

Install the required packages:

```cmd
pip install -r requirements.txt
```

Place the PISA 2022 SPSS files in:

```text
data/external/STU_QQQ_SPSS/CY08MSP_STU_QQQ.SAV
data/external/SCH_QQQ_SPSS/CY08MSP_SCH_QQQ.SAV
```

Convert the source files:

```cmd
python scripts\00_convert_source_data.py
```

Then run the analysis pipeline:

```cmd
python run_pipeline.py
```

`run_pipeline.py` executes scripts 01 through 09 in order.

## Sample Input Files

The full PISA source datasets are too large to include as repository examples. Two small sample files are included:

```text
data/sample/pisa_student_sample.parquet
data/sample/pisa_school_sample.parquet
```

The sample files use the same schema and input format expected by the analysis pipeline. They are provided to document the expected input and allow the pipeline to be tested on a small dataset.

The reported results were generated using the full PISA 2022 datasets, not the sample files.

To test scripts 01 through 09 with the sample data, copy the sample files to:

```text
data/raw/pisa_student_full.parquet
data/raw/pisa_school_full.parquet
```

Then run:

```bash
python run_pipeline.py
```

The results from the sample data will differ from the results reported in this project because the sample contains only a small subset of the full dataset.
## Main Results

The strongest bivariate associations included:

- Weekend social-network browsing and attention control: Spearman correlation approximately `-0.144`
- Weekday social-network browsing and attention control: approximately `-0.128`
- Weekday tutorials and creative self-efficacy: approximately `0.124`
- Weekend tutorials and creative self-efficacy: approximately `0.119`
- Weekday content creation and creative self-efficacy: approximately `0.115`
- Weekday social-network browsing and persistence: approximately `-0.114`

Ridge regression performed better than the decision tree for all four outcomes.

| Outcome | Ridge Test R² | Decision Tree Test R² |
|---|---:|---:|
| Persistence | 0.1216 | 0.0667 |
| Attention control | 0.1136 | 0.0546 |
| Life satisfaction | 0.0958 | 0.0647 |
| Creative self-efficacy | 0.1006 | 0.0554 |

Adding digital variables to the background and school controls improved predictive performance for all four outcomes. The largest increase in R² occurred for persistence.

The results also suggest that digital activities should not all be treated as the same type of behaviour. Social-network browsing and gaming were more often associated with lower persistence or attention control, while tutorial use and content creation showed more positive associations with creative self-efficacy. Life-satisfaction relationships were weaker and less consistent.

## Outputs

Generated results are stored under `outputs/`:

- `outputs/metrics/` contains model evaluation and feature-set comparison results
- `outputs/tables/` contains analysis summaries and report tables
- `outputs/plots/` contains exploratory and report-ready figures

Detailed interpretation of the results is provided in the project report.

## Methodological Notes

### Structural missingness

Some PISA questionnaire modules were administered only to subsets of students. Target variables are not imputed, and each outcome uses its own valid analysis sample.

### Digital-use variables

Digital-use time is recorded in broad categories and represented as ordinal levels from 0 to 5. The analysis does not treat these categories as exact hours of use.

### Attention control

The original distractibility item is negatively worded. It is reverse-coded so that higher values represent better attention control.

### Train/test split

The train/test split is grouped by school to prevent students from the same school from appearing in both training and testing data.

### Survey weights

The current analysis is unweighted. The results therefore describe associations within the analyzed PISA sample and should not be interpreted as population-representative estimates for all students in participating countries or economies.

## Limitations

- The data are observational, so causal conclusions cannot be made.
- Digital-use responses are self-reported.
- Questionnaire availability differs across students.
- Digital-use time is represented by broad ordinal categories rather than exact time measurements.
- The analysis is unweighted.
- Country-level and cultural differences may affect both digital habits and student outcomes.
- The models explain only a modest portion of the variation in each outcome.
- A 250,000-row cap is used for outcomes with more than 250,000 valid observations to keep model training manageable.

## Conclusion

Students' digital habits were associated with all four outcomes, but the strength and direction of the relationships differed across activities and outcomes.

Social-network browsing and gaming showed some of the clearest negative associations with persistence and attention control. Tutorial use and content creation showed more positive relationships with creative self-efficacy, while life-satisfaction relationships were weaker and less consistent.

These findings describe associations within the analyzed PISA sample and do not show that a particular digital activity causes an outcome.
