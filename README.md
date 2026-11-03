# NHANES Statistical Analysis

## Project Overview

This project investigates the associations of age, body mass index (BMI), smoking status, and diagnosed diabetes with systolic blood pressure among U.S. adults aged 20 years and older.

The analysis uses publicly available data from the National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023.

This repository contains the statistical analysis, Python scripts, figures, and reports prepared for a five-phase university statistics project.

## Data Source

Official NHANES data portal:

https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Cycle=2021-2023

The following public-use XPT files are required:

- `DEMO_L.xpt` — Demographic information and survey design variables
- `BMX_L.xpt` — Body measurements and BMI
- `SMQ_L.xpt` — Cigarette smoking questionnaire
- `DIQ_L.xpt` — Diabetes questionnaire
- `BPXO_L.xpt` — Blood pressure measurements

The files are merged using the participant identifier `SEQN`.

Raw NHANES files are not included in this repository. They must be downloaded from the official CDC website.

## Project Structure

```text
NHANES-Statistical-Analysis/
├── data/
│   └── raw/
├── src/
│   ├── phase1_quality_audit.py
│   ├── phase1_descriptive_statistics.py
│   └── phase1_visualizations.py
├── outputs/
├── figures/
├── reports/
│   └── phase1_draft.md
├── PROJECT_CARD.md
├── .gitignore
└── README.md
```

## Software Requirements

- Python 3.12
- pandas
- numpy
- pyreadstat
- matplotlib

Install the required Python packages using:

```bash
python -m pip install pandas numpy pyreadstat matplotlib
```

## Running Phase 1

First, download the five XPT files and place them in `data/raw/`.

Then open a terminal in the repository root directory and run:

### 1. Data Quality Audit

```bash
python src/phase1_quality_audit.py
```


This script performs a data quality audit, including:

- Checking record counts and duplicate participant identifiers across the five NHANES files.
- Identifying missing or unknown values in the main analytical variables.
- Checking nonpositive BMI and systolic blood pressure values.
- Checking consistency between corresponding systolic and diastolic blood pressure readings.
- Tracking the number of participants excluded at each stage of analytical sample selection.
- Reporting the number of valid systolic blood pressure readings per participant.
- Comparing the age and sex composition of included and excluded adults.

These checks help document data quality, sample selection, and potential limitations of the complete-case analysis.


### 2. Descriptive Statistics

```bash
python src/phase1_descriptive_statistics.py
```


This script calculates:

- Descriptive statistics for age, BMI, and systolic blood pressure, including measures of central tendency and dispersion.
- Frequency tables for categorical variables.
- Descriptive comparisons of systolic blood pressure by diabetes status.
- Descriptive comparisons of systolic blood pressure across three smoking groups: Never, Former, and Current.
- Unweighted and survey-weighted mean systolic blood pressure estimates.

Aggregate results are saved in the `outputs/` directory, including `phase1_sbp_by_smoking.csv`, which contains the sample size, mean, median, and standard deviation of systolic blood pressure for each smoking group.


### 3. Data Visualization

```bash
python src/phase1_visualizations.py
```


This script generates six statistical figures:

1. Systolic blood pressure distribution
2. BMI distribution
3. Age versus systolic blood pressure
4. Systolic blood pressure by diabetes status
5. BMI versus systolic blood pressure
6. Systolic blood pressure by smoking status

All figures are unweighted and intended for descriptive analysis only.

Figures are saved in the `figures/` directory.

## Analytical Sample

The initial demographic dataset contains 11,933 participants.

Among them, 7,809 participants are aged 20 years or older.

After applying the specified eligibility criteria and excluding records with missing or unsuitable values for the main variables, the complete-case analytical sample contains 5,588 participants.

## Statistical Considerations

NHANES uses a complex probability sampling design.

Unweighted descriptive statistics represent the analyzed sample. Population-oriented estimates require suitable survey weights, and valid standard errors additionally require consideration of the survey design.

This project is observational. Reported associations should not be interpreted as evidence of causation.

## Reproducibility

All scripts are intended to be executed from the repository root directory.

Raw data are excluded from version control using `.gitignore`.

The analysis reports, figures, and aggregate statistical outputs document the results of each project phase.