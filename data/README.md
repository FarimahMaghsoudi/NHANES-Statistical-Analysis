# NHANES Data Documentation

## 1. Data Source

This project uses publicly available data from the National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023, provided by the CDC/NCHS.

Official data source:

https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Cycle=2021-2023

**Download date:** October 15, 2026 (23 Mehr 1405).

## 2. Required Data Files

Five public-use NHANES files are used in this project:

- `DEMO_L.xpt` — Demographic characteristics and survey design variables
- `BMX_L.xpt` — Body measurements, including BMI
- `SMQ_L.xpt` — Cigarette smoking questionnaire
- `DIQ_L.xpt` — Diabetes questionnaire
- `BPXO_L.xpt` — Oscillometric blood pressure measurements

The original files must be placed in the `data/raw/` directory.

Raw XPT files are not included in the GitHub repository.

## 3. Data Preparation

The five datasets are merged using the participant identifier `SEQN`.

The analytical dataset is prepared using the following steps:

1. Select participants aged 20 years and older using `RIDAGEYR`.
2. Merge the five files using `SEQN`.
3. Calculate mean systolic blood pressure (`SBP_mean`) from available valid readings in `BPXOSY1`, `BPXOSY2`, and `BPXOSY3`.
4. Categorize smoking status into Never, Former, and Current using the smoking questionnaire variables.
5. Categorize diagnosed diabetes status into Yes and No using the diabetes questionnaire.
6. Exclude participants with missing BMI or SBP values, unknown smoking or diabetes status, or invalid required survey weight/design information.

The final complete-case analytical sample contains **5,588 participants**.

## 4. Reproducing the Analysis

After downloading the five XPT files and placing them in `data/raw/`, run the following scripts from the repository root.

For the Phase 1 data quality checks:

`python src/phase1_quality_audit.py`

For Phase 1 descriptive statistics:

`python src/phase1_descriptive_statistics.py`

For Phase 1 figures:

`python src/phase1_visualizations.py`

For the Phase 2 probability analysis:

`python src/phase2_probability.py`

The scripts read the original XPT files and reconstruct the analytical sample.

## 5. Additional Notes

The analysis uses an observational, cross-sectional dataset.

NHANES sampling weights and survey design variables must be considered when interpreting population-oriented estimates.

The complete-case restriction may also affect the representativeness of the analytical sample.

Further details of the sample selection and statistical analysis are documented in the Phase 1 and Phase 2 reports.