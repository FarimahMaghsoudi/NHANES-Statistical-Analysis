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
│   └── README.md
├── src/
│   ├── phase1_quality_audit.py
│   ├── phase1_descriptive_statistics.py
│   ├── phase1_visualizations.py
│   └── phase2_probability.py
├── outputs/
├── figures/
├── reports/
│   ├── phase1_draft.md
│   ├── NHANES_Phase1_Report.pdf
│   ├── phase2_draft.md
│   └── NHANES_Phase2_Report.pdf
├── PROJECT_CARD.md
├── requirements.txt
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
python -m pip install -r requirements.txt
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

## Running Phase 2

Phase 2 focuses on probability concepts and probability distributions using the analytical sample from Phase 1.

Run the probability analysis script from the repository root:

```bash
python src/phase2_probability.py
```

### 1. Event Definitions

The following events are defined:

- **Event A (`High_SBP`):** Mean systolic blood pressure (`SBP_mean`) is at least 130 mmHg.
- **Event B (`Has_Diabetes`):** The participant reports clinician-diagnosed diabetes (`Diabetes_Status = Yes`).

The threshold of 130 mmHg is used for the probability analysis and is not intended as a standalone clinical diagnosis of hypertension.

The quantitative random variable `SBP_mean` represents the systolic blood pressure of a randomly selected participant from the analytical sample.

### 2. Marginal and Joint Probabilities

The script calculates:

- The empirical probability of high systolic blood pressure, P(A).
- The empirical probability of diagnosed diabetes, P(B).
- The joint probability of both events, P(A and B).

Boolean variables are used to identify participants satisfying each event.

A contingency table is created using `pd.crosstab()` to show the number of participants in each combination of diabetes and high SBP status.

These probabilities are calculated without survey weights and describe the analytical sample rather than directly estimating population probabilities.

Additional probability analyses and NHANES-specific comparisons will be added as Phase 2 progresses.

### 3. Conditional Probabilities

The script calculates two empirical conditional probabilities:

- The probability of high systolic blood pressure among participants with diagnosed diabetes.
- The probability of high systolic blood pressure among participants without diagnosed diabetes.

The two probabilities are compared to describe differences in the occurrence of high systolic blood pressure between diabetes groups.

These calculations are unweighted and descriptive. They do not account for potential confounding variables or establish a causal relationship.
### 4. Event Independence

The independence of high systolic blood pressure and diagnosed diabetes was explored by comparing the observed joint probability, P(A and B), with the product of the marginal probabilities, P(A) × P(B).

This is a descriptive examination of empirical independence. No formal hypothesis test was performed.
### 5. Bayes' Theorem

Bayes' theorem was used to calculate the empirical probability of diagnosed diabetes among participants with a mean systolic blood pressure of at least 130 mmHg.

The probability was calculated using previously obtained marginal and conditional probabilities. The result was also verified directly using the observed counts from the contingency table.

Both approaches produced the same result. These calculations are unweighted and descriptive.
### 6. Binomial Distribution

The binomial distribution was used as a simple theoretical model for counting participants with a mean systolic blood pressure of at least 130 mmHg.

The model used 20 trials and an estimated success probability obtained from the unweighted analytical sample.

To compare theoretical and observed counts, participants were randomly shuffled using a fixed random seed and divided into non-overlapping groups of 20.

The number of participants satisfying the high SBP event was counted in each complete group. The observed mean, variance, and relative frequencies were compared with the corresponding binomial model values.

A comparison figure is saved as `figures/phase2_binomial_comparison.png`.

This comparison is descriptive. The assumptions of independent trials and constant success probability may not hold for the actual NHANES sampling design.
### 7. SBP Distribution, Expectation, and Variance

The distribution of mean systolic blood pressure (`SBP_mean`) was examined using a density histogram and a fitted normal curve based on the sample mean and standard deviation.

Descriptive measures, including the mean, median, standard deviation, and skewness, were calculated to assess the distribution's shape.

The empirical expectation and variance of SBP were also calculated.

Potential outliers were identified using the 1.5 × IQR rule and displayed using a boxplot. Outliers were not automatically removed from the analytical sample.

The figures are saved as:

- `figures/phase2_sbp_normal_comparison.png`
- `figures/phase2_sbp_boxplot.png`

These analyses are descriptive and unweighted. The normal distribution is examined as an approximation rather than assumed to be an exact model for the observed data.
### 8. Covariance Between BMI and SBP

The sample covariance between body mass index (`BMXBMI`) and mean systolic blood pressure (`SBP_mean`) was calculated to examine the direction of their joint variation.

Covariance was calculated using the Pandas `cov()` function and verified using the sample covariance formula.

The existing BMI versus SBP scatterplot from Phase 1 (`figures/fig5_bmi_sbp_scatter.png`) was reused for visual interpretation.

This analysis is descriptive and unweighted. Covariance alone does not establish the strength, statistical significance, or causality of the relationship.
### 9. Weighted and Unweighted Probability

The empirical probability of having a mean systolic blood pressure of at least 130 mmHg was calculated using both unweighted and survey-weighted approaches.

The unweighted probability was calculated as the proportion of participants satisfying the event in the analytical sample.

The weighted probability was calculated using the NHANES examination weight (`WTMEC2YR`) and verified using the weighted probability formula.

The results were compared to demonstrate how survey weights can affect probability estimates.

This analysis reports point estimates only. The complete-case sample and complex NHANES survey design should be considered when interpreting the weighted result.
### 10. Conditional Probabilities by Age Group

Participants were divided into two age groups (20–49 years and 50 years or older) using the `RIDAGEYR` variable.

The unweighted empirical probability of having a mean systolic blood pressure of at least 130 mmHg was calculated separately for each group.

The probabilities were compared to examine differences in high SBP occurrence across age groups.

The analysis is descriptive and does not adjust for other factors that may be associated with systolic blood pressure.

## Analytical Sample

The initial demographic dataset contains 11,933 participants.

Among them, 7,809 participants are aged 20 years or older.

After applying the specified eligibility criteria and excluding records with missing or unsuitable values for the main variables, the complete-case analytical sample contains 5,588 participants.

The Phase 2 script applies the same eligibility criteria to reconstruct the analytical sample from the original NHANES files.

## Statistical Considerations

NHANES uses a complex probability sampling design.

Unweighted descriptive statistics represent the analyzed sample. Population-oriented estimates require suitable survey weights, and valid standard errors additionally require consideration of the survey design.

This project is observational. Reported associations should not be interpreted as evidence of causation.

## Reproducibility

All scripts are intended to be executed from the repository root directory.

Raw data are excluded from version control using `.gitignore`.

The Phase 2 script reads the original XPT files and reconstructs the analytical sample using the same selection criteria as Phase 1.

The analysis reports, figures, and aggregate statistical outputs document the results of each project phase.
## Phase 3 — Statistical Inference

Phase 3 extends the descriptive and probability analyses conducted in Phases 1 and 2 through statistical inference using NHANES data.

The analysis focuses on systolic blood pressure (SBP) among adults aged 20 years and older. Both unweighted IID benchmarks and survey-weighted methods are considered, with the latter accounting for the NHANES complex sampling design.

### Completed Analyses

- Analytical sample preparation and validation.
- Survey-weighted population parameter estimation and unweighted sample benchmarks.
- Empirical sampling distributions and standard error simulation.
- Confidence intervals for means and proportions using IID and survey-weighted Taylor linearization methods.
- Age-group mean difference confidence intervals using Welch's method and survey-weighted Taylor linearization.
- Two-sided hypothesis tests for age-group and
  diabetes-status differences in mean SBP using
  Welch's t-test and survey-weighted Wald t-tests.

### Modular Architecture

The Phase 3 implementation follows a modular architecture to improve readability, maintainability, reproducibility, and testability.

| Module | Responsibility |
|---|---|
| `src/phase3_inference.py` | Main execution pipeline |
| `src/phase3/config.py` | Central configuration and statistical settings |
| `src/phase3/data_preparation.py` | Data loading, merging, preprocessing, and validation |
| `src/phase3/point_estimation.py` | Weighted and unweighted parameter estimation |
| `src/phase3/sampling_distribution.py` | Sampling simulations, standard errors, and visualization |
| `src/phase3/survey_utils.py` | Complex survey design and Taylor variance estimation |
| `src/phase3/confidence_intervals.py` | Confidence interval calculation and visualization |
| `tests/test_phase3.py` | Automated unit and regression tests |
| `src/phase3/group_comparisons.py` | Two-group mean comparisons using Welch and survey-weighted Taylor confidence intervals |
| `tests/test_group_comparisons.py` | Unit and regression tests for two-group statistical inference |
| `src/phase3/hypothesis_testing.py` | Two-sided hypothesis tests, test statistics, p-values, and statistical decisions |
| `tests/test_hypothesis_testing.py` | Unit and regression tests for hypothesis testing, Holm-Bonferroni correction, and CSV p-value precision |
| `src/phase3/bootstrap.py` | IID bootstrap, weighted median estimation, and stratified PSU-level survey bootstrap |
| `src/phase3/bootstrap.py` | IID and survey bootstrap, weighted median estimation, percentile confidence intervals, and analytical benchmarks |

### Analytical Sample

The analytical sample contains 5,588 eligible adult participants. The full survey design frame contains 11,933 records with valid examination weights and survey design identifiers.

The analysis accounts for:

- Examination sampling weights (`WTMEC2YR`)
- Survey strata (`SDMVSTRA`)
- Primary sampling units (`SDMVPSU`)
- Domain-based Taylor linearization

The analytical sample contains 15 strata and 30 stratum-PSU combinations, corresponding to 15 survey design degrees of freedom.

### Running Phase 3

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Ensure that the required NHANES source files are available in the `data/raw/` directory.

Run the Phase 3 analysis from the repository root:

```bash
python src/phase3_inference.py
```

Numerical results are saved in the `outputs/` directory, while statistical visualizations are saved in the `figures/` directory.
The current pipeline automatically performs analytical
sample preparation, point estimation, sampling
distribution simulations, confidence interval estimation,
age-group mean comparisons, and hypothesis testing
for age-group and diabetes-status differences in
mean systolic blood pressure.

All associated statistical tables and figures are
generated automatically.

### Automated Testing

The project includes 47 automated tests implemented
using Python's built-in `unittest` framework,
consisting of 31 unit tests and 16 regression tests.
The tests cover:

- Weighted mean calculations.
- Confidence interval construction.
- Taylor variance estimation.
- Survey domain analysis.
- Analytical sample integrity.
- Regression checks against established statistical results.
- Welch mean difference confidence intervals.
- Survey-weighted mean differences.
- Unequal sampling weights.
- Covariance-aware Taylor variance estimation.
- Survey domain preservation.
- Regression checks for NHANES age-group comparisons.
- Two-sided hypothesis test statistics and p-values.
- Significant and non-significant test decisions.
- Nonzero null hypotheses and two-sided symmetry.
- Invalid hypothesis testing inputs.
- Preservation of original confidence interval results.
- Regression checks for age and diabetes hypothesis tests.
- Consistency between hypothesis tests and confidence intervals.
- Preservation of very small p-values during CSV export.
- Holm-Bonferroni adjustment for the two primary
  survey-weighted hypothesis tests, with original
  and adjusted p-values reported separately.
- Numerical correctness of Holm-Bonferroni adjustment.
- Preservation of original hypothesis order.
- Monotonicity and boundary behavior of adjusted p-values.
- Validation of invalid and tied p-values.
- Selection of the primary survey hypothesis family.
- Preservation of original unadjusted test results.
- Regression checks for Holm-adjusted NHANES p-values.
- Preservation of adjusted p-value precision during CSV export.
Run all tests from the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The NHANES regression tests require the original source datasets to be available locally.

### Reproducibility

A centralized configuration module controls statistical settings, file paths, and simulation parameters.

Sampling distribution simulations use a fixed random seed of 42 and 5,000 replications for each sample size.

The refactoring process was accompanied by regression tests to verify that previously established numerical results were preserved.

### Statistical Considerations

Unweighted IID analyses are included as educational and comparative benchmarks. Survey-weighted estimates and Taylor standard errors account for the available NHANES sampling design information.

Complete-case selection may introduce additional selection bias, which is not necessarily eliminated by applying the original sampling weights.

High SBP is operationally defined as a mean systolic blood pressure of at least 130 mmHg and should not be interpreted as a clinical diagnosis of hypertension.


### Phase 3 Status

Phase 3 is currently under development.

- [x] Analytical sample preparation.
- [x] Parameters and point estimation.
- [x] Sampling distributions and standard errors.
- [x] Confidence intervals for individual parameters.
- [x] Two-group comparisons.
  - [x] Statistical design.
  - [x] Unweighted Welch confidence interval.
  - [x] Survey-weighted Taylor confidence interval.
  - [x] Result tables and visualization.
  - [x] Pipeline integration.
  - [x] Automated testing and numerical validation. 
- [x] Hypothesis testing.
  - [x] Research hypotheses and statistical design.
  - [x] Test statistic and p-value implementation.  
  - [x] Age-group hypothesis tests.
  - [x] Diabetes-status hypothesis tests.
  - [x] Result tables and visualization.
  - [x] Pipeline integration.
  - [x] Automated testing and numerical validation.
- [ ] P-value interpretation.
  - [x] Statistical interpretation of p-values.
  - [x] Multiple testing correction.
  - [x] Numerical validation of adjusted p-values.
  - [x] Final documentation and interpretation.
- [ ] Bootstrap confidence intervals.
  - [x] Statistical design and parameter selection.
  - [ ] IID and survey bootstrap implementation.
  - [x] Confidence interval estimation and comparison.
  - [ ] Result tables and visualization.
  - [ ] Pipeline integration.
  - [ ] Automated testing and numerical validation.
  - [ ] Final documentation and interpretation.
- [ ] Analysis of variance.
- [ ] Effect size and practical significance.
- [ ] Final Phase 3 report.
### Phase 3 Report

The ongoing statistical analysis, methodological
explanations, numerical results, and interpretations
are documented in:

[Phase 3 Draft Report](reports/phase3_draft.md)

The final report will be provided as `reports/phase3.pdf`.