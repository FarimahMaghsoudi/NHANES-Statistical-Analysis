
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
│   ├── raw/
│   └── README.md
├── src/
│   ├── phase1_quality_audit.py
│   ├── phase1_descriptive_statistics.py
│   ├── phase1_visualizations.py
│   ├── phase2_probability.py
│   ├── phase3_inference.py
│   └── phase3/
│       ├── __init__.py
│       ├── config.py
│       ├── data_preparation.py
│       ├── point_estimation.py
│       ├── sampling_distribution.py
│       ├── survey_utils.py
│       ├── confidence_intervals.py
│       ├── group_comparisons.py
│       ├── hypothesis_testing.py
│       ├── bootstrap.py
│       ├── anova.py
│       └── effect_size.py
├── tests/
│   ├── test_phase3.py
│   ├── test_group_comparisons.py
│   ├── test_hypothesis_testing.py
│   ├── test_bootstrap.py
│   ├── test_anova.py
│   └── test_effect_size.py
├── outputs/
├── figures/
├── reports/
│   ├── phase1_draft.md
│   ├── NHANES_Phase1_Report.pdf
│   ├── phase2_draft.md
│   ├── NHANES_Phase2_Report.pdf
│   ├── phase3_draft.md
│   └── phase3.pdf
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
- scipy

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

The Phase 2 and Phase 3 scripts reconstruct the analytical sample from the original NHANES files using the established eligibility criteria.

## Statistical Considerations

NHANES uses a complex probability sampling design.

Unweighted descriptive statistics represent the analyzed sample. Population-oriented estimates require suitable survey weights, and valid standard errors additionally require consideration of the survey design.

This project is observational. Reported associations should not be interpreted as evidence of causation.

## Reproducibility

All scripts are intended to be executed from the repository root directory.

Raw data are excluded from version control using `.gitignore`.

Each phase uses consistent analytical sample selection criteria.

The analysis reports, figures, and aggregate statistical outputs document the results of each project phase.

## Phase 3 — Statistical Inference

Phase 3 extends the descriptive and probability analyses conducted in Phases 1 and 2 through statistical inference using NHANES data.

The analysis focuses on systolic blood pressure (SBP) among adults aged 20 years and older. Both unweighted IID benchmarks and survey-weighted methods are considered, with the latter accounting for the NHANES complex sampling design.

### Completed Analyses

- Analytical sample preparation and validation.
- Survey-weighted population-oriented parameter estimation and unweighted sample benchmarks.
- Empirical sampling distributions and standard error simulation.
- Confidence intervals for means and proportions using IID and survey-weighted Taylor linearization methods.
- Age-group mean difference confidence intervals using Welch's method and survey-weighted Taylor linearization.
- Two-sided hypothesis tests for age-group and diabetes-status differences in mean SBP using Welch's t-test and survey-weighted Wald t-tests.
- Statistical interpretation of p-values.
- Holm-Bonferroni multiple testing correction for the primary survey-weighted hypothesis family.
- Bootstrap confidence interval estimation for mean and median SBP using IID and stratified PSU-level survey bootstrap methods.
- Comparison of bootstrap confidence intervals with analytical benchmarks.
- Bootstrap result reporting and visualization of sampling distributions and confidence intervals.
- Descriptive comparisons across smoking status groups,
  including variance homogeneity assessment and diagnostic visualization.
- Classical and Welch one-way ANOVA for comparing mean
  systolic blood pressure across smoking status groups,
  including numerical validation against SciPy.
- Survey-weighted Wald F-test for comparing population-oriented
  mean SBP across smoking status groups using Taylor covariance
  estimation.
- Preliminary numerical validation of survey-weighted group means,
  covariance estimates, and pairwise mean differences.
- Post-hoc pairwise comparisons across smoking status groups
  using Welch t-tests and survey-weighted Wald t-tests.
- Separate Holm-Bonferroni multiple testing correction for
  the unweighted and survey-weighted comparison families.
- Preliminary numerical validation of pairwise test statistics,
  p-values, survey-weighted estimates, and adjusted decisions.
- Numerical result export and visualization of smoking-group
  descriptive statistics, omnibus ANOVA results, and
  post-hoc pairwise comparisons.
- Integration of ANOVA into the main Phase 3 execution
  pipeline and successful end-to-end execution.
- Dedicated automated testing and numerical validation
  of ANOVA statistical inference.
- Final statistical interpretation of omnibus and
  post-hoc pairwise ANOVA results.
- Pairwise effect size estimation using Cohen's d.
- Classical ANOVA effect size estimation using eta squared and omega squared.
- Statistical interpretation of effect sizes and practical significance.
- Effect size result export, visualization, and pipeline integration.
- Automated validation of Phase 3 statistical inference.

### Modular Architecture

The Phase 3 implementation follows a modular architecture to improve readability, maintainability, reproducibility, and testability.

Statistical estimation, input validation, data preparation, reporting, and visualization are separated into reusable functions.

| Module | Responsibility |
|---|---|
| `src/phase3_inference.py` | Main execution pipeline |
| `src/phase3/config.py` | Central configuration and statistical settings |
| `src/phase3/data_preparation.py` | Data loading, merging, preprocessing, and validation |
| `src/phase3/point_estimation.py` | Weighted and unweighted parameter estimation |
| `src/phase3/sampling_distribution.py` | Sampling simulations, standard errors, and visualization |
| `src/phase3/survey_utils.py` | Complex survey design and Taylor variance estimation |
| `src/phase3/confidence_intervals.py` | Confidence interval calculation and visualization |
| `src/phase3/group_comparisons.py` | Two-group mean comparisons using Welch and survey-weighted Taylor confidence intervals |
| `src/phase3/hypothesis_testing.py` | Two-sided hypothesis tests, p-values, statistical decisions, Holm correction, and visualization |
| `src/phase3/bootstrap.py` | IID and survey bootstrap estimation, weighted medians, percentile confidence intervals, analytical comparisons, reporting, and visualization |
| `tests/test_phase3.py` | Unit and regression tests for statistical inference |
| `tests/test_group_comparisons.py` | Unit and regression tests for two-group statistical inference |
| `tests/test_hypothesis_testing.py` | Unit and regression tests for hypothesis testing, Holm correction, and CSV p-value precision |
| `tests/test_bootstrap.py` | Unit and regression tests for bootstrap estimation, confidence intervals, survey design preservation, reproducibility, input validation, and CSV export precision |
| `src/phase3/anova.py` | Smoking-group descriptive statistics, assumption assessment, classical and Welch ANOVA, survey-weighted Wald F-test, Taylor covariance estimation, post-hoc pairwise comparisons, Holm correction, result reporting, and visualization |
| `tests/test_anova.py` | Unit and regression tests for classical and Welch ANOVA, survey-weighted Wald inference, Taylor covariance estimation, post-hoc comparisons, Holm correction, and CSV export |
| `src/phase3/effect_size.py` | Pairwise and classical ANOVA effect sizes, numerical reporting, and visualization |
| `tests/test_effect_size.py` | Unit and NHANES regression tests for effect size analysis |

### Analytical Sample

The analytical sample contains 5,588 eligible adult participants.

The full survey design frame contains 11,933 records with valid examination weights and survey design identifiers.

The analysis accounts for:

- Examination sampling weights (`WTMEC2YR`)
- Survey strata (`SDMVSTRA`)
- Primary sampling units (`SDMVPSU`)
- Domain-based Taylor linearization
- Stratified PSU-level bootstrap resampling

The analytical sample contains 15 strata and 30 stratum-PSU combinations, corresponding to 15 survey design degrees of freedom.

### Running Phase 3

Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure that the required NHANES source files are available in the `data/raw/` directory.

Run the main Phase 3 analysis from the repository root:

```bash
python src/phase3_inference.py
```

The current pipeline automatically performs:

- Analytical sample preparation and validation.
- Point estimation.
- Sampling distribution simulations.
- Confidence interval estimation.
- Age-group mean comparisons.
- Hypothesis testing for age-group and diabetes-status differences in mean systolic blood pressure.
- Multiple testing correction.
- Bootstrap confidence interval estimation for mean and median SBP.
- Classical and Welch one-way ANOVA across smoking status groups.
- Survey-weighted Wald F-test using Taylor covariance estimation.
- Post-hoc pairwise comparisons with separate Holm-Bonferroni corrections.
- ANOVA numerical reporting and statistical visualization.
- Pairwise effect sizes and classical ANOVA effect sizes.
- Effect size numerical reporting and visualization.

The associated statistical tables and figures are generated automatically.

Numerical results are saved in the `outputs/` directory, while statistical visualizations are saved in the `figures/` directory.

Bootstrap analysis is integrated into the main Phase 3 pipeline and is executed automatically with the other statistical inference modules.

It can also be executed independently for development and numerical validation.

### Hypothesis Testing Outputs

The hypothesis testing analysis produces the following outputs:

| Output | Description |
|---|---|
| `outputs/phase3_hypothesis_tests.csv` | Hypothesis test statistics, p-values, confidence intervals, and statistical decisions |
| `figures/phase3_hypothesis_tests.png` | Visualization of age-group and diabetes-status mean differences and confidence intervals |
| `figures/phase3_hypothesis_pvalues.png` | Visualization of hypothesis test p-values on a logarithmic scale |

Both Welch's t-tests and survey-weighted Wald t-tests are reported.

Holm-Bonferroni correction is applied to the two primary survey-weighted hypotheses.

The IID tests are retained as educational and comparative benchmarks and are not included in the primary multiple testing family.

Original and adjusted p-values are reported separately.

P-values are not interpreted as probabilities that the null hypotheses are true, measures of effect size, or evidence of causation.

### Bootstrap Confidence Intervals

Bootstrap analysis is used to investigate the sampling variability of mean and median systolic blood pressure.

The analysis includes two resampling approaches:

1. **IID Bootstrap**

   Individual observations are resampled with replacement from the analytical sample.

   The unweighted mean and median are recalculated for each bootstrap replication.

2. **Survey Bootstrap**

   Primary sampling units are resampled within survey strata using a stratified PSU-level bootstrap procedure.

   Replicate weights are constructed from the original NHANES examination weights, preserving the available survey design structure and analytical domain.

   The survey-weighted mean and median are recalculated for each bootstrap replication.

The bootstrap analysis uses:

- 5,000 replications per resampling method.
- Random seed: 42.
- Nominal confidence level: 95%.
- Percentile bootstrap confidence intervals.
- Bootstrap standard error and bias estimation.
- Analytical sample size: 5,588 participants.

The survey-weighted median is calculated using the inverse weighted empirical cumulative distribution function.

Bootstrap confidence intervals are compared with the following analytical benchmarks:

- IID analytical t-based confidence interval for the mean.
- IID order-statistic confidence interval for the median.
- Survey-weighted Taylor linearization confidence interval for the mean.

The order-statistic confidence interval is constructed using binomial probabilities. Its theoretical confidence level is reported under the continuous IID assumption, while tied observations may affect the actual coverage.

The stratified PSU-level survey bootstrap is a design-aware approximation based on the available NHANES sampling information rather than a complete reconstruction of the original sampling design.

Taylor linearization remains the primary analytical benchmark for survey-weighted mean inference.

#### Running Bootstrap Analysis Independently

Bootstrap analysis is automatically executed as part of the main Phase 3 pipeline. The independent execution command is provided for development, debugging, and numerical validation.

Execute the following command from the repository root:

```bash
python -c "from src.phase3.data_preparation import prepare_data; from src.phase3.bootstrap import run_bootstrap_analysis; run_bootstrap_analysis(prepare_data())"
```

The analysis calculates bootstrap confidence intervals, analytical benchmarks, numerical summaries, and statistical visualizations.

#### Bootstrap Results

The following table summarizes the established confidence interval results.

All estimates and confidence interval bounds are expressed in mmHg.

| Parameter | Method | Estimate | Lower CI | Upper CI | CI Width |
|---|---|---:|---:|---:|---:|
| Mean SBP | IID Bootstrap Percentile | 122.7434 | 122.2889 | 123.2060 | 0.9170 |
| Mean SBP | IID analytical t | 122.7434 | 122.2730 | 123.2138 | 0.9408 |
| Mean SBP | Survey Bootstrap Percentile | 121.0218 | 120.3650 | 121.7439 | 1.3789 |
| Mean SBP | Survey Taylor | 121.0218 | 120.2733 | 121.7703 | 1.4970 |
| Median SBP | IID Bootstrap Percentile | 120.3333 | 119.6667 | 120.6667 | 1.0000 |
| Median SBP | IID Order-statistic | 120.3333 | 119.6667 | 120.6667 | 1.0000 |
| Median SBP | Survey Bootstrap Percentile | 119.0000 | 118.3333 | 119.6667 | 1.3333 |

For mean SBP, the survey bootstrap confidence interval is approximately 50.37% wider than the IID bootstrap confidence interval.

For median SBP, the survey bootstrap confidence interval is approximately 33.33% wider than the IID bootstrap confidence interval.

These results demonstrate the differences in estimated uncertainty between the unweighted IID and survey-weighted bootstrap approaches in the analyzed sample.

The similarity between bootstrap and analytical confidence intervals provides a numerical consistency check but does not independently establish nominal confidence interval coverage.

#### Bootstrap Outputs

| Output | Description |
|---|---|
| `outputs/phase3_bootstrap_intervals.csv` | Seven bootstrap and analytical confidence interval results, including estimates, standard errors, bias estimates, and statistical metadata |
| `figures/phase3_bootstrap_distributions.png` | IID and survey bootstrap sampling distributions for mean and median SBP |
| `figures/phase3_bootstrap_comparisons.png` | Comparison of bootstrap and analytical confidence intervals |

Numerical results are exported using up to 15 significant digits.

Fields that are not applicable to a particular statistical method are stored as missing values rather than zeros.

#### Bootstrap Sampling Distributions

![Bootstrap Sampling Distributions](figures/phase3_bootstrap_distributions.png)

The figure compares the empirical bootstrap sampling distributions of mean and median SBP under IID and survey-weighted resampling.

The red vertical lines indicate the original point estimates.

The dashed black lines indicate the lower and upper percentile confidence interval bounds.

The bootstrap mean distributions are approximately bell-shaped, whereas the median distributions exhibit discrete peaks associated with repeated observed SBP values and the properties of median estimation.

The histogram axes and bin widths may differ across panels. Numerical standard errors and confidence interval widths therefore provide more appropriate comparisons of sampling variability.

#### Bootstrap and Analytical Confidence Interval Comparison

![Bootstrap Confidence Interval Comparison](figures/phase3_bootstrap_comparisons.png)

The figure compares bootstrap confidence intervals with their corresponding analytical benchmarks.

- Gray indicates unweighted IID methods.
- Blue indicates survey-weighted methods.
- Circular markers indicate bootstrap estimates.
- Diamond-shaped markers indicate analytical benchmarks.
- Horizontal lines indicate 95% confidence intervals.

The results illustrate the impact of weighting and survey design on point estimates and estimated sampling uncertainty.

Differences between IID and survey-weighted estimates are descriptive comparisons and should not be interpreted as formal hypothesis tests between the estimators.

### Analysis of Variance (ANOVA)

The ANOVA analysis examines differences in mean systolic
blood pressure across three smoking status groups:

- Never smokers.
- Former smokers.
- Current smokers.

The analytical sample contains 5,588 participants.

#### Group Statistics and Assumption Assessment

Descriptive statistics and diagnostic visualizations are
used to examine group differences, within-group residual
distributions, and variance homogeneity.

The median-centered Levene test (Brown-Forsythe test)
is used to assess variance homogeneity across groups.

![SBP by Smoking Status](figures/phase3_anova_boxplot.png)

![Normal Q-Q Plots](figures/phase3_anova_qqplots.png)

The diagnostic plots indicate departures from normality,
particularly in the upper tails of the within-group
residual distributions.

Classical ANOVA and Welch ANOVA are retained as
unweighted comparative benchmarks.

#### Survey-Weighted Wald F-test

The survey-weighted Wald F-test compares population-oriented
mean SBP estimates while accounting for the NHANES complex
sampling design.

The analysis incorporates:

- Examination sampling weights.
- Survey strata and primary sampling units.
- Domain-based Taylor linearization.
- Covariance between weighted group mean estimates.

The full survey design frame contains 11,933 records.

The survey design provides 15 degrees of freedom,
based on 15 strata and 30 stratum-PSU combinations.

#### Survey-Weighted Group Estimates

| Smoking Status | N | Weighted Mean (mmHg) | Standard Error |
|---|---:|---:|---:|
| Never | 3295 | 119.6654 | 0.5104 |
| Former | 1459 | 123.4889 | 0.4656 |
| Current | 834 | 122.9013 | 0.6598 |

The reported group counts represent unweighted
analytical sample sizes.

#### Omnibus Test Results

| Method | F-statistic | DF Numerator | DF Denominator | P-value |
|---|---:|---:|---:|---:|
| Classical ANOVA | 20.3864 | 2 | 5585 | 1.5082e-09 |
| Welch ANOVA | 19.7782 | 2 | 1982.3983 | 3.1263e-09 |
| Survey-Weighted Wald F-test | 18.5279 | 2 | 15 | 8.8545e-05 |

All three methods reject the null hypothesis of equal
group means at the 0.05 significance level.

The survey-weighted Wald F-test is the primary
population-oriented omnibus analysis.

Classical and Welch ANOVA are included as unweighted
educational and comparative benchmarks.

The survey-weighted analysis uses the ordinary Wald
F approximation with survey design degrees of freedom,
rather than an adjusted Wald F-test.

#### Preliminary Numerical Validation

The Taylor covariance matrix was validated through
comparisons with the existing survey-weighted mean
difference estimators.

The validation included:

- Preservation of the full survey design frame.
- Preservation of analytical group counts.
- Covariance matrix symmetry.
- Consistency between variances and standard errors.
- Positive definiteness of the contrast covariance matrix.
- Consistency of pairwise mean differences and their
  Taylor standard errors.
- Preservation of survey design degrees of freedom.

All 77 existing automated tests continue to pass.

Dedicated ANOVA unit and regression tests have subsequently
been implemented to verify the established numerical results.

#### Post-hoc Pairwise Comparisons

Following the rejection of the omnibus null hypothesis,
three pairwise comparisons were conducted:

- Former minus Never.
- Current minus Never.
- Current minus Former.

Unweighted comparisons use Welch's t-tests.

Survey-weighted comparisons use Wald t-tests with
Taylor-linearized standard errors.

Holm-Bonferroni correction is applied separately to
the unweighted and survey-weighted families, each
containing three comparisons.

These families are separate from the previously
defined age-group and diabetes-status hypothesis family.

##### Unweighted Pairwise Results

| Comparison | Difference (mmHg) | 95% CI | P-value | Holm-adjusted P-value | Adjusted Decision |
|---|---:|---|---:|---:|---|
| Former minus Never | 3.013296 | [1.900899, 4.125693] | 1.176770e-07 | 3.530311e-07 | Reject H0 |
| Current minus Never | 3.253052 | [1.819014, 4.687090] | 9.361957e-06 | 1.872391e-05 | Reject H0 |
| Current minus Former | 0.239756 | [-1.371205, 1.850718] | 0.770392 | 0.770392 | Fail to reject H0 |

##### Survey-Weighted Pairwise Results

| Comparison | Difference (mmHg) | 95% CI | P-value | Holm-adjusted P-value | Adjusted Decision |
|---|---:|---|---:|---:|---|
| Former minus Never | 3.823469 | [2.245288, 5.401650] | 0.000115473 | 0.000346418 | Reject H0 |
| Current minus Never | 3.235837 | [1.659652, 4.812022] | 0.000542623 | 0.001085245 | Reject H0 |
| Current minus Former | -0.587632 | [-2.529984, 1.354721] | 0.528770 | 0.528770 | Fail to reject H0 |

The reported 95% confidence intervals are nominal
individual confidence intervals and are not adjusted
for simultaneous coverage.

The adjusted statistical decisions are based on
Holm-adjusted p-values at the 0.05 significance level.

Both inference methods identify statistically
significant differences between former and never
smokers and between current and never smokers.

Neither method provides sufficient evidence of a
mean SBP difference between current and former smokers.

Survey-weighted results are prioritized for
population-oriented interpretation.

##### Numerical Validation

The pairwise comparison implementation was validated
through the following checks:

- Verification of all six expected statistical results.
- Preservation of the two separate testing families.
- Validation of Welch test statistics and p-values
  against SciPy.
- Preservation of established survey-weighted estimates
  and Taylor standard errors.
- Preservation of survey design degrees of freedom.
- Verification of Holm-adjusted p-values using
  manual calculations.
- Consistency of adjusted statistical decisions.

All preliminary numerical checks passed.

All 77 existing automated tests continue to pass.

#### ANOVA Outputs

The ANOVA module generates six numerical output files.

| Output | Description |
|---|---|
| `outputs/phase3_anova_group_statistics.csv` | Weighted and unweighted smoking-group descriptive statistics |
| `outputs/phase3_anova_assumptions.csv` | Variance homogeneity assessment |
| `outputs/phase3_anova_classical_table.csv` | Classical ANOVA decomposition and statistical results |
| `outputs/phase3_anova_omnibus.csv` | Classical, Welch, and survey-weighted omnibus test results |
| `outputs/phase3_anova_covariance.csv` | Taylor covariance matrix of survey-weighted group means |
| `outputs/phase3_anova_pairwise.csv` | Pairwise mean differences, confidence intervals, p-values, and Holm-adjusted decisions |

Numerical results are exported with sufficient precision
to support statistical verification and reproducibility.

#### ANOVA Visualization

The ANOVA analysis generates four statistical figures.

| Figure | Description |
|---|---|
| `figures/phase3_anova_boxplot.png` | SBP distributions across smoking status groups |
| `figures/phase3_anova_qqplots.png` | Normal Q-Q plots of within-group residuals |
| `figures/phase3_anova_group_means.png` | Survey-weighted group means and nominal 95% confidence intervals |
| `figures/phase3_anova_pairwise.png` | Unweighted and survey-weighted pairwise mean differences |

##### Survey-Weighted Group Means

![Survey-Weighted Mean SBP by Smoking Status](figures/phase3_anova_group_means.png)

The points represent survey-weighted mean SBP estimates,
and the horizontal lines represent nominal 95%
confidence intervals.

Former and current smokers have higher estimated mean
SBP than never smokers in the unadjusted survey-weighted
analysis.

Overlap between individual group confidence intervals
should not be used as a formal test of pairwise
statistical significance.

##### Post-hoc Pairwise Comparisons

![Post-hoc Pairwise Comparisons](figures/phase3_anova_pairwise.png)

The figure compares unweighted Welch and survey-weighted
Wald pairwise mean differences.

The horizontal lines represent nominal 95% confidence
intervals, while the vertical dashed line represents
the null difference of zero.

Filled markers indicate statistically significant
differences after Holm-Bonferroni correction.

Open markers indicate comparisons for which the null
hypothesis was not rejected after correction.

The confidence intervals are not adjusted for
simultaneous coverage. Adjusted statistical decisions
are based on Holm-adjusted p-values within each
comparison family.

#### Running ANOVA Independently

The ANOVA analysis can be executed independently
from the repository root:

```bash
python -c "from src.phase3.data_preparation import prepare_data; from src.phase3.anova import run_anova; run_anova(prepare_data())"
```

ANOVA is automatically executed as part of the main
Phase 3 pipeline.

The independent execution command is provided for
development, debugging, and numerical validation.

#### Statistical Interpretation and Limitations

All three omnibus methods provide statistical
evidence against equality of mean SBP across
smoking status groups.

Following Holm-Bonferroni correction, both
unweighted and survey-weighted pairwise analyses
identify statistically significant differences
for:

- Former smokers compared with never smokers.
- Current smokers compared with never smokers.

Neither method provides sufficient evidence of
a statistically significant mean SBP difference
between current and former smokers.

Failure to reject the null hypothesis does not
establish equality or equivalence between groups.

The survey-weighted analysis is prioritized for
population-oriented statistical interpretation.

The estimated difference between current and former
smokers changes direction after survey weighting,
although neither estimate is statistically significant.

Differences between weighted and unweighted estimates
are descriptive and should not be interpreted as
formal tests between the estimators.

The reported comparisons are unadjusted for
potential confounding variables, including age,
BMI, diabetes status, and sex.

Statistical significance should not be interpreted
as evidence of causation or practical importance.

Effect size assessment is reported in the subsequent
Phase 3 effect size section.

The ANOVA module has been integrated into the main
Phase 3 execution pipeline.

The complete pipeline has been executed successfully,
including all previously implemented statistical
analyses and ANOVA.

All previously tracked statistical outputs and
figures remain unchanged following execution.

Dedicated ANOVA unit and regression tests have been
implemented successfully.

All 20 ANOVA tests and all 97 existing project tests
passed, providing evidence of numerical consistency
and preservation of established statistical results.

#### ANOVA Status

The ANOVA analysis is complete.

Classical ANOVA, Welch ANOVA, and the survey-weighted
Wald F-test provide statistical evidence against equality
of mean SBP across smoking status groups.

Following Holm-Bonferroni correction, both unweighted
and survey-weighted analyses identify statistically
significant differences between former and never smokers
and between current and never smokers.

Neither approach provides sufficient evidence of a
mean SBP difference between current and former smokers.

Survey-weighted inference is prioritized for
population-oriented interpretation.

The comparisons are unadjusted and should not be
interpreted as causal effects of smoking status.

Statistical significance does not independently
establish practical or clinical importance.

Effect size and practical significance assessment
has been completed and is reported below.

The ANOVA implementation, statistical reporting,
visualization, pipeline integration, automated testing,
and final statistical documentation are complete.

All 20 dedicated ANOVA tests and all 97 project tests
passed successfully.

### Effect Size and Practical Significance

Effect size analysis complements hypothesis testing by quantifying
the magnitude of observed differences in systolic blood pressure.

Survey-weighted mean differences are prioritized for population-oriented
interpretation. Unweighted Cohen's d and classical ANOVA effect sizes
are reported as descriptive benchmarks.

| Comparison | Survey-weighted difference (mmHg) | Nominal 95% CI | Unweighted Cohen's d | Magnitude |
|---|---:|---|---:|---|
| Age: 50+ minus 20-49 | 12.223 | [11.229, 13.217] | 0.752 | Medium |
| Diabetes: Yes minus No | 6.273 | [4.340, 8.205] | 0.299 | Small |
| Former minus Never | 3.823 | [2.245, 5.402] | 0.171 | Very small |
| Current minus Never | 3.236 | [1.660, 4.812] | 0.184 | Very small |
| Current minus Former | -0.588 | [-2.530, 1.355] | 0.013 | Very small |

The largest observed difference is associated with age group.

Smoking-status comparisons demonstrate that statistically significant
differences may have very small standardized effect sizes.

Classical one-way ANOVA produced the following overall effect sizes:

| Measure | Estimate |
|---|---:|
| Eta squared | 0.007248 |
| Omega squared | 0.006891 |

Smoking status accounts for approximately 0.725% of the observed
unweighted SBP variation according to eta squared.

These measures are not derived from the survey-weighted Wald F-test.

Confidence intervals are reported for raw mean differences.
Standardized and omnibus effect sizes are reported as point estimates.

Conventional effect size categories are descriptive guidelines,
not thresholds of clinical importance.

The observed associations are unadjusted and do not establish causality.

#### Numerical Outputs

- `outputs/phase3_effect_size_pairwise.csv`
- `outputs/phase3_effect_size_anova.csv`

![Effect sizes](figures/phase3_effect_sizes.png)

The effect size analysis is automatically executed as part of
the main Phase 3 pipeline.

All eight dedicated effect size tests passed successfully.

#### Detailed Pairwise Effect Size Results

| Comparison | Unweighted Difference (mmHg) | Survey-Weighted Difference (mmHg) | Cohen's d | Magnitude |
|---|---:|---:|---:|---|
| 50+ minus 20-49 | 12.665775 | 12.222917 | 0.752230 | Medium |
| Diabetes: Yes minus No | 5.327326 | 6.272576 | 0.298625 | Small |
| Former minus Never | 3.013296 | 3.823469 | 0.170950 | Very small |
| Current minus Never | 3.253052 | 3.235837 | 0.183784 | Very small |
| Current minus Former | 0.239756 | -0.587632 | 0.012833 | Very small |

Cohen's d is calculated exclusively for the unweighted
comparisons.

Survey-weighted raw mean differences remain the primary
population-oriented effect magnitude estimates.

Among the examined comparisons, the age-group
comparison has the largest unweighted standardized
effect size.

The diabetes-status comparison has a small
standardized effect size.

The smoking-status comparisons involving never smokers
are statistically significant after Holm correction,
although their unweighted standardized effect sizes
are very small.

The current-versus-former smoking comparison has
an unweighted standardized effect size close to zero.

These results illustrate the distinction between
statistical significance and effect magnitude.

Conventional Cohen's d categories are used as
descriptive reference points and are not treated
as definitive thresholds of clinical importance.

#### Classical ANOVA Effect Size Results

| Measure | Estimate | Percentage |
|---|---:|---:|
| Eta squared | 0.00724750123749 | 0.724750% |
| Omega squared | 0.00689076966608 | 0.689077% |

The effect sizes are calculated directly from the
previously established classical ANOVA decomposition.

The classical omnibus test remains statistically
significant, with F = 20.386398 and
p = 1.508209e-09.

However, between-group variation accounts for less
than one percent of the total observed SBP variation
in the unweighted analytical sample.

The results demonstrate the distinction between
statistical significance and overall effect magnitude.

These measures are classical unweighted benchmarks
and should not be interpreted as survey-weighted
or causal effect estimates.

Negative omega squared estimates are retained when
they arise from the bias correction rather than
being automatically truncated to zero.

#### Implementation and Preliminary Validation

Pairwise effect size calculations have been implemented
in `src/phase3/effect_size.py`.

The implementation includes:

- Cohen's d calculation using pooled sample variance.
- Descriptive effect magnitude classification.
- Validation of invalid statistical inputs.
- Verification of analytical group counts.
- Reuse of previously calculated pairwise comparisons.
- Preservation of original statistical results.

The analysis produces 10 comparison results,
consisting of five unweighted and five survey-weighted
comparisons.

Cohen's d is calculated for the five unweighted
comparisons.

The corresponding standardized effect size fields
remain missing for survey-weighted comparisons.

Previously calculated mean differences, confidence
intervals, p-values, and multiple testing results
are preserved without modification.

Preliminary numerical checks were completed
successfully.

All 97 existing automated tests continue to pass.

#### Implementation Status

The statistical design, pairwise effect size estimation,
and classical ANOVA effect size calculations are complete.

Cohen's d is calculated for unweighted pairwise comparisons.

Eta squared and omega squared are calculated using
the existing classical ANOVA decomposition.

Preliminary numerical validation using synthetic data
and the NHANES analytical sample passed successfully.

All 97 existing automated tests continue to pass.

Numerical result export, visualization, pipeline
integration, dedicated effect size testing, and final
statistical interpretation are complete.

The implementation reuses the hypothesis testing and ANOVA
results returned by the main pipeline without repeating
the underlying statistical calculations.

### Automated Testing

The project currently includes 105 automated tests implemented
using Python's built-in `unittest` framework, consisting of
68 unit tests and 37 regression tests.

| Test module | Unit tests | Regression tests | Total |
|---|---:|---:|---:|
| Statistical inference | 7 | 9 | 16 |
| Group comparisons | 7 | 2 | 9 |
| Hypothesis testing and Holm correction | 17 | 5 | 22 |
| Bootstrap inference | 19 | 11 | 30 |
| ANOVA | 13 | 7 | 20 |
| Effect size analysis | 5 | 3 | 8 |
| **Total** | **68** | **37** | **105** |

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
- Numerical correctness of Holm-Bonferroni adjustment.
- Preservation of original hypothesis order.
- Monotonicity and boundary behavior of adjusted p-values.
- Validation of invalid and tied p-values.
- Selection of the primary survey hypothesis family.
- Preservation of original unadjusted test results.
- Regression checks for Holm-adjusted NHANES p-values.
- Preservation of adjusted p-value precision during CSV export.
- Weighted median estimation under equal and unequal weights.
- Weighted median invariance to common weight scaling.
- Handling of unsorted observations.
- Validation of invalid values and sampling weights.
- IID bootstrap output structure and replication counts.
- IID bootstrap reproducibility.
- Bootstrap behavior for constant observations.
- Stratified PSU-level survey bootstrap resampling.
- Preservation of the analytical survey domain.
- Survey bootstrap reproducibility.
- Validation of unsupported survey design structures.
- Preservation of original bootstrap inputs.
- Regression checks for NHANES bootstrap point estimates.
- Regression checks for bootstrap standard errors.
- Regression checks for all seven confidence intervals.
- Confidence interval width consistency.
- Bootstrap bias calculation.
- Order-statistic confidence interval ranks and theoretical coverage.
- Preservation of bootstrap configuration metadata.
- Preservation of analytical benchmark degrees of freedom.
- Preservation of numerical precision and missing values during CSV export.
- Smoking-group extraction and input validation.
- Smoking-group descriptive statistics.
- Brown-Forsythe variance homogeneity assessment.
- Classical ANOVA sums of squares and F-statistic.
- Welch ANOVA test statistics and degrees of freedom.
- Survey-weighted group means and Taylor covariance estimation.
- Preservation of survey analytical domains.
- Survey-weighted Wald F-test calculations.
- Detection of singular contrast covariance matrices.
- Survey-weighted group confidence intervals.
- Validation of inconsistent analytical group counts.
- Regression checks for NHANES omnibus ANOVA results.
- Pairwise mean differences and Holm-adjusted p-values.
- Preservation of separate multiple testing families.
- ANOVA CSV output structure and numerical precision.
- Cohen's d magnitude, direction, and zero differences.
- Invalid Cohen's d inputs and magnitude classification boundaries.
- Eta squared and omega squared against synthetic ANOVA results.
- Preservation of negative omega squared estimates.
- NHANES pairwise and classical ANOVA effect size regression checks.
- Preservation of original comparison results and missing weighted Cohen's d values.
- Effect size CSV export, p-value precision, and figure generation.

Run all tests from the repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The NHANES regression tests require the original source datasets to be available locally.

The bootstrap test suite includes 30 dedicated automated tests,
consisting of 19 unit tests and 11 regression tests.

All 77 automated tests pass, confirming the preservation of
previously established statistical results and the numerical
consistency of the bootstrap implementation.

Following the implementation of classical ANOVA, Welch ANOVA,
the survey-weighted Wald F-test, and post-hoc pairwise
comparisons, all 77 existing automated tests continue to pass.

Preliminary numerical validation has confirmed consistency
between survey-weighted ANOVA covariance estimates and
existing pairwise mean difference estimators.

Welch pairwise test statistics and p-values were validated
against SciPy.

Holm-adjusted p-values were also validated independently
within each smoking-status comparison family using
manual calculations.

The ANOVA test suite includes 20 dedicated automated tests,
consisting of 13 unit tests and 7 regression tests.

Unit tests use controlled synthetic data to verify statistical
calculations, survey covariance estimation, input validation,
and undefined statistical conditions.

Regression tests verify the established NHANES results,
including smoking-group estimates, omnibus tests, Taylor
covariance estimates, pairwise comparisons, and Holm-adjusted
statistical decisions.

ANOVA regression tests execute the analysis once and reuse
the resulting statistical tables.

CSV export is tested using a temporary output directory,
while visualization functions are mocked to prevent
unnecessary figure generation and modification of tracked
project outputs.

All 97 automated tests passed successfully in 3.150 seconds
during the earlier ANOVA verification run.

Following effect size pipeline integration, all 97 existing
tests also passed in 3.792 seconds.

The dedicated effect size test suite includes eight tests:
five unit tests and three NHANES regression tests.
The tests cover controlled calculations, numerical consistency,
preservation of existing comparisons, CSV precision, and
figure generation in a temporary directory.

The expanded suite now comprises 105 automated tests.

Successful automated testing provides evidence of software
correctness and numerical consistency under the tested
conditions. It does not independently establish the validity
of all statistical assumptions.

The complete Phase 3 pipeline has also been executed successfully,
with no unintended changes to previously generated statistical
outputs and figures.

### Reproducibility

A centralized configuration module controls statistical settings, file paths, and simulation parameters.

Sampling distribution simulations use a fixed random seed of 42 and 5,000 replications for each sample size.

Bootstrap simulations use a fixed random seed of 42 and 5,000 replications for each resampling method.

Statistical calculations and visualization functions are separated to support numerical validation and prevent unnecessary repetition of simulations.

Bootstrap results are calculated once per analysis run and reused for numerical reporting and figure generation.

The refactoring process was accompanied by regression tests to verify that previously established numerical results were preserved.

### Statistical Considerations

Unweighted IID analyses are included as educational and comparative benchmarks.

Survey-weighted estimates and Taylor standard errors account for the available NHANES sampling design information.

The survey bootstrap preserves the available stratification and PSU structure through design-aware resampling and replicate weight construction.

However, the survey bootstrap is an approximation and does not reproduce every aspect of the original NHANES sampling design.

Complete-case selection may introduce additional selection bias, which is not necessarily eliminated by applying the original sampling weights.

High SBP is operationally defined as a mean systolic blood pressure of at least 130 mmHg and should not be interpreted as a clinical diagnosis of hypertension.

Statistical significance should not be interpreted as evidence of practical importance or causation.

The observational nature of NHANES and potential confounding variables should be considered when interpreting statistical associations.

### Phase 3 Status

Phase 3 statistical implementation, numerical validation,
documentation, and final PDF report preparation are complete.
Final submission packaging and release tagging remain pending.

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
- [x] P-value interpretation.
  - [x] Statistical interpretation of p-values.
  - [x] Multiple testing correction.
  - [x] Numerical validation of adjusted p-values.
  - [x] Final documentation and interpretation.
- [x] Bootstrap confidence intervals.
  - [x] Statistical design and parameter selection.
  - [x] IID and survey bootstrap implementation.
  - [x] Confidence interval estimation and comparison.
  - [x] Result tables and visualization.
  - [x] Pipeline integration.
  - [x] Automated testing and numerical validation.
  - [x] Final documentation and interpretation.
- [x] Analysis of variance.
  - [x] Statistical design and hypothesis definition.
  - [x] Group descriptive statistics and assumption assessment.
  - [x] Classical and Welch one-way ANOVA.
  - [x] Survey-weighted Wald F-test.
  - [x] Pairwise comparisons and multiple testing correction.
  - [x] Result tables and visualization.
  - [x] Pipeline integration.
  - [x] Automated testing and numerical validation.
  - [x] Final documentation and interpretation.
- [x] Effect size and practical significance.
  - [x] Statistical design and effect size measure selection.
  - [x] Pairwise effect size implementation.
  - [x] Classical ANOVA effect size implementation.
  - [x] Result tables and visualization.
  - [x] Pipeline integration.
  - [x] Automated testing and numerical validation.
  - [x] Final documentation and interpretation.
- [x] Final Phase 3 PDF report preparation.
- [ ] Final submission packaging and release tagging.

All planned Phase 3 statistical analyses have been implemented,
integrated, and validated.

The complete pipeline executes successfully, and all 105 automated
tests pass.

The final Phase 3 PDF report is complete.
Final submission packaging and release tagging remain pending.

### Phase 3 Report

The complete Phase 3 statistical analysis, methodological
explanations, numerical results, visualizations, and statistical
interpretations are available in the following documents:

- [Phase 3 Final Report (PDF)](reports/phase3.pdf)
- [Phase 3 Detailed Report (Markdown)](reports/phase3_draft.md)
