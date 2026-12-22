
# PROJECT_CARD — Route A: NHANES 2021–2023

**Status:** Phases 1 and 2 completed. All Phase 3 statistical
inference tasks (3.1–3.9), numerical validation, documentation,
and final PDF reporting are complete. The project includes
105 automated tests (68 unit and 37 regression tests).
Final submission packaging and release tagging remain pending.
Topic approval status to be confirmed.

## 1. Dataset and selected files

- **Path:** A — CDC/NCHS National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023.
- **Public-use data files:** `DEMO_L.xpt` (demographics and sampling design), `BMX_L.xpt` (body measures), `SMQ_L.xpt` (cigarette smoking), `DIQ_L.xpt` (diabetes questionnaire), `BPXO_L.xpt` (oscillometric blood pressure).
- **Linkage key:** `SEQN` (participant identifier). Confirm one record per participant in each selected file before joining.

## 2. Provisional project title

**Associations of Age, Body Mass Index, Smoking Status, and Diagnosed Diabetes with Systolic Blood Pressure Among U.S. Adults: NHANES 2021–2023**

## 3. Primary statistical question

Among U.S. adults aged 20 years and older, how are age, BMI, and cigarette-smoking status associated with systolic blood pressure (SBP)?

**Additional question:** Is self-reported clinician-diagnosed diabetes associated with higher mean SBP after statistical adjustment for age, BMI, smoking status, and sex?

## 4. Observation unit and interpretable population

- **Unit of observation:** One NHANES participant (one analytic record per `SEQN`).
- **Target population:** Civilian, noninstitutionalized U.S. adults aged 20+ represented by NHANES 2021–2023, subject to measurement eligibility, missingness, and complex survey design.
- **Study type:** Observational, cross-sectional survey; associations do not establish causality.

## 5. Main variables and measurement scales

| Variable | File / candidate code | Scale | Role |
|---|---|---|---|
| Systolic blood pressure (mmHg) | BPXO_L / `BPXOSY1`, `BPXOSY2`, `BPXOSY3` | Quantitative continuous | Outcome |
| Age (years) | DEMO_L / `RIDAGEYR` | Quantitative discrete (integer years; ages 80+ top-coded as 80) | Main explanatory |
| Body mass index (kg/m²) | BMX_L / `BMXBMI` | Quantitative continuous | Main explanatory |
| Smoking status | SMQ_L / `SMQ020`, `SMQ040` | Nominal, three groups: never/former/current | Main explanatory |
| Diagnosed diabetes status | DIQ_L / `DIQ010` | Binary, yes/no after handling other response codes | Additional explanatory |
| Sex | DEMO_L / `RIAGENDR` | Nominal, binary coding in release | Adjustment variable |

**Operational definition of SBP:** The participant-level systolic blood pressure variable (`SBP_mean`) is calculated as the arithmetic mean of available valid readings from `BPXOSY1`, `BPXOSY2`, and `BPXOSY3`. Each participant contributes one SBP value, regardless of the number of valid readings.

In the final analytical sample of 5,588 participants, 5 had one valid reading, 15 had two valid readings, and 5,568 had three valid readings.

The analytical sample is restricted to participants satisfying the documented eligibility and complete-case criteria.

Smoking and diabetes questionnaire response codes must be interpreted according to their CDC codebooks; questionnaire skips should not automatically be treated as ordinary missing values.

## 6. Question type

Primarily **associational**, with descriptive comparisons across smoking and diabetes groups and a multivariable linear regression in later phases.

This is not an intervention or causal-effect study.

## 7. Preliminary scientific hypotheses

- Age and BMI may be associated with SBP.
- SBP may differ across cigarette-smoking categories.
- Diagnosed diabetes may show an additional association with SBP after adjustment for other selected variables.

These are testable hypotheses, not assumed findings.

The age-group and diabetes-status null and alternative hypotheses are specified in Section 12.5.

## 8. Initial anticipated limitations

1. Missing BP, BMI, or questionnaire measurements and potential selection bias from complete-case restriction.
2. Self-reported smoking and diagnosed diabetes, including misclassification and undiagnosed diabetes.
3. Potential confounding by antihypertensive medication, medical history, and other unmeasured factors.
4. Complex NHANES stratified, clustered sampling and unequal selection probabilities; standard unweighted uncertainty estimates may be inappropriate for population inference.
5. Cross-sectional observational design cannot identify the causal effects of BMI, smoking, or diabetes on BP.

## 9. Survey design and early data feasibility

- Survey design variables in DEMO_L:
  - `WTMEC2YR` — Examination sampling weights.
  - `SDMVSTRA` — Survey strata.
  - `SDMVPSU` — Primary sampling units.

- Survey design variables must be used according to the applicable 2021–2023-specific CDC guidance.

- The five source files were verified as readable:

| Dataset | Number of records |
|---|---:|
| DEMO_L | 11,933 |
| BMX_L | 8,860 |
| BPXO_L | 7,801 |
| SMQ_L | 9,015 |
| DIQ_L | 11,744 |

These are source file record counts, not the final analytical sample size.

Phase 1 analysis identified 7,809 adults aged 20 years and older.

After applying the predefined eligibility criteria, excluding missing or unsuitable values in the main analytical variables, and checking survey design requirements, the final complete-case analytical sample contained 5,588 participants.

The full survey design frame contains 11,933 records.

The analytical sample includes:

- 15 survey strata.
- 30 stratum-PSU combinations.
- 15 survey design degrees of freedom.

The sequential exclusion counts, missing-data assessment, and data validity checks are documented in `reports/phase1_draft.md` and reproduced by `src/phase1_quality_audit.py`.

## 10. Research scope

Keep SBP as the **single primary outcome**.

Diabetes is an additional explanatory variable, not a second modeled outcome.

Distinguish crude associations from adjusted associations and from causal claims.

## 11. Phase 2: Probability and Probability Distributions

### 11.1. Events and Random Variables

For the probability analysis in Phase 2, two binary events are defined:

- **Event A (High_SBP):** A participant has a mean systolic blood pressure (`SBP_mean`) of at least 130 mmHg.
- **Event B (Has_Diabetes):** A participant reports clinician-diagnosed diabetes (`Diabetes_Status = Yes`).

The primary quantitative random variable is `SBP_mean`, representing the systolic blood pressure of a randomly selected participant from the analytical sample.

The threshold of 130 mmHg is used as an operational definition for the probability analysis and does not represent a standalone clinical diagnosis of hypertension.

### 11.2. Statistical Analysis Scope

Phase 2 focuses on empirical probabilities and probability distributions related to the main research question.

The analysis includes:

- Marginal probabilities.
- Joint probabilities.
- Conditional probabilities.
- Examination of event independence.
- Bayes' theorem.
- Binomial distribution.
- Continuous SBP distribution.
- Expectation and variance.
- Covariance between BMI and SBP.
- Weighted and unweighted probability estimates.
- Conditional probabilities by age group.

Initial empirical probabilities are calculated using the unweighted analytical sample.

Survey-weighted probabilities are examined separately to illustrate the effect of NHANES sampling weights.

The probability analysis is descriptive and exploratory.

Formal hypothesis testing and regression analysis are reserved for later phases.

**Status:** Completed.

## 12. Phase 3: Sampling, Estimation, and Statistical Inference

### 12.1. Population Parameters

The main population parameters considered in Phase 3 are:

- Mean systolic blood pressure among eligible adults.
- Median systolic blood pressure among eligible adults.
- Proportion of adults with mean SBP of at least 130 mmHg.
- Differences in mean SBP between relevant population subgroups.

SBP remains the primary quantitative outcome.

### 12.2. Statistical Inference Strategy

Two complementary approaches are considered:

- Unweighted IID analyses as educational benchmarks.
- Survey-weighted inference accounting for examination weights, strata, and primary sampling units.

Taylor linearization is used to estimate sampling variability under the complex survey design.

The default confidence level is 95%.

The nominal significance level for hypothesis testing is 0.05.

Standard errors and confidence intervals are calculated according to the assumptions and requirements of each statistical method.

Survey-weighted analyses are prioritized for population-oriented inference.

### 12.3. Two-Group Comparisons

The initial comparison considers two predefined age groups:

- Reference group: adults aged 20–49 years.
- Comparison group: adults aged 50 years or older.

The parameter of interest is the difference in mean SBP between the older and younger groups, expressed in mmHg.

Welch confidence intervals are used for the unweighted benchmark.

Survey-weighted confidence intervals are constructed using Taylor linearization of the mean difference.

The two age groups contain distinct participants.

However, their survey-weighted estimates may be correlated because they share the same sampling design.

The covariance between survey-weighted group mean estimates is accounted for through the linearized mean contrast.

**Status:** Completed.

### 12.4. Interpretation Scope

Phase 3 group comparisons represent crude, unadjusted associations.

Adjusted associations involving age, BMI, smoking status, diagnosed diabetes, and sex will be examined through regression analysis in Phase 4.

Statistical significance must be distinguished from practical and clinical importance.

Neither weighted nor unweighted group comparisons establish causal relationships.

### 12.5. Hypothesis Testing

Phase 3 investigates two primary statistical hypotheses concerning mean systolic blood pressure.

#### Hypothesis 1: Age-group Difference

- Outcome: Mean systolic blood pressure.
- Reference group: Adults aged 20–49 years.
- Comparison group: Adults aged 50 years or older.
- H0: The population mean SBP difference is zero.
- H1: The population mean SBP difference is nonzero.

#### Hypothesis 2: Diabetes-status Difference

- Outcome: Mean systolic blood pressure.
- Reference group: Participants without diagnosed diabetes.
- Comparison group: Participants with diagnosed diabetes.
- H0: The population mean SBP difference is zero.
- H1: The population mean SBP difference is nonzero.

#### Statistical Testing Strategy

- Two-sided hypothesis tests.
- Nominal significance level: alpha = 0.05 per test.
- Unweighted benchmark: Welch's two-sample t-test.
- Primary inference: Survey-weighted Wald t-test using Taylor-linearized standard errors.

Both comparisons represent crude, unadjusted associations.

Statistical significance does not establish causality or clinical importance.

Smoking-related differences across three groups are examined separately through analysis of variance in Phase 3 (Section 12.8).

**Status:** Completed.

### 12.6. P-value Interpretation and Multiple Testing Policy

P-values are interpreted as measures of compatibility between observed data and the specified null hypothesis under the assumptions of the statistical model.

A p-value is not:

- The probability that the null hypothesis is true.
- The probability that the observed result occurred purely by chance.
- A measure of effect size.
- A measure of clinical or practical importance.

The multiple testing policy is defined as follows:

- Primary hypothesis family:
  - Survey-weighted age-group SBP comparison.
  - Survey-weighted diabetes-status SBP comparison.
- Family size: 2.
- Family-wise significance level: 0.05.
- Correction method: Holm-Bonferroni.
- Unweighted IID Welch tests are educational benchmarks and are excluded from the primary correction family.
- Original and adjusted p-values are reported separately.

Multiple testing correction is reported as a supplementary sensitivity analysis introduced after the initial hypothesis testing results were obtained.

The correction applies only to the two specified primary survey hypotheses and does not imply study-wide control of the family-wise error rate.

Separate Holm-Bonferroni correction families are defined for the smoking-status post-hoc comparisons in Section 12.8. The original age and diabetes correction policy remains unchanged.

**Status:** Completed.

### 12.7. Bootstrap Confidence Intervals

#### Statistical Design

- Primary statistic: Median systolic blood pressure (SBP).
- Benchmark statistic: Mean systolic blood pressure (SBP).
- Analytical domain: Adults aged 20 years and older satisfying the established complete-case eligibility criteria.
- Analytical sample size: 5,588 participants.
- Bootstrap replications: 5,000 per resampling method.
- Random seed: 42.
- Nominal confidence level: 95%.

#### IID Bootstrap

- Individual-level resampling with replacement.
- Unweighted mean and median estimation.
- Educational and comparative benchmark only.

The IID bootstrap does not account for the original NHANES complex survey design.

#### Complex Survey Bootstrap

- Stratified PSU-level resampling.
- Rao-Wu rescaled bootstrap under a first-stage with-replacement approximation.
- Preservation of the full survey design frame.
- Application of the established analytical domain.
- Use of MEC examination sampling weights.
- Construction of replicate survey weights.
- Recalculation of survey-weighted mean and median estimates for each bootstrap replication.

The survey design consists of 15 strata and two PSUs per stratum.

The survey bootstrap implementation preserves the available stratification and PSU structure.

#### Confidence Interval Estimation

The primary bootstrap confidence interval method is the percentile method.

Additional statistical diagnostics include:

- Bootstrap standard error.
- Bootstrap mean estimate.
- Estimated bootstrap bias.
- Confidence interval lower and upper bounds.
- Confidence interval width.

The following analytical benchmarks are used:

- Order-statistic confidence intervals for the IID median.
- Student's t confidence intervals for the IID mean.
- Taylor linearization confidence intervals for the survey-weighted mean.

The theoretical confidence level of the order-statistic interval is calculated using binomial probabilities under the continuous IID assumption.

Taylor linearization remains the primary variance estimation benchmark for the survey-weighted mean.

#### Statistical Results

All estimates, standard errors, and confidence interval bounds are expressed in mmHg.

| Parameter | Method | Estimate | Lower CI | Upper CI | CI Width |
|---|---|---:|---:|---:|---:|
| Mean SBP | IID Bootstrap Percentile | 122.7434 | 122.2889 | 123.2060 | 0.9170 |
| Mean SBP | IID analytical t | 122.7434 | 122.2730 | 123.2138 | 0.9408 |
| Mean SBP | Survey Bootstrap Percentile | 121.0218 | 120.3650 | 121.7439 | 1.3789 |
| Mean SBP | Survey Taylor | 121.0218 | 120.2733 | 121.7703 | 1.4970 |
| Median SBP | IID Bootstrap Percentile | 120.3333 | 119.6667 | 120.6667 | 1.0000 |
| Median SBP | IID Order-statistic | 120.3333 | 119.6667 | 120.6667 | 1.0000 |
| Median SBP | Survey Bootstrap Percentile | 119.0000 | 118.3333 | 119.6667 | 1.3333 |

In the analyzed sample, the survey bootstrap confidence interval widths are approximately:

- 50.37% greater for the mean SBP.
- 33.33% greater for the median SBP.

These comparisons are descriptive and demonstrate differences in estimated uncertainty between IID and survey-weighted inference.

#### Statistical Interpretation and Limitations

- Survey bootstrap is a supplementary design-aware approximation and does not reconstruct the complete original NHANES sampling and weighting procedure.
- Agreement between bootstrap and analytical confidence intervals provides a numerical consistency check, not proof of nominal confidence interval coverage.
- The unweighted median uses the sample median convention, while the weighted median uses the inverse weighted empirical cumulative distribution function.
- Differences between weighted and unweighted median estimates should not be attributed exclusively to survey weighting.
- Differences between IID and survey estimates are not formal hypothesis tests between estimators.
- Complete-case selection may introduce additional selection bias.
- Survey-weighted analyses do not eliminate all potential confounding or selection bias.
- Bootstrap results do not establish causal relationships.

#### Implementation Status

- [x] Statistical design and parameter selection.
- [x] IID bootstrap estimation for mean and median SBP.
- [x] Stratified PSU-level survey bootstrap estimation.
- [x] Weighted median estimation.
- [x] Percentile bootstrap confidence intervals.
- [x] Comparison with analytical confidence intervals.
- [x] Bootstrap standard error and bias estimation.
- [x] Numerical result export and visualization.
- [x] Phase 3 pipeline integration.
- [x] Automated testing and numerical validation.
- [x] Final statistical interpretation and documentation.

#### Deliverables

- `src/phase3/bootstrap.py`
- `tests/test_bootstrap.py`
- `outputs/phase3_bootstrap_intervals.csv`
- `figures/phase3_bootstrap_distributions.png`
- `figures/phase3_bootstrap_comparisons.png`

**Status:** Completed.


### 12.8. Analysis of Variance (ANOVA)

#### Research Question

Does mean systolic blood pressure differ across never,
former, and current smokers?

#### Variables and Groups

- Outcome: Mean systolic blood pressure (`SBP_mean`).
- Grouping variable: `Smoking_Status`.
- Reference group: Never smokers.
- Analytical sample size: 5,588 participants.

| Smoking status | Sample size |
|---|---:|
| Never | 3295 |
| Former | 1459 |
| Current | 834 |
| **Total** | **5588** |

#### Statistical Hypotheses

- H0: Mean SBP is equal across all three smoking groups.
- H1: At least one pair of group means differs.
- Significance level: 0.05.
- Nominal confidence level: 95%.

#### Statistical Methods

Three complementary statistical methods are considered:

1. **Classical One-Way ANOVA**

   Unweighted IID benchmark assuming equal group variances.

2. **Welch One-Way ANOVA**

   Unweighted sensitivity analysis that does not require
   equal group variances.

3. **Survey-Weighted Wald F-test**

   Primary population-oriented inference method accounting
   for the available NHANES complex sampling design.

The survey-weighted analysis accounts for:

- Examination sampling weights (`WTMEC2YR`).
- Survey strata (`SDMVSTRA`).
- Primary sampling units (`SDMVPSU`).
- Covariance between survey-weighted group means.
- Preservation of the full survey design frame.
- Application of the established analytical domain.

The survey omnibus test uses two linearly independent contrasts
and Taylor-linearized covariance estimation.

The selected Wald F approximation uses:

- Numerator degrees of freedom: 2.
- Survey design denominator degrees of freedom: 15.

The survey-weighted Wald F-test is not equivalent to
classical ANOVA with sampling weights simply added.

#### Assumption Assessment

The following assumptions and data characteristics
were examined:

- Valid quantitative outcome.
- Mutually exclusive group membership.
- Analytical sample integrity.
- Within-group distributions and residual normality.
- Homogeneity of group variances.
- Unequal group sizes.
- Potential outliers.
- Independence limitations associated with NHANES
  clustered sampling.

Diagnostic methods included:

- Group descriptive statistics.
- Boxplots.
- Q-Q plots.
- Median-centered Levene test (Brown-Forsythe test).

The Brown-Forsythe test produced the following results:

| Statistic | Value |
|---|---:|
| Test statistic | 2.866771 |
| P-value | 0.056966 |
| Significance level | 0.05 |
| Decision | Fail to reject H0 |

The test did not provide sufficient evidence against
variance homogeneity at the 0.05 significance level.

However, this result does not establish that the group
variances are equal.

The Q-Q plots indicate departures from normality,
particularly in the upper tails of the within-group
residual distributions.

Potential outliers were retained in the analytical
sample rather than automatically removed.

Classical and Welch ANOVA are retained as educational
IID benchmarks rather than primary population inference
methods.

#### Pairwise Comparisons

Following the rejection of the omnibus null hypothesis,
three pairwise comparisons were conducted:

- Former minus Never.
- Current minus Never.
- Current minus Former.

Unweighted comparisons use Welch's t-tests.

Survey-weighted comparisons use Wald t-tests with
Taylor-linearized standard errors.

Holm-Bonferroni correction is applied separately within
each family of three pairwise comparisons at a family-wise
significance level of 0.05. This does not imply study-wide
control of the family-wise error rate.

The smoking-status hypothesis families are separate
from the previously defined age and diabetes hypothesis
family.

Original and adjusted p-values are reported separately.

Individual 95% confidence intervals are nominal and
are not interpreted as simultaneous confidence
intervals.

##### Unweighted Pairwise Results

| Comparison | Mean Difference (mmHg) | P-value | Adjusted P-value | Adjusted Decision |
|---|---:|---:|---:|---|
| Former minus Never | 3.013296 | 1.176770e-07 | 3.530311e-07 | Reject H0 |
| Current minus Never | 3.253052 | 9.361957e-06 | 1.872391e-05 | Reject H0 |
| Current minus Former | 0.239756 | 0.770392 | 0.770392 | Fail to reject H0 |

##### Survey-Weighted Pairwise Results

| Comparison | Mean Difference (mmHg) | P-value | Adjusted P-value | Adjusted Decision |
|---|---:|---:|---:|---|
| Former minus Never | 3.823469 | 0.000115473 | 0.000346418 | Reject H0 |
| Current minus Never | 3.235837 | 0.000542623 | 0.001085245 | Reject H0 |
| Current minus Former | -0.587632 | 0.528770 | 0.528770 | Fail to reject H0 |

Both methods identify statistically significant
differences between former and never smokers and
between current and never smokers after Holm correction.

Neither method provides sufficient evidence of a
statistically significant difference between current
and former smokers.

Failure to reject the null hypothesis does not
establish equality or equivalence between the groups.

Survey-weighted results are prioritized for
population-oriented statistical interpretation.

#### Interpretation Scope

The analysis examines crude, unadjusted associations
between smoking status and mean systolic blood pressure.

An omnibus rejection indicates that at least one group
mean differs but does not identify which groups differ.

Pairwise comparisons are used to investigate the
location and magnitude of group differences.

Statistical significance must be distinguished from
effect size and practical importance.

Potential confounding by age, BMI, diabetes status,
sex, medication use, and other factors must be
considered.

Adjusted associations will be examined through
regression analysis in Phase 4.

The observational nature of the NHANES data prevents
causal conclusions from these group comparisons alone.

#### Survey-Weighted Group Estimates

Survey-weighted group means and their standard errors
were estimated using domain-based Taylor linearization.

| Smoking Status | N | Weighted Mean (mmHg) | Standard Error |
|---|---:|---:|---:|
| Never | 3295 | 119.665431 | 0.510448 |
| Former | 1459 | 123.488900 | 0.465643 |
| Current | 834 | 122.901268 | 0.659824 |

The reported group counts represent unweighted
analytical sample sizes.

The full survey design frame contains 11,933 records,
including 5,588 participants in the analytical domain.

#### Preliminary Omnibus Test Results

| Method | F-statistic | Numerator df | Denominator df | P-value |
|---|---:|---:|---:|---:|
| Classical One-Way ANOVA | 20.386398 | 2 | 5585 | 1.508208511e-09 |
| Welch One-Way ANOVA | 19.778168 | 2 | 1982.398313 | 3.126254702e-09 |
| Survey-Weighted Wald F-test | 18.527924 | 2 | 15 | 8.854478707e-05 |

All three methods reject the null hypothesis of equal
group means at the 0.05 significance level.

The agreement between classical and Welch ANOVA indicates
that the omnibus conclusion is unchanged under the
unequal-variance alternative considered by Welch ANOVA.

The survey-weighted Wald F-test additionally accounts
for the available NHANES complex sampling design.

The ordinary Wald F approximation with survey design
degrees of freedom is used.

Survey-weighted inference is prioritized for
population-oriented interpretation.

The omnibus results do not identify which specific
pairs of smoking groups differ significantly.

Post-hoc pairwise comparisons with Holm-Bonferroni
correction have been implemented to identify the
specific group differences underlying the omnibus
rejection.

#### Preliminary Numerical Validation

Classical and Welch ANOVA calculations were numerically
validated against SciPy.

The survey-weighted Wald F-test was preliminarily
validated using the following checks:

- Preservation of the full survey design frame.
- Preservation of analytical group counts.
- Symmetry of the Taylor covariance matrix.
- Consistency between variances and standard errors.
- Positive definiteness of the contrast covariance matrix.
- Preservation of survey design degrees of freedom.
- Consistency with existing survey-weighted pairwise
  mean difference estimators.

The covariance-based pairwise estimates were compared
with the existing `survey_mean_difference_ci` function.

| Comparison | Mean Difference (mmHg) | Standard Error |
|---|---:|---:|
| Former minus Never | 3.82346873 | 0.74042611 |
| Current minus Never | 3.23583718 | 0.73948969 |
| Current minus Former | -0.58763155 | 0.91128232 |

All preliminary numerical checks passed.

All 77 existing automated tests also continue to pass.

Dedicated ANOVA unit and regression tests were implemented
after this preliminary validation stage.

The post-hoc pairwise comparison implementation
was additionally validated through:
- Verification of all six expected statistical results.
- Validation of Welch test statistics and p-values
  against SciPy.
- Preservation of survey-weighted mean differences
  and Taylor standard errors.
- Preservation of survey design degrees of freedom.
- Verification of separate multiple testing families.
- Manual verification of Holm-adjusted p-values.
- Consistency of adjusted statistical decisions.

All preliminary pairwise comparison checks passed.

#### Numerical Reporting and Visualization

The ANOVA module generates structured numerical
results and statistical visualizations.

Numerical outputs include descriptive group statistics,
survey-weighted estimates, confidence intervals,
assumption assessment, omnibus test results,
the Taylor covariance matrix, and post-hoc comparisons.

The pairwise comparison results preserve both original
and Holm-adjusted p-values and statistical decisions.

Numerical results are exported using 15 significant
digits to preserve statistical precision.

Statistical visualizations distinguish unweighted
and survey-weighted inference.

The reported confidence intervals are nominal
individual confidence intervals.

The pairwise comparison figure distinguishes
statistically significant and non-significant
comparisons based on Holm-adjusted p-values.

#### Deliverables

Implementation:

- `src/phase3/anova.py`

Numerical results:

- `outputs/phase3_anova_group_statistics.csv`
- `outputs/phase3_anova_assumptions.csv`
- `outputs/phase3_anova_classical_table.csv`
- `outputs/phase3_anova_omnibus.csv`
- `outputs/phase3_anova_covariance.csv`
- `outputs/phase3_anova_pairwise.csv`

Statistical visualizations:

- `figures/phase3_anova_boxplot.png`
- `figures/phase3_anova_qqplots.png`
- `figures/phase3_anova_group_means.png`
- `figures/phase3_anova_pairwise.png`

All six numerical output files and four statistical
figures have been generated successfully through
independent ANOVA execution and the main Phase 3 pipeline.

The ANOVA module has been integrated into the main
Phase 3 execution pipeline.

Pipeline execution preserved all previously tracked
statistical outputs and figures.


#### Implementation Plan

- [x] Statistical design and hypothesis definition.
- [x] Group descriptive statistics and assumption assessment.
- [x] Classical one-way ANOVA.
- [x] Welch one-way ANOVA.
- [x] Survey-weighted Wald F-test.
- [x] Pairwise comparisons and Holm correction.
- [x] Numerical result export and visualization.
- [x] Phase 3 pipeline integration.
- [x] Automated testing and numerical validation.
- [x] Final statistical interpretation and documentation.

**Status:** Completed.

The ANOVA implementation, statistical reporting,
visualization, pipeline integration, automated testing,
numerical validation, and final statistical interpretation
are complete.

All 20 dedicated ANOVA tests and all 97 project tests
passed successfully.

Survey-weighted inference is prioritized for
population-oriented interpretation.

The subsequent Phase 3 task, effect size and practical
significance assessment, is documented in Section 12.9.

### 12.9. Effect Size and Practical Significance

#### Research Objective

The objective is to quantify the magnitude of observed
differences in systolic blood pressure (SBP) and distinguish
statistical significance from practical importance.

Effect size assessment complements the previously
implemented hypothesis tests, confidence intervals,
and analysis of variance.

#### Statistical Design

The analysis uses the established analytical sample
of 5,588 eligible adult participants.

The outcome variable remains mean systolic blood
pressure (`SBP_mean`), measured in mmHg.

The existing analytical population, variable definitions,
survey weights, and group definitions remain unchanged.

#### Pairwise Comparisons

Effect sizes have been evaluated for the following
previously defined comparisons:

- Age group: 50+ minus 20-49.
- Diabetes status: Yes minus No.
- Smoking status: Former minus Never.
- Smoking status: Current minus Never.
- Smoking status: Current minus Former.

All predefined comparisons are reported,
regardless of their statistical significance.

#### Selected Effect Size Measures

| Measure | Scope | Interpretation |
|---|---|---|
| Raw mean difference | Unweighted and survey-weighted comparisons | Difference in mean SBP measured in mmHg |
| Cohen's d | Unweighted two-group comparisons | Standardized mean difference |
| Eta squared | Classical one-way ANOVA | Proportion of observed total variation associated with group differences |
| Omega squared | Classical one-way ANOVA | Bias-reduced estimate of the overall effect magnitude |

#### Survey-Weighted Analysis

Survey-weighted raw mean differences are prioritized
for population-oriented interpretation.

Their confidence intervals and statistical decisions
are obtained from the existing survey-weighted
comparison methods.

Unweighted Cohen's d, eta squared, and omega squared
are included as educational and descriptive benchmarks.

Classical ANOVA effect size formulas are not
applied directly to the survey-weighted Wald F-test.

The classical sums-of-squares decomposition and the
survey-weighted Wald covariance formulation represent
different statistical constructions.

#### Practical Significance

Effect magnitudes are interpreted alongside
confidence intervals, p-values, and the original
measurement units.

Conventional Cohen's d thresholds may be used as
descriptive reference points, but they are not
treated as definitive thresholds of clinical importance.

Statistical significance does not independently
establish practical or clinical importance.

The analyses remain unadjusted and observational.

The reported effect sizes describe statistical
associations and should not be interpreted as causal
effects.

#### Software Design

The effect size analysis is implemented in:

`src/phase3/effect_size.py`

The implementation reuses existing group comparison,
survey estimation, hypothesis testing, and ANOVA utilities.

Previously implemented statistical estimators are
not duplicated unnecessarily.

Dedicated unit and regression tests are implemented in:

`tests/test_effect_size.py`

No additional software dependencies were required.

#### Effect Size Deliverables

- Pairwise effect size summary table.
- Classical ANOVA effect size summary table.
- Effect size visualizations.
- Integration into the main Phase 3 execution pipeline.
- Automated unit and regression tests.
- Statistical interpretation and practical significance assessment.

Numerical and graphical outputs:

- `outputs/phase3_effect_size_pairwise.csv`
- `outputs/phase3_effect_size_anova.csv`
- `figures/phase3_effect_sizes.png`

#### Detailed Pairwise Effect Size Results

| Comparison | Cohen's d | Magnitude |
|---|---:|---|
| 50+ minus 20-49 | 0.752230 | Medium |
| Diabetes: Yes minus No | 0.298625 | Small |
| Former minus Never | 0.170950 | Very small |
| Current minus Never | 0.183784 | Very small |
| Current minus Former | 0.012833 | Very small |

The standardized effect sizes are calculated from
unweighted group observations.

Survey-weighted raw mean differences remain the primary
population-oriented measure of effect magnitude.

The nominal 95% confidence intervals for survey-weighted
raw differences are reported below.

| Comparison | Survey-weighted difference (mmHg) | Nominal 95% CI |
|---|---:|---|
| 50+ minus 20-49 | 12.223 | [11.229, 13.217] |
| Diabetes: Yes minus No | 6.273 | [4.340, 8.205] |
| Former minus Never | 3.823 | [2.245, 5.402] |
| Current minus Never | 3.236 | [1.660, 4.812] |
| Current minus Former | -0.588 | [-2.530, 1.355] |

The age-group comparison shows the largest standardized
effect among the examined contrasts. Smoking-status
comparisons against never smokers are statistically
significant after Holm correction, but their unweighted
standardized effects are very small.

The current-versus-former smoking contrast is not
statistically significant. Failure to reject the null
hypothesis does not establish equivalence.

Confidence intervals are reported for raw differences.
Standardized and omnibus effect sizes are point estimates;
their separate confidence intervals were not calculated.

Preliminary validation confirmed the preservation of
all previously calculated pairwise statistical results.

All 97 existing automated tests continue to pass.

#### Classical ANOVA Effect Size Results

| Measure | Estimate | Percentage |
|---|---:|---:|
| Eta squared | 0.00724750123749 | 0.724750% |
| Omega squared | 0.00689076966608 | 0.689077% |

Both measures are calculated using the existing
classical ANOVA sums-of-squares decomposition.

The calculation reuses previously generated
statistical results and avoids duplicated ANOVA
computations.

The classical omnibus test is statistically significant,
although the classical effect size estimates indicate
limited overall effect magnitude.

Both measures are included as unweighted descriptive
and educational benchmarks.

Numerical validation using synthetic data, equal-mean
groups, and the NHANES analytical sample passed.

All 97 existing automated tests remained successful
after preliminary effect size implementation.

Negative omega squared estimates are retained rather than
truncated to zero. Classical ANOVA effect sizes are not
interpreted as survey-weighted or causal effects.

#### Implementation Plan

- [x] Statistical design and effect size measure selection.
- [x] Pairwise mean differences and Cohen's d.
- [x] Classical ANOVA eta squared and omega squared.
- [x] Numerical result export and visualization.
- [x] Phase 3 pipeline integration.
- [x] Automated testing and numerical validation.
- [x] Statistical interpretation and documentation.

**Status:** Completed.

The effect size analysis has been implemented, integrated,
and validated successfully.

All eight dedicated effect size tests and all 105 project
tests passed successfully.

### 12.10. Software Architecture and Validation

Phase 3 follows a modular implementation to improve
readability, maintainability, testability, and reproducibility.

The statistical computations, data preparation, reporting,
visualization, and execution pipeline are separated into
reusable modules.

Statistical settings, file paths, and simulation parameters
are managed through a centralized configuration module.

#### Software Design Principles

The implementation follows these principles:

- Clear and descriptive function and variable names.
- Small functions with focused responsibilities.
- Separation of statistical calculations from reporting
  and visualization.
- Reuse of existing statistical utilities.
- Avoidance of duplicated calculations and unnecessary
  abstractions.
- Explicit input validation.
- Centralized statistical configuration.
- Reproducible simulations using fixed random seeds.
- Automated numerical validation.

The ANOVA implementation reuses existing survey estimation
and Taylor variance utilities to calculate weighted group
means and their covariance matrix.

Existing two-group comparison, hypothesis testing, and
multiple testing correction utilities are also reused
for post-hoc pairwise comparisons.

The implementation preserves separate statistical testing
families without modifying the previously defined age
and diabetes multiple testing policy.

This approach avoids duplicated statistical computations
and unnecessary abstractions.

The ANOVA execution function coordinates the
statistical calculations, numerical result export,
and graphical visualization.

Statistical results are calculated before reporting
and reused during table export and figure generation.

Numerical output paths and figure paths are managed
through the existing centralized configuration module.

This design maintains a separation between
statistical computation and result presentation.

The effect size module reuses the hypothesis testing
and ANOVA results returned by the main pipeline.
Numerical reporting and visualization therefore do not
require repeated hypothesis testing or ANOVA estimation.

Additional software dependencies will only be introduced
when necessary.

#### Automated Testing

The complete Phase 3 pipeline, including bootstrap
inference, ANOVA, and effect size analysis, has been
executed successfully.

The project includes 105 automated tests implemented using
Python's built-in `unittest` framework.

The test suite consists of 68 unit tests and
37 regression tests.

| Test module | Unit tests | Regression tests | Total |
|---|---:|---:|---:|
| Statistical inference | 7 | 9 | 16 |
| Group comparisons | 7 | 2 | 9 |
| Hypothesis testing and Holm correction | 17 | 5 | 22 |
| Bootstrap inference | 19 | 11 | 30 |
| ANOVA | 13 | 7 | 20 |
| Effect size analysis | 5 | 3 | 8 |
| **Total** | **68** | **37** | **105** |

The test suite verifies:

- Data preparation and analytical sample integrity.
- Weighted and unweighted parameter estimation.
- Taylor variance estimation.
- Confidence interval calculations.
- Two-group comparisons.
- Hypothesis testing and p-value calculations.
- Holm-Bonferroni multiple testing correction.
- Bootstrap estimators and confidence intervals.
- Survey design and analytical domain preservation.
- Reproducibility of statistical simulations.
- Validation of invalid statistical inputs.
- Preservation of numerical precision during CSV export.
- Preservation of established NHANES regression results.
- Classical and Welch one-way ANOVA.
- Variance homogeneity assessment.
- Survey-weighted group mean estimation.
- Taylor covariance matrix estimation.
- Survey-weighted Wald F-test.
- Post-hoc pairwise comparisons.
- Separate Holm-Bonferroni multiple testing families.
- ANOVA input validation and undefined statistical conditions.
- Preservation of established NHANES ANOVA results.
- ANOVA CSV output structure and numerical precision.
- Cohen's d magnitude, direction, and invalid inputs.
- Descriptive effect magnitude classification boundaries.
- Eta squared and omega squared calculations.
- Preservation of negative omega squared estimates.
- NHANES effect size regression checks.
- Preservation of pre-existing comparison results.
- Effect size CSV precision and figure generation.

##### Preliminary ANOVA Validation

All 77 previously implemented automated tests passed
throughout the development of classical ANOVA, Welch ANOVA,
the survey-weighted Wald F-test, post-hoc pairwise
comparisons, reporting, visualization, and pipeline
integration.

Preliminary numerical validation confirmed consistency
between the survey-weighted ANOVA covariance estimates
and existing pairwise mean difference estimators.

Welch pairwise test statistics and p-values agree with
SciPy, and Holm-adjusted p-values were verified using
manual calculations within each comparison family.

The independent ANOVA analysis was executed
successfully, generating six numerical output files
and four statistical figures.

The ANOVA module was subsequently integrated into
the main Phase 3 pipeline.

The complete pipeline was executed successfully,
preserving previously tracked statistical results
and figures.

##### Dedicated ANOVA Testing

The ANOVA test suite is implemented in:

`tests/test_anova.py`

The suite contains 20 dedicated automated tests,
consisting of 13 unit tests and 7 regression tests.

Unit tests use controlled synthetic data to verify
statistical calculations, input validation,
survey-weighted estimators, Taylor covariance
estimation, and undefined statistical conditions.

Regression tests verify the established statistical
results obtained from the NHANES analytical sample.

The regression tests cover smoking-group descriptive
statistics, variance homogeneity assessment, classical
ANOVA decomposition, omnibus test results, survey-weighted
Taylor covariance estimates, post-hoc pairwise comparisons,
and Holm-adjusted statistical decisions.

CSV export tests verify the expected output structure,
number of records, column names, and preservation of
numerical precision.

##### Test Architecture and Output Isolation

The ANOVA test implementation follows the existing
modular software architecture.

Synthetic test datasets are constructed using reusable
helper functions to avoid duplicated test data.

The statistical analysis is executed once for ANOVA
regression testing, and the resulting tables are reused
across individual regression tests.

An isolated temporary output directory is used to
prevent the regression tests from modifying previously
generated statistical output files.

Visualization functions are mocked during regression
testing to prevent unnecessary figure generation and
modification of tracked project figures.

Temporary files are removed automatically after
the regression tests are completed.

This approach improves testing efficiency while
maintaining separation between statistical validation
and result presentation.

The automated tests validate statistical results and
numerical output files. They do not independently
evaluate the visual quality of generated figures.

##### Automated Test Results

Following the implementation of the dedicated ANOVA
test suite, the total number of automated tests
increased from 77 to 97.

All 20 dedicated ANOVA tests and all 97 project tests
passed successfully.

The complete test suite was executed in 3.150 seconds
during the earlier ANOVA verification run.

The recorded execution time is specific to the current
execution environment and may differ across systems.

The test run did not modify previously tracked source
code, statistical output files, or figures.

##### Effect Size Validation

The complete pipeline was executed successfully after
integration of the effect size module. The 97 existing
tests passed in 3.792 seconds.

The expanded suite includes eight dedicated effect size
tests, consisting of five unit tests and three regression
tests. The tests verify synthetic calculations, NHANES
estimates, preservation of comparison results, CSV
precision, and figure generation in a temporary directory.

The total test count is now 105.

##### Running the Automated Tests

The dedicated ANOVA test suite can be executed from
the repository root:

```bash
python -m unittest discover -s tests -p "test_anova.py" -v
```

The dedicated effect size suite can be executed using:

```bash
python -m unittest discover -s tests -p "test_effect_size.py" -v
```

The complete test suite can be executed using:

```bash
python -m unittest discover -s tests -v
```

The implemented Phase 3 statistical analysis can be
executed using:

```bash
python src/phase3_inference.py
```

The NHANES regression tests require the original
source datasets to be available locally.

Successful automated testing provides evidence of
software correctness and numerical consistency
under the tested conditions.

It does not independently establish the validity
of all statistical assumptions or guarantee nominal
confidence interval coverage.

### 12.11. Phase 3 Progress

- [x] Analytical sample preparation.
- [x] Parameters and point estimation.
- [x] Sampling distributions and standard errors.
- [x] Confidence intervals.
- [x] Two-group comparisons.
- [x] Hypothesis testing.
- [x] P-value interpretation and multiple testing correction.
- [x] Bootstrap confidence intervals.
- [x] Analysis of variance across smoking status groups.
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

**Current status:** All Phase 3 statistical inference
tasks through effect size and practical significance have been completed.

The ANOVA analysis includes classical and Welch ANOVA,
survey-weighted Wald inference, post-hoc pairwise
comparisons, Holm-Bonferroni correction, numerical
reporting, visualization, and automated validation.

The complete implemented Phase 3 pipeline has been
executed successfully.

All 105 automated tests passed, including 20 dedicated
ANOVA tests and eight dedicated effect size tests.

The statistical interpretation and documentation
of ANOVA have been finalized.

Effect size and practical significance assessment is complete.

Final Phase 3 PDF reporting is complete.
Final submission packaging and release tagging remain pending.

## 13. Current Project Status

| Phase | Scope | Status |
|---|---|---|
| Phase 1 | Data quality audit, descriptive statistics, and visualization | Completed |
| Phase 2 | Probability and probability distributions | Completed |
| Phase 3 | Sampling, estimation, and statistical inference | Completed |
| Phase 4 | Regression, correlation, and adjusted associations | Pending |
| Phase 5 | Integration, robustness assessment, limitations, and final report | Pending |

### Current Development Stage

Phase 3 — Completed; Final Submission Preparation.

All preceding Phase 3 statistical inference tasks,
including bootstrap confidence intervals and one-way
ANOVA across smoking status groups, have been completed.

Classical and Welch ANOVA, survey-weighted Wald inference,
post-hoc pairwise comparisons, and Holm-Bonferroni
multiple testing correction have been implemented
and numerically validated.

The ANOVA result reporting, visualization, pipeline
integration, automated testing, and final statistical
documentation are complete.

The project currently contains 105 automated tests,
consisting of 68 unit tests and 37 regression tests.

The effect size analysis quantifies the magnitude and
practical interpretation of observed statistical differences.

The analysis distinguishes statistical significance
from effect magnitude and practical importance.

Pairwise effect size estimation and classical ANOVA
effect size calculations have been implemented and
preliminarily validated.

Numerical result export, visualization, pipeline integration,
automated testing, and statistical interpretation are complete.

All Phase 3 statistical analyses, automated validation,
documentation, and final PDF reporting are complete.

The remaining step is final submission packaging
and release tagging.

The completed Phase 3 statistical analysis is documented in:

- [Phase 3 Final Report (PDF)](reports/phase3.pdf)
- [Phase 3 Detailed Report (Markdown)](reports/phase3_draft.md)
