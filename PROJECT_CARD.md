# PROJECT_CARD — Route A: NHANES 2021–2023

**Status:** Phases 1 and 2 analyses completed. Phase 3 statistical inference is in progress. Modular refactoring and baseline regression testing have been completed. Topic approval status to be confirmed.
## 1. Dataset and selected files
- **Path:** A — CDC/NCHS National Health and Nutrition Examination Survey (NHANES), August 2021–August 2023.
- **Public-use data files:** `DEMO_L.xpt` (demographics and sampling design), `BMX_L.xpt` (body measures), `SMQ_L.xpt` (cigarette smoking), `DIQ_L.xpt` (diabetes questionnaire), `BPXO_L.xpt` (oscillometric blood pressure).
- **Linkage key:** `SEQN` (participant identifier). Confirm one record per participant in each selected file before joining.

## 2. Provisional project title
**Associations of Age, Body Mass Index, Smoking Status, and Diagnosed Diabetes with Systolic Blood Pressure Among U.S. Adults: NHANES 2021–2023**

## 3. Primary statistical question
Among U.S. adults aged 20 years and older, how are age, BMI, and cigarette-smoking status associated with systolic blood pressure (SBP)? **Additional question:** Is self-reported clinician-diagnosed diabetes associated with higher mean SBP after statistical adjustment for age, BMI, smoking status, and sex?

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
| Smoking status | SMQ_L / `SMQ020`, `SMQ040` | Nominal, proposed three groups: never/former/current | Main explanatory |
| Diagnosed diabetes status | DIQ_L / `DIQ010` | Binary, yes/no after handling other response codes | Additional explanatory |
| Sex | DEMO_L / `RIAGENDR` | Nominal, binary coding in release | Adjustment variable |


**Operational definition of SBP:** The participant-level systolic blood pressure variable (`SBP_mean`) is calculated as the arithmetic mean of available valid readings from `BPXOSY1`, `BPXOSY2`, and `BPXOSY3`. Each participant contributes one SBP value, regardless of the number of valid readings. In the final analytical sample of 5,588 participants, 5 had one valid reading, 15 had two valid readings, and 5,568 had three valid readings. The analytical sample is restricted to participants satisfying the documented eligibility and complete-case criteria.

Smoking and diabetes questionnaire response codes must be interpreted according to their CDC codebooks; questionnaire skips should not automatically be treated as ordinary missing values.

## 6. Question type
Primarily **associational**, with descriptive comparisons across smoking and diabetes groups and a multivariable linear regression in later phases. Not an intervention or causal-effect study.

## 7. Preliminary scientific hypotheses
- Age and BMI may be associated with SBP.
- SBP may differ across cigarette-smoking categories.
- Diagnosed diabetes may show an additional association with SBP after adjustment for other selected variables.

These are testable hypotheses, not assumed findings. Exact null and alternative hypotheses will be specified in Phase 3.

## 8. Initial anticipated limitations
1. Missing BP, BMI, or questionnaire measurements and potential selection bias from complete-case restriction.
2. Self-reported smoking and diagnosed diabetes, including misclassification and undiagnosed diabetes.
3. Potential confounding by antihypertensive medication, medical history, and other unmeasured factors.
4. Complex NHANES stratified, clustered sampling and unequal selection probabilities; standard unweighted uncertainty estimates may be inappropriate for population inference.
5. Cross-sectional observational design cannot identify the causal effects of BMI, smoking, or diabetes on BP.

## 9. Survey design and early data feasibility
- Candidate design variables in DEMO_L: `WTMEC2YR`, `SDMVSTRA`, `SDMVPSU`; determine the correct analytic use following **2021–2023-specific CDC guidance**.
- The five uploaded files were verified as readable: DEMO_L (11,933 records), BMX_L (8,860), BPXO_L (7,801), SMQ_L (9,015), DIQ_L (11,744). These are record counts, not the final analytic sample size.

- Phase 1 analysis identified 7,809 adults aged 20 years and older. After applying the predefined eligibility criteria, excluding missing or unsuitable values in the main analytical variables, and checking survey design requirements, the final complete-case analytical sample contained 5,588 participants.
- The sequential exclusion counts, missing-data assessment, and data validity checks are documented in `reports/phase1_draft.md` and reproduced by `src/phase1_quality_audit.py`.


## 10. Research scope
Keep SBP as the **single primary outcome**. Diabetes is an additional explanatory variable—not a second modeled outcome. Distinguish crude associations from adjusted associations and from causal claims.

## 11. Phase 2: Probability and Probability Distributions

### 11.1. Events and Random Variables

For the probability analysis in Phase 2, two binary events are defined:

- **Event A (High_SBP):** A participant has a mean systolic blood pressure (`SBP_mean`) of at least 130 mmHg.
- **Event B (Has_Diabetes):** A participant reports clinician-diagnosed diabetes (`Diabetes_Status = Yes`).

The primary quantitative random variable is `SBP_mean`, representing the systolic blood pressure of a randomly selected participant from the analytical sample.

The threshold of 130 mmHg is used as an operational definition for the probability analysis and does not represent a standalone clinical diagnosis of hypertension.

### 11.2. Statistical Analysis Scope

Phase 2 focuses on empirical probabilities and probability distributions related to the main research question.

The analysis includes marginal, joint, and conditional probabilities, the examination of event independence, and selected discrete and continuous probability distributions.

Age and smoking status may be used for subgroup comparisons. BMI and SBP will be considered as quantitative variables when examining covariance.

Initial empirical probabilities are calculated using the unweighted analytical sample. Survey-weighted probabilities will be examined separately to illustrate the effect of NHANES sampling weights.

The probability analysis is descriptive and exploratory. Formal hypothesis testing and regression analysis are reserved for later phases.


## 12. Phase 3: Sampling, Estimation, and Statistical Inference

### 12.1. Population Parameters

The main population parameters considered in Phase 3
are:

- Mean systolic blood pressure among eligible adults.
- Proportion of adults with mean SBP of at least
  130 mmHg.
- Differences in mean SBP between relevant
  population subgroups.

SBP remains the primary quantitative outcome.

### 12.2. Statistical Inference Strategy

Two complementary approaches are considered:

- Unweighted IID analyses as educational benchmarks.
- Survey-weighted inference accounting for examination
  weights, strata, and primary sampling units.

Taylor linearization is used to estimate sampling
variability under the complex survey design.

The default confidence level is 95%.

### 12.3. Two-Group Comparisons

The initial comparison considers two predefined age
groups:

- Reference group: adults aged 20–49 years.
- Comparison group: adults aged 50 years or older.

The parameter of interest is the difference in mean
SBP between the older and younger groups, expressed
in mmHg.

Welch confidence intervals are used for the unweighted
benchmark. Survey-weighted confidence intervals are
constructed using Taylor linearization of the mean
difference.

The two age groups contain distinct participants.
However, their survey-weighted estimates may be
correlated because they share the same sampling
design.

### 12.4. Interpretation Scope

Phase 3 group comparisons represent crude,
unadjusted associations.

Adjusted associations involving age, BMI, smoking
status, diagnosed diabetes, and sex will be examined
through regression analysis in Phase 4.

Statistical significance must be distinguished from
practical and clinical importance.


### 12.5. Hypothesis Testing

Phase 3 investigates two primary statistical
hypotheses concerning mean systolic blood pressure.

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
- Primary inference: Survey-weighted Wald t-test
  using Taylor-linearized standard errors.

Both comparisons represent crude, unadjusted
associations.

Statistical significance does not establish
causality or clinical importance.

Smoking-related differences across three groups
will be examined separately through analysis
of variance in Phase 3.


### Multiple Testing Policy

- Primary hypothesis family:
  - Survey-weighted age-group SBP comparison.
  - Survey-weighted diabetes-status SBP comparison.

- Family size: 2.

- Family-wise significance level: 0.05.

- Correction method: Holm-Bonferroni.

- Unweighted IID Welch tests are educational benchmarks
  and are excluded from the primary correction family.

- Original and adjusted p-values are reported separately.

- Multiple testing correction is reported as a
  supplementary sensitivity analysis introduced after
  the initial hypothesis testing results were obtained.

- The correction applies only to the two specified
  primary survey hypotheses and does not imply
  study-wide control of the family-wise error rate.


### Bootstrap Confidence Intervals

- Primary statistic: median systolic blood pressure (SBP).

- Benchmark statistic: mean systolic blood pressure (SBP).

- Analytical population: adults aged 20 years and older
  included in the established complete-case analytical sample.

- Bootstrap replications: 5000.

- Random seed: 42.

- Confidence level: 95%.

- IID bootstrap:
  - Individual-level resampling with replacement.
  - Educational benchmark only.

- Complex survey bootstrap:
  - Stratified PSU-level resampling.
  - Rao-Wu rescaled bootstrap under a first-stage
    with-replacement approximation.
  - Preserve the full survey design frame.
  - Apply the established analytical domain.
  - Use MEC examination sampling weights.

- Primary confidence interval method:
  Bootstrap percentile intervals.

- Additional diagnostics:
  Bootstrap standard error and estimated bootstrap bias.

- Standard comparison methods:
  - Order-statistic confidence intervals for the IID median.
  - Student's t confidence intervals for the IID mean.
  - Taylor linearization confidence intervals for
    the survey-weighted mean.

- Survey bootstrap is a supplementary design-aware
  approximation and does not reconstruct the complete
  original NHANES sampling and weighting procedure.

- Taylor linearization remains the primary variance
  estimation benchmark for the survey-weighted mean.
