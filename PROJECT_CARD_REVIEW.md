# PROJECT_CARD — Route A: NHANES 2021–2023

**Status:** Draft for topic registration; subject to student and course-team approval.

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
| Age (years) | DEMO_L / `RIDAGEYR` | Quantitative | Main explanatory |
| Body mass index (kg/m²) | BMX_L / `BMXBMI` | Quantitative continuous | Main explanatory |
| Smoking status | SMQ_L / `SMQ020`, `SMQ040` | Nominal, proposed three groups: never/former/current | Main explanatory |
| Diagnosed diabetes status | DIQ_L / `DIQ010` | Binary, yes/no after handling other response codes | Additional explanatory |
| Sex | DEMO_L / `RIAGENDR` | Nominal, binary coding in release | Adjustment variable |

**Provisional operational rule:** Use the mean of available valid systolic BP readings, with the exact inclusion/cleaning rule documented before analysis. Validate smoking and diabetes response codes against the CDC codebooks; do not treat questionnaire skips as ordinary missing values.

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
- The five uploaded files were verified as readable: DEMO_L (11,933 records), BMX_L (8,860), BPXO_L (7,801), SMQ_L (9,015), DIQ_L (11,744). These are file sizes, **not** the final analytic sample.
- Final merged counts, missingness and validity exclusions must be generated reproducibly and reported in Phase 1.

## 10. Research scope
Keep SBP as the **single primary outcome**. Diabetes is an additional explanatory variable—not a second modeled outcome. Distinguish crude associations from adjusted associations and from causal claims.
