
from pathlib import Path
import numpy as np
import pandas as pd
from math import comb
import matplotlib.pyplot as plt

# 1. File paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"

# 2. Read the five NHANES files
names = ["DEMO", "BMX", "SMQ", "DIQ", "BPXO"]

files = {}
for name in names:
    files[name] = pd.read_sas(
        DATA / f"{name}_L.xpt",
        format="xport",
        encoding=None
)

# 3. Keep adults aged 20 and older
adults = files["DEMO"].loc[
    files["DEMO"]["RIDAGEYR"] >= 20
].copy()

# 4. Merge the datasets
for name in names[1:]:
    adults = adults.merge(
        files[name],
        on="SEQN",
        how="left",
        validate="one_to_one"
    )

# 5. Calculate mean systolic blood pressure
sbp_columns = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]

adults["SBP_mean"] = adults[sbp_columns].mean(
    axis=1,
    skipna=True
)

# 6. Define smoking categories
adults["Smoking_Status"] = np.select(
    [
        adults["SMQ020"].eq(2),
        adults["SMQ020"].eq(1) & adults["SMQ040"].eq(3),
        adults["SMQ020"].eq(1) & adults["SMQ040"].isin([1, 2])
    ],
    ["Never", "Former", "Current"],
    default="Unknown"
)

# 7. Define diagnosed diabetes
adults["Diabetes_Status"] = np.select(
    [
        adults["DIQ010"].eq(1),
        adults["DIQ010"].eq(2)
    ],
    ["Yes", "No"],
    default="Unknown"
)

# 8. Apply the Phase 1 eligibility rules
eligible = (
    adults["BMXBMI"].notna()
    & adults["SBP_mean"].notna()
    & adults["Smoking_Status"].ne("Unknown")
    & adults["Diabetes_Status"].ne("Unknown")
    & adults["WTMEC2YR"].gt(0)
    & adults["SDMVSTRA"].notna()
    & adults["SDMVPSU"].notna()
)

sample = adults.loc[eligible].copy()

# 9. Check the final sample
print("Number of participants:", len(sample))
print("Number of duplicate IDs:", sample["SEQN"].duplicated().sum())
print("Mean SBP:", round(sample["SBP_mean"].mean(), 2))
# ==========================================
# Phase 3 - Section 0
# Analytical Sample Validation
# ==========================================

# Define the same event used in Phase 2
sample["High_SBP"] = (
    sample["SBP_mean"] >= 130
)

# Define age groups consistently with Phase 2
sample["Age_Group"] = np.where(
    sample["RIDAGEYR"] < 50,
    "20-49",
    "50+"
)

# Required analytical variables
required_columns = [
    "SEQN",
    "SBP_mean",
    "BMXBMI",
    "RIDAGEYR",
    "Smoking_Status",
    "Diabetes_Status",
    "High_SBP",
    "Age_Group",
    "WTMEC2YR",
    "SDMVSTRA",
    "SDMVPSU"
]

# Validate the analytical sample
assert len(sample) == 5588, (
    "Sample size differs from Phase 2."
)

assert sample["SEQN"].is_unique, (
    "Duplicate participant IDs detected."
)

assert not sample[required_columns].isna().any().any(), (
    "Missing values detected."
)

assert (sample["WTMEC2YR"] > 0).all(), (
    "Invalid survey weights detected."
)

# Print validation results
print("\n" + "=" * 50)
print("PHASE 3 - ANALYTICAL SAMPLE VALIDATION")
print("=" * 50)

print("Total adults:", len(adults))
print("Analytical sample:", len(sample))
print("Duplicate IDs:", sample["SEQN"].duplicated().sum())

print(
    "Missing values:",
    sample[required_columns].isna().sum().sum()
)

print("\nDESCRIPTIVE CHECKS")

print("Mean SBP:", round(sample["SBP_mean"].mean(), 4))

print(
    "SBP standard deviation:",
    round(sample["SBP_mean"].std(ddof=1), 4)
)

print("Mean BMI:", round(sample["BMXBMI"].mean(), 4))

print("\nHIGH SBP COUNTS")
print(sample["High_SBP"].value_counts())

print("\nSMOKING GROUPS")
print(sample["Smoking_Status"].value_counts())

print("\nDIABETES GROUPS")
print(sample["Diabetes_Status"].value_counts())

print("\nAGE GROUPS")
print(sample["Age_Group"].value_counts())

# Check survey design structure
print("\nSURVEY DESIGN")

print(
    "Number of strata:",
    sample["SDMVSTRA"].nunique()
)

print(
    "Number of stratum-PSU combinations:",
    sample[["SDMVSTRA", "SDMVPSU"]]
    .drop_duplicates()
    .shape[0]
)

print("\nPSUs per stratum:")

print(
    sample.groupby("SDMVSTRA")["SDMVPSU"]
    .nunique()
    .to_string()
)

print("\nAll analytical sample checks passed.")
# ==========================================
# Phase 3 - Section 1
# Parameters and Point Estimators
# ==========================================

from pathlib import Path

print("\n" + "=" * 50)
print("PHASE 3.1 - PARAMETERS AND POINT ESTIMATORS")
print("=" * 50)

# Output directory
phase3_output = (
    Path(__file__).resolve().parent.parent / "outputs"
)

phase3_output.mkdir(parents=True, exist_ok=True)


# Weighted mean function
def weighted_mean(data, column):

    return np.average(
        data[column],
        weights=data["WTMEC2YR"]
    )


# ------------------------------------------
# Parameter 1: Mean SBP
# ------------------------------------------

mean_sbp_unweighted = sample["SBP_mean"].mean()

mean_sbp_weighted = weighted_mean(
    sample,
    "SBP_mean"
)

print("\nPARAMETER 1: MEAN SBP")

print(f"Unweighted mean: {mean_sbp_unweighted:.4f}")
print(f"Weighted mean: {mean_sbp_weighted:.4f}")


# ------------------------------------------
# Parameter 2: Proportion of High SBP
# ------------------------------------------

p_high_unweighted = sample["High_SBP"].mean()

p_high_weighted = weighted_mean(
    sample,
    "High_SBP"
)

print("\nPARAMETER 2: PROPORTION OF HIGH SBP")

print(f"Unweighted proportion: {p_high_unweighted:.6f}")
print(f"Weighted proportion: {p_high_weighted:.6f}")

print(f"Unweighted percentage: {p_high_unweighted * 100:.2f}%")
print(f"Weighted percentage: {p_high_weighted * 100:.2f}%")


# ------------------------------------------
# Parameter 3: Age group mean difference
# ------------------------------------------

young = sample.loc[
    sample["Age_Group"] == "20-49"
]

older = sample.loc[
    sample["Age_Group"] == "50+"
]

young_mean = young["SBP_mean"].mean()
older_mean = older["SBP_mean"].mean()

young_mean_weighted = weighted_mean(
    young,
    "SBP_mean"
)

older_mean_weighted = weighted_mean(
    older,
    "SBP_mean"
)

age_difference_unweighted = (
    older_mean - young_mean
)

age_difference_weighted = (
    older_mean_weighted - young_mean_weighted
)

print("\nPARAMETER 3: AGE GROUP DIFFERENCE")

print(f"Age 20-49 sample size: {len(young)}")
print(f"Age 50+ sample size: {len(older)}")

print(f"Age 20-49 mean SBP: {young_mean:.4f}")
print(f"Age 50+ mean SBP: {older_mean:.4f}")

print(f"Age 20-49 weighted mean: {young_mean_weighted:.4f}")
print(f"Age 50+ weighted mean: {older_mean_weighted:.4f}")

print(f"Unweighted difference: {age_difference_unweighted:.4f}")
print(f"Weighted difference: {age_difference_weighted:.4f}")


# ------------------------------------------
# Save point estimates
# ------------------------------------------

parameter_results = pd.DataFrame([
    {
        "Parameter": "Mean SBP",
        "Unweighted_Estimate": mean_sbp_unweighted,
        "Weighted_Estimate": mean_sbp_weighted,
        "Unit": "mmHg",
        "N": len(sample)
    },
    {
        "Parameter": "Proportion with SBP >= 130",
        "Unweighted_Estimate": p_high_unweighted,
        "Weighted_Estimate": p_high_weighted,
        "Unit": "Proportion",
        "N": len(sample)
    },
    {
        "Parameter": "Mean SBP difference (50+ minus 20-49)",
        "Unweighted_Estimate": age_difference_unweighted,
        "Weighted_Estimate": age_difference_weighted,
        "Unit": "mmHg",
        "N": len(sample)
    }
])

output_file = (
    phase3_output / "phase3_point_estimates.csv"
)

parameter_results.to_csv(
    output_file,
    index=False,
    float_format="%.6f"
)

print("\nPOINT ESTIMATION SUMMARY")
print(parameter_results.round(6).to_string(index=False))

print(f"\nResults saved to: {output_file}")

print("\nPhase 3.1 completed successfully.")
# ==========================================
# Phase 3 - Section 2
# Sampling Distribution and Standard Error
# ==========================================

import matplotlib.pyplot as plt

print("\n" + "=" * 50)
print("PHASE 3.2 - SAMPLING DISTRIBUTION")
print("=" * 50)

# Reproducible random number generator
rng = np.random.default_rng(42)

# Simulation settings
B = 5000
sample_sizes = [10, 30, 100, 500]

# Original analytical data
sbp_values = sample["SBP_mean"].to_numpy()

original_mean = np.mean(sbp_values)
original_sd = np.std(sbp_values, ddof=1)

# SD of the empirical reference distribution
empirical_sd = np.std(sbp_values, ddof=0)

# Store simulation results
sampling_results = []
simulated_means = {}

# ------------------------------------------
# Sampling distribution simulation
# ------------------------------------------

for n in sample_sizes:

    # Draw B independent resamples with replacement
    resamples = rng.choice(
        sbp_values,
        size=(B, n),
        replace=True
    )

    # Calculate mean of each resample
    means = resamples.mean(axis=1)

    simulated_means[n] = means

    # Center of the sampling distribution
    simulation_mean = means.mean()

    # Empirical standard error
    empirical_se = means.std(ddof=1)

    # Theoretical SE under empirical IID sampling
    theoretical_se = empirical_sd / np.sqrt(n)

    # Relative difference between the two SEs
    relative_difference = (
        (empirical_se - theoretical_se)
        / theoretical_se
    ) * 100

    sampling_results.append({
        "Sample_Size": n,
        "Replications": B,
        "Original_Mean": original_mean,
        "Simulation_Mean": simulation_mean,
        "Empirical_SE": empirical_se,
        "Theoretical_SE": theoretical_se,
        "Relative_Difference_Percent": relative_difference
    })

    print(f"\nSAMPLE SIZE: {n}")
    print(f"Replications: {B}")
    print(f"Original mean: {original_mean:.4f}")
    print(f"Simulation mean: {simulation_mean:.4f}")
    print(f"Empirical SE: {empirical_se:.4f}")
    print(f"Theoretical SE: {theoretical_se:.4f}")

    print(
        f"Relative difference: "
        f"{relative_difference:.2f}%"
    )


# ------------------------------------------
# Save simulation results
# ------------------------------------------

sampling_summary = pd.DataFrame(sampling_results)

sampling_output_file = (
    phase3_output / "phase3_sampling_distribution.csv"
)

sampling_summary.to_csv(
    sampling_output_file,
    index=False,
    float_format="%.6f"
)

print("\nSAMPLING DISTRIBUTION SUMMARY")

print(
    sampling_summary.round(4).to_string(index=False)
)

print(
    f"\nResults saved to: {sampling_output_file}"
)


# ------------------------------------------
# Create figures directory
# ------------------------------------------

phase3_figures = (
    Path(__file__).resolve().parent.parent / "figures"
)

phase3_figures.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------
# Figure 1: Sampling distributions
# ------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8),
    sharex=True,
    sharey=True
)

# Common histogram bins for fair comparison
all_means = np.concatenate(
    list(simulated_means.values())
)

bins = np.linspace(
    all_means.min(),
    all_means.max(),
    100
)

for ax, n in zip(axes.flat, sample_sizes):

    means = simulated_means[n]

    ax.hist(
        means,
        bins=bins,
        density=True,
        color="steelblue",
        edgecolor="white",
        alpha=0.8,
        label="Simulated means"
    )

    ax.axvline(
        original_mean,
        color="darkred",
        linestyle="--",
        linewidth=1.5,
        label="Original sample mean"
    )

    ax.set_title(f"Sample size = {n}")
    ax.set_xlabel("Mean SBP (mmHg)")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=8)

    ax.grid(alpha=0.2)

fig.suptitle(
    "Sampling Distributions of Mean SBP\n"
    "Empirical IID Resampling: 5,000 Replications",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    phase3_figures / "phase3_sampling_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ------------------------------------------
# Figure 2: Standard error vs sample size
# ------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    sampling_summary["Sample_Size"],
    sampling_summary["Empirical_SE"],
    marker="o",
    linewidth=2,
    label="Empirical SE"
)

ax.plot(
    sampling_summary["Sample_Size"],
    sampling_summary["Theoretical_SE"],
    marker="s",
    linestyle="--",
    linewidth=2,
    label="Theoretical SE"
)

ax.set_xlabel("Sample size")
ax.set_ylabel("Standard error (mmHg)")

ax.set_title(
    "Effect of Sample Size on Standard Error"
)

ax.set_xscale("log")
ax.set_xticks(sample_sizes)
ax.set_xticklabels(sample_sizes)

ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    phase3_figures / "phase3_standard_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ------------------------------------------
# Full sample IID standard error benchmark
# ------------------------------------------

full_sample_iid_se = (
    original_sd / np.sqrt(len(sample))
)

print("\nFULL SAMPLE IID SE BENCHMARK")

print(f"Sample size: {len(sample)}")
print(f"Sample SD: {original_sd:.4f}")
print(f"IID standard error: {full_sample_iid_se:.4f}")

print(
    "\nNote: IID resampling does not account for "
    "NHANES complex survey design."
)

print("\nPhase 3.2 completed successfully.")
# ==========================================
# Phase 3 - Section 3
# Confidence Intervals
# ==========================================

from scipy import stats

print("\n" + "=" * 50)
print("PHASE 3.3 - CONFIDENCE INTERVALS")
print("=" * 50)

alpha = 0.05
confidence_level = 1 - alpha
n_total = len(sample)

ci_results = []


# ------------------------------------------
# 1. Unweighted mean SBP confidence interval
# IID benchmark
# ------------------------------------------

mean_sbp = sample["SBP_mean"].mean()

sd_sbp = sample["SBP_mean"].std(ddof=1)

se_mean_iid = sd_sbp / np.sqrt(n_total)

df_mean = n_total - 1

t_critical = stats.t.ppf(
    1 - alpha / 2,
    df=df_mean
)

margin_mean_iid = t_critical * se_mean_iid

mean_iid_lower = mean_sbp - margin_mean_iid
mean_iid_upper = mean_sbp + margin_mean_iid

ci_results.append({
    "Parameter": "Mean SBP",
    "Method": "Unweighted IID t",
    "Estimate": mean_sbp,
    "Standard_Error": se_mean_iid,
    "Degrees_of_Freedom": df_mean,
    "Critical_Value": t_critical,
    "CI_Lower": mean_iid_lower,
    "CI_Upper": mean_iid_upper,
    "Confidence_Level": confidence_level,
    "Unit": "mmHg",
    "N": n_total
})

print("\n1. UNWEIGHTED MEAN SBP")

print(f"Estimate: {mean_sbp:.6f}")
print(f"Standard error: {se_mean_iid:.6f}")
print(f"Degrees of freedom: {df_mean}")
print(f"Critical t-value: {t_critical:.6f}")
print(f"Margin of error: {margin_mean_iid:.6f}")

print(
    f"95% CI: [{mean_iid_lower:.6f}, "
    f"{mean_iid_upper:.6f}]"
)


# ------------------------------------------
# 2. Unweighted High SBP proportion
# IID Wald confidence interval
# ------------------------------------------

p_high = sample["High_SBP"].mean()

se_proportion_iid = np.sqrt(
    p_high * (1 - p_high) / n_total
)

z_critical = stats.norm.ppf(
    1 - alpha / 2
)

margin_prop_iid = (
    z_critical * se_proportion_iid
)

prop_iid_lower = p_high - margin_prop_iid
prop_iid_upper = p_high + margin_prop_iid

ci_results.append({
    "Parameter": "Proportion with SBP >= 130",
    "Method": "Unweighted IID Wald",
    "Estimate": p_high,
    "Standard_Error": se_proportion_iid,
    "Degrees_of_Freedom": np.nan,
    "Critical_Value": z_critical,
    "CI_Lower": prop_iid_lower,
    "CI_Upper": prop_iid_upper,
    "Confidence_Level": confidence_level,
    "Unit": "Proportion",
    "N": n_total
})

print("\n2. UNWEIGHTED HIGH SBP PROPORTION")

print(f"Estimate: {p_high:.6f}")
print(f"Standard error: {se_proportion_iid:.6f}")
print(f"Critical z-value: {z_critical:.6f}")

print(
    f"95% CI: [{prop_iid_lower:.6f}, "
    f"{prop_iid_upper:.6f}]"
)

print(
    f"95% CI (%): [{prop_iid_lower * 100:.2f}%, "
    f"{prop_iid_upper * 100:.2f}%]"
)


# ------------------------------------------
# 3. Reconstruct the full survey design
# ------------------------------------------

project_root = Path(__file__).resolve().parent.parent

demo_paths = list(
    (project_root / "data").rglob("DEMO_L.xpt")
)

assert len(demo_paths) == 1, (
    "Expected exactly one DEMO_L.xpt file."
)

survey_frame = pd.read_sas(
    demo_paths[0],
    format="xport"
)

survey_frame = survey_frame[
    [
        "SEQN",
        "WTMEC2YR",
        "SDMVSTRA",
        "SDMVPSU"
    ]
].copy()

# Retain examined participants with valid weights
survey_frame = survey_frame.loc[
    survey_frame["WTMEC2YR"] > 0
].copy()

survey_frame = survey_frame.dropna(
    subset=["SDMVSTRA", "SDMVPSU"]
)

assert survey_frame["SEQN"].is_unique

assert sample["SEQN"].isin(
    survey_frame["SEQN"]
).all()

# Attach analytical outcomes
survey_frame = survey_frame.merge(
    sample[
        [
            "SEQN",
            "SBP_mean",
            "High_SBP"
        ]
    ],
    on="SEQN",
    how="left",
    validate="one_to_one",
    indicator=True
)

survey_frame["In_Analysis"] = (
    survey_frame["_merge"] == "both"
)

assert survey_frame["In_Analysis"].sum() == n_total

print("\nFULL SURVEY DESIGN FRAME")

print(f"Survey records: {len(survey_frame)}")

print(
    "Analytical records:",
    survey_frame["In_Analysis"].sum()
)

print(
    "Records outside analysis:",
    (~survey_frame["In_Analysis"]).sum()
)


# ------------------------------------------
# 4. Survey Taylor variance helper
# ------------------------------------------

def taylor_variance(design, linearized):

    work = design[
        ["SDMVSTRA", "SDMVPSU"]
    ].copy()

    work["Linearized"] = np.asarray(
        linearized,
        dtype=float
    )

    # Aggregate contributions within each PSU
    psu_totals = (
        work
        .groupby(["SDMVSTRA", "SDMVPSU"])
        ["Linearized"]
        .sum()
        .reset_index()
    )

    variance = 0.0

    # Calculate variance within each stratum
    for _, stratum in psu_totals.groupby(
        "SDMVSTRA"
    ):

        z = stratum["Linearized"].to_numpy()

        m = len(z)

        if m < 2:
            raise ValueError(
                "Singleton PSU stratum detected."
            )

        variance += (
            m / (m - 1)
        ) * np.sum(
            (z - z.mean()) ** 2
        )

    n_strata = psu_totals["SDMVSTRA"].nunique()

    n_psus = len(psu_totals)

    design_df = n_psus - n_strata

    return variance, design_df


# ------------------------------------------
# 5. Survey-weighted mean and Taylor SE
# ------------------------------------------

def survey_mean_taylor(
    design,
    column,
    domain=None
):

    eligible = design["In_Analysis"].to_numpy(
        dtype=bool
    ).copy()

    if domain is not None:

        eligible &= np.asarray(
            domain,
            dtype=bool
        )

    weights = design["WTMEC2YR"].to_numpy(
        dtype=float
    )

    values = design[column].to_numpy(
        dtype=float
    )

    eligible &= np.isfinite(values)

    weight_sum = weights[eligible].sum()

    if weight_sum <= 0:
        raise ValueError(
            "No positive domain weight."
        )

    estimate = np.sum(
        weights[eligible] * values[eligible]
    ) / weight_sum

    # Records outside the domain contribute zero
    linearized = np.zeros(len(design))

    linearized[eligible] = (
        weights[eligible]
        * (values[eligible] - estimate)
        / weight_sum
    )

    variance, full_design_df = taylor_variance(
        design,
        linearized
    )

    # Domain-specific degrees of freedom
    domain_design = design.loc[
        eligible,
        ["SDMVSTRA", "SDMVPSU"]
    ].drop_duplicates()

    domain_df = (
        len(domain_design)
        - domain_design["SDMVSTRA"].nunique()
    )

    return (
        estimate,
        np.sqrt(variance),
        domain_df,
        linearized
    )


# ------------------------------------------
# 6. Survey-weighted mean SBP confidence interval
# ------------------------------------------

(
    mean_survey,
    se_mean_survey,
    survey_df,
    mean_linearized
) = survey_mean_taylor(
    survey_frame,
    "SBP_mean"
)

survey_t_critical = stats.t.ppf(
    1 - alpha / 2,
    df=survey_df
)

mean_survey_lower = (
    mean_survey
    - survey_t_critical * se_mean_survey
)

mean_survey_upper = (
    mean_survey
    + survey_t_critical * se_mean_survey
)

ci_results.append({
    "Parameter": "Mean SBP",
    "Method": "Survey weighted Taylor",
    "Estimate": mean_survey,
    "Standard_Error": se_mean_survey,
    "Degrees_of_Freedom": survey_df,
    "Critical_Value": survey_t_critical,
    "CI_Lower": mean_survey_lower,
    "CI_Upper": mean_survey_upper,
    "Confidence_Level": confidence_level,
    "Unit": "mmHg",
    "N": n_total
})

print("\n3. SURVEY-WEIGHTED MEAN SBP")

print(f"Estimate: {mean_survey:.6f}")
print(f"Taylor standard error: {se_mean_survey:.6f}")
print(f"Design degrees of freedom: {survey_df}")
print(f"Critical t-value: {survey_t_critical:.6f}")

print(
    f"95% CI: [{mean_survey_lower:.6f}, "
    f"{mean_survey_upper:.6f}]"
)


# ------------------------------------------
# 7. Survey-weighted proportion CI
# ------------------------------------------

survey_frame["High_SBP_numeric"] = (
    survey_frame["High_SBP"].astype(float)
)

(
    prop_survey,
    se_prop_survey,
    prop_survey_df,
    prop_linearized
) = survey_mean_taylor(
    survey_frame,
    "High_SBP_numeric"
)

prop_t_critical = stats.t.ppf(
    1 - alpha / 2,
    df=prop_survey_df
)

prop_survey_lower = (
    prop_survey
    - prop_t_critical * se_prop_survey
)

prop_survey_upper = (
    prop_survey
    + prop_t_critical * se_prop_survey
)

ci_results.append({
    "Parameter": "Proportion with SBP >= 130",
    "Method": "Survey weighted Taylor Wald",
    "Estimate": prop_survey,
    "Standard_Error": se_prop_survey,
    "Degrees_of_Freedom": prop_survey_df,
    "Critical_Value": prop_t_critical,
    "CI_Lower": prop_survey_lower,
    "CI_Upper": prop_survey_upper,
    "Confidence_Level": confidence_level,
    "Unit": "Proportion",
    "N": n_total
})

print("\n4. SURVEY-WEIGHTED HIGH SBP PROPORTION")

print(f"Estimate: {prop_survey:.6f}")
print(f"Taylor standard error: {se_prop_survey:.6f}")
print(f"Design degrees of freedom: {prop_survey_df}")

print(
    f"95% CI: [{prop_survey_lower:.6f}, "
    f"{prop_survey_upper:.6f}]"
)

print(
    f"95% CI (%): [{prop_survey_lower * 100:.2f}%, "
    f"{prop_survey_upper * 100:.2f}%]"
)


# ------------------------------------------
# 8. Validate point estimates
# ------------------------------------------

assert np.isclose(
    mean_survey,
    mean_sbp_weighted
)

assert np.isclose(
    prop_survey,
    p_high_weighted
)

assert survey_df == 15
assert prop_survey_df == 15

assert mean_survey_lower < mean_survey < mean_survey_upper

assert (
    0 <= prop_survey_lower
    <= prop_survey
    <= prop_survey_upper
    <= 1
)

print("\nAll confidence interval checks passed.")


# ------------------------------------------
# 9. Save results
# ------------------------------------------

ci_summary = pd.DataFrame(ci_results)

ci_summary["CI_Width"] = (
    ci_summary["CI_Upper"]
    - ci_summary["CI_Lower"]
)

ci_output_file = (
    phase3_output / "phase3_confidence_intervals.csv"
)

ci_summary.to_csv(
    ci_output_file,
    index=False,
    float_format="%.6f"
)

print("\nCONFIDENCE INTERVAL SUMMARY")

print(
    ci_summary.round(6).to_string(index=False)
)

print(f"\nResults saved to: {ci_output_file}")


# ------------------------------------------
# 10. Plot confidence intervals
# ------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.5)
)

parameters = [
    "Mean SBP",
    "Proportion with SBP >= 130"
]

for ax, parameter in zip(axes, parameters):

    subset_ci = ci_summary.loc[
        ci_summary["Parameter"] == parameter
    ].reset_index(drop=True)

    scale = 1 if parameter == "Mean SBP" else 100

    estimates = (
        subset_ci["Estimate"].to_numpy() * scale
    )

    lower_errors = (
        subset_ci["Estimate"]
        - subset_ci["CI_Lower"]
    ).to_numpy() * scale

    upper_errors = (
        subset_ci["CI_Upper"]
        - subset_ci["Estimate"]
    ).to_numpy() * scale

    for i, color in enumerate(
        ["gray", "steelblue"]
    ):

        ax.errorbar(
            estimates[i],
            i,
            xerr=[
                [lower_errors[i]],
                [upper_errors[i]]
            ],
            fmt="o",
            color=color,
            capsize=6,
            markersize=7,
            linewidth=2
        )

    ax.set_yticks([0, 1])

    ax.set_yticklabels([
        "Unweighted IID",
        "Survey weighted"
    ])

    ax.invert_yaxis()

    if parameter == "Mean SBP":

        ax.set_title("Mean Systolic Blood Pressure")
        ax.set_xlabel("Mean SBP (mmHg)")

    else:

        ax.set_title("Proportion with SBP >= 130")
        ax.set_xlabel("Percentage (%)")

    ax.grid(axis="x", alpha=0.3)

fig.suptitle(
    "Comparison of 95% Confidence Intervals",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    phase3_figures / "phase3_confidence_intervals.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nPhase 3.3 completed successfully.")