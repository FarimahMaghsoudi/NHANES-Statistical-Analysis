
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