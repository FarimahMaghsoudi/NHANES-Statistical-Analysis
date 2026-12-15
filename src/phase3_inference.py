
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