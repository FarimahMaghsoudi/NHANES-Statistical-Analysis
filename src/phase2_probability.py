
from pathlib import Path
import numpy as np
import pandas as pd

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

# Phase 2 - Section 1: Events and Random Variable

# Random variable X: systolic blood pressure
X = sample["SBP_mean"]

# Event A: systolic blood pressure >= 130 mmHg
sample["High_SBP"] = X >= 130

# Event B: diagnosed diabetes
sample["Has_Diabetes"] = sample["Diabetes_Status"] == "Yes"

# Check the number of participants
print("\nPHASE 2 - EVENT DEFINITIONS")
print("Total participants:", len(sample))

# Count Event A
print("\nEvent A - High SBP:")
print(sample["High_SBP"].value_counts())

# Count Event B
print("\nEvent B - Diagnosed Diabetes:")
print(sample["Has_Diabetes"].value_counts())

# Display the first five observations
print("\nFirst five observations:")
print(
    sample[
        ["SBP_mean", "Diabetes_Status",
         "High_SBP", "Has_Diabetes"]
    ].head()
)
# Define the two events
A = sample["High_SBP"]
B = sample["Has_Diabetes"]

# Marginal probabilities
p_A = A.mean()
p_B = B.mean()

# Joint probability
p_AB = (A & B).mean()

# Print the results
print("\nMARGINAL AND JOINT PROBABILITIES")

print("P(A) =", round(p_A, 4))
print("P(B) =", round(p_B, 4))
print("P(A and B) =", round(p_AB, 4))

# Show the contingency table
print("\nContingency Table:")
table = pd.crosstab(
    sample["Has_Diabetes"],
    sample["High_SBP"]
)
print(table)

# Phase 2 - Section 2: Marginal and Joint Probabilities
# Define the two events
A = sample["High_SBP"]
B = sample["Has_Diabetes"]

# Marginal probabilities
p_A = A.mean()
p_B = B.mean()

# Joint probability
p_AB = (A & B).mean()

# Print the results
print("\nMARGINAL AND JOINT PROBABILITIES")

print("P(A) =", round(p_A, 4))
print("P(B) =", round(p_B, 4))
print("P(A and B) =", round(p_AB, 4))

# Show the contingency table
print("\nContingency Table:")
table = pd.crosstab(
    sample["Has_Diabetes"],
    sample["High_SBP"]
)
print(table)

# Phase 2 - Section 3: Conditional Probabilities

# P(A|B): High SBP among participants with diabetes
p_A_given_B = (A & B).sum() / B.sum()

# P(A|not B): High SBP among participants without diabetes
p_A_given_not_B = (A & ~B).sum() / (~B).sum()

# Difference between the two probabilities
difference = p_A_given_B - p_A_given_not_B

# Print the results
print("\nCONDITIONAL PROBABILITIES")

print("P(A|B) =", round(p_A_given_B, 4))
print("P(A|not B) =", round(p_A_given_not_B, 4))

print(
    "Difference (percentage points) =",
    round(difference * 100, 2)
)

# Phase 2 - Section 4: Event Independence

# Expected joint probability if A and B were independent
expected_joint = p_A * p_B

# Difference between observed and expected probabilities
independence_gap = p_AB - expected_joint

print("\nEVENT INDEPENDENCE")

print("Observed P(A and B) =", round(p_AB, 4))
print("P(A) * P(B) =", round(expected_joint, 4))

print(
    "Difference (percentage points) =",
    round(independence_gap * 100, 2)
)

# Phase 2 - Section 5: Bayes' Theorem

# Calculate P(B|A) using Bayes' theorem
p_B_given_A = (p_A_given_B * p_B) / p_A

# Verify the result using observed counts
p_B_given_A_direct = (A & B).sum() / A.sum()

print("\nBAYES' THEOREM")

print("P(B|A) using Bayes =", round(p_B_given_A, 4))

print(
    "P(B|A) using counts =",
    round(p_B_given_A_direct, 4)
)
