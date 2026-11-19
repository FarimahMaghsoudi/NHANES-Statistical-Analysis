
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

# Phase 2 - Section 6: Binomial Distribution

# Number of independent trials in the model
n = 20

# Number of successes we want to calculate
k = 6

# Probability of success from our analytical sample
p = p_A

# Calculate the binomial probability
binomial_probability = (
    comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
)

# Print the results
print("\nBINOMIAL DISTRIBUTION")

print("Number of trials (n):", n)
print("Number of successes (k):", k)
print("Probability of success (p):", round(p, 4))

print(
    "P(K = 6) =",
    round(binomial_probability, 4)
)

print(
    "P(K = 6) in percentage =",
    round(binomial_probability * 100, 2),
    "%"
)

# Phase 2 - Section 7: Observed vs. Binomial Counts

# Randomly shuffle participants
shuffled = sample.sample(frac=1, random_state=42)

# Count high SBP participants in groups of 20
group_counts = []

for start in range(0, len(shuffled) - n + 1, n):
    group = shuffled.iloc[start:start + n]
    count = group["High_SBP"].sum()
    group_counts.append(int(count))

# Number of complete groups
num_groups = len(group_counts)

# Observed mean and variance
observed_mean = np.mean(group_counts)
observed_variance = np.var(group_counts, ddof=0)

# Theoretical binomial mean and variance
theoretical_mean = n * p
theoretical_variance = n * p * (1 - p)

# Observed proportion of groups with exactly 6 successes
observed_p6 = group_counts.count(6) / num_groups

print("\nOBSERVED VS. BINOMIAL COUNTS")

print("Number of complete groups:", num_groups)
print("Remaining participants:", len(sample) % n)

print("Observed mean:", round(observed_mean, 3))
print("Binomial mean:", round(theoretical_mean, 3))

print("Observed variance:", round(observed_variance, 3))
print("Binomial variance:", round(theoretical_variance, 3))

print("Observed P(K=6):", round(observed_p6, 4))
print("Binomial P(K=6):", round(binomial_probability, 4))

# Observed relative frequencies for K = 0, 1, ..., 20
k_values = np.arange(n + 1)

observed_frequencies = (
    pd.Series(group_counts)
    .value_counts()
    .reindex(k_values, fill_value=0)
    / num_groups
)

# Theoretical binomial probabilities
binomial_probabilities = []

for k_value in k_values:
    probability = (
        comb(n, k_value)
        * p ** k_value
        * (1 - p) ** (n - k_value)
    )
    binomial_probabilities.append(probability)

# Compare observed and theoretical distributions
plt.figure(figsize=(10, 5))

plt.bar(
    k_values - 0.2,
    observed_frequencies,
    width=0.4,
    label="Observed"
)

plt.bar(
    k_values + 0.2,
    binomial_probabilities,
    width=0.4,
    label="Binomial model"
)

plt.xlabel("Number of participants with SBP >= 130")
plt.ylabel("Proportion / Probability")
plt.title("Observed Counts vs. Binomial Distribution")
plt.xticks(range(0, n + 1, 2))
plt.legend()
plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "phase2_binomial_comparison.png",
    dpi=150
)

plt.show()
