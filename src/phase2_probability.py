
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

# Phase 2 - Section 8: Normal Distribution of SBP

# Select the continuous variable
sbp = sample["SBP_mean"]

# Calculate descriptive statistics
sbp_mean = sbp.mean()
sbp_median = sbp.median()
sbp_sd = sbp.std(ddof=1)
sbp_skew = sbp.skew()

print("\nNORMAL DISTRIBUTION OF SBP")

print("Mean:", round(sbp_mean, 2))
print("Median:", round(sbp_median, 2))
print("Standard deviation:", round(sbp_sd, 2))
print("Skewness:", round(sbp_skew, 3))

# Create x-values for the normal curve
x_values = np.linspace(sbp.min(), sbp.max(), 300)

# Calculate the normal probability density
normal_density = (
    1 / (sbp_sd * np.sqrt(2 * np.pi))
    * np.exp(-0.5 * ((x_values - sbp_mean) / sbp_sd) ** 2)
)

# Plot the observed distribution
plt.figure(figsize=(9, 5))

plt.hist(
    sbp,
    bins=35,
    density=True,
    edgecolor="white",
    alpha=0.7,
    label="Observed SBP"
)

# Add the theoretical normal curve
plt.plot(
    x_values,
    normal_density,
    label="Normal approximation"
)

plt.xlabel("Mean systolic blood pressure (mmHg)")
plt.ylabel("Probability density")
plt.title("SBP Distribution vs. Normal Approximation")
plt.legend()
plt.tight_layout()

# Save the figure
plt.savefig(
    ROOT / "figures" / "phase2_sbp_normal_comparison.png",
    dpi=150
)

plt.show()

# Phase 2 - Section 9: Expectation, Variance and Outliers

# Empirical expectation and variance of SBP
sbp_expectation = sbp.mean()
sbp_variance = sbp.var(ddof=0)

# Sample variance for comparison
sbp_sample_variance = sbp.var(ddof=1)

print("\nEXPECTATION AND VARIANCE OF SBP")

print("Empirical expectation:", round(sbp_expectation, 2))
print("Empirical variance:", round(sbp_variance, 2))
print("Sample variance:", round(sbp_sample_variance, 2))

# Calculate quartiles and IQR
q1 = sbp.quantile(0.25)
q3 = sbp.quantile(0.75)

iqr = q3 - q1

# Define outlier limits
lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

# Identify possible outliers
low_outliers = (sbp < lower_limit).sum()
high_outliers = (sbp > upper_limit).sum()

total_outliers = low_outliers + high_outliers

print("\nSBP OUTLIER ANALYSIS")

print("Q1:", round(q1, 2))
print("Q3:", round(q3, 2))
print("IQR:", round(iqr, 2))

print("Lower limit:", round(lower_limit, 2))
print("Upper limit:", round(upper_limit, 2))

print("Low outliers:", low_outliers)
print("High outliers:", high_outliers)
print("Total outliers:", total_outliers)

print("Minimum SBP:", round(sbp.min(), 2))
print("Maximum SBP:", round(sbp.max(), 2))

# Create a boxplot
plt.figure(figsize=(8, 5))

plt.boxplot(sbp)
plt.xticks([1], ["SBP"])

plt.ylabel("Mean systolic blood pressure (mmHg)")
plt.title("SBP Distribution and Potential Outliers")
plt.tight_layout()

plt.savefig(
    ROOT / "figures" / "phase2_sbp_boxplot.png",
    dpi=150
)

plt.show()

# Phase 2 - Section 10: Covariance of BMI and SBP

# Select the two quantitative variables
bmi = sample["BMXBMI"]
sbp = sample["SBP_mean"]

# Calculate sample covariance using Pandas
cov_bmi_sbp = bmi.cov(sbp)

# Check the result using the covariance formula
cov_manual = (
    ((bmi - bmi.mean()) * (sbp - sbp.mean())).sum()
    / (len(sample) - 1)
)

print("\nCOVARIANCE OF BMI AND SBP")

print("Number of participants:", len(sample))
print("Mean BMI:", round(bmi.mean(), 2))
print("Mean SBP:", round(sbp.mean(), 2))

print("Covariance using Pandas:", round(cov_bmi_sbp, 4))
print("Covariance using formula:", round(cov_manual, 4))

# Phase 2 - Section 11: Weighted vs. Unweighted Probability

# Event A: SBP >= 130
high_sbp = sample["High_SBP"].astype(int)

# NHANES examination weights
weights = sample["WTMEC2YR"]

# Unweighted probability
p_unweighted = high_sbp.mean()

# Weighted probability
p_weighted = np.average(high_sbp, weights=weights)

# Verify weighted probability using the formula
p_weighted_manual = (
    (high_sbp * weights).sum() / weights.sum()
)

# Difference in percentage points
weight_difference = (p_weighted - p_unweighted) * 100

print("\nWEIGHTED VS. UNWEIGHTED PROBABILITY")

print("Number of participants:", len(sample))

print("Unweighted P(A):", round(p_unweighted, 4))
print("Weighted P(A):", round(p_weighted, 4))
print("Weighted P(A) using formula:", round(p_weighted_manual, 4))

print(
    "Unweighted percentage:",
    round(p_unweighted * 100, 2)
)

print(
    "Weighted percentage:",
    round(p_weighted * 100, 2)
)

print(
    "Difference (percentage points):",
    round(weight_difference, 2)
)

# Phase 2 - Section 12: Conditional Probabilities by Age Group

# Divide participants into two age groups
younger = sample[
    (sample["RIDAGEYR"] >= 20)
    & (sample["RIDAGEYR"] < 50)
]

older = sample[sample["RIDAGEYR"] >= 50]

# Count participants in each group
n_younger = len(younger)
n_older = len(older)

# Count high SBP cases in each group
high_sbp_younger = younger["High_SBP"].sum()
high_sbp_older = older["High_SBP"].sum()

# Calculate conditional probabilities
p_A_younger = younger["High_SBP"].mean()
p_A_older = older["High_SBP"].mean()

# Difference in percentage points
age_difference = (p_A_older - p_A_younger) * 100

print("\nCONDITIONAL PROBABILITIES BY AGE GROUP")

print("Age 20-49 - N:", n_younger)
print("Age 20-49 - High SBP cases:", high_sbp_younger)
print("P(A | Age 20-49):", round(p_A_younger, 4))

print("\nAge 50+ - N:", n_older)
print("Age 50+ - High SBP cases:", high_sbp_older)
print("P(A | Age 50+):", round(p_A_older, 4))

print(
    "\nDifference (percentage points):",
    round(age_difference, 2)
)

print("Total participants in both groups:", n_younger + n_older)
