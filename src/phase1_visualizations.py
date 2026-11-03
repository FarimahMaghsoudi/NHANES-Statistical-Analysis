"""NHANES 2021–2023, Phase 1: four descriptive figures.

Place this file in src/ and five *_L.xpt files in data/raw/.
Run from the repository root:
    python -m pip install pandas numpy matplotlib
    python src/phase1_visualizations.py

Figures are UNWEIGHTED, based on the same complete-case sample (n=5,588)
as phase1_descriptive_statistics.py. No inferential claims are made.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

names = ("DEMO", "BMX", "SMQ", "DIQ", "BPXO")
files = {
    name: pd.read_sas(RAW / f"{name}_L.xpt", format="xport", encoding=None)
    for name in names
}
adults = files["DEMO"].loc[files["DEMO"]["RIDAGEYR"] >= 20].copy()
for name in names[1:]:
    adults = adults.merge(files[name], on="SEQN", how="left", validate="one_to_one")

sbp_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
adults["SBP_mean"] = adults[sbp_cols].mean(axis=1, skipna=True)
adults["Smoking_Status"] = np.select(
    [adults["SMQ020"].eq(2),
     adults["SMQ020"].eq(1) & adults["SMQ040"].eq(3),
     adults["SMQ020"].eq(1) & adults["SMQ040"].isin([1, 2])],
    ["Never", "Former", "Current"], default="Unknown"
)
adults["Diabetes_Status"] = np.select(
    [adults["DIQ010"].eq(1), adults["DIQ010"].eq(2)],
    ["Yes", "No"], default="Unknown"
)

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
assert len(sample) == 5588, f"Expected 5588 complete cases; found {len(sample)}"

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180, "font.size": 11})

def save(name):
    plt.tight_layout()
    path = FIGURES / name
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

# Figure 1 — distribution of systolic blood pressure
plt.figure(figsize=(8, 5))
plt.hist(sample["SBP_mean"], bins=35, edgecolor="white")
plt.xlabel("Mean systolic blood pressure (mmHg)")
plt.ylabel("Number of participants")
plt.title("Distribution of systolic blood pressure (unweighted)")
save("fig1_sbp_histogram.png")

# Figure 2 — BMI distribution
plt.figure(figsize=(8, 5))
plt.hist(sample["BMXBMI"], bins=35, edgecolor="white")
plt.xlabel("Body mass index (kg/m²)")
plt.ylabel("Number of participants")
plt.title("Distribution of BMI (unweighted)")
save("fig2_bmi_histogram.png")

# Figure 3 — age and BP: descriptive scatter, not fitted regression
plt.figure(figsize=(8, 5))
plt.scatter(sample["RIDAGEYR"], sample["SBP_mean"], s=9, alpha=0.15, rasterized=True)
plt.xlabel("Age (years)")
plt.ylabel("Mean systolic blood pressure (mmHg)")
plt.title("Age and systolic blood pressure (unweighted)")
save("fig3_age_sbp_scatter.png")

# Figure 4 — descriptive comparison by self-reported diabetes diagnosis
no = sample.loc[sample["Diabetes_Status"].eq("No"), "SBP_mean"]
yes = sample.loc[sample["Diabetes_Status"].eq("Yes"), "SBP_mean"]
fig, ax = plt.subplots(figsize=(8, 5))
ax.boxplot([no, yes], tick_labels=[f"No (n={len(no):,})", f"Yes (n={len(yes):,})"],
           showfliers=True, flierprops={"markersize": 2, "alpha": 0.25})
ax.set_xlabel("Self-reported physician-diagnosed diabetes")
ax.set_ylabel("Mean systolic blood pressure (mmHg)")
ax.set_title("Systolic blood pressure by diabetes status (unweighted)")
save("fig4_sbp_by_diabetes_boxplot.png")

# Figure 5 — BMI and systolic blood pressure
plt.figure(figsize=(8, 5))

plt.scatter(
    sample["BMXBMI"],
    sample["SBP_mean"],
    s=9,
    alpha=0.15,
    rasterized=True
)

plt.xlabel("Body mass index (kg/m²)")
plt.ylabel("Mean systolic blood pressure (mmHg)")
plt.title("BMI and systolic blood pressure (unweighted)")

save("fig5_bmi_sbp_scatter.png")


# Figure 6 — Systolic blood pressure by smoking status

smoking_order = ["Never", "Former", "Current"]
smoking_groups = [
    sample.loc[
        sample["Smoking_Status"] == status,
        "SBP_mean"
    ].dropna()
    for status in smoking_order
]

plt.figure(figsize=(8, 5))

plt.boxplot(
    smoking_groups,
    tick_labels=["Never", "Former", "Current"],
    showfliers=True,
    flierprops={"markersize": 2, "alpha": 0.3}
)

plt.xlabel("Smoking status")
plt.ylabel("Mean systolic blood pressure (mmHg)")
plt.title("Systolic blood pressure by smoking status (unweighted)")

save("fig6_sbp_by_smoking_boxplot.png")


print(f"Complete-case sample size: {len(sample):,}")
print(f"SBP mean: {sample['SBP_mean'].mean():.2f} mmHg")
print(f"BMI mean: {sample['BMXBMI'].mean():.2f} kg/m²")
print(f"SBP means by diabetes: No={no.mean():.2f}, Yes={yes.mean():.2f} mmHg")
print("Descriptive graphs only; not survey-weighted and not causal inference.")
