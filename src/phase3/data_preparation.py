"""Load, prepare, and validate the NHANES analytical sample."""

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    MIN_AGE,
    AGE_THRESHOLD,
    HIGH_SBP_THRESHOLD,
    EXPECTED_SAMPLE_SIZE,
    EXPECTED_DESIGN_DF,
    WEIGHT_COLUMN,
    STRATA_COLUMN,
    PSU_COLUMN,
)


DATASETS = ("DEMO", "BMX", "SMQ", "DIQ", "BPXO")

SBP_COLUMNS = ("BPXOSY1", "BPXOSY2", "BPXOSY3")

REQUIRED_COLUMNS = [
    "SEQN",
    "SBP_mean",
    "BMXBMI",
    "RIDAGEYR",
    "Smoking_Status",
    "Diabetes_Status",
    "High_SBP",
    "Age_Group",
    WEIGHT_COLUMN,
    STRATA_COLUMN,
    PSU_COLUMN,
]


def load_datasets():
    """Load the five NHANES source datasets."""
    return {
        name: pd.read_sas(
            DATA_DIR / "raw" / f"{name}_L.xpt",
            format="xport",
            encoding=None,
        )
        for name in DATASETS
    }


def merge_adult_data(datasets):
    """Select adults and merge datasets by participant ID."""
    adults = datasets["DEMO"].loc[
        datasets["DEMO"]["RIDAGEYR"] >= MIN_AGE
    ].copy()

    for name in DATASETS[1:]:
        adults = adults.merge(
            datasets[name],
            on="SEQN",
            how="left",
            validate="one_to_one",
        )

    return adults


def derive_variables(adults):
    """Construct blood pressure, smoking, and diabetes variables."""
    adults = adults.copy()

    adults["SBP_mean"] = adults[list(SBP_COLUMNS)].mean(axis=1)

    adults["Smoking_Status"] = np.select(
        [
            adults["SMQ020"].eq(2),
            adults["SMQ020"].eq(1) & adults["SMQ040"].eq(3),
            adults["SMQ020"].eq(1) & adults["SMQ040"].isin([1, 2]),
        ],
        ["Never", "Former", "Current"],
        default="Unknown",
    )

    adults["Diabetes_Status"] = np.select(
        [
            adults["DIQ010"].eq(1),
            adults["DIQ010"].eq(2),
        ],
        ["Yes", "No"],
        default="Unknown",
    )

    return adults


def select_analytical_sample(adults):
    """Apply the eligibility criteria established in Phase 1."""
    eligible = (
        adults["BMXBMI"].notna()
        & adults["SBP_mean"].notna()
        & adults["Smoking_Status"].ne("Unknown")
        & adults["Diabetes_Status"].ne("Unknown")
        & adults[WEIGHT_COLUMN].gt(0)
        & adults[STRATA_COLUMN].notna()
        & adults[PSU_COLUMN].notna()
    )

    sample = adults.loc[eligible].copy()

    sample["High_SBP"] = sample["SBP_mean"] >= HIGH_SBP_THRESHOLD

    sample["Age_Group"] = np.where(
        sample["RIDAGEYR"] < AGE_THRESHOLD,
        f"{MIN_AGE}-{AGE_THRESHOLD - 1}",
        f"{AGE_THRESHOLD}+",
    )

    return sample


def validate_sample(sample):
    """Verify sample integrity and survey design structure."""
    assert len(sample) == EXPECTED_SAMPLE_SIZE, "Unexpected sample size."
    assert sample["SEQN"].is_unique, "Duplicate participant IDs."
    assert not sample[REQUIRED_COLUMNS].isna().any().any(), "Missing values."
    assert sample[WEIGHT_COLUMN].gt(0).all(), "Invalid survey weights."

    n_strata = sample[STRATA_COLUMN].nunique()
    n_psus = sample[[STRATA_COLUMN, PSU_COLUMN]].drop_duplicates().shape[0]

    assert n_psus - n_strata == EXPECTED_DESIGN_DF, "Unexpected design df."


def print_sample_summary(sample, n_adults):
    """Print descriptive and survey design validation results."""
    print("\n" + "=" * 50)
    print("PHASE 3 - ANALYTICAL SAMPLE VALIDATION")
    print("=" * 50)

    print(f"Total adults: {n_adults}")
    print(f"Analytical sample: {len(sample)}")
    print(f"Duplicate IDs: {sample['SEQN'].duplicated().sum()}")
    print(f"Missing values: {sample[REQUIRED_COLUMNS].isna().sum().sum()}")

    print("\nDESCRIPTIVE CHECKS")
    print(f"Mean SBP: {sample['SBP_mean'].mean():.4f}")
    print(f"SBP standard deviation: {sample['SBP_mean'].std(ddof=1):.4f}")
    print(f"Mean BMI: {sample['BMXBMI'].mean():.4f}")

    categories = {
        "HIGH SBP COUNTS": "High_SBP",
        "SMOKING GROUPS": "Smoking_Status",
        "DIABETES GROUPS": "Diabetes_Status",
        "AGE GROUPS": "Age_Group",
    }

    for title, column in categories.items():
        print(f"\n{title}")
        print(sample[column].value_counts())

    n_strata = sample[STRATA_COLUMN].nunique()
    n_psus = sample[[STRATA_COLUMN, PSU_COLUMN]].drop_duplicates().shape[0]

    print("\nSURVEY DESIGN")
    print(f"Number of strata: {n_strata}")
    print(f"Number of stratum-PSU combinations: {n_psus}")
    print(f"Design degrees of freedom: {n_psus - n_strata}")

    print("\nPSUs per stratum:")
    print(sample.groupby(STRATA_COLUMN)[PSU_COLUMN].nunique().to_string())

    print("\nAll analytical sample checks passed.")


def prepare_data(verbose=True):
    """Run the complete analytical sample preparation pipeline."""
    datasets = load_datasets()
    adults = merge_adult_data(datasets)
    adults = derive_variables(adults)
    sample = select_analytical_sample(adults)

    validate_sample(sample)

    if verbose:
        print_sample_summary(sample, len(adults))

    return sample