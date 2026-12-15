"""Point estimation of population parameters for Phase 3.1."""

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, WEIGHT_COLUMN


def weighted_mean(data, column):
    """Calculate the survey-weighted mean of a variable."""
    return np.average(
        data[column],
        weights=data[WEIGHT_COLUMN],
    )


def calculate_point_estimates(sample):
    """Calculate weighted and unweighted point estimates."""
    young = sample.loc[sample["Age_Group"] == "20-49"]
    older = sample.loc[sample["Age_Group"] == "50+"]

    return {
        "mean_sbp_unweighted": sample["SBP_mean"].mean(),
        "mean_sbp_weighted": weighted_mean(sample, "SBP_mean"),
        "p_high_unweighted": sample["High_SBP"].mean(),
        "p_high_weighted": weighted_mean(sample, "High_SBP"),
        "age_difference_unweighted": (
            older["SBP_mean"].mean() - young["SBP_mean"].mean()
        ),
        "age_difference_weighted": (
            weighted_mean(older, "SBP_mean")
            - weighted_mean(young, "SBP_mean")
        ),
    }


def create_estimate_table(estimates, n):
    """Create the point estimation results table."""
    parameters = [
        ("Mean SBP", "mean_sbp", "mmHg"),
        ("Proportion with SBP >= 130", "p_high", "Proportion"),
        (
            "Mean SBP difference (50+ minus 20-49)",
            "age_difference",
            "mmHg",
        ),
    ]

    return pd.DataFrame([
        {
            "Parameter": label,
            "Unweighted_Estimate": estimates[f"{key}_unweighted"],
            "Weighted_Estimate": estimates[f"{key}_weighted"],
            "Unit": unit,
            "N": n,
        }
        for label, key, unit in parameters
    ])


def print_point_estimates(results):
    """Display the point estimation results."""
    print("\n" + "=" * 50)
    print("PHASE 3.1 - PARAMETERS AND POINT ESTIMATORS")
    print("=" * 50)

    print("\nPOINT ESTIMATION SUMMARY")
    print(results.round(6).to_string(index=False))


def run_point_estimation(sample):
    """Calculate, display, and save Phase 3.1 results."""
    estimates = calculate_point_estimates(sample)
    results = create_estimate_table(estimates, len(sample))

    print_point_estimates(results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "phase3_point_estimates.csv"

    results.to_csv(output_file, index=False, float_format="%.6f")

    print(f"\nResults saved to: {output_file}")
    print("\nPhase 3.1 completed successfully.")

    return estimates