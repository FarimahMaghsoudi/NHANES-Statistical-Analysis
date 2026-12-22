"""Effect size estimation for Phase 3 statistical inference."""

import numpy as np
import pandas as pd


def cohens_d(reference, comparison):
    """Calculate Cohen's d using the pooled sample standard deviation."""

    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    if reference.ndim != 1 or comparison.ndim != 1:
        raise ValueError("Group observations must be one-dimensional.")

    if len(reference) < 2 or len(comparison) < 2:
        raise ValueError("Each group must contain at least two observations.")

    if not np.isfinite(reference).all():
        raise ValueError("Reference group contains nonfinite observations.")

    if not np.isfinite(comparison).all():
        raise ValueError("Comparison group contains nonfinite observations.")

    n_reference = len(reference)
    n_comparison = len(comparison)

    variance_reference = np.var(reference, ddof=1)
    variance_comparison = np.var(comparison, ddof=1)

    pooled_variance = (
        (n_reference - 1) * variance_reference
        + (n_comparison - 1) * variance_comparison
    ) / (n_reference + n_comparison - 2)

    if not np.isfinite(pooled_variance) or pooled_variance <= 0:
        raise ValueError("Pooled variance must be positive and finite.")

    pooled_std = np.sqrt(pooled_variance)

    mean_difference = (
        np.mean(comparison) - np.mean(reference)
    )

    return float(mean_difference / pooled_std)


def classify_cohens_d(value):
    """Classify the absolute magnitude of Cohen's d."""

    if not np.isfinite(value):
        raise ValueError("Effect size must be finite.")

    magnitude = abs(value)

    if magnitude < 0.2:
        return "Very small"

    if magnitude < 0.5:
        return "Small"

    if magnitude < 0.8:
        return "Medium"

    return "Large"


def calculate_pairwise_effect_sizes(sample, comparison_results):
    """Add effect sizes to previously calculated pairwise comparisons."""

    summary = comparison_results.copy()

    summary["Cohens_d"] = np.nan
    summary["Effect_Magnitude"] = pd.Series(
        pd.NA,
        index=summary.index,
        dtype="string",
    )

    unweighted_results = summary[
        summary["Method"] == "Unweighted IID Welch"
    ]

    for index, row in unweighted_results.iterrows():
        group_column = row["Group_Variable"]

        reference = sample.loc[
            sample[group_column] == row["Reference_Group"],
            "SBP_mean",
        ].to_numpy(dtype=float)

        comparison = sample.loc[
            sample[group_column] == row["Comparison_Group"],
            "SBP_mean",
        ].to_numpy(dtype=float)

        if (
            len(reference) != row["N_Reference"]
            or len(comparison) != row["N_Comparison"]
        ):
            raise ValueError(
                "Effect size group counts do not match "
                "the original comparison."
            )

        effect_size = cohens_d(reference, comparison)

        summary.at[index, "Cohens_d"] = effect_size
        summary.at[index, "Effect_Magnitude"] = classify_cohens_d(
            effect_size
        )

    return summary