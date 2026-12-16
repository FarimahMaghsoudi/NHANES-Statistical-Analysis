
"""Two-group statistical comparisons for Phase 3.4."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from .config import (
    ALPHA,
    CONFIDENCE_LEVEL,
    MIN_AGE,
    AGE_THRESHOLD,
    OUTPUT_DIR,
    FIGURES_DIR,
    create_output_directories,
)

from .confidence_intervals import make_ci_result

from .survey_utils import (
    build_survey_frame,
    survey_mean_taylor,
    taylor_variance,
)


def welch_mean_difference_ci(
    sample,
    value_column,
    group_column,
    reference_group,
    comparison_group,
):
    """Estimate a mean difference using Welch's t interval."""

    reference = sample.loc[
        sample[group_column] == reference_group,
        value_column,
    ].dropna()

    comparison = sample.loc[
        sample[group_column] == comparison_group,
        value_column,
    ].dropna()

    n_reference = len(reference)
    n_comparison = len(comparison)

    if n_reference < 2 or n_comparison < 2:
        raise ValueError(
            "Each group must contain at least two observations."
        )

    estimate = comparison.mean() - reference.mean()

    reference_variance = reference.var(ddof=1) / n_reference
    comparison_variance = comparison.var(ddof=1) / n_comparison

    total_variance = reference_variance + comparison_variance

    if not np.isfinite(total_variance) or total_variance <= 0:
        raise ValueError(
            "Welch's interval requires positive finite variance."
        )

    standard_error = np.sqrt(total_variance)

    degrees_of_freedom = total_variance**2 / (
        reference_variance**2 / (n_reference - 1)
        + comparison_variance**2 / (n_comparison - 1)
    )

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=degrees_of_freedom,
    )

    result = make_ci_result(
        parameter=(
            f"Mean {value_column} difference "
            f"({comparison_group} minus {reference_group})"
        ),
        method="Unweighted IID Welch",
        estimate=estimate,
        standard_error=standard_error,
        degrees_of_freedom=degrees_of_freedom,
        critical_value=critical_value,
        unit="mmHg",
        n=n_reference + n_comparison,
    )

    result["N_Reference"] = n_reference
    result["N_Comparison"] = n_comparison

    return result


def survey_mean_difference_ci(
    design,
    value_column,
    group_column,
    reference_group,
    comparison_group,
):
    """Estimate a survey-weighted mean difference and its Taylor CI."""

    if reference_group == comparison_group:
        raise ValueError("Comparison groups must be different.")

    analysis_domain = design["In_Analysis"].to_numpy(dtype=bool)
    valid_values = np.isfinite(
        design[value_column].to_numpy(dtype=float)
    )

    reference_domain = (
        analysis_domain
        & design[group_column].eq(reference_group).fillna(False).to_numpy(dtype=bool)
        & valid_values
    )

    comparison_domain = (
        analysis_domain
        & design[group_column].eq(comparison_group).fillna(False).to_numpy(dtype=bool)
        & valid_values
    )

    n_reference = int(reference_domain.sum())
    n_comparison = int(comparison_domain.sum())

    if n_reference < 2 or n_comparison < 2:
        raise ValueError(
            "Each group must contain at least two observations."
        )

    reference_mean, _, _, reference_linearized = survey_mean_taylor(
        design,
        column=value_column,
        domain=reference_domain,
    )

    comparison_mean, _, _, comparison_linearized = survey_mean_taylor(
        design,
        column=value_column,
        domain=comparison_domain,
    )

    estimate = comparison_mean - reference_mean

    difference_linearized = (
        comparison_linearized - reference_linearized
    )

    variance, degrees_of_freedom = taylor_variance(
        design,
        difference_linearized,
    )

    if not np.isfinite(variance) or variance < 0:
        raise ValueError("Invalid Taylor variance.")

    if degrees_of_freedom <= 0:
        raise ValueError("Invalid survey design degrees of freedom.")

    standard_error = np.sqrt(variance)

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=degrees_of_freedom,
    )

    result = make_ci_result(
        parameter=(
            f"Mean {value_column} difference "
            f"({comparison_group} minus {reference_group})"
        ),
        method="Survey weighted Taylor",
        estimate=estimate,
        standard_error=standard_error,
        degrees_of_freedom=degrees_of_freedom,
        critical_value=critical_value,
        unit="mmHg",
        n=n_reference + n_comparison,
    )

    result["N_Reference"] = n_reference
    result["N_Comparison"] = n_comparison

    return result


def calculate_group_comparisons(sample, design):
    """Calculate IID and survey-weighted age-group comparisons."""

    reference_group = f"{MIN_AGE}-{AGE_THRESHOLD - 1}"
    comparison_group = f"{AGE_THRESHOLD}+"

    comparison_settings = {
        "value_column": "SBP_mean",
        "group_column": "Age_Group",
        "reference_group": reference_group,
        "comparison_group": comparison_group,
    }

    results = [
        welch_mean_difference_ci(
            sample,
            **comparison_settings,
        ),
        survey_mean_difference_ci(
            design,
            **comparison_settings,
        ),
    ]

    summary = pd.DataFrame(results)

    summary["CI_Width"] = (
        summary["CI_Upper"] - summary["CI_Lower"]
    )

    return summary


def plot_group_comparisons(summary):
    """Visualize confidence intervals for the age-group difference."""

    fig, ax = plt.subplots(figsize=(8, 3))
    colors = {
        "Unweighted IID Welch": "gray",
        "Survey weighted Taylor": "steelblue",
    }

    for position, row in enumerate(
        summary.itertuples(index=False)
    ):
        lower_error = row.Estimate - row.CI_Lower
        upper_error = row.CI_Upper - row.Estimate

        ax.errorbar(
            row.Estimate,
            position,
            xerr=[[lower_error], [upper_error]],
            fmt="o",
            color=colors.get(row.Method, "black"),
            capsize=6,
            markersize=7,
            linewidth=2,
        )

    ax.axvline(
        x=0,
        color="black",
        linestyle="--",
        alpha=0.6,
    )

    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(summary["Method"])
    ax.set_ylim(len(summary) - 0.5, -0.5)

    ax.set_xlabel(
    "Mean SBP Difference (Age 50+ minus Age 20-49), mmHg"
    )

    ax.set_title(
        f"Age-group Comparison: "
        f"{CONFIDENCE_LEVEL:.0%} Confidence Intervals"
    )

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_group_comparisons.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_group_comparisons(sample):
    """Run, visualize, and save Phase 3.4 results."""

    create_output_directories()

    print("\n" + "=" * 50)
    print("PHASE 3.4 - TWO-GROUP COMPARISONS")
    print("=" * 50)

    design = build_survey_frame(sample)

    summary = calculate_group_comparisons(
        sample,
        design,
    )

    output_file = (
        OUTPUT_DIR / "phase3_group_comparisons.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    plot_group_comparisons(summary)

    print("\nTWO-GROUP COMPARISON SUMMARY")
    print(summary.round(6).to_string(index=False))

    print(f"\nResults saved to: {output_file}")
    print("\nPhase 3.4 analysis completed successfully.")

    return summary
