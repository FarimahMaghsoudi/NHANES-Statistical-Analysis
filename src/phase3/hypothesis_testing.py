
"""Hypothesis testing for Phase 3 statistical inference."""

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

from .group_comparisons import (
    welch_mean_difference_ci,
    survey_mean_difference_ci,
)

from .survey_utils import build_survey_frame


def make_hypothesis_test_result(
    ci_result,
    hypothesis,
    null_value=0.0,
):
    """Construct a two-sided t-test from an existing CI result."""

    estimate = float(ci_result["Estimate"])

    standard_error = float(
        ci_result["Standard_Error"]
    )

    degrees_of_freedom = float(
        ci_result["Degrees_of_Freedom"]
    )

    if not np.isfinite(estimate):
        raise ValueError("Estimate must be finite.")

    if not np.isfinite(null_value):
        raise ValueError("Null value must be finite.")

    if (
        not np.isfinite(standard_error)
        or standard_error <= 0
    ):
        raise ValueError(
            "Standard error must be positive and finite."
        )

    if (
        not np.isfinite(degrees_of_freedom)
        or degrees_of_freedom <= 0
    ):
        raise ValueError(
            "Degrees of freedom must be positive and finite."
        )

    test_statistic = (
        estimate - null_value
    ) / standard_error

    p_value = 2 * stats.t.sf(
        abs(test_statistic),
        df=degrees_of_freedom,
    )

    reject_null = bool(p_value < ALPHA)

    decision = (
        "Reject H0"
        if reject_null
        else "Fail to reject H0"
    )

    result = ci_result.copy()

    result.update({
        "Hypothesis": hypothesis,
        "Null_Value": null_value,
        "Alternative": "Two-sided",
        "Test_Statistic": float(test_statistic),
        "P_Value": float(p_value),
        "Alpha": ALPHA,
        "Reject_H0": reject_null,
        "Decision": decision,
    })

    return result


def test_mean_difference(
    sample,
    design,
    hypothesis,
    value_column,
    group_column,
    reference_group,
    comparison_group,
):
    """Perform IID and survey-weighted tests for a mean difference."""

    comparison_settings = {
        "value_column": value_column,
        "group_column": group_column,
        "reference_group": reference_group,
        "comparison_group": comparison_group,
    }

    iid_ci = welch_mean_difference_ci(
        sample,
        **comparison_settings,
    )

    survey_ci = survey_mean_difference_ci(
        design,
        **comparison_settings,
    )

    iid_result = make_hypothesis_test_result(
        iid_ci,
        hypothesis=hypothesis,
    )

    survey_result = make_hypothesis_test_result(
        survey_ci,
        hypothesis=hypothesis,
    )

    iid_result["Test_Method"] = "Welch t-test"

    survey_result["Test_Method"] = (
        "Survey weighted Wald t-test"
    )

    results = [iid_result, survey_result]

    for result in results:
        result["Group_Variable"] = group_column
        result["Reference_Group"] = reference_group
        result["Comparison_Group"] = comparison_group

    return results


def holm_adjust_pvalues(p_values):
    """Adjust p-values using the Holm-Bonferroni procedure."""

    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("P-values must be one-dimensional.")

    if p_values.size == 0:
        raise ValueError("At least one p-value is required.")

    if (
        not np.isfinite(p_values).all()
        or np.any(p_values < 0)
        or np.any(p_values > 1)
    ):
        raise ValueError(
            "P-values must be finite and between 0 and 1."
        )

    number_of_tests = p_values.size

    sorted_indices = np.argsort(
        p_values,
        kind="stable",
    )

    sorted_pvalues = p_values[sorted_indices]

    multipliers = np.arange(
        number_of_tests,
        0,
        -1,
    )

    adjusted_sorted_pvalues = (
        sorted_pvalues * multipliers
    )

    adjusted_sorted_pvalues = np.maximum.accumulate(
        adjusted_sorted_pvalues
    )

    adjusted_sorted_pvalues = np.clip(
        adjusted_sorted_pvalues,
        0.0,
        1.0,
    )

    adjusted_pvalues = np.empty_like(
        adjusted_sorted_pvalues
    )

    adjusted_pvalues[sorted_indices] = (
        adjusted_sorted_pvalues
    )

    return adjusted_pvalues


def apply_multiple_testing_correction(summary):
    """Apply Holm correction to the primary survey hypotheses."""

    result = summary.copy()

    primary_mask = result["Test_Method"].eq(
        "Survey weighted Wald t-test"
    )

    primary_results = result.loc[primary_mask]

    if primary_results.empty:
        raise ValueError(
            "No primary survey hypothesis tests were found."
        )

    if primary_results["Hypothesis"].duplicated().any():
        raise ValueError(
            "Duplicate primary hypotheses were found."
        )

    adjusted_pvalues = holm_adjust_pvalues(
        primary_results["P_Value"].to_numpy(
            dtype=float
        )
    )

    result["Multiple_Testing_Family"] = (
        "Not included"
    )

    result["Correction_Method"] = "Not applied"

    result["Family_Size"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    result["Adjusted_P_Value"] = np.nan

    result["Adjusted_Reject_H0"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="boolean",
    )

    result["Adjusted_Decision"] = (
        "Not applicable"
    )

    result.loc[
        primary_mask,
        "Multiple_Testing_Family",
    ] = "Primary survey hypotheses"

    result.loc[
        primary_mask,
        "Correction_Method",
    ] = "Holm-Bonferroni"

    result.loc[
        primary_mask,
        "Family_Size",
    ] = len(primary_results)

    result.loc[
        primary_mask,
        "Adjusted_P_Value",
    ] = adjusted_pvalues

    adjusted_rejections = (
        adjusted_pvalues < ALPHA
    )

    result.loc[
        primary_mask,
        "Adjusted_Reject_H0",
    ] = adjusted_rejections

    result.loc[
        primary_mask,
        "Adjusted_Decision",
    ] = np.where(
        adjusted_rejections,
        "Reject H0",
        "Fail to reject H0",
    )

    return result


def calculate_hypothesis_tests(sample, design):
    """Calculate the predefined Phase 3 hypothesis tests."""

    reference_age_group = (
        f"{MIN_AGE}-{AGE_THRESHOLD - 1}"
    )

    comparison_age_group = f"{AGE_THRESHOLD}+"

    hypotheses = [
        {
            "hypothesis": "H1 - Age-group SBP difference",
            "value_column": "SBP_mean",
            "group_column": "Age_Group",
            "reference_group": reference_age_group,
            "comparison_group": comparison_age_group,
        },
        {
            "hypothesis": "H2 - Diabetes-status SBP difference",
            "value_column": "SBP_mean",
            "group_column": "Diabetes_Status",
            "reference_group": "No",
            "comparison_group": "Yes",
        },
    ]

    results = []

    for hypothesis_settings in hypotheses:

        hypothesis_results = test_mean_difference(
            sample,
            design,
            **hypothesis_settings,
        )

        results.extend(hypothesis_results)

    summary = pd.DataFrame(results)

    summary["CI_Width"] = (
        summary["CI_Upper"]
        - summary["CI_Lower"]
    )

    summary = apply_multiple_testing_correction(
        summary
    )

    return summary

def plot_hypothesis_tests(summary):
    """Visualize mean differences and their confidence intervals."""

    fig, ax = plt.subplots(figsize=(10, 4.5))

    colors = {
        "Welch t-test": "gray",
        "Survey weighted Wald t-test": "steelblue",
    }

    labels = []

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
            color=colors.get(row.Test_Method, "black"),
            capsize=6,
            markersize=7,
            linewidth=2,
        )

        labels.append(
            f"{row.Hypothesis}\n{row.Test_Method}"
        )

    ax.axvline(
        x=0,
        color="black",
        linestyle="--",
        alpha=0.6,
    )

    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(labels)

    ax.set_ylim(len(summary) - 0.5, -0.5)

    ax.set_xlabel(
        "Difference in Mean SBP (mmHg)"
    )

    ax.set_title(
        f"Hypothesis Tests: "
        f"{CONFIDENCE_LEVEL:.0%} Confidence Intervals"
    )

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_hypothesis_tests.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)



def plot_hypothesis_pvalues(summary):
    """Visualize hypothesis test p-values on a logarithmic scale."""

    fig, ax = plt.subplots(figsize=(10, 4.5))

    colors = {
        "Welch t-test": "gray",
        "Survey weighted Wald t-test": "steelblue",
    }

    p_values = summary["P_Value"].to_numpy(dtype=float)

    if (
        not np.isfinite(p_values).all()
        or np.any(p_values < 0)
        or np.any(p_values > 1)
    ):
        raise ValueError("Invalid p-values.")

    minimum_positive = np.nextafter(0.0, 1.0)

    transformed_pvalues = -np.log10(
        np.clip(p_values, minimum_positive, 1.0)
    )

    labels = [
        f"{row.Hypothesis}\n{row.Test_Method}"
        for row in summary.itertuples(index=False)
    ]

    bar_colors = [
        colors.get(method, "black")
        for method in summary["Test_Method"]
    ]

    bars = ax.barh(
        range(len(summary)),
        transformed_pvalues,
        color=bar_colors,
    )

    pvalue_labels = [
        f"{p:.2e}" if p > 0 else "Underflow"
        for p in p_values
    ]

    ax.bar_label(
        bars,
        labels=pvalue_labels,
        padding=5,
        fontsize=9,
    )

    ax.set_xlim(
        0,
        max(
            transformed_pvalues.max(),
            -np.log10(ALPHA),
        ) * 1.20,
    )

    ax.axvline(
        x=-np.log10(ALPHA),
        color="firebrick",
        linestyle="--",
        linewidth=1.5,
        label=f"Significance threshold (alpha = {ALPHA})",
    )

    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(labels)

    ax.invert_yaxis()

    ax.set_xlabel("-log10(p-value)")

    ax.set_title("Comparison of Hypothesis Test P-values")

    ax.grid(axis="x", alpha=0.3)

    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_hypothesis_pvalues.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_hypothesis_tests(sample):
    """Run, save, and visualize Phase 3.5 hypothesis tests."""

    create_output_directories()

    print("\n" + "=" * 50)
    print("PHASE 3.5 - HYPOTHESIS TESTING")
    print("=" * 50)

    design = build_survey_frame(sample)

    summary = calculate_hypothesis_tests(
        sample,
        design,
    )

    output_file = (
        OUTPUT_DIR / "phase3_hypothesis_tests.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.15g",
    )

    plot_hypothesis_tests(summary)

    plot_hypothesis_pvalues(summary)

    display_columns = [
        "Hypothesis",
        "Test_Method",
        "Estimate",
        "Standard_Error",
        "Degrees_of_Freedom",
        "Test_Statistic",
        "P_Value",
        "CI_Lower",
        "CI_Upper",
        "Decision",
    ]

    print("\nHYPOTHESIS TEST SUMMARY")

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )


    primary_summary = summary.loc[
        summary["Correction_Method"].eq(
            "Holm-Bonferroni"
        )
    ]

    correction_columns = [
        "Hypothesis",
        "Test_Method",
        "Family_Size",
        "P_Value",
        "Adjusted_P_Value",
        "Adjusted_Decision",
    ]

    print("\nMULTIPLE TESTING CORRECTION")

    print(
        primary_summary[
            correction_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )


    print(f"\nResults saved to: {output_file}")

    print("\nPhase 3.5 analysis completed successfully.")

    return summary
