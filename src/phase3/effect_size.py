"""Effect size estimation for Phase 3 statistical inference."""

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from .config import (
    OUTPUT_DIR,
    FIGURES_DIR,
    create_output_directories,
)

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

def calculate_anova_effect_sizes(classical_table):
    """Calculate eta squared and omega squared from classical ANOVA."""

    table = classical_table.set_index("Source")

    ss_between = float(
        table.loc["Between Groups", "Sum_of_Squares"]
    )

    ss_within = float(
        table.loc["Within Groups", "Sum_of_Squares"]
    )

    ss_total = float(
        table.loc["Total", "Sum_of_Squares"]
    )

    df_between = float(
        table.loc["Between Groups", "Degrees_of_Freedom"]
    )

    df_within = float(
        table.loc["Within Groups", "Degrees_of_Freedom"]
    )

    ms_within = float(
        table.loc["Within Groups", "Mean_Square"]
    )

    values = [
        ss_between,
        ss_within,
        ss_total,
        df_between,
        df_within,
        ms_within,
    ]

    if not np.isfinite(values).all():
        raise ValueError("ANOVA statistics must be finite.")

    if ss_between < 0 or ss_within < 0 or ss_total <= 0:
        raise ValueError("Invalid ANOVA sums of squares.")

    if df_between <= 0 or df_within <= 0:
        raise ValueError("ANOVA degrees of freedom must be positive.")

    if ms_within <= 0:
        raise ValueError("Within-group mean square must be positive.")

    if not np.isclose(
        ss_total,
        ss_between + ss_within,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("Inconsistent ANOVA sums of squares.")

    if not np.isclose(
        ms_within,
        ss_within / df_within,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise ValueError("Inconsistent within-group mean square.")

    eta_squared = ss_between / ss_total

    omega_squared = (
        ss_between - df_between * ms_within
    ) / (ss_total + ms_within)

    return {
        "Eta_Squared": float(eta_squared),
        "Omega_Squared": float(omega_squared),
    }

def plot_effect_sizes(pairwise):
    """Visualize raw and standardized effect sizes."""

    weighted = pairwise.loc[
        pairwise["Method"].eq("Survey weighted Taylor")
    ]

    unweighted = pairwise.loc[
        pairwise["Method"].eq("Unweighted IID Welch")
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6),
    )

    # Survey-weighted mean differences and confidence intervals
    ax = axes[0]

    positions = np.arange(len(weighted))
    estimates = weighted["Estimate"].to_numpy()

    ax.hlines(
        positions,
        weighted["CI_Lower"],
        weighted["CI_Upper"],
        color="steelblue",
        linewidth=2,
    )

    ax.scatter(
        estimates,
        positions,
        color="steelblue",
        zorder=3,
    )

    labels = (
        weighted["Group_Variable"]
        + ": "
        + weighted["Comparison_Group"]
        + " minus "
        + weighted["Reference_Group"]
    )

    ax.set_yticks(positions, labels)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_xlabel("Mean SBP difference (mmHg)")
    ax.set_title("Survey-weighted differences\nNominal 95% CIs")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)

    # Unweighted standardized effect sizes
    ax = axes[1]

    positions = np.arange(len(unweighted))
    effects = unweighted["Cohens_d"].to_numpy()

    ax.barh(
        positions,
        effects,
        color="slategray",
    )

    labels = (
        unweighted["Group_Variable"]
        + ": "
        + unweighted["Comparison_Group"]
        + " minus "
        + unweighted["Reference_Group"]
    )

    ax.set_yticks(positions, labels)
    ax.axvline(0, color="black")

    for position, effect in zip(positions, effects):
        ax.annotate(
            f"{effect:.3f}",
            (effect, position),
            xytext=(4 if effect >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if effect >= 0 else "right",
            va="center",
        )

    ax.margins(x=0.18)
    ax.set_xlabel("Cohen's d")
    ax.set_title("Unweighted standardized effects")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "Effect Sizes of Systolic Blood Pressure Differences",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    output_path = FIGURES_DIR / "phase3_effect_sizes.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def run_effect_size_analysis(sample, hypothesis_results, anova_tables):
    """Calculate, export, and visualize Phase 3 effect sizes."""

    create_output_directories()

    comparison_results = pd.concat(
        [
            hypothesis_results,
            anova_tables["pairwise"],
        ],
        ignore_index=True,
    )

    pairwise = calculate_pairwise_effect_sizes(
        sample,
        comparison_results,
    )

    anova_effects = calculate_anova_effect_sizes(
        anova_tables["classical_table"],
    )

    anova_summary = pd.DataFrame([{
        "Group_Variable": "Smoking_Status",
        "Method": "Classical One-Way ANOVA",
        **anova_effects,
    }])

    pairwise_path = OUTPUT_DIR / "phase3_effect_size_pairwise.csv"
    anova_path = OUTPUT_DIR / "phase3_effect_size_anova.csv"

    pairwise.to_csv(
        pairwise_path,
        index=False,
        float_format="%.15g",
    )

    anova_summary.to_csv(
        anova_path,
        index=False,
        float_format="%.15g",
    )

    figure_path = plot_effect_sizes(pairwise)

    print("\n" + "=" * 50)
    print("PHASE 3.9 - EFFECT SIZE AND PRACTICAL SIGNIFICANCE")
    print("=" * 50)

    columns = [
        "Hypothesis",
        "Method",
        "Estimate",
        "CI_Lower",
        "CI_Upper",
        "P_Value",
        "Adjusted_P_Value",
        "Cohens_d",
        "Effect_Magnitude",
    ]

    print("\nPAIRWISE EFFECT SIZES\n")

    print(
        pairwise[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )

    print("\nCLASSICAL ANOVA EFFECT SIZES\n")

    print(
        anova_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )

    print(f"\nResults saved to: {pairwise_path}")
    print(f"Results saved to: {anova_path}")
    print(f"Figure saved to: {figure_path}")

    print("\nPhase 3.9 analysis completed successfully.")

    return pairwise, anova_summary