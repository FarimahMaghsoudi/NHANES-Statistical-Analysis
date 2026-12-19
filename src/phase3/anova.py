"""One-way ANOVA and smoking-group statistical analysis."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import stats

from .config import (
    ALPHA,
    CONFIDENCE_LEVEL,
    OUTPUT_DIR,
    FIGURES_DIR,
    create_output_directories,
)

from .survey_utils import (
    build_survey_frame,
    survey_mean_taylor,
    taylor_variance,
)
from .hypothesis_testing import (
    test_mean_difference,
    holm_adjust_pvalues,
)

SMOKING_GROUPS = ("Never", "Former", "Current")


def get_smoking_groups(sample):
    """Extract and validate SBP observations by smoking status."""

    if sample["Smoking_Status"].isna().any():
        raise ValueError("Smoking status contains missing values.")

    if set(sample["Smoking_Status"].unique()) != set(SMOKING_GROUPS):
        raise ValueError("Unexpected smoking groups.")

    groups = {}

    for group in SMOKING_GROUPS:
        values = sample.loc[
            sample["Smoking_Status"] == group,
            "SBP_mean",
        ].to_numpy(dtype=float)

        if len(values) < 2:
            raise ValueError(f"Insufficient observations in {group}.")

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid SBP observations in {group}.")

        groups[group] = values

    return groups


def calculate_group_statistics(groups):
    """Calculate unweighted descriptive statistics for each group."""

    results = []

    for group, values in groups.items():
        results.append({
            "Smoking_Status": group,
            "N": len(values),
            "Mean": np.mean(values),
            "Median": np.median(values),
            "Standard_Deviation": np.std(values, ddof=1),
            "Variance": np.var(values, ddof=1),
            "Skewness": stats.skew(values, bias=False),
            "Minimum": np.min(values),
            "Maximum": np.max(values),
        })

    return pd.DataFrame(results)


def check_anova_assumptions(groups):
    """Assess homogeneity of variances using the Brown-Forsythe test."""

    statistic, p_value = stats.levene(
        *groups.values(),
        center="median",
    )

    if not np.isfinite([statistic, p_value]).all():
        raise ValueError("Variance homogeneity test is undefined.")

    return pd.DataFrame([{
        "Test": "Brown-Forsythe",
        "Statistic": statistic,
        "P_Value": p_value,
        "Alpha": ALPHA,
        "Reject_H0": p_value < ALPHA,
        "Decision": (
            "Reject H0"
            if p_value < ALPHA
            else "Fail to reject H0"
        ),
    }])

def make_anova_result(method, statistic, df_numerator, df_denominator):
    """Construct an ANOVA test result from an F statistic."""

    p_value = stats.f.sf(
        statistic,
        df_numerator,
        df_denominator,
    )

    reject_h0 = p_value < ALPHA

    return {
        "Method": method,
        "F_Statistic": statistic,
        "DF_Numerator": df_numerator,
        "DF_Denominator": df_denominator,
        "P_Value": p_value,
        "Alpha": ALPHA,
        "Reject_H0": reject_h0,
        "Decision": (
            "Reject H0"
            if reject_h0
            else "Fail to reject H0"
        ),
    }

def calculate_classical_anova(group_statistics):
    """Calculate classical one-way ANOVA and its decomposition table."""

    sizes = group_statistics["N"].to_numpy()
    means = group_statistics["Mean"].to_numpy()
    variances = group_statistics["Variance"].to_numpy()

    n_groups = len(sizes)
    total_size = sizes.sum()

    grand_mean = np.average(means, weights=sizes)

    ss_between = np.sum(
        sizes * (means - grand_mean) ** 2
    )

    ss_within = np.sum(
        (sizes - 1) * variances
    )

    ss_total = ss_between + ss_within

    df_between = n_groups - 1
    df_within = total_size - n_groups
    df_total = total_size - 1

    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    if ms_within <= 0:
        raise ValueError("Within-group variance must be positive.")

    f_statistic = ms_between / ms_within

    table = pd.DataFrame({
        "Source": ["Between Groups", "Within Groups", "Total"],
        "Sum_of_Squares": [ss_between, ss_within, ss_total],
        "Degrees_of_Freedom": [df_between, df_within, df_total],
        "Mean_Square": [ms_between, ms_within, np.nan],
    })

    result = make_anova_result(
        "Classical One-Way ANOVA",
        f_statistic,
        df_between,
        df_within,
    )

    return table, result

def calculate_welch_anova(group_statistics):
    """Calculate Welch ANOVA for unequal group variances."""

    sizes = group_statistics["N"].to_numpy()
    means = group_statistics["Mean"].to_numpy()
    variances = group_statistics["Variance"].to_numpy()

    n_groups = len(sizes)

    if np.any(variances <= 0):
        raise ValueError("Welch ANOVA requires positive group variances.")

    weights = sizes / variances
    total_weight = weights.sum()

    weighted_mean = np.average(means, weights=weights)

    numerator = np.sum(
        weights * (means - weighted_mean) ** 2
    ) / (n_groups - 1)

    correction = np.sum(
        (1 - weights / total_weight) ** 2
        / (sizes - 1)
    )

    denominator = (
        1
        + 2 * (n_groups - 2)
        * correction
        / (n_groups ** 2 - 1)
    )

    f_statistic = numerator / denominator

    df_numerator = n_groups - 1

    df_denominator = (
        (n_groups ** 2 - 1)
        / (3 * correction)
    )

    return make_anova_result(
        "Welch One-Way ANOVA",
        f_statistic,
        df_numerator,
        df_denominator,
    )

def calculate_survey_group_statistics(design):
    """Estimate smoking-group means and their Taylor covariance matrix."""

    rows = []
    contributions = []
    variances = []

    for group in SMOKING_GROUPS:
        domain = (
            design["In_Analysis"]
            & design["Smoking_Status"].eq(group)
            & np.isfinite(design["SBP_mean"])
        )

        n = int(domain.sum())

        if n < 2:
            raise ValueError(
                f"Insufficient observations in group: {group}"
            )

        mean, standard_error, _, linearized = survey_mean_taylor(
            design,
            column="SBP_mean",
            domain=domain,
        )

        rows.append({
            "Smoking_Status": group,
            "N": n,
            "Weighted_Mean": mean,
            "Standard_Error": standard_error,
        })

        contributions.append(linearized)
        variances.append(standard_error ** 2)

    covariance = np.diag(variances)

    # Estimate covariance using Taylor variances of mean differences.
    for i in range(len(SMOKING_GROUPS)):
        for j in range(i + 1, len(SMOKING_GROUPS)):

            difference = contributions[j] - contributions[i]

            difference_variance, _ = taylor_variance(
                design,
                difference,
            )

            value = (
                variances[i]
                + variances[j]
                - difference_variance
            ) / 2

            covariance[i, j] = value
            covariance[j, i] = value

    _, design_df = taylor_variance(
        design,
        contributions[0],
    )

    if not np.isfinite(covariance).all():
        raise ValueError("Invalid Taylor covariance matrix.")

    if design_df <= 0:
        raise ValueError("Invalid survey design degrees of freedom.")

    group_statistics = pd.DataFrame(rows)

    covariance_matrix = pd.DataFrame(
        covariance,
        index=SMOKING_GROUPS,
        columns=SMOKING_GROUPS,
    )

    return group_statistics, covariance_matrix, design_df

def calculate_survey_anova(design):
    """Compare survey-weighted smoking-group means using a Wald F-test."""

    group_statistics, covariance, design_df = (
        calculate_survey_group_statistics(design)
    )

    means = group_statistics["Weighted_Mean"].to_numpy()

    contrast = np.array([
        [-1.0, 1.0, 0.0],
        [-1.0, 0.0, 1.0],
    ])

    differences = contrast @ means

    contrast_covariance = (
        contrast @ covariance.to_numpy() @ contrast.T
    )

    df_numerator = contrast.shape[0]

    if not np.isfinite(contrast_covariance).all():
        raise ValueError("Invalid contrast covariance matrix.")

    if np.any(np.linalg.eigvalsh(contrast_covariance) <= 0):
        raise ValueError(
            "Contrast covariance matrix must be positive definite."
        )

    solution = np.linalg.solve(
        contrast_covariance,
        differences,
    )

    statistic = float(
        differences @ solution / df_numerator
    )

    result = make_anova_result(
        method="Survey weighted Wald F-test",
        statistic=statistic,
        df_numerator=df_numerator,
        df_denominator=design_df,
    )

    return group_statistics, covariance, result

def calculate_anova_pairwise_comparisons(sample, design):
    """Compare smoking-group means with Holm-adjusted p-values."""

    results = []

    for reference, comparison in combinations(SMOKING_GROUPS, 2):
        pairwise_results = test_mean_difference(
            sample,
            design,
            hypothesis=f"{comparison} minus {reference}",
            value_column="SBP_mean",
            group_column="Smoking_Status",
            reference_group=reference,
            comparison_group=comparison,
        )

        results.extend(pairwise_results)

    summary = pd.DataFrame(results)

    summary["CI_Width"] = (
        summary["CI_Upper"] - summary["CI_Lower"]
    )

    # Treat each inference method as a separate testing family.
    summary["Multiple_Testing_Family"] = (
        "Smoking status - " + summary["Test_Method"]
    )

    families = summary.groupby(
        "Multiple_Testing_Family"
    )["P_Value"]

    summary["Correction_Method"] = "Holm-Bonferroni"

    summary["Family_Size"] = families.transform("size")

    summary["Adjusted_P_Value"] = families.transform(
        holm_adjust_pvalues
    )

    summary["Adjusted_Reject_H0"] = (
        summary["Adjusted_P_Value"] < ALPHA
    )

    summary["Adjusted_Decision"] = np.where(
        summary["Adjusted_Reject_H0"],
        "Reject H0",
        "Fail to reject H0",
    )

    return summary

def combine_group_statistics(
    group_statistics,
    survey_statistics,
    design_df,
):
    """Combine descriptive and survey-weighted group statistics."""

    survey_summary = survey_statistics.rename(
        columns={
            "Standard_Error": "Survey_Standard_Error",
        }
    ).copy()

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=design_df,
    )

    margin_of_error = (
        critical_value
        * survey_summary["Survey_Standard_Error"]
    )

    survey_summary["Survey_CI_Lower"] = (
        survey_summary["Weighted_Mean"]
        - margin_of_error
    )

    survey_summary["Survey_CI_Upper"] = (
        survey_summary["Weighted_Mean"]
        + margin_of_error
    )

    survey_summary["Survey_Degrees_of_Freedom"] = design_df
    survey_summary["Confidence_Level"] = CONFIDENCE_LEVEL

    summary = group_statistics.merge(
        survey_summary,
        on=["Smoking_Status", "N"],
        validate="one_to_one",
    )

    if len(summary) != len(group_statistics):
        raise ValueError(
            "Unweighted and survey group counts do not match."
        )

    return summary

def plot_anova_boxplot(groups):
    """Visualize SBP distributions across smoking groups."""

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.boxplot(
        list(groups.values()),
        patch_artist=True,
        boxprops={"facecolor": "lightsteelblue"},
        medianprops={"color": "firebrick", "linewidth": 2},
    )

    ax.set_xticks(
        range(1, len(groups) + 1),
        labels=list(groups),
    )

    ax.set_title("Systolic Blood Pressure by Smoking Status")
    ax.set_xlabel("Smoking Status")
    ax.set_ylabel("SBP (mmHg)")

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    figure_path = FIGURES_DIR / "phase3_anova_boxplot.png"

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path


def plot_anova_qqplots(groups):
    """Assess within-group residual normality using Q-Q plots."""

    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(15, 5),
    )

    for ax, (group, values) in zip(axes, groups.items()):
        residuals = values - np.mean(values)

        stats.probplot(
            residuals,
            dist="norm",
            plot=ax,
        )

        ax.set_title(f"{group} Smokers")
        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Observed Residuals (mmHg)")
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Normal Q-Q Plots of Within-Group Residuals",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    figure_path = FIGURES_DIR / "phase3_anova_qqplots.png"

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path

def plot_anova_group_means(summary):
    """Plot survey-weighted group means and nominal confidence intervals."""

    means = summary["Weighted_Mean"].to_numpy()

    lower_errors = (
        means - summary["Survey_CI_Lower"].to_numpy()
    )

    upper_errors = (
        summary["Survey_CI_Upper"].to_numpy() - means
    )

    positions = np.arange(len(summary))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        means,
        positions,
        xerr=np.vstack([lower_errors, upper_errors]),
        fmt="o",
        color="steelblue",
        markersize=7,
        capsize=5,
        linewidth=2,
    )

    ax.set_yticks(
        positions,
        labels=summary["Smoking_Status"],
    )

    ax.invert_yaxis()

    ax.set_title(
        "Survey-Weighted Mean SBP by Smoking Status"
    )

    ax.set_xlabel("Mean SBP (mmHg)")
    ax.set_ylabel("Smoking Status")

    ax.grid(axis="x", alpha=0.25)

    fig.text(
        0.5,
        0.02,
        "Points: weighted means | Lines: nominal 95% confidence intervals",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    figure_path = FIGURES_DIR / "phase3_anova_group_means.png"

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path

def plot_anova_pairwise(summary):
    """Compare IID and survey-weighted pairwise confidence intervals."""

    methods = (
        ("Welch t-test", "Unweighted Welch", "slategray"),
        (
            "Survey weighted Wald t-test",
            "Survey-weighted Wald",
            "steelblue",
        ),
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        sharex=True,
        sharey=True,
    )

    for ax, (method, title, color) in zip(axes, methods):
        results = summary.loc[
            summary["Test_Method"] == method
        ].reset_index(drop=True)

        positions = np.arange(len(results))

        ax.hlines(
            positions,
            results["CI_Lower"],
            results["CI_Upper"],
            color=color,
            linewidth=2,
        )

        significant = results["Adjusted_Reject_H0"].to_numpy(
            dtype=bool
        )

        ax.scatter(
            results.loc[significant, "Estimate"],
            positions[significant],
            color=color,
            s=55,
            zorder=3,
        )

        ax.scatter(
            results.loc[~significant, "Estimate"],
            positions[~significant],
            facecolors="white",
            edgecolors=color,
            s=55,
            linewidths=1.5,
            zorder=3,
        )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        ax.set_yticks(
            positions,
            labels=results["Hypothesis"],
        )

        ax.set_title(title)
        ax.set_xlabel("Mean SBP Difference (mmHg)")
        ax.grid(axis="x", alpha=0.25)

    axes[0].invert_yaxis()

    fig.suptitle(
        "Post-hoc Pairwise Comparisons of Mean SBP",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.02,
        "Lines: nominal 95% CIs | Filled markers: significant after Holm correction",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 0.93))

    figure_path = FIGURES_DIR / "phase3_anova_pairwise.png"

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path

def run_anova(sample):
    """Run smoking-group ANOVA and generate statistical outputs."""

    create_output_directories()

    print("\n" + "=" * 50)
    print("PHASE 3.8 - ANALYSIS OF VARIANCE")
    print("=" * 50)

    groups = get_smoking_groups(sample)
    design = build_survey_frame(sample)

    group_statistics = calculate_group_statistics(groups)

    assumptions = check_anova_assumptions(groups)

    classical_table, classical_result = (
        calculate_classical_anova(group_statistics)
    )

    welch_result = calculate_welch_anova(
        group_statistics
    )

    survey_statistics, covariance, survey_result = (
        calculate_survey_anova(design)
    )

    pairwise = calculate_anova_pairwise_comparisons(
        sample,
        design,
    )

    group_summary = combine_group_statistics(
        group_statistics,
        survey_statistics,
        design_df=survey_result["DF_Denominator"],
    )

    omnibus = pd.DataFrame([
        classical_result,
        welch_result,
        survey_result,
    ])

    covariance_table = (
        covariance
        .rename_axis("Smoking_Status")
        .reset_index()
    )

    tables = {
        "group_statistics": group_summary,
        "assumptions": assumptions,
        "classical_table": classical_table,
        "omnibus": omnibus,
        "covariance": covariance_table,
        "pairwise": pairwise,
    }

    for name, table in tables.items():
        output_path = OUTPUT_DIR / f"phase3_anova_{name}.csv"

        table.to_csv(
            output_path,
            index=False,
            float_format="%.15g",
        )

        print(f"Results saved to: {output_path}")

    figures = [
        plot_anova_boxplot(groups),
        plot_anova_qqplots(groups),
        plot_anova_group_means(group_summary),
        plot_anova_pairwise(pairwise),
    ]

    for figure_path in figures:
        print(f"Figure saved to: {figure_path}")

    print("\nOMNIBUS TEST SUMMARY\n")

    print(
        omnibus.to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )

    print("\nPOST-HOC PAIRWISE COMPARISONS\n")

    columns = [
        "Hypothesis",
        "Test_Method",
        "Estimate",
        "CI_Lower",
        "CI_Upper",
        "P_Value",
        "Adjusted_P_Value",
        "Adjusted_Decision",
    ]

    print(
        pairwise[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
        )
    )

    print("\nPhase 3.8 analysis completed successfully.")

    return tables