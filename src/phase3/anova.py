"""One-way ANOVA and smoking-group statistical analysis."""

from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import stats

from .config import (
    ALPHA,
    FIGURES_DIR,
)
from .survey_utils import (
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