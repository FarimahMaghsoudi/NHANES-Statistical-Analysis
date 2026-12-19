"""One-way ANOVA and smoking-group statistical analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import stats

from .config import (
    ALPHA,
    FIGURES_DIR,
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