
"""Bootstrap estimation for Phase 3 statistical inference."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from .config import (
    ALPHA,
    CONFIDENCE_LEVEL,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
    OUTPUT_DIR,
    FIGURES_DIR,
    create_output_directories,
)

from .survey_utils import (
    build_survey_frame,
    survey_mean_taylor,
    taylor_variance,
)

def weighted_median(values, weights):
    """Calculate the median using the weighted empirical CDF."""

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.ndim != 1 or weights.ndim != 1:
        raise ValueError(
            "Values and weights must be one-dimensional."
        )

    if values.size == 0:
        raise ValueError(
            "At least one observation is required."
        )

    if values.shape != weights.shape:
        raise ValueError(
            "Values and weights must have the same shape."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Values must be finite."
        )

    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError(
            "Weights must be finite and nonnegative."
        )

    positive_weights = weights > 0

    if not positive_weights.any():
        raise ValueError(
            "Total weight must be positive."
        )

    values = values[positive_weights]
    weights = weights[positive_weights]

    sorted_indices = np.argsort(
        values,
        kind="stable",
    )

    sorted_values = values[sorted_indices]
    sorted_weights = weights[sorted_indices]

    cumulative_weights = np.cumsum(
        sorted_weights
    )

    cutoff = 0.5 * cumulative_weights[-1]

    median_index = np.searchsorted(
        cumulative_weights,
        cutoff,
        side="left",
    )

    return float(
        sorted_values[median_index]
    )


def iid_bootstrap(
    values,
    replications=BOOTSTRAP_REPLICATIONS,
    seed=BOOTSTRAP_SEED,
):
    """Generate IID bootstrap means and medians."""

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError(
            "Values must be one-dimensional."
        )

    if values.size < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Values must be finite."
        )

    if (
        isinstance(replications, (bool, np.bool_))
        or not isinstance(
            replications,
            (int, np.integer),
        )
        or replications < 2
    ):
        raise ValueError(
            "At least two bootstrap replications are required."
        )

    rng = np.random.default_rng(seed)

    sample_size = values.size

    bootstrap_means = np.empty(
        replications,
        dtype=float,
    )

    bootstrap_medians = np.empty(
        replications,
        dtype=float,
    )

    for b in range(replications):

        resample = rng.choice(
            values,
            size=sample_size,
            replace=True,
        )

        bootstrap_means[b] = np.mean(
            resample
        )

        bootstrap_medians[b] = np.median(
            resample
        )

    return pd.DataFrame({
        "Mean_SBP": bootstrap_means,
        "Median_SBP": bootstrap_medians,
    })


def prepare_bootstrap_design(design):
    """Prepare stratum-PSU indices for survey bootstrap."""

    required_columns = [
        "SDMVSTRA",
        "SDMVPSU",
        "WTMEC2YR",
        "In_Analysis",
        "SBP_mean",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in design.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing survey columns: {missing_columns}"
        )

    strata = design[
        "SDMVSTRA"
    ].to_numpy(dtype=float)

    psus = design[
        "SDMVPSU"
    ].to_numpy(dtype=float)

    weights = design[
        "WTMEC2YR"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(strata).all()
        or not np.isfinite(psus).all()
    ):
        raise ValueError(
            "Survey design identifiers must be finite."
        )

    if (
        not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError(
            "Original survey weights must be positive and finite."
        )

    stratum_psu_indices = []

    for stratum in np.unique(strata):

        stratum_mask = strata == stratum

        stratum_psus = np.unique(
            psus[stratum_mask]
        )

        if stratum_psus.size != 2:
            raise ValueError(
                "This bootstrap implementation requires "
                "exactly two PSUs per stratum."
            )

        psu_indices = []

        for psu in stratum_psus:

            indices = np.flatnonzero(
                stratum_mask
                & (psus == psu)
            )

            psu_indices.append(indices)

        stratum_psu_indices.append(
            psu_indices
        )

    if not stratum_psu_indices:
        raise ValueError(
            "At least one survey stratum is required."
        )

    return stratum_psu_indices


def generate_survey_replicate_weights(
    original_weights,
    stratum_psu_indices,
    rng,
):
    """Generate Rao-Wu replicate weights for paired PSUs."""

    original_weights = np.asarray(
        original_weights,
        dtype=float,
    )

    if original_weights.ndim != 1:
        raise ValueError(
            "Weights must be one-dimensional."
        )

    replicate_weights = np.zeros_like(
        original_weights,
        dtype=float,
    )

    for psu_indices in stratum_psu_indices:

        selected_psu = rng.integers(
            low=0,
            high=2,
        )

        selected_indices = psu_indices[
            selected_psu
        ]

        replicate_weights[
            selected_indices
        ] = (
            2.0
            * original_weights[selected_indices]
        )

    return replicate_weights


def survey_bootstrap(
    design,
    replications=BOOTSTRAP_REPLICATIONS,
    seed=BOOTSTRAP_SEED,
):
    """Generate survey-weighted bootstrap means and medians."""

    if (
        isinstance(replications, (bool, np.bool_))
        or not isinstance(
            replications,
            (int, np.integer),
        )
        or replications < 2
    ):
        raise ValueError(
            "At least two bootstrap replications are required."
        )

    stratum_psu_indices = (
        prepare_bootstrap_design(design)
    )

    original_weights = design[
        "WTMEC2YR"
    ].to_numpy(dtype=float)

    values = design[
        "SBP_mean"
    ].to_numpy(dtype=float)

    analysis_domain = (
        design["In_Analysis"]
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    valid_domain = (
        analysis_domain
        & np.isfinite(values)
    )

    domain_indices = np.flatnonzero(
        valid_domain
    )

    if domain_indices.size < 2:
        raise ValueError(
            "At least two valid domain observations are required."
        )

    domain_values = values[
        domain_indices
    ]

    # Sort domain observations once for weighted medians.

    sorted_order = np.argsort(
        domain_values,
        kind="stable",
    )

    sorted_domain_indices = (
        domain_indices[sorted_order]
    )

    sorted_domain_values = (
        domain_values[sorted_order]
    )

    rng = np.random.default_rng(seed)

    bootstrap_means = np.empty(
        replications,
        dtype=float,
    )

    bootstrap_medians = np.empty(
        replications,
        dtype=float,
    )

    for b in range(replications):

        replicate_weights = (
            generate_survey_replicate_weights(
                original_weights,
                stratum_psu_indices,
                rng,
            )
        )

        domain_weights = replicate_weights[
            sorted_domain_indices
        ]

        positive_mask = domain_weights > 0

        active_weights = domain_weights[
            positive_mask
        ]

        active_values = sorted_domain_values[
            positive_mask
        ]

        if active_weights.size == 0:
            raise ValueError(
                f"Bootstrap replicate {b + 1} "
                "has no positive domain weight."
            )

        total_weight = np.sum(
            active_weights
        )

        bootstrap_means[b] = (
            np.dot(
                active_values,
                active_weights,
            )
            / total_weight
        )

        cumulative_weights = np.cumsum(
            active_weights
        )

        cutoff = (
            0.5 * cumulative_weights[-1]
        )

        median_index = np.searchsorted(
            cumulative_weights,
            cutoff,
            side="left",
        )

        bootstrap_medians[b] = (
            active_values[median_index]
        )

    return pd.DataFrame({
        "Mean_SBP": bootstrap_means,
        "Median_SBP": bootstrap_medians,
    })


def bootstrap_percentile_ci(
    bootstrap_estimates,
    alpha=ALPHA,
):
    """Calculate a percentile bootstrap confidence interval."""

    estimates = np.asarray(
        bootstrap_estimates,
        dtype=float,
    )

    if estimates.ndim != 1:
        raise ValueError(
            "Bootstrap estimates must be one-dimensional."
        )

    if estimates.size < 2:
        raise ValueError(
            "At least two bootstrap estimates are required."
        )

    if not np.isfinite(estimates).all():
        raise ValueError(
            "Bootstrap estimates must be finite."
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "Alpha must be between zero and one."
        )

    lower, upper = np.quantile(
        estimates,
        [
            alpha / 2,
            1 - alpha / 2,
        ],
    )

    return float(lower), float(upper)

def median_order_statistic_ci(
    values,
    alpha=ALPHA,
):
    """Calculate a binomial order-statistic CI for the IID median."""

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError(
            "Values must be one-dimensional."
        )

    if values.size < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Values must be finite."
        )

    if not 0 < alpha < 1:
        raise ValueError(
            "Alpha must be between zero and one."
        )

    n = values.size

    sorted_values = np.sort(values)

    candidate_ranks = np.arange(
        1,
        n // 2 + 1,
    )

    tail_probabilities = stats.binom.cdf(
        candidate_ranks - 1,
        n,
        0.5,
    )

    valid_ranks = candidate_ranks[
        2 * tail_probabilities <= alpha
    ]

    if valid_ranks.size == 0:
        raise ValueError(
            "Sample size is too small for a finite "
            "order-statistic interval at this confidence level."
        )

    k = int(valid_ranks[-1])

    lower = sorted_values[k - 1]

    upper = sorted_values[n - k]

    achieved_coverage = (
        1
        - 2 * stats.binom.cdf(
            k - 1,
            n,
            0.5,
        )
    )

    return {
        "CI_Lower": float(lower),
        "CI_Upper": float(upper),
        "Lower_Rank": k,
        "Upper_Rank": n - k + 1,
        "Achieved_Confidence_Level": float(
            achieved_coverage
        ),
    }

def make_bootstrap_result(
    parameter,
    method,
    estimate,
    bootstrap_estimates,
    n,
    seed=BOOTSTRAP_SEED,
):
    """Construct a standardized bootstrap result."""

    estimates = np.asarray(
        bootstrap_estimates,
        dtype=float,
    )

    if not np.isfinite(estimate):
        raise ValueError(
            "Original estimate must be finite."
        )

    lower, upper = bootstrap_percentile_ci(
        estimates,
        alpha=ALPHA,
    )

    bootstrap_mean = np.mean(
        estimates
    )

    standard_error = np.std(
        estimates,
        ddof=1,
    )

    bias = (
        bootstrap_mean - estimate
    )

    return {
        "Parameter": parameter,
        "Method": method,
        "Estimate": float(estimate),
        "Standard_Error": float(standard_error),
        "Bootstrap_Mean": float(bootstrap_mean),
        "Bootstrap_Bias": float(bias),
        "CI_Lower": lower,
        "CI_Upper": upper,
        "CI_Width": upper - lower,
        "Confidence_Level": CONFIDENCE_LEVEL,
        "Achieved_Confidence_Level": np.nan,
        "Replications": int(estimates.size),
        "Seed": seed,
        "N": int(n),
        "Unit": "mmHg",
    }

def calculate_bootstrap_intervals(
    sample,
    design=None,
    replications=BOOTSTRAP_REPLICATIONS,
    seed=BOOTSTRAP_SEED,
):
    """Calculate bootstrap intervals and analytical benchmarks."""

    if design is None:
        design = build_survey_frame(sample)

    values = sample[
        "SBP_mean"
    ].to_numpy(dtype=float)

    n = values.size

    # Generate the bootstrap distributions once.

    iid_distribution = iid_bootstrap(
        values,
        replications=replications,
        seed=seed,
    )

    survey_distribution = survey_bootstrap(
        design,
        replications=replications,
        seed=seed,
    )

    # Original IID estimates.

    iid_mean = float(
        np.mean(values)
    )

    iid_median = float(
        np.median(values)
    )

    iid_se = float(
        np.std(values, ddof=1)
        / np.sqrt(n)
    )

    iid_df = n - 1

    iid_critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=iid_df,
    )

    # Original survey estimates.

    domain = (
        design["In_Analysis"]
        .fillna(False)
        .to_numpy(dtype=bool)
        & np.isfinite(
            design["SBP_mean"].to_numpy(
                dtype=float
            )
        )
    )

    domain_values = design.loc[
        domain,
        "SBP_mean",
    ].to_numpy(dtype=float)

    domain_weights = design.loc[
        domain,
        "WTMEC2YR",
    ].to_numpy(dtype=float)

    survey_n = int(domain.sum())

    survey_median = weighted_median(
        domain_values,
        domain_weights,
    )

    survey_mean, _, _, linearized = (
        survey_mean_taylor(
            design,
            column="SBP_mean",
            domain=domain,
        )
    )

    survey_variance, survey_df = (
        taylor_variance(
            design,
            linearized,
        )
    )

    if (
        not np.isfinite(survey_variance)
        or survey_variance < 0
    ):
        raise ValueError(
            "Invalid survey Taylor variance."
        )

    if survey_df <= 0:
        raise ValueError(
            "Invalid survey degrees of freedom."
        )

    survey_se = float(
        np.sqrt(survey_variance)
    )

    survey_critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=survey_df,
    )

    # Four bootstrap confidence intervals.

    iid_median_result = make_bootstrap_result(
        parameter="Median SBP",
        method="IID Bootstrap Percentile",
        estimate=iid_median,
        bootstrap_estimates=(
            iid_distribution["Median_SBP"]
        ),
        n=n,
        seed=seed,
    )

    survey_median_result = make_bootstrap_result(
        parameter="Median SBP",
        method="Survey Bootstrap Percentile",
        estimate=survey_median,
        bootstrap_estimates=(
            survey_distribution["Median_SBP"]
        ),
        n=survey_n,
        seed=seed,
    )

    iid_mean_result = make_bootstrap_result(
        parameter="Mean SBP",
        method="IID Bootstrap Percentile",
        estimate=iid_mean,
        bootstrap_estimates=(
            iid_distribution["Mean_SBP"]
        ),
        n=n,
        seed=seed,
    )

    survey_mean_result = make_bootstrap_result(
        parameter="Mean SBP",
        method="Survey Bootstrap Percentile",
        estimate=survey_mean,
        bootstrap_estimates=(
            survey_distribution["Mean_SBP"]
        ),
        n=survey_n,
        seed=seed,
    )

    # Standard IID median confidence interval.

    order_statistic_result = (
        median_order_statistic_ci(values)
    )

    iid_median_benchmark = {
        "Parameter": "Median SBP",
        "Method": "IID Order-statistic",
        "Estimate": iid_median,
        "Standard_Error": np.nan,
        "CI_Lower": (
            order_statistic_result["CI_Lower"]
        ),
        "CI_Upper": (
            order_statistic_result["CI_Upper"]
        ),
        "Confidence_Level": CONFIDENCE_LEVEL,
        "Achieved_Confidence_Level": (
            order_statistic_result[
                "Achieved_Confidence_Level"
            ]
        ),
        "Lower_Rank": (
            order_statistic_result["Lower_Rank"]
        ),
        "Upper_Rank": (
            order_statistic_result["Upper_Rank"]
        ),
        "N": n,
        "Unit": "mmHg",
    }

    # Standard IID mean confidence interval.

    iid_mean_benchmark = {
        "Parameter": "Mean SBP",
        "Method": "IID analytical t",
        "Estimate": iid_mean,
        "Standard_Error": iid_se,
        "CI_Lower": (
            iid_mean
            - iid_critical_value * iid_se
        ),
        "CI_Upper": (
            iid_mean
            + iid_critical_value * iid_se
        ),
        "Degrees_of_Freedom": iid_df,
        "Confidence_Level": CONFIDENCE_LEVEL,
        "N": n,
        "Unit": "mmHg",
    }

    # Standard survey mean confidence interval.

    survey_mean_benchmark = {
        "Parameter": "Mean SBP",
        "Method": "Survey Taylor",
        "Estimate": float(survey_mean),
        "Standard_Error": survey_se,
        "CI_Lower": (
            survey_mean
            - survey_critical_value * survey_se
        ),
        "CI_Upper": (
            survey_mean
            + survey_critical_value * survey_se
        ),
        "Degrees_of_Freedom": survey_df,
        "Confidence_Level": CONFIDENCE_LEVEL,
        "N": survey_n,
        "Unit": "mmHg",
    }

    results = [
        iid_median_result,
        iid_median_benchmark,
        survey_median_result,
        iid_mean_result,
        iid_mean_benchmark,
        survey_mean_result,
        survey_mean_benchmark,
    ]

    summary = pd.DataFrame(results)

    summary["CI_Width"] = (
        summary["CI_Upper"]
        - summary["CI_Lower"]
    )

    distributions = {
        "IID": iid_distribution,
        "Survey": survey_distribution,
    }

    return summary, distributions

def print_bootstrap_summary(summary):
    """Display the bootstrap confidence interval results."""

    columns = [
        "Parameter",
        "Method",
        "Estimate",
        "Standard_Error",
        "Bootstrap_Bias",
        "CI_Lower",
        "CI_Upper",
        "CI_Width",
    ]

    print("\nBOOTSTRAP CONFIDENCE INTERVAL SUMMARY")

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
            na_rep="-",
        )
    )
def save_bootstrap_results(summary):
    """Export bootstrap confidence interval results to CSV."""

    output_path = OUTPUT_DIR / "phase3_bootstrap_intervals.csv"

    summary.to_csv(
        output_path,
        index=False,
        float_format="%.15g",
    )

    return output_path

def plot_bootstrap_distributions(summary, distributions):
    """Plot IID and survey bootstrap sampling distributions."""

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(14, 10),
    )

    parameters = [
        ("Mean SBP", "Mean_SBP"),
        ("Median SBP", "Median_SBP"),
    ]

    methods = [
        ("IID", "IID Bootstrap Percentile", "slategray"),
        ("Survey", "Survey Bootstrap Percentile", "steelblue"),
    ]

    for row_index, (parameter, column) in enumerate(parameters):

        for col_index, (key, method, color) in enumerate(methods):

            ax = axes[row_index, col_index]

            values = distributions[key][column]

            result = summary.loc[
                (summary["Parameter"] == parameter)
                & (summary["Method"] == method)
            ].iloc[0]

            ax.hist(
                values,
                bins=35,
                color=color,
                alpha=0.8,
                edgecolor="white",
            )

            ax.axvline(
                result["Estimate"],
                color="firebrick",
                linewidth=2,
                label="Original estimate",
            )

            ax.axvline(
                result["CI_Lower"],
                color="black",
                linestyle="--",
                linewidth=1.5,
                label="95% confidence interval",
            )

            ax.axvline(
                result["CI_Upper"],
                color="black",
                linestyle="--",
                linewidth=1.5,
            )

            ax.set_title(f"{key} Bootstrap - {parameter}")
            ax.set_xlabel("SBP (mmHg)")
            ax.set_ylabel("Frequency")

            ax.grid(
                axis="y",
                alpha=0.2,
            )

            ax.legend(fontsize=9)

    fig.suptitle(
        "Bootstrap Sampling Distributions of Systolic Blood Pressure",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    figure_path = (
        FIGURES_DIR / "phase3_bootstrap_distributions.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path

def plot_bootstrap_comparisons(summary):
    """Compare bootstrap and analytical confidence intervals."""

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 9),
    )

    parameters = [
        "Mean SBP",
        "Median SBP",
    ]

    for ax, parameter in zip(axes, parameters):

        subset = (
            summary.loc[
                summary["Parameter"] == parameter
            ]
            .reset_index(drop=True)
        )

        positions = np.arange(len(subset))

        for position, result in subset.iterrows():

            method = result["Method"]

            color = (
                "steelblue"
                if method.startswith("Survey")
                else "slategray"
            )

            marker = (
                "o"
                if "Bootstrap" in method
                else "D"
            )

            ax.hlines(
                y=position,
                xmin=result["CI_Lower"],
                xmax=result["CI_Upper"],
                color=color,
                linewidth=2,
            )

            ax.scatter(
                result["Estimate"],
                position,
                color=color,
                marker=marker,
                s=65,
                zorder=3,
            )

        ax.set_yticks(positions)
        ax.set_yticklabels(subset["Method"])

        ax.invert_yaxis()

        ax.set_title(
            f"{parameter} - 95% Confidence Intervals"
        )

        ax.set_xlabel("SBP (mmHg)")

        ax.grid(
            axis="x",
            alpha=0.25,
        )

        ax.margins(x=0.12)

    fig.suptitle(
        "Bootstrap and Analytical Confidence Interval Comparison",
        fontsize=16,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.015,
        "Circle: Bootstrap | Diamond: Analytical benchmark",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.96))

    figure_path = (
        FIGURES_DIR / "phase3_bootstrap_comparisons.png"
    )

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return figure_path

def run_bootstrap_analysis(sample):
    """Execute bootstrap inference, reporting, and visualization."""

    create_output_directories()

    print("\n" + "=" * 50)
    print("PHASE 3.7 - BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 50)

    summary, distributions = calculate_bootstrap_intervals(
        sample
    )

    print_bootstrap_summary(summary)

    output_path = save_bootstrap_results(summary)

    distribution_path = plot_bootstrap_distributions(
        summary,
        distributions,
    )

    comparison_path = plot_bootstrap_comparisons(
        summary
    )

    print(f"\nResults saved to: {output_path}")

    print(f"Distribution figure saved to: {distribution_path}")

    print(f"Comparison figure saved to: {comparison_path}")

    print("\nPhase 3.7 analysis completed successfully.")

    return summary