
"""Two-group statistical comparisons for Phase 3.4."""

import numpy as np

from scipy import stats

from .config import ALPHA
from .confidence_intervals import make_ci_result
from .survey_utils import (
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

