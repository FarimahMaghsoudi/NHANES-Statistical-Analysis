
"""Hypothesis testing for Phase 3 statistical inference."""

import numpy as np
import pandas as pd

from scipy import stats

from .config import (
    ALPHA,
    MIN_AGE,
    AGE_THRESHOLD,
)

from .group_comparisons import (
    welch_mean_difference_ci,
    survey_mean_difference_ci,
)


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

    return summary
