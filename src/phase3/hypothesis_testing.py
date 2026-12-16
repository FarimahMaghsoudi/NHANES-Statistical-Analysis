
"""Hypothesis testing for Phase 3 statistical inference."""

import numpy as np

from scipy import stats

from .config import ALPHA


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
