
"""Bootstrap estimation for Phase 3 statistical inference."""

import numpy as np
import pandas as pd

from .config import (
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_SEED,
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
