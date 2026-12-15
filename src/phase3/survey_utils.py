"""Shared statistical utilities for complex NHANES survey analysis."""

import numpy as np
import pandas as pd

from .config import (
    DATA_DIR,
    WEIGHT_COLUMN,
    STRATA_COLUMN,
    PSU_COLUMN,
)


def build_survey_frame(sample):
    """Reconstruct the full survey design and attach analytical outcomes."""
    demo_paths = list(DATA_DIR.rglob("DEMO_L.xpt"))

    assert len(demo_paths) == 1, (
        "Expected exactly one DEMO_L.xpt file."
    )

    survey_frame = pd.read_sas(
        demo_paths[0],
        format="xport",
    )

    survey_frame = survey_frame[
        ["SEQN", WEIGHT_COLUMN, STRATA_COLUMN, PSU_COLUMN]
    ].copy()

    # Retain examined participants with valid survey weights.
    survey_frame = survey_frame.loc[
        survey_frame[WEIGHT_COLUMN] > 0
    ].copy()

    survey_frame = survey_frame.dropna(
        subset=[STRATA_COLUMN, PSU_COLUMN]
    )

    assert survey_frame["SEQN"].is_unique

    assert sample["SEQN"].isin(
        survey_frame["SEQN"]
    ).all()

    # Attach analytical variables while preserving the full design.
    outcome_columns = [
        "SEQN",
        "SBP_mean",
        "High_SBP",
        "Age_Group",
        "RIDAGEYR",
        "BMXBMI",
        "Smoking_Status",
        "Diabetes_Status",
    ]

    survey_frame = survey_frame.merge(
        sample[outcome_columns],
        on="SEQN",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    survey_frame["In_Analysis"] = (
        survey_frame["_merge"] == "both"
    )

    assert survey_frame["In_Analysis"].sum() == len(sample)

    return survey_frame


def print_survey_summary(design):
    """Display the full survey design structure."""
    n_analysis = design["In_Analysis"].sum()
    n_outside = (~design["In_Analysis"]).sum()

    print("\nFULL SURVEY DESIGN FRAME")
    print(f"Survey records: {len(design)}")
    print(f"Analytical records: {n_analysis}")
    print(f"Records outside analysis: {n_outside}")


def taylor_variance(design, linearized):
    """Estimate variance using stratified PSU-level linearization."""
    work = design[[STRATA_COLUMN, PSU_COLUMN]].copy()

    work["Linearized"] = np.asarray(
        linearized,
        dtype=float,
    )

    # Aggregate linearized contributions within each PSU.
    psu_totals = (
        work
        .groupby([STRATA_COLUMN, PSU_COLUMN])["Linearized"]
        .sum()
        .reset_index()
    )

    variance = 0.0

    # Calculate the variance contribution of each stratum.
    for _, stratum in psu_totals.groupby(STRATA_COLUMN):
        z = stratum["Linearized"].to_numpy()
        m = len(z)

        if m < 2:
            raise ValueError("Singleton PSU stratum detected.")

        variance += (
            m / (m - 1)
        ) * np.sum((z - z.mean()) ** 2)

    n_strata = psu_totals[STRATA_COLUMN].nunique()
    n_psus = len(psu_totals)

    design_df = n_psus - n_strata

    return variance, design_df


def survey_mean_taylor(design, column, domain=None):
    """Estimate a survey-weighted mean and its Taylor standard error."""
    eligible = design["In_Analysis"].to_numpy(
        dtype=bool
    ).copy()

    if domain is not None:
        eligible &= np.asarray(domain, dtype=bool)

    weights = design[WEIGHT_COLUMN].to_numpy(dtype=float)
    values = design[column].to_numpy(dtype=float)

    eligible &= np.isfinite(values)

    weight_sum = weights[eligible].sum()

    if weight_sum <= 0:
        raise ValueError("No positive domain weight.")

    estimate = (
        np.sum(weights[eligible] * values[eligible])
        / weight_sum
    )

    # Records outside the analytical domain contribute zero.
    linearized = np.zeros(len(design))

    linearized[eligible] = (
        weights[eligible]
        * (values[eligible] - estimate)
        / weight_sum
    )

    variance, _ = taylor_variance(
        design,
        linearized,
    )

    domain_design = design.loc[
        eligible,
        [STRATA_COLUMN, PSU_COLUMN],
    ].drop_duplicates()

    domain_df = (
        len(domain_design)
        - domain_design[STRATA_COLUMN].nunique()
    )

    return (
        estimate,
        np.sqrt(variance),
        domain_df,
        linearized,
    )