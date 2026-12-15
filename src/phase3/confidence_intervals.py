"""Confidence interval estimation for Phase 3.3."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

from .config import (
    ALPHA,
    CONFIDENCE_LEVEL,
    OUTPUT_DIR,
    FIGURES_DIR,
    EXPECTED_DESIGN_DF,
    create_output_directories,
)

from .survey_utils import (
    build_survey_frame,
    print_survey_summary,
    survey_mean_taylor,
)


def make_ci_result(
    parameter,
    method,
    estimate,
    standard_error,
    degrees_of_freedom,
    critical_value,
    unit,
    n,
):
    """Construct a standardized symmetric confidence interval."""
    margin = critical_value * standard_error

    return {
        "Parameter": parameter,
        "Method": method,
        "Estimate": estimate,
        "Standard_Error": standard_error,
        "Degrees_of_Freedom": degrees_of_freedom,
        "Critical_Value": critical_value,
        "CI_Lower": estimate - margin,
        "CI_Upper": estimate + margin,
        "Confidence_Level": CONFIDENCE_LEVEL,
        "Unit": unit,
        "N": n,
    }


def iid_mean_ci(sample):
    """Calculate an unweighted IID t confidence interval."""
    n = len(sample)

    estimate = sample["SBP_mean"].mean()
    sd = sample["SBP_mean"].std(ddof=1)

    se = sd / np.sqrt(n)
    df = n - 1

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=df,
    )

    return make_ci_result(
        parameter="Mean SBP",
        method="Unweighted IID t",
        estimate=estimate,
        standard_error=se,
        degrees_of_freedom=df,
        critical_value=critical_value,
        unit="mmHg",
        n=n,
    )


def iid_proportion_ci(sample):
    """Calculate an unweighted IID Wald confidence interval."""
    n = len(sample)

    estimate = sample["High_SBP"].mean()

    se = np.sqrt(
        estimate * (1 - estimate) / n
    )

    critical_value = stats.norm.ppf(
        1 - ALPHA / 2
    )

    return make_ci_result(
        parameter="Proportion with SBP >= 130",
        method="Unweighted IID Wald",
        estimate=estimate,
        standard_error=se,
        degrees_of_freedom=np.nan,
        critical_value=critical_value,
        unit="Proportion",
        n=n,
    )


def survey_ci(design, column, parameter, method, unit):
    """Calculate a survey-weighted Taylor confidence interval."""
    estimate, se, df, _ = survey_mean_taylor(
        design,
        column,
    )

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=df,
    )

    return make_ci_result(
        parameter=parameter,
        method=method,
        estimate=estimate,
        standard_error=se,
        degrees_of_freedom=df,
        critical_value=critical_value,
        unit=unit,
        n=int(design["In_Analysis"].sum()),
    )


def calculate_confidence_intervals(sample, design):
    """Calculate all four Phase 3.3 confidence intervals."""
    design = design.copy()

    design["High_SBP_numeric"] = (
        design["High_SBP"].astype(float)
    )

    results = [
        iid_mean_ci(sample),
        iid_proportion_ci(sample),

        survey_ci(
            design,
            column="SBP_mean",
            parameter="Mean SBP",
            method="Survey weighted Taylor",
            unit="mmHg",
        ),

        survey_ci(
            design,
            column="High_SBP_numeric",
            parameter="Proportion with SBP >= 130",
            method="Survey weighted Taylor Wald",
            unit="Proportion",
        ),
    ]

    summary = pd.DataFrame(results)

    summary["CI_Width"] = (
        summary["CI_Upper"] - summary["CI_Lower"]
    )

    return summary


def validate_confidence_intervals(summary, point_estimates):
    """Check confidence intervals against known point estimates."""
    mean_survey = summary.iloc[2]
    prop_survey = summary.iloc[3]

    assert np.isclose(
        mean_survey["Estimate"],
        point_estimates["mean_sbp_weighted"],
    )

    assert np.isclose(
        prop_survey["Estimate"],
        point_estimates["p_high_weighted"],
    )

    assert (
        mean_survey["Degrees_of_Freedom"]
        == EXPECTED_DESIGN_DF
    )

    assert (
        prop_survey["Degrees_of_Freedom"]
        == EXPECTED_DESIGN_DF
    )

    assert (
        mean_survey["CI_Lower"]
        < mean_survey["Estimate"]
        < mean_survey["CI_Upper"]
    )

    assert (
        0
        <= prop_survey["CI_Lower"]
        <= prop_survey["Estimate"]
        <= prop_survey["CI_Upper"]
        <= 1
    )

    print("\nAll confidence interval checks passed.")


def plot_confidence_intervals(summary):
    """Compare IID and survey-weighted confidence intervals."""
    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.5),
    )

    parameters = [
        "Mean SBP",
        "Proportion with SBP >= 130",
    ]

    for ax, parameter in zip(axes, parameters):
        subset = summary.loc[
            summary["Parameter"] == parameter
        ].reset_index(drop=True)

        scale = 1 if parameter == "Mean SBP" else 100

        estimates = subset["Estimate"].to_numpy() * scale

        lower_errors = (
            subset["Estimate"] - subset["CI_Lower"]
        ).to_numpy() * scale

        upper_errors = (
            subset["CI_Upper"] - subset["Estimate"]
        ).to_numpy() * scale

        for i, color in enumerate(["gray", "steelblue"]):
            ax.errorbar(
                estimates[i],
                i,
                xerr=[
                    [lower_errors[i]],
                    [upper_errors[i]],
                ],
                fmt="o",
                color=color,
                capsize=6,
                markersize=7,
                linewidth=2,
            )

        ax.set_yticks([0, 1])

        ax.set_yticklabels([
            "Unweighted IID",
            "Survey weighted",
        ])

        ax.invert_yaxis()

        if parameter == "Mean SBP":
            ax.set_title("Mean Systolic Blood Pressure")
            ax.set_xlabel("Mean SBP (mmHg)")
        else:
            ax.set_title("Proportion with SBP >= 130")
            ax.set_xlabel("Percentage (%)")

        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"Comparison of {CONFIDENCE_LEVEL:.0%} Confidence Intervals",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_confidence_intervals.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def run_confidence_intervals(sample, point_estimates):
    """Run, validate, visualize, and save Phase 3.3 results."""
    create_output_directories()

    print("\n" + "=" * 50)
    print("PHASE 3.3 - CONFIDENCE INTERVALS")
    print("=" * 50)

    design = build_survey_frame(sample)
    print_survey_summary(design)

    summary = calculate_confidence_intervals(
        sample,
        design,
    )

    validate_confidence_intervals(
        summary,
        point_estimates,
    )

    output_file = (
        OUTPUT_DIR / "phase3_confidence_intervals.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    plot_confidence_intervals(summary)

    print("\nCONFIDENCE INTERVAL SUMMARY")
    print(summary.round(6).to_string(index=False))

    print(f"\nResults saved to: {output_file}")
    print("\nPhase 3.3 completed successfully.")

    return summary