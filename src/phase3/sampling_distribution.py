"""Sampling distributions and standard errors for Phase 3.2."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import (
    OUTPUT_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    N_REPLICATIONS,
    SAMPLE_SIZES,
    create_output_directories,
)


def simulate_sampling_distribution(sbp_values):
    """Simulate sampling distributions under empirical IID sampling."""
    rng = np.random.default_rng(RANDOM_SEED)

    original_mean = np.mean(sbp_values)
    empirical_sd = np.std(sbp_values, ddof=0)

    results = []
    simulated_means = {}

    for n in SAMPLE_SIZES:
        resamples = rng.choice(
            sbp_values,
            size=(N_REPLICATIONS, n),
            replace=True,
        )

        means = resamples.mean(axis=1)
        simulated_means[n] = means

        empirical_se = means.std(ddof=1)
        theoretical_se = empirical_sd / np.sqrt(n)

        relative_difference = (
            (empirical_se - theoretical_se)
            / theoretical_se
        ) * 100

        results.append({
            "Sample_Size": n,
            "Replications": N_REPLICATIONS,
            "Original_Mean": original_mean,
            "Simulation_Mean": means.mean(),
            "Empirical_SE": empirical_se,
            "Theoretical_SE": theoretical_se,
            "Relative_Difference_Percent": relative_difference,
        })

    return pd.DataFrame(results), simulated_means


def plot_distributions(simulated_means, original_mean):
    """Plot sampling distributions using common histogram bins."""
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8),
        sharex=True,
        sharey=True,
    )

    all_means = np.concatenate(list(simulated_means.values()))
    bins = np.linspace(all_means.min(), all_means.max(), 100)

    for ax, n in zip(axes.flat, SAMPLE_SIZES):
        ax.hist(
            simulated_means[n],
            bins=bins,
            density=True,
            color="steelblue",
            edgecolor="white",
            alpha=0.8,
            label="Simulated means",
        )

        ax.axvline(
            original_mean,
            color="darkred",
            linestyle="--",
            linewidth=1.5,
            label="Original sample mean",
        )

        ax.set_title(f"Sample size = {n}")
        ax.set_xlabel("Mean SBP (mmHg)")
        ax.set_ylabel("Probability density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Sampling Distributions of Mean SBP\n"
        f"Empirical IID Resampling: {N_REPLICATIONS:,} Replications",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_sampling_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_standard_error(summary):
    """Compare empirical and theoretical standard errors."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        summary["Sample_Size"],
        summary["Empirical_SE"],
        marker="o",
        linewidth=2,
        label="Empirical SE",
    )

    ax.plot(
        summary["Sample_Size"],
        summary["Theoretical_SE"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Theoretical SE",
    )

    ax.set_xlabel("Sample size")
    ax.set_ylabel("Standard error (mmHg)")
    ax.set_title("Effect of Sample Size on Standard Error")

    ax.set_xscale("log")
    ax.set_xticks(SAMPLE_SIZES)
    ax.set_xticklabels(SAMPLE_SIZES)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "phase3_standard_error.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def print_sampling_summary(summary, sbp_values):
    """Display simulation results and the full-sample IID benchmark."""
    print("\n" + "=" * 50)
    print("PHASE 3.2 - SAMPLING DISTRIBUTION")
    print("=" * 50)

    print("\nSAMPLING DISTRIBUTION SUMMARY")
    print(summary.round(4).to_string(index=False))

    sample_sd = np.std(sbp_values, ddof=1)
    iid_se = sample_sd / np.sqrt(len(sbp_values))

    print("\nFULL SAMPLE IID SE BENCHMARK")
    print(f"Sample size: {len(sbp_values)}")
    print(f"Sample SD: {sample_sd:.4f}")
    print(f"IID standard error: {iid_se:.4f}")

    print(
        "\nNote: IID resampling does not account for "
        "NHANES complex survey design."
    )


def run_sampling_distribution(sample):
    """Run, visualize, and save the sampling distribution analysis."""
    create_output_directories()

    sbp_values = sample["SBP_mean"].to_numpy()

    summary, simulated_means = simulate_sampling_distribution(
        sbp_values
    )

    print_sampling_summary(summary, sbp_values)

    output_file = OUTPUT_DIR / "phase3_sampling_distribution.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    plot_distributions(simulated_means, sbp_values.mean())
    plot_standard_error(summary)

    print(f"\nResults saved to: {output_file}")
    print("\nPhase 3.2 completed successfully.")

    return summary