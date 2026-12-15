"""Main execution pipeline for Phase 3 statistical inference."""

from phase3.config import create_output_directories
from phase3.data_preparation import prepare_data
from phase3.point_estimation import run_point_estimation
from phase3.sampling_distribution import run_sampling_distribution
from phase3.confidence_intervals import run_confidence_intervals


def main():
    """Execute the Phase 3 statistical inference workflow."""
    create_output_directories()

    # Phase 3.0 - Analytical sample preparation
    sample = prepare_data()

    # Phase 3.1 - Parameters and point estimators
    point_estimates = run_point_estimation(sample)

    # Phase 3.2 - Sampling distribution and standard error
    run_sampling_distribution(sample)

    # Phase 3.3 - Confidence intervals
    run_confidence_intervals(sample, point_estimates)


if __name__ == "__main__":
    main()