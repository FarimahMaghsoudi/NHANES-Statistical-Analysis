"""Main execution pipeline for Phase 3 statistical inference."""

from phase3.config import create_output_directories
from phase3.data_preparation import prepare_data
from phase3.point_estimation import run_point_estimation
from phase3.sampling_distribution import run_sampling_distribution
from phase3.confidence_intervals import run_confidence_intervals
from phase3.group_comparisons import run_group_comparisons
from phase3.hypothesis_testing import run_hypothesis_tests
from phase3.bootstrap import run_bootstrap_analysis
from phase3.anova import run_anova
from phase3.effect_size import run_effect_size_analysis


def main():
    """Execute the Phase 3 statistical inference workflow."""

    create_output_directories()

    sample = prepare_data()

    point_estimates = run_point_estimation(sample)

    run_sampling_distribution(sample)

    run_confidence_intervals(sample, point_estimates)

    run_group_comparisons(sample)

    hypothesis_results = run_hypothesis_tests(sample)

    run_bootstrap_analysis(sample)

    anova_tables = run_anova(sample)

    run_effect_size_analysis(
        sample,
        hypothesis_results,
        anova_tables,
    )


if __name__ == "__main__":
    main()