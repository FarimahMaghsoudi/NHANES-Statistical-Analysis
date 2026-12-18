"""Unit and regression tests for Phase 3 bootstrap inference."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.phase3.bootstrap import (
    weighted_median,
    iid_bootstrap,
    survey_bootstrap,
    calculate_bootstrap_intervals,
    save_bootstrap_results,
)

from src.phase3.data_preparation import prepare_data

from src.phase3.survey_utils import build_survey_frame


class TestBootstrap(unittest.TestCase):
    """Unit tests using controlled synthetic data."""

    def setUp(self):
        """Create reusable synthetic bootstrap inputs."""

        self.values = np.array(
            [110, 120, 130, 140, 150],
            dtype=float,
        )

        self.design = pd.DataFrame({
            "SBP_mean": [
                100.0,
                120.0,
                140.0,
                160.0,
            ],
            "WTMEC2YR": [
                1.0,
                2.0,
                3.0,
                4.0,
            ],
            "SDMVSTRA": [
                1,
                1,
                2,
                2,
            ],
            "SDMVPSU": [
                1,
                2,
                1,
                2,
            ],
            "In_Analysis": [
                True,
                True,
                True,
                True,
            ],
        })

    def test_weighted_median_equal_weights(self):
        """Verify the weighted median under equal weights."""

        weights = np.ones(len(self.values))

        result = weighted_median(
            self.values,
            weights,
        )

        self.assertAlmostEqual(
            result,
            130.0,
        )

    def test_weighted_median_unequal_weights(self):
        """Verify the effect of unequal sampling weights."""

        values = [110, 120, 130]

        weights = [1, 1, 8]

        result = weighted_median(
            values,
            weights,
        )

        self.assertAlmostEqual(
            result,
            130.0,
        )

    def test_weighted_median_unsorted_values(self):
        """Ensure that input sorting is handled correctly."""

        values = [150, 110, 130]

        weights = [1, 1, 5]

        result = weighted_median(
            values,
            weights,
        )

        self.assertAlmostEqual(
            result,
            130.0,
        )

    def test_weighted_median_weight_scaling(self):
        """Verify invariance to common weight scaling."""

        weights = np.array(
            [1, 2, 4, 2, 1],
            dtype=float,
        )

        original = weighted_median(
            self.values,
            weights,
        )

        scaled = weighted_median(
            self.values,
            weights * 10,
        )

        self.assertAlmostEqual(
            original,
            scaled,
        )

    def test_iid_bootstrap_output_structure(self):
        """Verify bootstrap output dimensions and columns."""

        result = iid_bootstrap(
            self.values,
            replications=100,
            seed=42,
        )

        self.assertEqual(
            result.shape,
            (100, 2),
        )

        self.assertEqual(
            list(result.columns),
            [
                "Mean_SBP",
                "Median_SBP",
            ],
        )

        self.assertTrue(
            np.isfinite(result.to_numpy()).all()
        )

    def test_iid_bootstrap_reproducibility(self):
        """Verify identical results using the same seed."""

        first = iid_bootstrap(
            self.values,
            replications=100,
            seed=42,
        )

        second = iid_bootstrap(
            self.values,
            replications=100,
            seed=42,
        )

        pd.testing.assert_frame_equal(
            first,
            second,
        )

    def test_iid_bootstrap_constant_values(self):
        """Verify zero sampling variability for constant data."""

        values = np.full(
            20,
            120.0,
        )

        result = iid_bootstrap(
            values,
            replications=100,
            seed=42,
        )

        np.testing.assert_allclose(
            result["Mean_SBP"],
            120.0,
        )

        np.testing.assert_allclose(
            result["Median_SBP"],
            120.0,
        )

        np.testing.assert_allclose(
            result.std(ddof=1),
            0.0,
        )

    def test_iid_bootstrap_estimate_bounds(self):
        """Ensure estimates remain within the observed range."""

        result = iid_bootstrap(
            self.values,
            replications=100,
            seed=42,
        )

        self.assertTrue(
            result.ge(self.values.min()).all().all()
        )

        self.assertTrue(
            result.le(self.values.max()).all().all()
        )

    def test_survey_bootstrap_output_structure(self):
        """Verify survey bootstrap output dimensions."""

        result = survey_bootstrap(
            self.design,
            replications=100,
            seed=42,
        )

        self.assertEqual(
            result.shape,
            (100, 2),
        )

        self.assertEqual(
            list(result.columns),
            [
                "Mean_SBP",
                "Median_SBP",
            ],
        )

        self.assertTrue(
            np.isfinite(result.to_numpy()).all()
        )

    def test_survey_bootstrap_reproducibility(self):
        """Verify survey bootstrap reproducibility."""

        first = survey_bootstrap(
            self.design,
            replications=100,
            seed=42,
        )

        second = survey_bootstrap(
            self.design,
            replications=100,
            seed=42,
        )

        pd.testing.assert_frame_equal(
            first,
            second,
        )

    def test_survey_bootstrap_stratified_psu_selection(self):
        """Verify valid within-stratum PSU selections."""

        result = survey_bootstrap(
            self.design,
            replications=200,
            seed=42,
        )

        expected_means = np.array([
            (100 * 1 + 140 * 3) / (1 + 3),
            (100 * 1 + 160 * 4) / (1 + 4),
            (120 * 2 + 140 * 3) / (2 + 3),
            (120 * 2 + 160 * 4) / (2 + 4),
        ])

        for estimate in result["Mean_SBP"]:

            self.assertTrue(
                np.isclose(
                    estimate,
                    expected_means,
                ).any()
            )

    def test_survey_bootstrap_domain_preservation(self):
        """Ensure non-domain records do not affect estimates."""

        excluded_record = pd.DataFrame({
            "SBP_mean": [9999.0],
            "WTMEC2YR": [10000.0],
            "SDMVSTRA": [1],
            "SDMVPSU": [1],
            "In_Analysis": [False],
        })

        extended_design = pd.concat(
            [
                self.design,
                excluded_record,
            ],
            ignore_index=True,
        )

        original = survey_bootstrap(
            self.design,
            replications=100,
            seed=42,
        )

        extended = survey_bootstrap(
            extended_design,
            replications=100,
            seed=42,
        )

        pd.testing.assert_frame_equal(
            original,
            extended,
        )

    def test_survey_bootstrap_constant_values(self):
        """Verify constant outcomes under survey resampling."""

        design = self.design.copy()

        design["SBP_mean"] = 120.0

        result = survey_bootstrap(
            design,
            replications=100,
            seed=42,
        )

        np.testing.assert_allclose(
            result["Mean_SBP"],
            120.0,
        )

        np.testing.assert_allclose(
            result["Median_SBP"],
            120.0,
        )

    def test_bootstrap_inputs_not_modified(self):
        """Ensure bootstrap functions preserve their inputs."""

        original_values = self.values.copy()

        original_design = self.design.copy(deep=True)

        iid_bootstrap(
            self.values,
            replications=20,
            seed=42,
        )

        survey_bootstrap(
            self.design,
            replications=20,
            seed=42,
        )

        np.testing.assert_array_equal(
            self.values,
            original_values,
        )

        pd.testing.assert_frame_equal(
            self.design,
            original_design,
        )

    def test_weighted_median_mismatched_lengths(self):
        """Reject inconsistent value and weight lengths."""

        values = [110, 120, 130]

        weights = [1, 2]

        with self.assertRaises(ValueError):

            weighted_median(
                values,
                weights,
            )

    def test_weighted_median_negative_weights(self):
        """Reject negative sampling weights."""

        values = [110, 120, 130]

        weights = [1, -2, 3]

        with self.assertRaises(ValueError):

            weighted_median(
                values,
                weights,
            )
    def test_weighted_median_zero_total_weight(self):
        """Reject inputs with zero total sampling weight."""

        values = [110, 120, 130]

        weights = [0, 0, 0]

        with self.assertRaises(ValueError):

            weighted_median(
                values,
                weights,
            )

    def test_iid_bootstrap_invalid_replications(self):
        """Reject nonpositive bootstrap replication counts."""

        for replications in [0, -1]:

            with self.subTest(
                replications=replications
            ):

                with self.assertRaises(ValueError):

                    iid_bootstrap(
                        self.values,
                        replications=replications,
                        seed=42,
                    )

    def test_survey_bootstrap_single_psu_stratum(self):
        """Reject strata with fewer than two PSUs."""

        invalid_design = (
            self.design
            .drop(index=0)
            .reset_index(drop=True)
        )

        with self.assertRaises(ValueError):

            survey_bootstrap(
                invalid_design,
                replications=100,
                seed=42,
            )

class TestBootstrapRegression(unittest.TestCase):
    """Regression tests using the NHANES analytical sample."""

    @classmethod
    def setUpClass(cls):
        """Calculate NHANES bootstrap results once."""

        with redirect_stdout(StringIO()):

            cls.sample = prepare_data()

            cls.design = build_survey_frame(
                cls.sample
            )

            (
                cls.summary,
                cls.distributions,
            ) = calculate_bootstrap_intervals(
                cls.sample,
                cls.design,
            )

    def get_result(self, parameter, method):
        """Retrieve a unique statistical result."""

        subset = self.summary.loc[
            (self.summary["Parameter"] == parameter)
            & (self.summary["Method"] == method)
        ]

        self.assertEqual(
            len(subset),
            1,
        )

        return subset.iloc[0]

    def test_bootstrap_summary_structure(self):
        """Verify all seven statistical results are present."""

        expected_results = {
            ("Mean SBP", "IID Bootstrap Percentile"),
            ("Mean SBP", "IID analytical t"),
            ("Mean SBP", "Survey Bootstrap Percentile"),
            ("Mean SBP", "Survey Taylor"),
            ("Median SBP", "IID Bootstrap Percentile"),
            ("Median SBP", "IID Order-statistic"),
            ("Median SBP", "Survey Bootstrap Percentile"),
        }

        actual_results = set(
            zip(
                self.summary["Parameter"],
                self.summary["Method"],
            )
        )

        self.assertEqual(
            len(self.summary),
            7,
        )

        self.assertEqual(
            actual_results,
            expected_results,
        )

    def test_bootstrap_replication_structure(self):
        """Verify NHANES bootstrap replication counts."""

        self.assertEqual(
            set(self.distributions),
            {"IID", "Survey"},
        )

        for method in ["IID", "Survey"]:

            with self.subTest(method=method):

                result = self.distributions[method]

                self.assertEqual(
                    result.shape,
                    (5000, 2),
                )

                self.assertTrue(
                    np.isfinite(
                        result.to_numpy()
                    ).all()
                )

    def test_bootstrap_point_estimates(self):
        """Preserve established NHANES point estimates."""

        expected = [
            (
                "Mean SBP",
                "IID Bootstrap Percentile",
                122.743438320210,
            ),
            (
                "Mean SBP",
                "Survey Bootstrap Percentile",
                121.021783730472,
            ),
            (
                "Median SBP",
                "IID Bootstrap Percentile",
                120.333333333333,
            ),
            (
                "Median SBP",
                "Survey Bootstrap Percentile",
                119.0,
            ),
        ]

        for parameter, method, estimate in expected:

            with self.subTest(
                parameter=parameter,
                method=method,
            ):

                result = self.get_result(
                    parameter,
                    method,
                )

                self.assertAlmostEqual(
                    result["Estimate"],
                    estimate,
                    places=8,
                )

    def test_bootstrap_standard_errors(self):
        """Preserve established bootstrap standard errors."""

        expected = [
            (
                "Mean SBP",
                "IID Bootstrap Percentile",
                0.238260140060503,
            ),
            (
                "Mean SBP",
                "Survey Bootstrap Percentile",
                0.354307092403943,
            ),
            (
                "Median SBP",
                "IID Bootstrap Percentile",
                0.286221751872418,
            ),
            (
                "Median SBP",
                "Survey Bootstrap Percentile",
                0.315256568539765,
            ),
        ]

        for parameter, method, standard_error in expected:

            with self.subTest(
                parameter=parameter,
                method=method,
            ):

                result = self.get_result(
                    parameter,
                    method,
                )

                self.assertAlmostEqual(
                    result["Standard_Error"],
                    standard_error,
                    places=8,
                )

    def test_bootstrap_confidence_intervals(self):
        """Preserve all seven established confidence intervals."""

        expected = [
            (
                "Mean SBP",
                "IID Bootstrap Percentile",
                122.288942078263,
                123.205955470055,
            ),
            (
                "Mean SBP",
                "IID analytical t",
                122.273032537016,
                123.213844103404,
            ),
            (
                "Mean SBP",
                "Survey Bootstrap Percentile",
                120.364976328564,
                121.743856931700,
            ),
            (
                "Mean SBP",
                "Survey Taylor",
                120.273264713118,
                121.770302747825,
            ),
            (
                "Median SBP",
                "IID Bootstrap Percentile",
                119.666666666667,
                120.666666666667,
            ),
            (
                "Median SBP",
                "IID Order-statistic",
                119.666666666667,
                120.666666666667,
            ),
            (
                "Median SBP",
                "Survey Bootstrap Percentile",
                118.333333333333,
                119.666666666667,
            ),
        ]

        for parameter, method, lower, upper in expected:

            with self.subTest(
                parameter=parameter,
                method=method,
            ):

                result = self.get_result(
                    parameter,
                    method,
                )

                self.assertAlmostEqual(
                    result["CI_Lower"],
                    lower,
                    places=8,
                )

                self.assertAlmostEqual(
                    result["CI_Upper"],
                    upper,
                    places=8,
                )

    def test_confidence_interval_widths(self):
        """Verify consistency of confidence interval widths."""

        expected_widths = (
            self.summary["CI_Upper"]
            - self.summary["CI_Lower"]
        )

        np.testing.assert_allclose(
            self.summary["CI_Width"],
            expected_widths,
            rtol=1e-10,
            atol=1e-10,
        )

        self.assertTrue(
            self.summary["CI_Width"].ge(0).all()
        )

    def test_bootstrap_bias_consistency(self):
        """Verify bootstrap bias calculations."""

        subset = self.summary.loc[
            self.summary["Method"].str.contains(
                "Bootstrap"
            )
        ]

        expected_bias = (
            subset["Bootstrap_Mean"]
            - subset["Estimate"]
        )

        np.testing.assert_allclose(
            subset["Bootstrap_Bias"],
            expected_bias,
            rtol=1e-10,
            atol=1e-10,
        )

    def test_order_statistic_confidence_interval(self):
        """Preserve median order-statistic interval metadata."""

        result = self.get_result(
            "Median SBP",
            "IID Order-statistic",
        )

        self.assertEqual(
            result["Lower_Rank"],
            2721,
        )

        self.assertEqual(
            result["Upper_Rank"],
            2868,
        )

        self.assertAlmostEqual(
            result["Achieved_Confidence_Level"],
            0.95076630586563,
            places=10,
        )

        self.assertGreaterEqual(
            result["Achieved_Confidence_Level"],
            result["Confidence_Level"],
        )

    def test_bootstrap_configuration_metadata(self):
        """Verify sample size and bootstrap configuration."""

        self.assertTrue(
            self.summary["N"].eq(5588).all()
        )

        np.testing.assert_allclose(
            self.summary["Confidence_Level"],
            0.95,
        )

        subset = self.summary.loc[
            self.summary["Method"].str.contains(
                "Bootstrap"
            )
        ]

        self.assertTrue(
            subset["Replications"].eq(5000).all()
        )

        self.assertTrue(
            subset["Seed"].eq(42).all()
        )

    def test_analytical_benchmark_degrees_of_freedom(self):
        """Preserve analytical degrees of freedom."""

        iid = self.get_result(
            "Mean SBP",
            "IID analytical t",
        )

        survey = self.get_result(
            "Mean SBP",
            "Survey Taylor",
        )

        self.assertEqual(
            iid["Degrees_of_Freedom"],
            5587,
        )

        self.assertEqual(
            survey["Degrees_of_Freedom"],
            15,
        )

    def test_bootstrap_csv_precision(self):
        """Verify CSV export precision and missing values."""

        with TemporaryDirectory() as temporary_directory:

            output_directory = Path(
                temporary_directory
            )

            with patch(
                "src.phase3.bootstrap.OUTPUT_DIR",
                output_directory,
            ):

                output_path = save_bootstrap_results(
                    self.summary
                )

            self.assertTrue(
                output_path.is_file()
            )

            exported = pd.read_csv(
                output_path,
                float_precision="round_trip",
            )

        self.assertEqual(
            len(exported),
            len(self.summary),
        )

        self.assertEqual(
            list(exported.columns),
            list(self.summary.columns),
        )

        numeric_columns = [
            "Estimate",
            "Standard_Error",
            "Bootstrap_Mean",
            "Bootstrap_Bias",
            "CI_Lower",
            "CI_Upper",
            "CI_Width",
            "Confidence_Level",
            "Achieved_Confidence_Level",
        ]

        for column in numeric_columns:

            with self.subTest(column=column):

                np.testing.assert_allclose(
                    exported[column],
                    self.summary[column],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )

        for column in ["Parameter", "Method"]:

            with self.subTest(column=column):

                self.assertEqual(
                    exported[column].tolist(),
                    self.summary[column].tolist(),
                )

if __name__ == "__main__":
    unittest.main()