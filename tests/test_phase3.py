"""Unit and regression tests for Phase 3 statistical inference."""

import unittest

import numpy as np
import pandas as pd

from src.phase3.config import CONFIDENCE_LEVEL

from src.phase3.data_preparation import prepare_data

from src.phase3.point_estimation import (
    weighted_mean,
    calculate_point_estimates,
)

from src.phase3.sampling_distribution import (
    simulate_sampling_distribution,
)

from src.phase3.survey_utils import (
    build_survey_frame,
    taylor_variance,
    survey_mean_taylor,
)

from src.phase3.confidence_intervals import (
    make_ci_result,
    calculate_confidence_intervals,
)


class TestStatisticalFunctions(unittest.TestCase):
    """Test statistical functions using small synthetic datasets."""

    def test_weighted_mean(self):
        data = pd.DataFrame({
            "Value": [10, 20, 30],
            "WTMEC2YR": [1, 2, 3],
        })

        expected = 140 / 6

        self.assertAlmostEqual(
            weighted_mean(data, "Value"),
            expected,
            places=10,
        )

    def test_equal_weights(self):
        data = pd.DataFrame({
            "Value": [10, 20, 30],
            "WTMEC2YR": [1, 1, 1],
        })

        self.assertAlmostEqual(
            weighted_mean(data, "Value"),
            20.0,
        )

    def test_confidence_interval(self):
        result = make_ci_result(
            parameter="Test mean",
            method="Test",
            estimate=100,
            standard_error=2,
            degrees_of_freedom=30,
            critical_value=1.96,
            unit="Test unit",
            n=31,
        )

        self.assertAlmostEqual(result["CI_Lower"], 96.08)
        self.assertAlmostEqual(result["CI_Upper"], 103.92)

        self.assertAlmostEqual(
            result["Confidence_Level"],
            CONFIDENCE_LEVEL,
        )

    def test_taylor_variance(self):
        design = pd.DataFrame({
            "SDMVSTRA": [1, 1, 2, 2],
            "SDMVPSU": [1, 2, 1, 2],
        })

        linearized = np.array([1.0, 3.0, 2.0, 6.0])

        variance, df = taylor_variance(
            design,
            linearized,
        )

        self.assertAlmostEqual(variance, 20.0)
        self.assertEqual(df, 2)

    def test_zero_taylor_variance(self):
        design = pd.DataFrame({
            "SDMVSTRA": [1, 1, 2, 2],
            "SDMVPSU": [1, 2, 1, 2],
        })

        variance, df = taylor_variance(
            design,
            np.zeros(4),
        )

        self.assertAlmostEqual(variance, 0.0)
        self.assertEqual(df, 2)

    def test_survey_mean(self):
        design = pd.DataFrame({
            "SDMVSTRA": [1, 1, 2, 2],
            "SDMVPSU": [1, 2, 1, 2],
            "WTMEC2YR": [1, 1, 1, 1],
            "In_Analysis": [True, True, True, True],
            "Value": [10.0, 20.0, 30.0, 40.0],
        })

        estimate, se, df, linearized = survey_mean_taylor(
            design,
            "Value",
        )

        self.assertAlmostEqual(estimate, 25.0)
        self.assertAlmostEqual(se, np.sqrt(12.5))
        self.assertEqual(df, 2)
        self.assertEqual(len(linearized), 4)
        self.assertAlmostEqual(linearized.sum(), 0.0)

    def test_survey_domain(self):
        design = pd.DataFrame({
            "SDMVSTRA": [1, 1, 2, 2],
            "SDMVPSU": [1, 2, 1, 2],
            "WTMEC2YR": [1, 1, 1, 1],
            "In_Analysis": [True, True, True, True],
            "Value": [10.0, 20.0, 30.0, 40.0],
        })

        domain = np.array([True, False, True, False])

        estimate, se, df, linearized = survey_mean_taylor(
            design,
            "Value",
            domain=domain,
        )

        self.assertAlmostEqual(estimate, 20.0)
        self.assertAlmostEqual(se, np.sqrt(50.0))
        self.assertEqual(df, 0)

        self.assertAlmostEqual(linearized[1], 0.0)
        self.assertAlmostEqual(linearized[3], 0.0)


class TestNHANESRegression(unittest.TestCase):
    """Verify previously established NHANES analysis results."""

    @classmethod
    def setUpClass(cls):
        cls.sample = prepare_data(verbose=False)

        cls.estimates = calculate_point_estimates(
            cls.sample
        )

        cls.design = build_survey_frame(
            cls.sample
        )

        cls.ci_summary = calculate_confidence_intervals(
            cls.sample,
            cls.design,
        )

    def test_sample_size(self):
        self.assertEqual(len(self.sample), 5588)

    def test_sample_integrity(self):
        self.assertTrue(self.sample["SEQN"].is_unique)

        self.assertTrue(
            self.sample["WTMEC2YR"].gt(0).all()
        )

    def test_high_sbp_count(self):
        self.assertEqual(
            int(self.sample["High_SBP"].sum()),
            1634,
        )

    def test_point_estimates(self):
        expected = {
            "mean_sbp_unweighted": 122.743438,
            "mean_sbp_weighted": 121.021784,
            "p_high_unweighted": 0.292412,
            "p_high_weighted": 0.248824,
            "age_difference_unweighted": 12.665775,
            "age_difference_weighted": 12.222917,
        }

        for key, value in expected.items():
            with self.subTest(parameter=key):
                self.assertAlmostEqual(
                    self.estimates[key],
                    value,
                    places=5,
                )

    def test_survey_frame(self):
        self.assertEqual(len(self.design), 11933)

        self.assertEqual(
            int(self.design["In_Analysis"].sum()),
            5588,
        )

        self.assertEqual(
            self.design["SDMVSTRA"].nunique(),
            15,
        )

        n_psus = self.design[
            ["SDMVSTRA", "SDMVPSU"]
        ].drop_duplicates().shape[0]

        self.assertEqual(n_psus, 30)

    def test_sampling_distribution(self):
        summary, _ = simulate_sampling_distribution(
            self.sample["SBP_mean"].to_numpy()
        )

        expected_se = [
            5.5417,
            3.2678,
            1.7956,
            0.8066,
        ]

        np.testing.assert_allclose(
            summary["Empirical_SE"].to_numpy(),
            expected_se,
            rtol=0,
            atol=0.00005,
        )

    def test_confidence_interval_results(self):
        expected = [
            [122.743438, 0.239955, 122.273033, 123.213844],
            [0.292412, 0.006085, 0.280486, 0.304339],
            [121.021784, 0.351178, 120.273265, 121.770303],
            [0.248824, 0.008805, 0.230057, 0.267592],
        ]

        actual = self.ci_summary[
            [
                "Estimate",
                "Standard_Error",
                "CI_Lower",
                "CI_Upper",
            ]
        ].to_numpy()

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0,
            atol=0.000001,
        )

    def test_confidence_interval_bounds(self):
        summary = self.ci_summary

        self.assertTrue(
            (summary["CI_Lower"] <= summary["Estimate"]).all()
        )

        self.assertTrue(
            (summary["Estimate"] <= summary["CI_Upper"]).all()
        )

    def test_survey_degrees_of_freedom(self):
        survey_results = self.ci_summary.iloc[2:]

        self.assertTrue(
            (survey_results["Degrees_of_Freedom"] == 15).all()
        )


if __name__ == "__main__":
    unittest.main()