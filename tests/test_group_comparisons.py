
"""Unit and regression tests for Phase 3.4 group comparisons."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from scipy import stats

from src.phase3.data_preparation import prepare_data

from src.phase3.group_comparisons import (
    welch_mean_difference_ci,
    survey_mean_difference_ci,
    calculate_group_comparisons,
)

from src.phase3.survey_utils import (
    build_survey_frame,
    survey_mean_taylor,
)


COMPARISON_SETTINGS = {
    "value_column": "SBP_mean",
    "group_column": "Age_Group",
    "reference_group": "20-49",
    "comparison_group": "50+",
}

class TestGroupComparisons(unittest.TestCase):
    """Test two-group statistical inference using synthetic data."""

    def setUp(self):
        """Create fresh synthetic datasets before each test."""

        self.sample = pd.DataFrame({
            "Age_Group": [
                "20-49", "20-49", "20-49",
                "50+", "50+", "50+",
            ],
            "SBP_mean": [
                110, 120, 130,
                130, 140, 150,
            ],
        })

        self.design = pd.DataFrame({
            "SBP_mean": [
                110, 130,
                120, 150,
                100, 120,
                110, 140,
            ],
            "Age_Group": [
                "20-49", "50+",
                "20-49", "50+",
                "20-49", "50+",
                "20-49", "50+",
            ],
            "WTMEC2YR": [1.0] * 8,
            "SDMVSTRA": [1, 1, 1, 1, 2, 2, 2, 2],
            "SDMVPSU": [1, 1, 2, 2, 1, 1, 2, 2],
            "In_Analysis": [True] * 8,
        })

    def test_welch_mean_difference(self):
        """Verify the Welch point estimate, SE, and degrees of freedom."""

        result = welch_mean_difference_ci(
            self.sample,
            **COMPARISON_SETTINGS,
        )

        self.assertAlmostEqual(
            result["Estimate"],
            20.0,
            places=10,
        )

        self.assertAlmostEqual(
            result["Standard_Error"],
            np.sqrt(200 / 3),
            places=10,
        )

        self.assertAlmostEqual(
            result["Degrees_of_Freedom"],
            4.0,
            places=10,
        )

        self.assertEqual(result["N_Reference"], 3)
        self.assertEqual(result["N_Comparison"], 3)
        self.assertEqual(result["N"], 6)

    def test_welch_confidence_interval(self):
        """Compare Welch confidence intervals against SciPy."""

        reference = np.array([110, 120, 130])
        comparison = np.array([130, 140, 150])

        scipy_result = stats.ttest_ind(
            comparison,
            reference,
            equal_var=False,
        )

        expected_ci = scipy_result.confidence_interval(
            confidence_level=0.95,
        )

        result = welch_mean_difference_ci(
            self.sample,
            **COMPARISON_SETTINGS,
        )

        self.assertAlmostEqual(
            result["CI_Lower"],
            expected_ci.low,
            places=10,
        )

        self.assertAlmostEqual(
            result["CI_Upper"],
            expected_ci.high,
            places=10,
        )

    def test_welch_insufficient_observations(self):
        """Reject comparisons with fewer than two observations."""

        invalid_sample = self.sample.iloc[[0, 3, 4]].copy()

        with self.assertRaises(ValueError):
            welch_mean_difference_ci(
                invalid_sample,
                **COMPARISON_SETTINGS,
            )

    def test_survey_mean_difference(self):
        """Verify the survey contrast with equal sampling weights."""

        result = survey_mean_difference_ci(
            self.design,
            **COMPARISON_SETTINGS,
        )

        self.assertAlmostEqual(
            result["Estimate"],
            25.0,
            places=10,
        )

        self.assertAlmostEqual(
            result["Standard_Error"],
            np.sqrt(12.5),
            places=10,
        )

        self.assertEqual(
            result["Degrees_of_Freedom"],
            2,
        )

        self.assertAlmostEqual(
            result["CI_Lower"],
            9.7878253885,
            places=8,
        )

        self.assertAlmostEqual(
            result["CI_Upper"],
            40.2121746115,
            places=8,
        )

    def test_survey_unequal_weights(self):
        """Verify that unequal sampling weights affect the contrast."""

        self.design.loc[2, "WTMEC2YR"] = 2.0

        result = survey_mean_difference_ci(
            self.design,
            **COMPARISON_SETTINGS,
        )

        expected_reference_mean = 112.0
        expected_comparison_mean = 135.0

        expected_difference = (
            expected_comparison_mean
            - expected_reference_mean
        )

        self.assertAlmostEqual(
            result["Estimate"],
            expected_difference,
            places=10,
        )

        self.assertGreater(
            result["Standard_Error"],
            0.0,
        )

        self.assertTrue(
            np.isfinite(result["Standard_Error"])
        )

    def test_survey_difference_covariance(self):
        """Verify that the Taylor contrast includes covariance."""

        reference_domain = (
            self.design["Age_Group"].eq("20-49")
        ).to_numpy()

        comparison_domain = (
            self.design["Age_Group"].eq("50+")
        ).to_numpy()

        _, reference_se, _, _ = survey_mean_taylor(
            self.design,
            column="SBP_mean",
            domain=reference_domain,
        )

        _, comparison_se, _, _ = survey_mean_taylor(
            self.design,
            column="SBP_mean",
            domain=comparison_domain,
        )

        independent_variance = (
            reference_se**2 + comparison_se**2
        )

        result = survey_mean_difference_ci(
            self.design,
            **COMPARISON_SETTINGS,
        )

        contrast_variance = result["Standard_Error"]**2

        self.assertAlmostEqual(
            independent_variance,
            62.5,
            places=10,
        )

        self.assertAlmostEqual(
            contrast_variance,
            12.5,
            places=10,
        )

        implied_covariance = (
            independent_variance - contrast_variance
        ) / 2

        self.assertAlmostEqual(
            implied_covariance,
            25.0,
            places=10,
        )

    def test_survey_difference_domain(self):
        """Preserve the survey frame while excluding non-domain records."""

        outside_domain = pd.DataFrame({
            "SBP_mean": [500.0, 600.0],
            "Age_Group": ["20-49", "50+"],
            "WTMEC2YR": [100.0, 100.0],
            "SDMVSTRA": [3, 3],
            "SDMVPSU": [1, 2],
            "In_Analysis": [False, False],
        })

        extended_design = pd.concat(
            [self.design, outside_domain],
            ignore_index=True,
        )

        original_result = survey_mean_difference_ci(
            self.design,
            **COMPARISON_SETTINGS,
        )

        extended_result = survey_mean_difference_ci(
            extended_design,
            **COMPARISON_SETTINGS,
        )

        self.assertAlmostEqual(
            extended_result["Estimate"],
            original_result["Estimate"],
            places=10,
        )

        self.assertAlmostEqual(
            extended_result["Standard_Error"],
            original_result["Standard_Error"],
            places=10,
        )

        self.assertEqual(extended_result["N"], 8)
        self.assertEqual(extended_result["N_Reference"], 4)
        self.assertEqual(extended_result["N_Comparison"], 4)

        self.assertEqual(
            extended_result["Degrees_of_Freedom"],
            3,
        )

class TestGroupComparisonRegression(unittest.TestCase):
    """Verify group comparisons using the actual NHANES dataset."""

    @classmethod
    def setUpClass(cls):
        """Prepare NHANES data once for all regression tests."""

        with redirect_stdout(StringIO()):
            cls.sample = prepare_data()
            cls.design = build_survey_frame(cls.sample)

            cls.summary = calculate_group_comparisons(
                cls.sample,
                cls.design,
            )

        cls.results = cls.summary.set_index("Method")

    def test_group_comparison_results(self):
        """Preserve established NHANES group comparison results."""

        iid = self.results.loc["Unweighted IID Welch"]
        survey = self.results.loc["Survey weighted Taylor"]

        self.assertEqual(len(self.summary), 2)

        expected_results = [
            (iid, {
                "Estimate": 12.665775,
                "Standard_Error": 0.428832,
                "Degrees_of_Freedom": 5552.008732,
                "CI_Lower": 11.825097,
                "CI_Upper": 13.506454,
                "CI_Width": 1.681357,
            }),
            (survey, {
                "Estimate": 12.222917,
                "Standard_Error": 0.466165,
                "Degrees_of_Freedom": 15,
                "CI_Lower": 11.229310,
                "CI_Upper": 13.216525,
                "CI_Width": 1.987215,
            }),
        ]

        for result, expected in expected_results:
            for field, expected_value in expected.items():
                with self.subTest(
                    method=result.name,
                    field=field,
                ):
                    self.assertAlmostEqual(
                        result[field],
                        expected_value,
                        places=5,
                    )

            self.assertEqual(result["N"], 5588)
            self.assertEqual(result["N_Reference"], 2199)
            self.assertEqual(result["N_Comparison"], 3389)

    def test_group_comparison_bounds(self):
        """Verify confidence interval consistency and symmetry."""

        for row in self.summary.itertuples(index=False):
            with self.subTest(method=row.Method):

                self.assertGreater(row.Standard_Error, 0)
                self.assertGreater(row.Degrees_of_Freedom, 0)

                self.assertLess(
                    row.CI_Lower,
                    row.Estimate,
                )

                self.assertGreater(
                    row.CI_Upper,
                    row.Estimate,
                )

                self.assertGreater(
                    row.CI_Lower,
                    0.0,
                )

                self.assertAlmostEqual(
                    row.Confidence_Level,
                    0.95,
                    places=10,
                )

                expected_margin = (
                    row.Critical_Value
                    * row.Standard_Error
                )

                self.assertAlmostEqual(
                    row.Estimate - row.CI_Lower,
                    expected_margin,
                    places=10,
                )

                self.assertAlmostEqual(
                    row.CI_Upper - row.Estimate,
                    expected_margin,
                    places=10,
                )

                self.assertAlmostEqual(
                    row.CI_Width,
                    row.CI_Upper - row.CI_Lower,
                    places=10,
                )


if __name__ == "__main__":
    unittest.main()
