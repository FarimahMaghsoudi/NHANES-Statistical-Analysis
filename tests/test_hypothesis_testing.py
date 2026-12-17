
"""Unit and regression tests for Phase 3.5 hypothesis testing."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.phase3.data_preparation import prepare_data

from src.phase3.survey_utils import build_survey_frame

from src.phase3.hypothesis_testing import (
    make_hypothesis_test_result,
    calculate_hypothesis_tests,
    run_hypothesis_tests,
)


class TestHypothesisTesting(unittest.TestCase):
    """Test hypothesis testing with synthetic statistical results."""

    def setUp(self):
        """Create a fresh confidence interval result for each test."""

        self.ci_result = {
            "Estimate": 5.0,
            "Standard_Error": 2.0,
            "Degrees_of_Freedom": 15,
        }

    def test_significant_result(self):
        """Verify rejection of a false null hypothesis."""

        result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Synthetic significant test",
        )

        self.assertAlmostEqual(
            result["Test_Statistic"],
            2.5,
            places=10,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            0.024505803246513826,
            places=12,
        )

        self.assertEqual(result["Alpha"], 0.05)
        self.assertEqual(result["Alternative"], "Two-sided")

        self.assertTrue(result["Reject_H0"])

        self.assertEqual(
            result["Decision"],
            "Reject H0",
        )

    def test_non_significant_result(self):
        """Verify failure to reject the null hypothesis."""

        self.ci_result["Estimate"] = 2.0

        result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Synthetic non-significant test",
        )

        self.assertAlmostEqual(
            result["Test_Statistic"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            0.3331701359154764,
            places=12,
        )

        self.assertFalse(result["Reject_H0"])

        self.assertEqual(
            result["Decision"],
            "Fail to reject H0",
        )

    def test_zero_difference(self):
        """Verify that a zero test statistic produces p = 1."""

        self.ci_result["Estimate"] = 0.0

        result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Zero difference test",
        )

        self.assertAlmostEqual(
            result["Test_Statistic"],
            0.0,
            places=10,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            1.0,
            places=10,
        )

        self.assertFalse(result["Reject_H0"])

    def test_negative_difference(self):
        """Verify symmetry of the two-sided hypothesis test."""

        positive_result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Positive difference",
        )

        self.ci_result["Estimate"] = -5.0

        negative_result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Negative difference",
        )

        self.assertAlmostEqual(
            negative_result["Test_Statistic"],
            -positive_result["Test_Statistic"],
            places=10,
        )

        self.assertAlmostEqual(
            negative_result["P_Value"],
            positive_result["P_Value"],
            places=12,
        )

        self.assertEqual(
            negative_result["Decision"],
            positive_result["Decision"],
        )

    def test_nonzero_null_value(self):
        """Verify testing against a nonzero null value."""

        result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Nonzero null value",
            null_value=3.0,
        )

        self.assertAlmostEqual(
            result["Test_Statistic"],
            1.0,
            places=10,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            0.3331701359154764,
            places=12,
        )

        self.assertEqual(result["Null_Value"], 3.0)

        self.assertFalse(result["Reject_H0"])

    def test_invalid_standard_error(self):
        """Reject invalid standard errors."""

        for invalid_se in [0.0, -1.0, np.nan, np.inf]:

            with self.subTest(standard_error=invalid_se):

                self.ci_result["Standard_Error"] = invalid_se

                with self.assertRaises(ValueError):

                    make_hypothesis_test_result(
                        self.ci_result,
                        hypothesis="Invalid standard error",
                    )

    def test_invalid_degrees_of_freedom(self):
        """Reject invalid degrees of freedom."""

        for invalid_df in [0.0, -1.0, np.nan, np.inf]:

            with self.subTest(degrees_of_freedom=invalid_df):

                self.ci_result[
                    "Degrees_of_Freedom"
                ] = invalid_df

                with self.assertRaises(ValueError):

                    make_hypothesis_test_result(
                        self.ci_result,
                        hypothesis="Invalid degrees of freedom",
                    )

    def test_nonfinite_inputs(self):
        """Reject nonfinite estimates and null values."""

        for invalid_value in [np.nan, np.inf, -np.inf]:

            with self.subTest(estimate=invalid_value):

                invalid_result = self.ci_result.copy()

                invalid_result["Estimate"] = invalid_value

                with self.assertRaises(ValueError):

                    make_hypothesis_test_result(
                        invalid_result,
                        hypothesis="Invalid estimate",
                    )

            with self.subTest(null_value=invalid_value):

                with self.assertRaises(ValueError):

                    make_hypothesis_test_result(
                        self.ci_result,
                        hypothesis="Invalid null value",
                        null_value=invalid_value,
                    )

    def test_input_not_modified(self):
        """Ensure that the original CI result remains unchanged."""

        original_result = self.ci_result.copy()

        result = make_hypothesis_test_result(
            self.ci_result,
            hypothesis="Input immutability test",
        )

        self.assertEqual(
            self.ci_result,
            original_result,
        )

        self.assertIsNot(
            result,
            self.ci_result,
        )

        self.assertNotIn(
            "P_Value",
            self.ci_result,
        )

        self.assertNotIn(
            "Decision",
            self.ci_result,
        )

        self.assertIn("P_Value", result)
        self.assertIn("Decision", result)


class TestHypothesisTestingRegression(unittest.TestCase):
    """Verify hypothesis testing using actual NHANES data."""

    @classmethod
    def setUpClass(cls):
        """Prepare NHANES data once for all regression tests."""

        with redirect_stdout(StringIO()):

            cls.sample = prepare_data()

            cls.design = build_survey_frame(cls.sample)

            cls.summary = calculate_hypothesis_tests(
                cls.sample,
                cls.design,
            )

        cls.results = cls.summary.set_index(
            ["Group_Variable", "Test_Method"]
        )

    def test_hypothesis_test_results(self):
        """Preserve the four established NHANES test results."""

        self.assertEqual(len(self.summary), 4)

        self.assertEqual(
            self.summary["Hypothesis"].nunique(),
            2,
        )

        self.assertTrue(self.results.index.is_unique)

        expected_results = [
            (
                "Age_Group",
                "Welch t-test",
                {
                    "Estimate": 12.665775366746,
                    "Standard_Error": 0.42883204622728,
                    "Degrees_of_Freedom": 5552.00873242448,
                    "Test_Statistic": 29.5355150767654,
                    "P_Value": 3.32071605808621e-178,
                    "CI_Lower": 11.8250967294039,
                    "CI_Upper": 13.506454004088,
                    "N_Reference": 2199,
                    "N_Comparison": 3389,
                },
            ),
            (
                "Age_Group",
                "Survey weighted Wald t-test",
                {
                    "Estimate": 12.2229171026033,
                    "Standard_Error": 0.466165167082036,
                    "Degrees_of_Freedom": 15,
                    "Test_Statistic": 26.2201424853615,
                    "P_Value": 6.04851346436209e-14,
                    "CI_Lower": 11.2293095690705,
                    "CI_Upper": 13.2165246361361,
                    "N_Reference": 2199,
                    "N_Comparison": 3389,
                },
            ),
            (
                "Diabetes_Status",
                "Welch t-test",
                {
                    "Estimate": 5.32732632599564,
                    "Standard_Error": 0.713392545007642,
                    "Degrees_of_Freedom": 1074.19631627728,
                    "Test_Statistic": 7.467594612919,
                    "P_Value": 1.68588506080776e-13,
                    "CI_Lower": 3.92752541769222,
                    "CI_Upper": 6.72712723429907,
                    "N_Reference": 4767,
                    "N_Comparison": 821,
                },
            ),
            (
                "Diabetes_Status",
                "Survey weighted Wald t-test",
                {
                    "Estimate": 6.272576412877,
                    "Standard_Error": 0.906774190989148,
                    "Degrees_of_Freedom": 15,
                    "Test_Statistic": 6.91746244567747,
                    "P_Value": 4.91465601790181e-06,
                    "CI_Lower": 4.33983297556785,
                    "CI_Upper": 8.20531985018615,
                    "N_Reference": 4767,
                    "N_Comparison": 821,
                },
            ),
        ]

        for group, method, expected in expected_results:

            result = self.results.loc[(group, method)]

            for field, expected_value in expected.items():

                with self.subTest(
                    group=group,
                    method=method,
                    field=field,
                ):

                    if field == "P_Value":

                        self.assertGreater(
                            result[field],
                            0.0,
                        )

                        np.testing.assert_allclose(
                            result[field],
                            expected_value,
                            rtol=1e-6,
                            atol=0.0,
                        )

                    else:

                        self.assertAlmostEqual(
                            result[field],
                            expected_value,
                            places=6,
                        )

            self.assertEqual(result["N"], 5588)

            self.assertTrue(result["Reject_H0"])

            self.assertEqual(
                result["Decision"],
                "Reject H0",
            )

    def test_ci_decision_consistency(self):
        """Verify consistency between hypothesis tests and CIs."""

        for row in self.summary.itertuples(index=False):

            with self.subTest(
                hypothesis=row.Hypothesis,
                method=row.Test_Method,
            ):

                self.assertGreater(row.Standard_Error, 0)
                self.assertGreater(row.Degrees_of_Freedom, 0)

                self.assertGreater(row.P_Value, 0.0)
                self.assertLessEqual(row.P_Value, 1.0)

                self.assertAlmostEqual(
                    row.Confidence_Level,
                    1 - row.Alpha,
                    places=10,
                )

                expected_statistic = (
                    row.Estimate - row.Null_Value
                ) / row.Standard_Error

                self.assertAlmostEqual(
                    row.Test_Statistic,
                    expected_statistic,
                    places=10,
                )

                null_outside_ci = (
                    row.Null_Value < row.CI_Lower
                    or row.Null_Value > row.CI_Upper
                )

                reject_from_pvalue = (
                    row.P_Value < row.Alpha
                )

                self.assertEqual(
                    bool(row.Reject_H0),
                    bool(null_outside_ci),
                )

                self.assertEqual(
                    bool(row.Reject_H0),
                    bool(reject_from_pvalue),
                )

                self.assertAlmostEqual(
                    row.CI_Width,
                    row.CI_Upper - row.CI_Lower,
                    places=10,
                )

    def test_csv_pvalue_precision(self):
        """Verify that CSV export preserves very small p-values."""

        module_path = "src.phase3.hypothesis_testing"

        with TemporaryDirectory() as temp_dir:

            output_dir = Path(temp_dir)

            with (
                patch(
                    f"{module_path}.OUTPUT_DIR",
                    output_dir,
                ),
                patch(
                    f"{module_path}.FIGURES_DIR",
                    output_dir,
                ),
                patch(
                    f"{module_path}.create_output_directories",
                ),
                patch(
                    f"{module_path}.plot_hypothesis_tests",
                ),
                patch(
                    f"{module_path}.plot_hypothesis_pvalues",
                ),
                redirect_stdout(StringIO()),
            ):

                original_summary = run_hypothesis_tests(
                    self.sample
                )

            csv_file = (
                output_dir / "phase3_hypothesis_tests.csv"
            )

            self.assertTrue(csv_file.is_file())

            exported_summary = pd.read_csv(csv_file)

            self.assertEqual(
                len(exported_summary),
                4,
            )

            self.assertTrue(
                (exported_summary["P_Value"] > 0).all()
            )

            np.testing.assert_allclose(
                exported_summary["P_Value"].to_numpy(),
                original_summary["P_Value"].to_numpy(),
                rtol=1e-12,
                atol=0.0,
            )

            self.assertLess(
                exported_summary["P_Value"].min(),
                1e-170,
            )


if __name__ == "__main__":
    unittest.main()
