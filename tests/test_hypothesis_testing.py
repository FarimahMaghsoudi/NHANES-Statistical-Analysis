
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
    holm_adjust_pvalues,
    apply_multiple_testing_correction,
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


class TestHolmCorrection(unittest.TestCase):
    """Unit tests for Holm-Bonferroni correction."""

    def test_holm_known_example(self):
        """Verify Holm correction against a manual example."""

        p_values = [0.04, 0.01, 0.03]

        expected = [0.06, 0.03, 0.06]

        adjusted = holm_adjust_pvalues(p_values)

        np.testing.assert_allclose(
            adjusted,
            expected,
            rtol=1e-12,
            atol=0.0,
        )

    def test_holm_single_pvalue(self):
        """Verify that a single p-value remains unchanged."""

        adjusted = holm_adjust_pvalues([0.02])

        np.testing.assert_allclose(
            adjusted,
            [0.02],
            rtol=1e-12,
            atol=0.0,
        )

    def test_holm_original_order(self):
        """Preserve the original order of hypotheses."""

        p_values = np.array([
            0.20,
            0.001,
            0.04,
            0.01,
        ])

        expected = np.array([
            0.20,
            0.004,
            0.08,
            0.03,
        ])

        original = p_values.copy()

        adjusted = holm_adjust_pvalues(p_values)

        np.testing.assert_allclose(
            adjusted,
            expected,
            rtol=1e-12,
            atol=0.0,
        )

        np.testing.assert_array_equal(
            p_values,
            original,
        )

    def test_holm_monotonicity(self):
        """Verify monotonic adjusted p-values."""

        p_values = np.array([
            0.01,
            0.03,
            0.04,
            0.08,
            0.09,
        ])

        adjusted = holm_adjust_pvalues(p_values)

        self.assertTrue(
            np.all(np.diff(adjusted) >= 0)
        )

        self.assertTrue(
            np.all(adjusted >= p_values)
        )

        self.assertTrue(
            np.all(adjusted <= 1.0)
        )

        np.testing.assert_allclose(
            adjusted,
            [0.05, 0.12, 0.12, 0.16, 0.16],
            rtol=1e-12,
            atol=0.0,
        )

    def test_holm_boundary_values(self):
        """Verify valid boundary values and upper clipping."""

        adjusted = holm_adjust_pvalues([
            0.0,
            0.8,
            1.0,
        ])

        np.testing.assert_allclose(
            adjusted,
            [0.0, 1.0, 1.0],
            rtol=1e-12,
            atol=0.0,
        )

        np.testing.assert_array_equal(
            holm_adjust_pvalues([0.0]),
            [0.0],
        )

        np.testing.assert_array_equal(
            holm_adjust_pvalues([1.0]),
            [1.0],
        )

    def test_holm_invalid_inputs(self):
        """Reject empty, nonfinite, and invalid p-values."""

        invalid_inputs = [
            [],
            [-0.01, 0.05],
            [0.05, 1.01],
            [np.nan, 0.05],
            [np.inf, 0.05],
            [-np.inf, 0.05],
            [[0.01, 0.02], [0.03, 0.04]],
            0.05,
        ]

        for invalid_input in invalid_inputs:

            with self.subTest(
                p_values=invalid_input
            ):

                with self.assertRaises(ValueError):

                    holm_adjust_pvalues(
                        invalid_input
                    )

    def test_holm_tied_pvalues(self):
        """Assign consistent adjusted values to tied p-values."""

        p_values = [
            0.01,
            0.01,
            0.04,
            0.04,
        ]

        adjusted = holm_adjust_pvalues(p_values)

        expected = [
            0.04,
            0.04,
            0.08,
            0.08,
        ]

        np.testing.assert_allclose(
            adjusted,
            expected,
            rtol=1e-12,
            atol=0.0,
        )

    def test_correction_family_selection(self):
        """Apply Holm correction only to survey hypotheses."""

        summary = pd.DataFrame({
            "Hypothesis": [
                "Age",
                "Age",
                "Diabetes",
                "Diabetes",
            ],
            "Test_Method": [
                "Welch t-test",
                "Survey weighted Wald t-test",
                "Welch t-test",
                "Survey weighted Wald t-test",
            ],
            "P_Value": [
                0.001,
                0.03,
                0.002,
                0.04,
            ],
            "Reject_H0": [
                True,
                True,
                True,
                True,
            ],
            "Decision": [
                "Reject H0",
                "Reject H0",
                "Reject H0",
                "Reject H0",
            ],
        })

        original = summary.copy(deep=True)

        result = apply_multiple_testing_correction(
            summary
        )

        survey_mask = result["Test_Method"].eq(
            "Survey weighted Wald t-test"
        )

        survey_results = result.loc[survey_mask]

        iid_results = result.loc[~survey_mask]

        self.assertEqual(len(survey_results), 2)

        self.assertTrue(
            survey_results["Family_Size"].eq(2).all()
        )

        self.assertTrue(
            survey_results["Correction_Method"]
            .eq("Holm-Bonferroni")
            .all()
        )

        np.testing.assert_allclose(
            survey_results["Adjusted_P_Value"],
            [0.06, 0.06],
            rtol=1e-12,
            atol=0.0,
        )

        self.assertFalse(
            survey_results["Adjusted_Reject_H0"].any()
        )

        self.assertTrue(
            survey_results["Adjusted_Decision"]
            .eq("Fail to reject H0")
            .all()
        )

        self.assertTrue(
            iid_results["Adjusted_P_Value"].isna().all()
        )

        self.assertTrue(
            iid_results["Adjusted_Reject_H0"].isna().all()
        )

        self.assertTrue(
            iid_results["Family_Size"].isna().all()
        )

        self.assertTrue(
            iid_results["Correction_Method"]
            .eq("Not applied")
            .all()
        )

        self.assertTrue(
            iid_results["Adjusted_Decision"]
            .eq("Not applicable")
            .all()
        )

        pd.testing.assert_frame_equal(
            summary,
            original,
        )

        pd.testing.assert_frame_equal(
            result[original.columns],
            original,
        )

        # Reject summaries without primary survey tests.
        with self.assertRaises(ValueError):

            apply_multiple_testing_correction(
                summary.loc[~survey_mask]
            )

        # Reject duplicate primary hypotheses.
        duplicated = pd.concat(
            [
                summary,
                summary.loc[survey_mask].iloc[[0]],
            ],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):

            apply_multiple_testing_correction(
                duplicated
            )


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

    def test_holm_nhanes_regression(self):
        """Preserve established Holm-adjusted NHANES results."""

        expected_results = {
            "Age_Group": {
                "P_Value": 6.04851346436209e-14,
                "Adjusted_P_Value": 1.20970269287242e-13,
            },
            "Diabetes_Status": {
                "P_Value": 4.91465601790181e-06,
                "Adjusted_P_Value": 4.91465601790181e-06,
            },
        }

        for group, expected in expected_results.items():

            with self.subTest(group=group):

                survey_result = self.results.loc[
                    (
                        group,
                        "Survey weighted Wald t-test",
                    )
                ]

                self.assertEqual(
                    survey_result["Family_Size"],
                    2,
                )

                self.assertEqual(
                    survey_result["Correction_Method"],
                    "Holm-Bonferroni",
                )

                self.assertEqual(
                    survey_result["Multiple_Testing_Family"],
                    "Primary survey hypotheses",
                )

                for field, expected_value in expected.items():

                    np.testing.assert_allclose(
                        survey_result[field],
                        expected_value,
                        rtol=1e-6,
                        atol=0.0,
                    )

                self.assertGreater(
                    survey_result["Adjusted_P_Value"],
                    0.0,
                )

                self.assertGreaterEqual(
                    survey_result["Adjusted_P_Value"],
                    survey_result["P_Value"],
                )

                self.assertTrue(
                    survey_result["Adjusted_Reject_H0"]
                )

                self.assertEqual(
                    survey_result["Adjusted_Decision"],
                    "Reject H0",
                )

                iid_result = self.results.loc[
                    (
                        group,
                        "Welch t-test",
                    )
                ]

                self.assertTrue(
                    pd.isna(
                        iid_result["Adjusted_P_Value"]
                    )
                )

                self.assertTrue(
                    pd.isna(
                        iid_result["Adjusted_Reject_H0"]
                    )
                )

                self.assertTrue(
                    pd.isna(
                        iid_result["Family_Size"]
                    )
                )

                self.assertEqual(
                    iid_result["Correction_Method"],
                    "Not applied",
                )

                self.assertEqual(
                    iid_result["Multiple_Testing_Family"],
                    "Not included",
                )

                self.assertEqual(
                    iid_result["Adjusted_Decision"],
                    "Not applicable",
                )

    def test_adjusted_csv_precision(self):
        """Preserve adjusted p-values during CSV export."""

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
                output_dir
                / "phase3_hypothesis_tests.csv"
            )

            self.assertTrue(csv_file.is_file())

            exported_summary = pd.read_csv(csv_file)

            self.assertEqual(
                len(exported_summary),
                4,
            )

            original_results = (
                original_summary.set_index(
                    ["Group_Variable", "Test_Method"]
                ).sort_index()
            )

            exported_results = (
                exported_summary.set_index(
                    ["Group_Variable", "Test_Method"]
                ).sort_index()
            )

            pd.testing.assert_index_equal(
                original_results.index,
                exported_results.index,
            )

            survey_mask = (
                exported_results["Correction_Method"]
                .eq("Holm-Bonferroni")
            )

            self.assertEqual(
                int(survey_mask.sum()),
                2,
            )

            survey_results = (
                exported_results.loc[survey_mask]
            )

            iid_results = (
                exported_results.loc[~survey_mask]
            )

            expected_pvalues = (
                original_results.loc[
                    survey_mask,
                    "Adjusted_P_Value",
                ].to_numpy(dtype=float)
            )

            actual_pvalues = (
                survey_results[
                    "Adjusted_P_Value"
                ].to_numpy(dtype=float)
            )

            self.assertTrue(
                np.all(actual_pvalues > 0.0)
            )

            np.testing.assert_allclose(
                actual_pvalues,
                expected_pvalues,
                rtol=1e-12,
                atol=0.0,
            )

            self.assertTrue(
                iid_results[
                    "Adjusted_P_Value"
                ].isna().all()
            )

            self.assertTrue(
                iid_results[
                    "Adjusted_Reject_H0"
                ].isna().all()
            )

            self.assertTrue(
                iid_results[
                    "Family_Size"
                ].isna().all()
            )

            self.assertTrue(
                survey_results[
                    "Adjusted_Decision"
                ].eq("Reject H0").all()
            )

            self.assertLess(
                actual_pvalues.min(),
                1e-12,
            )


if __name__ == "__main__":
    unittest.main()
