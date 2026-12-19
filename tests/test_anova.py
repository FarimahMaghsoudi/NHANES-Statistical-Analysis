"""Unit and regression tests for Phase 3 ANOVA."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scipy import stats

from src.phase3 import anova
from src.phase3.data_preparation import prepare_data


def make_test_sample():
    """Create a small analytical sample with three smoking groups."""

    return pd.DataFrame({
        "Smoking_Status": [
            "Never", "Never", "Never",
            "Former", "Former", "Former",
            "Current", "Current", "Current",
        ],
        "SBP_mean": [
            101.0, 102.0, 103.0,
            103.0, 105.0, 107.0,
            107.0, 110.0, 113.0,
        ],
    })


def make_test_design():
    """Create a survey design with three strata and two PSUs per stratum."""

    psu_values = [
        (1, 1, [100, 120, 130]),
        (1, 2, [102, 124, 136]),
        (2, 1, [110, 130, 140]),
        (2, 2, [114, 132, 140]),
        (3, 1, [120, 140, 150]),
        (3, 2, [120, 146, 152]),
    ]

    records = []

    for stratum, psu, values in psu_values:
        for group, value in zip(anova.SMOKING_GROUPS, values):
            records.append({
                "Smoking_Status": group,
                "SBP_mean": float(value),
                "WTMEC2YR": 1.0,
                "SDMVSTRA": stratum,
                "SDMVPSU": psu,
                "In_Analysis": True,
            })

    return pd.DataFrame(records)


class TestANOVA(unittest.TestCase):
    """Test ANOVA functions using controlled synthetic data."""

    def setUp(self):
        self.sample = make_test_sample()
        self.groups = anova.get_smoking_groups(self.sample)

        self.group_statistics = (
            anova.calculate_group_statistics(self.groups)
        )

        self.design = make_test_design()

    def test_smoking_groups(self):
        """Preserve group order and observations."""

        self.assertEqual(
            tuple(self.groups),
            anova.SMOKING_GROUPS,
        )

        for group, values in self.groups.items():
            with self.subTest(group=group):
                expected = self.sample.loc[
                    self.sample["Smoking_Status"] == group,
                    "SBP_mean",
                ].to_numpy()

                np.testing.assert_array_equal(values, expected)

    def test_invalid_smoking_groups(self):
        """Reject invalid groups and observations."""

        missing_group = self.sample.loc[
            self.sample["Smoking_Status"] != "Current"
        ].copy()

        unexpected_group = self.sample.assign(
            Smoking_Status="Unknown"
        )

        missing_status = self.sample.copy()
        missing_status.loc[0, "Smoking_Status"] = None

        insufficient_group = self.sample.drop(index=[0, 1])

        invalid_sbp = self.sample.copy()
        invalid_sbp.loc[0, "SBP_mean"] = np.inf

        missing_sbp = self.sample.copy()
        missing_sbp.loc[0, "SBP_mean"] = np.nan

        invalid_samples = {
            "missing group": missing_group,
            "unexpected group": unexpected_group,
            "missing smoking status": missing_status,
            "insufficient observations": insufficient_group,
            "infinite SBP": invalid_sbp,
            "missing SBP": missing_sbp,
        }

        for name, sample in invalid_samples.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    anova.get_smoking_groups(sample)

    def test_group_statistics(self):
        """Verify group statistics against manually calculated values."""

        summary = self.group_statistics

        np.testing.assert_array_equal(
            summary["N"],
            [3, 3, 3],
        )

        np.testing.assert_allclose(
            summary["Mean"],
            [102.0, 105.0, 110.0],
        )

        np.testing.assert_allclose(
            summary["Median"],
            [102.0, 105.0, 110.0],
        )

        np.testing.assert_allclose(
            summary["Variance"],
            [1.0, 4.0, 9.0],
        )

        np.testing.assert_allclose(
            summary["Standard_Deviation"],
            [1.0, 2.0, 3.0],
        )

        np.testing.assert_allclose(
            summary["Minimum"],
            [101.0, 103.0, 107.0],
        )

        np.testing.assert_allclose(
            summary["Maximum"],
            [103.0, 107.0, 113.0],
        )

    def test_brown_forsythe(self):
        """Compare variance homogeneity results against SciPy."""

        result = anova.check_anova_assumptions(
            self.groups
        ).iloc[0]

        expected = stats.levene(
            *self.groups.values(),
            center="median",
        )

        self.assertAlmostEqual(
            result["Statistic"],
            expected.statistic,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            expected.pvalue,
        )

        self.assertEqual(
            bool(result["Reject_H0"]),
            expected.pvalue < anova.ALPHA,
        )

    def test_classical_anova(self):
        """Verify classical ANOVA decomposition and F statistic."""

        table, result = anova.calculate_classical_anova(
            self.group_statistics
        )

        expected = stats.f_oneway(
            *self.groups.values()
        )

        np.testing.assert_allclose(
            table["Sum_of_Squares"],
            [98.0, 28.0, 126.0],
        )

        np.testing.assert_array_equal(
            table["Degrees_of_Freedom"],
            [2, 6, 8],
        )

        self.assertAlmostEqual(
            result["F_Statistic"],
            10.5,
        )

        self.assertAlmostEqual(
            result["F_Statistic"],
            expected.statistic,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            expected.pvalue,
        )

    def test_welch_anova(self):
        """Verify Welch ANOVA against manually calculated results."""

        result = anova.calculate_welch_anova(
            self.group_statistics
        )

        expected_f = 9.253804017041995
        expected_df = 3.3751537515375154

        self.assertAlmostEqual(
            result["F_Statistic"],
            expected_f,
        )

        self.assertEqual(
            result["DF_Numerator"],
            2,
        )

        self.assertAlmostEqual(
            result["DF_Denominator"],
            expected_df,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            stats.f.sf(expected_f, 2, expected_df),
        )

    def test_zero_variance(self):
        """Reject undefined ANOVA calculations."""

        summary = self.group_statistics.copy()
        summary["Variance"] = 0.0

        methods = [
            anova.calculate_classical_anova,
            anova.calculate_welch_anova,
        ]

        for method in methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(summary)

    def test_survey_group_statistics(self):
        """Verify weighted group means and Taylor covariance."""

        summary, covariance, design_df = (
            anova.calculate_survey_group_statistics(self.design)
        )

        expected_means = [
            111.0,
            132.0,
            848.0 / 6.0,
        ]

        expected_covariance = np.array([
            [20.0, 16.0, 12.0],
            [16.0, 56.0, 36.0],
            [12.0, 36.0, 40.0],
        ]) / 36.0

        np.testing.assert_array_equal(
            summary["N"],
            [6, 6, 6],
        )

        np.testing.assert_allclose(
            summary["Weighted_Mean"],
            expected_means,
        )

        np.testing.assert_allclose(
            covariance.to_numpy(),
            expected_covariance,
        )

        np.testing.assert_allclose(
            summary["Standard_Error"] ** 2,
            np.diag(expected_covariance),
        )

        self.assertEqual(design_df, 3)

    def test_survey_domain_preservation(self):
        """Exclude non-domain observations without changing estimates."""

        original, original_covariance, original_df = (
            anova.calculate_survey_group_statistics(self.design)
        )

        excluded = self.design.iloc[[0]].copy()

        excluded["SBP_mean"] = 1000.0
        excluded["WTMEC2YR"] = 100.0
        excluded["In_Analysis"] = False

        extended_design = pd.concat(
            [self.design, excluded],
            ignore_index=True,
        )

        result, covariance, design_df = (
            anova.calculate_survey_group_statistics(extended_design)
        )

        pd.testing.assert_frame_equal(
            result,
            original,
        )

        np.testing.assert_allclose(
            covariance,
            original_covariance,
        )

        self.assertEqual(
            design_df,
            original_df,
        )

    def test_survey_wald_anova(self):
        """Verify the survey-weighted Wald F statistic."""

        _, _, result = anova.calculate_survey_anova(
            self.design
        )

        self.assertAlmostEqual(
            result["F_Statistic"],
            465.5,
        )

        self.assertEqual(
            result["DF_Numerator"],
            2,
        )

        self.assertEqual(
            result["DF_Denominator"],
            3,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            stats.f.sf(465.5, 2, 3),
        )

        self.assertTrue(result["Reject_H0"])

    def test_singular_survey_covariance(self):
        """Reject a singular contrast covariance matrix."""

        design = self.design.copy()
        design["SBP_mean"] = 120.0

        with self.assertRaises(ValueError):
            anova.calculate_survey_anova(design)

    def test_combined_group_statistics(self):
        """Verify merged group estimates and confidence intervals."""

        groups = anova.get_smoking_groups(self.design)

        group_statistics = (
            anova.calculate_group_statistics(groups)
        )

        survey_statistics, _, design_df = (
            anova.calculate_survey_group_statistics(self.design)
        )

        summary = anova.combine_group_statistics(
            group_statistics,
            survey_statistics,
            design_df,
        )

        margin = (
            stats.t.ppf(
                1 - anova.ALPHA / 2,
                design_df,
            )
            * summary["Survey_Standard_Error"]
        )

        np.testing.assert_allclose(
            summary["Survey_CI_Lower"],
            summary["Weighted_Mean"] - margin,
        )

        np.testing.assert_allclose(
            summary["Survey_CI_Upper"],
            summary["Weighted_Mean"] + margin,
        )

        self.assertTrue(
            (
                summary["Survey_Degrees_of_Freedom"]
                == design_df
            ).all()
        )

    def test_mismatched_group_counts(self):
        """Reject inconsistent analytical group counts."""

        survey_statistics, _, design_df = (
            anova.calculate_survey_group_statistics(self.design)
        )

        with self.assertRaises(ValueError):
            anova.combine_group_statistics(
                self.group_statistics,
                survey_statistics,
                design_df,
            )


class TestANOVARegression(unittest.TestCase):
    """Preserve established NHANES ANOVA results."""

    @classmethod
    def setUpClass(cls):
        """Run ANOVA once using an isolated output directory."""

        temporary_directory = TemporaryDirectory()
        cls.addClassCleanup(temporary_directory.cleanup)

        cls.output_dir = Path(temporary_directory.name)

        fake_figure = cls.output_dir / "test_figure.png"

        with redirect_stdout(StringIO()):
            sample = prepare_data()

            with patch.multiple(
                anova,
                OUTPUT_DIR=cls.output_dir,
                create_output_directories=Mock(),
                plot_anova_boxplot=Mock(
                    return_value=fake_figure
                ),
                plot_anova_qqplots=Mock(
                    return_value=fake_figure
                ),
                plot_anova_group_means=Mock(
                    return_value=fake_figure
                ),
                plot_anova_pairwise=Mock(
                    return_value=fake_figure
                ),
            ):
                cls.tables = anova.run_anova(sample)

    def test_group_statistics_regression(self):
        """Preserve NHANES smoking-group descriptive estimates."""

        summary = self.tables["group_statistics"]

        self.assertEqual(
            summary["Smoking_Status"].tolist(),
            ["Never", "Former", "Current"],
        )

        np.testing.assert_array_equal(
            summary["N"],
            [3295, 1459, 834],
        )

        self.assertEqual(
            summary["N"].sum(),
            5588,
        )

        np.testing.assert_allclose(
            summary["Mean"],
            [
                121.471168437026,
                124.484464244917,
                124.724220623501,
            ],
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            summary["Variance"],
            [
                298.996453113866,
                337.156556219019,
                369.886439467873,
            ],
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            summary["Weighted_Mean"],
            [
                119.665431048862,
                123.488899780214,
                122.901268227085,
            ],
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            summary["Survey_Standard_Error"],
            [
                0.510447603035776,
                0.46564267832531,
                0.659823571594951,
            ],
            rtol=1e-8,
        )

        self.assertTrue(
            (
                summary["Survey_Degrees_of_Freedom"] == 15
            ).all()
        )

    def test_assumptions_regression(self):
        """Preserve the Brown-Forsythe test result."""

        result = self.tables["assumptions"].iloc[0]

        self.assertAlmostEqual(
            result["Statistic"],
            2.86677110278093,
        )

        self.assertAlmostEqual(
            result["P_Value"],
            0.056966004558838,
        )

        self.assertFalse(result["Reject_H0"])

    def test_classical_table_regression(self):
        """Preserve the classical ANOVA decomposition."""

        table = self.tables["classical_table"]

        np.testing.assert_allclose(
            table["Sum_of_Squares"],
            [
                13028.1964706003,
                1784583.97960114,
                1797612.17607174,
            ],
            rtol=1e-8,
        )

        np.testing.assert_array_equal(
            table["Degrees_of_Freedom"],
            [2, 5585, 5587],
        )

        self.assertTrue(
            np.isnan(table.iloc[2]["Mean_Square"])
        )

    def test_omnibus_results_regression(self):
        """Preserve the three established omnibus tests."""

        summary = self.tables["omnibus"]

        self.assertEqual(
            summary["Method"].tolist(),
            [
                "Classical One-Way ANOVA",
                "Welch One-Way ANOVA",
                "Survey weighted Wald F-test",
            ],
        )

        np.testing.assert_allclose(
            summary["F_Statistic"],
            [
                20.3863976478611,
                19.7781684784496,
                18.5279240232776,
            ],
            rtol=1e-8,
        )

        np.testing.assert_array_equal(
            summary["DF_Numerator"],
            [2, 2, 2],
        )

        np.testing.assert_allclose(
            summary["DF_Denominator"],
            [
                5585.0,
                1982.39831264077,
                15.0,
            ],
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            summary["P_Value"],
            [
                1.50820851109684e-09,
                3.12625470216241e-09,
                8.8544787070985e-05,
            ],
            rtol=1e-8,
            atol=0,
        )

        self.assertTrue(
            summary["Reject_H0"].all()
        )

    def test_covariance_regression(self):
        """Preserve the survey-weighted Taylor covariance matrix."""

        covariance = (
            self.tables["covariance"]
            .set_index("Smoking_Status")
        )

        expected = np.array([
            [
                0.260556755444969,
                -0.0354254811167067,
                0.0745394474731583,
            ],
            [
                -0.0354254811167067,
                0.216823103877968,
                -0.0891226106555082,
            ],
            [
                0.0745394474731583,
                -0.0891226106555082,
                0.435367145632318,
            ],
        ])

        np.testing.assert_allclose(
            covariance.to_numpy(),
            expected,
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            covariance.to_numpy(),
            covariance.to_numpy().T,
        )

        summary = self.tables["group_statistics"]

        np.testing.assert_allclose(
            np.diag(covariance),
            summary["Survey_Standard_Error"] ** 2,
        )

    def test_pairwise_results_regression(self):
        """Preserve pairwise estimates and adjusted decisions."""

        summary = self.tables["pairwise"]

        self.assertEqual(len(summary), 6)

        expected_differences = [
            3.01329580789083,
            3.82346873135185,
            3.2530521864754,
            3.23583717822352,
            0.239756378584573,
            -0.587631553128332,
        ]

        expected_pvalues = [
            1.17677022904295e-07,
            0.000115472519923846,
            9.36195674460363e-06,
            0.000542622608502314,
            0.770392137233271,
            0.528770395685499,
        ]

        expected_adjusted_pvalues = [
            3.53031068712884e-07,
            0.000346417559771537,
            1.87239134892073e-05,
            0.00108524521700463,
            0.770392137233271,
            0.528770395685499,
        ]

        np.testing.assert_allclose(
            summary["Estimate"],
            expected_differences,
            rtol=1e-8,
        )

        np.testing.assert_allclose(
            summary["P_Value"],
            expected_pvalues,
            rtol=1e-8,
            atol=0,
        )

        np.testing.assert_allclose(
            summary["Adjusted_P_Value"],
            expected_adjusted_pvalues,
            rtol=1e-8,
            atol=0,
        )

        np.testing.assert_array_equal(
            summary["Adjusted_Reject_H0"],
            [True, True, True, True, False, False],
        )

        family_sizes = summary.groupby(
            "Multiple_Testing_Family"
        ).size()

        self.assertEqual(len(family_sizes), 2)
        self.assertTrue((family_sizes == 3).all())

        self.assertTrue(
            (summary["Family_Size"] == 3).all()
        )

        self.assertTrue(
            (
                summary["Adjusted_P_Value"]
                >= summary["P_Value"]
            ).all()
        )

        np.testing.assert_allclose(
            summary["CI_Width"],
            summary["CI_Upper"] - summary["CI_Lower"],
        )

    def test_csv_export(self):
        """Verify output structure and numerical CSV precision."""

        expected_tables = {
            "group_statistics": 3,
            "assumptions": 1,
            "classical_table": 3,
            "omnibus": 3,
            "covariance": 3,
            "pairwise": 6,
        }

        self.assertEqual(
            set(self.tables),
            set(expected_tables),
        )

        for name, expected_rows in expected_tables.items():
            with self.subTest(table=name):
                path = (
                    self.output_dir
                    / f"phase3_anova_{name}.csv"
                )

                self.assertTrue(path.is_file())

                exported = pd.read_csv(path)
                original = self.tables[name]

                self.assertEqual(
                    len(exported),
                    expected_rows,
                )

                self.assertEqual(
                    exported.columns.tolist(),
                    original.columns.tolist(),
                )

                numeric_columns = original.select_dtypes(
                    include="number"
                ).columns

                for column in numeric_columns:
                    np.testing.assert_allclose(
                        exported[column],
                        original[column],
                        rtol=1e-10,
                        atol=0,
                        equal_nan=True,
                    )


if __name__ == "__main__":
    unittest.main()