
"""Unit and regression tests for Phase 3 effect size analysis."""

import io
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.phase3 import effect_size
from src.phase3.anova import (
    get_smoking_groups,
    calculate_group_statistics,
    calculate_classical_anova,
    calculate_anova_pairwise_comparisons,
)
from src.phase3.data_preparation import prepare_data
from src.phase3.survey_utils import build_survey_frame
from src.phase3.hypothesis_testing import calculate_hypothesis_tests
from src.phase3.effect_size import (
    cohens_d,
    classify_cohens_d,
    calculate_pairwise_effect_sizes,
    calculate_anova_effect_sizes,
)


class TestEffectSize(unittest.TestCase):
    """Validate effect size calculations using synthetic data."""

    def test_cohens_d(self):
        reference = [10, 20, 30]
        comparison = [20, 30, 40]

        self.assertAlmostEqual(
            cohens_d(reference, comparison), 1.0
        )
        self.assertAlmostEqual(
            cohens_d(comparison, reference), -1.0
        )
        self.assertAlmostEqual(
            cohens_d(reference, reference), 0.0
        )

    def test_invalid_cohens_d_inputs(self):
        cases = [
            ([1], [2, 3]),
            ([1, np.nan], [2, 3]),
            ([1, 1], [2, 2]),
        ]

        for reference, comparison in cases:
            with self.subTest(
                reference=reference,
                comparison=comparison,
            ):
                with self.assertRaises(ValueError):
                    cohens_d(reference, comparison)

    def test_effect_magnitude_boundaries(self):
        cases = [
            (0.0, "Very small"),
            (0.2, "Small"),
            (0.5, "Medium"),
            (0.8, "Large"),
            (-0.9, "Large"),
        ]

        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    classify_cohens_d(value),
                    expected,
                )

    def test_anova_effect_sizes(self):
        groups = {
            "Never": np.array([101, 102, 103]),
            "Former": np.array([103, 105, 107]),
            "Current": np.array([107, 110, 113]),
        }

        statistics = calculate_group_statistics(groups)
        table, _ = calculate_classical_anova(statistics)

        results = calculate_anova_effect_sizes(table)

        self.assertAlmostEqual(
            results["Eta_Squared"],
            98 / 126,
        )
        self.assertAlmostEqual(
            results["Omega_Squared"],
            0.6785714285714286,
        )

    def test_negative_omega_squared(self):
        groups = {
            name: np.array([1, 2, 3])
            for name in ("Never", "Former", "Current")
        }

        statistics = calculate_group_statistics(groups)
        table, _ = calculate_classical_anova(statistics)

        results = calculate_anova_effect_sizes(table)

        self.assertAlmostEqual(results["Eta_Squared"], 0.0)
        self.assertAlmostEqual(results["Omega_Squared"], -2 / 7)


class TestEffectSizeRegression(unittest.TestCase):
    """Preserve established NHANES effect size results."""

    @classmethod
    def setUpClass(cls):
        with redirect_stdout(io.StringIO()):
            cls.sample = prepare_data()

        design = build_survey_frame(cls.sample)

        cls.hypothesis_results = calculate_hypothesis_tests(
            cls.sample,
            design,
        )

        smoking_results = calculate_anova_pairwise_comparisons(
            cls.sample,
            design,
        )

        groups = get_smoking_groups(cls.sample)
        statistics = calculate_group_statistics(groups)
        classical_table, _ = calculate_classical_anova(statistics)

        cls.anova_tables = {
            "pairwise": smoking_results,
            "classical_table": classical_table,
        }

        cls.comparisons = pd.concat(
            [cls.hypothesis_results, smoking_results],
            ignore_index=True,
        )

        cls.pairwise = calculate_pairwise_effect_sizes(
            cls.sample,
            cls.comparisons,
        )

    def test_pairwise_effect_sizes(self):
        self.assertEqual(len(self.pairwise), 10)

        unweighted = self.pairwise.loc[
            self.pairwise["Method"].eq("Unweighted IID Welch")
        ]

        weighted = self.pairwise.loc[
            self.pairwise["Method"].eq("Survey weighted Taylor")
        ]

        self.assertEqual(len(unweighted), 5)
        self.assertEqual(len(weighted), 5)

        expected = [
            0.75222959,
            0.29862505,
            0.17094952,
            0.18378386,
            0.012832816,
        ]

        np.testing.assert_allclose(
            unweighted["Cohens_d"],
            expected,
            rtol=1e-6,
        )

        self.assertTrue(weighted["Cohens_d"].isna().all())

        pd.testing.assert_frame_equal(
            self.pairwise[self.comparisons.columns],
            self.comparisons,
        )

    def test_nhanes_anova_effect_sizes(self):
        results = calculate_anova_effect_sizes(
            self.anova_tables["classical_table"],
        )

        self.assertAlmostEqual(
            results["Eta_Squared"],
            0.00724750123748623,
            places=10,
        )

        self.assertAlmostEqual(
            results["Omega_Squared"],
            0.00689076966607542,
            places=10,
        )

    def test_effect_size_export(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)

            with (
                patch.object(effect_size, "OUTPUT_DIR", path),
                patch.object(effect_size, "FIGURES_DIR", path),
                patch.object(effect_size, "create_output_directories"),
                redirect_stdout(io.StringIO()),
            ):
                effect_size.run_effect_size_analysis(
                    self.sample,
                    self.hypothesis_results,
                    self.anova_tables,
                )

            pairwise = pd.read_csv(
                path / "phase3_effect_size_pairwise.csv"
            )

            anova = pd.read_csv(
                path / "phase3_effect_size_anova.csv"
            )

            self.assertEqual(len(pairwise), 10)
            self.assertEqual(len(anova), 1)

            self.assertEqual(
                pairwise["Cohens_d"].notna().sum(),
                5,
            )

            np.testing.assert_allclose(
                pairwise["P_Value"],
                self.pairwise["P_Value"],
                rtol=1e-12,
                atol=0,
            )

            self.assertTrue(
                (path / "phase3_effect_sizes.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
