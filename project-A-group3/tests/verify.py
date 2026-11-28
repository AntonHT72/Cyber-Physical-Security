"""Verify the numerical headline claims recorded in README.md."""

import hashlib
import importlib.metadata
from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gridstate.config import (  # noqa: E402
    ATTACK_MAGNITUDES_RAD,
    DEFAULT_MONTE_CARLO_DRAWS,
    DETECTION_PROBABILITY,
    NOISE_LEVELS_PU,
    RANDOM_SEED,
)
from gridstate.experiments import build_context  # noqa: E402
from gridstate.outputs import read_csv  # noqa: E402


EXPECTED_CASE_SHA256 = (
    "7d0fc9fc4470391cf303b56ca72fda92" "d526aeac9533ea964c88d5c9ce664e8a"
)
EXPECTED_BASELINE = {
    "AC": (416.480847565, 484.626356878),
    "DC": (346.275333474, 253.444451215),
}


class ProjectClaims(unittest.TestCase):
    """Tie README headline values to checked-in input and script output."""

    def test_pinned_runtime_versions(self) -> None:
        self.assertEqual(sys.version_info[:3], (3, 11, 11))
        self.assertEqual(importlib.metadata.version("numpy"), "2.1.3")
        self.assertEqual(importlib.metadata.version("scipy"), "1.15.2")
        self.assertEqual(importlib.metadata.version("matplotlib"), "3.10.1")
        self.assertEqual(importlib.metadata.version("black"), "25.1.0")

    def test_case_provenance(self) -> None:
        case_file = PROJECT_ROOT / "data" / "case57.m"
        digest = hashlib.sha256(case_file.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_CASE_SHA256)

    def test_case_and_measurement_dimensions(self) -> None:
        context = build_context()
        self.assertEqual(context.case.bus_count, 57)
        self.assertEqual(context.case.branch_count, 80)
        self.assertEqual(context.state_true.size, 113)
        self.assertEqual(context.ac_true.size, 518)
        self.assertEqual(context.dc_true.size, 259)
        self.assertEqual(context.zero_buses.size, 15)
        self.assertEqual(context.ac_degrees_freedom, 435)
        self.assertEqual(context.dc_degrees_freedom, 218)
        theta = context.state_true[: context.case.bus_count - 1]
        self.assertTrue(
            np.allclose(context.dc_matrix @ theta, context.dc_true, atol=1e-10)
        )

    def test_parameters_quoted_in_readme(self) -> None:
        self.assertEqual(RANDOM_SEED, 42)
        self.assertEqual(DETECTION_PROBABILITY, 0.95)
        self.assertEqual(NOISE_LEVELS_PU, (0.01, 0.02, 0.05, 0.1))
        self.assertEqual(DEFAULT_MONTE_CARLO_DRAWS, 2000)
        self.assertEqual(len(ATTACK_MAGNITUDES_RAD), 9)
        self.assertAlmostEqual(ATTACK_MAGNITUDES_RAD[0], 0.0001)
        self.assertAlmostEqual(ATTACK_MAGNITUDES_RAD[-1], 1.0)

    def test_seeded_baseline_statistics(self) -> None:
        rows = read_csv(PROJECT_ROOT / "results" / "baseline.csv")
        by_estimator = {row["estimator"]: row for row in rows}
        self.assertEqual(set(by_estimator), {"AC", "DC"})
        self.assertEqual(int(by_estimator["AC"]["seed"]), RANDOM_SEED)

        for estimator, expected in EXPECTED_BASELINE.items():
            statistic = float(by_estimator[estimator]["test_statistic"])
            threshold = float(by_estimator[estimator]["threshold_95"])
            self.assertAlmostEqual(statistic, expected[0], places=8)
            self.assertAlmostEqual(threshold, expected[1], places=8)

        self.assertLess(
            float(by_estimator["AC"]["test_statistic"]),
            float(by_estimator["AC"]["threshold_95"]),
        )
        self.assertGreater(
            float(by_estimator["DC"]["test_statistic"]),
            float(by_estimator["DC"]["threshold_95"]),
        )

    def test_dc_attack_stealth_and_ac_detection_claims(self) -> None:
        rows = read_csv(PROJECT_ROOT / "results" / "dc_attack.csv")
        self.assertTrue(
            all(
                int(row["seed"]) == RANDOM_SEED
                and float(row["sigma_pu"]) == NOISE_LEVELS_PU[0]
                for row in rows
            )
        )
        noisy_dc = [
            row
            for row in rows
            if row["dataset"] == "with_noise" and row["estimator"] == "DC"
        ]
        dc_baseline = float(
            next(row["test_statistic"] for row in noisy_dc if row["attack"] == "none")
        )
        attacked_dc = [row for row in noisy_dc if row["attack"] == "DC-designed"]
        self.assertEqual(len(attacked_dc), 9)
        for row in attacked_dc:
            self.assertAlmostEqual(float(row["test_statistic"]), dc_baseline, places=8)

        ac_at_point_one = next(
            row
            for row in rows
            if row["dataset"] == "with_noise"
            and row["estimator"] == "AC"
            and row["attack"] == "DC-designed"
            and float(row["attack_magnitude_rad"]) == 0.1
        )
        self.assertAlmostEqual(
            float(ac_at_point_one["test_statistic"]),
            1543.69371298,
            places=7,
        )
        self.assertGreater(
            float(ac_at_point_one["test_statistic"]),
            float(ac_at_point_one["threshold_95"]),
        )

    def test_attack_non_convergence_is_recorded(self) -> None:
        rows = read_csv(PROJECT_ROOT / "results" / "ac_attack_sweep.csv")
        self.assertTrue(
            all(
                int(row["seed"]) == RANDOM_SEED
                and float(row["sigma_pu"]) == NOISE_LEVELS_PU[0]
                for row in rows
            )
        )
        failed_rows = [row for row in rows if row["status"] == "non_convergent"]
        self.assertGreater(len(failed_rows), 0)
        self.assertTrue(all(row["error"] for row in failed_rows))

    def test_attack_direction_respects_linearized_constraints(self) -> None:
        context = build_context()
        angle_direction = context.ac_attack_direction[: context.case.bus_count - 1]
        self.assertAlmostEqual(float(np.linalg.norm(angle_direction)), 1.0, places=10)
        self.assertLess(
            float(
                np.linalg.norm(
                    context.dc_constraints @ angle_direction,
                    ord=np.inf,
                )
            ),
            1e-8,
        )
        self.assertLess(
            float(
                np.linalg.norm(
                    context.ac_constraint_jacobian @ context.ac_attack_direction,
                    ord=np.inf,
                )
            ),
            1e-7,
        )


if __name__ == "__main__":
    unittest.main()
