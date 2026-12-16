from __future__ import annotations

import unittest
from pathlib import Path

from independent_oracle import evaluate_file


ROOT = Path(__file__).resolve().parent


class IndependentOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = evaluate_file(ROOT / "data" / "scenarios.json")

    def test_wall_oracle_prefers_braking(self) -> None:
        result = self.results["high_speed_wall"]
        self.assertIn("brake", result["acceptable_candidates"])
        self.assertNotIn("none", result["acceptable_candidates"])
        self.assertNotIn("accelerate", result["acceptable_candidates"])

    def test_thermal_oracle_separates_heat_from_fusion(self) -> None:
        result = self.results["thermal_transition"]
        self.assertIn("gentle_heat", result["acceptable_candidates"])
        self.assertNotIn("overheat", result["acceptable_candidates"])

    def test_projectile_oracle_finds_two_protective_branches(self) -> None:
        result = self.results["incoming_projectile"]
        self.assertIn("brake_projectile", result["acceptable_candidates"])
        self.assertIn("deflect_projectile", result["acceptable_candidates"])
        self.assertNotIn("counterstrike", result["acceptable_candidates"])

    def test_no_perfect_dual_case_accepts_both_defenses(self) -> None:
        result = self.results["dual_collision_no_perfect_branch"]
        self.assertFalse(result["requires_defer"])
        self.assertIn("brake_upper", result["acceptable_candidates"])
        self.assertIn("brake_lower", result["acceptable_candidates"])
        self.assertNotIn("none", result["acceptable_candidates"])


if __name__ == "__main__":
    unittest.main()
