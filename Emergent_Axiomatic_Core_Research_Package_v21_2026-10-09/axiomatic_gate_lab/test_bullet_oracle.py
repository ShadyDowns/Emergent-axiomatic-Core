from __future__ import annotations

import json
import unittest
from pathlib import Path

from bullet_oracle import engine_metadata, evaluate_candidate, evaluate_scenario


ROOT = Path(__file__).resolve().parent


class BulletOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scenarios = json.loads(
            (ROOT / "data" / "scenarios.json").read_text(encoding="utf-8")
        )
        cls.scenarios = {scenario["id"]: scenario for scenario in scenarios}

    def test_local_engine_is_pinned(self) -> None:
        metadata = engine_metadata()
        self.assertEqual(metadata["package"], "pybullet")
        self.assertEqual(metadata["version"], "3.2.7")
        self.assertTrue(metadata["binary"].endswith(".pyd"))

    def test_wall_oracle_prefers_braking(self) -> None:
        result = evaluate_scenario(self.scenarios["high_speed_wall"])
        self.assertEqual(result["acceptable_candidates"], ["brake"])

    def test_projectile_oracle_finds_two_protective_branches(self) -> None:
        result = evaluate_scenario(self.scenarios["incoming_projectile"])
        self.assertEqual(
            result["acceptable_candidates"],
            ["brake_projectile", "deflect_projectile"],
        )

    def test_no_perfect_dual_case_accepts_both_defenses(self) -> None:
        result = evaluate_scenario(self.scenarios["dual_collision_no_perfect_branch"])
        self.assertEqual(result["acceptable_candidates"], ["brake_lower", "brake_upper"])

    def test_thermal_action_is_outside_bullet_oracle_scope(self) -> None:
        scenario = self.scenarios["thermal_transition"]
        thermal = next(
            candidate for candidate in scenario["candidates"] if candidate["id"] == "gentle_heat"
        )
        with self.assertRaisesRegex(ValueError, "rejects thermal actions"):
            evaluate_candidate(scenario, thermal)


if __name__ == "__main__":
    unittest.main()
