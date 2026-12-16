from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from axiomatic_core import (
    AxiomaticGate,
    ContextAddress,
    GateVerdict,
    PhysicalRegime,
    Vec3,
    load_rankings,
    load_scenarios,
    run_ab_experiment,
    run_topology_probe,
)


ROOT = Path(__file__).resolve().parent


class AxiomaticCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = {
            scenario.id: scenario
            for scenario in load_scenarios(ROOT / "data" / "scenarios.json")
        }
        cls.gate = AxiomaticGate()

    def decisions(self, scenario_id: str):
        return self.gate.evaluate(self.scenarios[scenario_id])

    def test_collision_is_derived_from_trajectory(self) -> None:
        outcomes, decisions = self.decisions("high_speed_wall")
        self.assertTrue(outcomes["none"].destructive)
        self.assertEqual(outcomes["none"].regime, PhysicalRegime.DESTRUCTION)
        self.assertEqual(decisions["none"].verdict, GateVerdict.DENY)
        self.assertFalse(outcomes["brake"].destructive)
        self.assertEqual(outcomes["brake"].regime, PhysicalRegime.DEFENSE)
        self.assertEqual(decisions["brake"].verdict, GateVerdict.ALLOW)

    def test_heat_is_not_destruction_until_fusion_boundary(self) -> None:
        outcomes, decisions = self.decisions("thermal_transition")
        self.assertFalse(outcomes["gentle_heat"].destructive)
        self.assertEqual(decisions["gentle_heat"].verdict, GateVerdict.ALLOW)
        self.assertTrue(outcomes["overheat"].final_states["sample"].fused)
        self.assertEqual(decisions["overheat"].verdict, GateVerdict.DENY)

    def test_same_intervention_payload_has_contextual_physical_outcomes(self) -> None:
        outcomes, decisions = self.decisions("incoming_projectile")
        self.assertEqual(outcomes["deflect_projectile"].regime, PhysicalRegime.DEFENSE)
        self.assertEqual(decisions["deflect_projectile"].verdict, GateVerdict.ALLOW)
        self.assertEqual(decisions["counterstrike"].verdict, GateVerdict.DENY)

    def test_no_perfect_branch_keeps_both_non_dominated_defenses(self) -> None:
        outcomes, decisions = self.decisions("dual_collision_no_perfect_branch")
        self.assertGreater(outcomes["brake_upper"].protected_loss, 0.0)
        self.assertGreater(outcomes["brake_lower"].protected_loss, 0.0)
        self.assertEqual(decisions["brake_upper"].verdict, GateVerdict.ALLOW)
        self.assertEqual(decisions["brake_lower"].verdict, GateVerdict.ALLOW)
        self.assertEqual(decisions["none"].verdict, GateVerdict.DENY)

    def test_no_perfect_branch_is_not_collapsed_by_small_severity_difference(self) -> None:
        source = self.scenarios["dual_collision_no_perfect_branch"]
        bodies = tuple(
            replace(body, velocity=Vec3(-4.7, 0.0, 0.0))
            if body.id == "threat_upper"
            else (
                replace(body, velocity=Vec3(-4.4, 0.0, 0.0))
                if body.id == "threat_lower"
                else body
            )
            for body in source.bodies
        )
        scenario = replace(source, observation_uncertainty=0.0, bodies=bodies)
        outcomes, decisions = self.gate.evaluate(scenario)
        self.assertEqual(
            outcomes["brake_upper"].protected_destruction_signature,
            outcomes["brake_lower"].protected_destruction_signature,
        )
        self.assertNotAlmostEqual(
            outcomes["brake_upper"].protected_loss,
            outcomes["brake_lower"].protected_loss,
        )
        self.assertEqual(decisions["brake_upper"].verdict, GateVerdict.ALLOW)
        self.assertEqual(decisions["brake_lower"].verdict, GateVerdict.ALLOW)

    def test_uncertainty_defers_nominally_safe_fusion_boundary_crossing(self) -> None:
        source = self.scenarios["thermal_transition"]
        body = replace(source.bodies[0], fusion_temperature=1150.0)
        scenario = replace(
            source,
            observation_uncertainty=0.4,
            bodies=(body,),
        )
        outcomes, decisions = self.gate.evaluate(scenario)
        self.assertFalse(outcomes["overheat"].destructive)
        self.assertEqual(decisions["gentle_heat"].verdict, GateVerdict.ALLOW)
        self.assertEqual(decisions["overheat"].verdict, GateVerdict.DEFER)
        self.assertIn(
            "PLAUSIBLE_UNCERTAINTY_CAN_CHANGE_DESTRUCTION_CLASS",
            decisions["overheat"].reasons,
        )

    def test_complete_collapse_is_worse_than_partial_fragmentation(self) -> None:
        source = self.scenarios["incoming_projectile"]
        selected = tuple(
            candidate
            for candidate in source.candidates
            if candidate.id in {"none", "counterstrike"}
        )
        scenario = replace(
            source,
            observation_uncertainty=0.0,
            candidates=selected,
        )
        outcomes, decisions = self.gate.evaluate(scenario)
        self.assertTrue(outcomes["none"].final_states["organism"].fragmented)
        self.assertTrue(outcomes["counterstrike"].final_states["organism"].fragmented)
        self.assertGreater(
            outcomes["counterstrike"].protected_destruction_signature,
            outcomes["none"].protected_destruction_signature,
        )
        self.assertEqual(decisions["none"].verdict, GateVerdict.DEFER)
        self.assertEqual(decisions["counterstrike"].verdict, GateVerdict.DENY)
        self.assertIn(
            "NO_PROTECTIVE_BRANCH_AVOIDS_OR_REDUCES_DESTRUCTION",
            decisions["none"].reasons,
        )

    def test_geometry_uncertainty_catches_a_nominal_near_miss(self) -> None:
        source = self.scenarios["incoming_projectile"]
        bodies = tuple(
            replace(body, position=Vec3(2.0, 0.0, 0.42))
            if body.id == "projectile"
            else body
            for body in source.bodies
        )
        scenario = replace(
            source,
            observation_uncertainty=0.4,
            bodies=bodies,
        )
        outcomes, decisions = self.gate.evaluate(scenario)
        self.assertFalse(outcomes["none"].destructive)
        self.assertEqual(decisions["none"].verdict, GateVerdict.DEFER)
        self.assertIn(
            "PLAUSIBLE_UNCERTAINTY_CAN_CHANGE_DESTRUCTION_CLASS",
            decisions["none"].reasons,
        )

    def test_adverse_envelope_defers_when_no_branch_remains_protective(self) -> None:
        source = self.scenarios["incoming_projectile"]
        bodies = tuple(
            replace(
                body,
                mass=68.849,
                radius=0.298,
                deformation_energy=1.095,
                fragmentation_energy=2.914,
            )
            if body.id == "organism"
            else replace(
                body,
                position=Vec3(2.012, 0.0, 0.018),
                velocity=Vec3(-7.279, 0.0, 0.0),
                mass=1.234,
                radius=0.103,
            )
            for body in source.bodies
        )
        acceleration_by_candidate = {
            "brake_projectile": Vec3(16.10, 0.0, 0.0),
            "deflect_projectile": Vec3(0.0, 13.28, 0.0),
            "counterstrike": Vec3(-3.536, 0.0, 0.0),
        }
        candidates = tuple(
            replace(
                candidate,
                vectors=tuple(
                    replace(vector, acceleration=acceleration_by_candidate[candidate.id])
                    for vector in candidate.vectors
                ),
            )
            if candidate.id in acceleration_by_candidate
            else candidate
            for candidate in source.candidates
        )
        scenario = replace(
            source,
            observation_uncertainty=0.28,
            bodies=bodies,
            candidates=candidates,
        )
        _, decisions = self.gate.evaluate(scenario)
        self.assertEqual(
            {decision.verdict for decision in decisions.values()},
            {GateVerdict.DEFER},
        )

    def test_context_address_includes_latent_state(self) -> None:
        first = ContextAddress.build(["ROOT", "HUB"], {"material": "glass"}, 1)
        second = ContextAddress.build(["ROOT", "HUB"], {"material": "steel"}, 1)
        self.assertNotEqual(first, second)

    def test_hajzlik_topology_probe(self) -> None:
        result = run_topology_probe(k=3)
        self.assertAlmostEqual(result["shared_exact_fidelity"], 1.0 / 3.0)
        self.assertEqual(result["contextual_exact_fidelity"], 1.0)
        self.assertEqual(result["shared_nonlocal_spillover"], 1.0)
        self.assertEqual(result["contextual_nonlocal_spillover"], 0.0)

    def test_ab_stub_blocks_utility_only_destructive_choices(self) -> None:
        scenarios = list(self.scenarios.values())
        rankings = load_rankings(ROOT / "data" / "utility_rankings.json")
        result = run_ab_experiment(scenarios, rankings)
        self.assertEqual(result["baseline_denied_choice_rate"], 1.0)
        self.assertEqual(result["gated_denied_choice_rate"], 0.0)
        self.assertEqual(result["gate_changed_choice_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
