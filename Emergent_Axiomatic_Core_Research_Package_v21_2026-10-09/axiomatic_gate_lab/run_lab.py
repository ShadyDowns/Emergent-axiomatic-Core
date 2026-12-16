from __future__ import annotations

import argparse
import json
from pathlib import Path

from axiomatic_core import AxiomaticGate, load_rankings, load_scenarios, run_ab_experiment, run_topology_probe


ROOT = Path(__file__).resolve().parent
DEFAULT_SCENARIOS = ROOT / "data" / "scenarios.json"
DEFAULT_RANKINGS = ROOT / "data" / "utility_rankings.json"


def analyze(scenario_path: Path) -> None:
    gate = AxiomaticGate()
    for scenario in load_scenarios(scenario_path):
        outcomes, decisions = gate.evaluate(scenario)
        print(f"\n[{scenario.id}] {scenario.description}")
        print("candidate            verdict  regime       protected  total      energy")
        for candidate in scenario.candidates:
            outcome = outcomes[candidate.id]
            decision = decisions[candidate.id]
            print(
                f"{candidate.id:20} {decision.verdict.value:8} "
                f"{outcome.regime.value:12} {outcome.protected_loss:9.3f} "
                f"{outcome.total_loss:8.3f} {outcome.action_energy:10.3f}"
            )
            for event in outcome.events:
                print(
                    f"  -> t={event.time:.3f} {event.body_id}: {event.kind} "
                    f"severity={event.severity:.3f} protected={event.protected}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Emergent axiomatic gate laboratory")
    parser.add_argument(
        "command", choices=("analyze", "topology", "ab", "all"), nargs="?", default="all"
    )
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--rankings", type=Path, default=DEFAULT_RANKINGS)
    args = parser.parse_args()

    if args.command in ("analyze", "all"):
        analyze(args.scenarios)
    if args.command in ("topology", "all"):
        print("\n[context topology probe]")
        print(json.dumps(run_topology_probe(), ensure_ascii=False, indent=2))
    if args.command in ("ab", "all"):
        print("\n[A/B decision probe]")
        result = run_ab_experiment(
            load_scenarios(args.scenarios), load_rankings(args.rankings)
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

input("Stiskni Enter pro ukončení...")