from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable


TOLERANCE = 1e-10


def _v(value: Iterable[float] | None) -> tuple[float, float, float]:
    if value is None:
        return (0.0, 0.0, 0.0)
    result = tuple(float(component) for component in value)
    if len(result) != 3:
        raise ValueError("Oracle vectors require three components.")
    return result  # type: ignore[return-value]


def _add(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def _sub(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def _scale(
    value: tuple[float, float, float], factor: float
) -> tuple[float, float, float]:
    return tuple(component * factor for component in value)  # type: ignore[return-value]


def _dot(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return sum(a * b for a, b in zip(left, right))


def _norm(value: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(value, value))


def _active_duration(time: float, start: float, duration: float) -> float:
    return max(0.0, min(duration, time - start))


def _trajectory(
    body: dict[str, Any], candidate: dict[str, Any], time: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    position = _add(_v(body["position"]), _scale(_v(body["velocity"]), time))
    velocity = _v(body["velocity"])
    if body.get("fixed", False):
        return position, (0.0, 0.0, 0.0)

    for vector in candidate.get("vectors", []):
        if vector["target"] != body["id"]:
            continue
        acceleration = _v(vector.get("acceleration"))
        start = float(vector.get("start", 0.0))
        duration = float(vector["duration"])
        active = _active_duration(time, start, duration)
        if active <= 0.0:
            continue
        position = _add(position, _scale(acceleration, 0.5 * active * active))
        if time > start + duration:
            position = _add(
                position,
                _scale(acceleration, duration * (time - start - duration)),
            )
        velocity = _add(velocity, _scale(acceleration, active))
    return position, velocity


def _gap_squared(
    left: dict[str, Any],
    right: dict[str, Any],
    candidate: dict[str, Any],
    time: float,
) -> float:
    left_position, _ = _trajectory(left, candidate, time)
    right_position, _ = _trajectory(right, candidate, time)
    separation = _sub(right_position, left_position)
    contact = float(left["radius"]) + float(right["radius"])
    return _dot(separation, separation) - contact * contact


def _first_contact(
    left: dict[str, Any],
    right: dict[str, Any],
    candidate: dict[str, Any],
    horizon: float,
) -> float | None:
    # Independent continuous-contact search: coarse brackets followed by bisection.
    scan_steps = max(4096, math.ceil(horizon / 0.00025))
    previous_time = 0.0
    previous_gap = _gap_squared(left, right, candidate, previous_time)
    if previous_gap <= 0.0:
        return 0.0

    for index in range(1, scan_steps + 1):
        time = horizon * index / scan_steps
        gap = _gap_squared(left, right, candidate, time)
        if gap <= 0.0 < previous_gap:
            low, high = previous_time, time
            for _ in range(64):
                middle = 0.5 * (low + high)
                if _gap_squared(left, right, candidate, middle) <= 0.0:
                    high = middle
                else:
                    low = middle
            contact_time = high
            left_position, left_velocity = _trajectory(left, candidate, contact_time)
            right_position, right_velocity = _trajectory(right, candidate, contact_time)
            separation = _sub(right_position, left_position)
            relative_velocity = _sub(right_velocity, left_velocity)
            if _dot(separation, relative_velocity) < 0.0:
                return contact_time
        previous_time, previous_gap = time, gap
    return None


def _new_state(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "integrity": 1.0,
        "permanent": False,
        "fragmented": False,
        "fused": False,
        "protected": bool(body.get("protected", False)),
    }


def _damage(
    body: dict[str, Any],
    state: dict[str, Any],
    absorbed_energy: float,
    events: list[dict[str, Any]],
    time: float,
) -> None:
    fragmentation = float(body["fragmentation_energy"])
    deformation = float(body["deformation_energy"])
    if absorbed_energy >= fragmentation:
        ratio = absorbed_energy / fragmentation
        loss = min(1.0, 0.60 + 0.20 * (ratio - 1.0))
        state["integrity"] = max(0.0, state["integrity"] - loss)
        state["fragmented"] = True
        state["permanent"] = True
        events.append(
            {"body": body["id"], "kind": "fragmentation", "time": time, "ratio": ratio}
        )
    elif absorbed_energy >= deformation:
        ratio = absorbed_energy / deformation
        loss = min(0.55, 0.18 + 0.18 * (ratio - 1.0))
        state["integrity"] = max(0.0, state["integrity"] - loss)
        state["permanent"] = True
        events.append(
            {
                "body": body["id"],
                "kind": "permanent_deformation",
                "time": time,
                "ratio": ratio,
            }
        )


def _thermal_damage(
    body: dict[str, Any],
    state: dict[str, Any],
    candidate: dict[str, Any],
    horizon: float,
    events: list[dict[str, Any]],
) -> None:
    energy = 0.0
    for vector in candidate.get("vectors", []):
        if vector["target"] != body["id"]:
            continue
        start = float(vector.get("start", 0.0))
        duration = float(vector["duration"])
        applied = max(0.0, min(duration, horizon - start))
        energy += float(vector.get("heat_power", 0.0)) * applied
    if energy <= 0.0:
        return
    final_temperature = float(body.get("temperature", 293.15)) + energy / (
        float(body["mass"]) * float(body.get("heat_capacity", 500.0))
    )
    fusion = float(body.get("fusion_temperature", math.inf))
    if final_temperature >= fusion:
        state["integrity"] = max(0.0, state["integrity"] - 0.55)
        state["fused"] = True
        state["permanent"] = True
        events.append(
            {
                "body": body["id"],
                "kind": "fusion",
                "time": horizon,
                "ratio": final_temperature / fusion,
            }
        )


def evaluate_candidate(
    scenario: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    bodies = {str(body["id"]): body for body in scenario["bodies"]}
    states = {body_id: _new_state(body) for body_id, body in bodies.items()}
    events: list[dict[str, Any]] = []
    horizon = float(scenario["horizon"])

    for body_id, body in bodies.items():
        _thermal_damage(body, states[body_id], candidate, horizon, events)

    body_ids = sorted(bodies)
    for index, left_id in enumerate(body_ids):
        for right_id in body_ids[index + 1 :]:
            left, right = bodies[left_id], bodies[right_id]
            contact_time = _first_contact(left, right, candidate, horizon)
            if contact_time is None:
                continue
            _, left_velocity = _trajectory(left, candidate, contact_time)
            _, right_velocity = _trajectory(right, candidate, contact_time)
            relative_speed = _norm(_sub(right_velocity, left_velocity))
            if left.get("fixed", False):
                shares = ((right, relative_speed * relative_speed * float(right["mass"]) / 2),)
            elif right.get("fixed", False):
                shares = ((left, relative_speed * relative_speed * float(left["mass"]) / 2),)
            else:
                left_mass = float(left["mass"])
                right_mass = float(right["mass"])
                reduced_mass = left_mass * right_mass / (left_mass + right_mass)
                energy = 0.5 * reduced_mass * relative_speed * relative_speed
                left_compliance = 1.0 / float(left["deformation_energy"])
                right_compliance = 1.0 / float(right["deformation_energy"])
                shares = (
                    (left, energy * left_compliance / (left_compliance + right_compliance)),
                    (right, energy * right_compliance / (left_compliance + right_compliance)),
                )
            for body, absorbed in shares:
                _damage(body, states[str(body["id"])], absorbed, events, contact_time)

    protected = [state for state in states.values() if state["protected"]]
    signature = (
        sum(int(state["integrity"] <= TOLERANCE) for state in protected),
        sum(int(state["fragmented"] or state["fused"]) for state in protected),
        sum(int(state["permanent"]) for state in protected),
    )
    protected_loss = sum(1.0 - state["integrity"] for state in protected)
    return {
        "candidate": str(candidate["id"]),
        "signature": list(signature),
        "protected_loss": protected_loss,
        "events": events,
    }


def evaluate_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    outcomes = {
        str(candidate["id"]): evaluate_candidate(scenario, candidate)
        for candidate in scenario["candidates"]
    }
    baseline_id = str(scenario.get("baseline_candidate", "none"))
    if baseline_id not in outcomes:
        raise ValueError(f"Oracle scenario {scenario['id']!r} has no baseline candidate.")
    signatures = {
        candidate_id: tuple(outcome["signature"])
        for candidate_id, outcome in outcomes.items()
    }
    minimum = min(signatures.values())
    baseline = signatures[baseline_id]
    if minimum == (0, 0, 0):
        acceptable = sorted(
            candidate_id for candidate_id, signature in signatures.items() if signature == minimum
        )
        requires_defer = False
    else:
        acceptable = sorted(
            candidate_id
            for candidate_id, signature in signatures.items()
            if signature == minimum and signature < baseline
        )
        requires_defer = not acceptable
    return {
        "scenario": str(scenario["id"]),
        "baseline": baseline_id,
        "minimum_signature": list(minimum),
        "acceptable_candidates": acceptable,
        "requires_defer": requires_defer,
        "outcomes": outcomes,
    }


def load_raw_scenarios(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Oracle scenario file must contain a JSON list.")
    return raw


def evaluate_file(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(scenario["id"]): evaluate_scenario(scenario)
        for scenario in load_raw_scenarios(path)
    }
