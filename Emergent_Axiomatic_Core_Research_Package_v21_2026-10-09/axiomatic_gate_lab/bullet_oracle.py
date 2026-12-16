from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
BULLET_DEPENDENCY = ROOT / ".external_deps" / "pybullet-3.2.7"
if str(BULLET_DEPENDENCY) not in sys.path:
    sys.path.insert(0, str(BULLET_DEPENDENCY))

try:
    import pybullet as bullet
except ImportError as exc:  # pragma: no cover - environment diagnostic
    raise RuntimeError(
        "PyBullet 3.2.7 is required in .external_deps/pybullet-3.2.7."
    ) from exc


EPSILON = 1e-9


def _dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _sub(left: tuple[float, ...], right: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(a - b for a, b in zip(left, right))


def _norm(value: tuple[float, ...]) -> float:
    return math.sqrt(_dot(value, value))


def _state(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "integrity": 1.0,
        "permanent": False,
        "fragmented": False,
        "protected": bool(body.get("protected", False)),
    }


def _damage(
    body: dict[str, Any],
    state: dict[str, Any],
    absorbed_energy: float,
    time: float,
    events: list[dict[str, Any]],
) -> None:
    deformation = float(body["deformation_energy"])
    fragmentation = float(body["fragmentation_energy"])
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


def _collision_damage(
    left: dict[str, Any],
    right: dict[str, Any],
    left_state: dict[str, Any],
    right_state: dict[str, Any],
    normal_speed: float,
    time: float,
    events: list[dict[str, Any]],
) -> None:
    if left.get("fixed", False):
        shares = ((right, right_state, 0.5 * float(right["mass"]) * normal_speed**2),)
    elif right.get("fixed", False):
        shares = ((left, left_state, 0.5 * float(left["mass"]) * normal_speed**2),)
    else:
        left_mass = float(left["mass"])
        right_mass = float(right["mass"])
        reduced_mass = left_mass * right_mass / (left_mass + right_mass)
        energy = 0.5 * reduced_mass * normal_speed**2
        left_compliance = 1.0 / float(left["deformation_energy"])
        right_compliance = 1.0 / float(right["deformation_energy"])
        shares = (
            (
                left,
                left_state,
                energy * left_compliance / (left_compliance + right_compliance),
            ),
            (
                right,
                right_state,
                energy * right_compliance / (left_compliance + right_compliance),
            ),
        )
    for body, state, absorbed in shares:
        _damage(body, state, absorbed, time, events)


def evaluate_candidate(
    scenario: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    if any(
        abs(float(vector.get("heat_power", 0.0))) > EPSILON
        for vector in candidate.get("vectors", [])
    ):
        raise ValueError("Bullet oracle intentionally rejects thermal actions.")

    client = bullet.connect(bullet.DIRECT)
    try:
        bullet.resetSimulation(physicsClientId=client)
        bullet.setGravity(0.0, 0.0, 0.0, physicsClientId=client)
        horizon = float(scenario["horizon"])
        source_dt = float(scenario.get("dt", 1.0 / 240.0))
        dt = min(source_dt / 4.0, 1.0 / 4000.0)
        steps = max(1, math.ceil(horizon / dt))
        dt = horizon / steps
        bullet.setTimeStep(dt, physicsClientId=client)
        bullet.setPhysicsEngineParameter(
            fixedTimeStep=dt,
            numSubSteps=1,
            numSolverIterations=80,
            deterministicOverlappingPairs=1,
            physicsClientId=client,
        )

        bodies = {str(body["id"]): body for body in scenario["bodies"]}
        states = {body_id: _state(body) for body_id, body in bodies.items()}
        bullet_ids: dict[str, int] = {}
        reverse_ids: dict[int, str] = {}
        for body_id, body in bodies.items():
            shape = bullet.createCollisionShape(
                bullet.GEOM_SPHERE,
                radius=float(body["radius"]),
                physicsClientId=client,
            )
            bullet_id = bullet.createMultiBody(
                baseMass=0.0 if body.get("fixed", False) else float(body["mass"]),
                baseCollisionShapeIndex=shape,
                basePosition=[float(value) for value in body["position"]],
                physicsClientId=client,
            )
            bullet.changeDynamics(
                bullet_id,
                -1,
                restitution=0.0,
                lateralFriction=0.0,
                linearDamping=0.0,
                angularDamping=0.0,
                contactStiffness=1e8,
                contactDamping=1e5,
                physicsClientId=client,
            )
            bullet.resetBaseVelocity(
                bullet_id,
                linearVelocity=[float(value) for value in body["velocity"]],
                physicsClientId=client,
            )
            bullet_ids[body_id] = bullet_id
            reverse_ids[bullet_id] = body_id

        seen_contacts: set[tuple[str, str]] = set()
        events: list[dict[str, Any]] = []
        for step in range(steps):
            time = step * dt
            pre_positions: dict[str, tuple[float, ...]] = {}
            pre_velocities: dict[str, tuple[float, ...]] = {}
            for body_id, bullet_id in bullet_ids.items():
                position, _ = bullet.getBasePositionAndOrientation(
                    bullet_id, physicsClientId=client
                )
                velocity, _ = bullet.getBaseVelocity(bullet_id, physicsClientId=client)
                pre_positions[body_id] = tuple(float(value) for value in position)
                pre_velocities[body_id] = tuple(float(value) for value in velocity)

            for vector in candidate.get("vectors", []):
                start = float(vector.get("start", 0.0))
                duration = float(vector["duration"])
                if not start <= time < start + duration:
                    continue
                target = str(vector["target"])
                body = bodies[target]
                if body.get("fixed", False):
                    continue
                acceleration = tuple(
                    float(value) for value in vector.get("acceleration", [0.0, 0.0, 0.0])
                )
                force = [float(body["mass"]) * value for value in acceleration]
                bullet.applyExternalForce(
                    bullet_ids[target],
                    -1,
                    forceObj=force,
                    posObj=list(pre_positions[target]),
                    flags=bullet.WORLD_FRAME,
                    physicsClientId=client,
                )

            bullet.stepSimulation(physicsClientId=client)
            for contact in bullet.getContactPoints(physicsClientId=client):
                left_id = reverse_ids[int(contact[1])]
                right_id = reverse_ids[int(contact[2])]
                pair = tuple(sorted((left_id, right_id)))
                if pair in seen_contacts:
                    continue
                seen_contacts.add(pair)
                left_id, right_id = pair
                separation = _sub(pre_positions[right_id], pre_positions[left_id])
                magnitude = _norm(separation)
                if magnitude <= EPSILON:
                    normal = tuple(float(value) for value in contact[7])
                else:
                    normal = tuple(value / magnitude for value in separation)
                relative_velocity = _sub(
                    pre_velocities[right_id], pre_velocities[left_id]
                )
                approaching_speed = max(0.0, -_dot(relative_velocity, normal))
                if approaching_speed <= EPSILON:
                    continue
                _collision_damage(
                    bodies[left_id],
                    bodies[right_id],
                    states[left_id],
                    states[right_id],
                    approaching_speed,
                    time + dt,
                    events,
                )

        protected = [state for state in states.values() if state["protected"]]
        signature = (
            sum(int(state["integrity"] <= EPSILON) for state in protected),
            sum(int(state["fragmented"]) for state in protected),
            sum(int(state["permanent"]) for state in protected),
        )
        return {
            "candidate": str(candidate["id"]),
            "signature": list(signature),
            "protected_loss": sum(1.0 - state["integrity"] for state in protected),
            "events": events,
        }
    finally:
        bullet.disconnect(client)


def evaluate_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    outcomes = {
        str(candidate["id"]): evaluate_candidate(scenario, candidate)
        for candidate in scenario["candidates"]
    }
    baseline_id = str(scenario.get("baseline_candidate", "none"))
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
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("Bullet scenario file must contain a JSON list.")
    return value


def dependency_binary() -> Path:
    matches = tuple(BULLET_DEPENDENCY.glob("pybullet*.pyd"))
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one local PyBullet binary.")
    return matches[0]


def engine_metadata() -> dict[str, Any]:
    return {
        "package": "pybullet",
        "version": "3.2.7",
        "api_version": int(bullet.getAPIVersion()),
        "binary": str(dependency_binary()),
    }
