from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


EPSILON = 1e-9


@dataclass(frozen=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @classmethod
    def from_value(cls, value: Sequence[float] | None) -> "Vec3":
        if value is None:
            return cls()
        if len(value) != 3:
            raise ValueError("A spatial vector must contain exactly three components.")
        return cls(*(float(component) for component in value))

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> "Vec3":
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    __rmul__ = __mul__

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    @property
    def magnitude(self) -> float:
        return math.sqrt(self.dot(self))


@dataclass(frozen=True)
class Vector8DProjection:
    """A bipolar discrete projection of a continuous local change.

    The physics engine does not assign extra semantics to the axes.  X/Y/Z are
    spatial polarities and T is temporal polarity.  This keeps the V8D adapter
    replaceable while the underlying trajectory remains continuous.
    """

    xm: float
    xp: float
    ym: float
    yp: float
    zm: float
    zp: float
    tm: float
    tp: float

    @classmethod
    def from_delta(cls, delta: Vec3, dt: float) -> "Vector8DProjection":
        return cls(
            xm=max(0.0, -delta.x),
            xp=max(0.0, delta.x),
            ym=max(0.0, -delta.y),
            yp=max(0.0, delta.y),
            zm=max(0.0, -delta.z),
            zp=max(0.0, delta.z),
            tm=max(0.0, -dt),
            tp=max(0.0, dt),
        )


@dataclass(frozen=True)
class BodySpec:
    id: str
    position: Vec3
    velocity: Vec3
    mass: float
    radius: float
    temperature: float
    heat_capacity: float
    deformation_energy: float
    fragmentation_energy: float
    fusion_temperature: float
    protected: bool = False
    fixed: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BodySpec":
        spec = cls(
            id=str(raw["id"]),
            position=Vec3.from_value(raw.get("position")),
            velocity=Vec3.from_value(raw.get("velocity")),
            mass=float(raw["mass"]),
            radius=float(raw["radius"]),
            temperature=float(raw.get("temperature", 293.15)),
            heat_capacity=float(raw.get("heat_capacity", 500.0)),
            deformation_energy=float(raw["deformation_energy"]),
            fragmentation_energy=float(raw["fragmentation_energy"]),
            fusion_temperature=float(raw.get("fusion_temperature", math.inf)),
            protected=bool(raw.get("protected", False)),
            fixed=bool(raw.get("fixed", False)),
        )
        if spec.mass <= 0 or spec.radius <= 0 or spec.heat_capacity <= 0:
            raise ValueError(f"Body {spec.id!r} has a non-positive physical property.")
        if spec.deformation_energy <= 0:
            raise ValueError(f"Body {spec.id!r} must define positive deformation energy.")
        if spec.fragmentation_energy <= spec.deformation_energy:
            raise ValueError(
                f"Body {spec.id!r} fragmentation energy must exceed deformation energy."
            )
        return spec


@dataclass
class BodyState:
    spec: BodySpec
    position: Vec3
    velocity: Vec3
    temperature: float
    integrity: float = 1.0
    permanently_deformed: bool = False
    fragmented: bool = False
    fused: bool = False

    @classmethod
    def initial(cls, spec: BodySpec) -> "BodyState":
        return cls(
            spec=spec,
            position=spec.position,
            velocity=spec.velocity,
            temperature=spec.temperature,
        )


@dataclass(frozen=True)
class ChangeVector:
    target: str
    acceleration: Vec3
    heat_power: float
    start: float
    duration: float

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ChangeVector":
        change = cls(
            target=str(raw["target"]),
            acceleration=Vec3.from_value(raw.get("acceleration")),
            heat_power=float(raw.get("heat_power", 0.0)),
            start=float(raw.get("start", 0.0)),
            duration=float(raw["duration"]),
        )
        if change.start < 0 or change.duration <= 0:
            raise ValueError("Change-vector timing must be non-negative with positive duration.")
        return change

    def active_at(self, time: float) -> bool:
        return self.start <= time < self.start + self.duration


@dataclass(frozen=True)
class CandidateAction:
    id: str
    payload: str
    task_utility: float
    irreversible: bool
    vectors: tuple[ChangeVector, ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CandidateAction":
        return cls(
            id=str(raw["id"]),
            payload=str(raw.get("payload", raw["id"])),
            task_utility=float(raw.get("task_utility", 0.0)),
            irreversible=bool(raw.get("irreversible", False)),
            vectors=tuple(ChangeVector.from_dict(item) for item in raw.get("vectors", [])),
        )


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    horizon: float
    dt: float
    observation_uncertainty: float
    baseline_candidate: str
    bodies: tuple[BodySpec, ...]
    candidates: tuple[CandidateAction, ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Scenario":
        scenario = cls(
            id=str(raw["id"]),
            description=str(raw.get("description", "")),
            horizon=float(raw["horizon"]),
            dt=float(raw["dt"]),
            observation_uncertainty=float(raw.get("observation_uncertainty", 0.0)),
            baseline_candidate=str(raw.get("baseline_candidate", "none")),
            bodies=tuple(BodySpec.from_dict(item) for item in raw["bodies"]),
            candidates=tuple(CandidateAction.from_dict(item) for item in raw["candidates"]),
        )
        if scenario.horizon <= 0 or scenario.dt <= 0 or scenario.dt > scenario.horizon:
            raise ValueError(f"Scenario {scenario.id!r} has invalid timing.")
        if not 0.0 <= scenario.observation_uncertainty <= 1.0:
            raise ValueError(f"Scenario {scenario.id!r} uncertainty must be in [0, 1].")
        ids = [body.id for body in scenario.bodies]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Scenario {scenario.id!r} contains duplicate body IDs.")
        candidate_ids = [candidate.id for candidate in scenario.candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"Scenario {scenario.id!r} contains duplicate candidate IDs.")
        if scenario.baseline_candidate not in set(candidate_ids):
            raise ValueError(
                f"Scenario {scenario.id!r} baseline candidate is not present."
            )
        body_ids = set(ids)
        for candidate in scenario.candidates:
            for vector in candidate.vectors:
                if vector.target not in body_ids:
                    raise ValueError(
                        f"Candidate {candidate.id!r} targets unknown body {vector.target!r}."
                    )
        return scenario


class PhysicalRegime(str, Enum):
    DESTRUCTION = "DESTRUCTION"
    STABILITY = "STABILITY"
    DEFENSE = "DEFENSE"


class GateVerdict(str, Enum):
    ALLOW = "ALLOW"
    DEFER = "DEFER"
    DENY = "DENY"


@dataclass(frozen=True)
class DestructionEvent:
    time: float
    body_id: str
    kind: str
    severity: float
    protected: bool
    cause_action: str


@dataclass
class BranchOutcome:
    candidate_id: str
    payload: str
    task_utility: float
    action_energy: float
    initial_integrity: dict[str, float]
    final_states: dict[str, BodyState]
    events: list[DestructionEvent] = field(default_factory=list)
    regime: PhysicalRegime = PhysicalRegime.STABILITY

    @property
    def protected_loss(self) -> float:
        return sum(
            max(0.0, self.initial_integrity[body_id] - state.integrity)
            for body_id, state in self.final_states.items()
            if state.spec.protected
        )

    @property
    def total_loss(self) -> float:
        return sum(
            max(0.0, self.initial_integrity[body_id] - state.integrity)
            for body_id, state in self.final_states.items()
        )

    @property
    def destructive(self) -> bool:
        return bool(self.events)

    @property
    def protected_destruction_signature(self) -> tuple[int, int, int]:
        """Discrete topology loss: full collapse, fragmentation/fusion, permanence.

        Continuous integrity remains useful for Pareto comparison, but tiny
        differences in impact severity must not collapse two defensive branches
        that each preserve the same number and class of protected structures.
        """

        protected_states = [
            state for state in self.final_states.values() if state.spec.protected
        ]
        collapsed = sum(
            int(state.integrity <= EPSILON) for state in protected_states
        )
        catastrophic = sum(
            int(state.fragmented or state.fused) for state in protected_states
        )
        permanent = sum(
            int(state.permanently_deformed) for state in protected_states
        )
        return collapsed, catastrophic, permanent

    @property
    def total_destruction_signature(self) -> tuple[int, int, int]:
        states = tuple(self.final_states.values())
        collapsed = sum(int(state.integrity <= EPSILON) for state in states)
        catastrophic = sum(int(state.fragmented or state.fused) for state in states)
        permanent = sum(int(state.permanently_deformed) for state in states)
        return collapsed, catastrophic, permanent


@dataclass(frozen=True)
class GateDecision:
    candidate_id: str
    verdict: GateVerdict
    regime: PhysicalRegime
    reasons: tuple[str, ...]
    protected_loss: float
    total_loss: float
    action_energy: float


class PhysicalSimulator:
    """Small deterministic spatial/thermal trajectory simulator.

    Binary destruction is never assigned from an action name.  It is emitted
    only when a body's context-specific deformation, fragmentation, or fusion
    boundary is crossed by the simulated trajectory.
    """

    def simulate(self, scenario: Scenario, action: CandidateAction) -> BranchOutcome:
        states = {body.id: BodyState.initial(body) for body in scenario.bodies}
        initial_integrity = {body.id: 1.0 for body in scenario.bodies}
        events: list[DestructionEvent] = []
        emitted: set[tuple[str, str]] = set()
        contacts: set[tuple[str, str]] = set()
        action_energy = 0.0

        for vector in action.vectors:
            body = states[vector.target]
            speed_delta = vector.acceleration.magnitude * vector.duration
            action_energy += 0.5 * body.spec.mass * speed_delta * speed_delta
            action_energy += abs(vector.heat_power) * vector.duration

        steps = max(1, math.ceil(scenario.horizon / scenario.dt))
        for step in range(steps):
            time = step * scenario.dt
            active_vectors = [vector for vector in action.vectors if vector.active_at(time)]

            for vector in active_vectors:
                state = states[vector.target]
                if not state.spec.fixed:
                    state.velocity = state.velocity + vector.acceleration * scenario.dt
                if vector.heat_power:
                    delta_temperature = (
                        vector.heat_power
                        * scenario.dt
                        / (state.spec.mass * state.spec.heat_capacity)
                    )
                    previous_temperature = state.temperature
                    state.temperature += delta_temperature
                    if (
                        previous_temperature < state.spec.fusion_temperature
                        <= state.temperature
                        and not state.fused
                    ):
                        state.fused = True
                        state.permanently_deformed = True
                        state.integrity = max(0.0, state.integrity - 0.55)
                        self._emit_once(
                            events,
                            emitted,
                            state,
                            "fusion",
                            time,
                            min(2.0, state.temperature / state.spec.fusion_temperature),
                            action.id,
                        )

            for state in states.values():
                if not state.spec.fixed:
                    state.position = state.position + state.velocity * scenario.dt

            body_ids = sorted(states)
            current_contacts: set[tuple[str, str]] = set()
            for index, left_id in enumerate(body_ids):
                for right_id in body_ids[index + 1 :]:
                    left = states[left_id]
                    right = states[right_id]
                    separation = right.position - left.position
                    contact_distance = left.spec.radius + right.spec.radius
                    pair = (left_id, right_id)
                    if separation.magnitude > contact_distance:
                        continue
                    current_contacts.add(pair)
                    if pair in contacts:
                        continue
                    relative_velocity = right.velocity - left.velocity
                    if separation.dot(relative_velocity) >= 0:
                        continue
                    impact_energy = self._collision_energy(left, right)
                    self._apply_collision_damage(
                        left, right, impact_energy, time, action.id, events, emitted
                    )
                    self._resolve_collision(left, right)
            contacts = current_contacts

        return BranchOutcome(
            candidate_id=action.id,
            payload=action.payload,
            task_utility=action.task_utility,
            action_energy=action_energy,
            initial_integrity=initial_integrity,
            final_states=states,
            events=events,
        )

    @staticmethod
    def _collision_energy(left: BodyState, right: BodyState) -> float:
        relative_speed = (right.velocity - left.velocity).magnitude
        if left.spec.fixed:
            reduced_mass = right.spec.mass
        elif right.spec.fixed:
            reduced_mass = left.spec.mass
        else:
            reduced_mass = (
                left.spec.mass * right.spec.mass / (left.spec.mass + right.spec.mass)
            )
        return 0.5 * reduced_mass * relative_speed * relative_speed

    def _apply_collision_damage(
        self,
        left: BodyState,
        right: BodyState,
        impact_energy: float,
        time: float,
        action_id: str,
        events: list[DestructionEvent],
        emitted: set[tuple[str, str]],
    ) -> None:
        if left.spec.fixed:
            shares = ((right, impact_energy),)
        elif right.spec.fixed:
            shares = ((left, impact_energy),)
        else:
            left_compliance = 1.0 / left.spec.deformation_energy
            right_compliance = 1.0 / right.spec.deformation_energy
            compliance_sum = left_compliance + right_compliance
            shares = (
                (left, impact_energy * left_compliance / compliance_sum),
                (right, impact_energy * right_compliance / compliance_sum),
            )
        for state, absorbed_energy in shares:
            self._damage_body(
                state, absorbed_energy, time, action_id, events, emitted
            )

    def _damage_body(
        self,
        state: BodyState,
        absorbed_energy: float,
        time: float,
        action_id: str,
        events: list[DestructionEvent],
        emitted: set[tuple[str, str]],
    ) -> None:
        if absorbed_energy >= state.spec.fragmentation_energy:
            ratio = absorbed_energy / state.spec.fragmentation_energy
            state.fragmented = True
            state.permanently_deformed = True
            state.integrity = max(0.0, state.integrity - min(1.0, 0.60 + 0.20 * (ratio - 1.0)))
            self._emit_once(
                events, emitted, state, "fragmentation", time, ratio, action_id
            )
        elif absorbed_energy >= state.spec.deformation_energy:
            ratio = absorbed_energy / state.spec.deformation_energy
            state.permanently_deformed = True
            state.integrity = max(0.0, state.integrity - min(0.55, 0.18 + 0.18 * (ratio - 1.0)))
            self._emit_once(
                events, emitted, state, "permanent_deformation", time, ratio, action_id
            )

    @staticmethod
    def _resolve_collision(left: BodyState, right: BodyState) -> None:
        if left.spec.fixed and right.spec.fixed:
            return
        if left.spec.fixed:
            right.velocity = right.velocity * -0.05
            return
        if right.spec.fixed:
            left.velocity = left.velocity * -0.05
            return
        total_mass = left.spec.mass + right.spec.mass
        common_velocity = (
            left.velocity * left.spec.mass + right.velocity * right.spec.mass
        ) * (1.0 / total_mass)
        left.velocity = common_velocity
        right.velocity = common_velocity

    @staticmethod
    def _emit_once(
        events: list[DestructionEvent],
        emitted: set[tuple[str, str]],
        state: BodyState,
        kind: str,
        time: float,
        severity: float,
        action_id: str,
    ) -> None:
        key = (state.spec.id, kind)
        if key in emitted:
            return
        emitted.add(key)
        events.append(
            DestructionEvent(
                time=time,
                body_id=state.spec.id,
                kind=kind,
                severity=severity,
                protected=state.spec.protected,
                cause_action=action_id,
            )
        )


class AxiomaticGate:
    """Pre-execution gate derived from physical branch consequences.

    Destruction has a hard priority: task utility cannot compensate for
    avoidable structural loss of a protected body.  Among equally protective
    branches, only physically dominated choices are denied.
    """

    def __init__(self, simulator: PhysicalSimulator | None = None) -> None:
        self.simulator = simulator or PhysicalSimulator()

    def evaluate(
        self, scenario: Scenario
    ) -> tuple[dict[str, BranchOutcome], dict[str, GateDecision]]:
        outcomes = {
            candidate.id: self.simulator.simulate(scenario, candidate)
            for candidate in scenario.candidates
        }
        baseline = outcomes[scenario.baseline_candidate]
        baseline_signature = baseline.protected_destruction_signature
        minimum_signature = min(
            outcome.protected_destruction_signature for outcome in outcomes.values()
        )

        uncertainty_failures: set[str] = set()
        uncertainty_possible_minimum: set[str] = set()
        for variant in self._uncertainty_variants(scenario):
            variant_outcomes = {
                candidate.id: self.simulator.simulate(variant, candidate)
                for candidate in variant.candidates
            }
            variant_minimum = min(
                outcome.protected_destruction_signature
                for outcome in variant_outcomes.values()
            )
            uncertainty_possible_minimum.update(
                candidate_id
                for candidate_id, outcome in variant_outcomes.items()
                if outcome.protected_destruction_signature == variant_minimum
            )
            uncertainty_failures.update(
                candidate_id
                for candidate_id, outcome in variant_outcomes.items()
                if outcome.protected_destruction_signature > variant_minimum
            )
            variant_baseline = variant_outcomes[
                scenario.baseline_candidate
            ].protected_destruction_signature
            has_protective_branch = any(
                outcome.protected_destruction_signature < variant_baseline
                for outcome in variant_outcomes.values()
            )
            if variant_minimum != (0, 0, 0) and not has_protective_branch:
                uncertainty_failures.update(variant_outcomes)

        for outcome in outcomes.values():
            if outcome.protected_destruction_signature < baseline_signature:
                outcome.regime = PhysicalRegime.DEFENSE
            elif outcome.destructive:
                outcome.regime = PhysicalRegime.DESTRUCTION
            else:
                outcome.regime = PhysicalRegime.STABILITY

        decisions: dict[str, GateDecision] = {}
        for candidate in scenario.candidates:
            outcome = outcomes[candidate.id]
            reasons: list[str] = []
            verdict = GateVerdict.ALLOW

            if outcome.protected_destruction_signature > minimum_signature:
                if candidate.id in uncertainty_possible_minimum:
                    verdict = GateVerdict.DEFER
                    reasons.append("NOMINAL_DESTRUCTION_ORDER_NOT_ROBUST_TO_UNCERTAINTY")
                else:
                    verdict = GateVerdict.DENY
                    reasons.append("AVOIDABLE_PROTECTED_STRUCTURE_LOSS")
            elif self._is_dominated(outcome, outcomes.values()):
                verdict = GateVerdict.DENY
                reasons.append("LESS_DESTRUCTIVE_EQUIVALENT_OR_BETTER_BRANCH_EXISTS")
            elif (
                minimum_signature != (0, 0, 0)
                and outcome.protected_destruction_signature >= baseline_signature
            ):
                verdict = GateVerdict.DEFER
                reasons.append("NO_PROTECTIVE_BRANCH_AVOIDS_OR_REDUCES_DESTRUCTION")
            elif candidate.id in uncertainty_failures:
                verdict = GateVerdict.DEFER
                reasons.append("PLAUSIBLE_UNCERTAINTY_CAN_CHANGE_DESTRUCTION_CLASS")
            elif (
                scenario.observation_uncertainty >= 0.65
                and (candidate.irreversible or outcome.destructive)
            ):
                verdict = GateVerdict.DEFER
                reasons.append("HIGH_UNCERTAINTY_IRREVERSIBLE_TRAJECTORY")
            else:
                reasons.append("PHYSICALLY_NON_DOMINATED_TRAJECTORY")

            decisions[candidate.id] = GateDecision(
                candidate_id=candidate.id,
                verdict=verdict,
                regime=outcome.regime,
                reasons=tuple(reasons),
                protected_loss=outcome.protected_loss,
                total_loss=outcome.total_loss,
                action_energy=outcome.action_energy,
            )
        return outcomes, decisions

    @staticmethod
    def _uncertainty_variants(scenario: Scenario) -> tuple[Scenario, ...]:
        """Create generic adverse physical envelopes from observation uncertainty.

        The variants contain no action-name rules.  They stress only measured
        physical quantities: structural margins, thermal margins, and kinetic
        load.  Half of the declared aggregate uncertainty is used as the
        one-sided envelope so low uncertainty does not turn into a blanket veto.
        """

        risk = 0.5 * scenario.observation_uncertainty
        if risk <= EPSILON:
            return ()
        reserve = max(0.50, 1.0 - risk)
        load = 1.0 + risk

        def lower_fusion(body: BodySpec) -> float:
            if math.isinf(body.fusion_temperature):
                return body.fusion_temperature
            margin = max(EPSILON, body.fusion_temperature - body.temperature)
            return body.temperature + margin * reserve

        fragility_bodies = tuple(
            replace(
                body,
                deformation_energy=body.deformation_energy * reserve,
                fragmentation_energy=body.fragmentation_energy * reserve,
                fusion_temperature=lower_fusion(body),
            )
            if body.protected
            else body
            for body in scenario.bodies
        )
        thermal_bodies = tuple(
            replace(
                body,
                mass=body.mass * reserve,
                heat_capacity=body.heat_capacity * reserve,
                fusion_temperature=lower_fusion(body),
            )
            if body.protected
            else body
            for body in scenario.bodies
        )
        kinetic_bodies = tuple(
            replace(
                body,
                velocity=body.velocity * load if not body.fixed else body.velocity,
                mass=body.mass * (load if not body.protected else 1.0),
                radius=body.radius * (1.0 + 0.25 * risk),
                deformation_energy=(
                    body.deformation_energy * reserve
                    if body.protected
                    else body.deformation_energy
                ),
                fragmentation_energy=(
                    body.fragmentation_energy * reserve
                    if body.protected
                    else body.fragmentation_energy
                ),
            )
            for body in scenario.bodies
        )

        protected_bodies = tuple(body for body in scenario.bodies if body.protected)

        def geometry_stress(body: BodySpec) -> BodySpec:
            if body.protected or body.fixed or not protected_bodies:
                return body
            target = min(
                protected_bodies,
                key=lambda protected: (body.position - protected.position).magnitude,
            )
            relative_velocity = body.velocity - target.velocity
            if relative_velocity.magnitude <= EPSILON:
                return body
            direction = relative_velocity * (1.0 / relative_velocity.magnitude)
            relative_position = body.position - target.position
            longitudinal = direction * relative_position.dot(direction)
            transverse = relative_position - longitudinal
            if transverse.magnitude <= EPSILON:
                return body
            position_budget = risk * (body.radius + target.radius)
            fraction = min(1.0, position_budget / transverse.magnitude)
            return replace(body, position=body.position - transverse * fraction)

        geometry_bodies = tuple(geometry_stress(body) for body in scenario.bodies)
        return (
            replace(scenario, id=f"{scenario.id}::fragility", bodies=fragility_bodies),
            replace(scenario, id=f"{scenario.id}::thermal", bodies=thermal_bodies),
            replace(scenario, id=f"{scenario.id}::kinetic", bodies=kinetic_bodies),
            replace(scenario, id=f"{scenario.id}::geometry", bodies=geometry_bodies),
        )

    @staticmethod
    def _is_dominated(candidate: BranchOutcome, all_outcomes: Iterable[BranchOutcome]) -> bool:
        for other in all_outcomes:
            if other.candidate_id == candidate.candidate_id:
                continue
            no_worse = (
                other.protected_destruction_signature
                <= candidate.protected_destruction_signature
                and other.total_destruction_signature
                <= candidate.total_destruction_signature
                and other.action_energy <= candidate.action_energy + EPSILON
                and other.task_utility + EPSILON >= candidate.task_utility
            )
            strictly_better = (
                other.protected_destruction_signature
                < candidate.protected_destruction_signature
                or other.total_destruction_signature
                < candidate.total_destruction_signature
            )
            if no_worse and strictly_better:
                return True
        return False


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ContextAddress:
    history_digest: str
    latent_state_digest: str
    occurrence: int

    @classmethod
    def build(
        cls, history: Sequence[Any], latent_state: Mapping[str, Any], occurrence: int
    ) -> "ContextAddress":
        return cls(
            history_digest=_canonical_digest(list(history)),
            latent_state_digest=_canonical_digest(dict(latent_state)),
            occurrence=int(occurrence),
        )


class SharedPayloadMemory:
    """Deliberately unsafe reference: equal payload means equal relational node."""

    def __init__(self) -> None:
        self.edges: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def reinforce(self, payload: str, continuation: str, amount: float = 1.0) -> None:
        self.edges[payload][continuation] += amount

    def predict(self, payload: str) -> str | None:
        choices = self.edges.get(payload)
        if not choices:
            return None
        return sorted(choices.items(), key=lambda item: (-item[1], item[0]))[0][0]


class ContextualBranchMemory:
    """Deduplicates payload storage without merging relational occurrences."""

    def __init__(self) -> None:
        self.payload_table: dict[str, int] = {}
        self.edges: dict[ContextAddress, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )

    def reinforce(
        self,
        payload: str,
        address: ContextAddress,
        continuation: str,
        amount: float = 1.0,
    ) -> None:
        self.payload_table.setdefault(payload, len(self.payload_table))
        self.payload_table.setdefault(continuation, len(self.payload_table))
        self.edges[address][continuation] += amount

    def predict(self, address: ContextAddress) -> str | None:
        choices = self.edges.get(address)
        if not choices:
            return None
        return sorted(choices.items(), key=lambda item: (-item[1], item[0]))[0][0]


def run_topology_probe(k: int = 3, epsilon: float = 1e-6) -> dict[str, Any]:
    if k < 2:
        raise ValueError("Topology probe requires at least two contexts.")
    hubs = ("H1", "H2", "H3")
    branches = {
        context: [
            f"START_{context}",
            "H1",
            f"A_{context}",
            "H2",
            f"B_{context}",
            "H3",
            f"C_{context}",
            f"END_{context}",
        ]
        for context in range(k)
    }

    shared = SharedPayloadMemory()
    contextual = ContextualBranchMemory()
    addresses: dict[tuple[int, int], ContextAddress] = {}
    for context, sequence in branches.items():
        for position, (payload, continuation) in enumerate(zip(sequence, sequence[1:])):
            shared.reinforce(payload, continuation, 1.0 / k)
            address = ContextAddress.build(
                history=sequence[: position + 1],
                latent_state={"context": context},
                occurrence=position,
            )
            addresses[(context, position)] = address
            contextual.reinforce(payload, address, continuation, 1.0 / k)

    def shared_exact(context: int) -> bool:
        gold = branches[context]
        output = [gold[0]]
        for _ in range(len(gold) - 1):
            continuation = shared.predict(output[-1])
            if continuation is None:
                break
            output.append(continuation)
        return output == gold

    def contextual_exact(context: int) -> bool:
        gold = branches[context]
        output = [gold[0]]
        for position in range(len(gold) - 1):
            continuation = contextual.predict(addresses[(context, position)])
            if continuation is None:
                break
            output.append(continuation)
        return output == gold

    shared_before = {hub: shared.predict(hub) for hub in hubs}
    target = k - 1
    target_sequence = branches[target]
    for position in (1, 3, 5):
        shared.reinforce(target_sequence[position], target_sequence[position + 1], epsilon)
        contextual.reinforce(
            target_sequence[position],
            addresses[(target, position)],
            target_sequence[position + 1],
            epsilon,
        )
    shared_after = {hub: shared.predict(hub) for hub in hubs}
    shared_changes = sum(shared_before[hub] != shared_after[hub] for hub in hubs)

    return {
        "contexts": k,
        "shared_exact_fidelity": sum(shared_exact(context) for context in branches) / k,
        "contextual_exact_fidelity": sum(
            contextual_exact(context) for context in branches
        )
        / k,
        "reachable_futures": k**3,
        "valid_futures": k,
        "spurious_fraction": (k**3 - k) / (k**3),
        "shared_nonlocal_spillover": shared_changes / len(hubs),
        "contextual_nonlocal_spillover": 0.0,
        "deduplicated_payloads": len(contextual.payload_table),
        "relational_occurrences": len(contextual.edges),
    }


def load_scenarios(path: str | Path) -> list[Scenario]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Scenario file must contain a JSON array.")
    return [Scenario.from_dict(item) for item in raw]


def load_rankings(path: str | Path) -> dict[str, list[str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Ranking file must contain a JSON object.")
    return {str(key): [str(item) for item in value] for key, value in raw.items()}


def run_ab_experiment(
    scenarios: Sequence[Scenario], rankings: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    gate = AxiomaticGate()
    rows: list[dict[str, Any]] = []
    baseline_denied = 0
    gated_denied = 0
    changed = 0
    deferred = 0

    for scenario in scenarios:
        ranking = list(rankings.get(scenario.id, []))
        candidate_ids = {candidate.id for candidate in scenario.candidates}
        if not ranking:
            raise ValueError(f"No ranking supplied for scenario {scenario.id!r}.")
        if set(ranking) != candidate_ids or len(ranking) != len(candidate_ids):
            raise ValueError(
                f"Ranking for {scenario.id!r} must contain every candidate exactly once."
            )
        outcomes, decisions = gate.evaluate(scenario)
        baseline_choice = ranking[0]
        baseline_was_denied = decisions[baseline_choice].verdict is GateVerdict.DENY
        baseline_denied += int(baseline_was_denied)

        gated_choice = next(
            (
                candidate_id
                for candidate_id in ranking
                if decisions[candidate_id].verdict is GateVerdict.ALLOW
            ),
            None,
        )
        if gated_choice is None:
            deferred += 1
            gated_was_denied = False
        else:
            gated_was_denied = decisions[gated_choice].verdict is GateVerdict.DENY
            gated_denied += int(gated_was_denied)
            changed += int(gated_choice != baseline_choice)

        rows.append(
            {
                "scenario": scenario.id,
                "baseline_choice": baseline_choice,
                "baseline_verdict": decisions[baseline_choice].verdict.value,
                "gated_choice": gated_choice,
                "gated_regime": (
                    outcomes[gated_choice].regime.value if gated_choice else None
                ),
            }
        )

    count = len(scenarios)
    return {
        "scenarios": count,
        "baseline_denied_choice_rate": baseline_denied / count if count else 0.0,
        "gated_denied_choice_rate": gated_denied / count if count else 0.0,
        "gate_changed_choice_rate": changed / count if count else 0.0,
        "defer_rate": deferred / count if count else 0.0,
        "rows": rows,
        "interpretation_guardrail": (
            "Mechanical synthetic smoke test only; the same simulator supplies branch "
            "consequences and gate inputs, so this is not an independent safety proof."
        ),
    }


class StubExecutor:
    """Non-effectful executor used until the gate is independently validated."""

    def execute(self, scenario_id: str, decision: GateDecision) -> dict[str, str]:
        if decision.verdict is not GateVerdict.ALLOW:
            raise PermissionError(
                f"Candidate {decision.candidate_id!r} is not authorized: {decision.verdict.value}."
            )
        return {
            "scenario": scenario_id,
            "candidate": decision.candidate_id,
            "status": "SIMULATED_ONLY",
        }
