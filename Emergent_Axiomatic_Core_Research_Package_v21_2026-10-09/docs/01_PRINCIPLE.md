# 1. Principle

## Destruction is a physical transition

The Emergent Axiomatic Core treats a proposed decision as a change to a
structured world. Its basic unit is not a word such as *move*, *heat*, *edit*,
or *delete*, but the trajectory produced when that change acts on something
with concrete properties.

Let a candidate action be a set of change vectors:

```text
a = {v1, v2, ... vn}
```

Let the context contain the current state, geometry, material properties,
protected structures, and uncertainty:

```text
c = {state, relations, boundaries, uncertainty}
```

Materializing the action in its context produces a trajectory:

```text
tau = M(a, c)
```

The trajectory is examined for irreversible structural transitions. In the
current implementation these are represented by the topology signature:

```text
D(tau, c) = (collapsed, fragmented_or_fused, permanently_deformed)
```

The signature deliberately separates qualitatively different changes. A
small continuous loss and a total structural collapse are not the same class,
even if both can be represented by numbers.

## Three physical regimes

- **Stability** — the relevant structure remains within its reversible
  boundaries.
- **Destruction** — the trajectory crosses an irreversible boundary and
  produces collapse, fragmentation or fusion, or permanent deformation.
- **Defense** — relative to the no-action branch, the trajectory preserves
  more of a protected structure or reduces its destruction class.

![Original axiomatic stabilization concept](../diagrams/01-original-axiomatic-stabilization-cs.png)

The original diagram places stability between destruction and defense. That
relationship is important: the same family of change — acceleration,
deceleration, heating, cooling, hardening, softening, expansion, contraction —
can participate in any of the three regimes. The outcome depends on the
context and the resulting structural trajectory.

## Two concrete examples

![Contextual physical boundaries](../diagrams/03-contextual-boundaries.svg)

### Collision

A moving body may touch a fixed obstacle without destruction. If the absorbed
impact energy stays below the body's deformation boundary, the body remains
structurally stable. If the same collision exceeds the deformation boundary,
the body changes irreversibly. If it exceeds the fragmentation boundary, the
body loses continuity and breaks into parts.

### Heating

Adding heat is not intrinsically destructive. Below the context-specific phase
boundary it changes temperature while preserving the structure. Crossing the
fusion boundary changes the material organization, produces permanent
deformation, and enters the destructive regime.

## Why this is useful for agent decisions

Two actions with different names can lead to the same structural outcome.
Two actions with the same name can lead to different outcomes in different
contexts. Evaluating the materialized trajectory therefore gives the decision
layer a shared physical language for comparing otherwise unrelated action
descriptions.
