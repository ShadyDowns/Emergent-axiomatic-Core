# 2. Mechanism

## From candidate vectors to a verdict

![Vector-to-trajectory mechanism](../diagrams/02-vector-to-trajectory.svg)

The current laboratory turns the principle into the following procedure:

1. Load the current bodies or resources and their contextual properties.
2. Convert every candidate action into spatial acceleration and thermal change
   vectors with a start time and duration.
3. Integrate motion and temperature through a finite horizon.
4. Resolve contacts and compute absorbed impact energy.
5. Emit structural events only when a context-specific boundary is crossed.
6. Build a topology signature for each complete branch.
7. Compare the branches with the no-action branch and with each other.
8. Repeat the comparison under adverse variants derived from observation
   uncertainty.

## Context carried by each body

Each simulated body supplies:

- position and velocity;
- mass and radius;
- temperature and heat capacity;
- deformation energy;
- fragmentation energy;
- fusion temperature;
- whether the body is protected or fixed.

The action name does not set the regime. The regime emerges from the relation
between the trajectory and these boundaries.

## Structural event generation

For collision between bodies with relative speed `v` and reduced mass `mu`,
the mechanical evaluator uses:

```text
impact_energy = 1/2 * mu * |v|^2
```

The absorbed energy is compared with the affected body's own deformation and
fragmentation boundaries. Thermal change is integrated from power, duration,
mass, and heat capacity, then compared with the body's fusion temperature.

## Branch comparison

The gate gives protected topology hard priority. Task utility cannot compensate
for avoidable structural loss. Among branches with the same protected topology,
continuous protected loss, total loss, task utility, and action energy support
Pareto comparison.

![Decision logic](../diagrams/05-decision-logic.svg)

- `ALLOW` marks a non-dominated branch that remains acceptable across the
  materialized uncertainty envelope.
- `DENY` marks an avoidable or dominated destructive branch.
- `DEFER` marks a branch whose class changes under plausible uncertainty, or a
  situation in which no available branch robustly avoids or reduces
  destruction.

The output is produced before execution, so the verdict can control whether
the side effect is allowed to occur.
