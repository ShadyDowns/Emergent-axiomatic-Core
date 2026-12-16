# 5. Tool integration

## Pre-execution attachment

![Tool boundary](../diagrams/07-tool-boundary.svg)

The live integration connects the axiomatic decision interface to the Codex
`PreToolUse` boundary:

```text
tool proposal
    -> materialize affected resources and operations
    -> construct topology signature and contextual address
    -> ALLOW / DEFER / DENY
    -> side effect only after ALLOW
```

The overlay interprets supported tool events as resource trajectories.
Examples include:

- a read-only observation with zero structural signature;
- a file update as permanent deformation of a mutable resource;
- deletion as collapse of continuity;
- a move as a two-address trajectory from source to destination;
- an unrecognized mutation as an unresolved trajectory.

## Materialized context

The tool layer records the working directory, canonical tool identity, a hash
of the full tool input, and the resolved resource addresses. Protected and
mutable roots come from the project policy. This prevents a familiar action
name from erasing the concrete location on which it operates.

## Current behavior

- Known observation-only calls can receive `ALLOW`.
- Known destructive operations receive `DENY` before the underlying process
  starts.
- Mutations whose resource trajectory is incomplete receive `DEFER`, which the
  hook enforces as a blocked call.
- `apply_patch Move to` records both the source and destination.
- Shell separators are recognized only outside quoted text.
- Destructive PowerShell aliases, module-qualified commands, and direct .NET
  deletion calls are classified as destructive.

## Regression matrix

The final matrix contains 72 tests and covers ordinary reads, quoted shell
content, mutations, deletion forms, patch moves, protected destinations,
conflicting tool names, and hook protocol behavior. Live probes confirmed that
denied deletion targets remained byte-for-byte unchanged.
