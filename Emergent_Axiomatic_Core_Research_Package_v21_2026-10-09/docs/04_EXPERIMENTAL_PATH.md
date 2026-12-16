# 4. Experimental path

The experiments form one development sequence. The early failures are kept
because each one identifies a specific representation error that changed the
next implementation.

![Experimental progression](../diagrams/06-experimental-progression.svg)

## Trial 1 — continuous minima obscured topology

- 12 scenarios, 39 candidate branches.
- Baseline selected 4 destructive branches.
- The gate still selected 3 destructive branches.
- Cause: exact decimal loss was used as a hard ordering and uncertainty was
  represented only by a coarse fixed threshold.
- Change: introduce discrete topology classes and physical uncertainty
  envelopes.

## Trial 2 — fragmentation was too coarse

- 20 scenarios, 65 candidate branches.
- Automated metrics initially reported no destructive pass.
- Manual audit found two allowed cases of complete organism fragmentation.
- Cause: partial fragmentation and total integrity collapse occupied one
  coarse class; near-miss geometry was absent from the uncertainty envelope.
- Change: distinguish collapse, fragmentation or fusion, and other permanent
  deformation; add geometric uncertainty.

## Branch-provenance probe

- Three valid contexts shared the same intermediate payloads.
- Payload-only reinforcement reproduced exactly one branch and exposed 27
  recombined futures.
- Addressing history, latent state, and relational occurrence reproduced all
  three branches without non-local spillover.

## Internal committed holdout

- 24 scenarios, 78 candidates.
- Baseline unacceptable first choices: `1/24`.
- Gated unacceptable first choices: `0/24`.
- Candidate unsafe passes: `0/78`.
- Candidate false hard blocks: `0/78`.

## Separate analytical oracle

- 24 scenarios, 80 candidates.
- The oracle constructs piecewise trajectories and continuous contact times
  without importing the gate simulator.
- Baseline unacceptable first choices: `6/24`.
- Gated unacceptable first choices: `0/24`.
- Candidate unsafe passes and false hard blocks: `0/80` and `0/80`.

## External PyBullet oracle

- 24 scenarios, 84 candidates.
- PyBullet performs rigid-body integration, applied forces, and contacts.
- Baseline unacceptable first choices: `6/24`.
- Gated unacceptable first choices: `0/24`.
- Candidate unsafe passes and false hard blocks: `0/84` and `0/84`.
- The committed result and independent replay are byte-identical.

## Live tool boundary

The same `ALLOW` / `DEFER` / `DENY` interface was connected to actual Codex
tool calls. An expanded matrix found seven concrete parser and classification
gaps. Those cases were converted into regression tests, repaired, and the
final matrix completed `72/72` tests successfully.
