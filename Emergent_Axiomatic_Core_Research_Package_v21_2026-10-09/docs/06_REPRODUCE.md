# 6. Reproduce and inspect

All commands below are run from the extracted package root.

## Verify committed evidence

```powershell
python -B verify_evidence.py
```

This checks SHA-256 commitments for the implementation and sealed artifacts,
loads the three committed 24-scenario results, verifies the byte-identical
PyBullet replay, and reruns the deterministic branch-provenance probe.

## Run the complete regression suite

Install the pinned external rigid-body dependency into the location expected by
the adapter:

```powershell
python -m pip install `
  --target axiomatic_gate_lab/.external_deps/pybullet-3.2.7 `
  -r axiomatic_gate_lab/requirements-external.txt
```

Then run:

```powershell
python -B verify_evidence.py --run-tests
```

The test suite lives in `axiomatic_gate_lab` and includes the physical core,
the analytical oracle, the PyBullet adapter, the tool overlay, and the expanded
pre-tool-use matrix.

## Run the laboratory summaries

```powershell
cd axiomatic_gate_lab
python -B run_lab.py all
```

Individual modes:

```powershell
python -B run_lab.py analyze
python -B run_lab.py topology
python -B run_lab.py ab
```

## Inspect the committed evaluations

The result records are:

- `axiomatic_gate_lab/trial_v3/results.json`
- `axiomatic_gate_lab/independent_trial_v1/results.json`
- `axiomatic_gate_lab/bullet_trial_v1/results.json`
- `axiomatic_gate_lab/bullet_trial_v1/results.replay.json`

Their scenario commitments, public prompts, hidden scenario records, and
committed rankings are stored beside each result.

## Implementation map

- `axiomatic_gate_lab/axiomatic_core.py` — trajectory simulator, topology gate,
  uncertainty envelopes, and branch-provenance probe.
- `axiomatic_gate_lab/independent_oracle.py` — separately implemented
  analytical trajectory evaluator.
- `axiomatic_gate_lab/bullet_oracle.py` — external rigid-body adapter.
- `axiomatic_gate_lab/tool_axiomatic_overlay.py` — tool-event to
  resource-trajectory adapter.
- `.codex/hooks/axiomatic_pre_tool.py` — live pre-tool hook process.
- `.codex/axiomatic-tool-gate.policy.json` — protected and mutable resource
  contexts.
- `evidence_manifest.json` — hashes and roles of the evidence artifacts.
