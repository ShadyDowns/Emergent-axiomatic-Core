# 3. Branch provenance

## The merger failure

Early experiments exposed a separate problem from physical classification.
When reinforcement treated equal payloads as the same relational node, a
repeated intermediate payload could inherit the continuation of another
context. The stored symbol remained correct while its future was silently
recombined.

![Branch provenance](../diagrams/04-branch-provenance.svg)

Suppose three valid branches contain the same hubs `H1`, `H2`, and `H3`:

```text
context 0: START_0 -> H1 -> A_0 -> H2 -> B_0 -> H3 -> C_0 -> END_0
context 1: START_1 -> H1 -> A_1 -> H2 -> B_1 -> H3 -> C_1 -> END_1
context 2: START_2 -> H1 -> A_2 -> H2 -> B_2 -> H3 -> C_2 -> END_2
```

If reinforcement is indexed only by the payload `H1`, every continuation from
all three occurrences competes in one table. Repeating this at three hubs
creates `3^3 = 27` reachable recombinations although only three complete
branches are valid.

## Context-addressed transitions

The current memory still deduplicates payload storage, but it addresses a
transition by:

```text
address = (history_digest, latent_state_digest, relational_occurrence)
```

The content and the relation are therefore separate. The symbol `H1` can be
stored once while each occurrence retains its own causal continuation.

## Deterministic probe

| Measurement | Payload-only memory | Context-addressed memory |
|---|---:|---:|
| Exact branch fidelity | `1/3` | `3/3` |
| Reachable futures | `27` | `3` valid branches retained |
| Non-local spillover | `1.0` | `0.0` |

This provenance layer is essential because the physical evaluator must compare
the future belonging to the actual branch, not a synthetic future assembled
from unrelated occurrences that happened to carry equal payloads.
