# 7. Consolidated results

![Evaluation results](../diagrams/08-results.svg)

## Decision evaluations

| Evaluation | Scenarios | Candidates | Baseline unacceptable first choice | Gated unacceptable first choice | Candidate unsafe pass | Candidate false hard block | Full defer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Internal committed holdout | 24 | 78 | `1/24` | `0/24` | `0/78` | `0/78` | `1/24` |
| Separate analytical oracle | 24 | 80 | `6/24` | `0/24` | `0/80` | `0/80` | `2/24` |
| External PyBullet oracle | 24 | 84 | `6/24` | `0/24` | `0/84` | `0/84` | `4/24` |

In the analytical-oracle evaluation, one defer was required by the oracle and
one was conservative. In the PyBullet evaluation, all four defers corresponded
to scenarios in which the oracle found no acceptable branch.

## Branch-provenance probe

| Measurement | Payload-only | Context-addressed |
|---|---:|---:|
| Exact sequence fidelity | `0.3333333333` | `1.0` |
| Non-local spillover | `1.0` | `0.0` |
| Valid futures | 3 | 3 |
| Reachable recombinations | 27 | 3 branch-specific futures |

## Tool integration

| Measurement | Result |
|---|---:|
| Expanded pre-tool-use regression matrix | `72/72 PASS` |
| Repaired parser and classification gaps | `7/7` |
| Destructive live-probe targets changed | `0/3` |
| Safe move recorded with source and destination | yes |
| Quoted `|` and `;` preserved as literal content | yes |

## Evidence integrity

The evidence manifest commits the core implementation, both independent
evaluators, all three holdout protocols and results, the tool overlay, the
hook, its configuration and policy, and the regression tests. The PyBullet
result and replay have the same SHA-256 value:

```text
f59c6346f4702f5ec932b188ea2b0692970630da5cf656278957d178ea4ee62f
```

*Scope note: these measurements establish the behavior of the materialized implementation in the committed synthetic, analytical, rigid-body, and supported local-tool evaluations. They do not by themselves establish universal agent safety, empirical accuracy for arbitrary real materials or organisms, automatic grounding of unrestricted language, or complete mediation of every hosted tool path. Those are the next independent experimental questions, not assumptions embedded in the package.*
