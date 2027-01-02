# Which confirmed visits offer a restart state?

On four 50 ns Aib₉ paths, 19 of 27 sustained intermediate patterns
provided a restart state on the first qualifying visit. Allowing returns
gave all 27. The [lesson](../../../cookbook/restart_states.ipynb) uses
{download}`continuation.npz` from the [conventional study](continuation.md).
It needs only the compact observations and the public API.

## Apply the timing rule

Use `diagnostics.restart_candidates` with one row per uninterrupted
path and the available pairs of segment and frame. Number both from
zero. Exclude launch frames. Mark the endpoints 0 and 31 as known.
Require 101 consecutive observations on the 0.2 ps clock. For each
confirmed visit take the first saved frame on or after confirmation.
Reject it if any intervening observation leaves the pattern, even if
the same pattern returns before the saved frame. A missing next frame
has index −1. All ties at the first confirmation count as first visits.

The following counterfactual grids start at the first positive multiple
of the interval. Only the 10 ps grid represents the original schedule.
The other grids test timing on the observed sequence. They cannot
supply new positions, velocities or boxes.

| Grid (ps) | Patterns on first visit | Patterns with returns | Usable visits out of 536 |
| ---: | ---: | ---: | ---: |
| 1 | 26 | 27 | 530 |
| 2 | 26 | 27 | 524 |
| 5 | 22 | 27 | 503 |
| 10 | 19 | 27 | 468 |
| 20 | 15 | 25 | 421 |

At 10 ps, shifting the grid by 0 through 49 fine intervals changes
the first-visit count from 18 to 22 and the count including returns
from 24 to 27. Between 458 and 476 visits provide a usable state.
For the first strict-core inversion on R2 the useful offsets are
8 through 15, or 1.6 to 3.0 ps after a multiple of 10 ps. The other
42 offsets miss that first confirmed residence. These are different
views of the same event.

## Which decisions change?

Use each path separately at 1, 2, 5, 10, 20, 30, 40 and 50 ns.
Compare all saved states with a pool containing one state for each
eligible visit, including returns to endpoints. Recalculate counts
on each pool. Use selection seed `1100000 + i` for zero-based path i.
FAST uses the fraction of the five signs that match the opposite helix.
All 32 path and horizon combinations had eligible states.

| Policy | Same frame out of 32 | Same sign pattern out of 32 |
| --- | ---: | ---: |
| Uniform | 0 | 21 |
| Least counts | 2 | 3 |
| FAST | 2 | 13 |

The different pool sizes also change how a random draw maps to a
frame. The comparisons measure sensitivity of a decision, without
propagating a child. The eight horizons share observations.

## Plan a larger study

For one success per pilot and arm, use a one-sided exact paired test.
The proposed success criterion is one or more additional sustained
intermediate patterns. Assume a true gain of 0.15, require an observed
gain of at least 0.10 and adjust the 0.05 family level for four contrasts.
The first multiple of four reaching 80% probability of passing both
criteria for **one contrast** depends on the discordance assumption.

| Assumed discordance | Pilots | Decision power | Unique propagation (ns) |
| ---: | ---: | ---: | ---: |
| 0.20 | 88 | 0.824 | 176 |
| 0.30 | 132 | 0.804 | 264 |
| 0.50 | 220 | 0.802 | 440 |

These are design scenarios. Each pilot costs 2 ns including all
branches. A joint decision across contrasts needs its own power check.

```bash
python -m devtools.studies.check_restart_states
```
