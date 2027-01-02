# How much does one Aib₉ restart change?

At equal simulated time the four continued paths together found nine
new sustained sign patterns. The four restart campaigns found seven.
One pair favored the restart, two favored continuation and one tied.
There were no complete helix inversions. Four paired starts cannot
establish a strategy ranking.

Use {download}`pairs.npz` with the
[matched controls lesson](../../../cookbook/aib9_matched.ipynb).
It reads the compact data without OpenMM or platform checkpoints.

## Fixed budget and restart rule

Use four matched [100 ps states](stability.md) at 500 K and 1 bar.
Each fresh path starts with its original positions, velocities and box
and a new integrator and barostat seed. Run a 1 ns pilot, then continue
it for 1 ns. Separately restart one 1 ns child from a uniform draw over
that pilot's 100 post-launch full states spaced by 10 ps. Preserve full
positions, velocities and box. Give the child fresh stochastic streams.
The clock charges the pilot to both arms. Including the shared interval
only once costs 12 ns of fresh dynamics. Initial relaxation is separate.

The four parent draws and seeds were fixed before propagation.
Five engine checkpoint recoveries occurred in the continued paths.
These restore the integrator as well as the physical state. We verified
the duplicate boundary and counted it once. The deliberate restart
is a new segment with a separate clock and an explicit parent.

## Per-pair results

Count the five central φ signs and require 101 consecutive observations
at 0.2 ps spacing. This gives 20 ps between first and last. Treat signs
0 and 31 as already known. The start may belong to either helix.
Ignore the copied launch and any uninterrupted residence inherited
from it when counting child discoveries.

| Pair | Chosen time (ps) | New on continuation | New with restart | Ancestral visits before or at parent | Visits on child |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 480 | 1 | 3 | 1 | 5 |
| R2 | 670 | 6 | 5 | 3 | 6 |
| L1 | 590 | 0 | 0 | 1 | 1 |
| L2 | 180 | 2 | 1 | 1 | 4 |

The counts in each arm must be combined by taking the union of labels.
Continued paths alone added 6, 7 and 23. Restarts alone added 2.
With one observation enough to qualify, the totals rose to 14 and 12.
For sustained crossings the count was zero from 0 to 31 and zero in
reverse in each arm, both for signs and for the stricter ten-angle
helix cores. Core label 32 denotes an observed intermediate. Split the
prefix and child when counting physical passages. The ancestry retains
only visits confirmed by the actual parent frame and subsequent child
visits. Past the parent, the unused portion of the pilot still contributes
to campaign coverage and cost.

## Replaying different choices

The table shows candidate parent times in ps on the new 1 ns pilots.
Apply the [transfer rules](../alanine_dipeptide/screen.md) using only
the 100 eligible observations per pilot. Only the uniform offspring
were propagated.

| Pair | Uniform | Least counts | FAST | AdaptiveBandit | kNN-AS | REAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 480 | 500 | 650 | 800 | 640 | 640 |
| R2 | 670 | 80 | 820 | 80 | 80 | 800 |
| L1 | 590 | 770 | 130 | 820 | 130 | 130 |
| L2 | 180 | 880 | 950 | 240 | 240 | 920 |

## Thermal and cost checks

The 100 ps mean temperatures ranged from 498.80 to 502.49 K. Volumes
ranged from 64.11 to 65.93 nm³. The eight paths accrued 2,518.8 s in
accepted sampling intervals, including cooling pauses. Workers used
2,698.7 s summed across attempts. The span from the first launch to
the final pilot worker exit was 3,481.7 s, including device contention,
retries and gaps between attempts. The worker intervals can overlap
one another and the conventional extension. These are local timings.

Run the offline summary from the checkout.

```bash
python -m devtools.studies.pack_aib9_controls docs/content/benchlab/molecular/aib9/pairs.npz
```

To regenerate from the private outputs, supply a new archive path and
`--runs benchlab_runs/aib9_pairs`. The reader checks all four receipts,
rebuilds the actual parent states and verifies the engine records before
writing the archive. The arrays use R1, R2, L1, L2 order. Fields with
`child_` refer to the new segments. Each physical field has a corresponding
PyUnitWizard metadata record.
