# Adaptive restarts from two initial regions

**The choice of coordinates changed the parents. Every strategy remained
at one confirmed region out of eight.** At 120 ps of aggregate dynamics
per strategy and start we saw only one excursion into a second region.
It lasted one saved observation. This pilot tests parent selection,
trajectory identity and detection of short visits. It provides too few
transitions to rank methods.

Run the [Cookbook lesson](../../../cookbook/tetrapeptide_restarts.ipynb)
to generate the pilot, or inspect the {download}`segment table <segments.csv>`
and {download}`Cartesian paths, torsions and times <paths.npz>` without
running molecular dynamics.

## Matched trajectories

Build ACE–Ala–Ala–Ala–NME using MolSysMT. Minimize two structures, changing
the central φ and ψ to 60° and 40° before minimizing the second one.
The resulting φ sign patterns are `---` (start 0) and `-+-` (start 1).
These are prepared structures. No equilibrium sampling assumption enters
the comparison. This model uses Amber ff14SB. The [Beyerle trajectories](index.md)
involve a different protocol.

Use OpenMM Reference in vacuum at 400 K, without a nonbonded cutoff.
Constrain the 22 bonds to hydrogen, remove center-of-mass motion and
use a 2 fs Langevin middle step with friction 1 ps⁻¹. Save every 500
steps. Check all 42 particles, 41 bonds, three L-like stereocenters and
six torsion quartets. Across 1,084 frames, the largest wrapped difference
between MolSysMT and MDTraj was below 0.000053°.

Each starting region supplies two independent velocity and noise draws.

- **Extension** runs both paths continuously for 60 ps each. Only their
  first 20 ps per path are eligible for the first decision.
- **Uniform restart** draws distinct observations without replacement.
- **Least counts and AdaptiveBandit** use either all three φ or all
  three ψ angles. [Six bins per angle](../../../adaptive_sampling.md)
  give at most 216 cells. The bin centers are multiples of 60°. The
  eight sign labels are reserved for evaluation.

Each restart strategy chooses two parents twice, launching a 20 ps child
per parent. The eligible pool grows from 40 to 80 observations within that
strategy. Exclude frame zero of every segment. Redraw velocities at each
restart. Match random seeds by start, round and slot across restart methods.
Each arm costs 60,000 integration steps including its shared prefix. Reusing
these prefixes required 1,040 ps of simulation across both starts before
the extra 20 ps replay.

For AdaptiveBandit, count transitions at a lag of 1 ps within each eligible
segment with Metabasis. Symmetrize a separate graph and check its stationary
weights against normalized edge-endpoint counts. Set the exploration
coefficient to one. The [synthetic comparison](../../synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
shows why this proxy needs independent validation for selected starts.

## What changed with the coordinates?

In the first 40 observations, start 0 occupied 18 φ cells and 21 ψ cells.
Start 1 occupied 5 and 24 respectively. The table shows the parents from
start 0 in launch order, as (run ID, local frame). Each strategy saw the
same initial structures.

| Strategy | First parent | Second parent |
| --- | --- | --- |
| Uniform | (0, 3) | (1, 18) |
| Least counts, φ | (0, 7) | (1, 20) |
| Least counts, ψ | (1, 17) | (1, 10) |
| AdaptiveBandit, φ | (0, 14) | (1, 9) |
| AdaptiveBandit, ψ | (0, 5) | (0, 14) |

In run 6, 15 ps after restarting from (0, 7), the third φ was +179.970°.
The adjacent values were −156.427° and −127.985°. This produced one `--+`
observation near the angular boundary. With one observation sufficient,
least counts on φ reached two regions from start 0. Every other case
stayed at one. Requiring either three or ten consecutive observations
left each case at its initial region. Pending visits may span a reporting
boundary on a continuous path. A new child cannot inherit a pending visit.

## Reading and reproducing the data

`segments.csv` has four continuous paths and 40 children. `epoch` zero
identifies the continuous paths. Each child names its source `parent` and
`parent_frame`. The draw probability is conditional on the previous
choices in the batch. The file records the selection, velocity and noise
seeds. The second round uses the original 20 ps prefixes and that
strategy's first two children.

`paths.npz` stores the run ID and local frame for each row, atom order
and torsion quartets. The physical arrays use PyUnitWizard's provisional
QuantityRecord metadata. Read the units from the archive and request
explicit output units.

```python
import json
import numpy as np
import pyunitwizard as puw

with np.load("paths.npz", allow_pickle=False) as data:
    metadata = json.loads(data["angles_metadata"].item())
    record = puw.QuantityRecord.from_array(data["angles"], metadata=metadata)
    angles = record.to_quantity(field="angles", unit="degree")
    row = (data["run"] == 6) & (data["frame"] == 15)
    print(puw.get_value(angles, to_unit="degree")[row, 2, 0])
```

Positions have shape (1084, 42, 3) in nm, angles (1084, 3, 2) in degrees
and elapsed times (1084,) in ps. Frame zero is present for each run.
A stored position supports a fresh velocity draw. Exact continuation
of a running integrator would require its state.

The notebook records package versions. The pilot ran on Python 3.14.10,
OpenMM 8.6.1 Reference and the [Metabasis source build](https://git.uibcdf.org/MolI/metabasis/src/commit/887cfe53baa06b8d127bdf4a4bbaeb79837ad20b).
Two local executions with the same seeds reproduced all parent choices,
coordinates and angles. This is one campaign per start. The
[duration study](duration.md) uses fresh seeds to calibrate longer
observation windows before comparing policies on independent campaigns.
