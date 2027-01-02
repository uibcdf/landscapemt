# Restart policies at equal simulation cost

**No strategy showed a reliable advantage over both controls.** From
`---`, AdaptiveBandit on φ reached a second region in 6 of 12 campaigns.
Uniform restarts succeeded in 5 and extension in 3. From `-+-`, each
adaptive strategy succeeded just once. Neither control succeeded.

The [Cookbook lesson](../../../cookbook/tetrapeptide_policies.ipynb)
uses the {download}`144 campaign outcomes <policies.csv>`. To trace the
decisions, download the {download}`960 parent choices and seeds <parents.csv>`
and {download}`angles and Cartesian launches <comparison.npz>`.
The saved files support analysis without OpenMM or Metabasis.

## A matched experiment

Use the two minimized structures from the [restart pilot](restarts.md)
and the budget chosen in a separate [duration study](duration.md).
The three backbone φ signs identify eight evaluation regions. Each
campaign begins with one region known. Twelve campaigns start from
`---` and twelve from `-+-`. All use fresh random seeds.

1. Run two continuous 250 ps trajectories. Give all strategies the same
   first 50 ps from each. The extension control keeps both paths intact.
2. For each of the other five strategies, draw two distinct parent frames
   from the eligible history and launch two 50 ps paths with new velocities.
   Repeat four times, adding only that strategy's own completed segments.
   Each draw sees 100, 200, 300 or 400 observations. Exclude launch frames.
   Never expose the unseen suffix of the continuous control.
3. Use uniform selection as the second control. Run least counts and
   AdaptiveBandit on separate φ and ψ grids. Partition each of three
   angles into six 60° bins centered at multiples of 60°. For the bandit,
   use exploration coefficient 1 and the [pilot model](restarts.md).
   Count adjacent pairs at 1 ps within segments in Metabasis. Add reverse
   pairs to a copy and check that the stationary mass matches normalized
   endpoint counts. This model describes data affected by selection.
4. At 1 ps intervals check for entry into a second region. Credit the
   third consecutive observation there. A continuous extension can finish
   an earlier visit. A restart must change label before earning credit.
   Keep a shared early hit in all six arms. Keep every miss. Stop at the
   fixed budget, including after success.

Each arm costs **500 ps**, or 250,000 integration steps. Across all arms
this adds up to 72 ns. Sharing the first 100 ps within each campaign
saved 12 ns. The simulations integrated 48 continuous paths and 960 short
children for **60 ns** in total. These costs exclude analysis and setup.

## How often did a campaign reach a second region?

Every entry is a count out of 12 campaigns. No campaign succeeded during
the 50 ps shared prefix. The columns at 100–250 ps use the three-frame
rule. The final column repeats the full-budget evaluation with ten frames.

| Start | Strategy | 100 ps | 150 ps | 200 ps | 250 ps | 250 ps, ten frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `---` | Extension | 2 | 2 | 3 | 3 | 3 |
| `---` | Uniform | 4 | 5 | 5 | 5 | 2 |
| `---` | Least counts φ | 1 | 3 | 3 | 5 | 5 |
| `---` | Least counts ψ | 0 | 0 | 1 | 3 | 1 |
| `---` | AdaptiveBandit φ | 1 | 3 | 5 | 6 | 4 |
| `---` | AdaptiveBandit ψ | 4 | 5 | 5 | 6 | 4 |
| `-+-` | Extension | 0 | 0 | 0 | 0 | 0 |
| `-+-` | Uniform | 0 | 0 | 0 | 0 | 0 |
| `-+-` | Least counts φ | 0 | 0 | 0 | 1 | 1 |
| `-+-` | Least counts ψ | 1 | 1 | 1 | 1 | 1 |
| `-+-` | AdaptiveBandit φ | 0 | 1 | 1 | 1 | 0 |
| `-+-` | AdaptiveBandit ψ | 1 | 1 | 1 | 1 | 1 |

Every successful arm confirmed exactly two regions including the start.
From `---`, 27 of the 28 successful arms reached `+--`. One reached
`--+`. From `-+-` the four successful arms came from four different
campaigns. These are descriptive totals across related strategies.
The experiment provides little evidence about exploring the full
eight-region landscape.
The [two-control calibration](controls.md) uses fresh campaigns to
check longer durations while keeping the 50 ps restart interval fixed.

## What do the paired outcomes support?

The planned comparison covers two φ policies, two controls and two
starts. A win means the policy alone succeeded in that pair. The gain
in percentage points is 100 times (wins − losses) / 12. Ties include
joint successes and joint misses. Each exact one-sided McNemar test
uses the discordant campaigns. Multiply its p-value by eight and cap
at one for the Bonferroni adjustment.

| Start | Policy on φ | Control | Wins | Losses | Ties | Gain (points) | Raw p | Adjusted p |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `---` | Least counts | Extension | 3 | 1 | 8 | +16.7 | 0.3125 | 1 |
| `---` | Least counts | Uniform | 4 | 4 | 4 | 0.0 | 0.6367 | 1 |
| `---` | AdaptiveBandit | Extension | 5 | 2 | 5 | +25.0 | 0.2266 | 1 |
| `---` | AdaptiveBandit | Uniform | 5 | 4 | 3 | +8.3 | 0.5000 | 1 |
| `-+-` | Least counts | Extension | 1 | 0 | 11 | +8.3 | 0.5000 | 1 |
| `-+-` | Least counts | Uniform | 1 | 0 | 11 | +8.3 | 0.5000 | 1 |
| `-+-` | AdaptiveBandit | Extension | 1 | 0 | 11 | +8.3 | 0.5000 | 1 |
| `-+-` | AdaptiveBandit | Uniform | 1 | 0 | 11 | +8.3 | 0.5000 | 1 |

We required an observed gain of at least ten points and an adjusted
p-value at most 0.05 against each control at both starts. The test
addresses equality. The ten points express practical interest.
**Neither policy met the criteria.** Twelve pairs give limited power.
Even with zero losses, eight wins are needed to pass this statistical
threshold. These results cannot establish equivalence. The ψ arms,
longer dwell and coverage curves are descriptive.

Allowing a copied region to earn credit after three post-launch observations
changed no first confirmation. In an additional exploratory check we
repeated the [calibration](duration.md) boundary filter. Assigning −1
whenever any φ was within 20° of zero or ±180° preserved the same set of
successful campaigns. Increasing the dwell to ten changed several results.
Neither selection frequencies nor discovery counts estimate equilibrium
populations or physical transition rates.

## Trace a visit that ended at a restart

Run this example beside `comparison.npz`. In campaign 23, the first child
of round 2 entered `---` at elapsed column 144. Seven observed frames
remained including entry. The three-frame rule credited it at 146. At
column 150 the segment ended with the peptide still in that region.
The available data cannot show whether it would have stayed for ten frames.

```python
import json
import numpy as np
import pyunitwizard as puw
import landscapemt as lmt


def angles(data, field):
    meta = json.loads(data[field + "_metadata"].item())
    record = puw.QuantityRecord.from_array(data[field], metadata=meta)
    q = record.to_quantity(field=field, unit="degree")
    return puw.get_value(q, to_unit="degree")


with np.load("comparison.npz", allow_pickle=False) as data:
    i = int(np.flatnonzero(data["campaign_ids"] == 23)[0])
    arm = data["strategies"][1:].tolist().index("adaptive_bandit/phi")
    pilot = angles(data, "control_angles")[i, :, :51]
    children = angles(data, "restart_angles")[i, arm]

phi = np.concatenate((pilot[None], children))[..., 0]
regions = (phi > 0) @ [4, 2, 1]
options = dict(n_basins=8, initially_visited=[2], continuous=False)
short = lmt.diagnostics.campaign_discovery(regions, min_dwell=3, **options)
long = lmt.diagnostics.campaign_discovery(regions, min_dwell=10, **options)
assert short.first_confirmation[0] == 146 and long.n_discoveries == 0
np.testing.assert_array_equal(short.visits[short.visits[:, 1] == 0], [[4, 0, 144, 146]])
```

Segment 4 came from frame 30 of segment 3. A separate 50 ps retry from
the saved launch with velocity seed 123021 and noise seed 123022
reproduced all 51 Cartesian frames and all six backbone angles exactly
in this environment. The retry is outside the comparison budget.

## Read the files

- In `policies.csv`, `first_3` and `first_10` are confirmation columns
  at the two dwell thresholds. Each positive column costs 1,000 steps
  across both paths. A miss is −1. `regions_3`, `regions_10` and the
  three-frame `regions_at_*` counts include the starting region. The
  suffix of `regions_at_*` is the elapsed column per path. The sensitivity
  column `first_allow_residence` allows the first three observations
  after a launch to qualify even when the copied label persists.
- In `parents.csv`, index segments within each campaign and strategy.
  Segments 0 and 1 are the common prefix. Child slot `s` in round `r`
  has ID `2*r + s` for rounds 1 through 4 and slots 0 and 1.
  `parent_frame` runs from 1 to 50. `draw_probability` is conditional
  on any previous draw in that round.
- For campaign `i` and round `r`, the base seed is
  `100000 + 1000*i + 10*r`. Round zero supplies the continuous paths.
  The two velocity and noise seed pairs have offsets (1, 2) and (3, 4).
  Restart arms share the selection seed (the base) and the two seed
  pairs by slot within a campaign round. This matches random inputs
  while allowing different parent choices.
- In `comparison.npz`, `campaign_ids` and `strategies` give the row and
  arm order. `control_angles` has shape (24, 2, 251, 3, 2) for campaign,
  path, frame, residue and (φ, ψ). `restart_angles` has shape
  (24, 5, 4, 2, 51, 3, 2) for campaign, strategy excluding extension,
  round, slot, frame, residue and (φ, ψ). Both include frame zero.
  `launch_positions` has shape (24, 5, 4, 2, 42, 3) with the same first
  four axes followed by atom and Cartesian component in [pilot order](restarts.md).
  The continuous paths start at frame zero of pilot runs 0 and 22.
  `max_error` stores the largest wrapped differences from MDTraj per
  campaign and angle type. Read angular fields in degrees and Cartesian
  positions in nm using the corresponding `*_metadata` QuantityRecord.

## Reproduce the study

From the repository root, the first command runs the dynamics and writes
per-campaign files with full positions. The second checks every copied
launch and writes the three public files. Give each command a new output
directory. Campaigns may be run in disjoint groups and the input
directories listed together after `--inputs`. Assembly requires every ID
exactly once.

```bash
python -m devtools.studies.check_tetrapeptide_policies --campaigns {0..23} --output runs
python -m devtools.studies.summarize_tetrapeptide_policies --inputs runs --output evidence
```

The system was ACE–Ala₃–NME in vacuum at 400 K with Amber ff14SB, no
nonbonded cutoff, constraints on bonds to hydrogen and center-of-mass
removal. The Langevin middle integrator used a 2 fs step and friction
1 ps⁻¹. We used Python 3.14.10, OpenMM 8.6.1 Reference, MolSysMT
`0.25.0+71.g39b27d1fe`, PyUnitWizard `0.29.5+5.g4b68ca4`, MDTraj 1.11.2,
NumPy 2.5.5, SciPy 1.18.1 and a development checkout of Metabasis
0.1.0.dev0. The generator checked the three L-like stereocenters and the
backbone atom quartets throughout. The largest wrapped angle discrepancy
was below 0.000075°. Other builds can yield different stochastic paths.
