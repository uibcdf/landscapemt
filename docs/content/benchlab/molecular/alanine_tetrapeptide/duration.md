# How long should a trajectory run?

The [restart pilot](restarts.md) had no sustained departure from either
starting region at 60 ps per path. We extended the observation window
using **16 fresh continuous trajectories**, keeping the physical model
and saved stride fixed. These data calibrate the duration for a comparison
of restart policies.

The [Cookbook](../../../cookbook/tetrapeptide_duration.ipynb) reads the
{download}`φ angles and elapsed times <duration.npz>`, computes the
discovery curves and checks them with an independent scan. The
{download}`per-path results <duration.csv>` include the seeds, first
confirmation frames and missed events.

## Design

Take frame zero from runs 0 and 22 of the [Cartesian archive](restarts.md).
These are the same two minimized conformations of ACE–Ala₃–NME. The
three signs of φ are `---` and `-+-`. Each sign pattern defines an
evaluation region. Every path starts with one known region.

- Use eight velocity and thermostat seeds per structure in OpenMM Reference
  at 400 K. Each path runs for 2 ns continuously in vacuum with Amber ff14SB,
  no nonbonded cutoff and center-of-mass removal. The Langevin middle
  integrator uses a 2 fs step, bonds to hydrogen constrained and friction
  1 ps⁻¹.
- Save every 500 steps. Include time zero and retain each of the 2,001
  observations per path. The experiment costs 16 million integration
  steps, or 32 ns in total. Every shorter horizon reuses these paths.
- Require three consecutive observations in the same new region. Give
  credit at the third observation. Count one success at most per path
  and keep all eight paths in each denominator. Check the effect of
  requiring one, ten or fifty observations.
- Screen 250, 500, 1,000 and 2,000 ps per path. Choose the earliest
  horizon with at least two hits and two misses from **each** start.
  This is a pilot design choice. The pointwise 95% exact binomial
  intervals at fixed times do not adjust for choosing the duration.

## Observations

**Use 250 ps per path for the first comparison.** At that horizon two
paths from each start confirmed a second region. Six from each start
ended the prefix without confirming one. The pointwise 95% exact binomial
interval for each 2/8 estimate is about 3.2% to 65.1%. The small samples
leave appreciable uncertainty.

| Time per path | `---`, one frame | `---`, three frames | `-+-`, one frame | `-+-`, three frames |
| ---: | ---: | ---: | ---: | ---: |
| 250 ps | 4/8 | 2/8 | 2/8 | 2/8 |
| 500 ps | 5/8 | 3/8 | 3/8 | 2/8 |
| 1,000 ps | 7/8 | 7/8 | 6/8 | 4/8 |
| 2,000 ps | 8/8 | 8/8 | 8/8 | 7/8 |

The empirical probability first reached one half at 521 ps from `---`
and 959 ps from `-+-`. One path from `-+-` touched another region at
877 ps but never confirmed a departure within 2 ns. We kept it in
the denominator. The longest path is still much too short for an
eight-region comparison. Across all 16 paths, only `---`, `-+-`, `+--`
and `++-` were confirmed, including the starting regions.

Requiring ten observations gave the same counts at the four horizons.
The three-observation counts also held when we marked a frame as outside
all regions if any φ was within 20° of zero or ±180°. At 50 observations
the 250 ps counts fell to 1/8 from `---` and stayed at 2/8 from `-+-`.
The selected budget applies to the three-frame endpoint.

## Next experiment

Use two paths per campaign. The first 50 ps of each path form the shared
pool. Compare continuation with two-parent restarts every 50 ps for four
rounds. Each arm pays 500 ps in aggregate, including 100 ps for that pool,
or 250,000 integration steps at 2 fs. No calibration path had confirmed
a departure by 50 ps. At 100 ps both early departures from `-+-` were
already confirmed. The earlier decision gives the policy an opportunity
to affect those events.

Score each new campaign once if either path confirms a second region
by the budget. Count early successes in every matched arm, including
those during the shared prefix. Carry pending visits across a continuous
extension only. Keep failures in the comparison and use fresh random
streams. This study estimates success for continuous paths. It cannot
establish a gain from any restart strategy. The
[paired comparison](policies.md) tests the selected budget on fresh campaigns.

## Reproduce the study

The [discovery diagnostic](../../../adaptive_sampling.md) reports
confirmation columns and the fraction of independent paths that
succeeded. `first_basin_3` uses the positive φ signs as bits with weights
4, 2 and 1. `frame_1`, `frame_3`, `frame_10` and `frame_50` give the first
confirmation column for each rule. A value of −1 means that the trial
ended without confirmation. Column zero is the starting structure.

In the NPZ, `phi` has axes (start, replica, frame, alanine) in degrees.
`elapsed` is the common frame axis in ps. Read both fields through their
PyUnitWizard QuantityRecord metadata. The initial Cartesian structures
are in the [parent archive](restarts.md). The duration archive is for
analysis. Its angles alone cannot launch another trajectory.

To regenerate the data from the repository root, use three new directories.
The first two commands run molecular dynamics. The notebook can use the
downloaded files directly.

```bash
python -m devtools.studies.check_tetrapeptide_duration --start 0 --output start0
python -m devtools.studies.check_tetrapeptide_duration --start 1 --output start1
python -m devtools.studies.check_tetrapeptide_duration --assemble start0 start1 --output results
```

The study used Python 3.14.10, MolSysMT `0.25.0+71.g39b27d1fe`, OpenMM
8.6.1 Reference, MDTraj 1.11.2 and PyUnitWizard `0.29.5+5.g4b68ca4`.
The generator verifies atom order, the three L-like stereocenters,
the φ quartets and wrapped angular differences from MDTraj. The largest
observed difference was below 0.000071°. Local
checkpoint files are specific to the running environment. Reproduction
on other platforms can yield different stochastic paths.
