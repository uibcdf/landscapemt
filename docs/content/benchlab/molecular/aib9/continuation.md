# What changes when Aib₉ reaches 50 ns per path?

**One path switched from right to left. None switched from left to
right.** R2 first confirmed the switch at 29.6118 ns by signs. Following the same
four paths for five times as long raised the number of sustained
intermediate sign patterns from 14 to 27. Three paths still never
reached the opposite sign endpoint.

Run the [Cookbook lesson](../../../cookbook/aib9_continuation.ipynb)
with {download}`continuation.npz <continuation.npz>`. It includes the
[first 10 ns](reference.md) and needs no engine or GPU.

## How much did the next 40 ns add?

We continued four conventional paths from their own engine checkpoints.
Two paths start in each helix, from two source geometries in total.
Every path receives the full budget. We measure the signs of φ for
residues 3 through 7, with positive signs contributing 16, 8, 4, 2
and 1 respectively. Right (0) and left (31) are already known.

Count each of the other 30 patterns at its first confirmation on any
one path. Require 101 consecutive observations at 0.2 ps spacing for
a sustained visit. The comparison using saved structures alone requires
three consecutive observations 10 ps apart. Both rules span 20 ps.
Keep a visit intact across a checkpoint. Never join different paths.

| ns per path | Total ns | Seen at least once | Sustained on 0.2 ps grid | Sustained on 10 ps grid | R → L | L → R |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 7 | 2 | 2 | 0 | 0 |
| 2 | 8 | 9 | 4 | 4 | 0 | 0 |
| 5 | 20 | 15 | 9 | 9 | 0 | 0 |
| 10 | 40 | 25 | 14 | 15 | 0 | 0 |
| 20 | 80 | 30 | 21 | 23 | 0 | 0 |
| 30 | 120 | 30 | 23 | 26 | 1 | 0 |
| 40 | 160 | 30 | 24 | 27 | 1 | 0 |
| 50 | 200 | 30 | 27 | 28 | 1 | 0 |

The last two columns count passages with a confirmed visit at both
ends on the fine grid. The sign and strict core definitions give the
same counts at these horizons. Their timing differs.

By 20 ns per path we had observed every sign pattern at least once.
Patterns 6, 21 and 24 never qualified on the fine grid, even by 50 ns.
Of the 27 that qualified, **19** still held at the first saved state
on or after the initial confirmation, without an intervening exit.
Allowing later visits provided all 27. Of 536 sustained visits to these
intermediate labels, 468 provided such a state.

## How long did the first inversion take?

The answer depends on how we recognize an endpoint. In R2 the five
central φ signs first confirm the opposite helix at **29.6118 ns**.
The strict rule also requires all five ψ angles and limits the magnitude
of every angle to less than 90°. This shifts the last qualifying departure
earlier and the next arrival later. Label 32 represents a measured point
outside both strict cores. We keep those observations on the route.

| R2 rule | Departure (ns) | Arrival (ns) | Confirmation (ns) | Travel time (ns) |
| --- | ---: | ---: | ---: | ---: |
| Signs every 0.2 ps | 27.5854 | 29.5918 | 29.6118 | 2.0064 |
| Strict core every 0.2 ps | 26.4714 | 29.7916 | 29.8116 | 3.3202 |
| Signs every 10 ps | 27.58 | 29.58 | 29.60 | 2.00 |
| Strict core every 10 ps | 27.52 | 29.58 | 29.60 | 2.06 |

At 29.58, 29.59 and 29.60 ns every saved structure lies in the left
core. Of the 101 angle observations spanning that interval, **ten**
fall outside it. Five even fail the sign rule. A visit that looks
continuous in the stored structures can include several brief exits.

### Would the next stored state work for a restart?

Consider a policy that waits for confirmation and requires the visit to
persist until the next full state. The sign criterion succeeds at
29.62 ns. The strict core first qualifies at 29.8116 ns and is already
lost at 29.8132 ns. At the next stored state, 29.82 ns, φ of residue 4
is about 92.6°. This first confirmed visit supplies no eligible core
restart under that rule. The [lesson](../../../cookbook/aib9_continuation.ipynb)
plots the two signals against the actual state times.

## How different were the four paths?

The core fractions use all 250,000 observations after launch on each
path. Count intermediate sign patterns separately on each path. A
pattern can occur on several paths, so the union is smaller than the
sum. Sampling times cover the 40 ns extension only.

| Path | Sustained patterns | Right core | Left core | Outside both | Sampling (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 14 | 60.76% | 0.00% | 39.24% | 5,704.8 |
| R2 | 16 | 40.78% | 22.59% | 36.63% | 5,718.1 |
| L1 | 17 | 0.00% | 57.37% | 42.63% | 5,910.3 |
| L2 | 12 | 0.00% | 72.20% | 27.80% | 5,652.6 |

L1 found the most sustained patterns without completing a passage.
Do not infer a switching rate, equilibrium populations or adaptive
performance from this panel. Keep the five passages from the
[archived trajectory](index.md) separate. The [fresh paired pilots](pairs.md)
test a different question about one uniform restart.

## Did temperature and volume stay stable?

The table gives ranges of successive 1 ns means. The last columns
report the largest change between adjacent means, relative to the
previous volume and per atom for potential energy. Solvent is included.

| Path | Mean T (K) | Mean V (nm³) | Max. relative ΔV | Max. absolute ΔU per atom (kJ/mol) |
| --- | ---: | ---: | ---: | ---: |
| R1 | 499.98–501.33 | 64.58–65.11 | 0.43% | 0.0200 |
| R2 | 500.19–501.20 | 64.63–65.04 | 0.49% | 0.0229 |
| L1 | 500.09–501.40 | 64.59–65.08 | 0.56% | 0.0266 |
| L2 | 500.21–501.73 | 64.53–65.09 | 0.77% | 0.0332 |

Small changes in the thermal records cannot establish that the two
helices have equilibrated.

## Cost of the two stages

| Stage | Total simulated (ns) | Accepted sampling (s) | Summed worker time (s) | Elapsed span (s) |
| --- | ---: | ---: | ---: | ---: |
| First 10 ns per path | 40 | 6,700.0 | 6,853.3 | 3,489.7 |
| Additional 40 ns per path | 160 | 22,985.8 | 23,588.8 | 25,636.8 |

The two stages ran on different days. Two devices worked concurrently
in the first stage. Only one made progress on the extension. The second
repeatedly failed to initialize an OpenCL context. The extension log
includes 20 successful workers, 20 unsuccessful initialization attempts
and three interruptions. Summed worker time includes setup, checkpoint
output and retries. The elapsed span also includes gaps and contention.
It overlaps part of the separate paired experiment. These are local
timings and cannot serve as a controlled comparison of device speeds.

## What was checked at a restart?

Use the original 4,749-atom solvated model, OpenMM 8.6.1 with mixed
precision on OpenCL, 500 K, 1 bar and 2 fs steps. Each 100 ps block
contains an engine checkpoint. Load it only from a trusted local
source on a compatible platform. Compare the restored step, position,
velocity and box against the saved state. Check the duplicated record
at both sides of each block boundary before dropping one copy. These
are continuations of the same four paths. A new seed would define a
separate segment.

The reader verified the original manifest and every one of its 400
block digests. It checked 2,000 blocks including the new data and
removed 1,996 overlapping observations. Every path ends at 25 million
steps with 250,001 observations. Reconstructing all 18 angles at the
full states and decoding the ten central angles at every observation
checks both geometry and classification. The largest absolute wrapped
angular difference was below 2.6 × 10⁻¹² rad. The original 10 ns prefix
reproduces the published labels, core assignments and sampling times.

## Reproduce the measurements

Use the [notebook](../../../cookbook/aib9_continuation.ipynb) with
only the compact archive, or run the following from the checkout.

```bash
python -m devtools.studies.pack_aib9_controls docs/content/benchlab/molecular/aib9/continuation.npz
```

To rebuild from trusted local worker files, supply a new destination
and append `--runs benchlab_runs/aib9_50ns --prefix benchlab_runs/aib9_10ns --blocks 500`.
The offline reader verifies the saved records without loading an
engine checkpoint. It will refuse to overwrite an existing export.

Load the archive with `allow_pickle=False`. The row order is R1,
R2, L1, L2. Use the matching PyUnitWizard `_metadata` entry for
each physical field.

- `steps` gives the integration clock for `labels` and `cores`. Multiply
  by `dt`. The `eligible` indices select post-launch states saved every
  10 ps. The corresponding `eligible_angles` alternate φ and ψ in
  radians for residues 3 through 7. Coordinates and velocities stay
  in the local files.
- `restored` identifies which blocks begin at a loaded checkpoint.
  `prefix_sha256` binds the original `reference.npz`. `prefix_manifest`
  binds the original raw file manifest.
- `thermal_ends` gives the last observation of each 1 ns interval.
  The means for temperature, volume and potential energy exclude the
  left boundary and include the right.
- `sample_times` measures accepted blocks in seconds. Read the first
  100 columns for the original run. `prefix_start_offsets` and
  `prefix_wall_times` record its schedule. `worker_offsets` and
  `worker_times` record the separate extension schedule in exit order,
  including attempts with nonzero `worker_exit`. `worker_target` gives
  the cumulative block goal of each attempt.

See the [original study](reference.md) for the starting structures,
source credits, model and launch checks. These data are new simulations
of that model.
