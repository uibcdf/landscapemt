# What do four 10 ns Aib₉ paths explore?

**Fourteen new sign labels survived the 20 ps confirmation rule.
None of the four paths reached the opposite helical core.** We saw
two of those labels in the first nanosecond per path, nine by 5 ns
and fourteen by 10 ns. Longer paths continued to reveal new
configurations. The 40 ns of total integration consist of four
separate histories.

The [50 ns continuation](continuation.md) follows these same paths
and checks whether a confirmed inversion provides a restart state.

Run the [Cookbook lesson](../../../cookbook/aib9_reference.ipynb)
with {download}`reference.npz <reference.npz>` and
{download}`reference_angles.npz <reference_angles.npz>`. It uses
LandscapeMT and Matplotlib and needs no simulation engine.

## Four starts and a fixed budget

The [relaxation study](stability.md) tested four 100 ps states after
the [initial 10 ps pilot](relaxation.md). We chose that common boundary
for all paths, including R2, which showed a sign change later in the
relaxation study. Each launch retains its own positions, velocities and
box. We reset the clock and use fresh thermostat and barostat streams.
The inherited history contributes no time to this budget.

| Path | Source frame | Initial core | Thermostat seed | Barostat seed |
| --- | ---: | --- | ---: | ---: |
| R1 | 717 | Right | 990001 | 990002 |
| R2 | 717 | Right | 990011 | 990012 |
| L1 | 3092 | Left | 990021 | 990022 |
| L2 | 3092 | Left | 990031 | 990032 |

All four paths use the same [solvated model](relaxation.md), 4,749
atoms, 9,554 kinetic degrees of freedom, 500 K, 1 bar and 2 fs steps.
Each integrates 5,000,000 steps independently of its outcome. There
is no bias or adaptive selection. We record 18 angles, two energies
and the periodic box every 100 steps. Including time zero, that gives
50,001 observations per path at intervals of 0.2 ps. The full state
grid contains 1,001 observations per path at intervals of 10 ps.

## Discoveries depend on the observation rule

Read the five φ signs of residues 3–7 in sequence order, with weights
16, 8, 4, 2 and 1 for positive values. Assume labels 0 and 31 are
already known. Count each other label once, when any single path
first confirms it. A confirmation needs **101 consecutive observations**
including the entry. The first and last observations are 20 ps apart.
The confirmation must fall inside the budget. We retain the complete
history as we increase the cutoff, including visits that straddle a
file boundary.

| Time per path | Total integration | One observation | 20 ps on the 0.2 ps grid | 20 ps on the 10 ps grid |
| ---: | ---: | ---: | ---: | ---: |
| 1 ns | 4 ns | 7 | 2 | 2 |
| 2 ns | 8 ns | 9 | 4 | 4 |
| 5 ns | 20 ns | 15 | 9 | 9 |
| 10 ns | 40 ns | 25 | 14 | 15 |

We also count a single observation, then repeat the 20 ps comparison
using three consecutive observations on the full state grid. The
coarse grid can miss short visits and merge separate visits across
an unseen excursion. All three calculations use the same trajectories.
A torsional label describes a configuration. It alone establishes
neither a metastable basin nor a free energy.

### One extra label on the coarse grid

At 6550, 6560 and 6570 ps, R1 has label 12. Between and including
these times the 0.2 ps record contains 87 observations of label 12
and 14 of label 8. The φ angle of residue 5 changes sign between
saved structures. The longest run of label 12 anywhere in the
experiment contains 94 observations, spanning only 18.6 ps.
The [lesson](../../../cookbook/aib9_reference.ipynb) plots this
interval from the measured angles.

### Which discoveries provide a restart state?

Suppose a restart needs a full state at or after confirmation of
the visit, with no intervening exit. Of the 14 first discoveries,
only **eight** qualify on this 10 ps coordinate grid. Counting
returns gives 57 eligible visits out of 74 sustained visits to
nonendpoint labels, covering 13 labels. Label 29 never provides such
a frame. A policy that can select a stored frame from earlier in the
visit has a different pool of candidates.

## Which paths change handedness?

A right core requires all ten central φ and ψ angles strictly between
−90° and 0°. A left core requires them strictly between 0° and 90°.
Code 32 represents an observation outside both. The fractions below
use the 50,000 observations after launch.

| Path | Right core | Left core | Outside both |
| --- | ---: | ---: | ---: |
| R1 | 67.12% | 0.00% | 32.88% |
| R2 | 83.43% | 0.00% | 16.57% |
| L1 | 0.00% | 84.82% | 15.18% |
| L2 | 0.00% | 85.56% | 14.44% |

R1 spent almost a third of its observations outside its starting
core. For example, it stayed in sign label 1 from 9317.8 to 9657.0 ps.
There were **zero completed passages** under either the sign or
strict core definition. Even counting a single observation, no path
visited the opposite sign endpoint.

`extract_passages` requires the same 20 ps span at each endpoint.
Each route starts at the last frame of the most recent qualifying
visit to the original endpoint. It ends on arrival at the opposite
endpoint and needs 100 more observations there for confirmation.
Both visits must be on the same path. Keep the two directions separate
and retain all intermediate observations, including code 32.

Two pairs share source geometries from one trajectory. These are
conditional runs. We cannot estimate an equilibrium population,
a rate from the pooled 40 ns or a gain from adaptive sampling.
The [source audit](index.md) concerns a different run with its own
protocol and observation clock. Its five passages stay separate.

## Audit the trajectories

OpenMM 8.6.1 used OpenCL in mixed precision on two NVIDIA GeForce
RTX 2080 Ti devices. The CPU and GPU used the same 42 × 42 × 42
PME mesh and splitting parameter of 2.432019 nm⁻¹. Each launch
was checked on both platforms before its first step.

The largest relative RMS force disagreement was 1.08 × 10⁻⁵.
Absolute potential and kinetic energy differences were under 0.016
and 0.000001 kJ/mol. We checked 396 shared boundaries before dropping
duplicate observations. None of the production paths required
a checkpoint reload. Independent Cartesian reconstruction of all
18 torsions at the 4,004 distinct saved states gave a maximum wrapped
difference below 5 × 10⁻¹³ rad against the original full-precision
angles. We then converted the ten central angles to 32-bit floats
for download and recovered every label and core assignment.

Use `npt_block_drift` to compare ten successive 1 ns blocks per path.
Each mean includes the right boundary and excludes the left. The last
two columns give the largest absolute change between adjacent blocks,
using the earlier block for the relative volume change and including
solvent in the atom count.

| Path | Mean T range (K) | Mean V range (nm³) | Max. relative ΔV | Max. ΔU per atom (kJ/mol) |
| --- | ---: | ---: | ---: | ---: |
| R1 | 500.29–501.33 | 64.75–64.96 | 0.23% | 0.0105 |
| R2 | 500.19–500.97 | 64.72–64.99 | 0.37% | 0.0160 |
| L1 | 500.30–501.39 | 64.73–65.04 | 0.37% | 0.0238 |
| L2 | 500.25–500.88 | 64.70–64.96 | 0.40% | 0.0219 |

These describe the thermal and volume records. They do not test
equilibration of the peptide or convergence of a landscape.

## Wall time and simulation throughput

The first clock measures integration and state collection inside each
100 ps block, including the repeated boundary read. The second starts
just before the worker process launches and stops when the supervisor
observes completion. It includes imports, platform setup, force checks,
angle calculations, compression, checkpoint writes and polling delay
(the supervisor normally checks every eight seconds). Offline analysis
and earlier relaxation are outside both clocks.

| Path | Start offset (s) | Sampling (s) | Sampling (ns/day) | Entire worker (s) | Entire worker (ns/day) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 0.1 | 1748.3 | 494.2 | 1791.5 | 482.3 |
| R2 | 1734.2 | 1598.5 | 540.5 | 1634.0 | 528.7 |
| L1 | 0.3 | 1688.5 | 511.7 | 1731.7 | 498.9 |
| L2 | 1793.8 | 1664.6 | 519.0 | 1696.0 | 509.4 |

Total worker time was 6853.3 s, giving **504.3 ns/day** pooled across
workers. The campaign took **3489.7 s** from first launch to last
completion and delivered **990.3 ns/day** on two devices. Rates use
unrounded timings.

One device ran R1 then L2. The other ran L1 then R2. Use
`simulation_throughput` with the recorded launch offsets to measure
the time from first launch to final completion. Each worker contributes
10 ns. The pooled rate divides 40 ns by the sum of worker durations.
The campaign rate divides it by the elapsed interval, counting overlap
once and including idle gaps. These numbers depend on hardware, model
and reporting frequency. They measure integrated time, without any
correction for correlation between observations.

## Reproduce the measurements

Start from a checkout containing the [pilot inputs](relaxation.md) and
the [replication archive](stability.md). Regeneration uses MolSysMT,
MDTraj and OpenMM with CPU and OpenCL support. Select an available
OpenCL device. This example runs serially on device 0. Its schedule
will differ from the concurrent run above. Use fresh directories.

```bash
for i in 0 1 2 3
do
    python -m devtools.studies.run_aib9_reference --device 0 --path "$i" --output runs
done
python -m devtools.studies.summarize_aib9_reference --runs runs --output compact
```

Each worker writes its own directory `path0` through `path3`. A
completed `blockNNN.npz` contains measurements, full states and an
OpenMM checkpoint together. To test recovery on a short prefix, add
`--stop-after 2` to a fresh launch and then repeat the command with
`--resume` in place of `--stop-after 2`. The target counts complete
100 ps blocks from the start. Reload only trusted local checkpoints
on matching hardware and software. The worker checks the ordered
files, launch identity, checkpoint digest, step, coordinates, velocities
and box before resuming. A matching boundary does not guarantee
identical future random draws.

The offline summary checks the overlap between successive blocks,
drops the duplicate observation and requires all four complete paths.
It never loads an engine checkpoint. The worker files contain measured
sampling times. For end-to-end timings, also supply `timing0.json`
through `timing3.json` in `runs` before summarizing. Use the same
monotonic origin across all processes. For example, a worker with
index 0 starting 12.5 s after that origin and running for 1800 s
would have this illustrative record.

```json
{"path": 0, "unit": "s", "offset": 12.5, "elapsed": 1800.0}
```

Omit all four records when no common clock is available. The summary
then skips the end-to-end measurements. The distributed files include
both clocks. The reported observations belong to this run. Repeating
the protocol can change the precise trajectories and timings.

## Read the compact archives

Use `numpy.load` with `allow_pickle=False`. Each physical array has
matching PyUnitWizard `QuantityRecord` metadata under the field name
followed by `_metadata`. Both files share `names` and `steps`. Rows
follow R1, R2, L1, L2. The angle archive holds `central_angles` in
radians, in the order given by `residues` and `pairs`, plus the
zero-based atom `quartets`. The summary checks that storing the
angles preserves every sign label and core assignment.

The main file `reference.npz` contains the following fields.

| Fields | Meaning |
| --- | --- |
| `parent_sha256`, `parent_time`, `frames`, `seeds` | Parent digest, launch time in the replication in ps, source frame and two new seeds per path. |
| `dt`, `steps`, `full_rows`, `block_ends`, `restored` | Step duration in ps, step numbers, rows with complete states, last row per block and checkpoint reload flags. |
| `labels`, `cores`, `temperatures`, `volumes`, `potential` | Path × observation. Discrete assignments, temperature in K, volume in nm³ and potential energy in kJ/mol. |
| `final_positions`, `final_velocities`, `final_box` | Last states in nm and nm/ps, with box vectors in nm. Intermediate coordinates and platform-specific checkpoints stay in the local worker files. |
| `launch_gap`, `launch_terms`, `launch_relative_rms`, `max_angle_error` | OpenCL minus CPU energies in kJ/mol, energy term order, relative force disagreement and largest absolute wrapped angle error in radians. |
| `n_atoms`, `dof`, `mesh`, `alpha`, `version`, `platform`, `precision`, `device` | System size, kinetic degrees of freedom, PME grid and splitting parameter in nm⁻¹, engine and device settings. |
| `elapsed`, `start_offsets`, `wall_times` | Sampling seconds per block, worker start offsets and full worker durations in seconds. |

The starting coordinates derive from [Richard John's deposit](https://zenodo.org/records/14679134)
and the topology from [Eric Beyerle's JARVIS deposit](https://zenodo.org/records/8015187).
Both use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The archives contain new simulations of the adapted model and derived
observations.
