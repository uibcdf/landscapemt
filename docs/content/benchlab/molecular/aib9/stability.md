# How long should Aib₉ relax before a restart experiment?

**Use 100 ps of additional pressure control as a working interval for
these four states.** We tested that choice on four fresh trajectories
after the initial search yielded no common boundary. All four met the
thermal and volume criteria. In one of them, a central dihedral changed
sign and stayed there until the end. A stable box can contain a peptide
that is still exploring new conformations.

Run the [Cookbook lesson](../../../cookbook/aib9_stability.ipynb) with
{download}`extension.npz <extension.npz>` and
{download}`replication.npz <replication.npz>`. It reproduces the two
decisions from the observations using the public diagnostic functions.
No simulation engine is needed for the analysis.

## Which clock are we using?

The [pilot](relaxation.md) provided four complete states after 2 ps at
fixed volume and 8 ps at 1 bar. R1 and R2 originated from one right-handed
structure. L1 and L2 originated from one left-handed structure. Each
extension uses the corresponding final positions, velocities and box.

**Time zero** is the new launch from the 10 ps state. A 100 ps cut
therefore puts the candidate start 110 ps after the original velocity
draw. The first 100 ps and second 100 ps share one continuous integration.
We returned to the four original 10 ps states for the second set and
changed only the stochastic streams. Eight 200 ps runs gave 1.6 ns of
additional simulation in total.

## Search the first four paths

The search used observations through 100 ps only. We allowed cuts from
0 to 50 ps in steps of 10 ps, leaving at least 50 ps for assessment.
For each path, use the following rules at **both 10 ps and 5 ps**
resolution, with 50 and 25 observations per block.

- Feed the boundary observation to `npt_block_drift`. Compute each
  mean from the observations strictly after the left boundary through
  the right boundary. Keep the left boundary for the first volume
  difference. All quantities must be finite and volumes positive.
- Require each block to have at least one visible volume change and
  a mean temperature within 15 K of 500 K.
- For every adjacent pair, require an absolute change below 5% of
  the earlier mean volume and an absolute change below 0.25 kJ/mol per
  atom in mean potential energy, counting all 4,749 atoms.
- Use `npt_stability_window` to find the earliest common boundary
  that leaves enough qualifying blocks at each resolution. Round the
  later boundary up to the 10 ps grid. Compare the first and last
  20 ps means of the retained interval against the same drift limits
  to catch gradual changes. A failure vetoes the candidate.

A qualifying cut would have been checked unchanged through 200 ps,
including the comparison across 100 ps. We found **no qualifying cut**
in the selection half.

| Path | Earliest cut with 10 ps blocks | Earliest cut with 5 ps blocks | What changed? |
| --- | ---: | ---: | --- |
| R1 | 0 ps | 20 ps | The energy per atom rose by 0.25102 kJ/mol between (15, 20] and (20, 25] ps. |
| R2 | 0 ps | None | The mean volume fell from 67.006 to 63.242 nm³ between (90, 95] and (95, 100] ps, a change of −5.62%. |
| L1 | 0 ps | 0 ps | All blocks and adjacent changes passed. |
| L2 | 0 ps | 0 ps | All blocks and adjacent changes passed. |

R2 had only 5 ps left after the failed pair. Its last block could
start a new interval, but it could not provide the required 50 ps.
All four paths passed when we looked separately at (100, 200] ps.
That exploratory observation motivated the next test.

## Fix the time before repeating the runs

We selected 100 ps before generating the second set of trajectories.
The test required every block and every internal pair in (100, 200] ps
to satisfy the same criteria at both resolutions on all four paths.
No boundary adjustment or path exclusion was allowed. The endpoint
comparison used (100, 120] and (180, 200] ps.

| Path | Mean T (K) | Mean volume (nm³) | Endpoint ΔV / V₁ | Endpoint ΔU per atom (kJ/mol) | Starting core occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 500.45 | 64.738 | −0.86% | −0.0556 | 95.8% |
| R2 | 499.82 | 64.563 | −0.43% | +0.0123 | 64.4% |
| L1 | 501.04 | 64.504 | +0.50% | −0.0091 | 90.2% |
| L2 | 499.64 | 64.544 | +0.05% | +0.0248 | 96.8% |

All paths passed. Across both resolutions in the fixed interval,
block temperatures ranged from 490.11 to 509.90 K. The largest
absolute adjacent changes were 4.805% in volume and 0.2176 kJ/mol
per atom in potential energy. The table gives means over all 500
post-cut observations for temperature, volume and core occupancy.

The result supports a working interval for this model and these
initial states. It cannot establish the shortest possible relaxation
period, equilibrium density or population symmetry. Each pair shares
one source geometry, and the two sets reuse the same four launch states.

## What did the peptide do during the fixed interval?

Use the [source definitions](index.md) for the five central φ signs
and the stricter φ and ψ core. The fraction of observations inside the
starting core varies from 64.4% to 96.8%. Treat labels 0 and 31 as
already observed. With a single observation required,
`basin_discovery` finds three additional labels in the four paths.
Requiring 101 consecutive observations leaves one sustained arrival.

In R2, φ of residue 3 changed from −7.63° at 172.0 ps to +50.18° at
172.2 ps. The other four central φ signs stayed negative. The new
label **16** reached the 20 ps confirmation span at 192.2 ps. Its
140 observations cover 27.8 ps and extend to the last recorded
sample. We have a lower bound on this visit's duration. We observed
no complete helix inversion. Of the saved full states, only the
200 ps state on this path belongs to that visit. The entry and
confirmation observations carry angles alone.

The [10 ns controls](reference.md) start from the earlier 100 ps
state of every path. This keeps the visit to label 16 out of the
selection of starting structures.

## Simulation and transfer checks

Keep the [pilot model and thermostat](relaxation.md), 2 fs steps,
500 K, 1 bar and a volume proposal every 25 steps. Use OpenMM 8.6.1
OpenCL in mixed precision, one path at a time. The system setup uses
the original default box to initialize the automatic PME mesh. We then
load each actual launch box. All transfers used a 42 × 42 × 42 mesh
and a splitting parameter of 2.432019 nm⁻¹ on CPU and OpenCL.

We evaluated the force and energy on each side of the transfer
before propagation. Divide the RMS of the force differences by the
RMS CPU force over all 14,247 components. The largest relative
difference was 0.00001058, below the 0.00003 check limit. Absolute
potential differences stayed below 0.02035 kJ/mol against a limit
of 0.1 kJ/mol. Kinetic energy differences stayed below 0.01 kJ/mol.
Boxes matched exactly. Coordinates and velocities agreed within
0.000002 nm and 0.000001 nm/ps. These checks concern initial states.
Independent stochastic trajectories will diverge.

We also checked the reverse transfer for all four 100 ps states of
the replication and the four 200 ps states, including R2 in label 16.
Fresh CPU contexts recovered the archived coordinates, velocities and
boxes exactly. Absolute potential energy differences were below 0.024
kJ/mol and kinetic differences below 0.000001 kJ/mol. Each context
advanced one step with finite energies. These checks added no samples
to either set.

Path indices `i` run from 0 to 3 in table order. Use thermostat seed
`950001 + 10*i` for the first set and `960001 + 10*i` for the second.
The barostat takes the next integer. All paths record angles, energy
and box every 0.2 ps. A saved state can launch a new stochastic
trajectory. It lacks the engine state needed for exact continuation.

## Reproduce both sets

Start from a checkout containing the [pilot inputs and states](relaxation.md).
Regeneration uses MolSysMT, MDTraj and OpenMM with CPU and OpenCL
support. The device argument identifies a device visible to OpenCL.
Select an available one for your system. Run in fresh output directories.
The optional `--path` argument selects one index from 0 to 3.

```bash
python -m devtools.studies.extend_aib9_openmm --device 0 --output first
python -m devtools.studies.summarize_aib9_extension --paths first --output extension.npz
python -m devtools.studies.extend_aib9_openmm --device 0 --replicate --output second
python -m devtools.studies.summarize_aib9_extension --paths second --replicate --output replication.npz
python -m devtools.studies.check_aib9_openmm --verify-states replication.npz --checkpoint-ps 100
python -m devtools.studies.check_aib9_openmm --verify-states replication.npz --checkpoint-ps 200
```

Both NPZ files use the same schema. Load with `allow_pickle=False`
and recover physical fields from their PyUnitWizard `QuantityRecord`
metadata. The recorded decisions apply to the distributed observations.
Reruns on different hardware or software can give different outcomes.

| Fields | Meaning |
| --- | --- |
| `parent_sha256`, `frames`, `parent_step`, `seeds` | Parent archive digest, original DCD frame per path, step in the pilot, thermostat and pressure seeds. |
| `steps`, `dt`, `checkpoint_rows` | Local steps, step duration in ps and full-state rows 0, 500 and 1000. |
| `temperatures`, `energies`, `energy_terms`, `dof`, `boxes` | Path × observation. Temperature in K, potential and kinetic energy in kJ/mol, kinetic degrees of freedom and 3 × 3 box in nm. |
| `angles`, `labels`, `cores` | Path × observation. Nine φ and ψ pairs in rad, five-bit sign label and stricter core code. |
| `positions`, `velocities` | Path × full state × atom × component, in nm and nm/ps. |
| `launch_platforms`, `launch_energies`, `launch_forces` | Path × platform (CPU, OpenCL) × energy term or atom × component in kJ/mol and kJ/mol/nm. |
| `alpha`, `mesh`, `version`, `platform`, `device`, `precision` | PME splitting parameter in nm⁻¹ and grid per launch, engine version and execution settings. |

The initial coordinates derive from [Richard John's archive](https://zenodo.org/records/14679134)
and the topology from [Eric Beyerle's JARVIS deposit](https://zenodo.org/records/8015187).
Both use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
These new calculations retain selected coordinates and derived
observables from the model described in the [audit](index.md).
