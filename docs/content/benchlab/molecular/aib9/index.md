# Can snapshots resolve the inversion of an Aib₉ helix?

**Five passages were visible on both observation grids.** During these
passages, six pairs of successive coordinate frames showed two central
residues changing their φ signs. The finer angle record separated the
changes in five pairs. In the sixth, one angle crossed the periodic cut.
The coordinates alone leave the order of the changes uncertain.

Run the [Cookbook lesson](../../../cookbook/aib9_passages.ipynb) with
{download}`aib9.npz <aib9.npz>`. It reconstructs the five passages,
inspects individual angular changes and locates two solvated structures.
The experiment analyzes existing trajectories. It does not compare
adaptive sampling policies.

## The same run at two resolutions

We used the coordinates and the two PLUMED tables from
[Richard John's OpenMM deposit](https://doi.org/10.5281/zenodo.14679134).
The production trajectory has 22,277 coordinate frames separated by
10 ps, from 3.010 to 225.770 ns on the recorded clock. PLUMED recorded
φ and ψ every 0.2 ps. Match the same 222.76 ns between the first and
last coordinate frames, including both ends.

Following the five central residues used by
[Mehdi et al.](https://doi.org/10.1021/acs.jctc.2c00058), encode the
signs of φ for Aib 3 through Aib 7. A positive angle contributes one
bit, with residue 3 most significant. The endpoints `00000` (R) and
`11111` (L) describe right-like and left-like backbone configurations.
All 32 labels occur in both records. This classification by signs cannot
establish that all 32 are metastable states or verify hydrogen bonds.

Use [`extract_passages`](../../../adaptive_sampling.md)
with endpoints 0 and 31. Require observations spanning at least 20 ps
in each endpoint. This takes three successive coordinate frames or
101 successive angular observations. A qualifying return to the same
endpoint resets the departure. Shorter visits remain in the route.
The table shows zero-based DCD indices. Elapsed time ends on arrival.
Confirmation requires two additional frames.

| Direction | Departure | Arrival | Confirmation | Elapsed (ps) | Distinct labels at 10 ps | Distinct labels at 0.2 ps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R → L | 1976 | 2841 | 2843 | 8650 | 14 | 21 |
| L → R | 8850 | 9009 | 9011 | 1590 | 8 | 11 |
| R → L | 9694 | 10014 | 10016 | 3200 | 15 | 18 |
| L → R | 16109 | 16309 | 16311 | 2000 | 12 | 17 |
| R → L | 20848 | 20934 | 20936 | 860 | 8 | 10 |

Each grid determines its own departure and arrival. The number of
distinct labels includes the endpoints. We also tried spans of 0 and
90 ps, equivalent to 1 and 10 coordinate frames or 1 and 451 angular
observations. All six combinations gave three R → L and two L → R
passages. Their boundaries can shift. These five passages belong to a
single trajectory. They cannot supply five independent trials.

### Did two residues change together?

For each apparent double change on the coordinate grid, examine exactly
those 10 ps at the finer resolution. The left column identifies the
first of two consecutive coordinate frames. The last column gives the
largest number of bits changing during any of the 50 finer intervals.

| Frame | Initial label | Final label | Most changes in 0.2 ps |
| ---: | --- | --- | ---: |
| 2296 | `00011` | `00101` | 1 |
| 2524 | `00110` | `11110` | 2 |
| 8967 | `10110` | `10000` | 1 |
| 9739 | `10000` | `11100` | 1 |
| 16302 | `10011` | `00010` | 1 |
| 20860 | `00001` | `11001` | 1 |

After frame 9739, φ₄ first became positive at 1.2 ps and φ₅ at
4.8 ps. The intervening label `11000` appears in 18 angular observations.
After frame 2524, φ₃ changed from −3.048 to +2.989 rad as φ₄ crossed
zero. The wrapped change of φ₃ is about −0.25 rad. Two sign changes in
one interval cannot establish concerted motion. Record the torsions
more frequently than coordinates and inspect the original periodic
angles before interpreting a route.

### Which structures could seed future runs?

As a **post hoc sensitivity check**, require all ten central φ and ψ
values to lie strictly inside (−π/2, 0) for R or (0, π/2) for L. Use
32 for all other observations. Both grids still give five passages
at a 20 ps span. The first three-frame confirmations by φ signs alone
end at DCD frames 464 and 2843. Only 98 and 2 of the corresponding
101 finer observations pass the stricter test, respectively.

We saved the first coordinate frame at each end that finishes a full
20 ps window satisfying this stricter test at **all 101 observations**.
The windows begin and end on the coordinate grid. Frames **717** and
**3092** occur at 10.18 and 33.93 ns. Each includes all 4,749 atoms and
its own periodic box. Their backing data provide no velocities for those
frames. Assign fresh velocities and validate equilibration before using
them. The two configurations are distinct observations from one run.

## Check the sources before combining data

### OpenMM

The [methods table in John et al.](https://arxiv.org/pdf/2411.09388#page=9)
lists 450 K and a 200 ns production run. The associated
[Zenodo v2 files](https://zenodo.org/records/14679134) tell us what
the archived trajectory contains.

- All 11,138 production observations in `aib9.out` match the step
  numbers of DCD frames 1, 3, …, 22275. The largest absolute box
  volume difference was below 0.000010 nm³. The mean recorded
  temperature was **500.727 K**. The log ends at a wall-time limit.
  The measured mean does not establish the thermostat target or which
  subset was used in the published comparison. Keep the record for
  structural analysis. Do not treat it as a 450 K equilibrium reference.
- `COLVAR_phi` and `COLVAR_psi` both end mid-record at 225776.4 ps.
  Discard both unterminated lines, including the ψ line with a partial
  last value. This leaves 1,113,882 paired rows starting at 3000 ps.
  The shared window contains 1,113,801 rows.
- The 18 angular quartets in `plumed_script.dat` match the GROMACS
  reference file and the nine CMAP atom lists. MolSysMT measured all
  400,986 dihedrals on intact peptide coordinates. The maximum absolute
  circular error was below 0.0000003 rad against MDTraj with periodic
  images and below 0.000013 rad against PLUMED. Every sign label
  matched at coincident times.

### GROMACS

[Eric Beyerle's JARVIS deposit](https://doi.org/10.5281/zenodo.8015187)
distinguishes two records. The `test` MDP requests 100 million steps of
2 fs with a 500 K Nosé–Hoover thermostat, 1 bar Parrinello–Rahman
coupling, PME, a 1.0–1.2 nm force switch and constraints on bonds
to hydrogen. The nominal output interval of ten steps would give
0.02 ps between coordinate frames. The archive instead supplies a
4,000,001 × 18 angle array without timestamps or trajectory coordinates.
Its length alone would imply 0.05 ps if it covered the whole 200 ns
uniformly. We did not assume that correspondence.

The [source analysis](https://github.com/tiwarylab/biobench-jarvis/blob/main/analysis.ipynb)
takes alternating columns from `traj_all.npy` for φ. All 32 labels occur.
The first row differs from the supplied starting GRO by up to 2.53 rad
in the backbone angles. Use this array for a separate label inventory.
The `ref` PLUMED file specifies well-tempered metadynamics at 400 K
with bias factor 10. The reference table lacks the biased trajectory.
We did not pool either record with the OpenMM run.

### What the molecular inputs share

The three topologies agree after normalizing include paths and outer
whitespace. Each has a neutral 129-atom peptide, nine AIB residues with
acetyl and N-methylamide caps incorporated into the terminal residues,
and 1,540 neutral TIP3 waters. The deposit identifies CHARMM36m.
The 24 × 24 backbone correction grid is invariant under simultaneous
inversion of its two angles.

In `step5_1.gro`, three peptide bonds cross a box boundary. Make whole
molecules, including waters, before evaluating bonded energies. Use
the original box for each structure. For a static test, import the
topology with OpenMM, PME, a 1.2 nm cutoff and constraints on bonds to
hydrogen. Compare each force group's energy with its value after
inverting **all** positions on the Reference platform. The maximum
absolute difference across both input GRO files was below
2 × 10⁻¹⁰ kJ/mol. This checks parity on two configurations in one
implementation. The [solvated pilot](relaxation.md) tests the GROMACS
force switch on the two selected DCD frames and follows four short
OpenMM paths. Full cross-engine equivalence and equal equilibrium
populations remain open questions.

```{toctree}
:hidden:

relaxation
stability
reference
continuation
restart_states
pairs
```

## Reproduce the audit

Download `aib9.zip` from [Beyerle, 2023](https://zenodo.org/records/8015187)
and `aib9_openmm.zip` and `aib9.out.zip` from
[John, version 2](https://zenodo.org/records/14679134) into `archives`.
Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The compact archive adapts these records by selecting frames, imaging
molecules, measuring angles, aligning clocks and deriving discrete
labels. It contains no complete Cartesian trajectory.

Run from a LandscapeMT checkout with a new output file and space for
a temporary 1.27 GB DCD. The study used Python 3.14.10, OpenMM 8.6.1
Reference, MDTraj 1.11.2 and MolSysMT `0.25.0+71.g39b27d1fe`. It
verifies the three source checksums and runs without GROMACS or PLUMED.

```bash
python -m devtools.studies.check_aib9 --archives archives --output aib9.npz
```

### Read the compact archive

Load with `allow_pickle=False`. Each physical field has a matching
`_metadata` entry for PyUnitWizard QuantityRecord. The
[lesson](../../../cookbook/aib9_passages.ipynb) shows the checked reader.

- `dcd_steps` and `log_steps` count integration steps. Multiply by
  `time_step` in ps. `dcd_rows` maps each DCD index to a PLUMED row,
  counting from zero. Use `plumed_first_step` and `plumed_stride` to
  recover the angular clock. `logged_volumes` and `dcd_volumes` use
  nm³. `temperatures` uses K.
- `quartets` holds 18 zero-based atom quartets in φ, ψ order, repeated
  across nine residues. `dcd_angles` and `seed_angles` use that order.
  `jump_phi` contains all nine φ values for 51 observations starting
  at each frame in `jump_indices`. These angles, `mdtraj_max_error`
  and the φ and ψ entries of `plumed_max_errors` use radians.
- `dcd_labels`, `plumed_labels` and `gromacs_labels` encode the five
  signs. `plumed_core` uses the stricter rule. `positions` and `boxes`
  are in nm, in `example_indices` order. The atom order follows the
  topology. `seed_energies` in kJ/mol uses axes for input file
  (GROMACS then OpenMM), original or inverted coordinates, and
  `force_groups`. The seed fields refer to the input GROs.
