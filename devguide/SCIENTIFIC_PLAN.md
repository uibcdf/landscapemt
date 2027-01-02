# LandscapeMT scientific plan

LandscapeMT will estimate conformational populations, relative free energies,
metastable states, and transition kinetics for molecular systems. The first
three phases use saved data to establish reference workflows for equilibrium
analysis, kinetics, and reweighting. Later phases cover rare events, sampling
orchestration, and generative ensembles. Experimental comparison and research
pilots have their own reference cases. The Python package foundation is tracked in
[LandscapeMT #2](https://git.uibcdf.org/MolI/landscapemt/issues/2).

## Development priorities

The phase numbers identify scientific objectives. Work can proceed in
parallel according to the inputs and methods each objective needs.
The [external library inventory](EXTERNAL_METHODS.md#study-inventory)
connects each objective to existing implementations, experiments and
outstanding checks before a provider or a native solver is selected.
The [enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md#development-sequence)
breaks the work on biased dynamics and conformational exploration into
ten stages. The first comparisons use saved observations and fixed
coordinates before launching new simulations.

1. **Validate molecular equilibrium estimates.** The
   [molecular studies](../docs/content/benchlab/molecular/index.md) check
   dihedral pairing, source identity, block sensitivity and the treatment
   of ambiguous pocket observations. The alanine dipeptide study checks
   the estimator on the same frames with a second implementation. Next,
   compare independent ensembles under matched physical conditions and
   measure uncertainty across replicates.
2. **Maintain the Metabasis pilot.** The optional adapter handles supplied
   discrete trajectories at one sampling interval. Repeat the
   [frame and transition checks](BENCHLAB_PLAN.md#metabasis-integration-checks)
   when either component changes. [LandscapeMT #4](https://git.uibcdf.org/MolI/landscapemt/issues/4)
   tracks the identity of unassigned frames and segment boundaries.
   Keep comparisons with proposed basins
   separate from this count and mapping test.
3. **Advance equilibrium reweighting independently.** The first
   [umbrella study](../docs/content/benchlab/benchmarks/umbrella_mbar.ipynb)
   tests MBAR on an asymmetric double well. Next, vary window spacing and
   correlation and check uncertainty across repeated fits. The
   [external comparisons](EXTERNAL_METHODS.md#umbrella-sampling) already
   cover unequal window sizes and both binned and binless WHAM.
   The [molecular exchange check](EXTERNAL_METHODS.md#molecular-exchange-and-sparse-checkpoints)
   covers sparse structures. Keep PyMBAR as the reference after the
   [26-window comparison](EXTERNAL_METHODS.md#molecular-umbrella-refits).
   Test restarts and compare independent runs at matched conditions.
   Include a [known joint distribution](EXTERNAL_METHODS.md#correct-marginals-and-incorrect-joint-probabilities)
   where both marginals and overlap conceal an error in the populations.
4. **Adopt further Metabasis methods individually.** Start with a comparison
   of classic stochastic steepest descent (SSD) and explicit basins. Qualify
   clustering, kinetic models and multiensemble kinetics separately as their
   public operations and reference cases become available.

### Checkpoint 1 January 2027

**Paused before molecular propagation.** Seven of the ten milestones
are complete. The new public operations are
[restart_candidates](../landscapemt/diagnostics/restarts.py) and
[assign_hairpins](../landscapemt/equilibrium/hairpin.py).
The [storage study](../docs/content/benchlab/molecular/aib9/restart_states.md)
and its [executed notebook](../docs/content/cookbook/restart_states.ipynb)
use the existing four 50 ns paths. The CLN025 comparison uses the
saved solution and crystal structures. The three remaining milestones
need fresh propagation and analysis.

The local working tree is based on `3807806`. It includes uncommitted
code, tests, documentation and compact data. On Python 3.14.10 in
`MolI_dev@3.14`, 226 selected tests passed across 14 modules.
`ruff check .`, `ruff format --check .` and `git diff --check` passed.
The [restart tests](../tests/test_restart_candidates.py) cover the
state inventory, clock offsets and a scripted branching example.
The [hairpin tests](../tests/test_hairpin.py) compare ensemble
assignments with the original single-template calculations.

The [Ixtlilton request](https://git.uibcdf.org/MolI/MolI-Infraestructura/issues/1)
was withdrawn before admission. No new simulation started. The
[driver incident](https://git.uibcdf.org/MolI/MolI-Infraestructura/issues/14)
blocks GPU monitoring. The loaded module was 580.196.07 under
`7.0.0-48-generic`. NVML and CUDA were 580.196.11, matching the
module installed for `7.0.0-56-generic`. Recheck the actual running
versions and device availability after maintenance.

### Resume the molecular studies

The [CLN025 paths](MOLECULAR_BENCHMARKS.md#short-cln025-dynamics)
and [CPU rehearsal](ADAPTIVE_SAMPLING_PLAN.md#cpu-rehearsal) can
proceed independently of GPU recovery. Obtain a fresh site turn for
the planned work. Run the commands from the checkout in the development
environment with the agreed resource limits. Use a fresh local output
directory. For CLN025, retrieve the original
[2RVD](https://files.rcsb.org/download/2RVD.pdb) and
[5AWL](https://files.rcsb.org/download/5AWL.pdb) PDB files again.
The driver checks their SHA-256 digests and Cα order against the
saved references. The compact Cα arrays alone lack the full topology.

```bash
mkdir -p benchlab_runs/branches_20270101
python -m devtools.studies.check_cln025_paths benchlab_runs/branches_20270101/cln025_paths.npz --nmr /path/to/2RVD.pdb --crystal /path/to/5AWL.pdb
python -m devtools.studies.run_aib9_cpu benchlab_runs/branches_20270101/branches_cpu.npz --runs benchlab_runs/branches_20270101/short
```

Check all four CLN025 paths for 51 observations each, label changes,
template choice and sustained passages. For the 160 ps CPU rehearsal,
verify the 12 parent choices and all state transfers. Its 2 ps dwell
criterion belongs to this short exercise. Keep its results separate
from the 20 ps criterion in the [8 ns protocol](ADAPTIVE_SAMPLING_PLAN.md#aib₉-branching-pilot).

For the longer experiment, verify monitoring, ownership and thermal
headroom on the assigned device. Set `device` to its verified OpenCL
index. Use the agreed pause at 89 °C, resume at 84 °C and stop at
91 °C. The driver handles molecular propagation. The site supervisor
enforces the resource and thermal limits.

```bash
python -m devtools.studies.run_aib9_branches benchlab_runs/branches_20270101/branches.npz --runs benchlab_runs/branches_20270101/long --device "$device"
```

For both Aib₉ drivers, use `--resume` only with trusted local files
from the same protocol. The CPU route retains completed matched sets.
The OpenCL route also supports recovery from complete 100 ps blocks.
Account for interrupted work separately. Recheck the 12 decisions
and the four controls, then report each arm's discoveries, retained
visits, passages by direction and actual cost. Add the compact archives,
BenchLab results and executed Cookbook lessons after verification.

### Next ten milestones

**1 January 2027.** Start from the 50 ns controls and the frozen
CLN025 structural criteria. The unit of replication is a fresh pilot.
Several children of one pilot share history.

| Order | Deliverable | Check |
| ---: | --- | --- |
| 1 | Identify usable restart frames in the public API. | Map each confirmed visit to the first saved state in that visit. Preserve misses, source indices and ties. |
| 2 | Measure the effect of storage frequency. | Compare 1, 2, 5, 10 and 20 ps grids on the same four Aib₉ paths. Count first discoveries and returns separately. |
| 3 | Check sensitivity to the observation clock. | Recover the first R2 inversion and test the effect of changing the offset of the 10 ps grid. |
| 4 | Audit the effect of eligibility on policy choices. | Compare unrestricted and sustained pools at fixed horizons. Verify every selected source and retain empty pools. |
| 5 | Freeze an independent Aib₉ experiment. | Match extension, uniform restart, least counts and FAST. Bind the source, selection and stochastic seeds before propagation. |
| 6 | Run the four fresh pilots and their branches. | Verify positions, velocities and box at each launch. Account for 8 ns of unique integration and any retries. |
| 7 | Measure what each child adds. | Compare sustained discoveries beyond the pilot, lineage and physical passages at equal cost. |
| 8 | Size a subsequent confirmation study. | Evaluate exact paired power at several assumed discordances and translate the design into simulated time. |
| 9 | Expose the CLN025 ensemble comparison. | Retain original frame IDs, nearest template, contact fraction, registry errors and undecided cases. |
| 10 | Challenge the hairpin criteria with physical paths. | Use independent solution and crystal starts and perturbed structures. Report label stability, transitions and limitations. |

### Validation record

The [restart study](../docs/content/benchlab/molecular/aib9/restart_states.md)
and [CLN025 study](../docs/content/benchlab/molecular/cln025.md) record
the evidence available at the pause. Items 6, 7 and 10 remain open.

| Order | Evidence |
| ---: | --- |
| 1 | `diagnostics.restart_candidates` retains all first-visit ties and distinguishes a missing state from an observed exit. |
| 2 | At 2 ps, 26 of 27 patterns would supply a state on first confirmation. At 10 ps, 19 do. |
| 3 | Eight of 50 offsets would capture the first strict-core arrival on R2. |
| 4 | Least counts gave the same sign pattern in three of 32 decisions when the pool changed. FAST gave 13 and uniform gave 21. |
| 5 | The [matched protocol](ADAPTIVE_SAMPLING_PLAN.md#aib₉-branching-pilot) freezes the starting states, selection rules, seeds and costs. |
| 6 | **Pending propagation.** The [8 ns driver](../devtools/studies/run_aib9_branches.py) and [CPU rehearsal](../devtools/studies/run_aib9_cpu.py) are prepared. Both await execution. |
| 7 | **Pending molecular outcomes.** [Branch scoring](../tests/test_restart_candidates.py) passed a scripted boundary test. The new matched sets will supply the actual comparisons. |
| 8 | The [design comparison](../docs/content/benchlab/molecular/aib9/restart_states.md#plan-a-larger-study) gives 88, 132 or 220 matched pilots for the three scenarios. |
| 9 | `equilibrium.assign_hairpins` reports nearest templates, registry errors and original indices. It reproduces the structural controls. |
| 10 | **Pending dynamics.** The [CLN025 driver](../devtools/studies/check_cln025_paths.py) is ready. The source digests and heavy-atom preparation were checked. The four trajectories remain to be generated. |

### December 31 follow-up milestones

**Working order after the first review on 31 December 2026.** Two
experiments retain the original frozen design. The following studies
test whether their analysis can transfer to other systems and estimators.

| Order | Question | Acceptance test |
| ---: | --- | --- |
| 1 | How much does a longer Aib₉ path add? | Verify the four 10 ns checkpoints, reach 50 ns per path and report discovery, both passage directions, thermal stability and cost at the [frozen horizons](ADAPTIVE_SAMPLING_PLAN.md#frozen-aib₉-protocols). |
| 2 | What changes if we restart once? | Compare the four fresh Aib₉ continuation and uniform restart pairs with the same charged time. Preserve misses, shared ancestry and the distinction between continuous and inherited passages. |
| 3 | Do adaptive decisions transfer to molecular trajectories? | Run matched short campaigns with two controls and five policies. Audit the eligible Aib₉ states separately. Count independent pilots and discordant outcomes. |
| 4 | Can we distinguish a hairpin from a compact decoy? | Anchor CLN025 to a verified structure. Check registry, native contacts, folding criteria and held-out decoys before launching campaigns. |
| 5 | Which observed structures account for SSD exits? | Reconcile the Metabasis basin profile against source frames including unassigned destinations, gaps and disconnected trajectories. |
| 6 | Does propagation predict independent paths? | Check multiple lag times, source support and held-out Chapman–Kolmogorov residuals without bridging gaps or joining runs. |
| 7 | What can these tests miss? | Validate finite-time survival on a known process and a projection hiding a slow variable. Repeat predictive checks on the independent alanine panels. |
| 8 | How robust are exchange uncertainties? | Refit PyMBAR after synchronized omissions spanning all replicas. Exercise permutations, restarts and invalid panels. |
| 9 | Can we replay a periodically biased molecular coordinate? | Check a well-tempered torsion across the seam, including sparse observations, restart, energy and time-aligned weight inputs. Compare an independent engine. |
| 10 | How variable is a steady-state recycling estimate? | Exercise stochastic resampling, conserved weights and independent-run uncertainty against a known first-passage time. Check a real WESTPA archive. |

### December 31 follow-up results

Evidence for the second set, recorded on Python 3.14.10 in
`MolI_dev@3.14`. The local Metabasis checkout at `887cfe5` includes
working-tree changes. Test for the public capabilities when using a
different build.

| Order | Evidence and remaining limits |
| ---: | --- |
| 1 | All four [Aib₉ continuations](../docs/content/benchlab/molecular/aib9/continuation.md) reached 50 ns. The [replay](../docs/content/cookbook/aib9_continuation.ipynb) recovers 27 sustained intermediate patterns and one R → L passage on R2. Its first confirmed strict-core visit ended before the next full state. |
| 2 | The [four matched pairs](../docs/content/benchlab/molecular/aib9/pairs.md) cost 12 ns. Continuation discovered nine new sustained sign labels and uniform restarts seven. Neither arm crossed between helices. |
| 3 | [Molecular transfer](../docs/content/benchlab/molecular/alanine_dipeptide/screen.md) covers 24 independent pilots, 576 replayed restarts and two controls. Only one success differed across arms. The Aib₉ proposals are an eligibility check. |
| 4 | [CLN025 controls](../docs/content/benchlab/molecular/cln025.md) distinguish two artificial shifts and leave the 5AWL crystal register undecided. Evaluate physical decoys before comparing folding policies. |
| 5 | [Exit mapping](../tests/test_propagation.py) matches Metabasis counts for a resolved crossing, an unresolved destination and a gap. The [lesson](../docs/content/cookbook/kinetic_predictions.ipynb) recovers the original structures. |
| 6 | [Propagation tests](../landscapemt/kinetics/validation.py) cover sliding and first-offset counts, missing intervals, terminal states, unseen destinations, physical lags and independent identities. |
| 7 | In the [finite-time comparison](../docs/content/benchlab/benchmarks/propagation.md) both exact projections predict endpoints well while only one contains the slow event. The 20 ps alanine joint error exceeds 0.20. |
| 8 | [Exchange refits](../docs/content/benchlab/benchmarks/exchange_intervals.md) use 64 independent controlled runs, two interval lengths and a new OpenMMTools replay with nine exchanges. Short blocks undercovered in the persistent example. |
| 9 | [Periodic replay](../docs/content/benchlab/benchmarks/bias_history.md) matches GROMACS with PLUMED log weights within 3.46 × 10⁻⁸. Keep normalization before and after updates distinct. The source frames are unbiased. |
| 10 | [Independent recycling](../docs/content/benchlab/benchmarks/recycling.md) gives 24.025 ps against 24 ps and the WESTPA v7 audit again recovers 39 events in 9,985 segments. Stationarity and independent runs are explicit inputs. |

### Previous ten milestones

**Working order for 2026-12-31.** These are deliverables across the
scientific phases. The equilibrium reference, campaign API and saved
simulation work can advance in parallel. The two Aib₉ controls answer
different questions. Neither is evidence for an adaptive policy.

| Order | Deliverable | Evidence for completion |
| ---: | --- | --- |
| 1 | [Preserve observation identity through Metabasis](https://git.uibcdf.org/MolI/landscapemt/issues/4) | Reject lossy source indices. Map basin names to stable IDs, recover the three reference transitions in all 12 input orders and detect a changed archive or source map. See the [replay lesson](../docs/content/cookbook/basin_trajectories.ipynb). |
| 2 | [Measure equilibrium agreement and missing coverage](https://git.uibcdf.org/MolI/landscapemt/issues/7) | With a known target, quantify the population error and uncertainty across independent runs. Without it, expose unvisited basins, unassigned mass, trapped starts and transition counts separately. Repeat on independent alanine dipeptide ensembles and check the [AlloMT handoff](https://git.uibcdf.org/MolI/landscapemt/issues/1) and [pocket example](https://git.uibcdf.org/MolI/landscapemt/issues/3). |
| 3 | [Replay and resume a complete adaptive round](ADAPTIVE_SAMPLING_PLAN.md#implementation-sequence) | Use a public operation to recover the ordered eligible pool, scores, random draws, parent frames, child attempts and cost. Interrupt one campaign and retry one child without changing parent identity or double-counting time. |
| 4 | [Extend the Aib₉ conventional reference](ADAPTIVE_SAMPLING_PLAN.md#conventional-reference-before-adaptive-restarts) | Preserve the 10 ns files, validate all four checkpoint boundaries and extend to 50 ns per path under a new fixed budget. Report discovery curves, confirmed passages in either direction, thermal behavior and cost even when there are no inversions. |
| 5 | [Isolate the effect of a restart on Aib₉](ADAPTIVE_SAMPLING_PLAN.md#conventional-reference-before-adaptive-restarts) | Run fresh paired controls from the four matched 100 ps states. Compare continuation and one uniform restart at equal integrated time. Freeze launch eligibility, timing and velocity handling before running. Score lineage and continuous passages separately. |
| 6 | [Qualify additional Metabasis operations](BENCHLAB_PLAN.md#metabasis-integration-checks) | Test classic SSD against explicit basins and unresolved cases when available. Separately measure probability errors from selected starts on fixed funnel pilots. Validate each estimator on unseen paths before using its populations. |
| 7 | [Compare adaptive policies on independent campaigns](ADAPTIVE_SAMPLING_PLAN.md#implementation-sequence) | Compare least counts, FAST and AdaptiveBandit against both controls. Challenge kNN-AS and REAP on a second grid and starting basin. Use paired power estimates and fresh campaigns. After Aib₉, check transfer to [CLN025](MOLECULAR_BENCHMARKS.md#folding-with-chignolin). Report inconclusive comparisons. |
| 8 | [Validate reweighting across independent runs](BENCHLAB_PLAN.md#milestone-4--phase-3-reweighting-and-time-dependent-protocols) | Keep PyMBAR as the reference. Compare periodic WHAM under compatible assumptions, vary overlap and correlation, and measure uncertainty coverage. Check restarted multistate files with missing or duplicated iterations. |
| 9 | [Replay time-dependent biases](ENHANCED_SAMPLING_PLAN.md#development-sequence) | Recover the profile of a known model from moving restraints. Verify deposition order, work or log weights and restart equivalence in separate well-tempered metadynamics tests. Compare the chosen OpenMM or GROMACS route with PLUMED where applicable. |
| 10 | [Read and audit WESTPA results](#analysis-of-saved-rare-event-simulations) | Recover coordinate ancestry and weight transfer separately. Validate conservation under resampling and recycling, reject missing iterations and reproduce a known steady-state flux and first-passage time. |

Keep each implemented result accessible through the public API, a
[BenchLab study](BENCHLAB_PLAN.md) and a runnable [Cookbook example](../docs/content/cookbook/index.md).
Track package and provider checks in [LandscapeMT #2](https://git.uibcdf.org/MolI/landscapemt/issues/2).
Pending reviews include [DepDigest channel hints](https://git.uibcdf.org/MolI/landscapemt/pulls/6)
for [#5](https://git.uibcdf.org/MolI/landscapemt/issues/5) and the
[Recorda guide](https://git.uibcdf.org/MolI/landscapemt/pulls/8).
Recheck the PyUnitWizard minimum, caller unit policy, import behavior
without the BenchLab extension and installed-package evidence as part
of that work.

### Previous validation record

Working evidence from 31 December 2026 on Python 3.14.10 in `MolI_dev@3.14`.
The milestones refer to the scope tested below. Keep production claims
separate from controlled examples.

| Order | Result and remaining work |
| ---: | --- |
| 1 | [Mapping checks](../tests/test_basin_trajectories.py) cover the twelve input orders, exact IDs and both parts of the archive binding. |
| 2 | [Independent alanine panels](../docs/content/benchlab/molecular/alanine_dipeptide/panels.md) and [sampling diagnostics](../tests/test_sampling_quality.py) cover estimated and exact targets, absent basins and trapped starts. AlloMT at `260e609` passed its live consumer example with `--landscapemt`. The [conditional pocket controls](../tests/test_equilibrium_phase1.py) passed. The 100 ps panels leave positive φ unvisited. |
| 3 | The [round lesson](../docs/content/cookbook/adaptive_replay.ipynb) recovers the same selected parent after interruption and charges 225 attempted steps for 200 accepted steps. Snapshots are local, single-writer and bound to output paths. Engine checkpoint recovery stays with the application. |
| 4 | The [continuation design](ADAPTIVE_SAMPLING_PLAN.md#frozen-aib₉-protocols) passed verification of all 400 original files and four saved endpoints. See item 1 in the [new validation record](#validation-record) for the experiment. |
| 5 | The [paired controls](ADAPTIVE_SAMPLING_PLAN.md#frozen-aib₉-protocols) fixed eligibility, parent draws, velocities, budget and scores before propagation. See item 2 in the [new validation record](#validation-record) for the results. |
| 6 | The [SSD study](../devtools/studies/check_ssd_holdout.py) found one and two expected minima in the analytic controls. Assignment sensitivity on held-out paths and large probability errors from start f preclude adopting these populations as an equilibrium reference. Validate mixing and exit statistics separately. |
| 7 | [Independent campaign screen](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.md) covers 48 pilots, nine arms, two grids, a misleading projection and nuisance features. No general winner emerged. Molecular validation on Aib₉ and CLN025 remains open. |
| 8 | [Periodic window refits](../docs/content/benchlab/benchmarks/window_refits.md) compare PyMBAR with binless WHAM and include 128 independent interval checks. [NetCDF restart tests](../tests/test_openmmtools_reader.py) cover missing and repeated records. The jackknife assumes fixed windows. |
| 9 | [Bias replay](../docs/content/benchlab/benchmarks/bias_history.md) covers switching work, three pulling speeds, explicit hill histories, OpenMM force evaluation and GROMACS with PLUMED. The live two-particle restart agrees before, at and after deposition. Molecular reweighting remains a separate follow-up. |
| 10 | [WESTPA v7 audit](../docs/content/benchlab/benchmarks/recycling.md) matches every independent arrival and verifies the 24 ps synthetic first-passage time. The reader covers one fixed active target with explicit transfer records and a pending final group. |

Reproduce the downstream check from the LandscapeMT root with the
neighboring AlloMT checkout.

```bash
PYTHONPATH="$PWD:$PWD/../allomt/src" python -B ../allomt/examples/compare_mechanism_controls.py --landscapemt
```

The Metabasis checkout was editable at `887cfe5` with additional local
SSD work. A clean release of the base commit alone has not been qualified
for this operation. Use the public provider method when available and
retain unresolved assignments. Graph construction and SSD belong to
Metabasis.

## Inputs and results

The scientific claims depend on how the samples were obtained and which
distribution or dynamics the analysis targets.

| Input | What the workflow needs | Result supported by those data |
| --- | --- | --- |
| Unordered structures or independent samples | Structure identities and, for equilibrium estimates, a justified target ensemble and any required weights | Structural distributions and candidate conformations. Equilibrium populations and relative free energies when the sampling supports them. |
| Time-ordered trajectories | Physical times or a known sampling interval, continuous segments, and the dynamical conditions | Time correlations and transitions at a defined lag. Kinetic estimates after validation. |
| Biased or multiensemble simulations | The target state, sample-to-state or window mapping, and the bias or energy information required by the estimator | Reweighted equilibrium observables in the target ensemble. Kinetic estimates only with a method validated for those dynamics. |
| Weighted-ensemble simulations | Segment weights, lineage, physical time, and the source, target, and recycling rules | Weighted path statistics, target fluxes, and first-passage times under a validated protocol. |

Use the public MolSysMT API for molecular forms, atom selections, structure
indices, periodic geometry, alignments, and descriptors such as distances,
contacts, and dihedrals. Keep the correspondence between every feature row
or state assignment and its source molecular system, trajectory, and
structure index. Preserve trajectory and replica boundaries, including gaps
and restarts. When a form supports chunked reads, check that chunking preserves
sample order and the results of the same in-memory analysis.

Results carry the feature definitions, selection and index mappings, units,
target conditions, method and parameters, input references, and software
versions needed to interpret and reproduce them. Report uncertainty and flag
estimates with inadequate sampling separately from invalid inputs. Preserve
that distinction when exporting results or representative structures. Record
whether weights came from correcting a simulation bias, resampling trajectory
segments, correcting a generative proposal, or fitting experimental data.
Keep the weight convention and its association with samples or segments.

## Phase 1 Equilibrium distributions and free-energy profiles

Start with one or two physically interpretable variables, such as a distance
or a dihedral. Establish a histogram estimator for probability densities and
populations of explicitly defined basins. Accept per-sample weights when
provided by a documented method and verify their alignment with the samples.
Respect the period of angular coordinates. At the target temperature $T$,
estimate $\Delta F(\xi) = -k_B T \ln[p(\xi)/p(\xi_\mathrm{ref})]$ from
densities in the declared coordinates. Use $RT$ for molar energies. Record
the sampled reference, binning, and energy units. Report undersampled
regions as such and report barriers only as estimates along the stated
coordinates. Evaluate continuous density estimators against this baseline
when needed.
[Shirts and Ferguson on estimating free-energy surfaces](https://doi.org/10.1021/acs.jctc.0c00077)

Use [conditional populations](../docs/content/conditional_populations.md)
to compare starting conformations within shared regions. Inspect raw
support, weight concentration and unassigned outcomes. The
[hidden-coordinate control](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
demonstrates disagreement despite overlap. Agreement by itself cannot
exclude a region missed by every trajectory.

When an independent population reference has negligible uncertainty,
[compare sampling strategies](../docs/content/sampling_comparison.md)
on fresh matched campaigns. Use one estimate per strategy and campaign,
with the same total integration budget. Distinguish meeting an absolute
error requirement from demonstrating a practically relevant improvement
over every alternative. The [rotated double well experiment](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/sampling_budget.md)
illustrates why these questions can have different answers.

**Acceptance for the first increment.** Recover the unequal populations and
relative free-energy profile of a synthetic asymmetric double well. Derive
reference bin masses independently from the known equilibrium density and
declare tolerances before testing. Check uncertainty across repeated samples
and use block or trajectory resampling for correlated inputs. On a saved
alanine dipeptide trajectory, use MolSysMT to obtain the periodic backbone
dihedrals $\phi$ and $\psi$. Compare the profile and basin populations with an
independent reference at the same force field, solvent conditions, and
temperature. Check angular wrapping, units, and source-structure mappings.
[Alanine dipeptide benchmark](https://doi.org/10.1038/s41524-023-01189-z)

### Data-driven basin discovery

Use density peak clustering when Metabasis supports it. Propose basins
and observed representative structures in a declared feature space.
Record the density estimate, feature metric and assignments. Check their
stability across resamples and plausible feature choices. Use time-resolved
evidence from Phase 2 to assess metastability.
[Density peak clustering](https://arxiv.org/abs/1802.10549)

**Acceptance.** Recover the supported basins of a distribution with unequal
populations and test a unimodal case to detect spurious splitting. Compare
assignments and basin populations across independent samples. Surface
unstable assignments and sparsely sampled basins in the result.

## Phase 2 Metastability and transition kinetics

### First consumer workflow

LandscapeMT supplies ordered microstate assignments for trajectories with
the same state definition, dynamics and sampling interval. Keep a mapping
from each trajectory and position to its system, replica, segment, original
`structure_indices`, physical time and observation status. Preserve the
ordered observations for path tests. In particular, `-1` in LandscapeMT
basin assignments means an observed frame outside the defined basins.
Metabasis interprets `-1` in a trajectory as a break in continuity. Require
an explicit decision to model such observations as another state or to
break the path. Preserve the reason and the source frame in either case.

`landscapemt.kinetics.state_trajectories_from_basins` reads the
ordered source table and segment lengths in a `basin_populations`
result. Assign stable state IDs by basin name. Each segment needs a
single trajectory key. Different segments may share that key.
Provide times in assignment order or declare the interval at the
counting step. The [three-run example](../docs/content/cookbook/basin_trajectories.ipynb)
uses the retained binding to verify an archive against its source
map before replay.

`landscapemt.kinetics.build_transition_network` uses the public Metabasis
`TransitionNetwork` to count adjacent states. Its result retains the original
assignments and the state IDs sent to Metabasis. Use `iter_source_pairs()`
to recover the run and both structure indices for every transition.
Preserve independent runs, restarts and gaps. Continue across read blocks
only within a continuous segment. Check the physical interval from the
selected times, including stride. Changing `dt` alone cannot select pairs at
a longer lag. Use a qualified Metabasis counting operation for longer lags.

Keep three quantities distinct. Phase 1 populations use eligible samples
and their justified statistical weights. A graph built from adjacent pairs
counts each pair origin once, excluding the final frame of each segment.
A stationary distribution requires a specified transition law and supporting
evidence. Never use equilibrium sample weights as integer edge multiplicities.

### Conformational networks and basin discovery

Use the molecular mapping to interpret a Metabasis transition network as
a conformational network. Evaluate classic SSD on a declared grid with
recorded dimension, node order and seed. Map public node IDs and proposed
basins back to observed structures. Report unresolved nodes, cycles and
their sample coverage separately from input gaps. Keep successor algorithms
under evaluation in Metabasis until they have a supported public interface.

Compare proposed regions with explicit basins on independent paths. Test
whether preparations inside each region lose memory before first exit at
the stated observation times. Separate survival from return, and changes in
membership from mergers across time scales. Allow competing boundaries or
insufficient evidence. Evaluate free-energy and temporal hierarchies,
cut-based profiles and coordinate-dependent diffusion through Metabasis
as each method becomes available.

### Markov state models and transition paths

Build a reference workflow for trajectories of one dynamical condition.
Compute features with MolSysMT. Target Metabasis for time-lagged independent
component analysis (TICA), the variational approach for Markov processes
(VAMP), clustering and Markov state model (MSM) estimation at a declared
physical lag. Check coverage and connectivity before estimating rates.
Use reversible estimation when detailed balance is justified. Keep the
microstate-to-structure mapping and use a method such as PCCA+ to derive
metastable macrostates from a validated model. Select representative
observed structures using a declared criterion
and retain their source indices. [TICA](https://doi.org/10.1063/1.4811489) · [MSM construction and validation](https://doi.org/10.1063/1.3565032) · [PCCA+](https://doi.org/10.1016/j.laa.2004.10.026)

For specified source and target states, use transition path theory (TPT) to
estimate committors, reactive fluxes, and dominant paths. Report mean first
passage times with the starting distribution and time units. Compare apo and
bound conditions in a common state definition when the molecular mapping
supports it. Estimate each condition from its own trajectory data.
[Transition path theory](https://doi.org/10.1137/070699500)

### Estimation from selected starting conformations

An adaptive campaign can start many short trajectories from deliberately
selected structures while propagating them with the same unbiased dynamics.
Preserve the selection history and trajectory boundaries. Treat pooled frame
frequencies as observations of the collected samples. Evaluate a suitable MSM
estimator or Koopman reweighting for equilibrium populations and kinetics
under the shared dynamics. [Variational Koopman models](https://doi.org/10.1063/1.4979344)

If the Markov model fails validation after revisiting the features and lag,
evaluate a hidden Markov model when memory from the projection is a plausible
cause. Retain the reference MSM and compare predictions on held-out
trajectories. Report a kinetic estimate as unsupported when the data still
offer inadequate evidence. [Projected and hidden Markov models](https://doi.org/10.1063/1.4828816)

**Acceptance.** Recover stationary populations, relaxation times, and first
passage times on a synthetic Markov chain with known transition probabilities.
Test that gaps and trajectory boundaries never create spurious counts.
Test short runs initiated disproportionately in one basin against a reference
that represents the shared dynamics at equilibrium. Include a projection that
obscures a slow coordinate and measure the lost relaxation mode against the
full-coordinate reference, even if the projected labels pass a memory test.
On a molecular reference dataset, assess sensitivity to the features
and lag and check implied timescales, Chapman–Kolmogorov predictions, and
uncertainty on data reserved from model selection. Qualify reactive fluxes
separately on a network with a known solution.

## Phase 3 Reweighting saved simulations

For [fixed torsional windows](../docs/content/periodic_umbrellas.md) with
a common Hamiltonian and temperature, `PeriodicUmbrellas` specifies both
the applied restraints and the saved-angle calculation.
`periodic_umbrella_samples` supplies the state and structure mapping for
the unrestrained target. The [joint population check](../docs/content/benchlab/benchmarks/periodic_umbrellas.md)
shows how a second coordinate can expose incorrect sampling even when
window overlap stays unchanged.

For umbrella sampling, `landscapemt.reweighting.mbar_weights` uses the
multistate Bennett acceptance ratio (MBAR) through PyMBAR. Supply reduced
potentials for all windows and the target, with observations grouped by
window. Refit after each block omission to propagate uncertainty in the
estimated weights. Compare binless WHAM from bussilab and binned WHAM
from Grossfield on compatible window data. Derive counts from the retained
observations and keep each window's contribution explicit after filtering.
For [saved multistate runs](../docs/content/benchlab/benchmarks/saved_multistate.md),
`read_openmmtools` pairs the energy table with optional checkpoint
references. `MultistateSamples` separates generating states, evaluation
masks and original frame identities. `multistate_weights` checks the
required energies and restores PyMBAR weights to source order. The
current reader handles a single ReplicaExchange 0.2 segment.
Check window overlap, sample coverage, and the effect
of temporal correlation on uncertainty. Reuse the equilibrium profile
estimator with weights for the declared target ensemble. For time-dependent
bias, preserve the engine's log weight, timestamp, temperature and update
schedule. The [PLUMED study](EXTERNAL_METHODS.md#well-tempered-metadynamics)
shows how deposition timing affects reconstruction. The
[enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md#saved-observations)
defines the evidence needed to associate a weight with a structure.

For multiensemble kinetics, evaluate dTRAM and TRAM through Metabasis
when the required estimators, bias information and continuous trajectories
are available. Check kinetic support in each ensemble separately from
thermodynamic overlap.
[MBAR](https://doi.org/10.1063/1.2978177) · [Metadynamics reweighting](https://doi.org/10.1021/jp504920s) · [TRAM](https://doi.org/10.1073/pnas.1525092113)

**Acceptance.** Reconstruct a known unbiased distribution from overlapping
synthetic umbrella windows and compare a molecular example with an independent
implementation under matching assumptions. Exercise poorly connected windows,
missing bias information, and insufficient sample support. Qualify each added
protocol against its own reference case and required metadata.

When simulated or experimental pulling data are available, evaluate a
separate reconstruction from nonequilibrium work, such as Hummer–Szabo.
Record the driving protocol, work convention, initial ensemble, temperature,
and coordinate and time alignment. Compare with an equilibrium profile and
quantify sensitivity to the work distribution and sample count.
[Work-based free-energy reconstruction](https://pmc.ncbi.nlm.nih.gov/articles/PMC31107/)

## Phase 4 Rare events and sampling orchestration

### Analysis of saved rare-event simulations

Use weighted ensemble as the first rare-event integration. The
[WESTPA archive check](EXTERNAL_METHODS.md#weighted-ensemble) identifies
completed segments and separates coordinate ancestry from weight transfer.
Build the first reader around these two relations. Preserve the segment-to-structure
mapping, physical durations, weights, and lineage, including resampling and
recycling information required by the chosen estimator. Verify that the
target is active and every completed iteration is accounted for before
averaging [recycled weight](EXTERNAL_METHODS.md#recycling-and-missing-iterations).
Check the [known first-passage time](EXTERNAL_METHODS.md#first-passage-with-immediate-recycling)
and reject ambiguous gaps. Convert steady-state flux to a mean
first-passage time only under a validated recycling protocol and starting
distribution. [WESTPA 2.0](https://doi.org/10.1021/acs.jctc.1c01154) · [WE steady-state flux](https://westpa.github.io/westpa/overview.html)

**Acceptance.** Check weight conservation across resampling and trace
reactive paths to source segments. Recover known flux and mean first-passage
time on a synthetic case. Compare a saved WESTPA dataset with an independent
analysis using the same source, target, and recycling rules. Use independent
runs to assess uncertainty and exercise a case that provides insufficient
evidence for a steady-state rate. Qualify live orchestration separately from
saved-result analysis.

### Adaptive and replica-exchange execution

Build adaptive sampling around the analysis results. Select starting
conformations using an explicit exploration criterion, delegate dynamics to
OpenMM or GROMACS, and feed the resulting trajectories back to LandscapeMT
for analysis. The [enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md)
compares engine capabilities, PLUMED, Colvars and possible LandscapeMT
implementations for each bias. Record the starting structure and parent
trajectory, random seeds, engine and settings. For temperature replica
exchange (parallel tempering or REMD), preserve the mapping between replicas
and thermodynamic states and the exchange history. Apply estimators to these
outputs only where their sampling and continuity requirements are met.
[Replica-exchange molecular dynamics](https://doi.org/10.1016/S0009-2614(99)01123-9)

The [public selection API](../docs/content/starting_frames.md) draws
distinct parents uniformly or balances them across observed strata.
The [pentalanine lesson](../docs/content/cookbook/starting_frames.ipynb)
uses MolSysMT to recover six structures and runs one short OpenMM
segment per structure. A retry recovered the same parent and segment.
The [paired comparison](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
measures the effect of selection on population error at a fixed budget.
The [tetrapeptide pilot](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md)
executes two restart rounds in a notebook. The [duration calibration](ADAPTIVE_SAMPLING_PLAN.md#duration-calibration)
set the budget for a [paired comparison](ADAPTIVE_SAMPLING_PLAN.md#paired-molecular-comparison)
of first discovery across six strategies. At 500 ps per arm the comparison
could not establish a gain against both controls. The
[planning study](ADAPTIVE_SAMPLING_PLAN.md#longer-two-path-calibration)
separates the duration of each campaign from the number of independent
pairs needed for a future comparison. The
[interval study](ADAPTIVE_SAMPLING_PLAN.md#interval-experiment)
tracks third-region discovery across unequal rounds. Use
`landscapemt.diagnostics.trace_campaign_lineage` to inspect confirmed
visits retained by one descendant. Campaign recovery after
an interruption and accuracy against a molecular equilibrium reference
remain open.

For uninterrupted segments, `landscapemt.kinetics.extract_passages`
tracks routes between two sustained endpoint visits. The
[Aib₉ experiment](ADAPTIVE_SAMPLING_PLAN.md#aib₉-route-resolution)
recovers five passages in a single trajectory. The finer observation
grid separates five of six apparent double changes. These data measure
the resolution of the recorded routes. The
[OpenMM pilot](ADAPTIVE_SAMPLING_PLAN.md#solvated-openmm-pilot)
checks the new Hamiltonian on two boxes and uses
`landscapemt.diagnostics.npt_block_drift` on separate short paths.
The [extended controls](ADAPTIVE_SAMPLING_PLAN.md#extended-pressure-controls)
support 100 ps of additional pressure control for the four starting
states. They identify one sustained intermediate without a helix
inversion. Testing adaptive selection still requires paired experiments.
The [conventional reference](ADAPTIVE_SAMPLING_PLAN.md#conventional-reference-before-adaptive-restarts)
uses four 10 ns paths to distinguish brief sign changes, sustained
visits and confirmed passages. The [continuation](../docs/content/benchlab/molecular/aib9/continuation.md)
reaches 50 ns on all four paths. The [paired experiment](../docs/content/benchlab/molecular/aib9/pairs.md)
tests a single uniform restart on fresh pilots.
Use `landscapemt.diagnostics.simulation_throughput`
to report the cost of independent workers and the output of an
overlapping schedule. Keep integrated time and wall time separate
when planning matched comparisons.

The [first adaptive comparison](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
measured discovery under continuation, random restarts, inverse counts,
least counts and a directed FAST policy. The [adaptive sampling plan](ADAPTIVE_SAMPLING_PLAN.md)
connects this evidence to the De Fabritiis papers, HTMD protocols and
other research candidates. The [molecular benchmark panel](MOLECULAR_BENCHMARKS.md)
defines separate tests of basin discovery, helix inversion and folding.
The [AdaptiveBandit experiment](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
isolates the effect of the probability estimate on two sets of fresh
pilots. The short molecular pilot uses symmetric counts to exercise the
selector. Validate estimators for selected starts before using this
model in a production comparison. Preserve selection history, performance at a
fixed budget and the reason for stopping. Compare [new coordinates](ENHANCED_SAMPLING_PLAN.md#coordinate-discovery)
on independent campaigns before changing a sampling policy. Evaluate
coverage separately from equilibrium inference and kinetic prediction.

**Acceptance.** Run a small adaptive round through one selected engine and
trace the produced data to their seed structures and run settings. Verify
that retries preserve trajectory identity and that segments from separate runs
stay separate. Compare the adaptive selection criterion with a baseline at
equal total simulated time under the same dynamics. Use independent repeats
and a declared measure such as recovered basin coverage or uncertainty in a
target population. Validate replica exchange against a reference with known
exchange events and thermodynamic-state assignments before adding that route.

## Phase 5 Generative ensembles and exploratory projections

Receive samples from an optional generative provider such as BioEmu, retain
the model and input identity, and compare conformational coverage and selected
distributions with an independent reference. Use candidate structures as
starting points for physical sampling where appropriate. Validate any
equilibrium population claims for the chosen model and domain. Independent
generated structures provide a structural ensemble. A kinetic analysis
requires data with a validated interpretation in physical time.
[BioEmu equilibrium ensemble study](https://doi.org/10.1126/science.adv9817)

Use principal component analysis (PCA) as a baseline for describing
structural variation. Consider variational autoencoders for nonlinear
structural features and VAMPnets when the goal is to learn a kinetic
representation from trajectories. Compare kinetic predictions with the TICA
and MSM reference. Use UMAP and t-SNE for visual exploration, with quantitative
landscape estimates based on declared collective variables and validated
estimators. Standard UMAP and t-SNE can distort densities in their embeddings.
[VAMPnets](https://doi.org/10.1038/s41467-017-02388-1) ·
[Density preservation in low-dimensional embeddings](https://pmc.ncbi.nlm.nih.gov/articles/PMC8195812/)

**Acceptance.** Measure conformational coverage and the agreement of
predeclared observables against a reference. Keep projected rows linked to
their source structures and evaluate learned features on held-out data.

## Experimental comparison and ensemble refinement

Begin with a class of observables, such as NMR chemical shifts, and obtain
independent experimental data at matched conditions. Predict the observables
from the simulated ensemble with an explicit forward model. Carry the
measurement uncertainty and account for uncertainty in the forward model.
When the prior ensemble has adequate support for the measurements, test
Bayesian maximum-entropy reweighting and report the change in weights and
effective sample size. Keep both the prior and refined ensemble available
for comparison. [Bayesian maximum-entropy reweighting with NMR data](https://pmc.ncbi.nlm.nih.gov/articles/PMC7515419/)

**Acceptance.** Recover known observables in a synthetic case. On an
experimental dataset, compare the prior and refined predictions on
observables excluded from fitting. Check whether improved agreement is
sensitive to the forward model or depends on a small number of conformations.

## Research pilots

Evaluate each pilot against a reference for its intended result. Record the
conditions, datasets, metrics, and compute budget used in the comparison.

1. **Generative proposals for reactive paths.** Evaluate Gen-COMPAS first.
   Use diffusion-generated intermediates between known endpoints as proposals
   for short physical simulations. Check whether the resulting paths recover
   known routes. Calibrate the committor, the probability of reaching the
   target before returning to the source, using independent unbiased runs.
   Compare path coverage and computational cost with a physical sampling
   baseline. [Gen-COMPAS](https://doi.org/10.1038/s41586-026-11025-1)
2. **Generative sampling with statistical correction.** Evaluate sequential
   Boltzmann generators against a declared physical potential. For methods
   such as Enhanced Diffusion Sampling, record when the target is the base
   diffusion model's distribution. Measure weight concentration, effective
   sample size, and agreement of basin populations and free-energy differences
   with an independent reference for the stated target.
   [Sequential Boltzmann generators](https://proceedings.mlr.press/v267/tan25a.html) ·
   [Enhanced Diffusion Sampling preprint](https://arxiv.org/abs/2602.16634)
3. **Emulation of dynamics at a physical lag.** Evaluate a model such as TITO
   against independent trajectories from the declared dynamics. Assess both
   equilibrium populations and kinetic predictions, including transitions at
   the claimed lag, relaxation times, and first-passage times. Define the
   tested molecular systems and conditions before making transfer claims.
   [TITO](https://doi.org/10.1126/sciadv.aed2333)

## Integration with MolSysSuite

LandscapeMT owns the molecular workflows for conformational thermodynamics
and kinetics. It can pass representative structures, state assignments,
populations and uncertainty to TopoMT for pocket analysis, AlloMT for
allosteric interpretation and BindingMT for binding-specific studies.
ElastNetMT owns elastic-network operations.
[Scientific coordination in LandscapeMT #1](https://git.uibcdf.org/MolI/landscapemt/issues/1)

### Metabasis as an optional provider

| Responsibility | Scientific owner |
| --- | --- |
| Molecular representations, selections, geometry and trajectory access | MolSysMT |
| Molecular features, sampling provenance, equilibrium profiles and reweighting, representative structures, rare-event workflows and BenchLab | LandscapeMT |
| General numerical discretization and clustering, transition networks, graph and kinetic estimators, their uncertainties and method validation | Metabasis |

The [MolSysSuite ownership decision](https://git.uibcdf.org/MolI/MolSysSuite/src/commit/934d3b2ef2c6f9b91b2a41e992d417c671a1f390/devguide/rollouts/component_admissions_20261227.md#metabasis)
identifies the responsibilities above. [Metabasis #1](https://git.uibcdf.org/MolI/metabasis/issues/1)
tracks the first shared reference. The [reviewed provider revision](https://git.uibcdf.org/MolI/metabasis/src/commit/887cfe53baa06b8d127bdf4a4bbaeb79837ad20b/metabasis/__init__.py)
exposes `TransitionNetwork` and discrete trajectory I/O. The
[optional engine review](optional_engine_review.md) identifies the tested
source build and its scope. Treat stochastic propagation and SSD as separate
candidates for integration.

For each operation, record the tested provider revision and public entry
point, reproduce an independent reference through LandscapeMT and check
source mappings, units, uncertainty and failure cases. Record the measured
integration before declaring a dependency. Load Metabasis only on request
through DepDigest. Verify that equilibrium analysis and BenchLab remain
usable without it and diagnose an unavailable requested operation.

Metabasis can use BenchLab inputs in optional experiments while its package
remains independent of LandscapeMT and MolSysMT. Coordinate missing operations
with Metabasis and keep research scripts outside the LandscapeMT runtime.

### Support libraries

- **PyUnitWizard** handles physical quantities, with explicit target units at
  numerical boundaries and preserved units in exported quantities. Validate
  conversions under a non-default application policy.
- **ArgDigest** validates and normalizes public arguments such as feature
  definitions, lag times, weights, and method parameters.
- **DepDigest** checks and loads optional backends when their route is
  selected. Saved-data analyses can run with the dependencies of their own
  route.
- **SMonitor** carries structured diagnostics for issues such as insufficient
  samples, invalid units, or an unavailable requested backend.
- **Ackredit** optionally records the methods, references, and software
  actually used in a calculation. Preserve completed scientific results when
  attribution is unavailable.

The first increment is complete when the Phase 1 explicit-basin reference
cases pass and the results are traceable to the selected source structures.
Qualify each subsequent method on the input profile it supports before
expanding that profile. [MolSysSuite integration rules](../MOLSYSSUITE_GUIDE.md#applicable-support-libraries-and-developer-tools)
