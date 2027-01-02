# Development guide

The [1 January 2027 checkpoint](SCIENTIFIC_PLAN.md#checkpoint-1-january-2027)
records the pause after seven of the [ten milestones](SCIENTIFIC_PLAN.md#next-ten-milestones).
The [validation record](SCIENTIFIC_PLAN.md#validation-record) links each
result to its evidence. The [resumption instructions](SCIENTIFIC_PLAN.md#resume-the-molecular-studies)
cover the two CPU studies and the separate Aib₉ GPU experiment.

The first
[mapping lesson](../docs/content/cookbook/basin_trajectories.ipynb)
follows unassigned observations and trajectory boundaries through a
saved Metabasis archive.

## Local development data

On Ixtlilton, **the files outside Git are stored in
`/fast_data_2/MolI/landscapemt`, outside the checkout**. The
[site profile](https://git.uibcdf.org/MolI/MolI-git/src/branch/main/devguide/entornos/uibcdf/README.md#datos-de-desarrollo-compartidos)
defines the storage root. Use these paths on Ixtlilton.

- `/fast_data_2/MolI/landscapemt/local_data/benchlab_runs` holds the
  complete Aib₉ trajectories, OpenMM checkpoints, logs and receipts.
- `/fast_data_2/MolI/landscapemt/workspace/diego/e1a20ea` holds the
  private build products, caches and notebook checkpoints from the
  original checkout. This snapshot contains 1,899 files. Review it
  when the local build is replaced and the notebook drafts are settled.

The original checkout uses three symbolic links. `benchlab_runs`
preserves the paths in the paired run receipts. The links for
`landscapemt/_rust.abi3.so` and `landscapemt/_version.py` keep
the editable installation working. Use the explicit data path on
other machines and build the native extension for the local platform.
The compact archives in [BenchLab](../docs/content/benchlab/molecular/aib9/index.md)
support offline lessons and tests directly from Git.

The December 2026 Aib₉ runs were transferred on 1 January 2027.
LandscapeMT maintains these local records under Diego Prada Gracia's
custody for reproducibility and trusted checkpoint recovery. The
[original study](../docs/content/benchlab/molecular/aib9/reference.md)
documents the source credits, CC BY 4.0 inputs and simulation settings.
The transferred bundle contains 2,199 files totaling 7,280,341,071 bytes.
It includes the 10 ns prefixes, 50 ns continuations, matched controls,
logs and receipts. Keep the archived runs intact and use a separate
directory for new campaigns. Revisit retention when the recovery
checks and follow-up experiments are complete.

For the original consumer revision `e1a20ea430a474fc84247f282b06efcdaa5bb89e`,
use Python 3.14 in `MolI_dev@3.14`. Set `data_root` to the site's
development data root (`/fast_data_2/MolI` on Ixtlilton) and verify
the pinned manifest and every member.

```bash
data="$data_root/landscapemt/local_data"
printf '%s  %s\n' b543bae767ad4abf915dcd905cb079d82d31e212550b11d8141e93b6f61be8cf "$data/SHA256SUMS" | sha256sum --check
(cd "$data" && sha256sum --check --quiet SHA256SUMS)
```

For a fresh offline export use a new file in private scratch. The
reader checks the original prefix and all block boundaries. Expect
27 sustained intermediate patterns and one R → L passage.

```bash
python -m devtools.studies.pack_aib9_controls "$scratch/continuation.npz" --runs "$data/benchlab_runs/aib9_50ns" --prefix "$data/benchlab_runs/aib9_10ns" --blocks 500
```

The paired receipts reference the original checkout by absolute path.
The [paired reader](../devtools/studies/run_aib9_pairs.py) resolves the
trusted link after checking the receipt digest and verifies each child
checksum. After relocation, the four receipts passed and the regenerated
`pairs.npz` matched the tracked archive byte for byte. Use the compact
[paired archive](../docs/content/benchlab/molecular/aib9/pairs.md)
for portable analysis.

## Scientific workflows

The [conditional population API](../docs/content/conditional_populations.md)
compares starting groups in a [rotated double well](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
and in [six alanine runs](../docs/content/cookbook/starting_conformations.ipynb).
The [sampling comparison](../docs/content/sampling_comparison.md)
uses [16 matched campaigns](../docs/content/cookbook/sampling_budget.ipynb)
to measure the population error of three responses to start dependence.
The [starting frame selector](../docs/content/starting_frames.md) supports
[six pentalanine restarts](../docs/content/cookbook/starting_frames.ipynb)
and a [controlled selection experiment](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
with 48 new pilots.

The [periodic windows](../docs/content/periodic_umbrellas.md) connect
[OpenMM sampling](../docs/content/cookbook/periodic_umbrellas.ipynb)
with a [joint population benchmark](../docs/content/benchlab/benchmarks/periodic_umbrellas.md)
and [valine frame selection](EXTERNAL_METHODS.md#periodic-window-selection).

The [Cookbook](../docs/content/cookbook/index.md) connects the public
[bias evaluator](../docs/content/bias.md) to molecular structures and
equilibrium reweighting. The [torsion benchmark](../docs/content/benchlab/benchmarks/periodic_dihedral.md)
records the corresponding force and angle checks.

[Scientific plan](SCIENTIFIC_PLAN.md) defines the workflow sequence, inputs,
expected results, and validation criteria for LandscapeMT's methods.

[Enhanced sampling and conformational exploration](ENHANCED_SAMPLING_PLAN.md)
connects the [development sequence](ENHANCED_SAMPLING_PLAN.md#development-sequence)
for OpenMM and GROMACS with decisions about PLUMED, Colvars and local
methods. It covers [coordinate discovery](ENHANCED_SAMPLING_PLAN.md#coordinate-discovery)
and [how to allocate simulation time](ENHANCED_SAMPLING_PLAN.md#adaptive-exploration).

The [adaptive sampling plan](ADAPTIVE_SAMPLING_PLAN.md) connects the
[funnel experiments](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
to the [papers and protocols from Gianni De Fabritiis and Acellera](ADAPTIVE_SAMPLING_PLAN.md#gianni-de-fabritiis-htmd-and-playmolecule).
It distinguishes implemented policies from candidates for future comparisons.
The [AdaptiveBandit experiment](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
compares the effect of the model on discovery and target arrival. The
[lesson](../docs/content/cookbook/adaptive_bandit.ipynb) traces how probabilities
change the first four parent choices.

The [molecular benchmark panel](MOLECULAR_BENCHMARKS.md) lists six small
systems, their references and what each one tests. The first
[restart comparison](ADAPTIVE_SAMPLING_PLAN.md#first-comparison-with-eight-regions)
uses capped alanine tetrapeptide. Its [OpenMM pilot](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md)
checks 40 launches from selected frames. The [duration study](ADAPTIVE_SAMPLING_PLAN.md#duration-calibration)
used 16 fresh paths to choose a budget. The
[paired comparison](ADAPTIVE_SAMPLING_PLAN.md#paired-molecular-comparison)
tested six strategies in 24 new campaigns. No policy showed a reliable
advantage over both controls. The [longer calibration](ADAPTIVE_SAMPLING_PLAN.md#longer-two-path-calibration)
uses two controls to study timing and plan replication. The
[interval experiment](ADAPTIVE_SAMPLING_PLAN.md#interval-experiment)
tests how often to restart and records which visits a child inherits.
The [Aib₉ source audit](MOLECULAR_BENCHMARKS.md#aib₉-evidence-and-limits)
and [passage analysis](ADAPTIVE_SAMPLING_PLAN.md#aib₉-route-resolution)
identify two solvated starting structures and test how often to record
torsions. The [OpenMM pilot](ADAPTIVE_SAMPLING_PLAN.md#solvated-openmm-pilot)
checks the force switch against GROMACS and follows the temperature,
volume and energy of four paths. The
[extended controls](ADAPTIVE_SAMPLING_PLAN.md#extended-pressure-controls)
test an additional 100 ps of pressure control with a second set of
random seeds. The [50 ns continuation](../docs/content/benchlab/molecular/aib9/continuation.md)
tests whether a confirmed inversion yields a restart state. The
[paired controls](../docs/content/benchlab/molecular/aib9/pairs.md)
measure discovery under a single random restart. The
[CLN025 study](../docs/content/benchlab/molecular/cln025.md)
checks structural assignments before a folding campaign.

[BenchLab plan](BENCHLAB_PLAN.md) defines the reproducible synthetic and
molecular system studies, reference benchmarks, and documentation structure.

[Optional engine review](optional_engine_review.md) records the providers
used by the development package and the limits of the local checks.

[Issue tracking](ISSUE_TRACKING.md) records the internal tracker,
GitHub issue mappings and recovery status.

## External library studies

The [study inventory](EXTERNAL_METHODS.md#study-inventory) records each
candidate, the evidence so far and the next comparison. Start there for
FastMBAR, OpenMMTools, alchemlyb, PLUMED, OpenPathSampling and deeptime.
It also covers PyMBAR, bussilab, Grossfield WHAM, ThermoLIB, GROMACS and
WESTPA. The [enhanced sampling priorities](EXTERNAL_METHODS.md#enhanced-sampling-research-priorities)
pair candidate methods with their first comparisons.
The [reproduction instructions](EXTERNAL_METHODS.md#reproducing-the-checks)
link the results to executable studies.

Recent checks cover [static bias forces in OpenMM and GROMACS](EXTERNAL_METHODS.md#static-distance-control),
[a shared atom in two distances](EXTERNAL_METHODS.md#difference-of-distances),
[molecular frame identity](EXTERNAL_METHODS.md#molecular-exchange-and-sparse-checkpoints),
[MBAR block refits](EXTERNAL_METHODS.md#molecular-umbrella-refits),
[correct marginals with a distorted joint distribution](EXTERNAL_METHODS.md#correct-marginals-and-incorrect-joint-probabilities),
[histogram WHAM](EXTERNAL_METHODS.md#histogram-wham-in-two-programs),
[metadynamics weights](EXTERNAL_METHODS.md#well-tempered-metadynamics)
and [missing iterations in flux estimates](EXTERNAL_METHODS.md#recycling-and-missing-iterations).
