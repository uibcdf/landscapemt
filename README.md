<div align="center">
  <h1>LandscapeMT</h1>
  <p><strong>Mapping the Conformational Free Energy Landscape of Molecular Systems</strong></p>
</div>

<p align="center">
  <a href="https://github.com/uibcdf/LandscapeMT/issues"><img alt="Issues" src="https://img.shields.io/github/issues/uibcdf/LandscapeMT"></a>
  <a href="https://github.com/uibcdf/LandscapeMT/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/uibcdf/LandscapeMT"></a>
</p>

The development package targets Python 3.11–3.14 (`>=3.11,<3.15`). See the
[local development instructions](AGENTS.md#local-development).

## ⛰️ Overview

**LandscapeMT** is a **MolSysSuite** project for statistical mechanics and
conformational exploration. It aims to map the conformational free-energy
landscapes of molecular systems ranging from small molecules and peptides to
large protein complexes.

## 🎯 Core Objectives

- **Conformational state identification.** Describe structural diversity through
  conformational basins and identify metastable states from suitable dynamics.
- **Kinetic and thermodynamic characterization.** Estimate populations,
  relative free energies and barriers in defined coordinates, and transition
  kinetics where the data support them.
- **Rational drug design support.** Supply conformational states for selection
  and downstream pocket, binding, and allostery studies with the corresponding
  MolSysSuite components.
- **Methodological flexibility.** Analyze data from physics-based simulations
  and generative models through a common interface.

## Scientific plan

Start with saved structures and trajectories. Generate new conformations once
the analysis workflows can measure and validate what the new samples add.

1. **Equilibrium analysis.** Use MolSysMT descriptors to estimate distributions,
   basin populations, and relative free-energy profiles with uncertainty. Build
   on that baseline to discover basins from the data.
2. **Kinetics and conformational networks.** Use TICA, clustering, and validated
   Markov state models to identify metastable states and estimate kinetics.
   Use transition path theory for reactive fluxes and account for trajectories
   with selected starting conformations.
3. **Reweighting.** Begin with umbrella sampling and MBAR, with WHAM as an
   alternative for compatible data. Use protocol-specific estimates for
   metadynamics.
4. **Rare events and sampling.** Analyze saved weighted-ensemble results from
   WESTPA first. Orchestrate adaptive sampling and replica exchange through
   supported external engines.
5. **Generative ensembles and exploration.** Evaluate candidates from models
   such as BioEmu and use PCA, nonlinear learned features, UMAP, or t-SNE for
   their declared analytical or exploratory roles.

The [scientific development plan](devguide/SCIENTIFIC_PLAN.md) details the
inputs, results, and validation criteria. It also covers experimental ensemble
refinement and research pilots for generative path sampling, statistical
correction, and dynamics emulation.

## Available in the development tree

Follow [four Aib₉ paths over 50 ns each](docs/content/cookbook/aib9_continuation.ipynb)
to see how a helix can switch before the next saved restart state.
Compare [one random restart with continuation](docs/content/cookbook/aib9_matched.ipynb)
or [test five adaptive policies on matched alanine pilots](docs/content/cookbook/molecular_screen.ipynb).
These examples use saved molecular observations and run without a GPU.

Use the [independent alanine panels](docs/content/benchlab/molecular/alanine_dipeptide/panels.md)
to distinguish a small population error from good coverage. The
[round replay lesson](docs/content/cookbook/adaptive_replay.ipynb)
shows how to select parents with kNN-AS or REAP, verify child outputs
and account for retries. Other lessons cover
[pulling and hill histories](docs/content/cookbook/bias_updates.ipynb)
and [restarted windows and WESTPA recycling](docs/content/cookbook/saved_weights.ipynb).

Start with the [Cookbook](docs/content/cookbook/index.md) for runnable
examples using the public Python API. Learn how to
[recover molecular structures from a basin](docs/content/cookbook/basin_structures.ipynb)
in a pentalanine trajectory. Evaluate
[harmonic restraints](docs/content/bias.md) on saved structures with
`landscapemt.bias.harmonic_restraint`. The result contains the collective
variable, signed displacement, bias energy and per-atom forces.
Try a [distance difference](docs/content/cookbook/restraint_forces.ipynb),
an [alanine backbone torsion](docs/content/cookbook/alanine_torsion.ipynb)
or [reweighting two umbrella windows](docs/content/cookbook/umbrella_reweighting.ipynb).

With [periodic umbrella windows](docs/content/periodic_umbrellas.md),
use `landscapemt.bias.PeriodicUmbrellas` to prepare an OpenMM force
or GROMACS pull section and evaluate every restraint on saved angles.
`landscapemt.reweighting.periodic_umbrella_samples` retains the original
frame identifiers for a PyMBAR fit. The
[alanine tutorial](docs/content/cookbook/periodic_umbrellas.ipynb)
runs three short simulations and checks which structures contribute
to a joint φ, ψ profile.

Use [conditional populations](docs/content/conditional_populations.md)
to compare a second coordinate within common regions of the first.
`landscapemt.diagnostics.conditional_populations` reports the supported
comparisons and retains the original trajectory and frame IDs. The
[starting conformations lesson](docs/content/cookbook/starting_conformations.ipynb)
compares two initial ψ angles per φ window. The
[rotated double well](docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
provides an independent population reference.

Use [matched sampling campaigns](docs/content/sampling_comparison.md)
to compare strategies against a known population at a fixed step budget.
The [sampling lesson](docs/content/cookbook/sampling_budget.ipynb)
uses `landscapemt.diagnostics.compare_sampling_strategies` to measure
the effect of extending paths, restarting from selected structures
or restraining a second coordinate.

Select [starting frames](docs/content/starting_frames.md) with
`landscapemt.sampling.select_starting_frames`. Draw uniformly from
saved structures or balance starts across observed groups. The
[pentalanine lesson](docs/content/cookbook/starting_frames.ipynb)
recovers the original frames with MolSysMT and launches six separate
OpenMM trajectories. A [controlled comparison](docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
measures how the choice of parents affects population accuracy.

For [adaptive exploration](docs/content/adaptive_sampling.md), choose
new starting frames with `landscapemt.sampling.select_adaptive_frames`.
Compare inverse counts, least counts, a goal-directed FAST variant
and AdaptiveBandit with supplied state probabilities.
The [Cookbook example](docs/content/cookbook/adaptive_sampling.ipynb)
tracks decisions across eight rounds. [BenchLab](docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
measures the fraction of reference basins discovered at equal simulation cost.
The [AdaptiveBandit lesson](docs/content/cookbook/adaptive_bandit.ipynb)
uses Metabasis to show how the model affects the chosen structures.
The [alanine tetrapeptide lesson](docs/content/cookbook/tetrapeptide_coverage.ipynb)
shows how a single observation can overstate the number of basins explored.
In the [molecular restart lesson](docs/content/cookbook/tetrapeptide_restarts.ipynb),
`landscapemt.sampling.assign_angular_cells` groups periodic coordinates
before selection. Follow each chosen structure into an OpenMM trajectory.
Estimate the chance of a first sustained discovery by a fixed budget
with `landscapemt.diagnostics.discovery_probability`. The
[duration lesson](docs/content/cookbook/tetrapeptide_duration.ipynb)
compares two starting regions using 16 continuous paths.
The [policy comparison](docs/content/cookbook/tetrapeptide_policies.ipynb)
matches six strategies in 24 new molecular campaigns. Use
`landscapemt.diagnostics.campaign_discovery` to score visits across rounds
and `landscapemt.diagnostics.compare_discovery_strategies` to measure
paired gains at equal integration cost.
The [campaign planning lesson](docs/content/cookbook/tetrapeptide_controls.ipynb)
uses `landscapemt.diagnostics.discovery_power` to estimate how many
independent pairs a planned comparison needs under different assumptions.
The [restart interval lesson](docs/content/cookbook/tetrapeptide_intervals.ipynb)
uses `landscapemt.diagnostics.trace_campaign_lineage` to find the visits
retained when a child starts from an earlier frame of its parent.
Use `landscapemt.kinetics.extract_passages` to recover both directions
between sustained visits within a continuous trajectory. The
[Aib₉ lesson](docs/content/cookbook/aib9_passages.ipynb) traces the
intermediate configurations of a helix inversion at two sampling intervals.
The [solvated Aib₉ lesson](docs/content/cookbook/aib9_relaxation.ipynb)
compares forces from OpenMM and GROMACS, then uses
`landscapemt.diagnostics.npt_block_drift` to check temperature, volume
and energy for each continuous path before choosing restart conditions.
Use `landscapemt.diagnostics.npt_stability_window` to find the earliest
shared boundary after which every block and adjacent change meets
your limits. The [follow-up lesson](docs/content/cookbook/aib9_stability.ipynb)
shows how block duration affects that choice and checks a 100 ps
relaxation period on new runs.
The [10 ns Aib₉ lesson](docs/content/cookbook/aib9_reference.ipynb)
follows discovery along four continuous paths. Use
`landscapemt.diagnostics.simulation_throughput` to distinguish
simulated time per worker day from the daily output of concurrent runs.

The [molecular BenchLab studies](docs/content/benchlab/molecular/index.md)
show how to extract paired backbone angles, estimate periodic profiles and
trace basin assignments to source structures. Use
`landscapemt.diagnostics.basin_convergence` on a basin result to compare
running populations and block errors for each continuous segment. If a
resample carries zero total weight, the estimate remains available and
`LMT-W011` explains why the standard errors are unavailable.

Two optional calculations can run independently.

- [Umbrella sampling with PyMBAR](docs/content/benchlab/benchmarks/umbrella_mbar.ipynb)
  uses `landscapemt.reweighting.mbar_weights` to compute target weights from
  reduced potentials. The example checks overlap and refits MBAR for each
  block omission. For [saved multistate simulations](docs/content/benchlab/benchmarks/saved_multistate.md),
  `multistate_weights` groups observations by generating state for PyMBAR
  and restores the original order. `read_openmmtools` reads saved NetCDF
  files using the optional `netCDF4` package.
- [Transition counts with Metabasis](docs/content/benchlab/molecular/pentalanine/dihedrals_and_transitions.ipynb)
  use a separate installation built from the
  [tested source revision](https://git.uibcdf.org/MolI/metabasis/src/commit/887cfe53baa06b8d127bdf4a4bbaeb79837ad20b).
  The pilot uses the public `TransitionNetwork` interface.
  [SSD projection](docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.md)
  additionally requires a development build exposing `metabasis.ssd`.

For example, count adjacent states at a 2 ps interval. The missing
observation in the second run breaks continuity.

```python
from landscapemt.kinetics import StateTrajectory, build_transition_network

runs = [
    StateTrajectory("A", [10, 10, 30], [100, 101, 102]),
    StateTrajectory("B", [10, -1, 30], [100, 101, 102], gap_mask=[False, True, False]),
]
mapped = build_transition_network(runs, dt="2 ps")
assert mapped.network.edge_weights == {(10, 10): 1, (10, 30): 1}
assert [(run.trajectory_id, i, j) for run, i, j in mapped.iter_source_pairs()] == [
    ("A", 100, 101),
    ("A", 101, 102),
]
```

For an ordered `basin_populations` result, use
`landscapemt.kinetics.state_trajectories_from_basins` with a mapping
from basin names to stable state IDs. It keeps unassigned frames and
separate input segments. Supply integer source IDs and nonnegative
integer frame indices. The [transition lesson](docs/content/cookbook/basin_trajectories.ipynb)
shows how to save a Metabasis archive and verify its association
with the original frame map before replay.

An observed frame outside every defined basin also has assignment `-1`.
For those frames, explicitly pass `unassigned="gap"` to break the path or
choose an unused nonnegative state ID to retain them in the graph.

## Trajectory input example

LandscapeMT uses MolSysMT for molecular representations, selections,
trajectory access, and geometry. This example reads selected positions and
times from a bundled MolSysMT trajectory.

```python
import molsysmt as msm

trajectory = msm.systems["pentalanine"]["traj_pentalanine.h5msm"]
chunks = msm.Iterator(
    trajectory,
    selection='atom_name == "CA"',
    structure_indices=[0, 3, 8],
    chunk=2,
    coordinates=True,
    time=True,
)
for coordinates, times in chunks:
    print(coordinates.shape, msm.pyunitwizard.get_value(times, to_unit="ps"))
```
