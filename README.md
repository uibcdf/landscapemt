<div align="center">
  <h1>LandscapeMT</h1>
  <p><strong>Mapping the Conformational Free Energy Landscape of Molecular Systems</strong></p>
</div>

<p align="center">
  <a href="https://github.com/uibcdf/LandscapeMT/issues"><img alt="Issues" src="https://img.shields.io/github/issues/uibcdf/LandscapeMT"></a>
  <a href="https://github.com/uibcdf/LandscapeMT/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/uibcdf/LandscapeMT"></a>
</p>

The planned package targets Python 3.11–3.14 (`>=3.11,<3.15`). See the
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

## Trajectory input example

LandscapeMT will use MolSysMT for molecular representations, selections,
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
