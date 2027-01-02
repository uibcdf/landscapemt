# LandscapeMT BenchLab plan

**BenchLab** is LandscapeMT's collection of reproducible system studies,
analytical references, and method benchmarks. It serves two roles:

1. **Immediate verification.** Validate, explain, and compare LandscapeMT's
   Rust Langevin integrators (damping regimes, time-step accuracy and
   stability, diffusion, energy conservation, automatic-differentiation
   expressions, and $C^2$ splines) alongside Phase 1 equilibrium estimators.
2. **Ongoing method laboratory.** Reuse the same documented systems—with
   independently established references—as LandscapeMT integrates basin
   discovery and kinetics through Metabasis, reweighting (MBAR, WHAM,
   metadynamics, work-based reconstruction), rare events (WESTPA, adaptive
   sampling, REMD), experimental ensemble refinement (BME), and
   generative/exploratory methods.

This plan complements the [scientific plan](SCIENTIFIC_PLAN.md) and adopts the
MolSysSuite BenchLab structure established in TopoMT while incorporating and
modernizing physical systems from the deprecated UIBCDF Academia material.
The [external library inventory](EXTERNAL_METHODS.md#study-inventory)
links the selected comparison cases to provider revisions and results.
The [enhanced sampling plan](ENHANCED_SAMPLING_PLAN.md#benchlab-experiments)
specifies the controls for comparing bias energies, forces, update order
and sampling quality in OpenMM and GROMACS.
Work items and benchmark-panel decisions follow the
[LandscapeMT reporting protocol](reporting_protocol.md) and are tracked in the
owning Forgejo issues under `MolI/landscapemt` (linking
[LandscapeMT #1](https://git.uibcdf.org/MolI/landscapemt/issues/1) and
[LandscapeMT #2](https://git.uibcdf.org/MolI/landscapemt/issues/2)).

## Design principles

- **Stable, unnumbered case names.** Each case lives in its own descriptive
  directory so reading order and thematic grouping can evolve without renaming
  cases or breaking links.
- **Separation of system/reference and method studies.** Each case separates
  its physical definition, exact or independent reference, and integrator
  validation (`system.ipynb`) from method-specific studies (`equilibrium.ipynb`,
  `kinetics.ipynb`, `reweighting.ipynb`, etc.).
- **Modular reusable ownership.** Following the
  [MolSysSuite modular reusable tools rule](../MOLSYSSUITE_GUIDE.md#modular-reusable-tools),
  `landscapemt.benchlab` owns synthetic potentials, Langevin integrators,
  synthetic protocol generators and physical references. Keep autocorrelation,
  mean-squared displacement, kinetic temperature and population convergence
  in `landscapemt.diagnostics`. Metabasis owns transition counting and
  network algorithms. BenchLab checks the molecular workflow against
  independent expectations using the [provider responsibilities](SCIENTIFIC_PLAN.md#metabasis-as-an-optional-provider).
- **Explicit unit contracts.** Studies exercise both the fast reduced-unit path
  and explicit physical quantities through PyUnitWizard, including verification
  under non-default application unit policies.
- **Reproducibility and provenance.** Every run records its integrator, time
  step, damping, mass, thermal energy/temperature, potential definition, RNG
  seed, software versions, and optional Ackredit attribution.
- **Static reviewed documentation.** Documentation builds (published via
  MolSysSuite's Sphinx route, `action-sphinx-docs-to-gh-pages`) render reviewed
  notebook outputs without contacting external services or re-running expensive
  simulations during site publication.
- **User workflows.** The [Cookbook](../docs/content/cookbook/index.md)
  demonstrates how to adapt a result to a new system with the installed
  public API. Its notebooks carry their inputs, worked outputs and
  independent checks. BenchLab provides the reference systems, numerical
  comparisons and limits behind the recipes. The
  [bias API](../docs/content/bias.md) owns the shared static calculation.

## Repository layout

```text
landscapemt/
├── landscapemt/
│   ├── benchlab/                 # Installable Python + Rust BenchLab engine (lightweight)
│   │   ├── potentials.py         # Native, AD-expression, and spline potentials + exact references
│   │   ├── langevin.py           # Multi-integrator Rust Langevin engine
│   │   ├── protocols.py          # Planned: umbrella windows, pulling, metadynamics, synthetic WE
│   │   └── kinetics_ref.py       # Planned 1D Fokker–Planck references
│   ├── bias/                     # Static restraint energies and Cartesian forces
│   ├── diagnostics/              # MSD, ACF, kinetic T and population convergence
│   ├── equilibrium/              # Profiles, basins and MolSysMT helpers
│   ├── kinetics/                 # Molecular source maps for Metabasis
│   ├── reweighting/              # PyMBAR target weights and window overlap
│   └── sampling/                 # Starting frame selection and parent identities
├── docs/
│   ├── conf.py                   # Sphinx configuration following MolSysSuite conventions
│   ├── index.md
│   └── content/
│       ├── cookbook/             # Downloadable workflows using the public API
│       ├── bias.md               # Inputs, units and returned quantities
│       ├── periodic_umbrellas.md # Engine inputs and reconstruction from angles
│       └── benchlab/
│           ├── index.md          # Collection overview, case map, and study contract
│           ├── methodology.md    # Units, dt rationale, execution tiers, and evidence rules
│           ├── synthetic/        # Analytical reference systems grouped by dimension
│           │   ├── index.md
│           │   ├── 1d/
│           │   │   ├── index.md
│           │   │   ├── free_particle/
│           │   │   ├── harmonic_well/
│           │   │   ├── asymmetric_double_well/
│           │   │   ├── periodic_torsion/
│           │   │   └── multiwell/
│           │   ├── 2d/
│           │   │   ├── index.md
│           │   │   ├── harmonic_well/
│           │   │   ├── muller_brown/
│           │   │   ├── hidden_slow_coordinate/
│           │   │   ├── triple_well/
│           │   │   └── hierarchical_funnel/
│           │   ├── 3d/
│           │   │   ├── index.md
│           │   │   ├── free_particle/
│           │   │   ├── harmonic_well/
│           │   │   ├── embedded_double_well/
│           │   │   ├── two_lj_particles/
│           │   │   └── funnel/
│           │   └── discrete/
│           │       ├── index.md
│           │       └── markov_network/
│           ├── molecular/        # Molecular trajectories and reference systems
│           │   ├── index.md
│           │   ├── pentalanine/
│           │   ├── alanine_dipeptide/
│           │   ├── alanine_tetrapeptide/
│           │   ├── pocket_observations.md
│           │   ├── met_enkephalin/
│           │   └── trp_cage/
│           └── benchmarks/       # Cross-system quantitative comparisons
│               ├── index.md
│               ├── integrators.ipynb
│               ├── umbrella_mbar.ipynb
│               ├── periodic_umbrellas.md
│               └── rust_backends.ipynb
└── tests/                        # Automated regression tests backing BenchLab claims
```

## Study unit template

Each case directory contains a short `index.md` and focused notebooks organized
around five explicit parts:

| Part | Required content |
| --- | --- |
| **Question and system** | Physical phenomenon isolated by the case; potential formula or molecular preparation, parameters, periodicity, and units. |
| **Reference** | Independently justified analytical, quadrature, Fokker–Planck, discrete-chain, geometric-volume, or published trajectory reference with explicit assumptions and tolerances. |
| **Simulation and integrators** | Time-step rationale (e.g., from natural oscillation period $T_0$), damping regimes, equilibrium/conservation checks, and numerical stability limits. |
| **LandscapeMT method studies** | Progressive analyses using LandscapeMT modules (`equilibrium`, `diagnostics`, then `kinetics`, `reweighting`, etc.) with uncertainty, SMonitor diagnostics, and source-structure mappings. |
| **Conclusions and limits** | What the evidence supports, observed failure modes or limitations, and follow-up development items. |

## System and benchmark catalog

### Synthetic systems (`docs/content/benchlab/synthetic/`)

Grouped cleanly by dimensionality (`1d/`, `2d/`, `3d/`, and `discrete/`) so
each level isolates the physical phenomena native to that dimension:

| Case | Dim | Current studies and controls | Later scope |
| --- | :-: | --- | --- |
| `1d/free_particle` | 1D | Newtonian ($\gamma = 0$), damped ($T = 0$), and Langevin ($T > 0$) dynamics; 1D Gaussian velocities & $\chi^2_1$ kinetic temperature; $C_v(t) = (k_B T / m) e^{-\gamma t}$; exact inertial $\text{MSD}(t) = 2D\,[t - \gamma^{-1}(1 - e^{-\gamma t})]$ vs exact overdamped $\text{MSD}(t) = 2Dt$. | Diffusivity checks on unwrapped periodic coordinates and thermostat verification. |
| `1d/harmonic_well` | 1D | Energy conservation (`velocity_verlet`); $\omega_0 \Delta t = 2$ stability limit; thermal bath coupling ($\gamma = 0$ vs $\gamma > 0$); Boltzmann weights & $Z$ cancellation; 1D equipartition; burn-in bias; Phase 1 profile recovery; underdamped/critical/overdamped $C_x(t)$ and Smoluchowski limit. | Unimodal negative control for basin discovery and analytical umbrella-bias reference. |
| `1d/asymmetric_double_well` | 1D | Symmetric and asymmetric wells, local periods, classical orbits and basins of attraction. On/off thermodynamics ($K_A, K_D, \Delta F$), mass invariance, anharmonic equipartition, equilibrium profiles, basin populations and MBAR umbrella sampling. Trapping at high barriers, two-state master equation, recrossing and core sets, detailed balance, exact Pontryagin `reference_mfpt` and Kramers turnover. | Two-state MSM, biased-start short trajectories, WHAM comparison, metadynamics, Hummer–Szabo pulling, synthetic WESTPA and synthetic BME experimental refinement. |
| `1d/periodic_torsion` | 1D | `PeriodicCosine1D` vs seamless $C^2$ `Tabulated1D(periodic=True)` across $\pm\pi$; wrapped vs unwrapped trajectories; wrap-around basins and `deg`/`rad` PyUnitWizard conversion. | Rotational diffusion, periodic MSMs, and periodic biasing. |
| `1d/multiwell` | 1D | Multi-basin 1D landscapes (oscillatory multiwell and Prinz triple well) exercising `CustomPotential` (reverse-mode AD) and `Tabulated1D`. | Data-driven basin discovery (density peak clustering), multi-timescale MSM/PCCA+, and held-out synthetic BME observable tests. |
| `2d/harmonic_well` | 2D | Coupled 2D harmonic well with anisotropic mass/damping: exact covariance $\Sigma = k_B T H^{-1}$, PCA principal axes, 2D free-energy contours, and microscopic time-reversibility $C_{xy}(\tau) = C_{yx}(\tau)$. | Unimodal 2D negative control and analytical PCA baseline. |
| `2d/muller_brown` | 2D | `MullerBrown2D` multi-trajectory sampling, 2D free-energy surface estimation, and explicit undersampled-bin flagging (`LMT-W010`). | TPT (committors, reactive fluxes, dominant paths), 2D metadynamics, adaptive sampling, and generative path-sampling pilots. |
| `2d/hidden_slow_coordinate` | 2D | Coupled and rotated `DoubleWell2D` contrasting the true 2D landscape against a misleading 1D projection. | Primary benchmark for PCA vs TICA, MSM vs HMM memory diagnostics, and VAMPnets. |
| `2d/triple_well` | 2D | Anisotropic/elliptical Gaussian-kernel triple well and 2D funnel potentials, with safe-$\Delta t$ estimation from maximum curvature. | Hierarchical basin clustering, replica exchange (REMD), and density-distortion checks for UMAP/t-SNE. |
| `2d/hierarchical_funnel` | 2D | 2D hierarchical funnel from Prada-Gracia et al. (*PLoS Comput Biol* 2009): native `HierarchicalFunnel2D` vs `CustomPotential` AD, six basins (`a–f`) in two super-basins, overdamped sampling, and Phase 1 2D equilibrium. | Primary benchmark for Conformational Markov Networks (CMN), Stochastic Steepest Descent (SSD), free-energy & temporal basin hierarchies, and Markovianity tests ($R_\tau$, Chapman–Kolmogorov $D_{\mathrm{KL}}$). |
| `3d/free_particle` | 3D | 3D anisotropic friction vectors, 3D Brownian walks, Maxwell–Boltzmann speed distribution $p(\|\mathbf{v}\|)$ & $\chi^2_3$ kinetic temperature, and $6Dt$ Einstein scaling ($\langle E_k \rangle = \frac{3}{2}RT$). | 3D unwrapped periodic diffusion and multi-axis thermostat tests. |
| `3d/harmonic_well` | 3D | Full 3D harmonic equipartition ($\langle U \rangle = \langle K \rangle = \frac{3}{2}RT$) and radial geometric entropy showing $F(r) = \frac{1}{2}kr^2 - 2RT\ln r \neq U(r)$ via Phase 1 `free_energy_profile`. | 3D funnel configurational entropy and radial CV Jacobian reference. |
| `3d/embedded_double_well` | 3D | 3D double well in $x$ with orthogonal harmonic channel in $(y, z)$ via `CustomPotential`: 6D partition-function factorization $Z = Z_x Z_y Z_z Z_{\mathbf{v}}$, mass invariance, and harmonic vs anharmonic equipartition. | 3D collective-variable projection reference. |
| `3d/two_lj_particles` | 3D | Association–dissociation of two Lennard-Jones particles in a periodic cubic box against the exact 3D geometric-entropy reference (spherical shell area inside a periodic cube). Cross-validates Rust reduced-mass relative-coordinate dynamics against explicit two-particle OpenMM trajectories. | Bridge to OpenMM + MolSysMT atomistic workflows and standard binding free-energy reweighting. |
| `3d/funnel` | 3D | Anisotropic 3D Gaussian folding funnel with deep native core and peripheral traps: 3D positive-definiteness & curvature $\Delta t$, enthalpy-vs-entropy radial PMF $F(r)$ across temperature, and 2D projection views. | Hierarchical 3D basin clustering, replica exchange (REMD), and density-distortion checks for UMAP/t-SNE. |
| `discrete/markov_network` | Discrete | Replay of supplied assignments with known frame pairs, gaps and independent segments in the [mapping tests](../tests/test_mapped_network.py). | Compare Metabasis results with fixed 4–6 state references for stationary populations $\pi$, implied timescales, MFPTs, committors and reactive fluxes. |

### Negative and adversarial validation cases

To satisfy the failure-detection criteria in [SCIENTIFIC_PLAN.md](SCIENTIFIC_PLAN.md),
BenchLab explicitly tracks cases where estimators must warn, flag unsupported
results, or reject invalid assumptions rather than returning plausible numbers:

- **Unimodal density (`harmonic_well`)**: basin discovery must not spuriously
  split a single Gaussian basin.
- **Undersampled tails and numerical divergence**: sparse histogram regions
  must be flagged (`LMT-W010`, `NaN` free energy) and exploding step sizes must
  raise `NumericalDivergenceError` (`LMT-E010`).
- **Trajectory boundaries, gaps and biased starts.** Use
  `discrete/markov_network` to check for false transitions across disconnected
  segments and restarts. On `1d/asymmetric_double_well`, compare pooled frame
  frequencies and MSM or Koopman estimates with the equilibrium reference
  for short runs started disproportionately in one basin.
- **Hidden slow coordinate.** Compare the projection in `2d/hidden_slow_coordinate`
  with the full dynamics. The [conditional window check](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/conditional_windows.md)
  compares matched starts, widths and durations. Include a case where the projected labels satisfy
  Chapman–Kolmogorov predictions despite losing the slow mode.
- **Correct marginals with a distorted joint distribution.** Run the
  [four-cell PyMBAR example](EXTERNAL_METHODS.md#correct-marginals-and-incorrect-joint-probabilities).
  Both inputs have overlap 0.75, weight-based effective sample size 80
  and uniform marginals. Require total variation 0 and 0.40 against the
  known target. Repeat without the target to test unsupported claims
  about equilibrium as described in [LandscapeMT #7](https://git.uibcdf.org/MolI/landscapemt/issues/7).
- **Poorly overlapping windows and missing bias (`asymmetric_double_well`)**:
  reweighting (MBAR/WHAM) must surface disconnected windows, low effective
  sample size, and missing bias metadata.
- **Insufficient rare-event steady state and embedding distortion.** Synthetic
  weighted-ensemble runs with inadequate steady-state support must be flagged
  as unsupported. Check UMAP and t-SNE on
  [the triple well](../docs/content/benchlab/synthetic/2d/triple_well/index.md)
  and [the hierarchical funnel](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/index.md).
  Document density distortion relative to declared collective variables.

### Molecular systems (`docs/content/benchlab/molecular/`)

The [enhanced sampling panel](MOLECULAR_BENCHMARKS.md) records the intended
order, exact peptide variants, literature and criteria for each comparison.

| Case | Source | Focus |
| --- | --- | --- |
| [Pentalanine](../docs/content/benchlab/molecular/pentalanine/dihedrals_and_transitions.ipynb) | Bundled `molsysmt.systems["pentalanine"]` (5000 structures) | Paired dihedrals, periodic Ramachandran profile, wrap-around basins, cumulative populations and transition mapping. |
| [Alanine dipeptide](../docs/content/benchlab/molecular/alanine_dipeptide/matched_reference.ipynb) | Two 500 ps OpenMM trajectories in vacuum at 300 K with Amber ff14SB | Compare MolSysMT and LandscapeMT with MDTraj and NumPy on the same saved frames. Independent equilibrium, kinetic and umbrella references remain open. |
| [Alanine tetrapeptide](../docs/content/benchlab/molecular/alanine_tetrapeptide/index.md) | Three 1 μs [angle records](https://doi.org/10.5281/zenodo.8015187), an [OpenMM pilot](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md), [16 continuous paths](../docs/content/benchlab/molecular/alanine_tetrapeptide/duration.md) and [24 new campaigns](../docs/content/benchlab/molecular/alanine_tetrapeptide/policies.md) | Check parent choices, calibrate duration and compare discovery under six strategies at equal cost. |
| [Pocket observations](../docs/content/benchlab/molecular/pocket_observations.md) | Synthetic site volumes and known weights | Distinguish selected endpoints from equilibrium draws. Compute a conditional open fraction and bound the effect of ambiguous matches. |
| [Aib₉](../docs/content/benchlab/molecular/aib9/index.md) | [Model and clock checks](MOLECULAR_BENCHMARKS.md#aib₉-evidence-and-limits), [five passages](../docs/content/cookbook/aib9_passages.ipynb), [four starts](../docs/content/benchlab/molecular/aib9/relaxation.md), [eight pressure controls](../docs/content/benchlab/molecular/aib9/stability.md) and [10 ns paths](../docs/content/benchlab/molecular/aib9/reference.md) | Test route resolution, the force switch and thermal relaxation. Measure conventional discovery and cost before comparing restart schedules. |
| CLN025 | [Hairpin reference](MOLECULAR_BENCHMARKS.md#folding-with-chignolin) | Planned test of folding from both directions. |
| Met-enkephalin and Trp-cage | MolSysMT structures under `Met-enkephalin` and `Trp-Cage` | Check [peptide variants](MOLECULAR_BENCHMARKS.md#additional-controls) before collecting trajectories for clustering, metastable states, TPT and comparisons with generative ensembles. |

### Metabasis integration checks

The [saved reference in MolI #109](https://git.uibcdf.org/MolI/MolI/issues/109#issuecomment-17579)
defines the first consumer test. Use supplied IDs and a common interval of
0.002 ns. Preserve the trajectory identity even when frame indices repeat.

| Run | Source structure indices | State IDs | Expected frame pairs |
| --- | --- | --- | --- |
| A | 100, 101, 102 | 10, 10, 30 | A 100 → 101 and A 101 → 102 |
| B | 100, 101 | 30, 10 | B 100 → 101 |
| C | 100, 101, 102 | 10, `-1`, 30 | None. The middle observation is a gap. |

1. **Count and trace.** Require 2 ps and exactly one occurrence each of
   `10 → 10`, `10 → 30` and `30 → 10`. Joining A to B creates a false
   `30 → 30`. Deleting C's gap creates a second `10 → 30`. Check the
   exact source pairs after reordering runs, splitting a run into read
   blocks and restarting after a gap. Reject incompatible time intervals.
   As a separate control, make C's middle frame an observed state outside
   both basins. With an explicit third ID of 20, expect `10 → 20` and
   `20 → 30`. Dropping that frame would invent a direct transition.
2. **Replay.** Keep the molecular frame map in LandscapeMT. For optional
   persistence, use the [Metabasis trajectory archive](https://git.uibcdf.org/MolI/metabasis/src/commit/887cfe53baa06b8d127bdf4a4bbaeb79837ad20b/devguide/IO.md#optional-trajectories)
   and join by trajectory and position. Check the identity and order of
   every observation, including gaps and terminal frames. A count snapshot
   alone loses the sequence.
3. **Exercise molecular input.** Use MolSysMT's `traj_pentalanine.h5msm`
   with the full selection and `residue_index=2`. Keep frames 0–62 and
   200–262 at stride 2 as separate windows. Verify 20 ps from source times.
   Divide each angle into six equal bins over $[-\pi,\pi)$ and assign
   $6i_\phi+i_\psi$ with zero-based bins. Mask frame 220. Expect 63 valid
   observations, 60 transitions and 38 distinct directed edges. Compare
   every source pair and weight with the independently enumerated pairs
   in each window. These bins test mapping only.
4. **Test basin proposals separately.** Start with a controlled double
   well, a harmonic negative control and a directed cycle with unresolved
   SSD assignments. On `2d/hierarchical_funnel`, reserve the six landmarks
   and two families for comparison after discovery. Vary grid, lag and
   tie seed. Report coverage, competing assignments, internal mixing and
   first exits on independent paths. A match to the landmark count alone
   cannot establish metastability.

The first three checks run through `build_transition_network` in
[test_mapped_network.py](../tests/test_mapped_network.py). They passed
with the [identified Metabasis build](optional_engine_review.md#metabasis),
including a non-default unit policy and simulated provider absence.
Reading the trajectory archive in blocks of 1, 2 and 8 observations
reproduced the original ordered pairs and edge weights. The
[SSD check](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.md)
uses the additional public operation in the local Metabasis development
tree. The seed sensitivity at lag five leaves kinetic validation open.

The [basin handoff](../tests/test_basin_trajectories.py) also starts from
`basin_populations`. It tests all six permutations of the three runs
and both basin orders. The [Cookbook replay](../docs/content/cookbook/basin_trajectories.ipynb)
keeps the unassigned observation on C and explicitly breaks continuity
there. Swapping the saved archive or changing a single source frame
must invalidate its binding even when the edge counts stay the same.

### Cross-system benchmarks (`docs/content/benchlab/benchmarks/`)

1. **`integrators.ipynb`**: quantitative comparison of `baoab`, `aboba`, `obabo`,
   `gjf`, `velocity_verlet`, `euler_maruyama`, and `leimkuhler_matthews`—configurational
   and kinetic error vs $\Delta t$, damping sweep across regimes, stability limits,
   and energy conservation.
2. [Umbrella sampling with MBAR](../docs/content/benchlab/benchmarks/umbrella_mbar.ipynb)
   compares seven windows of 2200 observations each against quadrature.
   The raw left fraction was 0.5209, the estimate 0.7583 and the reference
   0.7478. Five block omissions with a fresh fit each gave a jackknife
   standard error of 0.0120. The [external estimator comparison](EXTERNAL_METHODS.md#umbrella-sampling)
   varies window size, grid resolution and stiffness. Repeat with independent
   seeds and window layouts.
3. [Periodic windows](../docs/content/benchlab/benchmarks/periodic_umbrellas.md)
   recover joint bin masses on a torus and detect a shifted conditional
   distribution. The [alanine lesson](../docs/content/cookbook/periodic_umbrellas.ipynb)
   checks 180 applied energies and traces the largest weight to its structure.
4. **`rust_backends.ipynb`**: throughput (steps/s) and multi-thread scaling
   (`n_threads`) across native Rust potentials, $C^2$ cubic/bicubic splines
   (`Tabulated1D`/`Tabulated2D`), bytecode AD (`CustomPotential`), and later
   OpenMM.
5. **Future method benchmarks**: `equilibrium_convergence.ipynb`,
   `kinetics_msm_tpt.ipynb`, `reweighting_mbar_wham.ipynb`, and
   `rare_events_and_embeddings.ipynb` as each phase matures.

## Execution tiers, packaging, and evidence policy

- **Fast CI regressions (`pytest -m "not heavy"`)**: small deterministic subsets
  of each BenchLab case running in seconds with bounded thread counts
  (`n_threads <= 2`), following the
  [MolSysSuite resource-aware execution policy](../MOLSYSSUITE_GUIDE.md#resource-aware-execution).
- **Heavy benchmarks and notebook refreshes (`pytest -m heavy` / manual runs)**:
  longer convergence sweeps, high-sample-count throughput benchmarks, and
  optional-engine runs (OpenMM, GROMACS, PLUMED, PyMBAR, WESTPA) executed
  explicitly under bounded RAM/CPU budgets, recording exact software versions
  and receipts.
- **Lightweight package distribution**: `landscapemt.benchlab` ships as a
  lightweight installable subpackage so users and notebooks can run synthetic
  studies directly; large molecular trajectories or saved WESTPA/MD datasets
  remain external or documentation-only artifacts and are never bundled into
  the Python wheel or Conda package.
- **Living studies vs frozen panels**: open BenchLab notebooks guide ongoing
  development; before publishing broad comparative claims against third-party
  providers (`pymbar`, `deeptime`, `OpenMM`, `WESTPA`), freeze the exact
  evaluation panel, inputs, metrics, and software profile in versioned
  evidence records.

## Planned code additions and milestones

### Milestone 1 — Existing foundations

Reuse the [synthetic studies](../docs/content/benchlab/synthetic/index.md),
[integrator comparison](../docs/content/benchlab/benchmarks/integrators.ipynb)
and [time-series diagnostics](../landscapemt/diagnostics/__init__.py).
The double well, harmonic well, periodic torsion, multiwell, hidden slow
coordinate and hierarchical funnel already have studies.

### Milestone 2 — Phase 1 equilibrium coverage

- Verify that each pair of backbone dihedrals shares the same N, CA and C
  atoms. Compare the central alanine in the full pentalanine system and
  the alanine-only selection against explicit MolSysMT quartets. Require
  identical angles and assignments for the same residue and frames.
- Test zero-total-weight resamples. Report unsupported uncertainty explicitly
  and preserve the valid full-sample estimate. Track cumulative populations,
  unassigned mass and sensitivity to block size across independent runs.
- The [molecular studies](../docs/content/benchlab/molecular/index.md) and
  [equilibrium tests](../tests/test_equilibrium_phase1.py) cover these
  numerical checks and the conditional example in
  [LandscapeMT #3](https://git.uibcdf.org/MolI/landscapemt/issues/3).
  Next, use independent sampling for the thermodynamic comparison and
  assess the coverage of uncertainty estimates across repeated runs.

### Milestone 3 — Metabasis and molecular kinetics

- Maintain the [integration checks](#metabasis-integration-checks) with supplied
  IDs alongside Milestone 2. Use fixed analytical answers for the discrete
  network and biased-start controls. Keep general graph solvers in Metabasis.
- Compare classical SSD proposals on the existing physical controls when
  a tested provider revision exposes the method. Test each later kinetic
  estimator against its own reference, including 1D Fokker–Planck predictions
  and the existing Pontryagin first-passage calculation.
- Independent BenchLab work includes rotated Gaussian kernels, the Rust
  backend benchmark and optional OpenMM validation of the two-particle
  Lennard-Jones and alanine dipeptide studies.

### Milestone 4 — Phase 3 reweighting and time-dependent protocols

- The first MBAR study uses sums of the native well and harmonic potentials.
  Extract reusable window generation into `landscapemt/benchlab/protocols.py`
  when comparing additional window layouts and estimators.
- The [exchange study](EXTERNAL_METHODS.md#molecular-exchange-and-sparse-checkpoints)
  verifies sparse checkpoints and molecular frame identity. Test restarted
  runs with missing and overlapping iteration ranges next.
- Repeat the [PyMBAR and FastMBAR refits](EXTERNAL_METHODS.md#molecular-umbrella-refits)
  across a range of overlaps. The [histogram comparison](EXTERNAL_METHODS.md#histogram-wham-in-two-programs)
  covers nonperiodic inputs. Add periodic pull coordinates.
- Extend the [PLUMED comparison](EXTERNAL_METHODS.md#well-tempered-metadynamics)
  to physical units and sparse outputs. Preserve the original log weights
  and test the effect of excluding the initial transient.
- Five routes passed the [two-particle force study](../docs/content/benchlab/benchmarks/bias_forces.md).
  Four passed the [difference of distances](../docs/content/benchlab/benchmarks/distance_difference.md).
  Track the [GROMACS transformation step](EXTERNAL_METHODS.md#gromacs-transformation-step)
  separately. Five routes passed the [periodic torsion check](../docs/content/benchlab/benchmarks/periodic_dihedral.md).
  The [hidden-coordinate script](../devtools/studies/check_hidden_coordinate.py)
  reproduced the loss of information inside well-connected windows.
  The [fixed-budget comparison](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/sampling_budget.md)
  reports error, paired gains and CPU cost for three responses. The
  [restart comparison](../docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.md)
  isolates the effect of balancing starts by the known slow coordinate.
  For evolving biases, compare saved histories across a restart at a
  deposition step.
- Develop synthetic references for a moving harmonic restraint
  (nonequilibrium pulling with Hummer–Szabo reconstruction) and Gaussian
  deposition. Evaluate Rust for the measured cost of repeated evaluations.
  A synthetic reference can validate several molecular implementations.
- Add equilibrium/reweighting studies and negative controls (poorly overlapping
  windows, missing bias metadata) under `asymmetric_double_well/`,
  `2d/muller_brown/`, `alanine_dipeptide/`, and `benchmarks/reweighting_mbar_wham.ipynb`.

### Milestone 5 — Phases 4–5 and experimental refinement benchmarks

- The [pentalanine workflow](../docs/content/cookbook/starting_frames.ipynb)
  selects observed structures, runs six independent OpenMM segments and
  retries one from the same parent. Preserve the identities across rounds.
- The [tetrapeptide analysis](../docs/content/cookbook/tetrapeptide_coverage.ipynb)
  defines common evaluation regions for both φ and ψ selection.
  The [paired lesson](../docs/content/cookbook/tetrapeptide_policies.ipynb)
  compares 144 outcomes from two starting regions. The
  [longer controls](../docs/content/benchlab/molecular/alanine_tetrapeptide/controls.md)
  follow 18 new pairs and distinguish confirmed entries from visits cut
  short at a restart. The [planning lesson](../docs/content/cookbook/tetrapeptide_controls.ipynb)
  calculates power for a fixed budget and trial count.
- The [restart interval study](../docs/content/benchlab/molecular/alanine_tetrapeptide/intervals.md)
  compares continuous extension with four uniform schedules in nine fresh
  campaigns. The [lineage lesson](../docs/content/cookbook/tetrapeptide_intervals.ipynb)
  traces every inherited visit on a selected branch to the copied frames.
  Keep branch-level evidence distinct from uninterrupted dynamics.
- The [adaptive discovery study](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_sampling.md)
  covers 48 funnel pilots, 48 hidden-axis controls and 96 fresh funnel
  pilots at equal budgets. The [AdaptiveBandit study](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
  adds 48 new pilots in a and 48 in f. Extend the [policy comparison](ADAPTIVE_SAMPLING_PLAN.md#implementation-sequence)
  to a second grid, another probability estimator and retried segments.
- Replay [replica exchange and shared bias updates](ENHANCED_SAMPLING_PLAN.md#replica-exchange-and-multiple-walkers)
  separately. Check failed attempts, delayed messages and restarts.
- Compare [candidate coordinates](ENHANCED_SAMPLING_PLAN.md#coordinate-discovery)
  with physical CVs on independent trajectories. Include their training
  cost when measuring time to a given accuracy.
- Use the [WESTPA archive check](EXTERNAL_METHODS.md#weighted-ensemble) for
  coordinate and weight provenance. The [flux checks](EXTERNAL_METHODS.md#recycling-and-missing-iterations)
  cover lost iterations, an exact recycling example and the initial
  transient. Extend to stochastic walker resampling and changing targets
  before interpreting saved molecular rates.
- Add synthetic experimental forward-model + noisy observable benchmarks for
  Bayesian maximum-entropy (BME) reweighting (with held-out observables) on
  `1d/asymmetric_double_well/` and `1d/multiwell/`.
- Add exploratory embedding checks (PCA vs UMAP/t-SNE density distortion) on
  `2d/triple_well/`, `2d/hierarchical_funnel/` and molecular ensemble cases
  (`met_enkephalin/`, `trp_cage/`).
