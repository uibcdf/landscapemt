# LandscapeMT BenchLab plan

**BenchLab** is LandscapeMT's collection of reproducible system studies,
analytical references, and method benchmarks. It serves two roles:

1. **Immediate verification.** Validate, explain, and compare LandscapeMT's
   Rust Langevin integrators (damping regimes, time-step accuracy and
   stability, diffusion, energy conservation, automatic-differentiation
   expressions, and $C^2$ splines) alongside Phase 1 equilibrium estimators.
2. **Ongoing method laboratory.** Reuse the same documented systems—with
   independently established references—as LandscapeMT adds data-driven basin
   discovery, kinetics (TICA, MSM, PCCA+, TPT, HMM), reweighting (MBAR, WHAM,
   metadynamics, work-based reconstruction), rare events (WESTPA, adaptive
   sampling, REMD), experimental ensemble refinement (BME), and
   generative/exploratory methods.

This plan complements the [scientific plan](SCIENTIFIC_PLAN.md) and adopts the
MolSysSuite BenchLab structure established in TopoMT while incorporating and
modernizing physical systems from the deprecated UIBCDF Academia material.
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
  synthetic protocol generators, and analytical reference solvers. General
  trajectory/time-series diagnostics useful on both synthetic and molecular
  data (autocorrelation, mean-squared displacement, kinetic temperature,
  cumulative convergence, transition counts) live in a reusable
  `landscapemt.diagnostics` module rather than being duplicated inside
  BenchLab.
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

## Repository layout

```text
landscapemt/
├── landscapemt/
│   ├── benchlab/                 # Installable Python + Rust BenchLab engine (lightweight)
│   │   ├── potentials.py         # Native, AD-expression, and spline potentials + exact references
│   │   ├── langevin.py           # Multi-integrator Rust Langevin engine
│   │   ├── protocols.py          # Planned: umbrella windows, pulling, metadynamics, synthetic WE
│   │   └── kinetics_ref.py       # Planned: 1D Fokker–Planck and exact discrete Markov chains
│   ├── diagnostics/              # Planned: reusable MSD, ACF, kinetic T, convergence, transitions
│   └── equilibrium/              # Phase 1 equilibrium profiles, basins, and MolSysMT helpers
├── docs/
│   ├── conf.py                   # Sphinx configuration following MolSysSuite conventions
│   ├── index.md
│   └── content/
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
│           │   ├── met_enkephalin/
│           │   └── trp_cage/
│           └── benchmarks/       # Cross-system quantitative comparisons
│               ├── index.md
│               ├── integrators.ipynb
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

| Case | Dim | Immediate scope (Integrators & Phase 1) | Later scope (Phases 2–5 & BME) |
| --- | :-: | --- | --- |
| `1d/free_particle` | 1D | Newtonian ($\gamma = 0$), damped ($T = 0$), and Langevin ($T > 0$) dynamics; 1D Gaussian velocities & $\chi^2_1$ kinetic temperature; $C_v(t) = (k_B T / m) e^{-\gamma t}$; exact inertial $\text{MSD}(t) = 2D\,[t - \gamma^{-1}(1 - e^{-\gamma t})]$ vs exact overdamped $\text{MSD}(t) = 2Dt$. | Diffusivity checks on unwrapped periodic coordinates and thermostat verification. |
| `1d/harmonic_well` | 1D | Energy conservation (`velocity_verlet`); $\omega_0 \Delta t = 2$ stability limit; thermal bath coupling ($\gamma = 0$ vs $\gamma > 0$); Boltzmann weights & $Z$ cancellation; 1D equipartition; burn-in bias; Phase 1 profile recovery; underdamped/critical/overdamped $C_x(t)$ and Smoluchowski limit. | Unimodal negative control for basin discovery and analytical umbrella-bias reference. |
| `1d/asymmetric_double_well` | 1D | Symmetric vs asymmetric anatomy, local periods, classical orbits & basins of attraction; `on`/`off` thermodynamics ($K_A, K_D, \Delta F$), mass invariance & anharmonic equipartition; Phase 1 `free_energy_profile` & `basin_populations`; high-barrier trapping negative case; two-state master equation, recrossing vs core sets, detailed balance, exact Pontryagin `reference_mfpt`, and Kramers turnover. | Two-state MSM, biased-start short trajectories, MBAR/WHAM umbrella sampling, metadynamics, Hummer–Szabo pulling, synthetic WESTPA, and synthetic BME experimental refinement. |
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
| `discrete/markov_network` | Discrete | — (added in Milestone 3 ahead of Phase 2). | Exact 4–6 state Markov network with analytical stationary populations $\pi$, implied timescales, MFPTs, committors, reactive fluxes (TPT), and controlled trajectory-boundary/gap tests. |

### Negative and adversarial validation cases

To satisfy the failure-detection criteria in [SCIENTIFIC_PLAN.md](SCIENTIFIC_PLAN.md),
BenchLab explicitly tracks cases where estimators must warn, flag unsupported
results, or reject invalid assumptions rather than returning plausible numbers:

- **Unimodal density (`harmonic_well`)**: basin discovery must not spuriously
  split a single Gaussian basin.
- **Undersampled tails and numerical divergence**: sparse histogram regions
  must be flagged (`LMT-W010`, `NaN` free energy) and exploding step sizes must
  raise `NumericalDivergenceError` (`LMT-E010`).
- **Trajectory boundaries, gaps, and biased starts (`discrete_markov_network`,
  `asymmetric_double_well`)**: disconnected segments and restarts must never
  generate spurious transition counts; short runs initiated disproportionately
  in one basin must fail naive frame-frequency equilibrium checks and require
  proper MSM/Koopman estimation.
- **Projected memory loss (`hidden_slow_coordinate_2d`)**: a projection hiding
  a slow coordinate must fail MSM Chapman–Kolmogorov validation.
- **Poorly overlapping windows and missing bias (`asymmetric_double_well`)**:
  reweighting (MBAR/WHAM) must surface disconnected windows, low effective
  sample size, and missing bias metadata.
- **Insufficient rare-event steady state and embedding distortion**: synthetic
  weighted-ensemble runs with inadequate steady-state support must be flagged
  as unsupported; UMAP/t-SNE embeddings on `triple_well_and_funnels` must
  document density distortion relative to declared collective variables.

### Molecular systems (`docs/content/benchlab/molecular/`)

| Case | Source | Focus |
| --- | --- | --- |
| `pentalanine` | Bundled `molsysmt.systems["pentalanine"]` (5000 structures) | Immediately executable Phase 1 pipeline: `extract_backbone_dihedrals`, 2D periodic Ramachandran free-energy surface, wrap-around basins, and exact `structure_indices` traceability. |
| `alanine_dipeptide` | OpenMM + MolSysMT under matched force field, solvent, and $T$ | Controlled molecular reference for Phases 1–3: periodic $(\phi, \psi)$ profiles, basin populations, MSM/TICA, and umbrella/MBAR reweighting. |
| `met_enkephalin`, `trp_cage` | Bundled `molsysmt.systems` / saved trajectories | Later phases: clustering, metastable states, TPT, and comparison with generative ensembles (e.g., BioEmu). |

### Cross-system benchmarks (`docs/content/benchlab/benchmarks/`)

1. **`integrators.ipynb`**: quantitative comparison of `baoab`, `aboba`, `obabo`,
   `gjf`, `velocity_verlet`, `euler_maruyama`, and `leimkuhler_matthews`—configurational
   and kinetic error vs $\Delta t$, damping sweep across regimes, stability limits,
   and energy conservation.
2. **`rust_backends.ipynb`**: throughput (steps/s) and multi-thread scaling
   (`n_threads`) across native Rust potentials, $C^2$ cubic/bicubic splines
   (`Tabulated1D`/`Tabulated2D`), bytecode AD (`CustomPotential`), and later
   OpenMM.
3. **Future method benchmarks**: `equilibrium_convergence.ipynb`,
   `kinetics_msm_tpt.ipynb`, `reweighting_mbar_wham.ipynb`, and
   `rare_events_and_embeddings.ipynb` as each phase matures.

## Execution tiers, packaging, and evidence policy

- **Fast CI regressions (`pytest -m "not heavy"`)**: small deterministic subsets
  of each BenchLab case running in seconds with bounded thread counts
  (`n_threads <= 2`), following the
  [MolSysSuite resource-aware execution policy](../MOLSYSSUITE_GUIDE.md#resource-aware-execution).
- **Heavy benchmarks and notebook refreshes (`pytest -m heavy` / manual runs)**:
  longer convergence sweeps, high-sample-count throughput benchmarks, and
  optional-engine runs (OpenMM, PyMBAR, WESTPA) executed explicitly under
  bounded RAM/CPU budgets, recording exact software versions and receipts.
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

### Milestone 1 — Foundation and first integrator studies
- Add `FreeParticle(dim=1, periods=None)` in Rust (`PotentialTerm::Zero`) and
  Python with unit and physical tests.
- Add reusable `landscapemt.diagnostics` helpers (`mean_squared_displacement`,
  `autocorrelation`, `kinetic_temperature`, `estimate_natural_period`).
- Set up the minimal Sphinx documentation scaffold under `docs/` with
  `docs/content/benchlab/index.md` and `methodology.md`.
- Author and execute the first three reproducible BenchLab notebooks:
  - `docs/content/benchlab/synthetic/free_particle/system.ipynb`
  - `docs/content/benchlab/synthetic/harmonic_well/system.ipynb`
  - `docs/content/benchlab/benchmarks/integrators.ipynb`

### Milestone 2 — Phase 1 equilibrium coverage
- Add convergence diagnostics in `landscapemt.diagnostics` (cumulative basin
  populations and inter-basin transition counts).
- Author `synthetic/asymmetric_double_well/`, `synthetic/periodic_torsion_1d/`,
  `synthetic/multiwell_1d/`, `molecular/pentalanine/`, and
  `benchmarks/rust_backends.ipynb`.

### Milestone 3 — 2D/3D landscapes and Phase 2 kinetics bridge
- Extend Gaussian mixtures with full covariance / rotated elliptical kernels
  for `triple_well_and_funnels`.
- Add 1D Fokker–Planck and exact discrete-time Markov chain references in
  `landscapemt/benchlab/kinetics_ref.py` plus `synthetic/discrete_markov_network/`
  (including trajectory-boundary, gap, and biased-start adversarial checks).
- Add optional OpenMM adapter (`@dep_digest("openmm")`) for
  `two_lj_particles_3d` (cross-validated against Rust reduced-mass dynamics)
  and `molecular/alanine_dipeptide/`, plus `muller_brown_2d/`,
  `hidden_slow_coordinate_2d/`, and `triple_well_and_funnels/`.

### Milestone 4 — Phase 3 reweighting and time-dependent protocols
- Add time-dependent bias protocols in Rust (`MovingHarmonicRestraint` for
  nonequilibrium pulling / Hummer–Szabo and Gaussian deposition for
  metadynamics) and structured umbrella-window generation in
  `landscapemt/benchlab/protocols.py`.
- Add equilibrium/reweighting studies and negative controls (poorly overlapping
  windows, missing bias metadata) under `asymmetric_double_well/`,
  `muller_brown_2d/`, `alanine_dipeptide/`, and `benchmarks/reweighting_mbar_wham.ipynb`.

### Milestone 5 — Phases 4–5 and experimental refinement benchmarks
- Add a synthetic weighted-ensemble generator and steady-state failure control
  in `landscapemt/benchlab/protocols.py` ahead of saved WESTPA molecular cases.
- Add synthetic experimental forward-model + noisy observable benchmarks for
  Bayesian maximum-entropy (BME) reweighting (with held-out observables) on
  `asymmetric_double_well/` and `multiwell_1d/`.
- Add exploratory embedding checks (PCA vs UMAP/t-SNE density distortion) on
  `triple_well_and_funnels/` and molecular ensemble cases (`met_enkephalin/`,
  `trp_cage/`).
