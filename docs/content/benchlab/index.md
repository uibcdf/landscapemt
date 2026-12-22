# LandscapeMT BenchLab

**BenchLab** is LandscapeMT's collection of reproducible system studies,
analytical references, and method benchmarks. Each named case isolates a
physical phenomenon, states an independent reference, validates numerical
integration and diagnostics, and serves as a standing testbed for LandscapeMT's
thermodynamic and kinetic estimators.

## Collections

| Collection | Purpose | Current cases |
| --- | --- | --- |
| [Synthetic systems](synthetic/index.md) | Controlled 1D, 2D, 3D, and discrete models with exact analytical, quadrature, or operator references. | `1d/` (`free_particle`, `harmonic_well`, `asymmetric_double_well`, `periodic_torsion`, `multiwell`), `2d/` (`harmonic_well`, `muller_brown`, `hidden_slow_coordinate`, `triple_well`, `hierarchical_funnel`), `3d/` (`free_particle`, `harmonic_well`, `embedded_double_well`, `two_lj_particles`, `funnel`). |
| [Benchmarks](benchmarks/index.md) | Cross-system quantitative comparisons of integrators, backends, and estimators. | `integrators` |

```{toctree}
:maxdepth: 2

methodology
synthetic/index
benchmarks/index
```

## Study unit contract

Case directories are organized by dimensionality (`1d/`, `2d/`, `3d/`, and
planned `discrete/`) with descriptive, unnumbered names so navigation can grow
without breaking references. Each study separates:

1. **Question and system**: physical equations, parameters, periodicity, and units.
2. **Reference**: independent analytical, quadrature, or operator expectations.
3. **Simulation and integrators**: time-step rationale, damping regimes, and numerical checks.
4. **LandscapeMT studies**: equilibrium, diagnostic, kinetic, and reweighting analyses.
5. **Conclusions and limits**: validated scope, failure modes, and next steps.
