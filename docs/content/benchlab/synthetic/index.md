# Synthetic systems

Controlled analytical systems with exact equilibrium and dynamical references,
organized cleanly by dimensionality so each level introduces the physical
phenomena native to that dimension:

| Collection | Focus | Current cases |
| --- | --- | --- |
| [1D systems](1d/index.md) | Core integration, Boltzmann weights, 1D free-energy profiles, periodic torsions, multiwell hierarchies, barrier crossing, two-state kinetics, Pontryagin MFPT, and Kramers turnover. | `free_particle`, `harmonic_well`, `asymmetric_double_well`, `periodic_torsion`, `multiwell` |
| [2D systems](2d/index.md) | Coordinate coupling, anisotropic covariance, 2D free-energy surfaces, microscopic time-reversibility, hidden slow coordinates, and multi-basin/hierarchical funnels. | `harmonic_well`, `muller_brown`, `hidden_slow_coordinate`, `triple_well`, `hierarchical_funnel` |
| [3D systems](3d/index.md) | 3D Maxwell–Boltzmann speed distributions, anisotropic diffusion, partition-function factorization, radial geometric entropy ($4\pi r^2$), periodic Lennard-Jones binding, and 3D folding funnels. | `free_particle`, `harmonic_well`, `embedded_double_well`, `two_lj_particles`, `funnel` |

```{toctree}
:maxdepth: 2

1d/index
2d/index
3d/index
```
