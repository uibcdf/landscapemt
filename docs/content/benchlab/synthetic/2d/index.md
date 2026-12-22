# 2D synthetic systems

Two-dimensional landscapes introducing coordinate coupling, anisotropic
covariance, 2D free-energy surfaces, microscopic time-reversibility, misleading
1D projections, and multi-pathway transition kinetics.

| Case | Focus |
| --- | --- |
| [Harmonic well](harmonic_well/index.md) | Coupled 2D quadratic potential with anisotropic mass and damping: exact covariance $\Sigma = k_B T H^{-1}$, principal axes (PCA baseline), 2D free-energy surface, and microscopic time-reversibility $C_{xy}(\tau) = C_{yx}(\tau)$. |
| [Müller–Brown](muller_brown/index.md) | Three-minimum, two-saddle 2D benchmark: `MullerBrown2D` vs `Tabulated2D` bicubic spline, Phase 1 2D `free_energy_profile` with `LMT-W010` undersampling mask, and exact 2D `basin_populations`. |
| [Hidden slow coordinate](hidden_slow_coordinate/index.md) | Rotated `DoubleWell2D` showing why naive 1D projection and PCA (maximum variance) miss a $5\,k_B T$ barrier while time-lagged autocorrelation (TICA principle) exposes it. |
| [Triple well and funnel](triple_well/index.md) | Elliptical Gaussian-kernel triple well inside a 2D funnel (from Academia): Hessian curvature $\Delta t$ selection and Phase 1 2D equilibrium recovery. |
| [Hierarchical funnel](hierarchical_funnel/index.md) | 2D hierarchical funnel from Prada-Gracia et al. (*PLoS Comput Biol* 2009): native `HierarchicalFunnel2D` vs `CustomPotential`, six basins (`a–f`) in two super-basins, Phase 1 2D equilibrium, and future CMN/SSD benchmark. |

```{toctree}
:maxdepth: 2

harmonic_well/index
muller_brown/index
hidden_slow_coordinate/index
triple_well/index
hierarchical_funnel/index
```
