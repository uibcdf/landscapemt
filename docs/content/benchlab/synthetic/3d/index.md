# 3D synthetic systems

Three-dimensional models isolating genuinely 3D statistical mechanics:
Maxwell–Boltzmann speed distributions, anisotropic 3D transport, radial
geometric entropy ($4\pi r^2$), partition-function factorization, and periodic
pair association–dissociation.

| Case | Focus |
| --- | --- |
| [Free particle](free_particle/index.md) | Anisotropic 3D viscous braking, 3D Brownian walks, Maxwell–Boltzmann speed distribution $p(\|\mathbf{v}\|)$, ballistic-to-diffusive $6Dt$ MSD, and physical-unit $(T, \gamma)$ scaling ($\langle E_k \rangle = \frac{3}{2}RT$). |
| [Harmonic well](harmonic_well/index.md) | Full 3D equipartition ($\langle U \rangle = \langle K \rangle = \frac{3}{2}RT$) and radial geometric entropy showing $F(r) = \frac{1}{2}kr^2 - 2RT\ln r \neq U(r)$. |
| [Embedded double well](embedded_double_well/index.md) | 3D double well in $x$ with orthogonal harmonic walls in $(y, z)$: partition-function factorization $Z = Z_x Z_y Z_z$, mass invariance, and harmonic vs anharmonic equipartition. |
| [Two Lennard-Jones particles](two_lj_particles/index.md) | Two LJ atoms in a periodic cubic box (`min_image` in Rust): reduced-mass relative dynamics, exact spherical-shell-in-cube entropy $\phi(r)$, entropic unbound minimum, and $\Delta F_{\text{binding}}$. |
| [Folding funnel](funnel/index.md) | 3D anisotropic elliptical Gaussian folding funnel with peripheral traps (from Academia): 3D positive-definiteness & curvature $\Delta t$, enthalpy-vs-entropy radial PMF $F(r)$ across temperature, and 2D projection views. |

```{toctree}
:maxdepth: 2

free_particle/index
harmonic_well/index
embedded_double_well/index
two_lj_particles/index
funnel/index
```
