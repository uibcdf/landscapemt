# 1D harmonic well

One-dimensional quadratic potential $U(x) = \frac{1}{2} k (x - x_0)^2$ split
into three focused, didactic notebooks:

1. **[Classical mechanics ($k_B T = 0$) and time-step stability](classical.ipynb)**:
   natural period $T_0$, symplectic energy conservation ($\gamma = 0$) across
   all five inertial integrators, the $\omega_0 \Delta t = 2$ stability
   boundary (`NumericalDivergenceError`), damped classical regimes ($\gamma > 0$),
   and overdamped gradient flow.
2. **[Thermal bath, Boltzmann weights, equipartition, and Phase 1 equilibrium](thermodynamics_and_boltzmann.ipynb)**:
   why friction is required for thermal coupling ($\gamma = 0$ vs $\gamma > 0$),
   Boltzmann weights and partition-function cancellation in relative
   probabilities, 1D equipartition ($\langle U \rangle = \langle K \rangle = \frac{1}{2}RT$),
   non-equilibrium burn-in bias, cumulative convergence, and Phase 1
   `free_energy_profile` / `basin_populations` in physical units.
3. **[Damping regimes, exact kinetics, and Smoluchowski limit](damping_and_kinetics.ipynb)**:
   underdamped, critical, and overdamped position autocorrelation $C_x(\tau)$
   vs exact analytical curves, equilibrium invariance to $\gamma$, and
   convergence to the overdamped Smoluchowski limit.

*(For coupled 2D anisotropy see [2D harmonic well](../../2d/harmonic_well/index.md);
for 3D equipartition and radial geometric entropy $F(r) = U(r) - 2RT\ln r$ see
[3D harmonic well](../../3d/harmonic_well/index.md).)*

```{toctree}
:maxdepth: 1

classical
thermodynamics_and_boltzmann
damping_and_kinetics
```
