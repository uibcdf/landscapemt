# Harmonic well

Quadratic potential $U(\mathbf{x}) = \frac{1}{2}\sum_i k_i (x_i - x_{0,i})^2$
split into three focused, didactic notebooks following the progression from
classical mechanics to Boltzmann thermodynamics and correlation kinetics:

1. **[Classical mechanics ($k_B T = 0$) and time-step stability](classical.ipynb)**:
   natural period $T_0$, symplectic energy conservation ($\gamma = 0$) across
   all five inertial integrators, the $\omega_0 \Delta t = 2$ stability
   boundary (`NumericalDivergenceError`), damped classical regimes ($\gamma > 0$),
   and overdamped gradient flow.
2. **[Thermal bath, Boltzmann weights, equipartition, and Phase 1 equilibrium](thermodynamics_and_boltzmann.ipynb)**:
   why friction is required for thermal coupling ($\gamma = 0$ vs $\gamma > 0$),
   Boltzmann weights and partition-function cancellation in relative
   probabilities, full energy equipartition ($\langle U \rangle = \langle K \rangle$),
   non-equilibrium burn-in bias, cumulative convergence, and Phase 1
   `free_energy_profile` / `basin_populations` in physical units.
3. **[Damping regimes, exact kinetics, and coupled 2D anisotropy](damping_and_kinetics.ipynb)**:
   underdamped, critical, and overdamped position autocorrelation $C_x(t)$ vs
   exact analytical curves (inertial and Brownian), equilibrium invariance to
   $\gamma$, and a coupled 2D harmonic well with anisotropic mass/damping
   verifying $\Sigma = k_B T H^{-1}$ and microscopic time-reversibility.

```{toctree}
:maxdepth: 1

classical
thermodynamics_and_boltzmann
damping_and_kinetics
```
