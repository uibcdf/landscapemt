# Free particle

Zero-potential system ($U(\mathbf{x}) = 0$) split into three focused notebooks
moving from deterministic classical mechanics to thermalized Brownian motion
and Einstein diffusion:

1. **[Classical mechanics ($k_B T = 0$)](classical.ipynb)**: frictionless
   Newtonian motion, deterministic viscous damping, and verification that all
   inertial integrators reduce cleanly to classical mechanics at zero
   temperature (both free and harmonic).
2. **[Brownian trajectories and thermalization](brownian_and_thermalization.ipynb)**:
   2D/3D Brownian walks, Maxwell–Boltzmann velocities, instantaneous kinetic
   temperature fluctuations ($\chi^2$ spikes and cumulative convergence), and
   ergodic equivalence between one long trajectory and a parallel ensemble.
3. **[Diffusion propagator, VACF, MSD, and $(T, \gamma)$ scaling](diffusion_and_regimes.ipynb)**:
   Gaussian displacement propagator $P(\Delta x, \tau)$, velocity
   autocorrelation, exact inertial vs overdamped MSD, and physical-unit
   $(T, \gamma)$ sweeps via `PyUnitWizard`.

```{toctree}
:maxdepth: 1

classical
brownian_and_thermalization
diffusion_and_regimes
```
