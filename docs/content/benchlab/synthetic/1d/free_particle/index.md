# 1D free particle

Zero-potential ($U(x) = 0$) stochastic and classical dynamics in one dimension,
split into three focused notebooks:

1. **[Zero-temperature classical mechanics ($k_B T = 0$)](classical.ipynb)**:
   exact 1D Newtonian trajectories ($\gamma = 0$), overdamped stationarity, and
   deterministic viscous braking ($\gamma > 0$) with $\mathcal{O}(\Delta t^2)$
   convergence.
2. **[Brownian trajectories, thermal fluctuations, and ergodicity](brownian_and_thermalization.ipynb)**:
   1D Brownian paths, Gaussian velocity distribution, instantaneous kinetic
   temperature fluctuations, cumulative convergence, and ergodic equivalence
   between a single long trajectory and an ensemble of independent runs.
3. **[Diffusion propagator, VACF, MSD, and $(T, \gamma)$ scaling](diffusion_and_regimes.ipynb)**:
   Gaussian displacement broadening $P(\Delta x, \tau)$, velocity
   autocorrelation $C_v(\tau)$, ballistic-to-diffusive MSD ($2Dt$), overdamped
   integrators, and physical-unit $(T, \gamma)$ Einstein scaling.

*(For 3D anisotropic friction, the 3D Maxwell–Boltzmann speed distribution, and
$6Dt$ diffusion, see [3D free particle](../../3d/free_particle/index.md).)*

```{toctree}
:maxdepth: 1

classical
brownian_and_thermalization
diffusion_and_regimes
```
