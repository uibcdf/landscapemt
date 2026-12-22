# 1D synthetic systems

One-dimensional models isolating fundamental integration accuracy, canonical
thermodynamics, free-energy profile estimation, rare-event trapping, and exact
1D kinetics without geometric or projection complications.

| Case | Focus |
| --- | --- |
| [Free particle](free_particle/index.md) | 1D Newtonian motion, viscous braking, Brownian thermalization, ergodicity, propagator broadening, VACF, and ballistic-to-diffusive MSD ($2Dt$). |
| [Harmonic well](harmonic_well/index.md) | 1D classical oscillator and $\Delta t$ stability, thermal bath coupling, Boltzmann weights, equipartition, burn-in, Phase 1 profiles, and damping regimes. |
| [Asymmetric double well](asymmetric_double_well/index.md) | Bistable anatomy and basins of attraction, `on`/`off` thermodynamics ($K_A, K_D, \Delta F$), high-barrier trapping, two-state master equation, detailed balance, Pontryagin MFPT, and Kramers turnover. |
| [Periodic torsion](periodic_torsion/index.md) | `PeriodicCosine1D` vs $C^2$ periodic `Tabulated1D` across $\pm\pi$, wrapped vs unwrapped trajectories, wrap-around basins in `rad`/`deg`, and exact Lifson–Jackson rotational diffusion. |
| [Multiwell landscapes](multiwell/index.md) | Academia's oscillatory multiwell (`CustomPotential` vs `Tabulated1D`) and the Prinz 4-well potential with hierarchical barriers and multi-timescale Pontryagin MFPTs. |

```{toctree}
:maxdepth: 2

free_particle/index
harmonic_well/index
asymmetric_double_well/index
periodic_torsion/index
multiwell/index
```
