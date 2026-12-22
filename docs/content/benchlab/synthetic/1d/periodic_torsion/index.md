# 1D periodic torsion

Periodic torsional potential $U(\phi)$ on the circle $\phi \in [-\pi, \pi)$
with three conformational rotamers (`trans` straddling the periodic boundary
$\pm\pi$, `gauche+`, and `gauche-`), split into two focused notebooks:

1. **[Periodic potentials, spline continuity, and coordinate wrapping](periodic_potentials_and_wrapping.ipynb)**:
   `PeriodicCosine1D` vs $C^2$ periodic cubic spline `Tabulated1D(periodic=True)`
   across the $\pm\pi$ seam, classical conservation across the periodic
   boundary, and `wrap_output=True` vs unwrapped winding trajectories.
2. **[Periodic thermodynamics, `rad`/`deg` units, and rotational diffusion](thermodynamics_and_rotational_diffusion.ipynb)**:
   exact wrap-around `basin_populations` and `free_energy_profile` across
   $\pm\pi$, unit-invariant `PyUnitWizard` `rad`/`deg` conversions, why MSD
   fails on wrapped angles, and unwrapped rotational diffusion validated against
   the exact Lifson–Jackson formula.

```{toctree}
:maxdepth: 1

periodic_potentials_and_wrapping
thermodynamics_and_rotational_diffusion
```
