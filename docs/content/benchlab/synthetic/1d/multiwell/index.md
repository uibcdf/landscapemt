# 1D multiwell landscapes

Multi-basin one-dimensional landscapes with multiple barriers and separated
kinetic timescales, exercising `CustomPotential` (compiled Rust bytecode +
reverse-mode AD) and `Tabulated1D` cubic splines:

1. **[Oscillatory multiwell (`CustomPotential` vs `Tabulated1D`)](academia_oscillatory_and_tabulated.ipynb)**:
   UIBCDF Academia's oscillatory multiwell
   $U(x) = \frac{1}{2} K_x x^2 - A_x e^{-c_x x^2}\sin(f_x x)$, curvature-based
   $\Delta t$ selection, exact force/energy agreement between `CustomPotential`
   and $C^2$ `Tabulated1D`, and Phase 1 multi-basin profile recovery.
2. **[Prinz 4-well potential and multi-timescale kinetics](prinz_triple_well_and_timescales.ipynb)**:
   the classic Prinz four-state landscape with three distinct barrier heights,
   exact quadrature populations and Phase 1 `basin_populations`, multi-exponential
   autocorrelation decay, and hierarchical state-to-state MFPTs validated
   against exact Pontryagin `reference_mfpt`.

```{toctree}
:maxdepth: 1

academia_oscillatory_and_tabulated
prinz_triple_well_and_timescales
```
