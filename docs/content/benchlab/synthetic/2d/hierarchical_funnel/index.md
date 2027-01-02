# 2D hierarchical funnel (Prada-Gracia et al., 2009)

Two-dimensional hierarchical funnel-like landscape from Prada-Gracia,
Gómez-Gardeñes, Echenique, and Falo (*PLoS Comput Biol* **5**(6): e1000415,
2009; `doi:10.1371/journal.pcbi.1000415`), implemented both as a native Rust
potential (`HierarchicalFunnel2D`) and via `CustomPotential` (reverse-mode AD):

- Exact verification of the six primary basins (`a, b, c, d, e, f`) organized
  into two hierarchical super-basins $(a \cup b \cup c)$ and $(d \cup e \cup f)$.
- Machine-precision cross-validation and throughput comparison between native
  `HierarchicalFunnel2D` and `CustomPotential`.
- Overdamped Langevin sampling (`leimkuhler_matthews`), Phase 1 2D
  `free_energy_profile` and 6-basin `basin_populations` vs exact 2D quadrature,
  and a direct preview of the Phase 2 Conformational Markov Network (CMN) /
  Stochastic Steepest Descent (SSD) benchmark.
- [Adaptive exploration](adaptive_sampling.md) compares continuation,
  uniform restarts and three adaptive policies at equal integration cost.
- [AdaptiveBandit](adaptive_bandit.md) compares two starting basins and
  isolates the effect of the probability estimate on the next round.

```{toctree}
:maxdepth: 1

landscape_and_sampling
adaptive_sampling
adaptive_bandit
frontier
```
