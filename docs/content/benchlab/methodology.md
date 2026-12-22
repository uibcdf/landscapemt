# BenchLab methodology

## Units and PyUnitWizard boundaries

`landscapemt.benchlab.integrate_langevin` supports two explicit modes without
guessing units from bare numbers:

- **Reduced mode (fast path)**: plain floats/arrays for `initial_positions`,
  `dt`, `damping`, `kT`, and optional `mass` (defaults to `1.0`). Zero unit
  overhead inside the Rust loop.
- **Physical mode**: `PyUnitWizard` quantities for all physical inputs,
  explicitly converted at the Rust boundary into consistent molecular-dynamics
  units (`nm`, `ps`, `kJ/mol`, `dalton`, `K`), where
  $1\;\mathrm{kJ/(mol\cdot nm\cdot Da)} = 1\;\mathrm{nm/ps^2}$ identically.

Mixing bare numbers with physical quantities raises `UnitContractError`
(`LMT-E002`). Importing LandscapeMT preserves any active application unit
policy.

## Integrators and damping regimes

All 7 native Rust integrators share deterministic per-trajectory streams
(`SplitMix64` + `Xoshiro256++` + Marsaglia polar normal) so serial and
multi-threaded runs (`n_threads > 1`) match bit-for-bit:

| Regime | Integrators | Damping $\gamma$ | Notes |
| --- | --- | --- | --- |
| Microcanonical (NVE) | `velocity_verlet` | $\gamma = 0$ | Symplectic; bounded shadow-Hamiltonian energy oscillation. |
| Inertial Langevin | `baoab`, `aboba`, `obabo`, `gjf` | $\gamma \ge 0$ | Full $(x, v)$ dynamics; sweeps from near-Hamiltonian to heavily damped. |
| Overdamped (Brownian) | `euler_maruyama`, `leimkuhler_matthews` | $\gamma > 0$ | Position-only Smoluchowski limit with $D = k_B T / (m \gamma)$. |

## Choosing a time step $\Delta t$

For confined potentials with local curvature $k_\mathrm{eff}$ around a minimum,
compute the natural harmonic period $T_0 = 2\pi\sqrt{m / k_\mathrm{eff}}$ via
`landscapemt.diagnostics.estimate_natural_period` and choose $\Delta t \ll T_0$
(typically $\Delta t \le T_0 / 20$ for inertial dynamics). In overdamped
dynamics, ensure $\lambda = k_\mathrm{eff} \Delta t / (m \gamma) \ll 1$ (and
strictly $\lambda < 2$ for linear stability).

## Reproducibility and evidence tiers

- Fast automated regressions run in `tests/` (`pytest -m "not heavy"`).
- Reviewed BenchLab notebooks store their executed outputs statically so Sphinx
  documentation builds reproduce the exact figures and tables without
  re-running simulations.
