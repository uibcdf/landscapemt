# 1D asymmetric double well

One-dimensional quartic bistable potential
$U(x) = E_0 \left[\left(\frac{x}{a}\right)^2 - 1\right]^2 + \alpha \frac{x}{a}$,
the minimal physical model of a two-state conformational or binding/unbinding
(`on` / `off`) equilibrium, split into three focused, didactic notebooks:

1. **[Potential anatomy, local harmonic periods, and classical mechanics ($k_B T = 0$)](classical_and_anatomy.ipynb)**:
   symmetric vs asymmetric geometry, exact minima and barrier top $x_b$, local
   harmonic approximation for time-step selection, conservative Newtonian orbits
   (trapped vs barrier-crossing) and phase-space separatrix, and damped
   classical basins of attraction.
2. **[Statistical thermodynamics, mass invariance, and sampling convergence](thermodynamics_and_sampling.ipynb)**:
   macrostates `on`/`off`, exact equilibrium constants ($K_A, K_D, \Delta F$),
   mass invariance and anharmonic equipartition ($\langle U_x \rangle \neq \frac{1}{2}RT$
   while $\langle K_x \rangle = \frac{1}{2}RT$), Phase 1 `free_energy_profile`
   and `basin_populations`, finite-time convergence, and the high-barrier
   trapping failure mode.
3. **[Two-state kinetics, detailed balance, and exact MFPT / Kramers turnover](kinetics_and_two_state_model.ipynb)**:
   timescale separation, dividing-surface recrossing bias vs core-set rate
   estimation, microscopic detailed balance ($K_A = k_{\text{on}} / k_{\text{off}}$),
   two-state master equation vs ensemble relaxation, the relaxation-vs-sampling
   convergence paradox, exact overdamped Pontryagin `reference_mfpt`
   validation, and the Kramers friction turnover curve.

*(For the 3D harmonic-channel embedding and partition-function factorization
$Z = Z_x Z_y Z_z$, see [3D embedded double well](../../3d/embedded_double_well/index.md).)*

```{toctree}
:maxdepth: 1

classical_and_anatomy
thermodynamics_and_sampling
kinetics_and_two_state_model
```
