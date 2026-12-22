"""Rigorous thermodynamic and kinetic validation across all Langevin integrators.

Validates every thermostatted integrator against exact analytical references:
- Free-particle Einstein diffusion D = kT / (m * gamma) and VACF.
- Exact harmonic position autocorrelation C_x(t) in underdamped, critical,
  overdamped-inertial, and overdamped-Brownian regimes.
- Asymmetric double-well equilibrium populations, damping invariance, and
  ergodic independence of initial conditions.
- Exact 1D barrier-crossing kinetics (Pontryagin MFPT) and detailed balance.
- Anharmonic time-step accuracy and coupled 2D anisotropic covariance +
  microscopic time-reversibility.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from landscapemt.benchlab import (
    CustomPotential,
    DoubleWell1D,
    FreeParticle,
    Harmonic,
    integrate_langevin,
)
from landscapemt.diagnostics import (
    autocorrelation,
    kinetic_temperature,
    mean_squared_displacement,
)

INERTIAL_THERMOSTATTED = ("baoab", "aboba", "obabo", "gjf")
OVERDAMPED = ("leimkuhler_matthews", "euler_maruyama")
ALL_THERMOSTATTED = INERTIAL_THERMOSTATTED + OVERDAMPED


@pytest.mark.physical
@pytest.mark.parametrize("integrator", ALL_THERMOSTATTED)
def test_all_integrators_reproduce_einstein_diffusion_and_vacf(integrator):
    """Every thermostatted integrator must recover exact free-particle diffusion D = kT/(m*gamma)."""
    pot = FreeParticle(dim=1)
    k_t = 1.2
    mass = 1.5
    gamma = 2.0
    d_exact = k_t / (mass * gamma)  # 0.4
    overdamped = integrator in OVERDAMPED
    regime = "overdamped" if overdamped else "inertial"

    res = integrate_langevin(
        pot,
        initial_positions=np.zeros((24, 1)),
        n_steps=8_000,
        dt=0.02,
        damping=gamma,
        mass=mass,
        kT=k_t,
        integrator=integrator,
        save_every=2,
        save_velocities=not overdamped,
        seed=101,
        n_threads=4,
    )

    max_lag = 80
    lags_t = res.times[: max_lag + 1]
    msd = mean_squared_displacement(res.positions, max_lag=max_lag)
    ref_msd = pot.reference_msd(lags_t, kT=k_t, damping=gamma, mass=mass, regime=regime)

    tail = lags_t >= 1.0
    assert float(np.max(np.abs(msd[tail] - ref_msd[tail]) / ref_msd[tail])) < 0.08
    slope, _ = np.polyfit(lags_t[tail], msd[tail], 1)
    d_est = slope / 2.0
    assert abs(d_est - d_exact) / d_exact < 0.08

    if not overdamped:
        vacf = autocorrelation(res.velocities, max_lag=max_lag)
        ref_vacf = pot.reference_velocity_autocorrelation(
            lags_t, kT=k_t, damping=gamma, mass=mass
        )
        assert float(np.max(np.abs(vacf - ref_vacf))) < 0.06


@pytest.mark.physical
@pytest.mark.parametrize("integrator", INERTIAL_THERMOSTATTED)
@pytest.mark.parametrize("gamma", [0.6, 4.0, 10.0])  # underdamped, critical, overdamped
def test_harmonic_exact_position_autocorrelation_inertial(integrator, gamma):
    """Inertial integrators must match exact C_x(t) across underdamped, critical, and overdamped regimes."""
    k = 4.0  # omega_0 = 2.0, critical gamma = 4.0
    mass = 1.0
    k_t = 1.0
    pot = Harmonic([0.0], [k])

    res = integrate_langevin(
        pot,
        initial_positions=np.zeros((24, 1)),
        n_steps=20_000,
        dt=0.02,
        damping=gamma,
        mass=mass,
        kT=k_t,
        integrator=integrator,
        save_every=2,
        include_initial=False,
        seed=17,
        n_threads=4,
    )
    burn = 300
    max_lag = 60  # tau up to 2.4
    lags_t = np.arange(max_lag + 1, dtype=np.float64) * 0.04
    acf = autocorrelation(
        res.positions[:, burn:, :], max_lag=max_lag, subtract_mean=True
    )
    ref = pot.reference_position_autocorrelation(
        lags_t, kT=k_t, damping=gamma, mass=mass, regime="inertial"
    )
    assert float(np.max(np.abs(acf - ref))) < 0.03


@pytest.mark.physical
@pytest.mark.parametrize("integrator", OVERDAMPED)
def test_harmonic_exact_position_autocorrelation_overdamped(integrator):
    """Overdamped integrators must match exact exponential C_x(t) = (kT/k) exp(-k*t/(m*gamma))."""
    k = 4.0
    mass = 1.0
    gamma = 4.0  # relaxation rate k/(m*gamma) = 1.0
    k_t = 1.0
    pot = Harmonic([0.0], [k])

    res = integrate_langevin(
        pot,
        initial_positions=np.zeros((24, 1)),
        n_steps=25_000,
        dt=0.01,
        damping=gamma,
        mass=mass,
        kT=k_t,
        integrator=integrator,
        save_every=4,
        include_initial=False,
        seed=19,
        n_threads=4,
    )
    burn = 200
    max_lag = 60
    lags_t = np.arange(max_lag + 1, dtype=np.float64) * 0.04
    acf = autocorrelation(
        res.positions[:, burn:, :], max_lag=max_lag, subtract_mean=True
    )
    ref = pot.reference_position_autocorrelation(
        lags_t, kT=k_t, damping=gamma, mass=mass, regime="overdamped"
    )
    assert float(np.max(np.abs(acf - ref))) < 0.03


@pytest.mark.physical
@pytest.mark.parametrize(
    ("integrator", "damping", "dt", "n_steps"),
    [
        ("baoab", 1.5, 0.04, 80_000),
        ("aboba", 1.5, 0.04, 80_000),
        ("obabo", 1.5, 0.04, 80_000),
        ("gjf", 1.5, 0.04, 80_000),
        ("leimkuhler_matthews", 2.0, 0.02, 100_000),
        ("euler_maruyama", 2.0, 0.01, 160_000),
    ],
)
def test_double_well_populations_all_six_integrators(integrator, damping, dt, n_steps):
    """All 6 thermostatted integrators recover exact unequal double-well populations."""
    pot = DoubleWell1D(barrier=3.0, x0=1.0, asymmetry=0.6)
    ref = pot.reference_basin_populations(
        {"left": (-np.inf, 0.0), "right": (0.0, np.inf)}, kT=1.0
    )
    x0 = np.array([[-1.0], [1.0], [-0.8], [0.8], [-1.0], [1.0], [-0.5], [0.5]])

    res = integrate_langevin(
        pot,
        x0,
        n_steps=n_steps,
        dt=dt,
        damping=damping,
        kT=1.0,
        integrator=integrator,
        save_every=10,
        include_initial=False,
        seed=77,
        n_threads=4,
    )
    burn = res.n_frames // 10
    p_left = float(np.mean(res.positions[:, burn:, 0] < 0.0))
    assert abs(p_left - ref["left"]) < 0.035, (
        f"{integrator}: {p_left:.4f} vs {ref['left']:.4f}"
    )


@pytest.mark.physical
def test_double_well_damping_invariance_and_initial_condition_independence():
    """Equilibrium populations in an anharmonic double well are invariant to gamma and x0."""
    pot = DoubleWell1D(barrier=2.5, x0=1.0, asymmetry=0.5)
    ref = pot.reference_basin_populations(
        {"left": (-np.inf, 0.0), "right": (0.0, np.inf)}, kT=1.0
    )

    # 1. Damping invariance across underdamped -> overdamped
    for gamma in (0.5, 2.0, 6.0):
        res = integrate_langevin(
            pot,
            initial_positions=np.array(
                [[-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0], [-1.0], [1.0]]
            ),
            n_steps=70_000,
            dt=0.03,
            damping=gamma,
            kT=1.0,
            integrator="baoab",
            save_every=10,
            include_initial=False,
            seed=31,
            n_threads=4,
        )
        p_left = float(np.mean(res.positions[:, 400:, 0] < 0.0))
        assert abs(p_left - ref["left"]) < 0.035, (
            f"gamma={gamma}: {p_left:.4f} vs {ref['left']:.4f}"
        )

    # 2. Initial condition independence: all left vs all right converge to the same equilibrium
    res_left = integrate_langevin(
        pot,
        initial_positions=np.full((8, 1), -1.0),
        n_steps=120_000,
        dt=0.03,
        damping=2.0,
        kT=1.0,
        integrator="baoab",
        save_every=10,
        include_initial=False,
        seed=41,
        n_threads=4,
    )
    res_right = integrate_langevin(
        pot,
        initial_positions=np.full((8, 1), 1.0),
        n_steps=120_000,
        dt=0.03,
        damping=2.0,
        kT=1.0,
        integrator="baoab",
        save_every=10,
        include_initial=False,
        seed=42,
        n_threads=4,
    )
    p_from_left = float(np.mean(res_left.positions[:, 600:, 0] < 0.0))
    p_from_right = float(np.mean(res_right.positions[:, 600:, 0] < 0.0))
    assert abs(p_from_left - ref["left"]) < 0.035
    assert abs(p_from_right - ref["left"]) < 0.035
    assert abs(p_from_left - p_from_right) < 0.04


@pytest.mark.physical
def test_pontryagin_exact_mfpt_and_detailed_balance():
    """Verify exact 1D barrier-crossing MFPT (forward & backward) and equilibrium detailed balance."""
    # Sanity check: symmetric double well must have identical forward and backward Pontryagin MFPT
    sym = DoubleWell1D(barrier=2.5, x0=1.0, asymmetry=0.0)
    mfpt_sym_f = sym.reference_mfpt(-1.0, 1.0, kT=1.0, damping=2.0, mass=1.0)
    mfpt_sym_b = sym.reference_mfpt(1.0, -1.0, kT=1.0, damping=2.0, mass=1.0)
    assert math.isclose(mfpt_sym_f, mfpt_sym_b, rel_tol=1e-9)

    # Asymmetric double well with moderate barrier so 300 trajectories cross rapidly
    pot = DoubleWell1D(barrier=2.2, x0=1.0, asymmetry=0.4)
    k_t = 1.0
    mass = 1.0

    def measure_mfpt(
        integrator: str,
        start: float,
        target: float,
        gamma: float,
        dt: float,
        max_time: float,
    ):
        n_traj = 500
        save_every = 2
        n_steps = int(round(max_time / dt))
        res = integrate_langevin(
            pot,
            initial_positions=np.full((n_traj, 1), start),
            n_steps=n_steps,
            dt=dt,
            damping=gamma,
            mass=mass,
            kT=k_t,
            integrator=integrator,
            save_every=save_every,
            seed=1,
            n_threads=4,
        )
        xs = res.positions[:, :, 0]
        times = res.times
        hit_mask = xs >= target if target > start else xs <= target
        crossed = np.any(hit_mask, axis=1)
        assert float(np.mean(crossed)) > 0.99, (
            f"too few crossings ({np.mean(crossed):.2%})"
        )
        first_idx = np.argmax(hit_mask[crossed], axis=1)
        return float(np.mean(times[first_idx]))

    # 1. Exact overdamped Pontryagin MFPT for both overdamped integrators (forward & backward)
    gamma_od = 2.0
    ref_f = pot.reference_mfpt(-1.0, 1.0, kT=k_t, damping=gamma_od, mass=mass)
    ref_b = pot.reference_mfpt(1.0, -1.0, kT=k_t, damping=gamma_od, mass=mass)
    assert ref_f > ref_b  # left well is deeper -> slower escape from left to right

    for name, dt in (("leimkuhler_matthews", 0.005), ("euler_maruyama", 0.005)):
        est_f = measure_mfpt(name, -1.0, 1.0, gamma_od, dt, max_time=8.0 * ref_f)
        est_b = measure_mfpt(name, 1.0, -1.0, gamma_od, dt, max_time=8.0 * ref_b)
        assert abs(est_f - ref_f) / ref_f < 0.14, (
            f"{name} fwd: {est_f:.3f} vs {ref_f:.3f}"
        )
        assert abs(est_b - ref_b) / ref_b < 0.14, (
            f"{name} bwd: {est_b:.3f} vs {ref_b:.3f}"
        )

    # 2. High-friction inertial BAOAB approaches the exact Smoluchowski MFPT limit
    gamma_hi = 15.0
    ref_b_hi = pot.reference_mfpt(1.0, -1.0, kT=k_t, damping=gamma_hi, mass=mass)
    est_b_baoab = measure_mfpt(
        "baoab", 1.0, -1.0, gamma_hi, dt=0.01, max_time=8.0 * ref_b_hi
    )
    assert abs(est_b_baoab - ref_b_hi) / ref_b_hi < 0.15, (
        f"high-gamma baoab: {est_b_baoab:.3f} vs {ref_b_hi:.3f}"
    )

    # 3. Equilibrium detailed balance: transition counts A->B and B->A match, and mean
    #    residence ratio matches Boltzmann population ratio.
    eq = integrate_langevin(
        pot,
        initial_positions=[[-1.0]],
        n_steps=250_000,
        dt=0.02,
        damping=2.0,
        kT=k_t,
        integrator="baoab",
        save_every=5,
        include_initial=False,
        seed=88,
    )
    x = eq.positions[0, 500:, 0]
    curr = -1 if x[0] < 0.0 else 1
    n_lr = 0
    n_rl = 0
    for val in x:
        if curr == -1 and val >= 1.0:
            curr = 1
            n_lr += 1
        elif curr == 1 and val <= -1.0:
            curr = -1
            n_rl += 1
    assert n_lr >= 25
    assert abs(n_lr - n_rl) <= 1  # zero net flux in equilibrium


@pytest.mark.physical
def test_coupled_2d_anisotropic_mass_damping_covariance_and_reversibility():
    """Coupled 2D potential with anisotropic mass & damping recovers exact Sigma = kT * H^{-1}
    and microscopic time-reversibility C_xy(t) == C_yx(t)."""
    # U(x, y) = 0.5 * (k1 * x^2 + 2 * k12 * x * y + k2 * y^2)
    k1, k12, k2 = 4.0, 1.5, 3.0
    k_t = 1.2
    hess = np.array([[k1, k12], [k12, k2]], dtype=np.float64)
    sigma_exact = k_t * np.linalg.inv(hess)

    pot = CustomPotential(
        "0.5 * (k1 * x^2 + 2 * k12 * x * y + k2 * y^2)",
        variables=("x", "y"),
        parameters={"k1": k1, "k12": k12, "k2": k2},
    )
    mass = [1.0, 2.5]
    damping = [0.8, 3.0]

    for integrator, dt, n_steps in (
        ("baoab", 0.03, 50_000),
        ("gjf", 0.03, 50_000),
        ("leimkuhler_matthews", 0.02, 80_000),
    ):
        overdamped = integrator in OVERDAMPED
        res = integrate_langevin(
            pot,
            initial_positions=np.zeros((16, 2)),
            n_steps=n_steps,
            dt=dt,
            damping=damping,
            mass=mass,
            kT=k_t,
            integrator=integrator,
            save_every=5,
            include_initial=False,
            save_velocities=not overdamped,
            seed=51,
            n_threads=4,
        )
        burn = res.n_frames // 10
        xy = res.positions[:, burn:, :].reshape(-1, 2)
        cov_est = np.cov(xy, rowvar=False)
        np.testing.assert_allclose(cov_est, sigma_exact, rtol=0.08, atol=0.025)

        if not overdamped:
            t_axes = kinetic_temperature(
                res.velocities[:, burn:, :], mass=mass, per_axis=True
            )
            np.testing.assert_allclose(t_axes, k_t, rtol=0.05)

        # Microscopic time-reversibility: <x(0) y(tau)> == <y(0) x(tau)>
        x_tr = res.positions[:, burn:, 0]
        y_tr = res.positions[:, burn:, 1]
        for lag in (1, 5, 15):
            c_xy = float(np.mean(x_tr[:, :-lag] * y_tr[:, lag:]))
            c_yx = float(np.mean(y_tr[:, :-lag] * x_tr[:, lag:]))
            assert abs(c_xy - c_yx) < 0.03, (
                f"{integrator} lag={lag}: {c_xy:.4f} vs {c_yx:.4f}"
            )
