"""Tests for FreeParticle and landscapemt.diagnostics time-series utilities."""

from __future__ import annotations

import math

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.benchlab import FreeParticle, Harmonic, integrate_langevin
from landscapemt.diagnostics import (
    autocorrelation,
    estimate_natural_period,
    kinetic_temperature,
    mean_squared_displacement,
)


@pytest.mark.smoke
def test_free_particle_newtonian_and_viscous_damping():
    pot = FreeParticle(dim=2)
    e, g = pot.energy_and_gradient(np.array([[1.0, -2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(e, np.zeros(2))
    np.testing.assert_array_equal(g, np.zeros((2, 2)))

    # Pure Newtonian ballistic motion (gamma = 0)
    res_nve = integrate_langevin(
        pot,
        initial_positions=[1.0, -0.5],
        initial_velocities=[2.0, -3.0],
        n_steps=100,
        dt=0.05,
        damping=0.0,
        integrator="velocity_verlet",
        save_every=10,
        save_velocities=True,
    )
    t = res_nve.times
    np.testing.assert_allclose(res_nve.positions[0, :, 0], 1.0 + 2.0 * t, atol=1e-12)
    np.testing.assert_allclose(res_nve.positions[0, :, 1], -0.5 - 3.0 * t, atol=1e-12)
    np.testing.assert_allclose(res_nve.velocities[0, :, 0], 2.0, atol=1e-12)

    # Deterministic viscous damping (kT = 0, gamma > 0): v(t) = v0 * exp(-gamma * t)
    gamma = 1.5
    res_damp = integrate_langevin(
        pot,
        initial_positions=[0.0, 0.0],
        initial_velocities=[4.0, -2.0],
        n_steps=200,
        dt=0.01,
        damping=gamma,
        kT=0.0,
        integrator="baoab",
        save_every=5,
        save_velocities=True,
    )
    t_d = res_damp.times
    np.testing.assert_allclose(
        res_damp.velocities[0, :, 0], 4.0 * np.exp(-gamma * t_d), rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        res_damp.velocities[0, :, 1],
        -2.0 * np.exp(-gamma * t_d),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.physical
def test_zero_temperature_classical_mechanics_across_all_inertial_integrators():
    """At kT=0, gamma=0 all inertial integrators reduce to symplectic Verlet;
    at kT=0, gamma>0 they reproduce classical damped oscillation."""
    # 1. Free particle (gamma = 0, kT = 0): exact ballistic trajectory
    fp = FreeParticle(dim=1)
    for name in ("velocity_verlet", "baoab", "aboba", "obabo", "gjf"):
        res = integrate_langevin(
            fp,
            initial_positions=[0.5],
            initial_velocities=[1.5],
            n_steps=200,
            dt=0.02,
            damping=0.0,
            kT=0.0,
            integrator=name,
            save_every=5,
            save_velocities=True,
        )
        t = res.times
        np.testing.assert_allclose(res.positions[0, :, 0], 0.5 + 1.5 * t, atol=1e-12)
        np.testing.assert_allclose(res.velocities[0, :, 0], 1.5, atol=1e-12)

    # 2. Harmonic oscillator (gamma = 0, kT = 0): exact symplectic energy conservation
    k = 4.0  # omega_0 = 2.0
    harm = Harmonic([0.0], [k])
    for name in ("velocity_verlet", "baoab", "aboba", "obabo", "gjf"):
        res = integrate_langevin(
            harm,
            initial_positions=[1.0],
            initial_velocities=[0.0],
            n_steps=2000,
            dt=0.005,
            damping=0.0,
            kT=0.0,
            integrator=name,
            save_every=10,
            save_velocities=True,
            save_energies=True,
        )
        t = res.times
        np.testing.assert_allclose(res.positions[0, :, 0], np.cos(2.0 * t), atol=5e-4)
        e_tot = res.potential_energy[0] + res.kinetic_energy[0]
        assert float(np.max(np.abs(e_tot - e_tot[0]))) < 2e-4

    # 3. Damped harmonic oscillator (gamma = 0.6, kT = 0): exact underdamped solution
    gamma = 0.6
    omega_d = math.sqrt(k - (0.5 * gamma) ** 2)
    for name in ("baoab", "aboba", "obabo", "gjf"):
        res = integrate_langevin(
            harm,
            initial_positions=[1.0],
            initial_velocities=[0.0],
            n_steps=1000,
            dt=0.005,
            damping=gamma,
            kT=0.0,
            integrator=name,
            save_every=10,
            save_velocities=True,
        )
        t = res.times
        x_exact = np.exp(-0.5 * gamma * t) * (
            np.cos(omega_d * t) + (0.5 * gamma / omega_d) * np.sin(omega_d * t)
        )
        np.testing.assert_allclose(res.positions[0, :, 0], x_exact, atol=2e-3)


@pytest.mark.physical
def test_free_particle_3d_inertial_msd_vacf_and_kinetic_temperature():
    pot = FreeParticle(dim=3)
    k_t = 1.2
    mass = 1.5
    gamma = 2.0
    dt = 0.01
    save_every = 2

    x0 = np.zeros((16, 3))
    res = integrate_langevin(
        pot,
        x0,
        n_steps=10_000,
        dt=dt,
        damping=gamma,
        mass=mass,
        kT=k_t,
        integrator="baoab",
        save_every=save_every,
        save_velocities=True,
        seed=2026,
        n_threads=4,
    )

    # 1. Per-axis and scalar kinetic temperature matches kT
    t_kin_axes = kinetic_temperature(res.velocities, mass=mass, per_axis=True)
    t_kin = kinetic_temperature(res.velocities, mass=mass, per_axis=False)
    assert t_kin_axes.shape == (3,)
    np.testing.assert_allclose(t_kin_axes, k_t, rtol=0.04)
    assert abs(t_kin - k_t) / k_t < 0.03

    # 2. Velocity autocorrelation matches (kT / m) * exp(-gamma * t)
    max_lag = 120
    lags_t = res.times[: max_lag + 1]
    vacf = autocorrelation(res.velocities, max_lag=max_lag)
    ref_vacf = pot.reference_velocity_autocorrelation(
        lags_t, kT=k_t, damping=gamma, mass=mass
    )
    assert float(np.max(np.abs(vacf - ref_vacf))) < 0.05

    # 3. Inertial MSD matches exact ballistic-to-diffusive analytical formula
    msd = mean_squared_displacement(res.positions, max_lag=max_lag)
    ref_msd = pot.reference_msd(
        lags_t, kT=k_t, damping=gamma, mass=mass, regime="inertial"
    )
    # Check relative agreement in the diffusive crossover (t >= 0.2)
    mask = lags_t >= 0.2
    assert float(np.max(np.abs(msd[mask] - ref_msd[mask]) / ref_msd[mask])) < 0.06


@pytest.mark.physical
def test_free_particle_overdamped_einstein_diffusion():
    pot = FreeParticle(dim=1)
    k_t = 1.0
    mass = 1.0
    gamma = 2.5  # D = kT / (m * gamma) = 0.4
    res = integrate_langevin(
        pot,
        np.zeros((16, 1)),
        n_steps=8_000,
        dt=0.02,
        damping=gamma,
        mass=mass,
        kT=k_t,
        integrator="leimkuhler_matthews",
        save_every=2,
        seed=17,
        n_threads=4,
    )
    max_lag = 80
    lags_t = res.times[: max_lag + 1]
    msd = mean_squared_displacement(res.positions, max_lag=max_lag)
    ref_msd = pot.reference_msd(
        lags_t, kT=k_t, damping=gamma, mass=mass, regime="overdamped"
    )
    mask = lags_t >= 0.2
    assert float(np.max(np.abs(msd[mask] - ref_msd[mask]) / ref_msd[mask])) < 0.07


@pytest.mark.smoke
def test_diagnostics_fft_matches_direct_definition_and_physical_units():
    # Exact numerical identity between O(N log N) FFT and brute-force O(N^2) formulas.
    rng = np.random.default_rng(5)
    pos = np.cumsum(rng.normal(0.0, 0.3, size=(3, 40, 2)), axis=1)
    max_lag = 15

    msd_fft = mean_squared_displacement(pos, max_lag=max_lag)
    msd_direct = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        diffs = pos[:, lag:, :] - pos[:, :-lag, :]
        msd_direct[lag] = float(np.mean(np.sum(diffs**2, axis=-1)))
    np.testing.assert_allclose(msd_fft, msd_direct, rtol=1e-12, atol=1e-12)

    acf_fft = autocorrelation(pos, max_lag=max_lag, subtract_mean=True, normalize=True)
    centered = pos - np.mean(pos, axis=(0, 1), keepdims=True)
    acf_direct = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        prod = centered[:, : 40 - lag, :] * centered[:, lag:, :]
        acf_direct[lag] = float(np.mean(prod))
    acf_direct /= acf_direct[0]
    np.testing.assert_allclose(acf_fft, acf_direct, rtol=1e-12, atol=1e-12)

    # Physical unit boundary checks
    t0_reduced = estimate_natural_period(4.0, mass=1.0)
    assert math.isclose(t0_reduced, math.pi, rel_tol=1e-12)

    t0_phys = estimate_natural_period(
        puw.quantity(100.0, "kJ/(mol*nm**2)"),
        mass=puw.quantity(12.0, "dalton"),
    )
    assert puw.is_quantity(t0_phys)
    expected_ps = 2.0 * math.pi * math.sqrt(12.0 / 100.0)
    assert math.isclose(
        float(puw.get_value(t0_phys, to_unit="ps")), expected_ps, rel_tol=1e-12
    )

    with pytest.raises(lmt.UnitContractError):
        estimate_natural_period(puw.quantity(100.0, "kJ/(mol*nm**2)"), mass=12.0)

    # Physical kinetic temperature & MSD units
    pot = FreeParticle(dim=1)
    res_phys = integrate_langevin(
        pot,
        initial_positions=puw.quantity([[0.0], [0.0], [0.0], [0.0]], "nm"),
        n_steps=20_000,
        dt=puw.quantity(0.005, "ps"),
        damping=puw.quantity(1.0, "1/ps"),
        mass=puw.quantity(12.0, "dalton"),
        temperature=puw.quantity(300.0, "K"),
        integrator="baoab",
        save_every=10,
        save_velocities=True,
        seed=3,
        n_threads=2,
    )
    t_kin_q = kinetic_temperature(res_phys.velocities, puw.quantity(12.0, "dalton"))
    assert puw.is_quantity(t_kin_q)
    assert abs(float(puw.get_value(t_kin_q, to_unit="K")) - 300.0) < 30.0

    msd_q = mean_squared_displacement(res_phys.positions, max_lag=20)
    assert puw.is_quantity(msd_q)
    assert puw.get_value(msd_q, to_unit="nm**2").shape == (21,)
