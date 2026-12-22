"""Tests for LandscapeMT's Rust-backed Langevin benchlab module."""

from __future__ import annotations

import math

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.benchlab import (
    SUPPORTED_INTEGRATORS,
    CustomPotential,
    DoubleWell1D,
    DoubleWell2D,
    GaussianMix,
    Harmonic,
    HierarchicalFunnel2D,
    MullerBrown2D,
    PeriodicCosine1D,
    Polynomial1D,
    Tabulated1D,
    Tabulated2D,
    integrate_langevin,
)


@pytest.mark.smoke
def test_supported_integrators_smoke():
    expected = {
        "baoab",
        "aboba",
        "obabo",
        "gjf",
        "velocity_verlet",
        "euler_maruyama",
        "leimkuhler_matthews",
    }
    assert set(SUPPORTED_INTEGRATORS) == expected

    pot = Harmonic(centers=[0.0], stiffness=[1.0])
    for name in SUPPORTED_INTEGRATORS:
        damping = 0.0 if name == "velocity_verlet" else 1.5
        res = integrate_langevin(
            pot,
            initial_positions=[0.25],
            n_steps=20,
            dt=0.01,
            damping=damping,
            kT=1.0,
            integrator=name,
            save_every=2,
            save_velocities=True,
            save_energies=True,
            seed=7,
        )
        assert res.n_trajectories == 1
        assert res.n_frames == 11
        assert res.dim == 1
        assert res.positions.shape == (1, 11, 1)
        assert res.times.shape == (11,)
        assert np.isclose(res.times[-1], 0.20)
        assert res.potential_energy is not None
        assert res.metadata["integrator"] == name
        assert res.metadata["unit_system"] == "reduced"
        if name in ("euler_maruyama", "leimkuhler_matthews"):
            assert res.velocities is None
            assert res.kinetic_energy is None
        else:
            assert res.velocities is not None
            assert res.kinetic_energy is not None


@pytest.mark.smoke
def test_validation_and_error_handling():
    pot = DoubleWell1D(barrier=3.0, x0=1.0)

    with pytest.raises(ValueError, match="velocity_verlet requires damping == 0"):
        integrate_langevin(
            pot,
            [0.0],
            n_steps=10,
            dt=0.01,
            damping=1.0,
            kT=1.0,
            integrator="velocity_verlet",
        )

    with pytest.raises(ValueError, match="overdamped integrators require damping > 0"):
        integrate_langevin(
            pot,
            [0.0],
            n_steps=10,
            dt=0.01,
            damping=0.0,
            kT=1.0,
            integrator="euler_maruyama",
        )

    with pytest.raises(ValueError, match="initial_velocities cannot be supplied"):
        integrate_langevin(
            pot,
            [0.0],
            initial_velocities=[1.0],
            n_steps=10,
            dt=0.01,
            damping=2.0,
            kT=1.0,
            integrator="leimkuhler_matthews",
        )

    # Exploding step size on quartic wall should raise cleanly instead of silent NaNs.
    with pytest.raises(ValueError, match="numerical divergence"):
        integrate_langevin(
            pot,
            [5.0],
            n_steps=200,
            dt=10.0,
            damping=0.1,
            kT=1.0,
            integrator="baoab",
        )


@pytest.mark.smoke
def test_parallel_reproducibility_bit_for_bit():
    pot = MullerBrown2D(scale=0.05)
    x0 = np.array([[-0.5, 1.4], [0.6, 0.0], [-0.1, 0.5], [0.2, 0.3]])

    serial = integrate_langevin(
        pot,
        x0,
        n_steps=400,
        dt=0.005,
        damping=[1.0, 2.5],
        mass=[1.0, 1.5],
        kT=1.0,
        integrator="baoab",
        save_every=4,
        save_velocities=True,
        save_energies=True,
        seed=2026,
        n_threads=1,
    )
    parallel = integrate_langevin(
        pot,
        x0,
        n_steps=400,
        dt=0.005,
        damping=[1.0, 2.5],
        mass=[1.0, 1.5],
        kT=1.0,
        integrator="baoab",
        save_every=4,
        save_velocities=True,
        save_energies=True,
        seed=2026,
        n_threads=4,
    )
    np.testing.assert_array_equal(serial.positions, parallel.positions)
    np.testing.assert_array_equal(serial.velocities, parallel.velocities)
    np.testing.assert_array_equal(serial.potential_energy, parallel.potential_energy)
    np.testing.assert_array_equal(serial.kinetic_energy, parallel.kinetic_energy)


def test_potentials_analytical_gradients_match_finite_differences():
    cases = [
        (Harmonic([0.2, -0.5], [2.0, 3.5]), np.array([0.7, -0.1])),
        (
            DoubleWell1D(barrier=3.5, x0=1.2, asymmetry=0.6, center=-0.2),
            np.array([0.55]),
        ),
        (Polynomial1D([0.3, -1.0, 2.0, -0.4, 0.5], center=0.1), np.array([0.9])),
        (PeriodicCosine1D([1.4, 0.5], [1.0, 3.0], [0.2, -0.4]), np.array([1.1])),
        (MullerBrown2D(scale=0.05), np.array([-0.4, 0.8])),
        (
            DoubleWell2D(
                barrier_x=3.0,
                x0=1.1,
                asymmetry_x=0.4,
                k_y=6.0,
                coupling=0.3,
                rotation=0.5,
            ),
            np.array([0.4, -0.3]),
        ),
        (
            GaussianMix(
                weights=[-3.0, -2.0, 1.0],
                centers=[[-1.0, 0.8], [1.0, -0.7], [0.0, 0.0]],
                widths=[[0.6, 0.7], [0.8, 0.5], [1.0, 1.0]],
                periods=[(-math.pi, math.pi), (-math.pi, math.pi)],
            ),
            np.array([0.3, -0.4]),
        ),
        (
            DoubleWell1D(barrier=4.0, x0=1.0, asymmetry=0.5) + Harmonic([0.2], [6.0]),
            np.array([-0.45]),
        ),
    ]
    eps = 1e-6
    for pot, point in cases:
        grad = pot.gradient(point)
        fd = np.zeros_like(grad)
        for d in range(pot.dim):
            xp = point.copy()
            xm = point.copy()
            xp[d] += eps
            xm[d] -= eps
            fd[d] = (pot.energy(xp) - pot.energy(xm)) / (2.0 * eps)
        np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.physical
def test_velocity_verlet_energy_conservation_2d():
    pot = Harmonic(centers=[0.0, 0.0], stiffness=[2.0, 5.0])
    res = integrate_langevin(
        pot,
        initial_positions=[1.2, -0.7],
        initial_velocities=[0.3, 0.8],
        n_steps=4000,
        dt=0.005,
        damping=0.0,
        mass=[1.0, 2.0],
        integrator="velocity_verlet",
        save_every=10,
        save_energies=True,
        seed=1,
    )
    total_e = res.potential_energy[0] + res.kinetic_energy[0]
    assert np.max(np.abs(total_e - total_e[0])) < 1e-4


@pytest.mark.physical
@pytest.mark.parametrize(
    ("integrator", "damping", "dt", "n_steps"),
    [
        ("baoab", 1.0, 0.05, 60_000),
        ("aboba", 1.0, 0.05, 60_000),
        ("obabo", 1.0, 0.05, 60_000),
        ("gjf", 1.0, 0.05, 60_000),
        ("euler_maruyama", 5.0, 0.02, 100_000),
        ("leimkuhler_matthews", 5.0, 0.05, 100_000),
    ],
)
def test_harmonic_equilibrium_across_integrators(integrator, damping, dt, n_steps):
    k = 2.0
    k_t = 1.4
    mass = 1.3
    pot = Harmonic(centers=[0.0], stiffness=[k])
    x0 = np.array([[-0.5], [0.0], [0.5], [0.2]])
    res = integrate_langevin(
        pot,
        x0,
        n_steps=n_steps,
        dt=dt,
        damping=damping,
        mass=mass,
        kT=k_t,
        integrator=integrator,
        save_every=5,
        include_initial=False,
        save_velocities=True,
        seed=42,
        n_threads=2,
    )
    burn = res.n_frames // 10
    xs = res.positions[:, burn:, 0].ravel()
    assert abs(float(np.mean(xs))) < 0.05
    expected_var = k_t / k
    assert abs(float(np.var(xs)) - expected_var) / expected_var < 0.06

    if res.velocities is not None:
        vs = res.velocities[:, burn:, 0].ravel()
        mean_ke = 0.5 * mass * float(np.mean(vs**2))
        assert abs(mean_ke - 0.5 * k_t) / (0.5 * k_t) < 0.05


@pytest.mark.physical
def test_damping_regimes_change_autocorrelation_while_preserving_equilibrium():
    """Low damping oscillates (negative ACF lobe); high damping decays monotonically."""
    k = 4.0  # omega_0 = 2.0, critical damping = 2*omega_0 = 4.0
    k_t = 1.0
    pot = Harmonic(centers=[0.0], stiffness=[k])
    x0 = np.zeros((8, 1))

    under = integrate_langevin(
        pot,
        x0,
        n_steps=40_000,
        dt=0.02,
        damping=0.4,
        kT=k_t,
        integrator="baoab",
        save_every=2,
        include_initial=False,
        seed=10,
        n_threads=2,
    )
    over = integrate_langevin(
        pot,
        x0,
        n_steps=40_000,
        dt=0.02,
        damping=12.0,
        kT=k_t,
        integrator="baoab",
        save_every=2,
        include_initial=False,
        seed=10,
        n_threads=2,
    )

    def normalized_acf(x_2d: np.ndarray, max_lag: int) -> np.ndarray:
        x_centered = x_2d - np.mean(x_2d)
        var = float(np.mean(x_centered**2))
        return np.array(
            [
                float(np.mean(x_centered[:, :-lag] * x_centered[:, lag:])) / var
                if lag > 0
                else 1.0
                for lag in range(max_lag)
            ]
        )

    under_x = under.positions[:, 1000:, 0]
    over_x = over.positions[:, 1000:, 0]

    # Both regimes share the exact same equilibrium variance kT / k = 0.25.
    assert abs(float(np.var(under_x)) - 0.25) < 0.025
    assert abs(float(np.var(over_x)) - 0.25) < 0.025

    acf_under = normalized_acf(
        under_x, max_lag=60
    )  # up to t = 2.4 (> pi/omega_0 ~ 1.57)
    acf_over = normalized_acf(over_x, max_lag=60)

    # Underdamped ACF crosses clearly below zero near half-period pi / omega_d.
    assert float(np.min(acf_under)) < -0.5
    # Overdamped ACF stays positive across the same window.
    assert float(np.min(acf_over)) > 0.0


@pytest.mark.physical
def test_asymmetric_double_well_populations_and_overdamped_accuracy():
    """Phase 1 baseline: recover unequal basin populations against exact quadrature."""
    pot = DoubleWell1D(barrier=3.0, x0=1.0, asymmetry=0.6)
    k_t = 1.0
    ref_pops = pot.reference_basin_populations(
        {"left": (-np.inf, 0.0), "right": (0.0, np.inf)},
        kT=k_t,
    )
    assert ref_pops["left"] > 0.70
    assert math.isclose(ref_pops["left"] + ref_pops["right"], 1.0, rel_tol=1e-6)

    x0 = np.array([[-1.0], [1.0], [-1.0], [1.0], [-0.5], [0.5], [-1.0], [1.0]])
    for integrator, damping, dt in [
        ("baoab", 1.5, 0.04),
        ("leimkuhler_matthews", 2.0, 0.02),
    ]:
        res = integrate_langevin(
            pot,
            x0,
            n_steps=80_000,
            dt=dt,
            damping=damping,
            kT=k_t,
            integrator=integrator,
            save_every=10,
            include_initial=False,
            seed=77,
            n_threads=4,
        )
        xs = res.positions[:, 400:, 0].ravel()
        p_left = float(np.mean(xs < 0.0))
        assert abs(p_left - ref_pops["left"]) < 0.03, (
            f"{integrator}: p_left={p_left:.4f}, ref={ref_pops['left']:.4f}"
        )


@pytest.mark.physical
def test_leimkuhler_matthews_beats_euler_maruyama_at_large_dt():
    """On a harmonic well, LM is exact for variance while EM has O(dt) inflation."""
    k = 2.0
    k_t = 1.0
    gamma = 1.0
    dt = 0.25  # lambda = k*dt/(m*gamma) = 0.5 -> EM theory gives var = (kT/k)/(1 - 0.25) = 0.667
    pot = Harmonic(centers=[0.0], stiffness=[k])
    x0 = np.zeros((8, 1))

    em = integrate_langevin(
        pot,
        x0,
        n_steps=40_000,
        dt=dt,
        damping=gamma,
        kT=k_t,
        integrator="euler_maruyama",
        save_every=4,
        include_initial=False,
        seed=5,
        n_threads=2,
    )
    lm = integrate_langevin(
        pot,
        x0,
        n_steps=40_000,
        dt=dt,
        damping=gamma,
        kT=k_t,
        integrator="leimkuhler_matthews",
        save_every=4,
        include_initial=False,
        seed=5,
        n_threads=2,
    )
    var_em = float(np.var(em.positions[:, 500:, 0]))
    var_lm = float(np.var(lm.positions[:, 500:, 0]))
    exact = k_t / k  # 0.5
    assert abs(var_lm - exact) < 0.025
    assert abs(var_em - exact) > 0.12  # theoretical EM bias is +0.167


@pytest.mark.physical
def test_periodic_cosine_wrapping_and_density():
    pot = PeriodicCosine1D(
        amplitudes=[1.2, 0.5],
        multiplicities=[1.0, 2.0],
        phases=[0.0, 0.4],
        period=(-math.pi, math.pi),
    )
    k_t = 1.0
    x0 = np.array([[0.0], [1.5], [-1.5], [2.5]])
    wrapped = integrate_langevin(
        pot,
        x0,
        n_steps=40_000,
        dt=0.05,
        damping=1.5,
        kT=k_t,
        integrator="baoab",
        save_every=5,
        include_initial=False,
        wrap_output=True,
        seed=33,
        n_threads=2,
    )
    xs = wrapped.positions[:, 400:, 0].ravel()
    assert float(np.min(xs)) >= -math.pi
    assert float(np.max(xs)) < math.pi

    ref_pops = pot.reference_basin_populations(
        {"neg": (-math.pi, 0.0), "pos": (0.0, math.pi)},
        kT=k_t,
    )
    assert abs(float(np.mean(xs < 0.0)) - ref_pops["neg"]) < 0.03

    unwrapped = integrate_langevin(
        pot,
        [[0.0]],
        n_steps=20_000,
        dt=0.05,
        damping=1.0,
        kT=2.0,
        integrator="baoab",
        save_every=10,
        wrap_output=False,
        seed=33,
    )
    assert float(np.max(np.abs(unwrapped.positions))) > math.pi


@pytest.mark.physical
def test_umbrella_composition_shifts_sampling():
    base = DoubleWell1D(barrier=6.0, x0=1.0, asymmetry=0.0)
    umbrella = base + Harmonic(centers=[0.0], stiffness=[40.0])
    res = integrate_langevin(
        umbrella,
        initial_positions=[[0.0], [0.1], [-0.1], [0.05]],
        n_steps=10_000,
        dt=0.02,
        damping=2.0,
        kT=1.0,
        integrator="baoab",
        save_every=5,
        include_initial=False,
        seed=11,
        n_threads=2,
    )
    xs = res.positions[:, 200:, 0].ravel()
    assert abs(float(np.mean(xs))) < 0.05
    assert float(np.std(xs)) < 0.25


@pytest.mark.physical
def test_physical_units_boundary_under_non_default_pyunitwizard_policy():
    """Verify explicit PyUnitWizard unit conversion and rejection of bare numbers."""
    # Harmonic potential defined in consistent MD internal units (kJ / (mol * nm^2)).
    k_md = 100.0
    pot = Harmonic(centers=[0.0], stiffness=[k_md])

    # Mixing bare numbers with physical quantities must fail explicitly.
    with pytest.raises(TypeError, match="unit-bearing quantity"):
        integrate_langevin(
            pot,
            initial_positions=puw.quantity([0.0], "nm"),
            n_steps=10,
            dt=0.002,  # bare float -> must be rejected
            damping=puw.quantity(1.0, "1/ps"),
            mass=puw.quantity(12.0, "dalton"),
            temperature=puw.quantity(300.0, "K"),
        )

    # Test under a non-default application policy (angstrom, fs, kcal/mol).
    prev_standards = puw.configure.get_standard_units()
    try:
        puw.configure.set_standard_units(
            ["angstrom", "fs", "K", "kcal/mol", "dalton"],
            provenance="test_non_default_policy",
        )
        res = integrate_langevin(
            pot,
            initial_positions=puw.quantity([[0.0], [0.5], [-0.5], [0.2]], "angstrom"),
            n_steps=30_000,
            dt=puw.quantity(5.0, "fs"),
            damping=puw.quantity(1.0, "1/ps"),
            mass=puw.quantity(12.0, "dalton"),
            temperature=puw.quantity(300.0, "K"),
            integrator="baoab",
            save_every=5,
            include_initial=False,
            save_velocities=True,
            save_energies=True,
            seed=19,
            n_threads=2,
        )
        assert res.metadata["unit_system"] == "physical"
        assert puw.is_quantity(res.positions)
        assert puw.is_quantity(res.times)
        assert puw.is_quantity(res.velocities)
        assert puw.is_quantity(res.potential_energy)
        assert puw.is_quantity(res.kinetic_energy)

        xs_nm = puw.get_value(res.positions, to_unit="nm")[:, 400:, 0].ravel()
        rt_kj_mol = 8.31446261815324e-3 * 300.0
        expected_var_nm2 = rt_kj_mol / k_md
        assert abs(float(np.var(xs_nm)) - expected_var_nm2) / expected_var_nm2 < 0.08
    finally:
        if prev_standards:
            puw.configure.set_standard_units(
                list(prev_standards.keys()), provenance="test_restore"
            )


def test_package_exposes_version_and_benchlab():
    assert isinstance(lmt.__version__, str)
    assert hasattr(lmt, "benchlab")


@pytest.mark.physical
def test_custom_potential_expression_ad_and_sampling():
    # Exact equivalence with DoubleWell1D
    native = DoubleWell1D(barrier=3.0, x0=1.2, asymmetry=0.6, center=-0.2)
    expr = CustomPotential(
        "h * (((x - c) / x0)^2 - 1)^2 + a * ((x - c) / x0)",
        variables=("x",),
        parameters={"h": 3.0, "x0": 1.2, "a": 0.6, "c": -0.2},
    )
    pts = np.linspace(-2.0, 2.0, 50)
    e_nat, g_nat = native.energy_and_gradient(pts)
    e_exp, g_exp = expr.energy_and_gradient(pts)
    np.testing.assert_allclose(e_exp, e_nat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_exp, g_nat, rtol=1e-12, atol=1e-12)

    # Equilibrium sampling matches exact quadrature basin populations
    ref_pops = expr.reference_basin_populations(
        {"left": (-np.inf, -0.2), "right": (-0.2, np.inf)}, kT=1.0
    )
    x0 = np.array([[-1.2], [1.0], [-1.0], [0.8]])
    res = integrate_langevin(
        expr,
        x0,
        n_steps=60_000,
        dt=0.04,
        damping=1.5,
        kT=1.0,
        integrator="baoab",
        save_every=10,
        include_initial=False,
        seed=55,
        n_threads=2,
    )
    p_left = float(np.mean(res.positions[:, 300:, 0] < -0.2))
    assert abs(p_left - ref_pops["left"]) < 0.035

    # 2D nonlinear custom expression + umbrella composition + finite-difference gradient check
    pot2d = CustomPotential(
        "h*(x**2 - 1)^2 + 0.5*sin(3*x*y) + 2*y^2 + tanh(y)",
        variables=("x", "y"),
        parameters={"h": 2.5},
    ) + Harmonic([0.1, -0.2], [1.5, 1.0])
    p = np.array([0.45, -0.35])
    grad = pot2d.gradient(p)
    eps = 1e-6
    for d in range(2):
        xp, xm = p.copy(), p.copy()
        xp[d] += eps
        xm[d] -= eps
        fd = (pot2d.energy(xp) - pot2d.energy(xm)) / (2.0 * eps)
        assert abs(grad[d] - fd) < 1e-6

    # 3D custom potential works natively
    pot3d = CustomPotential("0.5*(x^2 + 2*y^2 + 3*z^2)", variables=("x", "y", "z"))
    res3d = integrate_langevin(
        pot3d,
        initial_positions=[0.1, -0.2, 0.3],
        n_steps=100,
        dt=0.01,
        damping=1.0,
        kT=1.0,
        integrator="baoab",
        seed=1,
    )
    assert res3d.positions.shape == (1, 101, 3)

    # Eager validation of invalid syntax or undeclared variable
    with pytest.raises(ValueError, match="unknown identifier"):
        CustomPotential("x^2 + unknown_var", variables=("x",))


@pytest.mark.physical
def test_tabulated_1d_spline_nonperiodic_and_periodic():
    # Non-periodic asymmetric double well sampled on a 1D grid
    native = DoubleWell1D(barrier=3.0, x0=1.0, asymmetry=0.6)
    tab = Tabulated1D.from_callable(
        lambda x: native.energy(x),
        bounds=(-2.5, 2.5),
        n_points=201,
        periodic=False,
        out_of_bounds="linear",
    )
    pts = np.linspace(-2.0, 2.0, 41)
    np.testing.assert_allclose(
        tab.energy(pts), native.energy(pts), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        tab.gradient(pts), native.gradient(pts), rtol=1e-3, atol=1e-3
    )

    # Velocity Verlet conserves energy on the C^2 cubic spline
    vv = integrate_langevin(
        tab,
        initial_positions=[0.8],
        initial_velocities=[0.6],
        n_steps=2000,
        dt=0.005,
        damping=0.0,
        integrator="velocity_verlet",
        save_every=10,
        save_energies=True,
        seed=1,
    )
    e_tot = vv.potential_energy[0] + vv.kinetic_energy[0]
    assert np.max(np.abs(e_tot - e_tot[0])) < 1e-4

    # Equilibrium sampling matches exact quadrature
    ref_pops = native.reference_basin_populations(
        {"left": (-np.inf, 0.0), "right": (0.0, np.inf)}, kT=1.0
    )
    res = integrate_langevin(
        tab,
        initial_positions=[[-1.0], [1.0], [-0.8], [0.8]],
        n_steps=60_000,
        dt=0.04,
        damping=1.5,
        kT=1.0,
        integrator="baoab",
        save_every=10,
        include_initial=False,
        seed=21,
        n_threads=2,
    )
    p_left = float(np.mean(res.positions[:, 300:, 0] < 0.0))
    assert abs(p_left - ref_pops["left"]) < 0.035

    # Out-of-bounds error mode raises cleanly
    strict = Tabulated1D.from_callable(
        lambda x: 0.5 * x**2, bounds=(-1.0, 1.0), n_points=21, out_of_bounds="error"
    )
    with pytest.raises(ValueError, match="non-finite"):
        integrate_langevin(
            strict, [1.5], n_steps=10, dt=0.01, damping=1.0, kT=1.0, integrator="baoab"
        )

    # Periodic 1D spline with duplicate endpoint accepted and C^2 across the seam
    grid_closed = np.linspace(-math.pi, math.pi, 65, endpoint=True)
    vals_closed = 1.2 * (1.0 - np.cos(grid_closed)) + 0.4 * (
        1.0 - np.cos(2.0 * grid_closed - 0.5)
    )
    tab_per = Tabulated1D(
        grid_closed, vals_closed, periodic=True, period=(-math.pi, math.pi)
    )
    exact_per = PeriodicCosine1D([1.2, 0.4], [1.0, 2.0], [0.0, 0.5])
    test_angles = np.array([-math.pi, -1.7, 0.2, math.pi - 0.01, math.pi + 0.3])
    np.testing.assert_allclose(
        tab_per.energy(test_angles), exact_per.energy(test_angles), atol=1e-4
    )
    np.testing.assert_allclose(
        tab_per.gradient(test_angles), exact_per.gradient(test_angles), atol=2e-3
    )


@pytest.mark.physical
def test_tabulated_2d_bicubic_spline_mixed_periodicity_and_sampling():
    # x is periodic in [-pi, pi), y is non-periodic in [-2.5, 2.5]
    def surface(x, y):
        return 1.5 * (1.0 - np.cos(x)) + 0.5 * np.sin(x) * y + 1.2 * y**2

    tab2d = Tabulated2D.from_callable(
        surface,
        x_bounds=(-math.pi, math.pi),
        y_bounds=(-2.5, 2.5),
        shape=(48, 41),
        periodic=(True, False),
        out_of_bounds="linear",
    )
    assert tab2d.periods == ((-math.pi, math.pi), None)

    # Check exact spline gradient against finite differences inside and outside y bounds
    eps = 1e-6
    for p in (
        np.array([0.7, -0.4]),
        np.array([-math.pi + 0.02, 0.5]),
        np.array([0.3, 2.8]),
    ):
        g = tab2d.gradient(p)
        for d in range(2):
            xp, xm = p.copy(), p.copy()
            xp[d] += eps
            xm[d] -= eps
            fd = (tab2d.energy(xp) - tab2d.energy(xm)) / (2.0 * eps)
            assert abs(g[d] - fd) < 1e-6

    # Run Langevin sampling on the bicubic spline
    res = integrate_langevin(
        tab2d,
        initial_positions=[[0.0, 0.0], [1.5, -0.5]],
        n_steps=5000,
        dt=0.02,
        damping=1.5,
        kT=1.0,
        integrator="baoab",
        save_every=5,
        wrap_output=True,
        seed=9,
        n_threads=2,
    )
    xs = res.positions[:, :, 0]
    assert float(np.min(xs)) >= -math.pi
    assert float(np.max(xs)) < math.pi
    assert np.all(np.isfinite(res.positions))


@pytest.mark.physical
def test_hierarchical_funnel_2d_native_matches_custom_potential():
    """Verify native HierarchicalFunnel2D against CustomPotential AD and finite differences."""
    native = HierarchicalFunnel2D()
    custom = CustomPotential(
        "0.5 * (x^2 + y^2) - (a0 + a1 * sin(b1 * x) + a2 * sin(b2 * x) + a3 * sin(b3 * y)) * exp(-0.5 * (x^2 + y^2)^2)",
        variables=("x", "y"),
        parameters={
            "a0": 4.0,
            "a1": 1.6,
            "a2": 0.8,
            "a3": 1.2,
            "b1": 6.0,
            "b2": 15.0,
            "b3": 6.0,
        },
    )
    rng = np.random.default_rng(2009)
    pts = rng.uniform(-1.5, 1.5, size=(128, 2))
    u_nat, g_nat = native.energy_and_gradient(pts)
    u_cus, g_cus = custom.energy_and_gradient(pts)
    np.testing.assert_allclose(u_nat, u_cus, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_nat, g_cus, rtol=1e-12, atol=1e-12)

    # Finite-difference spot check
    p = np.array([0.23, -0.41])
    g = native.gradient(p)
    eps = 1e-6
    for d in range(2):
        xp, xm = p.copy(), p.copy()
        xp[d] += eps
        xm[d] -= eps
        fd = (native.energy(xp) - native.energy(xm)) / (2.0 * eps)
        assert abs(g[d] - fd) < 1e-6

    # Identical overdamped Langevin trajectories from identical seed
    r_nat = integrate_langevin(
        native,
        initial_positions=[[0.14, 0.25], [-0.72, 0.21]],
        n_steps=1000,
        dt=0.003,
        damping=10.0,
        kT=0.9,
        integrator="leimkuhler_matthews",
        save_every=20,
        seed=42,
        n_threads=2,
    )
    r_cus = integrate_langevin(
        custom,
        initial_positions=[[0.14, 0.25], [-0.72, 0.21]],
        n_steps=1000,
        dt=0.003,
        damping=10.0,
        kT=0.9,
        integrator="leimkuhler_matthews",
        save_every=20,
        seed=42,
        n_threads=2,
    )
    np.testing.assert_allclose(r_nat.positions, r_cus.positions, rtol=1e-10, atol=1e-10)
    assert native.to_metadata()["type"] == "HierarchicalFunnel2D"
