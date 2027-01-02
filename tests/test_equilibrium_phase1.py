"""Phase 1 equilibrium analysis tests (synthetic benchlab + MolSysMT peptide)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.benchlab import DoubleWell1D, Harmonic, integrate_langevin
from landscapemt.equilibrium import (
    basin_populations,
    extract_backbone_dihedrals,
    free_energy_profile,
)


@pytest.mark.physical
def test_phase1_asymmetric_double_well_profile_and_basins():
    """Phase 1 acceptance: recover asymmetric double-well profile & basin populations."""
    pot = DoubleWell1D(barrier=3.0, x0=1.0, asymmetry=0.6)
    k_t = 1.0
    x0 = np.array([[-1.0], [1.0], [-0.8], [0.8], [-1.1], [1.1], [-0.5], [0.5]])
    sim = integrate_langevin(
        pot,
        x0,
        n_steps=80_000,
        dt=0.04,
        damping=1.5,
        kT=k_t,
        integrator="baoab",
        save_every=10,
        include_initial=False,
        seed=101,
        n_threads=4,
    )
    # Discard burn-in (first 400 saved frames per trajectory)
    samples = sim.positions[:, 400:, :]

    # 1. Free-energy profile & density vs exact quadrature
    prof = free_energy_profile(
        samples,
        bins=36,
        range=(-2.0, 2.0),
        kT=k_t,
        min_count=20,
        uncertainty="trajectory",
    )
    assert prof.metadata["uncertainty_method"] == "trajectory"
    assert prof.metadata["n_resamples"] == 8
    assert prof.density_std is not None
    assert prof.free_energy_std is not None

    ref_bin_density = pot.reference_bin_densities(prof.bin_edges, kT=k_t)
    ref_bin_fe = -k_t * np.log(ref_bin_density)

    # Compare well-sampled core region (|x| <= 1.45) against exact integrated bin masses
    core = (~prof.undersampled) & (np.abs(prof.bin_centers) <= 1.45)
    assert np.sum(core) >= 20
    # Shift estimated FE to match reference minimum over the core
    fe_est_core = prof.free_energy[core] - np.min(prof.free_energy[core])
    fe_ref_core = ref_bin_fe[core] - np.min(ref_bin_fe[core])
    assert float(np.max(np.abs(fe_est_core - fe_ref_core))) < 0.25
    assert float(np.max(np.abs(prof.density[core] - ref_bin_density[core]))) < 0.06

    # 2. Explicit basin populations & source-structure traceability
    basins = {"left": (-np.inf, 0.0), "right": (0.0, np.inf)}
    ref_pops = pot.reference_basin_populations(basins, kT=k_t)
    res_basins = basin_populations(samples, basins, kT=k_t, uncertainty="trajectory")

    assert abs(res_basins.populations["left"] - ref_pops["left"]) < 0.03
    assert abs(res_basins.populations["right"] - ref_pops["right"]) < 0.03
    assert res_basins.unassigned_fraction == 0.0
    assert res_basins.population_std is not None
    assert res_basins.population_std["left"] > 0.0

    expected_df_right = -k_t * math.log(ref_pops["right"] / ref_pops["left"])
    assert abs(res_basins.free_energy["right"] - expected_df_right) < 0.15

    # Verify source_indices traceability back to exact (traj_idx, frame_idx)
    left_src = res_basins.source_indices["left"]
    assert left_src.shape == (res_basins.counts["left"], 2)
    sample_check = samples[left_src[:20, 0], left_src[:20, 1], 0]
    assert np.all(sample_check < 0.0)


@pytest.mark.physical
def test_weighted_reweighting_and_undersampled_diagnostics(monkeypatch):
    """Importance reweighting recovers unbiased target and flags undersampled bins."""
    # Sample from a biased harmonic well centered at x = 0.8 (k = 2.0) and reweight to x = 0.0.
    biased = Harmonic([0.8], [2.0])
    target = Harmonic([0.0], [2.0])
    k_t = 1.0
    sim = integrate_langevin(
        biased,
        [[0.8], [0.8], [0.8], [0.8]],
        n_steps=40_000,
        dt=0.05,
        damping=1.5,
        kT=k_t,
        integrator="baoab",
        save_every=5,
        include_initial=False,
        seed=7,
        n_threads=2,
    )
    xs = sim.positions[:, 400:, :]
    flat_x = xs.ravel()
    log_w = -(target.energy(flat_x) - biased.energy(flat_x)) / k_t
    log_w -= np.max(log_w)
    weights = np.exp(log_w)

    emitted_codes: list[str] = []
    monkeypatch.setattr(
        "landscapemt.equilibrium.profiles.emit_catalog",
        lambda code, **kwargs: emitted_codes.append(code),
    )

    prof = free_energy_profile(
        xs,
        bins=30,
        range=(-3.0, 3.0),
        kT=k_t,
        weights=weights,
        weight_source="importance_umbrella",
        min_count=10,
        uncertainty="block",
        n_blocks=4,
    )
    assert prof.metadata["weighted"] is True
    assert prof.metadata["weight_source"] == "importance_umbrella"
    assert 0.0 < prof.metadata["effective_sample_size"] < prof.metadata["n_samples"]
    # Outer tails around -3.0 are undersampled and must be flagged + emit LMT-W010.
    assert np.any(prof.undersampled)
    assert np.all(np.isnan(prof.free_energy[prof.undersampled]))
    assert "LMT-W010" in emitted_codes

    # Weighted mean of reweighted samples should be close to unbiased center 0.0.
    weighted_mean = float(np.sum(flat_x * weights) / np.sum(weights))
    assert abs(weighted_mean) < 0.08


@pytest.mark.physical
def test_periodic_wrap_around_basins_in_physical_units_under_non_default_policy():
    """Verify periodic wrapping, deg->rad conversion, and non-default PyUnitWizard policy."""
    rng = np.random.default_rng(12)
    # Two clusters: 70% near 180 deg (wrapping across +/-180), 30% near 0 deg
    n_a, n_b = 700, 300
    a_deg = 180.0 + rng.normal(0.0, 10.0, size=n_a)  # straddles 180 / -180 boundary
    b_deg = rng.normal(0.0, 10.0, size=n_b)
    all_deg = np.concatenate([a_deg, b_deg])

    prev_standards = puw.configure.get_standard_units()
    try:
        puw.configure.set_standard_units(
            ["angstrom", "fs", "K", "kcal/mol"],
            provenance="test_non_default_eq",
        )
        samples_q = puw.quantity(all_deg, "degrees")
        period_q = puw.quantity([-180.0, 180.0], "degrees")
        temp_q = puw.quantity(300.0, "K")

        # Wrap-around basin (150 deg, -150 deg) captures the cluster straddling +/-180 deg!
        res = basin_populations(
            samples_q,
            {
                "anti": puw.quantity([150.0, -150.0], "degrees"),
                "syn": puw.quantity([-30.0, 30.0], "degrees"),
            },
            temperature=temp_q,
            period=period_q,
            uncertainty="bootstrap",
            n_bootstrap=40,
            seed=3,
        )
        assert res.metadata["unit_system"] == "physical"
        assert abs(res.populations["anti"] - 0.70) < 0.02
        assert abs(res.populations["syn"] - 0.30) < 0.02
        assert puw.is_quantity(res.free_energy["syn"])

        rt = 8.31446261815324e-3 * 300.0
        expected_df = -rt * math.log(res.populations["syn"] / res.populations["anti"])
        actual_df = float(puw.get_value(res.free_energy["syn"], to_unit="kJ/mol"))
        assert abs(actual_df - expected_df) < 1e-10

        # Mixing physical samples with bare temperature must fail cleanly with UnitContractError
        with pytest.raises(lmt.UnitContractError):
            free_energy_profile(samples_q, bins=20, kT=1.0, period=period_q)
    finally:
        if prev_standards:
            puw.configure.set_standard_units(
                list(prev_standards.keys()), provenance="test_restore"
            )


@pytest.mark.physical
def test_molsysmt_pentalanine_backbone_dihedrals_phase1_pipeline():
    """End-to-end Phase 1 workflow on bundled MolSysMT pentalanine trajectory."""
    import molsysmt as msm

    traj_path = msm.systems["pentalanine"]["traj_pentalanine.h5msm"]
    selected_frames = list(range(0, 2000, 2))  # 1000 non-trivial source indices

    dih = extract_backbone_dihedrals(
        traj_path,
        structure_indices=selected_frames,
        residue_index=2,
    )
    assert dih.structure_indices.shape == (1000,)
    np.testing.assert_array_equal(dih.structure_indices, np.asarray(selected_frames))
    assert puw.is_quantity(dih.angles)
    assert puw.get_value(dih.angles, to_unit="radians").shape == (1000, 2)

    # Dropping the caps removes different terminal phi and psi columns.
    # The central alanine is pair 1 in this selection, pair 2 in the full chain.
    subset = extract_backbone_dihedrals(
        traj_path,
        selection='group_name == "ALA"',
        structure_indices=selected_frames,
        residue_index=1,
    )
    assert subset.metadata["n_dihedrals"] == 3
    quartets = [[24, 26, 28, 34], [26, 28, 34, 36]]
    explicit = msm.structure.get_dihedral_angles(
        traj_path,
        dihedral_quartets=quartets,
        structure_indices=selected_frames,
    )
    for angles in (subset.angles, dih.angles):
        np.testing.assert_allclose(
            puw.get_value(angles, to_unit="radians"),
            puw.get_value(explicit, to_unit="radians"),
        )

    temp = puw.quantity(300.0, "K")
    prof2d = free_energy_profile(
        dih.angles,
        bins=(18, 18),
        temperature=temp,
        period=dih.period,
        min_count=5,
        uncertainty="block",
        n_blocks=5,
        source_indices=dih.structure_indices,
    )
    assert prof2d.metadata["dim"] == 2
    assert prof2d.metadata["unit_system"] == "physical"
    assert puw.is_quantity(prof2d.free_energy)
    fe_vals = puw.get_value(prof2d.free_energy, to_unit="kJ/mol")
    assert fe_vals.shape == (18, 18)
    assert np.nanmin(fe_vals) == pytest.approx(0.0, abs=1e-12)
    assert np.sum(prof2d.counts) == 1000

    # Explicit Ramachandran-like regions (including wrap-around in psi across +/-pi)
    basins_2d = {
        "alpha_R": (
            puw.quantity([-math.pi, 0.0], "radians"),
            puw.quantity([-1.5, 1.0], "radians"),
        ),
        "extended": (
            puw.quantity([-math.pi, 0.0], "radians"),
            puw.quantity([1.0, -1.5], "radians"),
        ),
    }
    b_res = basin_populations(
        dih.angles,
        basins_2d,
        temperature=temp,
        period=dih.period,
        uncertainty="block",
        n_blocks=5,
        source_indices=dih.structure_indices,
    )
    assert b_res.populations["alpha_R"] + b_res.populations["extended"] > 0.5
    check = basin_populations(
        subset.angles,
        basins_2d,
        temperature=temp,
        period=subset.period,
        uncertainty=None,
    )
    np.testing.assert_array_equal(check.assignments, b_res.assignments)
    # Trace back every assigned structure to the original trajectory frame index!
    for name in ("alpha_R", "extended"):
        src = b_res.source_indices[name]
        assert src.shape == (b_res.counts[name], 2)
        # All returned structure indices must belong to our selected even frames!
        assert np.all(src[:, 1] % 2 == 0)
        assert set(src[:, 1].tolist()).issubset(set(selected_frames))


def test_dihedrals_only_complete_pairs_and_no_partner():
    import molsysmt as msm

    peptide = msm.systems["Met-enkephalin"]["met_enkephalin.h5msm"]
    with puw.context(standard_units=["angstrom", "fs", "degrees", "K"]):
        dih = extract_backbone_dihedrals(peptide)
    assert dih.angles.shape == (1, 3, 2)
    for phi, psi in dih.metadata["dihedral_quartets"]:
        assert phi[1:] == psi[:3]
    with pytest.raises(lmt.ArgumentError):
        extract_backbone_dihedrals(peptide, residue_index=3)
    with pytest.raises(lmt.ArgumentError):
        extract_backbone_dihedrals(peptide, selection='atom_name == "CA"')


@pytest.mark.parametrize("method", ["bootstrap", "trajectory", "block"])
def test_zero_weight_resample_preserves_estimates(monkeypatch, method):
    events = []
    monkeypatch.setattr(
        "landscapemt.equilibrium.profiles.emit_catalog",
        lambda code, **kwargs: events.append((code, kwargs)),
    )
    params = dict(weights=[1, 0], uncertainty=method, n_blocks=2, seed=0)
    x = np.array([0.0, 1.0])
    if method == "trajectory":
        x = x.reshape(2, 1, 1)
    with np.errstate(all="raise"):
        pop = basin_populations(x, {"left": (-1, 0.5), "right": (0.5, 2)}, **params)
        prof = free_energy_profile(x, bins=2, **params)
    assert pop.populations == {"left": 1.0, "right": 0.0}
    np.testing.assert_array_equal(prof.density, [2.0, 0.0])
    assert pop.population_std is prof.density_std is None
    assert pop.free_energy_std is prof.free_energy_std is None
    invalid = pop.metadata["n_invalid_resamples"]
    assert 0 < invalid == prof.metadata["n_invalid_resamples"]
    assert [data["n_invalid"] for code, data in events if code == "LMT-W011"] == [
        invalid,
        invalid,
    ]


def test_convergence_preserves_unassigned_samples_and_restarts_each_run():
    result = basin_populations(
        [np.array([0.0, 0.0, 1.0, 1.0]), np.array([1.0, 2.0, 0.0])],
        {"closed": (-0.5, 0.5), "open": (0.5, 1.5)},
        weights=[[1, 1, 1, 1], [0, 2, 1]],
        source_indices=[[10, 11, 12, 13], [10, 20, 30]],
        uncertainty=None,
    )
    a, b = lmt.diagnostics.basin_convergence(result, block_counts=[2, 4])
    np.testing.assert_array_equal(a.source_indices[:, 0], 0)
    np.testing.assert_array_equal(b.source_indices, [[1, 10], [1, 20], [1, 30]])
    np.testing.assert_allclose(a.populations["open"], [0, 0, 1 / 3, 1 / 2])
    assert a.population_std_by_blocks[2]["open"] == pytest.approx(0.5)
    np.testing.assert_allclose(b.cumulative_weight, [0, 2, 3])
    np.testing.assert_allclose(b.unassigned_fraction, [np.nan, 1.0, 2 / 3])
    np.testing.assert_allclose(b.populations["closed"], [np.nan, 0, 1 / 3])
    assert b.population_std_by_blocks[4] is None
    with pytest.raises(lmt.ArgumentError):
        lmt.diagnostics.basin_convergence(result, block_counts=[1])


def test_conditional_pocket_population_and_excluded_mass():
    """Keep unknown site identity separate from a confirmed zero volume."""
    source = np.array([[0, 100], [0, 101], [1, 100]])
    volume = np.array([0.0, 0.4, np.nan])
    weights = np.array([3.0, 1.0, 2.0])
    regions = {
        "closed": puw.quantity([0.0, 0.1], "nm**3"),
        "open": puw.quantity([0.1, 0.5], "nm**3"),
    }
    for order in (np.arange(3), np.array([2, 1, 0])):
        eligible = order[np.isfinite(volume[order])]
        unresolved = 1.0 - weights[eligible].sum() / weights.sum()
        assert unresolved == pytest.approx(1 / 3)
        samples = puw.quantity(volume[eligible], "nm**3")
        options = dict(
            temperature=puw.quantity(300, "K"),
            weights=weights[eligible],
            source_indices=source[eligible],
            weight_source="synthetic equilibrium target",
            uncertainty=None,
        )
        pop = basin_populations(samples, regions, **options)
        assert pop.populations["open"] == 0.25
        assert pop.unassigned_fraction == 0
        np.testing.assert_array_equal(pop.source_indices["open"], [[0, 101]])
        assert puw.get_value(
            pop.free_energy["open"], to_unit="kJ/mol"
        ) == pytest.approx(8.31446261815324e-3 * 300 * math.log(3.0))
        profile = free_energy_profile(
            samples, bins=puw.quantity([0.0, 0.1, 0.5], "nm**3"), **options
        )
        np.testing.assert_allclose(profile.density * [0.1, 0.4], [0.75, 0.25])


@pytest.mark.parametrize("bad", [[0, 0], [-1, 2], [1, np.nan], [np.inf, 1], [1]])
def test_invalid_sample_weights(bad):
    with pytest.raises(lmt.ArgumentError):
        basin_populations([0, 1], {"a": (0, 2)}, weights=bad)
    with pytest.raises(lmt.ArgumentError):
        free_energy_profile([0, 1], weights=bad)


def test_block_sensitivity_for_persistent_open_and_closed_intervals():
    run = np.repeat([0.0, 1.0], 100)
    pop = basin_populations(
        [run, run[::-1]],
        {"closed": (-0.5, 0.5), "open": (0.5, 1.5)},
        source_indices=[np.arange(200), np.arange(250, 450)],
        uncertainty=None,
    )
    a, b = lmt.diagnostics.basin_convergence(pop, block_counts=(2, 20))
    assert a.populations["open"][99] == 0
    assert b.populations["open"][99] == 1
    for trace in (a, b):
        assert trace.populations["open"][-1] == 0.5
        errors = trace.population_std_by_blocks
        assert errors[2]["open"] == pytest.approx(0.5)
        assert errors[20]["open"] < errors[2]["open"]
