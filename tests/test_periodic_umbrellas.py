"""Portable controls for full-turn harmonic umbrella simulations and saved data."""

import importlib.util

import numpy as np
import pytest
import pyunitwizard as puw
from scipy.constants import R

import landscapemt as lmt

Q = puw.quantity
SPRING = "kJ/mol/radian**2"
requires_pymbar = pytest.mark.skipif(
    importlib.util.find_spec("pymbar") is None, reason="optional PyMBAR"
)


def windows():
    return lmt.bias.PeriodicUmbrellas(Q([179, -170], "degree"), Q([100, 50], SPRING))


def test_energy_matrix_units_turns_and_antipode():
    with puw.context(standard_units=["degree", "kcal/mol", "pm"]):
        degrees = np.array([-179, 181, -1, 550])
        w = windows()
        energies = w.energies(Q(np.deg2rad(degrees), "radians"))
        # The energy at the antipode still contributes to the partition sum.
        delta = np.deg2rad([[2, 2, 180, 11], [-9, -9, 169, 0]])
        expected = np.array([[50], [25]]) * delta**2
        np.testing.assert_allclose(
            puw.get_value(energies, to_unit="kJ/mol"), expected, atol=1e-12
        )
        alt = lmt.bias.PeriodicUmbrellas(
            Q([-181, 190], "degree"),
            Q(np.array([100, 50]) * (np.pi / 180) ** 2 / 4.184, "kcal/mol/degree**2"),
        )
        np.testing.assert_allclose(
            puw.get_value(alt.energies(Q(degrees, "degree")), to_unit="kJ/mol"),
            expected,
            atol=1e-12,
        )


def test_select_with_source_gaps_and_distinct_structure_rows():
    ids = np.array([[8, 17], [9, 21], [8, 20], [8, 29]])
    values = Q([-179, 185, 188, 179], "deg")
    s = lmt.reweighting.periodic_umbrella_samples(
        values,
        umbrellas=windows(),
        temperature="300 K",
        state_indices=[1, 0, 0, 1],
        source_indices=ids,
        structure_indices=[2, 7, 4, 8],
    )
    expected = (
        np.array([[50], [25]]) * np.deg2rad([[2, 6, 9, 0], [-9, -5, -2, -11]]) ** 2
    )
    np.testing.assert_allclose(s.reduced_potentials, expected / (0.3 * R))
    np.testing.assert_array_equal(s.unsampled_reduced_potentials, np.zeros((1, 4)))
    np.testing.assert_allclose(
        puw.get_value(s.metadata["centers"], to_unit="degree"), [179, -170]
    )
    np.testing.assert_allclose(
        puw.get_value(s.metadata["stiffness"], to_unit=SPRING), [100, 50]
    )
    np.testing.assert_allclose(
        puw.get_value(s.metadata["temperature"], to_unit="K"), 300
    )
    assert (
        s.metadata["attribution"]["operation"]
        == "landscapemt.reweighting.periodic_umbrella_samples"
    )
    subset = s.select([True, True, False, True])
    np.testing.assert_array_equal(subset.source_indices, ids[[0, 1, 3]])
    np.testing.assert_array_equal(subset.structure_indices, [2, 7, 8])
    np.testing.assert_array_equal(subset.state_indices, [1, 0, 1])
    np.testing.assert_allclose(
        subset.reduced_potentials, s.reduced_potentials[:, [0, 1, 3]]
    )


@pytest.mark.parametrize(
    "centers,k,error",
    [
        ([179, -170], Q(1, SPRING), lmt.UnitContractError),
        (Q([0], "dimensionless"), Q(1, SPRING), lmt.UnitContractError),
        (Q([0], "rad"), "1 kcal/mol", lmt.UnitContractError),
        (Q([0], "rad"), "1 kJ/mol/nm**2", lmt.UnitContractError),
        (Q([], "rad"), Q(1, SPRING), lmt.ArgumentError),
        (Q(1, "rad"), Q(1, SPRING), lmt.ArgumentError),
        (Q([0, 1], "rad"), Q([1], SPRING), lmt.ArgumentError),
        (Q([0, 1], "rad"), Q([1, 0], SPRING), lmt.ArgumentError),
        (Q([0, np.inf], "rad"), Q(1, SPRING), lmt.ArgumentError),
    ],
)
def test_reject_bad_definitions(centers, k, error):
    with pytest.raises(error):
        lmt.bias.PeriodicUmbrellas(centers, k)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"angles": [1, 2]}, lmt.UnitContractError),
        ({"angles": Q([1, 2], "nm")}, lmt.UnitContractError),
        ({"angles": Q([[0, 1]], "degree")}, lmt.ArgumentError),
        ({"angles": Q([np.nan, 1], "degree")}, lmt.ArgumentError),
        ({"temperature": 300}, lmt.UnitContractError),
        ({"temperature": "300 ps"}, lmt.UnitContractError),
        ({"temperature": "0 K"}, lmt.ArgumentError),
        ({"temperature": Q([300, 310], "K")}, lmt.ArgumentError),
        ({"state_indices": [0, 2]}, lmt.ArgumentError),
        ({"state_indices": [0.0, 1.0]}, lmt.ArgumentError),
        ({"source_indices": [[0, 0], [0, 0]]}, lmt.ArgumentError),
        ({"angles": Q([1], "degree")}, lmt.ArgumentError),
        ({"umbrellas": None}, lmt.ArgumentError),
    ],
)
def test_reject_invalid_data(overrides, error):
    args = dict(
        angles=Q([179, -179], "deg"),
        umbrellas=windows(),
        temperature="300 K",
        state_indices=[0, 1],
        source_indices=[[4, 0], [5, 0]],
    )
    with pytest.raises(error):
        lmt.reweighting.periodic_umbrella_samples(**(args | overrides))


def test_gromacs_groups_center_and_stiffness():
    w = lmt.bias.PeriodicUmbrellas(Q([190], "deg"), "100000 J/mol/rad**2")
    text = w.gromacs_pull(0, group_names=["C_prev", "N", "CA", "C"])
    assert "pull-group1-name = C_prev\n" in text
    assert "pull-coord1-start = no\n" in text
    assert "pull-coord1-rate = 0\n" in text
    assert float(text.split("pull-coord1-init = ")[1].split()[0]) == pytest.approx(-170)
    assert "pull-coord1-k = 100.0\n" in text
    for group in ["c", "C\npull = no", "", "two atoms"]:
        with pytest.raises(lmt.ArgumentError):
            w.gromacs_pull(0, group_names=[group, "N", "CA", "C"])
    for bad in [-1, 1, 0.5, True]:
        with pytest.raises(lmt.ArgumentError):
            w.gromacs_pull(bad, group_names=["C_prev", "N", "CA", "C"])


def test_no_engine_needed_for_saved_angles_or_gromacs(monkeypatch):
    monkeypatch.setattr("depdigest.core.checker.is_installed", lambda name: False)
    w = windows()
    assert w.energies(Q([1], "rad")).shape == (2, 1)
    assert w.gromacs_pull(0, group_names=list("ABCD")).startswith("pull = yes")
    with pytest.raises(lmt.LibraryNotFoundError, match="openmm") as missing:
        w.openmm_force(0, quartet=[0, 1, 2, 3])
    assert "conda-forge" in str(missing.value)


@pytest.mark.skipif(
    importlib.util.find_spec("openmm") is None, reason="optional OpenMM"
)
def test_openmm_execution_failure_propagates(monkeypatch):
    import openmm

    def broken_force(*args):
        raise RuntimeError("provider construction failed")

    monkeypatch.setattr(openmm, "CustomTorsionForce", broken_force)
    with pytest.raises(RuntimeError, match="provider construction failed"):
        windows().openmm_force(0, quartet=[0, 1, 2, 3])


@pytest.mark.skipif(
    importlib.util.find_spec("openmm") is None, reason="optional OpenMM"
)
def test_openmm_two_local_springs_and_atom_mapping():
    import openmm as mm
    from openmm import unit

    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, -0.01]])
    order = [2, 0, 1, 3]
    w = windows()
    for bad in [[0, 1, 2], [0, 1, 3, 1], [-1, 1, 2, 3]]:
        with pytest.raises(lmt.ArgumentError, match="quartet"):
            w.openmm_force(0, quartet=bad)
    system = mm.System()
    for _ in range(4):
        system.addParticle(12)
    for i in range(2):
        force = w.openmm_force(i, quartet=order)
        assert not force.usesPeriodicBoundaryConditions()
        force.setForceGroup(i)
        system.addForce(force)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(xyz * unit.nanometer)
    for i in range(2):
        state = context.getState(getEnergy=True, getForces=True, groups={i})
        reference = lmt.bias.harmonic_restraint(
            Q(xyz, "nm"),
            coordinate="dihedral",
            atom_indices=order,
            center=w.centers[i],
            stiffness=w.stiffness[i],
        )
        np.testing.assert_allclose(
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            puw.get_value(reference.energy, to_unit="kJ/mol"),
            atol=1e-11,
        )
        np.testing.assert_allclose(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            puw.get_value(reference.forces, to_unit="kJ/mol/nm"),
            atol=1e-10,
        )


@requires_pymbar
@pytest.mark.parametrize(
    "counts,expected_tv",
    [
        ([[15, 15, 5, 5], [5, 5, 15, 15]], 0.0),
        ([[27, 3, 1, 9], [9, 1, 3, 27]], 0.4),
    ],
)
def test_equal_marginals_do_not_validate_joint_population(counts, expected_tv):
    # Unequal counts, interleaving and a 30° shortest path across the seam.
    cells = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    counts = np.asarray(counts) * np.array([[2], [1]])
    states = np.repeat([0, 1], counts.sum(axis=1))
    x, y = np.repeat(np.tile(cells, (2, 1)), counts.ravel(), axis=0).T
    order = np.random.default_rng(321).permutation(len(states))
    centers = Q([165, -165], "degree")
    spring = 2 * (0.3 * R) * np.log(3) / np.deg2rad(30) ** 2
    s = lmt.reweighting.periodic_umbrella_samples(
        centers[x[order]],
        umbrellas=lmt.bias.PeriodicUmbrellas(centers, Q(spring, SPRING)),
        temperature="300 K",
        state_indices=states[order],
        source_indices=np.column_stack((states[order], 2 * order)),
    )
    fit = lmt.reweighting.multistate_weights(s, unsampled_state=0)
    np.testing.assert_array_equal(fit.sample_counts, [80, 40])
    np.testing.assert_array_equal(fit.samples.source_indices[:, 1], 2 * order)
    mass = np.bincount((2 * x + y)[order], weights=fit.weights).reshape(2, 2)
    for axis in (0, 1):
        np.testing.assert_allclose(mass.sum(axis=axis), 0.5, atol=1e-12, rtol=0)
    np.testing.assert_allclose(0.5 * abs(mass - 0.25).sum(), expected_tv, atol=1e-12)


@requires_pymbar
def test_disconnected_periodic_windows():
    s = lmt.reweighting.periodic_umbrella_samples(
        Q([0, 0, 180, 180], "deg"),
        umbrellas=lmt.bias.PeriodicUmbrellas(Q([0, 180], "deg"), Q(10000, SPRING)),
        temperature="300 K",
        state_indices=[0, 0, 1, 1],
        source_indices=[[0, 0], [0, 1], [1, 0], [1, 1]],
    )
    with pytest.raises(lmt.InsufficientOverlapError):
        lmt.reweighting.multistate_weights(s, unsampled_state=0)
