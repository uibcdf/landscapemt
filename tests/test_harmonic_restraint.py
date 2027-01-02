"""Public molecular restraints, independent of simulation engines."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt


def torsion(degrees):
    t = np.deg2rad(degrees)
    return np.array(
        [
            [0.07, 0.30, 0],
            [0, 0, 0],
            [0.35, 0, 0],
            [0.24, 0.27 * np.cos(t), 0.27 * np.sin(t)],
        ]
    )


def evaluate(xyz, **overrides):
    inputs = dict(
        coordinate="dihedral",
        atom_indices=(0, 1, 2, 3),
        center="179 degrees",
        stiffness="100 kJ/mol/radian**2",
    )
    return lmt.bias.harmonic_restraint(puw.quantity(xyz, "nm"), **(inputs | overrides))


def test_signed_wrap_and_shifted_center():
    xyz = np.stack([torsion(t) for t in [179, -179, 180, 178, -178]])
    result = evaluate(xyz)
    assert isinstance(result, lmt.bias.BiasEvaluation)
    assert result.atom_indices == (0, 1, 2, 3)
    assert (
        result.metadata["attribution"]["operation"]
        == "landscapemt.bias.harmonic_restraint"
    )
    delta = np.array([0, 2, 1, -1, 3])
    np.testing.assert_allclose(
        puw.get_value(result.displacement, to_unit="degree"), delta, atol=1e-12
    )
    np.testing.assert_allclose(
        puw.get_value(result.energy, to_unit="kJ/mol"),
        50 * np.deg2rad(delta) ** 2,
        atol=1e-14,
    )
    shifted = evaluate(xyz, center="-181 degrees")
    np.testing.assert_allclose(
        puw.get_value(shifted.forces, to_unit="kJ/mol/nm"),
        puw.get_value(result.forces, to_unit="kJ/mol/nm"),
        atol=1e-11,
    )


@pytest.mark.parametrize("degrees", [-179, 180, 88, -90])
def test_all_twelve_force_components_are_negative_energy_derivatives(degrees):
    xyz = torsion(degrees)
    result = evaluate(xyz)
    forces = puw.get_value(result.forces, to_unit="kJ/mol/nm")
    step = 1e-6
    d = np.eye(12).reshape(12, 4, 3) * step
    plus = puw.get_value(evaluate(xyz + d).energy, to_unit="kJ/mol")
    minus = puw.get_value(evaluate(xyz - d).energy, to_unit="kJ/mol")
    np.testing.assert_allclose(
        forces.ravel(), (minus - plus) / (2 * step), atol=2e-7, rtol=1e-9
    )
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(xyz, forces).sum(axis=0), 0, atol=1e-12)


def test_permutation_and_periodic_images_preserve_mapped_forces():
    xyz = np.stack((torsion(-179), torsion(65)))
    original = evaluate(xyz)
    remapped = np.zeros((2, 7, 3))
    indices = [5, 0, 6, 2]
    remapped[:, indices] = xyz
    lengths = np.array([[2, 3, 4], [5, 6, 7]])
    remapped[:, 0] += lengths
    remapped[:, 2] -= lengths
    result = evaluate(
        remapped,
        atom_indices=indices,
        box_lengths=puw.quantity(lengths * 10, "angstrom"),
    )
    f = puw.get_value(result.forces, to_unit="kJ/mol/nm")
    np.testing.assert_allclose(
        f[:, indices], puw.get_value(original.forces, to_unit="kJ/mol/nm"), atol=1e-11
    )
    np.testing.assert_array_equal(f[:, [1, 3, 4]], 0)
    assert result.metadata["periodic_box"]
    wrong = evaluate(xyz, atom_indices=[0, 2, 1, 3])
    assert not np.allclose(
        puw.get_value(wrong.energy, to_unit="kJ/mol"),
        puw.get_value(original.energy, to_unit="kJ/mol"),
    )


def test_length_and_angular_springs_under_custom_unit_policy():
    with puw.context(standard_units=["pm", "degrees", "kcal/mol"]):
        q = puw.quantity([[3, 0, 0], [0, 0, 0], [0, 3, 0]], "angstrom")
        diff = lmt.bias.harmonic_restraint(
            q,
            coordinate="distance_difference",
            atom_indices=[0, 1, 2],
            center="0.5 angstrom",
            stiffness="10 kJ/mol/angstrom**2",
        )
        np.testing.assert_allclose(
            puw.get_value(diff.forces, to_unit="kJ/mol/nm")[1], [-50, 50, 0], atol=1e-12
        )
        assert puw.has_unit(diff.values, "nm")
        assert puw.has_unit(diff.energy, "kJ/mol")
        result = evaluate(torsion(-179), stiffness="2 kcal/mol/degree**2")
        assert puw.has_unit(result.displacement, "rad")
        np.testing.assert_allclose(
            puw.get_value(result.energy, to_unit="kcal/mol"), 4, atol=1e-12
        )
        assert puw.has_unit(result.forces, "kJ/mol/nm")


@pytest.mark.parametrize(
    "overrides",
    [
        {"coordinate": "other"},
        {"atom_indices": [0, 1, 1, 3]},
        {"atom_indices": [0, 1, 2]},
        {"atom_indices": [0, 1, 2, 4]},
        {"atom_indices": [0, 1, 2, -1]},
        {"atom_indices": [0, 1, 2, True]},
        {"atom_indices": [0.0, 1.0, 2.0, 3.0]},
        {"center": puw.quantity([1, 2], "radian")},
        {"stiffness": "0 kJ/mol/rad**2"},
        {"box_lengths": "-1 nm"},
        {"box_lengths": puw.quantity([1, 2], "nm")},
    ],
)
def test_invalid_arguments(overrides):
    with pytest.raises(lmt.ArgumentError):
        evaluate(torsion(90), **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"center": 179},
        {"center": "0.1 nm"},
        {"center": "1 dimensionless"},
        {"stiffness": "1 kJ/mol"},
        {"stiffness": "10 kJ/mol/nm**2"},
        {"box_lengths": 2.0},
        {"box_lengths": "1 ps"},
    ],
)
def test_reject_wrong_units(overrides):
    with pytest.raises(lmt.UnitContractError):
        evaluate(torsion(90), **overrides)


def test_reject_bare_coordinates_and_nonfinite_values():
    options = dict(
        coordinate="distance",
        atom_indices=(0, 1),
        center="0.3 nm",
        stiffness="10 kJ/mol/nm**2",
    )
    with pytest.raises(lmt.UnitContractError):
        lmt.bias.harmonic_restraint(torsion(30), **options)
    xyz = torsion(30)
    xyz[0, 0] = np.nan
    with pytest.raises(lmt.ArgumentError):
        evaluate(xyz)
    with pytest.raises(lmt.ArgumentError):
        evaluate(np.ones((4, 2)))


def test_undefined_torsions_and_ambiguous_derivatives():
    xyz = np.stack([torsion(170), torsion(-179)])
    xyz[1, 0] = [0.12, 0, 0]
    with pytest.raises(lmt.ArgumentError, match="noncollinear.*frame 1"):
        evaluate(xyz)
    with pytest.raises(lmt.ArgumentError, match="antipode"):
        evaluate(torsion(-1))
    with pytest.raises(lmt.ArgumentError, match="half the box"):
        evaluate(torsion(90), box_lengths="0.70 nm")
