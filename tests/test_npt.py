"""A short NPT series is a within-path drift diagnostic."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

drift = lmt.diagnostics.npt_block_drift


def test_distinguish_opposite_drifts_and_count_boundary_changes():
    with puw.context(standard_units=["angstrom", "kcal/mol"]):
        result = drift(
            puw.quantity([[20, 490, 510, 502, 502], [1, 400, 408, 410, 400]], "K"),
            puw.quantity(
                1000 * np.array([[7, 8, 8, 10, 10], [8, 10, 10, 9, 7]]), "angstrom**3"
            ),
            puw.quantity(
                1000 * np.array([[100, -1, -1, 1, 1], [20, 1, 1, -1, -1]]), "J/mol"
            ),
            block_size=np.int64(2),
            n_atoms=4,
        )
    assert isinstance(result, lmt.diagnostics.NPTBlockDrift)
    np.testing.assert_array_equal(result.block_ends, [2, 4])
    np.testing.assert_array_equal(result.volume_changes, [[1, 1], [1, 2]])
    np.testing.assert_allclose(
        puw.get_value(result.mean_volume, to_unit="nm**3"), [[8, 10], [10, 8]]
    )
    np.testing.assert_allclose(
        puw.get_value(result.mean_temperature, to_unit="K"), [[500, 502], [404, 405]]
    )
    np.testing.assert_allclose(
        puw.get_value(result.mean_potential_energy, to_unit="kJ/mol"),
        [[-1, 1], [1, -1]],
    )
    np.testing.assert_allclose(result.relative_volume_change, [[0.25], [-0.2]])
    np.testing.assert_allclose(
        puw.get_value(result.energy_change_per_atom, to_unit="kJ/mol"), [[0.5], [-0.5]]
    )
    for a in (result.volume_changes, result.block_ends, result.relative_volume_change):
        assert not a.flags.writeable
    assert result.metadata["n_atoms"] == 4
    assert "attribution" in result.metadata


def series():
    return dict(
        temperatures=puw.quantity(np.full(7, 300), "K"),
        volumes=puw.quantity([1, 1, 1, 2, 4, 3, 3], "nm**3"),
        potential_energies=puw.quantity(np.arange(7), "kJ/mol"),
        block_size=2,
        n_atoms=2,
    )


def test_single_path_retains_its_axis_and_all_blocks():
    result = drift(**series())
    np.testing.assert_array_equal(result.block_ends, [2, 4, 6])
    np.testing.assert_array_equal(result.volume_changes, [[0, 2, 1]])
    np.testing.assert_allclose(result.relative_volume_change, [[2, 0]])
    np.testing.assert_allclose(
        puw.get_value(result.energy_change_per_atom, to_unit="kJ/mol"), [[1, 1]]
    )


@pytest.mark.parametrize(
    "invalid",
    [
        dict(block_size=4),
        dict(block_size=6),
        dict(block_size=0),
        dict(block_size=True),
        dict(n_atoms=0),
        dict(n_atoms=2.5),
        dict(temperatures=puw.quantity(np.zeros(7), "K")),
        dict(temperatures=puw.quantity(np.ones((1, 7)), "K")),
        dict(volumes=puw.quantity([1, 1, 1, 1, 1, 0, 1], "nm**3")),
        dict(potential_energies=puw.quantity(np.full(7, np.inf), "kJ/mol")),
        dict(potential_energies=puw.quantity(np.full(7, 1e308), "kJ/mol")),
    ],
)
def test_invalid_series(invalid):
    with pytest.raises(lmt.ArgumentError):
        drift(**(series() | invalid))


@pytest.mark.parametrize(
    "invalid",
    [
        dict(temperatures=np.ones(7)),
        dict(volumes=puw.quantity(np.ones(7), "nm")),
        dict(potential_energies=puw.quantity(np.ones(7), "kJ")),
    ],
)
def test_unit_contract(invalid):
    with pytest.raises(lmt.UnitContractError):
        drift(**(series() | invalid))
