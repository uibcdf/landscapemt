"""Discovery requires a new entry and an uninterrupted dwell."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

discover = lmt.diagnostics.basin_discovery


def test_simultaneous_hits_are_one_discovery_and_a_revisit():
    result = discover(
        [[0, 0, 1, 1, 1, 2, 2, 2], [0, -1, 1, 1, 1, 0, 0, 0]],
        n_basins=4,
        initially_visited=[0],
    )
    assert isinstance(result, lmt.diagnostics.BasinDiscovery)
    np.testing.assert_array_equal(result.first_confirmation, [0, 4, 7, -1])
    np.testing.assert_array_equal(
        result.visits, [[0, 1, 2, 4], [1, 1, 2, 4], [0, 2, 5, 7], [1, 0, 5, 7]]
    )
    np.testing.assert_allclose(result.coverage, np.array([1, 1, 1, 1, 2, 2, 2, 3]) / 4)
    assert result.n_discoveries == 2 and result.n_revisits == 2
    for a in (result.visits, result.coverage, result.first_confirmation):
        assert not a.flags.writeable


def test_copied_parents_and_two_short_segments_do_not_count():
    result = discover([[0, 0, 1, 1], [1, 1, 1, 1]], n_basins=2)
    assert result.visits.shape == (0, 4)
    np.testing.assert_array_equal(result.coverage, np.zeros(4))
    np.testing.assert_array_equal(result.first_confirmation, [-1, -1])
    assert result.n_discoveries == result.n_revisits == 0
    longer = discover([[0, 0, 1, 1, 1, 1, 1]], n_basins=2)
    np.testing.assert_array_equal(longer.visits, [[0, 1, 2, 4]])


def test_confirmations_are_ordered_by_observation_and_reset_on_exit():
    result = discover(
        [[0, 1, -1, 1, 1, 1], [-1, 1, 1, -1, 1, 1]], n_basins=2, min_dwell=2
    )
    np.testing.assert_array_equal(result.first_confirmation, [-1, 2])
    np.testing.assert_array_equal(
        result.visits, [[1, 1, 1, 2], [0, 1, 3, 4], [1, 1, 4, 5]]
    )
    assert result.n_discoveries == 1 and result.n_revisits == 2


def test_one_frame_dwell_credits_immediate_entries_including_known_basins():
    result = discover([[0, 1, -1, 0]], n_basins=2, min_dwell=1, initially_visited=[0])
    np.testing.assert_array_equal(result.visits, [[0, 1, 1, 1], [0, 0, 3, 3]])
    np.testing.assert_array_equal(result.coverage, [0.5, 1, 1, 1])
    assert result.n_discoveries == result.n_revisits == 1


@pytest.mark.parametrize(
    "invalid",
    [
        {"n_basins": 0},
        {"min_dwell": 0},
        {"min_dwell": True},
        {"assignments": [[0]]},
        {"assignments": [0, 1]},
        {"assignments": [[True, 1]]},
        {"assignments": [[0, 2]]},
        {"assignments": [[0, -2]]},
        {"assignments": [[0, 1], [0]]},
        {"assignments": np.ma.array([[0, 1]], mask=[[0, 1]])},
        {"assignments": puw.quantity([[0, 1]], "ps")},
        {"initially_visited": [-1]},
        {"initially_visited": [2]},
    ],
)
def test_invalid_assignments_and_dwell(invalid):
    with pytest.raises(lmt.ArgumentError):
        discover(**({"assignments": [[0, 1]], "n_basins": 2} | invalid))
