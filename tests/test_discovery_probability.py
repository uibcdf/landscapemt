"""Count independent trajectories once and keep failures at every budget."""

import numpy as np
import pytest

import landscapemt as lmt

estimate = lmt.diagnostics.discovery_probability


def test_shared_discovery_repeats_and_misses_stay_separate():
    paths = [
        [0, 1, 1, 0, 0, 2, 2],
        [0, 1, -1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 2, 1, 0, 2, 2],
    ]
    known = np.array([0])
    result = estimate(paths, n_basins=3, initially_visited=known, min_dwell=2)
    assert isinstance(result, lmt.diagnostics.DiscoveryProbability)
    known[0] = 1
    assert result.metadata["initially_visited"] == (0,)
    assert result.metadata["n_trials"] == 4
    np.testing.assert_array_equal(result.first_confirmation, [2, 4, -1, 6])
    np.testing.assert_array_equal(result.first_basin, [1, 1, -1, 2])
    np.testing.assert_array_equal(result.n_confirmed, [0, 0, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(result.probability, result.n_confirmed / 4)
    assert result.median_confirmation == 4
    assert result.intervals.shape == (7, 2)
    np.testing.assert_allclose(result.intervals[0], [0, 1 - 0.025**0.25])
    np.testing.assert_allclose(result.intervals[2], 1 - result.intervals[-1, ::-1])
    for column in (
        result.first_confirmation,
        result.first_basin,
        result.probability,
        result.n_confirmed,
        result.intervals,
    ):
        assert not column.flags.writeable


def test_known_basins_excluded_even_on_reentry_and_last_column_included():
    paths = [[0, 1, 1, 0, 0, 2, 2], [1, 2, 0, 0, 1, 2, 2]]
    result = estimate(paths, n_basins=3, initially_visited=[0, 1], min_dwell=2)
    np.testing.assert_array_equal(result.first_confirmation, [6, 6])
    np.testing.assert_array_equal(result.first_basin, [2, 2])
    assert result.median_confirmation == 6
    np.testing.assert_allclose(result.intervals[-1], [0.025**0.5, 1])


def test_dwell_is_credited_to_confirmation_and_censored_paths_do_not_lower_median():
    paths = [[0, 1, 1, 1], [0, 0, 1, 1], [0, 1, -1, 1]]
    result = estimate(paths, n_basins=2, initially_visited=[0])
    assert result.median_confirmation is None
    np.testing.assert_array_equal(result.n_confirmed, [0, 0, 0, 1])
    shorter = estimate(np.array(paths)[:, :-1], n_basins=2, initially_visited=[0])
    np.testing.assert_array_equal(shorter.first_confirmation, [-1, -1, -1])
    np.testing.assert_array_equal(shorter.probability, result.probability[:-1])
    assert shorter.median_confirmation is None


def test_outside_is_neither_a_discovery_nor_a_prior_basin():
    report = estimate([[-1, 1, 1]], n_basins=2, initially_visited=[0], min_dwell=2)
    np.testing.assert_array_equal(report.first_basin, [1])
    assert report.median_confirmation == 2


@pytest.mark.parametrize(
    "changed",
    [
        {"initially_visited": None},
        {"initially_visited": [1]},
        {"initially_visited": [0, 2]},
        {"initially_visited": []},
        {"assignments": [[0, 1], [0]]},
        {"assignments": [[0]]},
        {"assignments": [[0, 2]]},
        {"assignments": [[0, -2]]},
        {"min_dwell": 0},
    ],
)
def test_reject_invalid_trial_descriptions(changed):
    with pytest.raises(lmt.ArgumentError):
        estimate(
            **(dict(assignments=[[0, 1]], n_basins=2, initially_visited=[0]) | changed)
        )
