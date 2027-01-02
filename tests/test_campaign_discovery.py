"""Dwell at round boundaries and matched binary comparisons."""

import numpy as np
import pytest

import landscapemt as lmt

discover = lmt.diagnostics.campaign_discovery
compare = lmt.diagnostics.compare_discovery_strategies


def test_unfinished_dwell_requires_an_uninterrupted_path():
    labels = [[[0, 0, 1, 1]], [[1, 1, 1, 1]]]
    result = discover(labels, continuous=True, n_basins=2, initially_visited=[0])
    np.testing.assert_array_equal(result.visits, [[0, 1, 2, 4]])
    np.testing.assert_array_equal(result.first_confirmation, [0, 4])
    np.testing.assert_array_equal(result.pending_visits, [[0, 1, 2, 3, 4]])
    np.testing.assert_array_equal(result.coverage, [0.5] * 4 + [1] * 3)
    reset = discover(labels, continuous=False, n_basins=2, initially_visited=[0])
    np.testing.assert_array_equal(reset.first_confirmation, [0, -1])
    np.testing.assert_array_equal(reset.pending_visits, [[0, 1, 2, 3, -1]])
    np.testing.assert_array_equal(reset.coverage, [0.5] * 7)
    assert not reset.visits.size and not reset.n_discoveries


def test_pending_entries_distinguish_exit_terminal_cutoff_and_completed_visit():
    first = [[0, 0, 1], [0, 2, 2], [0, 0, 3]]
    last = [[1, 0, 0], [2, 2, 2], [3, 3, 3]]
    result = discover([first, last], continuous=True, n_basins=4, min_dwell=4)
    np.testing.assert_array_equal(
        result.pending_visits, [[0, 1, 2, 2, 0], [1, 2, 1, 2, 4], [2, 3, 2, 2, -1]]
    )
    assert not result.pending_visits.flags.writeable
    assert lmt.diagnostics.basin_discovery(first, n_basins=4).pending_visits is None


def test_pending_entries_exclude_known_regions_shared_hits_launches_and_nonbasin_labels():
    first = [[0, 0, 1], [0, 1, 1], [2, 2, 2], [0, 0, -1], [1, 1, 0]]
    last = [[0, 0, 1]] * 5
    for dwell in (1, 2):
        result = discover(
            [first, last],
            continuous=False,
            n_basins=3,
            initially_visited=[0],
            min_dwell=dwell,
        )
        assert result.pending_visits.shape == (0, 5)


def test_one_pending_visit_even_if_dwell_crosses_multiple_boundaries():
    result = discover(
        [[[0, 1]], [[1, 1]], [[1, 1]], [[1, 1]]],
        continuous=True,
        n_basins=2,
        min_dwell=4,
    )
    np.testing.assert_array_equal(result.pending_visits, [[0, 1, 1, 1, 4]])


def test_parallel_paths_and_copied_parents_use_the_campaign_clock():
    rounds = [
        [[0, 0, 1, 1], [0, 2, 2, -1]],
        [[2, 2, 1, 1], [1, 0, 0, 1]],
    ]
    result = discover(
        rounds, continuous=False, n_basins=3, min_dwell=2, initially_visited=[0]
    )
    np.testing.assert_array_equal(result.first_confirmation, [0, 3, 2])
    np.testing.assert_array_equal(
        result.visits, [[1, 2, 1, 2], [0, 1, 2, 3], [3, 0, 4, 5], [2, 1, 5, 6]]
    )
    np.testing.assert_allclose(result.coverage, [1 / 3, 1 / 3, 2 / 3, 1, 1, 1, 1])
    assert result.n_discoveries == result.n_revisits == 2
    assert (
        result.metadata["attribution"]["operation"]
        == "landscapemt.diagnostics.campaign_discovery"
    )


@pytest.mark.parametrize(
    "override",
    [
        {"round_assignments": [[0, 1]]},
        {"round_assignments": [[[0]]]},
        {"round_assignments": [[[0, 2]]]},
        {"round_assignments": [[[0, -2]]]},
        {"round_assignments": [[[0, 1]], [[0, 0]]]},
        {"initially_visited": [2]},
        {"continuous": 1},
        {"min_dwell": -1},
    ],
)
def test_campaign_requires_well_defined_rounds(override):
    with pytest.raises(lmt.ArgumentError):
        discover(
            **(
                dict(round_assignments=[[[0, 1]]], n_basins=2, continuous=True)
                | override
            )
        )


def test_comparison_matches_unordered_campaigns_and_counts_ties_only_in_gains():
    # Four wins, one loss, one joint miss and one joint success.
    outcomes = np.array([0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0])
    result = compare(
        outcomes,
        strategies=["b"] * 7 + ["a"] * 7,
        campaign_ids=[1, 2, 3, 4, 5, 6, 7, 7, 6, 2, 5, 4, 3, 1],
        integration_steps=[500] * 14,
    )
    outcomes[:] = 0
    assert isinstance(result, lmt.diagnostics.DiscoveryComparison)
    assert result.strategy_names == ("a", "b") and result.integration_steps == 500
    np.testing.assert_array_equal(result.campaign_ids, np.arange(1, 8))
    np.testing.assert_array_equal(result.wins, [[0, 4], [1, 0]])
    np.testing.assert_array_equal(result.ties, [[7, 2], [2, 7]])
    np.testing.assert_allclose(result.success_fractions, [5 / 7, 2 / 7])
    np.testing.assert_allclose(result.gains, [[0, 3 / 7], [-3 / 7, 0]])
    np.testing.assert_allclose(result.p_values, [[1, 6 / 32], [31 / 32, 1]])
    assert not result.successes.flags.writeable and not result.p_values.flags.writeable
    assert result.metadata["attribution"]["references"][0]["title"] == "SciPy"


def pair(**kwargs):
    return compare(
        **(
            dict(
                successes=[False] * 4,
                strategies=["a", "b"] * 2,
                campaign_ids=[0, 0, 1, 1],
                integration_steps=[10] * 4,
            )
            | kwargs
        )
    )


def test_no_discordant_pairs():
    result = pair()
    np.testing.assert_array_equal(result.ties, 2)
    np.testing.assert_array_equal(result.p_values, 1)
    np.testing.assert_array_equal(result.gains, 0)


@pytest.mark.parametrize(
    "override",
    [
        {"successes": [0, 1, 0, 2]},
        {"successes": [1, 1, 1, 0.0]},
        {"successes": ["0"] * 4},
        {"successes": [0, 1]},
        {"campaign_ids": [0, 1, 0, 1]},
        {"integration_steps": [1, 1, 2, 2]},
    ],
)
def test_comparison_rejects_nonbinary_or_unpaired_outcomes(override):
    with pytest.raises(lmt.ArgumentError):
        pair(**override)
