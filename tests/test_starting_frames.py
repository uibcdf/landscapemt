"""Sampling without replacement, exact inclusion probabilities and replay."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

select = lmt.sampling.select_starting_frames


def pool(n):
    return np.column_stack((np.arange(n) % 2, 10 + 31 * (np.arange(n) // 2)))


def test_uniform_draw_preserves_rows_and_trajectory_identity():
    candidates = pool(9)
    draw = select(candidates, n_starts=5, seed=61)
    assert isinstance(draw, lmt.sampling.StartingFrameSelection)
    assert draw.strata is None and draw.seed == 61
    assert draw.metadata["strategy"] == "uniform"
    assert draw.metadata["attribution"]["operation"] == (
        "landscapemt.sampling.select_starting_frames"
    )
    assert draw.metadata["numpy_version"] == np.__version__
    assert np.unique(draw.indices).size == 5
    np.testing.assert_array_equal(draw.source_indices, candidates[draw.indices])
    np.testing.assert_allclose(draw.inclusion_probabilities, np.full(9, 5 / 9))
    candidates[:] = 0
    np.testing.assert_array_equal(draw.candidate_sources, pool(9))
    for arr in (draw.candidate_sources, draw.indices, draw.inclusion_probabilities):
        assert not arr.flags.writeable
    replay = select(draw.candidate_sources, n_starts=5, seed=draw.seed)
    np.testing.assert_array_equal(draw.source_indices, replay.source_indices)


def test_balanced_draw_uses_sparse_ids_and_respects_candidate_order():
    # Capacities 1, 2 and 7. Redistribute two unused slots to the largest pool.
    labels = np.array([7, 90, 7, 7, 98, 7, 90, 7, 7, 7])
    sources = pool(len(labels))
    draw = select(sources, n_starts=9, strata=labels, seed=71)
    assert draw.metadata["strategy"] == "balanced"
    assert np.unique(draw.indices).size == 9
    assert not draw.strata.flags.writeable
    assert labels.flags.writeable
    np.testing.assert_array_equal(
        np.unique(labels[draw.indices], return_counts=True)[1], [6, 2, 1]
    )
    np.testing.assert_allclose(
        draw.inclusion_probabilities, np.where(labels == 7, 6 / 7, 1)
    )
    labels[:] = 1
    assert len(np.unique(draw.strata)) == 3
    np.testing.assert_array_equal(draw.source_indices, sources[draw.indices])
    assert len(np.unique(draw.source_indices, axis=0)) == 9


def test_extra_slot_is_random_and_probabilities_include_the_tie_break():
    # The singleton is certain. The two other strata each have 2.5 expected slots.
    labels = np.repeat([44, 52, 910], [1, 4, 5])
    results = set()
    for seed in range(12):
        draw = select(pool(10), n_starts=6, strata=labels, seed=seed)
        _, counts = np.unique(labels[draw.indices], return_counts=True)
        results.add(tuple(counts))
        np.testing.assert_allclose(
            draw.inclusion_probabilities, np.repeat([1, 2.5 / 4, 2.5 / 5], [1, 4, 5])
        )
        assert draw.inclusion_probabilities.sum() == pytest.approx(6)
    assert results == {(1, 2, 3), (1, 3, 2)}


def test_fewer_starts_than_strata_and_full_pool():
    labels = [0, 10, 10, 15, 15, 15]
    draw = select(pool(6), n_starts=2, strata=labels)
    assert np.unique(draw.strata[draw.indices]).size == 2
    np.testing.assert_allclose(
        draw.inclusion_probabilities, np.repeat([2 / 3, 1 / 3, 2 / 9], [1, 2, 3])
    )
    complete = select(pool(6), n_starts=6, strata=labels)
    np.testing.assert_array_equal(np.sort(complete.indices), np.arange(6))
    np.testing.assert_allclose(complete.inclusion_probabilities, 1)
    one = select([[7, 19]], n_starts=1, strata=[82])
    np.testing.assert_array_equal(one.source_indices, [[7, 19]])


def test_prevalidated_arrays_are_not_frozen_by_the_call():
    sources, strata = pool(5), np.array([5, 7, 7, 5, 7])
    draw = select(sources, n_starts=3, strata=strata, seed=13, skip_digestion=True)
    assert sources.flags.writeable and strata.flags.writeable
    assert not np.shares_memory(draw.strata, strata)
    np.testing.assert_array_equal(
        select(sources, n_starts=3, strata=strata, seed=13).indices, draw.indices
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_starts": 0},
        {"n_starts": True},
        {"n_starts": 1.5},
        {"n_starts": 4},
        {"seed": -1},
        {"seed": True},
        {"source_indices": [[1, 1], [2, 4], [1, 1]]},
        {"source_indices": [[1, 1], [2, -4], [1, 1]]},
        {"source_indices": [3, 4, 5]},
        {"source_indices": np.ones((3, 3), int)},
        {"source_indices": [[0, 1], [0, True], [0, 2]]},
        {"source_indices": puw.quantity(pool(3), "ps")},
        {"strata": [0, -1, 1]},
        {"strata": [True, 0, 0]},
        {"strata": [0.0, 1.0, 1.0]},
        {"strata": [1, 2]},
        {"strata": np.ma.array([1, 2, 5], mask=[1, 0, 0])},
        {"strata": puw.quantity([0, 1, 1], "radians")},
    ],
)
def test_invalid_candidates_labels_and_requests(overrides):
    with pytest.raises(lmt.ArgumentError):
        select(**({"source_indices": pool(3), "n_starts": 2} | overrides))
