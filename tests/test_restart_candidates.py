"""Check the join against dense, interrupted and sparse observations."""

import numpy as np
import pytest

import landscapemt as lmt

find = lmt.diagnostics.restart_candidates


def test_ties_exits_and_missing_states():
    rows = [[0, 1, 1, -1, 1, 1, 1], [0, 1, 1, 2, 2, 2, 2]]
    result = find(
        rows, source_indices=[[0, 6], [1, 2], [0, 4]], n_basins=3, min_dwell=2
    )
    np.testing.assert_array_equal(result.next_frames, [4, 2, -1, 6])
    np.testing.assert_array_equal(result.eligible, [False, True, False, True])
    np.testing.assert_array_equal(result.first, [True, True, True, False])
    np.testing.assert_array_equal(result.source_indices, [[1, 2], [0, 6]])
    assert not result.next_frames.flags.writeable


@pytest.mark.parametrize(
    "bad", [[[0, 0]], [[0, 3]], [[1, 1]], [[-1, 1]], [[0, 1], [0, 1]], [[0, 1.2]]]
)
def test_invalid_sources(bad):
    with pytest.raises(lmt.ArgumentError):
        find([[0, 1, 1]], source_indices=bad, n_basins=2)


def test_empty_visits_and_known_initial_label():
    result = find([[1, 1, 1]], source_indices=[[0, 2]], n_basins=2)
    assert result.source_indices.shape == (0, 2)
    result = find(
        [[1, 0, 1]],
        source_indices=[[0, 2]],
        n_basins=2,
        min_dwell=1,
        initially_visited=[1],
    )
    assert result.first.tolist() == [True, False]
    assert result.eligible.tolist() == [False, True]


def test_storage_grid_and_first_inversion():
    from devtools.studies.check_restart_states import availability, inversion
    from devtools.studies.summarize_aib9_reference import DATA

    with np.load(DATA / "continuation.npz", allow_pickle=False) as data:
        for stride, expected in [
            (5, (26, 27, 530, 536)),
            (50, (19, 27, 468, 536)),
            (100, (15, 25, 421, 536)),
        ]:
            assert availability(data["labels"], stride) == expected
        event, offsets = inversion(data["cores"])
        assert event.confirmation == 149058
        np.testing.assert_array_equal(offsets, np.arange(8, 16))


def test_plan_replay_and_branch_cutoffs():
    from devtools.studies.run_aib9_branches import WIDTH, outcomes, passages, plans

    row = np.zeros(WIDTH + 1, dtype=int)
    row[100:301] = 1
    row[-50:] = 2
    rounds = list(plans(0, row, "pilot"))
    assert len({p.child_seeds[0] for p in rounds}) == 3
    frames = np.array([[WIDTH, *(p.replay().source_indices[0, 1] for p in rounds)]])
    labels = np.zeros((1, 5, WIDTH + 1), dtype=int)
    labels[0, 0] = row
    labels[0, 1:, 0] = row[frames[0]]
    labels[0, 1, 1:52] = 2
    labels[0, 2:, 1:] = 3
    extra, inherited = outcomes(labels, frames)
    np.testing.assert_array_equal(extra, [[1, 1, 1, 1]])
    assert inherited[0, 0] == 2
    assert not passages(labels, 1)
