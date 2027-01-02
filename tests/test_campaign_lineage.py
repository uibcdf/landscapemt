"""Verify nonuniform campaign clocks and cut visits at every source frame."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

discover = lmt.diagnostics.campaign_discovery
trace = lmt.diagnostics.trace_campaign_lineage

BLOCKS = [
    [[2, 0, 0, 1, 1], [2, 3, 3, 4, 4]],
    [[0, 0, 3, 3], [0, 0, 0, 1]],
    [[3, 4, 4, 4, 4, 4], [3, 0, 0, 1, 1, 1]],
]
PARENTS = [[[0, 2], [0, 1]], [[2, 2], [1, 2]]]


def example(**kwargs):
    return discover(
        **(
            dict(
                round_assignments=BLOCKS,
                n_basins=5,
                min_dwell=2,
                initially_visited=[2],
                continuous=False,
                parent_frames=PARENTS,
            )
            | kwargs
        )
    )


def test_lineage_omits_siblings_and_post_copy_confirmations_at_every_level():
    starts = np.array(PARENTS)
    result = example(parent_frames=starts)
    starts[:] = 0
    assert result.metadata["round_widths"] == (4, 3, 5)
    assert result.metadata["round_width"] is None
    np.testing.assert_array_equal(result.first_confirmation, [2, 4, 0, 2, 4])
    assert len(result.coverage) == 13
    assert not result.parent_frames.flags.writeable
    branch = trace(result, segment_id=4)
    assert isinstance(branch, lmt.diagnostics.CampaignLineage)
    np.testing.assert_array_equal(branch.segment_ids, [0, 2, 4])
    np.testing.assert_array_equal(branch.last_frames, [2, 2, 5])
    # Segment 0 confirms exactly at the copy. Segment 2 only confirms
    # in its following frame. Other paths also confirmed 4 much earlier.
    np.testing.assert_array_equal(branch.visits, [[0, 0, 1, 2], [4, 4, 8, 9]])
    assert not branch.visits.flags.writeable
    assert (
        branch.metadata["attribution"]["operation"]
        == "landscapemt.diagnostics.trace_campaign_lineage"
    )


def test_segment_can_skip_rounds_and_never_completes_a_dwell_across_a_copy():
    result = example()
    skipped = trace(result, segment_id=5)
    np.testing.assert_array_equal(skipped.segment_ids, [1, 5])
    np.testing.assert_array_equal(skipped.last_frames, [2, 5])
    np.testing.assert_array_equal(
        skipped.visits, [[1, 3, 1, 2], [5, 0, 8, 9], [5, 1, 10, 11]]
    )
    interrupted = trace(result, segment_id=3)
    np.testing.assert_array_equal(interrupted.last_frames, [1, 3])
    assert interrupted.visits.shape == (0, 4)
    assert trace(result, segment_id=0).visits.shape == (2, 4)


def test_pending_across_unequal_rounds_uses_first_reached_boundary_only():
    blocks = [[[0, 0, 1]], [[1, 1]], [[1, 1, 1, 2, 2]], [[2, 2, 2]]]
    options = dict(n_basins=3, initially_visited=[0], min_dwell=4)
    continuous = discover(blocks, continuous=True, **options)
    reset = discover(blocks, continuous=False, **options)
    np.testing.assert_array_equal(
        continuous.pending_visits, [[0, 1, 2, 2, 5], [0, 2, 6, 7, 9]]
    )
    np.testing.assert_array_equal(
        reset.pending_visits, [[0, 1, 2, 2, -1], [2, 2, 6, 7, -1]]
    )
    np.testing.assert_array_equal(continuous.first_confirmation, [0, 5, 9])
    np.testing.assert_array_equal(reset.first_confirmation, [0, -1, -1])
    whole = trace(continuous, segment_id=0)
    np.testing.assert_array_equal(whole.last_frames, [9])
    np.testing.assert_array_equal(whole.visits, continuous.visits)
    assert len(reset.coverage) == len(continuous.coverage) == 10
    with pytest.raises(lmt.ArgumentError):
        trace(continuous, segment_id=1)
    with pytest.raises(lmt.ArgumentError):
        trace(reset, segment_id=1)


def test_fixed_width_inputs_remain_equivalent():
    blocks = np.array([[[1, 2, 2]], [[2, 1, 1]]])
    options = dict(n_basins=3, min_dwell=2, continuous=False, parent_frames=[[[0, 2]]])
    result = discover(blocks, **options)
    assert result.metadata["round_width"] == 2
    for other in (blocks.tolist(), tuple(blocks)):
        again = discover(other, **options)
        np.testing.assert_array_equal(again.coverage, result.coverage)
        np.testing.assert_array_equal(again.visits, result.visits)
    np.testing.assert_array_equal(
        trace(result, segment_id=1).visits, [[0, 2, 1, 2], [1, 1, 3, 4]]
    )


@pytest.mark.parametrize(
    "override",
    [
        {"round_assignments": []},
        {"round_assignments": [BLOCKS[0], [BLOCKS[1][0]]]},
        {"round_assignments": [BLOCKS[0], [[0, 0], [0]]]},
        {"round_assignments": [BLOCKS[0], [[0, 0], [False, 1]]]},
        {"round_assignments": [BLOCKS[0], puw.quantity(BLOCKS[1], "ps")]},
        {"round_assignments": [BLOCKS[0], np.ma.array(BLOCKS[1], mask=True)]},
        {"parent_frames": [[0, 2], [0, 1]]},
        {"parent_frames": [[[0, 0], [0, 1]], PARENTS[1]]},
        {"parent_frames": [[[1, 1], [0, 1]], PARENTS[1]]},
        {"parent_frames": [[[2, 2], [0, 1]], PARENTS[1]]},
        {"parent_frames": [PARENTS[0], [[2, 4], [1, 2]]]},
        {"parent_frames": [PARENTS[0], [[2, 2], [1, -1]]]},
        {"parent_frames": [PARENTS[0], [[2, True], [1, 2]]]},
        {"parent_frames": np.array(PARENTS, dtype=float)},
        {"parent_frames": puw.quantity(PARENTS, "ps")},
    ],
)
def test_invalid_rounds_and_maps_are_rejected(override):
    with pytest.raises(lmt.ArgumentError):
        example(**override)


def test_continuation_has_no_restart_parents():
    with pytest.raises(lmt.ArgumentError):
        discover(
            [[[0, 1]], [[1, 2]]], continuous=True, n_basins=3, parent_frames=[[[0, 1]]]
        )


@pytest.mark.parametrize("bad_id", [-1, True, 2.0, 6])
def test_bad_trace_inputs(bad_id):
    with pytest.raises(lmt.ArgumentError):
        trace(example(), segment_id=bad_id)
    with pytest.raises(lmt.ArgumentError):
        trace(lmt.diagnostics.basin_discovery([[0, 1]], n_basins=2), segment_id=0)
