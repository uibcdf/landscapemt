"""Compare observations between committed endpoints with an independent scan."""

from itertools import product

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.kinetics import Passage, StateTrajectory, extract_passages


def test_sustained_returns_short_contacts_and_original_frames():
    # A short 7, a new sustained 2, a short 7 and a short 2 precede arrival.
    states = [2, 2, 7, 2, 2, 3, 7, 2, 7, 7, 7, 3, 2, 2, 7]
    ids = np.arange(50, 50 + 3 * len(states), 3)
    run = StateTrajectory("a", states, ids, times=puw.quantity(ids * 2, "fs"))
    result = extract_passages([run], endpoints=(7, 2), min_dwell=2)
    assert result.passages == (
        Passage(0, 4, 8, 9, (2, 3, 7, 2, 7)),
        Passage(0, 10, 12, 13, (7, 3, 2)),
    )
    assert puw.get_value(result.dt, to_unit="ps") == pytest.approx(0.006)
    assert result.metadata["attribution"]["operation"] == (
        "landscapemt.kinetics.extract_passages"
    )
    states[4] = 6
    ids[:] = 0
    segment = result.trajectories[0]
    assert segment.states[4] == 2 and segment.structure_indices[8] == 74
    assert not result.state_ids[0].flags.writeable
    assert not segment.structure_indices.flags.writeable


def test_segments_gaps_and_unassigned_are_distinct():
    a = StateTrajectory("t", [0, 0], [1, 2], segment_id=0)
    b = StateTrajectory(
        "t",
        [1, 1, 4, 0, 0, -1, 1, 1],
        range(8),
        gap_mask=[False, False, True, False, False, False, False, False],
        segment_id=1,
    )
    options = dict(endpoints=[0, 1], dt="2 ps", min_dwell=2)
    with pytest.raises(lmt.ArgumentError, match="unassigned"):
        extract_passages([a, b], **options)
    assert not extract_passages([a, b], unassigned="gap", **options).passages
    result = extract_passages([a, b], unassigned=3, **options)
    assert result.passages == (Passage(1, 4, 6, 7, (0, 3, 1)),)
    assert result.trajectories[1].states[5] == -1
    assert list(result.state_ids[1]) == [1, 1, -1, 0, 0, 3, 1, 1]


def _reference(row, dwell):
    # A frame-by-frame sliding window, independent of the run-length algorithm.
    last = None
    for i, state in enumerate(row):
        if state == -1:
            last = None
        first = i + 1 - dwell
        if state not in (0, 1) or first < 0 or row[first : i + 1] != (state,) * dwell:
            continue
        if last is not None and row[last] != state:
            route = tuple(
                row[j]
                for j in range(last, first + 1)
                if j == last or row[j] != row[j - 1]
            )
            yield last, first, i, route
        last = i


@pytest.mark.parametrize("dwell", [1, 2, 3])
def test_all_six_frame_sequences(dwell):
    runs = [
        StateTrajectory(i, row, range(6))
        for i, row in enumerate(product((-1, 0, 1, 2), repeat=6))
    ]
    result = extract_passages(
        runs, endpoints=[0, 1], dt=1, min_dwell=dwell, unassigned="gap"
    )
    assert result.passages == tuple(
        Passage(i, *event)
        for i, run in enumerate(runs)
        for event in _reference(run.states, dwell)
    )


@pytest.mark.parametrize(
    "patch",
    [
        {"endpoints": [1]},
        {"endpoints": [1, 1]},
        {"endpoints": [1, 2, 3]},
        {"endpoints": [-1, 2]},
        {"endpoints": [True, 2]},
        {"endpoints": [1.5, 2]},
        {"min_dwell": 0},
        {"min_dwell": True},
        {"dt": None},
        {"dt": -1},
        {"unassigned": 1},
        {"trajectories": []},
    ],
)
def test_invalid_inputs(patch):
    run = StateTrajectory("id", [1, 2], [8, 9])
    args = dict(trajectories=[run], endpoints=(1, 2), dt=1)
    with pytest.raises(lmt.ArgumentError):
        extract_passages(**(args | patch))


def test_incompatible_clocks_and_duplicate_ids():
    a = StateTrajectory("a", [5, 1], [0, 1], times=puw.quantity([0, 3], "ps"))
    b = StateTrajectory("b", [5, 1], [0, 1], times=puw.quantity([1, 3], "ps"))
    with pytest.raises(lmt.ArgumentError):
        extract_passages([a, a], endpoints=[1, 5])
    with pytest.raises(lmt.ArgumentError):
        extract_passages([a, b], endpoints=[1, 5])
    with pytest.raises(lmt.UnitContractError):
        extract_passages([a], endpoints=[1, 5], dt=3)
    assert not extract_passages([a], endpoints=[1, 9]).passages
