"""Observed passages between sustained endpoint visits in discrete trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .network import StateTrajectory, _prepare_trajectories


@dataclass(frozen=True)
class Passage:
    """A change of committed endpoint in one uninterrupted segment.

    All positions are zero-based columns of trajectories[trajectory_index].
    Departure is the last observation in the qualifying source visit.
    Arrival is the first observation of the qualifying target visit.
    Confirmation is the final observation needed to certify that arrival.
    Route lists the labels from departure through arrival with consecutive
    duplicates removed. Its first and last labels give the direction.
    """

    trajectory_index: int
    departure: int
    arrival: int
    confirmation: int
    route: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class ObservedPassages:
    """Passages in input order, source snapshots and labels after gap handling.

    Index trajectories[i].structure_indices with a passage's columns to
    recover the original frames. Multiply a difference in columns by dt
    for elapsed time. Structure identifiers need not be consecutive.
    """

    passages: tuple[Passage, ...]
    trajectories: tuple[StateTrajectory, ...]
    state_ids: tuple[np.ndarray, ...]
    dt: Any
    metadata: dict[str, Any]


def _scan(row, index, endpoints, dwell):
    # Work on contiguous runs. A gap must reset even when shorter than dwell.
    starts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1]
    labels = row[starts]
    ends = np.r_[starts[1:], len(row)] - 1
    qualified = ((labels == endpoints[0]) | (labels == endpoints[1])) & (
        ends - starts + 1 >= dwell
    )
    previous = None
    for k in np.flatnonzero(qualified | (labels < 0)):
        if labels[k] < 0:
            previous = None
            continue
        if previous is not None and labels[previous] != labels[k]:
            arrival = int(starts[k])
            yield Passage(
                trajectory_index=index,
                departure=int(ends[previous]),
                arrival=arrival,
                confirmation=arrival + dwell - 1,
                route=tuple(map(int, labels[previous : k + 1])),
            )
        previous = k


@signal(tags=["kinetics"])
@arg_digest()
def extract_passages(
    trajectories: Sequence[StateTrajectory],
    *,
    endpoints: Sequence[int],
    dt: Any = None,
    min_dwell: int = 1,
    unassigned: str | int | None = None,
    skip_digestion: bool = False,
) -> ObservedPassages:
    """Trace both directions between two distinct nonnegative state IDs.

    Provide separate StateTrajectory objects for restarts and independent
    segments. Supply one positive saved interval dt (time quantity or
    reduced scalar) or regular times for every run. The interval must be
    common to all runs. Missing slots in gap_mask break continuity. For
    observed -1 labels specify unassigned="gap" or a fresh state ID.

    Require min_dwell consecutive observations at each endpoint, including
    the first visit. A new qualifying visit to the same endpoint replaces
    the previous departure. Shorter excursions stay in the observed route.
    Incomplete passages are omitted. An empty tuple means no complete
    passage was observed. Counts alone give neither rates nor TPT fluxes.
    """
    if len(endpoints) != 2 or endpoints[0] == endpoints[1]:
        _invalid("endpoints", "two distinct nonnegative state IDs")
    runs, rows, step = _prepare_trajectories(trajectories, dt, unassigned)
    return ObservedPassages(
        passages=tuple(
            event
            for i, row in enumerate(rows)
            for event in _scan(row, i, endpoints, min_dwell)
        ),
        trajectories=tuple(runs),
        state_ids=tuple(rows),
        dt=step,
        metadata={
            "endpoints": tuple(map(int, endpoints)),
            "min_dwell": min_dwell,
            "unassigned": unassigned,
            "attribution": record("landscapemt.kinetics.extract_passages", ()),
        },
    )
