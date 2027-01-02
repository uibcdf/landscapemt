"""Measure discovery at a fixed observation cadence across separate segments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid


@dataclass(frozen=True, eq=False)
class BasinDiscovery:
    """Coverage per saved column and a ledger of confirmed entries.

    first_confirmation gives one column per basin, zero for prior visits and
    -1 for basins still missing. Each visits row lists segment, basin, entry
    column and confirmation column. Initial copies are excluded from visits.

    For campaigns, pending_visits lists segment, basin, entry, first
    internal boundary and outcome for entries still awaiting confirmation
    there. A positive outcome gives the eventual confirmation column,
    zero an observed exit before confirmation and -1 incomplete follow-up.
    For single rounds there is no boundary ledger.
    """

    coverage: np.ndarray
    first_confirmation: np.ndarray
    visits: np.ndarray
    n_discoveries: int
    n_revisits: int
    metadata: dict[str, Any]
    pending_visits: np.ndarray | None = None
    parent_frames: np.ndarray | None = None


def _check_labels(labels, n_basins, field):
    if labels.shape[-1] < 2 or labels.max() >= n_basins:
        _invalid(field, "a launch, observations and labels below n_basins")


@signal(tags=["diagnostics"])
@arg_digest()
def basin_discovery(
    assignments: Any,
    *,
    n_basins: int,
    min_dwell: int = 3,
    initially_visited: Any = None,
    skip_digestion: bool = False,
) -> BasinDiscovery:
    """Count dwell-qualified entries, separately for each continuous path.

    Supply an integer matrix of synchronized segments by saved frames.
    Column zero contains the starting structures. Subsequent columns must
    have a common, uninterrupted stride. Use labels 0 through n_basins-1
    and -1 for an observed point outside all basins. Split paths at gaps.

    A visit requires a change of label followed by min_dwell consecutive
    observations in the new basin, including the entry frame. Its credit
    arrives at the last required observation. A starting copy and its
    uninterrupted residence never earn credit. Supply initially_visited
    as the IDs already confirmed before this round, including any known
    initial basins. For continuous extensions keep the entire path so a
    pending dwell can span the boundary. Never join reseeded segments.
    """
    _check_labels(assignments, n_basins, "assignments")
    return _discover(
        assignments,
        n_basins,
        min_dwell,
        initially_visited,
        len(assignments),
        "basin_discovery",
        {},
    )


def _check_parents(parent_frames, blocks, paths, continuous):
    if continuous or parent_frames.shape != (len(blocks) - 1, paths, 2):
        _invalid(
            "parent_frames", "one (segment, frame) per restarted path after the pilot"
        )
    for r, parents in enumerate(parent_frames, 1):
        for slot, (segment, frame) in enumerate(parents):
            source_round, source_slot = divmod(int(segment), paths)
            if source_round >= r or not 1 <= frame < blocks[source_round].shape[1]:
                _invalid(
                    "parent_frames", "an observed frame in a completed earlier round"
                )
            if blocks[source_round][source_slot, frame] != blocks[r][slot, 0]:
                _invalid("parent_frames", "matching source and child launch labels")
    parent_frames.setflags(write=False)


@signal(tags=["diagnostics"])
@arg_digest()
def campaign_discovery(
    round_assignments: Any,
    *,
    continuous: bool,
    n_basins: int,
    min_dwell: int = 3,
    initially_visited: Any = None,
    parent_frames: Any = None,
    skip_digestion: bool = False,
) -> BasinDiscovery:
    """Score a single campaign on the clock shared by all parallel paths.

    Supply (rounds, paths, columns) integer labels at a common saved stride
    or a sequence of (paths, columns) matrices with different round lengths.
    Keep the same number of synchronized paths and omit padding.
    Include the pilot as round zero. Every round contains its launch in
    column zero and at least one new observation. Use -1 for an observation
    outside all basins. There must be no gaps within a segment.

    Use continuous=True only when paths keep their identities, positions
    and dynamics across every boundary. The repeated boundary labels must
    match. A dwell can finish in the next round. With continuous=False
    all paths restart after each round. A copied parent and its uninterrupted
    residence cannot earn a discovery, even if the parent was unconfirmed.

    For restarts, optionally provide parent_frames with shape
    (rounds - 1, paths, 2). Each pair is a segment ID and local frame
    from a completed earlier round. Frame zero is ineligible. The copied
    label must match the launch. Verify coordinate identity separately.
    Use trace_campaign_lineage to inspect one branch of this history.

    Results use elapsed saved intervals per path. Multiply positive columns
    by the number of paths and integration steps per interval to get the
    aggregate step cost. The visits segment ID is the path index for a
    continuous run or round * paths + slot for restarts. As in basin_discovery,
    zero denotes a previously known basin and -1 a missing confirmation.

    The pending_visits ledger counts an entry once at the first internal
    boundary it reaches if the campaign has yet to confirm that basin.
    A visit spanning several rounds keeps the original entry column.
    The last column gives its outcome on that path only. A launch, a
    terminal boundary and visits to known regions are excluded.
    """
    rounds, paths = len(round_assignments), len(round_assignments[0])
    widths = tuple(block.shape[1] - 1 for block in round_assignments)
    for r, block in enumerate(round_assignments):
        _check_labels(block, n_basins, "round_assignments")
        if len(block) != paths:
            _invalid("round_assignments", "the same number of paths in every round")
        if (
            continuous
            and r
            and not np.array_equal(round_assignments[r - 1][:, -1], block[:, 0])
        ):
            _invalid(
                "round_assignments", "matching boundary labels on continuous paths"
            )
    if parent_frames is not None:
        _check_parents(parent_frames, round_assignments, paths, continuous)
    if continuous:
        labels = np.concatenate(
            [round_assignments[0], *(block[:, 1:] for block in round_assignments[1:])],
            axis=1,
        )
    else:
        labels = (row for block in round_assignments for row in block)
    return _discover(
        labels,
        n_basins,
        min_dwell,
        initially_visited,
        paths,
        "campaign_discovery",
        {
            "continuous": continuous,
            "n_rounds": rounds,
            "n_paths": paths,
            "round_width": widths[0] if len(set(widths)) == 1 else None,
            "round_widths": widths,
        },
        parent_frames=parent_frames,
    )


def _discover(
    assignments,
    n_basins,
    min_dwell,
    initially_visited,
    paths,
    operation,
    metadata,
    *,
    parent_frames=None,
):
    first = np.full(n_basins, -1, dtype=np.int64)
    if initially_visited is not None:
        if initially_visited.max() >= n_basins:
            _invalid("initially_visited", "prior basin IDs below n_basins")
        first[initially_visited] = 0
    widths = metadata.get("round_widths")
    boundaries = (
        np.cumsum((0, *widths)) if widths else np.array([0, assignments.shape[1] - 1])
    )
    length = int(boundaries[-1]) + 1
    pending = []
    events = []
    for segment, labels in enumerate(assignments):
        offset = boundaries[segment // paths]
        entries = np.flatnonzero(labels[1:] != labels[:-1]) + 1
        # Each change ends the previous run and begins a possible visit.
        durations = np.diff(np.append(entries, len(labels)))
        if widths is not None and min_dwell > 1:
            # Distance to the first observation boundary at or after entry.
            elapsed_entries = offset + entries
            to_boundary = (
                boundaries[np.searchsorted(boundaries, elapsed_entries)]
                - elapsed_entries
            )
            waiting = (
                (durations > to_boundary)
                & (to_boundary + 1 < min_dwell)
                & (offset + entries + to_boundary < length - 1)
                & (labels[entries] >= 0)
            )
            for k in np.flatnonzero(waiting):
                entry, duration = entries[k], durations[k]
                elapsed = offset + entry
                if duration >= min_dwell:
                    outcome = elapsed + min_dwell - 1
                else:
                    outcome = 0 if entry + duration < len(labels) else -1
                pending.append(
                    (segment, labels[entry], elapsed, elapsed + to_boundary[k], outcome)
                )
        for entry in entries[(durations >= min_dwell) & (labels[entries] >= 0)]:
            basin = labels[entry]
            confirmed = offset + entry + min_dwell - 1
            events.append((segment, basin, offset + entry, confirmed))
            if first[basin] < 0 or confirmed < first[basin]:
                first[basin] = confirmed

    visits = np.asarray(events, dtype=np.int64).reshape(-1, 4)
    visits = visits[np.argsort(visits[:, 3], kind="stable")]
    ledger = None
    if widths is not None:
        # Any other path can already have confirmed a pending entry's basin.
        ledger = np.asarray(pending, dtype=np.int64).reshape(-1, 5)
        prior = first[ledger[:, 1]]
        ledger = ledger[(prior < 0) | (prior > ledger[:, 3])]
        ledger = ledger[np.argsort(ledger[:, 3], kind="stable")]
        ledger.setflags(write=False)
    coverage = np.bincount(first[first >= 0], minlength=length).cumsum() / n_basins
    new = int(np.count_nonzero(first > 0))
    for array in (first, visits, coverage):
        array.setflags(write=False)
    return BasinDiscovery(
        coverage=coverage,
        first_confirmation=first,
        visits=visits,
        n_discoveries=new,
        n_revisits=len(visits) - new,
        pending_visits=ledger,
        parent_frames=parent_frames,
        metadata={
            "min_dwell": min_dwell,
            **metadata,
            "attribution": record(f"landscapemt.diagnostics.{operation}", ()),
        },
    )


@dataclass(frozen=True, eq=False)
class DiscoveryProbability:
    """Success by saved frame for independent, equally long trials.

    first_confirmation and first_basin follow input row order. A miss has
    -1 in both arrays. Each row of intervals contains the lower and upper
    bounds for probability at the corresponding observation column.
    """

    first_confirmation: np.ndarray
    first_basin: np.ndarray
    n_confirmed: np.ndarray
    probability: np.ndarray
    intervals: np.ndarray
    median_confirmation: int | None
    metadata: dict[str, Any]


@signal(tags=["diagnostics"])
@arg_digest()
def discovery_probability(
    assignments: Any,
    *,
    n_basins: int,
    initially_visited: Any,
    min_dwell: int = 3,
    skip_digestion: bool = False,
) -> DiscoveryProbability:
    """Estimate the probability of reaching any new basin by each budget.

    Give one continuous path per independent trial, with a shared initial
    set of known basins, observation stride and stopping column. Include
    each starting basin in initially_visited. The first column is the
    launch. As in basin_discovery, -1 represents a point outside all
    basins. Never pad a truncated path or concatenate restarted segments.

    Count one success per trial at the first dwell-qualified confirmation
    outside the known set. Trials without a discovery stay in the denominator.
    The median is the first column with at least half the paths successful,
    or None if the budget ends sooner. All outputs use column numbers or
    dimensionless counts and probabilities.

    Two-sided 95% Clopper-Pearson intervals are pointwise for independent,
    identically distributed trials at a fixed budget. They do not account
    for selecting a budget on the same trials or for correlated descendants.
    """
    import scipy
    from scipy.stats import binomtest

    if (
        initially_visited is None
        or not np.isin(
            assignments[:, 0][assignments[:, 0] >= 0], initially_visited
        ).all()
    ):
        _invalid("initially_visited", "a common set including every starting basin")
    result = basin_discovery(
        assignments,
        n_basins=n_basins,
        initially_visited=initially_visited,
        min_dwell=min_dwell,
        skip_digestion=True,
    )
    trials, length = assignments.shape
    first = np.full(trials, -1, dtype=np.int64)
    basin = np.full(trials, -1, dtype=np.int64)
    # The shared ledger is sorted by confirmation column. Repeated visits
    # in other rows are still eligible as the first success of those trials.
    events = result.visits[result.first_confirmation[result.visits[:, 1]] > 0]
    rows, indices = np.unique(events[:, 0], return_index=True)
    first[rows] = events[indices, 3]
    basin[rows] = events[indices, 1]

    confirmed = np.bincount(first[rows], minlength=length).cumsum()
    probability = confirmed / trials
    median = np.searchsorted(probability, 0.5)
    # Evaluate the interval only when a new path succeeds.
    counts, inverse = np.unique(confirmed, return_inverse=True)
    bounds = [
        binomtest(int(k), trials).proportion_ci(confidence_level=0.95, method="exact")
        for k in counts
    ]
    intervals = np.asarray(bounds)[inverse]
    for array in (first, basin, confirmed, probability, intervals):
        array.setflags(write=False)
    return DiscoveryProbability(
        first_confirmation=first,
        first_basin=basin,
        n_confirmed=confirmed,
        probability=probability,
        intervals=intervals,
        median_confirmation=int(median) if median < length else None,
        metadata={
            "n_trials": trials,
            "initially_visited": tuple(map(int, np.unique(initially_visited))),
            "min_dwell": min_dwell,
            "confidence_level": 0.95,
            "interval": "pointwise Clopper-Pearson",
            "attribution": record(
                "landscapemt.diagnostics.discovery_probability",
                (f"scipy:{scipy.__version__}",),
            ),
        },
    )
