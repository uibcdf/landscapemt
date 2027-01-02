"""Link discrete Metabasis observations to their source molecular structures."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import digest_index_array, digest_source_indices
from .._private.smonitor import ArgumentError, UnitContractError
from ..equilibrium import BasinPopulationsResult


@dataclass(frozen=True)
class StateTrajectory:
    """One independent segment on a regular time grid, including gap slots.

    Use nonnegative integer state IDs and original structure indices. A -1 in
    states means observed but unassigned. Mark missing observations explicitly
    in gap_mask. Times, if supplied, are a time quantity or a reduced array.
    The combination of system, replica, trajectory and segment identifies a run.
    """

    trajectory_id: str | int
    states: Sequence[int] | np.ndarray
    structure_indices: Sequence[int] | np.ndarray
    times: Any = None
    gap_mask: Sequence[bool] | np.ndarray | None = None
    system_id: str | int | None = None
    replica_id: str | int | None = None
    segment_id: str | int | None = None


@dataclass(frozen=True)
class MappedTransitionNetwork:
    """Native count graph and independent snapshots of the input and sent IDs.

    The mapping describes the original graph, even if the caller later edits it.
    Retain the source map separately when saving a trajectory archive.
    """

    network: Any
    trajectories: tuple[StateTrajectory, ...]
    state_ids: tuple[np.ndarray, ...]
    metadata: dict[str, Any]

    def iter_source_pairs(self) -> Iterator[tuple[StateTrajectory, int, int]]:
        """Yield the run and both source structure indices of each original edge occurrence."""
        for run, row in zip(self.trajectories, self.state_ids, strict=True):
            for pos in np.flatnonzero((row[:-1] >= 0) & (row[1:] >= 0)):
                yield (
                    run,
                    int(run.structure_indices[pos]),
                    int(run.structure_indices[pos + 1]),
                )

    @arg_digest()
    def save_trajectory_archive(self, archive_file: str | Path) -> str:
        """Save native Metabasis trajectories and return a source binding.

        Keep the returned string and the original mapping inputs alongside
        the archive. The archive alone cannot recover molecular identities.
        This operation creates a new file and never overwrites an existing one.
        """
        self.network.save(
            archive_file,
            trajectories=self.state_ids,
            relation="identity",
            overwrite=False,
        )
        return self._archive_binding(archive_file)

    @arg_digest()
    def verify_trajectory_archive(self, archive_file: str | Path, binding: str) -> None:
        """Raise ArgumentError if the saved bytes or ordered source map changed.

        Call before joining Metabasis blocks by trajectory index and position.
        Repacking a file changes the binding even when counts agree.
        """
        if self._archive_binding(archive_file) != binding:
            _invalid(
                "binding", "the original archive and its ordered molecular source map"
            )

    def _archive_binding(self, archive_file):
        """Hash length-delimited runs in canonical units and byte order."""
        digest = hashlib.sha256(b"landscapemt.trajectory-map.v1\0")
        with archive_file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
        dt = self.network.dt
        physical = puw.is_quantity(dt)
        digest.update(b"ps" if physical else b"reduced")
        digest.update(_time_values(dt, physical, "dt").astype("<f8").tobytes())
        for run, sent in zip(self.trajectories, self.state_ids, strict=True):
            header = [
                run.system_id,
                run.replica_id,
                run.trajectory_id,
                run.segment_id,
                len(sent),
                run.times is not None,
            ]
            digest.update(
                json.dumps(header, default=int, separators=(",", ":")).encode()
            )
            for array in (run.structure_indices, run.states, sent):
                digest.update(np.ascontiguousarray(array, dtype="<i8"))
            digest.update(np.ascontiguousarray(run.gap_mask, dtype=np.bool_))
            if run.times is not None:
                times = _time_values(run.times, physical, "times")
                digest.update(np.ascontiguousarray(times, dtype="<f8"))
        return digest.hexdigest()


def _invalid(argument, requirement):
    raise ArgumentError(extra={"argument": argument, "requirement": requirement})


def _time_values(value, physical, name):
    if puw.is_quantity(value) != physical:
        raise UnitContractError(
            extra={"argument": name, "reason": "cannot mix physical and reduced times"}
        )
    if physical:
        if isinstance(value, str):
            value = puw.quantity(value)
        if not puw.check(value, dimensionality={"[T]": 1}):
            raise UnitContractError(
                extra={"argument": name, "reason": "expected a time quantity"}
            )
        value = puw.get_value(value, to_unit="ps")
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        _invalid(name, "finite numeric times")
    return a.astype(np.float64, copy=True)


@signal(tags=["kinetics"])
@arg_digest()
def state_trajectories_from_basins(
    result: BasinPopulationsResult,
    *,
    state_ids: Mapping[str, int],
    times: Any = None,
    skip_digestion: bool = False,
) -> tuple[StateTrajectory, ...]:
    """Map ordered basin assignments to state IDs without joining segments.

    Pass one input trajectory per continuous segment to `basin_populations`.
    Each segment must contain a single source trajectory ID. The segment ID
    is its zero-based position in the original input. Supply a distinct
    nonnegative integer for every basin name, including unvisited basins.
    Unassigned observations retain their frame and state -1. Split at missing
    observations before estimating populations, or use StateTrajectory
    directly for a trajectory containing explicit gap slots.

    Optional times form one vector in assignment order, in time units or
    reduced units. Each segment can have its own clock origin. Downstream
    operations check the common interval or require an explicit dt. Sample
    weights do not change the number of observations.
    """
    if not isinstance(result, BasinPopulationsResult):
        _invalid("result", "a basin_populations result")
    if state_ids.keys() != set(result.basin_names):
        _invalid("state_ids", "exactly one state ID per declared basin name")
    lookup = np.array([state_ids[name] for name in result.basin_names], dtype=np.int64)
    assignments = digest_index_array(result.assignments, "assignments", -1)
    if np.any(assignments >= len(lookup)):
        _invalid("result", "assignments within the declared basin list")
    meta = result.metadata
    source = digest_source_indices(meta.get("source_indices"))
    lengths = digest_index_array(
        meta.get("trajectory_lengths"), "trajectory_lengths", 1
    )
    if source.shape != (len(assignments), 2) or sum(map(int, lengths)) != len(
        assignments
    ):
        _invalid(
            "result", "one source pair per assignment and matching segment lengths"
        )
    if times is not None:
        physical = puw.is_quantity(times)
        times = _time_values(times, physical, "times")
        if times.shape != assignments.shape:
            _invalid("times", "one time per observation in assignment order")
        if physical:
            times = puw.quantity(times, "ps")

    assigned = assignments >= 0
    assignments[assigned] = lookup[assignments[assigned]]
    runs = []
    start = 0
    for segment, length in enumerate(lengths):
        rows = slice(start, start + length)
        origin = int(source[start, 0])
        if np.any(source[rows, 0] != origin):
            _invalid("result", "one source trajectory per input segment")
        runs.append(
            StateTrajectory(
                trajectory_id=origin,
                segment_id=segment,
                states=assignments[rows],
                structure_indices=source[rows, 1],
                times=None if times is None else times[rows],
            )
        )
        start += length
    return tuple(runs)


@signal(tags=["kinetics", "metabasis"])
@arg_digest()
@dep_digest("metabasis")
def build_transition_network(
    trajectories: Sequence[StateTrajectory],
    *,
    dt: Any = None,
    unassigned: str | int | None = None,
    skip_digestion: bool = False,
) -> MappedTransitionNetwork:
    """Count consecutive observations with Metabasis at one saved interval.

    Supply independent segments with the same dynamics and state definition.
    Provide dt in physical or reduced units, or supply times for every row.
    With dt alone the caller asserts regular sampling, including gap slots.
    Split restarts and changes of sampling schedule before calling.

    Unassigned observations require a policy. Use "gap" to break continuity
    or a fresh integer ID to keep them as a distinct state. A true gap always
    breaks continuity. All observations remain in the returned mapping.
    """
    import metabasis

    runs, rows, step = _prepare_trajectories(trajectories, dt, unassigned)
    network = metabasis.TransitionNetwork(rows, dt=step, track_microstates=True)
    provider_version = version("metabasis")
    return MappedTransitionNetwork(
        network=network,
        trajectories=tuple(runs),
        state_ids=tuple(rows),
        metadata={
            "metabasis_version": provider_version,
            "unassigned": unassigned,
            "attribution": record(
                "landscapemt.kinetics.build_transition_network",
                (f"metabasis:{provider_version}",),
            ),
        },
    )


def _prepare_trajectories(trajectories, dt, unassigned):
    """Validate timing and identity, and detach the source and effective labels."""
    if (
        not isinstance(trajectories, Sequence)
        or not trajectories
        or not all(isinstance(t, StateTrajectory) for t in trajectories)
    ):
        _invalid("trajectories", "a non-empty sequence of StateTrajectory objects")
    physical = puw.is_quantity(dt if dt is not None else trajectories[0].times)
    interval = None
    if dt is not None:
        value = _time_values(dt, physical, "dt")
        if value.ndim or value <= 0:
            _invalid("dt", "a positive scalar interval")
        interval = float(value)
    if isinstance(unassigned, int) and unassigned > np.iinfo(np.int64).max:
        _invalid("unassigned", "a state ID within int64")

    keys = set()
    runs = []
    rows = []
    for t in trajectories:
        key = (t.system_id, t.replica_id, t.trajectory_id, t.segment_id)
        if (
            t.trajectory_id is None
            or any(
                x is not None
                and (
                    not isinstance(x, (str, int, np.integer))
                    or isinstance(x, bool)
                    or not str(x).strip()
                )
                for x in key
            )
            or key in keys
        ):
            _invalid("trajectories", "distinct run identities with a trajectory ID")
        keys.add(key)
        states = digest_index_array(t.states, "states", -1)
        indices = digest_index_array(t.structure_indices, "structure_indices")
        mask = (
            np.zeros(states.size, dtype=bool)
            if t.gap_mask is None
            else np.array(t.gap_mask, copy=True)
        )
        if (
            indices.shape != states.shape
            or mask.dtype != bool
            or mask.shape != states.shape
        ):
            _invalid(
                "trajectories", "one structure index and boolean gap flag per state"
            )
        times = None
        if t.times is not None:
            times = _time_values(t.times, physical, "times")
            if times.shape != states.shape:
                _invalid("times", "one time per state including gap slots")
            if len(times) > 1:
                steps = np.diff(times)
                if interval is None:
                    interval = float(steps[0])
                if interval <= 0 or not np.allclose(steps, interval, rtol=1e-6, atol=0):
                    _invalid(
                        "times",
                        "one common positive sampling interval across all segments",
                    )
            if physical:
                times = puw.quantity(times, "ps")
        elif dt is None:
            _invalid("dt", "an explicit interval when any trajectory lacks times")

        row = states.copy()
        outside = (row == -1) & ~mask
        if np.any(outside) and unassigned is None:
            _invalid(
                "unassigned", "'gap' or a distinct integer state for unassigned frames"
            )
        if isinstance(unassigned, int):
            if np.any(states == unassigned):
                _invalid("unassigned", "an ID distinct from all input states")
            row[outside] = unassigned
        row[mask] = -1
        for a in (states, indices, mask, row):
            a.setflags(write=False)
        runs.append(
            replace(
                t, states=states, structure_indices=indices, times=times, gap_mask=mask
            )
        )
        rows.append(row)

    if interval is None:
        _invalid("dt", "an explicit interval for single-frame trajectories")
    if not any(np.any(row >= 0) for row in rows):
        _invalid("trajectories", "at least one observed state")
    step = puw.quantity(interval, "ps") if physical else interval
    return runs, rows, step
