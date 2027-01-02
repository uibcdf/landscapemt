"""Read complete segments from a single-target WESTPA v7 recycling archive."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_int


@dataclass(frozen=True, eq=False)
class WestpaIteration:
    """Original zero-based segment IDs. Negative parent IDs mean new starts."""

    number: int
    weights: np.ndarray
    parents: np.ndarray
    contributors: tuple[np.ndarray, ...]
    endpoints: np.ndarray
    progress: Any

    @property
    def recycled(self):
        return np.flatnonzero(self.endpoints == 3)


@dataclass(frozen=True, eq=False)
class WestpaArchive:
    """All complete iterations in order. A final pending row may be present."""

    iterations: tuple[WestpaIteration, ...]
    target: str
    target_coordinate: Any
    pending_iteration: int | None
    metadata: dict[str, Any]

    @property
    def arrivals(self):
        """Recycled probability per complete interval, including all zeros."""
        return np.array([it.weights[it.recycled].sum() for it in self.iterations])

    def trace(self, iteration, segment):
        """Follow the surviving coordinate parent through splits and merges."""
        i = digest_int(iteration, "iteration", 1)
        j = digest_int(segment, "segment")
        if i > len(self.iterations) or j >= len(self.iterations[i - 1].parents):
            _invalid("segment", "an existing completed segment")
        rows = []
        while j >= 0:
            rows.append((i, j))
            j = int(self.iterations[i - 1].parents[j])
            i -= 1
        return tuple(reversed(rows))


def _check(condition, requirement):
    if not condition:
        _invalid("archive_file", requirement)


def _recycling(group, previous):
    hits = previous.recycled
    if "new_weights" not in group:
        _check(not len(hits), "next-iteration records for recycled segments")
        return
    records = group["new_weights/index"][:]
    _check(
        np.all(records["source_type"] == 0) and np.all(records["target_state_id"] == 0),
        "only recycled weights into a single target",
    )
    ordered = records[np.argsort(records["prev_seg_id"])]
    _check(
        np.array_equal(ordered["prev_seg_id"], hits)
        and np.allclose(ordered["weight"], previous.weights[hits], rtol=1e-11, atol=0),
        "matching endpoint identities and recycled weights",
    )


def _balance(previous, weights, graph, sizes):
    """Each connected set of split/merge links must conserve its own mass."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _check(
        np.all(graph >= 0),
        "explicit preceding weight contributors after initialization",
    )
    n = len(weights)
    size = n + len(previous.weights)
    edges = (np.repeat(np.arange(n), sizes), graph + n)
    links = coo_matrix((np.ones(len(graph)), edges), shape=(size, size))
    count, groups = connected_components(links, directed=False)
    incoming = np.bincount(groups[n:], weights=previous.weights, minlength=count)
    outgoing = np.bincount(groups[:n], weights=weights, minlength=count)
    _check(
        np.allclose(incoming, outgoing, rtol=1e-11, atol=0),
        "conserved probability in each split and merge group",
    )


def _segments(group, rows, i, previous, unit):
    coords = group["pcoord"][:]
    parents = rows["parent_id"].astype(np.int64)
    weights = rows["weight"].astype(float)
    endpoints = rows["endpoint_type"]
    _check(
        coords.ndim == 3
        and coords.shape[0] == len(rows)
        and coords.shape[1] >= 2
        and coords.shape[2] == 1
        and np.isfinite(coords).all(),
        "one finite progress coordinate with both endpoints",
    )
    _check(
        np.isfinite(weights).all()
        and np.all(weights >= 0)
        and abs(weights.sum() - 1) < 1e-12,
        "unit total probability in every iteration",
    )
    _check(np.isin(endpoints, [1, 2, 3]).all(), "complete classified endpoints")
    graph = group["wtgraph"][:]
    sizes = rows["wtg_n_parents"].astype(np.int64)
    offsets = rows["wtg_offset"]
    _check(
        graph.ndim == 1
        and graph.dtype.kind == "i"
        and np.all(sizes > 0)
        and sizes.sum() == len(graph)
        and np.array_equal(offsets, sizes.cumsum() - sizes),
        "contiguous contributor spans",
    )
    n = 0 if previous is None else len(previous.parents)
    _check(
        np.all(parents < n) and np.all(graph < n), "valid parent and contributor IDs"
    )
    if previous is not None:
        _balance(previous, weights, graph, sizes)
        keep = parents >= 0
        # After a split another copy of the same parent can be merged.
        _check(
            np.all(previous.endpoints[parents[keep]] != 3),
            "no continuation through a recycled endpoint",
        )
        prior = puw.get_value(previous.progress, to_unit=unit)
        precision = group["pcoord"].scaleoffset
        tol = 1e-6 if precision is None else 10.0 ** (-precision)
        _check(
            np.allclose(coords[keep, 0], prior[parents[keep], -1], rtol=0, atol=tol),
            "progress continuity at the saved precision",
        )
    for a in (weights, parents, graph, endpoints):
        a.setflags(write=False)
    contributors = tuple(np.split(graph, sizes.cumsum()[:-1]))
    return WestpaIteration(
        i, weights, parents, contributors, endpoints, puw.quantity(coords, unit)
    )


@signal(tags=["rare_events"])
@arg_digest()
@dep_digest("h5py")
def read_westpa(
    archive_file, *, progress_unit: str, skip_digestion: bool = False
) -> WestpaArchive:
    """Read a local v7 archive with one fixed target and one progress axis.

    Supply the original progress unit, including 'dimensionless' for reduced
    coordinates. Check every recycled endpoint against next-iteration weights.
    Require the pending group that closes the last recycling interval. Keep
    only completed iterations. No WESTPA runtime or simulation is started.
    """
    import h5py

    if not isinstance(progress_unit, str) or not progress_unit.strip():
        _invalid("progress_unit", "the recorded progress coordinate unit")
    complete = []
    with h5py.File(archive_file, "r") as archive:
        _check(archive.attrs.get("west_file_format_version") == 7, "WESTPA v7")
        groups = archive["iterations"]
        pending = int(archive.attrs["west_current_iteration"])
        digits = int(archive.attrs.get("west_iter_prec", 8))
        _check(
            1 <= digits <= 20 and len(groups) == pending and pending >= 2,
            "complete iterations and one pending group",
        )
        for i in range(1, pending + 1):
            key = f"iter_{i:0{digits}d}"
            _check(key in groups, "consecutive iterations")
            group = groups[key]
            _check(group.attrs["n_iter"] == i, "matching iteration number")
            names = group["tstates/index"][:]
            location = group["tstates/pcoord"][:]
            _check(
                len(names) == 1
                and location.shape == (1, 1)
                and np.isfinite(location).all(),
                "one target",
            )
            label = names[0][0].decode()
            if i == 1:
                target, point = label, location[0]
            else:
                _check(
                    label == target and np.array_equal(point, location[0]),
                    "a fixed target",
                )
                _recycling(group, complete[-1])
            rows = group["seg_index"][:]
            _check(len(rows) > 0, "nonempty segment tables")
            if i == pending:
                _check(np.all(rows["status"] == 1), "one final pending iteration")
                break
            _check(np.all(rows["status"] == 2), "complete segment tables")
            complete.append(
                _segments(
                    group, rows, i, complete[-1] if complete else None, progress_unit
                )
            )
    return WestpaArchive(
        tuple(complete),
        target,
        puw.quantity(point, progress_unit),
        pending,
        dict(
            format_version=7,
            attribution=record(
                "landscapemt.rare_events.read_westpa", (f"h5py:{h5py.__version__}",)
            ),
        ),
    )
