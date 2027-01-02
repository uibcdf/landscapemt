"""Join confirmed visits to the full states available for propagation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_source_indices
from .discovery import BasinDiscovery, basin_discovery


@dataclass(frozen=True, eq=False)
class RestartCandidates:
    """One row per confirmed visit, in the order of discovery.visits.

    next_frames gives the first saved frame at or after confirmation, or
    -1 if the record ends first. eligible requires uninterrupted membership
    through that frame. first marks all visits tied for a new discovery.
    """

    discovery: BasinDiscovery
    next_frames: np.ndarray
    eligible: np.ndarray
    first: np.ndarray
    metadata: dict[str, Any]

    @property
    def source_indices(self):
        """Usable (segment, frame) pairs, including returns."""
        return np.column_stack(
            (self.discovery.visits[self.eligible, 0], self.next_frames[self.eligible])
        )


@signal(tags=["diagnostics"])
@arg_digest()
def restart_candidates(
    assignments: Any,
    *,
    source_indices: Any,
    n_basins: int,
    min_dwell: int = 3,
    initially_visited: Any = None,
    skip_digestion: bool = False,
) -> RestartCandidates:
    """Find the first saved state still inside each confirmed visit.

    Supply an uninterrupted segment per row, with the launch in column
    zero. Source pairs reference those row and column numbers. Supply
    only complete, post-launch states. Grids can differ by segment.
    Use -1 for an observed point outside the basins. Split at missing
    observations or stochastic restarts. A return after an exit cannot
    rescue a previous visit. Earlier saved states receive no credit.
    """
    sources = digest_source_indices(source_indices)
    if (
        np.any(sources[:, 0] < 0)
        or np.any(sources[:, 0] >= len(assignments))
        or np.any(sources[:, 1] == 0)
        or np.any(sources[:, 1] >= assignments.shape[1])
        or len(np.unique(sources, axis=0)) != len(sources)
    ):
        _invalid(
            "source_indices", "distinct post-launch segment and frame pairs in range"
        )
    result = basin_discovery(
        assignments,
        n_basins=n_basins,
        min_dwell=min_dwell,
        initially_visited=initially_visited,
    )
    visits = result.visits
    frames = np.full(len(visits), -1, dtype=np.int64)
    usable = np.zeros(len(visits), dtype=bool)
    for i, row in enumerate(assignments):
        indices = np.flatnonzero(visits[:, 0] == i)
        saved = np.sort(sources[sources[:, 0] == i, 1])
        positions = np.searchsorted(saved, visits[indices, 3])
        inside = positions < len(saved)
        indices = indices[inside]
        frames[indices] = saved[positions[inside]]
        # Every change, including an exit to -1, ends the current visit.
        changes = np.flatnonzero(row[1:] != row[:-1]) + 1
        end = np.append(changes, len(row))
        usable[indices] = (
            frames[indices]
            < end[np.searchsorted(changes, visits[indices, 3], side="right")]
        )
    first = result.first_confirmation[visits[:, 1]] == visits[:, 3]
    for array in (frames, usable, first):
        array.setflags(write=False)
    return RestartCandidates(
        result,
        frames,
        usable,
        first,
        {
            "attribution": record("landscapemt.diagnostics.restart_candidates", ()),
        },
    )
