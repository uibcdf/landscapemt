"""Stable periodic cell labels for selecting molecular starting frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude


@dataclass(frozen=True, eq=False)
class AngularCells:
    """One cell ID and the corresponding zero-based bin indices per input row."""

    cells: np.ndarray
    bin_indices: np.ndarray
    n_bins: int
    metadata: dict[str, Any]


@signal(tags=["sampling"])
@arg_digest()
def assign_angular_cells(
    angles: Any, *, n_bins: int, skip_digestion: bool = False
) -> AngularCells:
    """Partition one or more periodic angles on a fixed full-turn grid.

    Supply a nonempty quantity in degrees or radians with shape (frames,)
    or (frames, angles). Each axis has n_bins equal bins, numbered from
    zero in the direction of increasing angle. Bin zero is centered at
    zero. The lower edge is inclusive. In turns, the tolerance for an
    exact edge is eight times float64 machine epsilon.

    Cell IDs encode bin indices in base n_bins, last angle varying fastest.
    IDs stay fixed as more frames arrive. Only the supplied rows are stored.
    The grid must fit nonnegative int64 IDs and allow distinct bin edges
    at the stated precision. Pass result.cells to select_adaptive_frames
    with source pairs in the same order.
    """
    values = _magnitude(angles, "angles", "degree", angular=True)
    if values.ndim not in (1, 2) or not values.size:
        _invalid("angles", "a nonempty vector or matrix with one row per frame")
    if values.ndim == 1:
        values = values[:, None]
    axes = values.shape[1]
    tolerance = 8 * np.finfo(np.float64).eps
    if n_bins >= 0.5 / tolerance or axes > 63 or n_bins**axes > 2**63:
        _invalid("n_bins", "resolvable angular bins with cell IDs fitting int64")

    # Scale to turns before snapping edges to absorb unit conversion roundoff.
    scaled = (values % 360.0) / 360.0 * n_bins + 0.5
    nearest = np.rint(scaled)
    on_edge = np.abs(scaled - nearest) <= tolerance * n_bins
    indices = np.floor(np.where(on_edge, nearest, scaled)).astype(np.int64) % n_bins
    cells = np.zeros(len(values), dtype=np.int64)
    for column in indices.T:
        cells *= n_bins
        cells += column
    indices.setflags(write=False)
    cells.setflags(write=False)
    return AngularCells(
        cells=cells,
        bin_indices=indices,
        n_bins=n_bins,
        metadata={
            "attribution": record("landscapemt.sampling.assign_angular_cells", ())
        },
    )
