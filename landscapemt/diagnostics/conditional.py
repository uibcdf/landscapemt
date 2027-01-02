"""Inspect a second coordinate within shared regions of a sampled coordinate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_int
from ..equilibrium.profiles import BasinPopulationsResult


@dataclass(frozen=True, eq=False)
class ConditionalPopulations:
    """Conditional basin fractions by group (rows) and conditioning region (columns).

    Each entry in populations is one outcome basin. Unassigned outcomes
    remain in the denominator. Unsupported cells have NaN fractions.
    Effective sample size measures weight concentration within a cell.
    """

    group_ids: np.ndarray
    condition_names: tuple[str, ...]
    populations: dict[str, np.ndarray]
    unassigned_fraction: np.ndarray
    counts: np.ndarray
    effective_sample_size: np.ndarray
    supported: np.ndarray
    outside_counts: np.ndarray
    metadata: dict[str, Any]

    def _row(self, group):
        rows = np.flatnonzero(self.group_ids == digest_int(group, "group"))
        if not rows.size:
            _invalid("group", "an observed group ID")
        return int(rows[0])

    def total_variation(self, first: int, second: int) -> np.ndarray:
        """Compare two group IDs within each condition, including unassigned mass.

        Entries are NaN wherever either group lacks support. A distance of
        zero indicates agreement on these categories at this resolution.
        """
        i, j = self._row(first), self._row(second)
        difference = abs(self.unassigned_fraction[i] - self.unassigned_fraction[j])
        for fractions in self.populations.values():
            difference += abs(fractions[i] - fractions[j])
        return 0.5 * difference

    def sources(self, group: int, condition: str) -> np.ndarray:
        """Return all (trajectory, frame) pairs counted in one cell, in input order."""
        row = self._row(group)
        if not isinstance(condition, str) or condition not in self.condition_names:
            _invalid("condition", "a conditioning basin name")
        col = self.condition_names.index(condition)
        keep = (self.metadata["groups"] == self.group_ids[row]) & (
            self.metadata["condition_indices"] == col
        )
        return self.metadata["source_indices"][keep]


@signal(tags=["diagnostics"])
@arg_digest()
def conditional_populations(
    result: BasinPopulationsResult,
    *,
    given: BasinPopulationsResult,
    groups: Any = None,
    min_count: int = 1,
    min_effective_count: int = 1,
    skip_digestion: bool = False,
) -> ConditionalPopulations:
    """Compare observed basin populations within common conditioning regions.

    Supply two basin_populations results in identical, unique source order.
    For example, use psi basins as result and phi intervals as given. The
    outcome result supplies all weights. The conditioning result must be
    unweighted or use the same weights. Samples outside every conditioning
    region are counted separately. Unassigned outcomes remain a category.

    Use one nonnegative integer group ID per row, e.g. starting basin or
    generating window. The default is the source trajectory ID. A cell needs
    positive total weight, at least min_count rows and a weight-based
    effective sample size of at least min_effective_count. Neither threshold
    checks serial independence. Compare independent runs and resolutions
    before attributing disagreement to a hidden slow coordinate.
    """
    for name, item in (("result", result), ("given", given)):
        if not isinstance(item, BasinPopulationsResult):
            _invalid(name, "a basin_populations result")
        if len(set(item.basin_names)) != len(item.basin_names):
            _invalid(name, "distinct basin names")
    sources = result.metadata["source_indices"]
    if not np.array_equal(sources, given.metadata["source_indices"]):
        _invalid("given", "the same source pairs in the same order as result")
    n = len(sources)
    if len(np.unique(sources, axis=0)) != n:
        _invalid("source_indices", "unique (trajectory, frame) pairs")
    if groups is None:
        groups = sources[:, 0]
        if np.any(groups < 0):
            _invalid("groups", "nonnegative trajectory IDs or explicit groups")
    if groups.shape != (n,):
        _invalid("groups", "one group ID per observation")
    weights = result.metadata["sample_weights"]
    if given.metadata["weighted"] and not np.array_equal(
        weights, given.metadata["sample_weights"]
    ):
        _invalid("given", "unweighted assignments or the same weights as result")

    group_ids, rows = np.unique(groups, return_inverse=True)
    shape = len(group_ids), len(given.basin_names)
    size = shape[0] * shape[1]
    inside = given.assignments >= 0
    outside = np.bincount(rows[~inside], minlength=shape[0])
    cells = rows[inside] * shape[1] + given.assignments[inside]
    counts = np.bincount(cells, minlength=size)

    # Scale separately in each cell before squaring to handle unequal
    # weight scales without changing its fractions or effective count.
    w = weights[inside]
    peak = np.zeros(size)
    np.maximum.at(peak, cells, w)
    scale = peak[cells]
    np.divide(w, scale, out=w, where=scale > 0)
    total = np.bincount(cells, weights=w, minlength=size)
    squares = np.bincount(cells, weights=w**2, minlength=size)
    ess = np.divide(total**2, squares, out=np.zeros(size), where=squares > 0)
    supported = (total > 0) & (counts >= min_count) & (ess >= min_effective_count)

    # Slot zero is the explicit remainder (assignment -1).
    width = len(result.basin_names) + 1
    codes = cells * width + (result.assignments[inside] + 1)
    mass = np.bincount(codes, weights=w, minlength=size * width).reshape(size, width)
    fractions = np.divide(
        mass, total[:, None], out=np.full(mass.shape, np.nan), where=supported[:, None]
    ).reshape(*shape, width)
    return ConditionalPopulations(
        group_ids=group_ids,
        condition_names=given.basin_names,
        populations={
            name: fractions[:, :, i] for i, name in enumerate(result.basin_names, 1)
        },
        unassigned_fraction=fractions[:, :, 0],
        counts=counts.reshape(shape),
        effective_sample_size=ess.reshape(shape),
        supported=supported.reshape(shape),
        outside_counts=outside,
        metadata={
            "source_indices": sources.copy(),
            "groups": groups.copy(),
            "condition_indices": given.assignments.copy(),
            "weight_source": result.metadata["weight_source"],
            "min_count": min_count,
            "min_effective_count": min_effective_count,
            "attribution": record(
                "landscapemt.diagnostics.conditional_populations", ()
            ),
        },
    )
