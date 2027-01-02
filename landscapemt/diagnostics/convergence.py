"""Convergence of explicit basin populations on ordered observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._private.smonitor import ArgumentError
from ..equilibrium.profiles import BasinPopulationsResult, _jackknife_basins


@dataclass(frozen=True)
class BasinConvergence:
    """Cumulative fractions and block jackknife standard errors for one run."""

    source_indices: np.ndarray
    cumulative_weight: np.ndarray
    populations: dict[str, np.ndarray]
    unassigned_fraction: np.ndarray
    population_std_by_blocks: dict[int, dict[str, float] | None]


@signal(tags=["diagnostics"])
@arg_digest()
def basin_convergence(
    result: BasinPopulationsResult,
    *,
    block_counts: tuple[int, ...] = (2, 5, 10),
    skip_digestion: bool = False,
) -> tuple[BasinConvergence, ...]:
    """Track populations from an ordered `basin_populations` result.

    Pass each continuous segment as a separate trajectory to the estimator.
    Each trace restarts at its first frame. Fractions include unassigned
    weight in the denominator and are NaN before the first positive weight.
    For each requested count, split that run into contiguous, nearly equal
    blocks. A missing error (None) indicates too few frames or a zero-mass
    leave-one-block-out sample. Inspect several block sizes and independent
    traces before drawing conclusions about convergence.
    """
    if not isinstance(result, BasinPopulationsResult):
        raise ArgumentError(
            extra={"argument": "result", "requirement": "a basin_populations result"}
        )
    meta = result.metadata
    traces = []
    start = 0
    for length in meta["trajectory_lengths"]:
        sl = slice(start, start + length)
        start += length
        source = meta["source_indices"][sl]
        if not np.all(source[:, 0] == source[0, 0]):
            raise ArgumentError(
                extra={
                    "argument": "result",
                    "requirement": "one source trajectory per input segment",
                }
            )
        ids = result.assignments[sl]
        weights = meta["sample_weights"][sl]
        total = np.cumsum(weights)

        def cumulative(state):
            numerator = np.cumsum(np.where(ids == state, weights, 0.0))
            return np.divide(
                numerator, total, out=np.full(length, np.nan), where=total > 0
            )

        errors = {}
        for count in block_counts:
            errors[count] = None
            if count <= length:
                errors[count], _, _, _ = _jackknife_basins(
                    np.array_split(ids, count),
                    np.array_split(weights, count),
                    result.basin_names,
                    meta["reference_basin"],
                    meta["kT"],
                )
        traces.append(
            BasinConvergence(
                source_indices=source.copy(),
                cumulative_weight=total,
                populations={
                    name: cumulative(i) for i, name in enumerate(result.basin_names)
                },
                unassigned_fraction=cumulative(-1),
                population_std_by_blocks=errors,
            )
        )
    return tuple(traces)
