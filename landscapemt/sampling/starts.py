"""Select parents for separate trajectory segments from an eligible frame pool."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_index_array


@dataclass(frozen=True, eq=False)
class StartingFrameSelection:
    """A draw without replacement and the eligible pool in its original order.

    indices gives row numbers in candidate_sources, in draw order. Each
    inclusion_probabilities entry applies to one candidate, marginalizing
    over any random allocation of leftover slots to strata.
    """

    candidate_sources: np.ndarray
    strata: np.ndarray | None
    indices: np.ndarray
    inclusion_probabilities: np.ndarray
    seed: int
    metadata: dict[str, Any]

    @property
    def source_indices(self) -> np.ndarray:
        """Return the chosen (trajectory, frame) pairs in child order."""
        return self.candidate_sources[self.indices]


def _allocate(sizes, n_starts, rng):
    """Fill strata evenly, then draw any remaining slots without favoring low IDs."""
    counts = np.zeros_like(sizes)
    remaining = n_starts
    while remaining:
        active = np.flatnonzero(counts < sizes)
        per_stratum = remaining // len(active)
        if not per_stratum:
            expected = counts.astype(float)
            expected[active] += remaining / len(active)
            counts[rng.choice(active, remaining, replace=False)] += 1
            return counts, expected / sizes
        counts = np.minimum(counts + per_stratum, sizes)
        remaining = n_starts - counts.sum()
    return counts, counts / sizes


def _candidate_pool(source_indices, n_starts):
    sources = digest_index_array(source_indices, "source_indices", ndim=2)
    n = len(sources)
    if sources.shape != (n, 2) or len(np.unique(sources, axis=0)) != n:
        _invalid("source_indices", "unique (trajectory, frame) pairs")
    if n_starts > n:
        _invalid("n_starts", "at most the number of eligible frames")
    return sources


@signal(tags=["sampling"])
@arg_digest()
def select_starting_frames(
    source_indices: Any,
    *,
    n_starts: int,
    strata: Any = None,
    seed: int = 0,
    skip_digestion: bool = False,
) -> StartingFrameSelection:
    """Select distinct saved frames uniformly or balance starts across strata.

    Pass the eligible pool as unique nonnegative (trajectory, frame) pairs.
    Without strata, draw n_starts rows uniformly without replacement. Supply
    one nonnegative integer stratum ID per row to balance the draw across
    observed strata. Redistribute shortages and break ties for remaining
    slots uniformly at random. Draw uniformly within each stratum.

    Repeat a draw with the same ordered inputs, seed and NumPy environment.
    The result records inclusion probabilities for the whole eligible pool.
    Use these to audit the draw. Inferring equilibrium populations requires
    a separate estimator. Record velocity and dynamics seeds separately for
    each child segment. Distinct frames may share the same parent trajectory.
    """
    sources = _candidate_pool(source_indices, n_starts)
    n = len(sources)
    rng = np.random.default_rng(seed)
    if strata is None:
        chosen = rng.choice(n, n_starts, replace=False)
        probabilities = np.full(n, n_starts / n)
    else:
        if strata.shape != (n,):
            _invalid("strata", "one stratum ID per eligible frame")
        _, groups, sizes = np.unique(strata, return_inverse=True, return_counts=True)
        counts, per_frame = _allocate(sizes, n_starts, rng)
        probabilities = per_frame[groups]
        # Stable order within each pool makes the draw reproducible from
        # the saved candidate table and avoids scanning it for every label.
        pools = np.split(np.argsort(groups, kind="stable"), sizes.cumsum()[:-1])
        chosen = np.concatenate(
            [
                pool[rng.choice(len(pool), count, replace=False)]
                for pool, count in zip(pools, counts, strict=True)
                if count
            ]
        )
        if skip_digestion:
            strata = strata.copy()
        strata.setflags(write=False)
    for array in (sources, chosen, probabilities):
        array.setflags(write=False)
    return StartingFrameSelection(
        candidate_sources=sources,
        strata=strata,
        indices=chosen,
        inclusion_probabilities=probabilities,
        seed=seed,
        metadata={
            "strategy": "uniform" if strata is None else "balanced",
            "numpy_version": np.__version__,
            "bit_generator": type(rng.bit_generator).__name__,
            "attribution": record("landscapemt.sampling.select_starting_frames", ()),
        },
    )
