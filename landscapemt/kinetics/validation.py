"""Validate kinetic predictions against observations with independent identities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .network import MappedTransitionNetwork, _prepare_trajectories
from .ssd import MappedBasins


@dataclass(frozen=True, eq=False)
class BasinTraffic:
    """Metabasis profile with direct exits mapped to source observations.

    Each row of exit_positions gives the departure slots in one source run.
    A transition into an unresolved node counts as an exit to -1. True gaps
    and dropped labels never generate an edge.
    """

    basins: MappedBasins
    profile: Any
    exit_positions: tuple[np.ndarray, ...]
    metadata: dict[str, Any]

    def iter_exits(self):
        """Yield trajectory, source and destination structure IDs and both basin IDs."""
        for run, row, positions in zip(
            self.basins.mapped.trajectories,
            self.basins.basin_ids,
            self.exit_positions,
            strict=True,
        ):
            for i in positions:
                yield (
                    run,
                    int(run.structure_indices[i]),
                    int(run.structure_indices[i + 1]),
                    int(row[i]),
                    int(row[i + 1]),
                )


def _metadata(mapped, operation):
    version = mapped.metadata["metabasis_version"]
    return dict(
        metabasis_version=version,
        attribution=record(
            "landscapemt.kinetics." + operation, (f"metabasis:{version}",)
        ),
    )


@signal(tags=["kinetics", "metabasis"])
@arg_digest()
@dep_digest("metabasis")
def basin_traffic(
    result: MappedBasins, *, skip_digestion: bool = False
) -> BasinTraffic:
    """Identify every observed direct exit from the original SSD basins."""
    import metabasis

    if not isinstance(result, MappedBasins):
        _invalid("result", "a mapped SSD result")
    if not hasattr(metabasis, "characterize_basins"):
        _invalid("result", "Metabasis with characterize_basins")
    mapped = result.mapped
    profile = metabasis.characterize_basins(mapped.network, result.result)
    positions = []
    count = 0
    nodes = profile.partition.node_ids
    order = nodes.argsort()
    sorted_nodes = nodes[order]
    exits = np.zeros(len(nodes), dtype=np.int64)
    unknown = np.zeros_like(exits)
    for row, states in zip(result.basin_ids, mapped.state_ids, strict=True):
        edges = (states[:-1] >= 0) & (states[1:] >= 0)
        count += np.count_nonzero(edges)
        idx = np.flatnonzero(edges & (row[:-1] >= 0) & (row[:-1] != row[1:]))
        idx.setflags(write=False)
        positions.append(idx)
        origins = order[np.searchsorted(sorted_nodes, states[idx])]
        np.add.at(exits, origins, 1)
        np.add.at(unknown, origins[row[idx + 1] < 0], 1)
    assigned = profile.partition.basin_ids >= 0
    if (
        count != profile.n_transitions
        or not np.array_equal(
            exits[assigned], (profile.departures - profile.internal)[assigned]
        )
        or not np.array_equal(unknown[assigned], profile.unknown[assigned])
    ):
        _invalid("result", "the unmodified graph matching these exit occurrences")
    return BasinTraffic(
        result, profile, tuple(positions), _metadata(mapped, "basin_traffic")
    )


@dataclass(frozen=True, eq=False)
class PropagationCheck:
    """One horizon of a held-out Chapman–Kolmogorov check.

    Each row refers to an observed holdout origin. Columns include every
    endpoint in either panel. Unsupported predictions are NaN. Survival
    refers to membership at each lag boundary including time zero.
    """

    elapsed: Any
    origins: np.ndarray
    destinations: np.ndarray
    counts: np.ndarray
    predicted: np.ndarray
    observed: np.ndarray
    predicted_survival: np.ndarray | None
    observed_survival: np.ndarray | None
    network: Any
    metadata: dict[str, Any]

    @property
    def residuals(self):
        """Observed probabilities minus predictions."""
        return self.observed - self.predicted

    @property
    def total_variation(self):
        """Per-origin total variation including unseen destination mass."""
        return 0.5 * np.abs(self.residuals).sum(axis=1)

    @property
    def coverage(self):
        """Fraction of held-out transitions with supported origins at this horizon."""
        return float(
            self.counts[np.isfinite(self.total_variation)].sum() / self.counts.sum()
        )


def _segments(rows):
    for row in rows:
        ends = np.flatnonzero(np.diff(np.r_[False, row >= 0, False]))
        for a, b in ends.reshape(-1, 2):
            yield row[a:b]


def _lagged(rows, lag, sliding):
    for part in _segments(rows):
        for offset in range(min(lag, len(part)) if sliding else 1):
            yield np.ascontiguousarray(part[offset::lag])


def _run_key(run):
    return run.system_id, run.replica_id, run.trajectory_id


@signal(tags=["kinetics", "metabasis"])
@arg_digest()
@dep_digest("metabasis")
def check_propagation(
    mapped: MappedTransitionNetwork,
    holdout,
    *,
    lag: int = 1,
    multiple: int = 2,
    sliding: bool = True,
    within=None,
    skip_digestion: bool = False,
) -> PropagationCheck:
    """Compare Metabasis propagation with direct independent observations.

    Fit at lag saved intervals and predict multiple such steps. Pass raw
    held-out StateTrajectory segments on the same grid and state definitions.
    Use distinct run identities for independent simulations. Gaps split both
    panels before subsampling. With sliding=False use the first offset of
    each contiguous stretch. Overlapping windows are correlated. This
    diagnostic returns dense arrays for small discrete models.

    Supply state IDs in within to additionally compare survival at lag
    boundaries. Leaving and returning between boundaries goes undetected.
    """
    import metabasis

    if not isinstance(mapped, MappedTransitionNetwork):
        _invalid("mapped", "a mapped transition network")
    if not hasattr(getattr(metabasis, "StochasticNetwork", None), "propagate"):
        _invalid("mapped", "Metabasis with stochastic propagation")
    step = mapped.network.dt
    runs, rows, _ = _prepare_trajectories(holdout, step, mapped.metadata["unassigned"])
    if set(map(_run_key, mapped.trajectories)).intersection(map(_run_key, runs)):
        _invalid("holdout", "independent trajectory IDs, including across segments")
    training = list(_lagged(mapped.state_ids, lag, sliding))
    if not any(len(row) > 1 for row in training):
        _invalid("lag", "at least one training transition")
    law = metabasis.TransitionNetwork(training, dt=lag * step).to_stochastic_network()
    test = [row for row in _lagged(rows, lag, sliding) if len(row) > multiple]
    if not test:
        _invalid("multiple", "at least one complete held-out window")
    start = np.concatenate([row[:-multiple] for row in test])
    end = np.concatenate([row[multiple:] for row in test])
    origins, indices = np.unique(start, return_inverse=True)
    nodes = np.asarray(law.original_ids, dtype=np.int64)
    destinations = np.union1d(nodes, end)
    counts = np.zeros((len(origins), len(destinations)), dtype=np.int64)
    np.add.at(counts, (indices, np.searchsorted(destinations, end)), 1)
    observed = counts / counts.sum(axis=1, keepdims=True)
    predicted = np.full_like(observed, np.nan)
    lookup = np.searchsorted(destinations, nodes)
    observed_s = predicted_s = None
    if within is not None:
        if len(np.unique(within)) != len(within) or not np.isin(within, nodes).all():
            _invalid("within", "distinct training node IDs")

        def survived(row):
            outside = np.r_[0, np.cumsum(~np.isin(row, within))]
            return outside[multiple + 1 :] == outside[: -multiple - 1]

        hits = np.concatenate([survived(row) for row in test])
        observed_s = np.bincount(indices, weights=hits) / counts.sum(axis=1)
        predicted_s = np.full(len(origins), np.nan)
    known = set(law.original_ids)
    terminals = np.isin(nodes, law.undefined_nodes)
    for i, origin in enumerate(origins.tolist()):
        if origin not in known:
            continue
        if np.any(terminals):
            # Stop before asking the provider for a departure it never saw.
            prediction = (nodes == origin).astype(float)
            supported = True
            for _ in range(multiple):
                if prediction[terminals].any():
                    supported = False
                    break
                prediction = law.propagate(prediction)
            if not supported:
                continue
        else:
            prediction = law.propagate(origin, steps=multiple)
        predicted[i] = 0
        predicted[i, lookup] = prediction
        if within is not None:
            predicted_s[i] = law.propagate(
                origin, steps=multiple, within=within.tolist()
            ).sum()
    metadata = _metadata(mapped, "check_propagation")
    metadata.update(lag=lag, multiple=multiple, sliding=sliding, within=within)
    return PropagationCheck(
        law.dt * multiple,
        origins,
        destinations,
        counts,
        predicted,
        observed,
        predicted_s,
        observed_s,
        law,
        metadata,
    )
