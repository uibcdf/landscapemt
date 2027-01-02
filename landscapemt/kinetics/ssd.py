"""Attach Metabasis attraction basins to the original trajectory frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .network import MappedTransitionNetwork


@dataclass(frozen=True, eq=False)
class MappedBasins:
    """SSD result and per-segment minimum IDs in the source observation order.

    A gap is always -1. Unassigned observations follow the network policy.
    unresolved marks only actual graph nodes with no identified minimum.
    Refer to mapped.trajectories for original gaps, labels and structure IDs.
    """

    mapped: MappedTransitionNetwork
    result: Any
    basin_ids: tuple[np.ndarray, ...]
    unresolved: tuple[np.ndarray, ...]
    metadata: dict[str, Any]


@signal(tags=["kinetics", "metabasis"])
@arg_digest()
@dep_digest("metabasis")
def ssd_basins(
    mapped: MappedTransitionNetwork,
    *,
    dimension: int,
    seed: int = 0,
    skip_digestion: bool = False,
) -> MappedBasins:
    """Use Metabasis plos2009 SSD at the mapped lag on an unmodified network.

    Specify the number of discretized coordinates for the search and a
    seed for tie breaking. Retain cycles and nodes lacking outgoing data
    as unresolved. Basin membership does not estimate equilibrium weights.
    """
    import metabasis

    if not isinstance(mapped, MappedTransitionNetwork):
        _invalid("mapped", "a mapped transition network")
    if not hasattr(metabasis, "ssd"):
        _invalid("mapped", "a Metabasis build exposing the public ssd operation")
    result = metabasis.ssd(
        mapped.network, dimension=dimension, seed=seed, method="plos2009"
    )
    order = result.node_ids.argsort()
    nodes = result.node_ids[order]
    ids = result.basin_ids[order]
    samples = np.concatenate(mapped.state_ids)
    if not np.array_equal(
        nodes, np.unique(samples[samples >= 0])
    ) or mapped.network.n_transitions != sum(
        np.count_nonzero((row[:-1] >= 0) & (row[1:] >= 0)) for row in mapped.state_ids
    ):
        _invalid("mapped", "the original transition graph and state map")
    outputs = []
    unresolved = []
    for row in mapped.state_ids:
        seen = row >= 0
        minima = np.full_like(row, -1)
        minima[seen] = ids[np.searchsorted(nodes, row[seen])]
        failed = seen & (minima < 0)
        minima.setflags(write=False)
        failed.setflags(write=False)
        outputs.append(minima)
        unresolved.append(failed)
    version = mapped.metadata["metabasis_version"]
    return MappedBasins(
        mapped,
        result,
        tuple(outputs),
        tuple(unresolved),
        dict(
            dimension=dimension,
            seed=seed,
            metabasis_version=version,
            attribution=record(
                "landscapemt.kinetics.ssd_basins", (f"metabasis:{version}",)
            ),
        ),
    )
