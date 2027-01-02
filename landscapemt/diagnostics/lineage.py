"""Trace confirmed visits through the exact frames used to restart a campaign."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .discovery import BasinDiscovery


@dataclass(frozen=True, eq=False)
class CampaignLineage:
    """A single root-to-child chain with a local frame limit per segment.

    The final limit is the last observation of the requested segment.
    Earlier limits are its ancestors' copied frames. The visits use the
    original campaign clock and the same columns as BasinDiscovery.
    """

    segment_ids: np.ndarray
    last_frames: np.ndarray
    visits: np.ndarray
    metadata: dict[str, Any]


@signal(tags=["diagnostics"])
@arg_digest()
def trace_campaign_lineage(
    result: BasinDiscovery, *, segment_id: int, skip_digestion: bool = False
) -> CampaignLineage:
    """Recover a campaign segment's ancestry and the visits retained along it.

    Supply a campaign_discovery result with parent_frames for restarted
    segments. A parent can come from any earlier round. Only visits
    confirmed by its copied frame survive. Sibling visits and unobserved
    continuations are excluded. Each segment keeps its own dwell clock.

    The returned ledger preserves elapsed columns within the original
    campaign. Gaps can occur when selection reaches back into the history.
    Never interpret these gaps or pairs across launches as dynamical lags.
    An uninterrupted path has a single segment spanning all rounds.
    """
    if not isinstance(result, BasinDiscovery) or "round_widths" not in result.metadata:
        _invalid("result", "a campaign_discovery result")
    paths = result.metadata["n_paths"]
    widths = result.metadata["round_widths"]
    if result.metadata["continuous"]:
        widths = (sum(widths),)
    if segment_id >= paths * len(widths):
        _invalid("segment_id", "an existing campaign segment")
    if segment_id >= paths and result.parent_frames is None:
        _invalid("result", "parent_frames supplied to campaign_discovery for restarts")

    offsets = np.cumsum((0, *widths))
    chain = []
    node, limit = segment_id, widths[segment_id // paths]
    while True:
        chain.append((node, limit))
        r, slot = divmod(node, paths)
        if r == 0:
            break
        node, limit = map(int, result.parent_frames[r - 1, slot])
        if not 0 <= node < r * paths:
            _invalid("result", "parent segments from earlier rounds")

    ids, limits = np.asarray(chain[::-1], dtype=np.int64).T
    cutoff = np.full(paths * len(widths), -1, dtype=np.int64)
    cutoff[ids] = offsets[ids // paths] + limits
    visits = result.visits[result.visits[:, 3] <= cutoff[result.visits[:, 0]]]
    for array in (ids, limits, visits):
        array.setflags(write=False)
    return CampaignLineage(
        segment_ids=ids,
        last_frames=limits,
        visits=visits,
        metadata={
            "min_dwell": result.metadata["min_dwell"],
            "attribution": record("landscapemt.diagnostics.trace_campaign_lineage", ()),
        },
    )
