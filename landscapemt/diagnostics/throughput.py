"""Compare integrated trajectory time with measured wall time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude


@dataclass(frozen=True, eq=False)
class SimulationThroughput:
    """Timed run and campaign totals, with rates in simulated ns per wall day.

    run_rates preserves the input order and always has a run axis. The
    pooled rate divides total_simulated_time by total_run_time. Campaign
    fields use the time from first launch to last completion, including
    gaps and counting overlapping intervals once. They are None when
    multiple runs have no recorded start offsets.
    """

    run_rates: Any
    total_simulated_time: Any
    total_run_time: Any
    pooled_rate: Any
    campaign_duration: Any | None
    campaign_rate: Any | None
    metadata: dict[str, Any]


@signal(tags=["diagnostics"])
@arg_digest()
def simulation_throughput(
    simulated_times: Any,
    wall_times: Any,
    *,
    start_offsets: Any | None = None,
    skip_digestion: bool = False,
) -> SimulationThroughput:
    """Report simulation throughput from measured durations and optional starts.

    Provide matching time quantities, either one pair of scalars or two
    nonempty vectors. Each pair counts newly integrated time and its positive
    elapsed wall time. Use the same timing scope for every pair. Exclude any
    copied parent history from the integrated time.

    start_offsets optionally gives each launch time relative to a common
    origin. Use nonnegative durations with the same shape as the inputs.
    Omit it when run overlap is unknown. A single run defines its own span.
    The pooled rate is the wall-time-weighted mean of run rates. A campaign
    rate measures delivered trajectory time across all concurrent runs.
    Neither measures statistically independent samples per day.
    """
    simulated = _magnitude(simulated_times, "simulated_times", "ns")
    wall = _magnitude(wall_times, "wall_times", "day")
    if simulated.ndim > 1 or not simulated.size:
        _invalid("simulated_times", "a scalar or nonempty vector of durations")
    if wall.shape != simulated.shape:
        _invalid("wall_times", "one elapsed duration per simulated duration")
    if (simulated <= 0).any():
        _invalid("simulated_times", "positive integrated durations")
    if (wall <= 0).any():
        _invalid("wall_times", "positive elapsed durations")

    offsets = None
    if start_offsets is not None:
        offsets = _magnitude(start_offsets, "start_offsets", "day")
        if offsets.shape != simulated.shape or (offsets < 0).any():
            _invalid("start_offsets", "one nonnegative start offset per duration")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        total = simulated.sum()
        elapsed = wall.sum()
        rates = np.atleast_1d(simulated / wall)
        pooled = total / elapsed
        span = elapsed if wall.size == 1 else None
        if offsets is not None:
            span = (offsets - offsets.min() + wall).max()
        campaign = None if span is None else total / span
    if not (
        np.isfinite([total, elapsed, pooled]).all()
        and np.isfinite(rates).all()
        and pooled > 0
        and (rates > 0).all()
    ):
        _invalid("wall_times", "durations giving finite positive totals and rates")
    if span is not None and not (np.isfinite([span, campaign]).all() and campaign > 0):
        _invalid("start_offsets", "offsets giving a finite positive campaign rate")
    return SimulationThroughput(
        run_rates=puw.quantity(rates, "ns/day"),
        total_simulated_time=puw.quantity(total, "ns"),
        total_run_time=puw.quantity(elapsed, "day"),
        pooled_rate=puw.quantity(pooled, "ns/day"),
        campaign_duration=None if span is None else puw.quantity(span, "day"),
        campaign_rate=None if campaign is None else puw.quantity(campaign, "ns/day"),
        metadata={
            "n_runs": simulated.size,
            "attribution": record("landscapemt.diagnostics.simulation_throughput", ()),
        },
    )
