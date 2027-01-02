"""Flux from recycled probability, with explicit stationarity assumptions."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude
from .westpa import WestpaArchive


@dataclass(frozen=True, eq=False)
class RecyclingFlux:
    """Mean flux, optional stationary inverse flux and block standard error."""

    mean_rate: Any
    mfpt: Any
    block_rates: Any
    standard_error: Any
    metadata: dict


@signal(tags=["rare_events"])
@arg_digest()
def recycling_flux(
    arrivals,
    *,
    iteration_time,
    discard: int = 0,
    block_size: int = 1,
    stationary_recycling: bool = False,
    skip_digestion: bool = False,
) -> RecyclingFlux:
    """Estimate single-target flux at fixed physical iteration duration.

    Supply a WestpaArchive or recycled probability per iteration including
    all zero-hit iterations. Use full equal blocks after discarding burn-in.
    Interpret the standard error only for approximately independent blocks.
    Explicitly assert stationary, normalized source-to-sink recycling with
    the intended reinjection distribution to obtain a reciprocal-flux MFPT.
    Zero observed flux gives no finite first-passage estimate.
    """
    if isinstance(arrivals, WestpaArchive):
        arrivals = arrivals.arrivals
    dt = _magnitude(iteration_time, "iteration_time", "ps")
    if dt.ndim or dt <= 0:
        _invalid("iteration_time", "positive scalar physical duration")
    mass = np.asarray(arrivals)
    if (
        puw.is_quantity(arrivals)
        or np.ma.is_masked(arrivals)
        or mass.ndim != 1
        or mass.dtype.kind not in "iuf"
        or not np.all((mass >= 0) & (mass <= 1 + 1e-12))
    ):
        _invalid("arrivals", "one finite recycled probability per iteration")
    mass = mass[discard:]
    if not len(mass) or len(mass) % block_size:
        _invalid("block_size", "equal complete blocks after burn-in")
    rates = mass.reshape(-1, block_size).mean(axis=1) / dt
    rate = float(rates.mean())
    mfpt = puw.quantity(1 / rate, "ps") if rate > 0 and stationary_recycling else None
    se = (
        puw.quantity(rates.std(ddof=1) / np.sqrt(len(rates)), "1/ps")
        if len(rates) > 1
        else None
    )
    return RecyclingFlux(
        puw.quantity(rate, "1/ps"),
        mfpt,
        puw.quantity(rates, "1/ps"),
        se,
        dict(
            discard=discard,
            n_intervals=len(mass),
            block_size=block_size,
            stationary_recycling=stationary_recycling,
            attribution=record("landscapemt.rare_events.recycling_flux", ()),
        ),
    )
