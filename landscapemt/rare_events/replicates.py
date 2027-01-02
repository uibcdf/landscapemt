"""Resample entire independent recycling campaigns, retaining zero-hit runs."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from .._private.quantities import _magnitude
from .flux import recycling_flux
from .westpa import WestpaArchive


@dataclass(frozen=True, eq=False)
class RecyclingEnsemble:
    """Equal-run flux and percentile interval with an optional inverse.

    Each element of mfpt_interval is a time quantity, or None if the
    corresponding flux endpoint is zero. Without an explicit stationarity
    assertion both mfpt and mfpt_interval are None.
    """

    run_rates: Any
    mean_rate: Any
    rate_interval: Any
    mfpt: Any
    mfpt_interval: tuple[Any, Any] | None
    metadata: dict


@signal(tags=["rare_events"])
@arg_digest()
def recycling_ensemble(
    arrivals,
    *,
    iteration_time,
    independent_runs: bool,
    discard: int = 0,
    stationary_recycling: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 0,
    skip_digestion: bool = False,
) -> RecyclingEnsemble:
    """Estimate a common rate from independent, equally long recycling runs.

    Provide a sequence of WestpaArchive objects or a matrix of recycled
    probabilities (run, iteration). Use the same source, sink, reinjection
    law and duration in all runs. Explicitly confirm independent histories.
    Resample runs to form a 95% percentile interval. A zero-hit panel does
    not establish a zero true rate or supply a bound on a rare passage.
    """
    if (
        not independent_runs
        or not isinstance(arrivals, (tuple, list, np.ndarray))
        or (isinstance(arrivals, np.ndarray) and arrivals.ndim == 0)
        or len(arrivals) < 2
    ):
        _invalid("arrivals", "at least two independently generated runs")
    archives = [isinstance(row, WestpaArchive) for row in arrivals]
    if any(archives):
        if not all(archives) or len({id(a) for a in arrivals}) != len(archives):
            _invalid("arrivals", "a homogeneous panel of distinct archive objects")
        first = arrivals[0]
        unit = puw.get_unit(first.target_coordinate)
        point = _magnitude(first.target_coordinate, "target_coordinate", unit)
        if any(
            a.target != first.target
            or not np.allclose(
                _magnitude(a.target_coordinate, "target_coordinate", unit),
                point,
                rtol=1e-12,
                atol=0,
            )
            for a in arrivals[1:]
        ):
            _invalid("arrivals", "the same fixed target in every archive")
    results = [
        recycling_flux(row, iteration_time=iteration_time, discard=discard)
        for row in arrivals
    ]
    sizes = {r.metadata["n_intervals"] for r in results}
    if len(sizes) != 1:
        _invalid("arrivals", "equal retained exposure per run")
    rates = np.array([puw.get_value(r.mean_rate, to_unit="1/ps") for r in results])
    mean = float(rates.mean())
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap)
    for i in range(0, n_bootstrap, 256):
        sample = rng.choice(rates, (min(256, n_bootstrap - i), len(rates)))
        draws[i : i + 256] = sample.mean(axis=1)
    limits = np.quantile(draws, [0.025, 0.975])

    def inverse(rate):
        return puw.quantity(1 / rate, "ps") if rate > 0 else None

    return RecyclingEnsemble(
        puw.quantity(rates, "1/ps"),
        puw.quantity(mean, "1/ps"),
        puw.quantity(limits, "1/ps"),
        inverse(mean) if stationary_recycling else None,
        tuple(map(inverse, limits[::-1])) if stationary_recycling else None,
        dict(
            n_runs=len(results),
            n_intervals=sizes.pop(),
            discard=discard,
            seed=seed,
            n_bootstrap=n_bootstrap,
            stationary_recycling=stationary_recycling,
            zero_runs=int(np.count_nonzero(rates == 0)),
            zero_draws=int(np.count_nonzero(draws == 0)),
            attribution=record("landscapemt.rare_events.recycling_ensemble", ()),
        ),
    )
