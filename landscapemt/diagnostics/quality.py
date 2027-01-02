"""Diagnose sampling support in a declared partition of configuration space."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid
from ..equilibrium import BasinPopulationsResult
from .timeseries import autocorrelation


@dataclass(frozen=True, eq=False)
class SamplingQuality:
    """Columns follow basin_names with one final outside column (None).

    The run axis follows the original segments. Temporal counts describe
    unweighted membership indicators at regular saved intervals. NaN marks
    a constant or unsupported trace. Bootstrap draws keep all columns paired.
    """

    basin_names: tuple[str | None, ...]
    counts: np.ndarray
    run_masses: np.ndarray
    masses: np.ndarray
    unvisited: tuple[str, ...]
    changes: np.ndarray | None
    weight_ess: float
    temporal_ess: np.ndarray
    max_run_tv: float | None
    target: np.ndarray | None
    signed_error: np.ndarray | None
    total_variation: float | None
    resampled_masses: np.ndarray | None
    error_interval: np.ndarray | None
    tv_interval: np.ndarray | None
    metadata: dict[str, Any]


def _indicator_ess(trace):
    """Truncate the normalized correlation sum at the first nonpositive lag."""
    if len(trace) < 3 or trace.all() or not trace.any():
        return np.nan
    rho = autocorrelation(trace.astype(float), subtract_mean=True, normalize=True)
    stop = np.flatnonzero(rho[1:] <= 0)
    if not len(stop):
        return np.nan
    return len(trace) / (1 + 2 * rho[1 : 1 + stop[0]].sum())


def _partition(result, discard, columns, *, diagnostics, ordered):
    if not isinstance(result, BasinPopulationsResult) or set(result.basin_names) != set(
        columns[:-1]
    ):
        _invalid("result", "basin results on the same declared partition")
    order = np.array(
        [columns.index(name) for name in result.basin_names] + [len(columns) - 1]
    )
    lengths = result.metadata["trajectory_lengths"]
    weights = np.asarray(result.metadata["sample_weights"], dtype=float)
    if weights.shape != result.assignments.shape or sum(lengths) != weights.size:
        _invalid("result", "aligned assignments, segments and sample weights")
    if (
        any(n <= discard for n in lengths)
        or not np.all(np.isfinite(weights))
        or (weights < 0).any()
    ):
        _invalid(
            "result", "finite nonnegative weights and retained frames in every segment"
        )
    mass = np.zeros((len(lengths), len(columns)))
    counts = np.zeros_like(mass, dtype=np.int64)
    changes = np.zeros(len(lengths), dtype=np.int64)
    ess = np.full_like(mass, np.nan)
    squares = 0.0
    start = 0
    if not weights.max() > 0:
        _invalid("result", "positive sample mass")
    source = np.asarray(result.metadata["source_indices"])
    retained = np.concatenate([np.arange(n) >= discard for n in lengths])
    if source.shape != (weights.size, 2) or not weights[retained].max() > 0:
        _invalid("result", "aligned source indices and positive retained mass")
    scaled = np.zeros_like(weights)
    scaled[retained] = weights[retained] / weights[retained].max()
    for run, n in enumerate(lengths):
        frames = source[start : start + n]
        steps = np.diff(frames[:, 1])
        if ordered and (
            np.any(frames[:, 0] != frames[0, 0])
            or (steps.size and (steps[0] <= 0 or not np.all(steps == steps[0])))
        ):
            _invalid("result", "one regularly saved trajectory per continuous segment")
        rows = slice(start + discard, start + n)
        start += n
        labels = result.assignments[rows]
        if (labels < -1).any() or (labels >= len(columns) - 1).any():
            _invalid("result", "valid ordered basin assignments")
        ids = order[labels]
        w = scaled[rows]
        squares += w @ w
        mass[run] = np.bincount(ids, weights=w, minlength=len(columns))
        if diagnostics:
            counts[run] = np.bincount(ids, minlength=len(columns))
        if diagnostics and ordered:
            changes[run] = np.count_nonzero(ids[1:] != ids[:-1])
            for col in np.unique(ids):
                ess[run, col] = _indicator_ess(ids == col)
    if not mass.sum() > 0:
        _invalid("discard", "positive retained sample mass")
    return mass, counts, changes, ess, float(mass.sum() ** 2 / squares)


def _bootstrap(mass, rng, repeats):
    # Draw independent whole trajectories, retaining their original lengths
    # and relative total weights. A zero-mass replicate has no probability law.
    if len(mass) < 2 or np.any(mass.sum(axis=1) == 0):
        return None
    draws = np.empty((repeats, mass.shape[1]))
    for i in range(repeats):
        row = mass[rng.integers(len(mass), size=len(mass))].sum(axis=0)
        if row.sum() == 0:
            return None
        draws[i] = row / row.sum()
    return draws


@signal(tags=["diagnostics"])
@arg_digest()
def sampling_quality(
    result: BasinPopulationsResult,
    *,
    projection: str,
    target_masses: Mapping[str | None, float] | BasinPopulationsResult | None = None,
    discard: int = 0,
    ordered: bool = True,
    independent_runs: bool = False,
    n_bootstrap: int = 500,
    seed: int = 0,
    skip_digestion: bool = False,
) -> SamplingQuality:
    """Measure coverage and population error without inferring equilibration.

    Pass separate, regularly sampled continuous segments and name the
    projection, partition and conditioning. Supply exact probabilities
    for all basins (optional None key for unassigned mass, default zero)
    or an independent basin result measured at matched conditions. Check
    physical compatibility before calling. Omit the target for diagnostics
    alone. Discard the first given number of samples of each input segment,
    including reference segments.

    Set independent_runs only for independent, exchangeable runs with
    comparable weights, also independent of any estimated reference.
    Percentile intervals (95%) use whole-run resampling. They describe
    between-run variation and cannot account for an entirely missed basin.
    Changes count adjacent label changes, including outside observations.
    Use ordered=False for an unordered ensemble. This disables discard,
    adjacent change counts and the temporal effective count calculation.
    """
    if not isinstance(result, BasinPopulationsResult):
        _invalid("result", "a basin_populations result")
    if not ordered and discard:
        _invalid("discard", "zero for unordered observations")
    if not isinstance(projection, str) or not projection.strip():
        _invalid("projection", "a nonempty description of the partition")
    columns = (*result.basin_names, None)
    mass, counts, changes, ess, effective = _partition(
        result, discard, columns, diagnostics=True, ordered=ordered
    )
    pooled = mass.sum(axis=0) / mass.sum()
    totals = mass.sum(axis=1, keepdims=True)
    run_masses = np.divide(
        mass, totals, out=np.full_like(mass, np.nan), where=totals > 0
    )
    valid = run_masses[totals[:, 0] > 0]
    max_tv = max(
        (
            float(0.5 * np.abs(valid[i + 1 :] - row).sum(axis=1).max())
            for i, row in enumerate(valid[:-1])
        ),
        default=None,
    )
    rng = np.random.default_rng(seed)
    draws = _bootstrap(mass, rng, n_bootstrap) if independent_runs else None
    target = error = tv = error_interval = tv_interval = None
    kind = "unknown"
    reference_draws = None
    if isinstance(target_masses, BasinPopulationsResult):
        kind = "estimated"
        if target_masses is result and independent_runs:
            _invalid("target_masses", "an independent reference for resampling")
        a, b = result.metadata, target_masses.metadata
        if any(
            a[k] != b[k] for k in ("unit_system", "dim", "period", "units")
        ) or not np.isclose(a["kT"], b["kT"]):
            _invalid(
                "target_masses",
                "matching coordinates, units, periods and thermal energy",
            )
        ref = _partition(
            target_masses, discard, columns, diagnostics=False, ordered=ordered
        )[0]
        target = ref.sum(axis=0) / ref.sum()
        if draws is not None:
            reference_draws = _bootstrap(ref, rng, n_bootstrap)
    elif target_masses is not None:
        kind = "exact"
        if not isinstance(target_masses, Mapping) or set(target_masses) - {None} != set(
            columns[:-1]
        ):
            _invalid(
                "target_masses",
                "exactly the declared basins and optional None for outside",
            )
        values = [target_masses.get(name, 0.0) for name in columns]
        if any(
            isinstance(x, bool) or not isinstance(x, Real) or not 0 <= x <= 1
            for x in values
        ):
            _invalid("target_masses", "finite probabilities")
        target = np.array(values, dtype=float)
        if not np.isclose(target.sum(), 1.0, rtol=0, atol=1e-10):
            _invalid("target_masses", "probabilities summing to one including outside")
        reference_draws = target
    if target is not None:
        error = pooled - target
        tv = float(0.5 * np.abs(error).sum())
        if draws is not None and reference_draws is not None:
            delta = draws - reference_draws
            error_interval = np.quantile(delta, [0.025, 0.975], axis=0)
            tv_interval = np.quantile(0.5 * np.abs(delta).sum(axis=1), [0.025, 0.975])
    return SamplingQuality(
        basin_names=columns,
        counts=counts,
        run_masses=run_masses,
        masses=pooled,
        unvisited=tuple(
            name
            for name, n in zip(columns[:-1], counts.sum(axis=0)[:-1], strict=True)
            if not n
        ),
        changes=changes if ordered else None,
        weight_ess=effective,
        temporal_ess=ess,
        max_run_tv=max_tv,
        target=target,
        signed_error=error,
        total_variation=tv,
        resampled_masses=draws,
        error_interval=error_interval,
        tv_interval=tv_interval,
        metadata=dict(
            projection=projection,
            reference=kind,
            discard=discard,
            independent_runs=independent_runs,
            ordered=ordered,
            seed=seed,
            n_bootstrap=n_bootstrap,
            weight_source=result.metadata["weight_source"],
            attribution=record("landscapemt.diagnostics.sampling_quality", ()),
        ),
    )
