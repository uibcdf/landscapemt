"""Compare discovery or population accuracy across matched sampling campaigns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid


@dataclass(frozen=True, eq=False)
class SamplingComparison:
    """Estimates and absolute errors have campaigns as rows and strategies as columns.

    Strategy names and campaign IDs are sorted. Gain [i, j] measures the
    reduction in absolute error from choosing i over j. Interval endpoints
    occupy the last axis. The leading strategy clears the relative gain
    threshold against every alternative. Check accuracy separately.
    """

    strategy_names: tuple[str, ...]
    campaign_ids: np.ndarray
    integration_steps: int
    reference_probability: float
    tolerance: float
    min_gain: float
    estimates: np.ndarray
    absolute_errors: np.ndarray
    mean_errors: np.ndarray
    error_intervals: np.ndarray
    accuracy: tuple[str, ...]
    mean_gains: np.ndarray
    gain_intervals: np.ndarray
    leading_strategy: str | None
    metadata: dict[str, Any]


def _matched_table(values, field, strategies, campaign_ids, integration_steps):
    for name, column in (
        ("strategies", strategies),
        ("campaign_ids", campaign_ids),
        ("integration_steps", integration_steps),
    ):
        if column.shape != values.shape:
            _invalid(name, "one entry per campaign outcome")
    if np.any(integration_steps != integration_steps[0]):
        _invalid("integration_steps", "the same total budget for every row")

    ids, rows = np.unique(campaign_ids, return_inverse=True)
    names, cols = np.unique(strategies, return_inverse=True)
    n, k = len(ids), len(names)
    if n < 2 or k < 2:
        _invalid(field, "at least two campaigns and two strategies")
    if n * k != len(values) or np.unique(rows * k + cols).size != len(values):
        _invalid(field, "exactly one outcome per campaign and strategy")
    table = np.empty((n, k), dtype=values.dtype)
    table[rows, cols] = values
    return ids, names, table


def _interval(values, critical):
    mean = values.mean(axis=0)
    half = critical * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return mean, np.stack((mean - half, mean + half), axis=-1)


@signal(tags=["diagnostics"])
@arg_digest()
def compare_sampling_strategies(
    estimates: Any,
    *,
    strategies: Any,
    campaign_ids: Any,
    integration_steps: Any,
    reference_probability: float,
    tolerance: float,
    min_gain: float = 0.0,
    skip_digestion: bool = False,
) -> SamplingComparison:
    """Compare population estimates against a fixed, known probability.

    Give one row per strategy per independent campaign in any order. Match
    strategies within a campaign on a common starting pool. Charge each
    strategy the full step count, including any pilot, across all paths.
    Supply a common system, time step and observable. Incomplete pairs,
    nonfinite estimates and unequal step budgets are rejected.

    Use individual two-sided 95% Student intervals for mean absolute error
    and Bonferroni-adjusted paired intervals for all strategy contrasts.
    Accuracy is 'within' if the upper bound is below tolerance, 'outside'
    if the lower bound exceeds it and 'unresolved' otherwise. Positive
    gains favor the row strategy. A leader requires every lower bound to
    exceed min_gain. Both thresholds are in probability units.

    Intervals are approximate for small samples and assume independent
    campaigns and a fixed evaluation time. They ignore reference uncertainty.
    """
    import scipy
    from scipy.stats import t

    ids, names, table = _matched_table(
        np.asarray(estimates, dtype=float),
        "estimates",
        strategies,
        campaign_ids,
        integration_steps,
    )
    n, k = table.shape
    errors = np.abs(table - reference_probability)
    means, intervals = _interval(errors, t.isf(0.025, n - 1))
    # Guard against rounding at a threshold without imposing an absolute
    # error floor on rare populations.
    slack = 8 * np.finfo(float).eps * errors.max(axis=0)
    accuracy = np.select(
        [intervals[:, 1] < tolerance - slack, intervals[:, 0] > tolerance + slack],
        ["within", "outside"],
        default="unresolved",
    )

    pairs = k * (k - 1) // 2
    critical = t.isf(0.025 / pairs, n - 1)
    gains = np.zeros((k, k))
    bounds = np.zeros((k, k, 2))
    for i in range(k):
        for j in range(i):
            gain, interval = _interval(errors[:, j] - errors[:, i], critical)
            gains[i, j], gains[j, i] = gain, -gain
            bounds[i, j], bounds[j, i] = interval, -interval[::-1]
    beats = bounds[:, :, 0] > min_gain + np.maximum.outer(slack, slack)
    np.fill_diagonal(beats, True)
    leaders = names[beats.all(axis=1)]

    for array in (ids, table, errors, means, intervals, gains, bounds):
        array.setflags(write=False)
    return SamplingComparison(
        strategy_names=tuple(names.tolist()),
        campaign_ids=ids,
        integration_steps=int(integration_steps[0]),
        reference_probability=reference_probability,
        tolerance=tolerance,
        min_gain=min_gain,
        estimates=table,
        absolute_errors=errors,
        mean_errors=means,
        error_intervals=intervals,
        accuracy=tuple(accuracy.tolist()),
        mean_gains=gains,
        gain_intervals=bounds,
        leading_strategy=str(leaders[0]) if leaders.size else None,
        metadata={
            "confidence_level": 0.95,
            "error_interval": "Student t",
            "gain_interval": "paired Student t with Bonferroni correction",
            "n_comparisons": pairs,
            "attribution": record(
                "landscapemt.diagnostics.compare_sampling_strategies",
                (f"scipy:{scipy.__version__}",),
            ),
        },
    )


@dataclass(frozen=True, eq=False)
class DiscoveryComparison:
    """Matched binary outcomes with sorted campaign rows and strategy columns.

    For each pair [i, j], wins counts campaigns in which only i succeeded
    among the pair. Losses are wins[j, i]. Gains are differences in success
    fractions over all campaigns. P-values are one-sided and unadjusted.
    """

    strategy_names: tuple[str, ...]
    campaign_ids: np.ndarray
    integration_steps: int
    successes: np.ndarray
    success_fractions: np.ndarray
    wins: np.ndarray
    ties: np.ndarray
    gains: np.ndarray
    p_values: np.ndarray
    metadata: dict[str, Any]


@signal(tags=["diagnostics"])
@arg_digest()
def compare_discovery_strategies(
    successes: Any,
    *,
    strategies: Any,
    campaign_ids: Any,
    integration_steps: Any,
    skip_digestion: bool = False,
) -> DiscoveryComparison:
    """Compare discovery by a fixed budget in matched, independent campaigns.

    Give one boolean or binary integer per strategy and campaign. Use a
    common initial pool within each campaign, time step, observation stride
    and discovery criterion. Include any shared pilot in every arm's budget.
    Count a campaign at most once, even if many paths reach the target.

    Each one-sided exact McNemar test asks whether the row strategy has
    higher success probability than the column strategy. The test conditions
    on discordant campaigns and returns 1 for a pair with none. Include ties
    in the denominator for gains. Adjust p-values for the planned family of
    contrasts before interpreting multiple tests.
    """
    import scipy
    from scipy.stats import binomtest

    ids, names, table = _matched_table(
        successes, "successes", strategies, campaign_ids, integration_steps
    )
    n, k = table.shape
    table = table.astype(bool, copy=False)
    fractions = table.mean(axis=0)
    wins = table.astype(np.int64).T @ (~table).astype(np.int64)
    discordant = wins + wins.T
    ties = n - discordant
    gains = (wins - wins.T) / n
    p_values = np.ones((k, k))
    for i, j in zip(*np.nonzero(discordant)):
        p_values[i, j] = binomtest(
            int(wins[i, j]), int(discordant[i, j]), alternative="greater"
        ).pvalue
    for array in (ids, table, fractions, wins, ties, gains, p_values):
        array.setflags(write=False)
    return DiscoveryComparison(
        strategy_names=tuple(names.tolist()),
        campaign_ids=ids,
        integration_steps=int(integration_steps[0]),
        successes=table,
        success_fractions=fractions,
        wins=wins,
        ties=ties,
        gains=gains,
        p_values=p_values,
        metadata={
            "test": "one-sided exact McNemar",
            "multiplicity_adjustment": None,
            "attribution": record(
                "landscapemt.diagnostics.compare_discovery_strategies",
                (f"scipy:{scipy.__version__}",),
            ),
        },
    )
