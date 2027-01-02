"""Plan fixed-budget comparisons of matched discovery outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from argdigest import arg_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid


@dataclass(frozen=True, eq=False)
class DiscoveryPower:
    """Per-contrast probabilities in the supplied campaign-count order.

    test_power is the probability of rejecting equal discovery probabilities.
    decision_power also requires an observed gain of at least min_gain.
    Both average over random numbers of discordant pairs and include ties.
    """

    campaign_counts: np.ndarray
    discordance: float
    true_gain: float
    min_gain: float
    family_size: int
    alpha: float
    test_power: np.ndarray
    decision_power: np.ndarray
    metadata: dict[str, Any]


def _critical_wins(disagreements, level):
    """Smallest wins with an exact upper tail <= level, or d+1 if impossible."""
    from scipy.stats import binom

    # Search the same upper tail as the exact test, including equality
    # at a discrete cutoff. Avoid subtracting a small tail from one.
    low = np.zeros_like(disagreements)
    high = disagreements + 1
    while np.any(high - low > 1):
        mid = (low + high) // 2
        reject = binom.sf(mid - 1, disagreements, 0.5) <= level
        high = np.where(reject, mid, high)
        low = np.where(reject, low, mid)
    return high


@signal(tags=["diagnostics"])
@arg_digest()
def discovery_power(
    campaign_counts: Any,
    *,
    discordance: float,
    true_gain: float,
    min_gain: float = 0.0,
    family_size: int = 1,
    alpha: float = 0.05,
    skip_digestion: bool = False,
) -> DiscoveryPower:
    """Compute exact power for one matched discovery comparison at several sizes.

    Supply a vector of independent campaign counts (at least two per size).
    Within each campaign two strategies share a pilot. Assume identically
    distributed outcomes at a fixed budget. discordance is the probability
    that exactly one succeeds. true_gain is the assumed increase in success
    probability for the candidate, between zero and discordance. These are
    design assumptions, distinct from the observed gain cutoff min_gain.

    Conditional on the number of discordant pairs, wins have probability
    (1 + true_gain / discordance) / 2. Sum the one-sided exact McNemar
    rejection probability over the binomial distribution of that number.
    With no discordance the test never rejects. Use the Bonferroni level
    alpha / family_size for this contrast. Probabilities describe one
    contrast, even when several tests must pass to recommend a strategy.

    Discrete thresholds can lower power at a larger size. Check the actual
    planned size and vary assumptions before committing to simulations.
    """
    import scipy
    from scipy.stats import binom

    if true_gain > discordance:
        _invalid("true_gain", "a gain at most the probability of a discordant pair")
    if not 0 < alpha < 1:
        _invalid("alpha", "a family significance level strictly between zero and one")
    try:
        level = alpha / family_size
    except OverflowError:
        level = 0.0
    if level == 0:
        _invalid("family_size", "a representable positive per-comparison level")

    counts = campaign_counts.copy()
    sizes, inverse = np.unique(counts, return_inverse=True)
    test = np.zeros(len(sizes))
    decision = np.zeros(len(sizes))
    if discordance:
        win_probability = (1 + true_gain / discordance) / 2
        # Bound temporary arrays and reuse the critical values at every size.
        block = 16384
        for start in range(0, int(sizes[-1]) + 1, block):
            d = np.arange(start, min(start + block, int(sizes[-1]) + 1))
            critical = _critical_wins(d, level)
            tail = binom.sf(critical - 1, d, win_probability)
            for i in range(sizes.searchsorted(start), len(sizes)):
                n = int(sizes[i])
                end = min(n + 1 - start, len(d))
                weights = binom.pmf(d[:end], n, discordance)
                test[i] += weights @ tail[:end]
                # Compare the integer net wins / n in the same units as
                # observed gains, even when n * min_gain rounds upward.
                net = int(n * min_gain)
                net += int(net / n < min_gain)
                required = np.maximum(critical[:end], (d[:end] + net + 1) // 2)
                decision[i] += weights @ binom.sf(
                    required - 1, d[:end], win_probability
                )

    test = np.clip(test[inverse], 0, 1)
    decision = np.clip(decision[inverse], 0, test)
    for array in (counts, test, decision):
        array.setflags(write=False)
    return DiscoveryPower(
        campaign_counts=counts,
        discordance=discordance,
        true_gain=true_gain,
        min_gain=min_gain,
        family_size=family_size,
        alpha=alpha,
        test_power=test,
        decision_power=decision,
        metadata={
            "test": "one-sided exact McNemar",
            "contrast_level": level,
            "multiplicity_adjustment": "Bonferroni",
            "attribution": record(
                "landscapemt.diagnostics.discovery_power",
                (f"scipy:{scipy.__version__}",),
            ),
        },
    )
