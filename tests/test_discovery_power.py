"""Compare planned power to exhaustive matched outcomes."""

from math import comb

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

power = lmt.diagnostics.discovery_power


def enumerate_outcomes(n, disagreement, gain, level, minimum):
    # Direct trinomial sum over wins, losses and ties with integer null tails.
    win, loss = (disagreement + gain) / 2, (disagreement - gain) / 2
    test = decision = 0.0
    for w in range(n + 1):
        for lose in range(n + 1 - w):
            d = w + lose
            tail = sum(comb(d, j) for j in range(w, d + 1)) / 2**d
            if tail > level:
                continue
            mass = (
                comb(n, w)
                * comb(n - w, lose)
                * win**w
                * loss**lose
                * (1 - disagreement) ** (n - d)
            )
            test += mass
            if (w - lose) / n >= minimum:
                decision += mass
    return test, decision


@pytest.mark.parametrize(
    "q,g", [(0, 0), (0.25, 0), (0.4, 0.4), (0.8, 0.2), (1, 0.6), (1, 1)]
)
@pytest.mark.parametrize("level,family", [(0.05, 8), (0.25, 2)])
def test_exact_power_averages_over_every_win_loss_tie_combination(q, g, level, family):
    counts = np.array([13, 8, 3, 20, 8])
    result = power(
        counts,
        discordance=q,
        true_gain=g,
        min_gain=0.6,
        alpha=level,
        family_size=family,
    )
    expected = [
        enumerate_outcomes(n, q, g, level / family, 0.6) for n in counts.tolist()
    ]
    np.testing.assert_allclose(result.test_power, np.array(expected)[:, 0], atol=1e-14)
    np.testing.assert_allclose(
        result.decision_power, np.array(expected)[:, 1], atol=1e-14
    )
    assert isinstance(result, lmt.diagnostics.DiscoveryPower)
    counts[:] = 0
    np.testing.assert_array_equal(result.campaign_counts, [13, 8, 3, 20, 8])
    for array in (result.campaign_counts, result.test_power, result.decision_power):
        assert not array.flags.writeable
    assert result.metadata["contrast_level"] == level / family
    assert (
        result.metadata["attribution"]["operation"]
        == "landscapemt.diagnostics.discovery_power"
    )
    assert result.metadata["attribution"]["references"][0]["title"] == "SciPy"


def test_raw_threshold_and_family_adjustment_agree_with_paired_test():
    result = power([7, 8, 9], discordance=1, true_gain=1, family_size=8, min_gain=1)
    np.testing.assert_array_equal(result.decision_power, [0, 1, 1])
    exact = power([3, 4], discordance=1, true_gain=1, alpha=0.125)
    np.testing.assert_array_equal(exact.test_power, [1, 1])


def test_float_margin_accepts_exact_observed_gain():
    # 0.14 * 100 rounds upward. 57-43 is exactly the requested threshold.
    result = power([100], discordance=1, true_gain=0.14, min_gain=0.14, alpha=0.25)
    expected = sum(comb(100, k) * 0.57**k * 0.43 ** (100 - k) for k in range(57, 101))
    assert result.decision_power[0] == pytest.approx(expected)


def test_large_counts_and_controlled_null():
    counts = [7, 53, 16384, 17000]
    null = power(counts, discordance=0.5, true_gain=0, family_size=8)
    assert (null.test_power <= 0.05 / 8).all()
    np.testing.assert_allclose(null.test_power, null.decision_power)
    result = power(counts, discordance=0.5, true_gain=0.1, min_gain=0.1, family_size=8)
    assert result.test_power[-1] > 0.999
    assert 0.48 < result.decision_power[-1] < 0.52
    # Put the whole distribution beyond the first block of discordant counts.
    certain = power([16384, 17000], discordance=1, true_gain=1, min_gain=1)
    np.testing.assert_array_equal(certain.decision_power, [1, 1])


def test_decision_power_can_fall_when_the_observed_gain_gate_increases():
    result = power(
        [350, 375, 400], discordance=0.4, true_gain=0.10, min_gain=0.10, family_size=8
    )
    assert np.all(np.diff(result.test_power) > 0)
    assert result.decision_power[0] > result.decision_power[1]
    assert result.decision_power[2] > result.decision_power[1]


@pytest.mark.parametrize(
    "invalid",
    [
        {"campaign_counts": []},
        {"campaign_counts": [2.0]},
        {"campaign_counts": [True, 2]},
        {"campaign_counts": [1]},
        {"campaign_counts": 2},
        {"campaign_counts": [[5]]},
        {"campaign_counts": puw.quantity([30], "ns")},
        {"discordance": False},
        {"discordance": -0.1},
        {"discordance": 0},
        {"discordance": 1.1},
        {"true_gain": np.nan},
        {"true_gain": -0.25},
        {"true_gain": 0.8},
        {"true_gain": puw.quantity(0.2, "ps")},
        {"min_gain": 1.01},
        {"family_size": 0},
        {"family_size": 2.5},
        {"family_size": True},
        {"alpha": 0},
        {"alpha": 1},
        {"alpha": np.inf},
    ],
)
def test_power_requires_feasible_probabilities_and_independent_counts(invalid):
    with pytest.raises(lmt.ArgumentError):
        power(**(dict(campaign_counts=[10], discordance=0.4, true_gain=0.1) | invalid))
