"""Matched campaigns, probability error and simultaneous decisions."""

import numpy as np
import pytest
import pyunitwizard as puw
from scipy.stats import t

import landscapemt as lmt

compare = lmt.diagnostics.compare_sampling_strategies


def example(**overrides):
    data = dict(
        estimates=[0.9, 0.5, 0.55, 0.8],
        strategies=["b", "a", "a", "b"],
        campaign_ids=[81, 9, 81, 9],
        integration_steps=[9000] * 4,
        reference_probability=0.5,
        tolerance=0.1,
    )
    return compare(**(data | overrides))


def test_paired_errors_use_campaign_ids_and_absolute_values_before_averaging():
    # a sometimes overshoots, sometimes undershoots. b adds the same error
    # in each campaign. Pairing resolves the difference even with noisy means.
    rows = np.array([9, 81, 81, 9])
    estimates = np.array([0.4, 0.8, 0.9, 0.3])
    result = example(
        estimates=estimates,
        campaign_ids=rows,
        strategies=[" a ", "a", "b", "b"],
        min_gain=0.09,
    )
    assert isinstance(result, lmt.diagnostics.SamplingComparison)
    assert result.strategy_names == ("a", "b")
    assert result.integration_steps == 9000
    rows[:] = 0
    estimates[:] = 0
    np.testing.assert_array_equal(result.campaign_ids, [9, 81])
    np.testing.assert_allclose(result.estimates, [[0.4, 0.3], [0.8, 0.9]])
    np.testing.assert_allclose(result.absolute_errors, [[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(result.mean_errors, [0.2, 0.3])
    np.testing.assert_allclose(result.mean_gains, [[0, 0.1], [-0.1, 0]])
    np.testing.assert_allclose(result.gain_intervals[0, 1], [0.1, 0.1])
    assert result.accuracy == ("unresolved", "unresolved")
    assert result.leading_strategy == "a"
    assert result.metadata["n_comparisons"] == 1
    attribution = result.metadata["attribution"]
    assert (
        attribution["operation"]
        == "landscapemt.diagnostics.compare_sampling_strategies"
    )
    assert attribution["references"][0]["title"] == "SciPy"
    assert not result.estimates.flags.writeable


def test_individual_accuracy_and_simultaneous_gain_have_distinct_thresholds():
    # A marginal comparison would favor a over b. The simultaneous lower
    # bound is too low to declare the same improvement over both alternatives.
    differences = np.array([0.02, 0.02, 0.08, 0.08, 0.1, 0.1])
    n = len(differences)
    result = compare(
        np.column_stack((np.zeros(n), differences, np.ones(n))).ravel(),
        strategies=["a", "b", "c"] * n,
        campaign_ids=np.repeat(np.arange(n), 3),
        integration_steps=np.full(3 * n, 490),
        reference_probability=0,
        tolerance=0.08,
        min_gain=0.02,
    )
    sem = differences.std(ddof=1) / np.sqrt(n)
    marginal = differences.mean() + np.array([-1, 1]) * t.ppf(0.975, n - 1) * sem
    adjusted = (
        differences.mean() + np.array([-1, 1]) * t.ppf(1 - 0.025 / 3, n - 1) * sem
    )
    assert adjusted[0] < result.min_gain < marginal[0]
    np.testing.assert_allclose(result.error_intervals[1], marginal)
    np.testing.assert_allclose(result.gain_intervals[0, 1], adjusted)
    np.testing.assert_allclose(result.gain_intervals[1, 0], -adjusted[::-1])
    assert result.accuracy == ("within", "unresolved", "outside")
    assert result.metadata["n_comparisons"] == 3
    assert result.leading_strategy is None


def test_constant_tied_or_touching_thresholds_do_not_decide():
    tied = example(estimates=[0.5] * 4)
    assert tied.accuracy == ("within", "within")
    assert tied.leading_strategy is None
    touching = example(
        estimates=[0.4, 0.3, 0.3, 0.4],
        reference_probability=0.2,
        min_gain=0.1,
    )
    assert touching.accuracy == ("unresolved", "outside")
    assert touching.leading_strategy is None


def test_roundoff_guard_scales_with_rare_populations():
    rare = example(
        estimates=[4e-20, 1e-20, 1e-20, 4e-20],
        reference_probability=1e-20,
        tolerance=1e-20,
        min_gain=1e-20,
    )
    assert rare.accuracy == ("within", "outside")
    assert rare.leading_strategy == "a"


@pytest.mark.parametrize(
    "overrides",
    [
        {"estimates": [0, 0, 1, np.nan]},
        {"estimates": [0, 0, 1, np.inf]},
        {"estimates": [0, 0, 1, 1.01]},
        {"estimates": [0, 0, -0.1, 1]},
        {"estimates": [0, 0, 1, True]},
        {"estimates": np.ma.array([0, 0, 1, 1], mask=[0, 1, 0, 0])},
        {"estimates": puw.quantity([0, 0, 1, 1], "nm")},
        {"estimates": [[0, 0], [1, 1]]},
        {"estimates": [0, 1, 1]},
        {"reference_probability": None},
        {"reference_probability": np.nan},
        {"reference_probability": puw.quantity(1, "kelvin")},
        {"tolerance": -0.1},
        {"tolerance": True},
        {"min_gain": 1.1},
        {"strategies": ["a", "b", "a", " "]},
        {"strategies": ["a", "b", "a", 2]},
        {"strategies": ["a"] * 4},
        {"strategies": ["a", "b", "c", "a"]},
        {"campaign_ids": [1] * 4},
        {"campaign_ids": [1, 2, 2, 1]},  # duplicate cells and missing pairs
        {"campaign_ids": [1, 1, 2, 3]},
        {"campaign_ids": [1, 1, 2, -1]},
        {"integration_steps": 9000},
        {"integration_steps": [0] * 4},
        {"integration_steps": [1, 1, 2, 2]},
        {"integration_steps": [2, 1, 1, 2]},  # equal within campaign only
        {"integration_steps": [1.0] * 4},
        {"integration_steps": [True] * 4},
    ],
)
def test_invalid_or_incomplete_campaigns_are_rejected(overrides):
    with pytest.raises(lmt.ArgumentError):
        example(**overrides)
