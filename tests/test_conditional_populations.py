"""Known joint distributions, periodic regions and unsupported comparisons."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

compare = lmt.diagnostics.conditional_populations
binary = {"zero": (-0.5, 0.5), "one": (0.5, 1.5)}


def classify(x, *, basins=binary, source=None, weights=None):
    return lmt.equilibrium.basin_populations(
        np.asarray(x),
        basins,
        kT=1,
        uncertainty=None,
        source_indices=source,
        weights=weights,
        weight_source="known frequencies" if weights is not None else None,
    )


def test_correct_marginals_hide_distorted_conditional_and_preserve_rows():
    # Both groups have uniform marginals. Only the first has independent x,y.
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    x, y = np.repeat(np.tile(states, (2, 1)), [5, 5, 5, 5, 9, 1, 1, 9], axis=0).T
    groups = np.repeat([3, 91], 20)
    ids = np.column_stack((groups, 13 + 7 * np.arange(len(groups))))
    for values in (x, y):
        for group in (3, 91):
            np.testing.assert_allclose(values[groups == group].mean(), 0.5)
    order = np.random.default_rng(10).permutation(len(groups))
    given = classify(x[order], source=ids[order])
    result = classify(y[order], source=ids[order])
    report = compare(result, given=given)
    assert isinstance(report, lmt.diagnostics.ConditionalPopulations)
    assert report.condition_names == ("zero", "one")
    np.testing.assert_array_equal(report.group_ids, [3, 91])
    np.testing.assert_allclose(report.populations["one"], [[0.5, 0.5], [0.1, 0.9]])
    np.testing.assert_allclose(
        report.total_variation(3, 91), [0.4, 0.4], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        report.total_variation(91, 3), report.total_variation(3, 91)
    )
    np.testing.assert_allclose(report.total_variation(3, 3), 0)
    np.testing.assert_array_equal(
        report.sources(91, "zero"), ids[order][(groups[order] == 91) & (x[order] == 0)]
    )
    assert (
        report.metadata["attribution"]["operation"]
        == "landscapemt.diagnostics.conditional_populations"
    )
    assert (
        "equilibrated" not in report.metadata and "target_error" not in report.metadata
    )


def test_periodic_conditions_and_unassigned_outcomes():
    def basin(values, limits):
        return lmt.equilibrium.basin_populations(
            puw.quantity(values, "degree"),
            {"seam": puw.quantity(limits, "degree")},
            period=puw.quantity([-np.pi, np.pi], "rad"),
            temperature=puw.quantity(300, "K"),
            uncertainty=None,
        )

    with puw.context(standard_units=["pm", "deg", "kcal/mol"]):
        given = basin([170, -180, 180, 179, -170, 0], [170, -170])
        observed = basin([-180, 170, 0, -60, 10, 5], [120, -120])
        report = compare(observed, given=given, groups=[8, 8, 4, 4, 4, 8])
    np.testing.assert_array_equal(report.outside_counts, [1, 1])
    np.testing.assert_array_equal(report.counts, [[2], [2]])
    np.testing.assert_array_equal(report.populations["seam"], [[0], [1]])
    np.testing.assert_array_equal(report.unassigned_fraction, [[1], [0]])
    np.testing.assert_allclose(report.total_variation(8, 4), [1])


def test_local_weights_scaling_and_minimum_support():
    given = classify([0, 0, 1, 1] * 2)
    groups = [4] * 4 + [6] * 4
    result = classify([0, 1, 0, 1] * 2, weights=[1, 3, 0, 0, 10, 30, 4, 4])
    report = compare(result, given=given, groups=groups)
    np.testing.assert_allclose(report.populations["one"], [[0.75, np.nan], [0.75, 0.5]])
    np.testing.assert_allclose(report.effective_sample_size, [[1.6, 0], [1.6, 2]])
    np.testing.assert_array_equal(report.counts, 2)
    np.testing.assert_array_equal(report.supported, [[True, False], [True, True]])
    np.testing.assert_allclose(report.total_variation(4, 6), [0, np.nan])
    np.testing.assert_array_equal(report.sources(4, "one"), [[0, 2], [0, 3]])
    assert report.metadata["weight_source"] == "known frequencies"
    strict = compare(result, given=given, groups=groups, min_effective_count=2)
    np.testing.assert_array_equal(strict.supported, [[False, False], [False, True]])
    assert np.isnan(strict.total_variation(4, 6)).all()
    assert not compare(result, given=given, groups=groups, min_count=3).supported.any()


def test_no_common_conditions_is_not_agreement():
    groups = [0, 0, 1, 1]
    outcome = classify([0, 1, 0, 1])
    for x in ([0, 0, 1, 1], [2, 2, 2, 2]):
        report = compare(outcome, given=classify(x), groups=groups)
        assert np.isnan(report.total_variation(0, 1)).all()
        assert report.sources(0, "one").shape == (0, 2)
        np.testing.assert_equal(report.counts.sum() + report.outside_counts.sum(), 4)


@pytest.mark.parametrize(
    "overrides",
    [
        {"groups": [0]},
        {"groups": [0, True]},
        {"groups": [0, -1]},
        {"groups": [0.0, 1.0]},
        {"groups": puw.quantity([0, 1], "nm")},
        {"min_count": 0},
        {"min_effective_count": False},
        {"result": None},
        {"given": None},
    ],
)
def test_invalid_inputs(overrides):
    args = dict(result=classify([1, 0]), given=classify([0, 1]))
    with pytest.raises(lmt.ArgumentError):
        compare(**(args | overrides))


def test_incompatible_sources_and_weights():
    negative_id = classify([1, 0], source=[[-1, 0], [-1, 1]])
    with pytest.raises(lmt.ArgumentError, match="groups"):
        compare(negative_id, given=negative_id)
    result = classify([1, 0], source=[3, 6], weights=[1, 2])
    with pytest.raises(lmt.ArgumentError, match="same source"):
        compare(result, given=classify([1, 0], source=[6, 3]))
    duplicate = classify([1, 0], source=[3, 3])
    with pytest.raises(lmt.ArgumentError, match="unique"):
        compare(duplicate, given=duplicate)
    with pytest.raises(lmt.ArgumentError, match="weights"):
        compare(result, given=classify([1, 0], source=[3, 6], weights=[2, 1]))
    report = compare(result, given=result)
    with pytest.raises(lmt.ArgumentError, match="group"):
        report.total_variation(0, 1)
    with pytest.raises(lmt.ArgumentError, match="condition"):
        report.sources(0, "missing")
