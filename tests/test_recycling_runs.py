"""A zero-hit history is a valid independent replicate."""

from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from devtools.studies._quantities import read_values
from devtools.studies.check_recycling_runs import analyze, run


def test_stochastic_interval():
    path = (
        Path(__file__).parents[1]
        / "docs/content/benchlab/benchmarks/recycling_runs.npz"
    )
    with np.load(path, allow_pickle=False) as data:
        assert read_values(data, "iteration_time", "ps") == 2
        rows = data["arrivals"]
        events = data["splits"]
        np.testing.assert_array_equal(rows[0], run(data["seeds"][0])[0])
    assert len(events) == 64 and np.all(events > 0) and events.sum() == 37095
    r = analyze(rows)
    low, high = (puw.get_value(x, to_unit="ps") for x in r.mfpt_interval)
    assert low < 24 < high
    assert puw.get_value(r.mfpt, to_unit="ps") == pytest.approx(24.0251858455)


def test_zero_bootstrap_flux_and_missing_support():
    estimate = lmt.rare_events.recycling_ensemble
    opts = dict(iteration_time="0.002 ns", independent_runs=True)
    rows = [[0, 0], [1, 0]]
    r = estimate(rows, stationary_recycling=True, **opts)
    assert puw.get_value(r.mfpt, to_unit="ps") == pytest.approx(8)
    assert r.mfpt_interval[1] is None
    assert r.metadata["zero_runs"] == 1 and r.metadata["zero_draws"] > 0
    assert estimate(rows, **opts).mfpt_interval is None
    assert estimate(np.zeros((3, 2)), stationary_recycling=True, **opts).mfpt is None
    for bad in ([[0.1], [0.2, 0.3]], [[1, 1]], [1, 0]):
        with pytest.raises(lmt.ArgumentError):
            estimate(bad, **opts)
    with pytest.raises(lmt.ArgumentError):
        estimate(rows, iteration_time="2 ps", independent_runs=False)
