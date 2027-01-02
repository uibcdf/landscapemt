"""Compare jackknife omissions with explicit refits using global frame IDs."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import landscapemt as lmt

rw = lmt.reweighting


def test_ordered_refits():
    pytest.importorskip("pymbar")
    rng = np.random.default_rng(10)
    x = rng.normal(size=64)
    order = rng.permutation(len(x))
    states = np.repeat([0, 1], 32)
    samples = rw.MultistateSamples(
        np.stack([x, -x])[:, order],
        states[order],
        np.column_stack((states, np.arange(64) % 32))[order],
        unsampled_reduced_potentials=np.zeros((1, 64)),
    )
    v = (x[order] > 0).astype(float)
    opts = dict(observable=v, n_blocks=4, unsampled_state=0)
    result = rw.mbar_jackknife(samples, **opts)
    np.testing.assert_array_equal(result.block_ids, samples.source_indices[:, 1] // 8)
    values = []
    for j in range(4):
        keep = result.block_ids != j
        w = rw.multistate_weights(samples.select(keep), unsampled_state=0)
        values.append(w.weights @ v[keep])
    np.testing.assert_allclose(values, result.omissions)
    np.testing.assert_allclose(result.standard_error, np.sqrt(3) * np.std(values))
    for bad in (
        replace(samples, state_indices=np.roll(samples.state_indices, 1)),
        replace(
            samples,
            source_indices=samples.source_indices
            + np.array([[0, 1000]] + [[0, 0]] * 63),
        ),
    ):
        with pytest.raises(lmt.ArgumentError):
            rw.mbar_jackknife(bad, **opts)


def test_report_every_interval():
    path = (
        Path(__file__).parents[1]
        / "docs/content/benchlab/benchmarks/window_coverage.csv"
    )
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["seed"] for r in rows}) == 128
    assert sum(int(r["covered"]) for r in rows) == 123
    assert min(float(r["overlap"]) for r in rows) > 1e-6
