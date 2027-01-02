"""Sampling support when the true distribution is known, estimated or unknown."""

from pathlib import Path

import numpy as np
import pytest

import landscapemt as lmt
from devtools.studies._quantities import read_values
from landscapemt._private.smonitor import ArgumentError

ab = {"A": (-0.5, 0.5), "B": (0.5, 1.5)}
quality = lmt.diagnostics.sampling_quality


def classify(x, regions=ab, **kw):
    return lmt.equilibrium.basin_populations(
        np.asarray(x), regions, kT=1, uncertainty=None, **kw
    )


@pytest.mark.parametrize(
    "states,tv,miss",
    [([0] * 4, 0.25, ("B",)), ([1] * 4, 0.75, ("A",)), ([0] * 3 + [1], 0, ())],
)
def test_disconnected_starts(states, tv, miss):
    result = classify(np.repeat(states, 16).reshape(4, 16, 1))
    q = quality(
        result,
        projection="basins",
        target_masses={"A": 0.75, "B": 0.25},
        independent_runs=True,
    )
    assert q.total_variation == tv and q.unvisited == miss and q.weight_ess == 64
    assert q.max_run_tv == (1 if not tv else 0)
    assert not q.changes.any() and np.isnan(q.temporal_ess).all()
    assert q.tv_interval.shape == (2,)
    assert q.error_interval.shape == (2, 3)


def test_unseen_pocket_and_outside_support():
    r = classify(np.tile([0, 1] * 8, (4, 1)).reshape(4, 16, 1), {**ab, "C": (1.5, 2.5)})
    q = quality(
        r, projection="pocket", target_masses={"A": 0.375, "B": 0.375, "C": 0.25}
    )
    np.testing.assert_allclose(q.signed_error, [0.125, 0.125, -0.25, 0])
    assert q.total_variation == 0.25 and q.unvisited == ("C",)
    np.testing.assert_array_equal(q.temporal_ess[:, :2], 16)
    np.testing.assert_array_equal(q.changes, 15)
    r = classify([0, 1, 2, 0, 1], weights=[10.0, 1, 2, 3, 4], weight_source="test")
    q = quality(r, projection="pocket", discard=1)
    np.testing.assert_allclose(q.masses, [0.3, 0.5, 0.2])
    assert q.total_variation is q.max_run_tv is q.tv_interval is None
    assert q.weight_ess == pytest.approx(100 / 30)


def test_independent_estimate_reorders_basins_and_resamples_both_panels():
    r = classify(np.zeros((4, 12, 1)))
    ref = classify(
        np.repeat([0, 0, 1, 1], 12).reshape(4, 12, 1), dict(reversed(ab.items()))
    )
    q = quality(r, projection="test", target_masses=ref, independent_runs=True)
    np.testing.assert_allclose(q.tv_interval, [0, 1])
    np.testing.assert_allclose(q.signed_error, [0.5, -0.5, 0])
    for bad in (r, {"A": 1}, {"A": 0.2, "B": 0.6}, {"A": 0.5, "B": np.nan}):
        with pytest.raises(ArgumentError):
            quality(r, projection="test", target_masses=bad, independent_runs=True)
    with pytest.raises(ArgumentError):
        quality(
            classify([0, 1, 0], source_indices=[[0, 0], [0, 1], [1, 2]]),
            projection="test",
        )


def test_allomt_irregular_frame_ids_and_known_target():
    pop = classify(
        [0.0, 0.0, 0.0, 1.0],
        weights=[1.0, 1.0, 1.0, 9.0],
        source_indices=[5, 7, 11, 17],
        weight_source="analytical occupancy",
    )
    q = quality(
        pop, projection="A/B", target_masses={"A": 0.25, "B": 0.75}, ordered=False
    )
    assert (
        q.total_variation == 0 and q.changes is None and np.isnan(q.temporal_ess).all()
    )
    with pytest.raises(ArgumentError):
        quality(pop, projection="A/B", ordered=False, discard=1)


def test_independent_mixed_draws_and_temporal_dependence():
    rng = np.random.default_rng(301)
    rows = (rng.random((8, 400, 1)) < 0.25).astype(int)
    mixed = quality(
        classify(rows),
        projection="A/B",
        target_masses={"A": 0.75, "B": 0.25},
        independent_runs=True,
    )
    assert mixed.total_variation < 0.03 and np.all(mixed.changes > 50)
    sticky = quality(classify(np.repeat(rows[:, :40], 10, axis=1)), projection="A/B")
    assert sticky.weight_ess == mixed.weight_ess
    assert sticky.temporal_ess[:, 0].mean() < mixed.temporal_ess[:, 0].mean() / 3


def test_coordinates_confirm_the_two_alanine_panels():
    path = (
        Path(__file__).parents[1]
        / "docs/content/benchlab/molecular/alanine_dipeptide/panels.npz"
    )
    with np.load(path, allow_pickle=False) as data:
        xyz = read_values(data, "coordinates", "nm")
        a, b, c, d = np.moveaxis(xyz[:, :, data["quartets"]], 3, 0)
        e = (c - b) / np.linalg.norm(c - b, axis=-1, keepdims=True)
        v, w = np.cross(e, a - b), np.cross(e, d - c)
        phi = np.arctan2((np.cross(v, w) * e).sum(axis=-1), (v * w).sum(axis=-1))
        angles = read_values(data, "angles", "rad")
        np.testing.assert_allclose(
            (phi - angles + np.pi) % (2 * np.pi) - np.pi, 0, atol=2e-6
        )
        assert len(np.unique(data["seeds"])) == 8 and (angles[:, :, 0] < 0).all()
        np.testing.assert_allclose(
            (angles[:, :, 1] < 0).reshape(2, -1).mean(axis=1), [0.025, 0.026]
        )
