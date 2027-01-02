"""Independent score checks for kNN-AS, REAP and frozen campaign records."""

import csv
from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

select = lmt.sampling.select_frontier_frames


def draw(x, **kw):
    pool = np.column_stack((np.arange(len(x)), np.full(len(x), 50)))
    return select(pool, features=x, n_starts=2, seed=42, **kw)


def test_boundary_scores_duplicates_and_replay():
    for x in (
        [[0.0], [1.0], [2.0], [3.0], [4.0]],
        [[0.0], [0.0], [0.0], [0.0], [1.0], [2.0]],
        np.random.default_rng(39).normal(size=(24, 3)),
    ):
        x = np.asarray(x)
        f = draw(x, frontier="knn_as", n_neighbors=2)
        for i, q in enumerate(x):
            d = np.linalg.norm(x - q, axis=1)
            d[i] = np.inf
            idx = np.argsort(d, kind="stable")[:2]
            assert f.scores[i] == pytest.approx(
                np.linalg.norm((x[idx] - q).sum(axis=0))
            )
        expected = f.indices.copy()
        x[:] = 0
        round = lmt.sampling.plan_adaptive_round(
            f,
            campaign_id="boundary",
            round_id=0,
            steps_per_child=50,
            seed=346,
            protocol="Euclidean",
        )
        np.testing.assert_array_equal(round.replay().indices, expected)
    f = draw([[0.0], [1.0], [2.0], [3.0], [4.0]], frontier="knn_as", n_neighbors=2)
    np.testing.assert_array_equal(f.scores, [3, 0, 0, 0, 3])
    np.testing.assert_allclose(f.draw_probabilities, [0.5, 1])


def test_reward_bounds_cutoff_ties_and_scale():
    opts = dict(
        frontier="reap",
        feature_cells=[0, 1, 2, 3, 3, 4, 4],
        n_candidates=2,
        previous_weights=[0.5, 0.5],
        max_change=0.1,
    )
    x = np.array([[-4.0, 0], [5, 0], [1, 0], [0, 3], [0, 3], [0, -3], [0, -3]])
    f = draw(x, **opts)
    np.testing.assert_array_equal(f.eligible, [True] * 3 + [False] * 4)
    np.testing.assert_allclose(f.feature_weights, [0.6, 0.4])
    np.testing.assert_array_equal(f.indices, [1, 0])
    g = draw(x * [5, 0.4] + [2, 6], **opts)
    np.testing.assert_allclose(g.scores, f.scores)
    constant = draw(np.zeros_like(x), **opts)
    np.testing.assert_allclose(constant.feature_weights, [0.5, 0.5])
    p = lmt.sampling.plan_adaptive_round(
        f,
        campaign_id="reward",
        round_id=2,
        steps_per_child=500,
        seed=55,
        protocol="cell centers",
    )
    np.testing.assert_array_equal(p.replay().scores, f.scores)
    for bad in (
        dict(previous_weights=[0.2, 0.5]),
        dict(max_change=0),
        dict(n_candidates=9),
        dict(n_neighbors=2),
    ):
        with pytest.raises(lmt.ArgumentError):
            draw(x, **(opts | bad))
    with pytest.raises(lmt.ArgumentError):
        draw(puw.quantity(x, "nm"), frontier="knn_as", n_neighbors=2)


def test_all_paired_outcomes_retained():
    path = (
        Path(__file__).parents[1]
        / "docs/content/benchlab/synthetic/2d/hierarchical_funnel/frontier.csv"
    )
    with path.open() as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 432 and {int(r["steps"]) for r in results} == {18000}
    pilots = {r["campaign"] for r in results}
    assert len(pilots) == 48
    for p in pilots:
        assert len({r["policy"] for r in results if r["campaign"] == p}) == 9
    assert sum(int(r["fallback"]) for r in results) == 5
