"""Check the boundary between the adaptive policy and independent scoring."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/content/benchlab/synthetic/2d/hierarchical_funnel"


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "devtools" / "studies")
    import check_adaptive_sampling

    return check_adaptive_sampling


def test_pool_omits_copies_and_keeps_the_hidden_coordinate_out_of_selection(study):
    rng = np.random.default_rng(5)
    positions = rng.normal(size=(2, 4, 51, 2))
    blocks = [SimpleNamespace(positions=x) for x in positions]
    points, sources, cells, centers = study.pool(blocks, 1)
    assert points.shape == (400, 2)
    np.testing.assert_array_equal(
        sources[[0, 49, 200, -1]], [[0, 10], [0, 500], [4, 10], [7, 500]]
    )
    np.testing.assert_array_equal(points, positions[:, :, 1:].reshape(-1, 2))
    assert np.all(sources[:, 1] > 0)
    assert centers.shape[1] == 1
    selections = {
        p: study.choose(p, sources, cells, centers, 47) for p in study.POLICIES
    }
    np.testing.assert_array_equal(selections["extend"][0], [249, 299, 349, 399])
    np.testing.assert_allclose(
        selections["uniform"][1][:, 1:].prod(axis=1), 1 / np.arange(400, 396, -1)
    )
    positions[..., 1] += 1000
    for policy, (expected, decision) in selections.items():
        idx, record = study.choose(policy, *study.pool(blocks, 1)[1:], 47)
        np.testing.assert_array_equal(idx, expected)
        np.testing.assert_array_equal(record, decision)


def test_only_a_continuous_extension_carries_pending_dwell(study):
    labels = np.array([[[0, 0, 1, 1]], [[1, 1, 0, 0]]])
    coverage, first, revisits = study.evaluate(labels, 2, True, 3)
    np.testing.assert_array_equal(coverage, [0.5, 1])
    np.testing.assert_array_equal(first, [0, 40])
    assert revisits == 0
    coverage, first, revisits = study.evaluate(labels, 2, False, 3)
    np.testing.assert_array_equal(coverage, [0.5, 0.5])
    np.testing.assert_array_equal(first, [0, -1])
    assert revisits == 0


def test_one_campaign_keeps_parent_coordinates_and_velocity_provenance(study):
    arms = study.campaign("funnel", 2000)
    for name, arm in arms.items():
        x, v = arm["positions"], arm["velocities"]
        np.testing.assert_array_equal(x[0], arms["extend"]["positions"][0])
        ids, step = arm["parents"].transpose(2, 0, 1)
        assert np.all(ids // 4 < np.arange(1, 9)[:, None])
        np.testing.assert_array_equal(x[1:, :, 0], x[ids // 4, ids % 4, step // 10])
        if name == "extend":
            np.testing.assert_array_equal(v[1:, :, 0], v[:-1, :, -1])
        else:
            for r, seed in enumerate(arm["seeds"][:, 1], 1):
                expected = np.random.default_rng(seed).normal(size=(4, 2)) * np.sqrt(
                    0.9
                )
                np.testing.assert_array_equal(v[r, :, 0], expected)
        result = study.measure("funnel", 2000, name, arm)
        assert result["steps"] == 18_000
        assert result["dwell_1"] >= result["coverage_8"] >= result["dwell_5"]


@pytest.mark.parametrize("name", ["funnel", "hidden", "confirmation"])
def test_public_records_have_paired_pilots_and_reconstructible_coverage(study, name):
    confirm = name == "confirmation"
    ids = study.CONFIRMATION if confirm else study.CAMPAIGNS[name]
    policies = set(study.POLICIES) - ({"inverse_count"} if confirm else set())
    with (RESULTS / f"{name}.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(policies) * len(ids)
    paired = {(int(r["campaign"]), r["strategy"]): r for r in rows}
    final = {}
    for policy in policies:
        final[policy] = []
        for i in ids:
            row = paired[i, policy]
            assert row["coverage_0"] == paired[i, "extend"]["coverage_0"]
            assert int(row["steps"]) == 18_000
            first = np.array(
                [int(row[f"first_{j}"]) for j in range(2 if name == "hidden" else 6)]
            )
            assert first[0] == 0
            assert np.all(
                (first == -1) | ((first % 40 == 0) & (first >= 0) & (first <= 18_000))
            )
            assert int(row["first_new"]) == min(first[first > 2000], default=-1)
            for k in range(9):
                observed = (first >= 0) & (first <= (k + 1) * 2000)
                assert float(row[f"coverage_{k}"]) == observed.mean()
            final[policy].append(float(row["coverage_8"]))
    if name == "hidden":
        return
    candidates = ("fast", "least_counts") if confirm else ("inverse_count",)
    for policy in candidates:
        for baseline in ("extend", "uniform"):
            gain = np.subtract(final[policy], final[baseline])
            low, _ = t.interval(
                1 - 0.05 / (2 * len(candidates)),
                len(ids) - 1,
                loc=gain.mean(),
                scale=gain.std(ddof=1) / np.sqrt(len(ids)),
            )
            assert (low > 0.05) == (confirm or baseline == "uniform")
