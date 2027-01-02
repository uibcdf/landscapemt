"""Check that the experiment changes only parent choice between restarts."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "devtools" / "studies")
    import check_start_selection

    return check_start_selection


def test_slot_matching_changes_neither_set(study):
    uniform = np.array([9, 7, 16, 13, 22, 3])
    balanced = np.array([18, 22, 7, 5, 16, 2])
    paired = study.match_slots(uniform, balanced)
    np.testing.assert_array_equal(paired, [18, 7, 16, 5, 22, 2])
    np.testing.assert_array_equal(np.sort(paired), np.sort(balanced))
    np.testing.assert_array_equal(uniform, [9, 7, 16, 13, 22, 3])


def test_pilot_candidates_uniform_blinding_and_matched_dynamics(study, monkeypatch):
    # Recreate the shortage in campaign 1140 without relying on the exact pilot
    # trajectory being bitwise identical across CPU architectures.
    p = study.protocol
    propagate = p.propagate

    def with_shortage(potential, x, v, steps, seed):
        if steps != p.PILOT:
            return propagate(potential, x, v, steps, seed)
        positions = np.zeros((6, 50, 2))
        positions[:, :, 0] = np.linspace(-0.65, 0.45, 50)
        positions[:, :, 1] = -1
        positions[2, 21, 1] = 1
        pilot = SimpleNamespace(
            positions=positions, velocities=np.zeros_like(positions)
        )
        return pilot, steps * len(x), 0

    monkeypatch.setattr(p, "propagate", with_shortage)
    seed = 114002
    window = study.sample_window(0, seed)
    pilot = window["pilot"]
    mask = np.abs(pilot[:, :, 0]) < 0.5
    mask[:, :20] = False
    mask[:, -1] = False
    np.testing.assert_array_equal(mask, window["eligible"])
    sources = np.argwhere(mask)
    sources[:, 1] = (sources[:, 1] + 1) * 100
    # Rebuild the uniform draw before inspecting any y coordinate.
    rows = np.random.default_rng(seed + 20).choice(len(sources), 6, replace=False)
    np.testing.assert_array_equal(window["uniform_parents"], sources[rows])
    np.testing.assert_allclose(window["uniform_probabilities"][mask], 6 / len(sources))
    signs = pilot[mask] @ p.AXIS >= 0
    assert signs.sum() == 1
    np.testing.assert_allclose(
        window["balanced_probabilities"][mask], np.where(signs, 1, 5 / (~signs).sum())
    )
    np.testing.assert_array_equal(window["costs"], [30000, 60000, 60000, 60000])
    potential, initial = p.window(0)
    velocity = np.random.default_rng(seed + 40).normal(size=initial.shape)
    for name in ("uniform", "balanced"):
        parents = window[name + "_parents"]
        assert len(np.unique(parents, axis=0)) == 6
        paths, steps = parents.T
        frames = steps // 100 - 1
        assert mask[paths, frames].all()
        assert not window[name + "_probabilities"][~mask].any()
        if name == "balanced":
            assert (pilot[paths, frames] @ p.AXIS >= 0).sum() == 1
        child, _, _ = p.propagate(
            potential, pilot[paths, frames], velocity, p.EXTRA, seed + 50
        )
        np.testing.assert_array_equal(child.positions, window[name])


def test_parent_summary_matches_start_sign_and_omits_transient(study):
    # Two of the three positive starts share a parent, with fractions
    # 0 and 1. The third has fraction 1/2. All negative starts are unrelated.
    paths = np.array([0, 0, 1, 2, 3, 4])
    parents = np.column_stack((paths, [2100, 2200, 2100, 2100, 2100, 2100]))
    pilot = np.ones((6, 50, 2))
    pilot[2:] *= -1
    child = -np.ones((6, 100, 2))
    child[1, 20:] = 1
    child[2, 60:] = 1
    summary = study.parent_summary(
        dict(pilot=pilot, uniform=child, uniform_parents=parents), "uniform"
    )
    assert summary == dict(
        even_windows=1,
        one_sided_windows=0,
        shared_pairs=1,
        matched_groups=1,
        same_gap_sum=1.0,
        different_gap_sum=0.5,
    )


def test_recorded_campaigns_reproduce_the_paired_contrast(study):
    path = (
        ROOT
        / "docs/content/benchlab/synthetic/2d/hidden_slow_coordinate/start_selection.csv"
    )
    with path.open() as file:
        rows = [
            dict(
                campaign=int(row["campaign"]),
                strategy=row["strategy"],
                estimate=float(row["estimate"]),
                steps=int(row["steps"]),
            )
            for row in csv.DictReader(file)
        ]
    report = study.protocol.compare(rows)
    np.testing.assert_array_equal(report.campaign_ids, list(study.CAMPAIGNS))
    assert report.strategy_names == ("balanced", "extend", "uniform")
    assert report.integration_steps == 450_000
    np.testing.assert_allclose(
        report.mean_errors, [0.08393613, 0.06816728, 0.09132162], atol=1e-8
    )
    np.testing.assert_allclose(
        report.gain_intervals[0, 2], [-0.0213964, 0.0361674], atol=1e-7
    )
    assert report.leading_strategy is None
