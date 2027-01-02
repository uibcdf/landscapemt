"""Controls for pilot selection, additional bias and target reconstruction."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        Path(__file__).resolve().parents[1] / "devtools" / "studies"
    )
    import check_sampling_budget

    return check_sampling_budget


@pytest.mark.parametrize("n_negative", [0, 2, 10])
def test_distinct_eligible_parents_and_inclusion_probabilities(study, n_negative):
    positions = np.zeros((1, 50, 2))
    positions[0, 20 : 20 + n_negative, 1] = -1
    positions[0, 40:49, 0] = 0.5  # exclude points on the distance cutoff
    chosen, inclusion, mask = study.select_starts(positions, 0, seed=2)
    np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(20, 40))
    assert np.unique(chosen, axis=0).shape == (6, 2)
    assert mask[tuple(chosen.T)].all()
    negatives = chosen[:, 1] < 20 + n_negative
    assert negatives.sum() == min(3, n_negative)
    if n_negative:
        np.testing.assert_allclose(inclusion[negatives], negatives.sum() / n_negative)
    np.testing.assert_allclose(
        inclusion[~negatives], (~negatives).sum() / (20 - n_negative)
    )
    positions[:, 25:, 0] = 1
    with pytest.raises(ValueError, match="Insufficient"):
        study.select_starts(positions, 0, seed=2)


def test_replay_pilot_and_child_initial_conditions(study):
    data, costs, _ = study.sample(900)
    np.testing.assert_array_equal(costs, [150_000, 300_000, 300_000, 300_000])
    assert np.unique(data["seeds"]).size == data["seeds"].size
    j = 2
    base, initial = study.window(study.CENTERS[j])
    seeds = data["seeds"][j]
    pilot, _, _ = study.propagate(
        base, initial, np.zeros_like(initial), study.PILOT, seeds[0]
    )
    np.testing.assert_array_equal(pilot.positions, data["pilot"][j])
    np.testing.assert_array_equal(pilot.velocities, data["pilot_velocities"][j])
    for i, name in enumerate(study.STRATEGIES, 1):
        paths, steps = data[name + "_parents"][j].T
        frames = steps // study.STRIDE - 1
        x = pilot.positions[paths, frames]
        v = pilot.velocities[paths, frames]
        if name == "restart":
            assert data["eligible"][j, paths, frames].all()
            v = np.random.default_rng(seeds[5]).normal(size=x.shape)
            np.testing.assert_array_equal(data["restart_velocities"][j], v)
        else:
            np.testing.assert_array_equal(steps, study.PILOT)
            np.testing.assert_array_equal(paths, np.arange(6))
        potential = base + study.second_bias() if name == "restrain" else base
        child, _, _ = study.propagate(potential, x, v, study.EXTRA, seeds[i])
        np.testing.assert_array_equal(child.positions, data[name][j])


def test_full_energy_matches_the_reference_model(study):
    points = np.array([[0.0, 0.0], [0.5, -0.7], [-0.3, 0.2], [2.0, -1.0]])
    u = points @ study.AXIS
    v = points @ [-study.AXIS[1], study.AXIS[0]]
    energy = 5 * (u**2 - 1) ** 2 + 0.35 * u + 0.175 * v**2
    for center in study.CENTERS:
        base, _ = study.window(center)
        total = base + study.second_bias()
        expected = energy + 0.75 * (points[:, 0] - center) ** 2 + 4 * u**2
        np.testing.assert_allclose(total.energy(points), expected, rtol=0, atol=1e-12)


@pytest.mark.skipif(
    importlib.util.find_spec("pymbar") is None, reason="optional PyMBAR"
)
def test_common_extra_bias_still_affects_the_unbiased_target(study):
    # Every x is zero. All five sampled states have identical normalized weights.
    # Removing the second bias multiplies the positive-to-negative ratio by exp(3).
    points = np.zeros((5, 6, 100, 2))
    points[:, :3, :, 1] = -0.5 / study.AXIS[1]
    points[:, 3:, :, 1] = 1.0 / study.AXIS[1]
    points[:, :, :20, 1] = -2.0  # transient must never enter the ratio
    raw, _, _ = study.estimate(points, False)
    corrected, _, _ = study.estimate(points, True)
    assert raw == pytest.approx(0.5)
    assert corrected == pytest.approx(1 / (1 + np.exp(-3)))
