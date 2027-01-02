"""AdaptiveBandit reward, exploration and independent funnel checks."""

import csv
from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/content/benchlab/synthetic/2d/hierarchical_funnel"
select = lmt.sampling.select_adaptive_frames


def bandit(**kwargs):
    defaults = dict(
        source_indices=[[8, 10], [5, 10], [8, 20], [5, 20], [8, 30]],
        cells=[90, 2, 90, 2, 2],
        state_probabilities=[0.8, 0.2],
        exploration=0.75,
        n_starts=2,
        policy="adaptive_bandit",
        seed=41,
    )
    return select(**(defaults | kwargs))


def test_interleaved_segments_have_independent_suffix_rewards_and_action_counts():
    draw = bandit()
    scores = draw.bandit
    assert isinstance(scores, lmt.sampling.BanditScores)
    np.testing.assert_array_equal(draw.cell_ids, [2, 90])
    np.testing.assert_array_equal(draw.counts, [3, 2])
    a, b = np.log([0.8, 0.2])
    expected = [(2 * b + a) / 3, a, (b + a) / 2, a, a]
    np.testing.assert_allclose(scores.rewards, expected)
    np.testing.assert_allclose(scores.values, [a, (expected[0] + expected[2]) / 2])
    np.testing.assert_allclose(
        scores.bonuses, 0.75 * np.sqrt(np.log(5) / np.array([3, 2]))
    )
    np.testing.assert_allclose(draw.scores, scores.values + scores.bonuses)
    np.testing.assert_array_equal(draw.cells[draw.indices], [2, 90])
    np.testing.assert_allclose(draw.draw_probabilities, [1 / 3, 1 / 2])
    assert (
        draw.metadata["attribution"]["references"][0]["doi"]
        == "10.1021/acs.jctc.0c00205"
    )


def test_relabeling_and_model_updates_rescore_the_entire_history():
    before = bandit(exploration=0)
    after = bandit(state_probabilities=[0.2, 0.8], exploration=0)
    assert before.cells[before.indices[0]] == 2
    assert after.cells[after.indices[0]] == 90
    np.testing.assert_allclose(after.bandit.bonuses, 0)
    np.testing.assert_allclose(before.bandit.state_probabilities, [0.8, 0.2])
    merged = bandit(cells=[3] * 5, state_probabilities=[1])
    np.testing.assert_array_equal(merged.bandit.rewards, np.zeros(5))
    np.testing.assert_allclose(merged.draw_probabilities, [1 / 5, 1 / 4])


def test_exploration_favors_sparse_cells_and_ties_are_uniform_without_it():
    flat = [0.5, 0.5]
    draw = bandit(state_probabilities=flat)
    assert draw.cells[draw.indices[0]] == 90
    tied = bandit(state_probabilities=flat, exploration=0)
    np.testing.assert_array_equal(tied.cell_probabilities, [0.5, 1])
    single = bandit(
        source_indices=[[7, 10]], cells=[2], state_probabilities=[1], n_starts=1
    )
    np.testing.assert_array_equal(single.scores, [0])


@pytest.mark.parametrize("skip", [False, True])
def test_saved_decision_is_detached_and_replayable(skip):
    probabilities = np.array([0.65, 0.35])
    draw = bandit(
        source_indices=np.array([[1, 0], [1, 5], [2, 0], [2, 5]]),
        cells=np.array([2, 90, 90, 2]),
        state_probabilities=probabilities,
        skip_digestion=skip,
    )
    probabilities[:] = 0.5
    scores = draw.bandit
    for array in (
        scores.state_probabilities,
        scores.rewards,
        scores.values,
        scores.bonuses,
    ):
        assert not array.flags.writeable
    np.testing.assert_array_equal(scores.state_probabilities, [0.65, 0.35])
    replay = select(
        draw.candidate_sources,
        cells=draw.cells,
        n_starts=len(draw.indices),
        seed=draw.seed,
        policy=draw.policy,
        exploration=scores.exploration,
        state_probabilities=scores.state_probabilities,
    )
    np.testing.assert_array_equal(draw.source_indices, replay.source_indices)
    np.testing.assert_array_equal(draw.scores, replay.scores)


def test_attribution_records_the_actual_method():
    ackredit = pytest.importorskip("ackredit")
    with ackredit.session("bandit"), lmt.attribution():
        draw = bandit()
        record = ackredit.Attribution.from_dict(
            draw.metadata["attribution"]["ackredit"]
        )
        assert "10.1021/acs.jctc.0c00205" in record.report(format="bibtex")


@pytest.mark.parametrize(
    "overrides",
    [
        {"exploration": None},
        {"exploration": -1},
        {"exploration": True},
        {"exploration": np.nan},
        {"exploration": float("inf")},
        {"exploration": puw.quantity(1, "kcal/mol")},
        {"policy": "least_counts"},
        {"policy": "inverse_count"},
        {"goal_scores": [0.2, 0.8]},
        {"scaled_distances": [[0, 1], [1, 0]]},
        {"state_probabilities": None},
        {"state_probabilities": [1]},
        {"state_probabilities": [0, 1]},
        {"state_probabilities": [-0.1, 1.1]},
        {"state_probabilities": [0.2, 0.2]},
        {"state_probabilities": [0.2, np.nan]},
        {"state_probabilities": [[0.8, 0.2]]},
        {"state_probabilities": [True, 0.2]},
        {"state_probabilities": puw.quantity([0.8, 0.2], "ps")},
        {"source_indices": [[8, 10], [5, 10], [8, 20], [5, 20], [8, 40]]},
        {"source_indices": [[8, 30], [5, 10], [8, 20], [5, 20], [8, 10]]},
    ],
)
def test_invalid_history_or_model(overrides):
    with pytest.raises(lmt.ArgumentError):
        bandit(**overrides)


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "devtools" / "studies")
    import check_adaptive_bandit

    return check_adaptive_bandit


def test_online_masses_are_stationary_for_symmetrized_edges(experiment):
    pytest.importorskip("metabasis")
    width = experiment.WIDTH
    sources = np.column_stack((np.repeat([0, 1], width), np.tile(np.arange(width), 2)))
    cells = np.array([10] * (width - 1) + [2] + [5] * width)
    # Every interior observation counts twice and every endpoint once.
    expected = np.array([1, 2 * width - 2, 2 * width - 3]) / (4 * (width - 1))
    np.testing.assert_allclose(experiment.online_masses(sources, cells), expected)


def test_reference_integrates_the_occupied_squares(experiment):
    from scipy.integrate import dblquad

    p = lmt.benchlab.HierarchicalFunnel2D()
    cells = np.array([[0, 0], [-2, -2]])
    weights = np.array(
        [
            dblquad(
                lambda y, x: np.exp(-p.energy([[x, y]])[0] / 0.9),
                i * 0.4,
                (i + 1) * 0.4,
                j * 0.4,
                (j + 1) * 0.4,
            )[0]
            for i, j in cells
        ]
    )
    np.testing.assert_allclose(
        experiment.reference_masses(cells), weights / weights.sum(), rtol=1e-9
    )


@pytest.mark.parametrize("start", ["a", "f"])
def test_shared_inputs_and_campaign_cost(experiment, start):
    pytest.importorskip("metabasis")
    arms = experiment.run(start, 5900)
    online, reference = (arms[name] for name in experiment.SELECTORS)
    np.testing.assert_array_equal(online["positions"][0], reference["positions"][0])
    np.testing.assert_array_equal(online["seeds"], reference["seeds"])
    np.testing.assert_array_equal(
        online["velocities"][1:, :, 0], reference["velocities"][1:, :, 0]
    )
    initial = experiment.INITIAL[start]
    for arm in (online, reference):
        for r in range(1, 9):
            assert arm[f"round_{r}_masses"].sum() == pytest.approx(1)
        row = experiment.study.measure(
            "funnel", 5900, "adaptive_bandit", arm, initial_basin=initial
        )
        assert row[f"first_{initial}"] == 0
        assert row["steps"] == 18000


@pytest.mark.parametrize("start", ["a", "f"])
def test_published_comparisons_are_paired_and_traceable(experiment, start):
    with (DATA / f"bandit_{start}.csv").open() as file:
        rows = list(csv.DictReader(file))
    names = experiment.policies(start)
    assert len(rows) == len(names) * len(experiment.PILOTS[start])
    for pilot in experiment.PILOTS[start]:
        matched = [row for row in rows if int(row["campaign"]) == pilot]
        assert sorted(row["strategy"] for row in matched) == sorted(names)
        for key in ("coverage_0", "pilot_model_tv", "pilot_shared_parents"):
            assert len({row[key] for row in matched}) == 1
        for row in matched:
            assert int(row["steps"]) == 18000
            assert 0 <= float(row["pilot_model_tv"]) <= 1
            assert 0 <= int(row["pilot_shared_parents"]) <= 4
            first = np.array([int(row[f"first_{j}"]) for j in range(6)])
            assert first[experiment.INITIAL[start]] == 0
            assert min(first[first > 2000], default=-1) == int(row["first_new"])
            for k in range(9):
                assert np.mean((first >= 0) & (first <= 2000 * (k + 1))) == float(
                    row[f"coverage_{k}"]
                )
