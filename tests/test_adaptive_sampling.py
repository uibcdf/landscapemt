"""Hand-calculated restart probabilities and scores on recorded observations."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

select = lmt.sampling.select_adaptive_frames


def pool(n):
    return np.column_stack((np.arange(n) // 3, np.arange(n) % 3 * 10))


def test_inverse_count_draws_from_the_remaining_frames_with_fixed_cell_weights():
    cells = np.array([51, 7, 51, 91, 7, 51])
    draw = select(pool(6), cells=cells, n_starts=6, seed=71)
    assert isinstance(draw, lmt.sampling.AdaptiveFrameSelection)
    assert draw.policy == "inverse_count"
    np.testing.assert_array_equal(draw.cell_ids, [7, 51, 91])
    np.testing.assert_array_equal(draw.counts, [2, 3, 1])
    np.testing.assert_array_equal(np.sort(draw.indices), np.arange(6))
    weights = {7: 1 / 3, 51: 1 / 4, 91: 1 / 2}
    remaining = {7: 2, 51: 3, 91: 1}
    for i, c in enumerate(cells[draw.indices]):
        p = weights[c] / sum(w for j, w in weights.items() if remaining[j])
        assert draw.scores[i] == pytest.approx(weights[c])
        assert draw.cell_probabilities[i] == pytest.approx(p)
        assert draw.within_cell_probabilities[i] == pytest.approx(1 / remaining[c])
        assert draw.draw_probabilities[i] == pytest.approx(p / remaining[c])
        remaining[c] -= 1
    assert draw.draw_probabilities[-1] == 1
    assert draw.metadata["numpy_version"] == np.__version__
    assert draw.metadata["attribution"]["operation"] == (
        "landscapemt.sampling.select_adaptive_frames"
    )


def test_least_counts_uses_distinct_cells_per_pass_and_random_ties():
    cells = np.array([99, 2, 99, 8, 99, 99])
    first = set()
    for seed in range(14):
        draw = select(
            pool(6), cells=cells, n_starts=6, policy="least_counts", seed=seed
        )
        selected = cells[draw.indices]
        first.add(selected[0])
        assert set(selected[:2]) == {2, 8}
        np.testing.assert_array_equal(selected[2:], [99] * 4)
        np.testing.assert_array_equal(draw.scores, [-1, -1, -4, -4, -4, -4])
        np.testing.assert_allclose(draw.cell_probabilities, [0.5, 1, 1, 1, 1, 1])
        np.testing.assert_allclose(
            draw.draw_probabilities, [0.5, 1, 1 / 4, 1 / 3, 1 / 2, 1]
        )
        assert len(np.unique(draw.indices)) == 6
    assert first == {2, 8}


@pytest.mark.parametrize("skip", [True, False])
def test_fast_prefers_diversity_after_the_first_draw_and_preserves_inputs(skip):
    sources = pool(3)
    cells = np.array([91, 2, 10])
    goals = np.array([1, 0.8, 0.7])
    distances = np.array([[0, 0.1, 3], [0.1, 0, 2.9], [3, 2.9, 0]])
    draw = select(
        sources,
        cells=cells,
        policy="fast",
        n_starts=3,
        goal_scores=goals,
        scaled_distances=distances,
        seed=11,
        skip_digestion=skip,
    )
    np.testing.assert_array_equal(cells[draw.indices], [2, 91, 10])
    np.testing.assert_allclose(
        draw.scores,
        [
            1,
            0.7 + 1 - np.exp(-4.5),
            0.8 + 1 - (np.exp(-0.005) + np.exp(-(2.9**2) / 2)) / 2,
        ],
    )
    np.testing.assert_array_equal(draw.draw_probabilities, [1, 1, 1])
    for caller, saved in [
        (sources, draw.candidate_sources),
        (cells, draw.cells),
        (goals, draw.goal_scores),
        (distances, draw.scaled_distances),
    ]:
        assert caller.flags.writeable and not saved.flags.writeable
        caller[:] = 0
    replay = select(
        draw.candidate_sources,
        cells=draw.cells,
        policy=draw.policy,
        n_starts=3,
        goal_scores=draw.goal_scores,
        scaled_distances=draw.scaled_distances,
        seed=draw.seed,
    )
    np.testing.assert_array_equal(replay.source_indices, pool(3)[[1, 0, 2]])
    np.testing.assert_array_equal(replay.scores, draw.scores)
    assert {ref["doi"] for ref in draw.metadata["attribution"]["references"]} == {
        "10.1021/acs.jctc.5b00737",
        "10.1021/acs.jctc.8b00500",
    }


def test_fast_records_papers_in_the_callers_attribution_session():
    ackredit = pytest.importorskip("ackredit")
    with ackredit.session("adaptive_sampling"), lmt.attribution():
        selected = select(
            pool(2),
            cells=[2, 5],
            policy="fast",
            n_starts=1,
            goal_scores=[0.2, 0.8],
            scaled_distances=[[0, 1], [1, 0]],
        )
        workflow = ackredit.get_attribution().to_dict()
    saved = ackredit.Attribution.from_dict(selected.metadata["attribution"]["ackredit"])
    bibliography = saved.report(format="bibtex")
    items = {item["id"] for item in workflow["items"]}
    for doi in ("10.1021/acs.jctc.5b00737", "10.1021/acs.jctc.8b00500"):
        assert doi in bibliography and f"doi:{doi}" in items


def test_fast_scales_counts_and_handles_repeated_use_of_the_same_cell():
    draw = select(
        pool(6),
        cells=[2, 2, 2, 4, 4, 9],
        policy="fast",
        n_starts=6,
        goal_scores=[0, 0.6, 0],
        scaled_distances=np.zeros((3, 3)),
    )
    np.testing.assert_array_equal(draw.cells[draw.indices], [4, 9, 2, 4, 2, 2])
    np.testing.assert_allclose(draw.scores, [1.1, 1, 0, 1.1, 0, 0])
    one = select(
        [[0, 1]],
        cells=[12],
        policy="fast",
        n_starts=1,
        goal_scores=[0],
        scaled_distances=[[0]],
    )
    np.testing.assert_array_equal(one.scores, [0])
    np.testing.assert_array_equal(one.draw_probabilities, [1])


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_indices": [[0, 0], [0, 0], [0, 1]]},
        {"n_starts": 4},
        {"cells": [1, 2]},
        {"cells": [0, -1, 1]},
        {"cells": [0, 1, False]},
        {"policy": "fastest"},
        {"policy": "inverse_count"},
        {"policy": "least_counts"},
        {"goal_scores": None},
        {"goal_scores": [0.2]},
        {"goal_scores": [0.2, 1.1]},
        {"goal_scores": [True, 0.2]},
        {"goal_scores": [np.nan, 0.2]},
        {"goal_scores": np.ma.array([0, 1], mask=[0, 1])},
        {"goal_scores": puw.quantity([0, 1], "ps")},
        {"goal_scores": [0, puw.quantity(1.0, "nm")]},
        {"scaled_distances": None},
        {"scaled_distances": [0, 1]},
        {"scaled_distances": [[0, 2], [1, 0]]},
        {"scaled_distances": [[0, -1], [-1, 0]]},
        {"scaled_distances": [[0, 1], [1, 1]]},
        {"scaled_distances": [[0, np.inf], [np.inf, 0]]},
        {"scaled_distances": puw.quantity([[0, 1], [1, 0]], "nm")},
    ],
)
def test_invalid_policy_inputs(overrides):
    args = dict(
        source_indices=pool(3),
        cells=[4, 6, 6],
        n_starts=2,
        policy="fast",
        goal_scores=[0.2, 0.5],
        scaled_distances=[[0.0, 1], [1, 0]],
    )
    with pytest.raises(lmt.ArgumentError):
        select(**(args | overrides))
