"""Saved multistate data, observation identity and PyMBAR controls."""

import importlib.util

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.reweighting import MultistateSamples, multistate_weights

requires_pymbar = pytest.mark.skipif(
    importlib.util.find_spec("pymbar") is None, reason="optional PyMBAR"
)


def example():
    # State 0 sampled four times, state 2 eight times. State 1 is evaluated
    # everywhere but never sampled. The target probability for x=0 is 2/3.
    x = np.array([0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1])
    states = [0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 0, 2]
    target = np.log(2.0) * x
    sources = [(replica, step) for step in (0, 4, 8, 12) for replica in range(3)]
    return x, MultistateSamples(
        [np.log(3.0) * x, target, np.log(3.0) * (1 - x)],
        states,
        sources,
        unsampled_reduced_potentials=[target],
        structure_indices=np.repeat(np.arange(4), 3),
        metadata={"run_id": "A"},
    )


@requires_pymbar
def test_interleaved_states_preserve_observation_identity_and_target():
    import pymbar

    x, data = example()
    with lmt.attribution():
        result = multistate_weights(data, unsampled_state=0)
    assert result.samples is data
    assert result.metadata["sampled_states"] == [0, 2]
    assert result.metadata["target"] == ("unsampled_state", 0)
    assert result.metadata["attribution"]["references"][0]["title"] == "PyMBAR"
    assert result.metadata["pymbar_version"] == pymbar.__version__
    np.testing.assert_array_equal(result.sample_counts, [4, 8])
    np.testing.assert_allclose(result.weights, np.where(x == 0, 2 / 15, 1 / 21))
    # A direct PyMBAR fit includes the zero-count row in its original position.
    direct = pymbar.MBAR(
        data.reduced_potentials, [4, 0, 8], x_kindices=data.state_indices
    )
    np.testing.assert_allclose(result.weights, direct.weights()[:, 1])
    np.testing.assert_allclose(
        result.overlap_matrix, direct.compute_overlap()["matrix"][::2, ::2]
    )
    for state in (0, 1, 2):
        fit = multistate_weights(data, target_state=state)
        np.testing.assert_allclose(fit.weights, direct.weights()[:, state])
    target = np.log(2.0) * x
    fit = multistate_weights(data, target_reduced_potential=target)
    target[:] = 10
    np.testing.assert_allclose(fit.target_reduced_potential, np.log(2.0) * x)
    np.testing.assert_allclose(result.weights, fit.weights)
    population = lmt.equilibrium.basin_populations(
        x,
        {"left": (-0.5, 0.5), "right": (0.5, 1.5)},
        source_indices=result.samples.source_indices,
        weights=result.weights,
        weight_source=result.metadata["weight_source"],
        uncertainty=None,
    )
    assert population.populations["left"] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(
        population.source_indices["left"], data.source_indices[x == 0]
    )
    with pytest.raises(lmt.InsufficientOverlapError):
        multistate_weights(data, target_state=0, min_overlap=0.99)


@requires_pymbar
def test_filter_refits_use_only_retained_rows_and_preserve_original_ids():
    import pymbar

    _, sample = example()
    keep = sample.source_indices[:, 1] != 4
    retained = sample.select(keep)
    result = multistate_weights(retained, unsampled_state=0)
    np.testing.assert_array_equal(retained.source_indices, sample.source_indices[keep])
    np.testing.assert_array_equal(retained.structure_indices, np.repeat([0, 2, 3], 3))
    assert retained.metadata == {"run_id": "A"}
    np.testing.assert_array_equal(result.sample_counts, [3, 6])
    reference = pymbar.MBAR(
        sample.reduced_potentials[:, keep],
        [3, 0, 6],
        x_kindices=sample.state_indices[keep],
    )
    np.testing.assert_allclose(result.weights, reference.weights()[:, 1])
    with pytest.raises(lmt.ArgumentError, match="at least two sampled"):
        multistate_weights(sample.select(sample.state_indices == 0), target_state=2)


def test_data_detached_and_unavailable_evaluations_remain_distinct():
    u = np.arange(6, dtype=float).reshape(3, 2)
    mask = np.array([[1, 0], [1, 1], [1, 1]], dtype=np.int8)
    ids = np.array([0, 1])
    source = np.array([[0, 7], [1, 7]])
    data = MultistateSamples(u, ids, source, evaluation_mask=mask)
    u[:] = 0
    mask[:] = 1
    ids[:] = source[:] = 0
    assert not data.evaluation_mask[0, 1]
    assert np.isnan(data.reduced_potentials[0, 1])
    assert data.reduced_potentials[1, 1] == 3
    assert data.state_indices[1] == 1 and data.source_indices[0, 1] == 7
    with pytest.raises(ValueError):
        data.state_indices[0] = 1
    with pytest.raises(lmt.ArgumentError, match="sampled-state energy"):
        multistate_weights(data, target_state=2)


@requires_pymbar
def test_incomplete_unused_row_is_not_required_by_dense_fit():
    data = MultistateSamples(
        [[0, 0], [0, 0], [0, np.nan]],
        [0, 1],
        [[0, 7], [1, 7]],
        evaluation_mask=[[1, 1], [1, 1], [1, 0]],
    )
    with pytest.raises(lmt.ArgumentError, match="target energy"):
        multistate_weights(data, target_state=2)
    result = multistate_weights(data, target_state=0)
    np.testing.assert_allclose(result.weights, [0.5, 0.5])


@pytest.mark.parametrize(
    "changed",
    [
        {"state_indices": [0, True]},
        {"state_indices": [0, 0.5]},
        {"state_indices": [0, -1]},
        {"state_indices": [0, 2]},
        {"source_indices": [[1, 4], [1, 4]]},
        {"source_indices": [[1, 4], [0, 0.2]]},
        {"source_indices": [[0, False], [0, 1]]},
        {"source_indices": [[0, 0]]},
        {"structure_indices": [0, 0]},
        {"structure_indices": [0, -1]},
        {"evaluation_mask": [[1, 2], [1, 1]]},
        {"evaluation_mask": [1, 1]},
        {"unsampled_reduced_potentials": [[1]]},
        {"reduced_potentials": np.ma.array([[0, 1], [1, 0]], mask=[[0, 1], [0, 0]])},
        {"reduced_potentials": [[1, 2], [3, np.inf]]},
    ],
)
def test_invalid_saved_inputs(changed):
    fields = dict(
        reduced_potentials=np.zeros((2, 2)),
        state_indices=[0, 1],
        source_indices=[[0, 7], [0, 8]],
    )
    with pytest.raises(lmt.ArgumentError):
        MultistateSamples(**(fields | changed))


def test_selection_and_target_contracts():
    _, data = example()
    for keep in (np.zeros(12, dtype=bool), [True], np.arange(12)):
        with pytest.raises(lmt.ArgumentError):
            data.select(keep)
    for choice in (
        {},
        {"target_state": 2, "unsampled_state": 0},
        {"target_state": True},
        {"target_state": 3},
        {"unsampled_state": 1},
        {"target_reduced_potential": [0]},
    ):
        with pytest.raises(lmt.ArgumentError):
            multistate_weights(data, **choice)
    with pytest.raises(lmt.UnitContractError):
        multistate_weights(
            data, target_reduced_potential=puw.quantity(np.ones(12), "kJ/mol")
        )
    with pytest.raises(lmt.UnitContractError):
        MultistateSamples(
            puw.quantity(np.zeros((2, 2)), "kJ/mol"), [0, 1], [(0, 0), (0, 1)]
        )


def test_missing_pymbar_does_not_prevent_preparation(monkeypatch):
    monkeypatch.setattr(
        "depdigest.core.checker.is_installed", lambda name: name != "pymbar"
    )
    _, data = example()
    with pytest.raises(lmt.LibraryNotFoundError, match="pymbar"):
        multistate_weights(data, target_state=1)
