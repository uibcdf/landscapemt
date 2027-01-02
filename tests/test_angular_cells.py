"""Fixed periodic partitions of one or several molecular coordinates."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt

assign = lmt.sampling.assign_angular_cells
Q = puw.quantity


def test_wrap_edges_and_nondefault_unit_policy():
    degrees = np.array([-540, -179, -30.000001, -30, 0, 29.999999, 30, 150, 179, 390])
    expected = [3, 3, 5, 0, 0, 0, 1, 3, 3, 1]
    with puw.context(standard_units=["deg", "pm", "kcal/mol"]):
        for data in (Q(degrees, "degree"), Q(np.deg2rad(degrees), "rad")):
            result = assign(data, n_bins=6)
            assert isinstance(result, lmt.sampling.AngularCells)
            np.testing.assert_array_equal(result.cells, expected)
            np.testing.assert_array_equal(
                result.bin_indices, np.array(expected)[:, None]
            )
            assert result.n_bins == 6
            assert not result.cells.flags.writeable
            assert not result.bin_indices.flags.writeable
            assert result.metadata["attribution"]["operation"] == (
                "landscapemt.sampling.assign_angular_cells"
            )


def test_grid_stays_fixed_across_rounds_and_feeds_selector():
    angles = np.array([[120, -120], [-240, 240], [0, 0], [60, 180]])
    before = assign(Q(angles[:2], "degree"), n_bins=3)
    grid = assign(Q(angles, "degree"), n_bins=3)
    np.testing.assert_array_equal(grid.bin_indices, [[1, 2], [1, 2], [0, 0], [1, 2]])
    np.testing.assert_array_equal(grid.cells, [5, 5, 0, 5])
    np.testing.assert_array_equal(grid.cells[:2], before.cells)
    draw = lmt.sampling.select_adaptive_frames(
        [[0, 1], [0, 2], [1, 1], [1, 2]],
        cells=grid.cells,
        n_starts=1,
        policy="least_counts",
    )
    np.testing.assert_array_equal(draw.source_indices, [[1, 1]])


def test_sparse_high_dimensional_grid_does_not_allocate_unobserved_cells():
    data = Q(np.full((1, 63), 180), "degree")
    grid = assign(data, n_bins=2)
    np.testing.assert_array_equal(grid.cells, [np.iinfo(np.int64).max])


@pytest.mark.parametrize("n_bins", [1, True, 3.5, 2**48, 2**21 + 1])
def test_reject_invalid_resolution_or_overflow(n_bins):
    with pytest.raises(lmt.ArgumentError):
        assign(Q([[0, 0, 0]], "rad"), n_bins=n_bins)


@pytest.mark.parametrize(
    "values, error",
    [
        ([1], lmt.UnitContractError),
        (Q([0], "dimensionless"), lmt.UnitContractError),
        (Q([3], "nm"), lmt.UnitContractError),
        (Q([np.nan], "rad"), lmt.ArgumentError),
        (Q([], "rad"), lmt.ArgumentError),
        (Q([[]], "deg"), lmt.ArgumentError),
        (Q(3, "deg"), lmt.ArgumentError),
        (Q([[[0]]], "rad"), lmt.ArgumentError),
        (Q(np.zeros((1, 64)), "rad"), lmt.ArgumentError),
    ],
)
def test_reject_invalid_series(values, error):
    with pytest.raises(error):
        assign(values, n_bins=2)
