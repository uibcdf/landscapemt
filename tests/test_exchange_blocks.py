"""Synchronized replica-exchange refits keep whole iterations together."""

from dataclasses import replace

import numpy as np
import pytest

import landscapemt as lmt
from devtools.studies.check_exchange_blocks import estimate, simulate

rw = lmt.reweighting


def test_panel_omissions_match_independent_refits_across_restart():
    pytest.importorskip("pymbar")
    panel, x = simulate(456, 0.7, 32)
    time = panel.source_indices[:, 1]
    joined = rw.join_multistate_segments(
        [panel.select(time <= 39), panel.select(time >= 39)],
        protocol="two normals",
        stride=3,
    )
    assert np.ptp(joined.state_indices[::2]) == 1
    with pytest.raises(lmt.ArgumentError):
        rw.mbar_jackknife(joined, observable=x, n_blocks=4, unsampled_state=0)
    result = estimate(joined, x, 4)
    np.testing.assert_array_equal(result.block_ids, (time - 3) // 24)
    for i in range(4):
        keep = (time <= 24 * i) | (time > 24 * (i + 1))
        direct = rw.multistate_weights(panel.select(keep), unsampled_state=0)
        assert result.omissions[i] == pytest.approx(direct.weights @ x[keep])
    assert result.standard_error == pytest.approx(np.sqrt(3) * np.std(result.omissions))
    order = np.random.default_rng(457).permutation(len(time))
    shuffled = rw.MultistateSamples(
        panel.reduced_potentials[:, order],
        panel.state_indices[order],
        panel.source_indices[order],
        unsampled_reduced_potentials=panel.unsampled_reduced_potentials[:, order],
    )
    np.testing.assert_allclose(
        estimate(shuffled, x[order], 4).omissions, result.omissions
    )


def test_bad_clocks_and_incomplete_permutations():
    panel, x = simulate(789, 0.0, 32)
    states = panel.state_indices.copy()
    states[0] = states[1]
    for bad in (
        replace(panel, state_indices=states),
        replace(panel, source_indices=panel.source_indices * [1, 2]),
    ):
        with pytest.raises(lmt.ArgumentError):
            estimate(bad, x, 4)
    for keep in (
        np.arange(len(x)) != 2,
        ~np.isin(panel.source_indices[:, 1], [6, 9, 12, 15]),
    ):
        with pytest.raises(lmt.ArgumentError):
            estimate(panel.select(keep), x[keep], 4)
