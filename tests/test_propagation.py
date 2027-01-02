"""Check molecular provenance, support and empirical prediction horizons."""

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt import kinetics as k

m = pytest.importorskip("metabasis")
pytestmark = pytest.mark.skipif(
    not hasattr(m, "characterize_basins")
    or not hasattr(m.StochasticNetwork, "propagate"),
    reason="Requires Metabasis basin statistics and propagation",
)


def run(name, row, **kw):
    return k.StateTrajectory(name, row, 10 * np.arange(len(row)), **kw)


def test_crossings_leave_source_identities_and_unresolved_intact():
    row = (
        [10, 11, 10, 12, 10, 10, 10] * 15
        + [20, 20, 21, 20, 22, 20, 20] * 15
        + [30, -1, 10]
    )
    t = k.build_transition_network([run("a", row)], dt=1, unassigned="gap")
    b = k.ssd_basins(t, dimension=1)
    x = k.basin_traffic(b)
    assert [(r.trajectory_id, *edge) for r, *edge in x.iter_exits()] == [
        ("a", 1040, 1050, 10, 20),
        ("a", 2090, 2100, 20, -1),
    ]
    assert x.profile.basin(20).unknown == 1
    assert x.profile.basin(10).exits == 1
    t.network.add_trajectories([[10, 10]])
    with pytest.raises(lmt.ArgumentError):
        k.basin_traffic(b)


@pytest.mark.parametrize("sliding,n", [(True, 4), (False, 2)])
def test_offsets_and_unobserved_internal_gap(sliding, n):
    train = run("a", [2, 7, 2, 7, 2, 7, -1, 7, 2, 7, 2, 7, 2])
    graph = k.build_transition_network([train], dt="0.1 ns", unassigned="gap")
    test = run(
        "b",
        [2, 7, 2, 7, 2, 7, 2, 7, 2, 7, 2, 7, 2],
        gap_mask=[False] * 6 + [True] + [False] * 6,
    )
    r = k.check_propagation(graph, [test], lag=2, sliding=sliding, within=[2])
    assert puw.get_value(r.elapsed, to_unit="ps") == pytest.approx(400)
    assert r.counts.sum() == n
    assert r.coverage == 1
    np.testing.assert_array_equal(r.predicted, np.eye(2))
    np.testing.assert_array_equal(r.observed_survival, [1, 0])
    np.testing.assert_array_equal(r.predicted_survival, [1, 0])


def test_terminal_training_and_new_origins_never_imputed():
    graph = k.build_transition_network([run("a", [2, 2, 3]), run("b", [4, 4, 4])], dt=1)
    r = k.check_propagation(graph, [run("c", [2, 3, 4, 8, 9, 10])])
    np.testing.assert_allclose(
        r.total_variation, [np.nan, np.nan, 1, np.nan], equal_nan=True
    )
    assert r.coverage == 0.25
    assert r.counts.sum() == 4
    with pytest.raises(lmt.ArgumentError):
        k.check_propagation(graph, [run("a", [2, 2, 2], segment_id="new")])
    with pytest.raises(lmt.ArgumentError):
        k.check_propagation(graph, [run("d", [2, 2, 2])], lag=0)
    with pytest.raises(lmt.ArgumentError):
        k.check_propagation(graph, [run("d", [2, 2, 2])], within=[9])


def test_known_process_and_blind_projection():
    from devtools.studies.check_propagation import four_state

    results = list(four_state())
    assert len(results) == 6
    for _, _, r in results:
        assert r.total_variation[0] < 0.02
        assert abs(r.predicted_survival[0] - r.observed_survival[0]) < 0.02
    assert results[2][2].predicted_survival[0] > 0.7
    assert results[-1][2].predicted_survival[0] < 0.001
