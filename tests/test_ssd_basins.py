"""Check Metabasis SSD on source frames, missing edges and directed cycles."""

import numpy as np
import pytest

import landscapemt as lmt

m = pytest.importorskip("metabasis")
pytestmark = pytest.mark.skipif(
    not hasattr(m, "ssd"), reason="Requires public Metabasis SSD"
)


def mapped(*rows):
    return lmt.kinetics.build_transition_network(
        [
            lmt.kinetics.StateTrajectory(i, row, 7 * np.arange(len(row)))
            for i, row in enumerate(rows)
        ],
        dt="2 ps",
        unassigned="gap",
    )


def test_older_metabasis_is_not_silently_replaced(monkeypatch):
    graph = mapped([0, 1, 1, 0])
    monkeypatch.delattr(m, "ssd")
    with pytest.raises(lmt.ArgumentError, match="ssd"):
        lmt.kinetics.ssd_basins(graph, dimension=1)


def test_mapping_matches_original_ids_and_disconnected_wells():
    graph = mapped([10, 10, 11, 10, 10, 10, -1, 10, 11, 10], [30, 30, 31, 30, 30, 30])
    b = lmt.kinetics.ssd_basins(graph, dimension=1, seed=10)
    np.testing.assert_array_equal(sorted(b.result.minima), [10, 30])
    np.testing.assert_array_equal(b.basin_ids[0], [10] * 6 + [-1] + [10] * 3)
    np.testing.assert_array_equal(b.basin_ids[1], [30] * 6)
    assert not any(r.any() for r in b.unresolved)
    assert b.mapped.trajectories[0].structure_indices[-1] == 63
    np.testing.assert_array_equal(
        b.result.basin_ids, m.ssd(graph.network, dimension=1, seed=10).basin_ids
    )


def test_cycle_and_gap_are_distinct():
    run = lmt.kinetics.StateTrajectory(
        "one",
        [10, 11, 12, 10, 10, 9, -1],
        np.arange(7),
        gap_mask=[False] * 5 + [True, False],
    )
    graph = lmt.kinetics.build_transition_network([run], dt=1, unassigned="gap")
    b = lmt.kinetics.ssd_basins(graph, dimension=1)
    assert b.result.n_cycles == 1
    np.testing.assert_array_equal(b.basin_ids[0], -1)
    np.testing.assert_array_equal(b.unresolved[0], [True] * 5 + [False] * 2)
    assert b.mapped.trajectories[0].gap_mask[5]


def test_survival_is_distinct_from_return_or_unresolved():
    from devtools.studies.check_ssd_holdout import retention

    states = np.array([[1, 1, 1], [1, 2, 1], [1, 2, 2], [1, -1, 1], [-1, 1, 1]])
    assert retention(states, states, 2) == (1, 2, 2, 1, 0, None)


def test_single_well_and_edited_graph():
    graph = mapped([0, 1, 1, 1, 0, 1, 2, 1, 1, 2, 1])
    assert lmt.kinetics.ssd_basins(graph, dimension=1).result.minima == (1,)
    graph.network.add_trajectories([[0, 1]])
    with pytest.raises(lmt.ArgumentError):
        lmt.kinetics.ssd_basins(graph, dimension=1)
