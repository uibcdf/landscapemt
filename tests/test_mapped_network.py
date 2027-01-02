"""Trace Metabasis transitions to molecular frames, including saved observations."""

import importlib.util
from collections import Counter
from itertools import pairwise

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.kinetics import StateTrajectory, build_transition_network

requires_metabasis = pytest.mark.skipif(
    importlib.util.find_spec("metabasis") is None,
    reason="optional Metabasis source build",
)


def test_missing_provider_preserves_equilibrium(monkeypatch):
    monkeypatch.setattr(
        "depdigest.core.checker.is_installed", lambda name: name != "metabasis"
    )
    with pytest.raises(lmt.LibraryNotFoundError, match="metabasis") as error:
        build_transition_network([StateTrajectory("A", [1, 2], [8, 9])], dt=1)
    assert "build_transition_network" in str(error.value)
    assert "pip install metabasis" not in str(error.value)
    assert "conda install" not in str(error.value)
    assert (
        lmt.equilibrium.basin_populations(
            [1, 2], {"x": (0, 3)}, uncertainty=None
        ).counts["x"]
        == 2
    )


@requires_metabasis
@pytest.mark.parametrize("reverse", [False, True])
def test_saved_reference_and_frame_pairs(tmp_path, reverse):
    import metabasis

    runs = [
        StateTrajectory("A", [10, 10, 30], [100, 101, 102]),
        StateTrajectory("B", [30, 10], [100, 101]),
        StateTrajectory(
            "C", [10, -1, 30], [100, 101, 102], gap_mask=[False, True, False]
        ),
    ]
    if reverse:
        runs.reverse()
    with puw.context(standard_units=["angstrom", "fs", "degrees", "K", "kcal/mol"]):
        with lmt.attribution():
            result = build_transition_network(runs, dt=puw.quantity(0.002, "ns"))
        net = result.network
        assert puw.get_value(net.dt, to_unit="ps") == pytest.approx(2.0)
        assert net.edge_weights == {(10, 10): 1, (10, 30): 1, (30, 10): 1}
        assert net.n_visits == net.n_transitions == 3
        assert net.n_frames == 7
        assert result.metadata["attribution"]["references"][0]["title"] == "Metabasis"
        assert {(r.trajectory_id, i, j) for r, i, j in result.iter_source_pairs()} == {
            ("A", 100, 101),
            ("A", 101, 102),
            ("B", 100, 101),
        }
        path = tmp_path / "replay.h5mtb"
        net.save(
            path, trajectories=result.state_ids, relation="identity", compression="gzip"
        )
        for size in (1, 2, 8):
            seen = []
            replay = [[] for _ in runs]
            for block in metabasis.io.iter_trajectory_blocks(path, block_size=size):
                row = result.trajectories[block.trajectory_index]
                replay[block.trajectory_index].extend(block.states)
                for j, st in enumerate(block.states, block.position):
                    seen.append((row.trajectory_id, row.structure_indices[j], st))
            assert seen == [
                (r.trajectory_id, i, s)
                for r in runs
                for i, s in zip(r.structure_indices, r.states, strict=True)
            ]
            restored = build_transition_network(
                [
                    StateTrajectory(
                        r.trajectory_id, ids, r.structure_indices, gap_mask=r.gap_mask
                    )
                    for r, ids in zip(runs, replay, strict=True)
                ],
                dt=net.dt,
            )
            assert restored.network.edge_weights == net.edge_weights
            assert [
                (t.trajectory_id, i, j) for t, i, j in restored.iter_source_pairs()
            ] == [(t.trajectory_id, i, j) for t, i, j in result.iter_source_pairs()]

    observed = build_transition_network(
        [StateTrajectory("C", [10, -1, 30], [100, 101, 102])], dt="2 ps", unassigned=20
    )
    assert observed.network.edge_weights == {(10, 20): 1, (20, 30): 1}


@requires_metabasis
def test_unassigned_is_not_a_missing_frame():
    b = lmt.equilibrium.basin_populations(
        [-1, 0, 1],
        {"a": (-2, -0.5), "b": (0.5, 2)},
        uncertainty=None,
    )
    row = StateTrajectory("one", b.assignments, [1, 2, 3])
    with pytest.raises(lmt.ArgumentError, match="unassigned"):
        build_transition_network([row], dt=1)
    with pytest.raises(lmt.ArgumentError):
        build_transition_network([row], dt=1, unassigned=0)
    assert (
        build_transition_network([row], dt=1, unassigned="gap").network.n_transitions
        == 0
    )
    gap = StateTrajectory(
        "one", [0, -1, 1], [1, 2, 3], segment_id=2, gap_mask=[False, True, False]
    )
    mapped = build_transition_network([row, gap], dt=1, unassigned=2)
    assert mapped.network.edge_weights == {(0, 2): 1, (2, 1): 1}
    b.assignments[1] = 1
    assert mapped.trajectories[0].states[1] == -1
    assert mapped.state_ids[0][1] == 2
    assert mapped.state_ids[1][1] == -1


@requires_metabasis
def test_reject_invalid_or_incompatible_runs():
    good = StateTrajectory("A", [10, 30], [10, 20], times="0 ps")
    with pytest.raises(lmt.ArgumentError):
        build_transition_network([good])
    a = StateTrajectory("A", [10, 30], [10, 20], times=puw.quantity([0, 2], "ps"))
    with pytest.raises(lmt.ArgumentError):
        build_transition_network(a)
    with pytest.raises(lmt.ArgumentError):
        build_transition_network([a, a])
    with pytest.raises(lmt.UnitContractError):
        build_transition_network([a], dt=2)
    with pytest.raises(lmt.UnitContractError):
        build_transition_network([a], dt="2 nm")
    with pytest.raises(lmt.ArgumentError):
        build_transition_network([a], dt="3 ps")
    for row in (
        StateTrajectory("B", [20], [9, 10]),
        StateTrajectory("B", [20, 1.2], [9, 10]),
        StateTrajectory("B", [20, 30], [9, 10], gap_mask=[1, 0]),
        StateTrajectory("B", [20, 30], [9, 10], times=puw.quantity([1, 4], "ps")),
    ):
        with pytest.raises(lmt.ArgumentError):
            build_transition_network([a, row], dt="2 ps")


@requires_metabasis
def test_provider_execution_error_is_preserved(monkeypatch):
    import metabasis

    def broken(*args, **kwargs):
        raise RuntimeError("counting failed")

    monkeypatch.setattr(metabasis, "TransitionNetwork", broken)
    with pytest.raises(RuntimeError, match="counting failed"):
        build_transition_network([StateTrajectory("A", [10, 30], [4, 8])], dt=1)


@requires_metabasis
def test_molecular_source_times_gaps_and_periodic_state_ids(tmp_path):
    import metabasis
    import molsysmt as msm

    path = msm.systems["pentalanine"]["traj_pentalanine.h5msm"]
    runs = []
    edges = Counter()
    origins = []
    for start in (0, 200):
        frames = list(range(start, start + 64, 2))
        d = lmt.equilibrium.extract_backbone_dihedrals(
            path, structure_indices=frames, residue_index=2
        )
        a = puw.get_value(d.angles, to_unit="radians")
        bins = np.floor(((a + np.pi) % (2 * np.pi)) * 6 / (2 * np.pi)).astype(int)
        states = 6 * bins[:, 0] + bins[:, 1]
        times = msm.get(path, structure_indices=frames, time=True)
        runs.append(
            StateTrajectory(
                "penta",
                states,
                d.structure_indices,
                segment_id=start,
                times=times,
                gap_mask=d.structure_indices == 220,
            )
        )
        for (i, u), (j, v) in pairwise(zip(frames, states, strict=True)):
            if 220 not in (i, j):
                edges[u, v] += 1
                origins.append((start, i, j))
    mapped = build_transition_network(runs)
    assert puw.get_value(mapped.network.dt, to_unit="ps") == pytest.approx(20.0)
    assert mapped.network.n_frames == 63
    assert mapped.network.n_transitions == 60
    assert mapped.network.n_edges == 38
    assert mapped.network.edge_weights == edges
    assert [(t.segment_id, i, j) for t, i, j in mapped.iter_source_pairs()] == origins
    archive = tmp_path / "pentalanine.h5mtb"
    binding = mapped.save_trajectory_archive(archive)
    restored = build_transition_network(runs)
    restored.verify_trajectory_archive(archive, binding)
    expected = [
        (r.segment_id, frame, -1 if frame == 220 else state)
        for r in runs
        for frame, state in zip(r.structure_indices, r.states, strict=True)
    ]
    for size in (1, 7, 32):
        recovered = []
        for block in metabasis.io.iter_trajectory_blocks(archive, block_size=size):
            run = restored.trajectories[block.trajectory_index]
            for j, state in enumerate(block.states, block.position):
                recovered.append((run.segment_id, run.structure_indices[j], state))
        assert recovered == expected
