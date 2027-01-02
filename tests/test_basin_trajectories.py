"""Trace every basin observation through the molecular-to-state mapping."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.equilibrium import basin_populations, free_energy_profile
from landscapemt.kinetics import state_trajectories_from_basins

BASINS = {"left": (-2, -0.25), "right": (0.25, 2)}
IDS = {"right": 30, "left": 10}


@pytest.mark.parametrize("estimator", [basin_populations, free_energy_profile])
@pytest.mark.parametrize(
    "bad",
    [
        [100.2, 100.8, 104.3],
        [False, True, True],
        [10, True, 11],
        [1, -1, 3],
        [1, 2, 2**65],
        ["1", "2", "3"],
        np.array([1, 2, 2**63], dtype=np.uint64),
        np.ma.array([1, 2, 3], mask=[False, True, False]),
        puw.quantity([1, 2, 3], "ps"),
        [[0, 10], [False, 11], [1, 12]],
        [[0, 10], [0.5, 11], [1, 12]],
    ],
)
def test_reject_lossy_source_indices(estimator, bad):
    kw = {"basins": BASINS} if estimator is basin_populations else {"bins": 2}
    with pytest.raises(lmt.ArgumentError, match="source_indices"):
        estimator([-1, 0, 1], source_indices=bad, uncertainty=None, **kw)


@pytest.mark.parametrize(
    "bad",
    [
        [[100], [99.5, 100]],
        [[100], [99, False]],
        [[100], [[99, 100]]],
        np.array([[1, 100], [0, 99], [0, 100.5]]),
    ],
)
def test_validate_each_segment_before_conversion(bad):
    with pytest.raises(lmt.ArgumentError, match="source_indices"):
        basin_populations([[-1], [0, 1]], BASINS, source_indices=bad, uncertainty=None)


def test_signed_trajectory_keys_are_distinct_from_negative_frame_indices():
    result = basin_populations(
        [-1, 1], BASINS, source_indices=[[-1, 1], [-1, 2]], uncertainty=None
    )
    (run,) = state_trajectories_from_basins(result, state_ids=IDS)
    assert run.trajectory_id == -1
    with pytest.raises(lmt.ArgumentError, match="source_indices"):
        basin_populations(
            [-1, 1], BASINS, source_indices=[[1, -1], [1, 2]], uncertainty=None
        )


def test_identical_flat_assignments_have_different_source_histories():
    examples = [
        ([[-1, 0], [1]], [[100, 101], [100]], 0, 101),
        ([[-1], [0, 1]], [[100], [99, 100]], 1, 99),
    ]
    for observations, indices, run, frame in examples:
        result = basin_populations(
            observations, BASINS, source_indices=indices, uncertainty=None
        )
        np.testing.assert_array_equal(result.assignments, [0, -1, 1])
        rows = state_trajectories_from_basins(result, state_ids=IDS)
        assert [
            (r.trajectory_id, f)
            for r in rows
            for s, f in zip(r.states, r.structure_indices, strict=True)
            if s == -1
        ] == [(run, frame)]
        assert [r.structure_indices.tolist() for r in rows] == indices
        assert [r.segment_id for r in rows] == [0, 1]
        assert rows[run].gap_mask is None
        result.assignments[1] = 0
        result.metadata["source_indices"][1, 1] = 999
        assert rows[run].structure_indices[rows[run].states == -1].tolist() == [frame]


@pytest.mark.parametrize(
    "wrong",
    [
        None,
        {},
        {"left": 4},
        {"right": 0, "extra": 1},
        {"left": -1, "right": 1},
        {"left": False, "right": 2},
        {"left": 5, "right": 5},
        {"left": 1.2, "right": 2},
        {"left": 2**63, "right": 1},
    ],
)
def test_require_stable_ids_even_for_unvisited_basins(wrong):
    result = basin_populations([-1, -1], BASINS, uncertainty=None)
    with pytest.raises(lmt.ArgumentError, match="state_ids"):
        state_trajectories_from_basins(result, state_ids=wrong)


def test_mapping_rejects_pooled_trajectories_and_malformed_clocks():
    result = basin_populations(
        [-1, 1], BASINS, source_indices=[[0, 3], [1, 4]], uncertainty=None
    )
    with pytest.raises(lmt.ArgumentError, match="one source"):
        state_trajectories_from_basins(result, state_ids=IDS)
    result = basin_populations([-1, 1], BASINS, uncertainty=None)
    with pytest.raises(lmt.ArgumentError, match="times"):
        state_trajectories_from_basins(result, state_ids=IDS, times=[1])
    with pytest.raises(lmt.UnitContractError):
        state_trajectories_from_basins(
            result, state_ids=IDS, times=puw.quantity([1, 2], "nm")
        )


def test_preserve_two_segments_of_one_source_and_ignore_sample_weights():
    source = np.array([[42, 100], [42, 101], [42, 102], [42, 103]], dtype=np.uint32)
    samples = [[-1, 1], [-1, -1]]
    opts = dict(source_indices=source, uncertainty=None)
    result = basin_populations(samples, BASINS, weights=[[0, 1], [2, 3]], **opts)
    profile = free_energy_profile(samples, bins=2, **opts)
    source[:] = 0
    for r in (result, profile):
        assert r.metadata["trajectory_lengths"] == (2, 2)
        np.testing.assert_array_equal(r.metadata["source_indices"][:, 0], 42)
    rows = state_trajectories_from_basins(result, state_ids=IDS, times=[0, 1, 0, 1])
    assert [(r.trajectory_id, r.segment_id) for r in rows] == [(42, 0), (42, 1)]
    assert [r.states.tolist() for r in rows] == [[10, 30], [10, 10]]
    assert [r.structure_indices.tolist() for r in rows] == [[100, 101], [102, 103]]


def named_runs(order, reverse=False):
    data = {"A": [-1, -1, 1], "B": [1, -1], "C": [-1, 0, 1]}
    names = {"A": 2, "B": 7, "C": 8}
    sources = np.array(
        [(names[k], f + 100) for k in order for f in range(len(data[k]))]
    )
    times = puw.quantity(
        [100 * names[k] + f * 2 for k in order for f in range(len(data[k]))], "ps"
    )
    result = basin_populations(
        [data[k] for k in order],
        dict(reversed(BASINS.items())) if reverse else BASINS,
        uncertainty=None,
        source_indices=sources,
    )
    return state_trajectories_from_basins(result, state_ids=IDS, times=times)


@pytest.mark.parametrize("order", list(permutations("ABC")))
@pytest.mark.parametrize("reverse", [True, False])
def test_every_run_and_basin_order(order, reverse, tmp_path):
    metabasis = pytest.importorskip("metabasis")
    with puw.context(standard_units=["fs", "angstrom"]):
        rows = named_runs(order, reverse)
        mapped = lmt.kinetics.build_transition_network(rows, unassigned="gap")
    assert puw.get_value(mapped.network.dt, to_unit="ps") == pytest.approx(2)
    assert mapped.network.edge_weights == {(10, 10): 1, (10, 30): 1, (30, 10): 1}
    assert {(r.trajectory_id, i, j) for r, i, j in mapped.iter_source_pairs()} == {
        (2, 100, 101),
        (2, 101, 102),
        (7, 100, 101),
    }
    c = mapped.trajectories[order.index("C")]
    assert not c.gap_mask.any()
    np.testing.assert_array_equal(c.structure_indices, [100, 101, 102])
    np.testing.assert_array_equal(c.states, [10, -1, 30])
    np.testing.assert_allclose(puw.get_value(c.times, to_unit="ps"), [800, 802, 804])
    path = tmp_path / "ordered.h5mtb"
    binding = mapped.save_trajectory_archive(path)
    mapped.verify_trajectory_archive(path, binding)
    for size in (1, 2, 8):
        recovered = [[] for _ in rows]
        for block in metabasis.io.iter_trajectory_blocks(path, block_size=size):
            run = recovered[block.trajectory_index]
            assert block.position == len(run)
            run.extend(block.states)
        assert recovered == [r.states.tolist() for r in rows]


def test_archive_requires_the_original_file_and_ordered_map(tmp_path):
    metabasis = pytest.importorskip("metabasis")

    def count(runs):
        return lmt.kinetics.build_transition_network(runs, unassigned="gap")

    runs = named_runs("ABC")
    original = count(runs)
    path = tmp_path / "states.h5mtb"
    with puw.context(standard_units=["fs", "angstrom"]):
        binding = original.save_trajectory_archive(path)
    replay = count(named_runs("ABC", reverse=True))
    replay.verify_trajectory_archive(str(path), binding)
    for size in (1, 2, 8):
        joined = []
        for block in metabasis.io.iter_trajectory_blocks(path, block_size=size):
            row = replay.trajectories[block.trajectory_index]
            for j, state in enumerate(block.states, block.position):
                joined.append((row.trajectory_id, row.structure_indices[j], state))
        assert joined == [
            (2, 100, 10),
            (2, 101, 10),
            (2, 102, 30),
            (7, 100, 30),
            (7, 101, 10),
            (8, 100, 10),
            (8, 101, -1),
            (8, 102, 30),
        ]
    swapped = count(named_runs("CBA"))
    path2 = tmp_path / "swapped.h5mtb"
    swapped.save_trajectory_archive(path2)
    assert original.network.edge_weights == swapped.network.edge_weights
    with pytest.raises(lmt.ArgumentError, match="binding"):
        original.verify_trajectory_archive(path2, binding)
    with pytest.raises(lmt.ArgumentError, match="binding"):
        swapped.verify_trajectory_archive(path, binding)
    for change in [
        dict(structure_indices=[100, 999, 102]),
        dict(structure_indices=[100, 101, 103]),
        dict(gap_mask=[False, True, False]),
        dict(times=puw.quantity([0, 2, 4], "ps")),
        dict(replica_id="other"),
    ]:
        altered = count([*runs[:2], replace(runs[2], **change)])
        assert original.network.edge_weights == altered.network.edge_weights
        with pytest.raises(lmt.ArgumentError, match="binding"):
            altered.verify_trajectory_archive(path, binding)
    with pytest.raises(FileExistsError):
        swapped.save_trajectory_archive(path)
    original.verify_trajectory_archive(path, binding)
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(lmt.ArgumentError, match="binding"):
        original.verify_trajectory_archive(path, binding)


def test_mapping_needs_no_optional_provider(monkeypatch):
    monkeypatch.setattr(
        "depdigest.core.checker.is_installed", lambda name: name != "metabasis"
    )
    runs = named_runs("ABC")
    assert runs[-1].states.tolist() == [10, -1, 30]
    with pytest.raises(lmt.LibraryNotFoundError, match="metabasis"):
        lmt.kinetics.build_transition_network(runs, unassigned="gap")


def test_unassigned_policy_and_physical_interval_are_explicit():
    pytest.importorskip("metabasis")
    runs = named_runs("CBA")
    with pytest.raises(lmt.ArgumentError, match="unassigned"):
        lmt.kinetics.build_transition_network(runs)
    with pytest.raises(lmt.ArgumentError, match="interval"):
        lmt.kinetics.build_transition_network(runs, dt="1 ps", unassigned="gap")
    mapped = lmt.kinetics.build_transition_network(runs, unassigned=20)
    assert mapped.network.edge_weights == {
        (10, 10): 1,
        (10, 30): 1,
        (30, 10): 1,
        (10, 20): 1,
        (20, 30): 1,
    }


def test_dihedral_frames_require_exact_indices_before_structure_access(monkeypatch):
    msm = pytest.importorskip("molsysmt")

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid frame IDs reached the molecular reader")

    monkeypatch.setattr(msm.structure, "get_dihedral_angles", unexpected)
    path = msm.systems["pentalanine"]["traj_pentalanine.h5msm"]
    for frames in ([1, 1.25], [0, True], [-1, 2]):
        with pytest.raises(lmt.ArgumentError, match="structure_indices"):
            lmt.equilibrium.extract_backbone_dihedrals(path, structure_indices=frames)
