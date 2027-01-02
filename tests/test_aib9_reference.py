"""Reconstruct the Aib9 reference observations with no engine or checkpoints."""

import hashlib
import json
from itertools import groupby

import numpy as np
import pytest
import pyunitwizard as puw

from devtools.studies._quantities import read_values as read
from devtools.studies.summarize_aib9_reference import (
    DATA,
    check_full_states,
    check_overlap,
    schedule,
)
from landscapemt.diagnostics import (
    basin_discovery,
    npt_block_drift,
    simulation_throughput,
)
from landscapemt.kinetics import StateTrajectory, extract_passages


@pytest.fixture(scope="module")
def panel():
    with np.load(DATA / "reference.npz", allow_pickle=False) as raw:
        return dict(raw)


def test_reference_starts_from_four_matched_100_ps_states(panel):
    path = DATA / "replication.npz"
    assert (
        panel["parent_sha256"].item() == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    np.testing.assert_array_equal(panel["names"], ["R1", "R2", "L1", "L2"])
    np.testing.assert_array_equal(panel["frames"], [717, 717, 3092, 3092])
    np.testing.assert_array_equal(
        panel["seeds"], 990001 + 10 * np.arange(4)[:, None] + np.arange(2)
    )
    np.testing.assert_array_equal(panel["steps"], np.arange(50001) * 100)
    np.testing.assert_array_equal(panel["full_rows"], np.arange(0, 50001, 50))
    np.testing.assert_array_equal(panel["block_ends"], np.arange(500, 50001, 500))
    assert read(panel, "dt", "fs") == pytest.approx(2)
    assert read(panel, "parent_time", "ps") == pytest.approx(100)
    assert panel["restored"].shape == (4, 100)
    assert not panel["restored"].any()
    assert panel["platform"] == "OpenCL" and panel["precision"] == "mixed"
    np.testing.assert_array_equal(panel["mesh"], np.full((4, 3), 42))
    np.testing.assert_allclose(read(panel, "alpha", "1/nm"), 2.4320192215603593)
    assert np.all(panel["launch_relative_rms"] < 3e-5)
    gap = np.abs(read(panel, "launch_gap", "kJ/mol"))
    assert gap.shape == (4, 2) and np.all(gap < [0.1, 0.01])
    with np.load(path, allow_pickle=False) as parent:
        row = parent["checkpoint_rows"][1]
        for key in ("cores", "labels"):
            np.testing.assert_array_equal(panel[key][:, 0], parent[key][:, row])
        np.testing.assert_allclose(
            read(panel, "volumes", "nm**3")[:, 0],
            np.linalg.det(read(parent, "boxes", "nm")[:, row]),
        )
        np.testing.assert_allclose(
            read(panel, "potential", "kJ/mol")[:, 0],
            read(parent, "energies", "kJ/mol")[:, row, 0],
            rtol=0,
            atol=0.2,
        )


def test_decode_all_observations_and_recover_the_final_peptides(panel):
    with np.load(DATA / "reference_angles.npz", allow_pickle=False) as raw:
        for key in ("steps", "names"):
            np.testing.assert_array_equal(raw[key], panel[key])
        np.testing.assert_array_equal(raw["residues"], np.arange(3, 8))
        np.testing.assert_array_equal(raw["pairs"], ["phi", "psi"])
        angles = read(raw, "central_angles", "rad")
        q = raw["quartets"]
    with np.load(DATA / "aib9.npz", allow_pickle=False) as source:
        np.testing.assert_array_equal(q, source["quartets"][4:14])
    assert angles.shape == (4, 50001, 10)
    assert np.max(np.abs(angles)) <= np.pi + 2e-7
    labels = np.zeros((4, 50001), dtype=int)
    for phi in np.moveaxis(angles[..., ::2], -1, 0):
        labels = 2 * labels + (phi > 0)
    np.testing.assert_array_equal(labels, panel["labels"])
    right = (angles.max(axis=-1) < 0) & (angles.min(axis=-1) > -np.pi / 2)
    left = (angles.min(axis=-1) > 0) & (angles.max(axis=-1) < np.pi / 2)
    np.testing.assert_array_equal(np.select([right, left], [0, 31], 32), panel["cores"])
    np.testing.assert_array_equal(panel["cores"][:, 0], [0, 0, 31, 31])
    assert np.all(read(panel, "max_angle_error", "rad") < 1e-5)
    xyz = read(panel, "final_positions", "nm")
    assert xyz.shape == read(panel, "final_velocities", "nm/ps").shape == (4, 4749, 3)
    np.testing.assert_allclose(
        np.linalg.det(read(panel, "final_box", "nm")),
        read(panel, "volumes", "nm**3")[:, -1],
    )
    water = xyz[:, 129:].reshape(4, 1540, 3, 3)
    np.testing.assert_allclose(
        np.linalg.norm(water[:, :, 1:] - water[:, :, :1], axis=-1),
        0.09572,
        atol=2e-6,
        rtol=0,
    )
    for x, final in zip(xyz, angles[:, -1], strict=True):
        check_full_states({"positions": x[None], "angles": final[None]}, q)


def _runs(labels):
    for path, row in enumerate(labels):
        start = 0
        for label, items in groupby(row):
            length = sum(1 for _ in items)
            yield path, label, start, length
            start += length


@pytest.mark.parametrize("dwell", [1, 101])
def test_confirmations_use_a_single_path_and_credit_the_last_sample(panel, dwell):
    labels = panel["labels"]
    result = basin_discovery(
        labels, n_basins=32, initially_visited=[0, 31], min_dwell=dwell
    )
    expected = [
        (i, state, start, start + dwell - 1)
        for i, state, start, length in _runs(labels)
        if start and length >= dwell
    ]
    expected.sort(key=lambda visit: visit[-1])
    np.testing.assert_array_equal(result.visits, expected)
    first = np.full(32, -1)
    first[[0, 31]] = 0
    for _, state, _, confirmation in expected:
        if first[state] < 0:
            first[state] = confirmation
    np.testing.assert_array_equal(result.first_confirmation, first)
    assert result.n_discoveries == (first > 0).sum()
    budgets = np.array([1, 2, 5, 10]) * 5000
    observed = result.coverage[budgets] * 32 - 2
    np.testing.assert_array_equal(
        observed, [7, 9, 15, 25] if dwell == 1 else [2, 4, 9, 14]
    )


def test_sparse_grid_hides_exits_and_can_miss_confirmed_launches(panel):
    labels, saved = panel["labels"], panel["full_rows"]
    coarse = basin_discovery(
        labels[:, saved], n_basins=32, min_dwell=3, initially_visited=[0, 31]
    )
    np.testing.assert_array_equal(
        coarse.coverage[[100, 200, 500, 1000]] * 32 - 2, [2, 4, 9, 15]
    )
    np.testing.assert_array_equal(
        coarse.visits[coarse.visits[:, 1] == 12][0], [0, 12, 655, 657]
    )
    window = labels[0, saved[655] : saved[657] + 1]
    assert (window == 12).sum() == 87 and (window == 8).sum() == 14
    assert max(size for _, state, _, size in _runs(labels) if state == 12) == 94

    # Compare the first full row at or after confirmation with the exclusive
    # end of each visit, independently of the Cookbook's slice check.
    visits = []
    for _, state, start, length in _runs(labels):
        if state in (0, 31) or length < 101:
            continue
        frame = saved[np.searchsorted(saved, start + 100)]
        visits.append((start, state, frame < start + length))
    first = {}
    available = set()
    for _, state, eligible in sorted(visits):
        first.setdefault(state, eligible)
        if eligible:
            available.add(state)
    assert len(visits) == 74 and sum(v[2] for v in visits) == 57
    assert len(first) == 14 and sum(first.values()) == 8
    assert first.keys() - available == {29}


@pytest.mark.parametrize("field", ["cores", "labels"])
def test_passages_stay_within_each_path(panel, field):
    paths = [
        StateTrajectory(name, row, np.arange(len(row)))
        for name, row in zip(panel["names"], panel[field], strict=True)
    ]
    observed = extract_passages(paths, endpoints=(0, 31), dt="0.2 ps", min_dwell=101)
    previous = {}
    expected = []
    for i, state, start, length in _runs(panel[field]):
        if state in (0, 31) and length >= 101:
            if i in previous and previous[i][0] != state:
                expected.append((i, previous[i][1], start, start + 100))
            previous[i] = state, start + length - 1
    assert not expected
    assert not (panel[field] == 31 - panel[field][:, :1]).any()
    assert [
        (p.trajectory_index, p.departure, p.arrival, p.confirmation)
        for p in observed.passages
    ] == expected


def test_thermal_blocks_exclude_initial_sample(panel):
    t = read(panel, "temperatures", "K")
    v = read(panel, "volumes", "nm**3")
    u = read(panel, "potential", "kJ/mol")
    assert t.shape == v.shape == u.shape == (4, 50001)
    assert (v > 0).all() and (t > 0).all()
    assert panel["dof"] == 9554 and panel["n_atoms"] == 4749
    blocks = npt_block_drift(
        puw.quantity(t, "K"),
        puw.quantity(v, "nm**3"),
        puw.quantity(u, "kJ/mol"),
        block_size=5000,
        n_atoms=4749,
    )
    np.testing.assert_array_equal(blocks.block_ends, np.arange(1, 11) * 5000)
    for measured, original, unit in (
        (blocks.mean_temperature, t, "K"),
        (blocks.mean_volume, v, "nm**3"),
        (blocks.mean_potential_energy, u, "kJ/mol"),
    ):
        np.testing.assert_allclose(
            puw.get_value(measured, to_unit=unit),
            original[:, 1:].reshape(4, 10, 5000).mean(axis=-1),
        )
    assert (blocks.volume_changes > 0).all()


def test_throughput_counts_wall_time_once_despite_overlap(panel):
    sample = read(panel, "elapsed", "s")
    duration = read(panel, "wall_times", "s")
    offset = read(panel, "start_offsets", "s")
    assert sample.shape == (4, 100) and (sample > 0).all()
    assert np.all(duration > sample.sum(axis=1))
    stop = offset + duration
    assert stop[0] <= offset[3] and stop[2] <= offset[1]
    assert max(offset[0], offset[2]) < min(stop[0], stop[2])
    assert max(offset[1], offset[3]) < min(stop[1], stop[3])
    span = stop.max() - offset.min()
    rates = simulation_throughput(
        puw.quantity(np.full(4, 10), "ns"),
        puw.quantity(duration, "s"),
        start_offsets=puw.quantity(offset, "s"),
    )
    assert puw.get_value(rates.total_simulated_time, to_unit="ns") == pytest.approx(40)
    assert puw.get_value(rates.campaign_duration, to_unit="s") == pytest.approx(span)
    assert puw.get_value(rates.campaign_rate, to_unit="ns/day") == pytest.approx(
        40 * 86400 / span
    )
    assert puw.get_value(rates.pooled_rate, to_unit="ns/day") == pytest.approx(
        40 * 86400 / duration.sum()
    )


def test_schedule_requires_all_four_workers_or_none(tmp_path):
    assert schedule(tmp_path) is None
    for i in range(4):
        path = tmp_path / f"timing{i}.json"
        record = dict(path=i, unit="s", offset=i, elapsed=12)
        path.write_text(json.dumps(record))
        if i < 3:
            with pytest.raises(ValueError, match="Missing worker"):
                schedule(tmp_path)
    np.testing.assert_array_equal(schedule(tmp_path), [[0, 1, 2, 3], [12, 12, 12, 12]])
    for bad in [
        dict(path=0),
        dict(unit="min"),
        dict(offset=-1),
        dict(elapsed=0),
        dict(elapsed=np.inf),
    ]:
        path.write_text(json.dumps(record | bad))
        with pytest.raises(ValueError):
            schedule(tmp_path)


def test_overlap_checks_both_sides_of_a_boundary():
    keys = [
        "positions",
        "velocities",
        "boxes",
        "angles",
        "energies",
        "temperatures",
        "labels",
        "cores",
    ]
    before = {key: np.array([0, 1]) for key in keys}
    after = {key: np.array([1, 2]) for key in keys}
    check_overlap(before, after)
    for key in keys:
        with pytest.raises(AssertionError):
            check_overlap(before, after | {key: np.array([0, 2])})
