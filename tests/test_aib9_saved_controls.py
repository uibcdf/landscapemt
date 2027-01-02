"""Reconstruct the deposited Aib9 outcomes without GPU access."""

import hashlib
import json

import numpy as np
import pytest

from devtools.studies._quantities import put, read_values
from devtools.studies.pack_aib9_controls import worker_times
from devtools.studies.run_aib9_pairs import proposal, score
from devtools.studies.summarize_aib9_reference import DATA, MANIFEST, decode
from landscapemt import diagnostics, kinetics


def test_attempt_costs_before_serialization(tmp_path):
    rows = [
        dict(
            path=i,
            device_index=2,
            target=200,
            start_epoch=20 * i,
            elapsed=20,
            unit="s",
            exit=0,
        )
        for i in range(4)
    ]
    attempts = [
        dict(rows[0], start_epoch=-10, exit=1, elapsed=5),
        *rows,
        dict(rows[1], target=300, start_epoch=100),
    ]
    file = tmp_path / "workers.jsonl"
    file.write_text("".join(json.dumps(row) + "\n" for row in attempts))
    record = {}
    put(record, "sample_times", np.full((4, 200), 0.19), "s")
    worker_times(tmp_path, record, 200)
    np.testing.assert_array_equal(record["worker_exit"], [1, 0, 0, 0, 0])
    assert read_values(record, "worker_times", "s").sum() == 85
    with pytest.raises(ValueError, match="complete worker"):
        worker_times(tmp_path, record, 300)
    put(record, "sample_times", np.full((4, 200), 0.25), "s")
    with pytest.raises(ValueError, match="duration"):
        worker_times(tmp_path, record, 200)
    for bad in [
        dict(unit="min"),
        dict(elapsed=0),
        dict(elapsed=float("nan")),
        dict(start_epoch=float("inf")),
        dict(path=4),
    ]:
        file.write_text(json.dumps(attempts[0] | bad) + "\n")
        with pytest.raises(ValueError, match="worker timing"):
            worker_times(tmp_path, record, 200)


def check_grid(data, tag, blocks):
    assert read_values(data, "dt", "fs") == pytest.approx(2)
    assert read_values(data, "thermostat", "K") == 500
    assert read_values(data, "pressure", "bar") == 1
    assert read_values(data, "relaxation", "ps") == 100
    np.testing.assert_array_equal(data["names"], ["R1", "R2", "L1", "L2"])
    np.testing.assert_array_equal(
        data[tag + "steps"], np.arange(500 * blocks + 1) * 100
    )
    eligible = data[tag + "eligible"]
    np.testing.assert_array_equal(eligible, np.arange(50, blocks * 500 + 1, 50))
    angles = read_values(data, tag + "eligible_angles", "rad")
    assert angles.shape == (4, blocks * 10, 10)
    for key, expected in zip(("labels", "cores"), decode(angles), strict=True):
        labels = data[tag + key]
        assert labels.shape == (4, 500 * blocks + 1)
        np.testing.assert_array_equal(labels[:, eligible], expected)
    assert np.all(data[tag + "launch_relative_rms"] < 3e-5)
    assert np.all(read_values(data, tag + "max_angle_error", "rad") < 1e-5)
    elapsed = read_values(data, tag + "sample_times", "s")
    assert elapsed.shape == (4, blocks) and (elapsed > 0).all()
    assert (data[tag + "volume_changes"] > 0).all()
    temperature = read_values(data, tag + "mean_temperature", "K")
    assert np.max(np.abs(temperature - 500)) < 5
    assert np.all(read_values(data, tag + "mean_volume", "nm**3") > 0)


def test_frozen_control_timing_and_boundaries():
    with np.load(DATA / "pairs.npz", allow_pickle=False) as data:
        check_grid(data, "", 20)
        check_grid(data, "child_", 10)
        frames = data["parent_frames"]
        np.testing.assert_array_equal(frames, [2400, 3350, 2950, 900])
        np.testing.assert_array_equal(data["proposals"][:, 0], frames)
        assert np.isin(data["proposals"], np.arange(50, 5001, 50)).all()
        np.testing.assert_array_equal(data["seeds"][:, 0], 1020001 + 10 * np.arange(4))
        for i, j in enumerate(frames):
            np.testing.assert_array_equal(
                data["child_seeds"][i, 0], proposal(i).child_seeds[0]
            )
            for key in ("labels", "cores"):
                assert data[key][i, j] == data["child_" + key][i, 0]
        actual = read_values(data, "worker_times", "s").sum()
        sample = sum(
            read_values(data, t + "sample_times", "s").sum() for t in ("", "child_")
        )
        assert actual >= sample
        assert np.count_nonzero(data["worker_exit"] == 0) == 4


def test_known_helix_labels_and_copied_branch():
    with np.load(DATA / "pairs.npz", allow_pickle=False) as data:
        frames = data["parent_frames"]
        for key in ("labels", "cores"):
            parents, children = data[key], data["child_" + key]
            ext, restart, branches, there, back = score(
                parents, children, frames, strict_cores=key == "cores"
            )
            assert not there and not back
            for i, branch in enumerate(branches):
                np.testing.assert_array_equal(branch.last_frames, [frames[i], 5000])
                inherited = branch.visits[:, 0] < 4
                assert np.all(branch.visits[inherited, 3] <= frames[i])
            counts = (ext.n_discoveries, restart.n_discoveries)
            if key == "cores":
                assert counts == (0, 0)
                continue
            assert counts == (9, 7)
            for i, pair in enumerate([(1, 3), (6, 5), (0, 0), (2, 1)]):
                outcomes = score(
                    parents[i : i + 1], children[i : i + 1], frames[i : i + 1]
                )
                assert tuple(r.n_discoveries for r in outcomes[:2]) == pair
                assert not outcomes[3] and not outcomes[4]


@pytest.fixture(scope="module")
def continuation():
    with np.load(DATA / "continuation.npz", allow_pickle=False) as data:
        return dict(data)


def test_restored_prefix_and_costs(continuation):
    data = continuation
    blocks = 50 * 10
    assert int(data["planned_blocks"]) == 500
    assert int(data["completed_blocks"]) == blocks
    check_grid(data, "", blocks)
    assert data["restored"].shape == (4, blocks)
    assert data["restored"][:, 100].all()
    assert not data["restored"][:, :100].any()
    assert data["prefix_manifest"].item() == MANIFEST
    path = DATA / "reference.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data["prefix_sha256"].item()
    sample = read_values(data, "sample_times", "s")
    with np.load(path, allow_pickle=False) as prefix:
        for field in (
            "names",
            "seeds",
            "platform",
            "precision",
            "version",
            "device",
            "parent_sha256",
        ):
            np.testing.assert_array_equal(data[field], prefix[field])
        for field in ("labels", "cores"):
            np.testing.assert_array_equal(data[field][:, :50001], prefix[field])
        np.testing.assert_array_equal(
            sample[:, :100], read_values(prefix, "elapsed", "s")
        )
        for field in ("start_offsets", "wall_times"):
            np.testing.assert_array_equal(
                read_values(data, "prefix_" + field, "s"),
                read_values(prefix, field, "s"),
            )
        for key, original, unit in [
            ("mean_temperature", "temperatures", "K"),
            ("mean_volume", "volumes", "nm**3"),
            ("mean_potential_energy", "potential", "kJ/mol"),
        ]:
            measured = read_values(data, key, unit)
            assert measured.shape == (4, blocks // 10)
            blocks_before = read_values(prefix, original, unit)[:, 1:].reshape(
                4, 10, 5000
            )
            np.testing.assert_allclose(measured[:, :10], blocks_before.mean(axis=-1))
    np.testing.assert_array_equal(
        data["thermal_ends"], np.arange(1, blocks // 10 + 1) * 5000
    )
    attempts = read_values(data, "worker_times", "s")
    for i in range(4):
        mask = data["worker_path"] == i
        assert attempts[mask].sum() >= sample[i, 100:].sum()
        assert np.any(
            mask & (data["worker_target"] == blocks) & (data["worker_exit"] == 0)
        )


def test_continued_discovery_includes_pending_visits(continuation):
    rows = continuation["labels"]
    horizons = np.array([1, 2, 5, 10, 20, 30, 40, 50])
    for stride, dwell, expected in [
        (1, 1, [7, 9, 15, 25, 30, 30, 30, 30]),
        (1, 101, [2, 4, 9, 14, 21, 23, 24, 27]),
        (50, 3, [2, 4, 9, 15, 23, 26, 27, 28]),
    ]:
        result = diagnostics.basin_discovery(
            rows[:, ::stride], n_basins=32, min_dwell=dwell, initially_visited=[0, 31]
        )
        index = horizons * 5000 // stride
        np.testing.assert_array_equal(result.coverage[index] * 32 - 2, expected)
    joined = diagnostics.campaign_discovery(
        [rows[:, :50001], rows[:, 50000:]],
        continuous=True,
        n_basins=32,
        min_dwell=101,
        initially_visited=[0, 31],
    )
    direct = diagnostics.basin_discovery(
        rows, n_basins=32, min_dwell=101, initially_visited=[0, 31]
    )
    np.testing.assert_array_equal(joined.visits, direct.visits)
    np.testing.assert_array_equal(joined.first_confirmation, direct.first_confirmation)


@pytest.mark.parametrize("field", ["labels", "cores"])
def test_continued_passages_include_both_directions(continuation, field):
    rows = continuation[field]
    assert np.isin(rows, [0, 31, 32] if field == "cores" else np.arange(32)).all()
    paths = [
        kinetics.StateTrajectory(i, row, np.arange(len(row)))
        for i, row in enumerate(rows)
    ]
    result = kinetics.extract_passages(
        paths, endpoints=(0, 31), min_dwell=101, dt="0.2 ps"
    )
    expected = {
        "labels": [[1, 137927, 147959, 148059, 0, 31]],
        "cores": [[1, 132357, 148958, 149058, 0, 31]],
    }
    assert [
        [
            p.trajectory_index,
            p.departure,
            p.arrival,
            p.confirmation,
            p.route[0],
            p.route[-1],
        ]
        for p in result.passages
    ] == expected[field]


def test_first_inversion_can_end_before_a_restart_state(continuation):
    r2 = continuation["names"].tolist().index("R2")
    signs = continuation["labels"][r2]
    cores = continuation["cores"][r2]
    # The 10 ps grid suggests 20 ps of residence before the first fine confirmation.
    window = np.arange(147900, 148001)
    for rows, missed in ((signs, 5), (cores, 10)):
        assert (rows[window[::50]] == 31).all()
        assert np.count_nonzero(rows[window] != 31) == missed
    saved = continuation["eligible"]
    sign_state = saved[np.searchsorted(saved, 148059)]
    core_index = np.searchsorted(saved, 149058)
    core_state = saved[core_index]
    assert sign_state == 148100 and (signs[148059 : sign_state + 1] == 31).all()
    assert core_state == 149100 and cores[core_state] == 32
    assert np.flatnonzero(cores[149058:] != 31)[0] + 149058 == 149066
    angles = read_values(continuation, "eligible_angles", "rad")
    assert np.rad2deg(angles[r2, core_index, 2]) == pytest.approx(92.6, abs=0.05)
