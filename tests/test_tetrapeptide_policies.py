"""Replay molecular campaigns from the public angles without a dynamics engine."""

import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw
from pyunitwizard.record import RecordError

import landscapemt as lmt

DATA = (
    Path(__file__).resolve().parents[1]
    / "docs/content/benchlab/molecular/alanine_tetrapeptide"
)


def rows(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def read(data, field, unit="degree"):
    meta = json.loads(data[field + "_metadata"].item())
    rec = puw.QuantityRecord.from_array(data[field], metadata=meta)
    target = "nm" if field == "launch_positions" else "degree"
    return puw.get_value(rec.to_quantity(field=field, unit=unit), to_unit=target)


@pytest.mark.parametrize(
    "filename,shape",
    [
        ("comparison.npz", (24, 5, 4, 2, 42, 3)),
        ("controls.npz", (18, 1, 19, 2, 42, 3)),
    ],
)
def test_cartesian_launches_reproduce_all_six_torsions(filename, shape):
    with (
        puw.context(standard_units=["angstrom", "rad"]),
        np.load(DATA / filename, allow_pickle=False) as data,
        np.load(DATA / "paths.npz", allow_pickle=False) as old,
    ):
        xyz = read(data, "launch_positions", "angstrom")
        with pytest.raises(RecordError):
            read(data, "launch_positions", "ps")
        assert xyz.shape == shape
        expected = read(data, "restart_angles")[:, :, :, :, 0]
        assert np.isfinite(xyz).all()
        a, b, c, d = np.moveaxis(xyz[..., old["quartets"], :], -2, 0)
    axis = c - b
    length = np.linalg.norm(axis, axis=-1, keepdims=True)
    assert np.all((length > 0.12) & (length < 0.18))
    axis /= length
    n1 = np.cross(b - a, axis)
    n2 = np.cross(axis, d - c)
    x = (n1 * n2).sum(axis=-1)
    y = (np.cross(n1, n2) * axis).sum(axis=-1)
    angles = np.rad2deg(np.arctan2(y, x))
    np.testing.assert_allclose(angles, expected, atol=1e-9, rtol=0)


@pytest.fixture(scope="module")
def experiment():
    with (
        puw.context(standard_units=["rad", "ns", "angstrom"]),
        np.load(DATA / "comparison.npz", allow_pickle=False) as data,
        np.load(DATA / "paths.npz", allow_pickle=False) as old,
    ):
        ids, strategies = data["campaign_ids"], data["strategies"].tolist()
        np.testing.assert_array_equal(ids, np.arange(24))
        assert strategies == [
            "extend",
            "uniform",
            "least_counts/phi",
            "least_counts/psi",
            "adaptive_bandit/phi",
            "adaptive_bandit/psi",
        ]
        roots = read(data, "control_angles", "rad")
        children = read(data, "restart_angles")
        assert roots.shape == (24, 2, 251, 3, 2)
        assert children.shape == (24, 5, 4, 2, 51, 3, 2)
        for angles in (roots, children):
            assert np.all(np.abs(angles) <= 180)
        assert np.all(read(data, "max_error") < 0.002)
        with pytest.raises(RecordError):
            read(data, "restart_angles", "ps")
        initial = read(old, "angles")
        for i in ids:
            run = 0 if i < 12 else 22
            start = initial[old["run"] == run][0]
            np.testing.assert_allclose(
                roots[i, :, 0], np.stack([start, start]), rtol=0, atol=1e-9
            )
        assert len(np.unique(roots[:, :, 1].reshape(48, -1), axis=0)) == 48
    return roots, children, strategies


def replay(history, name, seed):
    segment, frame = np.indices((len(history), 50)).reshape(2, -1)
    source = np.column_stack([segment, frame + 1])
    if name == "uniform":
        draw = lmt.sampling.select_starting_frames(source, seed=seed, n_starts=2)
        return draw.source_indices, [1 / len(source), 1 / (len(source) - 1)]
    policy, axis = name.split("/")
    angles = np.stack(history)[:, 1:, :, int(axis == "psi")]
    # Independently encode the 60 degree grid. Reconstruct the symmetric
    # graph's stationary mass by counting endpoints within each segment.
    cells = (np.floor((angles + 30) / 60).astype(int) % 6) @ [36, 6, 1]
    options = {}
    if policy == "adaptive_bandit":
        endpoints = np.hstack((cells[:, :-1], cells[:, 1:]))
        _, counts = np.unique(endpoints, return_counts=True)
        options.update(exploration=1.0, state_probabilities=counts / counts.sum())
    draw = lmt.sampling.select_adaptive_frames(
        source, cells=cells.ravel(), policy=policy, seed=seed, n_starts=2, **options
    )
    return draw.source_indices, draw.draw_probabilities


def test_parent_draws_and_seeds_use_only_the_eligible_history(experiment):
    roots, children, strategies = experiment
    ledger = rows("parents.csv")
    assert len(ledger) == 960
    earlier = {
        int(r[k])
        for f in ("segments.csv", "duration.csv")
        for r in rows(f)
        for k in ("noise_seed", "velocity_seed")
    }
    records = iter(ledger)
    for i in range(24):
        for arm, name in enumerate(strategies[1:]):
            history = list(roots[i, :, :51])
            for r in range(1, 5):
                seed = 100000 + i * 1000 + 10 * r
                sources, probabilities = replay(history, name, seed)
                for slot, (seg, frame) in enumerate(sources):
                    row = next(records)
                    assert row["start"] == ("---" if i < 12 else "-+-")
                    assert int(row["campaign"]) == i and row["strategy"] == name
                    assert int(row["round"]) == r and int(row["slot"]) == slot
                    assert (int(row["parent_segment"]), int(row["parent_frame"])) == (
                        seg,
                        frame,
                    )
                    assert float(row["draw_probability"]) == pytest.approx(
                        probabilities[slot]
                    )
                    assert int(row["selection_seed"]) == seed
                    assert int(row["velocity_seed"]) == seed + 1 + 2 * slot
                    assert int(row["noise_seed"]) == seed + 2 + 2 * slot
                    assert earlier.isdisjoint(range(seed, seed + 5))
                    np.testing.assert_allclose(
                        children[i, arm, r - 1, slot, 0],
                        history[seg][frame],
                        rtol=0,
                        atol=1e-10,
                    )
                history.extend(children[i, arm, r - 1])


def independent_visits(segments, known, dwell, allow_residence=False):
    """Check every moving window against its predecessor in this segment."""
    first = np.full(8, -1)
    first[known] = 0
    for offset, paths in segments:
        for path in paths:
            windows = np.lib.stride_tricks.sliding_window_view(path, dwell + 1)
            valid = np.all(windows[:, 1:] == windows[:, -1:], axis=1)
            if not (allow_residence and offset):
                valid &= windows[:, 0] != windows[:, 1]
            for j in np.flatnonzero(valid):
                new = windows[j, -1]
                if first[new] == -1 or first[new] > offset + j + dwell:
                    first[new] = offset + j + dwell
    return first


def test_all_confirmations_agree_with_independent_window_scan(experiment):
    roots, children, strategies = experiment
    summary = rows("policies.csv")
    assert len(summary) == 144
    for j, row in enumerate(summary):
        i, arm = divmod(j, 6)
        assert (int(row["campaign"]), row["strategy"]) == (i, strategies[arm])
        assert row["start"] == ("---" if i < 12 else "-+-")
        assert int(row["integration_steps"]) == 250000
        assert int(row["root_seed_base"]) == 100000 + i * 1000
        assert row["first_3"] == row["first_allow_residence"]
        assert int(row["regions_at_50"]) == 1
        known = 0 if i < 12 else 2
        labels = (roots[i, ..., 0] > 0) @ [4, 2, 1]
        segments = [(0, labels)]
        if arm:
            restart = (children[i, arm - 1, ..., 0] > 0) @ [4, 2, 1]
            segments = [(0, labels[:, :51])] + [
                (r * 50, paths) for r, paths in enumerate(restart, 1)
            ]
        for field, dwell in (("3", 3), ("10", 10), ("allow_residence", 3)):
            first = independent_visits(
                segments, known, dwell, field == "allow_residence"
            )
            hits = first[first > 0]
            assert int(row[f"first_{field}"]) == (hits.min() if hits.size else -1)
            if field != "allow_residence":
                assert int(row[f"regions_{field}"]) == 1 + hits.size
            if field == "3":
                for end in range(50, 251, 50):
                    assert int(row[f"regions_at_{end}"]) == 1 + np.count_nonzero(
                        hits <= end
                    )


def test_boundary_sensitivity_and_regions_reached(experiment):
    roots, children, strategies = experiment
    summary = rows("policies.csv")
    destinations = np.zeros((2, 8), dtype=int)
    for i in range(24):
        for arm in range(len(strategies)):
            paths = roots[i, None]
            if arm:
                paths = np.concatenate((paths[:, :, :51], children[i, arm - 1]))
            phi = paths[..., 0]
            labels = (phi > 0) @ [4, 2, 1]
            options = dict(
                n_basins=8,
                min_dwell=3,
                initially_visited=[0 if i < 12 else 2],
                continuous=arm == 0,
            )
            result = lmt.diagnostics.campaign_discovery(labels, **options)
            margin = np.minimum(np.abs(phi), 180 - np.abs(phi)).min(axis=-1)
            core = lmt.diagnostics.campaign_discovery(
                np.where(margin < 20, -1, labels), **options
            )
            row = summary[i * 6 + arm]
            assert result.n_discoveries == int(int(row["first_3"]) > 0)
            assert bool(result.n_discoveries) == bool(core.n_discoveries)
            destinations[i // 12] += result.first_confirmation > 0
    np.testing.assert_array_equal(
        destinations, [[0, 1, 0, 0, 27, 0, 0, 0], [3, 0, 0, 0, 0, 0, 1, 0]]
    )


def test_export_requires_complete_independent_campaigns(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from devtools.studies.summarize_tetrapeptide_policies import summarize

    output = tmp_path / "results"
    for i in range(23):
        (tmp_path / f"{i}.npz").touch()
    with pytest.raises(ValueError, match="exactly one"):
        summarize([tmp_path], output)
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "5.npz").touch()
    with pytest.raises(ValueError, match="exactly one"):
        summarize([tmp_path, duplicate], output)
    assert not output.exists()


@pytest.fixture(scope="module")
def controls():
    with (
        puw.context(standard_units=["rad", "ns", "angstrom"]),
        np.load(DATA / "controls.npz", allow_pickle=False) as data,
        np.load(DATA / "paths.npz", allow_pickle=False) as initial,
    ):
        np.testing.assert_array_equal(data["campaign_ids"], np.arange(24, 42))
        np.testing.assert_array_equal(data["strategies"], ["extend", "uniform"])
        roots = read(data, "control_angles", "rad")
        children = read(data, "restart_angles")
        assert roots.shape == (18, 2, 1001, 3, 2)
        assert children.shape == (18, 1, 19, 2, 51, 3, 2)
        for angles in (roots, children):
            assert np.all(np.abs(angles) <= 180)
        assert np.all(read(data, "max_error") < 0.002)
        source = read(initial, "angles")
        for start, run in enumerate([0, 22]):
            expected = source[initial["run"] == run][0]
            np.testing.assert_allclose(
                roots[9 * start : 9 * (start + 1), :, 0],
                np.broadcast_to(expected, (9, 2, 3, 2)),
                atol=1e-9,
                rtol=0,
            )
        assert len(np.unique(roots[:, :, 1].reshape(36, -1), axis=0)) == 36
    return roots, children


def test_control_parents_never_read_the_continuous_suffix_or_future_rounds(controls):
    roots, children = controls
    ledger = rows("control_parents.csv")
    assert len(ledger) == 18 * 19 * 2
    draws = iter(ledger)
    for i in range(18):
        candidates = list(roots[i, :, :51])
        for r in range(1, 20):
            seed = 100000 + 1000 * (24 + i) + 10 * r
            chosen = np.random.default_rng(seed).choice(100 * r, 2, replace=False)
            for slot, index in enumerate(chosen):
                segment, frame = divmod(index, 50)
                row = next(draws)
                assert (int(row["campaign"]), row["strategy"]) == (24 + i, "uniform")
                assert (int(row["round"]), int(row["slot"])) == (r, slot)
                assert int(row["parent_segment"]) == segment
                assert int(row["parent_frame"]) == frame + 1
                assert int(row["selection_seed"]) == seed
                assert int(row["velocity_seed"]) == seed + 1 + 2 * slot
                assert int(row["noise_seed"]) == seed + 2 + 2 * slot
                assert float(row["draw_probability"]) == pytest.approx(
                    1 / (100 * r - slot)
                )
                np.testing.assert_allclose(
                    children[i, 0, r - 1, slot, 0],
                    candidates[segment][frame + 1],
                    rtol=0,
                    atol=1e-9,
                )
            candidates.extend(children[i, 0, r - 1])


def count_runs(segments, start, horizon, dwell):
    """Scan runs independently, retaining the original entry through a boundary."""
    first = {start: 0}
    pending = []
    for offset, paths in segments:
        for path in paths:
            entry = 0
            for basin, group in groupby(path):
                stop = entry + sum(1 for _ in group)
                if entry:
                    confirmation = offset + entry + dwell - 1
                    if stop - entry >= dwell:
                        first[basin] = min(first.get(basin, horizon + 1), confirmation)
                    boundary = offset + ((entry + 49) // 50) * 50
                    if boundary < min(horizon, confirmation, offset + stop):
                        status = (
                            "completed"
                            if stop - entry >= dwell
                            else ("censored" if stop == len(path) else "exited")
                        )
                        pending.append((basin, boundary, status))
                entry = stop
    waiting = [status for b, t, status in pending if first.get(b, horizon + 1) > t]
    return dict(
        first=min((v for v in first.values() if v > 0), default=-1),
        regions=len(first),
        pending=len(waiting),
        completed=waiting.count("completed"),
        exited=waiting.count("exited"),
        censored=waiting.count("censored"),
    )


def test_control_prefixes_and_pending_dwell_match_independent_runs(controls):
    roots, children = controls
    table = rows("controls.csv")
    assert len(table) == 18 * 2 * 4
    for j, row in enumerate(table):
        i, slot = divmod(j, 8)
        intervals = 250 * (1 + slot % 4)
        assert int(row["campaign"]) == i + 24
        assert row["start"] == ("---" if i < 9 else "-+-")
        assert row["strategy"] == ("extend" if slot < 4 else "uniform")
        assert int(row["path_intervals"]) == intervals
        assert int(row["integration_steps"]) == intervals * 1000
        assert int(row["root_seed_base"]) == 100000 + 1000 * (24 + i)
        labels = (roots[i, ..., 0] > 0) @ [4, 2, 1]
        segments = [(0, labels[:, : intervals + 1])]
        if slot >= 4:
            short = (children[i, 0, : intervals // 50 - 1, ..., 0] > 0) @ [4, 2, 1]
            segments = [(0, labels[:, :51])] + [
                (r * 50, paths) for r, paths in enumerate(short, 1)
            ]
        for dwell in (3, 10):
            fields = count_runs(segments, 0 if i < 9 else 2, intervals, dwell)
            for key, value in fields.items():
                assert int(row[f"{key}_{dwell}"]) == value


def test_seed_blocks_disjoint_and_saved_rows_reproducible(
    controls, experiment, monkeypatch
):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from devtools.studies.summarize_tetrapeptide_policies import (
        COMPARISON,
        CONTROLS,
        base_seed,
        outcomes,
    )

    used = set()
    for panel, (roots, children), file in (
        (COMPARISON, experiment[:2], "policies.csv"),
        (CONTROLS, controls, "controls.csv"),
    ):
        regenerated = []
        for j, index in enumerate(panel.trials):
            for r in range(panel.rounds + 1):
                block = set(range(base_seed(index, r), base_seed(index, r) + 5))
                assert used.isdisjoint(block)
                used.update(block)
            regenerated.extend(outcomes(index, roots[j], children[j], panel))
        assert [{k: str(v) for k, v in row.items()} for row in regenerated] == rows(
            file
        )
    for name in ("duration.csv", "segments.csv"):
        assert used.isdisjoint(
            int(row[k]) for row in rows(name) for k in ("velocity_seed", "noise_seed")
        )
    with pytest.raises(ValueError):
        CONTROLS.start(23)


def test_panels_reject_incomplete_ids_before_loading_engines(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from devtools.studies.check_tetrapeptide_policies import CONTROLS, generate
    from devtools.studies.summarize_tetrapeptide_policies import summarize

    target = tmp_path / "output"
    for ids in ([], [24, 24], [23], [42]):
        with pytest.raises(ValueError, match="distinct campaign IDs"):
            generate(ids, target, CONTROLS)
    with pytest.raises(ValueError, match="exactly one"):
        summarize([tmp_path], target, CONTROLS)
    assert not target.exists()
