"""Replay the molecular pilot from the published data without an MD engine."""

import csv
import json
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


def read_field(archive, field, unit):
    metadata = json.loads(archive[field + "_metadata"].item())
    record = puw.QuantityRecord.from_array(archive[field], metadata=metadata)
    return record.to_quantity(field=field, unit=unit)


@pytest.fixture(scope="module")
def pilot():
    with (DATA / "segments.csv").open() as handle:
        segments = list(csv.DictReader(handle))
    with np.load(DATA / "paths.npz", allow_pickle=False) as archive:
        xyz = puw.get_value(read_field(archive, "positions", "nm"), to_unit="nm")
        angles = puw.get_value(
            read_field(archive, "angles", "degree"), to_unit="degree"
        )
        time = puw.get_value(read_field(archive, "elapsed", "ps"), to_unit="ps")
        ids, frames = archive["run"], archive["frame"]
    assert xyz.shape == (1084, 42, 3) and angles.shape == (1084, 3, 2)
    assert np.isfinite(xyz).all() and np.isfinite(angles).all()
    assert len(segments) == 44
    np.testing.assert_array_equal(np.unique(ids), np.arange(44))
    np.testing.assert_array_equal(time, frames)
    starts = {}
    for i, row in enumerate(segments):
        assert int(row["run"]) == i
        end = 60 if row["strategy"] == "extend" else 20
        assert int(row["last_frame"]) == end
        np.testing.assert_array_equal(frames[ids == i], np.arange(end + 1))
        starts[i] = np.flatnonzero(ids == i)[0]
    return segments, starts, angles, xyz


def test_physical_archive_rejects_bad_units_and_preserves_the_frame_map():
    with (
        np.load(DATA / "paths.npz", allow_pickle=False) as a,
        puw.context(standard_units=["angstrom", "ns", "rad"]),
    ):
        for field, unit, factor in [
            ("positions", "angstrom", 10),
            ("elapsed", "ns", 0.001),
            ("angles", "rad", np.pi / 180),
        ]:
            q = read_field(a, field, unit)
            np.testing.assert_allclose(
                puw.get_value(q, to_unit=unit), a[field] * factor
            )
            with pytest.raises(RecordError):
                read_field(a, field, "kg")
        atom_names = [label.split(":")[-1] for label in a["atom_order"]]
        for phi, psi in a["quartets"]:
            assert [atom_names[i] for i in phi] == ["C", "N", "CA", "C"]
            assert [atom_names[i] for i in psi] == ["N", "CA", "C", "N"]


def replay(strategy, sources, angles, seed):
    if strategy == "uniform":
        draw = lmt.sampling.select_starting_frames(sources, n_starts=2, seed=seed)
        return draw.source_indices, 1 / np.array([len(sources), len(sources) - 1])
    policy, axis = strategy.split("/")
    data = angles[:, :, {"phi": 0, "psi": 1}[axis]]
    grid = lmt.sampling.assign_angular_cells(puw.quantity(data, "degree"), n_bins=6)
    options = {}
    if policy == "adaptive_bandit":
        # Independent endpoint counts give the row masses of the symmetric graph.
        rows = grid.cells.reshape(-1, 20)
        _, counts = np.unique(
            np.hstack([rows[:, :-1], rows[:, 1:]]), return_counts=True
        )
        options = dict(state_probabilities=counts / counts.sum(), exploration=1.0)
    draw = lmt.sampling.select_adaptive_frames(
        sources, cells=grid.cells, n_starts=2, policy=policy, seed=seed, **options
    )
    return draw.source_indices, draw.draw_probabilities


@pytest.mark.parametrize("start", ["0", "1"])
def test_replay_both_rounds_with_only_previously_observed_structures(pilot, start):
    segments, starts, angles, xyz = pilot
    group = [r for r in segments if r["start"] == start]
    roots = [int(r["run"]) for r in group if r["strategy"] == "extend"]
    assert len(roots) == 2
    strategies = {r["strategy"] for r in group} - {"extend"}
    assert len(strategies) == 5
    for strategy in strategies:
        history = roots.copy()
        for epoch in ("1", "2"):
            rows = [
                r for r in group if r["strategy"] == strategy and r["epoch"] == epoch
            ]
            sources = np.array([(i, f) for i in history for f in range(1, 21)])
            candidate = np.array([starts[i] + f for i, f in sources])
            seed = 71000 + int(start) * 1000 + int(epoch) * 100
            parents, probabilities = replay(strategy, sources, angles[candidate], seed)
            for j, row in enumerate(rows):
                assert int(row["selection_seed"]) == seed and int(row["slot"]) == j
                assert int(row["velocity_seed"]) == seed + 2 * j + 1
                assert int(row["noise_seed"]) == seed + 2 * j + 2
            for row, (i, f), p in zip(rows, parents, probabilities, strict=True):
                assert (int(row["parent"]), int(row["parent_frame"])) == (i, f)
                assert float(row["draw_probability"]) == pytest.approx(p)
                child = int(row["run"])
                np.testing.assert_array_equal(xyz[starts[child]], xyz[starts[i] + f])
                np.testing.assert_allclose(angles[starts[child]], angles[starts[i] + f])
                history.append(child)


def test_the_only_excursion_does_not_survive_a_dwell_filter(pilot):
    segments, starts, angles, _ = pilot
    excursions = []
    for i, row in enumerate(segments):
        begin = starts[i]
        initial = int(row["start"]) * 2
        path = angles[begin : begin + int(row["last_frame"]) + 1]
        labels = (path[:, :, 0] > 0) @ [4, 2, 1]
        excursions.extend((i, t) for t in np.flatnonzero(labels != initial))
        result = lmt.diagnostics.basin_discovery(
            labels[None], n_basins=8, min_dwell=3, initially_visited=[initial]
        )
        assert result.n_discoveries == 0
    assert excursions == [(6, 15)]
    assert angles[starts[6] + 15, 2, 0] == pytest.approx(179.969946)
