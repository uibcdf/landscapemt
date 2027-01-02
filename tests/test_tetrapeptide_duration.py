"""Recompute the frozen calibration outcomes without rerunning OpenMM."""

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


def quantity(archive, field, unit):
    meta = json.loads(archive[field + "_metadata"].item())
    record = puw.QuantityRecord.from_array(archive[field], metadata=meta)
    return record.to_quantity(field=field, unit=unit)


def test_saved_duration_uses_same_minimized_starts_and_fresh_seeds():
    with (
        puw.context(standard_units=["rad", "ns", "angstrom"]),
        np.load(DATA / "duration.npz", allow_pickle=False) as data,
        np.load(DATA / "paths.npz", allow_pickle=False) as pilot,
    ):
        times = quantity(data, "elapsed", "ns")
        np.testing.assert_allclose(
            puw.get_value(times, to_unit="ns"), np.arange(2001) / 1000
        )
        with pytest.raises(RecordError):
            quantity(data, "elapsed", "degree")
        phi = puw.get_value(quantity(data, "phi", "rad"), to_unit="degree")
        assert phi.shape == (2, 8, 2001, 3)
        assert np.all(np.abs(phi) <= 180)
        old = puw.get_value(quantity(pilot, "angles", "degree"), to_unit="degree")
        for i, run in enumerate((0, 22)):
            np.testing.assert_allclose(
                phi[i, 0, 0], old[pilot["run"] == run][0, :, 0], atol=1e-8
            )
            assert np.all(phi[i, :, 0] == phi[i, 0, 0])
            assert len(np.unique(phi[i, :, 1], axis=0)) == 8
    with (DATA / "duration.csv").open() as handle:
        new = list(csv.DictReader(handle))
    with (DATA / "segments.csv").open() as handle:
        previous = list(csv.DictReader(handle))
    keys = ["velocity_seed", "noise_seed"]
    seeds = {row[key] for row in new for key in keys}
    assert len(new) == 16 and len(seeds) == 32
    assert not seeds.intersection(row[key] for row in previous for key in keys)
    for j, row in enumerate(new):
        i, replica = divmod(j, 8)
        assert (int(row["start"]), int(row["replica"])) == (i, replica)
        assert int(row["root_run"]) == (0, 22)[i]
        assert int(row["last_frame"]) == 2000


@pytest.mark.parametrize("dwell", [1, 3, 10, 50])
def test_first_confirmation_matches_independent_window_scan_and_download(dwell):
    with (DATA / "duration.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    with np.load(DATA / "duration.npz", allow_pickle=False) as data:
        phi = puw.get_value(quantity(data, "phi", "degree"), to_unit="degree")
    labels = (phi > 0) @ [4, 2, 1]
    for i, start in enumerate((0, 2)):
        assert (labels[i, :, 0] == start).all()
        result = lmt.diagnostics.discovery_probability(
            labels[i], n_basins=8, initially_visited=[start], min_dwell=dwell
        )
        independent = []
        for j, path in enumerate(labels[i]):
            row = rows[i * 8 + j]
            windows = np.lib.stride_tricks.sliding_window_view(path, dwell)
            valid = (windows[:, 0] != start) & (
                windows.max(axis=1) == windows.min(axis=1)
            )
            first = int(valid.argmax()) + dwell - 1 if valid.any() else -1
            independent.append(first)
            assert first == int(row[f"frame_{dwell}"])
            target = path[first] if first >= 0 else -1
            assert result.first_basin[j] == target
            if dwell == 3:
                assert target == int(row["first_basin_3"])
        np.testing.assert_array_equal(result.first_confirmation, independent)
        for frame in (250, 500, 1000, 2000):
            n = sum(0 <= col <= frame for col in independent)
            assert result.probability[frame] == n / 8


def test_calibrated_budget_and_boundary_sensitivity():
    with np.load(DATA / "duration.npz", allow_pickle=False) as data:
        phi = puw.get_value(quantity(data, "phi", "degree"), to_unit="degree")
    labels = (phi > 0) @ [4, 2, 1]
    margin = np.minimum(np.abs(phi), 180 - np.abs(phi)).min(axis=-1)
    core = np.where(margin < 20, -1, labels)
    durations = [250, 500, 1000, 2000]
    confirmed = set()
    for i, start in enumerate((0, 2)):
        for assignments, dwell in ((labels, 3), (labels, 10), (core, 3), (labels, 50)):
            result = lmt.diagnostics.discovery_probability(
                assignments[i], n_basins=8, initially_visited=[start], min_dwell=dwell
            )
            expected = (
                [[2, 3, 7, 8], [2, 2, 4, 7]]
                if dwell != 50
                else [[1, 3, 6, 8], [2, 2, 3, 7]]
            )
            np.testing.assert_array_equal(result.n_confirmed[durations], expected[i])
            if assignments is labels and dwell == 3:
                assert result.median_confirmation == (521, 959)[i]
                assert result.n_confirmed[50] == 0
                assert result.n_confirmed[100] == (0, 2)[i]
        discovery = lmt.diagnostics.basin_discovery(
            labels[i], n_basins=8, initially_visited=[start], min_dwell=3
        )
        confirmed.update(np.flatnonzero(discovery.first_confirmation >= 0))
    assert confirmed == {0, 2, 4, 6}
