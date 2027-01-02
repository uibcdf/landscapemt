"""Recheck the Aib9 study offline without optional molecular packages."""

import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw
from pyunitwizard.record import RecordError

from landscapemt.kinetics import StateTrajectory, extract_passages

PATH = (
    Path(__file__).resolve().parents[1]
    / "docs/content/benchlab/molecular/aib9/aib9.npz"
)


def read(data, field, unit):
    record = puw.QuantityRecord.from_array(
        data[field], metadata=json.loads(data[field + "_metadata"].item())
    )
    return puw.get_value(record.to_quantity(field=field, unit=unit), to_unit=unit)


@pytest.fixture(scope="module")
def data():
    with np.load(PATH, allow_pickle=False) as archive:
        return dict(archive)


def test_clock_and_temperature_match_the_coordinate_stream(data):
    with puw.context(standard_units=["angstrom", "ns", "degrees"]):
        dt = read(data, "time_step", "ps").item()
        logged = read(data, "logged_volumes", "nm**3")
        volumes = read(data, "dcd_volumes", "nm**3")
        temps = read(data, "temperatures", "K")
        with pytest.raises(RecordError):
            read(data, "time_step", "nm")
    assert dt == pytest.approx(0.002)
    steps = data["dcd_steps"]
    np.testing.assert_array_equal(steps, 1505000 + 5000 * np.arange(22277))
    np.testing.assert_array_equal(data["log_steps"], steps[1::2])
    np.testing.assert_allclose(volumes[1::2], logged, rtol=0, atol=1e-5)
    assert np.abs(volumes[2::2] - logged).mean() > 0.1
    assert len(temps) == 11138
    assert temps.mean() == pytest.approx(500.727243)
    assert temps.min() > 470
    rows = data["dcd_rows"]
    np.testing.assert_array_equal(
        steps, data["plumed_first_step"] + rows * data["plumed_stride"]
    )
    assert len(data["plumed_labels"]) == 1113882
    assert (rows[-1] - rows[0]) * 0.2 == pytest.approx((steps[-1] - steps[0]) * dt)


def test_angles_and_labels(data):
    angles = read(data, "dcd_angles", "rad")
    assert angles.shape == (22277, 18) and np.abs(angles).max() <= np.pi
    assert read(data, "mdtraj_max_error", "rad") < 3e-7
    assert read(data, "plumed_max_errors", "rad").max() < 1.3e-5
    code = np.packbits(angles[:, 4:14:2] > 0, axis=1)[:, 0] >> 3
    np.testing.assert_array_equal(code, data["dcd_labels"])
    np.testing.assert_array_equal(code, data["plumed_labels"][data["dcd_rows"]])
    for key in ("dcd_labels", "plumed_labels", "gromacs_labels"):
        np.testing.assert_array_equal(np.unique(data[key]), np.arange(32))
    assert len(data["gromacs_labels"]) == 4000001
    np.testing.assert_array_equal(
        np.bincount(data["gromacs_labels"])[[0, 31]], [1594466, 1317150]
    )
    energies = read(data, "seed_energies", "kJ/mol")
    assert "CMAPTorsionForce" in data["force_groups"]
    assert energies.shape == (2, 2, len(data["force_groups"]))
    np.testing.assert_allclose(energies[:, 0], energies[:, 1], rtol=0, atol=2e-10)
    assert read(data, "seed_angles", "rad").shape == (2, 18)


def events(labels, dt, dwell):
    run = StateTrajectory("Aib9", labels, np.arange(len(labels)))
    return extract_passages(
        [run], endpoints=(0, 31), dt=puw.quantity(dt, "ps"), min_dwell=dwell
    ).passages


@pytest.mark.parametrize("dwell", [1, 3, 10])
def test_resolutions_and_independent_confirmation_windows(data, dwell):
    lo, hi = data["dcd_rows"][[0, -1]]
    for labels, dt, n in [
        (data["dcd_labels"], 10, dwell),
        (data["plumed_labels"][lo : hi + 1], 0.2, 1 + 50 * (dwell - 1)),
    ]:
        observed = events(labels, dt, n)
        assert [p.route[0] for p in observed] == [0, 31, 0, 31, 0]
        # End of each qualifying sliding window, including repeated visits.
        mask = np.zeros(len(labels), dtype=bool)
        for endpoint in (0, 31):
            count = np.cumsum(np.r_[False, labels == endpoint])
            mask[n - 1 :] |= count[n:] - count[:-n] == n
        certified = np.flatnonzero(mask)
        switches = np.flatnonzero(np.diff(labels[certified]) != 0)
        assert len(switches) == len(observed)
        for k, p in zip(switches, observed, strict=True):
            assert (p.departure, p.confirmation) == tuple(certified[k : k + 2])
            assert p.arrival == p.confirmation - n + 1
            assert p.route == tuple(
                s for s, _ in groupby(labels[p.departure : p.arrival + 1])
            )


def test_hidden_sign_changes_and_cut(data):
    labels = data["dcd_labels"]
    primary = events(labels, 10, 3)
    jumps = [
        i
        for event in primary
        for i in range(event.departure, event.arrival)
        if int(labels[i] ^ labels[i + 1]).bit_count() > 1
    ]
    np.testing.assert_array_equal(jumps, data["jump_indices"])
    assert jumps == [2296, 2524, 8967, 9739, 16302, 20860]
    rows = data["dcd_rows"][jumps, None] + np.arange(51)
    fine = data["plumed_labels"][rows]
    phi = read(data, "jump_phi", "rad")[:, :, 2:7]
    signs = phi > 0
    np.testing.assert_array_equal(np.packbits(signs, axis=-1)[:, :, 0] >> 3, fine)
    double = np.argwhere(np.sum(np.diff(signs, axis=1), axis=2) > 1)
    np.testing.assert_array_equal(double, [[1, 1]])
    assert phi[1, 1, 0] < -3 and phi[1, 2, 0] > 2.9
    np.testing.assert_array_equal(fine[3], np.repeat([16, 24, 28], [6, 18, 27]))


def test_stricter_endpoint_examples(data):
    rows = data["dcd_rows"]
    x = read(data, "dcd_angles", "rad")[:, 4:14]
    core = np.full(len(x), 32)
    for state, sign in [(0, -1), (31, 1)]:
        core[np.all((sign * x > 0) & (sign * x < np.pi / 2), axis=1)] = state
    strict = data["plumed_core"]
    np.testing.assert_array_equal(core, strict[rows])
    assert (
        len(events(core, 10, 3))
        == len(events(strict[rows[0] : rows[-1] + 1], 0.2, 101))
        == 5
    )
    ids = data["example_indices"]
    np.testing.assert_array_equal(ids, [717, 3092])
    for state, frame in zip((0, 31), ids, strict=True):
        cumulative = np.cumsum(np.r_[False, strict == state])
        candidates = cumulative[rows[2:] + 1] - cumulative[rows[:-2]]
        assert np.flatnonzero(candidates == 101)[0] + 2 == frame

    with puw.context(standard_units=["angstrom", "ns", "degrees"]):
        xyz = read(data, "positions", "nm").astype(float)
        boxes = read(data, "boxes", "nm")
    assert xyz.shape == (2, 4749, 3)
    np.testing.assert_allclose(
        np.linalg.det(boxes), read(data, "dcd_volumes", "nm**3")[ids], rtol=1e-6
    )
    water = xyz[:, 129:].reshape(2, 1540, 3, 3)
    oh = np.linalg.norm(water[:, :, 1:] - water[:, :, :1], axis=-1)
    np.testing.assert_allclose(oh, 0.09572, atol=2e-5)
    # Independent Cartesian calculation with the supplied cap quartets.
    q = data["quartets"]
    assert q.shape == (18, 4)
    np.testing.assert_array_equal(q[[0, -1]], [[4, 6, 8, 17], [110, 112, 121, 123]])
    np.testing.assert_array_equal(q[::2, 1:], q[1::2, :3])
    a, b, c, d = np.moveaxis(xyz[:, q, :], -2, 0)
    axis = c - b
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.cross(b - a, axis)
    v = np.cross(axis, d - c)
    angle = np.arctan2(np.sum(np.cross(u, v) * axis, axis=-1), np.sum(u * v, axis=-1))
    np.testing.assert_allclose(
        angle, read(data, "dcd_angles", "rad")[ids], rtol=0, atol=1e-5
    )
