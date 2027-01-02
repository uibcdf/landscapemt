"""Audit the matched Aib9 extensions and the timing decision without OpenMM."""

import hashlib

import numpy as np
import pytest
import pyunitwizard as puw

from devtools.studies._quantities import read_values as read
from devtools.studies.summarize_aib9_extension import (
    DATA,
    confirm,
    endpoint_changes,
    evaluate,
    screen,
)
from landscapemt.diagnostics import basin_discovery


@pytest.fixture(scope="module", params=["extension", "replication"])
def panel(request):
    with np.load(DATA / (request.param + ".npz"), allow_pickle=False) as data:
        return request.param, dict(data)


def test_launch_provenance_mesh_and_energies(panel):
    label, data = panel
    parent = DATA / "relaxation.npz"
    assert (
        data["parent_sha256"].item() == hashlib.sha256(parent.read_bytes()).hexdigest()
    )
    assert data["parent_step"] == 5000
    assert data["platform"] == "OpenCL" and data["precision"] == "mixed"
    np.testing.assert_array_equal(data["frames"], [717, 717, 3092, 3092])
    np.testing.assert_array_equal(data["launch_platforms"], ["CPU", "OpenCL"])
    np.testing.assert_array_equal(data["energy_terms"], ["potential", "kinetic"])
    np.testing.assert_array_equal(data["checkpoint_rows"], [0, 500, 1000])
    np.testing.assert_array_equal(data["steps"], np.arange(1001) * 100)
    assert read(data, "dt", "ps") == pytest.approx(0.002)
    seed = 950001 if label == "extension" else 960001
    np.testing.assert_array_equal(
        data["seeds"], seed + 10 * np.arange(4)[:, None] + np.arange(2)
    )
    with puw.context(standard_units=["angstrom", "ns", "kcal/mol"]):
        with np.load(parent, allow_pickle=False) as initial:
            for key, unit, tol in [
                ("positions", "nm", 2e-6),
                ("velocities", "nm/ps", 1e-6),
                ("boxes", "nm", 0),
            ]:
                np.testing.assert_allclose(
                    read(data, key, unit)[:, 0],
                    read(initial, key, unit)[:, -1],
                    atol=tol,
                    rtol=0,
                )
            saved = read(initial, "energies", "kJ/mol")[:, -1]
        force = read(data, "launch_forces", "kJ/mol/nm")
        start = read(data, "launch_energies", "kJ/mol")
        e = read(data, "energies", "kJ/mol")
        np.testing.assert_allclose(read(data, "alpha", "1/nm"), 2.4320192215603593)
    np.testing.assert_array_equal(data["mesh"], np.full((4, 3), 42))
    assert force.shape == (4, 2, 4749, 3)

    def rms(x):
        return np.sqrt((x**2).mean(axis=(1, 2)))

    assert np.all(rms(force[:, 1] - force[:, 0]) / rms(force[:, 0]) < 3e-5)
    np.testing.assert_allclose(start[:, 0], saved, atol=0.01, rtol=0)
    np.testing.assert_allclose(start[:, 1, 0], start[:, 0, 0], atol=0.1, rtol=0)
    np.testing.assert_allclose(start[:, 1, 1], start[:, 0, 1], atol=0.01, rtol=0)
    np.testing.assert_allclose(start[:, 1], e[:, 0], atol=1e-6, rtol=0)
    assert data["dof"] == 9554
    np.testing.assert_allclose(
        read(data, "temperatures", "K"),
        2 * e[..., 1] / (9554 * 0.00831446261815324),
        rtol=1e-8,
    )


def test_full_states_and_molecular_labels(panel):
    _, data = panel
    x = read(data, "positions", "nm")
    assert x.shape == read(data, "velocities", "nm/ps").shape == (4, 3, 4749, 3)
    water = x[:, :, 129:].reshape(4, 3, 1540, 3, 3)
    np.testing.assert_allclose(
        np.linalg.norm(water[:, :, :, 1:] - water[:, :, :, :1], axis=-1),
        0.09572,
        rtol=0,
        atol=2e-6,
    )
    angles = read(data, "angles", "rad")
    assert angles.shape == (4, 1001, 18)
    with np.load(DATA / "aib9.npz", allow_pickle=False) as initial:
        q = initial["quartets"]
    a, b, c, d = np.moveaxis(x[:, :, q, :], -2, 0)
    axis = c - b
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.cross(b - a, axis)
    v = np.cross(axis, d - c)
    measured = np.arctan2((np.cross(u, v) * axis).sum(axis=-1), (u * v).sum(axis=-1))
    np.testing.assert_allclose(measured, angles[:, [0, 500, 1000]], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(
        (angles[:, :, 4:14:2] > 0) @ [16, 8, 4, 2, 1], data["labels"]
    )
    phi_psi = angles[:, :, 4:14]
    cores = np.full((4, 1001), 32)
    for sign, state in [(-1, 0), (1, 31)]:
        cores[((phi_psi * sign > 0) & (phi_psi * sign < np.pi / 2)).all(axis=2)] = state
    np.testing.assert_array_equal(cores, data["cores"])
    np.testing.assert_array_equal(cores[:, 0], [0, 0, 31, 31])


def test_window_decision_and_conformation_are_separate(panel):
    name, data = panel
    t = read(data, "temperatures", "K")
    v = np.linalg.det(read(data, "boxes", "nm"))
    u = read(data, "energies", "kJ/mol")[:, :, 0]
    assert t.shape == v.shape == u.shape == (4, 1001)
    assert confirm(t, v, u, 500)
    # Check every retained block against raw samples, independently of the API.
    for size in (25, 50):

        def means(x):
            return x[:, 501:].reshape(4, -1, size).mean(axis=-1)

        assert np.all(np.abs(means(t) - 500) <= 15)
        assert np.any(np.diff(v[:, 500:]).reshape(4, -1, size) != 0, axis=-1).all()
        assert np.max(np.abs(np.diff(means(v)) / means(v)[:, :-1])) < 0.05
        assert np.max(np.abs(np.diff(means(u)) / 4749)) < 0.25
    core = np.mean(data["cores"][:, 501:] == data["cores"][:, :1], axis=1)
    if name == "extension":
        checks, start, confirmed = evaluate(t, v, u)
        assert start is None and not confirmed
        assert checks[50].common_start == 0
        np.testing.assert_array_equal(checks[25].start_indices, [100, -1, 0, 0])
        np.testing.assert_array_equal(
            np.argwhere(~checks[25].energy_change_ok), [[0, 3]]
        )
        np.testing.assert_array_equal(
            np.argwhere(~checks[25].volume_change_ok), [[1, 18]]
        )
        assert (u[0, 101:126].mean() - u[0, 76:101].mean()) / 4749 == pytest.approx(
            0.25102134
        )
        assert v[1, 476:501].mean() / v[1, 451:476].mean() - 1 == pytest.approx(
            -0.05617105
        )
        np.testing.assert_allclose(core, [0.94, 0.92, 0.896, 0.918])
        return

    dv, du, passed = endpoint_changes(v, u, 500, 1000)
    assert passed
    np.testing.assert_allclose(
        dv * 100, [-0.85944, -0.43212, 0.49849, 0.04999], atol=0.00001
    )
    np.testing.assert_allclose(du, [-0.05561, 0.01232, -0.00914, 0.02476], atol=0.00001)
    np.testing.assert_allclose(core, [0.958, 0.644, 0.902, 0.968])
    labels = data["labels"][:, 500:]
    arrivals = basin_discovery(
        labels, n_basins=32, initially_visited=[0, 31], min_dwell=101
    )
    assert arrivals.n_discoveries == 1
    np.testing.assert_array_equal(
        arrivals.visits[arrivals.visits[:, 1] == 16], [[1, 16, 361, 461]]
    )
    np.testing.assert_array_equal(
        np.flatnonzero(data["labels"][1] == 16), np.arange(861, 1001)
    )
    phi = read(data, "angles", "degree")[1, :, 4]
    assert -10 < phi[860] < 0 and 45 < phi[861] < 55 and (phi[861:] > 0).all()
    assert not (labels[:2] == 31).any() and not (labels[2:] == 0).any()


def test_fit_cannot_use_the_second_half_to_move_the_cut():
    t = np.full((4, 1001), 500.0)
    v = np.tile(64 + 0.1 * (np.arange(1001) % 2), (4, 1))
    u = np.zeros_like(t)
    # A bad first 5 ps block moves the shared cut to the next 10 ps boundary.
    t[0, 1:26] = 520
    assert evaluate(t, v, u)[1:] == (50, True)
    # The entire second half would pass on its own, but the pair straddling
    # 100 ps fails. Keeping the original boundary must veto the candidate.
    u[2, 501:] = 0.3 * 4749
    assert evaluate(t, v, u)[1:] == (50, False)
    assert confirm(t, v, u, 500)
    # Each small step passes while a sustained drift fails the endpoint check.
    u = np.tile(np.linspace(0, 0.9 * 4749, 1001), (4, 1))
    assert screen(t, v, u)[50].common_start == 0
    assert evaluate(t, v, u)[1:] == (None, False)
    assert not confirm(t, v, u, 500)
