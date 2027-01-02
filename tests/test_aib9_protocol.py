"""Recompute the Aib9 controls from physical arrays, offline."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import pyunitwizard as puw

from devtools.studies._quantities import read_values as read
from landscapemt.diagnostics import npt_block_drift

DATA = Path(__file__).resolve().parents[1] / "docs/content/benchlab/molecular/aib9"


def rms(a):
    return np.sqrt(np.mean(a**2, axis=(-2, -1)))


def test_two_fixed_structures_and_switch_controls():
    path = DATA / "aib9_topology.zip"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "98afee9c38cd0fff50ff8d739cfcdb237cc6dbebefa1b07b9030b2d7e4aa6b9d"
    )
    with ZipFile(path) as z:
        assert set(z.namelist()) == {
            "PROA.itp",
            "TIP3.itp",
            "forcefield.itp",
            "topol.top",
        }
        assert z.testzip() is None
    with np.load(DATA / "forces.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["frames"], [717, 3092])
        np.testing.assert_array_equal(
            data["models"],
            ["Force-switch", "Potential-switch", "Force-switch without charges"],
        )
        np.testing.assert_array_equal(data["engines"], ["OpenMM Reference", "GROMACS"])
        np.testing.assert_array_equal(data["terms"], ["Potential", "CMAP"])
        e = read(data, "energies", "kJ/mol")
        f = read(data, "forces", "kJ/mol/nm")
    assert e.shape == (3, 2, 2, 2)
    assert f.shape == (3, 2, 2, 4749, 3)
    residual = f[:, 1] - f[:, 0]
    assert rms(residual).max() < 0.0022
    assert np.abs(residual).max() < 0.093
    assert (rms(residual[0]) / rms(f[0, 1])).max() < 5e-6
    gap = e[:, 1] - e[:, 0]
    np.testing.assert_allclose(gap[0, :, 0], [1.09208, 1.19219], atol=1e-5)
    assert np.abs(gap[2, :, 0]).max() < 0.006
    assert np.abs(gap[:2, :, 1]).max() < 4e-6
    np.testing.assert_allclose(e[0, 0, :, 1], e[2, 0, :, 1], atol=1e-8, rtol=0)
    # Does switching change the forces and energy by the same amount?
    switch = f[0] - f[1]
    assert np.all(rms(switch) > 0.02)
    assert rms(switch[0] - switch[1]).max() < 0.00011
    delta = e[0, :, :, 0] - e[1, :, :, 0]
    np.testing.assert_allclose(delta[1], [162.766, 157.301], atol=0.001)
    np.testing.assert_allclose(delta[0], delta[1], rtol=0, atol=0.002)


@pytest.fixture(scope="module")
def paths():
    with np.load(DATA / "relaxation.npz", allow_pickle=False) as data:
        return dict(data)


def test_independent_draws_same_constrained_starts(paths):
    np.testing.assert_array_equal(paths["frames"], [717, 717, 3092, 3092])
    np.testing.assert_array_equal(
        paths["seeds"], 930001 + 10 * np.arange(4)[:, None] + np.arange(4)
    )
    np.testing.assert_array_equal(paths["checkpoint_rows"], [0, 10, 50])
    x = read(paths, "positions", "nm")
    v = read(paths, "velocities", "nm/ps")
    assert x.shape == v.shape == (4, 3, 4749, 3)
    np.testing.assert_array_equal(x[::2, 0], x[1::2, 0])
    assert (np.std(v[::2, 0] - v[1::2, 0], axis=(1, 2)) > 1).all()
    with np.load(DATA / "aib9.npz", allow_pickle=False) as initial:
        xyz = read(initial, "positions", "nm")
        boxes = read(initial, "boxes", "nm")
        quartets = initial["quartets"]
    np.testing.assert_allclose(x[::2, 0], xyz, atol=2e-5, rtol=0)
    np.testing.assert_allclose(
        read(paths, "boxes", "nm")[:, 0], np.repeat(boxes, 2, axis=0), rtol=1e-7
    )
    water = x[:, :, 129:].reshape(4, 3, 1540, 3, 3)
    lengths = np.linalg.norm(water[:, :, :, 1:] - water[:, :, :, :1], axis=-1)
    np.testing.assert_allclose(lengths, 0.09572, rtol=0, atol=2e-6)
    # Verify all 18 torsions independently at the three full checkpoints.
    a, b, c, d = np.moveaxis(x[:, :, quartets, :], -2, 0)
    axis = c - b
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    u = np.cross(b - a, axis)
    v = np.cross(axis, d - c)
    angles = np.arctan2((np.cross(u, v) * axis).sum(axis=-1), (u * v).sum(axis=-1))
    saved = read(paths, "angles", "rad")
    np.testing.assert_allclose(angles, saved[:, [0, 10, 50]], atol=1e-5, rtol=0)
    signs = (saved[:, :, 4:14:2] > 0) @ np.array([16, 8, 4, 2, 1])
    np.testing.assert_array_equal(paths["labels"], signs)
    central = saved[:, :, 4:14]
    cores = np.full((4, 51), 32)
    for sign, label in [(-1, 0), (1, 31)]:
        cores[((central * sign > 0) & (central * sign < np.pi / 2)).all(axis=-1)] = (
            label
        )
    np.testing.assert_array_equal(cores, paths["cores"])
    np.testing.assert_array_equal(cores[:, 0], [0, 0, 31, 31])
    assert np.all(signs == cores[:, :1])
    outside = cores == 32
    np.testing.assert_array_equal(outside.sum(axis=1), [2, 6, 2, 3])
    assert not outside[:, [0, -1]].any()
    assert not (outside[:, :-1] & outside[:, 1:]).any()
    oriented = central * np.array([-1, -1, 1, 1])[:, None, None]
    violations = (oriented <= 0) | (oriented >= np.pi / 2)
    np.testing.assert_array_equal(violations.sum(axis=-1), outside.astype(int))


def test_screen_each_path_from_the_stage_boundary(paths):
    assert read(paths, "dt", "ps").item() == pytest.approx(0.002)
    np.testing.assert_array_equal(paths["steps"], np.arange(51) * 100)
    np.testing.assert_array_equal(paths["energy_terms"], ["potential", "kinetic"])
    assert paths["dof"] == 3 * 4749 - 4690 - 3
    e = read(paths, "energies", "kJ/mol")
    t = read(paths, "temperatures", "K")
    np.testing.assert_allclose(
        t, 2 * e[..., 1] / (9554 * 0.00831446261815324), rtol=1e-8
    )
    box = read(paths, "boxes", "nm")
    np.testing.assert_array_equal(box[:, :11], np.repeat(box[:, :1], 11, axis=1))
    v = np.linalg.det(box)
    assert v.shape == t.shape == (4, 51)
    assert (v > 0).all()
    report = npt_block_drift(
        puw.quantity(t[:, 10:], "K"),
        puw.quantity(v[:, 10:], "nm**3"),
        puw.quantity(e[:, 10:, 0], "kJ/mol"),
        block_size=20,
        n_atoms=4749,
    )
    np.testing.assert_array_equal(report.block_ends, [20, 40])
    means = puw.get_value(report.mean_temperature, to_unit="K")
    du = puw.get_value(report.energy_change_per_atom, to_unit="kJ/mol")[:, 0]
    dv = report.relative_volume_change[:, 0]
    # Directly slice the observations following 2 ps and 6 ps.
    np.testing.assert_allclose(means[:, 0], t[:, 11:31].mean(axis=1))
    np.testing.assert_allclose(means[:, 1], t[:, 31:].mean(axis=1))
    np.testing.assert_allclose(
        dv, v[:, 31:].mean(axis=1) / v[:, 11:31].mean(axis=1) - 1
    )
    np.testing.assert_allclose(
        du, (e[:, 31:, 0].mean(axis=1) - e[:, 11:31, 0].mean(axis=1)) / 4749
    )
    np.testing.assert_array_equal(
        report.volume_changes[:, 0], np.count_nonzero(np.diff(v[:, 10:31]), axis=1)
    )
    np.testing.assert_array_equal(
        report.volume_changes[:, 1], np.count_nonzero(np.diff(v[:, 30:]), axis=1)
    )
    np.testing.assert_array_equal(
        report.volume_changes, [[20, 20], [18, 19], [19, 20], [20, 20]]
    )
    np.testing.assert_allclose(dv * 100, [3.20, 3.33, 3.03, 0.24], atol=0.005)
    np.testing.assert_allclose(du, [0.0473, 0.1605, 0.1948, -0.0466], atol=0.00005)
    assert (np.abs(means - 500) <= 15).all()
    assert (np.abs(dv) < 0.05).all() and (np.abs(du) < 0.25).all()
    short = v[:, 11:].reshape(4, 4, 10).mean(axis=2)
    np.testing.assert_allclose(short[-1], [63.39, 63.61, 62.50, 64.80], atol=0.005)
    assert (np.diff(short[1:3], axis=1) > 0).all()
