"""MBAR controls on exactly enumerated discrete samples and umbrella windows."""

import importlib.util

import numpy as np
import pytest
import pyunitwizard as puw

import landscapemt as lmt
from landscapemt.reweighting import mbar_weights

requires_pymbar = pytest.mark.skipif(
    importlib.util.find_spec("pymbar") is None, reason="optional PyMBAR"
)


def test_missing_pymbar(monkeypatch):
    monkeypatch.setattr(
        "depdigest.core.checker.is_installed", lambda name: name != "pymbar"
    )
    with pytest.raises(lmt.LibraryNotFoundError, match="pymbar"):
        mbar_weights([[0, 0], [0, 0]], [1, 1], [0, 0])


@requires_pymbar
def test_exact_target_populations_and_offsets():
    import pymbar

    x = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    u = np.log(3.0) * np.array([x, 1 - x])
    target = np.log(2.0) * x
    with lmt.attribution():
        fit = mbar_weights(u, [4, 4], target)
    assert fit.metadata["attribution"]["references"][0]["title"] == "PyMBAR"
    direct = pymbar.MBAR(np.vstack((u, target)), [4, 4, 0])
    np.testing.assert_allclose(fit.weights, direct.weights()[:, -1])
    shifted = mbar_weights(u + np.arange(8), [4, 4], target + np.arange(8))
    np.testing.assert_allclose(fit.weights, shifted.weights)
    np.testing.assert_allclose(fit.overlap_matrix.sum(axis=1), 1)
    assert fit.effective_sample_size == pytest.approx(7.2)
    assert fit.overlap == pytest.approx(0.75)
    result = lmt.equilibrium.basin_populations(
        x,
        {"left": (-0.5, 0.5), "right": (0.5, 1.5)},
        weights=fit.weights,
        weight_source=fit.metadata["weight_source"],
        uncertainty=None,
    )
    assert result.populations["left"] == pytest.approx(2 / 3)
    assert result.free_energy["right"] == pytest.approx(np.log(2.0))
    with pytest.raises(lmt.InsufficientOverlapError):
        mbar_weights(u, [4, 4], target, min_overlap=0.8)


@requires_pymbar
def test_invalid_reduced_energies_counts_and_disconnected_windows():
    u = np.zeros((2, 4))
    target = np.zeros(4)
    for counts in ([4, 0], [1, 2], [2.0, 2.0], [1, 1, 2]):
        with pytest.raises(lmt.ArgumentError):
            mbar_weights(u, counts, target)
    with pytest.raises(lmt.ArgumentError):
        mbar_weights(u, [2, 2], target[:3])
    with pytest.raises(lmt.UnitContractError):
        mbar_weights(puw.quantity(u, "kJ/mol"), [2, 2], target)
    with pytest.raises(lmt.ArgumentError):
        mbar_weights(u, [2, 2], [1, 2, np.nan, 3])
    with pytest.raises(lmt.InsufficientOverlapError):
        mbar_weights([[0, 0, 1000, 1000], [1000, 1000, 0, 0]], [2, 2], target)


@requires_pymbar
def test_provider_execution_error_is_preserved(monkeypatch):
    import pymbar

    def broken(*args, **kwargs):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(pymbar, "MBAR", broken)
    with pytest.raises(RuntimeError, match="fit failed"):
        mbar_weights([[0, 0], [0, 0]], [1, 1], [0, 0])


@requires_pymbar
@pytest.mark.physical
def test_umbrella_double_well_vs_quadrature():
    well = lmt.benchlab.DoubleWell1D(barrier=3.0, asymmetry=0.6)
    centers = np.linspace(-1.2, 1.2, 7)
    windows = []
    for i, center in enumerate(centers):
        sim = lmt.benchlab.integrate_langevin(
            well + lmt.benchlab.Harmonic(center, 12.0),
            [center],
            n_steps=60_000,
            save_every=25,
            dt=0.025,
            damping=2.0,
            kT=1.0,
            seed=110 + i,
        )
        windows.append(sim.positions[0, 201:, 0])
    x = np.concatenate(windows)
    bias = 6.0 * (x - centers[:, None]) ** 2
    fit = mbar_weights(bias, list(map(len, windows)), np.zeros_like(x))
    assert fit.overlap > 0.01
    regions = {"left": (-np.inf, 0), "right": (0, np.inf)}
    ref = well.reference_basin_populations(regions, kT=1.0)
    estimate = lmt.equilibrium.basin_populations(
        windows,
        regions,
        kT=1.0,
        weights=fit.weights,
        weight_source="pymbar.MBAR",
        uncertainty=None,
    )
    assert abs(estimate.populations["left"] - ref["left"]) < 0.05
    assert abs(np.mean(x < 0) - ref["left"]) > 0.1
