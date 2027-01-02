"""Verify torsion energies, pre/post update offsets and sparse restart boundaries."""

from dataclasses import replace

import numpy as np
import pytest
import pyunitwizard as puw
from scipy.constants import R

import landscapemt as lmt
from devtools.studies.check_torsion_history import OPTS, trace

bias = lmt.bias


@pytest.mark.parametrize("cut", [17, 18, 19])
def test_sparse_deposition_restart_on_molecular_seam(cut):
    _, angle = trace()
    t = np.arange(len(angle))
    reference = bias.well_tempered_history(angle, steps=t, **OPTS)
    full = bias.torsion_log_weights(reference)
    keep = (t % 3 == 0) | (t % 5 == 2) | (t == cut) | (t == t[-1])
    head, tail = keep & (t <= cut), keep & (t >= cut)
    prefix = bias.well_tempered_history(angle[head], steps=t[head], **OPTS)
    history = bias.well_tempered_history(
        angle[tail], steps=t[tail], history=prefix, **OPTS
    )
    r = bias.torsion_log_weights(history)
    np.testing.assert_array_equal(history.deposit_steps, reference.deposit_steps)
    np.testing.assert_array_equal(r.log_weights, full.log_weights[keep])
    np.testing.assert_array_equal(r.steps, t[keep])
    assert puw.get_value(r.offset[2], to_unit="kJ/mol") == 0
    assert puw.get_value(r.offset_after[2], to_unit="kJ/mol") == pytest.approx(
        0.0425722108
    )
    np.testing.assert_allclose(
        bias.torsion_log_weights(history, n_grid=4096).log_weights,
        r.log_weights,
        atol=1e-6,
    )
    with pytest.raises(lmt.ArgumentError):
        bias.torsion_log_weights(replace(history, after=history.after * 0))
    with pytest.raises(lmt.ArgumentError):
        bias.torsion_log_weights(history, n_grid=16)


def test_wrapped_force_and_independent_offset():
    def make(a):
        return bias.well_tempered_history(
            puw.quantity([130.0, 179.0, a], "degree"),
            steps=[0, 3, 5],
            **(OPTS | dict(kernel="gaussian")),
        )

    h = make(-179.0)
    same = make(181.0)
    force = puw.get_value(h.forces, to_unit="kJ/mol/rad")[-1]
    np.testing.assert_allclose(puw.get_value(same.forces), puw.get_value(h.forces))
    dv = puw.get_value(
        make(-179 + 1e-5).before - make(-179 - 1e-5).before, to_unit="kJ/mol"
    )
    assert force == pytest.approx(-dv[-1] / np.deg2rad(2e-5), rel=1e-7)
    r = bias.torsion_log_weights(h)
    beta = 1 / (0.3 * R)
    grid = np.linspace(-np.pi, np.pi, 100000, endpoint=False)
    v = 0.4 * beta * np.exp(-0.5 * (grid / 0.25) ** 2)
    c = np.log(np.exp(v * 6 / 5).mean() / np.exp(v / 5).mean())
    assert r.log_weights[-1] == pytest.approx(
        0.4 * beta * np.exp(-0.5 * (np.deg2rad(2) / 0.25) ** 2) - c
    )


@pytest.mark.parametrize("steps", [[0, 1, 4], [0, 3, 7], [0, 3, 3], [2, 3, 4]])
def test_missing_or_duplicate_hills(steps):
    with pytest.raises(lmt.ArgumentError):
        bias.well_tempered_history(
            puw.quantity(np.zeros(3), "rad"), steps=steps, **OPTS
        )
    with pytest.raises(lmt.UnitContractError):
        bias.well_tempered_history(
            puw.quantity(np.zeros(3), "nm"), steps=[0, 1, 3], **OPTS
        )
